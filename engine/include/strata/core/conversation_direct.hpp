#pragma once

#include "strata/core/conversation_spill.hpp"
#include <iterator>
#include <list>
#include <memory>

namespace strata::core {

// Process-local, single serve thread. A switch writes one regular session file
// per layer range. Only the prefix index survives in RAM while a chat is idle.
// Stage files stay private until all writes have completed. A failed park
// leaves the old index intact and removes even the already written stages.
class DirectConversationCache {
    struct Entry {
        uint64_t serial = 0, bytes = 0;
        SavedConversation key;
        std::vector<std::filesystem::path> files;
        ~Entry() {
            for (const auto& file : files) {
                std::error_code ec;
                std::filesystem::remove(file, ec);
            }
        }
    };
    SpillNamespace space_;
    std::list<std::unique_ptr<Entry>> entries_;
    SessionFileIdentity id_{};
    uint64_t cap_ = 0, floor_ = 0, bytes_ = 0, serial_ = 0, file_ = 0;
    size_t slots_ = 0, evictions_ = 0;

    static ConversationCheckpoint key_of(const ConversationCheckpoint& c) {
        ConversationCheckpoint k;
        k.ids = c.ids;
        k.imgs = c.imgs;
        k.plan = c.plan;
        k.pinned = c.pinned;
        return k;
    }
    static bool same(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
        return a.ids == b.ids && a.imgs == b.imgs;
    }
    static bool extended(const ConversationCheckpoint& old, const std::vector<int32_t>& ids,
                         const std::vector<ConversationImageKey>& imgs) {
        // A request needs one new token to resume, but a park can also replace an exact copy.
        if (old.ids.size() == ids.size()) return old.ids == ids && old.imgs == imgs;
        return conversation_prefix(old, ids, imgs) > 0;
    }
    static bool steering(const SavedConversation& a, const SavedConversation& b) {
#ifdef STRATA_WITH_LOOP
        if (a.loop_key != b.loop_key) return false;
#endif
        return a.cvec == b.cvec;
    }
    static bool matches(const SavedConversation& a, const SavedConversation& b) {
        if (!steering(a, b) || !same(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size()) return false;
        for (size_t j = 0; j < a.checkpoints.size(); ++j)
            if (!same(a.checkpoints[j], b.checkpoints[j])) return false;
        return true;
    }
    SessionFileIdentity identity(const Entry& e, size_t i) const {
        // Even two files with identical geometry cannot trade places.
        return {id_.model ^ e.serial, id_.config ^ uint64_t(i)};
    }
public:
    bool open(const std::filesystem::path& root, SessionFileIdentity id, size_t slots,
              uint64_t cap, uint64_t floor, std::string& error) {
        if (enabled() || root.empty() || !slots || !cap) { error = "invalid direct cache settings"; return false; }
        if (!space_.open(root / "direct-v1", error)) return false;
        id_ = id;
        slots_ = slots;
        cap_ = cap;
        floor_ = floor;
        return true;
    }
    bool enabled() const { return space_.is_open(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    uint64_t bytes() const { return bytes_; }
    // --conversation-cache-park-gain counts only entries the next put would replace.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                bool cvec
#ifdef STRATA_WITH_LOOP
                                , uint64_t loop_key = 0
#endif
                                ) const {
        size_t longest = 0;
        for (const auto& entry : entries_) {
            const auto& key = entry->key;
#ifdef STRATA_WITH_LOOP
            if (key.loop_key != loop_key) continue;
#endif
            if (key.cvec == cvec && extended(key.live, ids, imgs))
                longest = std::max(longest, key.live.ids.size());
        }
        return longest;
    }
    bool holds(const std::vector<int32_t>& ids, bool cvec) const {
        for (const auto& entry : entries_) {
            const auto& key = entry->key;
#ifdef STRATA_WITH_LOOP
            if (key.loop_key != 0) continue;
#endif
            if (key.cvec == cvec && conversation_covers(key.live, ids, {})) return true;
        }
        return false;
    }
    size_t clear() {
        const auto n = entries_.size();
        entries_.clear();
        bytes_ = 0;
        return n;
    }
    void drop(uint64_t serial) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if ((*it)->serial != serial) continue;
            bytes_ -= (*it)->bytes;
            entries_.erase(it);
            return;
        }
    }
    template<class Token>
    ConversationCache::Match best(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& imgs,
                                  bool cvec
#ifdef STRATA_WITH_LOOP
                                  , uint64_t loop_key = 0
#endif
                                  ) const {
        ConversationCache::Match out;
        for (const auto& e : entries_) {
            const auto m = conversation_image_prefix(e->key, ids, imgs, cvec
#ifdef STRATA_WITH_LOOP
                                                      , loop_key
#endif
                                                      );
            if (m.first > 0 && m.first >= out.tokens) out = {SIZE_MAX, m.first, m.second, e->serial};
        }
        return out;
    }

    // Capture must invoke write on the owning device, before leaving its device guard.
    template<class Capture>
    bool put(size_t parts, Capture capture, std::string& error) {
        if (!enabled() || !parts) { error = "direct SSD cache unavailable"; return false; }
        auto e = std::make_unique<Entry>();
        e->serial = ++serial_;
        for (size_t i = 0; i < parts; ++i) {
            bool done = false;
            auto write = [&](const SavedConversation& meta, const std::vector<SessionKvSource>& sources) {
                if (done || meta.live.ids.empty() || !meta.stage_images.empty()) {
                    error = "invalid direct SSD stage";
                    return false;
                }
                if (!i) {
                    e->key.live = key_of(meta.live);
                    e->key.cvec = meta.cvec;
#ifdef STRATA_WITH_LOOP
                    e->key.loop_key = meta.loop_key;
#endif
                    for (const auto& c : meta.checkpoints) e->key.checkpoints.push_back(key_of(c));
                } else if (!matches(meta, e->key)) {
                    error = "stage checkpoint mismatch";
                    return false;
                }
                e->files.push_back(space_.file_for(++file_));
                size_t written = 0;
                SessionWriteOptions opts;
                opts.min_free_bytes = floor_;
                opts.max_bytes = cap_ - e->bytes;
                opts.durable = false;  // no crash recovery for a process-local cache
                opts.progress = [](uint64_t, uint64_t) { progress_beat(); };
                if (!session_file_write(e->files.back().string(), meta, sources, identity(*e, i),
                                        written, error, opts)) return false;
                e->bytes += written;
                done = true;
                return true;
            };
            if (!capture(i, write) || !done) return false;
        }
        // No eviction until the whole entry and its list node exist.
        entries_.push_back(std::move(e));
        const Entry& fresh = *entries_.back();
        for (auto it = entries_.begin(); it != std::prev(entries_.end());) {
            const auto& old = (*it)->key;
            if (steering(old, fresh.key) && extended(old.live, fresh.key.live.ids, fresh.key.live.imgs)) {
                bytes_ -= (*it)->bytes;
                it = entries_.erase(it);
            } else ++it;
        }
        while (entries_.size() > slots_ || bytes_ > cap_ - fresh.bytes) {
            bytes_ -= entries_.front()->bytes;
            entries_.pop_front();
            ++evictions_;
        }
        bytes_ += fresh.bytes;
        return true;
    }

    // All parts are parsed, bounded and hashed before any device write.
    // The caller validates their target layouts, then consumes the serial.
    template<class Limits>
    bool load(uint64_t serial, size_t parts, Limits configure, SavedConversation& out, std::string& error) {
        const Entry* e = nullptr;
        for (const auto& item : entries_) if (item->serial == serial) e = item.get();
        if (!e || !parts || parts != e->files.size()) { error = "wrong stage count"; return false; }
        SavedConversation image;
        for (size_t i = 0; i < parts; ++i) {
            SessionReadLimits limits;
            if (!configure(i, limits)) return false;
            limits.max_file_bytes = std::min(limits.max_file_bytes, e->bytes);
            limits.max_tokens = std::min<uint64_t>(limits.max_tokens, e->key.live.ids.size());
            limits.max_checkpoints = std::min<uint64_t>(limits.max_checkpoints, e->key.checkpoints.size());
            limits.stream_kv = true;
            limits.progress = [](uint64_t, uint64_t) { progress_beat(); };
            auto& stage = i ? image.stage_images.emplace_back() : image;
            size_t bytes = 0;
            SessionStatus status;
            if (!session_file_read(e->files[i].string(), identity(*e, i), stage, bytes, error, limits, &status)) {
                // Retry a temporary memory refusal. A missing or unreadable part invalidates the entire entry.
                if (status.error != SessionError::memory) drop(serial);
                return false;
            }
            if (!matches(stage, e->key)) {
                error = "stage prefix mismatch";
                drop(serial);
                return false;
            }
            for (size_t j = 0; j < stage.checkpoints.size(); ++j) {
                stage.checkpoints[j].plan = e->key.checkpoints[j].plan;
                stage.checkpoints[j].pinned = e->key.checkpoints[j].pinned;
            }
        }
        out = std::move(image);
        return true;
    }
};

} // namespace strata::core
