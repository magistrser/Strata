#pragma once

#include "strata/core/conversation_spill.hpp"
#include <charconv>
#include <iterator>
#include <map>
#include <list>
#include <memory>

namespace strata::core {

// Single serve thread. A switch writes one file per stage. Only prefix keys
// and block checksums stay in RAM. With persistence the index is published
// last, after all stages have been flushed, and removed first on eviction.
class DirectConversationCache {
public:
    struct Persistence {
        size_t stages;
        uint64_t tokens, checkpoints;
        // Automatic budgets use free space before this cache occupied it.
        std::optional<uint64_t> auto_free = std::nullopt;
        std::function<bool(uint64_t, std::string&)> admit = {};
    };
private:
    struct Entry {
        SessionDirectIndex index;
        uint64_t bytes = 0;
        bool keep = false;
        std::filesystem::path manifest;
        SavedConversation key;
        std::vector<std::filesystem::path> files;
        ~Entry() {
            if (keep) return;
            std::error_code ec;
            if (!manifest.empty()) std::filesystem::remove(manifest, ec);
            for (const auto& file : files) {
                std::filesystem::remove(file, ec);
            }
        }
    };
    SpillNamespace space_;
    std::list<std::unique_ptr<Entry>> entries_;
    SessionFileIdentity id_{};
    uint64_t cap_ = 0, floor_ = 0, bytes_ = 0, serial_ = 0;
    static constexpr uint64_t kMaxIndexBytes = uint64_t(256) << 20;
    size_t parts_ = 0;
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
        return {id_.model ^ e.index.serial, id_.config ^ uint64_t(i)};
    }
    std::filesystem::path stage_file(uint64_t serial, size_t i) const {
        return space_.dir() / ("conv-" + std::to_string(serial) + "-" + std::to_string(i) + ".session");
    }
    std::filesystem::path index_file(uint64_t serial) const {
        return space_.dir() / ("conv-" + std::to_string(serial) + ".index");
    }
    void trim(uint64_t reserved) {
        while (entries_.size() > slots_ || bytes_ > cap_ - reserved) {
            bytes_ -= entries_.front()->bytes;
            entries_.front()->keep = false;
            entries_.pop_front();
            ++evictions_;
        }
    }
    void insert(std::unique_ptr<Entry> e) {
        entries_.push_back(std::move(e));
        Entry& fresh = *entries_.back();
        fresh.keep = persistent();
        for (auto it = entries_.begin(); it != std::prev(entries_.end());) {
            const auto& old = (*it)->key;
            if (steering(old, fresh.key) && extended(old.live, fresh.key.live.ids, fresh.key.live.imgs)) {
                bytes_ -= (*it)->bytes;
                (*it)->keep = false;
                it = entries_.erase(it);
            } else ++it;
        }
        trim(fresh.bytes);
        bytes_ += fresh.bytes;
    }
    // Only collect our own exact names in the locked namespace. Discard
    // incomplete groups and temporary files left by an interrupted publish.
    struct Group {
        std::filesystem::path manifest;
        std::map<size_t, std::filesystem::path> stages;
    };
    void collect(const std::filesystem::path& path, std::map<uint64_t, Group>& groups) {
        const auto leaf = path.filename().string();
        std::string_view name = leaf;
        const bool temp = name.starts_with(".conv-") && name.ends_with(".tmp") && name.size() > 22;
        if (temp) {
            name.remove_suffix(4);
            if (name[name.size() - 17] != '.' ||
                name.substr(name.size() - 16).find_first_not_of("0123456789abcdef") != name.npos) return;
            name.remove_suffix(17);
            name.remove_prefix(1);
        }
        if (!name.starts_with("conv-")) return;
        uint64_t serial = 0;
        const char* end = name.data() + name.size();
        const auto r = std::from_chars(name.data() + 5, end, serial);
        if (r.ec != std::errc{} || !serial || serial == UINT64_MAX) return;
        size_t i = 0;
        const bool index = name == index_file(serial).filename().string();
        if (!index && (r.ptr == end || *r.ptr != '-' || std::from_chars(r.ptr + 1, end, i).ec != std::errc{} ||
                       name != stage_file(serial, i).filename().string())) return;
        if (temp) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        } else if (index) groups[serial].manifest = path;
        else groups[serial].stages.emplace(i, path);
    }
    bool adopt(const Persistence& settings, std::string& error) {
        std::map<uint64_t, Group> groups;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(space_.dir(), ec), end; !ec && it != end; it.increment(ec)) {
            const auto type = it->symlink_status(ec);
            if (ec) break;
            if (std::filesystem::is_regular_file(type)) collect(it->path(), groups);
        }
        if (ec) { error = "cannot list direct SSD cache: " + ec.message(); return false; }
        for (auto& [serial, group] : groups) {
            progress_beat();
            auto e = std::make_unique<Entry>();
            e->keep = true;  // leave the original intact on an allocation or transient I/O failure
            e->index.serial = serial;
            e->manifest = group.manifest;
            for (const auto& stage : group.stages) e->files.push_back(stage.second);
            serial_ = serial;
            if (e->manifest.empty() || e->files.size() != parts_ || group.stages.rbegin()->first != parts_ - 1) {
                e->keep = false;
                continue;
            }
            SessionReadLimits limits;
            limits.max_tokens = settings.tokens;
            limits.max_checkpoints = settings.checkpoints;
            limits.admit = settings.admit;
            limits.max_file_bytes = std::min(cap_, kMaxIndexBytes);
            limits.max_state_bytes.fill(0);
            limits.max_kv_layers = 0;
            e->index.stages.resize(parts_);
            limits.index = &e->index;
            size_t bytes = 0;
            SessionStatus status;
            std::string why;
            if (!session_file_read(e->manifest.string(), id_, e->key, bytes, why, limits, &status)) {
                if (status.error != SessionError::invalid) { error = why; return false; }
                e->keep = false;
                continue;
            }
            e->bytes = bytes;
            for (size_t i = 0; i < parts_; ++i) {
                const auto n = std::filesystem::file_size(e->files[i], ec);
                if (ec) { error = "cannot stat direct SSD stage: " + ec.message(); return false; }
                if (n != e->index.stages[i].bytes || n > cap_ - e->bytes) { e->keep = false; break; }
                e->bytes += n;
            }
            if (e->key.live.ids.empty()) e->keep = false;
            if (e->keep) insert(std::move(e));
        }
        return true;
    }
public:
    bool open(const std::filesystem::path& root, SessionFileIdentity id, size_t slots,
              uint64_t cap, uint64_t floor, std::string& error, std::optional<Persistence> persist = std::nullopt) {
        if (enabled() || root.empty() || !slots || !cap || (persist && !persist->stages)) {
            error = "invalid direct cache settings";
            return false;
        }
        if (!space_.open(root / "direct-v2", error, nullptr, persist ? &id.model : nullptr)) return false;
        id_ = id;
        slots_ = slots;
        cap_ = cap;
        floor_ = floor;
        if (!persist) return true;
        parts_ = persist->stages;
        auto failed_open = [&] {
            // Keep committed files on disk while releasing the lock and any partially loaded keys.
            entries_.clear();
            bytes_ = serial_ = 0;
            evictions_ = 0;
            space_.close();
            return false;
        };
        if (persistent()) {
            try {
                if (!adopt(*persist, error)) return failed_open();
            } catch (const std::bad_alloc&) {
                error = "not enough memory for direct SSD index";
                return failed_open();
            }
        }
        if (persist->auto_free) {
            const uint64_t available = std::min(*persist->auto_free, UINT64_MAX - bytes_) + bytes_;
            cap_ = std::min(cap_, spill_default_budget(available, floor_));
            if (!cap_) { error = "the disk is full"; return failed_open(); }
            trim(0);
        }
        return true;
    }
    uint64_t cap() const { return cap_; }
    bool persistent() const { return space_.persistent(); }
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
        for (auto& e : entries_) e->keep = false;
        entries_.clear();
        bytes_ = 0;
        return n;
    }
    void drop(uint64_t serial) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if ((*it)->index.serial != serial) continue;
            bytes_ -= (*it)->bytes;
            (*it)->keep = false;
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
            if (m.first > 0 && m.first >= out.tokens) out = {SIZE_MAX, m.first, m.second, e->index.serial};
        }
        return out;
    }

    // Capture must invoke write on the owning device, before leaving its device guard.
    template<class Capture>
    bool put(size_t parts, Capture capture, std::string& error) {
        if (!enabled() || !parts || (persistent() && parts != parts_) || serial_ >= UINT64_MAX - 1) {
            error = "direct SSD cache unavailable";
            return false;
        }
        auto e = std::make_unique<Entry>();
        e->index.serial = ++serial_;
        e->index.stages.resize(parts);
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
                e->files.push_back(stage_file(e->index.serial, i));
                size_t written = 0;
                SessionWriteOptions opts;
                opts.min_free_bytes = floor_;
                opts.max_bytes = cap_ - e->bytes;
                opts.durable = persistent();
                opts.blocks = &e->index.stages[i];
                opts.progress = [](uint64_t, uint64_t) { progress_beat(); };
                if (!session_file_write(e->files.back().string(), meta, sources, identity(*e, i),
                                        written, error, opts)) return false;
                e->bytes += written;
                done = true;
                return true;
            };
            if (!capture(i, write) || !done) return false;
        }
        if (persistent()) {
            e->manifest = index_file(e->index.serial);
            SessionWriteOptions opts;
            opts.index = &e->index;
            opts.min_free_bytes = floor_;
            opts.max_bytes = std::min(kMaxIndexBytes, cap_ - e->bytes);
            size_t written = 0;
            if (!session_file_write(e->manifest.string(), e->key, id_, written, error, opts)) return false;
            e->bytes += written;
        }
        // No eviction until the whole entry and its list node exist.
        insert(std::move(e));
        return true;
    }

    // Validate all stage metadata before touching devices. K/V blocks are
    // checked immediately before their first transfer, using the saved hashes.
    template<class Limits>
    bool load(uint64_t serial, size_t parts, Limits configure, SavedConversation& out, std::string& error,
              std::shared_ptr<SessionStreamStatus> io = {}) {
        const Entry* e = nullptr;
        for (const auto& item : entries_) if (item->index.serial == serial) e = item.get();
        if (!e || !parts || parts != e->files.size()) { error = "wrong stage count"; return false; }
        SavedConversation image;
        for (size_t i = 0; i < parts; ++i) {
            SessionReadLimits limits;
            if (!configure(i, limits)) return false;
            limits.max_file_bytes = std::min(limits.max_file_bytes, e->bytes);
            limits.max_tokens = std::min<uint64_t>(limits.max_tokens, e->key.live.ids.size());
            limits.max_checkpoints = std::min<uint64_t>(limits.max_checkpoints, e->key.checkpoints.size());
            limits.stream_kv = true;
            limits.blocks = &e->index.stages[i];
            limits.stream_status = io;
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
