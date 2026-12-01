#pragma once

#include "../core/action_protocol.h"

#include <algorithm>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vksplat::ago {

struct AsyncOptSlot {
    int index;
    ActionId submission_id;
    size_t ordinal;

    bool available(size_t train_slots) const noexcept {
        return index >= 0 && static_cast<size_t>(index) < train_slots;
    }
};

struct AsyncOptSlotOutcome {
    AsyncOptSlot slot;
    CompletionStatus status;
    std::string reason;
};

// Owned by the native optimizer worker's existing mutex. Tracked admissions
// reserve a result for every slot until the caller polls it.
class AsyncOptSlotQueue {
public:
    static constexpr size_t kMaxTrackedSlots = 4096;

    ActionId enqueue(const std::vector<int>& slots, size_t capacity, bool tracked) {
        if (failed_) {
            throw std::runtime_error("Async optimizer worker failed; stop and restart it before submitting slots");
        }
        ActionId submission_id = 0;
        if (tracked) {
            if (slots.empty()) {
                throw std::invalid_argument("A tracked optimizer submission requires at least one slot");
            }
            if (slots.size() > kMaxTrackedSlots - outstanding_) {
                throw std::runtime_error("Tracked optimizer outcome capacity exhausted; poll outstanding outcomes");
            }
            if (next_submission_id_ == 0) {
                throw std::overflow_error("Tracked optimizer submission IDs exhausted");
            }
            submission_id = next_submission_id_++;
            outstanding_ += slots.size();
        }

        const size_t limit = std::max<size_t>(1, capacity);
        for (size_t i = 0; i < slots.size(); ++i) {
            while (queue_.size() >= limit) {
                record(queue_.front(), CompletionStatus::CANCELLED, "queue_capacity");
                queue_.pop_front();
                ++dropped_slots_;
            }
            queue_.push_back({slots[i], submission_id, i});
        }
        return submission_id;
    }

    bool failed() const noexcept { return failed_; }
    void restart() noexcept { failed_ = false; }

    bool empty() const noexcept { return queue_.empty(); }
    size_t size() const noexcept { return queue_.size(); }
    uint64_t dropped_slots() const noexcept { return dropped_slots_; }

    AsyncOptSlot pop() {
        const auto slot = queue_.front();
        queue_.pop_front();
        return slot;
    }

    void cancel_pending(std::string_view reason = "worker_stopped") {
        while (!empty()) {
            record(queue_.front(), CompletionStatus::CANCELLED, reason);
            queue_.pop_front();
        }
    }

    bool record_batch(
        const std::vector<AsyncOptSlot>& batch, std::optional<size_t> train_slots, bool has_splats,
        bool settled, std::string_view error
    ) {
        bool tracked = false;
        bool batch_failed = false;
        for (const auto& slot : batch) {
            tracked = tracked || slot.submission_id != 0;
            if (train_slots && !slot.available(*train_slots)) {
                record(slot, CompletionStatus::REJECTED_STALE, "train_slot_unavailable");
            } else if (train_slots && !has_splats) {
                record(slot, CompletionStatus::CANCELLED, "empty_map");
            } else if (train_slots && settled) {
                record(slot, CompletionStatus::OK, "");
            } else {
                batch_failed = true;
                record(slot, CompletionStatus::FAILED_EXECUTION,
                       error.empty() ? std::string_view("native_batch_unconfirmed") : error);
            }
        }
        if (tracked && batch_failed) {
            failed_ = true;
            cancel_pending("worker_failed");
            return true;
        }
        return false;
    }

    std::vector<AsyncOptSlotOutcome> poll_outcomes() {
        outstanding_ -= outcomes_.size();
        return std::exchange(outcomes_, {});
    }

private:
    void record(const AsyncOptSlot& slot, CompletionStatus status, std::string_view reason) {
        if (slot.submission_id != 0) {
            outcomes_.push_back({slot, status, std::string(reason)});
        }
    }

    std::deque<AsyncOptSlot> queue_;
    std::vector<AsyncOptSlotOutcome> outcomes_;
    ActionId next_submission_id_ = 1;
    size_t outstanding_ = 0;
    uint64_t dropped_slots_ = 0;
    bool failed_ = false;
};

}  // namespace vksplat::ago
