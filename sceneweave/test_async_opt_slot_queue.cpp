#include "ago/runtime/async_opt_slot_queue.h"

#include <cassert>
#include <stdexcept>
#include <vector>

using namespace vksplat::ago;

int main() {
    AsyncOptSlotQueue queue;

    // Legacy slots and tracked slots share the same FIFO and eviction policy.
    assert(queue.enqueue({7}, 4, false) == 0);
    const auto first = queue.enqueue({2, 2, 1}, 4, true);
    const auto second = queue.enqueue({3, 0}, 4, true);
    assert(first > 0 && second > first);
    assert(queue.dropped_slots() == 2);
    auto outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 1);
    assert(outcomes[0].slot.submission_id == first);
    assert(outcomes[0].slot.ordinal == 0);
    assert(outcomes[0].slot.index == 2);
    assert(outcomes[0].status == CompletionStatus::CANCELLED);
    assert(outcomes[0].reason == "queue_capacity");

    auto batch = std::vector<AsyncOptSlot>{queue.pop(), queue.pop(), queue.pop()};
    assert(batch[0].submission_id == first && batch[0].ordinal == 1 && batch[0].index == 2);
    assert(batch[1].submission_id == first && batch[1].ordinal == 2 && batch[1].index == 1);
    assert(batch[2].submission_id == second && batch[2].ordinal == 0 && batch[2].index == 3);

    // Stopping cancels queued work only. The worker's batch retains its own outcome.
    queue.cancel_pending();
    queue.record_batch(batch, 3, true, true, "");
    outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 4 && queue.empty());
    assert(outcomes[0].slot.submission_id == second && outcomes[0].slot.ordinal == 1);
    assert(outcomes[0].status == CompletionStatus::CANCELLED && outcomes[0].reason == "worker_stopped");
    assert(outcomes[1].status == CompletionStatus::OK && outcomes[1].slot.ordinal == 1);
    assert(outcomes[2].status == CompletionStatus::OK && outcomes[2].slot.ordinal == 2);
    assert(outcomes[3].status == CompletionStatus::REJECTED_STALE);
    assert(outcomes[3].reason == "train_slot_unavailable");
    assert(queue.poll_outcomes().empty());

    // A native batch error cannot produce any completed slots, even if some may
    // have been submitted before the exception. Stale slots remain distinguishable.
    const auto third = queue.enqueue({0, -1}, 4, true);
    batch = {queue.pop(), queue.pop()};
    const auto tail = queue.enqueue({1, 1}, 4, true);
    queue.enqueue({2}, 4, false);
    queue.record_batch(batch, 3, true, false, "device refused batch");
    assert(queue.empty());  // flush can settle without dispatching the pending tail
    outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 4);
    assert(outcomes[0].slot.submission_id == third);
    assert(outcomes[0].status == CompletionStatus::FAILED_EXECUTION);
    assert(outcomes[0].reason == "device refused batch");
    assert(outcomes[1].status == CompletionStatus::REJECTED_STALE);
    for (size_t i = 0; i < 2; ++i) {
        const auto& outcome = outcomes[i + 2];
        assert(outcome.slot.submission_id == tail && outcome.slot.ordinal == i);
        assert(outcome.status == CompletionStatus::CANCELLED && outcome.reason == "worker_failed");
    }
    for (bool tracked : {false, true}) {
        bool rejected = false;
        try {
            queue.enqueue({0}, 4, tracked);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        assert(rejected);
    }

    queue.restart();
    const auto fourth = queue.enqueue({0}, 4, true);
    assert(fourth > tail);
    queue.record_batch({queue.pop()}, 3, false, false, "");
    outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 1 && outcomes[0].slot.submission_id == fourth);
    assert(outcomes[0].status == CompletionStatus::CANCELLED && outcomes[0].reason == "empty_map");

    // Outcome backpressure is explicit and applies only to tracked submissions.
    queue.enqueue(std::vector<int>(AsyncOptSlotQueue::kMaxTrackedSlots, 0), 1, true);
    bool rejected = false;
    try {
        queue.enqueue({1}, 1, true);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected);
    assert(queue.enqueue({2}, 1, false) == 0);
    assert(queue.pop().index == 2);
    assert(queue.poll_outcomes().size() == AsyncOptSlotQueue::kMaxTrackedSlots);
    assert(queue.enqueue({1}, 1, true) > fourth);
    const auto no_fence_tail = queue.enqueue({0}, 2, true);
    queue.record_batch({queue.pop()}, 3, true, false, "");
    assert(queue.failed() && queue.empty());
    outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 2);
    assert(outcomes[0].reason == "native_batch_unconfirmed");
    assert(outcomes[1].slot.submission_id == no_fence_tail && outcomes[1].reason == "worker_failed");

    // A mixed batch's failed legacy dispatch also fences the worker, even if
    // the tracked slot in the same batch was independently proven unavailable.
    queue.restart();
    queue.enqueue({1}, 4, false);
    const auto mixed = queue.enqueue({5, 0}, 4, true);
    queue.record_batch({queue.pop(), queue.pop()}, 3, true, false, "device refused batch");
    assert(queue.failed() && queue.empty());
    outcomes = queue.poll_outcomes();
    assert(outcomes.size() == 2 && outcomes[0].slot.submission_id == mixed);
    assert(outcomes[0].status == CompletionStatus::REJECTED_STALE);
    assert(outcomes[1].status == CompletionStatus::CANCELLED);

    queue.restart();
    queue.enqueue({0, 0}, 4, false);
    queue.record_batch({queue.pop()}, 3, true, true, "");
    assert(!queue.failed() && queue.size() == 1 && queue.poll_outcomes().empty());
}
