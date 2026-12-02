#undef NDEBUG

// Exercise the native entry points with a private host-only ownership fixture.
#include <cassert>

namespace {
void checkCheckpointRestoreWork() {
    PerfTimer::WorkCounters before{};
    before.fence_waits_total = 25;
    before.forward_passes = 3;
    before.backward_dispatches = 9;
    auto after = before;
    after.fence_waits_total += 15;
    const auto work = checkpointRestoreWork(before, after, 15);
    assert(work.queue_submissions == 15 && work.fence_waits == 15);
    assert(work.forward_passes == 0 && work.backward_dispatches == 0);

    const auto expectRefusal = [&](PerfTimer::WorkCounters result, uint64_t submissions) {
        try {
            checkpointRestoreWork(before, result, submissions);
            assert(false);
        } catch (const std::runtime_error&) {}
    };
    expectRefusal(before, 0);
    expectRefusal(after, 14);
    auto extra_work = after;
    ++extra_work.forward_passes;
    expectRefusal(extra_work, 15);
    extra_work = after;
    ++extra_work.backward_dispatches;
    expectRefusal(extra_work, 15);
}
}  // namespace

int main() {
    checkCheckpointRestoreWork();
    VkSplatSession session;
    uint64_t train = 17, validation = 19;
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_BAD_STATE);
    assert(train == 17 && validation == 19);
    assert(session.vulkan_lease.acquire());
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_OK);
    assert(train == 0 && validation == 0);

    // Empty synthetic slots exercise trainer membership without any device allocation.
    auto& trainer = session.training.trainer;
    trainer.async_frame_upload = false;
    const uint8_t rgba = 0;
    const float pose[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    trainer.append_train_image_from_memory("first", &rgba, 0, 0, 1, 1, 0, 0, pose, nullptr);
    trainer.append_train_image_from_memory("second", &rgba, 0, 0, 1, 1, 0, 0, pose, nullptr);
    trainer.append_val_image_from_memory("seed", &rgba, 0, 0, 1, 1, 0, 0, pose);
    session.map_state = VkSplatSession::MapState::Seeded;
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_OK);
    assert(train == 2 && validation == 1);
    VkSplatDeviceInfoV1 initial{};
    assert(vksplat_session_get_device_info_v1(&session, &initial) == VKSPLAT_SESSION_OK);
    assert(initial.train_slots == 0 && initial.validation_slots == 0);

    session.muted_seed_splats = 16;
    session.optimizer.committed_step = 1;
    const auto generation = trainer.get_map_generation();
    VkSplatTrainSlotDepthOptimizeV1 objective{{generation + 1, 0, 1, 0}, 0.5f, 0.15f};
    VkSplatTrainSlotDepthOptimizeReceiptV1 pending;
    std::memset(&pending, 0xab, sizeof(pending));
    std::array<uint8_t, sizeof(pending)> sentinel{};
    std::memcpy(sentinel.data(), &pending, sizeof(pending));
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_STALE_GENERATION);
    objective.step.expected_generation = generation;
    objective.step.expected_optimizer_step = 0;
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    objective.step.expected_optimizer_step = 1;
    objective.step.train_slot = 2;
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_BAD_STATE);
    assert(std::memcmp(&pending, sentinel.data(), sizeof(pending)) == 0);
    assert(trainer.get_map_generation() == generation && session.optimizer.committed_step == 1);
    assert(trainer.get_depth_loss_weight() == 0.0f && trainer.get_depth_huber_delta() == 0.15f);

    session.map_state = VkSplatSession::MapState::Failed;
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_BAD_STATE);
    assert(train == 2 && validation == 1);
    objective.step.train_slot = 0;
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_OPTIMIZER_QUARANTINED);
    assert(std::memcmp(&pending, sentinel.data(), sizeof(pending)) == 0);
    session.map_state = VkSplatSession::MapState::Empty;
}
