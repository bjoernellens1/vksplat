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

    session.map_state = VkSplatSession::MapState::Failed;
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_BAD_STATE);
    assert(train == 2 && validation == 1);
    session.map_state = VkSplatSession::MapState::Empty;
}
