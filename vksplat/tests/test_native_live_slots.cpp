#undef NDEBUG

// Exercise the installed entry point with a private host-only ownership fixture.
#include "../src/native_session.cpp"

#include <cassert>

int main() {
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
