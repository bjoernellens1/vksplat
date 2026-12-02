#undef NDEBUG

// Exercise the native entry points with a private host-only ownership fixture.
#include <cassert>

namespace {
void checkMode1ProtectedGroupPlanning() {
    const std::vector<uint64_t> uids{1, 2, 3, 4};
    const std::vector<int32_t> current{-1, 3, 3, 3};
    VkSplatMode1ProtectedGroupRowV1 rows[]{{3, 2, 0}, {2, 1, 0}};
    auto plan = planMode1ProtectedGroups(rows, 2, uids, current);
    assert(plan && plan->groups == (std::vector<int32_t>{-1, 1, 2, 3}));
    assert(plan->states == (std::array<uint32_t, 4>{0, 1, 2, 0}));
    plan = planMode1ProtectedGroups(rows, 1, uids, current);
    assert(plan && plan->states == (std::array<uint32_t, 4>{0, 0, 2, 0}));
    rows[1].uid = 3;
    assert(!planMode1ProtectedGroups(rows, 2, uids, current));
    rows[1].uid = 5;
    assert(!planMode1ProtectedGroups(rows, 2, uids, current));
    rows[1].uid = 1;
    assert(!planMode1ProtectedGroups(rows, 2, uids, current));
    rows[1] = {2, 3, 0};
    assert(!planMode1ProtectedGroups(rows, 2, uids, current));
    rows[1] = {2, 1, 1};
    assert(!planMode1ProtectedGroups(rows, 2, uids, current));
}

void checkMode1ProtectedOptimizerMap() {
    VulkanGSPipelineBuffers map{};
    map.num_splats = 4;
    map.group_state.assign({0, 1, 2, 0});
    const std::vector<int32_t> groups{-1, 1, 2, 3};
    assert(supportsMode1ProtectedOptimizerMap(map, groups, 1, 3));
    assert(!supportsMode1ProtectedOptimizerMap(map, groups, 1, 1));
    assert(!supportsMode1ProtectedOptimizerMap(map, {-1, 1, 3, 3}, 1, 3));
    assert(!supportsMode1ProtectedOptimizerMap(map, {3, 1, 2, 3}, 1, 3));
    assert(!supportsMode1ProtectedOptimizerMap(map, {-1, 1, 2, 4}, 1, 3));
    map.group_state[2] = 4;
    assert(!supportsMode1ProtectedOptimizerMap(map, groups, 1, 3));
    map.group_state[2] = 0;
    assert(supportsMode1ProtectedOptimizerMap(map, {-1, 1, 3, 3}, 1, 1));
}

void checkSpeculativeBoundaries(VkSplatSession& session) {
    const auto generation = session.training.trainer.get_map_generation();
    float adam_xyz[6]{1}, adam_sh_first[1536]{2}, adam_sh_second[1536]{3};
    float adam_rotations[8]{4}, adam_scales_opacity[8]{5};
    const VkSplatMeasuredAdamOutputV1 adam{1, 1536, adam_xyz, adam_sh_first, adam_sh_second,
        adam_rotations, adam_scales_opacity};
    assert(vksplat_session_read_speculative_adam_at_boundary_v1(&session, generation + 1, 1, &adam) ==
           VKSPLAT_SESSION_STALE_GENERATION);
    assert(vksplat_session_read_speculative_adam_at_boundary_v1(&session, generation, 0, &adam) ==
           VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    {
        VulkanGSPipeline::ScopedStrictResults strict(session.training.trainer, true);
        session.optimizer.committed_step = 0;
        assert(vksplat_session_read_speculative_adam_at_boundary_v1(&session, generation, 0, &adam) ==
               VKSPLAT_SESSION_BAD_STATE);
        session.optimizer.committed_step = 1;
    }
    const float xyz[3] = {0, 0, 0}, sh[48] = {0}, wxyz[4] = {1, 0, 0, 0};
    const float scales[3] = {0.1f, 0.1f, 0.1f}, opacity[1] = {0.35f};
    VkSplatSpeculativeAppendV1 append{generation + 1, 1, 1, 0, xyz, 3, sh, 48, wxyz, 4, scales, 3, opacity, 1};
    VkSplatSpeculativeAppendReceiptV1 appended{};
    appended.generation_after = 99;
    uint64_t uid = 77;
    assert(vksplat_session_append_speculative_zero_step_v1(&session, &append, &uid, 1, &appended) ==
           VKSPLAT_SESSION_STALE_GENERATION);
    append.expected_generation = generation;
    append.expected_optimizer_step = 0;
    assert(vksplat_session_append_speculative_zero_step_v1(&session, &append, &uid, 1, &appended) ==
           VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    assert(appended.generation_after == 99 && uid == 77);

    VkSplatC7bTargetV1 target{generation + 1, 17, 1, 1000};
    VkSplatC7bOpacityReceiptV1 preimage{};
    preimage.uid = 99;
    assert(vksplat_session_read_c7b_opacity_v1(&session, &target, &preimage) == VKSPLAT_SESSION_STALE_GENERATION);
    target.expected_generation = generation;
    target.expected_optimizer_step = 0;
    VkSplatC7bEditReceiptV1 edit_receipt{};
    edit_receipt.committed_uid = 99;
    VkSplatC7bEditV1 edit{target, 1051931443, 0};
    assert(vksplat_session_apply_c7b_v1(&session, &edit, &edit_receipt) == VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    edit.target.expected_optimizer_step = 1;
    assert(vksplat_session_apply_c7b_v1(&session, &edit, &edit_receipt) == VKSPLAT_SESSION_BAD_STATE);

    session.speculative_groups = {{17, 21}, {23, 24}};
    assert(ownsSpeculativeUid(session, target));
    target.uid = 16;
    assert(!ownsSpeculativeUid(session, target));
    target.uid = 22;
    assert(!ownsSpeculativeUid(session, target));
    target.uid = 23;
    assert(!ownsSpeculativeUid(session, target));
    target.expected_group = 1001;
    assert(ownsSpeculativeUid(session, target));
    assert(reachesC7bFloor(1051931443) && reachesC7bFloor(1060320051));
    assert(!reachesC7bFloor(953267991) && !reachesC7bFloor(1065353216));
    assert(!reachesC7bFloor(0x7fc00000));

    const VkSplatMeasuredOptimizeV1 measured{generation, 1, 2, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    VkSplatMeasuredOptimizeReceiptV1 denied{};
    denied.optimizer_step = 99;
    assert(vksplat_session_optimize_measured_v1(&session, &measured, &denied) == VKSPLAT_SESSION_BAD_STATE);
    const VkSplatTrainSlotOptimizeV1 slot{generation, 1, 1, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    assert(vksplat_session_optimize_train_slot_v1(&session, &slot, &denied) == VKSPLAT_SESSION_BAD_STATE);
    assert(denied.optimizer_step == 99);
    session.speculative_groups.clear();

    session.map_state = VkSplatSession::MapState::Failed;
    assert(vksplat_session_apply_c7b_v1(&session, &edit, &edit_receipt) == VKSPLAT_SESSION_OPTIMIZER_QUARANTINED);
    assert(vksplat_session_read_speculative_adam_at_boundary_v1(&session, generation, 1, &adam) ==
           VKSPLAT_SESSION_OPTIMIZER_QUARANTINED);
    assert(adam_xyz[0] == 1 && adam_sh_first[0] == 2 && adam_sh_second[0] == 3 &&
           adam_rotations[0] == 4 && adam_scales_opacity[0] == 5);
    assert(edit_receipt.committed_uid == 99 && preimage.uid == 99);
    session.map_state = VkSplatSession::MapState::Seeded;
    assert(session.training.trainer.get_map_generation() == generation && session.optimizer.committed_step == 1);
}

void checkSpeculativeAdamOwnership() {
    VkSplatSession session;
    session.muted_seed_splats = 1;
    session.speculative_groups = {{3, 4}, {6, 6}};
    const std::vector<uint64_t> uids{1, 2, 3, 4, 5, 6};
    const std::vector<int32_t> groups{-1, 3, 1000, 1000, 3, 1001};
    assert(matchesSpeculativeRows(session, uids, groups));
    assert(!matchesSpeculativeRows(session, uids, {-1, 3, 1000, 1000, 3}));
    assert(!matchesSpeculativeRows(session, {1, 2, 3, 4, 4, 6}, groups));
    assert(!matchesSpeculativeRows(session, uids, {-1, 3, 1000, 1000, 1001, 1001}));
    assert(!matchesSpeculativeRows(session, uids, {-1, 3, 1000, 3, 3, 1001}));
    session.speculative_groups[1] = {4, 6};
    assert(!matchesSpeculativeRows(session, uids, groups));
    session.speculative_groups[0] = {1, 4};
    assert(!matchesSpeculativeRows(session, uids, groups));
}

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
    checkMode1ProtectedGroupPlanning();
    checkMode1ProtectedOptimizerMap();
    checkCheckpointRestoreWork();
    checkSpeculativeAdamOwnership();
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
    checkSpeculativeBoundaries(session);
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

    session.optimizer.committed_step = 0;
    const VkSplatMode1ProtectedGroupRowV1 row{2, 1, 0};
    VkSplatMode1ProtectedGroupsV1 protection{2, 0, 0, 1, &row};
    VkSplatMode1ProtectedGroupsReceiptV1 receipt{};
    receipt.map_generation_after = 99;
    session.muted_seed_splats = 1;
    assert(vksplat_session_set_mode1_protected_groups_v1(&session, &protection, &receipt) ==
           VKSPLAT_SESSION_STALE_GENERATION);
    protection.expected_generation = 1;
    protection.expected_optimizer_step = 1;
    assert(vksplat_session_set_mode1_protected_groups_v1(&session, &protection, &receipt) ==
           VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    assert(receipt.map_generation_after == 99 && session.training.trainer.get_map_generation() == 1);

    session.mode1_freeze_flags = 3;
    VkSplatMeasuredCheckpointInfoV1 checkpoint{};
    checkpoint.map_generation = 99;
    assert(vksplat_session_checkpoint_info_v1(&session, 1, 1, &checkpoint) == VKSPLAT_SESSION_BAD_STATE);
    assert(checkpoint.map_generation == 99);
    VkSplatMeasuredOptimizeReceiptV1 optimization{};
    optimization.queue_submissions = 99;
    for (uint32_t mode : {VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT, VKSPLAT_MEASURED_OPTIMIZER_EXTENDED_WINDOWED,
                          VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED}) {
        const VkSplatTrainSlotOptimizeV1 denied{1, 0, 0, mode};
        assert(vksplat_session_optimize_train_slot_v1(&session, &denied, &optimization) == VKSPLAT_SESSION_BAD_STATE);
    }
    const VkSplatMeasuredOptimizeV1 legacy{1, 0, 1, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    assert(vksplat_session_optimize_measured_v1(&session, &legacy, &optimization) == VKSPLAT_SESSION_BAD_STATE);
    VkSplatTrainSlotOptimizeV1 windowed{2, 0, 0, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    assert(vksplat_session_optimize_train_slot_v1(&session, &windowed, &optimization) ==
           VKSPLAT_SESSION_STALE_GENERATION);
    windowed.expected_generation = 1;
    windowed.expected_optimizer_step = 1;
    assert(vksplat_session_optimize_train_slot_v1(&session, &windowed, &optimization) ==
           VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    windowed.expected_optimizer_step = 0;
    assert(vksplat_session_optimize_train_slot_v1(&session, &windowed, &optimization) == VKSPLAT_SESSION_BAD_STATE);
    assert(optimization.queue_submissions == 99);
    objective.step.train_slot = 0;
    objective.step.expected_optimizer_step = 0;
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_BAD_STATE);
    assert(std::memcmp(&pending, sentinel.data(), sizeof(pending)) == 0);

    session.map_state = VkSplatSession::MapState::Failed;
    assert(vksplat_session_set_mode1_protected_groups_v1(&session, &protection, &receipt) ==
           VKSPLAT_SESSION_OPTIMIZER_QUARANTINED);
    assert(receipt.map_generation_after == 99);
    assert(vksplat_session_get_live_slots_v1(&session, &train, &validation) == VKSPLAT_SESSION_BAD_STATE);
    assert(train == 2 && validation == 1);
    objective.step.train_slot = 0;
    assert(vksplat_session_optimize_train_slot_depth_v1(&session, &objective, &pending) ==
           VKSPLAT_SESSION_OPTIMIZER_QUARANTINED);
    assert(std::memcmp(&pending, sentinel.data(), sizeof(pending)) == 0);
    session.map_state = VkSplatSession::MapState::Empty;
}
