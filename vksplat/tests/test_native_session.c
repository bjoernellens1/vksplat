#include "vksplat_session.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

static int32_t checkpoint_write(void *context, const uint8_t *bytes, uint64_t count) {
    (void)bytes;
    (void)count;
    ++*(unsigned *)context;
    return 1;
}

static int32_t checkpoint_read(void *context, uint64_t offset, uint8_t *bytes, uint64_t count) {
    (void)offset;
    (void)bytes;
    (void)count;
    ++*(unsigned *)context;
    return 1;
}

static int32_t checkpoint_verify_slot(void *context, uint64_t slot, const char *id, uint32_t length) {
    (void)slot;
    (void)id;
    (void)length;
    ++*(unsigned *)context;
    return 1;
}

static int32_t checkpoint_verify_packed_slot(void *context, uint64_t slot, const char *id, uint32_t length,
                                            uint32_t width, uint32_t height,
                                            uint32_t depth_width, uint32_t depth_height) {
    (void)width;
    (void)height;
    (void)depth_width;
    (void)depth_height;
    return checkpoint_verify_slot(context, slot, id, length);
}

static int check_checkpoint_refusal(VkSplatSession *session) {
    _Static_assert(sizeof(VkSplatMeasuredCheckpointInfoV1) == 176, "Unexpected checkpoint C layout");
    VkSplatMeasuredCheckpointInfoV1 output;
    memset(&output, 0x5a, sizeof(output));
    unsigned char before[sizeof(output)];
    memcpy(before, &output, sizeof(output));
    const VkSplatMeasuredCheckpointInfoV1 expected = {0};
    _Static_assert(sizeof(VkSplatMeasuredCheckpointWorkV1) == 32, "Unexpected checkpoint work C layout");
    VkSplatMeasuredCheckpointWorkV1 work = {17, 19, 23, 29};
    const VkSplatMeasuredCheckpointWorkV1 work_before = work;
    unsigned calls = 0;
    CHECK(vksplat_session_checkpoint_info_v1(NULL, 1, 1, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_checkpoint_info_v1(session, 0, 1, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_checkpoint_info_v1(session, 1, 0, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_checkpoint_info_v1(session, 1, 1, &output) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_write_checkpoint_v1(session, 1, 1, NULL, &calls) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_write_checkpoint_v1(session, 1, 1, checkpoint_write, &calls) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_validate_checkpoint_v1(1, NULL, checkpoint_verify_slot, &calls, &output) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_validate_checkpoint_v1(1, checkpoint_read, NULL, &calls, &output) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_validate_checkpoint_v1(1, checkpoint_read, checkpoint_verify_slot, &calls, NULL) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v2(session, 1, NULL, checkpoint_verify_slot, &calls, &expected, &output) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v2(session, 1, checkpoint_read, NULL, &calls, &expected, &output) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v2(session, 0, checkpoint_read, checkpoint_verify_slot, &calls,
                                               &expected, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v2(session, 1, checkpoint_read, checkpoint_verify_slot, &calls,
                                               NULL, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v2(session, 1, checkpoint_read, checkpoint_verify_slot, &calls,
                                               &expected, &output) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_restore_checkpoint_v3(session, 1, checkpoint_read, checkpoint_verify_slot, &calls,
                                               &expected, &output, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v3(session, 1, checkpoint_read, checkpoint_verify_slot, &calls,
                                               &expected, &output, (void*)&output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_checkpoint_v3(session, 1, checkpoint_read, checkpoint_verify_slot, &calls,
                                               &expected, &output, &work) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(calls == 0 && memcmp(&work, &work_before, sizeof(work)) == 0);
    CHECK(vksplat_session_validate_checkpoint_v1(1, checkpoint_read, checkpoint_verify_slot, &calls, &output) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_packed_checkpoint_info_v1(NULL, 1, 1, &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_packed_checkpoint_info_v1(session, 1, 1, &output) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_write_packed_checkpoint_v1(session, 1, 1, checkpoint_write, &calls) ==
          VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_validate_packed_checkpoint_v1(1, checkpoint_read, checkpoint_verify_packed_slot, &calls,
                                                        &output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_packed_checkpoint_v1(session, 1, checkpoint_read, checkpoint_verify_packed_slot,
                    &calls, &expected, &output, (void*)&output) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_restore_packed_checkpoint_v1(session, 1, checkpoint_read, checkpoint_verify_packed_slot,
                    &calls, &expected, &output, &work) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(memcmp(&work, &work_before, sizeof(work)) == 0);
    CHECK(calls == 0 && memcmp(before, &output, sizeof(output)) == 0);
    return 0;
}

static int check_speculative_refusals(VkSplatSession *session) {
    _Static_assert(sizeof(VkSplatSpeculativeAppendV1) == 104, "Unexpected speculative append layout");
    _Static_assert(sizeof(VkSplatSpeculativeAppendReceiptV1) == 72, "Unexpected speculative receipt layout");
    _Static_assert(sizeof(VkSplatC7bTargetV1) == 24, "Unexpected C7b target layout");
    _Static_assert(sizeof(VkSplatC7bOpacityReceiptV1) == 40, "Unexpected C7b opacity layout");
    _Static_assert(sizeof(VkSplatC7bEditV1) == 32, "Unexpected C7b edit layout");
    _Static_assert(sizeof(VkSplatC7bEditReceiptV1) == 72, "Unexpected C7b edit receipt layout");
    const float xyz[3] = {0, 0, 0}, sh[48] = {0}, wxyz[4] = {1, 0, 0, 0};
    const float scales[3] = {0.1f, 0.1f, 0.1f}, opacity[1] = {0.35f};
    const VkSplatSpeculativeAppendV1 append = {1, 1, 0, 0, xyz, 3, sh, 48, wxyz, 4, scales, 3, opacity, 1};
    VkSplatSpeculativeAppendReceiptV1 appended = {.generation_after = 99};
    uint64_t uid = 77;
    CHECK(vksplat_session_append_speculative_zero_step_v1(session, &append, &uid, 1, &appended) ==
          VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_append_speculative_zero_step_v1(session, &append, &uid, 0, &appended) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_append_speculative_zero_step_v1(session, &append, &appended.first_uid, 1, &appended) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(uid == 77 && appended.generation_after == 99);
    const VkSplatC7bTargetV1 target = {1, 17, 0, 1000};
    VkSplatC7bOpacityReceiptV1 preimage = {.opacity_bits = 99};
    CHECK(vksplat_session_read_c7b_opacity_v1(session, &target, &preimage) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_c7b_opacity_v1(session, &target, (void*)&target) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    VkSplatC7bEditV1 edit = {target, 1051931443, 0};
    VkSplatC7bEditReceiptV1 changed = {.generation = 99};
    CHECK(vksplat_session_apply_c7b_v1(session, &edit, &changed) == VKSPLAT_SESSION_BAD_STATE);
    edit.expected_opacity_bits = 953267991;
    CHECK(vksplat_session_apply_c7b_v1(session, &edit, &changed) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(preimage.opacity_bits == 99 && changed.generation == 99);
    return 0;
}

static int check_uid_permission_refusals(VkSplatSession *session) {
    _Static_assert(sizeof(VkSplatUidPermissionRowV1) == 32, "Unexpected UID permission row layout");
    _Static_assert(offsetof(VkSplatUidPermissionRowV1, new_mask) == 24, "Unexpected new mask offset");
    _Static_assert(sizeof(VkSplatUidPermissionBatchV1) == 24, "Unexpected UID permission batch layout");
    _Static_assert(sizeof(VkSplatUidPermissionReceiptV1) == 32, "Unexpected UID permission receipt layout");
    VkSplatUidPermissionRowV1 rows[] = {
        {17, 1000, UINT32_MAX, 63, 3, 0x38, 0},
        {19, 1000, 0, 0, 3, 0x10, 0},
    };
    VkSplatUidPermissionBatchV1 batch = {1, rows, 2, 0};
    VkSplatUidPermissionReceiptV1 receipt = {17, 19, 23, 29, 31};
    const VkSplatUidPermissionReceiptV1 before = receipt;
    CHECK(vksplat_session_set_uid_permissions_v1(NULL, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_uid_permissions_v1(session, NULL, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, (void *)&batch) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, (void *)rows) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    batch.expected_generation = 0;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    batch.expected_generation = 1;
    batch.rows = NULL;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    batch.rows = rows;
    batch.row_count = 0;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    batch.rows = NULL;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    batch.rows = rows;
    batch.row_count = 2;
    rows[1].uid = rows[0].uid;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].uid = 0;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].uid = 19;
    rows[1].expected_state = 4;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].expected_state = 3;
    rows[1].expected_mask = 0x08;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    rows[1].new_state = 4;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].new_state = 3;
    rows[1].new_mask = 0;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].new_mask = 0x09;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    rows[1].new_mask = 0x10;
    rows[1].reserved = 1;
    CHECK(vksplat_session_set_uid_permissions_v1(session, &batch, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(memcmp(&receipt, &before, sizeof(receipt)) == 0);
    return 0;
}

static int check_mixed_optimizer_refusals(VkSplatSession *session) {
    _Static_assert(sizeof(VkSplatMixedOptimizeReceiptV1) == 160, "Unexpected mixed optimizer receipt layout");
    _Static_assert(offsetof(VkSplatMixedOptimizeReceiptV1, dispatched_rows) ==
                   sizeof(VkSplatTrainSlotDepthOptimizeReceiptV1), "Unexpected dispatched rows offset");
    VkSplatTrainSlotDepthOptimizeV1 input = {{1, 0, 0, VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT}, 0, 0};
    VkSplatMixedOptimizeReceiptV1 receipt;
    memset(&receipt, 0x5a, sizeof(receipt));
    unsigned char before[sizeof(receipt)];
    memcpy(before, &receipt, sizeof(receipt));
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(NULL, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, NULL, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, (void *)&input) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    input.depth_weight = 0.1f;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.depth_huber_delta_m = 0.01f;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    input.step.expected_generation = 0;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.step.expected_generation = 1;
    input.step.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.step.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT;
    input.step.expected_optimizer_step = UINT32_MAX;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.step.expected_optimizer_step = 0;
    input.depth_weight = INFINITY;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.depth_weight = 0.1f;
    input.depth_huber_delta_m = NAN;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.depth_huber_delta_m = -0.01f;
    CHECK(vksplat_session_optimize_mixed_train_slot_v1(session, &input, &receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(memcmp(before, &receipt, sizeof(receipt)) == 0);
    return 0;
}

int main(void) {
    VkSplatSession *first = NULL;
    VkSplatSession *second = NULL;
    uint64_t generation = 99;
    CHECK(vksplat_session_abi_version() == 1);
    CHECK(vksplat_session_abi_minor_version() == 5);
    _Static_assert(sizeof(VkSplatProvenanceCountersOutputV1) == 32, "Unexpected provenance output layout");
    _Static_assert(sizeof(VkSplatSplitLineagePairV1) == 16, "Unexpected split lineage pair layout");
    _Static_assert(sizeof(VkSplatVeraSuppressRowV1) == 16, "Unexpected VERA suppress row layout");
    _Static_assert(sizeof(VkSplatVeraPromoteRowV1) == 32, "Unexpected VERA promote row layout");
    _Static_assert(sizeof(VkSplatVeraCommitOpacityRowV1) == 16, "Unexpected VERA commit opacity row layout");
    _Static_assert(sizeof(VkSplatVeraRefineMaskRowV1) == 16, "Unexpected VERA refine mask row layout");
    _Static_assert(sizeof(VkSplatVeraBatchInputV1) == 88, "Unexpected VERA batch input layout");
    _Static_assert(sizeof(VkSplatVeraBatchReceiptV1) == 96, "Unexpected VERA batch receipt layout");
    _Static_assert(sizeof(VkSplatPriorOpacityReadRowV1) == 16, "Unexpected prior opacity read row layout");
    _Static_assert(sizeof(VkSplatPriorOpacityReadBatchV1) == 32, "Unexpected prior opacity read batch layout");
    CHECK(vksplat_session_apply_vera_batch_v1(NULL, NULL, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_read_prior_opacities_v1(NULL, NULL, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    _Static_assert(sizeof(VkSplatCommitOpacityRowV1) == 16, "Unexpected commit opacity row layout");
    _Static_assert(sizeof(VkSplatCommitOpacityBatchV1) == 32, "Unexpected commit opacity batch layout");
    _Static_assert(sizeof(VkSplatCommitOpacityReceiptV1) == 32, "Unexpected commit opacity receipt layout");
    _Static_assert(sizeof(VkSplatCompactPriorsInputV1) == 16, "Unexpected compact priors input layout");
    _Static_assert(sizeof(VkSplatCompactPriorsReceiptV1) == 40, "Unexpected compact priors receipt layout");
    _Static_assert(sizeof(VkSplatRefinePriorMaskRowV1) == 16, "Unexpected refine prior mask row layout");
    _Static_assert(sizeof(VkSplatRefinePriorMaskBatchV1) == 32, "Unexpected refine prior mask batch layout");
    _Static_assert(sizeof(VkSplatRefinePriorMaskReceiptV1) == 40, "Unexpected refine prior mask receipt layout");
    _Static_assert(sizeof(VkSplatPriorPoseSyncRowV1) == 56, "Unexpected prior pose sync row layout");
    _Static_assert(sizeof(VkSplatPriorPoseSyncBatchV1) == 40, "Unexpected prior pose sync batch layout");
    _Static_assert(sizeof(VkSplatPriorPoseSyncReceiptV1) == 40, "Unexpected prior pose sync receipt layout");
    CHECK(vksplat_session_create(NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_map_generation(NULL, &generation) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(generation == 99);
    CHECK(vksplat_session_create(&first) == VKSPLAT_SESSION_OK);
    CHECK(vksplat_session_create(&second) == VKSPLAT_SESSION_OK);
    CHECK(first && second && first != second);
    CHECK(vksplat_session_get_map_generation(first, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_map_generation(first, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    uint32_t mstate = 99;
    CHECK(vksplat_session_get_measured_splat_state_v1(NULL, &mstate) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_measured_splat_state_v1(first, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_measured_splat_state_v1(first, &mstate) == VKSPLAT_SESSION_OK);
    CHECK(mstate == VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN);
    CHECK(vksplat_session_set_measured_splat_state_v1(NULL, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE)
          == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, 0) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, 2) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, 3) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, 4) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, 6) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE)
          == VKSPLAT_SESSION_OK);
    CHECK(vksplat_session_get_measured_splat_state_v1(first, &mstate) == VKSPLAT_SESSION_OK);
    CHECK(mstate == VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE);
    CHECK(vksplat_session_set_measured_splat_state_v1(first, VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN)
          == VKSPLAT_SESSION_OK);
    CHECK(vksplat_session_get_measured_splat_state_v1(first, &mstate) == VKSPLAT_SESSION_OK);
    CHECK(mstate == VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN);
    uint64_t train_slots = 17, validation_slots = 19;
    CHECK(vksplat_session_get_live_slots_v1(NULL, &train_slots, &validation_slots) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_live_slots_v1(first, NULL, &validation_slots) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_live_slots_v1(first, &train_slots, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_live_slots_v1(first, &train_slots, &train_slots) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_live_slots_v1(first, &train_slots, &validation_slots) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(train_slots == 17 && validation_slots == 19);
    CHECK(check_checkpoint_refusal(first) == 0);
    _Static_assert(sizeof(VkSplatMode1ProtectedGroupRowV1) == 16, "Unexpected protected group row layout");
    _Static_assert(sizeof(VkSplatMode1ProtectedGroupsReceiptV1) == 56, "Unexpected protected group receipt layout");
    const VkSplatMode1ProtectedGroupRowV1 role = {2, 1, 0};
    VkSplatMode1ProtectedGroupsV1 roles = {1, 0, 0, 1, &role};
    VkSplatMode1ProtectedGroupsReceiptV1 protection = {.queue_submissions = 99};
    CHECK(vksplat_session_set_mode1_protected_groups_v1(NULL, &roles, &protection) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_mode1_protected_groups_v1(first, &roles, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_mode1_protected_groups_v1(first, &roles, &protection) == VKSPLAT_SESSION_BAD_STATE);
    const VkSplatCommitOpacityRowV1 commit_row = {10, 4, 0x3f666666u}; /* 0.90f */
    VkSplatCommitOpacityBatchV1 commit_batch = {1, 0, 1, &commit_row};
    VkSplatCommitOpacityReceiptV1 commit_receipt = {0};
    CHECK(vksplat_session_commit_prior_opacity_v1(NULL, &commit_batch, &commit_receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_commit_prior_opacity_v1(first, &commit_batch, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_commit_prior_opacity_v1(first, &commit_batch, &commit_receipt) == VKSPLAT_SESSION_BAD_STATE);
    commit_batch.expected_generation = 0;
    CHECK(vksplat_session_commit_prior_opacity_v1(first, &commit_batch, &commit_receipt) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    VkSplatCompactPriorsInputV1 compact_in = {1, 0};
    VkSplatCompactPriorsReceiptV1 compact_out = {0};
    CHECK(vksplat_session_compact_faded_priors_v1(NULL, &compact_in, &compact_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_compact_faded_priors_v1(first, &compact_in, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_compact_faded_priors_v1(first, &compact_in, &compact_out) == VKSPLAT_SESSION_BAD_STATE);
    compact_in.expected_generation = 0;
    CHECK(vksplat_session_compact_faded_priors_v1(first, &compact_in, &compact_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    roles.rows = NULL;
    CHECK(vksplat_session_set_mode1_protected_groups_v1(first, &roles, &protection) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(protection.queue_submissions == 99);
    VkSplatMeasuredOptimizeV1 optimization = {1, 0, 1, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    VkSplatMeasuredOptimizeReceiptV1 optimizer_receipt = {0};
    optimizer_receipt.queue_submissions = 99;
    CHECK(vksplat_session_optimize_measured_v1(NULL, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_measured_v1(first, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    optimization.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_EXTENDED_WINDOWED;
    CHECK(vksplat_session_optimize_measured_v1(first, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    optimization.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED;
    CHECK(vksplat_session_optimize_measured_v1(first, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    optimization.backward_mode = 4;
    CHECK(vksplat_session_optimize_measured_v1(first, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    optimization.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT;
    optimization.optimizer_step = 0;
    CHECK(vksplat_session_optimize_measured_v1(first, &optimization, &optimizer_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    VkSplatTrainSlotOptimizeV1 train_slot = {1, 0, 0, VKSPLAT_MEASURED_OPTIMIZER_WINDOWED};
    CHECK(vksplat_session_optimize_train_slot_v1(NULL, &train_slot, &optimizer_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_train_slot_v1(first, &train_slot, &optimizer_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_optimize_train_slot_v1(first, &train_slot,
             (VkSplatMeasuredOptimizeReceiptV1 *)&train_slot) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    train_slot.expected_optimizer_step = UINT32_MAX;
    CHECK(vksplat_session_optimize_train_slot_v1(first, &train_slot, &optimizer_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(optimizer_receipt.queue_submissions == 99);
    VkSplatMeasuredRenderV1 render = {1, 0, 1, 1};
    float rgb[3] = {1}, expected[1] = {2}, first_depth[1] = {3}, alpha[1] = {4};
    VkSplatMeasuredRenderOutputV1 pixels = {1, rgb, expected, first_depth, alpha};
    VkSplatMeasuredRenderReceiptV1 render_receipt = {.queue_submissions = 99};
    CHECK(vksplat_session_render_measured_v1(first, &render, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    pixels.alpha = rgb + 2;
    CHECK(vksplat_session_render_measured_v1(first, &render, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    pixels.alpha = alpha;
    render.height = 4097;
    CHECK(vksplat_session_render_measured_v1(first, &render, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(rgb[0] == 1 && expected[0] == 2 && first_depth[0] == 3 && alpha[0] == 4 &&
          render_receipt.queue_submissions == 99);
    VkSplatCalibratedCameraRenderV1 camera = {1, 1, 1, 200, 201, 0.5f, 0.5f,
                                              {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -2, 0, 0, 0, 1}};
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_BAD_STATE);
    camera.width = 2;
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    camera.width = 1;
    camera.c2w_row_major[1] = 0.25f;
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    camera.c2w_row_major[1] = 0;
    camera.c2w_row_major[0] = -1;
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    camera.c2w_row_major[0] = 1;
    camera.fx = 0;
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    camera.fx = 200;
    pixels.alpha = rgb + 2;
    CHECK(vksplat_session_render_calibrated_camera_v1(first, &camera, &pixels, &render_receipt) ==
          VKSPLAT_SESSION_INVALID_ARGUMENT);
    pixels.alpha = alpha;
    CHECK(rgb[0] == 1 && expected[0] == 2 && first_depth[0] == 3 && alpha[0] == 4 &&
          render_receipt.queue_submissions == 99);
    float xyz[6] = {1}, sh_first[1536] = {2}, sh_second[1536] = {3};
    float rotation[8] = {4}, scales_opacity[8] = {5};
    const VkSplatMeasuredAdamOutputV1 adam = {1, 1536, xyz, sh_first, sh_second, rotation, scales_opacity};
    CHECK(vksplat_session_read_measured_adam_v1(first, 1, 0, &adam) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_adam_at_cursor_v1(first, 1, 1, &adam) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_adam_at_cursor_v1(first, 1, 0, &adam) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    VkSplatMeasuredAdamOutputV1 overlap = adam;
    overlap.sh_second = overlap.sh_first;
    CHECK(vksplat_session_read_adam_at_cursor_v1(first, 1, 1, &overlap) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    overlap = adam;
    overlap.sh_values += 1;
    CHECK(vksplat_session_read_adam_at_cursor_v1(first, 1, 1, &overlap) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    overlap = adam;
    overlap.xyz = (float *)(void *)&overlap;
    CHECK(vksplat_session_read_adam_at_cursor_v1(first, 1, 1, &overlap) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_read_speculative_adam_at_boundary_v1(first, 1, 0, &adam) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_speculative_adam_at_boundary_v1(first, 0, 0, &adam) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_read_speculative_adam_at_boundary_v1(first, 1, 0, &overlap) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(xyz[0] == 1 && sh_first[0] == 2 && sh_second[0] == 3 && rotation[0] == 4 && scales_opacity[0] == 5);
    CHECK(check_speculative_refusals(first) == 0);
    CHECK(check_uid_permission_refusals(first) == 0);
    CHECK(check_mixed_optimizer_refusals(first) == 0);
    _Static_assert(sizeof(VkSplatAdcStepConfigV1) == 40, "ADC config layout");
    _Static_assert(sizeof(VkSplatAdcStepReceiptV1) == 64, "ADC receipt layout");
    VkSplatAdcStepConfigV1 adc = {1, 0.0002f, 0.08f, 0.005f, 0.3f, 4.0f, 16, VKSPLAT_ADC_ENABLE_ALL};
    VkSplatAdcStepReceiptV1 adc_result = {.generation_before = 99};
    CHECK(vksplat_session_adc_step_v1(first, &adc, &adc_result) == VKSPLAT_SESSION_BAD_STATE);
    adc.max_rod_ratio = NAN;
    CHECK(vksplat_session_adc_step_v1(first, &adc, &adc_result) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(adc_result.generation_before == 99);

    /* ABI 1.5 provenance counters & ADC lineage host/refusal checks */
    uint32_t prov_en = 99;
    CHECK(vksplat_session_get_provenance_counters_enabled_v1(first, &prov_en) == VKSPLAT_SESSION_OK);
    CHECK(prov_en == 0);
    CHECK(vksplat_session_set_provenance_counters_v1(first, 2) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_set_provenance_counters_v1(first, 1) == VKSPLAT_SESSION_OK);
    CHECK(vksplat_session_get_provenance_counters_enabled_v1(first, &prov_en) == VKSPLAT_SESSION_OK);
    CHECK(prov_en == 1);
    CHECK(vksplat_session_set_provenance_counters_v1(first, 0) == VKSPLAT_SESSION_OK);
    uint64_t p_uids[1] = {7};
    uint32_t p_vis[1] = {8}, p_opt[1] = {9};
    const VkSplatProvenanceCountersOutputV1 p_out = {1, p_uids, p_vis, p_opt};
    CHECK(vksplat_session_read_provenance_counters_v1(first, 1, &p_out) == VKSPLAT_SESSION_BAD_STATE);
    VkSplatProvenanceCountersOutputV1 p_bad = p_out;
    p_bad.n_opt_steps = p_bad.n_frames_visible;
    CHECK(vksplat_session_read_provenance_counters_v1(first, 1, &p_bad) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(p_uids[0] == 7 && p_vis[0] == 8 && p_opt[0] == 9);
    uint64_t lin_count = 99;
    VkSplatSplitLineagePairV1 lin_pairs[1] = {{11, 22}};
    CHECK(vksplat_session_read_last_adc_lineage_v1(first, 1, lin_pairs, 1, &lin_count) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_last_adc_lineage_v1(first, 0, lin_pairs, 1, &lin_count) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(lin_count == 99 && lin_pairs[0].child_uid == 11);

    vksplat_session_destroy(first);
    generation = 99;
    CHECK(vksplat_session_get_map_generation(second, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    vksplat_session_destroy(second);
    vksplat_session_destroy(NULL);
    return 0;
}
