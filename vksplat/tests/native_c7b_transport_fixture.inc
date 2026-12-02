// Included only in the uninstalled fixture build of native_session.cpp.
#include "native_c7b_transport_fixture.h"

namespace {
#ifdef VKSPLAT_C7B_REGISTERED_SEED
#include "native_c7b_registered_seed.inc"
#endif

constexpr size_t kC7bSeedRows = 16;
constexpr size_t kC7bPriorRows = 39;
constexpr size_t kC7bFixtureRows = kC7bSeedRows + kC7bPriorRows + 1;
constexpr uint64_t kC7bBasisGeneration = 3;
constexpr uint64_t kC7bFixtureGeneration = 6;
constexpr uint64_t kC7bTargetUid = 43;
constexpr size_t kC7bTargetRow = kC7bTargetUid - 1;
constexpr uint64_t kC7bVerifiedUids[] = {45, 46, 54, 55};
constexpr uint64_t kC7bMeasuredUid = 56;
constexpr int32_t kC7bPriorGroup = 1008;
constexpr float kC7bOpacity = 0.70f;
constexpr float kC7bFloor = 1e-4f;
constexpr auto kC7bReadSource = VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite;

using MapState = VkSplatSession::MapState;
using FixtureState = VkSplatSession::C7bFixtureState;

uint32_t c7bFloatBits(float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool hasSequentialUids(const VulkanGSTraining& training, size_t count) {
    const auto& uids = training.trainer.get_splat_uids();
    if (training.buffers.num_splats != count || uids.size() != count)
        return false;
    for (size_t i = 0; i < count; ++i) {
        if (uids[i] != i + 1)
            return false;
    }
    return true;
}

template<size_t Count>
void appendC7bFixtureRows(VulkanGSTraining& training, int32_t group, [[maybe_unused]] float opacity) {
    std::array<float, 3 * Count> scales;
    std::array<float, Count> opacities;
    std::array<int32_t, Count> groups;
    groups.fill(group);
#ifdef VKSPLAT_C7B_REGISTERED_SEED
    const size_t first_row = Count == kC7bPriorRows ? kC7bSeedRows : kC7bFixtureRows - 1;
    const auto* xyz_rows = kRegisteredXyz.data() + 3 * first_row;
    const auto* sh_rows = kRegisteredSh.data() + 48 * first_row;
    const auto* rotation_rows = kRegisteredRotations.data() + 4 * first_row;
    for (size_t row = 0; row < Count; ++row) {
        const auto* packed = kRegisteredScalesOpacity.data() + 4 * (first_row + row);
        std::copy_n(packed, 3, scales.data() + 3 * row);
        opacities[row] = packed[3];
    }
#else
    std::array<float, 3 * Count> xyz{};
    std::array<float, 48 * Count> sh{};
    std::array<float, 4 * Count> rotations{};
    const auto* xyz_rows = xyz.data();
    const auto* sh_rows = sh.data();
    const auto* rotation_rows = rotations.data();
    scales.fill(0.06f);
    opacities.fill(opacity);
    for (size_t row = 0; row < Count; ++row) {
        // Deterministic transport geometry. The real admitted geometry stays in the causal comparator.
        xyz[3 * row] = 0.1f * static_cast<float>(row % 13);
        xyz[3 * row + 1] = group == kC7bPriorGroup ? 1.0f : 2.0f;
        xyz[3 * row + 2] = 0.2f * static_cast<float>(row / 13);
        rotations[4 * row] = 1.0f;
    }
#endif
    auto& trainer = training.trainer;
    trainer.append_splats_preserving_optimizer(training.buffers, xyz_rows, sh_rows, rotation_rows,
        scales.data(), opacities.data(), groups.data(), Count);
    trainer.settleAppendRecording();
}

struct C7bWritableState {
    std::array<std::array<float, 4>, kC7bFixtureRows> scales_opacity;
    std::array<std::array<float, 8>, kC7bFixtureRows> adam;
};

C7bWritableState readC7bWritableState(VulkanGSTraining& training) {
    C7bWritableState state{};
    const auto& map = training.buffers;
    training.trainer.downloadDeviceSlice(map.scales_opacs.deviceBuffer, 0,
        state.scales_opacity.data(), sizeof(state.scales_opacity), kC7bReadSource);
    training.trainer.downloadDeviceSlice(map.g_scales_opacs.deviceBuffer, 0,
        state.adam.data(), sizeof(state.adam), kC7bReadSource);
    return state;
}

#ifdef VKSPLAT_C7B_REGISTERED_SEED
bool hasRegisteredGeometry(VulkanGSTraining& training, const C7bWritableState& state) {
    auto xyz = std::array<float, kRegisteredXyz.size()>{};
    auto rotations = std::array<float, kRegisteredRotations.size()>{};
    Buffer<float> sh;
    sh.resize(48 * _CEIL_ROUND(kC7bFixtureRows, SH_REORDER_SIZE));
    const auto& map = training.buffers;
    const auto read = [&](auto& snapshot, const auto& buffer) {
        training.trainer.downloadDeviceSlice(buffer.deviceBuffer, 0, snapshot.data(),
            snapshot.size() * sizeof(float), kC7bReadSource);
    };
    read(xyz, map.xyz_ws);
    read(sh, map.sh_coeffs);
    read(rotations, map.rotations);
    map.undoReorderSH(sh, kC7bFixtureRows);
    return std::memcmp(xyz.data(), kRegisteredXyz.data(), sizeof(xyz)) == 0 &&
        std::memcmp(sh.data(), kRegisteredSh.data(), kRegisteredSh.size() * sizeof(float)) == 0 &&
        std::memcmp(rotations.data(), kRegisteredRotations.data(), sizeof(rotations)) == 0 &&
        std::memcmp(state.scales_opacity.data(), kRegisteredScalesOpacity.data(),
            sizeof(state.scales_opacity)) == 0;
}
#endif

bool readC7bFixtureGroups(VulkanGSTraining& training) {
    std::array<int32_t, kC7bFixtureRows> groups{};
    uint32_t prior_state = 0;
    const auto& map = training.buffers;
    training.trainer.downloadDeviceSlice(map.group_ids.deviceBuffer, 0,
        groups.data(), sizeof(groups), kC7bReadSource);
    training.trainer.downloadDeviceSlice(map.group_state.deviceBuffer, kC7bPriorGroup * sizeof(prior_state),
        &prior_state, sizeof(prior_state), kC7bReadSource);
#ifdef VKSPLAT_C7B_REGISTERED_SEED
    if (!std::all_of(groups.begin(), groups.begin() + kC7bSeedRows, [](int32_t group) { return group == -1; }))
        return false;
#endif
    return prior_state == 1 && groups.back() == kMeasuredResidualGroup &&
        std::all_of(groups.begin() + kC7bSeedRows, groups.end() - 1,
                    [](int32_t group) { return group == kC7bPriorGroup; });
}
}  // namespace

VkSplatSessionStatus vksplat_session_seed_c7b_transport_fixture_v1(
    VkSplatSession *session, VkSplatC7bFixtureSeedReceiptV1 *out
) {
    if (!session || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    auto& training = session->training;
    auto& trainer = training.trainer;
    if (session->map_state != MapState::Seeded || session->c7b_fixture_state != FixtureState::Unbound ||
        !session->muted_seed_splats || session->optimizer.committed_step || trainer.num_train() ||
        trainer.isCommandBatchInProgress() ||
        trainer.get_map_generation() != kC7bBasisGeneration || !hasSequentialUids(training, kC7bSeedRows) ||
        trainer.get_next_splat_uid() != kC7bSeedRows + 1)
        return VKSPLAT_SESSION_BAD_STATE;

    session->map_state = MapState::Failed;
    session->requires_full_queue_drain = true;
    try {
        appendC7bFixtureRows<kC7bPriorRows>(training, kC7bPriorGroup, kC7bOpacity);
        trainer.set_group_state(training.buffers, kC7bPriorGroup, 1u);
        appendC7bFixtureRows<1>(training, kMeasuredResidualGroup, 0.85f);
        if (trainer.get_map_generation() != kC7bFixtureGeneration ||
            !hasSequentialUids(training, kC7bFixtureRows) || !readC7bFixtureGroups(training))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        const auto state = readC7bWritableState(training);
        if (c7bFloatBits(state.scales_opacity[kC7bTargetRow][3]) != c7bFloatBits(kC7bOpacity) ||
            state.adam[kC7bTargetRow][3] != 0.0f || state.adam[kC7bTargetRow][7] != 0.0f)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
#ifdef VKSPLAT_C7B_REGISTERED_SEED
        if (!hasRegisteredGeometry(training, state))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
#endif

        // This fixture grants one row from the recorded C7b UID partition, never the group.
        session->c7b_fixture_state = FixtureState::Authorized;
        session->requires_full_queue_drain = false;
        session->map_state = MapState::Seeded;
        *out = {kC7bFixtureGeneration, kC7bTargetUid, kC7bFixtureRows, kC7bMeasuredUid,
                {kC7bVerifiedUids[0], kC7bVerifiedUids[1], kC7bVerifiedUids[2], kC7bVerifiedUids[3]},
                c7bFloatBits(kC7bOpacity), 0};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_apply_c7b_transport_fixture_v1(
    VkSplatSession *session, const VkSplatC7bFixtureEditV1 *input, VkSplatC7bFixtureEditReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) || !input->expected_generation || !input->target_uid ||
        input->reserved)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != MapState::Seeded || session->c7b_fixture_state == FixtureState::Unbound)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& training = session->training;
    auto& trainer = training.trainer;
    if (input->expected_generation != trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (session->c7b_fixture_state != FixtureState::Authorized || session->optimizer.committed_step ||
        trainer.num_train() || trainer.isCommandBatchInProgress() ||
        input->expected_generation != kC7bFixtureGeneration ||
        input->target_uid != kC7bTargetUid || input->expected_opacity_bits != c7bFloatBits(kC7bOpacity) ||
        !hasSequentialUids(training, kC7bFixtureRows))
        return VKSPLAT_SESSION_BAD_STATE;

    session->map_state = MapState::Failed;
    session->requires_full_queue_drain = true;
    try {
        const auto before = readC7bWritableState(training);
        if (c7bFloatBits(before.scales_opacity[kC7bTargetRow][3]) != input->expected_opacity_bits) {
            session->requires_full_queue_drain = false;
            session->map_state = MapState::Seeded;
            return VKSPLAT_SESSION_BAD_STATE;
        }

        const uint64_t backward_before = PerfTimer::work_counters.backward_dispatches;
        uint64_t submitted = 0;
        {
            VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
            const auto receipt = trainer.decay_opacities_by_uid(training.buffers, &input->target_uid, 1,
                input->expected_generation, 12.0f, kC7bFloor, true, false);
            if (receipt.proposed != 1 || receipt.applied != 1 || receipt.missing_uids || receipt.skipped_protected ||
                receipt.rejected_stale_generation || receipt.map_generation != kC7bFixtureGeneration)
                return VKSPLAT_SESSION_VULKAN_ERROR;
            submitted = submissions.count;
        }
        const auto after = readC7bWritableState(training);
        auto expected = before;
        expected.scales_opacity[kC7bTargetRow][3] = kC7bFloor;
        expected.adam[kC7bTargetRow][3] = expected.adam[kC7bTargetRow][7] = 0.0f;
        const uint64_t backward = PerfTimer::work_counters.backward_dispatches - backward_before;
        if (!submitted || backward || trainer.get_map_generation() != kC7bFixtureGeneration ||
            !hasSequentialUids(training, kC7bFixtureRows) ||
            std::memcmp(after.scales_opacity.data(), expected.scales_opacity.data(), sizeof(after.scales_opacity)) != 0 ||
            std::memcmp(after.adam.data(), expected.adam.data(), sizeof(after.adam)) != 0)
            return VKSPLAT_SESSION_VULKAN_ERROR;

        session->c7b_fixture_state = FixtureState::Consumed;
        session->requires_full_queue_drain = false;
        session->map_state = MapState::Seeded;
        *out = {kC7bFixtureGeneration, kC7bTargetUid, submitted, backward,
                before.scales_opacity[kC7bTargetRow][3], after.scales_opacity[kC7bTargetRow][3],
                before.adam[kC7bTargetRow][3], before.adam[kC7bTargetRow][7],
                after.adam[kC7bTargetRow][3], after.adam[kC7bTargetRow][7]};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_read_c7b_transport_fixture_adam_v1(
    VkSplatSession *session, uint64_t expected_generation, const VkSplatMeasuredAdamOutputV1 *output
) {
    if (!session || !expected_generation || !validAdamOutput(output))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != MapState::Seeded || session->c7b_fixture_state == FixtureState::Unbound ||
        session->optimizer.committed_step)
        return VKSPLAT_SESSION_BAD_STATE;
    if (expected_generation != session->training.trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (expected_generation != kC7bFixtureGeneration)
        return VKSPLAT_SESSION_BAD_STATE;
    return readAdamSnapshot(session, output);
}
