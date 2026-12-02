#include "native_measured_map_transfer.h"

#include "gs_trainer.h"
#include "native_optimizer_cursor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>

namespace vksplat::native {
namespace {
constexpr size_t kMaxMeasuredRows = 1u << 20;  // Retain the checked measured snapshot extent.
constexpr size_t kGroupCount = kMeasuredResidualGroup + 1;
constexpr size_t kTransferChunkBytes = 1u << 20;

template<typename Buffers>
auto mapBuffers(Buffers& b) {
    return std::array{&b.xyz_ws.deviceBuffer, &b.sh_coeffs.deviceBuffer, &b.rotations.deviceBuffer,
        &b.scales_opacs.deviceBuffer, &b.g_xyz_ws.deviceBuffer, &b.g_sh_coeffs_1.deviceBuffer,
        &b.g_sh_coeffs_2.deviceBuffer, &b.g_rotations.deviceBuffer, &b.g_scales_opacs.deviceBuffer,
        &b.group_ids.deviceBuffer, &b.group_state.deviceBuffer, &b.splat_state.deviceBuffer};
}

bool validUidPrefix(const std::vector<uint64_t>& uids, uint64_t next_uid) {
    if (next_uid != uids.size() + 1)
        return false;
    for (size_t i = 0; i < uids.size(); ++i)
        if (uids[i] != i + 1)
            return false;
    return true;
}

template<typename Copy>
size_t transferChunks(size_t bytes, Copy copy) {
    size_t count = 0;
    for (size_t offset = 0; offset < bytes;) {
        const size_t size = std::min(kTransferChunkBytes, bytes - offset);
        copy(offset, size);
        offset += size;
        ++count;
    }
    return count;
}

void requireSettled(const VulkanGSPipeline::SubmissionProbe& submissions, uint64_t starting_fences,
                    size_t expected) {
    if (submissions.count != expected || PerfTimer::work_counters.fence_waits_total - starting_fences != expected)
        throw std::runtime_error("Measured checkpoint transfers did not settle");
}
}  // namespace

std::array<size_t, MeasuredMapFieldCount> measuredMapByteSizes(size_t rows) {
    if (rows > kMaxMeasuredRows)
        throw std::invalid_argument("Measured checkpoint row extent exceeds the native limit");
    const size_t sh = 48 * _CEIL_ROUND(rows, SH_REORDER_SIZE) * sizeof(float);
    const size_t scalar = rows * sizeof(float);
    return {3 * scalar, sh, 4 * scalar, 4 * scalar, 6 * scalar, sh, sh, 8 * scalar, 8 * scalar,
            rows * sizeof(int32_t), kGroupCount * sizeof(uint32_t), rows * sizeof(uint32_t)};
}

bool validMeasuredMapState(const MeasuredMapState& state) {
    const size_t rows = state.uids.size();
    if (state.muted_seed_splats < 4 || state.muted_seed_splats > 4096 || rows <= state.muted_seed_splats ||
        rows > kMaxMeasuredRows || !state.generation || state.applied_adam_step < 2 || state.parameter_mask_count ||
        !validUidPrefix(state.uids, state.next_uid))
        return false;
    const auto sizes = measuredMapByteSizes(rows);
    for (size_t i = 0; i < sizes.size(); ++i)
        if (state.device[i].size() != sizes[i])
            return false;
    for (size_t field = Positions; field < GroupIds; ++field) {
        const auto& bytes = state.device[field];
        for (size_t offset = 0; offset < bytes.size(); offset += sizeof(float)) {
            float value;
            std::memcpy(&value, bytes.data() + offset, sizeof(value));
            if (!std::isfinite(value))
                return false;
        }
    }
    for (size_t i = 0; i < rows; ++i) {
        float opacity;
        std::memcpy(&opacity, state.device[ScalesOpacity].data() + (4 * i + 3) * sizeof(float), sizeof(float));
        if (opacity < 0.f || opacity > 1.f || (i < state.muted_seed_splats && opacity != 0.f))
            return false;
        int32_t group;
        std::memcpy(&group, state.device[GroupIds].data() + i * sizeof(group), sizeof(group));
        if (group != (i < state.muted_seed_splats ? -1 : kMeasuredResidualGroup))
            return false;
    }
    return std::all_of(state.device[GroupState].begin(), state.device[GroupState].end(),
                        [](uint8_t value) { return value == 0; }) &&
        std::all_of(state.device[SplatState].begin(), state.device[SplatState].end(),
                    [](uint8_t value) { return value == 0xff; });
}

bool MeasuredMapTransfer::settledProfile(const VulkanGSTrainer& trainer) {
    return trainer.device != VK_NULL_HANDLE && trainer.requiresStrictResults() &&
        !trainer.isCommandBatchInProgress() && !trainer.commandBatchStateUnknown_ && !trainer.gateActive() &&
        !trainer.append_pending && trainer.ago_gpu_executor_.inflight_count() == 0 &&
        std::none_of(std::begin(trainer.upload_slots), std::end(trainer.upload_slots),
                     [](const auto& upload) { return upload.pending; }) &&
        !trainer.use_active_index_dispatch_ && !trainer.ago_telemetry_enabled_ && !trainer.ago_gpu_evicted_ &&
        !trainer.use_local_cell_credits_ && trainer.splat_states.empty() && trainer.splat_entity_ids.empty() &&
        trainer.splat_anchors_host.empty() && !trainer.has_per_gaussian_param_masks();
}

MeasuredMapState MeasuredMapTransfer::capture(VulkanGSTrainer& trainer, const VulkanGSPipelineBuffers& buffers,
                                             size_t muted_seed_splats) {
    if (!settledProfile(trainer) || trainer.ago_last_step_ < 2 ||
        !isMeasuredOptimizerMap(trainer.splat_group_ids, muted_seed_splats, buffers.num_splats) ||
        trainer.splat_uids.size() != buffers.num_splats || !validUidPrefix(trainer.splat_uids, trainer.next_splat_uid_))
        throw std::invalid_argument("Expected a settled measured checkpoint source");
    const auto sizes = measuredMapByteSizes(buffers.num_splats);
    const auto resident = mapBuffers(buffers);
    MeasuredMapState state{trainer.map_generation_, trainer.ago_last_step_, muted_seed_splats,
                           trainer.next_splat_uid_, trainer.get_per_gaussian_param_mask_count(), trainer.splat_uids, {}};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (resident[i]->buffer == VK_NULL_HANDLE || resident[i]->size != sizes[i])
            throw std::runtime_error("Measured checkpoint buffer extent differs");
        state.device[i].resize(sizes[i]);
    }
    {
        auto submissions = std::make_unique<VulkanGSPipeline::SubmissionProbe>(trainer, true);
        const auto fences = PerfTimer::work_counters.fence_waits_total;
        size_t copies = 0;
        for (size_t i = 0; i < sizes.size(); ++i)
            copies += transferChunks(sizes[i], [&](size_t offset, size_t size) {
                trainer.downloadDeviceSlice(*resident[i], offset, state.device[i].data() + offset, size,
                    VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
            });
        requireSettled(*submissions, fences, copies);
    }
    if (!validMeasuredMapState(state) || state.uids != trainer.splat_uids ||
        state.generation != trainer.map_generation_ || state.applied_adam_step != trainer.ago_last_step_)
        throw std::runtime_error("Measured checkpoint source changed or had unsupported device permissions");
    return state;
}

void MeasuredMapTransfer::upload(VulkanGSTrainer& candidate, VulkanGSPipelineBuffers& buffers,
                                 size_t expected_muted_seed_splats, const MeasuredMapState& state) {
    if (!validMeasuredMapState(state) || state.muted_seed_splats != expected_muted_seed_splats ||
        !settledProfile(candidate) || candidate.ago_last_step_ || buffers.num_splats != expected_muted_seed_splats ||
        candidate.splat_uids.size() != buffers.num_splats || !validUidPrefix(candidate.splat_uids, candidate.next_splat_uid_) ||
        candidate.splat_group_ids.size() != buffers.num_splats ||
        !std::all_of(candidate.splat_group_ids.begin(), candidate.splat_group_ids.end(), [](int32_t id) { return id == -1; }))
        throw std::invalid_argument("Expected a compatible unpublished measured checkpoint candidate");

    const auto sizes = measuredMapByteSizes(state.uids.size());
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    candidate.readPhysicalDeviceIdentity(properties);
    if (*std::max_element(sizes.begin(), sizes.end()) > properties.properties.limits.maxStorageBufferRange)
        throw std::invalid_argument("Measured checkpoint buffer exceeds native storage limits");
    auto uids = state.uids;
    std::vector<int32_t> groups(state.uids.size()), buffer_groups(state.uids.size());
    std::vector<uint32_t> group_states(kGroupCount);
    std::memcpy(groups.data(), state.device[GroupIds].data(), sizes[GroupIds]);
    std::copy(groups.begin(), groups.end(), buffer_groups.begin());
    std::memcpy(group_states.data(), state.device[GroupState].data(), sizes[GroupState]);
    std::vector<uint8_t> verify(kTransferChunkBytes);
    std::vector<std::pair<_VulkanBuffer, VulkanGSPipeline::BarrierMask>> uploads;
    uploads.reserve(sizes.size());

    const auto resident = mapBuffers(buffers);
    auto submissions = std::make_unique<VulkanGSPipeline::SubmissionProbe>(candidate, true);
    const auto fences = PerfTimer::work_counters.fence_waits_total;
    size_t copies = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        candidate.resizeDeviceBuffer(*resident[i], sizes[i], false);
        copies += transferChunks(sizes[i], [&](size_t offset, size_t size) {
            candidate.uploadDeviceSlice(*resident[i], offset, state.device[i].data() + offset, size);
        });
        uploads.emplace_back(*resident[i], VulkanGSPipeline::TRANSFER_WRITE);
    }
    {
        DeviceGuard guard(&candidate);
        candidate.bufferMemoryBarrier(uploads, VulkanGSPipeline::TRANSFER_COMPUTE_SHADER_READ_WRITE);
    }
    for (size_t i = 0; i < sizes.size(); ++i)
        copies += transferChunks(sizes[i], [&](size_t offset, size_t size) {
            candidate.downloadDeviceSlice(*resident[i], offset, verify.data(), size,
                VulkanGSPipeline::DeviceReadbackSource::TransferWrite);
            if (std::memcmp(verify.data(), state.device[i].data() + offset, size) != 0)
                throw std::runtime_error("Measured checkpoint device readback differs");
        });
    requireSettled(*submissions, fences, copies + 1);

    buffers.group_ids.swap(buffer_groups);
    buffers.group_state.swap(group_states);
    buffers.num_splats = uids.size();
    buffers.num_indices = 0;
    candidate.splat_group_ids.swap(groups);
    candidate.splat_uids.swap(uids);
    candidate.next_splat_uid_ = state.next_uid;
    candidate.map_generation_ = state.generation;
    candidate.ago_last_step_ = state.applied_adam_step;
    candidate.invalidateActiveIndexDispatch();
    candidate.invalidateAllComputeDescriptors();
}

}  // namespace vksplat::native
