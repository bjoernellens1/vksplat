#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

class VulkanGSTrainer;
struct VulkanGSPipelineBuffers;

namespace vksplat::native {

enum MeasuredMapField : size_t {
    Positions, SphericalHarmonics, Rotations, ScalesOpacity,
    AdamPositions, AdamShFirst, AdamShSecond, AdamRotations, AdamScalesOpacity,
    GroupIds, GroupState, SplatState, MeasuredMapFieldCount
};

struct MeasuredMapState {
    uint64_t generation = 0;
    int applied_adam_step = 0;
    size_t muted_seed_splats = 0;
    uint64_t next_uid = 0;
    size_t parameter_mask_count = 0;  // The supported measured profile has no explicit per-row masks.
    std::vector<uint64_t> uids;
    std::array<std::vector<uint8_t>, MeasuredMapFieldCount> device;
};

std::array<size_t, MeasuredMapFieldCount> measuredMapByteSizes(size_t rows);
bool validMeasuredMapState(const MeasuredMapState& state);

struct MeasuredMapTransfer {
    // The session owner serializes the queue and owns the outer failure disposition.
    // These transfers own their submission probe and must be called outside any batch.
    static MeasuredMapState capture(VulkanGSTrainer& trainer, const VulkanGSPipelineBuffers& buffers,
                                    size_t muted_seed_splats);

    // Caller owns the unpublished candidate and discards it on a transfer failure.
    // The device is restored before the trainer's map identity is published.
    static void upload(VulkanGSTrainer& candidate, VulkanGSPipelineBuffers& buffers,
                       size_t expected_muted_seed_splats, const MeasuredMapState& state);
private:
    friend struct MeasuredTrainSlotTransfer;
    static bool settledProfile(const VulkanGSTrainer& trainer);
};

}  // namespace vksplat::native
