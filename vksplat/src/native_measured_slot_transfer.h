#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class VulkanGSTrainer;

namespace vksplat::native {

struct MeasuredTrainSlotState {
    size_t slot = 0;
    std::string source_id;
    uint32_t width = 0;
    uint32_t height = 0;
    float fx = 0.f;
    float fy = 0.f;
    float cx = 0.f;
    float cy = 0.f;
    std::array<float, 16> world_to_camera_normalized{};  // Row-major, already in the native basis.
    std::vector<uint8_t> rgba;
    std::vector<uint8_t> depth_weight;  // Format 0: two FP32 lanes per pixel, depth in metres then weight.
};

std::array<size_t, 2> measuredTrainSlotByteSizes(uint32_t width, uint32_t height);
bool validMeasuredTrainSlotState(const MeasuredTrainSlotState& state);

struct MeasuredTrainSlotTransfer {
    static MeasuredTrainSlotState capture(VulkanGSTrainer& trainer, size_t slot);

    // Only the unpublished seed candidate may restore an exact next slot.
    // Returns checked successful submissions. The owner discards that candidate on failure.
    static uint64_t upload(VulkanGSTrainer& candidate, const MeasuredTrainSlotState& state);
};

}  // namespace vksplat::native
