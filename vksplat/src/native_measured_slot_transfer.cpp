#include "native_measured_slot_transfer.h"

#include "gs_trainer.h"
#include "native_checkpoint_device_transfer.h"
#include "native_measured_map_transfer.h"

#include <cmath>
#include <cstring>
#include <memory>

namespace vksplat::native {
namespace {
constexpr uint32_t kMaxFrameDimension = 4096;  // Same grid bounds as native RGB-D admission.

bool validSlotGrid(uint32_t width, uint32_t height) {
    return width > 0 && height > 0 && width <= kMaxFrameDimension && height <= kMaxFrameDimension;
}

bool validSlotCamera(const MeasuredTrainSlotState& state) {
    if (!validSlotGrid(state.width, state.height) || state.source_id.empty() || state.source_id.size() > 255 ||
        state.source_id.find('\0') != std::string::npos || !(state.fx > 0.f) || !(state.fy > 0.f) ||
        !std::isfinite(state.fx) || !std::isfinite(state.fy) || !std::isfinite(state.cx) || !std::isfinite(state.cy))
        return false;
    const auto& m = state.world_to_camera_normalized;
    if (!std::all_of(m.begin(), m.end(), [](float x) { return std::isfinite(x); }) ||
        m[12] != 0.f || m[13] != 0.f || m[14] != 0.f || std::abs(m[15] - 1.f) > 1e-5f)
        return false;
    const auto basis = glm::dmat3(m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]);
    const double determinant = glm::determinant(basis);
    return std::isfinite(determinant) && determinant > 0.0;
}

VulkanGSTrainer::Camera restoreCamera(const MeasuredTrainSlotState& state) {
    VulkanGSTrainer::Camera camera{};
    camera.model = VulkanGSTrainer::Camera::PINHOLE;
    camera.w = static_cast<int>(state.width);
    camera.h = static_cast<int>(state.height);
    camera.fx = state.fx;
    camera.fy = state.fy;
    camera.cx = state.cx;
    camera.cy = state.cy;
    for (size_t r = 0; r < 4; ++r)
        for (size_t c = 0; c < 4; ++c)
            camera.world_view_transform[c][r] = state.world_to_camera_normalized[4 * r + c];
    return camera;
}
}  // namespace

std::array<size_t, 2> measuredTrainSlotByteSizes(uint32_t width, uint32_t height,
    MeasuredCheckpointProfile profile, uint32_t depth_width, uint32_t depth_height) {
    if (!validSlotGrid(width, height))
        throw std::invalid_argument("Measured checkpoint slot grid is out of range");
    const auto pixels = static_cast<size_t>(width) * height;
    if (profile == MeasuredCheckpointProfile::AlignedFp32)
        return {4 * pixels, 2 * pixels * sizeof(float)};
    if (profile != MeasuredCheckpointProfile::PackedU16 || !validSlotGrid(depth_width, depth_height))
        throw std::invalid_argument("Measured checkpoint packed depth grid or format is invalid");
    const auto depth_pixels = static_cast<size_t>(depth_width) * depth_height;
    return {4 * pixels, ((depth_pixels + 1) / 2) * sizeof(uint32_t)};
}

bool validMeasuredTrainSlotState(const MeasuredTrainSlotState& state) {
    if (!validSlotCamera(state))
        return false;
    const auto profile = static_cast<MeasuredCheckpointProfile>(state.depth_format);
    const bool packed = profile == MeasuredCheckpointProfile::PackedU16;
    if (packed ? !validSlotGrid(state.depth_width, state.depth_height)
               : (profile != MeasuredCheckpointProfile::AlignedFp32 || state.depth_width || state.depth_height))
        return false;
    const auto sizes = measuredTrainSlotByteSizes(state.width, state.height, profile,
                                                  state.depth_width, state.depth_height);
    if (state.rgba.size() != sizes[0] || state.depth_weight.size() != sizes[1])
        return false;
    if (packed) {
        const auto depth_pixels = static_cast<size_t>(state.depth_width) * state.depth_height;
        return depth_pixels % 2 == 0 || (state.depth_weight[sizes[1] - 2] == 0 && state.depth_weight.back() == 0);
    }
    for (size_t offset = 0; offset < sizes[1]; offset += 2 * sizeof(float)) {
        float pair[2];
        std::memcpy(pair, state.depth_weight.data() + offset, sizeof(pair));
        if (!std::isfinite(pair[0]) || pair[0] < 0.f || pair[1] != (pair[0] > 0.f ? 1.f : 0.f))
            return false;
    }
    return true;
}

MeasuredTrainSlotState MeasuredTrainSlotTransfer::capture(VulkanGSTrainer& trainer, size_t slot,
                                                          MeasuredCheckpointProfile profile) {
    if (!MeasuredMapTransfer::settledProfile(trainer) || trainer.dataset_val.size() != 1 ||
        slot >= trainer.dataset_train.size())
        throw std::invalid_argument("Expected a settled measured training slot");
    const auto& image = trainer.dataset_train[slot];
    const auto& camera = image.camera;
    const bool packed = profile == MeasuredCheckpointProfile::PackedU16;
    if (camera.model != VulkanGSTrainer::Camera::PINHOLE || !image.mask_path.empty() || !image.has_depth ||
        image.depth_format != static_cast<uint32_t>(profile) || !validSlotGrid(camera.w, camera.h) ||
        (!packed && (image.depth_width != static_cast<uint32_t>(camera.w) ||
                     image.depth_height != static_cast<uint32_t>(camera.h))))
        throw std::invalid_argument("Measured checkpoint slot camera or depth format is unsupported");

    MeasuredTrainSlotState state{};
    state.slot = slot;
    state.source_id = image.image_path;
    state.width = camera.w;
    state.height = camera.h;
    state.fx = camera.fx;
    state.fy = camera.fy;
    state.cx = camera.cx;
    state.cy = camera.cy;
    for (size_t r = 0; r < 4; ++r)
        for (size_t c = 0; c < 4; ++c)
            state.world_to_camera_normalized[4 * r + c] = camera.world_view_transform[c][r];
    if (!validSlotCamera(state))
        throw std::invalid_argument("Measured checkpoint slot calibration is invalid");
    state.depth_format = image.depth_format;
    if (packed) {
        state.depth_width = image.depth_width;
        state.depth_height = image.depth_height;
    }
    const auto sizes = measuredTrainSlotByteSizes(state.width, state.height, profile,
                                                  state.depth_width, state.depth_height);
    const std::array buffers{&image.buffer.deviceBuffer, &image.depth_weight.deviceBuffer};
    const std::array output{&state.rgba, &state.depth_weight};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (buffers[i]->buffer == VK_NULL_HANDLE || buffers[i]->size != sizes[i])
            throw std::runtime_error("Measured checkpoint slot has incomplete device payloads");
        output[i]->resize(sizes[i]);
    }
    const auto generation = trainer.get_map_generation();
    const auto slot_count = trainer.dataset_train.size();
    {
        auto submissions = std::make_unique<VulkanGSPipeline::SubmissionProbe>(trainer, true);
        const auto fences = PerfTimer::work_counters.fence_waits_total;
        size_t copies = 0;
        for (size_t i = 0; i < sizes.size(); ++i)
            copies += transferChunks(sizes[i], [&](size_t offset, size_t size) {
                trainer.downloadDeviceSlice(*buffers[i], offset, output[i]->data() + offset, size,
                    VulkanGSPipeline::DeviceReadbackSource::TransferWrite);
            });
        requireSettled(*submissions, fences, copies);
    }
    if (trainer.get_map_generation() != generation || trainer.dataset_train.size() != slot_count ||
        !validMeasuredTrainSlotState(state))
        throw std::runtime_error("Measured checkpoint slot changed or had invalid device payloads");
    return state;
}

uint64_t MeasuredTrainSlotTransfer::upload(VulkanGSTrainer& candidate, const MeasuredTrainSlotState& state) {
    if (!validMeasuredTrainSlotState(state) || !MeasuredMapTransfer::settledProfile(candidate) ||
        candidate.ago_last_step_ != 0 || candidate.dataset_val.size() != 1 ||
        state.slot != candidate.dataset_train.size())
        throw std::invalid_argument("Expected the next historical slot on an unpublished seed candidate");
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    candidate.readPhysicalDeviceIdentity(properties);
    if (std::max(state.rgba.size(), state.depth_weight.size()) > properties.properties.limits.maxStorageBufferRange)
        throw std::invalid_argument("Measured checkpoint slot exceeds native storage limits");
    VulkanGSTrainer::DatasetImage image;
    image.image_path = state.source_id;
    image.camera = restoreCamera(state);
    image.depth_width = state.depth_format ? state.depth_width : state.width;
    image.depth_height = state.depth_format ? state.depth_height : state.height;
    image.depth_format = state.depth_format;
    image.has_depth = true;
    const std::array buffers{&image.buffer.deviceBuffer, &image.depth_weight.deviceBuffer};
    const std::array payloads{&state.rgba, &state.depth_weight};
    std::vector<uint8_t> verify(kTransferChunkBytes);
    candidate.retired_buffers.reserve(candidate.retired_buffers.size() + buffers.size());
    auto submissions = std::make_unique<VulkanGSPipeline::SubmissionProbe>(candidate, true);
    const auto fences = PerfTimer::work_counters.fence_waits_total;
    const auto generation = candidate.get_map_generation();
    try {
        size_t copies = 0;
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto& bytes = *payloads[i];
            candidate.resizeDeviceBuffer(*buffers[i], bytes.size());
            copies += transferChunks(bytes.size(), [&](size_t offset, size_t size) {
                candidate.uploadDeviceSlice(*buffers[i], offset, bytes.data() + offset, size);
            });
        }
        {
            DeviceGuard guard(&candidate);
            candidate.bufferMemoryBarrier({{*buffers[0], VulkanGSPipeline::TRANSFER_WRITE},
                                           {*buffers[1], VulkanGSPipeline::TRANSFER_WRITE}},
                                          VulkanGSPipeline::TRANSFER_COMPUTE_SHADER_READ);
        }
        for (size_t i = 0; i < buffers.size(); ++i) {
            const auto& bytes = *payloads[i];
            copies += transferChunks(bytes.size(), [&](size_t offset, size_t size) {
                candidate.downloadDeviceSlice(*buffers[i], offset, verify.data(), size,
                    VulkanGSPipeline::DeviceReadbackSource::TransferWrite);
                if (std::memcmp(verify.data(), bytes.data() + offset, size) != 0)
                    throw std::runtime_error("Measured checkpoint slot device readback differs");
            });
        }
        requireSettled(*submissions, fences, copies + 1);
        if (candidate.get_map_generation() != generation || candidate.dataset_train.size() != state.slot ||
            candidate.dataset_val.size() != 1)
            throw std::runtime_error("Measured checkpoint camera ownership changed during transfer");
        candidate.dataset_train.push_back(std::move(image));
        return submissions->count;
    } catch (...) {
        // A failed fence or submit can leave ownership uncertain. This candidate
        // must retire the local buffers only after the outer checked drain.
        for (const auto* buffer : buffers)
            if (buffer->buffer != VK_NULL_HANDLE)
                candidate.retireDeviceBuffer(*buffer);
        throw;
    }
}

}  // namespace vksplat::native
