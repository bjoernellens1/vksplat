#pragma once

#include "gs_training.h"

class ScopedNativeRenderView {
public:
    explicit ScopedNativeRenderView(VulkanGSTraining& training)
        : training_(training), uniforms_(training.uniforms), depth_(training.current_train_depth_buf) {}
    ~ScopedNativeRenderView() {
        training_.uniforms = uniforms_;
        training_.current_train_depth_buf = depth_;
    }
    ScopedNativeRenderView(const ScopedNativeRenderView&) = delete;
    ScopedNativeRenderView& operator=(const ScopedNativeRenderView&) = delete;
private:
    VulkanGSTraining& training_;
    const VulkanGSRendererUniforms uniforms_;
    const _VulkanBuffer* const depth_;
};

inline bool calibratedRenderExtentFits(const VulkanGSRendererUniforms& view, size_t rows,
                                       const VkPhysicalDeviceLimits& limits) {
    const size_t tiles = static_cast<size_t>(view.grid_width) * view.grid_height;
    const size_t pixels = static_cast<size_t>(view.image_width) * view.image_height;
    // The global tile prefix is signed int32. Each row contributes at most
    // once to each tile. Color and depth use four float lanes per pixel.
    return tiles && rows <= INT32_MAX / tiles &&
        rows <= static_cast<uint64_t>(limits.maxComputeWorkGroupCount[0]) * SUBGROUP_SIZE &&
        view.grid_width <= limits.maxComputeWorkGroupCount[0] &&
        view.grid_height <= limits.maxComputeWorkGroupCount[1] &&
        pixels <= limits.maxStorageBufferRange / (4 * sizeof(float));
}
