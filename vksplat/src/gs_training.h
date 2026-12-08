#pragma once

#include "gs_trainer.h"

// Shared training state and orchestration. Callers own command-queue serialization.
class VulkanGSTraining {
public:
    VulkanGSTrainer trainer;
    VulkanGSRendererUniforms uniforms;
    VulkanGSPipelineBuffers buffers;
    TrainerConfig config;

    bool isect_capacity_forced = false;  // test hook: skip the proactive capacity growth once
    size_t last_isects = 0;  // intersection count of the last gated step (sizes the next batch)
    const _VulkanBuffer* current_train_depth_buf = nullptr;  // active frame's depth+weight GPU buffer when D1 depth loss is enabled
    enum class PerSplatProbeMode { Off, Legacy, Deterministic, Windowed, ExtendedWindowed, StreamingWindowed, StreamingWindowedPackedDepth };
    PerSplatProbeMode persplat_probe_mode_ = PerSplatProbeMode::Off;
    size_t persplat_probe_max_windows_ = 0;
    size_t persplat_probe_scratch_budget_ = 0;
    bool persplat_probe_allow_legacy_group_freeze_ = false;
    bool persplat_probe_completed_ = false;
    int persplat_probe_step_ = 0;
    uint64_t persplat_probe_generation_ = 0;
    uint64_t persplat_probe_forward_passes_ = 0;
    uint64_t persplat_probe_fence_waits_ = 0;
    uint64_t persplat_probe_submissions_ = 0;
    uint64_t persplat_probe_timestamp_queries_ = 0;
    uint32_t persplat_probe_peak_timestamp_queries_ = 0;
    size_t persplat_probe_slot_ = 0;
    DeterministicBackward::WindowLayout persplatProbeWindowLayout() const;

    void projection_forward(bool profile_counters = false, bool count_provenance = false);
    void process_tiles(const VkPhysicalDeviceLimits* render_limits = nullptr);
    void rasterize_forward();
    void rasterize_backward(bool probe = false);
    void forward();
    void render_rgbd(const VkPhysicalDeviceLimits* render_limits = nullptr);
    void copy_rendered_rgbd(float* rgb, float* depth_expected, float* depth_first_surface, float* alpha) const;
    void backward_optimize(int step, bool profile = false, bool probe = false, bool record_work_elim = false);
    void compute_pixel_loss_grad(size_t train_idx, int step);
    void post_backward_step(int step);
    void set_train_image(size_t train_idx);
    void set_render_exclude_flags(bool enable_gpu_counters = false, bool enable_provenance_vis = false);
    void set_freeze_flags();
    void begin_step(size_t train_idx, int step);
    float train_step_sync(size_t train_idx, int step, bool measure_loss = false, bool settle_empty_view = false,
                          bool record_work_elim = false);
    void train_step_gated(size_t train_idx, int step, uint32_t step_in_batch, bool measure_loss = false);
    float train_steps_gated(
        const std::vector<int>& indices,
        int first_step,
        size_t begin,
        size_t count,
        bool measure_loss = false
    );
    float train_steps_unlocked(const std::vector<int>& indices, int first_step);
};
