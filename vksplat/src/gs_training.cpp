#include "gs_training.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace {
void handleTrainingError(const VulkanGSTrainer& trainer, [[maybe_unused]] const std::runtime_error& error,
                         [[maybe_unused]] const char* stage) {
    if (trainer.requiresStrictResults())
        throw;
    _THROW_ERROR(std::string(error.what()) + ". trainer." + stage + " failed");
}
}  // namespace

void VulkanGSTraining::projection_forward(bool profile_counters, bool count_provenance) {
    uniforms.num_splats = (uint32_t)buffers.num_splats;
    set_render_exclude_flags(profile_counters, count_provenance);
    try {
        size_t alloc_reserve = config.strategy == TrainerConfig::Strategy::MCMC ?
            config.mcmc_alloc_cap() : 0;
        trainer.executeProjectionForward(uniforms, buffers, alloc_reserve);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeProjectionForward");
    }
}

void VulkanGSTraining::process_tiles(const VkPhysicalDeviceLimits* render_limits) {
    auto deviceGuard = DeviceGuard(&trainer);

    // calculate index buffer offset (prefix sum)
    try {
        trainer.executeCalculateIndexBufferOffset(buffers);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeCalculateIndexBufferOffset");
    }
    if (buffers.num_indices == 0)
        return;
    if (render_limits) {
        const size_t tiles = static_cast<size_t>(uniforms.grid_width) * uniforms.grid_height;
        trainer.checkRasterSortCapacity(buffers, tiles, *render_limits, false);
    }

    // generate keys
    try {
        trainer.executeGenerateKeys(uniforms, buffers);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeGenerateKeys");
    }

    // sorting
    try {
        trainer.executeSort(uniforms, buffers, -1);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeSort");
    }

    // compute tile ranges
    try {
        trainer.executeComputeTileRanges(uniforms, buffers);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeComputeTileRanges");
    }

}

void VulkanGSTraining::rasterize_forward() {
    try {
        if (uniforms.depth_loss_scale > 0.0f) {
            trainer.executeRasterizeForwardDepth(uniforms, buffers);
        } else {
            trainer.executeRasterizeForward(uniforms, buffers);
        }
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeRasterizeForward");
    }
}

DeterministicBackward::WindowLayout VulkanGSTraining::persplatProbeWindowLayout() const {
    using Layout = DeterministicBackward::WindowLayout;
    if (persplat_probe_mode_ == PerSplatProbeMode::StreamingWindowed ||
        persplat_probe_mode_ == PerSplatProbeMode::StreamingWindowedPackedDepth)
        return Layout::Streaming;
    return persplat_probe_mode_ == PerSplatProbeMode::ExtendedWindowed ? Layout::Extended : Layout::Standard;
}

void VulkanGSTraining::rasterize_backward(bool probe) {
    set_freeze_flags();
    try {
        if (probe) {
            if (persplat_probe_allow_legacy_group_freeze_)
                persplat_probe_generation_ = trainer.get_map_generation();
            trainer.executePerSplatBackwardProbe(uniforms, buffers, current_train_depth_buf,
                persplat_probe_mode_ != PerSplatProbeMode::Legacy, config.external_strategy_mode,
                persplat_probe_max_windows_, persplat_probe_scratch_budget_,
                persplatProbeWindowLayout(), persplat_probe_allow_legacy_group_freeze_,
                persplat_probe_mode_ == PerSplatProbeMode::StreamingWindowedPackedDepth);
        } else {
            trainer.executeRasterizeBackward(uniforms, buffers, current_train_depth_buf);
        }
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeRasterizeBackward");
    }
}

void VulkanGSTraining::forward() {
    auto deviceGuard = DeviceGuard(&trainer);
    projection_forward();
    process_tiles();
    rasterize_forward();
}

void VulkanGSTraining::render_rgbd(const VkPhysicalDeviceLimits* render_limits) {
    const size_t pixels = static_cast<size_t>(uniforms.image_height) * uniforms.image_width;
    if (!buffers.num_splats || !pixels)
        return;
    {
        auto deviceGuard = DeviceGuard(&trainer);
        projection_forward();
        process_tiles(render_limits);
        trainer.executeRasterizeForwardDepth(uniforms, buffers);
    }
    for (auto* buffer : {&buffers.pixel_state, &buffers.pixel_depth}) {
        if (trainer.requiresStrictResults()) {
            const size_t values = 4 * pixels;
            if (buffer->deviceSize() < values)
                throw std::runtime_error("Incomplete device RGB-D render");
            buffer->resize(values);
            trainer.downloadDeviceSlice(buffer->deviceBuffer, 0, buffer->data(), values * sizeof(float),
                VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
        } else {
            trainer.copyFromDevice(*buffer);
        }
    }
}

void VulkanGSTraining::copy_rendered_rgbd(
    float* rgb, float* depth_expected, float* depth_first_surface, float* alpha
) const {
    const size_t pixels = static_cast<size_t>(uniforms.image_height) * uniforms.image_width;
    if (!buffers.num_splats || !pixels) {
        std::fill_n(rgb, 3 * pixels, 0.0f);
        for (auto* channel : {depth_expected, depth_first_surface, alpha})
            std::fill_n(channel, pixels, 0.0f);
        return;
    }
    const float inv_scale = 1.0f / trainer.get_world_to_normalized_scale();
    const float* color = buffers.pixel_state.data();
    const float* depth = buffers.pixel_depth.data();
    for (size_t i = 0; i < pixels; ++i) {
        depth_expected[i] = depth[4 * i] * inv_scale;
        depth_first_surface[i] = depth[4 * i + 1] * inv_scale;
        alpha[i] = depth[4 * i + 2];
        std::copy_n(color + 4 * i, 3, rgb + 3 * i);
    }
}

void VulkanGSTraining::backward_optimize(int step, bool profile, bool probe, bool record_work_elim) {
    auto deviceGuard = DeviceGuard(&trainer);

    if (profile) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_BwdStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    rasterize_backward(probe);
    if (profile) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_BwdEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_OptStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

    if (record_work_elim) {
        trainer.recordWorkEliminationSnapshot(false);
    }
    try {
        trainer.executeFusedProjectionBackwardOptimizerStep(config, uniforms, buffers, step+1);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeFusedProjectionBackwardOptimizerStep");
    }
    if (record_work_elim) {
        trainer.recordWorkEliminationSnapshot(true);
    }
    if (profile) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_OptEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
}

void VulkanGSTraining::compute_pixel_loss_grad(size_t train_idx, int step) {
    auto deviceGuard = DeviceGuard(&trainer);
    if (!trainer.gateActive() && buffers.num_indices == 0)
        return;
    try {
        trainer.executeComputeSSIMGradient(config, uniforms, buffers, train_idx, step);
    } catch (const std::runtime_error& err) {
        handleTrainingError(trainer, err, "executeComputeSSIMGradient");
    }
}

void VulkanGSTraining::post_backward_step(int step) {
    if (config.external_strategy_mode) {
        return;
    }
    if (config.strategy == TrainerConfig::Strategy::Default) {
        try {
            trainer.executeDefaultPostBackward(config, uniforms, buffers, step);
        } catch (const std::runtime_error& err) {
            handleTrainingError(trainer, err, "executeDefaultPostBackward");
        }
    }
    else if (config.strategy == TrainerConfig::Strategy::MCMC) {
        try {
            trainer.executeMCMCPostBackward(config, uniforms, buffers, step);
        } catch (const std::runtime_error& err) {
            handleTrainingError(trainer, err, "executeMCMCPostBackward");
        }
    }
}

void VulkanGSTraining::set_train_image(size_t train_idx) {
    trainer.get_train_camera(train_idx, uniforms);
    uniforms.use_tile_list = 0;
    current_train_depth_buf = nullptr;
}

// S104: Tells projection_forward whether any group/splat is marked FROZEN_INVISIBLE (render-excluded)
// and whether device-side GPU workload counters (bit 2) are active for this step.
void VulkanGSTraining::set_render_exclude_flags(bool enable_gpu_counters, bool enable_provenance_vis) {
    uint32_t flags = 0u;
    for (uint32_t state : buffers.group_state) {
        if (state == 4u) {
            flags |= 1u;
            break;
        }
    }
    if (trainer.has_any_frozen_invisible_splat()) {
        flags |= 2u;
    }
    uniforms.num_groups = (uint32_t)buffers.group_state.size();
    if ((flags & 3u) != 0u) {
        auto deviceGuard = DeviceGuard(&trainer);
        trainer.ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
        uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
    }
    if (enable_gpu_counters) {
        flags |= 4u;
    }
    if (enable_provenance_vis && trainer.getProvenanceCountersEnabled() && buffers.num_splats > 0) {
        auto deviceGuard = DeviceGuard(&trainer);
        trainer.ensureProvenanceBuffersOnDevice(buffers, buffers.num_splats);
        flags |= 8u;
    }
    uniforms.render_exclude_flags = flags;
}

// Tells the raster backward which frozen groups exist so that it skips their gradient atomics. The group
// table is a small host mirror; the device tables are made resident here (inside the open batch if any).
void VulkanGSTraining::set_freeze_flags() {
    uint32_t flags = 0;
    if (config.freeze_skip_backward) {
        const bool protect_locked = config.mcmc_protect_structural_groups || config.external_strategy_mode;
        for (uint32_t state : buffers.group_state) {
            if (state == 1u) flags |= 1u;
            else if (state == 2u && protect_locked) flags |= 2u;
            else if (state == 3u || state == 4u) flags |= 2u;
        }
        if (!trainer.get_splat_states().empty())
            flags |= 4u;
    }
    uniforms.freeze_flags = flags;
    uniforms.num_groups = (uint32_t)buffers.group_state.size();
    if (flags) {
        auto deviceGuard = DeviceGuard(&trainer);
        trainer.ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
        uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
    }
}

// per-step uniforms shared by the synchronous and the gated path
void VulkanGSTraining::begin_step(size_t train_idx, int step) {
    set_train_image(train_idx);
    const int kShDegreeInterval = 1000;
    uniforms.active_sh = (config.max_sh_degree_override >= 0)
        ? std::min(step / kShDegreeInterval, config.max_sh_degree_override)
        : std::min(step / kShDegreeInterval, 3);
    uniforms.step = step;
    // sentinel: every sparse_full_every-th step is dense so converged tiles are re-verified
    uniforms.use_tile_list = config.sparse_tile_quantile > 0.0f && config.sparse_full_every > 1 &&
                             step % config.sparse_full_every != 0;
    uniforms.ago_telemetry_enabled = trainer.get_ago_telemetry_enabled() ? 1u : 0u;
    if (trainer.frame_has_depth_loss(train_idx)) {
        const float n_pix = static_cast<float>(std::max<uint32_t>(1u, uniforms.image_height * uniforms.image_width));
        uniforms.depth_loss_scale = trainer.get_depth_loss_weight() / n_pix;
        uniforms.depth_huber_delta = trainer.get_depth_huber_delta();
        uniforms.depth_inv_scale = 1.0f / trainer.get_world_to_normalized_scale();
        uniforms.depth_height = trainer.get_train_depth_height(train_idx);
        uniforms.depth_width = trainer.get_train_depth_width(train_idx);
        uniforms.depth_format = trainer.get_train_depth_format(train_idx);
        uniforms.depth_pad = 0u;
        current_train_depth_buf = trainer.get_train_depth_buffer(train_idx);
    } else {
        uniforms.depth_loss_scale = 0.0f;
        uniforms.depth_huber_delta = 0.15f;
        uniforms.depth_inv_scale = 1.0f;
        uniforms.depth_height = 0u;
        uniforms.depth_width = 0u;
        uniforms.depth_format = 0u;
        uniforms.depth_pad = 0u;
        current_train_depth_buf = nullptr;
    }
}

// Steps with host-visible work (densify, prune, reset, Morton sort) and calls made inside an open
// command batch: the intersection count is read back mid-forward (one extra fence per step).
float VulkanGSTraining::train_step_sync(
    size_t train_idx, int step, bool measure_loss, bool settle_empty_view, bool record_work_elim
) {
    const bool probe = persplat_probe_mode_ != PerSplatProbeMode::Off;
    using Layout = DeterministicBackward::WindowLayout;
    const auto layout = persplatProbeWindowLayout();
    VulkanGSPipeline::ScopedStrictResults strict_results(trainer, layout == Layout::Streaming);
    VulkanGSPipeline::SubmissionProbe submissions(
        trainer, probe, layout != Layout::Standard);
    const auto fences_before = probe ? PerfTimer::work_counters.fence_waits_total : 0;
    if (probe)
        persplat_probe_completed_ = false;
    size_t streaming_tiles = 0;
    // Refuse the worst-case signed prefix extent before projection or any scan.
    if (layout == Layout::Streaming) {
        const auto& camera = trainer.get_train_image(train_idx).camera;
        if (camera.w <= 0 || camera.h <= 0)
            throw std::invalid_argument("invalid_streaming_grid");
        streaming_tiles = DeterministicBackward::streamingTileCount(camera.w, camera.h);
        if (const char* reason = DeterministicBackward::streamingExtentFallback(buffers.num_splats, streaming_tiles))
            throw std::invalid_argument(reason);
    }
    begin_step(train_idx, step);
    const bool profile = trainer.get_ago_stage_profiling();
    {
        auto deviceGuard = DeviceGuard(&trainer);

        if (profile) {
            trainer.resetAgoGpuCounters();
            trainer.resetAgoTimestamps(VulkanGSTrainer::kStageQ_ProjStart, 2u);
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_ProjStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        projection_forward(profile, trainer.getProvenanceCountersEnabled());
        if (profile) {
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_ProjEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }

        try {
            trainer.executeCalculateIndexBufferOffset(buffers);
        } catch (const std::runtime_error& err) {
            handleTrainingError(trainer, err, "executeCalculateIndexBufferOffset");
        }
        if (layout == Layout::Streaming)
            trainer.checkStreamingRasterCapacity(buffers, streaming_tiles);
        if (profile) {
            trainer.resetAgoTimestamps(VulkanGSTrainer::kStageQ_TileStart, 8u);
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_TileStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        if (buffers.num_indices > 0) {
            try {
                trainer.executeGenerateKeys(uniforms, buffers);
            } catch (const std::runtime_error& err) {
                handleTrainingError(trainer, err, "executeGenerateKeys");
            }
            try {
                trainer.executeSort(uniforms, buffers, -1);
            } catch (const std::runtime_error& err) {
                handleTrainingError(trainer, err, "executeSort");
            }
            try {
                trainer.executeComputeTileRanges(uniforms, buffers);
            } catch (const std::runtime_error& err) {
                handleTrainingError(trainer, err, "executeComputeTileRanges");
            }
        }
        if (profile) {
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_TileEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_FwdStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        rasterize_forward();
        if (profile) {
            trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_FwdEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }

        // The mixed provider can settle a camera outside the current map. Its
        // black render still has a measurable loss, with no backward or Adam work.
        if (settle_empty_view && buffers.num_indices == 0) {
            if (record_work_elim) {
                trainer.recordWorkEliminationSnapshot(false);
                trainer.recordWorkEliminationSnapshot(true);
            }
            trainer.recordBatchLossL1(uniforms, buffers);
        } else {
            compute_pixel_loss_grad(train_idx, step);
            if (measure_loss && (trainer.gateActive() || buffers.num_indices > 0))
                trainer.recordBatchLossL1(uniforms, buffers);
            backward_optimize(step, profile, probe, record_work_elim);
            post_backward_step(step);
        }
    }
    if (profile && !trainer.isCommandBatchInProgress()) {
        trainer.collectAgoStageTimings();
    }
    const float loss = measure_loss && !trainer.isCommandBatchInProgress()
        ? trainer.readBatchLossL1() : std::numeric_limits<float>::quiet_NaN();
    if (probe) {
        persplat_probe_step_ = step;
        persplat_probe_slot_ = train_idx;
        if (!persplat_probe_allow_legacy_group_freeze_)
            persplat_probe_generation_ = trainer.get_map_generation();
        persplat_probe_forward_passes_ = PerfTimer::work_counters.forward_passes;
        persplat_probe_fence_waits_ = PerfTimer::work_counters.fence_waits_total - fences_before;
        persplat_probe_submissions_ = submissions.count;
        persplat_probe_timestamp_queries_ = submissions.timestamp_queries;
        persplat_probe_peak_timestamp_queries_ = submissions.peak_timestamp_queries;
        persplat_probe_completed_ = true;
    }
    return loss;
}

// One step recorded into the open gated batch: no host readback and no fence; see step_gate.slang.
void VulkanGSTraining::train_step_gated(size_t train_idx, int step, uint32_t step_in_batch, bool measure_loss) {
    begin_step(train_idx, step);
    trainer.gateBeginStep(step_in_batch);
    const bool profile_step = trainer.get_ago_stage_profiling() && (step_in_batch == 0u);
    if (profile_step) {
        trainer.resetAgoGpuCounters();
        trainer.resetAgoStepStageTimestamps();
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_ProjStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    projection_forward(profile_step, trainer.getProvenanceCountersEnabled());
    if (profile_step) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_ProjEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_TileStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    const int backward_impl = trainer.sampleBackwardImpl();
    trainer.executeTilesDeferred(uniforms, buffers, trainer.buildGatePlan(uniforms, buffers, backward_impl));
    if (profile_step) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_TileEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_FwdStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    rasterize_forward();
    if (profile_step) {
        trainer.writeAgoTimestamp(VulkanGSTrainer::kStageQ_FwdEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    compute_pixel_loss_grad(train_idx, step);
    if (measure_loss) {
        trainer.recordBatchLossL1(uniforms, buffers);
    }
    backward_optimize(step, profile_step);
    post_backward_step(step);
}

// Runs `count` consecutive deferrable steps starting at indices[begin] in as few submits as possible
// (one, unless a descriptor/buffer change forces a split or a step overflows the intersection buffers).
// An overflowing step and every later step of the batch are skipped on the GPU without touching the
// parameters or optimizer state; the buffers are grown and the skipped steps are recorded again, so the
// result is exactly that of running the steps one by one.
float VulkanGSTraining::train_steps_gated(
    const std::vector<int>& indices,
    int first_step,
    size_t begin,
    size_t count,
    bool measure_loss
) {
    if (trainer.requiresStrictResults() && trainer.isCommandBatchInProgress())
        throw std::runtime_error("Checked gated training requires its own command batch");
    size_t done = 0;
    for (int attempt = 0; done < count; ++attempt) {
        if (attempt > 16)
            _THROW_ERROR_ALWAYS("gated training steps keep overflowing the intersection buffers");
        const size_t remaining = count - done;
        if (!isect_capacity_forced)
            trainer.ensureIsectCapacity(buffers, std::max<size_t>(
                {size_t(1) << 18, 16 * buffers.num_splats, last_isects + (last_isects >> 1)}));
        isect_capacity_forced = false;
        {
            auto deviceGuard = DeviceGuard(&trainer);
            trainer.gateBeginBatch();
            try {
                for (size_t j = 0; j < remaining; ++j)
                    train_step_gated(
                        (size_t)indices[begin + done + j],
                        first_step + (int)(begin + done + j),
                        (uint32_t)j,
                        measure_loss && (j + 1 == remaining)
                    );
            } catch (...) {
                if (!trainer.requiresStrictResults())
                    trainer.gateEndBatch();
                throw;
            }
            trainer.gateEndBatch();
        }  // submit + the one fence of the batch
        if (trainer.get_ago_stage_profiling()) {
            trainer.collectAgoStageTimings();
        }
        const auto result = trainer.gateResult();
        auto& w = PerfTimer::work_counters;
        for (uint32_t i = 0; i < result.steps_done; ++i) {
            w.forward_passes++;
            w.tile_intersections_total += result.isects[i];
            w.tile_intersections_last = result.isects[i];
            w.tile_intersections_max = std::max<uint64_t>(w.tile_intersections_max, result.isects[i]);
            last_isects = result.isects[i];
        }
        if (result.steps_done > 0)
            buffers.num_indices = last_isects;
        done += result.steps_done;
        if (result.overflow) {
            w.gate_overflows++;
            w.gate_steps_redone += remaining - result.steps_done;
            trainer.ensureIsectCapacity(buffers, result.needed + (result.needed >> 1));
        }
        else if (result.steps_done != remaining) {
            trainer.waitIdle();
            const auto retry_res = trainer.gateResult();
            if (retry_res.overflow) {
                w.gate_overflows++;
                w.gate_steps_redone += remaining - retry_res.steps_done;
                done += retry_res.steps_done - result.steps_done;
                trainer.ensureIsectCapacity(buffers, retry_res.needed + (retry_res.needed >> 1));
            } else if (retry_res.steps_done == remaining) {
                for (uint32_t i = result.steps_done; i < retry_res.steps_done; ++i) {
                    w.forward_passes++;
                    w.tile_intersections_total += retry_res.isects[i];
                    w.tile_intersections_last = retry_res.isects[i];
                    w.tile_intersections_max = std::max<uint64_t>(w.tile_intersections_max, retry_res.isects[i]);
                    last_isects = retry_res.isects[i];
                }
                if (retry_res.steps_done > 0)
                    buffers.num_indices = last_isects;
                done += retry_res.steps_done - result.steps_done;
            } else {
                _THROW_ERROR_ALWAYS(
                    "gated batch stopped without an overflow (steps_done=" +
                    std::to_string(retry_res.steps_done) + "/" + std::to_string(remaining) + ")"
                );
            }
        }
    }
    return measure_loss ? trainer.readBatchLossL1() : std::numeric_limits<float>::quiet_NaN();
}

float VulkanGSTraining::train_steps_unlocked(const std::vector<int>& indices, int first_step) {
    const bool probe = persplat_probe_mode_ != PerSplatProbeMode::Off;
    if (probe && (indices.size() != 1 || trainer.isCommandBatchInProgress()))
        throw std::runtime_error("PerSplat probe needs exactly one slot in its own synchronous command batch");
    if (indices.empty()) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (!trainer.isCommandBatchInProgress()) {
        if (config.sparse_tile_quantile > 0.0f) {
            size_t tiles = 0;
            for (int idx : indices)
                tiles = std::max(tiles, trainer.train_tile_count((size_t)idx));
            trainer.ensureLossReadbackBuffers(tiles);
        } else {
            trainer.ensureLossReadbackBuffers(trainer.train_tile_count((size_t)indices.back()));
        }
    } else if (config.sparse_tile_quantile > 0.0f) {
        size_t tiles = 0;
        for (int idx : indices)
            tiles = std::max(tiles, trainer.train_tile_count((size_t)idx));
        trainer.ensureSparseTileBuffers(tiles);
    }
    float last_loss = std::numeric_limits<float>::quiet_NaN();
    size_t i = 0;
    while (i < indices.size()) {
        const int step = first_step + (int)i;
        if (probe || buffers.num_splats == 0 || trainer.isCommandBatchInProgress() || !trainer.stepIsDeferrable(config, step)) {
            const bool is_last = (i + 1 == indices.size());
            const float step_loss = train_step_sync((size_t)indices[i], step, is_last);
            if (is_last) {
                last_loss = step_loss;
            }
            ++i;
            continue;
        }
        size_t count = 1;
        while (i + count < indices.size() && count < VulkanGSTrainer::kGateMaxSteps &&
               trainer.stepIsDeferrable(config, step + (int)count))
            ++count;
        const bool is_last = (i + count == indices.size());
        const float batch_loss = train_steps_gated(indices, first_step, i, count, is_last);
        if (is_last) {
            last_loss = batch_loss;
        }
        i += count;
    }
    return last_loss;
}
