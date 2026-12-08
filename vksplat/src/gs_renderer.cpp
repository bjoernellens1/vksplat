#include "gs_renderer.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>

#include <fstream>
#include <memory>
#include <csignal>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif


VulkanGSRenderer::VulkanGSRenderer()
    : VulkanGSPipeline() {
}

VulkanGSRenderer::~VulkanGSRenderer() {
    closeCommandBatchForTeardown();
    cleanup();
}

void VulkanGSRenderer::cleanup() {
    destroyHostReadbackBuffer(loss_host_buffer_, loss_host_memory_);
    loss_host_ptr_ = nullptr;
    loss_host_capacity_ = 0;
    last_loss_recorded_ = false;
    for (auto* b : {&sparse_residual, &sparse_mask, &sparse_active_tiles, &sparse_args, &sparse_counters, &ago_gpu_counters_buf_, &prov_dummy_buf_})
        destroyBuffer(*b);
    destroyBuffer(ordered_backward_tile_);
    for (auto* buffer : backwardProbeScratch())
        destroyBuffer(*buffer);
    sparse_capacity = 0;
    destroyBuffer(ago_contrib_step_buf_.deviceBuffer);
    ago_contrib_step_buf_.clear();
    ago_contrib_step_buf_.shrink_to_fit();
    destroyBuffer(ago_abs_grad_step_buf_.deviceBuffer);
    ago_abs_grad_step_buf_.clear();
    ago_abs_grad_step_buf_.shrink_to_fit();
    VulkanGSPipeline::cleanup();
}


VulkanGSPipeline::DeviceRequirement VulkanGSRenderer::getDeviceRequirement() {
    const uint32_t minSharedMemory = ([=]() -> uint32_t {
        static constexpr uint32_t TILE_SIZE = TILE_HEIGHT*TILE_WIDTH;
        uint32_t raster_backward_0 = TILE_SIZE*(9+1+1)*4;  // per pixel
        uint32_t raster_backward_1 = TILE_SIZE*(4+4+1)*4;  // per splat
        // uint32_t raster_backward_2 = TILE_SIZE*(1+2+4+4+6+2*8+4)*4;  // tensor 0 8 0
        // uint32_t raster_backward_3 = TILE_SIZE*(1+2+4+4+6+2*8+4+6)*4;  // tensor 0 8 8
        // uint32_t raster_backward_4 = TILE_SIZE*(1+2+4+4+2*16+4)*4;  // tensor 1 16 0
        uint32_t ssim = (26*27*4 + 26*17*4)*4;  // tiles of the SSIM stages (stats: 26*27*2 + 2 + 26*17*4 floats)
        uint32_t radix_sort_rts = 4096*sizeof(sortingKey_t)+256*4;
        return std::max({
            raster_backward_0, raster_backward_1,
            // raster_backward_2, raster_backward_3, raster_backward_4,
            ssim, radix_sort_rts
        });
    })();
    return DeviceRequirement{
        { 12*16777216/256, 4096/std::min(TILE_HEIGHT,TILE_WIDTH), 1 },
        { 1024, 1*std::max(TILE_HEIGHT,TILE_WIDTH), 1 },
        minSharedMemory
    };
}


void VulkanGSRenderer::initialize(const ShaderInputs &spirv_paths, int device_id, bool strict) {

    VulkanGSPipeline::initialize(device_id, strict);
    const std::array<const char*, 8> probe_shaders = {
        "rasterize_backward_per_splat_partials", "deterministic_backward_keys", "deterministic_backward_gather",
        "rasterize_backward_per_splat_window_partials", "deterministic_backward_window_keys",
        "deterministic_backward_window_gather",
        DeterministicBackward::kOrderedDepthPartialsShader, DeterministicBackward::kOrderedDepthGatherShader};
    for (size_t i = 0; i < probe_shaders.size(); ++i) {
        const auto shader = spirv_paths.find(probe_shaders[i]);
        backward_probe_shaders_[i] = shader == spirv_paths.end() ? ShaderInput{} : shader->second;
    }
    
    createComputePipeline(pipeline_projection_forward, spirv_paths.at("projection_forward"));
    createComputePipeline(pipeline_generate_keys, spirv_paths.at("generate_keys"));
    createComputePipeline(pipeline_step_gate, spirv_paths.at("step_gate"));
    createGateBuffers();
    createComputePipeline(pipeline_sparse_residual, spirv_paths.at("sparse_tile_residual"));
    createComputePipeline(pipeline_sparse_select, spirv_paths.at("sparse_tile_select"));
    createBuffer(4 * sizeof(uint32_t), sparse_args);
    createBuffer(sizeof(uint32_t), sparse_counters);
    createBuffer(kAgoGpuCounterCount * sizeof(uint32_t), ago_gpu_counters_buf_);
    createBuffer(sizeof(uint32_t), prov_dummy_buf_);
    {
        DEVICE_GUARD;
        vkCmdFillBuffer(command_buffer, sparse_counters.buffer, 0, sizeof(uint32_t), 0);
        vkCmdFillBuffer(command_buffer, ago_gpu_counters_buf_.buffer, 0, kAgoGpuCounterCount * sizeof(uint32_t), 0);
        vkCmdFillBuffer(command_buffer, prov_dummy_buf_.buffer, 0, sizeof(uint32_t), 0);
    }
    ensureLossReadbackBuffers(4096);
    for (int i = 0; i < 2; ++i) {
        createComputePipeline(pipeline_compute_tile_ranges[i], spirv_paths.at("compute_tile_ranges"));
        createComputePipeline(pipeline_rasterize_forward[i], spirv_paths.at("rasterize_forward"));
        createComputePipeline(pipeline_rasterize_forward_depth[i], spirv_paths.at("rasterize_forward_depth"));
        createComputePipeline(pipeline_rasterize_backward[0][i], spirv_paths.at("rasterize_backward_0"));
        createComputePipeline(pipeline_rasterize_backward[1][i], spirv_paths.at("rasterize_backward_1"));
        createComputePipeline(pipeline_rasterize_backward[2][i], spirv_paths.at("rasterize_backward_2"), 35840);
        createComputePipeline(pipeline_rasterize_backward[3][i], spirv_paths.at("rasterize_backward_3"), 41984);
        createComputePipeline(pipeline_rasterize_backward[4][i], spirv_paths.at("rasterize_backward_4"), 35840);
    }
    createComputePipeline(pipeline_cumsum.single_pass, spirv_paths.at("cumsum_single_pass"));
    createComputePipeline(pipeline_cumsum.block_scan, spirv_paths.at("cumsum_block_scan"));
    createComputePipeline(pipeline_cumsum.scan_block_sums, spirv_paths.at("cumsum_scan_block_sums"));
    createComputePipeline(pipeline_cumsum.add_block_offsets, spirv_paths.at("cumsum_add_block_offsets"));
    createComputePipeline(pipeline_sorting_1.upsweep, spirv_paths.at("radix_sort/upsweep"));
    createComputePipeline(pipeline_sorting_1.spine, spirv_paths.at("radix_sort/spine"));
    createComputePipeline(pipeline_sorting_1.downsweep, spirv_paths.at("radix_sort/downsweep"));
    createComputePipeline(pipeline_sorting_2.upsweep, spirv_paths.at("radix_sort/upsweep"));
    createComputePipeline(pipeline_sorting_2.spine, spirv_paths.at("radix_sort/spine"));
    createComputePipeline(pipeline_sorting_2.downsweep, spirv_paths.at("radix_sort/downsweep"));
    createComputePipeline(pipeline_sum, spirv_paths.at("sum"));
    createComputePipeline(pipeline_where, spirv_paths.at("where"));

}


void VulkanGSRenderer::executeProjectionForward(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    size_t alloc_reserve
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::ProjectionForward> timer(this);

    size_t num_splats = buffers.num_splats;

    std::vector<std::pair<_VulkanBuffer, BarrierMask>> proj_barriers = {
        { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
        { buffers.sh_coeffs.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
        { buffers.rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
        { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
    };
    const bool has_render_exclude = (uniforms.render_exclude_flags & 3u) != 0u;
    const bool gpu_counters_enabled = (uniforms.render_exclude_flags & 4u) != 0u;
    const bool prov_vis_enabled = (uniforms.render_exclude_flags & 8u) != 0u &&
                                  buffers.prov_vis_counts.deviceBuffer.buffer != VK_NULL_HANDLE &&
                                  buffers.prov_vis_counts.deviceSize() >= num_splats;
    if (has_render_exclude) {
        proj_barriers.push_back({ buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE });
        proj_barriers.push_back({ buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE });
        proj_barriers.push_back({ buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE });
    }
    bufferMemoryBarrier(proj_barriers, COMPUTE_SHADER_READ);
    if (gpu_counters_enabled) {
        bufferMemoryBarrier({{ ago_gpu_counters_buf_, TRANSFER_WRITE }}, COMPUTE_SHADER_READ_WRITE);
    }
    if (prov_vis_enabled) {
        bufferMemoryBarrier({{ buffers.prov_vis_counts.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE }}, COMPUTE_SHADER_READ_WRITE);
    }

    size_t alloc_size = std::max(num_splats, alloc_reserve);
    executeCompute(
        {{num_splats, SUBGROUP_SIZE}},
        &uniforms, sizeof(uniforms),
        pipeline_projection_forward,
        {
            // inputs
            buffers.xyz_ws.deviceBuffer,
            buffers.sh_coeffs.deviceBuffer,
            buffers.rotations.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
            // outputs
            reserveDeviceBuffer(buffers.tiles_touched, alloc_size),
            reserveDeviceBuffer(buffers.rect_tile_space, alloc_size),
            reserveDeviceBuffer(buffers.radii, alloc_size),
            reserveDeviceBuffer(buffers.xy_vs, 2*alloc_size),
            reserveDeviceBuffer(buffers.depths, alloc_size),
            reserveDeviceBuffer(buffers.inv_cov_vs_opacity, 4*alloc_size),
            reserveDeviceBuffer(buffers.rgb, 3*alloc_size),
            // S104: group & per-splat tables (read only when (uniforms.render_exclude_flags & 3u) != 0)
            has_render_exclude ? buffers.group_ids.deviceBuffer : sparse_active_tiles,
            has_render_exclude ? buffers.group_state.deviceBuffer : sparse_active_tiles,
            has_render_exclude ? buffers.splat_state.deviceBuffer : sparse_active_tiles,
            // S104 Phase 12: device-side atomic counters (written only when (uniforms.render_exclude_flags & 4u) != 0)
            ago_gpu_counters_buf_,
            // W14: per-splat visible counter (written only when (uniforms.render_exclude_flags & 8u) != 0)
            prov_vis_enabled ? buffers.prov_vis_counts.deviceBuffer : prov_dummy_buf_,
        }
    );

}

void VulkanGSRenderer::executeGenerateKeys(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::GenerateKeys> timer(this);

    size_t num_elements = buffers.num_splats;
    size_t num_indices = buffers.num_indices;

    // Reset ping-pong parity and pre-reserve sorting buffers with headroom to avoid per-step descriptor updates
    // (deferred steps: the capacity is ensured by the caller and the count is unknown on the host)
    const bool deferred = gate_active;
    buffers.is_unsorted_1 = true;
    if (!deferred && buffers.sorting_keys_1.deviceBuffer.allocSize < num_indices * sizeof(sortingKey_t)) {
        const size_t reserve = DeterministicBackward::rasterKeyReserve(num_indices, num_elements);
        resizeDeviceBuffer(buffers.sorting_keys_1, reserve);
        resizeDeviceBuffer(buffers.sorting_keys_2, reserve);
        resizeDeviceBuffer(buffers.sorting_gauss_idx_1, reserve);
        resizeDeviceBuffer(buffers.sorting_gauss_idx_2, reserve);
        resizeDeviceBuffer(buffers._sorting_histogram_cumsum, _CEIL_DIV(reserve, 4096) * 256);
    }
    if (!deferred)
        writeIsectCount((uint32_t)num_indices);  // sort and tile-range kernels read the count from a buffer

    // barrier shouldn't be needed as this is after cumsum and read element
    #if 0
    bufferMemoryBarrier({
        { buffers.xy_vs.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.inv_cov_vs_opacity.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.depths.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.rect_tile_space.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.index_buffer_offset.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);
    #endif

    executeCompute(
        {{num_elements, 64}},
        &uniforms, sizeof(uniforms),
        pipeline_generate_keys,
        {
            // inputs
            buffers.xy_vs.deviceBuffer,
            buffers.inv_cov_vs_opacity.deviceBuffer,
            buffers.depths.deviceBuffer,
            buffers.rect_tile_space.deviceBuffer,
            buffers.index_buffer_offset.deviceBuffer,
            // outputs
            deferred ? buffers.unsorted_keys().deviceBuffer : resizeDeviceBuffer(buffers.unsorted_keys(), num_indices),
            deferred ? buffers.unsorted_gauss_idx().deviceBuffer : resizeDeviceBuffer(buffers.unsorted_gauss_idx(), num_indices),
        },
        GATE_GENERATE_KEYS
    );

}

void VulkanGSRenderer::executeComputeTileRanges(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::ComputeTileRanges> timer(this);

    size_t num_indices = buffers.num_indices;
    size_t num_tiles = (size_t)(uniforms.grid_height*uniforms.grid_width);

    bufferMemoryBarrier({
        { buffers.sorted_keys().deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);

    executeCompute(
        {{num_indices+1, 256}},
        &uniforms, sizeof(uniforms),
        pipeline_compute_tile_ranges[buffers.is_unsorted_1],
        {
            // inputs
            buffers.sorted_keys().deviceBuffer,
            // outputs
            resizeDeviceBuffer(buffers.tile_ranges, num_tiles+1),
            // intersection count (written by writeIsectCount or the step gate)
            isect_count,
        },
        GATE_TILE_RANGES
    );
}

void VulkanGSRenderer::readSortedRasterPrefixes(
    VulkanGSPipelineBuffers& buffers, size_t intersections,
    void* keys, int32_t* rows, size_t offsets, int32_t* tile_offsets
) {
    const auto& key_buffer = buffers.sorted_keys().deviceBuffer;
    const auto& row_buffer = buffers.sorted_gauss_idx().deviceBuffer;
    const auto& tile_buffer = buffers.tile_ranges.deviceBuffer;
    {
        DEVICE_GUARD;
        bufferMemoryBarrier({
            {key_buffer, COMPUTE_SHADER_WRITE}, {row_buffer, COMPUTE_SHADER_WRITE},
            {tile_buffer, COMPUTE_SHADER_WRITE},
        }, TRANSFER_READ);
    }
    downloadDeviceSlice(key_buffer, 0, keys, intersections * sizeof(sortingKey_t));
    downloadDeviceSlice(row_buffer, 0, rows, intersections * sizeof(*rows));
    downloadDeviceSlice(tile_buffer, 0, tile_offsets, offsets * sizeof(*tile_offsets));
}

void VulkanGSRenderer::executeRasterizeForward(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::RasterizeForward> timer(this);

    size_t num_pixels = uniforms.image_height * uniforms.image_width;

    if (!gate_active && buffers.num_indices == 0) {
        clearDeviceBuffer(buffers.pixel_state, 4 * num_pixels);
        clearDeviceBuffer(buffers.n_contributors, num_pixels);
        return;
    }

    bufferMemoryBarrier({
        { buffers.sorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.tile_ranges.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.rgb.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);

    executeCompute(
        {{uniforms.image_width, TILE_WIDTH}, {uniforms.image_height, TILE_HEIGHT}},
        &uniforms, sizeof(uniforms),
        pipeline_rasterize_forward[buffers.is_unsorted_1],
        std::vector<_VulkanBuffer>({
            // inputs
            buffers.sorted_gauss_idx().deviceBuffer,
            buffers.tile_ranges.deviceBuffer,
            buffers.xy_vs.deviceBuffer,
            buffers.inv_cov_vs_opacity.deviceBuffer,
            buffers.rgb.deviceBuffer,
            // outputs
            resizeDeviceBuffer(buffers.pixel_state, 4*num_pixels),
            resizeDeviceBuffer(buffers.n_contributors, num_pixels),
        }),
        GATE_RASTER_FWD
    );

    // _displayImage(buffers.pixel_state, uniforms.image_width, true);
    // exit(0);
}

void VulkanGSRenderer::executeRasterizeForwardDepth(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::RasterizeForward> timer(this);

    size_t num_pixels = uniforms.image_height * uniforms.image_width;

    if (!gate_active && buffers.num_indices == 0) {
        clearDeviceBuffer(buffers.pixel_state, 4 * num_pixels);
        clearDeviceBuffer(buffers.n_contributors, num_pixels);
        clearDeviceBuffer(buffers.pixel_depth, 4 * num_pixels);
        return;
    }

    bufferMemoryBarrier({
        { buffers.sorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.tile_ranges.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.rgb.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.depths.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);

    executeCompute(
        {{uniforms.image_width, TILE_WIDTH}, {uniforms.image_height, TILE_HEIGHT}},
        &uniforms, sizeof(uniforms),
        pipeline_rasterize_forward_depth[buffers.is_unsorted_1],
        std::vector<_VulkanBuffer>({
            // inputs
            buffers.sorted_gauss_idx().deviceBuffer,
            buffers.tile_ranges.deviceBuffer,
            buffers.xy_vs.deviceBuffer,
            buffers.inv_cov_vs_opacity.deviceBuffer,
            buffers.rgb.deviceBuffer,
            // outputs
            resizeDeviceBuffer(buffers.pixel_state, 4 * num_pixels),
            resizeDeviceBuffer(buffers.n_contributors, num_pixels),
            // depth input & output
            buffers.depths.deviceBuffer,
            resizeDeviceBuffer(buffers.pixel_depth, 4 * num_pixels),
        }),
        GATE_RASTER_FWD
    );
}


void VulkanGSRenderer::initRasterizationBackwardScheduler() {
    if (!rasterizeBackwardScheduler.empty())
        return;

    // empirically tuned per vendor to filter out slow ones
    if (deviceInfo.vendor == DeviceVendor::Intel_R_)
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::PerPixel);
    else if (deviceInfo.vendor == DeviceVendor::NVIDIA ||
             deviceInfo.vendor == DeviceVendor::AMD) {
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::PerSplat);
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::Tensor_0_8_8);
    }
    else {
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::PerPixel);
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::PerSplat);
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::Tensor_0_8_0);
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::Tensor_0_8_8);
        rasterizeBackwardAlternatives.push_back(RasterBackwardImpl::Tensor_1_16_0);
    }

    for (size_t i = 0; i < rasterizeBackwardAlternatives.size(); ++i) {
        int scheduled_impl = (int)rasterizeBackwardAlternatives[i];
        for (int j = 0; j < 2; ++j)
            if (pipeline_rasterize_backward[scheduled_impl][j].shader == VK_NULL_HANDLE) {
                printf("WARNING: a backward implementation is disabled due to hardware limitation.\n");
                rasterizeBackwardAlternatives.erase(rasterizeBackwardAlternatives.begin()+i);
                --i;
                break;
            }
    }
    if (rasterizeBackwardAlternatives.empty())
        throw std::runtime_error("No rasterization backward implementation is available");

    rasterizeBackwardScheduler = ThompsonSamplingScheduler(
        rasterizeBackwardAlternatives.size(),
        0.0002,  // initial_noise_std, in seconds (0.2 ms, matched to per-step backward latency)
        200,  // max_no_update
        1000,  // adapt_tau
        10  // warmup_tau
    );
    rasterizeBackwardScheduler.set_pin_after(backward_pin_after);

    auto timerCallback = [&](const std::vector<std::pair<size_t, double>>& time_updates) {
        for (size_t impl = 0; impl < (size_t)RasterBackwardImpl::size; impl++) {
            auto [count, dt] = time_updates[PerfTimer::_RasterizeBackwardScheduling_PerPixel + impl];
            if (count == 0)
                continue;
            auto alternative = std::find(
                rasterizeBackwardAlternatives.begin(), rasterizeBackwardAlternatives.end(),
                (RasterBackwardImpl)impl);
            if (alternative != rasterizeBackwardAlternatives.end())
                rasterizeBackwardScheduler.update(
                    alternative - rasterizeBackwardAlternatives.begin(), dt / double(count));
        }
    };
    timerCallbacks.push_back(timerCallback);
}

void VulkanGSRenderer::executeRasterizeBackward(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    const _VulkanBuffer* train_depth_weight_buf
) {
    executeRasterizeBackwardImpl(uniforms, buffers, train_depth_weight_buf, BackwardTileOrder::Concurrent);
}

void VulkanGSRenderer::replayRasterizeBackwardInTileOrder(
    const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers, bool reverse,
    std::optional<uint32_t> single_tile
) {
    if (forced_backward_impl != static_cast<int>(RasterBackwardImpl::PerSplat))
        throw std::runtime_error("Ordered backward replay requires the forced PerSplat variant");
    if (single_tile && *single_tile >= static_cast<uint64_t>(uniforms.grid_width) * uniforms.grid_height)
        throw std::invalid_argument("Ordered backward replay tile is outside the live raster");
    executeRasterizeBackwardImpl(uniforms, buffers, nullptr,
                                reverse ? BackwardTileOrder::Descending : BackwardTileOrder::Ascending,
                                single_tile);
}

void VulkanGSRenderer::executeRasterizeBackwardImpl(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    const _VulkanBuffer* train_depth_weight_buf,
    BackwardTileOrder order, std::optional<uint32_t> single_tile,
    const DeterministicBackward::TileWindow* window, bool ordered_packed_depth
) {
    DEVICE_GUARD;
    const bool ordered = order == BackwardTileOrder::Ascending || order == BackwardTileOrder::Descending;
    const bool emit_partials = order == BackwardTileOrder::PerSplatPartials;
    const bool force_per_splat = ordered || order == BackwardTileOrder::ConcurrentPerSplat || emit_partials;
    std::shared_ptr<void> timer = nullptr;
    RasterBackwardImpl scheduled_impl = RasterBackwardImpl::Default;
    if (force_per_splat) {
        scheduled_impl = RasterBackwardImpl::PerSplat;
    }
    else if (RASTERIZE_BACKWARD_USE_SCHEDULING) {
        using namespace PerfTimer;
        initRasterizationBackwardScheduler();
        scheduled_impl = gate_active ? (RasterBackwardImpl)gate_backward_impl : sampleBackwardAlternative();
        // scheduled_impl = RasterBackwardImpl::PerSplat;
        if (scheduled_impl == RasterBackwardImpl::PerPixel)
            timer = std::make_shared<Timer<_RasterizeBackwardScheduling_PerPixel>>(this);
        else if (scheduled_impl == RasterBackwardImpl::PerSplat)
            timer = std::make_shared<Timer<_RasterizeBackwardScheduling_PerSplat>>(this);
        else if (scheduled_impl == RasterBackwardImpl::Tensor_0_8_0)
            timer = std::make_shared<Timer<_RasterizeBackwardScheduling_Tensor_0_8_0>>(this);
        else if (scheduled_impl == RasterBackwardImpl::Tensor_0_8_8)
            timer = std::make_shared<Timer<_RasterizeBackwardScheduling_Tensor_0_8_8>>(this);
        else if (scheduled_impl == RasterBackwardImpl::Tensor_1_16_0)
            timer = std::make_shared<Timer<_RasterizeBackwardScheduling_Tensor_1_16_0>>(this);
    }
    else {
        timer = std::make_shared<PerfTimer::Timer<PerfTimer::RasterizeBackward>>(this);
    }

    size_t num_elements = buffers.num_splats;
    const bool ago_enabled = (uniforms.ago_telemetry_enabled != 0u);
    const bool depth_enabled = (uniforms.depth_loss_scale > 0.0f && train_depth_weight_buf != nullptr &&
                                train_depth_weight_buf->buffer != VK_NULL_HANDLE);

    const bool carry_gradients = window && window->first_tile != 0;
    if (!carry_gradients) {
        clearDeviceBuffer(buffers.v_xy_vs, 2*num_elements);
        clearDeviceBuffer(buffers.v_inv_cov_vs_opacity, 4*num_elements);
        clearDeviceBuffer(buffers.v_rgb, 3*num_elements);
    }
    if (ago_enabled) {
        clearDeviceBuffer(ago_contrib_step_buf_, std::max<size_t>(1, num_elements));
        clearDeviceBuffer(ago_abs_grad_step_buf_, std::max<size_t>(1, num_elements));
    }
    if (depth_enabled && !carry_gradients) {
        clearDeviceBuffer(buffers.v_depths, std::max<size_t>(1, num_elements));
    }
    if (!gate_active && buffers.num_indices == 0)
        return;

    if (ordered) {
        // Verify the exact pre-dispatch reset in this diagnostic, using real fenced readbacks.
        bufferMemoryBarrier({
            {buffers.v_xy_vs.deviceBuffer, TRANSFER_WRITE},
            {buffers.v_inv_cov_vs_opacity.deviceBuffer, TRANSFER_WRITE},
            {buffers.v_rgb.deviceBuffer, TRANSFER_WRITE},
        }, TRANSFER_READ);
        std::vector<uint32_t> reset(num_elements * 4);
        for (const auto* gradient : {&buffers.v_xy_vs, &buffers.v_inv_cov_vs_opacity, &buffers.v_rgb}) {
            const auto words = gradient->deviceSize();
            if (words == 0 || words > reset.size())
                throw std::runtime_error("Ordered backward replay reset extent does not match the live buffers");
            downloadDeviceSlice(gradient->deviceBuffer, 0, reset.data(), words * sizeof(uint32_t));
            if (std::any_of(reset.begin(), reset.begin() + words, [](uint32_t bits) { return bits != 0; }))
                throw std::runtime_error("Ordered backward replay reset did not produce zero gradients");
        }
    }

    const auto gradient_source = carry_gradients ? COMPUTE_SHADER_WRITE : TRANSFER_WRITE;
    std::vector<std::pair<_VulkanBuffer, BarrierMask>> barriers = {
        { buffers.n_contributors.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.v_pixel_state.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.v_xy_vs.deviceBuffer, gradient_source },
        { buffers.v_inv_cov_vs_opacity.deviceBuffer, gradient_source },
        { buffers.v_rgb.deviceBuffer, gradient_source },
    };
    if (ago_enabled) {
        barriers.push_back({ ago_contrib_step_buf_.deviceBuffer, TRANSFER_WRITE });
        barriers.push_back({ ago_abs_grad_step_buf_.deviceBuffer, TRANSFER_WRITE });
    }
    if (depth_enabled) {
        barriers.push_back({ buffers.depths.deviceBuffer, COMPUTE_SHADER_WRITE });
        barriers.push_back({ buffers.pixel_depth.deviceBuffer, COMPUTE_SHADER_WRITE });
        barriers.push_back({ buffers.v_depths.deviceBuffer, gradient_source });
    }
    if ((uniforms.render_exclude_flags & 4u) != 0u) {
        barriers.push_back({ ago_gpu_counters_buf_, TRANSFER_COMPUTE_SHADER_WRITE });
    }
    if (emit_partials) {
        const size_t intersections = window ? window->num_intersections : buffers.num_indices;
        const size_t components = ordered_packed_depth
            ? DeterministicBackward::kOrderedDepthComponents : DeterministicBackward::kComponents;
        clearDeviceBuffer(backward_partials_, intersections * components);
        barriers.push_back({backward_partials_.deviceBuffer, TRANSFER_WRITE});
        persplat_probe_receipt_.partial_clear_bytes += backward_partials_.deviceBuffer.size;
    }
    bufferMemoryBarrier(barriers, COMPUTE_SHADER_READ_WRITE);

    std::vector<std::pair<size_t, size_t>> dims;
    if (window)
        dims = {{window->num_tiles, 1}};
    else if (scheduled_impl == RasterBackwardImpl::PerPixel)
        dims = {{(int)uniforms.image_width, TILE_WIDTH}, {(int)uniforms.image_height, TILE_HEIGHT}};
    else
        dims = {{uniforms.grid_width*uniforms.grid_height, 1}};
    const bool sparse = uniforms.use_tile_list != 0;
    if (!ordered && !window) {
        auto& w = PerfTimer::work_counters;
        const uint64_t grid_tiles = window ? window->num_tiles : (uint64_t)uniforms.grid_width * uniforms.grid_height;
        w.backward_dispatches++;
        w.backward_tiles_total += grid_tiles;
        if (sparse)
            w.backward_sparse_passes++;
        else
            w.backward_tiles_dispatched += grid_tiles;  // sparse passes are counted on the GPU
    }

    VulkanGSRendererUniforms effective_uniforms = uniforms;
    if (!depth_enabled) {
        effective_uniforms.depth_loss_scale = 0.0f;
    }

    auto& pipeline = emit_partials ? pipeline_backward_partials_ : (RASTERIZE_BACKWARD_USE_SCHEDULING || force_per_splat)
        ? pipeline_rasterize_backward[(size_t)scheduled_impl][buffers.is_unsorted_1]
        : pipeline_rasterize_backward[1][buffers.is_unsorted_1];
    if (ordered) {
        resizeDeviceBuffer(ordered_backward_tile_, sizeof(uint32_t));
        // The existing shader's tile-list branch only changes which tile a group reads.
        effective_uniforms.use_tile_list = 1u;
    }
    const std::vector<_VulkanBuffer> raster_buffers = {
            // inputs
            buffers.sorted_gauss_idx().deviceBuffer,
            buffers.tile_ranges.deviceBuffer,
            buffers.xy_vs.deviceBuffer,
            buffers.inv_cov_vs_opacity.deviceBuffer,
            buffers.rgb.deviceBuffer,
            buffers.pixel_state.deviceBuffer,
            buffers.n_contributors.deviceBuffer,
            buffers.v_pixel_state.deviceBuffer,
            // outputs
            emit_partials ? backward_partials_.deviceBuffer : buffers.v_xy_vs.deviceBuffer,
            buffers.v_inv_cov_vs_opacity.deviceBuffer,
            buffers.v_rgb.deviceBuffer,
            ordered ? ordered_backward_tile_ : sparse_active_tiles,
            // group & per-splat tables (read only when uniforms.freeze_flags != 0; any valid buffer is bound otherwise)
            uniforms.freeze_flags ? buffers.group_ids.deviceBuffer : sparse_active_tiles,
            uniforms.freeze_flags ? buffers.group_state.deviceBuffer : sparse_active_tiles,
            uniforms.freeze_flags ? buffers.splat_state.deviceBuffer : sparse_active_tiles,
            // AGO-0 per-step visibility & AbsGS buffers (written only when ago_telemetry_enabled != 0)
            ago_enabled ? ago_contrib_step_buf_.deviceBuffer : sparse_active_tiles,
            ago_enabled ? ago_abs_grad_step_buf_.deviceBuffer : sparse_active_tiles,
            // D1 physical expected-depth loss buffers (read/written only when depth_loss_scale > 0)
            depth_enabled ? buffers.depths.deviceBuffer : sparse_active_tiles,
            depth_enabled ? buffers.pixel_depth.deviceBuffer : sparse_active_tiles,
            depth_enabled ? *train_depth_weight_buf : sparse_active_tiles,
            depth_enabled && !ordered_packed_depth ? buffers.v_depths.deviceBuffer : sparse_active_tiles,
            // S104 Phase 12: device-side atomic counters (written only when (uniforms.render_exclude_flags & 4u) != 0)
            ago_gpu_counters_buf_,
    };
    if (!ordered) {
        if (window) {
            struct Push {
                VulkanGSRendererUniforms raster;
                uint32_t first_tile;
                uint32_t first_intersection;
            };
            static_assert(sizeof(Push) == 184 && sizeof(Push) <= kMaxPushConstantBytes);
            static_assert(offsetof(Push, first_tile) == 176 && offsetof(Push, first_intersection) == 180);
            const Push push{effective_uniforms, window->first_tile, window->first_intersection};
            auto& emitter = ordered_packed_depth ? pipeline_backward_window_depth_partials_
                                                  : pipeline_backward_window_partials_;
            executeCompute(dims, &push, sizeof(push), emitter, raster_buffers);
            auto& w = PerfTimer::work_counters;
            ++w.backward_dispatches;
            w.backward_tiles_total += window->num_tiles;
            w.backward_tiles_dispatched += window->num_tiles;
        } else {
            executeCompute(dims, &effective_uniforms, sizeof(effective_uniforms), pipeline, raster_buffers,
                           GATE_RASTER_BWD, sparse ? &sparse_args : nullptr);
        }
        if (emit_partials)
            ++persplat_probe_receipt_.emitter_dispatches;
        return;
    }

    const uint32_t tiles = uniforms.grid_width * uniforms.grid_height;
    auto& work = PerfTimer::work_counters;
    const uint32_t count = single_tile ? 1 : tiles;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t tile = single_tile.value_or(order == BackwardTileOrder::Descending ? tiles - 1 - i : i);
        if (i != 0) {
            // Finish the previous tile's reads of the index and make its gradient writes visible.
            memoryBarrier(COMPUTE_SHADER_READ_WRITE, TRANSFER_COMPUTE_SHADER_READ_WRITE);
        }
        vkCmdUpdateBuffer(command_buffer, ordered_backward_tile_.buffer, 0, sizeof(tile), &tile);
        bufferMemoryBarrier({{ordered_backward_tile_, TRANSFER_WRITE}}, COMPUTE_SHADER_READ);
        executeCompute({{1, 1}}, &effective_uniforms, sizeof(effective_uniforms), pipeline, raster_buffers);
        ++work.backward_dispatches;
        ++work.backward_tiles_total;
        ++work.backward_tiles_dispatched;
    }
    memoryBarrier(COMPUTE_SHADER_WRITE, TRANSFER_READ);

}

void VulkanGSRenderer::readPerSplatBackwardPartials(size_t intersections, float* partials) {
    const size_t components = intersections * DeterministicBackward::kComponents;
    if (persplat_probe_receipt_.window_count != 1 ||
        intersections == 0 || intersections > DeterministicBackward::kMaxIntersections ||
        backward_partials_.deviceSize() != components)
        throw std::runtime_error("PerSplat partial readback extent does not match the live buffer");
    const auto& source = backward_partials_.deviceBuffer;
    {
        DEVICE_GUARD;
        bufferMemoryBarrier({{source, TRANSFER_COMPUTE_SHADER_WRITE}}, TRANSFER_READ);
    }
    downloadDeviceSlice(source, 0, partials, components * sizeof(float));
}

std::array<_VulkanBuffer*, 8> VulkanGSRenderer::backwardProbeScratch() {
    auto& scratch = backward_radix_scratch_;
    return {&backward_partials_.deviceBuffer,
            &scratch.sorting_keys_1.deviceBuffer, &scratch.sorting_keys_2.deviceBuffer,
            &scratch.sorting_gauss_idx_1.deviceBuffer, &scratch.sorting_gauss_idx_2.deviceBuffer,
            &scratch._sorting_histogram.deviceBuffer, &scratch._sorting_histogram_cumsum.deviceBuffer,
            &backward_window_count_};
}

namespace {
bool availableProbeShader(const ShaderInput& shader) {
    if (const auto* path = std::get_if<std::string>(&shader))
        return !path->empty() && std::filesystem::is_regular_file(*path);
    return !std::get<std::vector<uint32_t>>(shader).empty();
}
}

bool VulkanGSRenderer::hasOrderedPackedDepthShaders() const {
    return availableProbeShader(backward_probe_shaders_[6]) &&
           availableProbeShader(backward_probe_shaders_[7]);
}

bool VulkanGSRenderer::preparePerSplatProbeShaders(bool windowed, bool ordered_packed_depth) {
    using Pipe = std::pair<_ComputePipeline*, size_t>;
    const std::array<Pipe, 3> pipes = ordered_packed_depth
        ? std::array<Pipe, 3>{{{&pipeline_backward_window_depth_partials_, 6}, {&pipeline_backward_window_keys_, 4},
                               {&pipeline_backward_window_depth_gather_, 7}}}
        : windowed
            ? std::array<Pipe, 3>{{{&pipeline_backward_window_partials_, 3}, {&pipeline_backward_window_keys_, 4},
                                   {&pipeline_backward_window_gather_, 5}}}
            : std::array<Pipe, 3>{{{&pipeline_backward_partials_, 0}, {&pipeline_backward_keys_, 1},
                                   {&pipeline_backward_gather_, 2}}};
    if (std::any_of(pipes.begin(), pipes.end(), [&](const Pipe& p) {
            return p.first->pipeline == VK_NULL_HANDLE && !availableProbeShader(backward_probe_shaders_[p.second]);
        }))
        return false;
    for (const auto& [pipe, index] : pipes) {
        if (pipe->pipeline == VK_NULL_HANDLE)
            createComputePipeline(*pipe, backward_probe_shaders_[index]);
    }
    return true;
}

void VulkanGSRenderer::checkStreamingRasterCapacity(const VulkanGSPipelineBuffers& buffers, size_t tiles) const {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical_device, &properties);
    checkRasterSortCapacity(buffers, tiles, properties.limits, true);
}

void VulkanGSRenderer::checkRasterSortCapacity(const VulkanGSPipelineBuffers& buffers, size_t tiles,
                                                const VkPhysicalDeviceLimits& limits, bool streaming) const {
    using namespace DeterministicBackward;
    const auto retained_range = std::max({
        buffers.sorting_keys_1.deviceBuffer.allocSize, buffers.sorting_keys_2.deviceBuffer.allocSize,
        buffers.sorting_gauss_idx_1.deviceBuffer.allocSize, buffers.sorting_gauss_idx_2.deviceBuffer.allocSize,
        buffers._sorting_histogram_cumsum.deviceBuffer.allocSize});
    const bool reserve_keys = buffers.num_indices > buffers.sorting_keys_1.deviceBuffer.allocSize / sizeof(sortingKey_t);
    if (!streaming && buffers.num_indices > buffers.num_splats * tiles)
        throw std::runtime_error("invalid_intersection_count");
    const char* reason = streaming
        ? streamingRasterFallback(buffers.num_indices, buffers.num_splats, sizeof(sortingKey_t),
            tiles, limits.maxComputeWorkGroupCount[0], limits.maxStorageBufferRange, retained_range, reserve_keys)
        : rasterSortFallback(buffers.num_indices, buffers.num_splats, sizeof(sortingKey_t),
            limits.maxComputeWorkGroupCount[0], limits.maxStorageBufferRange, retained_range, reserve_keys);
    if (reason) {
        if (std::strcmp(reason, "invalid_intersection_count") == 0)
            throw std::runtime_error(reason);
        throw CapacityError(reason);
    }
}

DeterministicBackward::WindowPlan VulkanGSRenderer::validateWindowLayout(
    VulkanGSPipelineBuffers& buffers, size_t max_windows, DeterministicBackward::WindowLayout layout
) {
    using namespace DeterministicBackward;
    auto& receipt = persplat_probe_receipt_;
    const auto& sorted_rows = buffers.sorted_gauss_idx().deviceBuffer;
    const auto& tile_ranges = buffers.tile_ranges.deviceBuffer;
    bufferMemoryBarrier({{sorted_rows, COMPUTE_SHADER_WRITE}, {tile_ranges, COMPUTE_SHADER_WRITE}}, TRANSFER_READ);

    const auto staging_before = stager.allocSize;
    const auto read = [&](const _VulkanBuffer& buffer, size_t byte_offset, std::vector<int32_t>& out, size_t bytes) {
        downloadDeviceSlice(buffer, byte_offset, out.data(), bytes);
        receipt.readback_bytes += bytes;
        ++receipt.layout_readback_slices;
        receipt.readback_staging_growth_bytes = stager.allocSize - staging_before;
    };
    std::vector<int32_t> tile_offsets(receipt.tiles + 1);
    receipt.layout_host_bytes = tile_offsets.capacity() * sizeof(int32_t);
    read(tile_ranges, 0, tile_offsets, tile_offsets.size() * sizeof(int32_t));
    auto partition = partitionTiles(tile_offsets, receipt.intersections, receipt.window_capacity, max_windows, layout);
    if (partition.fallback)
        return partition;

    std::vector<int32_t> rows(receipt.window_capacity);
    std::vector<uint32_t> row_tags(receipt.rows);
    receipt.layout_host_bytes += rows.capacity() * sizeof(int32_t) + row_tags.capacity() * sizeof(uint32_t) +
        partition.windows.capacity() * sizeof(TileWindow);
    const size_t layout_budget = layout == WindowLayout::Streaming
        ? layoutBytes(receipt.rows, max_windows, receipt.tiles) : kMaxExtendedLayoutBytes;
    if (receipt.layout_host_bytes > layout_budget)
        return {"extended_host_layout_budget", {}};
    // Reject malformed later tiles before launching any deterministic backward work.
    for (const auto& window : partition.windows) {
        read(sorted_rows, window.first_intersection * sizeof(int32_t), rows, window.num_intersections * sizeof(int32_t));
        if (const char* reason = validateWindowRows(rows, tile_offsets, window, row_tags))
            return {reason, {}};
    }
    return partition;
}

bool VulkanGSRenderer::supportsPerSplatProbeControls(const VulkanGSRendererUniforms& uniforms,
                                                       const VulkanGSPipelineBuffers& buffers,
                                                       bool external_strategy, bool allow_legacy_group_freeze,
                                                       bool ordered_packed_depth) const {
    const bool depth_supported = ordered_packed_depth
        ? uniforms.depth_loss_scale > 0.0f && uniforms.depth_format == 1 && uniforms.freeze_flags == 0
        : uniforms.depth_loss_scale == 0.0f;
    if (!external_strategy || gate_active || uniforms.use_tile_list != 0 || !depth_supported ||
        uniforms.ago_telemetry_enabled != 0 || uniforms.render_exclude_flags != 0 ||
        !DeterministicBackward::supportsLegacyGroupFreeze(uniforms.freeze_flags, allow_legacy_group_freeze,
                                                         buffers.group_state))
        return false;
    if (uniforms.freeze_flags == 0)
        return true;
    // set_freeze_flags makes these same incumbent tables resident before backward.
    return buffers.group_state.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.group_ids.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.splat_state.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.group_ids.deviceSize() >= buffers.num_splats &&
        buffers.splat_state.deviceSize() >= buffers.num_splats &&
        uniforms.num_groups == buffers.group_state.deviceSize() &&
        uniforms.num_groups >= buffers.group_state.size();
}

void VulkanGSRenderer::executePerSplatBackwardProbe(const VulkanGSRendererUniforms& uniforms,
                                                  VulkanGSPipelineBuffers& buffers,
                                                  const _VulkanBuffer* depth,
                                                  bool deterministic, bool external_strategy,
                                                  size_t max_windows, size_t scratch_budget,
                                                  DeterministicBackward::WindowLayout layout,
                                                  bool allow_legacy_group_freeze, bool ordered_packed_depth) {
    DEVICE_GUARD;
    using namespace DeterministicBackward;
    const bool extended_windows = layout != WindowLayout::Standard;
    const bool streaming = layout == WindowLayout::Streaming;
    const size_t components = ordered_packed_depth ? kOrderedDepthComponents : kComponents;
    auto& receipt = persplat_probe_receipt_;
    receipt = {};
    receipt.intersections = buffers.num_indices;
    receipt.tiles = static_cast<size_t>(uniforms.grid_width) * uniforms.grid_height;
    receipt.rows = buffers.num_splats;
    receipt.scratch_budget = scratch_budget;
    receipt.extended_windows = extended_windows;
    receipt.freeze_flags = uniforms.freeze_flags;
    const bool permit_windows = max_windows != 0;
    const auto plan = DeterministicBackward::plan(
        permit_windows ? std::min<size_t>(receipt.intersections, kMaxIntersections) : receipt.intersections,
        receipt.rows, receipt.tiles, 8u * sizeof(sortingKey_t));
    const auto scratch_buffers = backwardProbeScratch();
    std::array<bool, 8> released{};
    std::array<size_t, 8> before{};
    for (size_t i = 0; i < before.size(); ++i)
        before[i] = scratch_buffers[i]->allocSize;
    const auto residentBytes = [&](const _VulkanBuffer& buffer) -> size_t {
        if (buffer.buffer == VK_NULL_HANDLE)
            return 0;
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, buffer.buffer, &requirements);
        return requirements.size;
    };
    std::map<size_t, size_t> allocation_sizes;
    const auto queryBytes = [&](size_t bytes) {
        auto [it, inserted] = allocation_sizes.try_emplace(bytes, 0);
        if (inserted)
            it->second = measureDeviceBufferAllocation(bytes);
        return it->second;
    };
    WindowPlan partition{nullptr, {}};
    const bool valid_depth = !ordered_packed_depth ||
        (streaming && deterministic && depth && depth->buffer != VK_NULL_HANDLE && hasOrderedPackedDepthShaders());
    if (!valid_depth ||
        !supportsPerSplatProbeControls(uniforms, buffers, external_strategy, allow_legacy_group_freeze,
                                    ordered_packed_depth)) {
        receipt.fallback = "unsupported_raster_controls";
    } else if (receipt.intersections == 0) {
        receipt.fallback = "empty_raster";
    } else if (deterministic) {
        receipt.fallback = plan.fallback;
        if ((permit_windows && (max_windows > windowLimit(layout) || scratch_budget == 0 ||
                                scratch_budget > kMaxWindowScratchBytes)) || (extended_windows && !permit_windows))
            receipt.fallback = "invalid_window_limit";
        if (!receipt.fallback && streaming) {
            receipt.fallback = streamingLayoutFallback(uniforms.image_width, uniforms.image_height,
                                                       receipt.rows, receipt.tiles);
            max_windows = std::min(max_windows, windowLimit(layout, receipt.tiles));
        } else if (!receipt.fallback && extended_windows)
            receipt.fallback = extendedLayoutFallback(uniforms.image_width, uniforms.image_height, receipt.rows,
                                                      receipt.tiles, receipt.intersections);
        if (!receipt.fallback && permit_windows) {
            receipt.window_capacity = windowCapacity(receipt.rows, scratch_budget, queryBytes, components);
            if (receipt.window_capacity == 0 ||
                (layout == WindowLayout::Extended && receipt.window_capacity < kMinExtendedWindowCapacity))
                receipt.fallback = "scratch_budget";
            else if (receipt.intersections > max_windows * receipt.window_capacity)
                receipt.fallback = "window_count_limit";
        }
        if (!receipt.fallback && !permit_windows && !preparePerSplatProbeShaders())
            receipt.fallback = "missing_deterministic_shaders";
        if (!receipt.fallback && extended_windows) {
            partition = validateWindowLayout(buffers, max_windows, layout);
            receipt.fallback = partition.fallback;
            if (receipt.fallback && (std::strcmp(receipt.fallback, "invalid_tile_ranges") == 0 ||
                                     std::strcmp(receipt.fallback, "invalid_row") == 0))
                throw std::runtime_error(receipt.fallback);
        } else if (!receipt.fallback) {
            std::vector<int32_t> rows(receipt.intersections);
            std::vector<int32_t> tile_offsets(receipt.tiles + 1);
            bufferMemoryBarrier({
                {buffers.sorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE},
                {buffers.tile_ranges.deviceBuffer, COMPUTE_SHADER_WRITE},
            }, TRANSFER_READ);
            const size_t row_bytes = rows.size() * sizeof(int32_t);
            const size_t tile_bytes = tile_offsets.size() * sizeof(int32_t);
            const auto staging_before = stager.allocSize;
            downloadDeviceSlice(buffers.sorted_gauss_idx().deviceBuffer, 0, rows.data(), row_bytes);
            downloadDeviceSlice(buffers.tile_ranges.deviceBuffer, 0, tile_offsets.data(), tile_bytes);
            receipt.readback_staging_growth_bytes = stager.allocSize - staging_before;
            receipt.readback_bytes = row_bytes + tile_bytes;
            receipt.layout_host_bytes = receipt.readback_bytes + row_bytes;
            receipt.fallback = validateLayout(rows, tile_offsets, receipt.rows);
            if (receipt.fallback && std::strcmp(receipt.fallback, "duplicate_tile_row") != 0)
                throw std::runtime_error(receipt.fallback);
            if (!receipt.fallback && permit_windows) {
                partition = partitionTiles(tile_offsets, receipt.intersections, receipt.window_capacity, max_windows);
                receipt.fallback = partition.fallback;
            }
        }
    }

    const bool windowed = partition.windows.size() > 1 || ordered_packed_depth;
    if (deterministic && permit_windows && !receipt.fallback) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical_device, &properties);
        receipt.max_device_push_constants = properties.limits.maxPushConstantsSize;
        if (receipt.max_device_push_constants < kMaxPushConstantBytes)
            receipt.fallback = "unsupported_push_constants";
    }
    if (deterministic && permit_windows && !receipt.fallback) {
        const auto largest = std::max_element(partition.windows.begin(), partition.windows.end(),
            [](const TileWindow& a, const TileWindow& b) { return a.num_intersections < b.num_intersections; });
        const auto sizes = scratchSizes(largest->num_intersections, receipt.rows, windowed, components);
        std::array<size_t, 8> retained_device{};
        for (size_t i = 0; i < retained_device.size(); ++i)
            retained_device[i] = residentBytes(*scratch_buffers[i]);
        const auto reservation = reserveScratch(sizes, before, retained_device, scratch_budget, queryBytes);
        if (!reservation.admitted) {
            receipt.fallback = "scratch_budget";
        } else if (!preparePerSplatProbeShaders(windowed, ordered_packed_depth)) {
            receipt.fallback = "missing_deterministic_shaders";
        } else {
            const auto resize = [&] {
                for (size_t i = 0; i < sizes.size(); ++i) {
                    if (sizes[i] > scratch_buffers[i]->allocSize)
                        resizeDeviceBuffer(*scratch_buffers[i], sizes[i], true, reservation.allocation_limits[i]);
                }
            };
            released = reservation.release;
            if (std::any_of(released.begin(), released.end(), [](bool release) { return release; })) {
                // Finish queued commands and drop every replaced buffer before
                // allocating any new capacity so the live budget also bounds the transition.
                HOST_GUARD;
                for (size_t i = 0; i < released.size(); ++i) {
                    if (released[i] || (before[i] != 0 && sizes[i] > before[i]))
                        destroyBuffer(*scratch_buffers[i]);
                }
                resize();
            } else {
                resize();
            }
        }
    }
    if (receipt.fallback) {
        if (ordered_packed_depth || (deterministic && requiresStrictResults())) {
            receipt.status = "rejected";
            if (streaming && (std::strcmp(receipt.fallback, "tile_exceeds_window_limit") == 0 ||
                              std::strcmp(receipt.fallback, "window_count_limit") == 0 ||
                              std::strcmp(receipt.fallback, "scratch_budget") == 0))
                throw CapacityError(receipt.fallback);
            throw std::runtime_error(receipt.fallback);
        }
        executeRasterizeBackward(uniforms, buffers, depth);
        receipt.status = "fallback";
        return;
    }
    if (!deterministic) {
        executeRasterizeBackwardImpl(uniforms, buffers, depth, BackwardTileOrder::ConcurrentPerSplat);
        receipt.status = "legacy";
        return;
    }

    receipt.window_count = windowed ? partition.windows.size() : 1;
    if (windowed) {
        // Both backward and sort record an entry and exit timestamp per window.
        static_assert(4 * kExtendedWindowsPerBatch < kTimestampQueryCount);
        const bool multiple_chunks = extended_windows && partition.windows.size() > kExtendedWindowsPerBatch;
        const auto fence_chunk = [&] {
            HOST_GUARD;
            ++receipt.window_chunk_fences;
        };
        if (multiple_chunks)
            fence_chunk();
        for (size_t first = 0; first < partition.windows.size();) {
            const size_t count = windowChunkSize(partition.windows.size() - first, extended_windows);
            for (size_t i = first; i < first + count; ++i) {
                const auto& window = partition.windows[i];
                if (window.first_tile != 0) {
                    // The next window reuses scratch and reads the exact prior FP32 sums.
                    // This dependency also spans submitted chunks on the same queue.
                    memoryBarrier(TRANSFER_COMPUTE_SHADER_READ_WRITE, TRANSFER_COMPUTE_SHADER_READ_WRITE);
                }
                executeRasterizeBackwardImpl(uniforms, buffers, ordered_packed_depth ? depth : nullptr,
                                             BackwardTileOrder::PerSplatPartials, std::nullopt, &window,
                                             ordered_packed_depth);
                executePerSplatGather(uniforms, buffers,
                    DeterministicBackward::plan(window.num_intersections, receipt.rows, window.num_tiles, 32),
                    &window, ordered_packed_depth);
            }
            if (multiple_chunks)
                fence_chunk();
            if (extended_windows)
                receipt.window_chunks.push_back(static_cast<uint32_t>(count));
            first += count;
        }
    } else {
        if (extended_windows)
            receipt.window_chunks.push_back(1);
        executeRasterizeBackwardImpl(uniforms, buffers, nullptr, BackwardTileOrder::PerSplatPartials);
        executePerSplatGather(uniforms, buffers, plan);
    }
    for (size_t i = 0; i < before.size(); ++i) {
        const auto& scratch = *scratch_buffers[i];
        receipt.scratch_buffer_bytes += scratch.allocSize;
        receipt.scratch_device_bytes += residentBytes(scratch);
        if (scratch.allocSize != 0 && (scratch.allocSize != before[i] || released[i]))
            ++receipt.scratch_buffer_allocations;
    }
    receipt.windows = std::move(partition.windows);
    receipt.ordered_packed_depth = ordered_packed_depth;
    receipt.status = "deterministic";
}

void VulkanGSRenderer::executePerSplatGather(const VulkanGSRendererUniforms& uniforms,
                                           VulkanGSPipelineBuffers& buffers,
                                           const DeterministicBackward::Plan& plan,
                                           const DeterministicBackward::TileWindow* window,
                                           bool ordered_packed_depth) {
    auto& sidecar = backward_radix_scratch_;
    auto& receipt = persplat_probe_receipt_;
    const uint32_t intersections = window ? window->num_intersections : static_cast<uint32_t>(receipt.intersections);
    const uint32_t push[] = {intersections, static_cast<uint32_t>(receipt.rows), plan.ordinal_bits,
                             window ? window->first_intersection : 0u, window && window->first_tile != 0 ? 1u : 0u};
    const size_t push_size = window ? sizeof(push) : 3 * sizeof(uint32_t);
    executeCompute({{intersections, 64}}, push, push_size,
                   window ? pipeline_backward_window_keys_ : pipeline_backward_keys_, {
        buffers.sorted_gauss_idx().deviceBuffer,
        resizeDeviceBuffer(sidecar.unsorted_keys(), intersections),
        resizeDeviceBuffer(sidecar.unsorted_gauss_idx(), intersections),
    });
    ++receipt.pack_dispatches;
    receipt.pack_workgroups += _CEIL_DIV(intersections, 64);
    bufferMemoryBarrier({
        {sidecar.unsorted_keys().deviceBuffer, COMPUTE_SHADER_WRITE},
        {sidecar.unsorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE},
    }, COMPUTE_SHADER_READ);
    if (window) {
        vkCmdUpdateBuffer(command_buffer, backward_window_count_.buffer, 0, sizeof(intersections), &intersections);
        bufferMemoryBarrier({{backward_window_count_, TRANSFER_WRITE}}, COMPUTE_SHADER_READ);
    }
    executeSort(uniforms, sidecar, plan.key_bits, true, window ? &backward_window_count_ : nullptr);
    bufferMemoryBarrier({
        {sidecar.sorted_keys().deviceBuffer, COMPUTE_SHADER_WRITE},
        {sidecar.sorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE},
        {backward_partials_.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE},
    }, COMPUTE_SHADER_READ);
    std::vector<_VulkanBuffer> gradients = {
        sidecar.sorted_keys().deviceBuffer,
        sidecar.sorted_gauss_idx().deviceBuffer,
        backward_partials_.deviceBuffer,
        buffers.v_xy_vs.deviceBuffer,
        buffers.v_inv_cov_vs_opacity.deviceBuffer,
        buffers.v_rgb.deviceBuffer,
    };
    if (ordered_packed_depth)
        gradients.push_back(buffers.v_depths.deviceBuffer);
    auto& gather = ordered_packed_depth ? pipeline_backward_window_depth_gather_
        : window ? pipeline_backward_window_gather_ : pipeline_backward_gather_;
    executeCompute({{receipt.rows, 64}}, push, push_size, gather, gradients);
    ++receipt.gather_dispatches;
    receipt.gather_workgroups += _CEIL_DIV(receipt.rows, 64);
}


void VulkanGSRenderer::executeCumsum(
    VulkanGSPipelineBuffers &buffers,
    Buffer<int32_t> &input_buffer,
    Buffer<int32_t> &output_buffer
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::_Cumsum> timer(this);

    size_t num_elements = input_buffer.deviceSize();
    const size_t block_0 = 1024;
    const size_t block_limit = deviceInfo.subgroupSize*deviceInfo.subgroupSize*deviceInfo.subgroupSize;
    const size_t block = std::min(block_0, block_limit);

    uint32_t uniforms[2] = {
        (uint32_t)num_elements, 1
    };
    // int uniform_size = 2*sizeof(uint32_t);
    int uniform_size = 1*sizeof(uint32_t);

    bufferMemoryBarrier({
        { input_buffer.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);

    reserveDeviceBuffer(output_buffer, num_elements);

    if (num_elements <= block_0) {
        executeCompute(
            {{num_elements, block_0}},
            uniforms, uniform_size,
            pipeline_cumsum.single_pass,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
            }
        );
    }

    else if (num_elements <= block*block) {
        resizeDeviceBuffer(buffers._cumsum_blockSums, _CEIL_DIV(num_elements, block), true);

        executeCompute(
            {{num_elements, block}},
            uniforms, uniform_size,
            pipeline_cumsum.block_scan,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { buffers._cumsum_blockSums.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements/block, block}},
            uniforms, uniform_size,
            pipeline_cumsum.scan_block_sums,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { output_buffer.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers._cumsum_blockSums.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements, block}},
            uniforms, uniform_size,
            pipeline_cumsum.add_block_offsets,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
            }
        );
    }

    else if (num_elements <= block*block*block) {
        size_t num_elements_1 = _CEIL_DIV(num_elements, block);
        resizeDeviceBuffer(buffers._cumsum_blockSums, num_elements_1, true);
        resizeDeviceBuffer(buffers._cumsum_blockSums2, _CEIL_DIV(num_elements_1,block), true);

        executeCompute(
            {{num_elements, block}},
            uniforms, uniform_size,
            pipeline_cumsum.block_scan,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { buffers._cumsum_blockSums.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements/block, block}},
            uniforms, uniform_size,
            pipeline_cumsum.block_scan,
            {
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums2.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { buffers._cumsum_blockSums.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers._cumsum_blockSums2.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements_1/block, block}},
            uniforms, uniform_size,
            pipeline_cumsum.scan_block_sums,
            {
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums2.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { buffers._cumsum_blockSums2.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements/block, block}},
            uniforms, uniform_size,
            pipeline_cumsum.add_block_offsets,
            {
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
                buffers._cumsum_blockSums2.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { output_buffer.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers._cumsum_blockSums.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_elements, block}},
            uniforms, uniform_size,
            pipeline_cumsum.add_block_offsets,
            {
                input_buffer.deviceBuffer,
                output_buffer.deviceBuffer,
                buffers._cumsum_blockSums.deviceBuffer,
            }
        );
    }

    // can't reasonably expect more than 1G splats
    // although there may be more than 1G sorting indices
    else {
        _THROW_ERROR("Too many numbers for cumsum");
    }

}

void VulkanGSRenderer::executeCalculateIndexBufferOffset(
    VulkanGSPipelineBuffers& buffers,
    bool read_count
) {
    PerfTimer::Timer<PerfTimer::CalculateIndexBufferOffset> timer(this);

    size_t num_elements = buffers.num_splats;

    executeCumsum(
        buffers,
        buffers.tiles_touched,
        buffers.index_buffer_offset
    );

    if (!read_count)
        return;
    if (commandBatchInProgress) bufferMemoryBarrier({
        { buffers.index_buffer_offset.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, TRANSFER_READ);
    int num_indices = readElement<int32_t>(buffers.index_buffer_offset.deviceBuffer, num_elements-1);
    buffers.num_indices = (size_t)num_indices;
    {
        auto& w = PerfTimer::work_counters;
        w.forward_passes++;
        w.tile_intersections_total += (uint64_t)num_indices;
        w.tile_intersections_last = (uint64_t)num_indices;
        w.tile_intersections_max = std::max(w.tile_intersections_max, (uint64_t)num_indices);
    }
    // printf("num_splats=%d num_indices=%d\n", (int)num_elements, (int)num_indices);
}

void VulkanGSRenderer::executeSort(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    int num_bits,
    bool backward_sidecar,
    const _VulkanBuffer* window_count
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::SortRTS> timer(this);

    size_t num_elements = buffers.unsorted_keys().deviceSize();
    if (num_elements != buffers.unsorted_gauss_idx().deviceSize())
        _THROW_ERROR("number of elements don't match in executeSort");

    constexpr int RADIX = DeterministicBackward::kRadix;
    constexpr int PARTITION_SIZE = DeterministicBackward::kRadixPartition;
    const auto& count_buffer = window_count ? *window_count : isect_count;

    auto& globalHistogram = buffers._sorting_histogram;
    auto& partitionHistogram = buffers._sorting_histogram_cumsum;

    // deferred: num_elements is the buffer capacity (the dispatch size comes from the GPU-side count)
    const size_t num_parts = _CEIL_DIV(num_elements, PARTITION_SIZE);

    int max_nonzero_bit = 8*sizeof(sortingKey_t);
    if (num_bits == -1 && sizeof(sortingKey_t) == 8) {
        int32_t num_tiles = (int32_t)(uniforms.grid_height*uniforms.grid_width);
        max_nonzero_bit = 23;  // float fraction bits
        int32_t temp = num_tiles;
        while (temp)
            temp >>= 1, max_nonzero_bit++;
    }
    else if (num_bits >= 0)
        max_nonzero_bit = num_bits;
    int num_passes = _CEIL_DIV(max_nonzero_bit, 8);

    resizeDeviceBuffer(partitionHistogram, num_parts*RADIX);
    resizeDeviceBuffer(buffers.sorted_keys(), num_elements);
    resizeDeviceBuffer(buffers.sorted_gauss_idx(), num_elements);

    clearDeviceBuffer(globalHistogram, num_passes * sizeof(sortingKey_t)*RADIX);
    if (backward_sidecar)
        persplat_probe_receipt_.radix_histogram_clear_bytes += globalHistogram.deviceBuffer.size;
    bufferMemoryBarrier({
        { globalHistogram.deviceBuffer, TRANSFER_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);

    for (int pass = 0; 8*pass < max_nonzero_bit; pass++) {

        auto& pipeline_sorting = buffers.is_unsorted_1 ? pipeline_sorting_1 : pipeline_sorting_2;

        uint32_t uniforms[2];
        uniforms[0] = (uint32_t)pass;
        uniforms[1] = (uint32_t)num_elements;

        if (pass)
        bufferMemoryBarrier({
            { buffers.unsorted_keys().deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.unsorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_parts, 1}},
            uniforms, 2*sizeof(int32_t),
            pipeline_sorting.upsweep,
            {
                buffers.unsorted_keys().deviceBuffer,
                globalHistogram.deviceBuffer,
                partitionHistogram.deviceBuffer,
                count_buffer,
            },
            GATE_SORT
        );

        bufferMemoryBarrier({
            { globalHistogram.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { partitionHistogram.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{RADIX, 1}},
            uniforms, 2*sizeof(int32_t),
            pipeline_sorting.spine,
            {
                globalHistogram.deviceBuffer,
                partitionHistogram.deviceBuffer,
                count_buffer,
            }
        );

        bufferMemoryBarrier({
            { globalHistogram.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { partitionHistogram.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ);
        executeCompute(
            {{num_parts, 1}},
            uniforms, 2*sizeof(int32_t),
            pipeline_sorting.downsweep,
            {
                globalHistogram.deviceBuffer,
                partitionHistogram.deviceBuffer,
                buffers.unsorted_keys().deviceBuffer,
                buffers.unsorted_gauss_idx().deviceBuffer,
                buffers.sorted_keys().deviceBuffer,
                buffers.sorted_gauss_idx().deviceBuffer,
                count_buffer,
            },
            GATE_SORT
        );

        if (backward_sidecar) {
            ++persplat_probe_receipt_.radix_passes;
            persplat_probe_receipt_.radix_workgroups += 2 * num_parts + RADIX;
        }
        buffers.is_unsorted_1 = !buffers.is_unsorted_1;
    }
    buffers.is_unsorted_1 = !buffers.is_unsorted_1;

}


// ---------------------------------------------------------------------------------------------
// Batched training steps: GPU-driven tile pipeline (no host readback of the intersection count)

void VulkanGSRenderer::writeIsectCount(uint32_t n) {
    DEVICE_GUARD;
    vkCmdUpdateBuffer(command_buffer, isect_count.buffer, 0, sizeof(uint32_t), &n);
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
}

size_t VulkanGSRenderer::isectCapacity(const VulkanGSPipelineBuffers& buffers) const {
    // all four ping-pong buffers are allocated together; keep one spare key for the tile-range kernel
    size_t alloc = std::min({
        buffers.sorting_keys_1.deviceBuffer.allocSize, buffers.sorting_keys_2.deviceBuffer.allocSize,
        buffers.sorting_gauss_idx_1.deviceBuffer.allocSize, buffers.sorting_gauss_idx_2.deviceBuffer.allocSize});
    size_t elements = alloc / sizeof(sortingKey_t);
    return elements > 0 ? elements - 1 : 0;
}

void VulkanGSRenderer::ensureIsectCapacity(VulkanGSPipelineBuffers& buffers, size_t want) {
    size_t capacity = isectCapacity(buffers);
    if (capacity < want) {
        // contents are scratch; geometric growth like the append buffers
        capacity = std::max(want, capacity + (capacity >> 1));
        const size_t elements = capacity + 1;
        resizeDeviceBuffer(buffers.sorting_keys_1, elements);
        resizeDeviceBuffer(buffers.sorting_keys_2, elements);
        resizeDeviceBuffer(buffers.sorting_gauss_idx_1, elements);
        resizeDeviceBuffer(buffers.sorting_gauss_idx_2, elements);
        resizeDeviceBuffer(buffers._sorting_histogram_cumsum, _CEIL_DIV(elements, 4096) * 256);
        PerfTimer::work_counters.step_buffer_reallocs++;
    }
    // logical size = the whole allocation (a legacy step may have set it to its exact count)
    for (auto* b : {&buffers.sorting_keys_1, &buffers.sorting_keys_2})
        b->deviceBuffer.size = b->deviceBuffer.allocSize;
    for (auto* b : {&buffers.sorting_gauss_idx_1, &buffers.sorting_gauss_idx_2})
        b->deviceBuffer.size = b->deviceBuffer.allocSize;
}

void VulkanGSRenderer::setIsectCapacityExact(VulkanGSPipelineBuffers& buffers, size_t capacity) {
    const size_t elements = capacity + 1;
    for (auto* b : {&buffers.sorting_keys_1, &buffers.sorting_keys_2})
        resizeDeviceBuffer(*b, elements, false);
    for (auto* b : {&buffers.sorting_gauss_idx_1, &buffers.sorting_gauss_idx_2})
        resizeDeviceBuffer(*b, elements, false);
    resizeDeviceBuffer(buffers._sorting_histogram_cumsum, _CEIL_DIV(elements, 4096) * 256, false);
}

void VulkanGSRenderer::gateBeginBatch() {
    // status = 0: no step done, no overflow
    vkCmdFillBuffer(command_buffer, gate_status.buffer, 0, gate_status.size, 0);
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    gate_active = true;
    gate_step = 0;
}

void VulkanGSRenderer::gateBeginStep(uint32_t step_in_batch) {
    if (step_in_batch >= kGateMaxSteps)
        throw std::runtime_error("too many steps in one gated batch");
    gate_step = step_in_batch;
    timestamp_scheduling_only = step_in_batch > 0;
    // WAR/RAW hazards between the scratch buffers of consecutive steps (the fence used to provide this)
    if (step_in_batch > 0)
        fullBarrier();
}

void VulkanGSRenderer::executeTilesDeferred(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    const GatePlan& plan
) {
    DEVICE_GUARD;
    gate_plan = plan;

    executeCalculateIndexBufferOffset(buffers, false);
    fullBarrier();  // projection outputs and the prefix sum are read by the gate and by key generation

    struct { uint32_t num_splats, capacity, step_idx, pad; uint32_t base[kGateSlots][4]; } gate_uniforms = {};
    gate_uniforms.num_splats = (uint32_t)buffers.num_splats;
    gate_uniforms.capacity = (uint32_t)isectCapacity(buffers);
    gate_uniforms.step_idx = gate_step;
    memcpy(gate_uniforms.base, plan.base, sizeof(plan.base));
    executeCompute(
        {{1, 1}},
        &gate_uniforms, sizeof(gate_uniforms),
        pipeline_step_gate,
        {
            buffers.index_buffer_offset.deviceBuffer,
            gate_status,
            isect_count,
            gate_args,
        }
    );
    {  // gate outputs: indirect arguments, count, status
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    executeGenerateKeys(uniforms, buffers);
    executeSort(uniforms, buffers, -1);
    executeComputeTileRanges(uniforms, buffers);
}

void VulkanGSRenderer::gateEndBatch() {
    gate_active = false;
    timestamp_scheduling_only = false;
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy region = {};
    region.size = kGateStatusWords * sizeof(uint32_t);
    vkCmdCopyBuffer(command_buffer, gate_status.buffer, gate_host_buffer, 1, &region);
    VkMemoryBarrier host = {};
    host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &host, 0, nullptr, 0, nullptr);
}

VulkanGSRenderer::GateResult VulkanGSRenderer::gateResult() const {
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = gate_host_memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    vkInvalidateMappedMemoryRanges(device, 1, &range);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    GateResult r;
    r.steps_done = gate_host_status[0];
    r.overflow = gate_host_status[1] != 0;
    r.needed = gate_host_status[2];
    for (uint32_t i = 0; i < kGateMaxSteps; i++)
        r.isects[i] = gate_host_status[4 + i];
    return r;
}

void VulkanGSRenderer::ensureSparseTileBuffers(size_t num_tiles) {
    if (num_tiles <= sparse_capacity)
        return;
    if (commandBatchInProgress)
        _THROW_ERROR("sparse tile buffers must be grown outside a command batch");
    for (auto* b : {&sparse_residual, &sparse_mask, &sparse_active_tiles}) {
        destroyBuffer(*b);
        createBuffer(num_tiles * sizeof(uint32_t), *b);
    }
    sparse_capacity = num_tiles;
}

void VulkanGSRenderer::ensureLossReadbackBuffers(size_t num_tiles) {
    if (num_tiles == 0)
        return;
    if (num_tiles <= sparse_capacity && num_tiles <= loss_host_capacity_ && loss_host_buffer_ != VK_NULL_HANDLE)
        return;
    if (commandBatchInProgress)
        _THROW_ERROR("loss readback buffers must be grown outside a command batch");
    ensureSparseTileBuffers(num_tiles);
    if (num_tiles > loss_host_capacity_ || loss_host_buffer_ == VK_NULL_HANDLE) {
        if (loss_host_buffer_ != VK_NULL_HANDLE) {
            waitIdle();
            destroyHostReadbackBuffer(loss_host_buffer_, loss_host_memory_);
            loss_host_ptr_ = nullptr;
            loss_host_capacity_ = 0;
        }
        void* ptr = nullptr;
        createHostReadbackBuffer(num_tiles * sizeof(uint32_t), loss_host_buffer_, loss_host_memory_, ptr);
        loss_host_ptr_ = static_cast<const volatile uint32_t*>(ptr);
        loss_host_capacity_ = num_tiles;
    }
}

void VulkanGSRenderer::recordBatchLossL1(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    last_loss_recorded_ = false;
    if (uniforms.image_width == 0u || uniforms.image_height == 0u ||
        uniforms.grid_width == 0u || uniforms.grid_height == 0u) {
        return;
    }
    const size_t num_tiles = static_cast<size_t>(uniforms.grid_width) * static_cast<size_t>(uniforms.grid_height);
    if (num_tiles == 0u || num_tiles > sparse_capacity || num_tiles > loss_host_capacity_ ||
        loss_host_buffer_ == VK_NULL_HANDLE ||
        buffers.pixel_state.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.ref_image.deviceBuffer.buffer == VK_NULL_HANDLE) {
        return;
    }

    DEVICE_GUARD;

    if (uniforms.use_tile_list == 0u) {
        if (!gate_active && buffers.num_indices == 0)
            bufferMemoryBarrier({{buffers.pixel_state.deviceBuffer, TRANSFER_WRITE}}, COMPUTE_SHADER_READ);
        const uint32_t residual_uniforms[4] = {
            uniforms.image_width, uniforms.image_height, uniforms.grid_width, 0u
        };
        executeCompute(
            {{uniforms.grid_width, 1}, {uniforms.grid_height, 1}},
            residual_uniforms, sizeof(residual_uniforms),
            pipeline_sparse_residual,
            { buffers.pixel_state.deviceBuffer, buffers.ref_image.deviceBuffer, sparse_residual }
        );
    }

    VkMemoryBarrier to_transfer = {};
    to_transfer.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    to_transfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &to_transfer, 0, nullptr, 0, nullptr
    );

    VkBufferCopy region = {};
    region.size = static_cast<VkDeviceSize>(num_tiles * sizeof(uint32_t));
    vkCmdCopyBuffer(command_buffer, sparse_residual.buffer, loss_host_buffer_, 1, &region);

    VkMemoryBarrier to_host = {};
    to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &to_host, 0, nullptr, 0, nullptr
    );

    last_loss_width_ = uniforms.image_width;
    last_loss_height_ = uniforms.image_height;
    last_loss_grid_width_ = uniforms.grid_width;
    last_loss_grid_height_ = uniforms.grid_height;
    last_loss_recorded_ = true;
}

float VulkanGSRenderer::readBatchLossL1() {
    if (!last_loss_recorded_ || loss_host_buffer_ == VK_NULL_HANDLE || loss_host_ptr_ == nullptr) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    last_loss_recorded_ = false;
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = loss_host_memory_;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    const VkResult invalidated = vkInvalidateMappedMemoryRanges(device, 1, &range);
    if (requiresStrictResults() && invalidated != VK_SUCCESS)
        throw std::runtime_error("Failed to invalidate optimizer loss readback memory");
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const uint32_t w = last_loss_width_;
    const uint32_t h = last_loss_height_;
    const uint32_t gw = last_loss_grid_width_;
    const uint32_t gh = last_loss_grid_height_;
    if (w == 0u || h == 0u || gw == 0u || gh == 0u) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    double weighted_sum = 0.0;
    double total_pixels = 0.0;
    for (uint32_t ty = 0; ty < gh; ++ty) {
        const uint32_t th = std::min<uint32_t>(TILE_HEIGHT, h - ty * TILE_HEIGHT);
        for (uint32_t tx = 0; tx < gw; ++tx) {
            const uint32_t tw = std::min<uint32_t>(TILE_WIDTH, w - tx * TILE_WIDTH);
            const uint32_t bits = loss_host_ptr_[ty * gw + tx];
            float tile_l1 = 0.0f;
            std::memcpy(&tile_l1, &bits, sizeof(float));
            if (!std::isfinite(tile_l1)) {
                if (requiresStrictResults())
                    throw std::runtime_error("Optimizer loss readback contains a nonfinite tile");
                continue;
            }
            const double pix = static_cast<double>(tw) * static_cast<double>(th);
            weighted_sum += static_cast<double>(tile_l1) * pix;
            total_pixels += pix;
        }
    }
    if (total_pixels <= 0.0) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return static_cast<float>(weighted_sum / total_pixels);
}

void VulkanGSRenderer::executeSelectSparseTiles(
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    float quantile,
    int halo
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::SelectSparseTiles> timer(this);
    const uint32_t num_tiles = uniforms.grid_width * uniforms.grid_height;
    if (num_tiles > sparse_capacity)
        _THROW_ERROR("sparse tile buffers too small for this image");

    const uint32_t residual_uniforms[4] = {uniforms.image_width, uniforms.image_height, uniforms.grid_width, 0};
    executeCompute(
        {{uniforms.grid_width, 1}, {uniforms.grid_height, 1}},
        residual_uniforms, sizeof(residual_uniforms),
        pipeline_sparse_residual,
        { buffers.pixel_state.deviceBuffer, buffers.ref_image.deviceBuffer, sparse_residual }
    );
    fullBarrier();

    struct { uint32_t num_tiles, grid_width, keep, full, halo, args_offset, gate_ok_index, pad; } select_uniforms = {};
    select_uniforms.num_tiles = num_tiles;
    select_uniforms.grid_width = uniforms.grid_width;
    select_uniforms.keep = std::max<uint32_t>(1, (uint32_t)std::ceil((1.0 - (double)quantile) * num_tiles));
    select_uniforms.full = 0;
    select_uniforms.halo = (uint32_t)std::max(halo, 0);
    select_uniforms.args_offset = 0;
    select_uniforms.gate_ok_index = gate_active ? (gate_step * kGateSlots + GATE_RASTER_BWD) * 4 : 0xffffffffu;
    executeCompute(
        {{1, 1}},
        &select_uniforms, sizeof(select_uniforms),
        pipeline_sparse_select,
        { sparse_residual, sparse_mask, sparse_active_tiles, sparse_args, gate_args, sparse_counters }
    );
    {  // list, arguments and counter: read by the SSIM and raster backward kernels (indirect arguments included)
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
}

uint64_t VulkanGSRenderer::sparseTilesDispatched() {
    if (commandBatchInProgress)
        _THROW_ERROR("sparseTilesDispatched called inside a command batch");
    // a diagnostic readback, not part of any step: keep fence_waits_total a measure of the step path
    auto& fences = PerfTimer::work_counters.fence_waits_total;
    const uint64_t fences_before = fences;
    const uint32_t now = (uint32_t)readElement<int32_t>(sparse_counters, 0);
    fences = fences_before;
    sparse_counter_total += (uint32_t)(now - sparse_counter_last);
    sparse_counter_last = now;
    return sparse_counter_total;
}

void VulkanGSRenderer::resetAgoGpuCounters() {
    if (ago_gpu_counters_buf_.buffer == VK_NULL_HANDLE) {
        return;
    }
    DEVICE_GUARD;
    bufferMemoryBarrier({{ ago_gpu_counters_buf_, COMPUTE_SHADER_READ_WRITE }}, TRANSFER_WRITE);
    vkCmdFillBuffer(command_buffer, ago_gpu_counters_buf_.buffer, 0, kAgoGpuCounterCount * sizeof(uint32_t), 0);
}

bool VulkanGSRenderer::readAgoGpuCounters(uint32_t out_counters[4]) {
    if (ago_gpu_counters_buf_.buffer == VK_NULL_HANDLE || commandBatchInProgress) {
        return false;
    }
    // Diagnostic profiling readback: keep fence_waits_total a measure of the step path.
    auto& fences = PerfTimer::work_counters.fence_waits_total;
    const uint64_t fences_before = fences;
    downloadDeviceSlice(ago_gpu_counters_buf_, 0u, out_counters, 4u * sizeof(uint32_t));
    fences = fences_before;
    return true;
}

int VulkanGSRenderer::sampleBackwardImpl() {
    initRasterizationBackwardScheduler();
    gate_backward_impl = (int)sampleBackwardAlternative();
    return gate_backward_impl;
}

VulkanGSRenderer::RasterBackwardImpl VulkanGSRenderer::sampleBackwardAlternative() {
    if (forced_backward_impl >= 0)
        return (RasterBackwardImpl)forced_backward_impl;
    return rasterizeBackwardAlternatives[rasterizeBackwardScheduler.sample()];
}

std::vector<int> VulkanGSRenderer::backwardImplCandidates() {
    initRasterizationBackwardScheduler();
    std::vector<int> out;
    for (auto impl : rasterizeBackwardAlternatives)
        out.push_back((int)impl);
    return out;
}

void VulkanGSRenderer::forceBackwardImpl(int impl) {
    if (impl >= 0) {
        auto c = backwardImplCandidates();
        if (std::find(c.begin(), c.end(), impl) == c.end())
            throw std::invalid_argument("backward variant not available on this device");
    }
    forced_backward_impl = impl;
}

void VulkanGSRenderer::setBackwardPinAfter(size_t updates) {
    backward_pin_after = updates;
    if (!rasterizeBackwardScheduler.empty())
        rasterizeBackwardScheduler.set_pin_after(updates);
}


int32_t VulkanGSRenderer::executeSum(
    VulkanGSPipelineBuffers& buffers,
    Buffer<int32_t> &input_buffer
) {
    PerfTimer::Timer<PerfTimer::_Sum> timer(this);
    // DEVICE_GUARD;

    size_t num_elements = input_buffer.deviceSize();

    clearDeviceBuffer(buffers._temp_sum, 1);
    bufferMemoryBarrier({
        { buffers._temp_sum.deviceBuffer, TRANSFER_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);

    executeCompute(
        {{num_elements, 1024}},
        &num_elements, sizeof(uint32_t),
        pipeline_sum,
        {
            input_buffer.deviceBuffer,
            buffers._temp_sum.deviceBuffer,
        }
    );

    bufferMemoryBarrier({
        { buffers._temp_sum.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, TRANSFER_READ);

    copyFromDevice(buffers._temp_sum);
    return buffers._temp_sum[0];
}

void VulkanGSRenderer::executeWhere(
    VulkanGSPipelineBuffers& buffers,
    Buffer<int32_t> &input_buffer,
    Buffer<int32_t> &output_buffer
) {
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::_Where> timer(this);

    size_t num_elements = input_buffer.deviceSize();

    executeCumsum(
        buffers,
        input_buffer,
        buffers._temp_cumsum
    );

    bufferMemoryBarrier({
        { buffers._temp_cumsum.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, TRANSFER_READ);
    int32_t num_nonzero = readElement<int32_t>(buffers._temp_cumsum.deviceBuffer, num_elements-1);

    executeCompute(
        {{num_elements, 256}},
        (uint32_t*)&num_elements, sizeof(uint32_t),
        pipeline_where,
        {
            input_buffer.deviceBuffer,
            buffers._temp_cumsum.deviceBuffer,
            resizeDeviceBuffer(output_buffer, num_nonzero),
        }
    );
}
