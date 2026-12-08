#pragma once

#include "gs_pipeline.h"
#include "deterministic_backward_plan.h"

#include "perf_timer.h"
#include "scheduler.h"
#include <optional>


PACK_STRUCT(struct VulkanGSRendererUniforms {
    uint32_t image_height;
    uint32_t image_width;
    uint32_t grid_height;
    uint32_t grid_width;
    uint32_t num_splats;
    uint32_t active_sh;
    uint32_t step;
    uint32_t camera_model;
    float fx;
    float fy;
    float cx;
    float cy;
    float dist_coeffs[4];
    float world_view_transform[16];
    uint32_t use_tile_list;  // 1: backward kernels run over the compacted active-tile list
    uint32_t freeze_flags;  // bit 0: IMAGINED groups present, bit 1: protected LOCKED groups present (backward skips their atomics)
    uint32_t num_groups;
    uint32_t ago_telemetry_enabled;
    float depth_loss_scale;    // lambda_depth / (H * W); 0.0 disables depth loss
    float depth_huber_delta;   // Huber delta in meters
    float depth_inv_scale;     // 1.0 / world_to_normalized_scale (meters per normalized unit)
    uint32_t render_exclude_flags;  // S104: bit 0: GROUP_STATE_EXCLUDED_RENDER, bit 1: splat FROZEN_INVISIBLE, bit 2: GPU workload counters enabled
    uint32_t depth_height;     // Native depth height (0 -> image_height)
    uint32_t depth_width;      // Native depth width (0 -> image_width)
    uint32_t depth_format;     // 0: legacy float2 (depth_m, weight); 1: packed uint16 mm (2 px per uint32)
    uint32_t depth_pad;
});


class VulkanGSRenderer : public VulkanGSPipeline {
public:
    VulkanGSRenderer();
    ~VulkanGSRenderer();

    void initialize(const ShaderInputs &spirv_paths, int device_id, bool strict = false);
    void cleanup();

    void executeProjectionForward(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers, size_t alloc_reserve=0);
    void executeGenerateKeys(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers);
    void executeComputeTileRanges(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers);
    void executeRasterizeForward(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers);
    void executeRasterizeForwardDepth(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers);
    void executeRasterizeBackward(
        const VulkanGSRendererUniforms& uniforms,
        VulkanGSPipelineBuffers& buffers,
        const _VulkanBuffer* train_depth_weight_buf = nullptr
    );
    void replayRasterizeBackwardInTileOrder(const VulkanGSRendererUniforms& uniforms,
                                            VulkanGSPipelineBuffers& buffers, bool reverse,
                                            std::optional<uint32_t> single_tile = std::nullopt);
    void readPerSplatBackwardPartials(size_t intersections, float* partials);
    struct PerSplatProbeReceipt {
        const char* status = "disabled";
        const char* fallback = nullptr;
        uint64_t intersections = 0;
        uint64_t tiles = 0;
        uint64_t rows = 0;
        uint64_t window_count = 0;
        uint64_t window_capacity = 0;
        uint64_t scratch_budget = 0;
        uint64_t max_device_push_constants = 0;
        uint32_t freeze_flags = 0;
        std::vector<DeterministicBackward::TileWindow> windows;
        uint64_t emitter_dispatches = 0;
        uint64_t pack_dispatches = 0;
        uint64_t gather_dispatches = 0;
        uint64_t pack_workgroups = 0;
        uint64_t radix_workgroups = 0;
        uint64_t radix_passes = 0;
        uint64_t gather_workgroups = 0;
        uint64_t readback_bytes = 0;
        uint64_t readback_staging_growth_bytes = 0;
        uint64_t partial_clear_bytes = 0;
        uint64_t radix_histogram_clear_bytes = 0;
        uint64_t scratch_buffer_bytes = 0;
        uint64_t scratch_device_bytes = 0;
        uint64_t scratch_buffer_allocations = 0;
        uint64_t layout_host_bytes = 0;
        bool extended_windows = false;
        bool ordered_packed_depth = false;
        uint64_t layout_readback_slices = 0;
        uint64_t window_chunk_fences = 0;
        std::vector<uint32_t> window_chunks;
    };
    void executePerSplatBackwardProbe(const VulkanGSRendererUniforms& uniforms,
                                    VulkanGSPipelineBuffers& buffers, const _VulkanBuffer* depth,
                                    bool deterministic, bool external_strategy,
                                    size_t max_windows = 0, size_t scratch_budget = 0,
                                    DeterministicBackward::WindowLayout layout = DeterministicBackward::WindowLayout::Standard,
                                    bool allow_legacy_group_freeze = false, bool ordered_packed_depth = false);
    bool hasOrderedPackedDepthShaders() const;
    void checkStreamingRasterCapacity(const VulkanGSPipelineBuffers& buffers, size_t tiles) const;
    void checkRasterSortCapacity(const VulkanGSPipelineBuffers& buffers, size_t tiles,
                                 const VkPhysicalDeviceLimits& limits, bool streaming) const;
    bool supportsPerSplatProbeControls(const VulkanGSRendererUniforms& uniforms,
                                      const VulkanGSPipelineBuffers& buffers, bool external_strategy,
                                      bool allow_legacy_group_freeze, bool ordered_packed_depth = false) const;
    const PerSplatProbeReceipt& perSplatProbeReceipt() const { return persplat_probe_receipt_; }
    // true when the backward pass of the scheduler pick `impl` is dispatched per pixel (2D) rather than per tile
    static bool backwardImplIsPerPixel(int impl) { return impl == 0; }

    // read_count: legacy path, blocks on a fence to learn the intersection count on the host
    void executeCalculateIndexBufferOffset(VulkanGSPipelineBuffers& buffers, bool read_count=true);
    void executeSort(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers,
                     int num_bits, bool backward_sidecar = false, const _VulkanBuffer* window_count = nullptr);
    // Diagnostic only, after the completed raster and before its resident buffers are reused.
    void readSortedRasterPrefixes(VulkanGSPipelineBuffers& buffers, size_t intersections,
                                  void* keys, int32_t* rows, size_t offsets, int32_t* tile_offsets);

    // ---- batched training steps without host round trips (see step_gate.slang) ----
    // Intersection-sized buffers keep a capacity; the gate checks the GPU-side count against it.
    size_t isectCapacity(const VulkanGSPipelineBuffers& buffers) const;
    // test hook: reallocate the intersection buffers to exactly this capacity (also shrinks)
    void setIsectCapacityExact(VulkanGSPipelineBuffers& buffers, size_t capacity);
    void ensureIsectCapacity(VulkanGSPipelineBuffers& buffers, size_t want);
    // Call inside one DeviceGuard around the whole batch: begin, then per step beginStep + tiles, then end.
    void gateBeginBatch();
    void gateBeginStep(uint32_t step_in_batch);
    // cumsum + gate + generate keys + sort + tile ranges, all driven by the GPU-side count
    void executeTilesDeferred(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers,
                              const GatePlan& plan);
    void writeIsectCount(uint32_t n);  // legacy path: host-known count for the sort / tile-range kernels
    void gateEndBatch();  // copies the status to the host mirror; the batch fence makes it readable
    struct GateResult {
        uint32_t steps_done = 0;
        bool overflow = false;
        uint32_t needed = 0;  // intersection count of the first overflowing step
        uint32_t isects[kGateMaxSteps] = {};
    };
    GateResult gateResult() const;
    int sampleBackwardImpl();  // scheduler pick (RasterBackwardImpl as int) for the next backward pass
    void setBackwardPinAfter(size_t updates);
    // Force one backward variant (RasterBackwardImpl value) instead of the scheduler; -1 restores scheduling.
    void forceBackwardImpl(int impl);
    std::vector<int> backwardImplCandidates();

    // ---- sparse tile backward ----
    // Per-tile residual -> quantile threshold -> halo dilation -> compacted tile list + indirect arguments,
    // all on the GPU (sparse_tiles.slang). The raster-backward and SSIM-backward kernels then run over the
    // listed tiles only. Must be called after the forward render and before both backward kernels.
    void executeSelectSparseTiles(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers,
                                  float quantile, int halo);
    // Grow the tile-sized scratch buffers; call outside a command batch.
    void ensureSparseTileBuffers(size_t num_tiles);
    // Tiles dispatched by sparse backward passes so far (device counter; reads back, never call mid-step).
    uint64_t sparseTilesDispatched();

    // ---- scalar batch L1 photometric loss readback (zero extra fences) ----
    // Grows the tile-residual & host-mapped mirror buffers outside a command batch.
    void ensureLossReadbackBuffers(size_t num_tiles);
    // Records per-tile RGB L1 residual + transfer to the host mirror inside the active batch.
    void recordBatchLossL1(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers);
    // Reads the pixel-weighted mean RGB L1 loss after the batch fence completes (NaN if unrecorded).
    float readBatchLossL1();

    // S104 Phase 12: Device-side GPU workload counters (zeroed & incremented only when stage profiling is enabled).
    // Slots: [0]=gpu_projected_gaussians, [1]=gpu_tile_intersections,
    //        [2]=gpu_backward_tiles_executed, [3]=gpu_backward_tiles_skipped.
    static constexpr size_t kAgoGpuCounterCount = 8u;
    void resetAgoGpuCounters();
    bool readAgoGpuCounters(uint32_t out_counters[4]);

    // W14: Opt-in per-splat GPU provenance counters (2 x u32 = 8 B/splat when enabled, 0 B when off).
    void setProvenanceCountersEnabled(bool enabled) { provenance_counters_enabled_ = enabled; }
    bool getProvenanceCountersEnabled() const { return provenance_counters_enabled_; }

private:
    enum class BackwardTileOrder { Concurrent, Ascending, Descending, ConcurrentPerSplat, PerSplatPartials };
    void executeRasterizeBackwardImpl(const VulkanGSRendererUniforms& uniforms,
                                      VulkanGSPipelineBuffers& buffers, const _VulkanBuffer* train_depth_weight_buf,
                                      BackwardTileOrder order, std::optional<uint32_t> single_tile = std::nullopt,
                                      const DeterministicBackward::TileWindow* window = nullptr,
                                      bool ordered_packed_depth = false);
    _VulkanBuffer ordered_backward_tile_;
    PerSplatProbeReceipt persplat_probe_receipt_;
    VulkanGSPipelineBuffers backward_radix_scratch_;
    Buffer<float> backward_partials_;
    _VulkanBuffer backward_window_count_;
    std::array<_VulkanBuffer*, 8> backwardProbeScratch();
    DeterministicBackward::WindowPlan validateWindowLayout(VulkanGSPipelineBuffers& buffers, size_t max_windows,
                                                          DeterministicBackward::WindowLayout layout);
    void executePerSplatGather(const VulkanGSRendererUniforms& uniforms, VulkanGSPipelineBuffers& buffers,
                              const DeterministicBackward::Plan& plan,
                              const DeterministicBackward::TileWindow* window = nullptr,
                              bool ordered_packed_depth = false);
    bool preparePerSplatProbeShaders(bool windowed = false, bool ordered_packed_depth = false);
    std::array<ShaderInput, 8> backward_probe_shaders_;
    _ComputePipeline pipeline_backward_partials_ = _ComputePipeline(22);
    _ComputePipeline pipeline_backward_keys_ = _ComputePipeline(3);
    _ComputePipeline pipeline_backward_gather_ = _ComputePipeline(6);
    _ComputePipeline pipeline_backward_window_partials_ = _ComputePipeline(22);
    _ComputePipeline pipeline_backward_window_keys_ = _ComputePipeline(3);
    _ComputePipeline pipeline_backward_window_gather_ = _ComputePipeline(6);
    _ComputePipeline pipeline_backward_window_depth_partials_ = _ComputePipeline(22);
    _ComputePipeline pipeline_backward_window_depth_gather_ = _ComputePipeline(7);

    enum class RasterBackwardImpl {
        PerPixel = 0,
        PerSplat = 1,
        Tensor_0_8_0 = 2,
        Tensor_0_8_8 = 3,
        Tensor_1_16_0 = 4,
        size = 5,
        Default = 0x3fffffff,
    };
    std::vector<RasterBackwardImpl> rasterizeBackwardAlternatives;
    ThompsonSamplingScheduler rasterizeBackwardScheduler;
    size_t backward_pin_after = 0;
    int forced_backward_impl = -1;
    RasterBackwardImpl sampleBackwardAlternative();
    int gate_backward_impl = 0;  // pick made at plan time for the step being recorded
    void initRasterizationBackwardScheduler();

protected:
    virtual DeviceRequirement getDeviceRequirement();

    void executeCumsum(
        VulkanGSPipelineBuffers &buffers,
        Buffer<int32_t> &input_buffer,
        Buffer<int32_t> &output_buffer
    );
    int32_t executeSum(
        VulkanGSPipelineBuffers &buffers,
        Buffer<int32_t> &input_buffer
    );
    void executeWhere(
        VulkanGSPipelineBuffers& buffers,
        Buffer<int32_t> &input_buffer,
        Buffer<int32_t> &output_buffer
    );

    _ComputePipeline pipeline_projection_forward = _ComputePipeline(16);
    _ComputePipeline pipeline_generate_keys = _ComputePipeline(7);
    _ComputePipeline pipeline_step_gate = _ComputePipeline(4);
    _ComputePipeline pipeline_sparse_residual = _ComputePipeline(3);
    _ComputePipeline pipeline_sparse_select = _ComputePipeline(6);
    _VulkanBuffer sparse_residual, sparse_mask, sparse_active_tiles;  // (tiles,) uint32
    _VulkanBuffer sparse_args;      // one VkDispatchIndirectCommand
    _VulkanBuffer sparse_counters;  // [0]: tiles dispatched by sparse backward passes (wraps at 2^32)
    _VulkanBuffer ago_gpu_counters_buf_;  // S104: 8-uint device atomic workload counters
    _VulkanBuffer prov_dummy_buf_;        // W14: 4-byte dummy buffer bound when provenance counters are disabled
    bool provenance_counters_enabled_ = false;
    size_t sparse_capacity = 0;
    uint32_t sparse_counter_last = 0;
    uint64_t sparse_counter_total = 0;
    VkBuffer loss_host_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory loss_host_memory_ = VK_NULL_HANDLE;
    const volatile uint32_t* loss_host_ptr_ = nullptr;
    size_t loss_host_capacity_ = 0;
    uint32_t last_loss_width_ = 0;
    uint32_t last_loss_height_ = 0;
    uint32_t last_loss_grid_width_ = 0;
    uint32_t last_loss_grid_height_ = 0;
    bool last_loss_recorded_ = false;
    _ComputePipeline pipeline_compute_tile_ranges[2] = {
        _ComputePipeline(3),
        _ComputePipeline(3)
    };
    _ComputePipelinePair pipeline_rasterize_forward = _ComputePipelinePair(7);
    _ComputePipelinePair pipeline_rasterize_forward_depth = _ComputePipelinePair(9);
    _ComputePipelinePair pipeline_rasterize_backward[(size_t)RasterBackwardImpl::size] = {
        _ComputePipelinePair(22),  // per pixel
        _ComputePipelinePair(22),  // per splat
        _ComputePipelinePair(22),  // tensor
        _ComputePipelinePair(22),  // tensor
        _ComputePipelinePair(22),  // tensor
    };
    // Per-step AGO rasterize-backward scratch buffers (zeroed & accumulated only when ago_telemetry_enabled != 0)
    Buffer<float> ago_contrib_step_buf_;
    Buffer<float> ago_abs_grad_step_buf_;
    struct _CumsumComputePipeline {
        _ComputePipeline single_pass = _ComputePipeline(2);
        _ComputePipeline block_scan = _ComputePipeline(3);
        _ComputePipeline scan_block_sums = _ComputePipeline(3);
        _ComputePipeline add_block_offsets = _ComputePipeline(3);
    } pipeline_cumsum;
    struct _RadixSortComputePipeline {
        _ComputePipeline upsweep = _ComputePipeline(4);
        _ComputePipeline spine = _ComputePipeline(3);
        _ComputePipeline downsweep = _ComputePipeline(7);
    } pipeline_sorting_1, pipeline_sorting_2;
    _ComputePipeline pipeline_sum = _ComputePipeline(2);
    _ComputePipeline pipeline_where = _ComputePipeline(3);
    _ComputePipeline pipeline_null = _ComputePipeline(0);

};
