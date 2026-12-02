#pragma once

#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include <map>
#include <memory>
#include <algorithm>  // std::sort
#include <atomic>
#include <cstring>  // memcpy
#include <functional>
#include <array>
#include <exception>
#include <optional>
#include <variant>


#include <cassert>

#include "buffer.h"
#include "shader_inputs.h"
#include "gpu_submission_timestamps.h"

union Uniform32_t {
    uint32_t u;
    float f;
};


class VulkanGSPipeline {
    struct ShadowResources {
        struct Slot {
            _VulkanBuffer buffer;
            bool published = false;
        };
        std::vector<Slot> slots;
        _VulkanBuffer staging;
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

public:
    using DeviceBuffer = _VulkanBuffer;

    // The caller exclusively owns this pipeline and its queue for the lease's lifetime.
    class ShadowTransfer {
    public:
        ShadowTransfer(const ShadowTransfer&) = delete;
        ShadowTransfer& operator=(const ShadowTransfer&) = delete;
        ~ShadowTransfer() noexcept;

        size_t allocate_device(size_t bytes, size_t reserved_bytes = 0);
        // Store the slot rather than its reference across further allocations.
        const DeviceBuffer& device_buffer(size_t slot) const;
        VkBuffer upload_staging(const void* data, size_t bytes);
        VkBuffer allocate_readback(size_t bytes);
        void read_staging(void* data, size_t bytes);
        VkCommandBuffer command_buffer() const;
        [[nodiscard]] VkResult submit_and_wait(bool inject_unconfirmed = false);
        bool submission_unconfirmed() const noexcept;
        // Validate all unique slots before publishing any of them.
        bool can_publish(size_t slot) const noexcept;
        bool publish(size_t slot, DeviceBuffer& live) noexcept;

    private:
        friend class VulkanGSPipeline;
        enum class State { Recording, Unsubmitted, Unconfirmed, Complete };
        explicit ShadowTransfer(VulkanGSPipeline& pipeline);
        void require_recording() const;
        VulkanGSPipeline& pipeline_;
        std::unique_ptr<ShadowResources> resources_;
        State state_ = State::Recording;
    };

    std::unique_ptr<ShadowTransfer> begin_shadow_transfer();
    bool native_transaction_quarantined() const noexcept { return pending_shadow_ != nullptr; }
    void require_live_device() const;
    uint64_t settled_optimizer_cursor() const;

    VulkanGSPipeline();
    ~VulkanGSPipeline();

    void initialize(int device_id, bool strict = false);
    void cleanup();
    void cleanupBuffers(VulkanGSPipelineBuffers& buffers);

    void createBuffer(size_t size, _VulkanBuffer& buffer, size_t allocation_limit = SIZE_MAX);
    size_t measureDeviceBufferAllocation(size_t size);
    void destroyBuffer(_VulkanBuffer &buffer);
    void resizeDeviceBuffer(_VulkanBuffer& deviceBuffer, size_t new_byte_size,
                            bool no_shrink=true, size_t allocation_limit=SIZE_MAX);
    template<typename T> _VulkanBuffer& resizeDeviceBuffer(Buffer<T>& buffer, size_t new_size, bool no_shrink=true);
    // Grow-only resize with geometric capacity: the logical size becomes new_size, the allocation is
    // reallocated (contents not preserved) only when it is too small, to max(needed, 1.5 * old).
    template<typename T> _VulkanBuffer& reserveDeviceBuffer(Buffer<T>& buffer, size_t new_size);
    template<typename T> _VulkanBuffer& clearDeviceBuffer(Buffer<T>& buffer, size_t new_size);
    template<typename T> _VulkanBuffer& resizeAndCopyDeviceBuffer(Buffer<T>& buffer, size_t new_size, bool clear);
    template<typename T> _VulkanBuffer& copyToDevice(Buffer<T>& buffer);
    template<typename T> void copyFromDevice(Buffer<T>& buffer);
    void uploadDeviceSlice(_VulkanBuffer& deviceBuffer, size_t dst_byte_offset, const void* src_data, size_t byte_size);
    enum class DeviceReadbackSource { NoBarrier, TransferWrite, TransferAndComputeWrite };
    void downloadDeviceSlice(const _VulkanBuffer& deviceBuffer, size_t src_byte_offset,
                             void* dst_data, size_t byte_size, DeviceReadbackSource source);
    void downloadDeviceSlice(const _VulkanBuffer& deviceBuffer, size_t src_byte_offset,
                             void* dst_data, size_t byte_size, bool after_transfer_write = false) {
        downloadDeviceSlice(deviceBuffer, src_byte_offset, dst_data, byte_size,
                            after_transfer_write ? DeviceReadbackSource::TransferWrite : DeviceReadbackSource::NoBarrier);
    }
    void copyFromDeviceToDevice(const _VulkanBuffer& src, _VulkanBuffer& dst);
    template<typename T> void copyFromDeviceToDevice(const Buffer<T>& src, Buffer<T>& dst);
    template<typename T> T readElement(const _VulkanBuffer& buffer, size_t index);
    template<typename T> void dumpRawBytesToFile(Buffer<T>& buffer, std::string filename);

    // Fence-free transfer path used by append: records into a dedicated command buffer and host staging
    // buffer, and is submitted without waiting. Queue order serializes it before the next submit.
    // Returns the mapped staging pointer; the previous append is waited on only if still running.
    uint8_t* beginAppendRecording(size_t staging_bytes);
    void submitAppendRecording();
    void settleAppendRecording();
    VkCommandBuffer appendCommandBuffer() const { return append_cb; }
    VkBuffer appendStagingBuffer() const { return append_stage.buffer; }
    // Asynchronous keyframe upload: copies `byte_size` bytes once into a persistent host-visible staging ring
    // slot and submits a dedicated transfer command buffer without a host wait (queue order plus a trailing
    // barrier serialize it before the next submit). A slot is reused only after its fence has signalled; a
    // wait is counted in `frame_upload_waits`. `dst` must already have capacity for `byte_size`.
    void uploadDeviceAsync(_VulkanBuffer& dst, const void* src, size_t byte_size);
    void waitUploads();
    bool async_frame_upload = true;
    // Destroys buffers replaced by an append once the GPU is done with them.
    void retireDeviceBuffer(const _VulkanBuffer& old_buffer) { retired_buffers.push_back(old_buffer); }

    void beginCommandBatch();
    class SubmissionProbe {
    public:
        SubmissionProbe(VulkanGSPipeline& pipeline, bool enabled, bool record_queries = false)
            : record_queries(record_queries), pipeline_(enabled ? &pipeline : nullptr) {
            if (pipeline_)
                pipeline_->submission_probe_ = this;
        }
        ~SubmissionProbe() {
            if (pipeline_)
                pipeline_->submission_probe_ = nullptr;
        }
        SubmissionProbe(const SubmissionProbe&) = delete;
        SubmissionProbe& operator=(const SubmissionProbe&) = delete;
        uint64_t count = 0;
        uint64_t timestamp_queries = 0;
        uint32_t peak_timestamp_queries = 0;
        const bool record_queries;
    private:
        VulkanGSPipeline* pipeline_;
    };
    void endCommandBatch(bool use_fence = true);
    void discardCommandBatch() noexcept;
    void waitIdle() {
        require_live_device();
        if (device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);
    }
    bool drainFailedSession(bool allow_append_fence = true) noexcept;
    bool requiresStrictResults() const noexcept { return strict_initialization_; }
    class ScopedStrictResults {
    public:
        ScopedStrictResults(VulkanGSPipeline& pipeline, bool enabled) noexcept
            : pipeline_(pipeline), previous_(pipeline.strict_initialization_) {
            pipeline_.strict_initialization_ = enabled || previous_;
        }
        ~ScopedStrictResults() { pipeline_.strict_initialization_ = previous_; }
        ScopedStrictResults(const ScopedStrictResults&) = delete;
        ScopedStrictResults& operator=(const ScopedStrictResults&) = delete;
    private:
        VulkanGSPipeline& pipeline_;
        const bool previous_;
    };
    bool checksCommandBatchResults() const noexcept {
        return strict_initialization_ || submission_capture_active_;
    }
    bool isCommandBatchInProgress() const {
        return commandBatchInProgress;
    }
    bool writeTimestamp(int delta);
    bool writeTimestampNoExcept(int delta);
    static constexpr uint32_t kTimestampQueryCount = 48;
    bool isTimestampQueriesEnabled() const { return timestamp_queries_enabled; }
    struct SubmissionTimestampCapture {
        uint64_t session_id = 0;
        uint32_t queue_family = UINT32_MAX;
        uint32_t timestamp_valid_bits = 0;
        double timestamp_period_ns = 0.0;
        std::array<uint8_t, VK_UUID_SIZE> device_uuid{};
        size_t dropped_submissions = 0;
        const char* unavailable_reason = nullptr;
        std::vector<vksplat::GpuSubmissionTimestamp> submissions;
    };
    void requestSubmissionTimestamps(bool enabled);
    void beginSubmissionTimestampCapture();
    SubmissionTimestampCapture finishSubmissionTimestampCapture();

    // Lightweight dedicated 64-query AGO hardware timestamp pool (independent of PerfTimer).
    static constexpr uint32_t kAgoTimestampQueryCount = 64;
    void resetAgoTimestamps(uint32_t first_query = 0, uint32_t query_count = kAgoTimestampQueryCount);
    void writeAgoTimestamp(uint32_t query_index, VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    std::optional<double> readTimestampDeltaMsOptional(uint32_t start_query, uint32_t end_query) const;
    double readTimestampDeltaMs(uint32_t start_query, uint32_t end_query) const;
    // Optional VK_EXT_debug_utils command-buffer labels for RGP / Perfetto correlation (no-op if unavailable).
    void beginDebugLabel(const char* name, float r = 0.2f, float g = 0.6f, float b = 0.9f, float a = 1.0f);
    void endDebugLabel();
    bool hasDebugUtilsLabels() const {
        return pfn_cmd_begin_debug_label_ != nullptr && pfn_cmd_end_debug_label_ != nullptr;
    }
    // Batched steps: only the first step of a batch records the full stage breakdown, the others only the
    // timers the backward-variant scheduler needs (the query pool is small).
    bool timestamp_scheduling_only = false;

    // GPU step gate for batched training steps (see step_gate.slang). Dispatches that depend on the tile
    // intersection count, or that mutate state after it, are dispatched indirectly through `gate_args`, so a
    // step whose count exceeds the buffer capacity (or follows such a step) becomes a no-op on the GPU.
    static constexpr uint32_t kGateSlots = 8;
    static constexpr uint32_t kGateMaxSteps = 8;
    enum GateSlot {
        GATE_GENERATE_KEYS = 0, GATE_SORT = 1, GATE_TILE_RANGES = 2, GATE_RASTER_FWD = 3,
        GATE_RASTER_BWD = 4, GATE_OPTIMIZER = 5, GATE_POST = 6,
    };
    // group counts of the host-known gate slots (cross-checked against the dispatch site)
    struct GatePlan { uint32_t base[kGateSlots][4] = {}; };
    bool gateActive() const { return gate_active; }

    size_t getPeakAllocSize() const
        { return peak_vram; }
    size_t getCurrentAllocSize() const
        { return current_vram; }
    size_t getStagingAllocBytes() const {
        size_t staging = stager.allocSize + append_stage.allocSize;
        for (const auto& s : upload_slots) {
            staging += s.allocSize;
        }
        return staging;
    }

    struct GpuMemoryStats {
        double device_buffers_mb = 0.0;
        double peak_device_buffers_mb = 0.0;
        double staging_buffers_mb = 0.0;
        double vram_used_mb = 0.0;
        double vram_budget_mb = 0.0;
        std::string source = "device_buffers_fallback";
    };
    GpuMemoryStats getGpuMemoryStats(size_t pipeline_buffers_bytes = 0) const;

    enum BarrierMask {
        TRANSFER_READ,
        TRANSFER_WRITE,
        TRANSFER_READ_WRITE,
        COMPUTE_SHADER_READ,
        COMPUTE_SHADER_WRITE,
        COMPUTE_SHADER_READ_WRITE,
        TRANSFER_COMPUTE_SHADER_READ,
        TRANSFER_COMPUTE_SHADER_WRITE,
        TRANSFER_COMPUTE_SHADER_READ_WRITE,
        HOST_READ,
        HOST_WRITE,
        HOST_READ_WRITE,
    };

    std::map<std::string, std::variant<uint32_t, std::vector<uint32_t>, bool, std::string>> get_device_info() const;
    uint32_t readPhysicalDeviceIdentity(VkPhysicalDeviceProperties2 &properties) const;

    struct SyncCounters {
        uint64_t host_guard_calls = 0;
        uint64_t end_command_batch_calls = 0;
        uint64_t fence_wait_calls = 0;
        uint64_t fence_wait_ns = 0;
        uint64_t queue_submits = 0;
    };
    void recordHostGuardCall() {
        sync_host_guard_calls_.fetch_add(1u, std::memory_order_relaxed);
    }
    SyncCounters getSyncCounters() const {
        SyncCounters c;
        c.host_guard_calls = sync_host_guard_calls_.load(std::memory_order_relaxed);
        c.end_command_batch_calls = sync_end_command_batch_calls_.load(std::memory_order_relaxed);
        c.fence_wait_calls = sync_fence_wait_calls_.load(std::memory_order_relaxed);
        c.fence_wait_ns = sync_fence_wait_ns_.load(std::memory_order_relaxed);
        c.queue_submits = sync_queue_submits_.load(std::memory_order_relaxed);
        return c;
    }
    void resetSyncCounters() {
        sync_host_guard_calls_.store(0u, std::memory_order_relaxed);
        sync_end_command_batch_calls_.store(0u, std::memory_order_relaxed);
        sync_fence_wait_calls_.store(0u, std::memory_order_relaxed);
        sync_fence_wait_ns_.store(0u, std::memory_order_relaxed);
        sync_queue_submits_.store(0u, std::memory_order_relaxed);
    }

protected:

    void drain_shadow_for_cleanup();

private:
    bool shadow_active_ = false;
    std::unique_ptr<ShadowResources> pending_shadow_;
    void release_shadow_resources(ShadowResources& resources) noexcept;
    void allocate_shadow_buffer(DeviceBuffer& buffer, size_t bytes, VkBufferUsageFlags usage,
                                VkMemoryPropertyFlags properties);

protected:
    static constexpr size_t kMaxPushConstantBytes = 192;

    struct DeviceRequirement {
        std::array<uint32_t, 3> minMaxGroups;
        std::array<uint32_t, 3> minMaxThreads;
        uint32_t minSharedMemory;
    };

    virtual DeviceRequirement getDeviceRequirement() = 0;

    bool enableValidationLayer = false;
    bool strict_initialization_ = false;
    void checkInitialization(bool success, const char* message);
    void checkCommandBatchResult(VkResult result, const char* message);
    void closeCommandBatchForTeardown();

    bool commandBatchInProgress = false;
    bool commandBatchStateUnknown_ = false;
    uint32_t timestampNumWritten = 0;
    uint32_t timestampStackDepth = 0;
    std::vector<std::function<void(const std::vector<std::pair<size_t, double>>&)>> timerCallbacks;

    void memoryBarrier(BarrierMask srcMask, BarrierMask dstMask);
    void bufferMemoryBarrier(const std::vector<std::pair<_VulkanBuffer, BarrierMask>> &buffers, BarrierMask dstMask);

    size_t current_vram = 0;
    size_t peak_vram = 0;

    // Vulkan objects
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue command_queue;
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    VkFence fence;
    VkCommandBuffer append_cb = VK_NULL_HANDLE;
    VkFence append_fence = VK_NULL_HANDLE;
    bool append_pending = false;
    struct _AppendStage {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        size_t allocSize = 0;
    };
    _AppendStage append_stage;
    std::vector<_VulkanBuffer> retired_buffers;
    static constexpr int kUploadSlots = 3;
    struct _UploadSlot {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        size_t allocSize = 0;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool pending = false;
    };
    _UploadSlot upload_slots[kUploadSlots];
    int upload_cursor = 0;
    void waitUploadSlot(_UploadSlot& slot);
    void destroyUploadStage(_UploadSlot& slot);
    void createHostStaging(size_t size, VkBuffer& buffer, VkDeviceMemory& memory, uint8_t*& mapped);
    void waitAppendFence(bool checked = false);
    void freeAppendStage();
    VkQueryPool timestamp_query_pool;
    VkQueryPool ago_timestamp_query_pool_ = VK_NULL_HANDLE;
    std::array<bool, kAgoTimestampQueryCount> ago_query_written_{};
    double timestamp_period_ns_ = 0.0;
    bool timestamp_queries_enabled = false;
    static constexpr size_t kMaxCapturedSubmissions = 256;
    bool submission_timestamps_requested_ = false;
    bool submission_capture_active_ = false;
    bool submission_query_recorded_ = false;
    VkQueryPool submission_timestamp_query_pool_ = VK_NULL_HANDLE;
    uint64_t submission_serial_ = 0;
    SubmissionTimestampCapture submission_capture_;
    const char* submission_timestamp_unavailable_ = "not_requested";
#if defined(__linux__) && defined(VK_KHR_calibrated_timestamps)
    PFN_vkGetCalibratedTimestampsKHR get_calibrated_timestamps_ = nullptr;
    bool allowCalibratedTimestampExtension() const;
#endif
    void collectSubmissionTimestamp(uint64_t submit_before_ns, bool completion_confirmed);

    PFN_vkCmdBeginDebugUtilsLabelEXT pfn_cmd_begin_debug_label_ = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT pfn_cmd_end_debug_label_ = nullptr;
    void invalidateAllComputeDescriptors() {
        for (auto* p : all_compute_pipelines) {
            if (p != nullptr) {
                p->buffers.clear();
            }
        }
    }

    enum class DeviceVendor {
        Unknown,
        NVIDIA, AMD, Intel_R_, ARM, Qualcomm, 
    };
    struct DeviceInfo {
        uint32_t subgroupSize;
        uint32_t sharedSize;
        uint32_t maxGroupsX;
        uint32_t maxGroupsY;
        uint32_t maxGroupsZ;
        uint32_t maxThreadsX;
        uint32_t maxThreadsY;
        uint32_t maxThreadsZ;
        bool hasInt16;
        bool hasInt64;
        bool hasFloat32AtomicAdd;
        bool hasMemoryBudget;
        DeviceVendor vendor;
        uint32_t vendorId;
        std::string name;
    } deviceInfo;
    
    // Compute pipeline
    struct _ComputePipeline {
        VkShaderModule shader;
        VkDescriptorPool descriptor_pool;
        VkDescriptorSetLayout descriptor_set_layout;
        VkDescriptorSet descriptor_set;
        VkPipelineLayout pipeline_layout;
        VkPipeline pipeline;
        std::vector<int> buffer_layouts;

        _ComputePipeline(
            std::vector<int> buffer_layouts
        ): shader(VK_NULL_HANDLE), descriptor_pool(VK_NULL_HANDLE),
            descriptor_set_layout(VK_NULL_HANDLE), descriptor_set(VK_NULL_HANDLE),
            pipeline_layout(VK_NULL_HANDLE), pipeline(VK_NULL_HANDLE),
            buffer_layouts(buffer_layouts) {}

        _ComputePipeline(int num_buffers)
        : shader(VK_NULL_HANDLE), descriptor_pool(VK_NULL_HANDLE),
            descriptor_set_layout(VK_NULL_HANDLE), descriptor_set(VK_NULL_HANDLE),
            pipeline_layout(VK_NULL_HANDLE), pipeline(VK_NULL_HANDLE)
        {
            buffer_layouts.resize(num_buffers);
            for (int i = 0; i < num_buffers; i++)
                buffer_layouts[i] = i;
        }

        std::vector<_VulkanBuffer> buffers;
    };

    struct _ComputePipelinePair {
        _ComputePipeline _cp0, _cp1;
        _ComputePipelinePair(int num_buffers)
            : _cp0(num_buffers), _cp1(num_buffers) {}
        _ComputePipeline& operator[](bool b)
            { return b ? _cp0 : _cp1; }
    };

    std::vector<_ComputePipeline*> all_compute_pipelines;

    uint32_t queue_family_index;

    // For CPU-GPU transfers
    struct _Stager {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        size_t allocSize = 0;
        std::mutex mutex;
    };
    _Stager stager;

    void allocStagingBuffer(size_t size);
    
    void createInstance();
    void selectPhysicalDevice(int device_id);
    void createDevice();
    void createCommandPool();
    void createFence();
    void createQueryPools();
    void createShaderModule(const std::vector<uint32_t>& spirv_code, VkShaderModule *pShaderModule);

    void createComputeDescriptorSetLayout(_ComputePipeline &pipeline);
    void createComputeDescriptorPool(_ComputePipeline &pipeline);
    void updateComputeDescriptorSet(_ComputePipeline &pipeline, const std::vector<_VulkanBuffer> &buffers);
    void createComputePipeline(_ComputePipeline &pipeline, const ShaderInput& shader_input, uint32_t min_shared_memory=0, bool compatible_subgroup_size=true);
    // gate_slot >= 0 and gate active: dispatch indirectly from the step gate's arguments for that slot
    void executeCompute(
        std::vector<std::pair<size_t, size_t>> dims,
        const void* uniformsPtr, size_t uniformSize,
        _ComputePipeline &pipeline,
        const std::vector<_VulkanBuffer> &buffers,
        int gate_slot = -1,
        const _VulkanBuffer* indirect = nullptr  // dispatch from this buffer (VkDispatchIndirectCommand at offset 0)
    );
    void executeComputeIndirect(
        const DeviceBuffer& indirect_buf,
        VkDeviceSize indirect_offset,
        const void* push_data,
        size_t push_size,
        _ComputePipeline& pipeline,
        const std::vector<DeviceBuffer>& buffers
    );

    bool gate_active = false;
    uint32_t gate_step = 0;  // step index inside the current batch
    GatePlan gate_plan;
    _VulkanBuffer gate_args;     // kGateMaxSteps x kGateSlots VkDispatchIndirectCommand (16 B stride)
    _VulkanBuffer gate_status;   // see step_gate.slang
    _VulkanBuffer isect_count;   // (1,) tile intersection count read by sort / tile-range kernels
    VkBuffer gate_host_buffer = VK_NULL_HANDLE;
    VkDeviceMemory gate_host_memory = VK_NULL_HANDLE;
    const volatile uint32_t* gate_host_status = nullptr;
    static constexpr uint32_t kGateStatusWords = 4 + kGateMaxSteps;
    void createGateBuffers();
    void destroyGateBuffers();
    void createHostReadbackBuffer(size_t size_bytes, VkBuffer& buffer, VkDeviceMemory& memory, void*& mapped_ptr);
    void destroyHostReadbackBuffer(VkBuffer& buffer, VkDeviceMemory& memory);
    void fullBarrier();
    void record_optimizer_dispatch() noexcept { batch_has_optimizer_dispatch_ = true; }
    void countProbeSubmission() {
        if (submission_probe_)
            ++submission_probe_->count;
    }

    void _displayImage(Buffer<float>& pixels, int width, bool reverse_alpha);

private:
    uint64_t optimizer_cursor_ = 0;
    bool optimizer_cursor_valid_ = true;
    bool batch_has_optimizer_dispatch_ = false;
    std::atomic<uint64_t> sync_host_guard_calls_{0};
    std::atomic<uint64_t> sync_end_command_batch_calls_{0};
    std::atomic<uint64_t> sync_fence_wait_calls_{0};
    std::atomic<uint64_t> sync_fence_wait_ns_{0};
    std::atomic<uint64_t> sync_queue_submits_{0};
    SubmissionProbe* submission_probe_ = nullptr;
    void destroyComputePipeline(_ComputePipeline &pipeline);
};


class [[nodiscard]] DeviceGuard {
    VulkanGSPipeline* pipeline;
    bool cbip;
    int exceptions_on_entry = std::uncaught_exceptions();
    const char* debugInfo1 = nullptr;
    int debugInfo2 = -1;
public:
    DeviceGuard(VulkanGSPipeline* pipeline, const char* debugInfo1 = nullptr, const int debugInfo2 = -1) {
        // printf("DeviceGuard constructor\n");
        this->pipeline = pipeline;
        pipeline->require_live_device();
        cbip = pipeline->isCommandBatchInProgress();
        if (!cbip) {
            pipeline->beginCommandBatch();
            if (debugInfo1) {
                this->debugInfo1 = debugInfo1;
                this->debugInfo2 = debugInfo2;
                printf("DeviceGuard created: %s:%d\n", debugInfo1, debugInfo2);
            }
        }
    }
    ~DeviceGuard() noexcept(false) {
        if (pipeline->checksCommandBatchResults() && std::uncaught_exceptions() > exceptions_on_entry) {
            if (!cbip)
                pipeline->discardCommandBatch();
            return;
        }
        // printf("DeviceGuard destructor\n");
        if (!cbip) {
            pipeline->endCommandBatch();
            if (debugInfo1) {
                printf("DeviceGuard freed: %s:%d\n", debugInfo1, debugInfo2);
            }
        }
        else if (cbip != pipeline->isCommandBatchInProgress()) {
            fprintf(stderr, "commandBatchInProgress changed during DeviceGuard (originally %d)\n", (int)cbip);
            std::terminate();
        }

    }
};

class [[nodiscard]] HostGuard {
    VulkanGSPipeline* pipeline;
    bool cbip;
    int exceptions_on_entry = std::uncaught_exceptions();
    const char* debugInfo1 = nullptr;
    int debugInfo2 = -1;
public:
    HostGuard(VulkanGSPipeline* pipeline, const char* debugInfo1 = nullptr, const int debugInfo2 = -1) {
        // printf("HostGuard constructor\n");
        this->pipeline = pipeline;
        pipeline->recordHostGuardCall();
        pipeline->require_live_device();
        cbip = pipeline->isCommandBatchInProgress();
        if (cbip) {
            pipeline->endCommandBatch();
            if (debugInfo1) {
                this->debugInfo1 = debugInfo1;
                this->debugInfo2 = debugInfo2;
                printf("HostGuard created: %s:%d\n", debugInfo1, debugInfo2);
            }
        }
    }
    ~HostGuard() noexcept(false) {
        if (pipeline->checksCommandBatchResults() && std::uncaught_exceptions() > exceptions_on_entry)
            return;
        // printf("HostGuard destructor\n");
        if (cbip) {
            pipeline->beginCommandBatch();
            if (debugInfo1) {
                printf("HostGuard freed: %s:%d\n", debugInfo1, debugInfo2);
            }
        }
        else if (cbip != pipeline->isCommandBatchInProgress()) {
            fprintf(stderr, "commandBatchInProgress changed during HostGuard (originally %d)\n", (int)cbip);
            std::terminate();
        }

    }
};

// #define DeviceGuard(args) DeviceGuard(args, __FILE__, __LINE__)
// #define HostGuard(args) HostGuard(args, __FILE__, __LINE__)

#define DEVICE_GUARD auto deviceGuard = DeviceGuard(this)
#define HOST_GUARD auto hostGuard = HostGuard(this)
