#include "gs_training.h"

#include <cstdio>
#include <stdexcept>
#include <string_view>

#define CHECK(condition) do { \
    if (!(condition)) { std::fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (false)

namespace {
unsigned begins = 0;
unsigned submits = 0;
unsigned discards = 0;
bool fail_reset = false;
bool fail_readback_map = false;
bool fail_fence_wait = false;
bool fail_fence_reset = false;
VkPipelineStageFlags readback_src_stage = 0;
VkPipelineStageFlags readback_dst_stage = 0;
VkBufferMemoryBarrier readback_barrier{};
VkBufferMemoryBarrier staging_host_barrier{};
VkPipelineStageFlags staging_host_src_stage = 0;
unsigned staging_host_barriers = 0;
unsigned copies_before_host = 0;
unsigned host_barriers_before_map = 0;
unsigned readback_barriers = 0;
unsigned barriers_before_copy = 0;
unsigned copies = 0;
VkBufferCopy last_copy{};
unsigned failed_allocations = 0;
unsigned invalid_scratch_buffer_calls = 0;
uint32_t staged_word = 0x12345678;

template<class Pipeline>
class TestPipeline : public Pipeline {
public:
    explicit TestPipeline(bool checked = true) { this->strict_initialization_ = checked; }

    void useMockStaging() {
        this->stager.buffer = VkBuffer(uintptr_t{1});
        this->stager.allocSize = sizeof(staged_word);
    }

    void useMockDevice() { this->device = VkDevice(uintptr_t{1}); }

    ~TestPipeline() {
        this->stager.buffer = VK_NULL_HANDLE;
        this->device = VK_NULL_HANDLE;
    }

private:
    VulkanGSPipeline::DeviceRequirement getDeviceRequirement() override { return {}; }
};
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer, const VkCommandBufferBeginInfo*
) {
    ++begins;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer, VkCommandBufferResetFlags) {
    ++discards;
    return fail_reset ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer) { return VK_SUCCESS; }

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) {
    ++submits;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) {
    return fail_fence_wait ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue) { return VK_SUCCESS; }
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice) { return VK_SUCCESS; }

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice, uint32_t, const VkFence*) {
    return fail_fence_reset ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags,
    uint32_t, const VkMemoryBarrier*, uint32_t buffer_count, const VkBufferMemoryBarrier* buffers,
    uint32_t, const VkImageMemoryBarrier*
) {
    if (buffer_count == 1 && dst == VK_PIPELINE_STAGE_HOST_BIT) {
        ++staging_host_barriers;
        copies_before_host = copies;
        staging_host_src_stage = src;
        staging_host_barrier = buffers[0];
    } else if (buffer_count == 1) {
        ++readback_barriers;
        readback_src_stage = src;
        readback_dst_stage = dst;
        readback_barrier = buffers[0];
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer, VkBuffer, VkBuffer, uint32_t region_count, const VkBufferCopy* regions
) {
    ++copies;
    barriers_before_copy = readback_barriers;
    if (region_count == 1)
        last_copy = regions[0];
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(
    VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** mapped
) {
    host_barriers_before_map = staging_host_barriers;
    if (fail_readback_map)
        return VK_ERROR_MEMORY_MAP_FAILED;
    *mapped = &staged_word;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice, VkDeviceMemory) {}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char*, uint32_t* count, VkExtensionProperties*
) {
    *count = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(
    const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*
) {
    return VK_ERROR_INITIALIZATION_FAILED;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(
    VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*
) {
    ++failed_allocations;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice, VkBuffer buffer, VkMemoryRequirements* out
) {
    if (buffer == VK_NULL_HANDLE)
        ++invalid_scratch_buffer_calls;
    *out = {};
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice, VkBuffer buffer, const VkAllocationCallbacks*) {
    if (buffer == VK_NULL_HANDLE)
        ++invalid_scratch_buffer_calls;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(
    VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t
) {}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties* out) {
    out->limits.timestampPeriod = 1.0f;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(
    VkDevice, VkQueryPool, uint32_t, uint32_t count, size_t, void* out, VkDeviceSize, VkQueryResultFlags
) {
    auto* times = static_cast<uint64_t*>(out);
    for (uint32_t i = 0; i < count; ++i)
        times[i] = i;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) {}

int testStrictTrainingFaults() {
    VulkanGSTraining owner{};
    try {
        owner.trainer.initialize({}, 0, true);
        CHECK(false && "Mock initialization must fail");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "Failed to create instance");
    }

    owner.buffers.num_splats = 1;
    try {
        owner.projection_forward();
        CHECK(false && "Checked projection must propagate its allocation error");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "Failed to create buffer");
    }
    CHECK(failed_allocations == 1 && !owner.trainer.isCommandBatchInProgress());

    // Use a camera-only slot because the injected failure precedes any image use.
    const float pose[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const uint8_t unused_pixel = 0;
    owner.trainer.async_frame_upload = false;
    CHECK(owner.trainer.append_train_image_from_memory("mock", &unused_pixel, 0, 0, 1, 1, 0, 0, pose) == 0);
    owner.isect_capacity_forced = true;
    const unsigned before_submits = submits;
    const unsigned before_discards = discards;
    const unsigned before_copies = copies;
    bool rejected_unfinished_gate = false;
    try {
        owner.train_steps_gated({0}, 0, 0, 1);
    } catch (const std::runtime_error& original) {
        rejected_unfinished_gate = std::string_view(original.what()) == "Cannot submit an unfinished checked gated batch";
    }
    CHECK(submits == before_submits && discards == before_discards + 1 && copies == before_copies);
    CHECK(rejected_unfinished_gate);
    CHECK(failed_allocations == 1 && !owner.trainer.gateActive() && !owner.trainer.isCommandBatchInProgress());

    bool scratch_error = false;
    try {
        owner.trainer.measureDeviceBufferAllocation(4096);
    } catch (const std::runtime_error& original) {
        scratch_error = std::string_view(original.what()) == "Failed to query device scratch buffer size";
    }
    CHECK(failed_allocations == 2 && invalid_scratch_buffer_calls == 0 && scratch_error);
    TestPipeline<VulkanGSPipeline> legacy(false);
    CHECK(legacy.measureDeviceBufferAllocation(4096) == SIZE_MAX);
    CHECK(failed_allocations == 3 && invalid_scratch_buffer_calls == 0);
    return 0;
}

int testStrictOrderedFallback() {
    VulkanGSTraining owner{};
    try {
        owner.trainer.initialize({}, 0, true);
        CHECK(false && "Mock initialization must fail");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "Failed to create instance");
    }

    owner.config.external_strategy_mode = false;
    owner.persplat_probe_mode_ = VulkanGSTraining::PerSplatProbeMode::Windowed;
    owner.persplat_probe_max_windows_ = DeterministicBackward::kMaxWindows;
    owner.persplat_probe_scratch_budget_ = DeterministicBackward::kMaxWindowScratchBytes;
    owner.uniforms.grid_width = 1;
    owner.uniforms.grid_height = 1;
    owner.buffers.num_splats = 1;
    owner.buffers.num_indices = 1;
    const unsigned before_submits = submits;
    const unsigned before_discards = discards;
    const auto backward = PerfTimer::work_counters.backward_dispatches;
    try {
        owner.backward_optimize(1, false, true);
        CHECK(false && "Checked ordered fallback must exit before optimizer dispatch");
    } catch (const std::runtime_error& original) {
        if (std::string_view(original.what()) != "unsupported_raster_controls")
            std::fprintf(stderr, "Unexpected ordered fallback failure: %s\n", original.what());
        CHECK(std::string_view(original.what()) == "unsupported_raster_controls");
    }
    const auto& receipt = owner.trainer.perSplatProbeReceipt();
    CHECK(std::string_view(receipt.status) == "rejected");
    CHECK(receipt.fallback && std::string_view(receipt.fallback) == "unsupported_raster_controls");
    CHECK(PerfTimer::work_counters.backward_dispatches == backward);
    CHECK(submits == before_submits && discards == before_discards + 1);
    CHECK(!owner.trainer.isCommandBatchInProgress());
    return 0;
}

int testOrderedDepthMissingShadersCannotFallBack() {
    VulkanGSTraining owner{};
    try {
        owner.trainer.initialize({}, 0, true);
        CHECK(false && "Mock initialization must fail");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "Failed to create instance");
    }
    CHECK(!owner.trainer.hasOrderedPackedDepthShaders());
    owner.persplat_probe_mode_ = VulkanGSTraining::PerSplatProbeMode::StreamingWindowedPackedDepth;
    CHECK(owner.persplatProbeWindowLayout() == DeterministicBackward::WindowLayout::Streaming);
    owner.persplat_probe_max_windows_ = DeterministicBackward::kMaxTiles;
    owner.persplat_probe_scratch_budget_ = DeterministicBackward::kMaxWindowScratchBytes;
    owner.config.external_strategy_mode = true;
    owner.uniforms.depth_loss_scale = 0.5f;
    owner.uniforms.depth_format = 1;
    owner.buffers.num_splats = 1;
    owner.buffers.num_indices = 1;
    const auto backward = PerfTimer::work_counters.backward_dispatches;
    const unsigned before_submits = submits;
    try {
        owner.backward_optimize(1, false, true);
        CHECK(false && "Unbound ordered depth profile cannot execute or fall back");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "unsupported_raster_controls");
    }
    const auto& receipt = owner.trainer.perSplatProbeReceipt();
    CHECK(std::string_view(receipt.status) == "rejected" && !receipt.ordered_packed_depth);
    CHECK(PerfTimer::work_counters.backward_dispatches == backward && submits == before_submits);
    CHECK(!owner.trainer.isCommandBatchInProgress());
    return 0;
}

int testStreamingPrefixExtentRefusedBeforeDeviceWork() {
    VulkanGSTraining owner{};
    owner.persplat_probe_mode_ = VulkanGSTraining::PerSplatProbeMode::StreamingWindowed;
    const float pose[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const uint8_t unused_pixel = 0;
    owner.trainer.async_frame_upload = false;
    CHECK(owner.trainer.append_train_image_from_memory("mock", &unused_pixel, 0, 0, 1, 1, 0, 0, pose) == 0);
    auto& camera = owner.trainer.get_train_image(0).camera;
    camera.w = 2048;
    camera.h = 2048;
    owner.buffers.num_splats = INT32_MAX / DeterministicBackward::kMaxTiles + 1;
    const unsigned before_submits = submits;
    const unsigned before_discards = discards;
    const unsigned before_allocations = failed_allocations;
    const auto before_forward = PerfTimer::work_counters.forward_passes;
    try {
        owner.train_step_sync(0, 1, true);
        CHECK(false && "Streaming work must reject an unsafe prefix extent");
    } catch (const std::invalid_argument& error) {
        CHECK(std::string_view(error.what()) == "intersection_extent_limit");
    }
    camera.w = INT32_MAX;
    owner.buffers.num_splats = 1;
    try {
        owner.train_step_sync(0, 1, true);
        CHECK(false && "Streaming work must reject an oversized raster");
    } catch (const std::invalid_argument& error) {
        CHECK(std::string_view(error.what()) == "tile_cap");
    }
    CHECK(PerfTimer::work_counters.forward_passes == before_forward);
    CHECK(submits == before_submits && discards == before_discards && failed_allocations == before_allocations);
    CHECK(!owner.trainer.isCommandBatchInProgress());
    return 0;
}

int testGroupTailChecksReadbackWithoutChangingLegacyMode() {
    TestPipeline<VulkanGSTrainer> trainer(false);
    trainer.useMockDevice();
    trainer.useMockStaging();
    VulkanGSPipelineBuffers buffers{};
    buffers.num_splats = 2;
    buffers.group_ids.deviceBuffer.buffer = VkBuffer(uintptr_t{2});
    buffers.group_ids.deviceBuffer.size = 2 * sizeof(int32_t);
    trainer.set_splat_uids_vec({11, 22}, 23);
    const uint64_t generation = trainer.get_map_generation();
    const unsigned before_bad_generation = copies;
    try {
        trainer.read_device_group_tail_checked(buffers, 1, generation + 1);
        CHECK(false && "A stale readback generation must refuse");
    } catch (const std::invalid_argument&) {
        CHECK(copies == before_bad_generation);
    }

    fail_readback_map = true;
    try {
        trainer.read_device_group_tail_checked(buffers, 1, generation);
        CHECK(false && "A Vulkan mapping failure must not return a group");
    } catch (const std::runtime_error& error) {
        CHECK(std::string_view(error.what()) == "Failed to map staging buffer for readback");
    }
    fail_readback_map = false;
    CHECK(!trainer.requiresStrictResults() && !trainer.isCommandBatchInProgress());
    const auto groups = trainer.read_device_group_tail_checked(buffers, 1, generation);
    CHECK(groups.size() == 1 && groups[0] == 0x12345678);
    CHECK(last_copy.srcOffset == sizeof(int32_t) && last_copy.dstOffset == 0 && last_copy.size == sizeof(int32_t));
    CHECK(!trainer.requiresStrictResults() && trainer.get_map_generation() == generation);
    return 0;
}

int testGroupTailRetiresCommandBatchAfterFenceFault(bool& injected_fault, const char* message) {
    TestPipeline<VulkanGSTrainer> trainer(false);
    trainer.useMockDevice();
    trainer.useMockStaging();
    VulkanGSPipelineBuffers buffers{};
    buffers.num_splats = 1;
    buffers.group_ids.deviceBuffer.buffer = VkBuffer(uintptr_t{2});
    buffers.group_ids.deviceBuffer.size = sizeof(int32_t);
    trainer.set_splat_uids_vec({11}, 12);
    injected_fault = true;
    try {
        trainer.read_device_group_tail_checked(buffers, 0, trainer.get_map_generation());
        CHECK(false && "A fence failure must not return a group");
    } catch (const std::runtime_error& error) {
        CHECK(std::string_view(error.what()) == message);
    }
    injected_fault = false;
    const unsigned before_retry = begins;
    try {
        trainer.beginCommandBatch();
        CHECK(false && "A prior unknown fence state must block command reuse");
    } catch (const std::runtime_error&) {
        CHECK(begins == before_retry && !trainer.isCommandBatchInProgress());
    }
    return 0;
}

int testRenderedRgbdChannelLayout() {
    VulkanGSTraining training{};
    training.uniforms.image_width = 2;
    training.uniforms.image_height = 1;
    training.buffers.num_splats = 1;
    training.buffers.pixel_state.assign({0.25f, 0.5f, 0.75f, -1.0f, 0.75f, 0.5f, 0.25f, -1.0f});
    training.buffers.pixel_depth.assign({2.0f, 1.5f, 0.5f, -1.0f, 4.0f, 3.0f, 0.75f, -1.0f});
    std::array<float, 6> rgb;
    std::array<float, 2> expected, first, alpha;
    training.copy_rendered_rgbd(rgb.data(), expected.data(), first.data(), alpha.data());
    CHECK((rgb == std::array{0.25f, 0.5f, 0.75f, 0.75f, 0.5f, 0.25f}));
    CHECK((expected == std::array{2.0f, 4.0f}));
    CHECK((first == std::array{1.5f, 3.0f}));
    CHECK((alpha == std::array{0.5f, 0.75f}));
    training.buffers.num_splats = 0;
    training.copy_rendered_rgbd(rgb.data(), expected.data(), first.data(), alpha.data());
    CHECK((rgb == std::array<float, 6>{} && expected == std::array<float, 2>{} &&
           first == std::array<float, 2>{} && alpha == std::array<float, 2>{}));
    return 0;
}

int main() {
    CHECK(testRenderedRgbdChannelLayout() == 0);
    TestPipeline<VulkanGSPipeline> pipeline;
    try {
        DeviceGuard outer(&pipeline);
        DeviceGuard nested(&pipeline);
        throw std::runtime_error("recording fault");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "recording fault");
    }
    CHECK(!pipeline.isCommandBatchInProgress() && begins == 1 && discards == 1 && submits == 0);

    try {
        DeviceGuard outer(&pipeline);
        HostGuard host(&pipeline);
        throw std::runtime_error("host fault after flush");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "host fault after flush");
    }
    CHECK(!pipeline.isCommandBatchInProgress() && begins == 2 && discards == 1 && submits == 1);

    fail_reset = true;
    try {
        DeviceGuard outer(&pipeline);
        throw std::runtime_error("recording fault with reset failure");
    } catch (const std::runtime_error& original) {
        CHECK(std::string_view(original.what()) == "recording fault with reset failure");
    }
    CHECK(!pipeline.isCommandBatchInProgress() && begins == 3 && discards == 2 && submits == 1);
    try {
        DeviceGuard after_failed_reset(&pipeline);
        CHECK(false);
    } catch (const std::runtime_error&) {
        CHECK(begins == 3 && submits == 1 && !pipeline.isCommandBatchInProgress());
    }

    fail_reset = false;
    {
        TestPipeline<VulkanGSTrainer> trainer;
        trainer.beginCommandBatch();
    }
    CHECK(begins == 4 && discards == 3 && submits == 1);
    {
        TestPipeline<VulkanGSRenderer> renderer;
        renderer.beginCommandBatch();
    }
    CHECK(begins == 5 && discards == 4 && submits == 1);
    {
        TestPipeline<VulkanGSTrainer> trainer(false);
        trainer.beginCommandBatch();
    }
    CHECK(begins == 6 && discards == 4 && submits == 2);

    TestPipeline<VulkanGSPipeline> readback;
    readback.useMockStaging();
    VulkanGSPipeline::DeviceBuffer source;
    source.buffer = VkBuffer(uintptr_t{2});
    source.size = sizeof(staged_word);
    uint32_t result = 0;
    const auto copies_at_start = copies;
    readback.downloadDeviceSlice(source, 0, &result, sizeof(result),
                                 VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
    CHECK(result == staged_word && barriers_before_copy == 1);
    CHECK(readback_src_stage == (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
    CHECK(readback_dst_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
    CHECK(readback_barrier.srcAccessMask == (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT));
    CHECK(readback_barrier.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT);
    CHECK(readback_barrier.buffer == source.buffer && readback_barrier.offset == 0 &&
          readback_barrier.size == source.size);
    CHECK(staging_host_barriers == 1 && host_barriers_before_map == 1);
    CHECK(copies_before_host == copies_at_start + 1);
    CHECK(staging_host_src_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
    CHECK(staging_host_barrier.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
    CHECK(staging_host_barrier.dstAccessMask == VK_ACCESS_HOST_READ_BIT);
    CHECK(staging_host_barrier.buffer == VkBuffer(uintptr_t{1}) &&
          staging_host_barrier.offset == 0 && staging_host_barrier.size == sizeof(result));

    readback.downloadDeviceSlice(source, 0, &result, sizeof(result), true);
    CHECK(barriers_before_copy == 2 && readback_src_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
    CHECK(readback_barrier.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
    barriers_before_copy = 0;
    readback.downloadDeviceSlice(source, 0, &result, sizeof(result));
    CHECK(barriers_before_copy == 2);
    CHECK(testStrictTrainingFaults() == 0);
    CHECK(testStrictOrderedFallback() == 0);
    CHECK(testOrderedDepthMissingShadersCannotFallBack() == 0);
    CHECK(testStreamingPrefixExtentRefusedBeforeDeviceWork() == 0);
    CHECK(testGroupTailChecksReadbackWithoutChangingLegacyMode() == 0);
    CHECK(testGroupTailRetiresCommandBatchAfterFenceFault(fail_fence_wait, "Failed to wait for batch fence") == 0);
    return testGroupTailRetiresCommandBatchAfterFenceFault(fail_fence_reset, "Failed to reset fence");
}
