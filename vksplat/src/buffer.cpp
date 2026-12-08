#include "gs_renderer.h"
#include "perf_timer.h"

#include <algorithm>

size_t VulkanGSPipelineBuffers::getTotalAllocSize() {
    size_t total = 0;
    #define _(name) { \
        total += this->name.deviceBuffer.allocSize; \
    }
    _(xyz_ws)_(sh_coeffs)_(rotations)_(scales_opacs)
    _(tiles_touched)_(rect_tile_space)_(radii)_(xy_vs)_(depths)_(inv_cov_vs_opacity)_(rgb)
    _(index_buffer_offset)_(sorting_keys_1)_(sorting_keys_2)_(sorting_gauss_idx_1)_(sorting_gauss_idx_2)_(tile_ranges)
    _(pixel_state)_(pixel_depth)_(n_contributors)_(v_pixel_state)_(ref_image)
    _(v_xy_vs)_(v_depths)_(v_inv_cov_vs_opacity)_(v_rgb)
    _(g_xyz_ws)_(g_sh_coeffs_1)_(g_sh_coeffs_2)_(g_rotations)_(g_scales_opacs)
    _(default_grad)_(default_radii)_(default_dupli_mask)_(default_split_mask)_(default_keep_mask)
    _(mcmc_sample_probs)_(mcmc_sample_probs_cumsum)_(mcmc_index_map)_(mcmc_n_idx_buffer)
    _(group_ids)_(group_state)_(splat_state)_(splat_anchor)
    _(splat_cell_ids)_(cell_credits)_(cell_eligible)_(default_spec_remaining)
    _(prov_vis_counts)_(prov_opt_counts)
    _(_temp_gauss_attr)_(_temp_indices)_(_temp_sum)_(_temp_cumsum)
    _(_cumsum_blockSums)_(_cumsum_blockSums2)_(_sorting_histogram)_(_sorting_histogram_cumsum)
    #undef _
    return total;
}

void VulkanGSPipelineBuffers::updateTotalAllocSize() {
    size_t sz = getTotalAllocSize();
    if (sz > maxTotalAllocSize) 
        maxTotalAllocSize = sz;
}

std::map<std::string, size_t> VulkanGSPipelineBuffers::getVramBreakdown() {
    std::map<std::string, size_t> breakdown;
    #define _(name) { \
        breakdown[#name] += this->name.deviceBuffer.allocSize; \
    }
    _(xyz_ws)_(sh_coeffs)_(rotations)_(scales_opacs)
    _(tiles_touched)_(rect_tile_space)_(radii)_(xy_vs)_(depths)_(inv_cov_vs_opacity)_(rgb)
    _(index_buffer_offset)_(sorting_keys_1)_(sorting_keys_2)_(sorting_gauss_idx_1)_(sorting_gauss_idx_2)_(tile_ranges)
    _(pixel_state)_(pixel_depth)_(n_contributors)_(v_pixel_state)_(ref_image)
    _(v_xy_vs)_(v_depths)_(v_inv_cov_vs_opacity)_(v_rgb)
    _(g_xyz_ws)_(g_sh_coeffs_1)_(g_sh_coeffs_2)_(g_rotations)_(g_scales_opacs)
    _(default_grad)_(default_radii)_(default_dupli_mask)_(default_split_mask)_(default_keep_mask)
    _(mcmc_sample_probs)_(mcmc_sample_probs_cumsum)_(mcmc_index_map)_(mcmc_n_idx_buffer)
    _(group_ids)_(group_state)_(splat_state)_(splat_anchor)
    _(splat_cell_ids)_(cell_credits)_(cell_eligible)_(default_spec_remaining)
    _(prov_vis_counts)_(prov_opt_counts)
    _(_temp_gauss_attr)_(_temp_indices)_(_temp_sum)_(_temp_cumsum)
    _(_cumsum_blockSums)_(_cumsum_blockSums2)_(_sorting_histogram)_(_sorting_histogram_cumsum)
    #undef _
    return breakdown;
}

uint32_t findMemoryType(VkPhysicalDevice physical_device, uint32_t type_filter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties mem_properties;
    vkGetPhysicalDeviceMemoryProperties(physical_device, &mem_properties);
    
    for (uint32_t i = 0; i < mem_properties.memoryTypeCount; i++) {
        if ((type_filter & (1 << i)) && (mem_properties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    
    return UINT32_MAX;
}

static void check_shadow_result(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with VkResult " + std::to_string(result));
}

VulkanGSPipeline::ShadowTransfer::ShadowTransfer(VulkanGSPipeline& pipeline)
    : pipeline_(pipeline), resources_(std::make_unique<ShadowResources>()) {}

VulkanGSPipeline::ShadowTransfer::~ShadowTransfer() noexcept {
    if (submission_unconfirmed())
        pipeline_.pending_shadow_ = std::move(resources_);
    else
        pipeline_.release_shadow_resources(*resources_);
    pipeline_.shadow_active_ = false;
}

void VulkanGSPipeline::ShadowTransfer::require_recording() const {
    if (state_ != State::Recording)
        throw std::logic_error("Shadow transfer is no longer recording");
}

std::unique_ptr<VulkanGSPipeline::ShadowTransfer> VulkanGSPipeline::begin_shadow_transfer() {
    require_live_device();
    if (commandBatchStateUnknown_)
        throw std::runtime_error("Shadow transfer unavailable after an unsettled Vulkan operation");
    if (device == VK_NULL_HANDLE || commandBatchInProgress)
        throw std::logic_error("Shadow transfer requires exclusive access to an initialized pipeline");
    auto transfer = std::unique_ptr<ShadowTransfer>(new ShadowTransfer(*this));
    shadow_active_ = true;
    auto& resources = *transfer->resources_;
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = command_pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VkCommandBuffer command = VK_NULL_HANDLE;
    check_shadow_result(vkAllocateCommandBuffers(device, &alloc, &command),
                        "Allocate shadow command buffer");
    resources.command = command;
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence_handle = VK_NULL_HANDLE;
    check_shadow_result(vkCreateFence(device, &fence_info, nullptr, &fence_handle),
                        "Create shadow fence");
    resources.fence = fence_handle;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check_shadow_result(vkBeginCommandBuffer(resources.command, &begin), "Begin shadow commands");

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(resources.command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    return transfer;
}

void VulkanGSPipeline::allocate_shadow_buffer(
    DeviceBuffer& buffer, size_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties
) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer handle = VK_NULL_HANDLE;
    check_shadow_result(vkCreateBuffer(device, &info, nullptr, &handle), "Create shadow buffer");
    buffer.buffer = handle;
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, buffer.buffer, &requirements);
    VkMemoryAllocateInfo memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory.allocationSize = requirements.size;
    memory.memoryTypeIndex = findMemoryType(physical_device, requirements.memoryTypeBits, properties);
    if (memory.memoryTypeIndex == UINT32_MAX)
        throw std::runtime_error("No memory type for shadow buffer");
    VkDeviceMemory memory_handle = VK_NULL_HANDLE;
    check_shadow_result(vkAllocateMemory(device, &memory, nullptr, &memory_handle), "Allocate shadow memory");
    buffer.memory = memory_handle;
    check_shadow_result(vkBindBufferMemory(device, buffer.buffer, buffer.memory, 0), "Bind shadow memory");
    buffer.size = bytes;
    buffer.allocSize = bytes;
}

size_t VulkanGSPipeline::ShadowTransfer::allocate_device(size_t bytes, size_t reserved_bytes) {
    require_recording();
    // Vulkan requires a valid nonempty descriptor even for a logical zero-row buffer.
    const size_t alloc_bytes = std::max({bytes, reserved_bytes, size_t(16)});
    try {
        auto& buffer = resources_->slots.emplace_back().buffer;
        pipeline_.allocate_shadow_buffer(buffer, alloc_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        buffer.size = bytes;
    } catch (...) {
        state_ = State::Unsubmitted;
        throw;
    }
    pipeline_.current_vram += alloc_bytes;
    pipeline_.peak_vram = std::max(pipeline_.peak_vram, pipeline_.current_vram);
    return resources_->slots.size() - 1;
}

const VulkanGSPipeline::DeviceBuffer& VulkanGSPipeline::ShadowTransfer::device_buffer(size_t slot) const {
    return resources_->slots.at(slot).buffer;
}

VkBuffer VulkanGSPipeline::ShadowTransfer::upload_staging(const void* data, size_t bytes) {
    require_recording();
    auto& buffer = resources_->staging;
    if (data == nullptr || bytes == 0 || buffer.buffer != VK_NULL_HANDLE)
        throw std::invalid_argument("Shadow transfer accepts one nonempty staging upload");
    void* mapped = nullptr;
    try {
        pipeline_.allocate_shadow_buffer(buffer, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check_shadow_result(vkMapMemory(pipeline_.device, buffer.memory, 0, bytes, 0, &mapped),
                            "Map shadow staging memory");
    } catch (...) {
        state_ = State::Unsubmitted;
        throw;
    }
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(pipeline_.device, buffer.memory);
    return buffer.buffer;
}

VkBuffer VulkanGSPipeline::ShadowTransfer::allocate_readback(size_t bytes) {
    require_recording();
    auto& buffer = resources_->staging;
    if (bytes == 0 || buffer.buffer != VK_NULL_HANDLE)
        throw std::invalid_argument("Shadow transfer requires one nonempty readback buffer");
    pipeline_.allocate_shadow_buffer(buffer, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    return buffer.buffer;
}

void VulkanGSPipeline::ShadowTransfer::read_staging(void* data, size_t bytes) {
    auto& buffer = resources_->staging;
    if (state_ != State::Complete || !data || bytes != buffer.size)
        throw std::logic_error("Shadow readback requires a settled transfer of the requested size");
    void* mapped = nullptr;
    check_shadow_result(vkMapMemory(pipeline_.device, buffer.memory, 0, bytes, 0, &mapped),
                        "Map shadow readback");
    std::memcpy(data, mapped, bytes);
    vkUnmapMemory(pipeline_.device, buffer.memory);
}

VkCommandBuffer VulkanGSPipeline::ShadowTransfer::command_buffer() const {
    require_recording();
    return resources_->command;
}

VkResult VulkanGSPipeline::ShadowTransfer::submit_and_wait(bool inject_unconfirmed) {
    require_recording();
    const auto command = resources_->command;
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    state_ = State::Unsubmitted;
    VkResult result = vkEndCommandBuffer(command);
    if (result != VK_SUCCESS)
        return result;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    state_ = State::Unconfirmed;
    result = vkQueueSubmit(pipeline_.command_queue, 1, &submit, resources_->fence);
    if (result != VK_SUCCESS)
        return result;
    pipeline_.countProbeSubmission();
    if (inject_unconfirmed)
        return VK_TIMEOUT;
    ++PerfTimer::work_counters.fence_waits_total;
    // An unconfirmed transfer owns both its staging and destination buffers until device teardown.
    constexpr uint64_t timeout_ns = 5'000'000'000ULL;
    result = vkWaitForFences(pipeline_.device, 1, &resources_->fence, VK_TRUE, timeout_ns);
    if (result == VK_SUCCESS)
        state_ = State::Complete;
    return result;
}

bool VulkanGSPipeline::ShadowTransfer::submission_unconfirmed() const noexcept {
    return state_ == State::Unconfirmed;
}

bool VulkanGSPipeline::ShadowTransfer::can_publish(size_t slot) const noexcept {
    return state_ == State::Complete && slot < resources_->slots.size()
        && !resources_->slots[slot].published && resources_->slots[slot].buffer.buffer != VK_NULL_HANDLE;
}

bool VulkanGSPipeline::ShadowTransfer::publish(size_t slot, DeviceBuffer& live) noexcept {
    if (!can_publish(slot))
        return false;
    auto& target = resources_->slots[slot];
    std::swap(target.buffer.buffer, live.buffer);
    std::swap(target.buffer.memory, live.memory);
    std::swap(target.buffer.allocSize, live.allocSize);
    std::swap(target.buffer.size, live.size);
    target.published = true;
    return true;
}

void VulkanGSPipeline::release_shadow_resources(ShadowResources& resources) noexcept {
    if (resources.command != VK_NULL_HANDLE)
        vkFreeCommandBuffers(device, command_pool, 1, &resources.command);
    if (resources.fence != VK_NULL_HANDLE)
        vkDestroyFence(device, resources.fence, nullptr);
    auto release_buffer = [&](const DeviceBuffer& buffer) {
        if (buffer.buffer != VK_NULL_HANDLE)
            vkDestroyBuffer(device, buffer.buffer, nullptr);
        if (buffer.memory != VK_NULL_HANDLE)
            vkFreeMemory(device, buffer.memory, nullptr);
    };
    release_buffer(resources.staging);
    for (const auto& slot : resources.slots) {
        release_buffer(slot.buffer);
        current_vram -= slot.buffer.allocSize;
    }
}

void VulkanGSPipeline::drain_shadow_for_cleanup() {
    if (shadow_active_)
        throw std::logic_error("Release the shadow transfer lease before pipeline cleanup");
    if (!pending_shadow_)
        return;
    if (!drainFailedSession(/*allow_append_fence=*/false))
        throw std::runtime_error("Failed to retire the quarantined shadow transfer");
}

void VulkanGSPipeline::require_live_device() const {
    if (pending_shadow_)
        throw std::logic_error("Native Gaussian device is quarantined; rebuild from the last verified checkpoint");
    if (shadow_active_)
        throw std::logic_error("Live Vulkan access during a Gaussian transaction is unsupported");
}


void VulkanGSPipeline::allocStagingBuffer(size_t size) {

    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | 
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT | 
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    
    if (stager.buffer == VK_NULL_HANDLE || stager.allocSize < size) {
        std::lock_guard<std::mutex> lock(stager.mutex);

        // destroy the buffer if it's too small
        if (stager.allocSize < size) {
            HOST_GUARD;
            vkDestroyBuffer(device, stager.buffer, nullptr);
            vkFreeMemory(device, stager.memory, nullptr);
            stager.buffer = VK_NULL_HANDLE;
            stager.memory = VK_NULL_HANDLE;
            stager.allocSize = 0;
        }

        const auto stagingUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const auto stagingProperties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        
        VkBufferCreateInfo staging_info = buffer_info;
        staging_info.usage = stagingUsage;
        
        if (vkCreateBuffer(device, &staging_info, nullptr, &stager.buffer) != VK_SUCCESS) {
            // Continue without staging buffer - will use slower fallback
            stager.buffer = VK_NULL_HANDLE;
            checkInitialization(false, "Failed to create staging buffer");
        }
        
        VkMemoryRequirements staging_mem_req;
        vkGetBufferMemoryRequirements(device, stager.buffer, &staging_mem_req);
        
        uint32_t stagingMemTypeIndex = findMemoryType(physical_device, staging_mem_req.memoryTypeBits, stagingProperties);
        if (stagingMemTypeIndex == UINT32_MAX) {
            checkInitialization(false, "Failed to find staging buffer memory type");
        }
        
        VkMemoryAllocateInfo staging_alloc = {};
        staging_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        staging_alloc.allocationSize = staging_mem_req.size;
        staging_alloc.memoryTypeIndex = stagingMemTypeIndex;
        
        if (vkAllocateMemory(device, &staging_alloc, nullptr, &stager.memory) != VK_SUCCESS) {
            throw std::runtime_error("Failed to allocate staging buffer memory. You are likely running out of RAM.");
        }
        
        checkInitialization(vkBindBufferMemory(device, stager.buffer, stager.memory, 0) == VK_SUCCESS,
                            "Failed to bind staging buffer memory");

        stager.allocSize = size;
    }
}


static VkBufferCreateInfo deviceBufferInfo(size_t size) {
    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    return buffer_info;
}

size_t VulkanGSPipeline::measureDeviceBufferAllocation(size_t size) {
    const auto info = deviceBufferInfo(size);
    VkBuffer probe = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &info, nullptr, &probe) != VK_SUCCESS) {
        checkInitialization(false, "Failed to query device scratch buffer size");
        return SIZE_MAX;
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, probe, &requirements);
    vkDestroyBuffer(device, probe, nullptr);
    return requirements.size;
}

void VulkanGSPipeline::createBuffer(size_t size, _VulkanBuffer& buffer, size_t allocation_limit) {
    buffer.allocSize = size;
    buffer.size = size;
    const auto buffer_info = deviceBufferInfo(size);
    checkInitialization(vkCreateBuffer(device, &buffer_info, nullptr, &buffer.buffer) == VK_SUCCESS,
                        "Failed to create buffer");

    VkMemoryRequirements mem_requirements;
    vkGetBufferMemoryRequirements(device, buffer.buffer, &mem_requirements);
    if (mem_requirements.size > allocation_limit) {
        vkDestroyBuffer(device, buffer.buffer, nullptr);
        buffer = {};
        checkInitialization(false, "Device buffer exceeds the admitted allocation limit");
    }

    uint32_t memoryTypeIndex = findMemoryType(physical_device, mem_requirements.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    
    if (memoryTypeIndex == UINT32_MAX) {
        if (strict_initialization_) {
            vkDestroyBuffer(device, buffer.buffer, nullptr);
            buffer = {};
        }
        checkInitialization(false, "Device-local memory is not available");
    }
    
    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_requirements.size;
    alloc_info.memoryTypeIndex = memoryTypeIndex;
    
    if (vkAllocateMemory(device, &alloc_info, nullptr, &buffer.memory) != VK_SUCCESS) {
        if (strict_initialization_) {
            vkDestroyBuffer(device, buffer.buffer, nullptr);
            buffer = {};
        }
        throw std::runtime_error("Failed to allocate buffer memory. You are likely running out of VRAM.");
    }

    if (vkBindBufferMemory(device, buffer.buffer, buffer.memory, 0) != VK_SUCCESS && strict_initialization_) {
        vkDestroyBuffer(device, buffer.buffer, nullptr);
        vkFreeMemory(device, buffer.memory, nullptr);
        buffer = {};
        throw std::runtime_error("Failed to bind device buffer memory");
    }
    
    current_vram += size;
    if (current_vram > peak_vram)
        peak_vram = current_vram;
}


void VulkanGSPipeline::createGateBuffers() {
    if (gate_args.buffer != VK_NULL_HANDLE)
        return;
    createBuffer(kGateMaxSteps * kGateSlots * 16, gate_args);
    createBuffer(kGateStatusWords * sizeof(uint32_t), gate_status);
    createBuffer(sizeof(uint32_t), isect_count);

    // host-visible mirror of the status, copied once per batch and read after the batch's fence
    void* ptr = nullptr;
    createHostReadbackBuffer(kGateStatusWords * sizeof(uint32_t), gate_host_buffer, gate_host_memory, ptr);
    gate_host_status = static_cast<const volatile uint32_t*>(ptr);
}


void VulkanGSPipeline::createHostReadbackBuffer(
    size_t size_bytes,
    VkBuffer& buffer,
    VkDeviceMemory& memory,
    void*& mapped_ptr
) {
    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = std::max<size_t>(size_bytes, sizeof(uint32_t));
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &buffer) != VK_SUCCESS)
        throw std::runtime_error("Failed to create host readback buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    uint32_t type = findMemoryType(physical_device, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) {
        vkDestroyBuffer(device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to find host readback memory type");
    }
    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = req.size;
    alloc_info.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
        vkDestroyBuffer(device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate host readback memory");
    }
    const VkResult bind_result = vkBindBufferMemory(device, buffer, memory, 0);
    mapped_ptr = nullptr;
    VkResult map_result = VK_SUCCESS;
    if (bind_result == VK_SUCCESS || !strict_initialization_)
        map_result = vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped_ptr);
    if (strict_initialization_ && (bind_result != VK_SUCCESS || map_result != VK_SUCCESS)) {
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to bind or map host readback memory");
    }
}


void VulkanGSPipeline::destroyHostReadbackBuffer(VkBuffer& buffer, VkDeviceMemory& memory) {
    if (buffer != VK_NULL_HANDLE) {
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
    }
}


void VulkanGSPipeline::destroyGateBuffers() {
    destroyHostReadbackBuffer(gate_host_buffer, gate_host_memory);
    gate_host_status = nullptr;
    destroyBuffer(gate_args);
    destroyBuffer(gate_status);
    destroyBuffer(isect_count);
}


void VulkanGSPipeline::fullBarrier() {
    if (!commandBatchInProgress)
        return;
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
}


void VulkanGSPipeline::waitAppendFence(bool checked) {
    if (!append_pending)
        return;
    const VkResult status = vkGetFenceStatus(device, append_fence);
    if (checked && status != VK_SUCCESS && status != VK_NOT_READY)
        throw std::runtime_error("Failed to query append fence");
    if (status != VK_SUCCESS) {
        PerfTimer::work_counters.fence_waits_total++;
        if (vkWaitForFences(device, 1, &append_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS && checked)
            throw std::runtime_error("Failed to settle append fence");
    }
    if (vkResetFences(device, 1, &append_fence) != VK_SUCCESS && checked)
        throw std::runtime_error("Failed to reset append fence");
    append_pending = false;
    for (auto& b : retired_buffers)
        destroyBuffer(b);
    retired_buffers.clear();
}


void VulkanGSPipeline::settleAppendRecording() {
    if (!append_pending)
        throw std::runtime_error("No submitted append to settle");
    waitAppendFence(true);
}


bool VulkanGSPipeline::drainFailedSession(bool allow_append_fence) noexcept {
    if (device == VK_NULL_HANDLE)
        return true;
    const auto retired = [](VkResult result) { return result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST; };
    if (retired(vkDeviceWaitIdle(device)) || retired(vkQueueWaitIdle(command_queue))) {
        if (pending_shadow_) {
            release_shadow_resources(*pending_shadow_);
            pending_shadow_.reset();
        }
        return true;
    }
    return allow_append_fence && !pending_shadow_ && append_pending &&
        retired(vkWaitForFences(device, 1, &append_fence, VK_TRUE, UINT64_MAX));
}


void VulkanGSPipeline::freeAppendStage() {
    if (append_stage.buffer != VK_NULL_HANDLE) {
        if (append_stage.mapped)
            vkUnmapMemory(device, append_stage.memory);
        vkDestroyBuffer(device, append_stage.buffer, nullptr);
        vkFreeMemory(device, append_stage.memory, nullptr);
    }
    append_stage = _AppendStage();
}


void VulkanGSPipeline::createHostStaging(size_t size, VkBuffer& buffer, VkDeviceMemory& memory, uint8_t*& mapped) {
    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    checkInitialization(vkCreateBuffer(device, &info, nullptr, &buffer) == VK_SUCCESS,
        "Failed to create host staging buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    uint32_t type = findMemoryType(physical_device, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    checkInitialization(type != UINT32_MAX, "Failed to find host staging memory type");
    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = req.size;
    alloc_info.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &alloc_info, nullptr, &memory) != VK_SUCCESS)
        throw std::runtime_error("Failed to allocate host staging memory");
    if (vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS && strict_initialization_)
        throw std::runtime_error("Failed to bind host staging memory");
    void* ptr = nullptr;
    if (vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS && strict_initialization_)
        throw std::runtime_error("Failed to map host staging memory");
    mapped = static_cast<uint8_t*>(ptr);
}


void VulkanGSPipeline::destroyUploadStage(_UploadSlot& slot) {
    if (slot.buffer != VK_NULL_HANDLE) {
        vkUnmapMemory(device, slot.memory);
        vkDestroyBuffer(device, slot.buffer, nullptr);
        vkFreeMemory(device, slot.memory, nullptr);
    }
    slot.buffer = VK_NULL_HANDLE;
    slot.memory = VK_NULL_HANDLE;
    slot.mapped = nullptr;
    slot.allocSize = 0;
}


void VulkanGSPipeline::waitUploadSlot(_UploadSlot& slot) {
    if (!slot.pending)
        return;
    if (vkGetFenceStatus(device, slot.fence) != VK_SUCCESS) {
        PerfTimer::work_counters.frame_upload_waits++;
        PerfTimer::work_counters.fence_waits_total++;
        vkWaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
    }
    vkResetFences(device, 1, &slot.fence);
    slot.pending = false;
}


void VulkanGSPipeline::waitUploads() {
    for (auto& slot : upload_slots)
        waitUploadSlot(slot);
}


void VulkanGSPipeline::uploadDeviceAsync(_VulkanBuffer& dst, const void* src, size_t byte_size) {
    HOST_GUARD;  // the upload command buffer must be ordered against any open main batch
    if (byte_size == 0)
        return;
    if (dst.buffer == VK_NULL_HANDLE || byte_size > dst.size)
        _THROW_ERROR("uploadDeviceAsync out of bounds");
    _UploadSlot& slot = upload_slots[upload_cursor];
    upload_cursor = (upload_cursor + 1) % kUploadSlots;
    waitUploadSlot(slot);
    if (slot.allocSize < byte_size) {
        destroyUploadStage(slot);
        createHostStaging(byte_size, slot.buffer, slot.memory, slot.mapped);
        slot.allocSize = byte_size;
    }
    std::memcpy(slot.mapped, src, byte_size);

    VkCommandBufferBeginInfo begin_info = {};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(slot.cb, 0);
    if (vkBeginCommandBuffer(slot.cb, &begin_info) != VK_SUCCESS)
        _THROW_ERROR("Failed to begin upload command buffer");
    // order after everything already submitted (train steps that read the previous image, earlier uploads)
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(slot.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy region = {0, 0, byte_size};
    vkCmdCopyBuffer(slot.cb, slot.buffer, dst.buffer, 1, &region);
    // make the copy visible to every later command on this queue (next train step)
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(slot.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    if (vkEndCommandBuffer(slot.cb) != VK_SUCCESS)
        _THROW_ERROR("Failed to end upload command buffer");
    VkSubmitInfo submit = {};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &slot.cb;
    if (vkQueueSubmit(command_queue, 1, &submit, slot.fence) != VK_SUCCESS)
        _THROW_ERROR("Failed to submit upload batch");
    countProbeSubmission();
    slot.pending = true;
}


uint8_t* VulkanGSPipeline::beginAppendRecording(size_t staging_bytes) {
    HOST_GUARD;  // the append command buffer must be ordered against any open main batch
    waitAppendFence();

    if (append_stage.allocSize < staging_bytes) {
        freeAppendStage();
        const size_t alloc = std::max<size_t>(2 * staging_bytes, 1 << 20);
        createHostStaging(alloc, append_stage.buffer, append_stage.memory, append_stage.mapped);
        append_stage.allocSize = alloc;
    }

    VkCommandBufferBeginInfo begin_info = {};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkResetCommandBuffer(append_cb, 0) != VK_SUCCESS && checksCommandBatchResults())
        throw std::runtime_error("Failed to reset append command buffer");
    checkInitialization(vkBeginCommandBuffer(append_cb, &begin_info) == VK_SUCCESS,
        "Failed to begin append command buffer");

    // order after everything already submitted (training steps, earlier appends)
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(append_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    return append_stage.mapped;
}


void VulkanGSPipeline::submitAppendRecording() {
    // make the copies visible to every later command on this queue (next train step)
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(append_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    checkInitialization(vkEndCommandBuffer(append_cb) == VK_SUCCESS, "Failed to end append command buffer");
    VkSubmitInfo submit = {};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &append_cb;
    checkInitialization(vkQueueSubmit(command_queue, 1, &submit, append_fence) == VK_SUCCESS,
        "Failed to submit append batch");
    countProbeSubmission();
    append_pending = true;
}


void VulkanGSPipeline::destroyBuffer(_VulkanBuffer &buffer) {
    if (commandBatchInProgress)
        _THROW_ERROR("destroyBuffer called when command batch in progress");
    if (buffer.buffer != VK_NULL_HANDLE) {
        waitUploads();  // an in-flight upload may still target this buffer
        vkDestroyBuffer(device, buffer.buffer, nullptr);
        vkFreeMemory(device, buffer.memory, nullptr);
        buffer.buffer = VK_NULL_HANDLE;
        buffer.memory = VK_NULL_HANDLE;
        if (current_vram < buffer.allocSize)
            _THROW_ERROR("Negative VRAM");
        current_vram -= buffer.allocSize;
        buffer.allocSize = 0;
        buffer.size = 0;
    }
}


void VulkanGSPipeline::resizeDeviceBuffer(_VulkanBuffer& deviceBuffer, size_t new_byte_size,
                                         bool no_shrink, size_t allocation_limit) {
    if (deviceBuffer.allocSize < new_byte_size || (!no_shrink && deviceBuffer.allocSize > new_byte_size)) {
        HOST_GUARD;
        destroyBuffer(deviceBuffer);
        try {
            createBuffer(new_byte_size, deviceBuffer, allocation_limit);
        } catch (const std::runtime_error& err) {
            if (strict_initialization_)
                throw;
            _THROW_ERROR(std::string(err.what()) + ". createBuffer failed inside resizeDeviceBuffer");
        }
    }
    deviceBuffer.size = new_byte_size;
}

template<typename T>
_VulkanBuffer& VulkanGSPipeline::resizeDeviceBuffer(Buffer<T>& buffer, size_t new_size, bool no_shrink) {
    auto& deviceBuffer = buffer.deviceBuffer;
    size_t new_byte_size = new_size * sizeof(T);
    resizeDeviceBuffer(deviceBuffer, new_byte_size, no_shrink);
    return deviceBuffer;
}


template<typename T>
_VulkanBuffer& VulkanGSPipeline::reserveDeviceBuffer(Buffer<T>& buffer, size_t new_size) {
    auto& deviceBuffer = buffer.deviceBuffer;
    const size_t new_byte_size = new_size * sizeof(T);
    if (deviceBuffer.allocSize < new_byte_size) {
        HOST_GUARD;
        const size_t capacity = std::max(new_byte_size, deviceBuffer.allocSize + (deviceBuffer.allocSize >> 1));
        destroyBuffer(deviceBuffer);
        try {
            createBuffer(capacity, deviceBuffer);
        } catch (const std::runtime_error& err) {
            if (strict_initialization_)
                throw;
            _THROW_ERROR(std::string(err.what()) + ". createBuffer failed inside reserveDeviceBuffer");
        }
        PerfTimer::work_counters.step_buffer_reallocs++;
    }
    deviceBuffer.size = new_byte_size;
    return deviceBuffer;
}


template<typename T>
_VulkanBuffer& VulkanGSPipeline::clearDeviceBuffer(Buffer<T>& buffer, size_t new_size) {
    auto& deviceBuffer = buffer.deviceBuffer;
    if (deviceBuffer.size != new_size * sizeof(T))
        reserveDeviceBuffer(buffer, new_size);

    {
        DEVICE_GUARD;
        vkCmdFillBuffer(command_buffer, deviceBuffer.buffer, 0, deviceBuffer.size, 0);
    }

    return deviceBuffer;
}


template<typename T>
_VulkanBuffer& VulkanGSPipeline::resizeAndCopyDeviceBuffer(
    Buffer<T>& buffer,
    size_t new_size,
    bool clear
) {
    auto& deviceBuffer = buffer.deviceBuffer;

    size_t new_byte_size = new_size * sizeof(T);
    size_t old_byte_size = deviceBuffer.size;

    if (new_size <= deviceBuffer.allocSize / sizeof(T)) {
        deviceBuffer.size = new_byte_size;

        if (clear && new_byte_size > old_byte_size) {
            VkDeviceSize offset = old_byte_size;
            VkDeviceSize size   = new_byte_size - old_byte_size;

            VkDeviceSize alignedOffset = (offset + 3) & ~3ULL;
            VkDeviceSize prefix = alignedOffset - offset;
            if (prefix < size) {
                offset = alignedOffset;
                size -= prefix;
                DEVICE_GUARD;
                vkCmdFillBuffer(command_buffer, deviceBuffer.buffer, offset, size, 0u);
                bufferMemoryBarrier({{deviceBuffer, TRANSFER_WRITE}}, TRANSFER_COMPUTE_SHADER_READ_WRITE);
            }
        }

        return deviceBuffer;
    }

    _VulkanBuffer newBuffer;
    try {
        createBuffer(new_byte_size, newBuffer);
    } catch (const std::runtime_error& err) {
        if (strict_initialization_)
            throw;
        _THROW_ERROR(std::string(err.what()) +
            ". createBuffer failed inside resizeAndCopyDeviceBuffer");
    }

    try {
        DEVICE_GUARD;

        if (deviceBuffer.buffer != VK_NULL_HANDLE && old_byte_size > 0) {
            VkBufferCopy copyRegion{};
            copyRegion.srcOffset = 0;
            copyRegion.dstOffset = 0;
            copyRegion.size = old_byte_size;

            vkCmdCopyBuffer(
                command_buffer,
                deviceBuffer.buffer,
                newBuffer.buffer,
                1,
                &copyRegion
            );
        }

        if (clear && old_byte_size < new_byte_size) {
            VkDeviceSize offset = old_byte_size;
            VkDeviceSize size   = new_byte_size - old_byte_size;

            VkDeviceSize alignedOffset = (offset + 3) & ~3ULL;
            VkDeviceSize prefix = alignedOffset - offset;
            if (prefix < size) {
                offset = alignedOffset;
                size -= prefix;

                vkCmdFillBuffer(
                    command_buffer,
                    newBuffer.buffer,
                    offset,
                    size,
                    0u
                );
            }
        }
    } catch (...) {
        if (strict_initialization_) {
            waitIdle();
            destroyBuffer(newBuffer);
        }
        throw;
    }

    HOST_GUARD;
    destroyBuffer(deviceBuffer);
    deviceBuffer = newBuffer;
    deviceBuffer.size = new_byte_size;

    return deviceBuffer;
}


template<typename T>
_VulkanBuffer& VulkanGSPipeline::copyToDevice(Buffer<T>& buffer) {

    resizeDeviceBuffer(buffer, buffer.size());
    auto& deviceBuffer = buffer.deviceBuffer;
    const size_t copy_bytes = buffer.byteLength();
    if (copy_bytes == 0)
        return deviceBuffer;

    allocStagingBuffer(copy_bytes);
    {
        std::lock_guard<std::mutex> lock(stager.mutex);

        // Use staging buffer for device-local memory
    {
        HOST_GUARD;
        void* temp = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, copy_bytes, 0, &temp) == VK_SUCCESS && temp,
                            "Failed to map staging buffer for upload");
        memcpy(temp, buffer.data(), copy_bytes);
        vkUnmapMemory(device, stager.memory);
    }

        // Copy from staging to device buffer
        DEVICE_GUARD;
        VkBufferCopy copy_region = {};
        copy_region.size = copy_bytes;
        vkCmdCopyBuffer(command_buffer, stager.buffer, deviceBuffer.buffer, 1, &copy_region);
    }
    
    return deviceBuffer;
}


template<typename T>
void VulkanGSPipeline::copyFromDevice(Buffer<T>& buffer) {

    auto& deviceBuffer = buffer.deviceBuffer;
    buffer.resize(deviceBuffer.size / sizeof(T));
    if (buffer.empty())
        return;
    
    allocStagingBuffer(buffer.byteLength());
    {
        std::lock_guard<std::mutex> lock(stager.mutex);

        // Copy from device to staging buffer

    {
        DEVICE_GUARD;
        VkBufferCopy copy_region = {};
        copy_region.size = deviceBuffer.size;
        vkCmdCopyBuffer(command_buffer, deviceBuffer.buffer, stager.buffer, 1, &copy_region);
    }
        HOST_GUARD;  // will apply fence

        // Read from staging buffer
        void* temp;
        vkMapMemory(device, stager.memory, 0, deviceBuffer.size, 0, &temp);
        memcpy(reinterpret_cast<void*>(buffer.data()), temp, deviceBuffer.size);
        vkUnmapMemory(device, stager.memory);
    }
}


void VulkanGSPipeline::uploadDeviceSlice(
    _VulkanBuffer& deviceBuffer,
    size_t dst_byte_offset,
    const void* src_data,
    size_t byte_size
) {
    if (byte_size == 0)
        return;
    checkInitialization(deviceBuffer.buffer != VK_NULL_HANDLE && dst_byte_offset <= deviceBuffer.size &&
                        byte_size <= deviceBuffer.size - dst_byte_offset,
                        "uploadDeviceSlice out of bounds");

    allocStagingBuffer(byte_size);
    std::lock_guard<std::mutex> lock(stager.mutex);

    {
        HOST_GUARD;
        void* temp = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, byte_size, 0, &temp) == VK_SUCCESS && temp,
                            "Failed to map staging buffer for sliced upload");
        memcpy(temp, src_data, byte_size);
        vkUnmapMemory(device, stager.memory);
    }
    {
        DEVICE_GUARD;
        VkBufferCopy copy_region = {};
        copy_region.srcOffset = 0;
        copy_region.dstOffset = dst_byte_offset;
        copy_region.size = byte_size;
        vkCmdCopyBuffer(command_buffer, stager.buffer, deviceBuffer.buffer, 1, &copy_region);
    }
}


void VulkanGSPipeline::downloadDeviceSlice(
    const _VulkanBuffer& deviceBuffer,
    size_t src_byte_offset,
    void* dst_data,
    size_t byte_size,
    DeviceReadbackSource source
) {
    if (byte_size == 0)
        return;
    checkInitialization(deviceBuffer.buffer != VK_NULL_HANDLE && src_byte_offset <= deviceBuffer.size &&
                        byte_size <= deviceBuffer.size - src_byte_offset,
                        "downloadDeviceSlice out of bounds");

    allocStagingBuffer(byte_size);
    std::lock_guard<std::mutex> lock(stager.mutex);

    {
        DEVICE_GUARD;
        if (source != DeviceReadbackSource::NoBarrier) {
            const auto writes = source == DeviceReadbackSource::TransferAndComputeWrite
                ? TRANSFER_COMPUTE_SHADER_WRITE : TRANSFER_WRITE;
            bufferMemoryBarrier({{deviceBuffer, writes}}, TRANSFER_READ);
        }
        VkBufferCopy copy_region = {};
        copy_region.srcOffset = src_byte_offset;
        copy_region.dstOffset = 0;
        copy_region.size = byte_size;
        vkCmdCopyBuffer(command_buffer, deviceBuffer.buffer, stager.buffer, 1, &copy_region);
        if (requiresStrictResults()) {
            VkBufferMemoryBarrier to_host{};
            to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_host.buffer = stager.buffer;
            to_host.offset = copy_region.dstOffset;
            to_host.size = copy_region.size;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &to_host, 0, nullptr);
        }
    }
    HOST_GUARD;
    void* temp = nullptr;
    checkInitialization(vkMapMemory(device, stager.memory, 0, byte_size, 0, &temp) == VK_SUCCESS && temp,
                        "Failed to map staging buffer for readback");
    memcpy(dst_data, temp, byte_size);
    vkUnmapMemory(device, stager.memory);
}


void VulkanGSPipeline::copyFromDeviceToDevice(const _VulkanBuffer& srcBuffer, _VulkanBuffer& dstBuffer) {
    
    if (srcBuffer.buffer == VK_NULL_HANDLE || srcBuffer.size == 0)
        _THROW_ERROR("Attempt to copy from empty buffer");
    
    const size_t elementCount = srcBuffer.size;
    resizeDeviceBuffer(dstBuffer, elementCount);
    if (dstBuffer.buffer == VK_NULL_HANDLE)
        _THROW_ERROR("Attempt to copy to empty buffer");

    DEVICE_GUARD;

    VkBufferCopy copyRegion = {};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = srcBuffer.size;
    
    vkCmdCopyBuffer(command_buffer, srcBuffer.buffer, dstBuffer.buffer, 1, &copyRegion);
}

template<typename T>
void VulkanGSPipeline::copyFromDeviceToDevice(const Buffer<T>& src, Buffer<T>& dst) {
    const auto& srcBuffer = src.deviceBuffer;
    
    if (srcBuffer.buffer == VK_NULL_HANDLE || srcBuffer.size == 0)
        _THROW_ERROR("Attempt to copy from empty buffer");
    
    const size_t elementCount = srcBuffer.size / sizeof(T);
    resizeDeviceBuffer(dst, elementCount);
    auto& dstBuffer = dst.deviceBuffer;
    if (dstBuffer.buffer == VK_NULL_HANDLE)
        _THROW_ERROR("Attempt to copy to empty buffer");

    DEVICE_GUARD;

    VkBufferCopy copyRegion = {};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = srcBuffer.size;
    
    vkCmdCopyBuffer(command_buffer, srcBuffer.buffer, dstBuffer.buffer, 1, &copyRegion);
}


template<typename T>
T VulkanGSPipeline::readElement(const _VulkanBuffer& buffer, size_t index) {

    const size_t elementSize = sizeof(T);
    const size_t offset = index * elementSize;
    
    // Validate bounds
    if (offset + elementSize > buffer.size)
        _THROW_ERROR("Index out of bound while reading buffer element");
    
    T outValue;

    allocStagingBuffer(buffer.size);
    {
        // std::lock_guard<std::mutex> lock(stager.mutex);
    {
        DEVICE_GUARD;

        // Copy only the specific element from device buffer to staging buffer
        VkBufferCopy copyRegion = {};
        copyRegion.srcOffset = offset;
        copyRegion.dstOffset = offset; // Keep same offset in staging buffer
        copyRegion.size = elementSize;
        
        vkCmdCopyBuffer(command_buffer, buffer.buffer, stager.buffer, 1, &copyRegion);
    }
        HOST_GUARD;  // will apply fence

        // Map the staging buffer and read the specific element
        void* data;
        if (vkMapMemory(device, stager.memory, offset, elementSize, 0, &data) != VK_SUCCESS) {
            _THROW_ERROR("Failed to map memory while reading buffer element");
        }
        
        // Copy the data
        memcpy(&outValue, data, elementSize);
        
        vkUnmapMemory(device, stager.memory);
    }
    
    return outValue;
}


template<typename T>
void VulkanGSPipeline::dumpRawBytesToFile(Buffer<T>& buffer, std::string filename) {
    copyFromDevice(buffer);
    FILE* fp = fopen(filename.c_str(), "wb");
    if (!fp) throw std::runtime_error("Error opening file `" + filename + "`");
    fwrite(buffer.data(), sizeof(T), buffer.size(), fp);
    fclose(fp);
}



#ifdef WIN32
void VulkanGSPipeline::_displayImage(Buffer<float>& pixels, int width, bool reverse_alpha) {
    _THROW_ERROR("Displaying image in terminal is not supported on Windows");
}
#else
#include <sys/ioctl.h>
#include <unistd.h>
void VulkanGSPipeline::_displayImage(Buffer<float>& pixels, int width, bool reverse_alpha) {

    copyFromDevice(pixels);

    const int aspect = 2;

    struct winsize w;
    ioctl(STDOUT_FILENO, TIOCGWINSZ, &w);
    int window_width = std::max((int)std::min((int)w.ws_col, (int)w.ws_row*aspect) - 1, 0);
    window_width = std::min(window_width, width);
    int height = (int)pixels.size() / (4*width);
    int window_height = (window_width * height) / (width*aspect);
    printf("%d x %d (display: %d x %d)\n", width, height, window_width, window_height);

    auto f2b = [](float x) -> uint8_t {
        return (uint8_t)(255.0 * fmin(fmax(x, 0.0f), 1.0f));
    };

    char buffer[256];
    std::string image;

    for (int y = 0; y < window_height; y++) {
        for (int x = 0; x < window_width; x++) {
            int x1 = (x * width) / window_width;
            int y1 = (y * height) / window_height;
            int idx = 4 * (y1 * width + x1);
            float *rgba = pixels.data() + idx;
            uint8_t alpha = reverse_alpha ? f2b(1.0f-rgba[3]) : f2b(rgba[3]);
            // printf("%d,", (int)alpha);
            sprintf(buffer,
                "\033[38;2;%d;%d;%d;48;2;%d;%d;%dm%c\033[0m",
                alpha, alpha, alpha,
                f2b(rgba[0]), f2b(rgba[1]), f2b(rgba[2]),
                std::isfinite(rgba[0]+rgba[1]+rgba[2]+rgba[3]) ? ' ' : 'X'
            );
            image += buffer;
        }
        image += "\n";
    }
    // printf("\n");

    printf("%s", image.data());
    fflush(stdout);
}
#endif  // WIN32, display image in terminal


float halfToFloat(uint16_t h) {
    // Extract sign, exponent, and fraction from half-precision
    uint16_t sign = (h >> 15) & 0x0001;
    uint16_t exp  = (h >> 10) & 0x001F;
    uint16_t frac =  h        & 0x03FF;

    uint32_t sign32 = sign << 31;
    uint32_t exp32;
    uint32_t frac32;

    if (exp == 0) {
        if (frac == 0) {
            // Zero (±0)
            exp32  = 0;
            frac32 = 0;
        } else {
            // Subnormal half -> normalize it
            int shift = 0;
            while ((frac & 0x0400) == 0) { // until leading 1 appears
                frac <<= 1;
                shift++;
            }
            frac &= 0x03FF; // remove the leading 1
            exp32 = 127 - 15 - shift + 1; // bias adjust (float32 bias=127, half bias=15)
            frac32 = frac << 13;
        }
    } else if (exp == 0x1F) {
        // Inf or NaN
        exp32  = 0xFF;
        frac32 = frac << 13;
        if (frac32) {
            frac32 |= 0x00000001; // make sure NaNs are quiet NaNs
        }
    } else {
        // Normalized number
        exp32  = exp - 15 + 127; // bias adjust
        frac32 = frac << 13;
    }

    uint32_t f32 = sign32 | (exp32 << 23) | frac32;
    float result;
    std::memcpy(&result, &f32, sizeof(result));
    return result;
}

uint16_t floatToHalf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));

    uint32_t sign = (bits >> 31) & 0x0001;
    int32_t  exp  = (bits >> 23) & 0x00FF;
    uint32_t frac =  bits        & 0x007FFFFF;

    uint16_t sign16 = sign << 15;
    uint16_t exp16;
    uint16_t frac16;

    if (exp == 0xFF) {
        // Infinity or NaN
        exp16  = 0x1F;
        frac16 = (frac ? (frac >> 13) | 0x0001 : 0); // preserve signaling as quiet NaN
    }
    else if (exp == 0) {
        // Zero or subnormal in float32 → zero in half (no gradual underflow from subnormals in float32 to half)
        exp16  = 0;
        frac16 = 0;
    }
    else {
        // Normalized float32 → may map to normalized or subnormal half
        int32_t newExp = exp - 127 + 15;

        if (newExp >= 0x1F) {
            // Overflow → Inf
            exp16  = 0x1F;
            frac16 = 0;
        }
        else if (newExp <= 0) {
            // Underflow → subnormal half or zero
            if (newExp < -10) {
                // Too small → zero
                exp16  = 0;
                frac16 = 0;
            } else {
                // Subnormal half (shift mantissa)
                frac = (frac | 0x00800000) >> (1 - newExp);
                frac16 = frac >> 13;
                exp16 = 0;
            }
        }
        else {
            // Normal case
            exp16  = newExp;
            frac16 = frac >> 13;
        }
    }

    return sign16 | (exp16 << 10) | frac16;
}



template<typename T>
void VulkanGSPipelineBuffers::reorderSH(Buffer<T> &coeffs) {
    if (SH_REORDER_SIZE <= 1)
        return;

    static constexpr size_t SH_DIM = 12;

    coeffs.resize(_CEIL_ROUND(coeffs.size(),4*SH_DIM*SH_REORDER_SIZE), T(0.0));

    auto forwardIndex = [=](size_t i) {
        size_t group_idx = i / (SH_DIM * SH_REORDER_SIZE);
        size_t gauss_idx = (i / SH_DIM) % SH_REORDER_SIZE;
        size_t sh_idx = i % SH_DIM;
        return (group_idx * SH_DIM + sh_idx) * SH_REORDER_SIZE + gauss_idx;
    };

    typedef struct { T _[4]; } __m128;
    __m128* sh = reinterpret_cast<__m128*>(coeffs.data());

    size_t n = coeffs.size() / 4;

    // TODO: do this in O(1) additional memory
    std::vector<__m128> sh_copy(sh, sh+n);
    for (size_t i = 0; i < n; i++) {
        sh[forwardIndex(i)] = sh_copy[i];
    }

}

template<typename T>
void VulkanGSPipelineBuffers::undoReorderSH(Buffer<T> &coeffs, size_t num_splats) {
    if (SH_REORDER_SIZE <= 1)
        return;

    static constexpr size_t SH_DIM = 12;

    coeffs.resize(4*SH_DIM*_CEIL_ROUND(num_splats,SH_REORDER_SIZE), T(0.0));

    auto forwardIndex = [=](size_t i) {
        size_t group_idx = i / (SH_DIM * SH_REORDER_SIZE);
        size_t gauss_idx = (i / SH_DIM) % SH_REORDER_SIZE;
        size_t sh_idx = i % SH_DIM;
        return (group_idx * SH_DIM + sh_idx) * SH_REORDER_SIZE + gauss_idx;
    };

    typedef struct { T _[4]; } __m128;
    __m128* sh = reinterpret_cast<__m128*>(coeffs.data());

    size_t n = coeffs.size() / 4;

    // TODO: do this in O(1) additional memory
    std::vector<__m128> sh_copy(sh, sh+n);
    for (size_t i = 0; i < n; i++) {
        sh[i] = sh_copy[forwardIndex(i)];
    }

    coeffs.resize(4*SH_DIM*num_splats);
}

void VulkanGSPipelineBuffers::assignScalesOpacs(
    Buffer<float> &scales_opacs,
    size_t n, const float* scales, const float* opacs
) {
    scales_opacs.resize(4*n);
    for (size_t i = 0; i < n; i++) {
        float* so = &scales_opacs[4*i];
        so[0] = scales[3*i];
        so[1] = scales[3*i+1];
        so[2] = scales[3*i+2];
        so[3] = opacs[i];
    }
}



#define _INSTANTIATE_BUFFER(dtype) \
    template _VulkanBuffer& VulkanGSPipeline::resizeDeviceBuffer(Buffer<dtype>& buffer, size_t new_size, bool no_shrink); \
    template _VulkanBuffer& VulkanGSPipeline::reserveDeviceBuffer(Buffer<dtype>& buffer, size_t new_size); \
    template _VulkanBuffer& VulkanGSPipeline::clearDeviceBuffer(Buffer<dtype>& buffer, size_t new_size); \
    template _VulkanBuffer& VulkanGSPipeline::resizeAndCopyDeviceBuffer(Buffer<dtype>& buffer, size_t new_size, bool clear); \
    template _VulkanBuffer& VulkanGSPipeline::copyToDevice(Buffer<dtype>& buffer); \
    template void VulkanGSPipeline::copyFromDevice(Buffer<dtype>& buffer); \
    template void VulkanGSPipeline::copyFromDeviceToDevice(const Buffer<dtype>& src, Buffer<dtype>& dst); \
    template dtype VulkanGSPipeline::readElement(const _VulkanBuffer& buffer, size_t index); \
    template void VulkanGSPipeline::dumpRawBytesToFile(Buffer<dtype>& buffer, std::string filename); \
    template void VulkanGSPipelineBuffers::reorderSH(Buffer<dtype> &coeffs); \
    template void VulkanGSPipelineBuffers::undoReorderSH(Buffer<dtype> &coeffs, size_t num_splats);

_INSTANTIATE_BUFFER(uint8_t)
_INSTANTIATE_BUFFER(float)
_INSTANTIATE_BUFFER(int32_t)
_INSTANTIATE_BUFFER(uint32_t)
_INSTANTIATE_BUFFER(int64_t)

#undef _INSTANTIATE_BUFFER
