/* CPU Vulkan entry points for the synchronous constructor rollback test. */
#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define HANDLE(type) ((type)(uintptr_t)++next_handle)

static unsigned next_handle;
static unsigned instance_calls;
static unsigned instances, devices, pools, commands, fences, queries;
static unsigned shaders, descriptor_layouts, pipeline_layouts, failed_pipelines;

unsigned mock_vulkan_instance_calls(void) { return instance_calls; }

bool mock_vulkan_rolled_back(unsigned failures) {
    return failed_pipelines == failures && instance_calls == failures &&
        instances == 0 && devices == 0 && pools == 0 && commands == 0 &&
        fences == 0 && queries == 0 && shaders == 0 && descriptor_layouts == 0 && pipeline_layouts == 0;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *layer, uint32_t *count, VkExtensionProperties *props
) {
    *count = 0;
    return VK_SUCCESS;
}

#define CREATE_HANDLE(function, owner_t, info_t, handle_t, live) \
    VKAPI_ATTR VkResult VKAPI_CALL function( \
        owner_t owner, const info_t *info, const VkAllocationCallbacks *allocator, handle_t *out \
    ) { \
        *out = HANDLE(handle_t); \
        ++live; \
        return VK_SUCCESS; \
    }

#define DESTROY_HANDLE(function, owner_t, handle_t, live) \
    VKAPI_ATTR void VKAPI_CALL function(owner_t owner, handle_t handle, const VkAllocationCallbacks *allocator) { \
        --live; \
    }

VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(
    const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator, VkInstance *out
) {
    ++instance_calls;
    *out = HANDLE(VkInstance);
    ++instances;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks *allocator) {
    --instances;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance instance, uint32_t *count, VkPhysicalDevice *out) {
    *count = 1;
    if (out)
        *out = HANDLE(VkPhysicalDevice);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(VkPhysicalDevice device, VkPhysicalDeviceProperties *out) {
    *out = (VkPhysicalDeviceProperties){0};
    strcpy(out->deviceName, "CPU rollback test");
    out->vendorID = 0x1002;
    out->limits.maxComputeWorkGroupCount[0] = 1000000;
    out->limits.maxComputeWorkGroupCount[1] = 1024;
    out->limits.maxComputeWorkGroupCount[2] = 1;
    out->limits.maxComputeWorkGroupSize[0] = 1024;
    out->limits.maxComputeWorkGroupSize[1] = 16;
    out->limits.maxComputeWorkGroupSize[2] = 1;
    out->limits.maxComputeSharedMemorySize = 65536;
    out->limits.timestampPeriod = 1;
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(VkPhysicalDevice device, VkPhysicalDeviceProperties2 *out) {
    ((VkPhysicalDeviceSubgroupProperties *)out->pNext)->subgroupSize = 32;
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice device, uint32_t *count, VkQueueFamilyProperties *out
) {
    *count = 1;
    if (out)
        *out = (VkQueueFamilyProperties){.queueFlags = VK_QUEUE_COMPUTE_BIT, .queueCount = 1, .timestampValidBits = 64};
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice device, VkPhysicalDeviceFeatures2 *out) {
    out->features.shaderInt16 = VK_TRUE;
    out->features.shaderInt64 = VK_TRUE;
    ((VkPhysicalDeviceShaderAtomicFloatFeaturesEXT *)out->pNext)->shaderBufferFloat32AtomicAdd = VK_TRUE;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice device, const char *layer, uint32_t *count, VkExtensionProperties *out
) {
    *count = 0;
    return VK_SUCCESS;
}

CREATE_HANDLE(vkCreateDevice, VkPhysicalDevice, VkDeviceCreateInfo, VkDevice, devices)
CREATE_HANDLE(vkCreateCommandPool, VkDevice, VkCommandPoolCreateInfo, VkCommandPool, pools)
CREATE_HANDLE(vkCreateFence, VkDevice, VkFenceCreateInfo, VkFence, fences)
CREATE_HANDLE(vkCreateQueryPool, VkDevice, VkQueryPoolCreateInfo, VkQueryPool, queries)
CREATE_HANDLE(vkCreateShaderModule, VkDevice, VkShaderModuleCreateInfo, VkShaderModule, shaders)
CREATE_HANDLE(vkCreateDescriptorSetLayout, VkDevice, VkDescriptorSetLayoutCreateInfo, VkDescriptorSetLayout, descriptor_layouts)
CREATE_HANDLE(vkCreatePipelineLayout, VkDevice, VkPipelineLayoutCreateInfo, VkPipelineLayout, pipeline_layouts)
DESTROY_HANDLE(vkDestroyCommandPool, VkDevice, VkCommandPool, pools)
DESTROY_HANDLE(vkDestroyFence, VkDevice, VkFence, fences)
DESTROY_HANDLE(vkDestroyQueryPool, VkDevice, VkQueryPool, queries)
DESTROY_HANDLE(vkDestroyShaderModule, VkDevice, VkShaderModule, shaders)
DESTROY_HANDLE(vkDestroyDescriptorSetLayout, VkDevice, VkDescriptorSetLayout, descriptor_layouts)
DESTROY_HANDLE(vkDestroyPipelineLayout, VkDevice, VkPipelineLayout, pipeline_layouts)

VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice device, const VkAllocationCallbacks *allocator) { --devices; }
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) { return VK_SUCCESS; }

VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue *out) {
    *out = HANDLE(VkQueue);
}

VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo *info, VkCommandBuffer *out
) {
    for (uint32_t i = 0; i < info->commandBufferCount; ++i)
        out[i] = HANDLE(VkCommandBuffer);
    commands += info->commandBufferCount;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(
    VkDevice device, VkCommandPool pool, uint32_t count, const VkCommandBuffer *out
) {
    commands -= count;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo *info,
    const VkAllocationCallbacks *allocator, VkPipeline *out
) {
    if (shaders != 1 || descriptor_layouts != 1 || pipeline_layouts != 1)
        return VK_ERROR_UNKNOWN;
    ++failed_pipelines;
    return VK_ERROR_INITIALIZATION_FAILED;
}
