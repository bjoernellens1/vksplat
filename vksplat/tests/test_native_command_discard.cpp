#include "gs_trainer.h"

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

template<class Pipeline>
class TestPipeline : public Pipeline {
public:
    explicit TestPipeline(bool checked = true) { this->strict_initialization_ = checked; }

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
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue) { return VK_SUCCESS; }

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice, uint32_t, const VkFence*) { return VK_SUCCESS; }
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}

int main() {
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
    return 0;
}
