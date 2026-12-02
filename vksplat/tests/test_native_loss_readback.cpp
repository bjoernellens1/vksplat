#include "gs_renderer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#define CHECK(condition) do { \
    if (!(condition)) { std::fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (false)

namespace {
VkResult invalidate_result = VK_SUCCESS;

class TestRenderer : public VulkanGSRenderer {
public:
    explicit TestRenderer(bool checked) { strict_initialization_ = checked; }
    ~TestRenderer() { loss_host_buffer_ = VK_NULL_HANDLE; }

    void recordLoss(float first, float second) {
        std::memcpy(&tiles[0], &first, sizeof(first));
        std::memcpy(&tiles[1], &second, sizeof(second));
        loss_host_buffer_ = VkBuffer(uintptr_t{1});
        loss_host_ptr_ = tiles;
        last_loss_width_ = TILE_WIDTH + 1;
        last_loss_height_ = 1;
        last_loss_grid_width_ = 2;
        last_loss_grid_height_ = 1;
        last_loss_recorded_ = true;
    }

private:
    uint32_t tiles[2]{};
};

bool rejectsLoss(TestRenderer& renderer, const char* message) {
    try {
        renderer.readBatchLossL1();
    } catch (const std::runtime_error& error) {
        return std::strcmp(error.what(), message) == 0;
    }
    return false;
}
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
    VkDevice, uint32_t, const VkMappedMemoryRange*
) {
    return invalidate_result;
}

int main() {
    TestRenderer checked(true);
    TestRenderer legacy(false);
    const float edge_loss = static_cast<float>(TILE_WIDTH + 2);
    invalidate_result = VK_ERROR_DEVICE_LOST;
    checked.recordLoss(1.0f, edge_loss);
    legacy.recordLoss(1.0f, edge_loss);
    CHECK(rejectsLoss(checked, "Failed to invalidate optimizer loss readback memory"));
    CHECK(legacy.readBatchLossL1() == 2.0f);
    CHECK(std::isnan(checked.readBatchLossL1()));

    invalidate_result = VK_SUCCESS;
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        checked.recordLoss(1.0f, invalid);
        legacy.recordLoss(1.0f, invalid);
        CHECK(rejectsLoss(checked, "Optimizer loss readback contains a nonfinite tile"));
        CHECK(std::isnan(checked.readBatchLossL1()));
        CHECK(legacy.readBatchLossL1() == 1.0f);
    }
    checked.recordLoss(1.0f, edge_loss);
    CHECK(checked.readBatchLossL1() == 2.0f);
    return 0;
}
