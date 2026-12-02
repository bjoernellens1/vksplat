#undef NDEBUG

#include "native_render_state.h"

#include <cassert>
#include <cstring>
#include <stdexcept>

int main() {
    VulkanGSTraining training{};
    _VulkanBuffer registered_depth{};
    training.current_train_depth_buf = &registered_depth;
    training.uniforms.image_width = 256;
    training.uniforms.image_height = 192;
    training.uniforms.active_sh = 2;
    training.uniforms.step = 2034;
    const auto previous = training.uniforms;
    const float pose[16] = {0, 0, 1, 1, 0, 1, 0, 2, -1, 0, 0, -3, 0, 0, 0, 1};
    const float expected_view[16] = {0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, -3, -2, -1, 1};
    auto held_out = previous;
    training.trainer.pose_to_uniforms(720, 960, 621.0f, 589.0f, 472.25f, 315.5f, pose, held_out);
    assert(training.trainer.num_train() == 0 && training.trainer.num_val() == 0);
    assert(held_out.image_width == 960 && held_out.image_height == 720);
    assert(held_out.grid_width == 60 && held_out.grid_height == 45);
    assert(held_out.fx == 621.0f && held_out.fy == 589.0f && held_out.cx == 472.25f && held_out.cy == 315.5f);
    assert(held_out.camera_model == 0 && held_out.active_sh == previous.active_sh && held_out.step == previous.step);
    for (size_t i = 0; i < 16; ++i)
        assert(held_out.world_view_transform[i] == expected_view[i]);

    VkPhysicalDeviceLimits limits{};
    limits.maxComputeWorkGroupCount[0] = 65535;
    limits.maxComputeWorkGroupCount[1] = 65535;
    limits.maxStorageBufferRange = 4 * sizeof(float) * 960 * 720;
    assert(calibratedRenderExtentFits(held_out, 50'016, limits));
    assert(!calibratedRenderExtentFits(held_out, INT32_MAX / 2700 + 1, limits));
    --limits.maxStorageBufferRange;
    assert(!calibratedRenderExtentFits(held_out, 50'016, limits));
    ++limits.maxStorageBufferRange;
    limits.maxComputeWorkGroupCount[1] = 44;
    assert(!calibratedRenderExtentFits(held_out, 50'016, limits));

    for (bool fail : {false, true}) {
        try {
            ScopedNativeRenderView saved(training);
            training.uniforms = held_out;
            training.current_train_depth_buf = nullptr;
            if (fail)
                throw std::runtime_error("mock recording failure");
        } catch (const std::runtime_error&) {
            assert(fail);
        }
        assert(std::memcmp(&training.uniforms, &previous, sizeof(previous)) == 0);
        assert(training.current_train_depth_buf == &registered_depth);
        assert(training.trainer.num_train() == 0 && training.trainer.get_ago_last_step() == 0);
    }
}
