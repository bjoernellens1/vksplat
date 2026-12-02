#undef NDEBUG
#include "native_depth_objective.h"

#include <cassert>
#include <stdexcept>

int main() {
    VulkanGSTraining training{};
    auto& trainer = training.trainer;
    auto& uniforms = training.uniforms;
    _VulkanBuffer prior{};
    _VulkanBuffer during{};
    training.current_train_depth_buf = &prior;
    trainer.set_depth_loss_weight(0.0f, 0.2f);
    uniforms.depth_loss_scale = 0.0f;
    uniforms.depth_huber_delta = 0.2f;
    uniforms.depth_inv_scale = 2.0f;
    uniforms.depth_format = 0;
    uniforms.depth_width = 1;
    uniforms.depth_height = 2;
    uniforms.depth_pad = 0;
    uniforms.image_width = 128;
    for (bool fail : {false, true}) {
        try {
            vksplat::native::ScopedDepthObjective active(training, 0.5f, 0.15f);
            assert(trainer.get_depth_loss_weight() == 0.5f && trainer.get_depth_huber_delta() == 0.15f);
            uniforms.depth_loss_scale = 0.5f / 16.0f;
            uniforms.depth_huber_delta = 0.15f;
            uniforms.depth_inv_scale = 5.0f;
            uniforms.depth_format = 1;
            uniforms.depth_width = 3;
            uniforms.depth_height = 1;
            uniforms.image_width = 12;
            training.current_train_depth_buf = &during;
            if (fail)
                throw std::runtime_error("injected unsettled optimizer call");
        } catch (const std::runtime_error&) {
            assert(fail);
        }
        assert(trainer.get_depth_loss_weight() == 0.0f && trainer.get_depth_huber_delta() == 0.2f);
        assert(uniforms.depth_loss_scale == 0.0f && uniforms.depth_huber_delta == 0.2f);
        assert(uniforms.depth_inv_scale == 2.0f && uniforms.depth_format == 0);
        assert(uniforms.depth_width == 1 && uniforms.depth_height == 2 && uniforms.depth_pad == 0);
        assert(uniforms.image_width == 12 && training.current_train_depth_buf == &prior);
    }
}
