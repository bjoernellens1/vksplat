#pragma once

#include "gs_training.h"

namespace vksplat::native {

class ScopedDepthObjective {
public:
    ScopedDepthObjective(VulkanGSTraining& training, float weight, float huber_delta)
        : training_(training), previous_(training.uniforms), depth_(training.current_train_depth_buf),
          weight_(training.trainer.get_depth_loss_weight()), huber_delta_(training.trainer.get_depth_huber_delta()) {
        training_.trainer.set_depth_loss_weight(weight, huber_delta);
    }

    ScopedDepthObjective(const ScopedDepthObjective&) = delete;
    ScopedDepthObjective& operator=(const ScopedDepthObjective&) = delete;

    ~ScopedDepthObjective() {
        training_.trainer.set_depth_loss_weight(weight_, huber_delta_);
        auto& current = training_.uniforms;
        current.depth_loss_scale = previous_.depth_loss_scale;
        current.depth_huber_delta = previous_.depth_huber_delta;
        current.depth_inv_scale = previous_.depth_inv_scale;
        current.depth_width = previous_.depth_width;
        current.depth_height = previous_.depth_height;
        current.depth_format = previous_.depth_format;
        current.depth_pad = previous_.depth_pad;
        training_.current_train_depth_buf = depth_;
    }

private:
    VulkanGSTraining& training_;
    VulkanGSRendererUniforms previous_;
    const _VulkanBuffer* depth_;
    float weight_;
    float huber_delta_;
};

}  // namespace vksplat::native
