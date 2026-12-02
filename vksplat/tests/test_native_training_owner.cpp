#include "gs_training.h"

#include <type_traits>

static_assert(std::is_same_v<decltype(&VulkanGSTraining::train_steps_unlocked),
    float (VulkanGSTraining::*)(const std::vector<int>&, int)>);

// A Python-free caller can record the same gated step used by the grouped Python path.
void record_training_slot(VulkanGSTraining& owner, size_t slot, int step, uint32_t step_in_batch) {
    owner.train_step_gated(slot, step, step_in_batch);
}
