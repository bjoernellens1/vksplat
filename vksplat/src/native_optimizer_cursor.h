#pragma once

#include "vksplat_session.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

inline constexpr int32_t kMeasuredResidualGroup = 3;

struct NativeOptimizerCursor {
    uint32_t committed_step = 0;
    uint64_t last_optimized_slot = UINT64_MAX;
    uint64_t last_optimized_generation = 0;
    uint64_t last_optimized_append_slot = UINT64_MAX;

    bool accepts_legacy(uint64_t slot, size_t train_slots, uint64_t last_append_slot, uint32_t step) const {
        return train_slots && slot == train_slots - 1 && slot == last_append_slot &&
            slot != last_optimized_append_slot && step == committed_step + 1;
    }

    VkSplatSessionStatus check_slot(uint64_t slot, size_t train_slots, uint32_t expected_step) const {
        if (expected_step != committed_step)
            return VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR;
        return slot < train_slots ? VKSPLAT_SESSION_OK : VKSPLAT_SESSION_BAD_STATE;
    }

    VkSplatSessionStatus check_snapshot(uint64_t expected_generation, uint64_t current_generation,
                                       uint32_t expected_step) const {
        if (expected_generation != current_generation)
            return VKSPLAT_SESSION_STALE_GENERATION;
        if (expected_step != committed_step)
            return VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR;
        return expected_generation == last_optimized_generation ? VKSPLAT_SESSION_OK : VKSPLAT_SESSION_BAD_STATE;
    }

    void commit(uint64_t slot, uint64_t last_append_slot, uint64_t generation) {
        ++committed_step;
        last_optimized_slot = slot;
        last_optimized_generation = generation;
        if (slot == last_append_slot)
            last_optimized_append_slot = slot;
    }
};

inline bool isMeasuredOptimizerMap(const std::vector<int32_t>& groups, size_t muted_seed_splats, size_t live_splats) {
    if (!muted_seed_splats || live_splats <= muted_seed_splats || groups.size() != live_splats)
        return false;
    const auto measured = groups.begin() + muted_seed_splats;
    return std::all_of(groups.begin(), measured, [](int32_t group) { return group == -1; }) &&
        std::all_of(measured, groups.end(), [](int32_t group) { return group == kMeasuredResidualGroup; });
}
