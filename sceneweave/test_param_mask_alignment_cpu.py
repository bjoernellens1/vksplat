"""Permission-mask binding validation with no Vulkan device initialized."""

import sys

import numpy as np
import pytest

import append_scenario as sc


def test_mask_validation_precedes_vulkan_initialization():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    mod = vksplat.VkSplat()
    for value, error in ((np.array([63], np.uint32), "one entry per splat"),
                         (np.zeros((0, 1), np.uint32), "1D uint32 array")):
        with pytest.raises(ValueError, match=error):
            mod.set_per_gaussian_param_masks(value)
    with pytest.raises(ValueError, match="1D array with M elements"):
        mod.append_splats_preserving_optimizer(*sc.make_batch(np.random.default_rng(1), 2, 0),
                                               param_masks=np.zeros((1, 2), np.uint32))
    for restore in (mod.restore_optimizer_state, mod.restore_ago_state):
        with pytest.raises(ValueError, match="empty or have one entry per splat"):
            restore({"num_splats": 0, "per_gaussian_param_masks": np.array([63], np.uint32)})
        with pytest.raises(ValueError, match="one splat UID per row"):
            restore({"num_splats": 1, "per_gaussian_param_masks": np.array([0], np.uint32)})
    mod.set_per_gaussian_param_masks(np.empty(0, np.uint32))
    mod.clear_per_gaussian_param_masks()
    for owner in (mod, vksplat.VkSplat()):
        masks = owner.get_per_gaussian_param_mask_state()
        assert masks["active"] is False
        assert masks["count"] == masks["host_size"] == masks["num_splats"] == 0
        assert masks["masks"].dtype == np.uint32 and masks["masks"].size == 0
