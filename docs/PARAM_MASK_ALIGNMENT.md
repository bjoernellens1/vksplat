# Per-Gaussian param-mask alignment

## Bug
`per_gaussian_param_masks` (device buffer + host mirror) and the `per_gaussian_param_mask_count` shader uniform were
only written by `set_per_gaussian_param_masks`, `set_splat_states_and_param_masks_by_uid` and `remove_uids`.
The optimizer shader reads `g_idx < count ? masks[g_idx] : PG_MASK_ALL`. Every other path that changes splat count or
order left the masks alone:

* rows appended after the last mask upload trained with PG_MASK_ALL (63), even if meant frozen (tail leak);
* Morton re-permutation, default-strategy prune and MCMC relocate reordered/compacted splats and states but not the
  mask buffer, so masks attached to the wrong splats (misalignment, worse than the tail leak).

## Paths (before -> after)
| Path | Before | After |
|---|---|---|
| set_per_gaussian_param_masks / by_uid transaction | aligned (by_uid pads with ALL) | unchanged |
| remove_uids compaction | aligned | unchanged |
| append_splats_preserving_optimizer (and append_and_init_surfels) | masks not grown (count stays N) | grown to N+M; new `param_masks` arg, default PG_MASK_ALL |
| default densify dupli/split | not grown | children inherit the source row's mask (as states do) |
| default prune | not compacted (misaligned) | compacted with keep mask |
| MCMC relocate | not updated | relocated row takes the source mask (same rule as state; protected rows skipped) |
| MCMC add | not grown | new rows inherit source mask |
| Morton permutation | not permuted (misaligned) | permuted with sorted index |
| RAM snapshot / restore | masks not saved | saved and restored |
| restore_optimizer_state (no masks in dict) | stale count | resized so count == num_splats |
| load_colmap_dataset reset | stale | cleared |
| optimizer step entry | none | safety net: if active and count != num_splats, resize (pad ALL) |

Invariant: when masks are active, host size == device count == num_splats. No masks set -> legacy behaviour
(PG_MASK_ALL for all, count 0). Helpers: `commitParamMasks`, `resizeParamMasks` (gs_trainer.cpp); diagnostic
`get_per_gaussian_param_mask_state()`.

## Tests
`sceneweave/test_param_mask_alignment.py` (RUN_GPU_TESTS=1): (a) append keeps frozen N at 0.0 drift, explicit masks
honoured; (b) Morton + remove_uids keep masks on the same UIDs, 0.0 drift per UID; (c) legacy path never activates
masks; (d) count == num_splats after append/restore/MCMC/default densify/prune; snapshot restore.

## Impact on Phase 33 evidence
Affected only if a run had active per-gaussian masks AND (1) appended splats after the last mask upload, or
(2) ran a Morton sort / default prune / MCMC relocate while masks were active. Morton runs every `refine_every` steps
unless `mcmc_protect_structural_groups` with group ids, or selective plane freeze, is on. Frozen priors (IMAGINED/
PREDICTED_UNOBSERVED) are also frozen by state/group_state, which the shader checks separately, so only runs relying on
masks alone (SH-only unlock arms, the RG2-P U1/U12 patch-unlock arms) can be affected: appended tail rows leaked to
ALL (observed in Office F20: 65,865 masks for 68,169 splats), and any reorder could move a mask to another splat.
Each such run should be re-checked from its logged `native_per_gaussian_mask_active`, mask count vs num_splats and
whether Morton ran; runs with external_strategy_mode and no reorder are affected only through the tail leak.
Re-running unlock arms on a build with this fix is needed before using their frozen-prior claims.
