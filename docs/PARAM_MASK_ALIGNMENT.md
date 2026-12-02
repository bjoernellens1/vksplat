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
| set_per_gaussian_param_masks | accepted partial arrays | full length, or empty to clear masks |
| compact_retracted | masks remained in old order | gather survivors with the existing keep list |
| remove_uids / atomic by-UID state and mask transactions | available on donor base `5bf9e2d` | separate integration prerequisite |
| append_splats_preserving_optimizer (and append_and_init_surfels) | masks not grown (count stays N) | one ordered append submission with optional `param_masks`; new rows without an explicit mask retain their prior default |
| default densify dupli/split | not grown | children inherit the source row's mask (as states do) |
| default prune | not compacted (misaligned) | compacted with keep mask |
| MCMC relocate | not updated | relocated row takes the source mask (same rule as state; protected rows skipped) |
| MCMC add | not grown | new rows inherit source mask |
| Morton permutation | not permuted (misaligned) | permuted with sorted index |
| Python optimizer, Python AGO and native RAM snapshots | mask identity omitted | exact mask and UID order, including explicit inactive state |
| Legacy Python snapshots while masks are active | masks stay in current row order | retained only when the snapshot has the identical UID sequence |
| load_colmap_dataset reset | stale | cleared |
| optimizer step entry | missing count check | reject an inconsistent active mask count before dispatch |

When masks are active, host size, device count and splat count agree. Genuinely new rows without an explicit
append mask retain the existing default `PG_MASK_ALL`, subject to independent splat and group state. When masks
first become active, existing rows keep the permissions they had before activation. Inherited rows with a missing
source index receive zero permissions. The no-mask path keeps count zero. Inspect alignment with
`get_per_gaussian_param_mask_state()`.

## Tests
`sceneweave/test_param_mask_alignment.py` (`RUN_GPU_TESTS=1`) covers explicit and default append masks,
Morton sorting, compaction, legacy and empty-mask restore, exact optimizer/AGO/RAM restore, and densification. The
`remove_uids` arm requires the UID compaction provider from `5bf9e2d`. Radeon results reported for the original
donor are historical; this adaptation requires its own live paired qualification.

`sceneweave/test_param_mask_alignment_cpu.py` exercises mask argument and restore validation and empty-mask
clearing without a Vulkan device.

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
