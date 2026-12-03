# Phase 33 continual mixed provider, Issue #105

Research goals RG2, RG4 and RG6. This is an L0 provider correction for
the native v6a_5ch → VERA → AGO experiment, with the original 6f9e030b
provider as the comparator. The SceneWeave charter lives at
/home/bjoern/git/sceneweave/.agents/rules/research-goals.md.

| Mechanism | Retained behavior | Replacement gate |
| --- | --- | --- |
| measured_streaming_core | Bootstrap, admission, monotonic cursor and established measured-only path | Existing ABI suite and mixed residual lifecycle |
| structural_gaussian_insertion, d6_predictive_assimilation | Stable resident prior groups and admission of physical residual geometry | Mixed append after permission activation; readback UID/group and Adam parity |
| native_uid_transactions, rayguard | Checked owned UIDs and physical contradiction suppression | C7b on legacy, unverified and verified priors; measured/seed and stale input refusals |
| native_parameter_isolation, native_parameter_work_elimination | Measured rows train fully; priors obey appearance-only or zero masks; actual sparse dispatch | Zero-verified activation, promotion, new append, device mask and Adam readback |
| ago_reactive, predictive_ago | Checked Concurrent RGB-D and repeated resident-slot scheduling | Short resident-slot loop and registered Office 11+109 reproduction |

1. Capture the old-provider Office failure and locate the first failed settlement invariant.
2. Extend the existing append and permissions ABI while preserving measured-only semantics. Exercise mixed residual append across buffer growth and reject unauthorized C7b targets.
3. Build the production library, verify host and exclusive Radeon lifecycle checks, repeat the registered Office run, and send receipts to #103 for the canonical ledger. Record the exported 10% map diagnosis alongside the handoff.

Stop on a provenance, device-settlement or state-parity failure. The Office
replay checks integration behavior. Matched regional/global TTQ, ETQ and
prediction payback remain open under the separately owned experiment.

## 2026-12-03 provider result

The production runtime is
`vksplat/build/phase33-mixed-provider/runtime/libvksplat_native_session.so.1`.
Library SHA-256 is `1144871ae21b70d836f4ea11ad97a2f3c6cb99023d755461155d78e30a144b2c`.
Shader manifest SHA-256 is
`7293eb765f480a8e5461593b6013719c1e7ba1ecf5fb6a7ce2813f4c72e092f4`.
All 40 C ABI symbols, function signatures and struct layouts are retained.
The header diff documents expanded contracts.

- `vksplat_session_append_measured_v1` accepts the latest admitted mixed-map
  slot and returns fresh UIDs in order. New rows use group 3, state 1 and
  mask `0x3f`. It verifies device tail roles and preserves the optimizer
  cursor and prior rows. The Slang policy for existing state 1 still applies
  its usual quarter-rate opacity update.
- `vksplat_session_set_uid_permissions_v1` accepts a first batch with
  `rows = NULL, row_count = 0`. It commits explicit unverified state 0,
  masks out the priors and muted seed, advances the generation and returns
  `committed_count = 0`. A later explicit promotion on one of these rows
  uses expected state 0 and expected mask 0. Existing nonempty-first
  callers retain their unrelated legacy-state preimages.
- The checked C ABI C7b suppression accepts owned IMAGINED rows in states
  legacy, 0 and 3. It refuses measured, seed, stale, already-suppressed and
  render-excluded targets. Python retains its existing checked state-3 guard.
- A mixed step can complete when the selected camera sees zero intersections.
  It records the actual background RGB L1, advances the checked cursor and
  reports a settled forward pass with zero backward tiles, backward
  dispatches, dense/active fused rows and Adam/gradient operations. The
  nonempty work and measured-only receipt checks retain their original
  requirements.

## Verification and diagnosis

- CTest with the device disabled passed 16/16. The live C++ lifecycle under
  the Radeon 8060S lease passed with 12 train slots, 37 cursor advances and
  123 final UIDs. It checked the measured and predicted roles and masks
  against device data, existing Adam bits across append and empty views, new
  zero moments, positive actual measured Adam work, and both C7b states.
  For zero verified rows, 24/43 rows reached the fused shader. The other
  19 were excluded by the active indices, including 16 muted seeds and
  three priors. Shader-level Adam skips are zero in that case and four on
  the partial appearance-mask step. The two counters measure different work.
- The incumbent failure reproduced at slot 19, step 315 on the registered
  Office `0b031f3119` 11+109 sequence. Projection settled with zero
  intersections and four charged submissions. The old guard then saw zero
  backward dispatches and no loss record and quarantined the session.
- The rebuilt production library completed all 120 Office inputs with an
  isolated copy of SceneWeave `3baae812` accepting the truthful no-op
  receipt. It returned 3,093 settled optimizer steps, with 83 empty views
  among 2,816 mixed receipts. A second run without PLY snapshots also
  completed, with a different async schedule. The official integration
  source remains with #103. The diagnostic adapter only accepted the new
  receipt and the existing Office route still omitted residual births once
  priors were installed.
- Raw receipt, source spec, header diff, original stop and inspected
  oblique/top-down PLY replay are under
  `/home/bjoern/git/sceneweave/outputs/phase33/104_continual_provider/`.
  The replay plots use observation fractions. Independent physical coverage
  was unavailable in this run.

## SceneWeave integration handoff

The archived 10% PLY has 24,576 measured splats. The 20% PLY has the same
24,576 measured rows byte-for-byte, followed by 382 predicted rows. The
archived run deferred 20 suffix frames pending mixed permissions, with
the first verification at frame index 32. The 10% export preceded proposal
publication. The detached prior block at 20% is visible in the actual PLY
in both oblique and top-down views. Its median X is roughly -9.81 m
against +3.38 m for the measured group.

The native SAGE compiler in `sage_native_pipeline.rs` applies only scalar
normalization. Use the same authoritative world-to-normalized similarity
as measured mapping before speculative append. Apply its linear part
and translation to centers, its rotation to quaternions, and its scale
to lengths. Use the true inverse when the VERA candidate cache needs
world coordinates. The SuperSplat writer can then export the combined
map with one mapper-to-viewer transform. A 10% checkpoint that requires
predictions needs causal publication before export and must charge any
wait. Zero-verified activation can keep mixed training running from
publication while physical verification is still pending.

Next, #103 can wire these contracts into the ordinary entry point and
rerun the requested 10%–100% map with real residual births, post-mixed
C7b, correctly aligned priors and checkpoint-local optimizer counters.
The current engineering receipt leaves RG2 causal payback and matched
regional/global TTQ and ETQ open.

The leased Python C7b and atomic-transaction control passed 20/20.
After building the missing AGO test binaries, the paired broad Python
suite reported 160 passed, 29 skipped and 11 failures on the candidate
and 159 passed, 29 skipped and 12 failures on rebuilt d1eceda. Every
candidate failure also occurred on d1eceda. Ruff F reported the same
31 findings on both source trees with Python 3.13 selected.
