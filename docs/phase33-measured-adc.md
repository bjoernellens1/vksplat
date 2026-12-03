# Phase 33 mixed measured ADC provider

RG4 and RG6 enable RG2. The SceneWeave charter is at
/home/bjoern/git/sceneweave/.agents/rules/research-goals.md. Provider starting
point is 338ef6b. Consumer is SceneWeave b72c5ec0 and Issue #105
comment 7376107457. This is measured-row maintenance in the native v6a,
VERA and AGO loop.

| Mechanism | Retain | Replacement check |
| --- | --- | --- |
| native_uid_transactions | Stable UID ownership, C7b and stale refusal | Prune ahead of two priors; verify C7b and promotion after reindexing |
| native_parameter_isolation | Device state/mask and Adam parity by surviving UID | Mixed state-0/state-3 readback across ADC, with a split child and a new residual append |
| measured_streaming_core | Existing dense receipt, optimizer cursor and measured admission | Test both measured-only and mixed paths |
| ago_reactive, predictive_ago | Charge real work and keep budget ownership in Rust | Exercise the optional ABI from the pinned ordinary consumer |

Use the stock GPU split pass and survivor compaction. Select measured rows
using the latest settled visible projected gradient, scale and opacity.
Clamp measured linear scales with the long-to-middle ratio so planar
splats can stay thin. Commit one generation per changed packet. Refuse
stale requests and quarantine uncertain GPU work. Stop on any UID or
Adam parity failure. Qualify as L0 before the matched Office screen.
The v1 request does not carry the Rust map cap or a time budget. Measure
and disclose packet cost during the ordinary consumer run.

## 2026-12-03 result

The 40-byte request and 64-byte receipt match the Rust layout. The
provider exports the original 40 symbols and adds only
`vksplat_session_adc_step_v1`. Its binary is at
`vksplat/build/phase33-mixed-provider/runtime/libvksplat_native_session.so.1`,
SHA-256 `8f74d148973bb39aeafe928f53b1e3fb1564a9977d39e5b4b5b05efa76e90f37`.
Shader manifest SHA-256 is
`7293eb765f480a8e5461593b6013719c1e7ba1ecf5fb6a7ce2813f4c72e092f4`.
The shader suite is reused, including the default split shader and the
existing UID-preserving GPU compaction. Selection reads resident linear
scales, opacity and the most recent settled concurrent projected gradient.
Clamp runs before topology edits and clears the selected rows' scale
moments. Result counts refer to children, removed rows and edited scale rows.

- Device-disabled CTest 16/16. Focused Python mutation, append and
  compaction checks 28 passed and one skipped.
- Leased Radeon 8060S fixture performed one split, one prune and one clamp
  in one generation. A low-opacity measured row before three priors was
  removed. All three kept UID, group, state, mask, parameters and Adam
  bit-for-bit. The child had zero Adam. Promotion, C7b, residual append and
  optimizer settlement worked after compaction.
- Unmodified SceneWeave b72c5ec0 reached the runtime packet then stopped on
  the first subsequent append with an invalid measured UID receipt. Its
  `last_uid` was advanced only for normal appends and its map readback
  required contiguous UIDs. Keep this failure as the pinned consumer result.
- With the isolated UID repair, both controls completed the first 55
  registered Office observations (23 prefix and 32 suffix). The ADC arm
  had three actual calls, 63 children, 68 prunes and 682 scale clamps. The
  individual call times were 6.34, 10.36 and 10.37 ms. The final exported
  measured-center PLY had zero rows above a long-to-middle scale ratio of
  4.0001 (39,082 visible measured rows), compared with 384 of 39,024 in
  the ADC-off control. These are endpoint primitive geometry diagnostics.
  Both paired actual PLY replays were inspected.
- Next: #103 adopts the UID high-water and measured-gap validations, then
  bounds `max_splits` by configured map headroom and accounts for new and
  removed UIDs in causal cohort tracking. Frame-wide 30 fps qualification
  and matched physical quality, TTQ, ETQ and predictive payback stay open.

Raw evidence, editable header diff and the minimal Rust consumer patch
are at `/home/bjoern/git/sceneweave/outputs/phase33/104_measured_adc/`.
The integration owner can reconcile the accompanying scorecard with
SceneWeave PROGRESS and INDEX.
