# Combined native/CPython VkSplat provider

Phase 33 R3, RG2/RG4/RG6. The C session library and CPython extension share the same VkSplat source revision and build the checked predictive C ABI and checked Python geometry route respectively. See [the pinned provider host receipt](phase33_combined_provider_host.json) for the source revision, exact binaries, shader manifest and interface scope. The native session library remains usable without the CPython runtime.

## Release build for development integration

```sh
py=python3.13
cmake -S vksplat -B vksplat/build/combined -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$py" \
  -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" \
  -DVKSPLAT_BUILD_PYTHON=ON -DVKSPLAT_BUILD_NATIVE_ABI=ON \
  -DEXAMPLE_VERSION_INFO=0.1.0 -DBUILD_TESTING=ON
cmake --build vksplat/build/combined
VK_DRIVER_FILES=/dev/null VK_ICD_FILENAMES=/dev/null \
  ctest --test-dir vksplat/build/combined --output-on-failure
```

To reproduce the checked CPython profile, stage the pinned Rust AGO archive at `vksplat/ago_control_plane/target/release/libago_control_plane.a` before configuration. For device tests, use the registered shader manifest recorded in the host receipt and an exclusive validation-enabled Vulkan lease. Keep separate binary hashes for `libvksplat_native_session.so.1` and `vksplat.cpython-313-*.so` when pinning a consumer.

The predictive C ABI supports speculative append, committed opacity suppression and mixed-map Adam readback. The checked Python geometry path validates its concrete native group/state/mask and cursor before staging a bounded write. A C7b append carries legacy-group state. A later geometry edit requires its own eligible tentative UID and XYZ/rotation authorization. Source co-location retains these authority checks. The host gate covers linkage, exported interfaces and non-device tests. Ordinary mixed native frame-loop qualification is a separate application gate.

## Radeon qualification

The [exclusive device receipt](phase33_combined_provider_device.json) records 20 passing checked geometry and C7b controls on Radeon 8060S, with zero Vulkan validation findings. Both process guards found zero competing workloads. This qualifies the checked CPython paths on the pinned build. The mixed native C ABI remains to be exercised by the ordinary Rust runtime.

## Checked mixed-map C ABI

The [mixed-provider host receipt](phase33_mixed_provider_host.json) pins the additive `vksplat_session_set_uid_permissions_v1` and `vksplat_session_optimize_mixed_train_slot_v1` functions. Use the same build recipe with a separate output directory to retain the previously qualified combined build.

The permission transaction requires the current map generation, optimizer cursor and resident UID, group, state and mask preimages. It publishes only settled appearance-only updates on retained speculative UIDs. It excludes previously suppressed UIDs. Mixed concurrent RGB and packed-depth optimization use resident permissions and actual active-index dispatch. The receipt reports dense and dispatched fused rows, parameter-family decisions, raster work and charged submissions. A fused row reduction can include masked seed rows and does not by itself establish prediction payback. The measured-only entrypoints still require their measured profiles.

The shared ordinary Rust Radeon witness is the next R3 gate. It must exercise later evidence, verified retained UIDs, protected-state integrity, correction and completed native AGO work with a pinned SceneWeave consumer and this exact provider.
