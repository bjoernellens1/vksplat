#undef NDEBUG

// Use the public ABI for mutations and private device access for permission parity.
#include <cassert>
#include <fstream>
#include <string>

namespace {
uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void require(VkSplatSessionStatus status, const char* operation) {
    if (status != VKSPLAT_SESSION_OK) {
        std::fprintf(stderr, "%s returned status %d\n", operation, status);
        std::abort();
    }
}

struct Rows {
    std::vector<float> xyz, sh, rotations, scales, opacity;

    Rows(size_t n, const float* world_to_normalized, float y, float alpha)
        : xyz(3 * n), sh(48 * n), rotations(4 * n), scales(3 * n), opacity(n, alpha) {
        const float scale = std::hypot(world_to_normalized[0], world_to_normalized[1], world_to_normalized[2]);
        std::fill(scales.begin(), scales.end(), scale * 0.065f);
        for (size_t i = 0; i < n; ++i) {
            const float x = 0.14f * (static_cast<int>(i % 7) - 3);
            for (size_t axis = 0; axis < 3; ++axis) {
                const auto* row = world_to_normalized + axis * 4;
                xyz[3 * i + axis] = row[0] * x + row[1] * y + row[2] * 2.0f + row[3];
            }
            rotations[4 * i] = 1.0f;
        }
    }

    VkSplatMeasuredAppendV1 measured(uint64_t generation, uint64_t slot) const {
        return {generation, slot, opacity.size(), xyz.data(), xyz.size(), sh.data(), sh.size(),
            rotations.data(), rotations.size(), scales.data(), scales.size(), opacity.data(), opacity.size()};
    }
};

struct Adam {
    std::vector<float> xyz, sh_first, sh_second, rotations, scale_opacity;

    Adam(VkSplatSession* session, uint64_t generation, uint32_t step)
        : xyz(6 * session->training.buffers.num_splats),
          sh_first(48 * _CEIL_ROUND(session->training.buffers.num_splats, SH_REORDER_SIZE)),
          sh_second(sh_first.size()), rotations(8 * session->training.buffers.num_splats),
          scale_opacity(rotations.size()) {
        const VkSplatMeasuredAdamOutputV1 out{session->training.buffers.num_splats, sh_first.size(),
            xyz.data(), sh_first.data(), sh_second.data(), rotations.data(), scale_opacity.data()};
        require(vksplat_session_read_speculative_adam_at_boundary_v1(session, generation, step, &out),
                "mixed Adam snapshot");
    }

    void check_append(const Adam& before) const {
        const auto check = [](const auto& old, const auto& now) {
            assert(now.size() >= old.size());
            assert(std::memcmp(old.data(), now.data(), old.size() * sizeof(float)) == 0);
            assert(std::all_of(now.begin() + old.size(), now.end(), [](float value) { return float_bits(value) == 0; }));
        };
        check(before.xyz, xyz);
        check(before.sh_first, sh_first);
        check(before.sh_second, sh_second);
        check(before.rotations, rotations);
        check(before.scale_opacity, scale_opacity);
    }
};

std::unique_ptr<VkSplatSession, decltype(&vksplat_session_destroy)> open(const std::filesystem::path& shader_dir) {
    std::vector<std::vector<uint32_t>> words;
    std::vector<VkSplatSpirvV1> roles;
    for (uint32_t i = 0; const char* role = vksplat_session_shader_name_v1(i); ++i) {
        const std::string name(role);
        const auto relative = name.find('/') == std::string::npos ? "generated/" + name : name;
        std::ifstream input(shader_dir / (relative + ".spv"), std::ios::binary | std::ios::ate);
        const auto size = input.tellg();
        assert(size > 0 && size % 4 == 0);
        auto& binary = words.emplace_back(size / 4);
        input.seekg(0);
        assert(input.read(reinterpret_cast<char*>(binary.data()), size));
        roles.push_back({role, binary.data(), static_cast<uint32_t>(binary.size())});
    }
    VkSplatSession* session = nullptr;
    require(vksplat_session_create_vulkan_v1(0, roles.data(), roles.size(), &session), "device creation");
    return {session, vksplat_session_destroy};
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <shader> <registered COLMAP seed>\n", argv[0]);
        return 2;
    }
    auto session = open(argv[1]);
    auto* handle = session.get();
    auto& trainer = handle->training.trainer;
    auto& map = handle->training.buffers;
    VkSplatDeviceInfoV1 device{};
    require(vksplat_session_get_device_info_v1(handle, &device), "device identity");
    assert(device.vendor_id == 0x1002 && device.device_id == 0x1586);

    const VkSplatColmapBootstrapV1 seed{argv[2], static_cast<uint32_t>(std::strlen(argv[2])), 1, 16, 1, .05f, .5f};
    VkSplatColmapBootstrapReceiptV1 seeded{};
    require(vksplat_session_bootstrap_colmap_v1(handle, &seed, &seeded), "bootstrap");
    VkSplatStreamingBootstrapReceiptV1 muted{};
    require(vksplat_session_mute_bootstrap_v1(handle, seeded.map_generation, seeded.seed_splats, &muted), "mute");
    uint64_t generation = muted.map_generation_after;
    uint32_t step = 0;
    const auto admit = [&](uint64_t slot, bool empty_view) {
        constexpr uint32_t width = 64;
        std::vector<uint8_t> rgba(4 * width * width, 230);
        std::vector<uint16_t> depth(width * width, 2000);
        const auto id = "mixed-test-" + std::to_string(slot);
        const VkSplatRgbdFrameV1 frame{id.c_str(), static_cast<uint32_t>(id.size()), 1.0 + slot,
            generation, slot, width, width, 45, 45, 32, 32,
            {1, 0, 0, empty_view ? 50.0f : 0.0f, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
            rgba.data(), rgba.size(), nullptr, 0};
        const VkSplatRgbdU16FrameV1 packed{frame, width, width, depth.data(), depth.size()};
        VkSplatRgbdU16ReceiptV1 accepted{};
        require(vksplat_session_admit_rgbd_u16_v1(handle, &packed, &accepted), "admit packed RGB-D");
        assert(accepted.frame.train_slot == slot && accepted.frame.map_generation_after == generation);
    };
    const auto append_measured = [&](const Rows& rows, uint64_t slot) {
        const auto in = rows.measured(generation, slot);
        std::vector<uint64_t> uids(rows.opacity.size());
        VkSplatMeasuredAppendReceiptV1 out{};
        require(vksplat_session_append_measured_v1(handle, &in, uids.data(), uids.size(), &out), "append measured");
        assert(out.map_generation_before == generation && out.map_generation_after == ++generation);
        assert(out.train_slot == slot && out.live_splats == map.num_splats && out.settled_submissions > 0);
        return uids;
    };
    admit(0, false);
    Rows initial_rows(24, seeded.world_to_normalized_row_major, 0, .65f);
    initial_rows.opacity[0] = 1e-6f;
    initial_rows.scales[3] *= 8;
    initial_rows.scales[8] *= .01f; // Thin planar control with equal long and middle axes.
    const auto initial = append_measured(initial_rows, 0);
    const VkSplatTrainSlotDepthOptimizeV1 measured_in{{generation, 0, step, 0}, .5f, .1f};
    VkSplatTrainSlotDepthOptimizeReceiptV1 depth_out{};
    require(vksplat_session_optimize_train_slot_depth_v1(handle, &measured_in, &depth_out), "measured optimize");
    assert(depth_out.step.optimizer_step == ++step);

    const VkSplatAdcStepConfigV1 measured_config{generation, 0, 0, 0, 1, 4, 0, 0};
    VkSplatAdcStepReceiptV1 no_op{};
    require(vksplat_session_adc_step_v1(handle, &measured_config, &no_op), "measured no-op ADC");
    assert(no_op.generation_after == generation && no_op.live_splats_after == map.num_splats);

    const Rows prior(3, seeded.world_to_normalized_row_major, .15f, .35f);
    const VkSplatSpeculativeAppendV1 proposal{generation, prior.opacity.size(), step, 0,
        prior.xyz.data(), prior.xyz.size(), prior.sh.data(), prior.sh.size(),
        prior.rotations.data(), prior.rotations.size(), prior.scales.data(), prior.scales.size(),
        prior.opacity.data(), prior.opacity.size()};
    uint64_t predicted[3]{};
    VkSplatSpeculativeAppendReceiptV1 published{};
    require(vksplat_session_append_speculative_zero_step_v1(handle, &proposal, predicted, 3, &published),
            "append speculative");
    assert(published.generation_after == generation + 2 && published.optimizer_step == step);
    generation = published.generation_after;

    const VkSplatUidPermissionBatchV1 activate{generation, nullptr, 0, step};
    VkSplatUidPermissionReceiptV1 permissions{};
    require(vksplat_session_set_uid_permissions_v1(handle, &activate, &permissions), "activate zero verified");
    assert(permissions.generation_after == ++generation && permissions.committed_count == 0);

    const auto optimize = [&](uint64_t slot, bool empty_view, bool depth) {
        const VkSplatTrainSlotDepthOptimizeV1 in{{generation, slot, step, 0},
            depth ? .5f : 0.0f, depth ? .1f : 0.0f};
        VkSplatMixedOptimizeReceiptV1 out{};
        const std::string label = "mixed optimize slot " + std::to_string(slot) + " after step " + std::to_string(step);
        require(vksplat_session_optimize_mixed_train_slot_v1(handle, &in, &out), label.c_str());
        assert(out.depth.step.optimizer_step == ++step && out.depth.step.map_generation == generation);
        assert(out.depth.step.forward_passes == 1 && out.depth.step.queue_submissions > 0);
        assert(out.depth.step.backward_dispatches == (empty_view ? 0u : 1u));
        assert(out.depth.depth_format == (depth ? 1u : 0u));
        if (empty_view) {
            assert(out.depth.step.tile_intersections == 0 && out.depth.step.backward_tiles == 0);
            assert(out.depth.step.loss_l1 > 0 && out.depth.step.loss_l1 < 1);
            assert(!out.dispatched_rows && !out.dense_rows && !out.executed_adam_ops && !out.skipped_adam_ops);
        } else {
            assert(out.depth.step.tile_intersections > 0 && out.dense_rows == map.num_splats);
            assert(out.dispatched_rows < out.dense_rows && out.executed_adam_ops > 0);
        }
        return out;
    };
    const auto zero_verified = optimize(0, false, true);
    assert(zero_verified.dense_rows - zero_verified.dispatched_rows == seeded.seed_splats + 3);

    const VkSplatUidPermissionRowV1 promoted{predicted[1], published.group_id, 0, 0, 3, 0x30, 0};
    const VkSplatUidPermissionBatchV1 promote{generation, &promoted, 1, step};
    require(vksplat_session_set_uid_permissions_v1(handle, &promote, &permissions), "promote verified row");
    assert(permissions.generation_after == ++generation && permissions.committed_count == 1);
    const auto partial_mask = optimize(0, false, true);
    assert(partial_mask.skipped_adam_ops > 0);

    const Adam before(handle, generation, step);
    admit(1, false);
    const auto residual = append_measured(Rows(80, seeded.world_to_normalized_row_major, -0.15f, .65f), 1);
    assert(residual.front() == published.last_uid + 1 && residual.back() == residual.front() + residual.size() - 1);
    const Adam after(handle, generation, step);
    after.check_append(before);

    const auto suppress = [&](uint64_t uid) {
        const VkSplatC7bTargetV1 target{generation, uid, step, published.group_id};
        VkSplatC7bOpacityReceiptV1 opacity{};
        require(vksplat_session_read_c7b_opacity_v1(handle, &target, &opacity), "C7b preimage");
        const VkSplatC7bEditV1 edit{target, opacity.opacity_bits, 0};
        VkSplatC7bEditReceiptV1 receipt{};
        require(vksplat_session_apply_c7b_v1(handle, &edit, &receipt), "C7b suppression");
        assert(receipt.generation == generation && receipt.committed_uid == uid && receipt.optimizer_step == step);
        assert(receipt.opacity_after_bits == float_bits(1e-4f));
    };
    suppress(predicted[0]);
    suppress(predicted[1]);
    for (const auto uid : {uint64_t{1}, initial.front(), residual.front()}) {
        const VkSplatC7bEditV1 edit{{generation, uid, step, published.group_id}, float_bits(.35f), 0};
        VkSplatC7bEditReceiptV1 receipt{};
        assert(vksplat_session_apply_c7b_v1(handle, &edit, &receipt) == VKSPLAT_SESSION_BAD_STATE);
    }
    for (const auto uid : {initial.front(), residual.front()})
        assert(trainer.checked_c7b_opacity_by_uid(map, uid, generation, 3, float_bits(.65f)).skipped_protected == 1);

    admit(2, true);
    const Adam before_empty(handle, generation, step);
    optimize(2, true, true);
    optimize(2, true, false);
    const Adam after_empty(handle, generation, step);
    after_empty.check_append(before_empty);
    constexpr uint64_t slot_count = 12;
    for (uint64_t slot = 3; slot < slot_count; ++slot)
        admit(slot, false);
    for (uint64_t i = 0; i < 32; ++i)
        optimize(i % slot_count, i % slot_count == 2, true);

    const size_t n = map.num_splats;
    std::vector<uint64_t> uids(n);
    std::vector<int32_t> groups(n);
    std::vector<float> xyz(3*n), sh(48*n), rotations(4*n), scale_opacity(4*n);
    const VkSplatMeasuredMapOutputV1 read{n, uids.data(), xyz.data(), sh.data(), rotations.data(),
        scale_opacity.data(), groups.data()};
    require(vksplat_session_read_measured_map_v1(handle, generation, &read), "mixed map readback");
    assert(uids == trainer.get_splat_uids() && groups == trainer.get_splat_group_ids());
    assert(std::equal(initial.begin(), initial.end(), uids.begin() + seeded.seed_splats));
    assert(std::equal(std::begin(predicted), std::end(predicted), uids.begin() + seeded.seed_splats + initial.size()));
    assert(std::equal(residual.begin(), residual.end(), uids.end() - residual.size()));
    const uint64_t selected[]{initial.front(), predicted[0], predicted[1], predicted[2], residual.front()};
    const auto checked = trainer.read_checked_geometry_permissions(map, selected, std::size(selected));
    const uint32_t expected_states[]{UINT32_MAX, 0, 3, 0, 1};
    const uint32_t expected_masks[]{0x3f, 0, 0x30, 0, 0x3f};
    for (size_t i = 0; i < checked.size(); ++i) {
        assert(checked[i].splat_state == expected_states[i] && checked[i].param_mask == expected_masks[i]);
        assert(checked[i].group_id == (i == 0 || i == 4 ? 3 : published.group_id));
    }
    const Adam before_adc(handle, generation, step);
    const auto next_uid = trainer.get_next_splat_uid();
    const float max_scale = initial_rows.scales[3] * 0.6f;
    const VkSplatAdcStepConfigV1 adc{generation, 0, .0001f, 0.0005f, max_scale, 2, 1, VKSPLAT_ADC_ENABLE_ALL};
    VkSplatAdcStepReceiptV1 adc_out{};
    require(vksplat_session_adc_step_v1(handle, &adc, &adc_out), "mixed split, prune and clamp ADC");
    assert(adc_out.generation_before == generation && adc_out.generation_after == ++generation);
    assert(adc_out.splits_applied == 1 && adc_out.pruned_measured == 1 && adc_out.rods_clamped > 0);
    assert(adc_out.protected_priors_untouched == 3 && adc_out.live_splats_after == n &&
           trainer.get_splat_uids().back() == next_uid);
    assert(vksplat_session_adc_step_v1(handle, &adc, &adc_out) == VKSPLAT_SESSION_STALE_GENERATION);
    assert(adc_out.generation_after == generation);

    std::vector<uint64_t> after_uids(n);
    std::vector<int32_t> after_groups(n);
    std::vector<float> after_xyz(3*n), after_sh(48*n), after_rotation(4*n), after_scale(4*n);
    const VkSplatMeasuredMapOutputV1 after_read{n, after_uids.data(), after_xyz.data(), after_sh.data(),
        after_rotation.data(), after_scale.data(), after_groups.data()};
    require(vksplat_session_read_measured_map_v1(handle, generation, &after_read), "ADC map readback");
    assert(!std::binary_search(after_uids.begin(), after_uids.end(), initial.front()));
    assert(after_uids.back() == next_uid && after_groups.back() == 3);
    const Adam after_adc(handle, generation, step);
    const auto same = [](const auto& a, size_t i, const auto& b, size_t j, size_t count) {
        return std::memcmp(a.data() + i, b.data() + j, count * sizeof(float)) == 0;
    };
    const auto sh_offset = [](size_t row, size_t band) {
        return ((row / SH_REORDER_SIZE * 12 + band) * SH_REORDER_SIZE + row % SH_REORDER_SIZE) * 4;
    };
    const auto check_adam_row = [&](const Adam& a, size_t old, const Adam& b, size_t now) {
        assert(same(a.xyz, 6*old, b.xyz, 6*now, 6));
        assert(same(a.rotations, 8*old, b.rotations, 8*now, 8));
        assert(same(a.scale_opacity, 8*old, b.scale_opacity, 8*now, 8));
        for (size_t band = 0; band < 12; ++band) {
            assert(same(a.sh_first, sh_offset(old, band), b.sh_first, sh_offset(now, band), 4));
            assert(same(a.sh_second, sh_offset(old, band), b.sh_second, sh_offset(now, band), 4));
        }
    };
    const auto prior_perms = trainer.read_checked_geometry_permissions(map, predicted, std::size(predicted));
    for (size_t i = 0; i < std::size(predicted); ++i) {
        const auto old = std::lower_bound(uids.begin(), uids.end(), predicted[i]) - uids.begin();
        const auto now = std::lower_bound(after_uids.begin(), after_uids.end(), predicted[i]) - after_uids.begin();
        assert(now == old - 1 && after_uids[now] == predicted[i] && after_groups[now] == published.group_id);
        assert(same(xyz, 3*old, after_xyz, 3*now, 3));
        assert(same(sh, 48*old, after_sh, 48*now, 48));
        assert(same(rotations, 4*old, after_rotation, 4*now, 4));
        assert(same(scale_opacity, 4*old, after_scale, 4*now, 4));
        check_adam_row(before_adc, old, after_adc, now);
        assert(prior_perms[i].group_id == published.group_id &&
               prior_perms[i].splat_state == expected_states[i + 1] &&
               prior_perms[i].param_mask == expected_masks[i + 1]);
    }

    // The real split child has zero Adam in every family.
    Adam zeros = after_adc;
    for (auto* values : {&zeros.xyz, &zeros.rotations, &zeros.scale_opacity, &zeros.sh_first, &zeros.sh_second})
        std::fill(values->begin(), values->end(), 0.0f);
    check_adam_row(zeros, n - 1, after_adc, n - 1);
    for (size_t row = 0; row < n; ++row) {
        if (after_groups[row] != 3)
            continue;
        std::array<float, 3> sizes{after_scale[4*row], after_scale[4*row + 1], after_scale[4*row + 2]};
        std::sort(sizes.begin(), sizes.end());
        assert(sizes[2] <= max_scale && sizes[2] <= 2 * sizes[1]);
    }

    const VkSplatUidPermissionRowV1 promoted_after_adc{predicted[2], published.group_id, 0, 0, 3, 0x30, 0};
    const VkSplatUidPermissionBatchV1 promote_after_adc{generation, &promoted_after_adc, 1, step};
    require(vksplat_session_set_uid_permissions_v1(handle, &promote_after_adc, &permissions),
            "promote shifted UID after ADC");
    assert(permissions.generation_after == ++generation);
    suppress(predicted[2]);
    admit(slot_count, false);
    const auto suffix = append_measured(Rows(1, seeded.world_to_normalized_row_major, .17f, .65f), slot_count);
    assert(suffix.front() == next_uid + 1);
    optimize(slot_count, false, true);

    // Phase 35 ABI 1.1 & 1.2 behavioural tests: commit_prior_opacity_v1 + compact_faded_priors_v1 + I1b refine.
    assert(vksplat_session_abi_minor_version() == 5);
    assert(vksplat_session_set_measured_splat_state_v1(handle, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE)
           == VKSPLAT_SESSION_BAD_STATE);
    {
        // Append a fresh 3-prior speculative group: [0]=unverified, [1]=verified, [2]=unverified.
        const Rows abi11_rows(3, seeded.world_to_normalized_row_major, 0.25f, 0.20f);
        const VkSplatSpeculativeAppendV1 abi11_spec{
            generation, 3, step, 0,
            abi11_rows.xyz.data(), abi11_rows.xyz.size(),
            abi11_rows.sh.data(), abi11_rows.sh.size(),
            abi11_rows.rotations.data(), abi11_rows.rotations.size(),
            abi11_rows.scales.data(), abi11_rows.scales.size(),
            abi11_rows.opacity.data(), abi11_rows.opacity.size(),
        };
        uint64_t abi11_priors[3]{};
        VkSplatSpeculativeAppendReceiptV1 abi11_pub{};
        require(vksplat_session_append_speculative_zero_step_v1(
                    handle, &abi11_spec, abi11_priors, 3, &abi11_pub),
                "append ABI 1.1 speculative group");
        assert(abi11_pub.generation_after > generation);
        generation = abi11_pub.generation_after;
        const VkSplatUidPermissionRowV1 abi11_prom{
            abi11_priors[1], abi11_pub.group_id, UINT32_MAX, 0, 3, 0x30, 0};
        const VkSplatUidPermissionBatchV1 abi11_prom_batch{generation, &abi11_prom, 1, step};
        require(vksplat_session_set_uid_permissions_v1(handle, &abi11_prom_batch, &permissions),
                "promote abi11_priors[1]");
        assert(permissions.generation_after == ++generation);

        const size_t n_cur = map.num_splats;
        auto run_commit = [&](const std::vector<VkSplatCommitOpacityRowV1>& rows,
                              uint64_t gen_arg, VkSplatCommitOpacityReceiptV1& rec) {
            const VkSplatCommitOpacityBatchV1 batch{gen_arg, step, rows.size(), rows.data()};
            return vksplat_session_commit_prior_opacity_v1(handle, &batch, &rec);
        };
        VkSplatCommitOpacityReceiptV1 crec{};
        // Boundary & refusal checks (Item 1 & Item 2).
        assert(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.0001f)}}, generation, crec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.95f)}}, generation, crec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        // Unverified prior (state 0 / unset) must be refused (Item 2).
        assert(run_commit({{abi11_priors[0], abi11_pub.group_id, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_BAD_STATE);
        // Suppressed prior must be refused.
        assert(run_commit({{predicted[2], published.group_id, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_BAD_STATE);
        // Measured UID must be refused (both with measured group and with speculative group).
        assert(run_commit({{residual.front(), 3, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_commit({{residual.front(), abi11_pub.group_id, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_BAD_STATE);
        // Duplicate UID must be refused.
        assert(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.90f)},
                           {abi11_priors[1], abi11_pub.group_id, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        // Stale generation must be refused.
        assert(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.90f)}}, generation - 1, crec)
               == VKSPLAT_SESSION_STALE_GENERATION);

        // Snapshot before valid commit.
        std::vector<uint64_t> pre_uids(n_cur);
        std::vector<int32_t> pre_groups(n_cur);
        std::vector<float> pre_xyz(3 * n_cur), pre_sh(48 * n_cur), pre_rot(4 * n_cur), pre_so(4 * n_cur);
        const VkSplatMeasuredMapOutputV1 pre_map{n_cur, pre_uids.data(), pre_xyz.data(), pre_sh.data(),
                                                 pre_rot.data(), pre_so.data(), pre_groups.data()};
        require(vksplat_session_read_measured_map_v1(handle, generation, &pre_map), "pre-commit map");
        const Adam pre_adam(handle, generation, step);

        // Upper-bound commit at 0.94 succeeds, then commit at 0.90 succeeds with >= 2 submissions.
        require(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.94f)}}, generation, crec),
                "commit opacity 0.94");
        assert(crec.applied_count == 1 && crec.queue_submissions >= 2 && crec.map_generation == generation);
        require(run_commit({{abi11_priors[1], abi11_pub.group_id, float_bits(0.90f)}}, generation, crec),
                "commit opacity 0.90");
        assert(crec.applied_count == 1 && crec.queue_submissions >= 2 && crec.map_generation == generation);

        // Verify opacity == 0.90, opacity Adam m/v == 0, every other slot unchanged.
        std::vector<uint64_t> post_uids(n_cur);
        std::vector<int32_t> post_groups(n_cur);
        std::vector<float> post_xyz(3 * n_cur), post_sh(48 * n_cur), post_rot(4 * n_cur), post_so(4 * n_cur);
        const VkSplatMeasuredMapOutputV1 post_map{n_cur, post_uids.data(), post_xyz.data(), post_sh.data(),
                                                  post_rot.data(), post_so.data(), post_groups.data()};
        require(vksplat_session_read_measured_map_v1(handle, generation, &post_map), "post-commit map");
        const Adam post_adam(handle, generation, step);
        const size_t p1_row = static_cast<size_t>(
            std::lower_bound(post_uids.begin(), post_uids.end(), abi11_priors[1]) - post_uids.begin());
        assert(p1_row < n_cur && post_uids[p1_row] == abi11_priors[1]);
        assert(float_bits(post_so[4 * p1_row + 3]) == float_bits(0.90f));
        assert(float_bits(post_adam.scale_opacity[8 * p1_row + 3]) == 0u);
        assert(float_bits(post_adam.scale_opacity[8 * p1_row + 7]) == 0u);
        // Every non-opacity scale/Adam slot on p1_row and every other row is bit-identical.
        assert(same(pre_so, 4 * p1_row, post_so, 4 * p1_row, 3));
        assert(same(pre_adam.xyz, 6 * p1_row, post_adam.xyz, 6 * p1_row, 6));
        assert(same(pre_adam.rotations, 8 * p1_row, post_adam.rotations, 8 * p1_row, 8));
        assert(same(pre_adam.scale_opacity, 8 * p1_row, post_adam.scale_opacity, 8 * p1_row, 3));
        assert(same(pre_adam.scale_opacity, 8 * p1_row + 4, post_adam.scale_opacity, 8 * p1_row + 4, 3));
        for (size_t band = 0; band < 12; ++band) {
            assert(same(pre_adam.sh_first, sh_offset(p1_row, band), post_adam.sh_first, sh_offset(p1_row, band), 4));
            assert(same(pre_adam.sh_second, sh_offset(p1_row, band), post_adam.sh_second, sh_offset(p1_row, band), 4));
        }
        for (size_t r = 0; r < n_cur; ++r) {
            if (r == p1_row)
                continue;
            assert(same(pre_so, 4 * r, post_so, 4 * r, 4));
            check_adam_row(pre_adam, r, post_adam, r);
        }

        // Compact faded priors (predicted[0..2] were all suppressed to 1e-4).
        const VkSplatCompactPriorsInputV1 cin{generation, step};
        VkSplatCompactPriorsReceiptV1 cout{};
        require(vksplat_session_compact_faded_priors_v1(handle, &cin, &cout), "compact faded priors");
        assert(cout.generation_before == generation && cout.generation_after == ++generation);
        assert(cout.live_splats_before == n_cur && cout.live_splats_after == n_cur - 3);
        assert(cout.compacted_prior_rows == 3);

        // Snapshot after compaction and verify EVERY surviving UID's params & Adam moments.
        const size_t n_after = cout.live_splats_after;
        std::vector<uint64_t> cmp_uids(n_after);
        std::vector<int32_t> cmp_groups(n_after);
        std::vector<float> cmp_xyz(3 * n_after), cmp_sh(48 * n_after), cmp_rot(4 * n_after), cmp_so(4 * n_after);
        const VkSplatMeasuredMapOutputV1 cmp_map{n_after, cmp_uids.data(), cmp_xyz.data(), cmp_sh.data(),
                                                 cmp_rot.data(), cmp_so.data(), cmp_groups.data()};
        require(vksplat_session_read_measured_map_v1(handle, generation, &cmp_map), "post-compact map");
        for (uint64_t p_uid : predicted)
            assert(!std::binary_search(cmp_uids.begin(), cmp_uids.end(), p_uid));
        const Adam cmp_adam(handle, generation, step);
        for (size_t old_r = 0; old_r < n_cur; ++old_r) {
            const uint64_t u = post_uids[old_r];
            if (u == predicted[0] || u == predicted[1] || u == predicted[2])
                continue;
            const auto it = std::lower_bound(cmp_uids.begin(), cmp_uids.end(), u);
            assert(it != cmp_uids.end() && *it == u);
            const size_t new_r = static_cast<size_t>(it - cmp_uids.begin());
            assert(cmp_groups[new_r] == post_groups[old_r]);
            assert(same(post_xyz, 3 * old_r, cmp_xyz, 3 * new_r, 3));
            assert(same(post_sh, 48 * old_r, cmp_sh, 48 * new_r, 48));
            assert(same(post_rot, 4 * old_r, cmp_rot, 4 * new_r, 4));
            assert(same(post_so, 4 * old_r, cmp_so, 4 * new_r, 4));
            check_adam_row(post_adam, old_r, cmp_adam, new_r);
        }

        // Post-compact C7b, permission, and commit calls on compacted UID return BAD_STATE.
        const VkSplatC7bTargetV1 compacted_target{generation, predicted[2], step, published.group_id};
        const VkSplatC7bEditV1 compacted_edit{compacted_target, float_bits(0.50f), 0};
        VkSplatC7bEditReceiptV1 c7b_rec{};
        assert(vksplat_session_apply_c7b_v1(handle, &compacted_edit, &c7b_rec) == VKSPLAT_SESSION_BAD_STATE);
        const VkSplatUidPermissionRowV1 compacted_perm{predicted[2], published.group_id, 0, 0, 3, 0x30, 0};
        const VkSplatUidPermissionBatchV1 compacted_perm_batch{generation, &compacted_perm, 1, step};
        assert(vksplat_session_set_uid_permissions_v1(handle, &compacted_perm_batch, &permissions)
               == VKSPLAT_SESSION_BAD_STATE);
        assert(run_commit({{predicted[2], published.group_id, float_bits(0.90f)}}, generation, crec)
               == VKSPLAT_SESSION_BAD_STATE);

        // No-op second compact leaves generation unchanged.
        const VkSplatCompactPriorsInputV1 cin2{generation, step};
        VkSplatCompactPriorsReceiptV1 cout2{};
        require(vksplat_session_compact_faded_priors_v1(handle, &cin2, &cout2), "compact no-op");
        assert(cout2.compacted_prior_rows == 0 && cout2.generation_after == generation);
        std::printf("PASS ABI 1.1 commit_opacity + compact_faded_priors (live %zu -> %zu)\n", n_cur, n_after);

        // Phase 35 ABI 1.2 (I1b) behavioural tests: set_committed_prior_refine_mask_v1 + sync_and_clamp.
        // Promote abi11_priors[2] as a second verified (0x30) prior NOT being refined (control).
        const VkSplatUidPermissionRowV1 abi11_prom2{
            abi11_priors[2], abi11_pub.group_id, UINT32_MAX, 0, 3, 0x30, 0};
        const VkSplatUidPermissionBatchV1 abi11_prom2_batch{generation, &abi11_prom2, 1, step};
        require(vksplat_session_set_uid_permissions_v1(handle, &abi11_prom2_batch, &permissions),
                "promote abi11_priors[2] control");
        assert(permissions.generation_after == ++generation);

        auto run_refine = [&](const std::vector<VkSplatRefinePriorMaskRowV1>& rows,
                              uint64_t gen_arg, VkSplatRefinePriorMaskReceiptV1& rec) {
            const VkSplatRefinePriorMaskBatchV1 batch{gen_arg, step, rows.size(), rows.data()};
            return vksplat_session_set_committed_prior_refine_mask_v1(handle, &batch, &rec);
        };
        VkSplatRefinePriorMaskReceiptV1 rrec{};
        // Refusals: unverified prior, compacted prior, measured UID, mask 0 / opacity bit 0x08 / 0x3f / 0x40, dup, stale.
        assert(run_refine({{abi11_priors[0], abi11_pub.group_id, 0x33}}, generation, rrec)
               == VKSPLAT_SESSION_BAD_STATE);
        assert(run_refine({{predicted[2], published.group_id, 0x33}}, generation, rrec)
               == VKSPLAT_SESSION_BAD_STATE);
        assert(run_refine({{residual.front(), 3, 0x33}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{residual.front(), abi11_pub.group_id, 0x33}}, generation, rrec)
               == VKSPLAT_SESSION_BAD_STATE);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x08}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x38}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x3f}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x40}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x33},
                           {abi11_priors[1], abi11_pub.group_id, 0x33}}, generation, rrec)
               == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x33}}, generation - 1, rrec)
               == VKSPLAT_SESSION_STALE_GENERATION);

        // Enable POS | SCALE | SH (0x33) on verified+committed abi11_priors[1].
        require(run_refine({{abi11_priors[1], abi11_pub.group_id, 0x33}}, generation, rrec),
                "ABI 1.2 refine mask 0x33");
        assert(rrec.generation_before == generation && rrec.generation_after == ++generation);
        assert(rrec.applied_count == 1 && rrec.queue_submissions >= 2);
        const auto rperms = trainer.read_checked_geometry_permissions(map, &abi11_priors[1], 1);
        assert(rperms.size() == 1 && rperms[0].splat_state == 3 && rperms[0].param_mask == 0x33);

        const size_t p0_row = static_cast<size_t>(
            std::lower_bound(cmp_uids.begin(), cmp_uids.end(), abi11_priors[0]) - cmp_uids.begin());
        const size_t p1_r = static_cast<size_t>(
            std::lower_bound(cmp_uids.begin(), cmp_uids.end(), abi11_priors[1]) - cmp_uids.begin());
        const size_t p2_r = static_cast<size_t>(
            std::lower_bound(cmp_uids.begin(), cmp_uids.end(), abi11_priors[2]) - cmp_uids.begin());
        assert(p0_row < n_after && p1_r < n_after && p2_r < n_after);

        // Verify POS & SCALE Adam moments were zeroed on abi11_priors[1].
        const Adam pre_ref_adam(handle, generation, step);
        for (int k = 0; k < 6; ++k)
            assert(float_bits(pre_ref_adam.xyz[6 * p1_r + k]) == 0u);
        for (int k = 0; k < 3; ++k) {
            assert(float_bits(pre_ref_adam.scale_opacity[8 * p1_r + k]) == 0u);
            assert(float_bits(pre_ref_adam.scale_opacity[8 * p1_r + 4 + k]) == 0u);
        }

        // Snapshot before optimizer steps, then run 3 mixed optimizer steps.
        std::vector<float> pre_ref_xyz(3 * n_after), pre_ref_sh(48 * n_after),
            pre_ref_rot(4 * n_after), pre_ref_so(4 * n_after);
        const VkSplatMeasuredMapOutputV1 pre_ref_map{
            n_after, cmp_uids.data(), pre_ref_xyz.data(), pre_ref_sh.data(),
            pre_ref_rot.data(), pre_ref_so.data(), cmp_groups.data()};
        require(vksplat_session_read_measured_map_v1(handle, generation, &pre_ref_map), "pre-ref map");

        VkSplatMixedOptimizeReceiptV1 ref_opt{};
        for (int k = 0; k < 3; ++k)
            ref_opt = optimize(slot_count, false, true);
        assert(ref_opt.executed_adam_ops > 0);
        const Adam post_ref_adam(handle, generation, step);
        // Unverified abi11_priors[0] must stay bit-exact zero delta.
        check_adam_row(pre_ref_adam, p0_row, post_ref_adam, p0_row);
        // Unrefined verified control abi11_priors[2] must keep bit-exact xyz & scale!
        std::vector<float> post_ref_xyz(3 * n_after), post_ref_sh(48 * n_after),
            post_ref_rot(4 * n_after), post_ref_so(4 * n_after);
        const VkSplatMeasuredMapOutputV1 post_ref_map{
            n_after, cmp_uids.data(), post_ref_xyz.data(), post_ref_sh.data(),
            post_ref_rot.data(), post_ref_so.data(), cmp_groups.data()};
        require(vksplat_session_read_measured_map_v1(handle, generation, &post_ref_map), "post-ref map");
        assert(same(pre_ref_xyz, 3 * p2_r, post_ref_xyz, 3 * p2_r, 3));
        assert(same(pre_ref_so, 4 * p2_r, post_ref_so, 4 * p2_r, 3));

        // Sync + trust-region clamp on abi11_priors[1] (unregistered abi11_priors[2] refused BAD_STATE).
        VkSplatPriorPoseSyncRowV1 bad_sync_row{};
        bad_sync_row.uid = abi11_priors[2];
        VkSplatPriorPoseSyncBatchV1 bad_sync_batch{generation, step, 0.05f, 1.5f, 1, &bad_sync_row};
        VkSplatPriorPoseSyncReceiptV1 sync_rec{};
        assert(vksplat_session_sync_and_clamp_refined_priors_v1(handle, &bad_sync_batch, &sync_rec)
               == VKSPLAT_SESSION_BAD_STATE);

        // Bit-exact dense-vs-sparse ShadowTransfer verification (unclamped readback vs post_ref_map).
        VkSplatPriorPoseSyncRowV1 sparse_check_row{};
        sparse_check_row.uid = abi11_priors[1];
        VkSplatPriorPoseSyncBatchV1 sparse_check_batch{generation, step, 0.0f, 0.0f, 1, &sparse_check_row};
        require(vksplat_session_sync_and_clamp_refined_priors_v1(handle, &sparse_check_batch, &sync_rec),
                "ABI 1.2 sparse readback bit-exact check");
        assert(sync_rec.synced_count == 1 && sync_rec.clamped_count == 0 && sync_rec.queue_submissions == 1);
        assert(std::memcmp(sparse_check_row.xyz_normalized, &post_ref_xyz[3 * p1_r], 3 * sizeof(float)) == 0);
        assert(std::memcmp(sparse_check_row.scales_normalized, &post_ref_so[4 * p1_r], 3 * sizeof(float)) == 0);
        assert(std::memcmp(sparse_check_row.rotations_wxyz, &post_ref_rot[4 * p1_r], 4 * sizeof(float)) == 0);

        VkSplatPriorPoseSyncRowV1 sync_row{};
        sync_row.uid = abi11_priors[1];
        VkSplatPriorPoseSyncBatchV1 sync_batch{generation, step, 0.05f, 1.5f, 1, &sync_row};
        require(vksplat_session_sync_and_clamp_refined_priors_v1(handle, &sync_batch, &sync_rec),
                "ABI 1.2 sync_and_clamp");
        assert(sync_rec.synced_count == 1 && sync_rec.queue_submissions >= 1);
        const float dx = sync_row.xyz_normalized[0] - pre_ref_xyz[3 * p1_r];
        const float dy = sync_row.xyz_normalized[1] - pre_ref_xyz[3 * p1_r + 1];
        const float dz = sync_row.xyz_normalized[2] - pre_ref_xyz[3 * p1_r + 2];
        assert(std::sqrt(dx * dx + dy * dy + dz * dz) <= 0.0501f);

        // Suppress & compact abi11_priors[1] -> registration & anchor erased (sync returns BAD_STATE).
        const VkSplatC7bTargetV1 p1_t{generation, abi11_priors[1], step, abi11_pub.group_id};
        VkSplatC7bOpacityReceiptV1 p1_op{};
        require(vksplat_session_read_c7b_opacity_v1(handle, &p1_t, &p1_op), "read p1 opacity");
        const VkSplatC7bEditV1 p1_ed{p1_t, p1_op.opacity_bits, 0};
        VkSplatC7bEditReceiptV1 p1_c7b{};
        require(vksplat_session_apply_c7b_v1(handle, &p1_ed, &p1_c7b), "suppress p1");
        const VkSplatCompactPriorsInputV1 cin3{generation, step};
        VkSplatCompactPriorsReceiptV1 cout3{};
        require(vksplat_session_compact_faded_priors_v1(handle, &cin3, &cout3), "compact p1");
        assert(cout3.compacted_prior_rows == 1 && cout3.generation_after == ++generation);
        sync_batch.expected_generation = generation;
        assert(vksplat_session_sync_and_clamp_refined_priors_v1(handle, &sync_batch, &sync_rec)
               == VKSPLAT_SESSION_BAD_STATE);

        std::printf("PASS ABI 1.2 I1b refine_mask=0x33 + sync_and_clamp + erase_on_compact (subs=%llu, executed_adam=%llu)\n",
            static_cast<unsigned long long>(rrec.queue_submissions),
            static_cast<unsigned long long>(ref_opt.executed_adam_ops));
    }
    std::printf("PASS ADC split=%llu prune=%llu clamp=%llu protected=%llu\n",
        static_cast<unsigned long long>(adc_out.splits_applied),
        static_cast<unsigned long long>(adc_out.pruned_measured),
        static_cast<unsigned long long>(adc_out.rods_clamped),
        static_cast<unsigned long long>(adc_out.protected_priors_untouched));
    std::printf("PASS mixed lifecycle: %llu train slots, %u optimizer cursors, "
                "%zu live UIDs, zero-verified dispatch %llu/%llu, verified Adam skips %llu\n",
        static_cast<unsigned long long>(slot_count), step, n,
        static_cast<unsigned long long>(zero_verified.dispatched_rows),
        static_cast<unsigned long long>(zero_verified.dense_rows),
        static_cast<unsigned long long>(partial_mask.skipped_adam_ops));
    // Release the primary session lease before opening isolated ABI 1.3 probe sessions.
    session.reset();

    // Phase 35 ABI 1.3 regression: measured_splat_state = legacy_uncertain(1) vs measured_free(5).
    // Verifies: (1) state 5 stamps splat_state==5 and gives full 1.0x opacity LR (~4x faster |dOpacity|
    // than state 1's 0.25x cautious LR) + ADC pruning eligibility; (2) default state 1 is deterministic
    // and bit-identical across runs.
    {
        auto run_state_probe = [&](uint32_t configured_state, bool call_setter) {
            auto s = open(argv[1]);
            VkSplatSession* h = s.get();
            uint32_t cur_state = 0;
            require(vksplat_session_get_measured_splat_state_v1(h, &cur_state), "get default measured state");
            assert(cur_state == VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN);
            if (call_setter) {
                require(vksplat_session_set_measured_splat_state_v1(h, configured_state), "set measured state");
                require(vksplat_session_get_measured_splat_state_v1(h, &cur_state), "get updated measured state");
                assert(cur_state == configured_state);
            }
            const VkSplatColmapBootstrapV1 bcfg{argv[2], static_cast<uint32_t>(std::strlen(argv[2])), 1, 16, 1, .05f, .5f};
            VkSplatColmapBootstrapReceiptV1 sd{};
            require(vksplat_session_bootstrap_colmap_v1(h, &bcfg, &sd), "bootstrap probe");
            VkSplatStreamingBootstrapReceiptV1 mt{};
            require(vksplat_session_mute_bootstrap_v1(h, sd.map_generation, sd.seed_splats, &mt), "mute probe");
            uint64_t g = mt.map_generation_after;
            uint32_t st = 0;
            constexpr uint32_t w = 64;
            const std::vector<uint8_t> rgba(4 * w * w, 230);
            const std::vector<uint16_t> depth(w * w, 2000);
            auto admit_slot = [&](uint64_t sl) {
                const auto id = "state-probe-" + std::to_string(sl);
                const VkSplatRgbdFrameV1 fr{id.c_str(), static_cast<uint32_t>(id.size()), 1.0 + sl,
                    g, sl, w, w, 45, 45, 32, 32,
                    {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
                    rgba.data(), rgba.size(), nullptr, 0};
                const VkSplatRgbdU16FrameV1 pk{fr, w, w, depth.data(), depth.size()};
                VkSplatRgbdU16ReceiptV1 ar{};
                require(vksplat_session_admit_rgbd_u16_v1(h, &pk, &ar), "admit probe");
                assert(ar.frame.train_slot == sl);
            };
            admit_slot(0);
            const Rows init_r(16, sd.world_to_normalized_row_major, 0.0f, 0.65f);
            std::vector<uint64_t> init_u(16);
            VkSplatMeasuredAppendReceiptV1 mrec{};
            const auto min0 = init_r.measured(g, 0);
            require(vksplat_session_append_measured_v1(h, &min0, init_u.data(), init_u.size(), &mrec), "append init probe");
            g = mrec.map_generation_after;
            const VkSplatTrainSlotDepthOptimizeV1 o0{{g, 0, st, 0}, 0.5f, 0.1f};
            VkSplatTrainSlotDepthOptimizeReceiptV1 o0r{};
            require(vksplat_session_optimize_train_slot_depth_v1(h, &o0, &o0r), "opt0 probe");
            st = o0r.step.optimizer_step;

            const Rows pr(2, sd.world_to_normalized_row_major, 0.15f, 0.35f);
            const VkSplatSpeculativeAppendV1 sp{g, 2, st, 0,
                pr.xyz.data(), pr.xyz.size(), pr.sh.data(), pr.sh.size(),
                pr.rotations.data(), pr.rotations.size(), pr.scales.data(), pr.scales.size(),
                pr.opacity.data(), pr.opacity.size()};
            uint64_t pu[2]{};
            VkSplatSpeculativeAppendReceiptV1 sp_rec{};
            require(vksplat_session_append_speculative_zero_step_v1(h, &sp, pu, 2, &sp_rec), "append spec probe");
            g = sp_rec.generation_after;
            const VkSplatUidPermissionBatchV1 act{g, nullptr, 0, st};
            VkSplatUidPermissionReceiptV1 prec{};
            require(vksplat_session_set_uid_permissions_v1(h, &act, &prec), "activate probe");
            g = prec.generation_after;

            // Append mixed-mode measured rows: 15 normal (0.50) + 1 low-opacity (0.004) for ADC prune check.
            admit_slot(1);
            Rows mix_r(16, sd.world_to_normalized_row_major, -0.05f, 0.50f);
            mix_r.opacity[15] = 0.004f;
            std::vector<uint64_t> mix_u(16);
            const auto min1 = mix_r.measured(g, 1);
            require(vksplat_session_append_measured_v1(h, &min1, mix_u.data(), mix_u.size(), &mrec), "append mixed probe");
            g = mrec.map_generation_after;
            const auto& st_vec = h->training.trainer.get_splat_states();
            const size_t base_row = h->training.buffers.num_splats - 16;
            for (size_t i = 0; i < 16; ++i)
                assert(st_vec[base_row + i] == configured_state);

            for (int k = 0; k < 3; ++k) {
                const VkSplatTrainSlotDepthOptimizeV1 oin{{g, 1, st, 0}, 0.5f, 0.1f};
                VkSplatMixedOptimizeReceiptV1 oout{};
                require(vksplat_session_optimize_mixed_train_slot_v1(h, &oin, &oout), "optimize probe");
                st = oout.depth.step.optimizer_step;
            }
            std::vector<std::array<float, 4>> so(h->training.buffers.num_splats);
            h->training.trainer.downloadDeviceSlice(
                h->training.buffers.scales_opacs.deviceBuffer, 0, so.data(),
                so.size() * sizeof(so[0]), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
            double mean_abs_dop = 0.0;
            std::vector<uint32_t> op_bits(15);
            for (size_t i = 0; i < 15; ++i) {
                mean_abs_dop += std::abs(static_cast<double>(so[base_row + i][3]) - 0.50);
                op_bits[i] = float_bits(so[base_row + i][3]);
            }
            mean_abs_dop /= 15.0;

            const VkSplatAdcStepConfigV1 acfg{g, 1.0f, 1.0f, 0.008f, 0.16f, 3.0f, 0, VKSPLAT_ADC_ENABLE_PRUNE};
            VkSplatAdcStepReceiptV1 aout{};
            require(vksplat_session_adc_step_v1(h, &acfg, &aout), "adc prune probe");
            assert(aout.pruned_measured >= 1);
            return std::make_pair(mean_abs_dop, op_bits);
        };
        const auto [dop_legacy_a, bits_legacy_a] = run_state_probe(VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN, false);
        const auto [dop_legacy_b, bits_legacy_b] = run_state_probe(VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN, true);
        const auto [dop_free, bits_free] = run_state_probe(VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE, true);
        assert(bits_legacy_a == bits_legacy_b);
        assert(dop_free > 2.0 * dop_legacy_a);
        (void)bits_free;
        std::printf("PASS ABI 1.3 measured_splat_state: default(1) bit-exact, state(5) |dOp|=%.5f > 2x state(1) |dOp|=%.5f\n",
            dop_free, dop_legacy_a);
    }

    // ABI 1.4: batched VERA apply bit-exact parity vs per-UID path + negative guards
    {
        assert(vksplat_session_abi_minor_version() == 5u);
        struct MapDump {
            std::vector<uint64_t> uids;
            std::vector<float> xyz, sh, rot, so;
            std::vector<int32_t> gids;
            std::vector<uint32_t> states, masks;
            std::vector<float> g_xyz, g_sh1, g_sh2, g_rot, g_so;
            std::vector<uint64_t> suppressed, geo_refined;
        };
        auto run_vera_seq = [&](bool batched) -> MapDump {
            auto s = open(argv[1]);
            auto* h = s.get();
            require(vksplat_session_set_measured_splat_state_v1(h, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE), "abi14 state");
            VkSplatColmapBootstrapReceiptV1 sd{};
            require(vksplat_session_bootstrap_colmap_v1(h, &seed, &sd), "abi14 bootstrap");
            VkSplatStreamingBootstrapReceiptV1 mt{};
            require(vksplat_session_mute_bootstrap_v1(h, sd.map_generation, sd.seed_splats, &mt), "abi14 mute");
            uint64_t g = mt.map_generation_after;
            uint32_t st = 0;

            constexpr uint32_t w = 64;
            std::vector<uint8_t> rgba(4 * w * w, 200);
            std::vector<uint16_t> depth(w * w, 2000);
            const std::string id = "abi14-frame-0";
            const VkSplatRgbdFrameV1 fr{id.c_str(), static_cast<uint32_t>(id.size()), 1.0,
                g, 0, w, w, 45, 45, 32, 32,
                {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, rgba.data(), rgba.size(), nullptr, 0};
            const VkSplatRgbdU16FrameV1 u16{fr, w, w, depth.data(), depth.size()};
            VkSplatRgbdU16ReceiptV1 urec{};
            require(vksplat_session_admit_rgbd_u16_v1(h, &u16, &urec), "abi14 admit");

            const Rows mr(16, sd.world_to_normalized_row_major, -0.1f, 0.50f);
            std::vector<uint64_t> mu(16);
            VkSplatMeasuredAppendReceiptV1 mrec{};
            const auto min = mr.measured(g, 0);
            require(vksplat_session_append_measured_v1(h, &min, mu.data(), mu.size(), &mrec), "abi14 append meas");
            g = mrec.map_generation_after;

            const size_t n_spec = 64;
            const Rows pr(n_spec, sd.world_to_normalized_row_major, 0.15f, 0.09f);
            std::vector<uint64_t> pu(n_spec);
            const VkSplatSpeculativeAppendV1 sp{g, n_spec, st, 0,
                pr.xyz.data(), pr.xyz.size(), pr.sh.data(), pr.sh.size(),
                pr.rotations.data(), pr.rotations.size(), pr.scales.data(), pr.scales.size(),
                pr.opacity.data(), pr.opacity.size()};
            VkSplatSpeculativeAppendReceiptV1 sp_rec{};
            require(vksplat_session_append_speculative_zero_step_v1(h, &sp, pu.data(), n_spec, &sp_rec), "abi14 append spec");
            g = sp_rec.generation_after;
            const int32_t grp = sp_rec.group_id;

            const VkSplatUidPermissionBatchV1 act{g, nullptr, 0, st};
            VkSplatUidPermissionReceiptV1 prec{};
            require(vksplat_session_set_uid_permissions_v1(h, &act, &prec), "abi14 activate");
            g = prec.generation_after;

            // Sequence:
            // Frame 1: suppress 0..31, promote+commit(0.90)+refine(0x33) 32..47
            // Frame 2: suppress 32..39 (post-verify retraction!) + suppress 48..55, promote+commit(0.90)+refine(0x33) 56..63
            const uint32_t op_init_bits = float_bits(0.09f);
            const uint32_t op_commit_bits = float_bits(0.90f);
            if (!batched) {
                for (size_t i = 0; i < 32; ++i) {
                    const VkSplatC7bEditV1 ed{{g, pu[i], st, grp}, op_init_bits, 0};
                    VkSplatC7bEditReceiptV1 er{};
                    require(vksplat_session_apply_c7b_v1(h, &ed, &er), "per-uid sup f1");
                }
                std::vector<VkSplatUidPermissionRowV1> prows;
                std::vector<VkSplatCommitOpacityRowV1> crows;
                std::vector<VkSplatRefinePriorMaskRowV1> rrows;
                for (size_t i = 32; i < 48; ++i) {
                    prows.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                    crows.push_back({pu[i], grp, op_commit_bits});
                    rrows.push_back({pu[i], grp, 0x33u});
                }
                const VkSplatUidPermissionBatchV1 pb{g, prows.data(), static_cast<uint32_t>(prows.size()), st};
                VkSplatUidPermissionReceiptV1 pbr{};
                require(vksplat_session_set_uid_permissions_v1(h, &pb, &pbr), "per-uid prom f1");
                g = pbr.generation_after;
                const VkSplatCommitOpacityBatchV1 cb{g, st, crows.size(), crows.data()};
                VkSplatCommitOpacityReceiptV1 cbr{};
                require(vksplat_session_commit_prior_opacity_v1(h, &cb, &cbr), "per-uid comm f1");
                const VkSplatRefinePriorMaskBatchV1 rb{g, st, rrows.size(), rrows.data()};
                VkSplatRefinePriorMaskReceiptV1 rbr{};
                require(vksplat_session_set_committed_prior_refine_mask_v1(h, &rb, &rbr), "per-uid ref f1");
                g = rbr.generation_after;

                // Frame 2
                for (size_t i = 32; i < 40; ++i) {
                    const VkSplatC7bEditV1 ed{{g, pu[i], st, grp}, op_commit_bits, 0};
                    VkSplatC7bEditReceiptV1 er{};
                    require(vksplat_session_apply_c7b_v1(h, &ed, &er), "per-uid sup verified f2");
                }
                for (size_t i = 48; i < 56; ++i) {
                    const VkSplatC7bEditV1 ed{{g, pu[i], st, grp}, op_init_bits, 0};
                    VkSplatC7bEditReceiptV1 er{};
                    require(vksplat_session_apply_c7b_v1(h, &ed, &er), "per-uid sup unv f2");
                }
                prows.clear(); crows.clear(); rrows.clear();
                for (size_t i = 56; i < 64; ++i) {
                    prows.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                    crows.push_back({pu[i], grp, op_commit_bits});
                    rrows.push_back({pu[i], grp, 0x33u});
                }
                const VkSplatUidPermissionBatchV1 pb2{g, prows.data(), static_cast<uint32_t>(prows.size()), st};
                require(vksplat_session_set_uid_permissions_v1(h, &pb2, &pbr), "per-uid prom f2");
                g = pbr.generation_after;
                const VkSplatCommitOpacityBatchV1 cb2{g, st, crows.size(), crows.data()};
                require(vksplat_session_commit_prior_opacity_v1(h, &cb2, &cbr), "per-uid comm f2");
                const VkSplatRefinePriorMaskBatchV1 rb2{g, st, rrows.size(), rrows.data()};
                require(vksplat_session_set_committed_prior_refine_mask_v1(h, &rb2, &rbr), "per-uid ref f2");
                g = rbr.generation_after;
            } else {
                // Negative guard: wrong opacity preimage under VERIFY_PREIMAGE fails closed without mutating!
                const VkSplatVeraSuppressRowV1 bad_sup{pu[0], grp, float_bits(0.50f)};
                const VkSplatVeraBatchInputV1 bad_in{g, st, 1, &bad_sup, 0, nullptr, 0, nullptr, 0, nullptr,
                    VKSPLAT_VERA_BATCH_FLAG_VERIFY_PREIMAGE, 0};
                VkSplatVeraBatchReceiptV1 bad_out{};
                assert(vksplat_session_apply_vera_batch_v1(h, &bad_in, &bad_out) == VKSPLAT_SESSION_BAD_STATE);

                // Negative guard: overlapping suppress + promote fails closed!
                const VkSplatVeraSuppressRowV1 ov_sup{pu[0], grp, op_init_bits};
                const VkSplatVeraPromoteRowV1 ov_prom{pu[0], grp, 0u, 0u, 3u, 0x30u, 0u};
                const VkSplatVeraBatchInputV1 ov_in{g, st, 1, &ov_sup, 1, &ov_prom, 0, nullptr, 0, nullptr, 0, 0};
                assert(vksplat_session_apply_vera_batch_v1(h, &ov_in, &bad_out) == VKSPLAT_SESSION_BAD_STATE);

                // Frame 1 in ONE submission!
                std::vector<VkSplatVeraSuppressRowV1> s1;
                std::vector<VkSplatVeraPromoteRowV1> p1;
                std::vector<VkSplatVeraCommitOpacityRowV1> c1;
                std::vector<VkSplatVeraRefineMaskRowV1> r1;
                for (size_t i = 0; i < 32; ++i) s1.push_back({pu[i], grp, op_init_bits});
                for (size_t i = 32; i < 48; ++i) {
                    p1.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                    c1.push_back({pu[i], grp, op_commit_bits});
                    r1.push_back({pu[i], grp, 0x33u});
                }
                const VkSplatVeraBatchInputV1 b1{g, st, s1.size(), s1.data(), p1.size(), p1.data(),
                    c1.size(), c1.data(), r1.size(), r1.data(), VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS, 0};
                VkSplatVeraBatchReceiptV1 rec1{};
                require(vksplat_session_apply_vera_batch_v1(h, &b1, &rec1), "batched f1");
                assert(rec1.queue_submissions == 1u);
                assert(rec1.fence_waits == 1u);
                assert(rec1.scatter_dispatches == 1u);
                assert(rec1.suppressed_count == 32u && rec1.promoted_count == 16u);
                assert(rec1.committed_opacity_count == 16u && rec1.refined_mask_count == 16u);
                g = rec1.generation_after;

                // Frame 2 in ONE submission!
                std::vector<VkSplatVeraSuppressRowV1> s2;
                std::vector<VkSplatVeraPromoteRowV1> p2;
                std::vector<VkSplatVeraCommitOpacityRowV1> c2;
                std::vector<VkSplatVeraRefineMaskRowV1> r2;
                for (size_t i = 32; i < 40; ++i) s2.push_back({pu[i], grp, op_commit_bits});
                for (size_t i = 48; i < 56; ++i) s2.push_back({pu[i], grp, op_init_bits});
                for (size_t i = 56; i < 64; ++i) {
                    p2.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                    c2.push_back({pu[i], grp, op_commit_bits});
                    r2.push_back({pu[i], grp, 0x33u});
                }
                const VkSplatVeraBatchInputV1 b2{g, st, s2.size(), s2.data(), p2.size(), p2.data(),
                    c2.size(), c2.data(), r2.size(), r2.data(), VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS, 0};
                VkSplatVeraBatchReceiptV1 rec2{};
                require(vksplat_session_apply_vera_batch_v1(h, &b2, &rec2), "batched f2");
                assert(rec2.queue_submissions == 1u);
                assert(rec2.fence_waits == 1u);
                assert(rec2.scatter_dispatches == 1u);
                g = rec2.generation_after;
            }

            // Dump full GPU map + Adam + device states + device masks + host sets!
            const size_t n = h->training.buffers.num_splats;
            MapDump d;
            d.uids.resize(n); d.xyz.resize(3 * n); d.sh.resize(48 * n); d.rot.resize(4 * n);
            d.so.resize(4 * n); d.gids.resize(n);
            const VkSplatMeasuredMapOutputV1 mo{n, d.uids.data(), d.xyz.data(), d.sh.data(),
                d.rot.data(), d.so.data(), d.gids.data()};
            require(vksplat_session_read_measured_map_v1(h, g, &mo), "abi14 read map");
            const Adam adam(h, g, st);
            d.g_xyz = adam.xyz; d.g_sh1 = adam.sh_first; d.g_sh2 = adam.sh_second;
            d.g_rot = adam.rotations; d.g_so = adam.scale_opacity;
            d.states.resize(n); d.masks.resize(n);
            h->training.trainer.downloadDeviceSlice(h->training.buffers.splat_state.deviceBuffer, 0,
                d.states.data(), n * sizeof(uint32_t), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
            h->training.trainer.downloadDeviceSlice(h->training.trainer.get_per_gaussian_param_masks_buffer(), 0,
                d.masks.data(), n * sizeof(uint32_t), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
            d.suppressed = h->suppressed_speculative_uids;
            d.geo_refined = h->geo_refined_prior_uids;
            return d;
        };
        const auto d_ref = run_vera_seq(false);
        const auto d_bat = run_vera_seq(true);
        assert(d_ref.uids == d_bat.uids);
        assert(d_ref.gids == d_bat.gids);
        assert(d_ref.states == d_bat.states);
        assert(d_ref.masks == d_bat.masks);
        assert(d_ref.suppressed == d_bat.suppressed);
        assert(d_ref.geo_refined == d_bat.geo_refined);
        assert(std::memcmp(d_ref.xyz.data(), d_bat.xyz.data(), d_ref.xyz.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.sh.data(), d_bat.sh.data(), d_ref.sh.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.rot.data(), d_bat.rot.data(), d_ref.rot.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.so.data(), d_bat.so.data(), d_ref.so.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.g_xyz.data(), d_bat.g_xyz.data(), d_ref.g_xyz.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.g_sh1.data(), d_bat.g_sh1.data(), d_ref.g_sh1.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.g_sh2.data(), d_bat.g_sh2.data(), d_ref.g_sh2.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.g_rot.data(), d_bat.g_rot.data(), d_ref.g_rot.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_ref.g_so.data(), d_bat.g_so.data(), d_ref.g_so.size() * sizeof(float)) == 0);
        std::printf("PASS ABI 1.4 apply_vera_batch_v1: bit-exact params/Adam/states/masks/UIDs (1 submit/frame)\n");
    }

    // ---- ABI 1.5 (W14) per-splat provenance counters, bit-exactness, compaction, heldout isolation, ADC lineage ----
    {
        assert(vksplat_session_abi_minor_version() >= 5u);
        struct ProvDump {
            std::vector<uint64_t> uids;
            std::vector<float> xyz, sh, rot, so;
            std::vector<int32_t> gids;
            std::vector<float> g_xyz, g_sh1, g_sh2, g_rot, g_so;
            std::vector<uint32_t> vis, opt;
            size_t gpu_alloc_bytes = 0;
        };
        auto run_prov_seq = [&](bool enable_prov) -> ProvDump {
            auto s = open(argv[1]);
            auto* h = s.get();
            uint32_t en_before = 99u;
            require(vksplat_session_get_provenance_counters_enabled_v1(h, &en_before), "get prov default");
            assert(en_before == 0u);
            require(vksplat_session_set_provenance_counters_v1(h, enable_prov ? 1u : 0u), "set prov");
            require(vksplat_session_get_provenance_counters_enabled_v1(h, &en_before), "get prov after");
            assert(en_before == (enable_prov ? 1u : 0u));

            uint64_t g = 1;
            VkSplatColmapBootstrapReceiptV1 br{};
            require(vksplat_session_bootstrap_colmap_v1(h, &seed, &br), "abi15 boot");
            g = br.map_generation;
            VkSplatStreamingBootstrapReceiptV1 mr{};
            require(vksplat_session_mute_bootstrap_v1(h, g, seed.expected_seed_splats, &mr), "abi15 mute");
            g = mr.map_generation_after;

            const uint32_t W = 64, H = 48;
            std::vector<uint8_t> rgba(W * H * 4, 180u);
            std::vector<uint16_t> depth(W * H, 2000u);
            float c2w[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            VkSplatRgbdU16FrameV1 f{};
            f.frame.source_id = "f0"; f.frame.source_id_bytes = 2; f.frame.timestamp_s = 0.0;
            f.frame.expected_generation = g; f.frame.expected_train_slot = 0;
            f.frame.width = W; f.frame.height = H; f.frame.fx = 50.f; f.frame.fy = 50.f; f.frame.cx = 32.f; f.frame.cy = 24.f;
            std::memcpy(f.frame.c2w_row_major, c2w, sizeof(c2w));
            f.frame.rgba = rgba.data(); f.frame.rgba_bytes = rgba.size();
            f.depth_width = W; f.depth_height = H; f.depth_mm = depth.data(); f.depth_values = depth.size();
            VkSplatRgbdU16ReceiptV1 fr{};
            require(vksplat_session_admit_rgbd_u16_v1(h, &f, &fr), "abi15 admit");
            g = fr.frame.map_generation_after;

            // Append 64 measured splats in frustum + 16 behind camera (culled)
            const size_t n_m = 80;
            std::vector<float> m_xyz(3 * n_m), m_sh(48 * n_m, 0.2f), m_rot(4 * n_m, 0.f), m_sc(3 * n_m, 0.04f), m_op(n_m, 0.7f);
            for (size_t i = 0; i < n_m; ++i) {
                const float x = -0.35f + 0.01f * float(i % 64);
                const float y = -0.25f + 0.01f * float(i / 8);
                const float z = (i < 64) ? 2.0f : -2.0f;  // last 16 behind camera -> culled
                for (size_t a = 0; a < 3; ++a) {
                    const float* row = br.world_to_normalized_row_major + a * 4;
                    m_xyz[3 * i + a] = row[0] * x + row[1] * y + row[2] * z + row[3];
                }
                m_rot[4 * i] = 1.f;
            }
            std::vector<uint64_t> m_uids(n_m);
            VkSplatMeasuredAppendV1 ma{g, 0, n_m, m_xyz.data(), m_xyz.size(), m_sh.data(), m_sh.size(),
                m_rot.data(), m_rot.size(), m_sc.data(), m_sc.size(), m_op.data(), m_op.size()};
            VkSplatMeasuredAppendReceiptV1 mar{};
            require(vksplat_session_append_measured_v1(h, &ma, m_uids.data(), m_uids.size(), &mar), "abi15 append measured");
            g = mar.map_generation_after;

            // Append 32 speculative prior splats in frustum (frozen: pg_mask == 0)
            const size_t n_p = 32;
            std::vector<float> p_xyz(3 * n_p), p_sh(48 * n_p, 0.1f), p_rot(4 * n_p, 0.f), p_sc(3 * n_p, 0.04f), p_op(n_p, 0.25f);
            for (size_t i = 0; i < n_p; ++i) {
                const float x = -0.20f + 0.012f * float(i);
                const float y = 0.10f;
                const float z = 2.1f;
                for (size_t a = 0; a < 3; ++a) {
                    const float* row = br.world_to_normalized_row_major + a * 4;
                    p_xyz[3 * i + a] = row[0] * x + row[1] * y + row[2] * z + row[3];
                }
                p_rot[4 * i] = 1.f;
            }
            std::vector<uint64_t> p_uids(n_p);
            VkSplatSpeculativeAppendV1 sa{g, n_p, 0, 0, p_xyz.data(), p_xyz.size(), p_sh.data(), p_sh.size(),
                p_rot.data(), p_rot.size(), p_sc.data(), p_sc.size(), p_op.data(), p_op.size()};
            VkSplatSpeculativeAppendReceiptV1 sar{};
            require(vksplat_session_append_speculative_zero_step_v1(h, &sa, p_uids.data(), p_uids.size(), &sar), "abi15 append prior");
            g = sar.generation_after;

            // Activate mixed permissions (priors frozen, measured active)
            VkSplatUidPermissionBatchV1 pb{g, nullptr, 0, 0};
            VkSplatUidPermissionReceiptV1 pr{};
            require(vksplat_session_set_uid_permissions_v1(h, &pb, &pr), "abi15 activate mixed");
            g = pr.generation_after;

            // Run 3 mixed optimizer steps
            uint32_t st = 0;
            for (int k = 0; k < 3; ++k) {
                VkSplatTrainSlotDepthOptimizeV1 opt{{g, 0, st, VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT}, 1.0f, 0.05f};
                VkSplatMixedOptimizeReceiptV1 orec{};
                require(vksplat_session_optimize_mixed_train_slot_v1(h, &opt, &orec), "abi15 opt");
                st = orec.depth.step.optimizer_step;
            }

            // Read counters before held-out render
            const size_t n_before = h->training.buffers.num_splats;
            std::vector<uint64_t> cu_before(n_before);
            std::vector<uint32_t> vis_before(n_before), opt_before(n_before);
            VkSplatProvenanceCountersOutputV1 cout_b{n_before, cu_before.data(), vis_before.data(), opt_before.data()};
            require(vksplat_session_read_provenance_counters_v1(h, g, &cout_b), "abi15 read before render");

            // Run a held-out calibrated camera render — MUST NOT increment provenance counters!
            VkSplatCalibratedCameraRenderV1 cam{g, W, H, 50.f, 50.f, 32.f, 24.f, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
            std::vector<float> r_rgb(W * H * 3), r_de(W * H), r_df(W * H), r_al(W * H);
            VkSplatMeasuredRenderOutputV1 rout{W * H, r_rgb.data(), r_de.data(), r_df.data(), r_al.data()};
            VkSplatMeasuredRenderReceiptV1 rrec{};
            require(vksplat_session_render_calibrated_camera_v1(h, &cam, &rout, &rrec), "abi15 heldout render");

            std::vector<uint64_t> cu_after_r(n_before);
            std::vector<uint32_t> vis_after_r(n_before), opt_after_r(n_before);
            VkSplatProvenanceCountersOutputV1 cout_r{n_before, cu_after_r.data(), vis_after_r.data(), opt_after_r.data()};
            require(vksplat_session_read_provenance_counters_v1(h, g, &cout_r), "abi15 read after render");
            assert(cu_before == cu_after_r && vis_before == vis_after_r && opt_before == opt_after_r);

            if (enable_prov) {
                // In-frustum measured splats: vis == 3, opt > 0; behind-camera measured splats: vis == 0, opt == 0;
                // frozen unverified priors in frustum: vis == 3, opt == 0!
                size_t in_frustum_measured_ok = 0, culled_measured_zero = 0, frozen_prior_ok = 0;
                for (size_t i = 0; i < n_before; ++i) {
                    const uint64_t u = cu_before[i];
                    if (u >= m_uids[0] && u <= m_uids[63]) {
                        assert(vis_before[i] == 3u);
                        if (opt_before[i] > 0u) ++in_frustum_measured_ok;
                    } else if (u >= m_uids[64] && u <= m_uids[79]) {
                        assert(vis_before[i] == 0u && opt_before[i] == 0u);
                        ++culled_measured_zero;
                    } else if (u >= p_uids[0] && u <= p_uids[n_p - 1]) {
                        assert(vis_before[i] == 3u && opt_before[i] == 0u);
                        ++frozen_prior_ok;
                    }
                }
                assert(in_frustum_measured_ok > 0u);
                assert(culled_measured_zero == 16u);
                assert(frozen_prior_ok == n_p);
            } else {
                for (size_t i = 0; i < n_before; ++i) {
                    assert(vis_before[i] == 0u && opt_before[i] == 0u);
                }
            }

            // Suppress first 8 priors and compact faded priors -> verify surviving counters stay attached to UIDs!
            std::vector<VkSplatVeraSuppressRowV1> sup_rows;
            for (size_t i = 0; i < 8; ++i) sup_rows.push_back({p_uids[i], sar.group_id, 0u});
            VkSplatVeraBatchInputV1 vb{g, st, sup_rows.size(), sup_rows.data(), 0, nullptr, 0, nullptr, 0, nullptr, 0, 0};
            VkSplatVeraBatchReceiptV1 vbr{};
            require(vksplat_session_apply_vera_batch_v1(h, &vb, &vbr), "abi15 suppress");
            VkSplatCompactPriorsInputV1 ci{g, st};
            VkSplatCompactPriorsReceiptV1 cr{};
            require(vksplat_session_compact_faded_priors_v1(h, &ci, &cr), "abi15 compact");
            assert(cr.compacted_prior_rows == 8u);
            g = cr.generation_after;

            // Verify survivor counters after compaction
            const size_t n_after_c = h->training.buffers.num_splats;
            std::vector<uint64_t> cu_c(n_after_c);
            std::vector<uint32_t> vis_c(n_after_c), opt_c(n_after_c);
            VkSplatProvenanceCountersOutputV1 cout_c{n_after_c, cu_c.data(), vis_c.data(), opt_c.data()};
            require(vksplat_session_read_provenance_counters_v1(h, g, &cout_c), "abi15 read after compact");
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> before_map;
            for (size_t i = 0; i < n_before; ++i) before_map[cu_before[i]] = {vis_before[i], opt_before[i]};
            for (size_t i = 0; i < n_after_c; ++i) {
                const auto it = before_map.find(cu_c[i]);
                assert(it != before_map.end());
                assert(vis_c[i] == it->second.first && opt_c[i] == it->second.second);
            }

            // Run one more opt step so ADC gradients are valid at current generation, then run ADC split!
            {
                VkSplatTrainSlotDepthOptimizeV1 opt{{g, 0, st, VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT}, 1.0f, 0.05f};
                VkSplatMixedOptimizeReceiptV1 orec{};
                require(vksplat_session_optimize_mixed_train_slot_v1(h, &opt, &orec), "abi15 opt pre-adc");
                st = orec.depth.step.optimizer_step;
            }
            VkSplatAdcStepConfigV1 adc_cfg{g, 0.0f, 0.001f, 0.0f, 10.0f, 100.0f, 4u, VKSPLAT_ADC_ENABLE_SPLIT};
            VkSplatAdcStepReceiptV1 adc_rec{};
            require(vksplat_session_adc_step_v1(h, &adc_cfg, &adc_rec), "abi15 adc split");
            assert(adc_rec.splits_applied > 0u);
            g = adc_rec.generation_after;

            uint64_t lin_n = 0;
            require(vksplat_session_read_last_adc_lineage_v1(h, g, nullptr, 0, &lin_n), "abi15 lineage size");
            assert(lin_n == adc_rec.splits_applied);
            std::vector<VkSplatSplitLineagePairV1> lin(lin_n);
            uint64_t lin_got = 0;
            require(vksplat_session_read_last_adc_lineage_v1(h, g, lin.data(), lin.size(), &lin_got), "abi15 lineage read");
            assert(lin_got == lin_n);

            // Verify newly split children start at counter (0, 0) and have valid measured parents!
            const size_t n_final = h->training.buffers.num_splats;
            ProvDump d;
            d.uids.resize(n_final); d.xyz.resize(3 * n_final); d.sh.resize(48 * n_final);
            d.rot.resize(4 * n_final); d.so.resize(4 * n_final); d.gids.resize(n_final);
            VkSplatMeasuredMapOutputV1 mo{n_final, d.uids.data(), d.xyz.data(), d.sh.data(),
                d.rot.data(), d.so.data(), d.gids.data()};
            require(vksplat_session_read_measured_map_v1(h, g, &mo), "abi15 read map");
            d.vis.resize(n_final); d.opt.resize(n_final);
            std::vector<uint64_t> cu_f(n_final);
            VkSplatProvenanceCountersOutputV1 cout_f{n_final, cu_f.data(), d.vis.data(), d.opt.data()};
            require(vksplat_session_read_provenance_counters_v1(h, g, &cout_f), "abi15 read final counters");
            assert(cu_f == d.uids);
            for (const auto& pair : lin) {
                assert(pair.parent_uid != 0u && pair.child_uid > pair.parent_uid);
                auto it = std::lower_bound(d.uids.begin(), d.uids.end(), pair.child_uid);
                assert(it != d.uids.end() && *it == pair.child_uid);
                const size_t idx = static_cast<size_t>(it - d.uids.begin());
                assert(d.vis[idx] == 0u && d.opt[idx] == 0u);
            }
            const Adam adam(h, g, st);
            d.g_xyz = adam.xyz; d.g_sh1 = adam.sh_first; d.g_sh2 = adam.sh_second;
            d.g_rot = adam.rotations; d.g_so = adam.scale_opacity;
            d.gpu_alloc_bytes = h->training.buffers.getTotalAllocSize();
            return d;
        };

        const auto d_off = run_prov_seq(false);
        const auto d_on = run_prov_seq(true);
        assert(d_off.uids == d_on.uids);
        assert(d_off.gids == d_on.gids);
        assert(std::memcmp(d_off.xyz.data(), d_on.xyz.data(), d_off.xyz.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.sh.data(), d_on.sh.data(), d_off.sh.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.rot.data(), d_on.rot.data(), d_off.rot.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.so.data(), d_on.so.data(), d_off.so.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.g_xyz.data(), d_on.g_xyz.data(), d_off.g_xyz.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.g_sh1.data(), d_on.g_sh1.data(), d_off.g_sh1.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.g_sh2.data(), d_on.g_sh2.data(), d_off.g_sh2.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.g_rot.data(), d_on.g_rot.data(), d_off.g_rot.size() * sizeof(float)) == 0);
        assert(std::memcmp(d_off.g_so.data(), d_on.g_so.data(), d_off.g_so.size() * sizeof(float)) == 0);
        std::printf("PASS ABI 1.5 provenance counters: bit-exact map/Adam, heldout-isolated, compaction-safe, ADC lineage verified\n");
    }
}
