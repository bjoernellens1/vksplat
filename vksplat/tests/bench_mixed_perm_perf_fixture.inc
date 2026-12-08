#undef NDEBUG

// Release GPU profiling micro-benchmark for mixed-permission optimization at ~200k splats.
// Measures uninstrumented wall-clock ms/step and per-stage Vulkan GPU timestamps
// (projection, tile/sort, forward raster, backward raster, fused backward+Adam optimizer,
// and host/sync overhead) across 0% (measured-only ctrl), ~0% mixed, 2%, 30%, and 60% frozen splats.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

void require_ok(VkSplatSessionStatus status, const char* op) {
    if (status != VKSPLAT_SESSION_OK) {
        std::fprintf(stderr, "[bench_mixed_perm_perf] %s failed with status %d\n", op, status);
        std::abort();
    }
}

std::unique_ptr<VkSplatSession, decltype(&vksplat_session_destroy)> open_session(
    const std::filesystem::path& shader_dir
) {
    std::vector<std::vector<uint32_t>> words;
    std::vector<VkSplatSpirvV1> roles;
    for (uint32_t i = 0; const char* role = vksplat_session_shader_name_v1(i); ++i) {
        const std::string name(role);
        const auto relative = name.find('/') == std::string::npos ? "generated/" + name : name;
        std::ifstream input(shader_dir / (relative + ".spv"), std::ios::binary | std::ios::ate);
        const auto size = input.tellg();
        assert(size > 0 && size % 4 == 0);
        auto& binary = words.emplace_back(static_cast<size_t>(size) / 4);
        input.seekg(0);
        assert(input.read(reinterpret_cast<char*>(binary.data()), size));
        roles.push_back({role, binary.data(), static_cast<uint32_t>(binary.size())});
    }
    VkSplatSession* session = nullptr;
    require_ok(vksplat_session_create_vulkan_v1(0, roles.data(), roles.size(), &session), "create_vulkan");
    return {session, vksplat_session_destroy};
}

struct SyntheticCloud {
    std::vector<float> xyz;
    std::vector<float> sh;
    std::vector<float> rotations;
    std::vector<float> scales;
    std::vector<float> opacity;

    static SyntheticCloud generate(size_t n, const float* w2n, uint64_t seed) {
        SyntheticCloud c;
        c.xyz.resize(3 * n);
        c.sh.assign(48 * n, 0.0f);
        c.rotations.assign(4 * n, 0.0f);
        c.scales.resize(3 * n);
        c.opacity.assign(n, 0.65f);

        const float scale_norm = std::hypot(w2n[0], w2n[1], w2n[2]);
        const float s_val = scale_norm * 0.025f;

        uint64_t state = seed;
        const auto next_u32 = [&]() -> uint32_t {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<uint32_t>(state >> 32);
        };
        const auto next_f = [&]() -> float {
            return static_cast<float>(next_u32() & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };

        // Distribute splats across a room frustum (x in [-2.6, 2.6], y in [-1.9, 1.9], z in [1.0, 5.2])
        // so tile intersections and backward depth/RGB density match real 640x480 indoor scenes.
        for (size_t i = 0; i < n; ++i) {
            const float x = -2.6f + 5.2f * next_f();
            const float y = -1.9f + 3.8f * next_f();
            const float z = 1.0f + 4.2f * next_f();
            for (size_t a = 0; a < 3; ++a) {
                const float* row = w2n + a * 4;
                c.xyz[3 * i + a] = row[0] * x + row[1] * y + row[2] * z + row[3];
            }
            c.sh[48 * i + 0] = -0.5f + 1.0f * next_f();
            c.sh[48 * i + 1] = -0.5f + 1.0f * next_f();
            c.sh[48 * i + 2] = -0.5f + 1.0f * next_f();
            c.rotations[4 * i + 0] = 1.0f;
            c.scales[3 * i + 0] = s_val;
            c.scales[3 * i + 1] = s_val;
            c.scales[3 * i + 2] = s_val;
        }
        return c;
    }

    SyntheticCloud slice(size_t begin, size_t count) const {
        SyntheticCloud out;
        out.xyz.assign(xyz.begin() + 3 * begin, xyz.begin() + 3 * (begin + count));
        out.sh.assign(sh.begin() + 48 * begin, sh.begin() + 48 * (begin + count));
        out.rotations.assign(rotations.begin() + 4 * begin, rotations.begin() + 4 * (begin + count));
        out.scales.assign(scales.begin() + 3 * begin, scales.begin() + 3 * (begin + count));
        out.opacity.assign(opacity.begin() + begin, opacity.begin() + (begin + count));
        return out;
    }
};

struct BenchStats {
    std::string name;
    bool is_mixed = false;
    size_t total_splats = 0;
    size_t frozen_splats = 0;
    size_t active_splats = 0;
    double wall_ms_unprof_mean = 0.0;
    double wall_ms_unprof_median = 0.0;
    double proj_ms = 0.0;
    double tile_ms = 0.0;
    double fwd_ms = 0.0;
    double ssim_ms = 0.0;
    double bwd_ms = 0.0;
    double opt_ms = 0.0;
    double gpu_sum_ms = 0.0;
    double host_sync_overhead_ms = 0.0;
    double fence_waits_per_step = 0.0;
    double submissions_per_step = 0.0;
    uint64_t tile_intersections = 0;
    uint64_t skipped_adam_ops = 0;
    uint64_t executed_adam_ops = 0;
    float last_loss = 0.0f;
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

BenchStats run_case(
    const std::filesystem::path& shader_dir,
    const std::string& seed_dir,
    const std::string& name,
    bool mixed_mode,
    size_t total_target_splats,
    size_t frozen_speculative_splats,
    bool verify_one_spec_if_zero_frozen,
    int warmup_steps,
    int timed_steps
) {
    auto session = open_session(shader_dir);
    auto* handle = session.get();
    auto& trainer = handle->training.trainer;

    if (mixed_mode) {
        require_ok(vksplat_session_set_measured_splat_state_v1(handle, 5u), "set_measured_splat_state=5");
    }

    const VkSplatColmapBootstrapV1 seed{
        seed_dir.c_str(), static_cast<uint32_t>(seed_dir.size()), 1, 16, 1.0f, 0.05f, 0.5f
    };
    VkSplatColmapBootstrapReceiptV1 seeded{};
    require_ok(vksplat_session_bootstrap_colmap_v1(handle, &seed, &seeded), "bootstrap");

    VkSplatStreamingBootstrapReceiptV1 muted{};
    require_ok(vksplat_session_mute_bootstrap_v1(handle, seeded.map_generation, seeded.seed_splats, &muted), "mute");
    uint64_t generation = muted.map_generation_after;
    uint32_t step = 0;

    // Admit 2 realistic 640x480 RGB-D frames (matching ScanNet++ spec_240.json)
    constexpr uint32_t W = 640;
    constexpr uint32_t H = 480;
    std::vector<uint8_t> rgba(4 * W * H);
    std::vector<uint16_t> depth(W * H);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            rgba[4 * idx + 0] = static_cast<uint8_t>((x * 255u) / W);
            rgba[4 * idx + 1] = static_cast<uint8_t>((y * 255u) / H);
            rgba[4 * idx + 2] = static_cast<uint8_t>(((x + y) * 127u) / (W + H));
            rgba[4 * idx + 3] = 255u;
            depth[idx] = static_cast<uint16_t>(2200u + ((x + y) % 1200u));
        }
    }
    for (uint64_t slot = 0; slot < 2; ++slot) {
        const std::string id = "bench-frame-" + std::to_string(slot);
        const float tx = (slot == 0) ? 0.0f : 0.15f;
        const VkSplatRgbdFrameV1 frame{
            id.c_str(), static_cast<uint32_t>(id.size()), 1.0 + static_cast<double>(slot),
            generation, slot, W, H, 520.0f, 520.0f, 320.0f, 240.0f,
            {1, 0, 0, tx,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1},
            rgba.data(), rgba.size(), nullptr, 0
        };
        const VkSplatRgbdU16FrameV1 packed{frame, W, H, depth.data(), depth.size()};
        VkSplatRgbdU16ReceiptV1 accepted{};
        require_ok(vksplat_session_admit_rgbd_u16_v1(handle, &packed, &accepted), "admit_rgbd_u16");
        generation = accepted.frame.map_generation_after;
    }

    assert(total_target_splats > seeded.seed_splats + frozen_speculative_splats + 16);
    const size_t non_seed = total_target_splats - seeded.seed_splats;
    const auto cloud = SyntheticCloud::generate(non_seed, seeded.world_to_normalized_row_major, 0xC0FFEE42ULL);

    const size_t spec_count = mixed_mode
        ? (frozen_speculative_splats > 0 ? frozen_speculative_splats : (verify_one_spec_if_zero_frozen ? 16 : 0))
        : 0;
    const size_t meas_count = non_seed - spec_count;

    // Append measured splats on the latest admitted slot (slot 1)
    {
        const auto m = cloud.slice(0, meas_count);
        const VkSplatMeasuredAppendV1 in{
            generation, 1, meas_count,
            m.xyz.data(), m.xyz.size(), m.sh.data(), m.sh.size(),
            m.rotations.data(), m.rotations.size(), m.scales.data(), m.scales.size(),
            m.opacity.data(), m.opacity.size()
        };
        std::vector<uint64_t> uids(meas_count);
        VkSplatMeasuredAppendReceiptV1 out{};
        require_ok(vksplat_session_append_measured_v1(handle, &in, uids.data(), uids.size(), &out), "append_measured");
        generation = out.map_generation_after;
    }

    if (mixed_mode) {
        const auto s = cloud.slice(meas_count, spec_count);
        const VkSplatSpeculativeAppendV1 in{
            generation, spec_count, step, 0,
            s.xyz.data(), s.xyz.size(), s.sh.data(), s.sh.size(),
            s.rotations.data(), s.rotations.size(), s.scales.data(), s.scales.size(),
            s.opacity.data(), s.opacity.size()
        };
        std::vector<uint64_t> spec_uids(spec_count);
        VkSplatSpeculativeAppendReceiptV1 out{};
        require_ok(vksplat_session_append_speculative_zero_step_v1(handle, &in, spec_uids.data(), spec_uids.size(), &out),
                   "append_speculative");
        generation = out.generation_after;

        // Install mixed permissions:
        // activate_only (row_count == 0) automatically freezes all speculative splats (state=0, mask=0)
        // and leaves all measured splats trainable (state=5, mask=0x3F).
        // For the 0% extra-frozen case, promote the 16 spec splats to verified (state=3, mask=0x30)
        // so only the 16 muted seed splats have mask=0.
        std::vector<VkSplatUidPermissionRowV1> rows;
        if (frozen_speculative_splats == 0 && verify_one_spec_if_zero_frozen) {
            rows.reserve(spec_count);
            for (size_t i = 0; i < spec_count; ++i) {
                rows.push_back({spec_uids[i], out.group_id, UINT32_MAX, 0x3Fu, 3u, 0x30u, 0u});
            }
        }
        const VkSplatUidPermissionBatchV1 pbatch{
            generation,
            rows.empty() ? nullptr : rows.data(),
            static_cast<uint32_t>(rows.size()),
            step
        };
        VkSplatUidPermissionReceiptV1 preceipt{};
        require_ok(vksplat_session_set_uid_permissions_v1(handle, &pbatch, &preceipt), "set_uid_permissions");
        generation = preceipt.generation_after;
    }

    BenchStats st;
    st.name = name;
    st.is_mixed = mixed_mode;
    st.total_splats = handle->training.buffers.num_splats;
    st.frozen_splats = mixed_mode
        ? (seeded.seed_splats + frozen_speculative_splats)
        : 0;
    st.active_splats = st.total_splats - st.frozen_splats;

    auto run_one_step = [&](uint64_t slot, uint64_t& out_subs, uint64_t& out_isects,
                            uint64_t& out_skip_adam, uint64_t& out_exec_adam, float& out_loss) {
        const VkSplatTrainSlotDepthOptimizeV1 in{{generation, slot, step, 0}, 1.0f, 0.05f};
        if (mixed_mode) {
            VkSplatMixedOptimizeReceiptV1 rec{};
            require_ok(vksplat_session_optimize_mixed_train_slot_v1(handle, &in, &rec), "optimize_mixed");
            step = rec.depth.step.optimizer_step;
            out_subs = rec.depth.step.queue_submissions;
            out_isects = rec.depth.step.tile_intersections;
            out_skip_adam = rec.skipped_adam_ops;
            out_exec_adam = rec.executed_adam_ops;
            out_loss = rec.depth.step.loss_l1;
        } else {
            VkSplatTrainSlotDepthOptimizeReceiptV1 rec{};
            require_ok(vksplat_session_optimize_train_slot_depth_v1(handle, &in, &rec), "optimize_depth");
            step = rec.step.optimizer_step;
            out_subs = rec.step.queue_submissions;
            out_isects = rec.step.tile_intersections;
            out_skip_adam = 0;
            out_exec_adam = 0;
            out_loss = rec.step.loss_l1;
        }
    };

    // Production path timing + hardware Vulkan GPU stage timestamps via PerfTimer
    // (zero extra submissions, zero extra fences, zero render_exclude_flags perturbation).
    trainer.set_ago_stage_profiling(false);
    uint64_t subs = 0, isects = 0, skip_a = 0, exec_a = 0;
    float loss = 0.0f;
    for (int i = 0; i < warmup_steps; ++i) {
        run_one_step(static_cast<uint64_t>(i & 1), subs, isects, skip_a, exec_a, loss);
    }

    PerfTimer::reset_stage_timers();
    std::vector<double> wall_unprof;
    wall_unprof.reserve(static_cast<size_t>(timed_steps));
    const uint64_t fences_start = PerfTimer::work_counters.fence_waits_total;
    uint64_t subs_sum = 0;
    for (int i = 0; i < timed_steps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run_one_step(static_cast<uint64_t>(i & 1), subs, isects, skip_a, exec_a, loss);
        const auto t1 = std::chrono::steady_clock::now();
        wall_unprof.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        subs_sum += subs;
    }
    const uint64_t fences_end = PerfTimer::work_counters.fence_waits_total;
    const double inv_n = 1000.0 / static_cast<double>(timed_steps);
    st.wall_ms_unprof_mean = std::accumulate(wall_unprof.begin(), wall_unprof.end(), 0.0) / timed_steps;
    st.wall_ms_unprof_median = median_of(wall_unprof);
    st.fence_waits_per_step = static_cast<double>(fences_end - fences_start) / timed_steps;
    st.submissions_per_step = static_cast<double>(subs_sum) / timed_steps;
    st.tile_intersections = isects;
    st.skipped_adam_ops = skip_a;
    st.executed_adam_ops = exec_a;
    st.last_loss = loss;

    st.proj_ms = PerfTimer::get_stage_total_time_s(PerfTimer::ProjectionForward) * inv_n;
    st.tile_ms = (PerfTimer::get_stage_total_time_s(PerfTimer::CalculateIndexBufferOffset)
                + PerfTimer::get_stage_total_time_s(PerfTimer::GenerateKeys)
                + PerfTimer::get_stage_total_time_s(PerfTimer::SortRTS)
                + PerfTimer::get_stage_total_time_s(PerfTimer::ComputeTileRanges)) * inv_n;
    st.fwd_ms  = PerfTimer::get_stage_total_time_s(PerfTimer::RasterizeForward) * inv_n;
    st.ssim_ms = PerfTimer::get_stage_total_time_s(PerfTimer::ComputeSSIMGradient) * inv_n;
    st.bwd_ms  = PerfTimer::get_stage_total_time_s(PerfTimer::RasterizeBackward) * inv_n;
    st.opt_ms  = PerfTimer::get_stage_total_time_s(PerfTimer::FusedProjectionBackwardOptimizerStep) * inv_n;
    st.gpu_sum_ms = st.proj_ms + st.tile_ms + st.fwd_ms + st.ssim_ms + st.bwd_ms + st.opt_ms;
    st.host_sync_overhead_ms = st.wall_ms_unprof_mean - st.gpu_sum_ms;
    return st;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shader_dir> <colmap_seed_dir> [num_splats=200000] [timed_steps=40]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path shader_dir = argv[1];
    const std::string seed_dir = argv[2];
    const size_t n_splats = (argc >= 4) ? static_cast<size_t>(std::stoull(argv[3])) : 200000u;
    const int timed_steps = (argc >= 5) ? std::stoi(argv[4]) : 40;
    const int warmup_steps = 10;

    std::vector<BenchStats> results;
    results.push_back(run_case(shader_dir, seed_dir, "ctrl_all_opt",   false, n_splats, 0,                  false, warmup_steps, timed_steps));
    results.push_back(run_case(shader_dir, seed_dir, "mixed_0pct",     true,  n_splats, 0,                  true,  warmup_steps, timed_steps));
    results.push_back(run_case(shader_dir, seed_dir, "mixed_2pct",     true,  n_splats, n_splats * 2 / 100, false, warmup_steps, timed_steps));
    results.push_back(run_case(shader_dir, seed_dir, "mixed_30pct",    true,  n_splats, n_splats * 30 / 100, false, warmup_steps, timed_steps));
    results.push_back(run_case(shader_dir, seed_dir, "mixed_60pct",    true,  n_splats, n_splats * 60 / 100, false, warmup_steps, timed_steps));

    const double base_wall = results.front().wall_ms_unprof_median;
    std::printf(
        "\n=== Mixed-Permission GPU Micro-Benchmark (N=%zu, 640x480 RGB-D, %d timed steps) ===\n",
        n_splats, timed_steps
    );
    std::printf(
        "%-14s | %7s %7s %6s | %6s %6s %6s %6s %6s %6s | %6s %7s | %5s %5s | %9s\n",
        "Case", "WallMed", "WallAvg", "Ratio", "Proj", "Tile", "Fwd", "SSIM", "Bwd", "Opt",
        "GPUSum", "HostSyn", "Fence", "Subs", "Isects"
    );
    std::printf("------------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        std::printf(
            "%-14s | %7.3f %7.3f %5.3fx | %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f | %6.3f %7.3f | %5.2f %5.2f | %9llu\n",
            r.name.c_str(), r.wall_ms_unprof_median, r.wall_ms_unprof_mean, r.wall_ms_unprof_median / base_wall,
            r.proj_ms, r.tile_ms, r.fwd_ms, r.ssim_ms, r.bwd_ms, r.opt_ms,
            r.gpu_sum_ms, r.host_sync_overhead_ms, r.fence_waits_per_step, r.submissions_per_step,
            static_cast<unsigned long long>(r.tile_intersections)
        );
    }

    std::printf("\nJSON_START\n{\n  \"num_splats\": %zu,\n  \"timed_steps\": %d,\n  \"cases\": [\n", n_splats, timed_steps);
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf(
            "    {\"name\": \"%s\", \"is_mixed\": %s, \"total_splats\": %zu, \"frozen_splats\": %zu, "
            "\"active_splats\": %zu, \"wall_ms_unprof_median\": %.6f, \"wall_ms_unprof_mean\": %.6f, "
            "\"ratio_vs_ctrl\": %.6f, \"proj_ms\": %.6f, \"tile_ms\": %.6f, "
            "\"fwd_ms\": %.6f, \"ssim_ms\": %.6f, \"bwd_ms\": %.6f, \"opt_ms\": %.6f, \"gpu_sum_ms\": %.6f, "
            "\"host_sync_overhead_ms\": %.6f, \"fence_waits_per_step\": %.3f, \"submissions_per_step\": %.3f, "
            "\"tile_intersections\": %llu, \"skipped_adam_ops\": %llu, \"executed_adam_ops\": %llu, "
            "\"last_loss\": %.6f}%s\n",
            r.name.c_str(), r.is_mixed ? "true" : "false", r.total_splats, r.frozen_splats, r.active_splats,
            r.wall_ms_unprof_median, r.wall_ms_unprof_mean, r.wall_ms_unprof_median / base_wall,
            r.proj_ms, r.tile_ms, r.fwd_ms, r.ssim_ms, r.bwd_ms, r.opt_ms, r.gpu_sum_ms,
            r.host_sync_overhead_ms, r.fence_waits_per_step, r.submissions_per_step,
            static_cast<unsigned long long>(r.tile_intersections),
            static_cast<unsigned long long>(r.skipped_adam_ops),
            static_cast<unsigned long long>(r.executed_adam_ops),
            r.last_loss, (i + 1 < results.size()) ? "," : ""
        );
    }
    std::printf("  ]\n}\nJSON_END\n");
    return 0;
}
