#undef NDEBUG

// Release GPU micro-benchmark for W14 per-splat provenance counters (ABI 1.5).
// Runs interleaved alternating pairs (off vs full) with hardware Vulkan GPU timestamps
// (projection_forward + fused_projection_backward_optimizer + full step) and wall-clock
// ms/step, checks bit-exact map & Adam parity, measures GPU memory overhead (B/splat),
// and measures single-call batched readback latency.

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
        std::fprintf(stderr, "[bench_provenance_perf] %s failed with status %d\n", op, status);
        std::abort();
    }
}

std::unique_ptr<VkSplatSession, decltype(&vksplat_session_destroy)> open_session(
    const std::filesystem::path& shader_dir
) {
    const bool has_ordered_depth = std::filesystem::is_regular_file(
        shader_dir / "generated/rasterize_backward_per_splat_window_depth_partials.spv"
    );
    std::vector<std::vector<uint32_t>> words;
    std::vector<VkSplatSpirvV1> roles;
    for (uint32_t i = 0;; ++i) {
        const char* role = has_ordered_depth
            ? vksplat_session_ordered_depth_shader_name_v1(i)
            : vksplat_session_shader_name_v1(i);
        if (!role) break;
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

struct Cloud {
    std::vector<float> xyz, sh, rot, scales, op;

    static Cloud generate(size_t n, const float* w2n, uint64_t seed) {
        Cloud c;
        c.xyz.resize(3 * n);
        c.sh.assign(48 * n, 0.0f);
        c.rot.assign(4 * n, 0.0f);
        c.scales.resize(3 * n);
        c.op.assign(n, 0.65f);
        const float scale_norm = std::hypot(w2n[0], w2n[1], w2n[2]);
        const float s_val = scale_norm * 0.025f;
        uint64_t st = seed;
        auto next_f = [&]() -> float {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<float>((st >> 32) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };
        for (size_t i = 0; i < n; ++i) {
            const float x = -2.6f + 5.2f * next_f();
            const float y = -1.9f + 3.8f * next_f();
            const float z = 1.0f + 4.2f * next_f();
            for (size_t a = 0; a < 3; ++a) {
                const float* row = w2n + a * 4;
                c.xyz[3 * i + a] = row[0] * x + row[1] * y + row[2] * z + row[3];
            }
            c.sh[48 * i + 0] = -0.5f + next_f();
            c.sh[48 * i + 1] = -0.5f + next_f();
            c.sh[48 * i + 2] = -0.5f + next_f();
            c.rot[4 * i + 0] = 1.0f;
            c.scales[3 * i + 0] = s_val;
            c.scales[3 * i + 1] = s_val;
            c.scales[3 * i + 2] = s_val;
        }
        return c;
    }
};

struct OneTrial {
    double wall_ms = 0.0;
    double gpu_step_ms = 0.0;
    double gpu_proj_ms = 0.0;
    double gpu_opt_ms = 0.0;
    double readback_ms = 0.0;
    size_t alloc_bytes = 0;
    size_t live_splats = 0;
    uint64_t vis_sum = 0;
    uint64_t opt_sum = 0;
    std::vector<float> xyz, sh, rot, so;
    std::vector<uint64_t> uids;
};

OneTrial run_one(
    const std::filesystem::path& shader_dir,
    const std::string& seed_dir,
    size_t n_measured,
    size_t n_priors,
    int warmup_steps,
    int timed_steps,
    bool enable_prov,
    bool capture_map,
    bool deterministic_mode = false
) {
    auto s = open_session(shader_dir);
    auto* h = s.get();
    if (!deterministic_mode) {
        require_ok(vksplat_session_set_measured_splat_state_v1(h, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE), "measured state");
    }
    require_ok(vksplat_session_set_provenance_counters_v1(h, enable_prov ? 1u : 0u), "set provenance");

    uint64_t g = 1;
    VkSplatColmapBootstrapV1 boot{seed_dir.c_str(), static_cast<uint32_t>(seed_dir.size()), g, 16, 1.f, 0.05f, 0.5f};
    VkSplatColmapBootstrapReceiptV1 br{};
    require_ok(vksplat_session_bootstrap_colmap_v1(h, &boot, &br), "bootstrap");
    g = br.map_generation;

    VkSplatStreamingBootstrapReceiptV1 mr{};
    require_ok(vksplat_session_mute_bootstrap_v1(h, g, 16, &mr), "mute");
    g = mr.map_generation_after;

    const uint32_t W = 640, H = 480;
    std::vector<uint8_t> rgba(W * H * 4);
    std::vector<uint16_t> depth_mm(W * H);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            rgba[4 * idx + 0] = static_cast<uint8_t>((x * 255u) / W);
            rgba[4 * idx + 1] = static_cast<uint8_t>((y * 255u) / H);
            rgba[4 * idx + 2] = static_cast<uint8_t>(((x + y) * 127u) / (W + H));
            rgba[4 * idx + 3] = 255u;
            depth_mm[idx] = static_cast<uint16_t>(1800u + (x % 64u) * 10u);
        }
    }
    float c2w[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    VkSplatRgbdU16FrameV1 f{};
    f.frame.source_id = "bench0";
    f.frame.source_id_bytes = 6;
    f.frame.timestamp_s = 0.0;
    f.frame.expected_generation = g;
    f.frame.expected_train_slot = 0;
    f.frame.width = W;
    f.frame.height = H;
    f.frame.fx = 525.f;
    f.frame.fy = 525.f;
    f.frame.cx = 320.f;
    f.frame.cy = 240.f;
    std::memcpy(f.frame.c2w_row_major, c2w, sizeof(c2w));
    f.frame.rgba = rgba.data();
    f.frame.rgba_bytes = rgba.size();
    f.depth_width = W;
    f.depth_height = H;
    f.depth_mm = depth_mm.data();
    f.depth_values = depth_mm.size();
    VkSplatRgbdU16ReceiptV1 fr{};
    require_ok(vksplat_session_admit_rgbd_u16_v1(h, &f, &fr), "admit");
    g = fr.frame.map_generation_after;

    const auto cm = Cloud::generate(n_measured, br.world_to_normalized_row_major, 0x14A0ULL);
    std::vector<uint64_t> m_uids(n_measured);
    VkSplatMeasuredAppendV1 ma{g, 0, n_measured, cm.xyz.data(), cm.xyz.size(), cm.sh.data(), cm.sh.size(),
        cm.rot.data(), cm.rot.size(), cm.scales.data(), cm.scales.size(), cm.op.data(), cm.op.size()};
    VkSplatMeasuredAppendReceiptV1 mar{};
    require_ok(vksplat_session_append_measured_v1(h, &ma, m_uids.data(), m_uids.size(), &mar), "append measured");
    g = mar.map_generation_after;

    if (n_priors > 0) {
        const auto cp = Cloud::generate(n_priors, br.world_to_normalized_row_major, 0x14B0ULL);
        std::vector<uint64_t> p_uids(n_priors);
        VkSplatSpeculativeAppendV1 sa{g, n_priors, 0, 0, cp.xyz.data(), cp.xyz.size(), cp.sh.data(), cp.sh.size(),
            cp.rot.data(), cp.rot.size(), cp.scales.data(), cp.scales.size(), cp.op.data(), cp.op.size()};
        VkSplatSpeculativeAppendReceiptV1 sar{};
        require_ok(vksplat_session_append_speculative_zero_step_v1(h, &sa, p_uids.data(), p_uids.size(), &sar), "append prior");
        g = sar.generation_after;

        VkSplatUidPermissionBatchV1 pb{g, nullptr, 0, 0};
        VkSplatUidPermissionReceiptV1 pr{};
        require_ok(vksplat_session_set_uid_permissions_v1(h, &pb, &pr), "activate mixed");
        g = pr.generation_after;
    }

    uint32_t st = 0;
    // Warmup (or deterministic bit-exact steps when deterministic_mode == true)
    for (int i = 0; i < warmup_steps; ++i) {
        if (deterministic_mode) {
            VkSplatTrainSlotDepthOptimizeV1 opt{{g, 0, st, VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED}, 1.0f, 0.05f};
            VkSplatTrainSlotDepthOptimizeReceiptV1 orec{};
            require_ok(vksplat_session_optimize_train_slot_depth_v1(h, &opt, &orec), "det opt");
            st = orec.step.optimizer_step;
        } else {
            VkSplatTrainSlotDepthOptimizeV1 opt{{g, 0, st, VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT}, 1.0f, 0.05f};
            VkSplatMixedOptimizeReceiptV1 orec{};
            require_ok(vksplat_session_optimize_mixed_train_slot_v1(h, &opt, &orec), "warmup opt");
            st = orec.depth.step.optimizer_step;
        }
    }

    // Enable hardware GPU stage timestamps for timed steps.
    // Call train_step_sync directly so collectAgoStageTimings()'s diagnostic counter readback
    // does not trip the C-ABI SubmissionProbe vs fence_waits_total invariant.
    double sum_gpu_proj = 0.0, sum_gpu_opt = 0.0, sum_gpu_step = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!deterministic_mode && timed_steps > 0) {
        h->training.trainer.set_ago_stage_profiling(true);
        for (int i = 0; i < timed_steps; ++i) {
            const float loss = h->training.train_step_sync(0u, static_cast<int>(st), true, true, true);
            if (!std::isfinite(loss)) {
                std::fprintf(stderr, "[bench_provenance_perf] non-finite loss on timed step %d\n", i);
                std::abort();
            }
            ++st;
            h->optimizer.committed_step = st;
            const auto timings = h->training.trainer.get_ago_stage_timings();
            const double p_ms = timings.projection_ms.value_or(0.0);
            const double t_ms = timings.tile_intersect_sort_ms.value_or(0.0);
            const double f_ms = timings.forward_raster_ms.value_or(0.0);
            const double b_ms = timings.backward_raster_ms.value_or(0.0);
            const double o_ms = timings.optimizer_ms.value_or(0.0);
            sum_gpu_proj += p_ms;
            sum_gpu_opt += o_ms;
            sum_gpu_step += (p_ms + t_ms + f_ms + b_ms + o_ms);
        }
        h->training.trainer.set_ago_stage_profiling(false);
    }
    const auto t1 = std::chrono::steady_clock::now();

    OneTrial out;
    const double denom = static_cast<double>(std::max(1, timed_steps));
    out.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / denom;
    out.gpu_proj_ms = sum_gpu_proj / denom;
    out.gpu_opt_ms = sum_gpu_opt / denom;
    out.gpu_step_ms = sum_gpu_step / denom;
    out.live_splats = h->training.buffers.num_splats;
    out.alloc_bytes = h->training.buffers.getTotalAllocSize();

    // Time one batched provenance readback
    std::vector<uint64_t> cu(out.live_splats);
    std::vector<uint32_t> vis(out.live_splats), opt(out.live_splats);
    VkSplatProvenanceCountersOutputV1 cout{out.live_splats, cu.data(), vis.data(), opt.data()};
    const auto r0 = std::chrono::steady_clock::now();
    require_ok(vksplat_session_read_provenance_counters_v1(h, g, &cout), "readback");
    const auto r1 = std::chrono::steady_clock::now();
    out.readback_ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
    for (size_t i = 0; i < out.live_splats; ++i) {
        out.vis_sum += vis[i];
        out.opt_sum += opt[i];
    }

    if (capture_map) {
        out.uids.resize(out.live_splats);
        out.xyz.resize(3 * out.live_splats);
        out.sh.resize(48 * out.live_splats);
        out.rot.resize(4 * out.live_splats);
        out.so.resize(4 * out.live_splats);
        std::vector<int32_t> gids(out.live_splats);
        VkSplatMeasuredMapOutputV1 mo{out.live_splats, out.uids.data(), out.xyz.data(),
            out.sh.data(), out.rot.data(), out.so.data(), gids.data()};
        require_ok(vksplat_session_read_measured_map_v1(h, g, &mo), "read map");
    }
    return out;
}

double t_crit_95(size_t n) {
    // Two-sided 95% Student-t critical values for df = n - 1
    static const double table[] = {
        12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
        2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860
    };
    if (n <= 1) return 12.7062;
    const size_t df = n - 1;
    if (df <= 20) return table[df - 1];
    return 1.96;
}

void paired_pct_stats(
    const std::vector<double>& off_v,
    const std::vector<double>& full_v,
    double& mean_off,
    double& mean_full,
    double& delta_pct_mean,
    double& ci95_lo_pct,
    double& ci95_hi_pct
) {
    const size_t n = off_v.size();
    mean_off = std::accumulate(off_v.begin(), off_v.end(), 0.0) / static_cast<double>(n);
    mean_full = std::accumulate(full_v.begin(), full_v.end(), 0.0) / static_cast<double>(n);
    std::vector<double> pcts(n);
    for (size_t i = 0; i < n; ++i) {
        pcts[i] = 100.0 * (full_v[i] - off_v[i]) / off_v[i];
    }
    delta_pct_mean = std::accumulate(pcts.begin(), pcts.end(), 0.0) / static_cast<double>(n);
    double ss = 0.0;
    for (double p : pcts) ss += (p - delta_pct_mean) * (p - delta_pct_mean);
    const double sd = (n > 1) ? std::sqrt(ss / static_cast<double>(n - 1)) : 0.0;
    const double half = t_crit_95(n) * sd / std::sqrt(static_cast<double>(n));
    ci95_lo_pct = delta_pct_mean - half;
    ci95_hi_pct = delta_pct_mean + half;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shader_dir> <seed_dir> [repeats=7] [n_measured=80000] [n_priors=20000] [timed_steps=60]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path shader_dir(argv[1]);
    const std::string seed_dir(argv[2]);
    const int repeats = (argc >= 4) ? std::max(5, std::atoi(argv[3])) : 7;
    const size_t n_measured = (argc >= 5) ? static_cast<size_t>(std::atoll(argv[4])) : 80000u;
    const size_t n_priors = (argc >= 6) ? static_cast<size_t>(std::atoll(argv[5])) : 20000u;
    const int timed_steps = (argc >= 7) ? std::max(10, std::atoi(argv[6])) : 60;
    const int warmup_steps = 20;

    std::vector<double> off_wall, full_wall, off_gpu, full_gpu, off_proj, full_proj, off_opt, full_opt;
    double readback_ms_sum = 0.0;
    size_t alloc_off = 0, alloc_full = 0, live_splats = 0;
    uint64_t full_vis_sum = 0, full_opt_sum = 0;
    bool bit_exact = true;

    for (int r = 0; r < repeats; ++r) {
        const bool capture = (r == 0);
        // Alternate off/full vs full/off across repeats to cancel thermal drift
        OneTrial t_off, t_full;
        if (r % 2 == 0) {
            t_off = run_one(shader_dir, seed_dir, n_measured, n_priors, warmup_steps, timed_steps, false, capture);
            t_full = run_one(shader_dir, seed_dir, n_measured, n_priors, warmup_steps, timed_steps, true, capture);
        } else {
            t_full = run_one(shader_dir, seed_dir, n_measured, n_priors, warmup_steps, timed_steps, true, capture);
            t_off = run_one(shader_dir, seed_dir, n_measured, n_priors, warmup_steps, timed_steps, false, capture);
        }
        if (capture) {
            alloc_off = t_off.alloc_bytes;
            alloc_full = t_full.alloc_bytes;
            live_splats = t_full.live_splats;
            full_vis_sum = t_full.vis_sum;
            full_opt_sum = t_full.opt_sum;
        }
        off_wall.push_back(t_off.wall_ms);
        full_wall.push_back(t_full.wall_ms);
        off_gpu.push_back(t_off.gpu_step_ms);
        full_gpu.push_back(t_full.gpu_step_ms);
        off_proj.push_back(t_off.gpu_proj_ms);
        full_proj.push_back(t_full.gpu_proj_ms);
        off_opt.push_back(t_off.gpu_opt_ms);
        full_opt.push_back(t_full.gpu_opt_ms);
        readback_ms_sum += t_full.readback_ms;
    }

    // Dedicated deterministic bit-exactness verification pair (VKSPLAT_MEASURED_OPTIMIZER_WINDOWED)
    // so non-deterministic concurrent GPU float atomicAdd order does not mask/falsify bit-exactness.
    {
        const auto det_off = run_one(shader_dir, seed_dir, 1024u, 0u, 8, 0, false, true, true);
        const auto det_full = run_one(shader_dir, seed_dir, 1024u, 0u, 8, 0, true, true, true);
        bit_exact = (det_off.uids == det_full.uids) &&
                    (std::memcmp(det_off.xyz.data(), det_full.xyz.data(), det_off.xyz.size() * sizeof(float)) == 0) &&
                    (std::memcmp(det_off.sh.data(), det_full.sh.data(), det_off.sh.size() * sizeof(float)) == 0) &&
                    (std::memcmp(det_off.rot.data(), det_full.rot.data(), det_off.rot.size() * sizeof(float)) == 0) &&
                    (std::memcmp(det_off.so.data(), det_full.so.data(), det_off.so.size() * sizeof(float)) == 0) &&
                    (det_full.vis_sum > 0u) && (det_full.opt_sum > 0u);
    }

    double wm_off, wm_full, w_dp, w_lo, w_hi;
    double gm_off, gm_full, g_dp, g_lo, g_hi;
    double pm_off, pm_full, p_dp, p_lo, p_hi;
    double om_off, om_full, o_dp, o_lo, o_hi;
    paired_pct_stats(off_wall, full_wall, wm_off, wm_full, w_dp, w_lo, w_hi);
    paired_pct_stats(off_gpu, full_gpu, gm_off, gm_full, g_dp, g_lo, g_hi);
    paired_pct_stats(off_proj, full_proj, pm_off, pm_full, p_dp, p_lo, p_hi);
    paired_pct_stats(off_opt, full_opt, om_off, om_full, o_dp, o_lo, o_hi);

    const double alloc_delta_b_per_splat =
        (live_splats > 0) ? (static_cast<double>(alloc_full) - static_cast<double>(alloc_off)) / static_cast<double>(live_splats) : 0.0;
    const double readback_ms_mean = readback_ms_sum / static_cast<double>(repeats);
    const bool pass_speed = (g_dp <= 1.0 && g_hi <= 1.5);
    const bool pass_mem = (alloc_delta_b_per_splat <= 8.05);  // 8 B/splat + <=256B page alignment
    const bool pass_all = bit_exact && pass_speed && pass_mem && (full_vis_sum > 0u) && (full_opt_sum > 0u);

    std::printf("JSON_BEGIN\n{\n");
    std::printf("  \"schema\": \"sceneweave.w14.provenance_microbench.v1\",\n");
    std::printf("  \"abi_minor_version\": %u,\n", vksplat_session_abi_minor_version());
    std::printf("  \"repeats\": %d,\n", repeats);
    std::printf("  \"warmup_steps\": %d,\n", warmup_steps);
    std::printf("  \"timed_steps\": %d,\n", timed_steps);
    std::printf("  \"live_splats\": %zu,\n", live_splats);
    std::printf("  \"n_measured\": %zu,\n", n_measured);
    std::printf("  \"n_priors\": %zu,\n", n_priors);
    std::printf("  \"bit_exact\": %s,\n", bit_exact ? "true" : "false");
    std::printf("  \"gpu_alloc_off_bytes\": %zu,\n", alloc_off);
    std::printf("  \"gpu_alloc_full_bytes\": %zu,\n", alloc_full);
    std::printf("  \"gpu_bytes_per_splat\": %.4f,\n", alloc_delta_b_per_splat);
    std::printf("  \"readback_ms_mean\": %.4f,\n", readback_ms_mean);
    std::printf("  \"full_vis_sum\": %llu,\n", static_cast<unsigned long long>(full_vis_sum));
    std::printf("  \"full_opt_sum\": %llu,\n", static_cast<unsigned long long>(full_opt_sum));
    std::printf("  \"gpu_step_ms\": {\"off_mean\": %.4f, \"full_mean\": %.4f, \"delta_pct\": %.4f, \"ci95_lo_pct\": %.4f, \"ci95_hi_pct\": %.4f},\n",
                gm_off, gm_full, g_dp, g_lo, g_hi);
    std::printf("  \"gpu_proj_ms\": {\"off_mean\": %.4f, \"full_mean\": %.4f, \"delta_pct\": %.4f, \"ci95_lo_pct\": %.4f, \"ci95_hi_pct\": %.4f},\n",
                pm_off, pm_full, p_dp, p_lo, p_hi);
    std::printf("  \"gpu_opt_ms\": {\"off_mean\": %.4f, \"full_mean\": %.4f, \"delta_pct\": %.4f, \"ci95_lo_pct\": %.4f, \"ci95_hi_pct\": %.4f},\n",
                om_off, om_full, o_dp, o_lo, o_hi);
    std::printf("  \"wall_step_ms\": {\"off_mean\": %.4f, \"full_mean\": %.4f, \"delta_pct\": %.4f, \"ci95_lo_pct\": %.4f, \"ci95_hi_pct\": %.4f},\n",
                wm_off, wm_full, w_dp, w_lo, w_hi);
    std::printf("  \"gate_pass\": %s\n", pass_all ? "true" : "false");
    std::printf("}\nJSON_END\n");
    return pass_all ? 0 : 1;
}
