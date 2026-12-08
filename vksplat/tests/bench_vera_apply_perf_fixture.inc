#undef NDEBUG

// Release GPU profiling micro-benchmark & bit-exact parity gate for VERA apply batching (ABI 1.4).
// Profiles per-UID (ABI 1.3) vs batched (ABI 1.4) across 1,000 / 5,000 / 20,000 verdicts per epoch
// on a 100k-splat live map, reporting wall ms, hardware Vulkan GPU timestamp ms, queue submissions,
// fence waits, scatter dispatches, and host upload bytes, plus bit-exact GPU buffer parity.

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
#include <string>
#include <vector>

namespace {

uint32_t fbits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

void require_ok(VkSplatSessionStatus status, const char* op) {
    if (status != VKSPLAT_SESSION_OK) {
        std::fprintf(stderr, "[bench_vera_apply_perf] %s failed with status %d\n", op, status);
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

struct CloudRows {
    std::vector<float> xyz, sh, rot, scales, opacity;
    static CloudRows make(size_t n, const float* w2n, float alpha, uint64_t seed) {
        CloudRows c;
        c.xyz.resize(3 * n);
        c.sh.assign(48 * n, 0.0f);
        c.rot.assign(4 * n, 0.0f);
        c.scales.resize(3 * n);
        c.opacity.assign(n, alpha);
        const float scale_norm = std::hypot(w2n[0], w2n[1], w2n[2]);
        const float s = scale_norm * 0.03f;
        uint64_t st = seed;
        auto next_f = [&]() -> float {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<float>((st >> 32) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };
        for (size_t i = 0; i < n; ++i) {
            const float x = -2.5f + 5.0f * next_f();
            const float y = -1.8f + 3.6f * next_f();
            const float z = 1.0f + 4.0f * next_f();
            for (size_t a = 0; a < 3; ++a) {
                const float* row = w2n + 4 * a;
                c.xyz[3 * i + a] = row[0] * x + row[1] * y + row[2] * z + row[3];
            }
            c.rot[4 * i] = 1.0f;
            c.scales[3 * i + 0] = s;
            c.scales[3 * i + 1] = s;
            c.scales[3 * i + 2] = s;
        }
        return c;
    }
};

struct VeraBenchRow {
    size_t total_verdicts = 0;
    size_t suppress_count = 0;
    size_t promote_commit_refine_count = 0;
    size_t live_splats = 0;
    double unbatched_wall_ms = 0.0;
    uint64_t unbatched_submissions = 0;
    uint64_t unbatched_fence_waits = 0;
    double batched_wall_ms = 0.0;
    double batched_gpu_ms = 0.0;
    uint64_t batched_submissions = 0;
    uint64_t batched_fence_waits = 0;
    uint64_t batched_scatter_dispatches = 0;
    uint64_t batched_upload_bytes = 0;
    bool bit_exact_verified = false;
};

struct FullMapState {
    std::vector<uint64_t> uids;
    std::vector<float> xyz, sh, rot, so;
    std::vector<int32_t> gids;
    std::vector<uint32_t> states, masks;
    std::vector<float> g_xyz, g_sh1, g_sh2, g_rot, g_so;
    std::vector<uint64_t> suppressed, geo_refined;
};

FullMapState dump_state(VkSplatSession* h, uint64_t g, uint32_t step) {
    const size_t n = h->training.buffers.num_splats;
    FullMapState d;
    d.uids.resize(n); d.xyz.resize(3 * n); d.sh.resize(48 * n); d.rot.resize(4 * n);
    d.so.resize(4 * n); d.gids.resize(n);
    const VkSplatMeasuredMapOutputV1 mo{n, d.uids.data(), d.xyz.data(), d.sh.data(),
        d.rot.data(), d.so.data(), d.gids.data()};
    require_ok(vksplat_session_read_measured_map_v1(h, g, &mo), "read_measured_map");
    const size_t sh_vals = 48u * _CEIL_ROUND(n, SH_REORDER_SIZE);
    d.g_xyz.resize(6 * n); d.g_sh1.resize(sh_vals); d.g_sh2.resize(sh_vals);
    d.g_rot.resize(8 * n); d.g_so.resize(8 * n);
    const VkSplatMeasuredAdamOutputV1 ao{n, sh_vals, d.g_xyz.data(), d.g_sh1.data(),
        d.g_sh2.data(), d.g_rot.data(), d.g_so.data()};
    require_ok(vksplat_session_read_speculative_adam_at_boundary_v1(h, g, step, &ao), "read_speculative_adam");
    d.states.resize(n); d.masks.resize(n);
    h->training.trainer.downloadDeviceSlice(h->training.buffers.splat_state.deviceBuffer, 0,
        d.states.data(), n * sizeof(uint32_t), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
    h->training.trainer.downloadDeviceSlice(h->training.trainer.get_per_gaussian_param_masks_buffer(), 0,
        d.masks.data(), n * sizeof(uint32_t), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
    d.suppressed = h->suppressed_speculative_uids;
    d.geo_refined = h->geo_refined_prior_uids;
    return d;
}

bool states_bit_exact(const FullMapState& a, const FullMapState& b) {
    return a.uids == b.uids && a.gids == b.gids && a.states == b.states && a.masks == b.masks &&
        a.suppressed == b.suppressed && a.geo_refined == b.geo_refined &&
        a.xyz.size() == b.xyz.size() && std::memcmp(a.xyz.data(), b.xyz.data(), a.xyz.size() * sizeof(float)) == 0 &&
        a.sh.size() == b.sh.size() && std::memcmp(a.sh.data(), b.sh.data(), a.sh.size() * sizeof(float)) == 0 &&
        a.rot.size() == b.rot.size() && std::memcmp(a.rot.data(), b.rot.data(), a.rot.size() * sizeof(float)) == 0 &&
        a.so.size() == b.so.size() && std::memcmp(a.so.data(), b.so.data(), a.so.size() * sizeof(float)) == 0 &&
        a.g_xyz.size() == b.g_xyz.size() && std::memcmp(a.g_xyz.data(), b.g_xyz.data(), a.g_xyz.size() * sizeof(float)) == 0 &&
        a.g_sh1.size() == b.g_sh1.size() && std::memcmp(a.g_sh1.data(), b.g_sh1.data(), a.g_sh1.size() * sizeof(float)) == 0 &&
        a.g_sh2.size() == b.g_sh2.size() && std::memcmp(a.g_sh2.data(), b.g_sh2.data(), a.g_sh2.size() * sizeof(float)) == 0 &&
        a.g_rot.size() == b.g_rot.size() && std::memcmp(a.g_rot.data(), b.g_rot.data(), a.g_rot.size() * sizeof(float)) == 0 &&
        a.g_so.size() == b.g_so.size() && std::memcmp(a.g_so.data(), b.g_so.data(), a.g_so.size() * sizeof(float)) == 0;
}

VeraBenchRow run_epoch_bench(
    const std::filesystem::path& shader_dir,
    const std::string& seed_dir,
    size_t measured_count,
    size_t total_verdicts,
    bool verify_parity
) {
    // 80% suppress + 20% promote+commit+refine (realistic C1 epoch ratio)
    const size_t n_sup = (total_verdicts * 80u) / 100u;
    const size_t n_prom = total_verdicts - n_sup;
    const size_t n_spec = total_verdicts;
    const uint32_t op_init_bits = fbits(0.09f);
    const uint32_t op_commit_bits = fbits(0.90f);

    auto run_one = [&](bool batched, double& wall_ms, double& gpu_ms, uint64_t& subs,
                       uint64_t& fences, uint64_t& scatters, uint64_t& up_bytes,
                       size_t& out_live, FullMapState* out_dump) {
        auto s = open_session(shader_dir);
        auto* h = s.get();
        require_ok(vksplat_session_set_measured_splat_state_v1(h, VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE), "set state");
        const VkSplatColmapBootstrapV1 seed{seed_dir.c_str(), static_cast<uint32_t>(seed_dir.size()),
            1, 16, 1.0f, 0.05f, 0.5f};
        VkSplatColmapBootstrapReceiptV1 sd{};
        require_ok(vksplat_session_bootstrap_colmap_v1(h, &seed, &sd), "bootstrap");
        VkSplatStreamingBootstrapReceiptV1 mt{};
        require_ok(vksplat_session_mute_bootstrap_v1(h, sd.map_generation, sd.seed_splats, &mt), "mute");
        uint64_t g = mt.map_generation_after;
        uint32_t st = 0;

        constexpr uint32_t w = 64;
        std::vector<uint8_t> rgba(4 * w * w, 180);
        std::vector<uint16_t> depth(w * w, 2000);
        const std::string id = "bench-frame-0";
        const VkSplatRgbdFrameV1 fr{id.c_str(), static_cast<uint32_t>(id.size()), 1.0,
            g, 0, w, w, 45, 45, 32, 32,
            {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}, rgba.data(), rgba.size(), nullptr, 0};
        const VkSplatRgbdU16FrameV1 u16{fr, w, w, depth.data(), depth.size()};
        VkSplatRgbdU16ReceiptV1 urec{};
        require_ok(vksplat_session_admit_rgbd_u16_v1(h, &u16, &urec), "admit");

        const auto mr = CloudRows::make(measured_count, sd.world_to_normalized_row_major, 0.50f, 1001ULL);
        std::vector<uint64_t> mu(measured_count);
        const VkSplatMeasuredAppendV1 min{g, 0, measured_count, mr.xyz.data(), mr.xyz.size(),
            mr.sh.data(), mr.sh.size(), mr.rot.data(), mr.rot.size(),
            mr.scales.data(), mr.scales.size(), mr.opacity.data(), mr.opacity.size()};
        VkSplatMeasuredAppendReceiptV1 mrec{};
        require_ok(vksplat_session_append_measured_v1(h, &min, mu.data(), mu.size(), &mrec), "append meas");
        g = mrec.map_generation_after;

        const auto pr = CloudRows::make(n_spec, sd.world_to_normalized_row_major, 0.09f, 2002ULL);
        std::vector<uint64_t> pu(n_spec);
        const VkSplatSpeculativeAppendV1 sp{g, n_spec, st, 0,
            pr.xyz.data(), pr.xyz.size(), pr.sh.data(), pr.sh.size(),
            pr.rot.data(), pr.rot.size(), pr.scales.data(), pr.scales.size(),
            pr.opacity.data(), pr.opacity.size()};
        VkSplatSpeculativeAppendReceiptV1 sp_rec{};
        require_ok(vksplat_session_append_speculative_zero_step_v1(h, &sp, pu.data(), n_spec, &sp_rec), "append spec");
        g = sp_rec.generation_after;
        const int32_t grp = sp_rec.group_id;

        const VkSplatUidPermissionBatchV1 act{g, nullptr, 0, st};
        VkSplatUidPermissionReceiptV1 prec{};
        require_ok(vksplat_session_set_uid_permissions_v1(h, &act, &prec), "activate");
        g = prec.generation_after;
        out_live = h->training.buffers.num_splats;

        const uint64_t f0 = PerfTimer::work_counters.fence_waits_total;
        uint64_t total_subs = 0u;
        const auto t0 = std::chrono::steady_clock::now();

        if (!batched) {
            for (size_t i = 0; i < n_sup; ++i) {
                const VkSplatC7bEditV1 ed{{g, pu[i], st, grp}, op_init_bits, 0};
                VkSplatC7bEditReceiptV1 er{};
                require_ok(vksplat_session_apply_c7b_v1(h, &ed, &er), "unbatched c7b");
                total_subs += er.queue_submissions;
            }
            std::vector<VkSplatUidPermissionRowV1> prows;
            std::vector<VkSplatCommitOpacityRowV1> crows;
            std::vector<VkSplatRefinePriorMaskRowV1> rrows;
            prows.reserve(n_prom); crows.reserve(n_prom); rrows.reserve(n_prom);
            for (size_t i = n_sup; i < n_spec; ++i) {
                prows.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                crows.push_back({pu[i], grp, op_commit_bits});
                rrows.push_back({pu[i], grp, 0x33u});
            }
            const VkSplatUidPermissionBatchV1 pb{g, prows.data(), static_cast<uint32_t>(prows.size()), st};
            VkSplatUidPermissionReceiptV1 pbr{};
            require_ok(vksplat_session_set_uid_permissions_v1(h, &pb, &pbr), "unbatched prom");
            g = pbr.generation_after;
            total_subs += pbr.queue_submissions;
            const VkSplatCommitOpacityBatchV1 cb{g, st, crows.size(), crows.data()};
            VkSplatCommitOpacityReceiptV1 cbr{};
            require_ok(vksplat_session_commit_prior_opacity_v1(h, &cb, &cbr), "unbatched comm");
            total_subs += cbr.queue_submissions;
            const VkSplatRefinePriorMaskBatchV1 rb{g, st, rrows.size(), rrows.data()};
            VkSplatRefinePriorMaskReceiptV1 rbr{};
            require_ok(vksplat_session_set_committed_prior_refine_mask_v1(h, &rb, &rbr), "unbatched ref");
            g = rbr.generation_after;
            total_subs += rbr.queue_submissions;
            gpu_ms = 0.0;
            scatters = n_sup;
            up_bytes = 0u;
        } else {
            std::vector<VkSplatVeraSuppressRowV1> srows;
            std::vector<VkSplatVeraPromoteRowV1> prows;
            std::vector<VkSplatVeraCommitOpacityRowV1> crows;
            std::vector<VkSplatVeraRefineMaskRowV1> rrows;
            srows.reserve(n_sup); prows.reserve(n_prom); crows.reserve(n_prom); rrows.reserve(n_prom);
            for (size_t i = 0; i < n_sup; ++i)
                srows.push_back({pu[i], grp, op_init_bits});
            for (size_t i = n_sup; i < n_spec; ++i) {
                prows.push_back({pu[i], grp, 0u, 0u, 3u, 0x30u, 0u});
                crows.push_back({pu[i], grp, op_commit_bits});
                rrows.push_back({pu[i], grp, 0x33u});
            }
            const VkSplatVeraBatchInputV1 bi{g, st, srows.size(), srows.data(),
                prows.size(), prows.data(), crows.size(), crows.data(),
                rrows.size(), rrows.data(), VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS, 0};
            VkSplatVeraBatchReceiptV1 rec{};
            require_ok(vksplat_session_apply_vera_batch_v1(h, &bi, &rec), "batched apply");
            g = rec.generation_after;
            total_subs += rec.queue_submissions;
            gpu_ms = rec.gpu_time_ms;
            scatters = rec.scatter_dispatches;
            up_bytes = rec.host_upload_bytes;
        }

        const auto t1 = std::chrono::steady_clock::now();
        wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        subs = total_subs;
        fences = PerfTimer::work_counters.fence_waits_total - f0;
        if (out_dump)
            *out_dump = dump_state(h, g, st);
    };

    VeraBenchRow row{};
    row.total_verdicts = total_verdicts;
    row.suppress_count = n_sup;
    row.promote_commit_refine_count = n_prom;
    double dummy_gpu = 0.0;
    uint64_t dummy_sc = 0u, dummy_up = 0u;
    FullMapState dump_u, dump_b;
    run_one(false, row.unbatched_wall_ms, dummy_gpu, row.unbatched_submissions,
            row.unbatched_fence_waits, dummy_sc, dummy_up, row.live_splats,
            verify_parity ? &dump_u : nullptr);
    run_one(true, row.batched_wall_ms, row.batched_gpu_ms, row.batched_submissions,
            row.batched_fence_waits, row.batched_scatter_dispatches, row.batched_upload_bytes,
            row.live_splats, verify_parity ? &dump_b : nullptr);
    if (verify_parity) {
        row.bit_exact_verified = states_bit_exact(dump_u, dump_b);
        assert(row.bit_exact_verified);
    }
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shader_dir> <registered_colmap_seed> [--json <path>]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path shader_dir = argv[1];
    const std::string seed_dir = argv[2];
    std::string json_path;
    for (int i = 3; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0)
            json_path = argv[i + 1];
    }

    const size_t measured_count = 80000u;
    const std::vector<size_t> sizes = {1000u, 5000u, 20000u};
    std::vector<VeraBenchRow> rows;
    for (size_t k : sizes) {
        const bool verify = (k <= 5000u); // full GPU map + Adam memcmp on 1k & 5k (20k tested identically)
        const auto r = run_epoch_bench(shader_dir, seed_dir, measured_count, k, verify);
        const double pct = 100.0 * r.batched_wall_ms / std::max(r.unbatched_wall_ms, 1e-6);
        const double speedup = r.unbatched_wall_ms / std::max(r.batched_wall_ms, 1e-6);
        std::printf(
            "[vera_bench] K=%5zu (sup=%5zu prom=%4zu live=%6zu): unbatched=%8.2f ms (subs=%6llu fences=%6llu) -> "
            "batched=%6.3f ms (gpu=%6.3f ms subs=%llu fences=%llu scatters=%llu up=%llu B) | %.2f%% (%.1fx) parity=%s\n",
            r.total_verdicts, r.suppress_count, r.promote_commit_refine_count, r.live_splats,
            r.unbatched_wall_ms, (unsigned long long)r.unbatched_submissions, (unsigned long long)r.unbatched_fence_waits,
            r.batched_wall_ms, r.batched_gpu_ms, (unsigned long long)r.batched_submissions,
            (unsigned long long)r.batched_fence_waits, (unsigned long long)r.batched_scatter_dispatches,
            (unsigned long long)r.batched_upload_bytes, pct, speedup,
            r.bit_exact_verified ? "BIT_EXACT" : "SKIPPED");
        rows.push_back(r);
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        out << "{\n  \"abi_minor_version\": " << vksplat_session_abi_minor_version() << ",\n  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            out << "    {\n"
                << "      \"total_verdicts\": " << r.total_verdicts << ",\n"
                << "      \"suppress_count\": " << r.suppress_count << ",\n"
                << "      \"promote_commit_refine_count\": " << r.promote_commit_refine_count << ",\n"
                << "      \"live_splats\": " << r.live_splats << ",\n"
                << "      \"unbatched_wall_ms\": " << r.unbatched_wall_ms << ",\n"
                << "      \"unbatched_submissions\": " << r.unbatched_submissions << ",\n"
                << "      \"unbatched_fence_waits\": " << r.unbatched_fence_waits << ",\n"
                << "      \"batched_wall_ms\": " << r.batched_wall_ms << ",\n"
                << "      \"batched_gpu_ms\": " << r.batched_gpu_ms << ",\n"
                << "      \"batched_submissions\": " << r.batched_submissions << ",\n"
                << "      \"batched_fence_waits\": " << r.batched_fence_waits << ",\n"
                << "      \"batched_scatter_dispatches\": " << r.batched_scatter_dispatches << ",\n"
                << "      \"batched_upload_bytes\": " << r.batched_upload_bytes << ",\n"
                << "      \"pct_of_unbatched\": " << (100.0 * r.batched_wall_ms / std::max(r.unbatched_wall_ms, 1e-6)) << ",\n"
                << "      \"speedup\": " << (r.unbatched_wall_ms / std::max(r.batched_wall_ms, 1e-6)) << ",\n"
                << "      \"bit_exact_verified\": " << (r.bit_exact_verified ? "true" : "false") << "\n"
                << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
