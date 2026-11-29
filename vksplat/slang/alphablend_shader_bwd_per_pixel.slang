#define SUBGROUP_REDUCE_BEFORE_ATOMIC 1
#define SKIP_ZERO_IN_ATOMIC 1


#if SHARED_STRUCT
groupshared Splat_2D_AlphaBlend collected_splats[TILE_SIZE];
#else
groupshared float2 collected_xy_vs[TILE_SIZE];
groupshared float4 collected_inv_cov_vs_opacity[TILE_SIZE];
#endif

groupshared uint32_t collected_idx[TILE_SIZE];
groupshared float collected_depths[TILE_SIZE];

groupshared float subgroup_shared[TILE_SIZE];
groupshared uint tile_has_active_splat;


layout(binding=0) StructuredBuffer<int32_t> sorted_gauss_idx;
layout(binding=1) StructuredBuffer<int32_t> tile_ranges;
layout(binding=2) StructuredBuffer<float2> xy_vs;
layout(binding=3) StructuredBuffer<float4> inv_cov_vs_opacity;
layout(binding=4) StructuredBuffer<float> rgb;
layout(binding=5) StructuredBuffer<float4> final_pixel_state;
layout(binding=6) StructuredBuffer<int32_t> n_contributors;
layout(binding=7) StructuredBuffer<float4> v_current_pixel_state;

layout(binding=8) RWByteAddressBuffer v_xy_vs;
layout(binding=9) RWByteAddressBuffer v_inv_cov_vs_opacity;
layout(binding=10) RWByteAddressBuffer v_rgb;
layout(binding=11) StructuredBuffer<uint32_t> active_tiles;  // compacted tile list when uniforms.use_tile_list
layout(binding=12) StructuredBuffer<int32_t> group_ids;     // read only when uniforms.freeze_flags != 0
layout(binding=13) StructuredBuffer<uint32_t> group_state;
layout(binding=14) StructuredBuffer<uint32_t> splat_state;
layout(binding=15) RWByteAddressBuffer out_ago_contrib;
layout(binding=16) RWByteAddressBuffer out_ago_abs_grad;
layout(binding=17) StructuredBuffer<float> depths;
layout(binding=18) StructuredBuffer<float4> final_depth_state;
layout(binding=19) StructuredBuffer<uint> train_depth_weight;
layout(binding=20) RWByteAddressBuffer out_v_depths;
layout(binding=21) RWStructuredBuffer<uint32_t> out_ago_gpu_counters; // S104: written only when (uniforms.render_exclude_flags & 4u) != 0

[shader("compute")]
[numthreads(TILE_WIDTH, TILE_HEIGHT, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID,
    uniform Uniforms uniforms
) {
    const uint32_t H = uniforms.image_height;
    const uint32_t W = uniforms.image_width;
    const uint grid_width = uniforms.grid_width;

    uint tile_idx = uniforms.use_tile_list != 0 ? active_tiles[groupID.x] : groupID.y * grid_width + groupID.x;
    uint2 pix_coord = uniforms.use_tile_list != 0 ?
        uint2(tile_idx % grid_width, tile_idx / grid_width) * uint2(TILE_WIDTH, TILE_HEIGHT) + groupThreadID.xy :
        dispatchThreadID.xy;
    uint32_t tile_idx_start = tile_ranges[tile_idx];
    uint32_t tile_idx_end = tile_ranges[tile_idx+1];

    uint32_t thread_rank = groupThreadID.y * TILE_WIDTH + groupThreadID.x;
    uint32_t block_size = TILE_HEIGHT * TILE_WIDTH;

    if (tile_idx_start >= tile_idx_end)
        return;

    // S104: Active-tile backward early-exit — skip frozen-only tiles before reading pixel buffers.
    // Mixed tiles (at least one splat with freeze != 2) fall through and preserve exact occlusion.
    if (uniforms.freeze_flags != 0u) {
        if (thread_rank == 0u) {
            tile_has_active_splat = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        bool local_has_active = false;
        for (uint32_t s = tile_idx_start + thread_rank; s < tile_idx_end; s += block_size) {
            int32_t g_id = sorted_gauss_idx[s];
            if (splat_freeze_mode(g_id, uniforms.freeze_flags, uniforms.num_groups, group_ids, group_state, splat_state) != 2u) {
                local_has_active = true;
                break;
            }
        }
        if (WaveActiveAnyTrue(local_has_active) && WaveIsFirstLane()) {
            InterlockedOr(tile_has_active_splat, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (tile_has_active_splat == 0u) {
            if ((uniforms.render_exclude_flags & 4u) != 0u && thread_rank == 0u) {
                InterlockedAdd(out_ago_gpu_counters[3], 1u);
            }
            return;
        }
    }
    if ((uniforms.render_exclude_flags & 4u) != 0u && thread_rank == 0u) {
        InterlockedAdd(out_ago_gpu_counters[2], 1u);
    }

    float4 d_current_pixel_state;

    // Load the final pixel state.
    bool is_inside = (pix_coord.x < W && pix_coord.y < H);
    int rounds = ((tile_idx_end - tile_idx_start + block_size - 1) / block_size);

    int splats_left_to_process = tile_idx_end - tile_idx_start;
    uint32_t current_splat_offset = tile_idx_end - tile_idx_start;

    const bool ago_enabled = (uniforms.ago_telemetry_enabled != 0u);
    const bool depth_enabled = (uniforms.depth_loss_scale > 0.0f);

    float4 current_pixel_state = float4(0.0);
    int32_t n_contrib_fwd = 0;
    float d_exp_pix = 0.0f;
    float g_D_eff = 0.0f;
    float v_T_depth = 0.0f;
    if (is_inside) {
        uint32_t pix_id = pix_coord.y * W + pix_coord.x;
        current_pixel_state = final_pixel_state[pix_id];
        n_contrib_fwd = n_contributors[pix_id];
        d_current_pixel_state = v_current_pixel_state[pix_id];
        if (depth_enabled) {
            float4 pd = final_depth_state[pix_id];
            float d_exp_norm = pd.x;
            float acc_alpha = pd.z;
            float2 dw = sample_train_depth(pix_coord, W, H, uniforms, train_depth_weight);
            if (dw.x > 0.0f && dw.y > 0.0f && acc_alpha > 0.1f) {
                float d_exp_m = d_exp_norm * uniforms.depth_inv_scale;
                float r = d_exp_m - dw.x;
                float delta = uniforms.depth_huber_delta;
                float d_huber = clamp(r, -delta, delta) / delta;
                float g_D_norm = (uniforms.depth_loss_scale * dw.y * d_huber) * uniforms.depth_inv_scale;
                g_D_eff = g_D_norm / acc_alpha;
                d_exp_pix = d_exp_norm;
            }
        }
    }

    // Subgroup-first early contributor bound (ported from eligsir-native 06_alpha_backward:m5_subgroup_first)
    int32_t subgroup_max_n_contrib = WaveActiveMax(is_inside ? n_contrib_fwd : 0);
    uint subgroup_idx = thread_rank / SUBGROUP_SIZE;
    uint lane_id = thread_rank % SUBGROUP_SIZE;
    if (WaveIsFirstLane()) {
        subgroup_shared[subgroup_idx] = float(subgroup_max_n_contrib);
    }
    GroupMemoryBarrierWithGroupSync();
    int32_t tile_max_n_contrib = int32_t(WaveActiveMax(
        (lane_id < (TILE_SIZE / SUBGROUP_SIZE)) ? subgroup_shared[lane_id] : 0.0f
    ));
    GroupMemoryBarrierWithGroupSync();
    tile_idx_end = tile_idx_start + uint32_t(min(int32_t(tile_idx_end - tile_idx_start), max(tile_max_n_contrib, 0)));
    rounds = int((tile_idx_end - tile_idx_start + block_size - 1) / block_size);
    splats_left_to_process = int(tile_idx_end - tile_idx_start);
    current_splat_offset = tile_idx_end - tile_idx_start;

    float2 center_pix_coord = pix_coord;

    for (int i = 0; i < rounds; i++)
    {
        // Collectively fetch per-Gaussian data from global to shared
        int progress = i * int(block_size) + int(thread_rank);
        if (tile_idx_start + uint32_t(progress) < tile_idx_end)
        {
            uint32_t coll_id = uint32_t(sorted_gauss_idx[tile_idx_end - uint32_t(progress) - 1]);
            collected_idx[thread_rank] = coll_id;
            collected_splats[thread_rank] = load_splat_alphablend(coll_id, xy_vs, inv_cov_vs_opacity, rgb);
            if (depth_enabled) {
                collected_depths[thread_rank] = depths[coll_id];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        int batch_count = min(int(block_size), splats_left_to_process);
        for (int j = 0; j < batch_count; j++)
        {
            current_splat_offset--;
            if (int32_t(current_splat_offset) >= subgroup_max_n_contrib)
                continue;

            uint32_t g_idx = collected_idx[j];
            // wave-uniform: every lane processes the same splat j
            const uint freeze = splat_freeze_mode(int32_t(g_idx), uniforms.freeze_flags, uniforms.num_groups, group_ids, group_state, splat_state);
            DifferentialPair<Splat_2D_AlphaBlend> dp_g;
            #if EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD
                float2 d_xy_vs = float2(0.0);
                float4 d_inv_cov_vs_opacity = float4(0.0);
                float3 d_rgb = float3(0.0);
                float d_depth = 0.0;
                float ago_contrib = 0.0;
                float ago_abs_grad = 0.0;
            #endif

            bool active = false;
            if (is_inside && int32_t(current_splat_offset) < n_contrib_fwd) {
                Splat_2D_AlphaBlend g = collected_splats[j];

                float4 gauss_rgba = evaluate_splat(g, center_pix_coord);
                if (gauss_rgba.a >= ALPHA_THRESHOLD) {
                    active = true;
                    // Undo pixel state
                    current_pixel_state = undo_pixel_state(current_pixel_state, gauss_rgba);
                    float T_i = current_pixel_state.a;
                    float alpha_i = gauss_rgba.a;

                    // Back-prop automatically through blending and gaussian evaluation.
                    dp_g = diffPair(g);
                    DifferentialPair<float4> dp_gauss_rgba = diffPair(gauss_rgba);
                    DifferentialPair<float4> dp_current_pixel_state = diffPair(current_pixel_state);

                    bwd_diff(update_pixel_state)(dp_current_pixel_state, dp_gauss_rgba, d_current_pixel_state);
                    d_current_pixel_state = dp_current_pixel_state.getDifferential();
                    float4 d_gauss_rgba = dp_gauss_rgba.d;
                    if (depth_enabled && g_D_eff != 0.0f) {
                        float z_i = collected_depths[j];
                        float depth_d = g_D_eff * (z_i - d_exp_pix);
                        float d_alpha_depth = T_i * (depth_d - v_T_depth);
                        v_T_depth = v_T_depth * (1.0f - alpha_i) + alpha_i * depth_d;
                        d_gauss_rgba.a += d_alpha_depth;
                        d_depth = T_i * alpha_i * g_D_eff;
                    }
                    if (freeze != 2) {  // protected LOCKED: the recurrence above is all that is needed
                        bwd_diff(evaluate_splat)(dp_g, center_pix_coord, d_gauss_rgba);
                        d_xy_vs = dp_g.d.xy_vs;
                        d_inv_cov_vs_opacity = dp_g.d.inv_cov_vs_opacity;
                        d_rgb = dp_g.d.rgb;
                    }
                    if (ago_enabled) {
                        ago_contrib = T_i * alpha_i;
                        if (freeze == 0) {
                            ago_abs_grad = length(d_xy_vs);
                        }
                    }
                }
            }

            // Skip all 9 subgroup reductions and atomics if no lane in this subgroup contributed to splat j
            if (freeze == 2 || !WaveActiveAnyTrue(active))
                continue;

            // add back
        #if EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD

          #if SUBGROUP_REDUCE_BEFORE_ATOMIC
            #define subgroupSumF32(temp, val) \
                temp = WaveActiveSum(val);
          #else
            #define subgroupSumF32(temp, val) \
                temp = val;
          #endif

          #if SKIP_ZERO_IN_ATOMIC
            #define ifNonZero(x) if (x != 0.0)
          #else
            #define ifNonZero(x)
          #endif

            float temp_p0, temp_p1;
            float temp_s0, temp_s1, temp_s2, temp_s3;
            float temp_c0, temp_c1, temp_c2;
            float temp_d = 0.0;
            float temp_ago_c = 0.0;
            float temp_ago_g = 0.0;
            temp_p0 = 0.0; temp_p1 = 0.0; temp_s0 = 0.0; temp_s1 = 0.0; temp_s2 = 0.0; temp_s3 = 0.0;
            if (freeze == 0) {
                subgroupSumF32(temp_p0, d_xy_vs.x);
                subgroupSumF32(temp_p1, d_xy_vs.y);
                subgroupSumF32(temp_s0, d_inv_cov_vs_opacity.x);
                subgroupSumF32(temp_s1, d_inv_cov_vs_opacity.y);
                subgroupSumF32(temp_s2, d_inv_cov_vs_opacity.z);
                subgroupSumF32(temp_s3, d_inv_cov_vs_opacity.w);
                if (depth_enabled) {
                    subgroupSumF32(temp_d, d_depth);
                }
                if (ago_enabled) {
                    subgroupSumF32(temp_ago_g, ago_abs_grad);
                }
            }
            if (ago_enabled) {
                subgroupSumF32(temp_ago_c, ago_contrib);
            }
            subgroupSumF32(temp_c0, float(d_rgb.x));
            subgroupSumF32(temp_c1, float(d_rgb.y));
            subgroupSumF32(temp_c2, float(d_rgb.z));
          #if SUBGROUP_REDUCE_BEFORE_ATOMIC
            if (WaveIsFirstLane()) {
          #else
            if (true) {
          #endif
              #if USE_EMULATED_F32_ATOMIC
                #define _ATOMIC_ADD(buffer, address, value) \
                    ifNonZero(value) AtomicAddFloat(buffer, (address)*sizeof(float), value);
              #else
                #define _ATOMIC_ADD(buffer, address, value) \
                    ifNonZero(value) buffer.InterlockedAddF32((address)*sizeof(float), value);
              #endif
                _ATOMIC_ADD(v_xy_vs, 2*g_idx+0, temp_p0);
                _ATOMIC_ADD(v_xy_vs, 2*g_idx+1, temp_p1);
                _ATOMIC_ADD(v_inv_cov_vs_opacity, 4*g_idx+0, temp_s0);
                _ATOMIC_ADD(v_inv_cov_vs_opacity, 4*g_idx+1, temp_s1);
                _ATOMIC_ADD(v_inv_cov_vs_opacity, 4*g_idx+2, temp_s2);
                _ATOMIC_ADD(v_inv_cov_vs_opacity, 4*g_idx+3, temp_s3);
                _ATOMIC_ADD(v_rgb, 3*g_idx+0, temp_c0);
                _ATOMIC_ADD(v_rgb, 3*g_idx+1, temp_c1);
                _ATOMIC_ADD(v_rgb, 3*g_idx+2, temp_c2);
                if (depth_enabled) {
                    _ATOMIC_ADD(out_v_depths, g_idx, temp_d);
                }
                if (ago_enabled) {
                    _ATOMIC_ADD(out_ago_contrib, g_idx, temp_ago_c);
                    _ATOMIC_ADD(out_ago_abs_grad, g_idx, temp_ago_g);
                }
            }

        #endif  // EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD
        }
        splats_left_to_process -= int(block_size);
        if (i + 1 < rounds)
            GroupMemoryBarrierWithGroupSync();
    }
}
