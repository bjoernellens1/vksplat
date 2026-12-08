#define NO_MAIN
#include "vertex_shader.slang"
#undef NO_MAIN

import strategy_utils;


// Input buffers
layout(binding=0) RWStructuredBuffer<float> xyz_ws;  // 3
layout(binding=1) RWStructuredBuffer<float4> sh_coeffs;  // 16*3
layout(binding=2) RWStructuredBuffer<float4> rotations;  // 4
layout(binding=3) RWStructuredBuffer<float4> scales_opacs;  // 4

layout(binding=4) StructuredBuffer<int> tiles_touched;

layout(binding=5) StructuredBuffer<float2> v_output_xy_vs;
layout(binding=6) StructuredBuffer<float4> v_output_inv_cov_vs;
layout(binding=7) StructuredBuffer<float> v_output_rgb;

// Optimizer buffers
layout(binding=8) RWStructuredBuffer<float> g_xyz_ws;  // 2*3
layout(binding=9) RWStructuredBuffer<float4> g_sh_coeffs_1;  // 16*3
layout(binding=10) RWStructuredBuffer<float4> g_sh_coeffs_2;  // 16*3
layout(binding=11) RWStructuredBuffer<float4> g_rotations;  // 2*4
layout(binding=12) RWStructuredBuffer<float4> g_scales_opacs;  // 2*4
layout(binding=13) StructuredBuffer<int32_t> group_ids;
layout(binding=14) StructuredBuffer<uint32_t> group_state;
layout(binding=15) StructuredBuffer<uint32_t> splat_state;
layout(binding=16) StructuredBuffer<float4> splat_anchor;  // (N, 2): [0]=(p_meas_xyz, w_depth), [1]=(normal_xyz, w_plane)
layout(binding=17) StructuredBuffer<uint32_t> active_indices;  // (active_splat_count,) compact non-frozen splat indices
// AGO-0 opt-in per-Gaussian telemetry: 2 float4s (8 floats) per Gaussian:
//   [2*i + 0] = (grad_norm, update_norm, predicted_gain, abs_proj_grad)  -- accumulated sums since reset
//   [2*i + 1] = (update_count, contrib_sum, last_step_updated, last_predicted_gain)
layout(binding=18) RWStructuredBuffer<float4> ago_telemetry;
layout(binding=19) StructuredBuffer<float> ago_contrib_step;   // per-step sum(T * alpha) from rasterize backward
layout(binding=20) StructuredBuffer<float> ago_abs_grad_step;  // per-step sum(length(dL_dmean2d_pixel))
layout(binding=21) StructuredBuffer<float> v_output_depths;    // per-Gaussian dL/dz_cam from depth loss
// Per-Gaussian parameter-permission bitmask (POS=1, SCALE=2, ROT=4, OPACITY=8, SH_DC=16, SH_REST=32)
layout(binding=22) StructuredBuffer<uint32_t> per_gaussian_param_masks;
// Device-side work-elimination counters: [0]=skipped_adam_ops, [1]=executed_adam_ops, [2]=skipped_grad_ops, [3]=executed_grad_ops
layout(binding=23) RWStructuredBuffer<uint32_t> work_elim_counters;
// W14: per-splat nonzero-gradient optimizer step counter (plain u32 RMW when (uniforms.ago_telemetry_enabled & 2u) != 0)
layout(binding=24) RWStructuredBuffer<uint32_t> prov_opt_counters;

static const uint32_t PG_MASK_POS     = 1u;
static const uint32_t PG_MASK_SCALE   = 2u;
static const uint32_t PG_MASK_ROT     = 4u;
static const uint32_t PG_MASK_OPACITY = 8u;
static const uint32_t PG_MASK_SH_DC   = 16u;
static const uint32_t PG_MASK_SH_REST = 32u;
static const uint32_t PG_MASK_ALL     = 63u;


// Adam optimizer

typedef vector<float,1> float1;

// "standard" Adam with bias correction (precomputed g1_sc, g2_sc)
__generic<let dim: int>
void optimizer_update(
    inout vector<float,dim> x, in vector<float,dim> v,
    inout vector<float,dim> g1, inout vector<float,dim> g2,
    float g1_sc, float g2_sc, vector<float,dim> lr
) {
    static const float beta_1 = 0.9;
    static const float beta_2 = 0.999;
    static const float eps = 1e-15;

    g1 = lerp(g1, v, 1.0-beta_1);
    g2 = lerp(g2, v*v, 1.0-beta_2);
    vector<float,dim> g1_t = g1 * g1_sc;
    vector<float,dim> g2_t = g2 * g2_sc;
    x = x - lr * g1_t / (sqrt(g2_t) + eps);
}


struct ShaderUniforms {
    uint32_t step;
    uint32_t active_sh;
    uint32_t num_splats;
    uint32_t image_size;  // upper 16 bit for height, lower for width
    float fx;
    float fy;
    float cx;
    float cy;
    float4 dist_coeffs;
    float lr_means;
    float lr_quats;
    float lr_scales;
    float lr_opacities;
    float reg_scale;
    float reg_opacity;
    float lr_sh_dc;
    float lr_sh_rest;
    float4x4 world_view_transform;
    uint32_t num_groups;
    uint32_t protect_locked_groups;
    uint32_t num_anchors;
    float normal_scale_cap;
    uint32_t active_splat_count;
    uint32_t use_active_index_dispatch;
    uint32_t ago_telemetry_enabled;
    uint32_t depth_loss_enabled;
    uint32_t ago_param_mask;
    uint32_t per_gaussian_param_mask_count;
};


#define GROUP_SIZE SUBGROUP_SIZE

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uniform ShaderUniforms uniforms
) {
    const uint active_sh = uniforms.active_sh & 0xff;
    const uint camera_model = uniforms.active_sh >> 8;
    const uint step = uniforms.step;
    const uint image_height = uniforms.image_size >> 16;
    const uint image_width = uniforms.image_size & ((1 << 16) - 1);
    const float4x4 world_view_transform = (uniforms.world_view_transform);

    const uint tid = dispatchThreadID.x;
    uint g_idx = tid;
    if (uniforms.use_active_index_dispatch != 0u) {
        if (tid >= uniforms.active_splat_count)
            return;
        g_idx = active_indices[tid];
    }

    if (g_idx >= uniforms.num_splats)
        return;
    // Per-splat evidence policy (Sub-Plan V17.7):
    // 0: PREDICTED_UNOBSERVED (freeze geom/opac), 1: OBSERVED_UNCERTAIN (trainable w/ strong geom + cautious opac),
    // 2: OBSERVED_TRAINABLE (full optimization), 3: METRIC_VERIFIED (full optimization, NOT frozen),
    // 4: CONTRADICTED (skip), 5: MEASURED_FREE (full optimization), 0xFFFFFFFF: fallback to group_state.
    bool imagined = false;
    bool uncertain_obs = false;
    bool is_surfel_2d = false;
    {
        const uint32_t raw_st = splat_state[g_idx];
        if (is_splat_frozen_invisible(raw_st))
            return;
        const uint32_t st = splat_base_state(raw_st);
        is_surfel_2d = is_splat_surfel_2d(raw_st);
        const int32_t gid = group_ids[g_idx];
        if (gid >= 0 && uint32_t(gid) < uniforms.num_groups) {
            const uint32_t gstate = group_state[gid];
            if (gstate == 3u || gstate == GROUP_STATE_EXCLUDED_RENDER)
                return;
            if (gstate == 2u && uniforms.protect_locked_groups != 0u)
                return;
        }
        if (st == SPLAT_STATE_CONTRADICTED)
            return;
        if (st == SPLAT_STATE_PREDICTED_UNOBSERVED) {
            imagined = true;
        } else if (st == SPLAT_STATE_OBSERVED_UNCERTAIN) {
            uncertain_obs = true;
        } else if (st == SPLAT_STATE_LEGACY_GROUP && gid >= 0 && uint32_t(gid) < uniforms.num_groups) {
            const uint32_t gstate = group_state[gid];
            imagined = (gstate == 1u);
        }
    }

    bool is_zero_grad = (tiles_touched[g_idx] == 0);

    // backward
    float2 v_out_xy_vs = is_zero_grad ? float2(0) : v_output_xy_vs[g_idx];
    float4 v_out_inv_cov_vs_opac = is_zero_grad ? float4(0) :
      v_output_inv_cov_vs[g_idx];
    float v_out_depths = (uniforms.depth_loss_enabled != 0u && !is_zero_grad) ? v_output_depths[g_idx] : 0.0f;
    float3 v_out_rgb = is_zero_grad ? float3(0) :
      float3(read_t3_float3(g_idx, v_output_rgb));

    if (!is_zero_grad) {
        is_zero_grad = all(v_out_xy_vs == 0.0f) && all(v_out_inv_cov_vs_opac == 0.0f) && all(v_out_rgb == 0.0f) && (v_out_depths == 0.0f);
    }

    // Freeze Adam momentum and regularization on unobserved steps (zero pixel differential)
    if (is_zero_grad)
        return;

    // Resolve effective per-parameter update permissions (combining global ago_param_mask
    // with optional per-Gaussian parameter-permission bitmask).
    const uint32_t pmask = uniforms.ago_param_mask;
    const bool use_pg_mask = (uniforms.per_gaussian_param_mask_count != 0u);
    const uint32_t pg_mask = use_pg_mask
        ? ((g_idx < uniforms.per_gaussian_param_mask_count) ? per_gaussian_param_masks[g_idx] : PG_MASK_ALL)
        : PG_MASK_ALL;

    const bool allow_pos     = !imagined && ((pmask & 1u) != 0u) && ((pg_mask & PG_MASK_POS) != 0u);
    const bool allow_rot     = !imagined && ((pmask & 2u) != 0u) && ((pg_mask & PG_MASK_ROT) != 0u);
    const bool allow_scale   = !imagined && ((pmask & 4u) != 0u) && ((pg_mask & PG_MASK_SCALE) != 0u);
    const bool allow_opac    = !imagined && ((pmask & 8u) != 0u) && ((pg_mask & PG_MASK_OPACITY) != 0u);
    const bool allow_sh_dc   = ((pmask & 16u) != 0u) && ((pg_mask & PG_MASK_SH_DC) != 0u);
    const bool allow_sh_rest = ((pmask & 16u) != 0u) && ((pg_mask & PG_MASK_SH_REST) != 0u);

    const bool any_allowed = allow_pos || allow_rot || allow_scale || allow_opac || allow_sh_dc || allow_sh_rest;
    if (!any_allowed) {
        if (use_pg_mask) {
            InterlockedAdd(work_elim_counters[0], 6u);
            InterlockedAdd(work_elim_counters[2], 2u);
        }
        return;
    }

    uint32_t local_skip_adam = 0u;
    uint32_t local_exec_adam = 0u;
    uint32_t local_skip_grad = 0u;
    uint32_t local_exec_grad = 1u;  // projection backward executed below

    // load stuff
    float3 loaded_scales = scales_opacs[g_idx].xyz;
    if (is_surfel_2d) {
        loaded_scales.z = 0.0f;
    }
    Gaussian_3D gauss = {
        read_mean(g_idx, xyz_ws),
        read_spherical_harmonics_coeffs(g_idx, sh_coeffs, active_sh),
        rotations[g_idx],
        loaded_scales,
        scales_opacs[g_idx].w
    };

    DifferentialPair<Gaussian_3D> v_gauss = diffPair(gauss);
    float3 v_xyz_ws = float3(0);
    float4 v_rotation = float4(0);
    float4 v_scale_opac = float4(0);

    {
        Camera cam = load_camera(world_view_transform,
            uniforms.fx, uniforms.fy, uniforms.cx, uniforms.cy, camera_model, uniforms.dist_coeffs,
            image_height, image_width);
        Splat_2D_Vertex v_splat = {
            float3(v_out_xy_vs, v_out_depths),  // xyz_vs
            v_out_rgb,  // rgb
            float3(0.0),  // cov_vs
            v_out_inv_cov_vs_opac,  // inv_cov_vs
            0.0  // det
        };
        DifferentialPair<Camera> v_cam = diffPair(cam);
        bwd_diff(project_gaussian_to_camera)(v_gauss, v_cam, active_sh, v_splat);
        v_xyz_ws = v_gauss.d.xyz_ws;
        v_rotation = v_gauss.d.rotations;
        v_scale_opac = float4(v_gauss.d.scales, v_gauss.d.opacities);
    }

    // Robust measured-surface geometric guidance: L_depth + L_normal + L_plane
    const bool allow_geom_grad = allow_pos || allow_rot || allow_scale;
    if (allow_geom_grad) {
        local_exec_grad += 1u;
        if (!imagined && g_idx < uniforms.num_anchors) {
            float4 anc0 = splat_anchor[2*g_idx + 0];  // (p_meas_xyz, w_depth)
            float4 anc1 = splat_anchor[2*g_idx + 1];  // (normal_xyz, w_plane)
            if (anc0.w > 0.0f) {
                float3 dp = gauss.xyz_ws - anc0.xyz;
                float dlen = length(dp);
                float huber = (dlen > 0.025f) ? (0.025f / dlen) : 1.0f;
                v_xyz_ws += (anc0.w * huber) * dp;
            }
            if (anc1.w > 0.0f) {
                float3 nrm = anc1.xyz;
                float nlen = length(nrm);
                if (nlen > 1e-5f) {
                    nrm /= nlen;
                    float dn = dot(nrm, gauss.xyz_ws - anc0.xyz);
                    v_xyz_ws += (2.0f * anc1.w * dn) * nrm;
                    if (is_surfel_2d) {
                        DifferentialPair<float4> dp_q = diffPair(gauss.rotations);
                        bwd_diff(surfel_normal_alignment_loss)(dp_q, nrm, 0.5f * anc1.w);
                        v_rotation += dp_q.d;
                    } else if (uniforms.normal_scale_cap > 0.0f && gauss.scales.z > uniforms.normal_scale_cap) {
                        v_scale_opac.z += anc1.w * (gauss.scales.z - uniforms.normal_scale_cap);
                    }
                }
            }
        }
    } else {
        local_skip_grad += 1u;
    }

    // optimizers
    const float f_step = float(uniforms.step);
    const float g1_sc = 1.0f / (1.0f - pow(0.9f, f_step));
    const float g2_sc = 1.0f / (1.0f - pow(0.999f, f_step));

    uint group_offset = g_idx % GROUP_SIZE;
    uint group_base = g_idx - group_offset;

    uint32_t g1_idx = 2*g_idx;
    uint32_t g2_idx = 2*g_idx+1;

    const bool collect_ago = (uniforms.ago_telemetry_enabled & 1u) != 0u;
    const bool collect_prov_opt = (uniforms.ago_telemetry_enabled & 2u) != 0u;
    float ago_grad_sq = 0.0f;
    float ago_upd_sq = 0.0f;
    float ago_pred_gain = 0.0f;

    // means (PG_MASK_POS = 1)
    if (allow_pos) {
        local_exec_adam += 1u;
        float3 x = gauss.xyz_ws;
        float3 x_old = x;
        float3 v = v_xyz_ws;
        float3 g1 = read_mean(g_idx, g_xyz_ws, 2, 0);
        float3 g2 = read_mean(g_idx, g_xyz_ws, 2, 1);
        optimizer_update(x, v, g1, g2, g1_sc, g2_sc, uniforms.lr_means);
        if (collect_ago) {
            float3 delta = x - x_old;
            ago_grad_sq += dot(v, v);
            ago_upd_sq += dot(delta, delta);
            ago_pred_gain += -dot(v, delta);
        }
        write_mean(x, g_idx, xyz_ws);
        write_mean(g1, g_idx, g_xyz_ws, 2, 0);
        write_mean(g2, g_idx, g_xyz_ws, 2, 1);
    } else {
        local_skip_adam += 1u;
    }

    // rotations (normalized, PG_MASK_ROT = 4)
    if (allow_rot) {
        local_exec_adam += 1u;
        float4 x = gauss.rotations;
        float4 x_old = x;
        float4 v = v_rotation; // TODO: should ideally project when NORMALIZE_QUATS_IN_OPTIMIZER is True
        float4 g1 = g_rotations[g1_idx];
        float4 g2 = g_rotations[g2_idx];
        optimizer_update(x, v, g1, g2, g1_sc, g2_sc, uniforms.lr_quats);
        float4 x_applied = bool(NORMALIZE_QUATS_IN_OPTIMIZER) ? normalize(x) : x;
        if (collect_ago) {
            float4 delta_q = x_applied - x_old;
            ago_grad_sq += dot(v, v);
            ago_upd_sq += dot(delta_q, delta_q);
            ago_pred_gain += -dot(v, delta_q);
        }
        rotations[g_idx] = x_applied;
        g_rotations[g1_idx] = g1;
        g_rotations[g2_idx] = g2;
    } else {
        local_skip_adam += 1u;
    }

    // scales (exp, PG_MASK_SCALE = 2) and opac (sigmoid, PG_MASK_OPACITY = 8)
    const bool upd_scale = allow_scale;
    const bool upd_opac  = allow_opac;
    local_exec_adam += (upd_scale ? 1u : 0u) + (upd_opac ? 1u : 0u);
    local_skip_adam += (upd_scale ? 0u : 1u) + (upd_opac ? 0u : 1u);
    if (upd_scale || upd_opac) {
        // load
        float4 x_orig = float4(gauss.scales, gauss.opacities);
        float4 x = x_orig;
        float4 v = float4(
            v_scale_opac.xyz + uniforms.reg_scale,
            v_scale_opac.w + uniforms.reg_opacity
        );
        float4 g1_orig = g_scales_opacs[g1_idx];
        float4 g2_orig = g_scales_opacs[g2_idx];
        float4 g1 = g1_orig;
        float4 g2 = g2_orig;

        // inverse map
        float4 u = float4(
            log(max(x.xyz, 1e-8)),  // scale: u = ln(x)
            log(max(x.w,1e-8) / max(1.0-x.w,1e-8))  // opacity: u = logit(x)
        );
        float4 u_old = u;
        float4 dLdu = float4(
            v.xyz * x.xyz,  // scale: dL/du = dL/dx * dx/du = v * x
            v.w * x.w*(1.0-x.w)  // opacity: dL/du = dL/dx * dx/du = v * x(1-x)
        );

        // update
        float opac_lr = uncertain_obs ? (0.25f * uniforms.lr_opacities) : uniforms.lr_opacities;
        float lr_sz = is_surfel_2d ? 0.0f : uniforms.lr_scales;
        float4 lr = float4(
            upd_scale ? uniforms.lr_scales : 0.0f,
            upd_scale ? uniforms.lr_scales : 0.0f,
            upd_scale ? lr_sz : 0.0f,
            upd_opac ? opac_lr : 0.0f
        );
        optimizer_update(u, dLdu, g1, g2, g1_sc, g2_sc, lr);
        if (collect_ago) {
            float4 delta_u = u - u_old;
            if (upd_scale) {
                ago_grad_sq += dot(dLdu.xyz, dLdu.xyz);
                ago_upd_sq += dot(delta_u.xyz, delta_u.xyz);
                ago_pred_gain += -dot(dLdu.xyz, delta_u.xyz);
            }
            if (upd_opac) {
                ago_grad_sq += dLdu.w * dLdu.w;
                ago_upd_sq += delta_u.w * delta_u.w;
                ago_pred_gain += -dLdu.w * delta_u.w;
            }
        }

        // map (no blanket opacity floor: false priors remain retractable!)
        x.xyz = upd_scale ? exp(u.xyz) : x_orig.xyz;
        if (upd_scale && is_surfel_2d) {
            x.z = 0.0f;
        }
        x.w = upd_opac ? (1.0 / (1.0+exp(-u.w))) : x_orig.w;

        // save (bit-exact preservation of masked-out components & Adam moments)
        scales_opacs[g_idx] = x;
        g_scales_opacs[g1_idx] = float4(upd_scale ? g1.xyz : g1_orig.xyz, upd_opac ? g1.w : g1_orig.w);
        g_scales_opacs[g2_idx] = float4(upd_scale ? g2.xyz : g2_orig.xyz, upd_opac ? g2.w : g2_orig.w);
    }

    // SH (PG_MASK_SH_DC = 16, PG_MASK_SH_REST = 32)
    local_exec_adam += (allow_sh_dc ? 1u : 0u) + (allow_sh_rest ? 1u : 0u);
    local_skip_adam += (allow_sh_dc ? 0u : 1u) + (allow_sh_rest ? 0u : 1u);
    if (allow_sh_dc || allow_sh_rest) {
        uint reorder_offset = g_idx % SH_REORDER_SIZE;
        uint reorder_base = g_idx - reorder_offset;

        float lr0 = uniforms.lr_sh_dc;
        float lr1 = uniforms.lr_sh_rest;
        uint num_sh = get_num_sh(uniforms.active_sh);
        int max_di = allow_sh_rest ? 12 : 1;
        for (int di = 0; di < max_di; di++) {
            uint cid = 12 * g_idx + di;
            uint bid = 12 * reorder_base + di * SH_REORDER_SIZE + reorder_offset;
            if (is_sh_skipped(uniforms.step, cid, num_sh))
                continue;

            const bool is_dc_slot = (di == 0);
            float4 lr = is_dc_slot
                ? float4(allow_sh_dc ? lr0 : 0.0f, allow_sh_dc ? lr0 : 0.0f, allow_sh_dc ? lr0 : 0.0f, allow_sh_rest ? lr1 : 0.0f)
                : float4(lr1);

            float4 x_orig = get_sh_coeff_4(gauss.sh_coeffs, di);
            float4 x = x_orig;
            float4 v = is_zero_grad ? float4(0) :
                get_sh_coeff_4(v_gauss.d.sh_coeffs, di);
            // default optimizer (Adam)
            float4 g1_orig = g_sh_coeffs_1[bid];
            float4 g2_orig = g_sh_coeffs_2[bid];
            float4 g1 = g1_orig;
            float4 g2 = g2_orig;
            optimizer_update(x, v, g1, g2, g1_sc, g2_sc, lr);
            if (is_dc_slot) {
                x = float4(allow_sh_dc ? x.xyz : x_orig.xyz, allow_sh_rest ? x.w : x_orig.w);
                g1 = float4(allow_sh_dc ? g1.xyz : g1_orig.xyz, allow_sh_rest ? g1.w : g1_orig.w);
                g2 = float4(allow_sh_dc ? g2.xyz : g2_orig.xyz, allow_sh_rest ? g2.w : g2_orig.w);
            }
            if (collect_ago) {
                float4 delta_sh = x - x_orig;
                ago_grad_sq += dot(v, v);
                ago_upd_sq += dot(delta_sh, delta_sh);
                ago_pred_gain += -dot(v, delta_sh);
            }
            sh_coeffs[bid] = x;
            g_sh_coeffs_1[bid] = g1;
            g_sh_coeffs_2[bid] = g2;
        }
    }

    if (use_pg_mask) {
        if (local_skip_adam > 0u) InterlockedAdd(work_elim_counters[0], local_skip_adam);
        if (local_exec_adam > 0u) InterlockedAdd(work_elim_counters[1], local_exec_adam);
        if (local_skip_grad > 0u) InterlockedAdd(work_elim_counters[2], local_skip_grad);
        if (local_exec_grad > 0u) InterlockedAdd(work_elim_counters[3], local_exec_grad);
    }

    if (collect_ago) {
        float g_norm = sqrt(ago_grad_sq);
        float u_norm = sqrt(ago_upd_sq);
        if (u_norm > 1e-12f || g_norm > 0.0f) {
            uint base = 2u * g_idx;
            float4 t0 = ago_telemetry[base + 0u];
            float4 t1 = ago_telemetry[base + 1u];
            t0.x += g_norm;
            t0.y += u_norm;
            t0.z += ago_pred_gain;
            t0.w += ago_abs_grad_step[g_idx];
            if (u_norm > 1e-12f) {
                t1.x += 1.0f;
                t1.z = f_step;
            }
            t1.y += ago_contrib_step[g_idx];
            t1.w = ago_pred_gain;
            ago_telemetry[base + 0u] = t0;
            ago_telemetry[base + 1u] = t1;
        }
    }

    if (collect_prov_opt) {
        prov_opt_counters[g_idx] = prov_opt_counters[g_idx] + 1u;
    }
}
