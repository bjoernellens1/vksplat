// Conservative k-sigma world-space AABB of every live Gaussian, written straight into the VkAabbPositionsKHR
// buffer the acceleration-structure build reads (6 floats per splat: min.xyz, max.xyz). No readback.
//
// Half extent along world axis k of the oriented ellipsoid {x : |S^-1 R^T (x - mu)| <= K}:
//   K * sqrt(sum_j (R[k][j] * s_j)^2).
// With alpha_min > 0 the multiplier is per splat, k_i = min(k_sigma, sqrt(2 ln(opacity_i / alpha_min))): outside that
// ellipsoid the Gaussian's alpha is below alpha_min, so a query with alpha_thr >= alpha_min cannot hit there. Splats
// with opacity < alpha_min are culled like inactive ones.
// A splat that is inactive (opacity below max(`opacity_min`, `alpha_min`), non-finite parameters, or masked out by `eligible`)
// gets a ZERO-extent box at its mean instead of a NaN box: it stays a valid BVH leaf that the query kernels
// reject on their own opacity test, and it cannot poison the node bounds.
#include "rt_common.slang"

struct RtAabbUniforms {
    uint num_splats;
    uint use_eligible;
    float k_sigma;
    float opacity_min;
    float alpha_min;   // > 0: opacity-aware extent + cull of splats whose peak alpha is below it (exact for queries with alpha_thr >= alpha_min)
};

layout(binding=0) StructuredBuffer<float> xyz_ws;  // (N, 3)
layout(binding=1) StructuredBuffer<float> rotations;  // (N, 4)
layout(binding=2) StructuredBuffer<float> scales_opacs;  // (N, 4)
layout(binding=3) StructuredBuffer<uint32_t> eligible;  // (N,) or (1,); read only if use_eligible
layout(binding=4) RWStructuredBuffer<float> aabbs;  // (N, 6)

[numthreads(256, 1, 1)]
void main(
    uint3 thread_id : SV_DispatchThreadID,
    uniform RtAabbUniforms u
) {
    const uint i = thread_id.x;
    if (i >= u.num_splats)
        return;

    float3 mean = rt_load3(xyz_ws, i);
    float4 q = rt_load4(rotations, i);
    float4 so = rt_load4(scales_opacs, i);
    float3 s = so.xyz;

    bool ok = all(isfinite(mean)) && all(isfinite(q)) && all(isfinite(s)) && isfinite(so.w)
        && so.w >= max(u.opacity_min, u.alpha_min) && dot(q, q) > 1e-20;
    if (u.use_eligible != 0u && eligible[i] == 0u)
        ok = false;
    if (!all(isfinite(mean)))
        mean = float3(0.0);

    float3 half_ext = float3(0.0);
    if (ok) {
        RtRot R = rt_rot(q);
        float3 s2 = s * s;
        half_ext = rt_alpha_extent(so.w, u.alpha_min, u.k_sigma) * float3(
            sqrt(R.c0.x * R.c0.x * s2.x + R.c1.x * R.c1.x * s2.y + R.c2.x * R.c2.x * s2.z),
            sqrt(R.c0.y * R.c0.y * s2.x + R.c1.y * R.c1.y * s2.y + R.c2.y * R.c2.y * s2.z),
            sqrt(R.c0.z * R.c0.z * s2.x + R.c1.z * R.c1.z * s2.y + R.c2.z * R.c2.z * s2.z));
    }
    float3 lo = mean - half_ext;
    float3 hi = mean + half_ext;
    aabbs[6 * i + 0] = lo.x;
    aabbs[6 * i + 1] = lo.y;
    aabbs[6 * i + 2] = lo.z;
    aabbs[6 * i + 3] = hi.x;
    aabbs[6 * i + 4] = hi.y;
    aabbs[6 * i + 5] = hi.z;
}
