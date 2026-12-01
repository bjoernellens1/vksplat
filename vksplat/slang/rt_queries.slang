// Inline ray-query kernels (VK_KHR_ray_query; no SBT / hit groups). Ported from eligsir-native raytrace.slang and
// gaussian_raytrace.slang. All inputs and outputs live in device buffers; nothing is read back by the kernels.
//
// One TLAS holds up to two instances: the triangle BLAS (instance mask 0x1) and the Gaussian AABB BLAS (mask 0x2);
// every query selects its geometry with the ray cull mask.
//
// ENTRY 0: rt_nearest_hit      nearest triangle hit of arbitrary rays
// ENTRY 1: rt_gaussian_hit     nearest oriented-Gaussian hit (alpha threshold) of arbitrary rays
// ENTRY 2: rt_free_space       camera -> candidate point segments against the measured triangle proxy
// ENTRY 3: rt_donor_query      K tangent-plane rays from a surface sample against the Gaussian BLAS
#include "rt_common.slang"

#ifndef ENTRY
#define ENTRY 0
#endif

#define RT_MASK_TRIANGLES 1u
#define RT_MASK_GAUSSIANS 2u
// The triangle BLAS is built with VK_GEOMETRY_OPAQUE: force it, so no candidate stop ever reaches the shader, and
// skip the procedural (Gaussian) instance outright.
#define RT_TRIANGLE_FLAGS (RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES)

// Procedural-primitive loop shared by entries 1 and 3: returns the nearest Gaussian whose peak alpha along the ray
// clears the threshold. A candidate is committed only when it is nearer than the best hit so far, because
// CommitProceduralPrimitiveHit(t) requires t inside the ray's current [tmin, tmax]. Every commit shrinks the ray's
// TMax, so the traversal prunes all boxes behind the best hit so far (nearest-hit semantics need no first-hit exit).
#define RT_GAUSSIAN_TRACE(tlas, xyz_ws, rotations, scales_opacs, o, d, tmin, tmax, alpha_thr, out_t, out_idx) \
    { \
        RayDesc ray_; \
        ray_.Origin = (o); \
        ray_.Direction = (d); \
        ray_.TMin = (tmin); \
        ray_.TMax = (tmax); \
        float best_ = (tmax); \
        RayQuery<RAY_FLAG_SKIP_TRIANGLES> q_; \
        q_.TraceRayInline(tlas, RAY_FLAG_SKIP_TRIANGLES, RT_MASK_GAUSSIANS, ray_); \
        while (q_.Proceed()) { \
            if (q_.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { \
                uint g_ = q_.CandidatePrimitiveIndex(); \
                float4 so_ = rt_load4(scales_opacs, g_); \
                float ts_; \
                if (rt_gaussian_peak((o), (d), rt_load3(xyz_ws, g_), so_.xyz, rt_load4(rotations, g_), so_.w, \
                                     (tmin), best_, (alpha_thr), ts_)) { \
                    q_.CommitProceduralPrimitiveHit(ts_); \
                    best_ = ts_; \
                } \
            } \
        } \
        if (q_.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) { \
            out_t = q_.CommittedRayT(); \
            out_idx = int(q_.CommittedPrimitiveIndex()); \
        } else { \
            out_t = -1.0; \
            out_idx = -1; \
        } \
    }

#if ENTRY == 0

struct RtNearestUniforms {
    uint num_rays;
    uint cull_mask;
    float tmin;
    float tmax;
};

layout(binding=0) StructuredBuffer<float> origins;  // (R, 3)
layout(binding=1) StructuredBuffer<float> directions;  // (R, 3)
layout(binding=2) RWStructuredBuffer<float> out_t;  // (R,) -1: miss
layout(binding=3) RWStructuredBuffer<int> out_prim;  // (R,) primitive index inside its instance
layout(binding=4) RWStructuredBuffer<int> out_inst;  // (R,) instance custom index
layout(binding=5) RaytracingAccelerationStructure tlas;

[numthreads(256, 1, 1)]
void main(uint3 thread_id : SV_DispatchThreadID, uniform RtNearestUniforms u) {
    const uint i = thread_id.x;
    if (i >= u.num_rays)
        return;
    RayDesc ray;
    ray.Origin = rt_load3(origins, i);
    ray.Direction = rt_load3(directions, i);
    ray.TMin = u.tmin;
    ray.TMax = u.tmax;
    RayQuery<RT_TRIANGLE_FLAGS> q;
    q.TraceRayInline(tlas, RT_TRIANGLE_FLAGS, u.cull_mask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        out_t[i] = q.CommittedRayT();
        out_prim[i] = int(q.CommittedPrimitiveIndex());
        out_inst[i] = int(q.CommittedInstanceID());
    } else {
        out_t[i] = -1.0;
        out_prim[i] = -1;
        out_inst[i] = -1;
    }
}

#endif  // ENTRY == 0


#if ENTRY == 1

struct RtGaussianUniforms {
    uint num_rays;
    float tmin;
    float tmax;
    float alpha_thr;
};

layout(binding=0) StructuredBuffer<float> origins;  // (R, 3)
layout(binding=1) StructuredBuffer<float> directions;  // (R, 3)
layout(binding=2) StructuredBuffer<float> xyz_ws;  // (N, 3) live splat buffers
layout(binding=3) StructuredBuffer<float> rotations;  // (N, 4)
layout(binding=4) StructuredBuffer<float> scales_opacs;  // (N, 4)
layout(binding=5) RWStructuredBuffer<float> out_t;  // (R,) -1: miss
layout(binding=6) RWStructuredBuffer<int> out_idx;  // (R,) splat index, -1: miss
layout(binding=7) RWStructuredBuffer<float> out_normal;  // (R, 3) surfel normal proxy facing the ray origin
layout(binding=8) RaytracingAccelerationStructure tlas;

[numthreads(256, 1, 1)]
void main(uint3 thread_id : SV_DispatchThreadID, uniform RtGaussianUniforms u) {
    const uint i = thread_id.x;
    if (i >= u.num_rays)
        return;
    float3 o = rt_load3(origins, i);
    float3 d = rt_load3(directions, i);
    float t;
    int idx;
    RT_GAUSSIAN_TRACE(tlas, xyz_ws, rotations, scales_opacs, o, d, u.tmin, u.tmax, u.alpha_thr, t, idx);
    out_t[i] = t;
    out_idx[i] = idx;
    float3 n = float3(0.0);
    if (idx >= 0)
        n = rt_normal_proxy(rt_load4(scales_opacs, uint(idx)).xyz, rt_load4(rotations, uint(idx)), d);
    out_normal[3 * i + 0] = n.x;
    out_normal[3 * i + 1] = n.y;
    out_normal[3 * i + 2] = n.z;
}

#endif  // ENTRY == 1


#if ENTRY == 2

// class codes (out_class): 0 no surface along the ray (unknown), 1 the segment is blocked before the point
// (occluded = unknown, never support), 2 a surface within eps of the point (support), 3 the nearest surface lies
// beyond the point (the camera saw through it: free-space violation).
struct RtFreeSpaceUniforms {
    uint num_points;
    uint num_cams;
    float eps;
    float tmax;
    float tmin;
};

layout(binding=0) StructuredBuffer<float> points;  // (M, 3)
layout(binding=1) StructuredBuffer<float> cams;  // (C, 3)
layout(binding=2) RWStructuredBuffer<float> out_t;  // (M, C) hit distance from the camera, -1: no hit
layout(binding=3) RWStructuredBuffer<int> out_class;  // (M, C)
layout(binding=4) RaytracingAccelerationStructure tlas;

[numthreads(256, 1, 1)]
void main(uint3 thread_id : SV_DispatchThreadID, uniform RtFreeSpaceUniforms u) {
    const uint i = thread_id.x;
    if (i >= u.num_points * u.num_cams)
        return;
    const uint m = i / u.num_cams;
    const uint c = i % u.num_cams;
    float3 o = rt_load3(cams, c);
    float3 v = rt_load3(points, m) - o;
    float len = length(v);
    if (!(len > 1e-6)) {
        out_t[i] = -1.0;
        out_class[i] = 0;
        return;
    }
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = v / len;
    ray.TMin = u.tmin;
    ray.TMax = max(u.tmax, len + 2.0 * u.eps);
    RayQuery<RT_TRIANGLE_FLAGS> q;
    q.TraceRayInline(tlas, RT_TRIANGLE_FLAGS, RT_MASK_TRIANGLES, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float t = q.CommittedRayT();
        out_t[i] = t;
        out_class[i] = (t < len - u.eps) ? 1 : ((t <= len + u.eps) ? 2 : 3);
    } else {
        out_t[i] = -1.0;
        out_class[i] = 0;
    }
}

#endif  // ENTRY == 2


#if ENTRY == 3

struct RtDonorUniforms {
    uint num_points;
    uint num_rays;
    float tmin;
    float tmax;
    float alpha_thr;
    float phase;
    float lift;
};

layout(binding=0) StructuredBuffer<float> points;  // (M, 3)
layout(binding=1) StructuredBuffer<float> normals;  // (M, 3)
layout(binding=2) StructuredBuffer<float> xyz_ws;  // (N, 3)
layout(binding=3) StructuredBuffer<float> rotations;  // (N, 4)
layout(binding=4) StructuredBuffer<float> scales_opacs;  // (N, 4)
layout(binding=5) RWStructuredBuffer<int> out_idx;  // (M, K) donor splat index, -1: none
layout(binding=6) RWStructuredBuffer<float> out_dist;  // (M, K) distance along the ray, -1: none
layout(binding=7) RaytracingAccelerationStructure tlas;

[numthreads(256, 1, 1)]
void main(uint3 thread_id : SV_DispatchThreadID, uniform RtDonorUniforms u) {
    const uint i = thread_id.x;
    if (i >= u.num_points * u.num_rays)
        return;
    const uint m = i / u.num_rays;
    const uint k = i % u.num_rays;
    float3 n = normalize(rt_load3(normals, m));
    float3 a = abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 t1 = normalize(cross(n, a));
    float3 t2 = cross(n, t1);
    float ang = (float(k) + u.phase) * (RT_TWO_PI / float(u.num_rays));
    float3 d = cos(ang) * t1 + sin(ang) * t2;
    float3 o = rt_load3(points, m) + u.lift * n;
    float t;
    int idx;
    RT_GAUSSIAN_TRACE(tlas, xyz_ws, rotations, scales_opacs, o, d, u.tmin, u.tmax, u.alpha_thr, t, idx);
    out_idx[i] = idx;
    out_dist[i] = t;
}

#endif  // ENTRY == 3
