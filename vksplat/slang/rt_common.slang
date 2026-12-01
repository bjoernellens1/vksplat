// Shared helpers of the ray-query kernels (rt_aabb.slang, rt_queries.slang).
//
// The live splat buffers hold ACTIVATED values (the optimizer keeps log-scale / logit-opacity only inside its own
// Adam state): `scales_opacs = (sx, sy, sz, opacity)` with sx..sz the linear standard deviations along the local
// axes and opacity in [0, 1]; `rotations` is a (w, x, y, z) quaternion that is NOT normalized in storage (the
// projection kernel normalizes it, so does this code); `xyz_ws` is 3 packed floats per splat.

#define RT_TWO_PI 6.283185307179586

// columns of the rotation matrix R (local -> world), same convention as utils.slang::quat_to_rotmat(normalize(q))
struct RtRot {
    float3 c0;
    float3 c1;
    float3 c2;
};

RtRot rt_rot(float4 q_raw) {
    float4 q = normalize(q_raw);
    float r = q.x, x = q.y, y = q.z, z = q.w;
    RtRot R;
    R.c0 = float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y));
    R.c1 = float3(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x));
    R.c2 = float3(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y));
    return R;
}

// world -> local frame of the Gaussian (R^T v)
float3 rt_to_local(RtRot R, float3 v) {
    return float3(dot(R.c0, v), dot(R.c1, v), dot(R.c2, v));
}

float3 rt_load3(StructuredBuffer<float> buf, uint i) {
    return float3(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]);
}

float4 rt_load4(StructuredBuffer<float> buf, uint i) {
    return float4(buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]);
}

// Peak response of one oriented Gaussian along a ray (3DGRT/GOF convention): in the Gaussian's scaled local
// frame og/rg the ray is og + t rg, the peak is at t* = -B/A and the alpha there is opacity * exp(-d2/2) with
// d2 = |og x rg|^2 / A (the Lagrange form, free of the cancellation in C - B^2/A).
// Returns true when t* lies in (tmin, tmax) and alpha >= alpha_thr. The cheap range test runs before the
// cross product / exp, so a candidate whose peak is behind the current best hit costs no transcendental.
bool rt_gaussian_peak(
    float3 o, float3 d, float3 mean, float3 scale, float4 quat, float opacity,
    float tmin, float tmax, float alpha_thr, out float t_star
) {
    t_star = 0.0;
    float3 s = max(scale, float3(1e-8));
    RtRot R = rt_rot(quat);
    float3 og = rt_to_local(R, o - mean) / s;
    float3 rg = rt_to_local(R, d) / s;
    float A = dot(rg, rg);
    if (!(A > 1e-12))
        return false;
    t_star = -dot(og, rg) / A;
    if (!(t_star > tmin && t_star < tmax))
        return false;
    float3 cr = cross(og, rg);
    float d2 = dot(cr, cr) / A;
    return opacity * exp(-0.5 * d2) >= alpha_thr;
}

// Half-extent multiplier (in sigmas) outside which a Gaussian of peak opacity `opacity` is below alpha_min: the
// exact bound of {x : opacity * exp(-m2(x)/2) >= alpha_min} is m <= sqrt(2 ln(opacity / alpha_min)). It is
// clamped to [0, k_sigma]; a tiny relative margin absorbs float rounding. alpha_min <= 0 keeps plain k_sigma.
float rt_alpha_extent(float opacity, float alpha_min, float k_sigma) {
    if (!(alpha_min > 0.0))
        return k_sigma;
    float k = sqrt(max(2.0 * log(max(opacity, 1e-30) / alpha_min), 0.0));
    return min(k * 1.002 + 1e-3, k_sigma);
}

// unit axis of the Gaussian with the smallest scale (the surfel normal), flipped to face the ray origin
float3 rt_normal_proxy(float3 scale, float4 quat, float3 ray_dir) {
    RtRot R = rt_rot(quat);
    float3 n = R.c0;
    float smin = scale.x;
    if (scale.y < smin) { smin = scale.y; n = R.c1; }
    if (scale.z < smin) { n = R.c2; }
    return dot(n, ray_dir) > 0.0 ? -n : n;
}
