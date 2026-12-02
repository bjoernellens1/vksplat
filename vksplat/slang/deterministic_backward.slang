struct Uniforms {
    uint intersections;
    uint rows;
    uint ordinal_bits;
#if DETERMINISTIC_TILE_WINDOW
    uint first_intersection;
    uint carry;
#endif
};

#if ENTRY == 0
layout(binding=0) StructuredBuffer<int32_t> sorted_rows;
layout(binding=1) RWStructuredBuffer<uint> sidecar_keys;
layout(binding=2) RWStructuredBuffer<int32_t> sidecar_ordinals;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform Uniforms u) {
    const uint ordinal = id.x;
    if (ordinal >= u.intersections)
        return;
    uint source = ordinal;
#if DETERMINISTIC_TILE_WINDOW
    source += u.first_intersection;
#endif
    sidecar_keys[ordinal] = (uint(sorted_rows[source]) << u.ordinal_bits) | ordinal;
    sidecar_ordinals[ordinal] = int32_t(ordinal);
}
#else
layout(binding=0) StructuredBuffer<uint> sorted_sidecar_keys;
layout(binding=1) StructuredBuffer<int32_t> sorted_sidecar_ordinals;
layout(binding=2) StructuredBuffer<float> intersection_partials;
layout(binding=3) RWStructuredBuffer<float> v_xy;
layout(binding=4) RWStructuredBuffer<float> v_inv_cov_opacity;
layout(binding=5) RWStructuredBuffer<float> v_rgb;
#if DETERMINISTIC_PACKED_DEPTH
layout(binding=6) RWStructuredBuffer<float> v_depths;
static const uint COMPONENTS = 10;
#else
static const uint COMPONENTS = 9;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform Uniforms u) {
    const uint row = id.x;
    if (row >= u.rows)
        return;

    uint begin = 0;
    uint end = u.intersections;
    while (begin < end) {
        const uint mid = begin + (end - begin) / 2;
        if ((sorted_sidecar_keys[mid] >> u.ordinal_bits) < row)
            begin = mid + 1;
        else
            end = mid;
    }

    // Each row has one writer. Ascending global ordinal is ascending tile;
    // preflight rejects duplicate rows within one tile before emission.
    precise float sums[COMPONENTS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
#if DETERMINISTIC_PACKED_DEPTH
        , 0.0
#endif
    };
#if DETERMINISTIC_TILE_WINDOW
    if (u.carry != 0u) {
        sums[0] = v_xy[2 * row + 0];
        sums[1] = v_xy[2 * row + 1];
        sums[2] = v_inv_cov_opacity[4 * row + 0];
        sums[3] = v_inv_cov_opacity[4 * row + 1];
        sums[4] = v_inv_cov_opacity[4 * row + 2];
        sums[5] = v_inv_cov_opacity[4 * row + 3];
        sums[6] = v_rgb[3 * row + 0];
        sums[7] = v_rgb[3 * row + 1];
        sums[8] = v_rgb[3 * row + 2];
#if DETERMINISTIC_PACKED_DEPTH
        sums[9] = v_depths[row];
#endif
    }
#endif
    for (uint i = begin; i < u.intersections && (sorted_sidecar_keys[i] >> u.ordinal_bits) == row; ++i) {
        const uint base = COMPONENTS * uint(sorted_sidecar_ordinals[i]);
        [ForceUnroll]
        for (uint j = 0; j < COMPONENTS; ++j) {
            const float value = intersection_partials[base + j];
            // Match the existing atomic guard, including the sign of zero.
            if (value != 0.0f)
                sums[j] += value;
        }
    }
    v_xy[2 * row + 0] = sums[0];
    v_xy[2 * row + 1] = sums[1];
    v_inv_cov_opacity[4 * row + 0] = sums[2];
    v_inv_cov_opacity[4 * row + 1] = sums[3];
    v_inv_cov_opacity[4 * row + 2] = sums[4];
    v_inv_cov_opacity[4 * row + 3] = sums[5];
    v_rgb[3 * row + 0] = sums[6];
    v_rgb[3 * row + 1] = sums[7];
    v_rgb[3 * row + 2] = sums[8];
#if DETERMINISTIC_PACKED_DEPTH
    // At carry == 0 this writes every row, including rows with no intersections.
    v_depths[row] = sums[9];
#endif
}
#endif
