#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace DeterministicBackward {

constexpr size_t kMaxIntersections = 16384;
constexpr size_t kMaxTiles = 16384;
constexpr size_t kMaxRows = 262144;
constexpr size_t kComponents = 9;

struct Plan {
    const char* fallback;
    uint32_t ordinal_bits = 0;
    uint32_t key_bits = 0;
};

inline uint32_t bitsFor(size_t max_value) {
    uint32_t bits = 0;
    while (max_value != 0) {
        max_value >>= 1;
        ++bits;
    }
    return bits;
}

inline Plan plan(size_t intersections, size_t rows, size_t tiles, uint32_t radix_key_bits) {
    if (intersections == 0 || rows == 0 || tiles == 0)
        return {"empty_raster"};
    if (intersections > kMaxIntersections)
        return {"intersection_cap"};
    if (tiles > kMaxTiles)
        return {"tile_cap"};
    if (rows > kMaxRows)
        return {"row_cap"};

    const uint32_t ordinal_bits = bitsFor(intersections - 1);
    const uint32_t key_bits = ordinal_bits + bitsFor(rows - 1);
    if (radix_key_bits != 32 || key_bits > radix_key_bits)
        return {"key_width"};
    return {nullptr, ordinal_bits, std::max(1u, key_bits)};
}

inline const char* validateLayout(const std::vector<int32_t>& rows,
                                  const std::vector<int32_t>& tile_offsets, size_t live_rows) {
    if (tile_offsets.empty() || tile_offsets.front() != 0 ||
        tile_offsets.back() != static_cast<int32_t>(rows.size()))
        return "invalid_tile_ranges";
    for (int32_t row : rows) {
        if (row < 0 || static_cast<size_t>(row) >= live_rows)
            return "invalid_row";
    }
    std::vector<int32_t> tile_rows;
    tile_rows.reserve(rows.size());
    for (size_t tile = 1; tile < tile_offsets.size(); ++tile) {
        const int32_t begin = tile_offsets[tile - 1];
        const int32_t end = tile_offsets[tile];
        if (end < begin || static_cast<size_t>(end) > rows.size())
            return "invalid_tile_ranges";
        // Repeated rows across tiles are expected. Within one tile the serial
        // oracle still runs a workgroup, so it cannot order duplicate atomics.
        tile_rows.assign(rows.begin() + begin, rows.begin() + end);
        std::sort(tile_rows.begin(), tile_rows.end());
        if (std::adjacent_find(tile_rows.begin(), tile_rows.end()) != tile_rows.end())
            return "duplicate_tile_row";
    }
    return nullptr;
}

} // namespace DeterministicBackward
