#pragma once

#include "config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace DeterministicBackward {

constexpr size_t kMaxIntersections = 16384;
constexpr size_t kMaxTiles = 16384;
constexpr size_t kMaxRows = 262144;
constexpr size_t kComponents = 9;
constexpr size_t kOrderedDepthComponents = 10;
constexpr const char* kOrderedDepthPartialsShader = "rasterize_backward_per_splat_window_depth_partials";
constexpr const char* kOrderedDepthGatherShader = "deterministic_backward_window_depth_gather";
constexpr size_t kMaxWindows = 9;
constexpr size_t kMaxExtendedWindows = 48;
constexpr size_t kExtendedWindowsPerBatch = 8;
constexpr size_t kMaxExtendedIntersections = 491520;
constexpr size_t kMaxExtendedRows = 6016;
constexpr size_t kExtendedWidth = 960;
constexpr size_t kExtendedHeight = 720;
constexpr size_t kExtendedTiles = 2700;
constexpr size_t kMinExtendedWindowCapacity = 16255;
constexpr size_t kMaxWindowScratchBytes = 872448;
constexpr size_t kRadix = 256;
constexpr size_t kRadixPartition = 4096;

// Only legacy IMAGINED and LOCKED groups are in the opt-in RGB scope.
inline bool supportsLegacyGroupFreeze(uint32_t flags, bool allowed,
                                     const std::vector<uint32_t>& group_states) {
    if (flags == 0)
        return true;
    if (!allowed || (flags & ~3u) != 0)
        return false;
    uint32_t expected = 0;
    for (uint32_t state : group_states) {
        if (state > 2u)
            return false;
        expected |= state;
    }
    return flags == expected;
}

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

struct TileWindow {
    uint32_t first_tile;
    uint32_t num_tiles;
    uint32_t first_intersection;
    uint32_t num_intersections;
};

struct WindowPlan {
    const char* fallback;
    std::vector<TileWindow> windows;
};

enum class WindowLayout { Standard, Extended, Streaming };

struct CapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline constexpr size_t windowLimit(WindowLayout layout, size_t tiles = kMaxTiles) {
    if (layout == WindowLayout::Streaming)
        return std::min(tiles, kMaxTiles);
    return layout == WindowLayout::Extended ? kMaxExtendedWindows : kMaxWindows;
}

inline constexpr size_t windowChunkSize(size_t remaining, bool extended) {
    return extended ? std::min(remaining, kExtendedWindowsPerBatch) : remaining;
}

inline const char* extendedLayoutFallback(size_t width, size_t height, size_t rows, size_t tiles,
                                          size_t intersections) {
    if (width != kExtendedWidth || height != kExtendedHeight || tiles != kExtendedTiles)
        return "unsupported_extended_grid";
    if (rows > kMaxExtendedRows || intersections > kMaxExtendedIntersections)
        return "extended_extent_limit";
    return nullptr;
}

inline const char* streamingExtentFallback(size_t rows, size_t tiles) {
    if (tiles == 0 || tiles > kMaxTiles)
        return "tile_cap";
    if (rows > kMaxRows)
        return "row_cap";
    // The global prefix sum uses signed 32-bit entries. A row can touch
    // at most one intersection per tile, so division avoids overflow.
    if (rows > INT32_MAX / tiles)
        return "intersection_extent_limit";
    return nullptr;
}

inline constexpr size_t streamingTileCount(size_t width, size_t height) {
    if (width == 0 || height == 0)
        return 0;
    const size_t cols = width / TILE_WIDTH + (width % TILE_WIDTH != 0);
    const size_t lines = height / TILE_HEIGHT + (height % TILE_HEIGHT != 0);
    return lines > kMaxTiles / cols ? 0 : cols * lines;
}

inline const char* streamingLayoutFallback(size_t width, size_t height, size_t rows, size_t tiles) {
    if (width == 0 || height == 0)
        return "invalid_streaming_grid";
    const size_t count = streamingTileCount(width, height);
    if (count == 0)
        return "tile_cap";
    if (count != tiles)
        return "invalid_streaming_grid";
    return streamingExtentFallback(rows, tiles);
}

inline constexpr size_t rasterKeyReserve(size_t intersections, size_t rows) {
    return std::max(intersections + (intersections >> 1), rows * 16);
}

inline const char* rasterSortFallback(size_t intersections, size_t rows, size_t key_bytes,
                                      size_t max_groups, size_t max_storage_range,
                                      size_t retained_range, bool reserve_keys) {
    const size_t parts = (intersections + kRadixPartition - 1) / kRadixPartition;
    const size_t range_groups = intersections / 256 + 1;
    if (std::max(parts, range_groups) > max_groups)
        return "raster_dispatch_limit";
    // Both sort keys are at least as wide as the int32 row entries.
    const size_t extent = reserve_keys ? rasterKeyReserve(intersections, rows) : intersections;
    const size_t histogram_words = ((extent + kRadixPartition - 1) / kRadixPartition) * kRadix;
    if (retained_range > max_storage_range || extent > max_storage_range / key_bytes ||
        histogram_words > max_storage_range / sizeof(uint32_t))
        return "raster_storage_range";
    return nullptr;
}

inline const char* streamingRasterFallback(size_t intersections, size_t rows, size_t key_bytes,
                                           size_t tiles, size_t max_groups, size_t max_storage_range,
                                           size_t retained_range, bool reserve_keys) {
    if (const char* reason = streamingExtentFallback(rows, tiles))
        return reason;
    if (intersections > rows * tiles)
        return "invalid_intersection_count";
    if (intersections > tiles * kMaxIntersections)
        return "window_count_limit";
    return rasterSortFallback(intersections, rows, key_bytes, max_groups, max_storage_range,
                              retained_range, reserve_keys);
}

inline constexpr size_t layoutBytes(size_t rows, size_t windows, size_t tiles = kExtendedTiles) {
    return sizeof(int32_t) * (tiles + 1 + kMaxIntersections) +
        sizeof(uint32_t) * rows + sizeof(TileWindow) * windows;
}

constexpr size_t kMaxExtendedLayoutBytes = layoutBytes(kMaxExtendedRows, kMaxExtendedWindows);

inline WindowPlan partitionTiles(const std::vector<int32_t>& offsets, size_t intersections,
                                 size_t capacity, size_t max_windows, WindowLayout layout = WindowLayout::Standard) {
    if (capacity == 0 || capacity > kMaxIntersections || max_windows == 0 || max_windows > windowLimit(layout))
        return {"invalid_window_limit", {}};
    if (intersections == 0)
        return {"empty_raster", {}};
    if (offsets.size() < 2 || offsets.size() > kMaxTiles + 1 ||
        offsets.front() != 0 || offsets.back() < 0 || static_cast<size_t>(offsets.back()) != intersections)
        return {"invalid_tile_ranges", {}};

    WindowPlan result{nullptr, {}};
    if (layout == WindowLayout::Streaming)
        max_windows = std::min(max_windows, windowLimit(layout, offsets.size() - 1));
    if (layout != WindowLayout::Standard)
        result.windows.reserve(max_windows);
    uint32_t tile_begin = 0;
    const auto append = [&](uint32_t tile_end) {
        result.windows.push_back({tile_begin, tile_end - tile_begin, static_cast<uint32_t>(offsets[tile_begin]),
                                  static_cast<uint32_t>(offsets[tile_end] - offsets[tile_begin])});
        tile_begin = tile_end;
    };
    for (uint32_t tile = 0; tile + 1 < offsets.size(); ++tile) {
        const int32_t begin = offsets[tile];
        const int32_t end = offsets[tile + 1];
        if (end < begin || static_cast<size_t>(end) > intersections)
            return {"invalid_tile_ranges", {}};
        if (static_cast<size_t>(end - begin) > capacity)
            return {"tile_exceeds_window_limit", {}};
        if (static_cast<size_t>(end - offsets[tile_begin]) > capacity) {
            if (result.windows.size() + 1 == max_windows)
                return {"window_count_limit", {}};
            append(tile);
        }
    }
    append(static_cast<uint32_t>(offsets.size() - 1));
    return result;
}

inline std::array<size_t, 8> scratchSizes(size_t intersections, size_t rows, bool private_count,
                                         size_t components = kComponents) {
    constexpr size_t word_bytes = sizeof(uint32_t);
    const size_t lanes = intersections * word_bytes;
    const size_t bits = plan(intersections, rows, 1, 32).key_bits;
    const size_t radix_passes = (bits + 7) / 8;
    const size_t partitions = (intersections + kRadixPartition - 1) / kRadixPartition;
    return {components * lanes, lanes, lanes, lanes, lanes,
            radix_passes * word_bytes * kRadix * word_bytes,
            partitions * kRadix * word_bytes, private_count ? word_bytes : 0};
}

template<typename Measure>
size_t scratchTotal(const std::array<size_t, 8>& sizes, Measure measure) {
    size_t bytes = 0;
    for (const size_t size : sizes) {
        if (size == 0)
            continue;
        const size_t measured = measure(size);
        if (measured > SIZE_MAX - bytes)
            return SIZE_MAX;
        bytes += measured;
    }
    return bytes;
}

template<typename Measure>
size_t windowCapacity(size_t rows, size_t budget, Measure measure, size_t components = kComponents) {
    size_t low = 0;
    size_t high = kMaxIntersections;
    while (low < high) {
        const size_t guess = (low + high + 1) / 2;
        const auto sizes = scratchSizes(guess, rows, true, components);
        if (scratchTotal(sizes, [](size_t bytes) { return bytes; }) <= budget &&
            scratchTotal(sizes, measure) <= budget)
            low = guess;
        else
            high = guess - 1;
    }
    return low;
}

struct ScratchReservation {
    std::array<size_t, 8> allocation_limits{};
    std::array<bool, 8> release{};
    size_t requested = 0;
    size_t device = 0;
    bool admitted = false;
};

template<typename Measure>
ScratchReservation reserveScratch(const std::array<size_t, 8>& required,
                                  const std::array<size_t, 8>& retained_requested,
                                  const std::array<size_t, 8>& retained_device,
                                  size_t budget, Measure measure) {
    ScratchReservation result;
    for (size_t i = 0; i < required.size(); ++i) {
        result.requested += std::max(required[i], retained_requested[i]);
        result.allocation_limits[i] = required[i] > retained_requested[i] ? measure(required[i]) : retained_device[i];
    }
    result.device = scratchTotal(result.allocation_limits, [](size_t bytes) { return bytes; });
    result.admitted = result.requested <= budget && result.device <= budget;
    if (result.admitted)
        return result;

    ScratchReservation fresh;
    fresh.requested = scratchTotal(required, [](size_t bytes) { return bytes; });
    for (size_t i = 0; i < required.size(); ++i)
        fresh.allocation_limits[i] = required[i] == 0 ? 0 : measure(required[i]);
    fresh.device = scratchTotal(fresh.allocation_limits, [](size_t bytes) { return bytes; });
    if (fresh.requested > budget || fresh.device > budget)
        return result;

    // Reserve the entire new layout before deciding which old capacities can stay.
    fresh.admitted = true;
    for (size_t i = 0; i < required.size(); ++i) {
        if (retained_requested[i] == 0 || retained_requested[i] < required[i])
            continue;
        const size_t extra = retained_requested[i] - required[i];
        const size_t other_device_bytes = fresh.device - fresh.allocation_limits[i];
        if (extra <= budget - fresh.requested && retained_device[i] <= budget - other_device_bytes) {
            fresh.requested += extra;
            fresh.device = other_device_bytes + retained_device[i];
            fresh.allocation_limits[i] = retained_device[i];
        } else {
            fresh.release[i] = true;
        }
    }
    return fresh;
}

// The input is a fenced slice of the sorted row indices. Keep the original
// whole-tile order on device and use the global tile index as a visit stamp.
inline const char* validateWindowRows(const std::vector<int32_t>& rows,
                                     const std::vector<int32_t>& tile_offsets, const TileWindow& window,
                                     std::vector<uint32_t>& row_tags) {
    const size_t last_tile = static_cast<size_t>(window.first_tile) + window.num_tiles;
    if (last_tile >= tile_offsets.size() || rows.size() < window.num_intersections)
        return "invalid_tile_ranges";
    for (size_t tile = window.first_tile; tile < last_tile; ++tile) {
        const int64_t begin = static_cast<int64_t>(tile_offsets[tile]) - window.first_intersection;
        const int64_t end = static_cast<int64_t>(tile_offsets[tile + 1]) - window.first_intersection;
        if (begin < 0 || end < begin || end > window.num_intersections)
            return "invalid_tile_ranges";
        const uint32_t tag = static_cast<uint32_t>(tile + 1);
        for (int64_t i = begin; i < end; ++i) {
            const int32_t row = rows[i];
            if (row < 0 || static_cast<size_t>(row) >= row_tags.size())
                return "invalid_row";
            if (row_tags[row] == tag)
                return "duplicate_tile_row";
            row_tags[row] = tag;
        }
    }
    return nullptr;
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
