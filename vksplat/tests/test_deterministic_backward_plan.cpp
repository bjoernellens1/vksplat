// CPU-only: c++ -std=c++17 -Wall -Wextra -Werror this_file.cpp -o /tmp/test_backward_plan
#undef NDEBUG

#include "../src/deterministic_backward_plan.h"

#include <cassert>
#include <cstring>
#include <cmath>

int main() {
    using namespace DeterministicBackward;
    assert(supportsLegacyGroupFreeze(0, false, {}));
    assert(!supportsLegacyGroupFreeze(1, false, {0, 1}));
    assert(supportsLegacyGroupFreeze(1, true, {0, 1}));
    assert(supportsLegacyGroupFreeze(2, true, {0, 2}));
    assert(supportsLegacyGroupFreeze(3, true, {0, 1, 2}));
    assert(!supportsLegacyGroupFreeze(4, true, {0, 1}));
    assert(!supportsLegacyGroupFreeze(5, true, {0, 1}));
    assert(!supportsLegacyGroupFreeze(8, true, {0, 1}));
    assert(!supportsLegacyGroupFreeze(1, true, {}));
    assert(!supportsLegacyGroupFreeze(1, true, {0, 2}));
    assert(!supportsLegacyGroupFreeze(2, true, {0, 1}));
    assert(!supportsLegacyGroupFreeze(1, true, {0, 1, 3}));
    assert(!supportsLegacyGroupFreeze(3, true, {0, 1, 2, 4}));
    assert(std::strcmp(plan(0, 3, 1, 32).fallback, "empty_raster") == 0);
    assert(std::strcmp(plan(16385, 3, 1, 32).fallback, "intersection_cap") == 0);
    assert(std::strcmp(plan(1, 3, 16385, 32).fallback, "tile_cap") == 0);
    assert(std::strcmp(plan(1, 262145, 1, 32).fallback, "row_cap") == 0);
    assert(std::strcmp(plan(1, 3, 1, 64).fallback, "key_width") == 0);

    const auto full = plan(16384, 262144, 1, 32);
    assert(!full.fallback && full.ordinal_bits == 14 && full.key_bits == 32);
    const auto pack = [&](uint32_t row, uint32_t ordinal) {
        return (row << full.ordinal_bits) | ordinal;
    };
    assert(pack(262143, 16383) == UINT32_MAX);
    assert(pack(1, 16383) < pack(2, 0));
    const auto first = plan(6063, 516, 192, 32);
    assert(!first.fallback && first.ordinal_bits == 13 && first.key_bits == 23);

    const std::vector<int32_t> rows{2, 1, 1, 0};
    const std::vector<int32_t> valid_ranges{0, 2, 2, 4};
    assert(!validateLayout(rows, valid_ranges, 3));
    assert(std::strcmp(validateLayout(rows, {0, 4}, 3), "duplicate_tile_row") == 0);
    assert(std::strcmp(validateLayout(rows, {0, 2, 4}, 2), "invalid_row") == 0);
    assert(std::strcmp(validateLayout(rows, {0, 5, 4}, 3), "invalid_tile_ranges") == 0);
    assert(std::strcmp(validateLayout(rows, {0, 3}, 3), "invalid_tile_ranges") == 0);
    assert(std::strcmp(validateLayout(rows, {1, 4}, 3), "invalid_tile_ranges") == 0);

    const auto one = partitionTiles({0, 0, 2, 4, 4}, 4, 4, 1);
    assert(!one.fallback && one.windows.size() == 1);
    assert(one.windows[0].first_tile == 0 && one.windows[0].num_tiles == 4);
    assert(one.windows[0].first_intersection == 0 && one.windows[0].num_intersections == 4);
    const auto split = partitionTiles({0, 0, 2, 2, 3, 5, 5}, 5, 3, 2);
    assert(!split.fallback && split.windows.size() == 2);
    assert(split.windows[0].first_tile == 0 && split.windows[0].num_tiles == 4);
    assert(split.windows[1].first_tile == 4 && split.windows[1].num_tiles == 2);
    assert(split.windows[1].first_intersection == 3 && split.windows[1].num_intersections == 2);
    assert(strcmp(partitionTiles({0, 4}, 4, 3, 2).fallback, "tile_exceeds_window_limit") == 0);
    assert(strcmp(partitionTiles({0, 2, 4}, 4, 3, 1).fallback, "window_count_limit") == 0);
    assert(strcmp(partitionTiles({0, 2, 1, 4}, 4, 3, 3).fallback, "invalid_tile_ranges") == 0);
    assert(strcmp(partitionTiles({0, -1, 4}, 4, 3, 3).fallback, "invalid_tile_ranges") == 0);
    assert(strcmp(partitionTiles({0, 2}, 4, 3, 3).fallback, "invalid_tile_ranges") == 0);
    assert(strcmp(partitionTiles({0, 0}, 0, 3, 3).fallback, "empty_raster") == 0);
    assert(strcmp(partitionTiles({0, 4}, 4, kMaxIntersections + 1, 2).fallback, "invalid_window_limit") == 0);
    assert(strcmp(partitionTiles({0, 4}, 4, 3, kMaxWindows + 1).fallback, "invalid_window_limit") == 0);

    assert(!extendedLayoutFallback(960, 720, 6016, 2700, 491520));
    assert(strcmp(extendedLayoutFallback(720, 960, 6016, 2700, 491520), "unsupported_extended_grid") == 0);
    assert(strcmp(extendedLayoutFallback(960, 720, 6017, 2700, 491520), "extended_extent_limit") == 0);
    assert(strcmp(extendedLayoutFallback(960, 720, 6016, 2700, 491521), "extended_extent_limit") == 0);

    // Every nonfinal bin reaches exactly the worst-case 10,240 intersections.
    std::vector<int32_t> high_offsets{0};
    for (int i = 0; i < 48; ++i) {
        high_offsets.push_back(high_offsets.back() + 6016);
        high_offsets.push_back(high_offsets.back() + 4224);
    }
    high_offsets.resize(2701, high_offsets.back());
    assert(strcmp(partitionTiles(high_offsets, 491520, 16255, 9).fallback, "window_count_limit") == 0);
    const auto high = partitionTiles(high_offsets, 491520, 16255, 48, WindowLayout::Extended);
    assert(!high.fallback && high.windows.size() == 48);
    assert(kMaxExtendedLayoutBytes == 101172);
    std::vector<uint32_t> high_tags(6016);
    std::vector<int32_t> high_rows(10240);
    for (size_t j = 0; j < high_rows.size(); ++j)
        high_rows[j] = j % high_tags.size();
    uint32_t tile_end = 0, intersection_end = 0;
    for (const auto& w : high.windows) {
        assert(w.first_tile == tile_end && w.first_intersection == intersection_end);
        assert(!validateWindowRows(high_rows, high_offsets, w, high_tags));
        tile_end += w.num_tiles;
        intersection_end += w.num_intersections;
    }
    assert(tile_end == 2700 && intersection_end == 491520);
    assert(strcmp(partitionTiles(high_offsets, 491520, 16255, 47, WindowLayout::Extended).fallback, "window_count_limit") == 0);
    assert(strcmp(partitionTiles(high_offsets, 491520, 16255, 49, WindowLayout::Extended).fallback, "invalid_window_limit") == 0);
    assert(strcmp(partitionTiles(high_offsets, 491520, 16255, 10).fallback, "invalid_window_limit") == 0);

    // A longer fixed grid must reuse an unchanged 8-window batch and reject the
    // earlier 48-window cap even though each individual tile still fits.
    std::vector<int32_t> streaming_offsets{0};
    for (size_t tile = 0; tile < kExtendedTiles; ++tile)
        streaming_offsets.push_back(streaming_offsets.back() + (tile < 60 ? 10000 : 0));
    const size_t streaming_intersections = streaming_offsets.back();
    using Layout = WindowLayout;
    for (size_t rows : {16 + 100 * 500, 16 + 300 * 500}) {
        assert(!streamingLayoutFallback(960, 720, rows, kExtendedTiles));
        const auto capacity = windowCapacity(rows, kMaxWindowScratchBytes, [](size_t bytes) { return bytes; });
        assert(capacity >= 10000 && capacity <= kMaxIntersections);
        assert(!streamingRasterFallback(streaming_intersections, rows, sizeof(uint32_t),
                                        kExtendedTiles, 65535, 1u << 27, 0, true));
        const auto long_plan = partitionTiles(streaming_offsets, streaming_intersections,
                                              capacity, windowLimit(Layout::Streaming), Layout::Streaming);
        assert(!long_plan.fallback && long_plan.windows.size() == 60);
        assert(long_plan.windows.capacity() == kExtendedTiles);
        assert(windowLimit(Layout::Streaming, kExtendedTiles) == 2700);
        assert(long_plan.windows.back().first_tile + long_plan.windows.back().num_tiles == kExtendedTiles);
        assert(long_plan.windows.back().first_intersection +
               long_plan.windows.back().num_intersections == streaming_intersections);
        assert(windowChunkSize(long_plan.windows.size(), true) == 8);
        assert(strcmp(partitionTiles(streaming_offsets, streaming_intersections, capacity, 48, WindowLayout::Extended).fallback,
                      "window_count_limit") == 0);
        assert(strcmp(partitionTiles(streaming_offsets, streaming_intersections, 9999,
                                     windowLimit(Layout::Streaming), Layout::Streaming).fallback,
                      "tile_exceeds_window_limit") == 0);
    }
    assert(strcmp(streamingLayoutFallback(960, 720, kMaxRows + 1, kExtendedTiles), "row_cap") == 0);
    assert(!streamingLayoutFallback(640, 480, 50016, 1200));
    assert(!streamingLayoutFallback(321, 193, 500, 273));
    assert(strcmp(streamingLayoutFallback(321, 193, 500, 260), "invalid_streaming_grid") == 0);
    assert(strcmp(streamingLayoutFallback(0, 193, 500, 0), "invalid_streaming_grid") == 0);
    assert(strcmp(streamingLayoutFallback(SIZE_MAX, 16, 500, 1), "tile_cap") == 0);
    assert(strcmp(streamingLayoutFallback(2049, 2048, 500, 16512), "tile_cap") == 0);
    assert(!streamingLayoutFallback(2048, 2048, INT32_MAX / kMaxTiles, kMaxTiles));
    assert(strcmp(streamingLayoutFallback(2048, 2048, INT32_MAX / kMaxTiles + 1, kMaxTiles),
                  "intersection_extent_limit") == 0);

    static_assert(layoutBytes(kMaxRows, 2700, 2700) == 1168116);
    static_assert(layoutBytes(kMaxRows, kMaxTiles, kMaxTiles) == 1441796);
    static_assert(layoutBytes(500, 273, 273) == 73000);
    const auto odd_grid = partitionTiles({0, 2, 2, 4, 4}, 4, 2, kMaxTiles, WindowLayout::Streaming);
    assert(!odd_grid.fallback && odd_grid.windows.size() == 2 && odd_grid.windows.capacity() == 4);
    assert(odd_grid.windows.back().first_tile + odd_grid.windows.back().num_tiles == 4);
    assert(strcmp(partitionTiles({0, 2, 2, 4, 4}, 4, 2, 1, WindowLayout::Streaming).fallback,
                  "window_count_limit") == 0);
    assert(strcmp(partitionTiles({0, 5}, 5, 4, kMaxTiles, WindowLayout::Streaming).fallback,
                  "tile_exceeds_window_limit") == 0);
    assert(!streamingRasterFallback(40960, 500, 4, 273, 65535, 1u << 27, 0, true));
    assert(strcmp(streamingRasterFallback(500 * 273 + 1, 500, 4, 273, 65535, 1u << 27, 0, true),
                  "invalid_intersection_count") == 0);

    // Mirror both preserved shader key-width calculations across every admitted tile count.
    for (size_t tiles = 1; tiles <= kMaxTiles; ++tiles) {
        const auto depth_bits = std::min(static_cast<uint32_t>(31.99f - std::log2(static_cast<float>(tiles))), 23u);
        assert(depth_bits >= 17 && depth_bits <= 23);
        assert(tiles - 1 <= (UINT32_MAX >> depth_bits));
    }
    assert(strcmp(streamingRasterFallback(SIZE_MAX, 50016, 4, kExtendedTiles, 65535, 1u << 27, 0, true),
                  "invalid_intersection_count") == 0);
    assert(strcmp(streamingRasterFallback(600000, 50016, 4, kExtendedTiles, 2343, 1u << 27, 0, true),
                  "raster_dispatch_limit") == 0);
    assert(strcmp(streamingRasterFallback(600000, 50016, 4, kExtendedTiles, 65535, 3000000, 0, true),
                  "raster_storage_range") == 0);
    assert(strcmp(streamingRasterFallback(600000, 50016, 4, kExtendedTiles, 65535, 1u << 27,
                                          (1u << 27) + 1, false), "raster_storage_range") == 0);

    const std::vector<int32_t> two_offsets{0, 0, 2, 2, 3, 5, 5};
    std::vector<uint32_t> row_tags(3);
    assert(!validateWindowRows({0, 1, 0}, two_offsets, split.windows[0], row_tags));
    assert(!validateWindowRows({1, 0, 2}, two_offsets, split.windows[1], row_tags));
    std::fill(row_tags.begin(), row_tags.end(), 0);
    assert(!validateWindowRows({0, 1, 0}, two_offsets, split.windows[0], row_tags));
    assert(strcmp(validateWindowRows({2, 2}, two_offsets, split.windows[1], row_tags), "duplicate_tile_row") == 0);
    std::fill(row_tags.begin(), row_tags.end(), 0);
    assert(strcmp(validateWindowRows({2, -1}, two_offsets, split.windows[1], row_tags), "invalid_row") == 0);
    assert(strcmp(validateWindowRows({2}, two_offsets, split.windows[1], row_tags), "invalid_tile_ranges") == 0);

    const auto chunks = [](size_t count) {
        std::vector<size_t> result;
        while (count != 0) {
            const size_t size = windowChunkSize(count, true);
            assert(size != 0 && size <= 8 && 4 * size < 48);
            result.push_back(size);
            count -= size;
        }
        return result;
    };
    assert(chunks(8) == std::vector<size_t>{8});
    assert((chunks(9) == std::vector<size_t>{8, 1}));
    assert((chunks(16) == std::vector<size_t>{8, 8}));
    assert((chunks(17) == std::vector<size_t>{8, 8, 1}));
    assert(chunks(48) == std::vector<size_t>(6, 8));
    assert(windowChunkSize(9, false) == 9);

    const auto align = [](size_t bytes) { return (bytes + 31) / 32 * 32; };
    const auto scratch = scratchSizes(16384, 1516, true);
    assert(scratch[0] == 36u * 16384 && scratch.back() == 4);
    assert(scratchTotal(scratch, align) > kMaxWindowScratchBytes);
    const size_t fit = windowCapacity(1516, kMaxWindowScratchBytes, align);
    assert(fit < 16384 && fit >= 16000);
    assert(scratchTotal(scratchSizes(fit, 1516, true), align) <= kMaxWindowScratchBytes);
    const auto ordered_depth = scratchSizes(16384, 516, true, kOrderedDepthComponents);
    assert(ordered_depth[0] == 40u * 16384);
    const auto identity = [](size_t bytes) { return bytes; };
    const auto depth_capacity = windowCapacity(516, kMaxWindowScratchBytes, identity,
                                               kOrderedDepthComponents);
    assert(depth_capacity == 15286);
    assert(scratchTotal(scratchSizes(depth_capacity, 516, true, kOrderedDepthComponents), identity)
           <= kMaxWindowScratchBytes);
    assert(scratchTotal(scratchSizes(depth_capacity + 1, 516, true, kOrderedDepthComponents), identity)
           > kMaxWindowScratchBytes);
    const auto aligned_depth_capacity = windowCapacity(516, kMaxWindowScratchBytes, align,
                                                       kOrderedDepthComponents);
    assert(aligned_depth_capacity >= 12667 && aligned_depth_capacity <= depth_capacity);
    assert(scratchTotal(scratchSizes(aligned_depth_capacity, 516, true, kOrderedDepthComponents), align)
           <= kMaxWindowScratchBytes);
    assert(windowCapacity(516, kMaxWindowScratchBytes, align) > aligned_depth_capacity);
    assert(windowCapacity(1516, 32, align) == 0);
    assert(windowCapacity(1516, kMaxWindowScratchBytes, [](size_t) { return SIZE_MAX; }) == 0);
    const std::array<size_t, 8> need{60, 33, 24, 0, 0, 0, 0, 4};
    const std::array<size_t, 8> retained{64, 16, 24, 0, 0, 0, 0, 0};
    const std::array<size_t, 8> actual{64, 32, 32, 0, 0, 0, 0, 0};
    const auto accepted = reserveScratch(need, retained, actual, 192, align);
    assert(accepted.admitted && accepted.requested == 125 && accepted.device == 192);
    assert((accepted.allocation_limits == std::array<size_t, 8>{64,64,32,0,0,0,0,32}));
    assert(std::count(accepted.release.begin(), accepted.release.end(), true) == 0);
    const auto rejected = reserveScratch(need, retained, actual, 191, align);
    assert(!rejected.admitted && std::count(rejected.release.begin(), rejected.release.end(), true) == 0);

    // Growing another radix pass while an old window holds slightly larger
    // intersection buffers can make both individual layouts fit but their union fail.
    const auto align256 = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
    const auto prior = scratchSizes(16383, 1016, true);
    const auto next = scratchSizes(16306, 1516, true);
    std::array<size_t, 8> prior_actual{};
    std::transform(prior.begin(), prior.end(), prior_actual.begin(), align256);
    assert(scratchTotal(prior, align256) <= kMaxWindowScratchBytes);
    assert(scratchTotal(next, align256) <= kMaxWindowScratchBytes);
    const auto rebased = reserveScratch(next, prior, prior_actual, kMaxWindowScratchBytes, align256);
    assert(rebased.admitted && rebased.requested <= kMaxWindowScratchBytes && rebased.device <= kMaxWindowScratchBytes);
    assert(std::count(rebased.release.begin(), rebased.release.end(), true) == 1);
    size_t resident = scratchTotal(prior_actual, [](size_t bytes) { return bytes; });
    for (size_t i = 0; i < next.size(); ++i) {
        if (rebased.release[i]) {
            assert(prior[i] > next[i]);
            assert(rebased.device - rebased.allocation_limits[i] + prior_actual[i] > kMaxWindowScratchBytes);
        }
        if (rebased.release[i] || next[i] > prior[i])
            resident -= prior_actual[i];
    }
    for (size_t i = 0; i < next.size(); ++i) {
        if (rebased.release[i] || next[i] > prior[i]) {
            assert(rebased.allocation_limits[i] == align256(next[i]));
            resident += rebased.allocation_limits[i];
            assert(resident <= kMaxWindowScratchBytes);
        }
    }
    assert(resident == rebased.device);

    // Passing the previous FP32 partial sum into the next window preserves
    // ordinal order. Adding independent window sums changes this witness.
    const std::vector<float> cancellation{1.0f, 0.0f, 16777216.0f, -16777216.0f};
    const auto carryFold = [&](const WindowPlan& span) {
        float accum = 0.0f;
        for (const auto& w : span.windows) {
            for (size_t i = w.first_intersection; i < w.first_intersection + w.num_intersections; ++i)
                accum += cancellation[i];
        }
        return accum;
    };
    const auto two = partitionTiles({0, 2, 4}, 4, 2, 2);
    assert(carryFold(one) == 0.0f && carryFold(two) == carryFold(one));
    const float grouped = (cancellation[0] + cancellation[1]) + (cancellation[2] + cancellation[3]);
    assert(grouped != carryFold(one));

}
