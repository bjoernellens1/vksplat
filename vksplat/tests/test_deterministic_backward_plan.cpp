// CPU-only: c++ -std=c++17 -Wall -Wextra -Werror this_file.cpp -o /tmp/test_backward_plan
#include "../src/deterministic_backward_plan.h"

#include <cassert>
#include <cstring>

int main() {
    using namespace DeterministicBackward;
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
}
