#pragma once

#include "vksplat_session.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vksplat::native {

class PackedRgbdReadback {
public:
    PackedRgbdReadback(size_t rgba_bytes, size_t depth_samples)
        : rgba_(rgba_bytes), depth_((depth_samples + 1) / 2), odd_(depth_samples % 2 != 0) {}

    template<typename Read, typename Settle>
    void readAndPublish(const VkSplatRgbdU16ReadV1& output, Read read, Settle settle) {
        read(false, rgba_.data(), rgba_.size());
        read(true, depth_.data(), depth_.size() * sizeof(uint32_t));
        if (odd_ && (depth_.back() >> 16) != 0)
            throw std::runtime_error("Packed depth readback contains nonzero padding");
        settle();
        std::copy(rgba_.begin(), rgba_.end(), output.rgba);
        std::copy(depth_.begin(), depth_.end(), output.depth_words);
    }

private:
    std::vector<uint8_t> rgba_;
    std::vector<uint32_t> depth_;
    bool odd_;
};

}  // namespace vksplat::native
