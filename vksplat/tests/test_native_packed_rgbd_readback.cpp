#undef NDEBUG
#include "native_packed_rgbd_readback.h"

#include <array>
#include <cassert>
#include <cstring>

int main() {
    using vksplat::native::PackedRgbdReadback;
    std::array<uint8_t, 4> rgba{};
    std::array<uint32_t, 2> depth{};
    VkSplatRgbdU16ReadV1 output{};
    output.rgba = rgba.data();
    output.rgba_bytes = rgba.size();
    output.depth_words = depth.data();
    output.depth_word_count = depth.size();
    for (int fault : {0, 1, 2, 3}) {
        rgba.fill(7);
        depth.fill(0xABCDu);
        int reads = 0;
        bool settled = false;
        PackedRgbdReadback stage(output.rgba_bytes, 3);
        try {
            stage.readAndPublish(output, [&](bool packed, void* bytes, size_t count) {
                ++reads;
                assert(count == (packed ? 8 : 4));
                if (!packed) {
                    const uint8_t expected[] = {101, 102, 103, 255};
                    std::memcpy(bytes, expected, count);
                    return;
                }
                if (fault == 1)
                    throw std::runtime_error("injected depth transfer failure");
                const uint32_t expected[] = {1001u << 16, fault == 2 ? 0x1FFFFu : 65535u};
                std::memcpy(bytes, expected, count);
            }, [&] {
                settled = true;
                if (fault == 3)
                    throw std::runtime_error("injected settlement failure");
            });
            assert(fault == 0);
        } catch (const std::runtime_error&) {
            assert(fault != 0);
        }
        assert(reads == 2);
        assert(settled == (fault == 0 || fault == 3));
        if (fault == 0) {
            assert((rgba == std::array<uint8_t, 4>{101, 102, 103, 255}));
            assert((depth == std::array<uint32_t, 2>{1001u << 16, 65535u}));
        } else {
            assert((rgba == std::array<uint8_t, 4>{7, 7, 7, 7}));
            assert((depth == std::array<uint32_t, 2>{0xABCDu, 0xABCDu}));
        }
    }

    // With four samples the last high half is a measurement, not padding.
    PackedRgbdReadback even(output.rgba_bytes, 4);
    even.readAndPublish(output, [](bool packed, void* bytes, size_t count) {
        std::memset(bytes, packed ? 0xAB : 0x21, count);
    }, [] {});
    assert((depth == std::array<uint32_t, 2>{0xABABABABu, 0xABABABABu}));
    return 0;
}
