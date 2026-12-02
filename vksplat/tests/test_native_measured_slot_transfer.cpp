#undef NDEBUG

#include "native_measured_slot_transfer.h"
#include "gs_trainer.h"
#include "native_checkpoint_device_transfer.h"

#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace vksplat::native;

int main() {
    MeasuredTrainSlotState state;
    state.slot = 0;
    state.source_id = "synthetic_0";
    state.width = 3;
    state.height = 2;
    state.fx = 2.f;
    state.fy = 3.f;
    state.cx = 1.75f;
    state.cy = .5f;
    state.world_to_camera_normalized = {0, 0, -1, 3, 0, 1, 0, -2, 1, 0, 0, 1, 0, 0, 0, 1};
    const auto sizes = measuredTrainSlotByteSizes(state.width, state.height);
    assert(sizes[0] == 24 && sizes[1] == 48);
    const float packed[] = {0, 0, 2, 1, 1.1f, 1, 3, 1, 0, 0, 4, 1};
    state.rgba.assign(sizes[0], 128);
    state.depth_weight.resize(sizes[1]);
    std::memcpy(state.depth_weight.data(), packed, sizeof(packed));
    assert(validMeasuredTrainSlotState(state));
    assert(measuredTrainSlotByteSizes(960, 720)[0] == 2'764'800);
    assert(measuredTrainSlotByteSizes(960, 720)[1] == 5'529'600);
    size_t transferred = 0;
    const auto chunks = transferChunks(measuredTrainSlotByteSizes(960, 720)[1], [&](size_t offset, size_t count) {
        assert(offset == transferred && count <= kTransferChunkBytes && count % sizeof(float) == 0);
        transferred += count;
    });
    assert(chunks == 6 && transferred == 5'529'600);

    auto invalid = state;
    invalid.rgba.pop_back();
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    invalid.width = 4097;
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    invalid.source_id.assign("a\0b", 3);
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    invalid.world_to_camera_normalized[12] = .25f;
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    invalid.world_to_camera_normalized[2] = 1.f;
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    invalid.fx = 0;
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    const float bad_depth = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(invalid.depth_weight.data(), &bad_depth, sizeof(bad_depth));
    assert(!validMeasuredTrainSlotState(invalid));
    invalid = state;
    const float mismatched = 1.f;
    std::memcpy(invalid.depth_weight.data() + sizeof(float), &mismatched, sizeof(mismatched));
    assert(!validMeasuredTrainSlotState(invalid));

    VulkanGSTrainer uninitialized;
    try {
        (void)MeasuredTrainSlotTransfer::capture(uninitialized, 0);
        assert(false);
    } catch (const std::invalid_argument&) {}
    try {
        MeasuredTrainSlotTransfer::upload(uninitialized, state);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(uninitialized.num_train() == 0 && uninitialized.num_val() == 0 && uninitialized.get_map_generation() == 1);
}
