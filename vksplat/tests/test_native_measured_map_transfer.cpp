#undef NDEBUG

#include "native_measured_map_transfer.h"
#include "gs_trainer.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace vksplat::native;

int main() {
    MeasuredMapState state;
    state.generation = 17;
    state.applied_adam_step = 4;
    state.muted_seed_splats = 4;
    state.uids = {1, 2, 3, 4, 5, 6};
    state.next_uid = 7;
    const auto sizes = measuredMapByteSizes(state.uids.size());
    assert(sizes[Positions] == 6 * 3 * sizeof(float));
    assert(sizes[SphericalHarmonics] == 32 * 48 * sizeof(float));
    assert(sizes[AdamPositions] == 6 * 6 * sizeof(float));
    assert(sizes[AdamShFirst] == sizes[SphericalHarmonics] && sizes[AdamShSecond] == sizes[SphericalHarmonics]);
    for (size_t i = 0; i < sizes.size(); ++i)
        state.device[i].resize(sizes[i]);
    const int32_t groups[] = {-1, -1, -1, -1, 3, 3};
    std::memcpy(state.device[GroupIds].data(), groups, sizeof(groups));
    state.device[SplatState].assign(sizes[SplatState], 0xff);
    const float rotation[4] = {1.f, 0.f, 0.f, 0.f};
    const float scales_opacity[4] = {1e-4f, 1e-4f, 1e-4f, 0.f};
    for (size_t i = 0; i < state.uids.size(); ++i) {
        std::memcpy(state.device[Rotations].data() + i * sizeof(rotation), rotation, sizeof(rotation));
        std::memcpy(state.device[ScalesOpacity].data() + i * sizeof(scales_opacity), scales_opacity, sizeof(scales_opacity));
    }
    assert(validMeasuredMapState(state));
    auto unusable = state;
    std::fill_n(unusable.device[Rotations].begin(), sizeof(rotation), 0);
    assert(!validMeasuredMapState(unusable));
    unusable = state;
    std::fill_n(unusable.device[ScalesOpacity].begin(), sizeof(float), 0);
    assert(!validMeasuredMapState(unusable));

    auto invalid = state;
    invalid.device[AdamScalesOpacity].pop_back();
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.device[GroupIds][4 * sizeof(int32_t)] = 2;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.device[GroupState][3 * sizeof(uint32_t)] = 4;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.device[SplatState][0] = 4;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.uids[5] = 5;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.next_uid = 9;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.parameter_mask_count = state.uids.size();
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    invalid.applied_adam_step = 1;
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    const float malformed = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(invalid.device[AdamPositions].data(), &malformed, sizeof(malformed));
    assert(!validMeasuredMapState(invalid));
    invalid = state;
    const float opacity = .5f;
    std::memcpy(invalid.device[ScalesOpacity].data() + 3 * sizeof(float), &opacity, sizeof(opacity));
    assert(!validMeasuredMapState(invalid));

    VulkanGSTrainer trainer;
    VulkanGSPipelineBuffers buffers;
    buffers.num_splats = 4;
    try {
        MeasuredMapTransfer::upload(trainer, buffers, 4, state);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(buffers.num_splats == 4 && trainer.get_map_generation() == 1);
}
