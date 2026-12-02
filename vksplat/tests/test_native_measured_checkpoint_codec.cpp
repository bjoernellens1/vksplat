#undef NDEBUG

#include "native_measured_checkpoint_codec.h"

#include <cassert>
#include <cstring>

using namespace vksplat::native;

namespace {
constexpr size_t kMaxBufferBytes = 1u << 20;

struct IO {
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> checked_slots;
    uint64_t rejected_slot = UINT64_MAX;
    uint64_t bytes_read = 0;
};

int32_t writeBytes(void* context, const uint8_t* bytes, uint64_t count) {
    assert(count <= UINT64_C(1048576));
    auto& out = static_cast<IO*>(context)->bytes;
    out.insert(out.end(), bytes, bytes + count);
    return 0;
}

int32_t readAt(void* context, uint64_t offset, uint8_t* out, uint64_t count) {
    assert(count <= UINT64_C(1048576));
    auto& io = *static_cast<IO*>(context);
    const auto& bytes = io.bytes;
    if (offset > bytes.size() || count > bytes.size() - offset)
        return 1;
    std::memcpy(out, bytes.data() + offset, count);
    io.bytes_read += count;
    return 0;
}

int32_t acceptSlot(void* context, uint64_t slot, const char* source, uint32_t length) {
    auto& io = *static_cast<IO*>(context);
    if (slot == io.rejected_slot || slot != io.checked_slots.size() ||
        std::string(source, length) != "checkpoint_" + std::to_string(slot))
        return 1;
    io.checked_slots.push_back(slot);
    return 0;
}

template<typename Read>
void expectInvalid(Read read) {
    try {
        read();
        assert(false);
    } catch (const std::invalid_argument&) {}
}

void checkExpectedBoundaryConflict(IO& io, const VkSplatMeasuredCheckpointInfoV1& conflicting) {
    io.bytes_read = 0;
    CheckpointReader reader(io.bytes.size(), readAt, &io);
    assert(validCheckpointBoundary(conflicting));
    try {
        readCheckpointPrefix(reader, kMaxBufferBytes, &conflicting);
        assert(false);
    } catch (const CheckpointBoundaryMismatch&) {}
    assert(io.bytes_read == 192);
}
}  // namespace

int main() {
    VkSplatMeasuredCheckpointInfoV1 info{};
    static_assert(sizeof(info) == 176);
    info.map_generation = 19;
    info.live_splats = 6;
    info.train_slots = 2;
    info.validation_slots = 1;
    info.last_append_slot = 0;
    info.last_optimized_slot = 1;
    info.last_optimized_append_slot = 0;
    info.last_optimized_generation = 19;
    info.last_uid = 6;
    info.next_uid = 7;
    info.optimizer_step = 2;
    info.muted_seed_splats = 4;
    info.scene_scale = 3.125f;
    for (size_t i = 0; i < 4; ++i)
        info.world_to_normalized_row_major[5*i] = 1.f;
    const double timestamp = .1;
    std::memcpy(&info.last_timestamp_bits, &timestamp, sizeof(timestamp));

    MeasuredMapState map;
    map.generation = 19;
    map.applied_adam_step = 3;
    map.muted_seed_splats = 4;
    map.uids = {1, 2, 3, 4, 5, 6};
    map.next_uid = 7;
    const auto sizes = measuredMapByteSizes(map.uids.size());
    for (size_t i = 0; i < sizes.size(); ++i)
        map.device[i].resize(sizes[i]);
    const int32_t groups[] = {-1,-1,-1,-1,3,3};
    std::memcpy(map.device[GroupIds].data(),groups,sizeof(groups));
    map.device[SplatState].assign(sizes[SplatState],0xff);
    const float rotation[4] = {1.f, 0.f, 0.f, 0.f};
    const float scales_opacity[4] = {1e-4f, 1e-4f, 1e-4f, 0.f};
    for (size_t i = 0; i < map.uids.size(); ++i) {
        std::memcpy(map.device[Rotations].data() + i * sizeof(rotation), rotation, sizeof(rotation));
        std::memcpy(map.device[ScalesOpacity].data() + i * sizeof(scales_opacity), scales_opacity, sizeof(scales_opacity));
    }

    MeasuredTrainSlotState slot;
    slot.source_id = "checkpoint_0";
    slot.width = 3;
    slot.height = 2;
    slot.fx = 2.f;
    slot.fy = 3.f;
    slot.world_to_camera_normalized = {0,0,-1,3,0,1,0,-2,1,0,0,1,0,0,0,1};
    slot.rgba.assign(24,128);
    slot.depth_weight.resize(48);
    info.native_bytes = checkpointPrefixSize(info.live_splats) + 2 * checkpointSlotSize(slot.source_id.size(), 3, 2);
    IO io;
    CheckpointWriter writer(info.native_bytes, writeBytes, &io);
    writeCheckpointPrefix(writer, info, map);
    writeCheckpointSlot(writer, slot);
    slot.slot = 1;
    slot.source_id.back() = '1';
    writeCheckpointSlot(writer, slot);
    assert(writer.position() == info.native_bytes && io.bytes.size() == info.native_bytes);

    VkSplatMeasuredCheckpointInfoV1 validated{};
    assert(vksplat_session_validate_checkpoint_v1(info.native_bytes, readAt, acceptSlot, &io, &validated) ==
           VKSPLAT_SESSION_OK);
    assert(std::memcmp(&info, &validated, sizeof(info)) == 0);
    assert(io.checked_slots == (std::vector<uint64_t>{0,1}));

    io.checked_slots.clear();
    auto conflicting = info;
    ++conflicting.optimizer_step;
    checkExpectedBoundaryConflict(io, conflicting);
    conflicting = info;
    ++conflicting.map_generation;
    ++conflicting.last_optimized_generation;
    checkExpectedBoundaryConflict(io, conflicting);
    conflicting = info;
    const double other_timestamp = .2;
    std::memcpy(&conflicting.last_timestamp_bits, &other_timestamp, sizeof(other_timestamp));
    checkExpectedBoundaryConflict(io, conflicting);
    assert(io.checked_slots.empty());

    CheckpointReader reader(info.native_bytes, readAt, &io);
    const auto decoded = readCheckpointPrefix(reader, kMaxBufferBytes, &info);
    assert(std::memcmp(&info, &decoded.info, sizeof(info)) == 0);
    assert(decoded.map.device == map.device && decoded.map.uids == map.uids);
    const auto slot_offset = reader.position();
    verifyCheckpointSlots(reader, decoded.info.train_slots, kMaxBufferBytes, acceptSlot, &io);
    assert(io.checked_slots == (std::vector<uint64_t>{0,1}));
    reader.seek(slot_offset);
    const auto first = readCheckpointSlot(reader, 0, kMaxBufferBytes);
    assert(first.source_id == "checkpoint_0" && first.world_to_camera_normalized == slot.world_to_camera_normalized);
    assert(first.rgba == slot.rgba && first.depth_weight == slot.depth_weight);

    io.rejected_slot = 1;
    io.checked_slots.clear();
    std::memset(&validated, 0x5a, sizeof(validated));
    const auto untouched = validated;
    assert(vksplat_session_validate_checkpoint_v1(info.native_bytes, readAt, acceptSlot, &io, &validated) ==
           VKSPLAT_SESSION_INVALID_ARGUMENT);
    assert(std::memcmp(&validated, &untouched, sizeof(validated)) == 0);
    assert(io.checked_slots == (std::vector<uint64_t>{0}));
    io.checked_slots.clear();
    reader.seek(slot_offset);
    expectInvalid([&] { verifyCheckpointSlots(reader, decoded.info.train_slots, kMaxBufferBytes, acceptSlot, &io); });
    assert(io.checked_slots == (std::vector<uint64_t>{0}));

    io.rejected_slot = UINT64_MAX;
    io.checked_slots.clear();
    reader.seek(slot_offset);
    try {
        verifyCheckpointSlots(reader, decoded.info.train_slots, 47, acceptSlot, &io);
        assert(false);
    } catch (const CheckpointStorageLimit&) {}
    assert(io.checked_slots.empty());

    io.bytes[0] ^= 0xff;
    reader.seek(0);
    expectInvalid([&] { readCheckpointPrefix(reader, kMaxBufferBytes); });
    io.bytes[0] ^= 0xff;
    reader.seek(0);
    try {
        readCheckpointPrefix(reader, 1);
        assert(false);
    } catch (const CheckpointStorageLimit&) {}

    io.bytes.pop_back();
    io.checked_slots.clear();
    assert(vksplat_session_validate_checkpoint_v1(info.native_bytes, readAt, acceptSlot, &io, &validated) ==
           VKSPLAT_SESSION_INVALID_ARGUMENT);
    assert(std::memcmp(&validated, &untouched, sizeof(validated)) == 0);
    assert(io.checked_slots == (std::vector<uint64_t>{0}));
    io.checked_slots.clear();
    reader.seek(slot_offset);
    expectInvalid([&] { verifyCheckpointSlots(reader, decoded.info.train_slots, kMaxBufferBytes, acceptSlot, &io); });
    assert(io.checked_slots == (std::vector<uint64_t>{0}));
}
