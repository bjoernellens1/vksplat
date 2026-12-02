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

int32_t acceptPackedSlot(void* context, uint64_t slot, const char* source, uint32_t length,
                         uint32_t width, uint32_t height, uint32_t depth_width, uint32_t depth_height) {
    if (slot > 1 || (slot == 0 ? (width != 3 || height != 2 || depth_width != 3 || depth_height != 1)
                              : (width != 2 || height != 4 || depth_width != 1 || depth_height != 3)))
        return 1;
    return acceptSlot(context, slot, source, length);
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

    // The packed profile owns an independent depth grid and holds the exact
    // little-endian uint16 millimetres, including the odd last word's padding.
    using Profile = MeasuredCheckpointProfile;
    assert(std::memcmp(io.bytes.data(), "VKSMCK01", 8) == 0);
    assert(checkpointSlotSize(12, 3, 2) == 104 + 12 + 24 + 48);
    slot.slot = 0;
    slot.source_id = "checkpoint_0";
    slot.depth_format = 1;
    slot.depth_width = 3;
    slot.depth_height = 1;
    slot.depth_weight = {0, 0, 0xe8, 3, 0xff, 0xff, 0, 0};
    auto second = slot;
    second.slot = 1;
    second.source_id = "checkpoint_1";
    second.width = 2;
    second.height = 4;
    second.rgba.assign(32, 63);
    second.depth_width = 1;
    second.depth_height = 3;
    second.depth_weight = {0xb8, 0x0b, 0, 0, 0x90, 1, 0, 0};
    const auto first_bytes = checkpointSlotSize(slot.source_id.size(), 3, 2, Profile::PackedU16, 3, 1);
    const auto second_bytes = checkpointSlotSize(second.source_id.size(), 2, 4, Profile::PackedU16, 1, 3);
    assert(first_bytes == 120 + 12 + 24 + 8 && second_bytes == 120 + 12 + 32 + 8);
    assert(validMeasuredTrainSlotState(slot) && validMeasuredTrainSlotState(second));

    auto packed_info = info;
    packed_info.native_bytes = checkpointPrefixSize(info.live_splats) + first_bytes + second_bytes;
    IO packed_io;
    CheckpointWriter packed_writer(packed_info.native_bytes, writeBytes, &packed_io);
    writeCheckpointPrefix(packed_writer, packed_info, map, Profile::PackedU16);
    writeCheckpointSlot(packed_writer, slot, Profile::PackedU16);
    writeCheckpointSlot(packed_writer, second, Profile::PackedU16);
    assert(packed_writer.position() == packed_info.native_bytes);
    assert(std::memcmp(packed_io.bytes.data(), "VKSPCK01", 8) == 0);
    assert(vksplat_session_validate_packed_checkpoint_v1(packed_info.native_bytes, readAt, acceptPackedSlot,
                                                        &packed_io, &validated) == VKSPLAT_SESSION_OK);
    assert(packed_io.checked_slots == (std::vector<uint64_t>{0,1}));
    assert(std::memcmp(&packed_info, &validated, sizeof(packed_info)) == 0);

    const auto pristine = packed_io.bytes;
    packed_io.checked_slots.clear();
    assert(vksplat_session_validate_checkpoint_v1(packed_info.native_bytes, readAt, acceptSlot,
                                                 &packed_io, &validated) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    assert(packed_io.checked_slots.empty());
    io.bytes.push_back(0);
    io.checked_slots.clear();
    assert(vksplat_session_validate_packed_checkpoint_v1(info.native_bytes, readAt, acceptPackedSlot,
                                                        &io, &validated) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    assert(io.checked_slots.empty());

    CheckpointReader packed_reader(packed_info.native_bytes, readAt, &packed_io);
    const auto decoded_packed = readCheckpointPrefix(packed_reader, kMaxBufferBytes, &packed_info, Profile::PackedU16);
    assert(decoded_packed.map.device == map.device && decoded_packed.map.uids == map.uids);
    assert(packed_reader.position() == slot_offset);
    const auto first_packed = readCheckpointSlot(packed_reader, 0, kMaxBufferBytes, Profile::PackedU16);
    const auto second_packed = readCheckpointSlot(packed_reader, 1, kMaxBufferBytes, Profile::PackedU16);
    assert(first_packed.depth_weight == slot.depth_weight && second_packed.depth_weight == second.depth_weight);
    assert(first_packed.width == 3 && first_packed.depth_width == 3 && first_packed.depth_height == 1);
    assert(second_packed.width == 2 && second_packed.depth_width == 1 && second_packed.depth_height == 3);
    assert(first_packed.world_to_camera_normalized == slot.world_to_camera_normalized);
    assert(first_packed.rgba == slot.rgba && second_packed.rgba == second.rgba && !packed_reader.remaining());

    // Coherent but unauthorized depth orientation, then invalid depth format.
    const size_t second_slot = slot_offset + first_bytes;
    const auto check_refusal = [&] {
        packed_io.checked_slots.clear();
        validated = untouched;
        assert(vksplat_session_validate_packed_checkpoint_v1(packed_info.native_bytes, readAt, acceptPackedSlot,
                                                            &packed_io, &validated) == VKSPLAT_SESSION_INVALID_ARGUMENT);
        assert(std::memcmp(&validated, &untouched, sizeof(validated)) == 0);
        assert(packed_io.checked_slots == (std::vector<uint64_t>{0}));
        packed_io.bytes = pristine;
    };
    std::swap(packed_io.bytes[second_slot + 104], packed_io.bytes[second_slot + 108]);
    check_refusal();
    packed_io.bytes[second_slot + 112] = 0;
    check_refusal();
    packed_io.bytes[second_slot + 116] = 1;  // Reserved packed field.
    check_refusal();
    packed_io.bytes[second_slot + 106] = 1;  // Depth width exceeds 4096.
    check_refusal();
    packed_io.bytes.back() = 0x7f;  // Upper half of the second slot's odd final u32.
    check_refusal();
    auto invalid_packed = second;
    invalid_packed.depth_weight.back() = 0x7f;
    assert(!validMeasuredTrainSlotState(invalid_packed));
    expectInvalid([&] { writeCheckpointSlot(packed_writer, invalid_packed, Profile::PackedU16); });
    packed_io.checked_slots.clear();
    packed_reader.seek(slot_offset);
    try {
        verifyCheckpointSlots(packed_reader, 2, 31, acceptPackedSlot, &packed_io);
        assert(false);
    } catch (const CheckpointStorageLimit&) {}
    assert(packed_io.checked_slots == (std::vector<uint64_t>{0}));
}
