#include "native_measured_checkpoint_codec.h"

#include "native_checkpoint_device_transfer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace vksplat::native {
namespace {
constexpr std::array<char, 8> kLegacyMagic{'V','K','S','M','C','K','0','1'};
constexpr std::array<char, 8> kPackedMagic{'V','K','S','P','C','K','0','1'};

const auto& checkpointMagic(MeasuredCheckpointProfile profile) {
    return profile == MeasuredCheckpointProfile::PackedU16 ? kPackedMagic : kLegacyMagic;
}

struct WirePrefix {
    std::array<char, 8> magic;
    VkSplatMeasuredCheckpointInfoV1 info;
    int32_t applied_adam_step;
    uint32_t parameter_mask_count;
};

struct WireSlot {
    uint64_t slot;
    uint32_t source_id_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t reserved;
    float fx, fy, cx, cy;
    std::array<float, 16> world_to_camera_normalized;
};

struct WirePackedDepth {
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t reserved;
};

static_assert(sizeof(WirePackedDepth) == 16);
static_assert(sizeof(VkSplatMeasuredCheckpointInfoV1) == 176 && sizeof(WirePrefix) == 192 && sizeof(WireSlot) == 104);
static_assert(sizeof(float) == 4 && sizeof(double) == 8 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);

bool littleEndian() {
    const uint16_t one = 1;
    return *reinterpret_cast<const uint8_t*>(&one) == 1;
}

bool mapAgreesWithBoundary(const MeasuredMapState& map, const VkSplatMeasuredCheckpointInfoV1& info) {
    return map.generation == info.map_generation && map.uids.size() == info.live_splats &&
        map.muted_seed_splats == info.muted_seed_splats && map.next_uid == info.next_uid &&
        map.applied_adam_step == static_cast<int>(info.optimizer_step) + 1 && validMeasuredMapState(map);
}
}  // namespace

CheckpointReader::CheckpointReader(uint64_t bytes, VkSplatCheckpointReadAtV1 callback, void* context)
    : bytes_(bytes), callback_(callback), context_(context) {
    if (!callback_ || !littleEndian())
        throw std::invalid_argument("Checkpoint reader requires a little-endian provider and callback");
}

void CheckpointReader::read(void* output, size_t count) {
    if (count > remaining())
        throw std::invalid_argument("Truncated native checkpoint");
    auto* out = static_cast<uint8_t*>(output);
    transferChunks(count, [&](size_t offset, size_t size) {
        if (callback_(context_, offset_, out + offset, size) != 0)
            throw std::invalid_argument("Native checkpoint read callback rejected bytes");
        offset_ += size;
    });
}

void CheckpointReader::seek(uint64_t offset) {
    if (offset > bytes_)
        throw std::invalid_argument("Native checkpoint seek exceeds extent");
    offset_ = offset;
}

CheckpointWriter::CheckpointWriter(uint64_t bytes, VkSplatCheckpointWriteV1 callback, void* context)
    : bytes_(bytes), callback_(callback), context_(context) {
    if (!callback_ || !littleEndian())
        throw std::invalid_argument("Checkpoint writer requires a little-endian provider and callback");
}

void CheckpointWriter::write(const void* input, size_t count) {
    if (count > bytes_ - offset_)
        throw std::invalid_argument("Native checkpoint exceeds declared extent");
    const auto* in = static_cast<const uint8_t*>(input);
    transferChunks(count, [&](size_t offset, size_t size) {
        if (callback_(context_, in + offset, size) != 0)
            throw CheckpointWriteError("Native checkpoint write callback rejected bytes");
        offset_ += size;
    });
}

bool validCheckpointBoundary(const VkSplatMeasuredCheckpointInfoV1& info) {
    double timestamp;
    std::memcpy(&timestamp, &info.last_timestamp_bits, sizeof(timestamp));
    const auto& m = info.world_to_normalized_row_major;
    return info.native_bytes >= sizeof(WirePrefix) && info.map_generation > 0 && info.train_slots > 0 &&
        info.train_slots <= info.optimizer_step && info.optimizer_step < std::numeric_limits<int32_t>::max() &&
        info.validation_slots == 1 && info.muted_seed_splats >= 4 && info.muted_seed_splats <= 4096 &&
        info.live_splats > info.muted_seed_splats && info.live_splats <= (UINT64_C(1) << 20) &&
        info.last_uid == info.live_splats && info.next_uid == info.last_uid + 1 &&
        info.last_append_slot < info.train_slots && info.last_optimized_slot < info.train_slots &&
        info.last_optimized_append_slot == info.last_append_slot && info.last_optimized_generation == info.map_generation &&
        std::isfinite(timestamp) && timestamp >= 0.0 && std::isfinite(info.scene_scale) && info.scene_scale > 0.f &&
        std::all_of(std::begin(m), std::end(m), [](float value) { return std::isfinite(value); }) &&
        m[12] == 0.f && m[13] == 0.f && m[14] == 0.f && m[15] == 1.f && info.reserved == 0;
}

uint64_t checkpointPrefixSize(uint64_t live_splats) {
    if (live_splats > SIZE_MAX)
        throw std::invalid_argument("Native checkpoint row extent exceeds host representation");
    const auto sizes = measuredMapByteSizes(static_cast<size_t>(live_splats));
    return sizeof(WirePrefix) + live_splats * sizeof(uint64_t) + std::accumulate(sizes.begin(), sizes.end(), UINT64_C(0));
}

uint64_t checkpointSlotSize(size_t id_bytes, uint32_t width, uint32_t height,
    MeasuredCheckpointProfile profile, uint32_t depth_width, uint32_t depth_height) {
    if (id_bytes == 0 || id_bytes > 255)
        throw std::invalid_argument("Native checkpoint source ID length is out of range");
    const auto sizes = measuredTrainSlotByteSizes(width, height, profile, depth_width, depth_height);
    const size_t extension = profile == MeasuredCheckpointProfile::PackedU16 ? sizeof(WirePackedDepth) : 0;
    return sizeof(WireSlot) + extension + id_bytes + sizes[0] + sizes[1];
}

void writeCheckpointPrefix(CheckpointWriter& writer, const VkSplatMeasuredCheckpointInfoV1& info,
                           const MeasuredMapState& map, MeasuredCheckpointProfile profile) {
    if (!validCheckpointBoundary(info) || !mapAgreesWithBoundary(map, info))
        throw std::invalid_argument("Native checkpoint prefix has inconsistent boundary data");
    const WirePrefix wire{checkpointMagic(profile), info, map.applied_adam_step, static_cast<uint32_t>(map.parameter_mask_count)};
    writer.write(&wire, sizeof(wire));
    writer.write(map.uids.data(), map.uids.size() * sizeof(uint64_t));
    for (const auto& bytes : map.device)
        writer.write(bytes.data(), bytes.size());
}

MeasuredCheckpointPrefix readCheckpointPrefix(CheckpointReader& reader, size_t max_buffer_bytes,
    const VkSplatMeasuredCheckpointInfoV1* expected, MeasuredCheckpointProfile profile) {
    WirePrefix wire{};
    reader.read(&wire, sizeof(wire));
    const auto& info = wire.info;
    if (wire.magic != checkpointMagic(profile) || info.native_bytes != reader.length() || !validCheckpointBoundary(info))
        throw std::invalid_argument("Native checkpoint prefix or version is invalid");
    const uint64_t prefix_bytes = checkpointPrefixSize(info.live_splats);
    const auto minimum_slot_bytes = checkpointSlotSize(1, 1, 1, profile, 1, 1);
    if (prefix_bytes > info.native_bytes || info.train_slots > (info.native_bytes - prefix_bytes) / minimum_slot_bytes)
        throw std::invalid_argument("Native checkpoint payload extents are truncated");
    if (expected && std::memcmp(&info, expected, sizeof(info)) != 0)
        throw CheckpointBoundaryMismatch("Native checkpoint boundary differs from the authorized state");
    const auto sizes = measuredMapByteSizes(info.live_splats);
    if (*std::max_element(sizes.begin(), sizes.end()) > max_buffer_bytes)
        throw CheckpointStorageLimit("Native checkpoint map exceeds the device storage limit");
    MeasuredCheckpointPrefix result{};
    result.info = info;
    auto& map = result.map;
    map.generation = info.map_generation;
    map.applied_adam_step = wire.applied_adam_step;
    map.muted_seed_splats = info.muted_seed_splats;
    map.next_uid = info.next_uid;
    map.parameter_mask_count = wire.parameter_mask_count;
    map.uids.resize(info.live_splats);
    reader.read(map.uids.data(), map.uids.size() * sizeof(uint64_t));
    for (size_t i = 0; i < sizes.size(); ++i) {
        map.device[i].resize(sizes[i]);
        reader.read(map.device[i].data(), sizes[i]);
    }
    if (!mapAgreesWithBoundary(map, info))
        throw std::invalid_argument("Native checkpoint map data is invalid");
    return result;
}

void writeCheckpointSlot(CheckpointWriter& writer, const MeasuredTrainSlotState& slot,
                         MeasuredCheckpointProfile profile) {
    if (slot.depth_format != static_cast<uint32_t>(profile) || !validMeasuredTrainSlotState(slot))
        throw std::invalid_argument("Native checkpoint training slot data is invalid");
    const WireSlot wire{slot.slot, static_cast<uint32_t>(slot.source_id.size()), slot.width, slot.height, 0,
                        slot.fx, slot.fy, slot.cx, slot.cy, slot.world_to_camera_normalized};
    writer.write(&wire, sizeof(wire));
    if (profile == MeasuredCheckpointProfile::PackedU16) {
        const WirePackedDepth depth{slot.depth_width, slot.depth_height, slot.depth_format, 0};
        writer.write(&depth, sizeof(depth));
    }
    writer.write(slot.source_id.data(), slot.source_id.size());
    writer.write(slot.rgba.data(), slot.rgba.size());
    writer.write(slot.depth_weight.data(), slot.depth_weight.size());
}

MeasuredTrainSlotState readCheckpointSlot(CheckpointReader& reader, uint64_t expected_slot, size_t max_buffer_bytes,
                                          MeasuredCheckpointProfile profile) {
    const auto start = reader.position();
    WireSlot wire{};
    reader.read(&wire, sizeof(wire));
    WirePackedDepth depth{};
    if (profile == MeasuredCheckpointProfile::PackedU16) {
        reader.read(&depth, sizeof(depth));
        if (depth.format != static_cast<uint32_t>(profile) || depth.reserved != 0)
            throw std::invalid_argument("Native checkpoint requires packed depth format 1");
    }
    const auto bytes = checkpointSlotSize(wire.source_id_bytes, wire.width, wire.height,
                                          profile, depth.width, depth.height);
    if (wire.slot != expected_slot || wire.slot > SIZE_MAX || wire.reserved != 0 || bytes > reader.length() - start)
        throw std::invalid_argument("Native checkpoint training slot order or extent is invalid");
    const auto sizes = measuredTrainSlotByteSizes(wire.width, wire.height, profile, depth.width, depth.height);
    if (std::max(sizes[0], sizes[1]) > max_buffer_bytes)
        throw CheckpointStorageLimit("Native checkpoint slot exceeds the device storage limit");
    MeasuredTrainSlotState state{static_cast<size_t>(wire.slot), {}, wire.width, wire.height, wire.fx, wire.fy,
                                 wire.cx, wire.cy, wire.world_to_camera_normalized, {}, {},
                                 depth.format, depth.width, depth.height};
    state.source_id.resize(wire.source_id_bytes);
    reader.read(state.source_id.data(), state.source_id.size());
    state.rgba.resize(sizes[0]);
    state.depth_weight.resize(sizes[1]);
    reader.read(state.rgba.data(), state.rgba.size());
    reader.read(state.depth_weight.data(), state.depth_weight.size());
    if (!validMeasuredTrainSlotState(state))
        throw std::invalid_argument("Native checkpoint training slot calibration or payload is invalid");
    return state;
}

namespace {

template<typename Verify>
void verifySlots(CheckpointReader& reader, uint64_t count, size_t max_buffer_bytes,
                 MeasuredCheckpointProfile profile, Verify verify) {
    for (uint64_t i = 0; i < count; ++i) {
        const auto slot = readCheckpointSlot(reader, i, max_buffer_bytes, profile);
        if (verify(i, slot) != 0)
            throw std::invalid_argument("Native checkpoint training identity differs from authorized history");
    }
    if (reader.remaining() != 0)
        throw std::invalid_argument("Native checkpoint has trailing data");
}
}  // namespace

void verifyCheckpointSlots(CheckpointReader& reader, uint64_t count, size_t max_buffer_bytes,
                           VkSplatCheckpointVerifySlotV1 verify, void* context) {
    if (!verify)
        throw std::invalid_argument("Native checkpoint slot verifier is required");
    verifySlots(reader, count, max_buffer_bytes, MeasuredCheckpointProfile::AlignedFp32,
        [&](uint64_t i, const MeasuredTrainSlotState& slot) {
            return verify(context, i, slot.source_id.data(), static_cast<uint32_t>(slot.source_id.size()));
        });
}

void verifyCheckpointSlots(CheckpointReader& reader, uint64_t count, size_t max_buffer_bytes,
                           VkSplatCheckpointVerifyPackedSlotV1 verify, void* context) {
    if (!verify)
        throw std::invalid_argument("Native checkpoint slot verifier is required");
    verifySlots(reader, count, max_buffer_bytes, MeasuredCheckpointProfile::PackedU16,
        [&](uint64_t i, const MeasuredTrainSlotState& slot) {
            return verify(context, i, slot.source_id.data(), static_cast<uint32_t>(slot.source_id.size()),
                          slot.width, slot.height, slot.depth_width, slot.depth_height);
        });
}
}  // namespace vksplat::native
