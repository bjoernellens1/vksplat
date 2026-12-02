#pragma once

#include "native_measured_map_transfer.h"
#include "native_measured_slot_transfer.h"
#include "vksplat_session.h"

#include <stdexcept>

namespace vksplat::native {

struct CheckpointWriteError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CheckpointStorageLimit : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CheckpointBoundaryMismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class CheckpointReader {
public:
    CheckpointReader(uint64_t bytes, VkSplatCheckpointReadAtV1 callback, void* context);
    void read(void* output, size_t count);
    void seek(uint64_t offset);
    uint64_t position() const { return offset_; }
    uint64_t length() const { return bytes_; }
    uint64_t remaining() const { return bytes_ - offset_; }
private:
    uint64_t bytes_;
    VkSplatCheckpointReadAtV1 callback_;
    void* context_;
    uint64_t offset_ = 0;
};

class CheckpointWriter {
public:
    CheckpointWriter(uint64_t bytes, VkSplatCheckpointWriteV1 callback, void* context);
    void write(const void* input, size_t count);
    uint64_t position() const { return offset_; }
private:
    uint64_t bytes_;
    VkSplatCheckpointWriteV1 callback_;
    void* context_;
    uint64_t offset_ = 0;
};

struct MeasuredCheckpointPrefix {
    VkSplatMeasuredCheckpointInfoV1 info{};
    MeasuredMapState map;
};

bool validCheckpointBoundary(const VkSplatMeasuredCheckpointInfoV1& info);
uint64_t checkpointPrefixSize(uint64_t live_splats);
uint64_t checkpointSlotSize(size_t id_bytes, uint32_t width, uint32_t height,
    MeasuredCheckpointProfile profile = MeasuredCheckpointProfile::AlignedFp32,
    uint32_t depth_width = 0, uint32_t depth_height = 0);
void writeCheckpointPrefix(CheckpointWriter& writer, const VkSplatMeasuredCheckpointInfoV1& info,
                           const MeasuredMapState& map,
                           MeasuredCheckpointProfile profile = MeasuredCheckpointProfile::AlignedFp32);
MeasuredCheckpointPrefix readCheckpointPrefix(CheckpointReader& reader, size_t max_buffer_bytes,
    const VkSplatMeasuredCheckpointInfoV1* expected = nullptr,
    MeasuredCheckpointProfile profile = MeasuredCheckpointProfile::AlignedFp32);
void writeCheckpointSlot(CheckpointWriter& writer, const MeasuredTrainSlotState& slot,
    MeasuredCheckpointProfile profile = MeasuredCheckpointProfile::AlignedFp32);
MeasuredTrainSlotState readCheckpointSlot(CheckpointReader& reader, uint64_t expected_slot, size_t max_buffer_bytes,
    MeasuredCheckpointProfile profile = MeasuredCheckpointProfile::AlignedFp32);
void verifyCheckpointSlots(CheckpointReader& reader, uint64_t count, size_t max_buffer_bytes,
                           VkSplatCheckpointVerifySlotV1 verify, void* context);
void verifyCheckpointSlots(CheckpointReader& reader, uint64_t count, size_t max_buffer_bytes,
                           VkSplatCheckpointVerifyPackedSlotV1 verify, void* context);

}  // namespace vksplat::native
