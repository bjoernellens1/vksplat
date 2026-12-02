#include "vksplat_session.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

int main(void) {
    uint8_t rgba[16] = {0};
    float depth[4] = {1, 0, NAN, 2};
    const char name[] = "first-admitted";
    const VkSplatRgbdFrameV1 valid = {
        .source_id = name,
        .source_id_bytes = sizeof(name) - 1,
        .timestamp_s = 1,
        .expected_generation = 2,
        .expected_train_slot = 0,
        .width = 2,
        .height = 2,
        .fx = 2.5f,
        .fy = 2.5f,
        .cx = 1,
        .cy = 1,
        .c2w_row_major = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
        .rgba = rgba,
        .rgba_bytes = sizeof(rgba),
        .depth_m = depth,
        .depth_values = sizeof(depth) / sizeof(*depth),
    };
    VkSplatSession *session = NULL;
    CHECK(vksplat_session_create(&session) == VKSPLAT_SESSION_OK);
    VkSplatRgbdReceiptV1 out = {.map_generation_after = 99, .train_slot = 99};
    CHECK(vksplat_session_admit_rgbd_v1(NULL, &valid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_v1(session, NULL, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_v1(session, &valid, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_v1(session, &valid, &out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(out.map_generation_after == 99 && out.train_slot == 99);

    VkSplatRgbdFrameV1 invalid = valid;
    invalid.timestamp_s = NAN;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.timestamp_s = -1;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.source_id_bytes = sizeof(name);
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.width = UINT32_MAX;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.depth_values = 3;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.rgba_bytes = 15;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.fx = 0;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.c2w_row_major[0] = 0;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.c2w_row_major[15] = 0;
    CHECK(vksplat_session_admit_rgbd_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out.map_generation_after == 99 && out.train_slot == 99);
    _Static_assert(sizeof(VkSplatRgbdU16FrameV1) == 184, "packed admission request layout");
    _Static_assert(offsetof(VkSplatRgbdU16FrameV1, depth_mm) == 168, "packed samples offset");
    _Static_assert(sizeof(VkSplatRgbdU16ReceiptV1) == 144, "packed admission receipt layout");
    _Static_assert(offsetof(VkSplatRgbdU16ReceiptV1, depth_format) == 136, "packed depth format offset");
    uint16_t millimetres[] = {0, 1001, UINT16_MAX};
    VkSplatRgbdU16FrameV1 u16 = {
        .frame = valid,
        .depth_width = 3, .depth_height = 1,
        .depth_mm = millimetres, .depth_values = 3,
    };
    u16.frame.depth_m = NULL;
    u16.frame.depth_values = 0;
    VkSplatRgbdU16ReceiptV1 u16_out;
    memset(&u16_out, 0xab, sizeof(u16_out));
    uint8_t u16_sentinel[sizeof(u16_out)];
    memcpy(u16_sentinel, &u16_out, sizeof(u16_out));

    CHECK(vksplat_session_admit_rgbd_u16_v1(NULL, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, NULL, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_BAD_STATE);
    u16.depth_width = 0;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.depth_width = UINT32_MAX;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.depth_width = 3;
    u16.depth_values = 2;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.depth_values = 3;
    u16.depth_mm = NULL;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    _Alignas(uint16_t) uint8_t misaligned[8] = {0};
    u16.depth_mm = (const uint16_t *)(misaligned + 1);
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.depth_mm = millimetres;
    u16.frame.depth_m = depth;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.frame.depth_m = NULL;
    u16.frame.depth_values = 4;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.frame.depth_values = 0;
    u16.frame.c2w_row_major[15] = 0;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    u16.frame.c2w_row_major[15] = 1;
    CHECK(vksplat_session_admit_rgbd_u16_v1(session, &u16, &u16_out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(memcmp(&u16_out, u16_sentinel, sizeof(u16_out)) == 0);

    _Static_assert(sizeof(VkSplatRgbdU16ReadV1) == 64, "packed read request layout");
    _Static_assert(offsetof(VkSplatRgbdU16ReadV1, depth_words) == 48, "packed destination offset");
    _Static_assert(sizeof(VkSplatRgbdU16ReadReceiptV1) == 64, "packed read receipt layout");
    _Static_assert(offsetof(VkSplatRgbdU16ReadReceiptV1, depth_format) == 56, "packed read format offset");
    uint32_t words[2] = {0x50, 0x60};
    const uint8_t rgba_sentinel[sizeof(rgba)] = {0};
    VkSplatRgbdU16ReadV1 read = {
        .expected_generation = 2,
        .rgb_width = 2, .rgb_height = 2, .depth_width = 3, .depth_height = 1,
        .rgba = rgba, .rgba_bytes = sizeof(rgba), .depth_words = words, .depth_word_count = 2,
    };
    VkSplatRgbdU16ReadReceiptV1 read_out;
    memset(&read_out, 0xbc, sizeof(read_out));
    uint8_t read_sentinel[sizeof(read_out)];
    memcpy(read_sentinel, &read_out, sizeof(read_out));
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_rgbd_u16_v1(session, NULL, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.expected_generation = 0;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.expected_generation = 2;
    read.depth_word_count = 1;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.depth_word_count = 2;
    read.rgba_bytes--;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.rgba_bytes++;
    read.depth_height = 0;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.depth_height = 1;
    read.depth_words = NULL;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.depth_words = words;
    read.rgba = (uint8_t*)words;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, &read_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    read.rgba = rgba;
    CHECK(vksplat_session_read_rgbd_u16_v1(session, &read, (VkSplatRgbdU16ReadReceiptV1*)&read) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(memcmp(&read_out, read_sentinel, sizeof(read_out)) == 0);
    CHECK(memcmp(rgba, rgba_sentinel, sizeof(rgba)) == 0 && words[0] == 0x50 && words[1] == 0x60);

    _Static_assert(sizeof(VkSplatTrainSlotDepthOptimizeV1) == 32, "depth step request layout");
    _Static_assert(offsetof(VkSplatTrainSlotDepthOptimizeV1, depth_weight) == 24, "depth weight offset");
    _Static_assert(sizeof(VkSplatTrainSlotDepthOptimizeReceiptV1) == 112, "depth step receipt layout");
    _Static_assert(offsetof(VkSplatTrainSlotDepthOptimizeReceiptV1, depth_format) == 104, "applied format offset");
    VkSplatTrainSlotDepthOptimizeV1 depth_step = {
        .step = {.expected_generation = 2, .train_slot = 0},
        .depth_weight = 0.5f, .depth_huber_delta_m = 0.15f,
    };
    VkSplatTrainSlotDepthOptimizeReceiptV1 depth_step_out;
    memset(&depth_step_out, 0xee, sizeof(depth_step_out));
    uint8_t depth_step_sentinel[sizeof(depth_step_out)];
    memcpy(depth_step_sentinel, &depth_step_out, sizeof(depth_step_out));
    CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, &depth_step_out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_optimize_train_slot_depth_v1(NULL, &depth_step, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_train_slot_depth_v1(session, NULL, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    for (uint32_t mode = 1; mode <= 4; ++mode) {
        depth_step.step.backward_mode = mode;
        CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    }
    depth_step.step.backward_mode = VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT;
    const float bad_values[] = {0, -0.5f, INFINITY, NAN};
    for (size_t i = 0; i < sizeof(bad_values)/sizeof(*bad_values); ++i) {
        depth_step.depth_weight = bad_values[i];
        CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
        depth_step.depth_weight = 0.5f;
        depth_step.depth_huber_delta_m = bad_values[i];
        CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
        depth_step.depth_huber_delta_m = 0.15f;
    }
    depth_step.step.expected_optimizer_step = INT32_MAX;
    CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step, &depth_step_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    depth_step.step.expected_optimizer_step = 0;
    CHECK(vksplat_session_optimize_train_slot_depth_v1(session, &depth_step,
          (VkSplatTrainSlotDepthOptimizeReceiptV1*)&depth_step) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(memcmp(&depth_step_out, depth_step_sentinel, sizeof(depth_step_out)) == 0);

    float packed[8] = {42};
    CHECK(vksplat_session_read_rgbd_v1(session, 2, 0, rgba, sizeof(rgba), packed, 8) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(packed[0] == 42);

    float xyz[3] = {0, 0, 1};
    float sh[48] = {0};
    float quaternion[4] = {1, 0, 0, 0};
    float scales[3] = {0.01f, 0.02f, 0.03f};
    float opacity[1] = {0.85f};
    VkSplatMeasuredAppendV1 append = {
        .expected_generation = 2,
        .train_slot = 0,
        .splat_count = 1,
        .xyz_normalized = xyz, .xyz_values = 3,
        .sh = sh, .sh_values = 48,
        .rotations_wxyz = quaternion, .rotation_values = 4,
        .scales_normalized = scales, .scale_values = 3,
        .opacity = opacity, .opacity_values = 1,
    };
    uint64_t appended_uid = 91;
    VkSplatMeasuredAppendReceiptV1 append_out = {.map_generation_after = 99, .live_splats = 99};
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 0, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    append.sh_values--;
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    append.sh_values++;
    scales[1] = 0;
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    scales[1] = 0.02f;
    quaternion[0] = 0;
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    quaternion[0] = FLT_MIN;
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    quaternion[0] = 1;
    opacity[0] = INFINITY;
    CHECK(vksplat_session_append_measured_v1(session, &append, &appended_uid, 1, &append_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(appended_uid == 91 && append_out.map_generation_after == 99 && append_out.live_splats == 99);

    int32_t group = -99;
    float scales_opacity[4] = {23};
    VkSplatMeasuredMapOutputV1 map_out = {
        .splat_count = 1,
        .uids = &appended_uid,
        .xyz_normalized = xyz,
        .sh = sh,
        .rotations_wxyz = quaternion,
        .scales_opacity = scales_opacity,
        .device_group_ids = &group,
    };
    CHECK(vksplat_session_read_measured_map_v1(session, 2, &map_out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(vksplat_session_read_measured_map_v1(session, 0, &map_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    map_out.sh = NULL;
    CHECK(vksplat_session_read_measured_map_v1(session, 2, &map_out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(appended_uid == 91 && group == -99 && scales_opacity[0] == 23);
    vksplat_session_destroy(session);
    return 0;
}
