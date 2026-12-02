#include "vksplat_session.h"

#include <float.h>
#include <math.h>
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
