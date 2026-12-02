#include "vksplat_session.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

int main(void) {
    const char root[] = "/verified-fixtures/bootstrap_empty_dataset";
    const VkSplatColmapBootstrapV1 valid = {
        .dataset_dir = root,
        .dataset_dir_bytes = sizeof(root) - 1,
        .expected_generation = 1,
        .expected_seed_splats = 16,
        .global_scale = 1.0f,
        .init_scale = 1.0f,
        .init_opacity = 0.1f,
    };
    VkSplatSession *session = NULL;
    CHECK(vksplat_session_create(&session) == VKSPLAT_SESSION_OK);
    VkSplatColmapBootstrapReceiptV1 out = {.map_generation = 99, .seed_splats = 99};
    CHECK(vksplat_session_bootstrap_colmap_v1(NULL, &valid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_bootstrap_colmap_v1(session, NULL, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &valid, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &valid, &out) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(out.map_generation == 99 && out.seed_splats == 99);

    VkSplatColmapBootstrapV1 invalid = valid;
    invalid.dataset_dir = NULL;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.dataset_dir_bytes = sizeof(root);  // the byte count excludes NUL
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid.dataset_dir_bytes = UINT32_MAX;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.expected_seed_splats = 0;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.global_scale = NAN;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.init_scale = 0;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    invalid = valid;
    invalid.init_opacity = 1;
    CHECK(vksplat_session_bootstrap_colmap_v1(session, &invalid, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out.map_generation == 99 && out.seed_splats == 99);
    VkSplatStreamingBootstrapReceiptV1 streaming = {.map_generation_after = 99, .settled_uploads = 99};
    CHECK(vksplat_session_mute_bootstrap_v1(NULL, 2, 16, &streaming) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_mute_bootstrap_v1(session, 0, 16, &streaming) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_mute_bootstrap_v1(session, 2, 0, &streaming) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_mute_bootstrap_v1(session, 2, 16, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_mute_bootstrap_v1(session, 2, 16, &streaming) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(streaming.map_generation_after == 99 && streaming.settled_uploads == 99);
    uint64_t generation = 0;
    CHECK(vksplat_session_get_map_generation(session, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    vksplat_session_destroy(session);
    return 0;
}
