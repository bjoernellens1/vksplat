#include "native_c7b_transport_fixture.h"

#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(VkSplatC7bFixtureSeedReceiptV1) == 72, "C7b seed receipt shape");
_Static_assert(sizeof(VkSplatC7bFixtureEditV1) == 24, "C7b edit request shape");
_Static_assert(sizeof(VkSplatC7bFixtureEditReceiptV1) == 56, "C7b edit receipt shape");
_Static_assert(offsetof(VkSplatC7bFixtureEditReceiptV1, opacity_before) == 32, "C7b receipt float fields");

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

int main(void) {
    VkSplatSessionStatus (*seed)(VkSplatSession*, VkSplatC7bFixtureSeedReceiptV1*) =
        dlsym(RTLD_DEFAULT, "vksplat_session_seed_c7b_transport_fixture_v1");
    VkSplatSessionStatus (*apply)(VkSplatSession*, const VkSplatC7bFixtureEditV1*, VkSplatC7bFixtureEditReceiptV1*) =
        dlsym(RTLD_DEFAULT, "vksplat_session_apply_c7b_transport_fixture_v1");
    VkSplatSessionStatus (*read_adam)(VkSplatSession*, uint64_t, const VkSplatMeasuredAdamOutputV1*) =
        dlsym(RTLD_DEFAULT, "vksplat_session_read_c7b_transport_fixture_adam_v1");
    CHECK(seed && apply && read_adam);

    VkSplatSession* session = NULL;
    CHECK(vksplat_session_create(&session) == VKSPLAT_SESSION_OK);
    VkSplatC7bFixtureSeedReceiptV1 seeded;
    memset(&seeded, 0x7f, sizeof(seeded));
    VkSplatC7bFixtureSeedReceiptV1 seed_sentinel;
    memcpy(&seed_sentinel, &seeded, sizeof(seeded));
    CHECK(seed(NULL, &seeded) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(seed(session, &seeded) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(memcmp(&seeded, &seed_sentinel, sizeof(seeded)) == 0);

    VkSplatC7bFixtureEditV1 input = {6, 43, 0x3f333333u, 0};
    VkSplatC7bFixtureEditReceiptV1 edited;
    memset(&edited, 0x7f, sizeof(edited));
    VkSplatC7bFixtureEditReceiptV1 edit_sentinel;
    memcpy(&edit_sentinel, &edited, sizeof(edited));
    CHECK(apply(NULL, &input, &edited) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(apply(session, &input, &edited) == VKSPLAT_SESSION_BAD_STATE);
    input.reserved = 1;
    CHECK(apply(session, &input, &edited) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.reserved = 0;
    input.expected_generation = 0;
    CHECK(apply(session, &input, &edited) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    input.expected_generation = 6;
    input.target_uid = 0;
    CHECK(apply(session, &input, &edited) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(memcmp(&edited, &edit_sentinel, sizeof(edited)) == 0);

    float xyz[336] = {123.0f}, sh_first[3072] = {123.0f}, sh_second[3072] = {123.0f};
    float rotations[448] = {123.0f}, scales_opacity[448] = {123.0f};
    VkSplatMeasuredAdamOutputV1 adam = {56, 3072, xyz, sh_first, sh_second, rotations, scales_opacity};
    CHECK(read_adam(session, 6, &adam) == VKSPLAT_SESSION_BAD_STATE);
    CHECK(read_adam(session, 6, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(xyz[0] == 123.0f && sh_first[0] == 123.0f && sh_second[0] == 123.0f &&
          rotations[0] == 123.0f && scales_opacity[0] == 123.0f);
    uint64_t generation = 0;
    CHECK(vksplat_session_get_map_generation(session, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    vksplat_session_destroy(session);
    return 0;
}
