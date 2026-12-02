#include "vksplat_session.h"

#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

int main(void) {
    VkSplatSession *first = NULL;
    VkSplatSession *second = NULL;
    uint64_t generation = 99;
    CHECK(vksplat_session_abi_version() == 1);
    CHECK(vksplat_session_create(NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_map_generation(NULL, &generation) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(generation == 99);
    CHECK(vksplat_session_create(&first) == VKSPLAT_SESSION_OK);
    CHECK(vksplat_session_create(&second) == VKSPLAT_SESSION_OK);
    CHECK(first && second && first != second);
    CHECK(vksplat_session_get_map_generation(first, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_get_map_generation(first, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    vksplat_session_destroy(first);
    generation = 99;
    CHECK(vksplat_session_get_map_generation(second, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    vksplat_session_destroy(second);
    vksplat_session_destroy(NULL);
    return 0;
}
