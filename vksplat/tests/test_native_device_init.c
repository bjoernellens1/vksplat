#include "vksplat_session.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "Failed: %s\n", #condition); return 1; } \
} while (0)

#ifdef VKSPLAT_TEST_MOCK_VULKAN
unsigned mock_vulkan_instance_calls(void);
bool mock_vulkan_rolled_back(unsigned failures);
#endif

int main(void) {
    enum { shader_count = 73, ordered_depth_shader_count = 75 };
    const uint32_t header[] = {0x07230203, 0x00010300, 0, 1, 0};
    const uint32_t wrong_magic[] = {0x30102030, 0x00010300, 0, 1, 0};
    const uint32_t wrong_schema[] = {0x07230203, 0x00010300, 0, 1, 1};
    VkSplatSpirvV1 shaders[ordered_depth_shader_count];
    for (uint32_t i = 0; i < shader_count; ++i) {
        shaders[i] = (VkSplatSpirvV1){vksplat_session_shader_name_v1(i), header, 5};
        CHECK(shaders[i].name != NULL);
        CHECK(strcmp(shaders[i].name, vksplat_session_ordered_depth_shader_name_v1(i)) == 0);
    }
    for (uint32_t i = shader_count; i < ordered_depth_shader_count; ++i) {
        shaders[i] = (VkSplatSpirvV1){vksplat_session_ordered_depth_shader_name_v1(i), header, 5};
        CHECK(shaders[i].name != NULL);
    }
    CHECK(strcmp(shaders[73].name, "rasterize_backward_per_splat_window_depth_partials") == 0);
    CHECK(strcmp(shaders[74].name, "deterministic_backward_window_depth_gather") == 0);
    CHECK(vksplat_session_ordered_depth_shader_name_v1(75) == NULL);
    CHECK(strcmp(shaders[0].name, "projection_forward") == 0);
    CHECK(strcmp(shaders[shader_count - 1].name, "temporal_depth_reproject_finalize") == 0);
    CHECK(vksplat_session_shader_name_v1(shader_count) == NULL);

    VkSplatSession *session = NULL;
    CHECK(vksplat_session_create(&session) == VKSPLAT_SESSION_OK);
    VkSplatSession *out = session;
    CHECK(vksplat_session_create_vulkan_v1(0, shaders, shader_count, NULL) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(vksplat_session_create_vulkan_v1(-1, shaders, shader_count, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out == NULL);
    out = session;
    CHECK(vksplat_session_create_vulkan_v1(0, NULL, shader_count, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out == NULL);
    out = session;
    CHECK(vksplat_session_create_vulkan_v1(0, shaders, shader_count - 1, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out == NULL);
    VkSplatSpirvV1 original = shaders[72];
    VkSplatSpirvV1 invalid[] = {
        {shaders[0].name, header, 5}, {NULL, header, 5}, {original.name, NULL, 5},
        {original.name, header, 4}, {original.name, header, UINT32_MAX},
        {original.name, wrong_magic, 5}, {original.name, wrong_schema, 5},
    };
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
        shaders[72] = invalid[i];
        out = session;
        CHECK(vksplat_session_create_vulkan_v1(0, shaders, shader_count, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
        CHECK(out == NULL);
    }
    shaders[72] = original;
    CHECK(vksplat_session_create_vulkan_v1(0, shaders, 74, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out == NULL);
    const VkSplatSpirvV1 weighted = shaders[74];
    shaders[74] = shaders[73];
    CHECK(vksplat_session_create_vulkan_v1(0, shaders, 75, &out) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(out == NULL);
    shaders[74] = weighted;
#ifdef VKSPLAT_TEST_MOCK_VULKAN
    CHECK(mock_vulkan_instance_calls() == 0);
#endif
    for (int retry = 0; retry < 2; ++retry) {
        out = session;
        const uint32_t count = retry ? ordered_depth_shader_count : shader_count;
        CHECK(vksplat_session_create_vulkan_v1(0, shaders, count, &out) == VKSPLAT_SESSION_VULKAN_ERROR);
        CHECK(out == NULL);
#ifdef VKSPLAT_TEST_MOCK_VULKAN
        CHECK(mock_vulkan_rolled_back((unsigned)retry + 1));
#endif
    }
    uint64_t generation = 0;
    CHECK(vksplat_session_get_map_generation(session, &generation) == VKSPLAT_SESSION_OK);
    CHECK(generation == 1);
    VkSplatDeviceInfoV1 device_info = {.queue_family = 42};
    CHECK(vksplat_session_get_device_info_v1(session, &device_info) == VKSPLAT_SESSION_INVALID_ARGUMENT);
    CHECK(device_info.queue_family == 42);
    vksplat_session_destroy(session);
    return 0;
}
