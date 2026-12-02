#ifndef VKSPLAT_SESSION_H
#define VKSPLAT_SESSION_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(VKSPLAT_SESSION_BUILD)
#    define VKSPLAT_SESSION_API __declspec(dllexport)
#  else
#    define VKSPLAT_SESSION_API __declspec(dllimport)
#  endif
#else
#  define VKSPLAT_SESSION_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkSplatSession VkSplatSession;
typedef int32_t VkSplatSessionStatus;

enum {
    VKSPLAT_SESSION_OK = 0,
    VKSPLAT_SESSION_INVALID_ARGUMENT = 1,
    VKSPLAT_SESSION_OUT_OF_MEMORY = 2,
    VKSPLAT_SESSION_INTERNAL_ERROR = 3,
    VKSPLAT_SESSION_VULKAN_ERROR = 4,
    VKSPLAT_SESSION_VULKAN_SESSION_ACTIVE = 5,
};

VKSPLAT_SESSION_API uint32_t vksplat_session_abi_version(void);

/* Creates the trainer's host state without a device. Each live session has
 * one serialized caller, which must release it exactly once and keep it alive
 * across reads. Destroy also releases a successfully initialized device. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_create(VkSplatSession **out);
VKSPLAT_SESSION_API void vksplat_session_destroy(VkSplatSession *session);

/* Reads the trainer's map generation. On failure, generation is unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_map_generation(
    const VkSplatSession *session,
    uint64_t *generation
);

typedef struct VkSplatSpirvV1 {
    const char *name;
    const uint32_t *words;
    uint32_t word_count;
} VkSplatSpirvV1;

/* Returns the compiled v1 role at index, or NULL after the last role. */
VKSPLAT_SESSION_API const char *vksplat_session_shader_name_v1(uint32_t index);

/* Opens the requested nonnegative Vulkan device ordinal. The caller must
 * authenticate the shader bytes and supply exactly the v1 roles in order.
 * Names are NUL-terminated. Words are aligned and stay readable for this call.
 * The result owns its shader data. Failure leaves *out NULL. Only one C ABI
 * Vulkan session may be active at a time in this library instance. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_create_vulkan_v1(
    int32_t device_ordinal,
    const VkSplatSpirvV1 *shaders,
    uint32_t shader_count,
    VkSplatSession **out
);

typedef struct VkSplatDeviceInfoV1 {
    uint8_t device_uuid[16];
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint32_t queue_family;
    uint64_t initialization_submissions;
    uint64_t train_slots;
    uint64_t validation_slots;
} VkSplatDeviceInfoV1;

/* Returns the selected physical identity and initial work from a ready device
 * session. Host-only sessions and invalid calls leave info unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_device_info_v1(
    const VkSplatSession *session, VkSplatDeviceInfoV1 *info
);

#ifdef __cplusplus
}
#endif
#endif
