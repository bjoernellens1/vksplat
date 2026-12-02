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
};

VKSPLAT_SESSION_API uint32_t vksplat_session_abi_version(void);

/* Creates the real trainer's host state. Creating and destroying a session
 * does not open a device. Each live session has one serialized caller, which
 * must release it exactly once and keep it alive across reads. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_create(VkSplatSession **out);
VKSPLAT_SESSION_API void vksplat_session_destroy(VkSplatSession *session);

/* Reads the trainer's map generation. On failure, generation is unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_map_generation(
    const VkSplatSession *session,
    uint64_t *generation
);

#ifdef __cplusplus
}
#endif
#endif
