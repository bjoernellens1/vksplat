#include "vksplat_session.h"

#include "gs_trainer.h"

#include <new>

struct VkSplatSession {
    VulkanGSTrainer trainer;
};

uint32_t vksplat_session_abi_version(void) {
    return 1;
}

VkSplatSessionStatus vksplat_session_create(VkSplatSession **out) {
    if (out == nullptr) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    *out = nullptr;
    try {
        *out = new VkSplatSession();
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

void vksplat_session_destroy(VkSplatSession *session) {
    delete session;
}

VkSplatSessionStatus vksplat_session_get_map_generation(const VkSplatSession *session, uint64_t *generation) {
    if (session == nullptr || generation == nullptr) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    *generation = session->trainer.get_map_generation();
    return VKSPLAT_SESSION_OK;
}
