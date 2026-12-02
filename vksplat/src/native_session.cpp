#include "vksplat_session.h"

#include "gs_trainer.h"
#include "perf_timer.h"

#include <atomic>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>

namespace {
std::atomic_bool vulkan_session_active{false};

struct VulkanSessionLease {
    bool active = false;

    bool acquire() noexcept {
        bool expected = false;
        active = vulkan_session_active.compare_exchange_strong(expected, true);
        return active;
    }

    ~VulkanSessionLease() {
        if (active)
            vulkan_session_active.store(false);
    }
};
}  // namespace

struct VkSplatSession {
    VulkanSessionLease vulkan_lease;
    VulkanGSTrainer trainer;
    VkSplatDeviceInfoV1 device_info{};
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

const char *vksplat_session_shader_name_v1(uint32_t index) {
    return index < std::size(kShaderNamesV1) ? kShaderNamesV1[index] : nullptr;
}

VkSplatSessionStatus vksplat_session_create_vulkan_v1(
    int32_t device_ordinal, const VkSplatSpirvV1 *shaders, uint32_t shader_count, VkSplatSession **out
) {
    if (!out)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    *out = nullptr;
    if (device_ordinal < 0 || !shaders || shader_count != std::size(kShaderNamesV1))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    constexpr uint32_t kMaxShaderWords = 1u << 18;
    constexpr uint32_t kMaxTotalWords = 1u << 22;
    uint32_t total_words = 0;
    for (uint32_t i = 0; i < shader_count; ++i) {
        const auto& shader = shaders[i];
        if (!shader.name || std::strcmp(shader.name, kShaderNamesV1[i]) != 0 ||
            !shader.words || reinterpret_cast<uintptr_t>(shader.words) % alignof(uint32_t) != 0 ||
            shader.word_count < 5 || shader.word_count > kMaxShaderWords ||
            shader.word_count > kMaxTotalWords - total_words)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        const auto *words = shader.words;
        if (words[0] != 0x07230203u || words[1] < 0x00010000u || words[1] > 0x00010600u ||
            (words[1] & 0x000000ffu) != 0 || words[3] == 0 || words[4] != 0)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        total_words += shader.word_count;
    }

    try {
        auto session = std::make_unique<VkSplatSession>();
        if (!session->vulkan_lease.acquire())
            return VKSPLAT_SESSION_VULKAN_SESSION_ACTIVE;
        ShaderInputs inputs;
        for (uint32_t i = 0; i < shader_count; ++i) {
            const auto& shader = shaders[i];
            inputs.emplace(kShaderNamesV1[i], std::vector<uint32_t>(shader.words, shader.words + shader.word_count));
        }
        VulkanGSPipeline::SubmissionProbe submissions(session->trainer, true);
        try {
            session->trainer.initialize(inputs, device_ordinal, true);
        } catch (...) {
            session->trainer.waitIdle();
            throw;
        }
        VkPhysicalDeviceIDProperties identity{};
        identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &identity;
        auto& info = session->device_info;
        info.queue_family = session->trainer.readPhysicalDeviceIdentity(properties);
        static_assert(sizeof(info.device_uuid) == VK_UUID_SIZE);
        std::memcpy(info.device_uuid, identity.deviceUUID, VK_UUID_SIZE);
        info.vendor_id = properties.properties.vendorID;
        info.device_id = properties.properties.deviceID;
        info.driver_version = properties.properties.driverVersion;
        info.initialization_submissions = submissions.count;
        info.train_slots = session->trainer.num_train();
        info.validation_slots = session->trainer.num_val();
        PerfTimer::reset();
        *out = session.release();
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_get_device_info_v1(const VkSplatSession *session, VkSplatDeviceInfoV1 *info) {
    if (!session || !info || !session->vulkan_lease.active)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    *info = session->device_info;
    return VKSPLAT_SESSION_OK;
}
