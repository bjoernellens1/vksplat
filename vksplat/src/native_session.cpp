#include "vksplat_session.h"

#include "gs_trainer.h"
#include "perf_timer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <new>

namespace {
std::atomic_bool vulkan_session_active{false};

constexpr uint32_t kMaxFrameDimension = 4096;

bool copy_finite_row_major(const glm::mat4& matrix, float (&output)[16]) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(matrix[c][r]))
                return false;
            output[4 * r + c] = matrix[c][r];
        }
    }
    return true;
}

bool valid_frame_calibration(const VkSplatRgbdFrameV1& frame) {
    if (!std::isfinite(frame.fx) || frame.fx <= 0.0f || !std::isfinite(frame.fy) || frame.fy <= 0.0f ||
        !std::isfinite(frame.cx) || !std::isfinite(frame.cy))
        return false;
    const float* m = frame.c2w_row_major;
    if (!std::all_of(m, m + 16, [](float x) { return std::isfinite(x); }) ||
        m[12] != 0.0f || m[13] != 0.0f || m[14] != 0.0f || m[15] != 1.0f)
        return false;
    const double determinant = glm::determinant(glm::dmat3(
        m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]));
    return std::isfinite(determinant) && determinant > 1e-6;
}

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
    std::unique_ptr<VulkanGSPipelineBuffers> map;
    enum class MapState { Empty, Seeded, Failed };
    MapState map_state = MapState::Empty;
    double last_frame_timestamp_s = -std::numeric_limits<double>::infinity();

    ~VkSplatSession() {
        if (map) {
            trainer.waitIdle();
            trainer.cleanupBuffers(*map);
        }
    }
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
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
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

VkSplatSessionStatus vksplat_session_bootstrap_colmap_v1(
    VkSplatSession *session, const VkSplatColmapBootstrapV1 *input, VkSplatColmapBootstrapReceiptV1 *out
) {
    if (!session || !input || !out || !input->dataset_dir ||
        input->dataset_dir_bytes == 0 || input->dataset_dir_bytes > 4096 ||
        std::memchr(input->dataset_dir, '\0', input->dataset_dir_bytes) ||
        input->expected_generation == 0 || input->expected_seed_splats < 4 || input->expected_seed_splats > 4096 ||
        !std::isfinite(input->global_scale) || input->global_scale <= 0.0f ||
        !std::isfinite(input->init_scale) || input->init_scale <= 0.0f ||
        !std::isfinite(input->init_opacity) || input->init_opacity <= 0.0f || input->init_opacity >= 1.0f)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (!session->vulkan_lease.active || session->map_state != VkSplatSession::MapState::Empty)
        return VKSPLAT_SESSION_BAD_STATE;
    if (input->expected_generation != session->trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;

    try {
        const auto root = std::filesystem::u8path(input->dataset_dir, input->dataset_dir + input->dataset_dir_bytes);
        if (!root.is_absolute())
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        TrainerConfig config{};
        config.dataset_dir = root.string();
        config.image_dir = (root / "images").string() + '/';
        config.sparse_dir = (root / "sparse" / "0").string() + '/';
        config.eval_interval = 8;
        config.image_cache_device = TrainerConfig::CacheImage::CPU;
        config.global_scale = input->global_scale;
        config.init_scale = input->init_scale;
        config.init_opacity = input->init_opacity;

        session->map = std::make_unique<VulkanGSPipelineBuffers>();
        session->map_state = VkSplatSession::MapState::Failed;
        VulkanGSPipeline::SubmissionProbe submissions(session->trainer, true);
        session->trainer.load_colmap_dataset(config, *session->map, input->expected_seed_splats);
        session->trainer.clear_train_images();

        const auto& uids = session->trainer.get_splat_uids();
        const auto generation = session->trainer.get_map_generation();
        const auto train_slots = session->trainer.num_train();
        const auto validation_slots = session->trainer.num_val();
        if (session->map->num_splats != input->expected_seed_splats || uids.size() != input->expected_seed_splats ||
            generation != input->expected_generation + 1 || train_slots != 0 || validation_slots != 1 ||
            submissions.count == 0)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        for (const auto* row_data : {&session->map->xyz_ws, &session->map->scales_opacs,
                                     &session->map->rotations, &session->map->sh_coeffs}) {
            if (!std::all_of(row_data->begin(), row_data->end(), [](float value) { return std::isfinite(value); }))
                return VKSPLAT_SESSION_INTERNAL_ERROR;
        }
        VkSplatColmapBootstrapReceiptV1 receipt{};
        receipt.map_generation = generation;
        receipt.first_uid = uids.front();
        receipt.last_uid = uids.back();
        receipt.queue_submissions = submissions.count;
        receipt.seed_splats = static_cast<uint32_t>(uids.size());
        receipt.train_slots = static_cast<uint32_t>(train_slots);
        receipt.validation_slots = static_cast<uint32_t>(validation_slots);
        if (!copy_finite_row_major(session->trainer.get_dataparser_transform(), receipt.world_to_normalized_row_major))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        session->map_state = VkSplatSession::MapState::Seeded;
        *out = receipt;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::invalid_argument &) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_BOOTSTRAP_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_admit_rgbd_v1(
    VkSplatSession *session, const VkSplatRgbdFrameV1 *input, VkSplatRgbdReceiptV1 *out
) {
    if (!session || !input || !out || !input->source_id || !input->rgba || !input->depth_m ||
        input->source_id_bytes == 0 || input->source_id_bytes > 255 ||
        std::memchr(input->source_id, '\0', input->source_id_bytes) ||
        !std::isfinite(input->timestamp_s) || input->timestamp_s < 0.0 || input->expected_generation == 0 ||
        input->width == 0 || input->height == 0 || input->width > kMaxFrameDimension || input->height > kMaxFrameDimension ||
        reinterpret_cast<uintptr_t>(input->depth_m) % alignof(float) != 0 || !valid_frame_calibration(*input))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const size_t pixels = static_cast<size_t>(input->width) * input->height;
    if (input->rgba_bytes != 4 * pixels || input->depth_values != pixels)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->trainer;
    const uint64_t generation = trainer.get_map_generation();
    if (input->expected_generation != generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (input->expected_train_slot != trainer.num_train())
        return VKSPLAT_SESSION_BAD_STATE;
    if (input->timestamp_s <= session->last_frame_timestamp_s)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    try {
        const std::string source(input->source_id, input->source_id_bytes);
        session->map_state = VkSplatSession::MapState::Failed;
        trainer.async_frame_upload = false;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const uint64_t waits_before = PerfTimer::work_counters.fence_waits_total;
        const size_t slot = trainer.append_train_image_from_memory(
            source, input->rgba, input->height, input->width, input->fx, input->fy, input->cx, input->cy,
            input->c2w_row_major, input->depth_m);
        const auto generation_after = trainer.get_map_generation();
        if (generation_after != generation || slot != input->expected_train_slot || trainer.num_train() != slot + 1)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        const auto& image = trainer.get_train_image(slot);
        if (!image.has_depth || image.depth_format != 0 || image.buffer.deviceBuffer.size != input->rgba_bytes ||
            image.depth_weight.deviceSize() != 2 * pixels || submissions.count != 2 ||
            PerfTimer::work_counters.fence_waits_total - waits_before != submissions.count)
            return VKSPLAT_SESSION_INTERNAL_ERROR;

        VkSplatRgbdReceiptV1 receipt{};
        receipt.timestamp_s = input->timestamp_s;
        receipt.map_generation_before = generation;
        receipt.map_generation_after = generation_after;
        receipt.train_slot = slot;
        receipt.train_slots = trainer.num_train();
        receipt.settled_copy_submissions = submissions.count;
        receipt.rgba_bytes = image.buffer.deviceBuffer.size;
        receipt.depth_weight_bytes = image.depth_weight.deviceBuffer.size;
        if (!copy_finite_row_major(image.camera.world_view_transform, receipt.world_to_camera_normalized_row_major))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        session->last_frame_timestamp_s = input->timestamp_s;
        session->map_state = VkSplatSession::MapState::Seeded;
        *out = receipt;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_read_rgbd_v1(
    VkSplatSession *session, uint64_t generation, uint64_t slot,
    uint8_t *rgba, uint64_t rgba_bytes, float *depth_weight, uint64_t depth_weight_values
) {
    if (!session || !rgba || !depth_weight || generation == 0 ||
        reinterpret_cast<uintptr_t>(depth_weight) % alignof(float) != 0)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->trainer;
    if (generation != trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (slot >= trainer.num_train())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto& image = trainer.get_train_image(slot);
    const size_t pixels = static_cast<size_t>(image.camera.w) * image.camera.h;
    if (rgba_bytes != 4 * pixels || depth_weight_values != 2 * pixels)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    try {
        std::vector<uint8_t> rgb_snapshot(rgba_bytes);
        std::vector<float> depth_snapshot(depth_weight_values);
        trainer.read_train_rgbd(slot, rgb_snapshot.data(), rgb_snapshot.size(), depth_snapshot.data(), depth_snapshot.size());
        std::memcpy(rgba, rgb_snapshot.data(), rgba_bytes);
        std::memcpy(depth_weight, depth_snapshot.data(), depth_weight_values * sizeof(float));
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::invalid_argument &) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    } catch (const std::runtime_error &) {
        session->map_state = VkSplatSession::MapState::Failed;
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}
