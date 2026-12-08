#include "vksplat_session.h"

#include "gs_training.h"
#include "native_checkpoint_device_transfer.h"
#include "native_optimizer_cursor.h"
#include "native_depth_objective.h"
#include "native_packed_rgbd_readback.h"
#include "native_measured_checkpoint_codec.h"
#include "native_render_state.h"
#include "perf_timer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
std::atomic_bool vulkan_session_active{false};

constexpr uint32_t kMaxFrameDimension = 4096;
constexpr uint64_t kMaxMeasuredAppendRows = 1u << 20;

template<typename T>
bool aligned(const T* values) {
    return values != nullptr && reinterpret_cast<uintptr_t>(values) % alignof(T) == 0;
}

bool finite_values(const float* values, uint64_t length, uint64_t expected) {
    return aligned(values) &&
        length == expected && std::all_of(values, values + expected, [](float x) { return std::isfinite(x); });
}

template<typename Append>
bool validAppendRows(const Append& input, uint64_t uid_count) {
    const auto rows = input.splat_count;
    if (rows == 0 || rows > kMaxMeasuredAppendRows || uid_count != rows ||
        !finite_values(input.xyz_normalized, input.xyz_values, 3 * rows) ||
        !finite_values(input.sh, input.sh_values, 48 * rows) ||
        !finite_values(input.rotations_wxyz, input.rotation_values, 4 * rows) ||
        !finite_values(input.scales_normalized, input.scale_values, 3 * rows) ||
        !finite_values(input.opacity, input.opacity_values, rows))
        return false;
    for (uint64_t row = 0; row < rows; ++row) {
        const float* scale = input.scales_normalized + 3 * row;
        const float* rotation = input.rotations_wxyz + 4 * row;
        const float norm2 = rotation[0] * rotation[0] + rotation[1] * rotation[1] +
            rotation[2] * rotation[2] + rotation[3] * rotation[3];
        if (std::any_of(scale, scale + 3, [](float x) { return x <= 0.0f; }) ||
            !std::isfinite(norm2) || norm2 < std::numeric_limits<float>::min() ||
            input.opacity[row] < 0.0f || input.opacity[row] > 1.0f)
            return false;
    }
    return true;
}

using ByteSpan = std::pair<uintptr_t, uint64_t>;

ByteSpan spanOf(const void* ptr, uint64_t bytes) {
    return {reinterpret_cast<uintptr_t>(ptr), bytes};
}

template<size_t N>
bool distinctSpans(std::array<ByteSpan, N> spans) {
    std::sort(spans.begin(), spans.end());
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto [start, bytes] = spans[i];
        if (!start || bytes > UINTPTR_MAX - start || (i && start - spans[i - 1].first < spans[i - 1].second))
            return false;
    }
    return true;
}

constexpr int32_t kFirstSpeculativeGroup = 1000;
constexpr uint32_t kImaginedGroupState = 1;
constexpr float kC7bFloorOpacity = 1e-4f;
constexpr uint32_t kLegacySplatState = UINT32_MAX;
constexpr uint32_t kUnverifiedSplatState = 0;
constexpr uint32_t kMeasuredLegacyUncertainState = VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN;
constexpr uint32_t kMeasuredFreeSplatState = VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE;
constexpr uint32_t kMetricVerifiedSplatState = 3;
constexpr uint32_t kVerifiedAppearanceMask = TrainerConfig::PG_PARAM_OPACITY |
    TrainerConfig::PG_PARAM_SH_DC | TrainerConfig::PG_PARAM_SH_REST;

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

bool valid_camera_calibration(float fx, float fy, float cx, float cy, const float* m, bool rigid = false) {
    if (!std::isfinite(fx) || fx <= 0.0f || !std::isfinite(fy) || fy <= 0.0f ||
        !std::isfinite(cx) || !std::isfinite(cy))
        return false;
    if (!std::all_of(m, m + 16, [](float x) { return std::isfinite(x); }) ||
        m[12] != 0.0f || m[13] != 0.0f || m[14] != 0.0f || m[15] != 1.0f)
        return false;
    const glm::dmat3 rotation(m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]);
    const double determinant = glm::determinant(rotation);
    if (!std::isfinite(determinant) || determinant <= 1e-6)
        return false;
    if (rigid) {
        constexpr double tolerance = 1e-3;
        const auto gram = glm::transpose(rotation) * rotation;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r)
                if (std::abs(gram[c][r] - (c == r ? 1.0 : 0.0)) > tolerance)
                    return false;
    }
    return true;
}

void configure_measured_optimizer(VulkanGSTraining& training) {
    auto& config = training.config;
    // Measured SceneWeave streaming profile. Lifecycle is external, so the
    // trainer cannot densify, prune, sort or reset the scene during this step.
    config.strategy = TrainerConfig::Strategy::Default;
    config.external_strategy_mode = true;
    config.max_steps = 50'000;
    config.ssim_lambda = 0.2f;
    config.means_lr = 1.6e-4f;
    config.means_lr_final = 1.6e-6f;
    config.features_dc_lr = 0.0025f;
    config.features_rest_lr = 0.000125f;
    config.opacities_lr = 0.05f;
    config.scales_lr = 0.005f;
    config.quats_lr = 0.001f;
    config.refine_start_iter = 100'000;
    config.refine_stop_iter = 200'000;
    config.refine_every = 100;
    config.cap_max = 400'000;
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
    VulkanGSTraining training{};
    VkSplatDeviceInfoV1 device_info{};
    enum class MapState { Empty, Seeded, Failed };
    MapState map_state = MapState::Empty;
    size_t muted_seed_splats = 0;
    double last_frame_timestamp_s = -std::numeric_limits<double>::infinity();
    uint64_t last_measured_append_slot = UINT64_MAX;
    NativeOptimizerCursor optimizer;
    bool adc_gradients_valid = false;
    bool requires_full_queue_drain = false;
    uint32_t mode1_freeze_flags = 0;
    uint32_t measured_splat_state = kMeasuredLegacyUncertainState;
    struct SpeculativeRange { uint64_t first_uid, last_uid; };
    std::vector<SpeculativeRange> speculative_groups;
    struct GeoRefinedAnchor {
        float xyz[3];
        float scales[3];
    };
    std::vector<uint64_t> suppressed_speculative_uids;
    std::vector<uint64_t> compacted_prior_uids;
    std::vector<uint64_t> geo_refined_prior_uids;
    std::unordered_map<uint64_t, GeoRefinedAnchor> geo_refined_anchors;
    uint64_t last_adc_lineage_generation = 0;
    std::vector<VkSplatSplitLineagePairV1> last_adc_split_lineage;
#ifdef VKSPLAT_C7B_TRANSPORT_FIXTURE
    enum class C7bFixtureState { Unbound, Authorized, Consumed };
    C7bFixtureState c7b_fixture_state = C7bFixtureState::Unbound;
#endif

    ~VkSplatSession() {
        training.trainer.discardCommandBatch();
        if (map_state != MapState::Empty) {
            training.trainer.waitIdle();
            training.trainer.cleanupBuffers(training.buffers);
        }
    }
};

uint32_t vksplat_session_abi_version(void) {
    return 1;
}

uint32_t vksplat_session_abi_minor_version(void) {
    return 5;
}

VkSplatSessionStatus vksplat_session_set_measured_splat_state_v1(
    VkSplatSession *session, uint32_t measured_splat_state
) {
    if (!session || (measured_splat_state != kMeasuredLegacyUncertainState &&
                     measured_splat_state != kMeasuredFreeSplatState))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed ||
        !session->speculative_groups.empty() ||
        session->last_measured_append_slot != UINT64_MAX)
        return VKSPLAT_SESSION_BAD_STATE;
    session->measured_splat_state = measured_splat_state;
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus vksplat_session_get_measured_splat_state_v1(
    const VkSplatSession *session, uint32_t *out_measured_splat_state
) {
    if (!session || !out_measured_splat_state)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
    *out_measured_splat_state = session->measured_splat_state;
    return VKSPLAT_SESSION_OK;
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
    if (session && session->map_state == VkSplatSession::MapState::Failed &&
        !session->training.trainer.drainFailedSession(!session->requires_full_queue_drain)) {
        std::fputs("VkSplat quarantined a device whose driver could not confirm queue retirement.\n", stderr);
        return;
    }
    delete session;
}

VkSplatSessionStatus vksplat_session_get_map_generation(const VkSplatSession *session, uint64_t *generation) {
    if (session == nullptr || generation == nullptr) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
    *generation = session->training.trainer.get_map_generation();
    return VKSPLAT_SESSION_OK;
}

const char *vksplat_session_shader_name_v1(uint32_t index) {
    return index < std::size(kShaderNamesV1) ? kShaderNamesV1[index] : nullptr;
}

const char *vksplat_session_ordered_depth_shader_name_v1(uint32_t index) {
    constexpr const char* depth_roles[] = {
        DeterministicBackward::kOrderedDepthPartialsShader, DeterministicBackward::kOrderedDepthGatherShader,
    };
    constexpr size_t base_count = std::size(kShaderNamesV1);
    if (index < base_count)
        return kShaderNamesV1[index];
    const auto offset = index - base_count;
    return offset < std::size(depth_roles) ? depth_roles[offset] : nullptr;
}

VkSplatSessionStatus vksplat_session_create_vulkan_v1(
    int32_t device_ordinal, const VkSplatSpirvV1 *shaders, uint32_t shader_count, VkSplatSession **out
) {
    if (!out)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    *out = nullptr;
    constexpr size_t base_count = std::size(kShaderNamesV1);
    if (device_ordinal < 0 || !shaders || (shader_count != base_count && shader_count != base_count + 2))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    constexpr uint32_t kMaxShaderWords = 1u << 18;
    constexpr uint32_t kMaxTotalWords = 1u << 22;
    uint32_t total_words = 0;
    for (uint32_t i = 0; i < shader_count; ++i) {
        const auto& shader = shaders[i];
        if (!shader.name || std::strcmp(shader.name, vksplat_session_ordered_depth_shader_name_v1(i)) != 0 ||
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
            inputs.emplace(vksplat_session_ordered_depth_shader_name_v1(i),
                           std::vector<uint32_t>(shader.words, shader.words + shader.word_count));
        }
        VulkanGSPipeline::SubmissionProbe submissions(session->training.trainer, true);
        try {
            session->training.trainer.initialize(inputs, device_ordinal, true);
        } catch (...) {
            session->training.trainer.waitIdle();
            throw;
        }
        VkPhysicalDeviceIDProperties identity{};
        identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &identity;
        auto& info = session->device_info;
        info.queue_family = session->training.trainer.readPhysicalDeviceIdentity(properties);
        static_assert(sizeof(info.device_uuid) == VK_UUID_SIZE);
        std::memcpy(info.device_uuid, identity.deviceUUID, VK_UUID_SIZE);
        info.vendor_id = properties.properties.vendorID;
        info.device_id = properties.properties.deviceID;
        info.driver_version = properties.properties.driverVersion;
        info.initialization_submissions = submissions.count;
        info.train_slots = session->training.trainer.num_train();
        info.validation_slots = session->training.trainer.num_val();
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

VkSplatSessionStatus vksplat_session_get_live_slots_v1(
    const VkSplatSession* session, uint64_t* train_slots, uint64_t* validation_slots
) {
    if (!session || !aligned(train_slots) || !aligned(validation_slots))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto train_address = reinterpret_cast<uintptr_t>(train_slots);
    const auto validation_address = reinterpret_cast<uintptr_t>(validation_slots);
    if (std::max(train_address, validation_address) - std::min(train_address, validation_address) < sizeof(uint64_t))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (!session->vulkan_lease.active || session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
    const auto& trainer = session->training.trainer;
    *train_slots = trainer.num_train();
    *validation_slots = trainer.num_val();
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
    if (input->expected_generation != session->training.trainer.get_map_generation())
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

        session->map_state = VkSplatSession::MapState::Failed;
        VulkanGSPipeline::SubmissionProbe submissions(session->training.trainer, true);
        session->training.trainer.load_colmap_dataset(config, session->training.buffers, input->expected_seed_splats);
        session->training.trainer.clear_train_images();

        const auto& uids = session->training.trainer.get_splat_uids();
        const auto generation = session->training.trainer.get_map_generation();
        const auto train_slots = session->training.trainer.num_train();
        const auto validation_slots = session->training.trainer.num_val();
        if (session->training.buffers.num_splats != input->expected_seed_splats || uids.size() != input->expected_seed_splats ||
            generation != input->expected_generation + 1 || train_slots != 0 || validation_slots != 1 ||
            submissions.count == 0)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        for (const auto* row_data : {&session->training.buffers.xyz_ws, &session->training.buffers.scales_opacs,
                                     &session->training.buffers.rotations, &session->training.buffers.sh_coeffs}) {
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
        if (!copy_finite_row_major(session->training.trainer.get_dataparser_transform(), receipt.world_to_normalized_row_major))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        configure_measured_optimizer(session->training);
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

VkSplatSessionStatus vksplat_session_mute_bootstrap_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_seed_splats,
    VkSplatStreamingBootstrapReceiptV1 *out
) {
    if (!session || !out || expected_generation == 0 || expected_generation == UINT64_MAX ||
        expected_seed_splats < 4 || expected_seed_splats > 4096)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    if (trainer.get_map_generation() != expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    auto& map = session->training.buffers;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    if (session->muted_seed_splats || trainer.num_train() != 0 || map.num_splats != expected_seed_splats ||
        uids.size() != expected_seed_splats || trainer.get_next_splat_uid() != uint64_t{expected_seed_splats} + 1)
        return VKSPLAT_SESSION_BAD_STATE;
    for (size_t i = 0; i < uids.size(); ++i) {
        if (uids[i] != i + 1)
            return VKSPLAT_SESSION_BAD_STATE;
    }

    const size_t count = expected_seed_splats;
    try {
        const auto original_uids = uids;
        const auto original_groups = groups;
        const std::vector<float> xyz(3 * count, 0.0f);
        std::vector<float> rotations(4 * count, 0.0f);
        const std::vector<float> scales(3 * count, 1e-4f);
        const std::vector<float> opacity(count, 0.0f);
        const std::vector<float> sh(48 * count, 0.0f);
        for (size_t i = 0; i < count; ++i)
            rotations[4 * i] = 1.0f;

        session->map_state = VkSplatSession::MapState::Failed;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const uint64_t before_waits = PerfTimer::work_counters.fence_waits_total;
        trainer.replace_gaussian_parameters(map, xyz.data(), rotations.data(), scales.data(), opacity.data(), sh.data());
        const uint64_t after = trainer.get_map_generation();
        const uint64_t settled_uploads = submissions.count;
        if (after != expected_generation + 1 || settled_uploads != 4 ||
            PerfTimer::work_counters.fence_waits_total - before_waits != settled_uploads ||
            uids != original_uids || groups != original_groups || map.num_splats != count)
            return VKSPLAT_SESSION_INTERNAL_ERROR;

        trainer.reset_work_elimination_counters();
        const auto work = trainer.get_work_elimination_receipt(true);
        if (work.skipped_adam_ops || work.executed_adam_ops || work.skipped_grad_ops || work.executed_grad_ops)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        session->muted_seed_splats = count;
        session->map_state = VkSplatSession::MapState::Seeded;
        *out = {expected_generation, after, uids.front(), uids.back(), settled_uploads, expected_seed_splats};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

namespace {
VkSplatSessionStatus admitRgbd(
    VkSplatSession *session, const VkSplatRgbdFrameV1 *input, VkSplatRgbdReceiptV1 *out,
    const VkSplatRgbdU16FrameV1 *packed = nullptr
) {
    if (!session || !input || !out || !input->source_id || !input->rgba ||
        (!packed && !aligned(input->depth_m)) ||
        input->source_id_bytes == 0 || input->source_id_bytes > 255 ||
        std::memchr(input->source_id, '\0', input->source_id_bytes) ||
        !std::isfinite(input->timestamp_s) || input->timestamp_s < 0.0 || input->expected_generation == 0 ||
        input->width == 0 || input->height == 0 || input->width > kMaxFrameDimension || input->height > kMaxFrameDimension ||
        !valid_camera_calibration(input->fx, input->fy, input->cx, input->cy, input->c2w_row_major))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const size_t pixels = static_cast<size_t>(input->width) * input->height;
    if (input->rgba_bytes != 4 * pixels || (!packed && input->depth_values != pixels))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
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
        if (packed)
            session->requires_full_queue_drain = true;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const uint64_t waits_before = PerfTimer::work_counters.fence_waits_total;
        const size_t slot = trainer.append_train_image_from_memory(
            source, input->rgba, input->height, input->width, input->fx, input->fy, input->cx, input->cy,
            input->c2w_row_major, input->depth_m);
        if (slot != input->expected_train_slot || trainer.num_train() != slot + 1)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        if (packed)
            trainer.set_train_depth_u16_mm(slot, packed->depth_mm, packed->depth_height, packed->depth_width);
        const auto generation_after = trainer.get_map_generation();
        if (generation_after != generation)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        const auto& image = trainer.get_train_image(slot);
        const auto depth_width = packed ? packed->depth_width : input->width;
        const auto depth_height = packed ? packed->depth_height : input->height;
        const auto depth_words = packed ? (packed->depth_values + 1) / 2 : 2 * pixels;
        if (!image.has_depth || image.depth_format != unsigned(packed != nullptr) ||
            image.depth_width != depth_width || image.depth_height != depth_height ||
            image.buffer.deviceBuffer.buffer == VK_NULL_HANDLE ||
            image.depth_weight.deviceBuffer.buffer == VK_NULL_HANDLE ||
            image.buffer.deviceBuffer.size != input->rgba_bytes ||
            image.depth_weight.deviceBuffer.size != depth_words * sizeof(uint32_t) || submissions.count != 2 ||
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
        if (packed)
            session->requires_full_queue_drain = false;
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

}  // namespace

VkSplatSessionStatus vksplat_session_admit_rgbd_v1(
    VkSplatSession *session, const VkSplatRgbdFrameV1 *input, VkSplatRgbdReceiptV1 *out
) {
    return admitRgbd(session, input, out);
}

VkSplatSessionStatus vksplat_session_admit_rgbd_u16_v1(
    VkSplatSession *session, const VkSplatRgbdU16FrameV1 *input, VkSplatRgbdU16ReceiptV1 *out
) {
    if (!aligned(input) || !aligned(out) || input->frame.depth_m || input->frame.depth_values ||
        !aligned(input->depth_mm) || !input->depth_width || !input->depth_height ||
        input->depth_width > kMaxFrameDimension || input->depth_height > kMaxFrameDimension ||
        input->depth_values != uint64_t{input->depth_width} * input->depth_height)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    VkSplatRgbdU16ReceiptV1 receipt{};
    const auto status = admitRgbd(session, &input->frame, &receipt.frame, input);
    if (status == VKSPLAT_SESSION_OK) {
        receipt.depth_width = input->depth_width;
        receipt.depth_height = input->depth_height;
        receipt.depth_format = 1;
        *out = receipt;
    }
    return status;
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
    auto& trainer = session->training.trainer;
    if (generation != trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (slot >= trainer.num_train())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto& image = trainer.get_train_image(slot);
    const size_t pixels = static_cast<size_t>(image.camera.w) * image.camera.h;
    if (image.depth_format != 0 || rgba_bytes != 4 * pixels || depth_weight_values != 2 * pixels)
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

VkSplatSessionStatus vksplat_session_read_rgbd_u16_v1(
    VkSplatSession *session, const VkSplatRgbdU16ReadV1 *input, VkSplatRgbdU16ReadReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) || !input->expected_generation ||
        !input->rgba || !aligned(input->depth_words) ||
        !input->rgb_width || !input->rgb_height || !input->depth_width || !input->depth_height ||
        input->rgb_width > kMaxFrameDimension || input->rgb_height > kMaxFrameDimension ||
        input->depth_width > kMaxFrameDimension || input->depth_height > kMaxFrameDimension)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const size_t rgba_bytes = size_t{4} * input->rgb_width * input->rgb_height;
    const size_t depth_samples = size_t{input->depth_width} * input->depth_height;
    const size_t depth_words = (depth_samples + 1) / 2;
    const size_t depth_bytes = depth_words * sizeof(uint32_t);
    if (input->rgba_bytes != rgba_bytes || input->depth_word_count != depth_words)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto range = [](const void* ptr, size_t bytes) {
        return std::pair{reinterpret_cast<uintptr_t>(ptr), bytes};
    };
    std::array ranges{range(input, sizeof(*input)), range(out, sizeof(*out)),
                      range(input->rgba, rgba_bytes), range(input->depth_words, depth_bytes)};
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto [start, bytes] = ranges[i];
        if (start > UINTPTR_MAX - bytes || (i && start - ranges[i - 1].first < ranges[i - 1].second))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    const auto generation = trainer.get_map_generation();
    if (input->expected_generation != generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    const auto slots = trainer.num_train();
    if (input->train_slot >= slots)
        return VKSPLAT_SESSION_BAD_STATE;
    const auto& image = trainer.get_train_image(input->train_slot);
    const auto& rgb = image.buffer.deviceBuffer;
    const auto& depth = image.depth_weight.deviceBuffer;
    if (!image.has_depth || image.depth_format != 1 ||
        image.camera.w != static_cast<int>(input->rgb_width) ||
        image.camera.h != static_cast<int>(input->rgb_height) ||
        image.depth_width != input->depth_width || image.depth_height != input->depth_height ||
        rgb.buffer == VK_NULL_HANDLE || depth.buffer == VK_NULL_HANDLE ||
        rgb.size != rgba_bytes || depth.size != depth_bytes)
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        vksplat::native::PackedRgbdReadback staged(rgba_bytes, depth_samples);
        session->map_state = VkSplatSession::MapState::Failed;
        session->requires_full_queue_drain = true;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto before = PerfTimer::work_counters;
        staged.readAndPublish(*input, [&](bool packed, void* dst, size_t bytes) {
            trainer.downloadDeviceSlice(packed ? depth : rgb, 0, dst, bytes,
                                        VulkanGSPipeline::DeviceReadbackSource::TransferWrite);
        }, [&] {
            vksplat::native::requireSettled(submissions, before.fence_waits_total, 2);
            const auto& after = PerfTimer::work_counters;
            if (trainer.get_map_generation() != generation || trainer.num_train() != slots ||
                before.forward_passes != after.forward_passes ||
                before.backward_dispatches != after.backward_dispatches)
                throw std::runtime_error("Packed RGB-D readback changed the map or optimizer work");
        });
        *out = {generation, input->train_slot, submissions.count, rgba_bytes, depth_words,
                input->rgb_width, input->rgb_height, image.depth_width, image.depth_height, image.depth_format, 0};
        session->requires_full_queue_drain = false;
        session->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error&) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_append_measured_v1(
    VkSplatSession *session, const VkSplatMeasuredAppendV1 *input,
    uint64_t *uids, uint64_t uid_count, VkSplatMeasuredAppendReceiptV1 *out
) {
    if (!session || !input || !uids || !out || input->expected_generation == 0 ||
        reinterpret_cast<uintptr_t>(uids) % alignof(uint64_t) != 0)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (!validAppendRows(*input, uid_count))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto rows = input->splat_count;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    const uint64_t generation = trainer.get_map_generation();
    if (input->expected_generation != generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (trainer.num_train() == 0 || input->train_slot != trainer.num_train() - 1 ||
        input->train_slot == session->last_measured_append_slot)
        return VKSPLAT_SESSION_BAD_STATE;

    auto& map = session->training.buffers;
    const size_t old_count = map.num_splats;
    const bool mixed = !session->speculative_groups.empty();
    const auto& resident_uids = trainer.get_splat_uids();
    const auto& resident_groups = trainer.get_splat_group_ids();
    const auto& resident_states = trainer.get_splat_states();
    const auto& resident_masks = trainer.get_per_gaussian_param_masks_host();
    if (mixed && (!session->muted_seed_splats || session->mode1_freeze_flags ||
        !trainer.requiresStrictResults() || trainer.isCommandBatchInProgress() ||
        old_count > kMaxMeasuredAppendRows - rows || resident_groups.size() != old_count ||
        resident_states.size() > old_count || resident_masks.size() != trainer.get_per_gaussian_param_mask_count() ||
        (!resident_masks.empty() && resident_masks.size() != old_count)))
        return VKSPLAT_SESSION_BAD_STATE;
    const uint64_t next_uid = trainer.get_next_splat_uid();
    if (old_count > UINT32_MAX - rows || next_uid > UINT64_MAX - rows || generation == UINT64_MAX ||
        resident_uids.size() != old_count)
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        const auto prefix = resident_uids;
        const auto groups_before = mixed ? resident_groups : std::vector<int32_t>{};
        const auto states_before = mixed ? resident_states : std::vector<uint32_t>{};
        const auto masks_before = mixed ? resident_masks : std::vector<uint32_t>{};
        const auto cursor = session->optimizer.committed_step;
        const auto slots = trainer.num_train();
        const std::vector<int32_t> group_ids(rows, kMeasuredResidualGroup);
        const uint32_t measured_state = session->measured_splat_state;
        const std::vector<uint32_t> states(mixed ? rows : 0, measured_state);
        session->map_state = VkSplatSession::MapState::Failed;
        session->requires_full_queue_drain = mixed;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto before = PerfTimer::work_counters;
        const size_t live_count = trainer.append_splats_preserving_optimizer(
            map, input->xyz_normalized, input->sh, input->rotations_wxyz,
            input->scales_normalized, input->opacity, group_ids.data(), rows,
            mixed ? states.data() : nullptr);
        trainer.settleAppendRecording();
        const uint64_t after = trainer.get_map_generation();
        if (live_count != old_count + rows || resident_uids.size() != live_count ||
            resident_groups.size() != live_count || after != generation + 1 || submissions.count == 0 ||
            !std::equal(prefix.begin(), prefix.end(), resident_uids.begin()) ||
            !std::equal(group_ids.begin(), group_ids.end(), resident_groups.begin() + old_count))
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        for (uint64_t i = 0; i < rows; ++i) {
            if (resident_uids[old_count + i] != next_uid + i)
                return VKSPLAT_SESSION_INTERNAL_ERROR;
        }

        if (mixed) {
            if (trainer.get_next_splat_uid() != next_uid + rows || trainer.num_train() != slots ||
                session->optimizer.committed_step != cursor || resident_states.size() != live_count ||
                !std::equal(groups_before.begin(), groups_before.end(), resident_groups.begin()) ||
                !std::equal(states_before.begin(), states_before.end(), resident_states.begin()) ||
                (masks_before.empty() ? !resident_masks.empty() :
                    resident_masks.size() != live_count ||
                    !std::equal(masks_before.begin(), masks_before.end(), resident_masks.begin())))
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
            const auto tail = trainer.read_checked_geometry_permissions(
                map, resident_uids.data() + old_count, rows, masks_before.empty());
            if (!std::all_of(tail.begin(), tail.end(), [measured_state](const auto& permission) {
                    return permission.group_id == kMeasuredResidualGroup && permission.group_state == 0 &&
                        permission.splat_state == measured_state &&
                        permission.param_mask == TrainerConfig::PG_PARAM_ALL;
                }) || before.forward_passes != PerfTimer::work_counters.forward_passes ||
                before.backward_dispatches != PerfTimer::work_counters.backward_dispatches)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        std::copy_n(resident_uids.begin() + old_count, rows, uids);
        *out = {input->train_slot, generation, after, live_count, submissions.count};
        session->last_measured_append_slot = input->train_slot;
        session->requires_full_queue_drain = false;
        session->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_read_measured_map_v1(
    VkSplatSession *session, uint64_t generation, const VkSplatMeasuredMapOutputV1 *output
) {
    if (!session || !output || generation == 0 || output->splat_count == 0 ||
        output->splat_count > kMaxMeasuredAppendRows || !aligned(output->uids) || !aligned(output->xyz_normalized) ||
        !aligned(output->sh) || !aligned(output->rotations_wxyz) || !aligned(output->scales_opacity) ||
        !aligned(output->device_group_ids))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    if (generation != trainer.get_map_generation())
        return VKSPLAT_SESSION_STALE_GENERATION;
    const auto& map = session->training.buffers;
    const size_t count = output->splat_count;
    const auto& uids = trainer.get_splat_uids();
    if (count != map.num_splats || count != uids.size())
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        std::vector<float> xyz(3 * count), rotations(4 * count), scales_opacity(4 * count);
        const size_t padded = _CEIL_ROUND(count, SH_REORDER_SIZE);
        Buffer<float> sh;
        sh.resize(48 * padded);
        std::vector<int32_t> group_ids(count);
        const auto read = [&](auto& snapshot, const auto& buffer) {
            trainer.downloadDeviceSlice(buffer.deviceBuffer, 0, snapshot.data(),
                snapshot.size() * sizeof(snapshot[0]),
                VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
        };
        session->map_state = VkSplatSession::MapState::Failed;
        read(xyz, map.xyz_ws);
        read(sh, map.sh_coeffs);
        read(rotations, map.rotations);
        read(scales_opacity, map.scales_opacs);
        read(group_ids, map.group_ids);
        map.undoReorderSH(sh, count);
        std::copy(uids.begin(), uids.end(), output->uids);
        std::copy(xyz.begin(), xyz.end(), output->xyz_normalized);
        std::copy(sh.begin(), sh.end(), output->sh);
        std::copy(rotations.begin(), rotations.end(), output->rotations_wxyz);
        std::copy(scales_opacity.begin(), scales_opacity.end(), output->scales_opacity);
        std::copy(group_ids.begin(), group_ids.end(), output->device_group_ids);
        session->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (const std::runtime_error &) {
        return VKSPLAT_SESSION_VULKAN_ERROR;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

namespace {
VkSplatSessionStatus checkedFailure(const VkSplatSession& session, bool general, VkSplatSessionStatus failure) {
    return general && session.map_state == VkSplatSession::MapState::Failed
        ? VKSPLAT_SESSION_OPTIMIZER_QUARANTINED : failure;
}

struct Mode1ProtectedGroupPlan {
    std::vector<int32_t> groups;
    std::array<uint32_t, 4> states{};
};

std::optional<Mode1ProtectedGroupPlan> planMode1ProtectedGroups(const VkSplatMode1ProtectedGroupRowV1* rows,
    size_t count, const std::vector<uint64_t>& uids, const std::vector<int32_t>& groups) {
    Mode1ProtectedGroupPlan plan{groups};
    for (size_t i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (!row.uid || row.reserved || (row.state != 1 && row.state != 2))
            return std::nullopt;
        const auto found = std::lower_bound(uids.begin(), uids.end(), row.uid);
        if (found == uids.end() || *found != row.uid)
            return std::nullopt;
        auto& group = plan.groups[found - uids.begin()];
        if (group != kMeasuredResidualGroup)
            return std::nullopt;
        group = static_cast<int32_t>(row.state);
        plan.states[row.state] = row.state;
    }
    return plan;
}

std::array<uint32_t, 4> checkedMode1DeviceGroups(VulkanGSTrainer& trainer, const VulkanGSPipelineBuffers& map,
    uint64_t generation, const std::vector<int32_t>& expected_groups, std::vector<uint32_t>& legacy) {
    using Source = VulkanGSPipeline::DeviceReadbackSource;
    std::array<uint32_t, 4> states{};
    if (map.group_state.deviceSize() != states.size() || map.group_ids.deviceSize() != expected_groups.size() ||
        map.splat_state.deviceSize() != legacy.size() ||
        trainer.read_device_group_tail_checked(map, 0, generation) != expected_groups)
        throw std::runtime_error("Legacy group membership differs from the native owner");
    trainer.downloadDeviceSlice(map.group_state.deviceBuffer, 0, states.data(), sizeof(states),
                                Source::TransferAndComputeWrite);
    trainer.downloadDeviceSlice(map.splat_state.deviceBuffer, 0, legacy.data(), legacy.size() * sizeof(uint32_t),
                                Source::TransferAndComputeWrite);
    if (!std::all_of(legacy.begin(), legacy.end(), [](uint32_t value) { return value == UINT32_MAX; }))
        throw std::runtime_error("Legacy group role requires every row to inherit its group state");
    return states;
}

std::array<uint32_t, 4> mode1GroupStates(uint32_t flags) {
    return {0, flags & 1u, flags & 2u, 0};
}

bool supportsMode1ProtectedOptimizerMap(const VulkanGSPipelineBuffers& map, const std::vector<int32_t>& groups,
                                       size_t muted_seed_splats, uint32_t flags) {
    const auto expected = mode1GroupStates(flags);
    if (!flags || (flags & ~3u) || map.group_state.size() != expected.size() ||
        !std::equal(map.group_state.begin(), map.group_state.end(), expected.begin()) ||
        !muted_seed_splats || muted_seed_splats >= groups.size() || groups.size() != map.num_splats)
        return false;
    const auto measured = groups.begin() + muted_seed_splats;
    if (!std::all_of(groups.begin(), measured, [](int32_t group) { return group == -1; }))
        return false;
    uint32_t present = 0;
    for (auto at = measured; at != groups.end(); ++at) {
        if (*at == kMeasuredResidualGroup)
            continue;
        if ((*at != 1 && *at != 2) || !expected[*at])
            return false;
        present |= expected[*at];
    }
    return present == flags;
}

bool checkedMixedWork(const VulkanGSTrainer::WorkEliminationReceipt& before,
                      const VulkanGSTrainer::WorkEliminationReceipt& after,
                      uint64_t active_rows, uint64_t live_rows, VkSplatMixedOptimizeReceiptV1& receipt) {
    if (!before.active_index_dispatch_active || !after.active_index_dispatch_active ||
        !before.native_per_gaussian_mask_active || !after.native_per_gaussian_mask_active ||
        before.current_active_splat_count != active_rows || after.current_active_splat_count != active_rows ||
        after.active_dispatch_steps - before.active_dispatch_steps != 1 ||
        after.active_dispatch_splats_total - before.active_dispatch_splats_total != active_rows ||
        after.dense_dispatch_splats_total - before.dense_dispatch_splats_total != live_rows)
        return false;

    // The device atomics use uint32 counters. Each dispatched row contributes
    // at most six Adam operations and two gradient operations per step.
    const auto delta = [](uint64_t current, uint64_t previous) {
        return static_cast<uint32_t>(current) - static_cast<uint32_t>(previous);
    };
    receipt.dispatched_rows = active_rows;
    receipt.dense_rows = live_rows;
    receipt.skipped_adam_ops = delta(after.skipped_adam_ops, before.skipped_adam_ops);
    receipt.executed_adam_ops = delta(after.executed_adam_ops, before.executed_adam_ops);
    receipt.skipped_grad_ops = delta(after.skipped_grad_ops, before.skipped_grad_ops);
    receipt.executed_grad_ops = delta(after.executed_grad_ops, before.executed_grad_ops);
    const auto adam = receipt.skipped_adam_ops + receipt.executed_adam_ops;
    const auto grad = receipt.skipped_grad_ops + receipt.executed_grad_ops;
    return adam <= 6 * active_rows && adam == 3 * grad && adam % 6 == 0;
}

VkSplatSessionStatus settleOptimizer(VkSplatSession& session, const VkSplatMeasuredOptimizeV1& input,
                                    VkSplatMeasuredOptimizeReceiptV1* out, bool general,
                                    VkSplatTrainSlotDepthOptimizeReceiptV1* depth = nullptr,
                                    VkSplatMixedOptimizeReceiptV1* mixed = nullptr, uint32_t active_rows = 0) {
    auto& training = session.training;
    auto& trainer = training.trainer;
    const auto generation = input.expected_generation;
    using Mode = VulkanGSTraining::PerSplatProbeMode;
    Mode mode = Mode::Off;
    switch (input.backward_mode) {
        case VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT:
            break;
        case VKSPLAT_MEASURED_OPTIMIZER_WINDOWED:
            mode = Mode::Windowed;
            break;
        case VKSPLAT_MEASURED_OPTIMIZER_EXTENDED_WINDOWED:
            mode = Mode::ExtendedWindowed;
            break;
        case VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED:
            mode = depth ? Mode::StreamingWindowedPackedDepth : Mode::StreamingWindowed;
            break;
    }
    const bool windowed = mode != Mode::Off;
    const bool streaming = input.backward_mode == VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED;
    const bool ordered_packed_depth = mode == Mode::StreamingWindowedPackedDepth;
    const auto& camera = trainer.get_train_image(input.train_slot).camera;
    size_t expected_tiles = 0;
    if (streaming) {
        if (camera.w <= 0 || camera.h <= 0)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        expected_tiles = DeterministicBackward::streamingTileCount(camera.w, camera.h);
        if (DeterministicBackward::streamingExtentFallback(training.buffers.num_splats, expected_tiles))
            return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    } else if (general) {
        expected_tiles = trainer.train_tile_count(input.train_slot);
    }
    if (!streaming && general && windowed) {
        if (mode == Mode::ExtendedWindowed &&
            (camera.w != DeterministicBackward::kExtendedWidth || camera.h != DeterministicBackward::kExtendedHeight))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        const auto row_limit = mode == Mode::ExtendedWindowed ? DeterministicBackward::kMaxExtendedRows
                                                               : DeterministicBackward::kMaxRows;
        if (expected_tiles > DeterministicBackward::kMaxTiles || training.buffers.num_splats > row_limit)
            return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    }
    try {
        trainer.forceBackwardImpl(1);
    } catch (const std::invalid_argument &) {
        return VKSPLAT_SESSION_BAD_STATE;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
    try {
        const auto initial_uids = trainer.get_splat_uids();
        const auto initial_groups = general ? trainer.get_splat_group_ids() : std::vector<int32_t>{};
        if (initial_uids.empty() || initial_uids.size() != training.buffers.num_splats)
            return VKSPLAT_SESSION_INTERNAL_ERROR;
        const auto initial_next_uid = trainer.get_next_splat_uid();
        const auto flags = session.mode1_freeze_flags;
        std::vector<uint32_t> legacy(flags ? initial_uids.size() : 0);
        const auto verify_groups = [&] {
            VulkanGSPipeline::SubmissionProbe verification(trainer, true);
            const auto before_verification = PerfTimer::work_counters;
            const auto expected = mode1GroupStates(flags);
            const auto& mirror = training.buffers.group_state;
            if (!std::equal(mirror.begin(), mirror.end(), expected.begin(), expected.end()) ||
                checkedMode1DeviceGroups(trainer, training.buffers, generation, initial_groups, legacy) != expected)
                throw std::runtime_error("Legacy group permissions differ from the authorized roles");
            vksplat::native::requireSettled(verification, before_verification.fence_waits_total, 3);
            const auto& after_verification = PerfTimer::work_counters;
            if (after_verification.forward_passes != before_verification.forward_passes ||
                after_verification.backward_dispatches != before_verification.backward_dispatches)
                throw std::runtime_error("Unexpected optimizer work during legacy permission readback");
        };

        // The native operation owns its synchronous batch. Once recording
        // starts, only a fully settled, checked result can make the map usable.
        session.map_state = VkSplatSession::MapState::Failed;
        // An append fence cannot prove earlier compute work has retired.
        session.requires_full_queue_drain = true;
        if (flags)
            verify_groups();
        training.persplat_probe_mode_ = mode;
        training.persplat_probe_max_windows_ = windowed
            ? DeterministicBackward::windowLimit(training.persplatProbeWindowLayout(), expected_tiles) : 0;
        training.persplat_probe_scratch_budget_ = windowed ? DeterministicBackward::kMaxWindowScratchBytes : 0;
        training.persplat_probe_allow_legacy_group_freeze_ = mode == Mode::Windowed;

        // Windowed training already owns the step's submission probe.
        VulkanGSPipeline::SubmissionProbe submissions(trainer, !windowed);
        const auto before = PerfTimer::work_counters;
        VulkanGSTrainer::WorkEliminationReceipt mixed_before{};
        if (mixed) {
            if (trainer.get_active_set_generation() != generation)
                trainer.refreshActiveIndicesFromParamMasks(training.buffers.num_splats);
            if (!trainer.get_use_active_index_dispatch() || trainer.get_active_splat_count() != active_rows)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
            mixed_before = trainer.get_work_elimination_host_state();
        }
        const auto loss = training.train_step_sync(static_cast<size_t>(input.train_slot),
                                                   static_cast<int>(input.optimizer_step), true,
                                                   mixed != nullptr, mixed != nullptr);
        const bool empty_view = mixed && !training.buffers.num_indices;
        if (mixed) {
            uint32_t raw_before[4] = {0u, 0u, 0u, 0u};
            uint32_t raw_after[4] = {0u, 0u, 0u, 0u};
            if (!trainer.readRecordedWorkEliminationCounters(raw_before, raw_after))
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
            mixed_before.skipped_adam_ops = raw_before[0];
            mixed_before.executed_adam_ops = raw_before[1];
            mixed_before.skipped_grad_ops = raw_before[2];
            mixed_before.executed_grad_ops = raw_before[3];
            auto work = trainer.get_work_elimination_host_state();
            work.skipped_adam_ops = raw_after[0];
            work.executed_adam_ops = raw_after[1];
            work.skipped_grad_ops = raw_after[2];
            work.executed_grad_ops = raw_after[3];
            const bool valid_work = empty_view
                ? work.active_dispatch_steps == mixed_before.active_dispatch_steps &&
                  work.active_dispatch_splats_total == mixed_before.active_dispatch_splats_total &&
                  work.dense_dispatch_splats_total == mixed_before.dense_dispatch_splats_total &&
                  work.skipped_adam_ops == mixed_before.skipped_adam_ops &&
                  work.executed_adam_ops == mixed_before.executed_adam_ops &&
                  work.skipped_grad_ops == mixed_before.skipped_grad_ops &&
                  work.executed_grad_ops == mixed_before.executed_grad_ops
                : checkedMixedWork(mixed_before, work, active_rows, initial_uids.size(), *mixed);
            if (!valid_work || trainer.get_next_splat_uid() != initial_next_uid)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        const auto after = PerfTimer::work_counters;
        const auto& probe = trainer.perSplatProbeReceipt();
        const uint64_t submission_count = windowed ? training.persplat_probe_submissions_ : submissions.count;
        const auto backward_dispatches = after.backward_dispatches - before.backward_dispatches;
        const auto backward_tiles = after.backward_tiles_dispatched - before.backward_tiles_dispatched;
        if (!submission_count || !std::isfinite(loss) || trainer.get_map_generation() != generation ||
            trainer.get_splat_uids() != initial_uids || training.buffers.num_splats != initial_uids.size() ||
            after.forward_passes - before.forward_passes != 1 ||
            (empty_view ? backward_dispatches || after.tile_intersections_last :
                          !backward_dispatches || !after.tile_intersections_last) ||
            (windowed && (!training.persplat_probe_completed_ || probe.fallback ||
                          std::strcmp(probe.status, "deterministic") != 0)))
            return general ? VKSPLAT_SESSION_OPTIMIZER_QUARANTINED : VKSPLAT_SESSION_VULKAN_ERROR;
        if (general && (trainer.get_splat_group_ids() != initial_groups ||
            after.fence_waits_total - before.fence_waits_total != submission_count ||
            backward_tiles != (empty_view ? 0 : expected_tiles) ||
            (!empty_view && trainer.get_ago_last_step() != static_cast<int>(input.optimizer_step) + 1) ||
            (windowed && (probe.window_count != backward_dispatches ||
                          training.persplat_probe_generation_ != generation ||
                          training.persplat_probe_slot_ != input.train_slot))))
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        if (flags) {
            if (probe.freeze_flags != flags || trainer.get_next_splat_uid() != initial_next_uid ||
                session.optimizer.committed_step + 1 != input.optimizer_step)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
            verify_groups();
        }

        if (depth) {
            const auto& frame = trainer.get_train_image(input.train_slot);
            const auto& uniforms = training.uniforms;
            const auto weight = trainer.get_depth_loss_weight();
            const auto huber = trainer.get_depth_huber_delta();
            const auto pixels = static_cast<float>(uniforms.image_width * uniforms.image_height);
            if (weight != depth->applied_depth_weight || huber != depth->applied_depth_huber_delta_m ||
                uniforms.image_width != static_cast<uint32_t>(frame.camera.w) ||
                uniforms.image_height != static_cast<uint32_t>(frame.camera.h) ||
                uniforms.depth_loss_scale <= 0.0f || uniforms.depth_loss_scale != weight / pixels ||
                uniforms.depth_huber_delta != huber ||
                uniforms.depth_inv_scale != 1.0f / trainer.get_world_to_normalized_scale() ||
                uniforms.depth_width != frame.depth_width || uniforms.depth_height != frame.depth_height ||
                uniforms.depth_format != 1 || uniforms.depth_pad ||
                training.current_train_depth_buf != &frame.depth_weight.deviceBuffer ||
                (!empty_view && (training.buffers.v_depths.deviceBuffer.buffer == VK_NULL_HANDLE ||
                                 training.buffers.v_depths.deviceSize() < initial_uids.size())) ||
                (ordered_packed_depth
                    ? !probe.ordered_packed_depth || probe.emitter_dispatches != backward_dispatches ||
                        probe.gather_dispatches != backward_dispatches ||
                        probe.scratch_buffer_bytes > DeterministicBackward::kMaxWindowScratchBytes ||
                        probe.scratch_device_bytes > DeterministicBackward::kMaxWindowScratchBytes
                    : backward_dispatches != (empty_view ? 0u : 1u)))
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
            depth->depth_loss_scale = uniforms.depth_loss_scale;
            depth->depth_inv_scale = uniforms.depth_inv_scale;
            depth->depth_width = uniforms.depth_width;
            depth->depth_height = uniforms.depth_height;
            depth->depth_format = uniforms.depth_format;
        }

        *out = {input.train_slot, generation, initial_uids.size(), submission_count,
                after.forward_passes - before.forward_passes, backward_dispatches, backward_tiles,
                after.tile_intersections_last,
                input.optimizer_step, input.backward_mode, loss};
        session.optimizer.commit(input.train_slot, session.last_measured_append_slot, generation);
        session.adc_gradients_valid = !windowed && !empty_view;
        session.requires_full_queue_drain = false;
        session.map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const DeterministicBackward::CapacityError &) {
        return checkedFailure(session, general, VKSPLAT_SESSION_CAPACITY_EXCEEDED);
    } catch (const std::bad_alloc &) {
        return checkedFailure(session, general, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (const std::runtime_error &) {
        return checkedFailure(session, general, VKSPLAT_SESSION_VULKAN_ERROR);
    } catch (...) {
        return checkedFailure(session, general, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}
}  // namespace

VkSplatSessionStatus vksplat_session_set_mode1_protected_groups_v1(
    VkSplatSession* session, const VkSplatMode1ProtectedGroupsV1* input, VkSplatMode1ProtectedGroupsReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(out) || !input->expected_generation || input->reserved ||
        !input->row_count || input->row_count > DeterministicBackward::kMaxRows || !aligned(input->rows))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    if (session->map_state != VkSplatSession::MapState::Seeded || session->mode1_freeze_flags ||
        !session->speculative_groups.empty())
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto generation = trainer.get_map_generation();
    const auto cursor = session->optimizer.committed_step;
    if (input->expected_generation != generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (input->expected_optimizer_step != cursor)
        return VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR;
    const auto count = static_cast<size_t>(input->row_count);
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const std::array<uint32_t, 4> unprotected{};
    if (generation > UINT64_MAX - 2 || !vksplat::native::MeasuredMapTransfer::settledProfile(trainer) ||
        !isMeasuredOptimizerMap(groups, session->muted_seed_splats, map.num_splats) ||
        uids.size() != map.num_splats || !std::is_sorted(uids.begin(), uids.end()) ||
        std::adjacent_find(uids.begin(), uids.end()) != uids.end() || count > uids.size() ||
        map.group_state.size() != unprotected.size() || map.group_state.deviceSize() != unprotected.size() ||
        !std::equal(map.group_state.begin(), map.group_state.end(), unprotected.begin()) ||
        map.group_ids.deviceSize() != map.num_splats || map.splat_state.deviceSize() != map.num_splats)
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        const auto plan = planMode1ProtectedGroups(input->rows, count, uids, groups);
        if (!plan)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        std::vector<uint32_t> legacy(map.num_splats);
        const auto initial_uids = uids;
        const auto next_uid = trainer.get_next_splat_uid();
        session->map_state = VkSplatSession::MapState::Failed;
        session->requires_full_queue_drain = true;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto before = PerfTimer::work_counters;
        if (checkedMode1DeviceGroups(trainer, map, generation, groups, legacy) != unprotected)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        trainer.set_splat_group_ids(plan->groups);
        map.group_ids.assign(plan->groups.begin(), plan->groups.end());
        trainer.copyToDevice(map.group_ids);
        const int32_t protected_ids[] = {1, 2};
        trainer.set_group_states(map, protected_ids, plan->states.data() + 1, 2);
        trainer.settleLegacyGroupTransfers(map);
        const auto after_generation = trainer.get_map_generation();
        const auto actual_states = checkedMode1DeviceGroups(trainer, map, after_generation, plan->groups, legacy);
        // Three reads on each side, two uploads, and one transfer-to-compute barrier.
        vksplat::native::requireSettled(submissions, before.fence_waits_total, 9);
        if (after_generation != generation + 2 || session->optimizer.committed_step != cursor ||
            uids != initial_uids || trainer.get_next_splat_uid() != next_uid || actual_states != plan->states ||
            PerfTimer::work_counters.forward_passes != before.forward_passes ||
            PerfTimer::work_counters.backward_dispatches != before.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        *out = {generation, after_generation, count, submissions.count, cursor, actual_states[1] | actual_states[2],
                {actual_states[0], actual_states[1], actual_states[2], actual_states[3]}};
        session->mode1_freeze_flags = actual_states[1] | actual_states[2];
        session->requires_full_queue_drain = false;
        session->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

VkSplatSessionStatus vksplat_session_optimize_measured_v1(
    VkSplatSession *session, const VkSplatMeasuredOptimizeV1 *input, VkSplatMeasuredOptimizeReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) || input->expected_generation == 0 ||
        input->optimizer_step == 0 || input->optimizer_step >= std::numeric_limits<int>::max() ||
        input->backward_mode > VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded || !session->muted_seed_splats ||
        session->mode1_freeze_flags || !session->speculative_groups.empty())
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    if (trainer.get_map_generation() != input->expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (!session->optimizer.accepts_legacy(input->train_slot, trainer.num_train(),
                                          session->last_measured_append_slot, input->optimizer_step))
        return VKSPLAT_SESSION_BAD_STATE;
    return settleOptimizer(*session, *input, out, false);
}

namespace {
VkSplatSessionStatus validateTrainSlotInput(VkSplatSession& session, const VkSplatTrainSlotOptimizeV1& input) {
    auto& training = session.training;
    auto& trainer = training.trainer;
    if (trainer.get_map_generation() != input.expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    const auto slot_status = session.optimizer.check_slot(input.train_slot, trainer.num_train(),
                                                           input.expected_optimizer_step);
    if (slot_status != VKSPLAT_SESSION_OK)
        return slot_status;
    const auto& frame = trainer.get_train_image(input.train_slot);
    const auto& config = training.config;
    if (!trainer.requiresStrictResults() || trainer.isCommandBatchInProgress() ||
        !config.external_strategy_mode || !config.freeze_skip_backward || config.sparse_tile_quantile != 0.0f ||
        config.ago_param_mask != TrainerConfig::AGO_PARAM_ALL || config.freeze_geometry_after_iter != 0 ||
        trainer.get_ago_telemetry_enabled() ||
        trainer.frame_has_depth_loss(input.train_slot) ||
        frame.camera.w <= 0 || frame.camera.h <= 0 || frame.buffer.deviceBuffer.buffer == VK_NULL_HANDLE ||
        frame.buffer.deviceBuffer.size != 4 * static_cast<size_t>(frame.camera.w) * frame.camera.h)
        return VKSPLAT_SESSION_BAD_STATE;
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus validateTrainSlotOptimizer(VkSplatSession& session, const VkSplatTrainSlotOptimizeV1& input) {
    if (session.map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    const auto protected_flags = session.mode1_freeze_flags;
    if (session.map_state != VkSplatSession::MapState::Seeded || !session.muted_seed_splats ||
        !session.speculative_groups.empty() ||
        (protected_flags && input.backward_mode != VKSPLAT_MEASURED_OPTIMIZER_WINDOWED))
        return VKSPLAT_SESSION_BAD_STATE;
    const auto status = validateTrainSlotInput(session, input);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    const auto& map = session.training.buffers;
    const auto& trainer = session.training.trainer;
    if (trainer.get_use_active_index_dispatch() || trainer.has_per_gaussian_param_masks() ||
        !trainer.get_splat_states().empty())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto& groups = trainer.get_splat_group_ids();
    if (protected_flags) {
        if (!vksplat::native::MeasuredMapTransfer::settledProfile(trainer) ||
            !supportsMode1ProtectedOptimizerMap(map, groups, session.muted_seed_splats, protected_flags))
            return VKSPLAT_SESSION_BAD_STATE;
    } else if (std::any_of(map.group_state.begin(), map.group_state.end(), [](uint32_t state) { return state != 0; }) ||
               !isMeasuredOptimizerMap(groups, session.muted_seed_splats, map.num_splats)) {
        return VKSPLAT_SESSION_BAD_STATE;
    }
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus validatePackedDepthObjective(VulkanGSTrainer& trainer,
                                                 const VkSplatTrainSlotDepthOptimizeV1& input) {
    const auto& frame = trainer.get_train_image(input.step.train_slot);
    const auto& operand = frame.depth_weight.deviceBuffer;
    const auto depth_bytes = ((uint64_t{frame.depth_width} * frame.depth_height + 1) / 2) * sizeof(uint32_t);
    if (!frame.has_depth || frame.depth_format != 1 || !frame.depth_width || !frame.depth_height ||
        frame.depth_width > kMaxFrameDimension || frame.depth_height > kMaxFrameDimension ||
        static_cast<uint32_t>(frame.camera.w) > kMaxFrameDimension ||
        static_cast<uint32_t>(frame.camera.h) > kMaxFrameDimension ||
        operand.buffer == VK_NULL_HANDLE || operand.size != depth_bytes)
        return VKSPLAT_SESSION_BAD_STATE;

    const auto inverse_scale = 1.0f / trainer.get_world_to_normalized_scale();
    const auto pixels = static_cast<float>(frame.camera.w * frame.camera.h);
    const auto per_pixel_weight = input.depth_weight / pixels;
    if (!std::isfinite(inverse_scale) || inverse_scale <= 0.0f ||
        per_pixel_weight <= 0.0f || !std::isfinite(per_pixel_weight * inverse_scale))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    return VKSPLAT_SESSION_OK;
}

uint32_t checkedMixedActiveRows(const VkSplatSession& session) {
    const auto& map = session.training.buffers;
    const auto& trainer = session.training.trainer;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& states = trainer.get_splat_states();
    const auto& masks = trainer.get_per_gaussian_param_masks_host();
    if (live <= session.muted_seed_splats || live != uids.size() || live != groups.size() ||
        live != states.size() || live != masks.size() || live != trainer.get_per_gaussian_param_mask_count() ||
        map.group_state.size() <= static_cast<size_t>(kMeasuredResidualGroup) ||
        map.group_state[kMeasuredResidualGroup] != 0u)
        return 0;
    if (trainer.get_active_set_generation() == trainer.get_map_generation())
        return trainer.get_use_active_index_dispatch() ? trainer.get_active_splat_count() : 0u;

    constexpr uint32_t appearance = TrainerConfig::PG_PARAM_OPACITY |
        TrainerConfig::PG_PARAM_SH_DC | TrainerConfig::PG_PARAM_SH_REST;
    uint32_t active = 0;
    for (size_t row = 0; row < live; ++row) {
        const auto group = groups[row];
        const auto state = states[row];
        const auto mask = masks[row];
        if (row < session.muted_seed_splats) {
            if (group != -1 || state != UINT32_MAX || mask)
                return 0;
        } else if (group == kMeasuredResidualGroup) {
            if ((state != kLegacySplatState && state != session.measured_splat_state) ||
                mask != TrainerConfig::PG_PARAM_ALL)
                return 0;
        } else {
            if (group < kFirstSpeculativeGroup || static_cast<size_t>(group) >= map.group_state.size() ||
                map.group_state[group] != kImaginedGroupState)
                return 0;
            const auto group_index = static_cast<size_t>(group - kFirstSpeculativeGroup);
            if (group_index >= session.speculative_groups.size())
                return 0;
            const auto& owned = session.speculative_groups[group_index];
            constexpr uint32_t kRefinePriorMaskMax = TrainerConfig::PG_PARAM_POS |
                TrainerConfig::PG_PARAM_SCALE | TrainerConfig::PG_PARAM_ROT |
                TrainerConfig::PG_PARAM_SH_DC | TrainerConfig::PG_PARAM_SH_REST;
            const uint32_t allowed_mask =
                (state == 3u && std::binary_search(session.geo_refined_prior_uids.begin(),
                                                   session.geo_refined_prior_uids.end(), uids[row]))
                    ? kRefinePriorMaskMax
                    : appearance;
            if (uids[row] < owned.first_uid || uids[row] > owned.last_uid ||
                (state == 3u ? !mask || (mask & ~allowed_mask) : (state != UINT32_MAX && state != 0u) || mask))
                return 0;
        }
        active += mask != 0;
    }
    return active;
}
}  // namespace

VkSplatSessionStatus vksplat_session_optimize_train_slot_v1(
    VkSplatSession *session, const VkSplatTrainSlotOptimizeV1 *input, VkSplatMeasuredOptimizeReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto in_begin = reinterpret_cast<uintptr_t>(input);
    const auto out_begin = reinterpret_cast<uintptr_t>(out);
    if (in_begin > UINTPTR_MAX - sizeof(*input) || out_begin > UINTPTR_MAX - sizeof(*out) ||
        (in_begin < out_begin + sizeof(*out) && out_begin < in_begin + sizeof(*input)) ||
        input->expected_generation == 0 || input->expected_optimizer_step >= std::numeric_limits<int>::max() - 1 ||
        input->backward_mode > VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = validateTrainSlotOptimizer(*session, *input);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    const VkSplatMeasuredOptimizeV1 operation{input->expected_generation, input->train_slot,
                                               input->expected_optimizer_step + 1, input->backward_mode};
    return settleOptimizer(*session, operation, out, true);
}

VkSplatSessionStatus vksplat_session_optimize_train_slot_depth_v1(
    VkSplatSession *session, const VkSplatTrainSlotDepthOptimizeV1 *input,
    VkSplatTrainSlotDepthOptimizeReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto start = reinterpret_cast<uintptr_t>(input);
    const auto end = reinterpret_cast<uintptr_t>(out);
    const bool overlaps = end >= start ? end - start < sizeof(*input) : start - end < sizeof(*out);
    const auto& step = input->step;
    const bool streaming = step.backward_mode == VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED &&
        session->training.trainer.hasOrderedPackedDepthShaders();
    if (overlaps || start > UINTPTR_MAX - sizeof(*input) || end > UINTPTR_MAX - sizeof(*out) ||
        !step.expected_generation || step.expected_optimizer_step >= std::numeric_limits<int>::max() - 1 ||
        (step.backward_mode != VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT && !streaming) ||
        !std::isfinite(input->depth_weight) || input->depth_weight <= 0.0f ||
        !std::isfinite(input->depth_huber_delta_m) || input->depth_huber_delta_m <= 0.0f)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = validateTrainSlotOptimizer(*session, step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    const auto depth_status = validatePackedDepthObjective(session->training.trainer, *input);
    if (depth_status != VKSPLAT_SESSION_OK)
        return depth_status;

    VkSplatTrainSlotDepthOptimizeReceiptV1 receipt{};
    receipt.applied_depth_weight = input->depth_weight;
    receipt.applied_depth_huber_delta_m = input->depth_huber_delta_m;
    try {
        vksplat::native::ScopedDepthObjective active(session->training, input->depth_weight, input->depth_huber_delta_m);
        const VkSplatMeasuredOptimizeV1 operation{step.expected_generation, step.train_slot,
                                                  step.expected_optimizer_step + 1, step.backward_mode};
        const auto settled = settleOptimizer(*session, operation, &receipt.step, true, &receipt);
        if (settled != VKSPLAT_SESSION_OK)
            return settled;
    } catch (const std::invalid_argument&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INVALID_ARGUMENT);
    }
    *out = receipt;
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus vksplat_session_optimize_mixed_train_slot_v1(
    VkSplatSession* session, const VkSplatTrainSlotDepthOptimizeV1* input, VkSplatMixedOptimizeReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto& step = input->step;
    const auto depth_weight = input->depth_weight;
    const auto huber_delta = input->depth_huber_delta_m;
    const bool depth = depth_weight > 0.0f && huber_delta > 0.0f;
    if (!step.expected_generation || step.expected_optimizer_step >= std::numeric_limits<int>::max() - 1 ||
        step.backward_mode != VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT ||
        !std::isfinite(depth_weight) || !std::isfinite(huber_delta) ||
        (!depth && (depth_weight != 0.0f || huber_delta != 0.0f)))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    if (session->map_state != VkSplatSession::MapState::Seeded || !session->muted_seed_splats ||
        session->mode1_freeze_flags || session->speculative_groups.empty())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto status = validateTrainSlotInput(*session, step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    const auto live = session->training.buffers.num_splats;
    if (live > kMaxMeasuredAppendRows)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    const auto active_rows = checkedMixedActiveRows(*session);
    if (!active_rows || active_rows >= live)
        return VKSPLAT_SESSION_BAD_STATE;
    if (depth) {
        const auto depth_status = validatePackedDepthObjective(session->training.trainer, *input);
        if (depth_status != VKSPLAT_SESSION_OK)
            return depth_status;
    }

    VkSplatMixedOptimizeReceiptV1 receipt{};
    const VkSplatMeasuredOptimizeV1 operation{step.expected_generation, step.train_slot,
                                            step.expected_optimizer_step + 1, step.backward_mode};
    auto* depth_receipt = depth ? &receipt.depth : nullptr;
    try {
        // RGB-only inherits the checked zero-weight profile. Packed depth
        // installs its objective for this step and restores the prior profile.
        std::optional<vksplat::native::ScopedDepthObjective> objective;
        if (depth) {
            objective.emplace(session->training, depth_weight, huber_delta);
            receipt.depth.applied_depth_weight = depth_weight;
            receipt.depth.applied_depth_huber_delta_m = huber_delta;
        }
        const auto settled = settleOptimizer(*session, operation, &receipt.depth.step, true,
                                             depth_receipt, &receipt, active_rows);
        if (settled != VKSPLAT_SESSION_OK)
            return settled;
    } catch (const std::invalid_argument&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INVALID_ARGUMENT);
    }
    *out = receipt;
    return VKSPLAT_SESSION_OK;
}

namespace {
bool validAdamOutput(const VkSplatMeasuredAdamOutputV1 *output) {
    return aligned(output) && output->splat_count && output->splat_count <= kMaxMeasuredAppendRows &&
        aligned(output->xyz) && aligned(output->sh_first) && aligned(output->sh_second) &&
        aligned(output->rotations) && aligned(output->scales_opacity);
}

bool validCursorAdamOutput(const VkSplatMeasuredAdamOutputV1* output) {
    if (!validAdamOutput(output))
        return false;
    const size_t count = output->splat_count;
    const size_t sh_values = 48 * _CEIL_ROUND(count, SH_REORDER_SIZE);
    if (output->sh_values != sh_values)
        return false;
    const auto range = [](const void* ptr, size_t bytes) {
        return std::pair{reinterpret_cast<uintptr_t>(ptr), bytes};
    };
    std::array ranges{range(output, sizeof(*output)), range(output->xyz, 6 * count * sizeof(float)),
        range(output->sh_first, sh_values * sizeof(float)), range(output->sh_second, sh_values * sizeof(float)),
        range(output->rotations, 8 * count * sizeof(float)), range(output->scales_opacity, 8 * count * sizeof(float))};
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto [start, bytes] = ranges[i];
        if (start > UINTPTR_MAX - bytes || (i && start - ranges[i - 1].first < ranges[i - 1].second))
            return false;
    }
    return true;
}

enum class AdamSnapshotBoundary { Legacy, Optimizer, Speculative };

bool matchesSpeculativeRows(const VkSplatSession& session, const std::vector<uint64_t>& uids,
                            const std::vector<int32_t>& groups) {
    const auto& ranges = session.speculative_groups;
    const auto& compacted = session.compacted_prior_uids;
    const auto seed_rows = session.muted_seed_splats;
    if (ranges.empty() || !seed_rows || seed_rows > uids.size() || groups.size() != uids.size())
        return false;
    if (compacted.empty() && seed_rows >= uids.size())
        return false;
    uint64_t previous_last = seed_rows;
    for (const auto& range : ranges) {
        if (range.first_uid <= previous_last || range.last_uid < range.first_uid)
            return false;
        if (compacted.empty() && range.last_uid > uids.back())
            return false;
        previous_last = range.last_uid;
    }
    const auto is_compacted = [&](uint64_t uid) {
        return !compacted.empty() && std::binary_search(compacted.begin(), compacted.end(), uid);
    };
    size_t index = 0;
    uint64_t next_prior = ranges.front().first_uid;
    const auto skip_compacted = [&]() {
        while (index < ranges.size()) {
            while (next_prior <= ranges[index].last_uid && is_compacted(next_prior))
                ++next_prior;
            if (next_prior <= ranges[index].last_uid)
                break;
            if (++index < ranges.size())
                next_prior = ranges[index].first_uid;
        }
    };
    skip_compacted();
    uint64_t previous_uid = 0;
    for (size_t row = 0; row < uids.size(); ++row) {
        const auto uid = uids[row];
        if (uid <= previous_uid || (row < seed_rows && uid != row + 1))
            return false;
        previous_uid = uid;
        int32_t expected_group = row < seed_rows ? -1 : kMeasuredResidualGroup;
        if (index < ranges.size() && uid >= next_prior) {
            if (uid != next_prior)
                return false;
            expected_group = kFirstSpeculativeGroup + static_cast<int32_t>(index);
            if (uid < ranges[index].last_uid) {
                ++next_prior;
            } else if (++index < ranges.size()) {
                next_prior = ranges[index].first_uid;
            }
            skip_compacted();
        }
        if (groups[row] != expected_group)
            return false;
    }
    skip_compacted();
    return index == ranges.size();
}

VkSplatSessionStatus readAdamSnapshot(VkSplatSession *session, const VkSplatMeasuredAdamOutputV1 *output,
                                     AdamSnapshotBoundary boundary = AdamSnapshotBoundary::Legacy) {
    auto& trainer = session->training.trainer;
    const auto& map = session->training.buffers;
    const size_t count = output->splat_count;
    const size_t sh_values = 48 * _CEIL_ROUND(count, SH_REORDER_SIZE);
    if (count != map.num_splats || output->sh_values != sh_values)
        return VKSPLAT_SESSION_BAD_STATE;
    const bool checked_boundary = boundary != AdamSnapshotBoundary::Legacy;
    const bool speculative = boundary == AdamSnapshotBoundary::Speculative;
    if (speculative && (map.group_ids.deviceSize() != count || map.group_ids.deviceBuffer.buffer == VK_NULL_HANDLE ||
        trainer.get_splat_uids().size() != count ||
        !matchesSpeculativeRows(*session, trainer.get_splat_uids(), trainer.get_splat_group_ids())))
        return VKSPLAT_SESSION_BAD_STATE;

    struct Span {
        const Buffer<float>& buffer;
        float *destination;
        size_t values;
    };
    const std::array<Span, 5> spans{{
        {map.g_xyz_ws, output->xyz, 6 * count},
        {map.g_sh_coeffs_1, output->sh_first, sh_values},
        {map.g_sh_coeffs_2, output->sh_second, sh_values},
        {map.g_rotations, output->rotations, 8 * count},
        {map.g_scales_opacs, output->scales_opacity, 8 * count},
    }};
    const auto generation = trainer.get_map_generation();
    const auto optimizer_step = session->optimizer.committed_step;
    const auto fail = [&](VkSplatSessionStatus status) -> VkSplatSessionStatus {
        return checked_boundary && session->map_state == VkSplatSession::MapState::Failed
            ? VKSPLAT_SESSION_OPTIMIZER_QUARANTINED : status;
    };
    try {
        std::vector<int32_t> device_groups(speculative ? count : 0);
        std::array<std::vector<float>, spans.size()> snapshots;
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& buffer = spans[i].buffer;
            if (buffer.deviceSize() != spans[i].values ||
                (checked_boundary && buffer.deviceBuffer.buffer == VK_NULL_HANDLE))
                return speculative ? VKSPLAT_SESSION_BAD_STATE : VKSPLAT_SESSION_INTERNAL_ERROR;
            snapshots[i].resize(spans[i].values);
        }
        session->map_state = VkSplatSession::MapState::Failed;
        session->requires_full_queue_drain = true;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, checked_boundary);
        const auto before = PerfTimer::work_counters;
        for (size_t i = 0; i < spans.size(); ++i) {
            trainer.downloadDeviceSlice(spans[i].buffer.deviceBuffer, 0, snapshots[i].data(),
                spans[i].values * sizeof(float), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
        }
        if (speculative) {
            trainer.downloadDeviceSlice(map.group_ids.deviceBuffer, 0, device_groups.data(),
                count * sizeof(int32_t), VulkanGSPipeline::DeviceReadbackSource::TransferAndComputeWrite);
            const auto& after = PerfTimer::work_counters;
            if (trainer.get_map_generation() != generation || session->optimizer.committed_step != optimizer_step ||
                after.forward_passes != before.forward_passes || after.backward_dispatches != before.backward_dispatches ||
                !matchesSpeculativeRows(*session, trainer.get_splat_uids(), device_groups))
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        if (checked_boundary) {
            const auto transfers = spans.size() + (speculative ? 1 : 0);
            if (submissions.count != transfers || PerfTimer::work_counters.fence_waits_total - before.fence_waits_total != transfers ||
                map.num_splats != count || trainer.get_splat_uids().size() != count ||
                (!speculative && session->optimizer.check_snapshot(generation, trainer.get_map_generation(),
                    optimizer_step) != VKSPLAT_SESSION_OK))
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        for (size_t i = 0; i < spans.size(); ++i)
            std::copy(snapshots[i].begin(), snapshots[i].end(), spans[i].destination);
        session->requires_full_queue_drain = false;
        session->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc &) {
        return fail(VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (const std::runtime_error &) {
        return fail(VKSPLAT_SESSION_VULKAN_ERROR);
    } catch (...) {
        return fail(VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}
}  // namespace

VkSplatSessionStatus vksplat_session_read_measured_adam_v1(
    VkSplatSession *session, uint64_t expected_generation, uint64_t train_slot,
    const VkSplatMeasuredAdamOutputV1 *output
) {
    if (!session || !expected_generation || !validAdamOutput(output))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded ||
        !session->optimizer.committed_step || train_slot != session->optimizer.last_optimized_slot)
        return VKSPLAT_SESSION_BAD_STATE;
    if (session->training.trainer.get_map_generation() != expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (train_slot != session->last_measured_append_slot || train_slot != session->optimizer.last_optimized_append_slot)
        return VKSPLAT_SESSION_BAD_STATE;
    return readAdamSnapshot(session, output);
}

VkSplatSessionStatus vksplat_session_read_adam_at_cursor_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    const VkSplatMeasuredAdamOutputV1* output
) {
    if (!session || !expected_generation || !expected_optimizer_step || !validCursorAdamOutput(output))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    auto& trainer = session->training.trainer;
    if (session->map_state != VkSplatSession::MapState::Seeded || !trainer.requiresStrictResults() ||
        trainer.isCommandBatchInProgress() || !session->optimizer.committed_step)
        return VKSPLAT_SESSION_BAD_STATE;
    const auto status = session->optimizer.check_snapshot(expected_generation, trainer.get_map_generation(),
                                                           expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    if (trainer.get_splat_uids().size() != session->training.buffers.num_splats)
        return VKSPLAT_SESSION_BAD_STATE;
    return readAdamSnapshot(session, output, AdamSnapshotBoundary::Optimizer);
}

namespace {
template<typename Request>
bool validRenderBuffers(const Request& input, const VkSplatMeasuredRenderOutputV1* output,
                        VkSplatMeasuredRenderReceiptV1* receipt) {
    if (!aligned(output) || !aligned(receipt) || !input.expected_generation || !input.width || !input.height ||
        input.width > kMaxFrameDimension || input.height > kMaxFrameDimension)
        return false;
    const size_t pixels = static_cast<size_t>(input.width) * input.height;
    if (output->pixel_count != pixels || !aligned(output->rgb) || !aligned(output->depth_expected) ||
        !aligned(output->depth_first_surface) || !aligned(output->alpha))
        return false;

    const auto range = [](const void* pointer, size_t bytes) {
        return std::pair{reinterpret_cast<uintptr_t>(pointer), bytes};
    };
    const size_t depth_bytes = pixels * sizeof(float);
    std::array ranges{range(&input, sizeof(input)), range(output, sizeof(*output)),
        range(receipt, sizeof(*receipt)), range(output->rgb, 3 * depth_bytes),
        range(output->depth_expected, depth_bytes), range(output->depth_first_surface, depth_bytes),
        range(output->alpha, depth_bytes)};
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto [start, bytes] = ranges[i];
        if (start > UINTPTR_MAX - bytes || (i && start - ranges[i - 1].first < ranges[i - 1].second))
            return false;
    }
    return true;
}

template<typename SetView>
VkSplatSessionStatus settleRender(VkSplatSession& session, VkSplatMeasuredRenderReceiptV1 pending,
                                  const VkSplatMeasuredRenderOutputV1& output, VkSplatMeasuredRenderReceiptV1* receipt,
                                  SetView set_view, const VkPhysicalDeviceLimits* render_limits = nullptr) {
    auto& training = session.training;
    auto& trainer = training.trainer;
    const bool calibrated = render_limits != nullptr;
    const float scale = trainer.get_world_to_normalized_scale();
    if (!(scale > 0.0f) || !std::isfinite(scale) || !std::isfinite(1.0f / scale))
        return VKSPLAT_SESSION_BAD_STATE;
    const auto fail = [&](VkSplatSessionStatus status) -> VkSplatSessionStatus {
        return calibrated && session.map_state == VkSplatSession::MapState::Failed
            ? VKSPLAT_SESSION_RENDER_QUARANTINED : status;
    };

    try {
        const auto initial_uids = calibrated ? trainer.get_splat_uids() : std::vector<uint64_t>{};
        const auto train_slots = trainer.num_train();
        const auto adam_step = trainer.get_ago_last_step();
        if (calibrated && initial_uids.size() != training.buffers.num_splats)
            return VKSPLAT_SESSION_BAD_STATE;
        ScopedNativeRenderView saved_view(training);
        session.map_state = VkSplatSession::MapState::Failed;
        session.requires_full_queue_drain = true;
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto before = PerfTimer::work_counters;
        set_view();
        training.render_rgbd(render_limits);
        const auto after = PerfTimer::work_counters;
        if (trainer.get_map_generation() != pending.map_generation || !submissions.count ||
            after.forward_passes - before.forward_passes != 1 ||
            after.backward_dispatches != before.backward_dispatches)
            return fail(VKSPLAT_SESSION_VULKAN_ERROR);
        if (calibrated && (trainer.num_train() != train_slots || trainer.get_ago_last_step() != adam_step ||
            trainer.get_splat_uids() != initial_uids || training.buffers.num_splats != initial_uids.size() ||
            after.fence_waits_total - before.fence_waits_total != submissions.count))
            return VKSPLAT_SESSION_RENDER_QUARANTINED;

        pending.queue_submissions = submissions.count;
        pending.forward_passes = 1;
        pending.tile_intersections = after.tile_intersections_last;
        training.copy_rendered_rgbd(output.rgb, output.depth_expected, output.depth_first_surface, output.alpha);
        *receipt = pending;
        session.requires_full_queue_drain = false;
        session.map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return fail(VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (const std::runtime_error&) {
        return fail(VKSPLAT_SESSION_VULKAN_ERROR);
    } catch (...) {
        return fail(VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}
}  // namespace

VkSplatSessionStatus vksplat_session_render_measured_v1(
    VkSplatSession* session, const VkSplatMeasuredRenderV1* input,
    const VkSplatMeasuredRenderOutputV1* output, VkSplatMeasuredRenderReceiptV1* receipt
) {
    if (!session || !aligned(input) || !validRenderBuffers(*input, output, receipt))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    auto& training = session->training;
    auto& trainer = training.trainer;
    if (session->map_state != VkSplatSession::MapState::Seeded || !training.buffers.num_splats ||
        trainer.isCommandBatchInProgress() || input->train_slot >= trainer.num_train())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto generation = trainer.get_map_generation();
    if (generation != input->expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    const auto& camera = trainer.get_train_image(input->train_slot).camera;
    VkSplatMeasuredRenderReceiptV1 pending{};
    if (camera.w != static_cast<int>(input->width) || camera.h != static_cast<int>(input->height) ||
        !copy_finite_row_major(camera.world_view_transform, pending.world_to_camera_normalized_row_major))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    pending.train_slot = input->train_slot;
    pending.map_generation = generation;
    pending.width = input->width;
    pending.height = input->height;
    return settleRender(*session, pending, *output, receipt, [&] { training.set_train_image(input->train_slot); });
}

VkSplatSessionStatus vksplat_session_render_calibrated_camera_v1(
    VkSplatSession* session, const VkSplatCalibratedCameraRenderV1* input,
    const VkSplatMeasuredRenderOutputV1* output, VkSplatMeasuredRenderReceiptV1* receipt
) {
    if (!session || !aligned(input) || !validRenderBuffers(*input, output, receipt) ||
        !valid_camera_calibration(input->fx, input->fy, input->cx, input->cy, input->c2w_row_major, true))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_RENDER_QUARANTINED;
    auto& training = session->training;
    auto& trainer = training.trainer;
    if (session->map_state != VkSplatSession::MapState::Seeded || !training.buffers.num_splats ||
        !trainer.requiresStrictResults() || trainer.isCommandBatchInProgress())
        return VKSPLAT_SESSION_BAD_STATE;
    const auto generation = trainer.get_map_generation();
    if (generation != input->expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;

    auto view = training.uniforms;
    trainer.pose_to_uniforms(static_cast<int>(input->height), static_cast<int>(input->width),
                             input->fx, input->fy, input->cx, input->cy, input->c2w_row_major, view);
    view.use_tile_list = 0;
    glm::mat4 transform(1.0f);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            transform[c][r] = view.world_view_transform[4*c+r];
    VkSplatMeasuredRenderReceiptV1 pending{};
    if (!copy_finite_row_major(transform, pending.world_to_camera_normalized_row_major))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    trainer.readPhysicalDeviceIdentity(properties);
    const auto& limits = properties.properties.limits;
    const auto& buffers = training.buffers;
    const auto resident_range = std::max({buffers.pixel_state.deviceBuffer.allocSize,
                                          buffers.pixel_depth.deviceBuffer.allocSize,
                                          buffers.n_contributors.deviceBuffer.allocSize});
    if (!calibratedRenderExtentFits(view, buffers.num_splats, limits) || resident_range > limits.maxStorageBufferRange)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    pending.train_slot = UINT64_MAX;
    pending.map_generation = generation;
    pending.width = input->width;
    pending.height = input->height;
    return settleRender(*session, pending, *output, receipt, [&] {
        training.uniforms = view;
        training.current_train_depth_buf = nullptr;
    }, &limits);
}

namespace {
using namespace vksplat::native;

VkSplatMeasuredCheckpointInfoV1 residentCheckpointInfo(VkSplatSession& session, MeasuredCheckpointProfile profile) {
    auto& trainer = session.training.trainer;
    const auto& uids = trainer.get_splat_uids();
    VkSplatMeasuredCheckpointInfoV1 info{};
    info.map_generation = trainer.get_map_generation();
    info.live_splats = session.training.buffers.num_splats;
    info.train_slots = trainer.num_train();
    info.validation_slots = trainer.num_val();
    info.last_append_slot = session.last_measured_append_slot;
    info.last_optimized_slot = session.optimizer.last_optimized_slot;
    info.last_optimized_append_slot = session.optimizer.last_optimized_append_slot;
    info.last_optimized_generation = session.optimizer.last_optimized_generation;
    info.last_uid = uids.empty() ? 0 : uids.back();
    info.next_uid = trainer.get_next_splat_uid();
    std::memcpy(&info.last_timestamp_bits, &session.last_frame_timestamp_s, sizeof(info.last_timestamp_bits));
    info.optimizer_step = session.optimizer.committed_step;
    info.muted_seed_splats = static_cast<uint32_t>(session.muted_seed_splats);
    info.scene_scale = trainer.get_scene_scale();
    if (!copy_finite_row_major(trainer.get_dataparser_transform(), info.world_to_normalized_row_major) ||
        uids.size() != info.live_splats || trainer.get_ago_last_step() != static_cast<int>(info.optimizer_step) + 1)
        throw std::invalid_argument("Measured checkpoint live owner does not match the settled boundary");
    info.native_bytes = checkpointPrefixSize(info.live_splats);
    for (size_t slot = 0; slot < info.train_slots; ++slot) {
        const auto& image = trainer.get_train_image(slot);
        if (image.depth_format != static_cast<uint32_t>(profile))
            throw std::invalid_argument("Measured checkpoint slot does not match the selected depth format");
        const auto bytes = checkpointSlotSize(image.image_path.size(), image.camera.w, image.camera.h,
                                              profile, image.depth_width, image.depth_height);
        if (bytes > UINT64_MAX - info.native_bytes)
            throw std::invalid_argument("Measured checkpoint exceeds the native byte range");
        info.native_bytes += bytes;
    }
    if (!validCheckpointBoundary(info))
        throw std::invalid_argument("Measured checkpoint requires a complete settled boundary");
    return info;
}

template<typename Capture>
auto captureForCheckpoint(VkSplatSession& session, Capture capture) {
    session.map_state = VkSplatSession::MapState::Failed;
    session.requires_full_queue_drain = true;
    auto state = capture();
    session.requires_full_queue_drain = false;
    session.map_state = VkSplatSession::MapState::Seeded;
    return state;
}

VkSplatSessionStatus checkpointFailure(const VkSplatSession& session, VkSplatSessionStatus fallback) {
    return session.map_state == VkSplatSession::MapState::Failed ? VKSPLAT_SESSION_CHECKPOINT_QUARANTINED : fallback;
}
VkSplatSessionStatus checkpointInfo(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatMeasuredCheckpointInfoV1* out, MeasuredCheckpointProfile profile
) {
    if (!session || !expected_generation || !expected_optimizer_step || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_CHECKPOINT_QUARANTINED;
    auto& trainer = session->training.trainer;
    if (session->map_state != VkSplatSession::MapState::Seeded || !session->muted_seed_splats ||
        session->mode1_freeze_flags || !session->speculative_groups.empty() || !MeasuredMapTransfer::settledProfile(trainer) ||
        !session->optimizer.committed_step)
        return VKSPLAT_SESSION_BAD_STATE;
    const auto status = session->optimizer.check_snapshot(expected_generation, trainer.get_map_generation(),
                                                           expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    try {
        *out = residentCheckpointInfo(*session, profile);
        return VKSPLAT_SESSION_OK;
    } catch (const std::invalid_argument&) {
        return VKSPLAT_SESSION_BAD_STATE;
    } catch (const std::bad_alloc&) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatSessionStatus writeCheckpoint(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatCheckpointWriteV1 write, void* context, MeasuredCheckpointProfile profile
) {
    if (!write)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    VkSplatMeasuredCheckpointInfoV1 info{};
    const auto status = checkpointInfo(session, expected_generation, expected_optimizer_step, &info, profile);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    try {
        CheckpointWriter writer(info.native_bytes, write, context);
        auto& trainer = session->training.trainer;
        {
            const auto map = captureForCheckpoint(*session, [&] {
                return MeasuredMapTransfer::capture(trainer, session->training.buffers, session->muted_seed_splats);
            });
            writeCheckpointPrefix(writer, info, map, profile);
        }
        for (size_t slot = 0; slot < info.train_slots; ++slot) {
            const auto state = captureForCheckpoint(*session, [&] {
                return MeasuredTrainSlotTransfer::capture(trainer, slot, profile);
            });
            writeCheckpointSlot(writer, state, profile);
        }
        return writer.position() == info.native_bytes ? VKSPLAT_SESSION_OK : VKSPLAT_SESSION_INTERNAL_ERROR;
    } catch (const CheckpointWriteError&) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    } catch (const std::bad_alloc&) {
        return checkpointFailure(*session, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (const std::invalid_argument&) {
        return checkpointFailure(*session, VKSPLAT_SESSION_BAD_STATE);
    } catch (...) {
        return checkpointFailure(*session, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

template<typename VerifySlot>
VkSplatSessionStatus validateCheckpoint(
    uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at, VerifySlot verify_slot,
    void* context, VkSplatMeasuredCheckpointInfoV1* out, MeasuredCheckpointProfile profile
) {
    if (!native_bytes || !read_at || !verify_slot || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    try {
        CheckpointReader reader(native_bytes, read_at, context);
        const auto prefix = readCheckpointPrefix(reader, SIZE_MAX, nullptr, profile);
        verifyCheckpointSlots(reader, prefix.info.train_slots, SIZE_MAX, verify_slot, context);
        *out = prefix.info;
        return VKSPLAT_SESSION_OK;
    } catch (const std::invalid_argument&) {
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    } catch (const std::bad_alloc&) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (...) {
        return VKSPLAT_SESSION_INTERNAL_ERROR;
    }
}

VkSplatMeasuredCheckpointWorkV1 checkpointRestoreWork(const PerfTimer::WorkCounters& before,
                                                  const PerfTimer::WorkCounters& after,
                                                  uint64_t submissions) {
    VkSplatMeasuredCheckpointWorkV1 work{submissions, after.fence_waits_total - before.fence_waits_total,
        after.forward_passes - before.forward_passes, after.backward_dispatches - before.backward_dispatches};
    if (!work.queue_submissions || work.fence_waits != work.queue_submissions || work.forward_passes ||
        work.backward_dispatches)
        throw std::runtime_error("Unexpected work during measured checkpoint restore");
    return work;
}

template<typename VerifySlot>
VkSplatSessionStatus restoreCheckpoint(
    VkSplatSession* candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VerifySlot verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1* expected, VkSplatMeasuredCheckpointInfoV1* out,
    VkSplatMeasuredCheckpointWorkV1* work, MeasuredCheckpointProfile profile
) {
    if (!candidate || !native_bytes || !read_at || !verify_slot || !aligned(expected) || !aligned(out))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (candidate->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_CHECKPOINT_QUARANTINED;
    auto& training = candidate->training;
    auto& trainer = training.trainer;
    if (candidate->map_state != VkSplatSession::MapState::Seeded || !candidate->muted_seed_splats ||
        !MeasuredMapTransfer::settledProfile(trainer) || trainer.num_train() || trainer.num_val() != 1 ||
        candidate->optimizer.committed_step || trainer.get_ago_last_step() ||
        training.buffers.num_splats != candidate->muted_seed_splats)
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        const auto expected_info = *expected;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        trainer.readPhysicalDeviceIdentity(properties);
        const size_t max_buffer_bytes = properties.properties.limits.maxStorageBufferRange;
        CheckpointReader reader(native_bytes, read_at, context);
        const auto prefix = readCheckpointPrefix(reader, max_buffer_bytes, &expected_info, profile);
        const auto& info = prefix.info;
        float native_basis[16];
        const float native_scene_scale = trainer.get_scene_scale();
        if (!copy_finite_row_major(trainer.get_dataparser_transform(), native_basis) ||
            std::memcmp(native_basis, info.world_to_normalized_row_major, sizeof(native_basis)) != 0 ||
            std::memcmp(&native_scene_scale, &info.scene_scale, sizeof(float)) != 0 ||
            candidate->muted_seed_splats != info.muted_seed_splats)
            return VKSPLAT_SESSION_BAD_STATE;
        const auto first_slot = reader.position();
        verifyCheckpointSlots(reader, info.train_slots, max_buffer_bytes, verify_slot, context);
        reader.seek(first_slot);

        candidate->map_state = VkSplatSession::MapState::Failed;
        candidate->requires_full_queue_drain = true;
        const auto before = PerfTimer::work_counters;
        uint64_t restore_submissions = 0;
        for (size_t slot = 0; slot < info.train_slots; ++slot)
            restore_submissions += MeasuredTrainSlotTransfer::upload(trainer,
                readCheckpointSlot(reader, slot, max_buffer_bytes, profile));
        if (reader.remaining() != 0)
            throw std::runtime_error("Native checkpoint changed between preflight and transfer");
        restore_submissions += MeasuredMapTransfer::upload(trainer, training.buffers,
            candidate->muted_seed_splats, prefix.map);
        candidate->last_measured_append_slot = info.last_append_slot;
        candidate->optimizer.committed_step = info.optimizer_step;
        candidate->optimizer.last_optimized_slot = info.last_optimized_slot;
        candidate->optimizer.last_optimized_generation = info.last_optimized_generation;
        candidate->optimizer.last_optimized_append_slot = info.last_optimized_append_slot;
        std::memcpy(&candidate->last_frame_timestamp_s, &info.last_timestamp_bits, sizeof(info.last_timestamp_bits));
        training.begin_step(info.last_optimized_slot, static_cast<int>(info.optimizer_step));
        const auto settled = residentCheckpointInfo(*candidate, profile);
        if (std::memcmp(&settled, &info, sizeof(info)) != 0)
            throw std::runtime_error("Measured checkpoint settled boundary differs");
        if (work)
            *work = checkpointRestoreWork(before, PerfTimer::work_counters, restore_submissions);
        *out = settled;
        candidate->requires_full_queue_drain = false;
        candidate->map_state = VkSplatSession::MapState::Seeded;
        return VKSPLAT_SESSION_OK;
    } catch (const CheckpointBoundaryMismatch&) {
        return checkpointFailure(*candidate, VKSPLAT_SESSION_BAD_STATE);
    } catch (const CheckpointStorageLimit&) {
        return checkpointFailure(*candidate, VKSPLAT_SESSION_BAD_STATE);
    } catch (const std::invalid_argument&) {
        return checkpointFailure(*candidate, VKSPLAT_SESSION_INVALID_ARGUMENT);
    } catch (const std::bad_alloc&) {
        return checkpointFailure(*candidate, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkpointFailure(*candidate, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

template<typename VerifySlot>
VkSplatSessionStatus restoreCheckpointWithWork(
    VkSplatSession* candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VerifySlot verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1* expected, VkSplatMeasuredCheckpointInfoV1* out,
    VkSplatMeasuredCheckpointWorkV1* work, MeasuredCheckpointProfile profile
) {
    if (!aligned(out) || !aligned(work))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto info_address = reinterpret_cast<uintptr_t>(out);
    const auto work_address = reinterpret_cast<uintptr_t>(work);
    const bool overlaps = work_address >= info_address ? work_address - info_address < sizeof(*out)
        : info_address - work_address < sizeof(*work);
    if (overlaps)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    return restoreCheckpoint(candidate, native_bytes, read_at, verify_slot, context, expected, out, work, profile);
}
}  // namespace

VkSplatSessionStatus vksplat_session_checkpoint_info_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatMeasuredCheckpointInfoV1* out
) {
    return checkpointInfo(session, expected_generation, expected_optimizer_step, out, MeasuredCheckpointProfile::AlignedFp32);
}

VkSplatSessionStatus vksplat_session_write_checkpoint_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatCheckpointWriteV1 write, void* context
) {
    return writeCheckpoint(session, expected_generation, expected_optimizer_step, write, context,
                           MeasuredCheckpointProfile::AlignedFp32);
}

VkSplatSessionStatus vksplat_session_validate_checkpoint_v1(
    uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at, VkSplatCheckpointVerifySlotV1 verify_slot,
    void* context, VkSplatMeasuredCheckpointInfoV1* out
) {
    return validateCheckpoint(native_bytes, read_at, verify_slot, context, out, MeasuredCheckpointProfile::AlignedFp32);
}

VkSplatSessionStatus vksplat_session_restore_checkpoint_v2(
    VkSplatSession* candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifySlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1* expected, VkSplatMeasuredCheckpointInfoV1* out
) {
    return restoreCheckpoint(candidate, native_bytes, read_at, verify_slot, context, expected, out, nullptr,
                             MeasuredCheckpointProfile::AlignedFp32);
}

VkSplatSessionStatus vksplat_session_restore_checkpoint_v3(
    VkSplatSession* candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifySlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1* expected, VkSplatMeasuredCheckpointInfoV1* out,
    VkSplatMeasuredCheckpointWorkV1* work
) {
    return restoreCheckpointWithWork(candidate, native_bytes, read_at, verify_slot, context, expected, out, work,
                                     MeasuredCheckpointProfile::AlignedFp32);
}

VkSplatSessionStatus vksplat_session_packed_checkpoint_info_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatMeasuredCheckpointInfoV1* out
) {
    return checkpointInfo(session, expected_generation, expected_optimizer_step, out, MeasuredCheckpointProfile::PackedU16);
}

VkSplatSessionStatus vksplat_session_write_packed_checkpoint_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatCheckpointWriteV1 write, void* context
) {
    return writeCheckpoint(session, expected_generation, expected_optimizer_step, write, context,
                           MeasuredCheckpointProfile::PackedU16);
}

VkSplatSessionStatus vksplat_session_validate_packed_checkpoint_v1(
    uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at, VkSplatCheckpointVerifyPackedSlotV1 verify_slot,
    void* context, VkSplatMeasuredCheckpointInfoV1* out
) {
    return validateCheckpoint(native_bytes, read_at, verify_slot, context, out, MeasuredCheckpointProfile::PackedU16);
}

VkSplatSessionStatus vksplat_session_restore_packed_checkpoint_v1(
    VkSplatSession* candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifyPackedSlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1* expected, VkSplatMeasuredCheckpointInfoV1* out,
    VkSplatMeasuredCheckpointWorkV1* work
) {
    return restoreCheckpointWithWork(candidate, native_bytes, read_at, verify_slot, context, expected, out, work,
                                     MeasuredCheckpointProfile::PackedU16);
}

namespace {
VkSplatSessionStatus speculativeBoundary(const VkSplatSession& session, uint64_t generation, uint32_t cursor) {
    const auto& trainer = session.training.trainer;
    if (session.map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    if (!session.vulkan_lease.active || session.map_state != VkSplatSession::MapState::Seeded ||
        !session.muted_seed_splats || session.mode1_freeze_flags || trainer.isCommandBatchInProgress())
        return VKSPLAT_SESSION_BAD_STATE;
    if (trainer.get_map_generation() != generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (session.optimizer.committed_step != cursor)
        return VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR;
    if (!trainer.requiresStrictResults())
        return VKSPLAT_SESSION_BAD_STATE;
    return VKSPLAT_SESSION_OK;
}

void beginSpeculativeWork(VkSplatSession& session) {
    session.map_state = VkSplatSession::MapState::Failed;
    session.requires_full_queue_drain = true;
}

void finishSpeculativeWork(VkSplatSession& session) {
    session.requires_full_queue_drain = false;
    session.map_state = VkSplatSession::MapState::Seeded;
}

bool ownsSpeculativeUid(const VkSplatSession& session, const VkSplatC7bTargetV1& target) {
    if (target.expected_group < kFirstSpeculativeGroup)
        return false;
    const auto index = static_cast<size_t>(target.expected_group - kFirstSpeculativeGroup);
    if (index >= session.speculative_groups.size())
        return false;
    const auto& range = session.speculative_groups[index];
    if (target.uid < range.first_uid || target.uid > range.last_uid)
        return false;
    return !std::binary_search(session.compacted_prior_uids.begin(),
                               session.compacted_prior_uids.end(), target.uid);
}

bool validC7bTarget(const VkSplatC7bTargetV1& target) {
    return target.expected_generation && target.uid && target.expected_group >= kFirstSpeculativeGroup;
}

bool reachesC7bFloor(uint32_t bits) {
    float opacity;
    std::memcpy(&opacity, &bits, sizeof(opacity));
    // The incumbent retires only if its fixed decay reaches the exact floor.
    const double below_floor = static_cast<double>(kC7bFloorOpacity) * (1.0 - 5e-6);
    const double limit = below_floor / (below_floor + (1.0 - below_floor) * std::exp(-12.0));
    return opacity > kC7bFloorOpacity && opacity < limit;
}

using C7bReceipt = VulkanGSTrainer::CheckedC7bReceipt;

VkSplatSessionStatus settleC7b(VkSplatSession& session, const VkSplatC7bTargetV1& target,
                              std::optional<uint32_t> opacity_bits, C7bReceipt& result) {
    const auto status = speculativeBoundary(session, target.expected_generation, target.expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    if (!ownsSpeculativeUid(session, target))
        return VKSPLAT_SESSION_BAD_STATE;

    auto& trainer = session.training.trainer;
    const auto count = session.training.buffers.num_splats;
    const auto slots = trainer.num_train();
    const auto next_uid = trainer.get_next_splat_uid();
    const auto before = PerfTimer::work_counters;
    beginSpeculativeWork(session);
    try {
        result = trainer.checked_c7b_opacity_by_uid(session.training.buffers, target.uid,
            target.expected_generation, target.expected_group, opacity_bits, /*allow_metric_verified=*/true);
        const auto& after = PerfTimer::work_counters;
        if (trainer.get_map_generation() != target.expected_generation || result.map_generation != target.expected_generation ||
            trainer.num_train() != slots || trainer.get_next_splat_uid() != next_uid ||
            session.training.buffers.num_splats != count ||
            session.optimizer.committed_step != target.expected_optimizer_step ||
            result.proposed != 1 || result.missing_uids || result.rejected_stale_generation ||
            after.forward_passes != before.forward_passes || after.backward_dispatches != before.backward_dispatches ||
            after.fence_waits_total - before.fence_waits_total != result.verification_submissions + result.queue_submissions)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        if (!result.applied && !result.opacity_bits && !result.queue_submissions) {
            finishSpeculativeWork(session);
            return VKSPLAT_SESSION_BAD_STATE;
        }
        if (!result.opacity_bits || result.skipped_protected || !result.verification_submissions ||
            result.applied != static_cast<size_t>(opacity_bits.has_value()) ||
            (result.queue_submissions != 0) != opacity_bits.has_value())
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        if (opacity_bits) {
            uint32_t floor_bits;
            std::memcpy(&floor_bits, &kC7bFloorOpacity, sizeof(floor_bits));
            if (*result.opacity_bits != floor_bits || result.opacity_before_bits != *opacity_bits ||
                result.adam_m_after_bits || result.adam_v_after_bits || result.backward_dispatches)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        finishSpeculativeWork(session);
        return VKSPLAT_SESSION_OK;
    } catch (...) {
        return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
    }
}
}  // namespace

VkSplatSessionStatus vksplat_session_read_speculative_adam_at_boundary_v1(
    VkSplatSession* session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    const VkSplatMeasuredAdamOutputV1* output
) {
    if (!session || !expected_generation || !validCursorAdamOutput(output))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = speculativeBoundary(*session, expected_generation, expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    return readAdamSnapshot(session, output, AdamSnapshotBoundary::Speculative);
}

VkSplatSessionStatus vksplat_session_append_speculative_zero_step_v1(
    VkSplatSession* session, const VkSplatSpeculativeAppendV1* input,
    uint64_t* uids, uint64_t uid_count, VkSplatSpeculativeAppendReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(uids) || !aligned(out) || !input->expected_generation ||
        input->reserved || input->splat_count > kMaxMeasuredAppendRows || input->splat_count != uid_count)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto rows = input->splat_count;
    const auto float_bytes = rows * sizeof(float);
    if (!distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out)),
            spanOf(uids, rows * sizeof(*uids)), spanOf(input->xyz_normalized, 3 * float_bytes),
            spanOf(input->sh, 48 * float_bytes), spanOf(input->rotations_wxyz, 4 * float_bytes),
            spanOf(input->scales_normalized, 3 * float_bytes), spanOf(input->opacity, float_bytes)}) ||
        !validAppendRows(*input, uid_count))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto old_count = map.num_splats;
    const auto& resident_uids = trainer.get_splat_uids();
    const auto& old_groups = trainer.get_splat_group_ids();
    const auto next_uid = trainer.get_next_splat_uid();
    const auto generation = input->expected_generation;
    const auto group = kFirstSpeculativeGroup + static_cast<int32_t>(session->speculative_groups.size());
    if (old_count > kMaxMeasuredAppendRows - rows || next_uid > UINT64_MAX - rows || generation > UINT64_MAX - 2)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    if (!next_uid || old_count < session->muted_seed_splats || resident_uids.size() != old_count ||
        old_groups.size() != old_count || std::find(old_groups.begin(), old_groups.end(), group) != old_groups.end())
        return VKSPLAT_SESSION_BAD_STATE;
    if (session->speculative_groups.empty()) {
        const auto measured = old_groups.begin() + session->muted_seed_splats;
        if (!std::all_of(old_groups.begin(), measured, [](int32_t id) { return id == -1; }) ||
            !std::all_of(measured, old_groups.end(), [](int32_t id) { return id == kMeasuredResidualGroup; }))
            return VKSPLAT_SESSION_BAD_STATE;
    }

    try {
        const auto initial_uids = resident_uids;
        const auto slots = trainer.num_train();
        const std::vector<int32_t> groups(rows, group);
        const std::vector<uint32_t> masks(trainer.has_per_gaussian_param_masks() ? rows : 0, 0);
        auto tail_states = std::vector<uint32_t>(rows);
        // A proven append must be publishable without allocating after device writes.
        auto& admitted = session->speculative_groups;
        if (admitted.size() == admitted.capacity())
            admitted.reserve(2 * admitted.size() + 1);
        const auto before = PerfTimer::work_counters;
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto live = trainer.append_splats_preserving_optimizer(map, input->xyz_normalized, input->sh,
            input->rotations_wxyz, input->scales_normalized, input->opacity, groups.data(), rows, nullptr,
            masks.empty() ? nullptr : masks.data());
        const auto waits_before_append_settlement = PerfTimer::work_counters.fence_waits_total;
        trainer.settleAppendRecording();
        const bool append_already_signaled =
            PerfTimer::work_counters.fence_waits_total == waits_before_append_settlement;
        if (live != old_count + rows || trainer.get_map_generation() != generation + 1 ||
            resident_uids.size() != live || !std::equal(initial_uids.begin(), initial_uids.end(), resident_uids.begin()))
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        for (size_t row = 0; row < rows; ++row) {
            if (resident_uids[old_count + row] != next_uid + row)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        trainer.set_group_state(map, group, kImaginedGroupState);
        trainer.settleLegacyGroupTransfers(map);
        if (trainer.get_map_generation() != generation + 2 ||
            trainer.read_device_group_tail_checked(map, old_count, generation + 2) != groups)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        using Source = VulkanGSPipeline::DeviceReadbackSource;
        uint32_t group_state = 0;
        trainer.downloadDeviceSlice(map.group_state.deviceBuffer, group * sizeof(uint32_t), &group_state,
            sizeof(group_state), Source::TransferAndComputeWrite);
        trainer.downloadDeviceSlice(map.splat_state.deviceBuffer, old_count * sizeof(uint32_t), tail_states.data(),
            rows * sizeof(uint32_t), Source::TransferAndComputeWrite);
        const auto& after = PerfTimer::work_counters;
        const auto forward = after.forward_passes - before.forward_passes;
        const auto backward = after.backward_dispatches - before.backward_dispatches;
        if (group_state != kImaginedGroupState ||
            !std::all_of(tail_states.begin(), tail_states.end(), [](uint32_t state) { return state == UINT32_MAX; }) ||
            !submissions.count ||
            after.fence_waits_total - before.fence_waits_total + append_already_signaled != submissions.count ||
            trainer.get_map_generation() != generation + 2 || trainer.get_next_splat_uid() != next_uid + rows ||
            map.num_splats != live || resident_uids.size() != live ||
            trainer.num_train() != slots || session->optimizer.committed_step != input->expected_optimizer_step ||
            forward || backward)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        const auto last_uid = next_uid + rows - 1;
        admitted.push_back({next_uid, last_uid});
        std::copy_n(resident_uids.begin() + old_count, rows, uids);
        *out = {generation, generation + 2, live, next_uid, last_uid, submissions.count,
                forward, backward, session->optimizer.committed_step, group};
        finishSpeculativeWork(*session);
        return VKSPLAT_SESSION_OK;
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_CAPACITY_EXCEEDED);
    }
}

VkSplatSessionStatus vksplat_session_read_c7b_opacity_v1(
    VkSplatSession* session, const VkSplatC7bTargetV1* input, VkSplatC7bOpacityReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !validC7bTarget(*input))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    C7bReceipt result;
    const auto status = settleC7b(*session, *input, std::nullopt, result);
    if (status == VKSPLAT_SESSION_OK)
        *out = {result.map_generation, input->uid, result.verification_submissions,
                input->expected_optimizer_step, input->expected_group, *result.opacity_bits, 0};
    return status;
}

VkSplatSessionStatus vksplat_session_apply_c7b_v1(
    VkSplatSession* session, const VkSplatC7bEditV1* input, VkSplatC7bEditReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !validC7bTarget(input->target) || input->reserved || !reachesC7bFloor(input->expected_opacity_bits))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    auto& suppressed = session->suppressed_speculative_uids;
    if (std::binary_search(suppressed.begin(), suppressed.end(), input->target.uid)) {
        const auto status = speculativeBoundary(*session, input->target.expected_generation,
                                               input->target.expected_optimizer_step);
        return status == VKSPLAT_SESSION_OK ? VKSPLAT_SESSION_BAD_STATE : status;
    }
    try {
        if (suppressed.size() == suppressed.capacity())
            suppressed.reserve(2 * suppressed.size() + 1);
    } catch (const std::bad_alloc&) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    }
    C7bReceipt result;
    const auto status = settleC7b(*session, input->target, input->expected_opacity_bits, result);
    if (status == VKSPLAT_SESSION_OK) {
        suppressed.insert(std::lower_bound(suppressed.begin(), suppressed.end(), input->target.uid),
                          input->target.uid);
        *out = {result.map_generation, input->target.uid, result.verification_submissions + result.queue_submissions,
                result.queue_submissions, 0, result.backward_dispatches, input->target.expected_optimizer_step,
                input->target.expected_group, result.opacity_before_bits, *result.opacity_bits,
                result.adam_m_after_bits, result.adam_v_after_bits};
    }
    return status;
}

namespace {
bool validUidPermission(const VkSplatUidPermissionRowV1& row) {
    return row.uid && row.expected_group >= kFirstSpeculativeGroup && !row.reserved &&
        (row.expected_state == kLegacySplatState || row.expected_state == 0 ||
         row.expected_state == kMetricVerifiedSplatState) &&
        !(row.expected_mask & ~TrainerConfig::PG_PARAM_ALL) &&
        row.new_state == kMetricVerifiedSplatState && row.new_mask &&
        !(row.new_mask & ~kVerifiedAppearanceMask);
}

bool matchesUidPermissions(const std::vector<VulkanGSTrainer::GeometryPermission>& device,
                           const VkSplatUidPermissionBatchV1& batch, bool after) {
    for (size_t i = 0; i < device.size(); ++i) {
        const auto& row = batch.rows[i];
        if (device[i].group_id != row.expected_group || device[i].group_state != kImaginedGroupState ||
            device[i].splat_state != (after ? row.new_state : row.expected_state) ||
            device[i].param_mask != (after ? row.new_mask : row.expected_mask))
            return false;
    }
    return true;
}
}  // namespace

VkSplatSessionStatus vksplat_session_set_uid_permissions_v1(
    VkSplatSession* session, const VkSplatUidPermissionBatchV1* input, VkSplatUidPermissionReceiptV1* out
) {
    if (!session || !aligned(input) || !aligned(out) || !input->expected_generation ||
        input->row_count > kMaxMeasuredAppendRows ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const bool activate_only = input->row_count == 0;
    if (activate_only ? input->rows != nullptr :
        !aligned(input->rows) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out)),
                                 spanOf(input->rows, input->row_count * sizeof(*input->rows))}) ||
        !std::all_of(input->rows, input->rows + input->row_count, validUidPermission))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    const auto generation = input->expected_generation;
    const auto cursor = input->expected_optimizer_step;
    try {
        std::vector<uint64_t> uids;
        uids.reserve(input->row_count);
        for (size_t i = 0; i < input->row_count; ++i)
            uids.push_back(input->rows[i].uid);
        auto unique = uids;
        std::sort(unique.begin(), unique.end());
        if (std::adjacent_find(unique.begin(), unique.end()) != unique.end())
            return VKSPLAT_SESSION_INVALID_ARGUMENT;

        const auto status = speculativeBoundary(*session, generation, cursor);
        if (status != VKSPLAT_SESSION_OK)
            return status;
        if (generation == UINT64_MAX)
            return VKSPLAT_SESSION_CAPACITY_EXCEEDED;

        auto& trainer = session->training.trainer;
        auto& map = session->training.buffers;
        const auto live = map.num_splats;
        const auto& resident_uids = trainer.get_splat_uids();
        const auto& groups = trainer.get_splat_group_ids();
        const auto& states = trainer.get_splat_states_host();
        const auto& masks = trainer.get_per_gaussian_param_masks_host();
        const auto mask_count = trainer.get_per_gaussian_param_mask_count();
        if (!live || session->speculative_groups.empty() || (activate_only && mask_count) ||
            input->row_count > live || resident_uids.size() != live || groups.size() != live ||
            states.size() > live || masks.size() != mask_count || (mask_count && mask_count != live))
            return VKSPLAT_SESSION_BAD_STATE;

        std::vector<uint32_t> next_states, next_masks;
        next_states.reserve(input->row_count);
        next_masks.reserve(input->row_count);
        const auto row_for_uid = [&](uint64_t uid) {
            const auto row = std::lower_bound(resident_uids.begin(), resident_uids.end(), uid);
            return static_cast<size_t>(row - resident_uids.begin());
        };
        const auto& suppressed = session->suppressed_speculative_uids;
        for (size_t i = 0; i < input->row_count; ++i) {
            const auto& row = input->rows[i];
            if (!ownsSpeculativeUid(*session, {generation, row.uid, cursor, row.expected_group}) ||
                std::binary_search(suppressed.begin(), suppressed.end(), row.uid))
                return VKSPLAT_SESSION_BAD_STATE;
            const auto index = row_for_uid(row.uid);
            if (index >= live || resident_uids[index] != row.uid || groups[index] != row.expected_group ||
                (index < states.size() ? states[index] : kLegacySplatState) != row.expected_state ||
                (mask_count ? masks[index] : TrainerConfig::PG_PARAM_ALL) != row.expected_mask)
                return VKSPLAT_SESSION_BAD_STATE;
            next_states.push_back(row.new_state);
            next_masks.push_back(row.new_mask);
        }

        if (activate_only) {
            for (size_t i = 0; i < live; ++i) {
                if (groups[i] < kFirstSpeculativeGroup)
                    continue;
                if (!ownsSpeculativeUid(*session, {generation, resident_uids[i], cursor, groups[i]}) ||
                    (i < states.size() && states[i] != kLegacySplatState))
                    return VKSPLAT_SESSION_BAD_STATE;
                uids.push_back(resident_uids[i]);
            }
            if (uids.empty())
                return VKSPLAT_SESSION_BAD_STATE;
            next_states.assign(uids.size(), kUnverifiedSplatState);
            next_masks.assign(uids.size(), 0);
        }

        std::vector<uint32_t> initial_masks;
        if (!mask_count) {
            initial_masks.reserve(live);
            for (const auto group : groups)
                initial_masks.push_back(group == kMeasuredResidualGroup ? TrainerConfig::PG_PARAM_ALL : 0);
        }
        const auto next_uid = trainer.get_next_splat_uid();
        const auto slots = trainer.num_train();
        const auto before = PerfTimer::work_counters;
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto preimage = trainer.read_checked_geometry_permissions(map, uids.data(), uids.size(), true);
        const auto matches_activation = [&](const auto& device, bool after) {
            for (size_t i = 0; i < device.size(); ++i) {
                const auto& row = device[i];
                if (row.group_id != groups[row_for_uid(uids[i])] ||
                    row.group_state != kImaginedGroupState ||
                    row.splat_state != (after ? kUnverifiedSplatState : kLegacySplatState) ||
                    row.param_mask != (after ? 0u : TrainerConfig::PG_PARAM_ALL))
                    return false;
            }
            return true;
        };
        if (activate_only ? !matches_activation(preimage, false) : !matchesUidPermissions(preimage, *input, false))
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        if (!initial_masks.empty())
            trainer.set_per_gaussian_param_masks(initial_masks.data(), initial_masks.size());
        if (trainer.set_splat_states_and_param_masks_by_uid(map, uids.data(), next_states.data(), next_masks.data(),
                uids.size(), generation) != uids.size() || trainer.get_map_generation() != generation + 1)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        const auto committed = trainer.read_checked_geometry_permissions(map, uids.data(), uids.size());
        const auto& after = PerfTimer::work_counters;
        if ((activate_only ? !matches_activation(committed, true) : !matchesUidPermissions(committed, *input, true)) ||
            trainer.get_next_splat_uid() != next_uid ||
            map.num_splats != live || trainer.num_train() != slots || session->optimizer.committed_step != cursor ||
            submissions.count <= 2 || after.fence_waits_total - before.fence_waits_total != submissions.count ||
            before.forward_passes != after.forward_passes || before.backward_dispatches != after.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        finishSpeculativeWork(*session);
        *out = {generation, generation + 1, submissions.count, cursor, input->row_count};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

namespace {
static_assert(sizeof(VkSplatAdcStepConfigV1) == 40);
static_assert(sizeof(VkSplatAdcStepReceiptV1) == 64);

bool validAdcConfig(const VkSplatAdcStepConfigV1& config) {
    return config.expected_map_generation && !(config.flags & ~VKSPLAT_ADC_ENABLE_ALL) &&
        std::isfinite(config.split_grad_thresh) && config.split_grad_thresh >= 0.0f &&
        std::isfinite(config.split_scale_thresh) && config.split_scale_thresh >= 0.0f &&
        std::isfinite(config.prune_opacity_thresh) && config.prune_opacity_thresh >= 0.0f &&
        config.prune_opacity_thresh <= 1.0f && std::isfinite(config.max_scale_normalized) &&
        config.max_scale_normalized > 0.0f && std::isfinite(config.max_rod_ratio) && config.max_rod_ratio >= 1.0f;
}

struct AdcPlan {
    std::vector<uint32_t> keep;
    std::vector<uint32_t> split;
    std::vector<VulkanGSTrainer::AdcScaleEdit> clamp;
};

AdcPlan planMeasuredAdc(VkSplatSession& session, const VkSplatAdcStepConfigV1& config) {
    auto& trainer = session.training.trainer;
    const auto& map = session.training.buffers;
    const auto& groups = trainer.get_splat_group_ids();
    const auto live = map.num_splats;
    std::vector<std::array<float, 4>> scales_opacity(live);
    using Source = VulkanGSPipeline::DeviceReadbackSource;
    trainer.downloadDeviceSlice(map.scales_opacs.deviceBuffer, 0, scales_opacity.data(),
                                live * sizeof(scales_opacity[0]), Source::TransferAndComputeWrite);
    std::vector<std::array<float, 2>> gradients;
    const bool split_enabled = config.flags & VKSPLAT_ADC_ENABLE_SPLIT;
    const bool fresh_gradient = session.adc_gradients_valid &&
        session.optimizer.last_optimized_generation == config.expected_map_generation;
    if (split_enabled && config.max_splits && fresh_gradient) {
        gradients.resize(live);
        trainer.downloadDeviceSlice(map.v_xy_vs.deviceBuffer, 0, gradients.data(),
                                    live * sizeof(gradients[0]), Source::TransferAndComputeWrite);
    }
    const auto& uniforms = session.training.uniforms;
    const bool prune_enabled = config.flags & VKSPLAT_ADC_ENABLE_PRUNE;
    const bool clamp_enabled = config.flags & VKSPLAT_ADC_ENABLE_ROD_CLAMP;
    auto measured = std::count(groups.begin(), groups.end(), kMeasuredResidualGroup);

    AdcPlan plan;
    plan.keep.reserve(live);
    for (size_t row = 0; row < live; ++row) {
        if (groups[row] != kMeasuredResidualGroup) {
            plan.keep.push_back(static_cast<uint32_t>(row));
            continue;
        }
        const auto& [x, y, z, opacity] = scales_opacity[row];
        if (!std::isfinite(opacity))
            throw std::runtime_error("Measured ADC received nonfinite opacity");
        if (prune_enabled && opacity < config.prune_opacity_thresh && measured > 1) {
            --measured;
            continue;
        }

        const std::array<float, 3> original{x, y, z};
        if (!std::all_of(original.begin(), original.end(), [](float v) { return std::isfinite(v) && v > 0.0f; }))
            throw std::runtime_error("Measured ADC received invalid linear scales");
        auto scales = original;
        if (clamp_enabled) {
            for (float& scale : scales)
                scale = std::min(scale, config.max_scale_normalized);
            std::array<size_t, 3> order{0, 1, 2};
            std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return scales[i] < scales[j]; });
            scales[order[2]] = std::min(scales[order[2]], config.max_rod_ratio * scales[order[1]]);
            if (scales != original)
                plan.clamp.push_back({static_cast<uint32_t>(row), scales});
        }
        if (!gradients.empty() && plan.split.size() < config.max_splits &&
            *std::max_element(original.begin(), original.end()) > config.split_scale_thresh) {
            const auto [gx, gy] = gradients[row];
            const float gradient = 0.5f * std::hypot(gx * uniforms.image_width, gy * uniforms.image_height);
            if (std::isfinite(gradient) && gradient > config.split_grad_thresh)
                plan.split.push_back(static_cast<uint32_t>(plan.keep.size()));
        }
        plan.keep.push_back(static_cast<uint32_t>(row));
    }
    const auto max_children = std::min(kMaxMeasuredAppendRows - plan.keep.size(),
                                      UINT64_MAX - trainer.get_next_splat_uid());
    if (plan.split.size() > max_children)
        plan.split.resize(max_children);
    return plan;
}
}  // namespace

VkSplatSessionStatus vksplat_session_adc_step_v1(
    VkSplatSession* session, const VkSplatAdcStepConfigV1* config, VkSplatAdcStepReceiptV1* out
) {
    if (!session || !aligned(config) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(config, sizeof(*config)), spanOf(out, sizeof(*out))}) ||
        !validAdcConfig(*config))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto generation = config->expected_map_generation;
    const auto cursor = session->optimizer.committed_step;
    const auto status = speculativeBoundary(*session, generation, cursor);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& masks = trainer.get_per_gaussian_param_masks_host();
    const auto& states = trainer.get_splat_states();
    if (!cursor || !live || live > kMaxMeasuredAppendRows || generation == UINT64_MAX ||
        trainer.get_num_anchored_splats() || groups.size() != live || uids.size() != live ||
        !std::is_sorted(uids.begin(), uids.end()) || std::adjacent_find(uids.begin(), uids.end()) != uids.end() ||
        (!masks.empty() && masks.size() != live) || trainer.get_per_gaussian_param_mask_count() != masks.size() ||
        (!states.empty() && states.size() != live))
        return VKSPLAT_SESSION_BAD_STATE;
    if (session->speculative_groups.empty()
            ? !isMeasuredOptimizerMap(groups, session->muted_seed_splats, live)
            : !matchesSpeculativeRows(*session, uids, groups))
        return VKSPLAT_SESSION_BAD_STATE;
    if (map.group_state.size() <= static_cast<size_t>(kMeasuredResidualGroup) ||
        map.group_state[kMeasuredResidualGroup] != 0u)
        return VKSPLAT_SESSION_BAD_STATE;
    for (size_t row = session->muted_seed_splats; row < live; ++row) {
        if (groups[row] == kMeasuredResidualGroup &&
            ((!masks.empty() && masks[row] != TrainerConfig::PG_PARAM_ALL) ||
             (!states.empty() && states[row] != kLegacySplatState && states[row] != session->measured_splat_state)))
            return VKSPLAT_SESSION_BAD_STATE;
    }

    try {
        const auto before = PerfTimer::work_counters;
        const auto next_uid = trainer.get_next_splat_uid();
        const auto slots = trainer.num_train();
        const auto prior_count = std::count_if(groups.begin(), groups.end(),
            [](int32_t group) { return group >= kFirstSpeculativeGroup; });
        beginSpeculativeWork(*session);
        const auto plan = planMeasuredAdc(*session, *config);
        const auto pruned = live - plan.keep.size();
        const bool changed = pruned || !plan.split.empty() || !plan.clamp.empty();
        const auto expected_generation = generation + changed;
        const auto expected_live = plan.keep.size() + plan.split.size();

        std::vector<uint64_t> expected_uids;
        expected_uids.reserve(expected_live);
        for (const auto row : plan.keep)
            expected_uids.push_back(uids[row]);
        for (size_t i = 0; i < plan.split.size(); ++i)
            expected_uids.push_back(next_uid + i);

        trainer.applyMeasuredAdc(map, kMeasuredResidualGroup, plan.keep, plan.split, plan.clamp);
        const auto& after = PerfTimer::work_counters;
        if (trainer.get_map_generation() != expected_generation || map.num_splats != expected_live ||
            trainer.get_next_splat_uid() != next_uid + plan.split.size() || uids != expected_uids ||
            trainer.num_train() != slots || session->optimizer.committed_step != cursor ||
            before.forward_passes != after.forward_passes || before.backward_dispatches != after.backward_dispatches ||
            (!session->speculative_groups.empty() && !matchesSpeculativeRows(*session, uids, groups)))
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        std::vector<VkSplatSplitLineagePairV1> split_lineage;
        split_lineage.reserve(plan.split.size());
        for (size_t i = 0; i < plan.split.size(); ++i) {
            const uint64_t parent_uid = expected_uids[plan.split[i]];
            const uint64_t child_uid = next_uid + i;
            split_lineage.push_back({child_uid, parent_uid});
        }

        finishSpeculativeWork(*session);
        session->last_adc_lineage_generation = expected_generation;
        session->last_adc_split_lineage = std::move(split_lineage);
        *out = {generation, expected_generation, live, expected_live, plan.split.size(), pruned,
                plan.clamp.size(), static_cast<uint64_t>(prior_count)};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

VkSplatSessionStatus vksplat_session_commit_prior_opacity_v1(
    VkSplatSession *session, const VkSplatCommitOpacityBatchV1 *input,
    VkSplatCommitOpacityReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !input->expected_generation || (input->row_count > 0 && !aligned(input->rows)))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (input->row_count > kMaxMeasuredAppendRows)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (input->row_count > 0) {
        const auto rows_span = spanOf(input->rows, static_cast<size_t>(input->row_count) * sizeof(VkSplatCommitOpacityRowV1));
        if (!distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out)), rows_span}))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }

    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    if (input->row_count == 0) {
        *out = {input->expected_generation, input->expected_optimizer_step, 0, 0};
        return VKSPLAT_SESSION_OK;
    }

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& states = trainer.get_splat_states();
    if (uids.size() != map.num_splats || groups.size() != map.num_splats || states.size() > map.num_splats)
        return VKSPLAT_SESSION_BAD_STATE;

    constexpr float kMaxCommitOpacity = 0.94f;
    constexpr uint32_t kBaseStateMask = 0xFFFFu;
    constexpr uint32_t kFrozenInvisibleMask = 0x00040000u;
    std::vector<VulkanGSTrainer::PriorOpacityEdit> edits;
    std::vector<uint64_t> seen_uids;
    edits.reserve(static_cast<size_t>(input->row_count));
    seen_uids.reserve(static_cast<size_t>(input->row_count));
    for (uint64_t i = 0; i < input->row_count; ++i) {
        const auto& row = input->rows[i];
        float target_op = 0.0f;
        std::memcpy(&target_op, &row.target_opacity_bits, sizeof(target_op));
        if (!row.uid || row.expected_group < kFirstSpeculativeGroup ||
            !std::isfinite(target_op) || target_op <= kC7bFloorOpacity ||
            target_op > kMaxCommitOpacity || !reachesC7bFloor(row.target_opacity_bits))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        VkSplatC7bTargetV1 target{};
        target.expected_generation = input->expected_generation;
        target.expected_optimizer_step = input->expected_optimizer_step;
        target.uid = row.uid;
        target.expected_group = row.expected_group;
        if (!ownsSpeculativeUid(*session, target) ||
            std::binary_search(session->suppressed_speculative_uids.begin(),
                               session->suppressed_speculative_uids.end(), row.uid))
            return VKSPLAT_SESSION_BAD_STATE;
        const auto it = std::lower_bound(uids.begin(), uids.end(), row.uid);
        if (it == uids.end() || *it != row.uid)
            return VKSPLAT_SESSION_BAD_STATE;
        const size_t idx = static_cast<size_t>(it - uids.begin());
        if (groups[idx] != row.expected_group)
            return VKSPLAT_SESSION_BAD_STATE;
        // Require metric-verified state (3) and not frozen-invisible/retracted (matches C7b).
        const uint32_t raw_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
        const uint32_t base_state = raw_state & kBaseStateMask;
        if (raw_state == kLegacySplatState || base_state != kMetricVerifiedSplatState ||
            (raw_state & kFrozenInvisibleMask) != 0u)
            return VKSPLAT_SESSION_BAD_STATE;
        seen_uids.push_back(row.uid);
        edits.push_back({static_cast<uint32_t>(idx), target_op});
    }
    std::sort(seen_uids.begin(), seen_uids.end());
    if (std::adjacent_find(seen_uids.begin(), seen_uids.end()) != seen_uids.end())
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    std::sort(edits.begin(), edits.end(),
              [](const auto& a, const auto& b) { return a.row < b.row; });

    try {
        const auto before = PerfTimer::work_counters;
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const bool verified = trainer.applyPriorOpacityEdits(map, edits);
        const auto& after = PerfTimer::work_counters;
        if (!verified || submissions.count < 2 ||
            trainer.get_map_generation() != input->expected_generation ||
            session->optimizer.committed_step != input->expected_optimizer_step ||
            after.forward_passes != before.forward_passes ||
            after.backward_dispatches != before.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        finishSpeculativeWork(*session);
        *out = {input->expected_generation, input->expected_optimizer_step,
                static_cast<uint64_t>(edits.size()), submissions.count};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

VkSplatSessionStatus vksplat_session_compact_faded_priors_v1(
    VkSplatSession *session, const VkSplatCompactPriorsInputV1 *input,
    VkSplatCompactPriorsReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !input->expected_generation)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& states = trainer.get_splat_states();
    if (!live || live > kMaxMeasuredAppendRows || input->expected_generation == UINT64_MAX ||
        trainer.get_num_anchored_splats() || uids.size() != live || groups.size() != live ||
        !std::is_sorted(uids.begin(), uids.end()) ||
        std::adjacent_find(uids.begin(), uids.end()) != uids.end())
        return VKSPLAT_SESSION_BAD_STATE;
    if (session->speculative_groups.empty()) {
        *out = {input->expected_generation, input->expected_generation, live, live, 0};
        return VKSPLAT_SESSION_OK;
    }
    if (!matchesSpeculativeRows(*session, uids, groups))
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        // Check actual on-device opacity in one sparse batched download for speculative rows only:
        // compact only priors whose device opacity <= 2x C7b floor, including
        // suppressed priors and optimizer-faded verified priors; skip any row
        // whose opacity the optimizer raised above the threshold.
        constexpr float kFadedOpacityThreshold = 2.0f * kC7bFloorOpacity;
        constexpr uint32_t kBaseStateMask = 0xFFFFu;
        std::vector<size_t> spec_rows;
        spec_rows.reserve(live / 4u + 64u);
        for (size_t row = 0; row < live; ++row) {
            if (groups[row] >= kFirstSpeculativeGroup)
                spec_rows.push_back(row);
        }
        const std::vector<uint32_t> spec_opac_bits = trainer.readLiveOpacityBitsSparse(map, spec_rows);
        if (spec_opac_bits.size() != spec_rows.size())
            return VKSPLAT_SESSION_BAD_STATE;

        std::vector<uint32_t> keep;
        std::vector<uint64_t> newly_compacted;
        keep.reserve(live);
        size_t spec_cursor = 0u;
        for (size_t row = 0; row < live; ++row) {
            bool compact_row = false;
            if (spec_cursor < spec_rows.size() && spec_rows[spec_cursor] == row) {
                float op = 0.0f;
                std::memcpy(&op, &spec_opac_bits[spec_cursor], sizeof(op));
                ++spec_cursor;
                if (std::isfinite(op) && op <= kFadedOpacityThreshold) {
                    const bool is_suppressed = std::binary_search(
                        session->suppressed_speculative_uids.begin(),
                        session->suppressed_speculative_uids.end(), uids[row]);
                    const bool is_verified_faded =
                        row < states.size() && states[row] != kLegacySplatState &&
                        (states[row] & kBaseStateMask) == kMetricVerifiedSplatState;
                    compact_row = is_suppressed || is_verified_faded;
                }
            }
            if (compact_row) {
                newly_compacted.push_back(uids[row]);
            } else {
                keep.push_back(static_cast<uint32_t>(row));
            }
        }
        if (newly_compacted.empty()) {
            *out = {input->expected_generation, input->expected_generation, live, live, 0};
            return VKSPLAT_SESSION_OK;
        }
        // Reserve host tracking storage before starting GPU compaction (Item 9).
        session->compacted_prior_uids.reserve(
            session->compacted_prior_uids.size() + newly_compacted.size());

        const auto before = PerfTimer::work_counters;
        const auto next_uid = trainer.get_next_splat_uid();
        const auto slots = trainer.num_train();
        const auto expected_generation = input->expected_generation + 1;
        const auto expected_live = keep.size();
        beginSpeculativeWork(*session);
        trainer.compactFadedPriors(map, keep);

        session->compacted_prior_uids.insert(session->compacted_prior_uids.end(),
                                             newly_compacted.begin(), newly_compacted.end());
        std::sort(session->compacted_prior_uids.begin(), session->compacted_prior_uids.end());
        session->suppressed_speculative_uids.erase(
            std::remove_if(session->suppressed_speculative_uids.begin(),
                           session->suppressed_speculative_uids.end(),
                           [&](uint64_t uid) {
                               return std::binary_search(newly_compacted.begin(),
                                                         newly_compacted.end(), uid);
                           }),
            session->suppressed_speculative_uids.end());
        session->geo_refined_prior_uids.erase(
            std::remove_if(session->geo_refined_prior_uids.begin(),
                           session->geo_refined_prior_uids.end(),
                           [&](uint64_t uid) {
                               return std::binary_search(newly_compacted.begin(),
                                                         newly_compacted.end(), uid);
                           }),
            session->geo_refined_prior_uids.end());
        for (uint64_t uid : newly_compacted)
            session->geo_refined_anchors.erase(uid);

        const auto& after = PerfTimer::work_counters;
        if (trainer.get_map_generation() != expected_generation || map.num_splats != expected_live ||
            trainer.get_next_splat_uid() != next_uid || trainer.num_train() != slots ||
            session->optimizer.committed_step != input->expected_optimizer_step ||
            before.forward_passes != after.forward_passes ||
            before.backward_dispatches != after.backward_dispatches ||
            !matchesSpeculativeRows(*session, uids, groups))
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        finishSpeculativeWork(*session);
        *out = {input->expected_generation, expected_generation, live, expected_live,
                static_cast<uint64_t>(newly_compacted.size())};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

static_assert(sizeof(VkSplatRefinePriorMaskRowV1) == 16);
static_assert(sizeof(VkSplatRefinePriorMaskBatchV1) == 32);
static_assert(sizeof(VkSplatRefinePriorMaskReceiptV1) == 40);

VkSplatSessionStatus vksplat_session_set_committed_prior_refine_mask_v1(
    VkSplatSession *session, const VkSplatRefinePriorMaskBatchV1 *input,
    VkSplatRefinePriorMaskReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !input->expected_generation || !input->row_count || input->row_count > kMaxMeasuredAppendRows ||
        !aligned(input->rows))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const size_t rows_bytes = static_cast<size_t>(input->row_count) * sizeof(VkSplatRefinePriorMaskRowV1);
    if (!distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out)),
                                  spanOf(input->rows, rows_bytes)}))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    if (input->expected_generation == UINT64_MAX)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& states = trainer.get_splat_states();
    if (!live || session->speculative_groups.empty() || uids.size() != live || groups.size() != live ||
        states.size() > live || trainer.get_per_gaussian_param_mask_count() != live)
        return VKSPLAT_SESSION_BAD_STATE;

    constexpr uint32_t kBaseStateMask = 0xFFFFu;
    constexpr uint32_t kFrozenInvisibleMask = 0x00040000u;
    // Restrict refine mask to 0x37 (NO opacity bit 0x08 so committed opacity cannot drift past C7b ceiling).
    constexpr uint32_t kRefinePriorMaskMax = TrainerConfig::PG_PARAM_POS |
        TrainerConfig::PG_PARAM_SCALE | TrainerConfig::PG_PARAM_ROT |
        TrainerConfig::PG_PARAM_SH_DC | TrainerConfig::PG_PARAM_SH_REST;
    struct Entry {
        uint64_t uid;
        size_t row_idx;
        int32_t group;
        uint32_t state;
        uint32_t mask;
    };
    std::vector<Entry> entries;
    entries.reserve(static_cast<size_t>(input->row_count));
    for (uint64_t i = 0; i < input->row_count; ++i) {
        const auto& row = input->rows[i];
        if (!row.uid || row.expected_group < kFirstSpeculativeGroup ||
            !row.new_mask || (row.new_mask & ~kRefinePriorMaskMax) != 0u)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        VkSplatC7bTargetV1 target{};
        target.expected_generation = input->expected_generation;
        target.expected_optimizer_step = input->expected_optimizer_step;
        target.uid = row.uid;
        target.expected_group = row.expected_group;
        if (!ownsSpeculativeUid(*session, target) ||
            std::binary_search(session->suppressed_speculative_uids.begin(),
                               session->suppressed_speculative_uids.end(), row.uid))
            return VKSPLAT_SESSION_BAD_STATE;
        const auto it = std::lower_bound(uids.begin(), uids.end(), row.uid);
        if (it == uids.end() || *it != row.uid)
            return VKSPLAT_SESSION_BAD_STATE;
        const size_t idx = static_cast<size_t>(it - uids.begin());
        if (groups[idx] != row.expected_group)
            return VKSPLAT_SESSION_BAD_STATE;
        const uint32_t raw_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
        const uint32_t base_state = raw_state & kBaseStateMask;
        if (raw_state == kLegacySplatState || base_state != kMetricVerifiedSplatState ||
            (raw_state & kFrozenInvisibleMask) != 0u)
            return VKSPLAT_SESSION_BAD_STATE;
        entries.push_back({row.uid, idx, row.expected_group, raw_state, row.new_mask});
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.uid < b.uid; });
    for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i].uid == entries[i - 1].uid)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }

    std::vector<uint64_t> uid_vec;
    std::vector<uint32_t> state_vec, mask_vec;
    std::vector<VulkanGSTrainer::PriorGeoMomentZero> moment_zeros;
    uid_vec.reserve(entries.size());
    state_vec.reserve(entries.size());
    mask_vec.reserve(entries.size());
    moment_zeros.reserve(entries.size());
    for (const auto& e : entries) {
        uid_vec.push_back(e.uid);
        state_vec.push_back(e.state);
        mask_vec.push_back(e.mask);
        if (e.mask & (TrainerConfig::PG_PARAM_POS | TrainerConfig::PG_PARAM_SCALE | TrainerConfig::PG_PARAM_ROT))
            moment_zeros.push_back({static_cast<uint32_t>(e.row_idx), e.mask});
    }

    try {
        session->geo_refined_prior_uids.reserve(
            session->geo_refined_prior_uids.size() + uid_vec.size());
        const auto next_uid = trainer.get_next_splat_uid();
        const auto slots = trainer.num_train();
        const auto before = PerfTimer::work_counters;
        const auto expected_after = input->expected_generation + 1;
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        // Capture trust-region anchors for any UID not yet anchored (one sparse ShadowTransfer).
        std::vector<size_t> anchor_rows;
        std::vector<uint64_t> anchor_uids;
        for (const auto& e : entries) {
            if (session->geo_refined_anchors.find(e.uid) == session->geo_refined_anchors.end()) {
                anchor_rows.push_back(e.row_idx);
                anchor_uids.push_back(e.uid);
            }
        }
        std::vector<float> anchor_xyz, anchor_so, anchor_rot;
        if (!anchor_rows.empty())
            trainer.readLivePosesSparse(map, anchor_rows, anchor_xyz, anchor_so, anchor_rot);
        if (trainer.set_splat_states_and_param_masks_by_uid(
                map, uid_vec.data(), state_vec.data(), mask_vec.data(),
                uid_vec.size(), input->expected_generation) != uid_vec.size() ||
            trainer.get_map_generation() != expected_after)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        trainer.zeroPriorGeoMoments(map, moment_zeros);
        const auto committed = trainer.read_checked_geometry_permissions(
            map, uid_vec.data(), uid_vec.size());
        if (committed.size() != entries.size())
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (committed[i].group_id != entries[i].group ||
                committed[i].splat_state != entries[i].state ||
                committed[i].param_mask != entries[i].mask)
                return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        }
        const auto& after = PerfTimer::work_counters;
        if (submissions.count < 2 || trainer.get_next_splat_uid() != next_uid ||
            map.num_splats != live || trainer.num_train() != slots ||
            session->optimizer.committed_step != input->expected_optimizer_step ||
            after.forward_passes != before.forward_passes ||
            after.backward_dispatches != before.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        for (size_t ai = 0; ai < anchor_uids.size(); ++ai) {
            VkSplatSession::GeoRefinedAnchor a{};
            std::memcpy(a.xyz, &anchor_xyz[ai * 3], 3 * sizeof(float));
            std::memcpy(a.scales, &anchor_so[ai * 4], 3 * sizeof(float));
            session->geo_refined_anchors.emplace(anchor_uids[ai], a);
        }
        session->geo_refined_prior_uids.insert(
            session->geo_refined_prior_uids.end(), uid_vec.begin(), uid_vec.end());
        std::sort(session->geo_refined_prior_uids.begin(), session->geo_refined_prior_uids.end());
        session->geo_refined_prior_uids.erase(
            std::unique(session->geo_refined_prior_uids.begin(), session->geo_refined_prior_uids.end()),
            session->geo_refined_prior_uids.end());

        finishSpeculativeWork(*session);
        *out = {input->expected_generation, expected_after, input->expected_optimizer_step,
                static_cast<uint64_t>(entries.size()), submissions.count};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

static_assert(sizeof(VkSplatPriorPoseSyncRowV1) == 56);
static_assert(sizeof(VkSplatPriorPoseSyncBatchV1) == 40);
static_assert(sizeof(VkSplatPriorPoseSyncReceiptV1) == 40);

VkSplatSessionStatus vksplat_session_sync_and_clamp_refined_priors_v1(
    VkSplatSession *session, VkSplatPriorPoseSyncBatchV1 *input,
    VkSplatPriorPoseSyncReceiptV1 *out
) {
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !input->expected_generation || !std::isfinite(input->max_drift_normalized) ||
        !std::isfinite(input->max_scale_ratio) || input->row_count > kMaxMeasuredAppendRows)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (input->row_count > 0) {
        if (!aligned(input->rows))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        const size_t rows_bytes = static_cast<size_t>(input->row_count) * sizeof(VkSplatPriorPoseSyncRowV1);
        if (!distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out)),
                                      spanOf(input->rows, rows_bytes)}))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    if (input->row_count == 0) {
        *out = {input->expected_generation, input->expected_optimizer_step, 0, 0, 0};
        return VKSPLAT_SESSION_OK;
    }

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    if (!live || uids.size() != live)
        return VKSPLAT_SESSION_BAD_STATE;

    std::vector<size_t> row_indices;
    row_indices.reserve(static_cast<size_t>(input->row_count));
    for (uint64_t i = 0; i < input->row_count; ++i) {
        const uint64_t uid = input->rows[i].uid;
        if (!uid || !std::binary_search(session->geo_refined_prior_uids.begin(),
                                        session->geo_refined_prior_uids.end(), uid))
            return VKSPLAT_SESSION_BAD_STATE;
        const auto it = std::lower_bound(uids.begin(), uids.end(), uid);
        if (it == uids.end() || *it != uid)
            return VKSPLAT_SESSION_BAD_STATE;
        row_indices.push_back(static_cast<size_t>(it - uids.begin()));
    }

    try {
        const auto before = PerfTimer::work_counters;
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        std::vector<float> xyz, scales_opacs, rotations;
        trainer.readLivePosesSparse(map, row_indices, xyz, scales_opacs, rotations);

        std::vector<VulkanGSTrainer::PriorPoseClampEdit> clamp_edits;
        uint64_t clamped_count = 0;
        const bool do_pos_clamp = input->max_drift_normalized > 0.0f;
        const bool do_scale_clamp = input->max_scale_ratio > 1.0f;

        for (uint64_t i = 0; i < input->row_count; ++i) {
            const size_t r = row_indices[i];
            auto& out_row = input->rows[i];
            float p[3] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
            float s[3] = {scales_opacs[4 * i], scales_opacs[4 * i + 1], scales_opacs[4 * i + 2]};
            uint32_t cflags = 0;
            const auto ait = session->geo_refined_anchors.find(out_row.uid);
            if (ait != session->geo_refined_anchors.end()) {
                const auto& anchor = ait->second;
                if (do_pos_clamp) {
                    const float dx = p[0] - anchor.xyz[0];
                    const float dy = p[1] - anchor.xyz[1];
                    const float dz = p[2] - anchor.xyz[2];
                    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (dist > input->max_drift_normalized && dist > 1e-9f) {
                        const float k = input->max_drift_normalized / dist;
                        p[0] = anchor.xyz[0] + dx * k;
                        p[1] = anchor.xyz[1] + dy * k;
                        p[2] = anchor.xyz[2] + dz * k;
                        cflags |= 1u;
                    }
                }
                if (do_scale_clamp) {
                    const float inv_r = 1.0f / input->max_scale_ratio;
                    for (int c = 0; c < 3; ++c) {
                        const float lo = anchor.scales[c] * inv_r;
                        const float hi = anchor.scales[c] * input->max_scale_ratio;
                        if (s[c] < lo) {
                            s[c] = lo;
                            cflags |= 2u;
                        } else if (s[c] > hi) {
                            s[c] = hi;
                            cflags |= 2u;
                        }
                    }
                }
            }
            if (cflags != 0u) {
                ++clamped_count;
                VulkanGSTrainer::PriorPoseClampEdit ce{};
                ce.row = static_cast<uint32_t>(r);
                ce.clamp_pos = (cflags & 1u) != 0u;
                ce.clamp_scale = (cflags & 2u) != 0u;
                std::memcpy(ce.xyz, p, sizeof(p));
                std::memcpy(ce.scale, s, sizeof(s));
                clamp_edits.push_back(ce);
            }
            std::memcpy(out_row.xyz_normalized, p, sizeof(p));
            std::memcpy(out_row.scales_normalized, s, sizeof(s));
            std::memcpy(out_row.rotations_wxyz, &rotations[4 * i], 4 * sizeof(float));
            out_row.clamped_flags = cflags;
            out_row.reserved = 0;
        }
        if (!clamp_edits.empty())
            trainer.applyPriorPoseClamps(map, clamp_edits);

        const auto& after = PerfTimer::work_counters;
        if (trainer.get_map_generation() != input->expected_generation ||
            session->optimizer.committed_step != input->expected_optimizer_step ||
            after.forward_passes != before.forward_passes ||
            after.backward_dispatches != before.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;
        finishSpeculativeWork(*session);
        *out = {input->expected_generation, input->expected_optimizer_step,
                input->row_count, clamped_count, submissions.count};
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

static_assert(sizeof(VkSplatVeraSuppressRowV1) == 16);
static_assert(sizeof(VkSplatVeraPromoteRowV1) == 32);
static_assert(sizeof(VkSplatVeraCommitOpacityRowV1) == 16);
static_assert(sizeof(VkSplatVeraRefineMaskRowV1) == 16);
static_assert(sizeof(VkSplatVeraBatchInputV1) == 88);
static_assert(sizeof(VkSplatVeraBatchReceiptV1) == 96);
static_assert(sizeof(VkSplatPriorOpacityReadRowV1) == 16);
static_assert(sizeof(VkSplatPriorOpacityReadBatchV1) == 32);

VkSplatSessionStatus vksplat_session_read_prior_opacities_v1(
    VkSplatSession *session, VkSplatPriorOpacityReadBatchV1 *input,
    uint64_t *out_queue_submissions
) {
    if (!session || !aligned(input) || !input->expected_generation ||
        input->row_count > kMaxMeasuredAppendRows)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (out_queue_submissions && !aligned(out_queue_submissions))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (input->row_count > 0u) {
        if (!aligned(input->rows))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        const size_t rows_bytes = static_cast<size_t>(input->row_count) * sizeof(VkSplatPriorOpacityReadRowV1);
        if (!distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(input->rows, rows_bytes)}))
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
    }
    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;
    if (input->row_count == 0u) {
        if (out_queue_submissions)
            *out_queue_submissions = 0u;
        return VKSPLAT_SESSION_OK;
    }
    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    if (!live || uids.size() != live || groups.size() != live)
        return VKSPLAT_SESSION_BAD_STATE;

    std::vector<size_t> row_indices;
    row_indices.reserve(static_cast<size_t>(input->row_count));
    for (uint64_t i = 0; i < input->row_count; ++i) {
        const auto& row = input->rows[i];
        if (!row.uid || row.expected_group < kFirstSpeculativeGroup)
            return VKSPLAT_SESSION_INVALID_ARGUMENT;
        VkSplatC7bTargetV1 target{input->expected_generation, row.uid,
                                  static_cast<uint32_t>(input->expected_optimizer_step), row.expected_group};
        if (!ownsSpeculativeUid(*session, target))
            return VKSPLAT_SESSION_BAD_STATE;
        const auto it = std::lower_bound(uids.begin(), uids.end(), row.uid);
        if (it == uids.end() || *it != row.uid)
            return VKSPLAT_SESSION_BAD_STATE;
        const size_t idx = static_cast<size_t>(it - uids.begin());
        if (groups[idx] != row.expected_group)
            return VKSPLAT_SESSION_BAD_STATE;
        row_indices.push_back(idx);
    }

    try {
        beginSpeculativeWork(*session);
        VulkanGSPipeline::SubmissionProbe submissions(trainer, true);
        const auto bits = trainer.readLiveOpacityBitsSparse(map, row_indices);
        for (uint64_t i = 0; i < input->row_count; ++i)
            input->rows[i].opacity_bits = bits[i];
        finishSpeculativeWork(*session);
        if (out_queue_submissions)
            *out_queue_submissions = submissions.count;
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

VkSplatSessionStatus vksplat_session_apply_vera_batch_v1(
    VkSplatSession *session, const VkSplatVeraBatchInputV1 *input,
    VkSplatVeraBatchReceiptV1 *out
) {
    constexpr uint32_t kAllowedFlags =
        VKSPLAT_VERA_BATCH_FLAG_VERIFY_PREIMAGE | VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS;
    if (!session || !aligned(input) || !aligned(out) ||
        !distinctSpans(std::array{spanOf(input, sizeof(*input)), spanOf(out, sizeof(*out))}) ||
        !input->expected_generation || input->reserved || (input->flags & ~kAllowedFlags) != 0u ||
        input->suppress_count > kMaxMeasuredAppendRows ||
        input->promote_count > kMaxMeasuredAppendRows ||
        input->commit_opacity_count > kMaxMeasuredAppendRows ||
        input->refine_mask_count > kMaxMeasuredAppendRows)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    if ((input->suppress_count > 0u && !aligned(input->suppress_rows)) ||
        (input->promote_count > 0u && !aligned(input->promote_rows)) ||
        (input->commit_opacity_count > 0u && !aligned(input->commit_opacity_rows)) ||
        (input->refine_mask_count > 0u && !aligned(input->refine_mask_rows)))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;

    const auto status = speculativeBoundary(*session, input->expected_generation, input->expected_optimizer_step);
    if (status != VKSPLAT_SESSION_OK)
        return status;

    const bool has_any = input->suppress_count || input->promote_count ||
        input->commit_opacity_count || input->refine_mask_count;
    if (!has_any) {
        *out = {input->expected_generation, input->expected_generation, input->expected_optimizer_step,
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0};
        return VKSPLAT_SESSION_OK;
    }

    const bool advances_generation = (input->promote_count > 0u) || (input->refine_mask_count > 0u);
    if (advances_generation && input->expected_generation == UINT64_MAX)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;

    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    const auto live = map.num_splats;
    const auto& uids = trainer.get_splat_uids();
    const auto& groups = trainer.get_splat_group_ids();
    const auto& states = trainer.get_splat_states_host();
    const auto& masks = trainer.get_per_gaussian_param_masks_host();
    const auto mask_count = trainer.get_per_gaussian_param_mask_count();
    if (!live || session->speculative_groups.empty() ||
        uids.size() != live || groups.size() != live || states.size() > live ||
        masks.size() != mask_count || (mask_count && mask_count != live))
        return VKSPLAT_SESSION_BAD_STATE;
    if (input->refine_mask_count > 0u && !mask_count && input->promote_count == 0u)
        return VKSPLAT_SESSION_BAD_STATE;

    constexpr float kMaxCommitOpacity = 0.94f;
    constexpr uint32_t kBaseStateMask = 0xFFFFu;
    constexpr uint32_t kFrozenInvisibleMask = 0x00040000u;
    constexpr uint32_t kRefinePriorMaskMax = TrainerConfig::PG_PARAM_POS |
        TrainerConfig::PG_PARAM_SCALE | TrainerConfig::PG_PARAM_ROT |
        TrainerConfig::PG_PARAM_SH_DC | TrainerConfig::PG_PARAM_SH_REST;

    const auto& suppressed = session->suppressed_speculative_uids;
    const auto find_row = [&](uint64_t uid) -> size_t {
        const auto it = std::lower_bound(uids.begin(), uids.end(), uid);
        if (it == uids.end() || *it != uid)
            return SIZE_MAX;
        return static_cast<size_t>(it - uids.begin());
    };

    try {
        VulkanGSTrainer::VeraBatchPlan plan{};
        plan.record_gpu_timestamps = (input->flags & VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS) != 0u;

        // 1. Validate & resolve suppressions (C7b).
        std::vector<uint64_t> new_suppressed_uids;
        std::vector<size_t> sup_row_indices;
        std::vector<uint32_t> sup_expected_bits;
        std::unordered_set<uint64_t> sup_uid_set;
        new_suppressed_uids.reserve(static_cast<size_t>(input->suppress_count));
        sup_row_indices.reserve(static_cast<size_t>(input->suppress_count));
        sup_expected_bits.reserve(static_cast<size_t>(input->suppress_count));
        sup_uid_set.reserve(static_cast<size_t>(input->suppress_count));
        plan.suppress_rows.reserve(static_cast<size_t>(input->suppress_count));

        for (uint64_t i = 0; i < input->suppress_count; ++i) {
            const auto& row = input->suppress_rows[i];
            if (!row.uid || row.expected_group < kFirstSpeculativeGroup ||
                (row.expected_opacity_bits != 0u && !reachesC7bFloor(row.expected_opacity_bits)))
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (!sup_uid_set.insert(row.uid).second)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            VkSplatC7bTargetV1 target{input->expected_generation, row.uid,
                                      static_cast<uint32_t>(input->expected_optimizer_step), row.expected_group};
            if (!ownsSpeculativeUid(*session, target) ||
                std::binary_search(suppressed.begin(), suppressed.end(), row.uid))
                return VKSPLAT_SESSION_BAD_STATE;
            const size_t idx = find_row(row.uid);
            if (idx >= live || groups[idx] != row.expected_group)
                return VKSPLAT_SESSION_BAD_STATE;
            const size_t grp = static_cast<size_t>(row.expected_group);
            if (grp >= map.group_state.size() || map.group_state[grp] != kImaginedGroupState)
                return VKSPLAT_SESSION_BAD_STATE;
            const uint32_t raw_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
            const uint32_t base_state = raw_state & kBaseStateMask;
            const bool eligible = (base_state == 0u) || (base_state == kMetricVerifiedSplatState);
            if (raw_state != kLegacySplatState && (!eligible || (raw_state & kFrozenInvisibleMask) != 0u))
                return VKSPLAT_SESSION_BAD_STATE;
            new_suppressed_uids.push_back(row.uid);
            sup_row_indices.push_back(idx);
            sup_expected_bits.push_back(row.expected_opacity_bits);
            plan.suppress_rows.push_back(static_cast<uint32_t>(idx));
        }

        // 2. Validate & resolve promotions (state -> 3, appearance mask <= 0x38).
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> promoted_row_mask;
        promoted_row_mask.reserve(static_cast<size_t>(input->promote_count));
        plan.state_edits.reserve(static_cast<size_t>(input->promote_count));
        for (uint64_t i = 0; i < input->promote_count; ++i) {
            const auto& row = input->promote_rows[i];
            if (!row.uid || row.expected_group < kFirstSpeculativeGroup || row.reserved ||
                (row.expected_state != kLegacySplatState && row.expected_state != 0u &&
                 row.expected_state != kMetricVerifiedSplatState) ||
                (row.expected_mask & ~TrainerConfig::PG_PARAM_ALL) != 0u ||
                row.new_state != kMetricVerifiedSplatState || !row.new_mask ||
                (row.new_mask & ~kVerifiedAppearanceMask) != 0u)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (sup_uid_set.count(row.uid) ||
                std::binary_search(suppressed.begin(), suppressed.end(), row.uid))
                return VKSPLAT_SESSION_BAD_STATE;
            VkSplatC7bTargetV1 target{input->expected_generation, row.uid,
                                      static_cast<uint32_t>(input->expected_optimizer_step), row.expected_group};
            if (!ownsSpeculativeUid(*session, target))
                return VKSPLAT_SESSION_BAD_STATE;
            const size_t idx = find_row(row.uid);
            if (idx >= live || groups[idx] != row.expected_group)
                return VKSPLAT_SESSION_BAD_STATE;
            const uint32_t cur_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
            const uint32_t cur_mask = mask_count ? masks[idx] : TrainerConfig::PG_PARAM_ALL;
            if (cur_state != row.expected_state || cur_mask != row.expected_mask)
                return VKSPLAT_SESSION_BAD_STATE;
            if (!promoted_row_mask.emplace(row.uid, std::make_pair(static_cast<uint32_t>(idx), row.new_mask)).second)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            plan.state_edits.emplace_back(static_cast<uint32_t>(idx), row.new_state);
        }

        // 3. Validate & resolve commit-opacity edits (target opacity in (1e-4, 0.94]).
        std::unordered_set<uint64_t> commit_uid_set;
        commit_uid_set.reserve(static_cast<size_t>(input->commit_opacity_count));
        plan.opacity_edits.reserve(static_cast<size_t>(input->commit_opacity_count));
        for (uint64_t i = 0; i < input->commit_opacity_count; ++i) {
            const auto& row = input->commit_opacity_rows[i];
            float target_op = 0.0f;
            std::memcpy(&target_op, &row.target_opacity_bits, sizeof(target_op));
            if (!row.uid || row.expected_group < kFirstSpeculativeGroup ||
                !std::isfinite(target_op) || target_op <= kC7bFloorOpacity ||
                target_op > kMaxCommitOpacity || !reachesC7bFloor(row.target_opacity_bits))
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (!commit_uid_set.insert(row.uid).second)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (sup_uid_set.count(row.uid) ||
                std::binary_search(suppressed.begin(), suppressed.end(), row.uid))
                return VKSPLAT_SESSION_BAD_STATE;
            VkSplatC7bTargetV1 target{input->expected_generation, row.uid,
                                      static_cast<uint32_t>(input->expected_optimizer_step), row.expected_group};
            if (!ownsSpeculativeUid(*session, target))
                return VKSPLAT_SESSION_BAD_STATE;
            const size_t idx = find_row(row.uid);
            if (idx >= live || groups[idx] != row.expected_group)
                return VKSPLAT_SESSION_BAD_STATE;
            const bool promoted_here = promoted_row_mask.find(row.uid) != promoted_row_mask.end();
            if (!promoted_here) {
                const uint32_t raw_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
                const uint32_t base_state = raw_state & kBaseStateMask;
                if (raw_state == kLegacySplatState || base_state != kMetricVerifiedSplatState ||
                    (raw_state & kFrozenInvisibleMask) != 0u)
                    return VKSPLAT_SESSION_BAD_STATE;
            }
            plan.opacity_edits.push_back({static_cast<uint32_t>(idx), target_op});
        }

        // 4. Validate & resolve refine-mask edits (0x37, no opacity bit; overrides promote mask in same batch).
        std::unordered_set<uint64_t> refine_uid_set;
        std::vector<uint64_t> new_refine_uids;
        std::vector<uint64_t> new_anchor_uids;
        refine_uid_set.reserve(static_cast<size_t>(input->refine_mask_count));
        new_refine_uids.reserve(static_cast<size_t>(input->refine_mask_count));
        new_anchor_uids.reserve(static_cast<size_t>(input->refine_mask_count));
        plan.geo_moment_zeros.reserve(static_cast<size_t>(input->refine_mask_count));
        plan.anchor_rows.reserve(static_cast<size_t>(input->refine_mask_count));

        std::unordered_map<uint32_t, uint32_t> final_row_masks;
        final_row_masks.reserve(static_cast<size_t>(input->promote_count + input->refine_mask_count));
        for (const auto& [uid, rm] : promoted_row_mask)
            final_row_masks[rm.first] = rm.second;

        for (uint64_t i = 0; i < input->refine_mask_count; ++i) {
            const auto& row = input->refine_mask_rows[i];
            if (!row.uid || row.expected_group < kFirstSpeculativeGroup ||
                !row.new_mask || (row.new_mask & ~kRefinePriorMaskMax) != 0u)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (!refine_uid_set.insert(row.uid).second)
                return VKSPLAT_SESSION_INVALID_ARGUMENT;
            if (sup_uid_set.count(row.uid) ||
                std::binary_search(suppressed.begin(), suppressed.end(), row.uid))
                return VKSPLAT_SESSION_BAD_STATE;
            VkSplatC7bTargetV1 target{input->expected_generation, row.uid,
                                      static_cast<uint32_t>(input->expected_optimizer_step), row.expected_group};
            if (!ownsSpeculativeUid(*session, target))
                return VKSPLAT_SESSION_BAD_STATE;
            const size_t idx = find_row(row.uid);
            if (idx >= live || groups[idx] != row.expected_group)
                return VKSPLAT_SESSION_BAD_STATE;
            const bool promoted_here = promoted_row_mask.find(row.uid) != promoted_row_mask.end();
            if (!promoted_here) {
                const uint32_t raw_state = (idx < states.size()) ? states[idx] : kLegacySplatState;
                const uint32_t base_state = raw_state & kBaseStateMask;
                if (raw_state == kLegacySplatState || base_state != kMetricVerifiedSplatState ||
                    (raw_state & kFrozenInvisibleMask) != 0u)
                    return VKSPLAT_SESSION_BAD_STATE;
            }
            final_row_masks[static_cast<uint32_t>(idx)] = row.new_mask;
            new_refine_uids.push_back(row.uid);
            if (row.new_mask & (TrainerConfig::PG_PARAM_POS | TrainerConfig::PG_PARAM_SCALE | TrainerConfig::PG_PARAM_ROT))
                plan.geo_moment_zeros.push_back({static_cast<uint32_t>(idx), row.new_mask});
            if (session->geo_refined_anchors.find(row.uid) == session->geo_refined_anchors.end()) {
                plan.anchor_rows.push_back(static_cast<uint32_t>(idx));
                new_anchor_uids.push_back(row.uid);
            }
        }

        plan.mask_edits.reserve(final_row_masks.size());
        for (const auto& [r, m] : final_row_masks)
            plan.mask_edits.emplace_back(r, m);

        if (advances_generation && !mask_count) {
            plan.initial_param_masks.reserve(live);
            for (const auto group : groups)
                plan.initial_param_masks.push_back(group == kMeasuredResidualGroup ? TrainerConfig::PG_PARAM_ALL : 0u);
        }

        // Sort copy targets by row index for better device memory locality.
        std::sort(plan.suppress_rows.begin(), plan.suppress_rows.end());
        std::sort(plan.state_edits.begin(), plan.state_edits.end());
        std::sort(plan.mask_edits.begin(), plan.mask_edits.end());
        std::sort(plan.opacity_edits.begin(), plan.opacity_edits.end(),
                  [](const auto& a, const auto& b) { return a.row < b.row; });

        session->suppressed_speculative_uids.reserve(
            session->suppressed_speculative_uids.size() + new_suppressed_uids.size());
        session->geo_refined_prior_uids.reserve(
            session->geo_refined_prior_uids.size() + new_refine_uids.size());

        const auto next_uid = trainer.get_next_splat_uid();
        const auto slots = trainer.num_train();
        const auto before_work = PerfTimer::work_counters;
        uint64_t preimage_subs = 0u;
        uint64_t preimage_fences = 0u;

        if ((input->flags & VKSPLAT_VERA_BATCH_FLAG_VERIFY_PREIMAGE) && !sup_row_indices.empty()) {
            const uint64_t pf_before = PerfTimer::work_counters.fence_waits_total;
            VulkanGSPipeline::SubmissionProbe pre_probe(trainer, true);
            const auto live_bits = trainer.readLiveOpacityBitsSparse(map, sup_row_indices);
            preimage_subs = pre_probe.count;
            preimage_fences = PerfTimer::work_counters.fence_waits_total - pf_before;
            for (size_t i = 0; i < sup_row_indices.size(); ++i) {
                float op = 0.0f;
                std::memcpy(&op, &live_bits[i], sizeof(op));
                if (!std::isfinite(op) || op <= kC7bFloorOpacity)
                    return VKSPLAT_SESSION_BAD_STATE;
                if (sup_expected_bits[i] != 0u && live_bits[i] != sup_expected_bits[i])
                    return VKSPLAT_SESSION_BAD_STATE;
            }
        }

        beginSpeculativeWork(*session);
        const auto res = trainer.applyVeraBatch(map, plan);
        const auto expected_after = input->expected_generation + (advances_generation ? 1u : 0u);
        const auto& after_work = PerfTimer::work_counters;
        if (trainer.get_map_generation() != expected_after ||
            trainer.get_next_splat_uid() != next_uid ||
            map.num_splats != live || trainer.num_train() != slots ||
            session->optimizer.committed_step != input->expected_optimizer_step ||
            after_work.forward_passes != before_work.forward_passes ||
            after_work.backward_dispatches != before_work.backward_dispatches)
            return VKSPLAT_SESSION_OPTIMIZER_QUARANTINED;

        if (!new_suppressed_uids.empty()) {
            session->suppressed_speculative_uids.insert(
                session->suppressed_speculative_uids.end(),
                new_suppressed_uids.begin(), new_suppressed_uids.end());
            std::sort(session->suppressed_speculative_uids.begin(),
                      session->suppressed_speculative_uids.end());
        }
        if (!new_anchor_uids.empty()) {
            for (size_t ai = 0; ai < new_anchor_uids.size(); ++ai) {
                VkSplatSession::GeoRefinedAnchor a{};
                std::memcpy(a.xyz, &res.anchor_xyz[ai * 3u], 3u * sizeof(float));
                std::memcpy(a.scales, &res.anchor_scales[ai * 3u], 3u * sizeof(float));
                session->geo_refined_anchors.emplace(new_anchor_uids[ai], a);
            }
        }
        if (!new_refine_uids.empty()) {
            session->geo_refined_prior_uids.insert(
                session->geo_refined_prior_uids.end(),
                new_refine_uids.begin(), new_refine_uids.end());
            std::sort(session->geo_refined_prior_uids.begin(),
                      session->geo_refined_prior_uids.end());
            session->geo_refined_prior_uids.erase(
                std::unique(session->geo_refined_prior_uids.begin(),
                            session->geo_refined_prior_uids.end()),
                session->geo_refined_prior_uids.end());
        }

        finishSpeculativeWork(*session);
        *out = {
            input->expected_generation,
            expected_after,
            input->expected_optimizer_step,
            input->suppress_count,
            input->promote_count,
            input->commit_opacity_count,
            input->refine_mask_count,
            res.queue_submissions + preimage_subs,
            res.fence_waits + preimage_fences,
            res.scatter_dispatches,
            res.host_upload_bytes,
            res.gpu_time_ms,
        };
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_OUT_OF_MEMORY);
    } catch (...) {
        return checkedFailure(*session, true, VKSPLAT_SESSION_INTERNAL_ERROR);
    }
}

#ifdef VKSPLAT_C7B_TRANSPORT_FIXTURE
#include "native_c7b_transport_fixture.inc"
#endif

VkSplatSessionStatus vksplat_session_set_provenance_counters_v1(
    VkSplatSession *session, uint32_t enabled
) {
    if (!session || (enabled != 0u && enabled != 1u))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
    session->training.trainer.setProvenanceCountersEnabled(enabled != 0u);
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus vksplat_session_get_provenance_counters_enabled_v1(
    const VkSplatSession *session, uint32_t *out_enabled
) {
    if (!session || !aligned(out_enabled))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state == VkSplatSession::MapState::Failed)
        return VKSPLAT_SESSION_BAD_STATE;
    *out_enabled = session->training.trainer.getProvenanceCountersEnabled() ? 1u : 0u;
    return VKSPLAT_SESSION_OK;
}

VkSplatSessionStatus vksplat_session_read_provenance_counters_v1(
    VkSplatSession *session, uint64_t expected_generation,
    const VkSplatProvenanceCountersOutputV1 *output
) {
    if (!session || !aligned(output) || !expected_generation)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (output->splat_count == 0 || output->splat_count > kMaxMeasuredAppendRows ||
        !aligned(output->uids) || !aligned(output->n_frames_visible) || !aligned(output->n_opt_steps))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    const size_t n = static_cast<size_t>(output->splat_count);
    if (!distinctSpans(std::array{
            spanOf(output, sizeof(*output)),
            spanOf(output->uids, n * sizeof(uint64_t)),
            spanOf(output->n_frames_visible, n * sizeof(uint32_t)),
            spanOf(output->n_opt_steps, n * sizeof(uint32_t)),
        }))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    auto& trainer = session->training.trainer;
    auto& map = session->training.buffers;
    if (trainer.get_map_generation() != expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (map.num_splats != n || trainer.get_splat_uids().size() != n)
        return VKSPLAT_SESSION_BAD_STATE;

    try {
        std::vector<uint32_t> vis(n, 0u);
        std::vector<uint32_t> opt(n, 0u);
        trainer.readProvenanceCounters(map, vis.data(), opt.data(), n);
        const auto& uids = trainer.get_splat_uids();
        std::memcpy(output->uids, uids.data(), n * sizeof(uint64_t));
        std::memcpy(output->n_frames_visible, vis.data(), n * sizeof(uint32_t));
        std::memcpy(output->n_opt_steps, opt.data(), n * sizeof(uint32_t));
        return VKSPLAT_SESSION_OK;
    } catch (const std::bad_alloc&) {
        return VKSPLAT_SESSION_OUT_OF_MEMORY;
    } catch (...) {
        session->map_state = VkSplatSession::MapState::Failed;
        return VKSPLAT_SESSION_VULKAN_ERROR;
    }
}

VkSplatSessionStatus vksplat_session_read_last_adc_lineage_v1(
    const VkSplatSession *session, uint64_t expected_generation,
    VkSplatSplitLineagePairV1 *pairs, uint64_t pair_capacity, uint64_t *out_pair_count
) {
    if (!session || !aligned(out_pair_count) || !expected_generation)
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (pair_capacity > 0 && !aligned(pairs))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (pair_capacity > 0 &&
        !distinctSpans(std::array{
            spanOf(out_pair_count, sizeof(*out_pair_count)),
            spanOf(pairs, static_cast<size_t>(pair_capacity) * sizeof(VkSplatSplitLineagePairV1)),
        }))
        return VKSPLAT_SESSION_INVALID_ARGUMENT;
    if (session->map_state != VkSplatSession::MapState::Seeded)
        return VKSPLAT_SESSION_BAD_STATE;
    if (session->training.trainer.get_map_generation() != expected_generation)
        return VKSPLAT_SESSION_STALE_GENERATION;
    if (session->last_adc_lineage_generation != expected_generation) {
        *out_pair_count = 0;
        return VKSPLAT_SESSION_OK;
    }
    const uint64_t count = static_cast<uint64_t>(session->last_adc_split_lineage.size());
    if (pairs == nullptr && pair_capacity == 0) {
        *out_pair_count = count;
        return VKSPLAT_SESSION_OK;
    }
    if (pair_capacity < count)
        return VKSPLAT_SESSION_CAPACITY_EXCEEDED;
    if (count > 0) {
        std::memcpy(pairs, session->last_adc_split_lineage.data(),
                    static_cast<size_t>(count) * sizeof(VkSplatSplitLineagePairV1));
    }
    *out_pair_count = count;
    return VKSPLAT_SESSION_OK;
}

#ifdef VKSPLAT_NATIVE_SESSION_CPU_TEST
#include "native_live_slots_fixture.inc"
#endif

#ifdef VKSPLAT_NATIVE_MIXED_LIFECYCLE_TEST
#include "native_mixed_lifecycle_fixture.inc"
#endif

#ifdef VKSPLAT_MIXED_PERM_PERF_BENCH
#include "bench_mixed_perm_perf_fixture.inc"
#endif

#ifdef VKSPLAT_VERA_APPLY_PERF_BENCH
#include "bench_vera_apply_perf_fixture.inc"
#endif

#ifdef VKSPLAT_PROVENANCE_PERF_BENCH
#include "bench_provenance_perf_fixture.inc"
#endif
