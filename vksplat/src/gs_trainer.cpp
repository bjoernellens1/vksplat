#include "gs_trainer.h"

#include <cstddef>

#include "knn.h"

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>

#include <thread>
#include <future>
#include <atomic>
#include <mutex>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <unordered_set>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif


PACK_STRUCT(struct VulkanGSFusedProjectionBackwardOptimizerUniforms {
    uint32_t step;
    uint32_t active_sh;
    uint32_t num_splats;
    uint32_t image_size;
    float fx;
    float fy;
    float cx;
    float cy;
    float dist_coeffs[4];
    float lr_means;
    float lr_quats;
    float lr_scales;
    float lr_opacities;
    float reg_scale;
    float reg_opacity;
    float lr_sh_dc;
    float lr_sh_rest;
    float world_view_transform[16];
    uint32_t num_groups;
    uint32_t protect_locked_groups;
    uint32_t num_anchors;
    float normal_scale_cap;
    uint32_t active_splat_count;
    uint32_t use_active_index_dispatch;
    uint32_t ago_telemetry_enabled;
    uint32_t depth_loss_enabled;
    uint32_t ago_param_mask;
    uint32_t per_gaussian_param_mask_count;
});

PACK_STRUCT(struct VulkanGSDefaultStrategyUniforms {
    uint32_t num_splats; /* or stride */
    uint32_t old_num_splats;
    uint32_t seed;
    uint32_t image_width;
    uint32_t image_height;
    uint32_t step;
    float prune_opa;
    float grow_grad2d;
    float grow_scale3d;
    float grow_scale2d;
    float prune_scale3d;
    float prune_scale2d;
    int32_t refine_scale2d_stop_iter;
    int32_t refine_start_iter;
    int32_t refine_stop_iter;
    int32_t reset_every;
    int32_t refine_every;
    int32_t pause_refine_after_reset;
    uint32_t num_groups;
    uint32_t protect_structural_groups;
    uint32_t has_splat_states;
    uint32_t has_splat_gids;
    uint32_t use_local_cell_credits;
    uint32_t has_spec_cap;
    uint32_t num_cells;
    float structural_reset_opa;
});


VulkanGSTrainer::VulkanGSTrainer()
    : VulkanGSRenderer() {
}

VulkanGSTrainer::~VulkanGSTrainer() {
    closeCommandBatchForTeardown();
    cleanup();
}

void VulkanGSTrainer::cleanup() {
    drain_shadow_for_cleanup();
    // Safely drain and destroy NonBlockingGpuExecutor command buffers and fences before device teardown.
    ago_gpu_executor_.shutdown();
    ago_ram_snapshots_.clear();

    HOST_GUARD;
    destroyBuffer(ago_exec_marker_buf_.deviceBuffer);

    for (auto& im : dataset_train) {
        destroyBuffer(im.buffer.deviceBuffer);
        im.buffer.clear();
        im.buffer.shrink_to_fit();
        destroyBuffer(im.depth_weight.deviceBuffer);
        im.depth_weight.clear();
        im.depth_weight.shrink_to_fit();
        im.has_depth = false;
    }
    dataset_train.clear();
    depth_loss_weight_ = 0.0f;
    depth_huber_delta_ = 0.15f;

    for (auto im : dataset_val) {
        destroyBuffer(im.buffer.deviceBuffer);
        im.buffer.clear();
        im.buffer.shrink_to_fit();
    }
    dataset_val.clear();

    destroyBuffer(group_op_rows.deviceBuffer);
    destroyBuffer(group_op_vals.deviceBuffer);
    destroyBuffer(compact_scratch.deviceBuffer);
    destroyBuffer(rayguard_ev_.deviceBuffer);
    destroyBuffer(rayguard_ev_scratch_.deviceBuffer);
    destroyBuffer(rayguard_depth_.deviceBuffer);
    destroyBuffer(rayguard_stats_.deviceBuffer);
    destroyBuffer(appear_means_.deviceBuffer);
    destroyBuffer(appear_normals_.deviceBuffer);
    destroyBuffer(appear_fallback_.deviceBuffer);
    destroyBuffer(appear_view_params_.deviceBuffer);
    destroyBuffer(appear_rgb_u8_.deviceBuffer);
    destroyBuffer(appear_depth_f32_.deviceBuffer);
    destroyBuffer(appear_out_sh_.deviceBuffer);
    destroyBuffer(appear_out_rgb_.deviceBuffer);
    destroyBuffer(appear_out_obs_.deviceBuffer);
    destroyBuffer(appear_out_wsum_.deviceBuffer);
    destroyBuffer(appear_out_se_.deviceBuffer);
    destroyBuffer(active_indices_buf_.deviceBuffer);
    active_splat_count_ = 0u;
    use_active_index_dispatch_ = false;
    map_generation_ = 1u;
    active_set_generation_ = 0u;
    destroyBuffer(ago_telemetry_buf_.deviceBuffer);
    ago_telemetry_buf_.clear();
    ago_telemetry_buf_.shrink_to_fit();
    ago_telemetry_enabled_ = false;
    ago_last_step_ = 0;
    destroyBuffer(per_gaussian_param_masks_buf_.deviceBuffer);
    per_gaussian_param_masks_buf_.clear();
    per_gaussian_param_masks_buf_.shrink_to_fit();
    per_gaussian_param_masks_host_.clear();
    per_gaussian_param_masks_host_.shrink_to_fit();
    per_gaussian_param_mask_count_ = 0u;
    destroyBuffer(work_elim_counters_buf_.deviceBuffer);
    work_elim_counters_buf_.clear();
    work_elim_counters_buf_.shrink_to_fit();
    if (work_elim_host_buffer_ != VK_NULL_HANDLE) {
        destroyHostReadbackBuffer(work_elim_host_buffer_, work_elim_host_memory_);
        work_elim_host_ptr_ = nullptr;
    }
    last_work_elim_recorded_ = false;
    group_buffers_synced_gen_ = UINT64_MAX;
    frozen_invisible_cache_gen_ = UINT64_MAX;
    active_dispatch_steps_ = 0u;
    active_dispatch_splats_total_ = 0u;
    dense_dispatch_splats_total_ = 0u;
    destroyBuffer(ago_select_summary_buf_.deviceBuffer);
    ago_select_summary_buf_.clear();
    ago_select_summary_buf_.shrink_to_fit();
    destroyBuffer(ago_hist_buf_.deviceBuffer);
    ago_hist_buf_.clear();
    ago_hist_buf_.shrink_to_fit();
    destroyBuffer(ago_cutoff_indirect_buf_.deviceBuffer);
    ago_cutoff_indirect_buf_.clear();
    ago_cutoff_indirect_buf_.shrink_to_fit();
    destroyBuffer(ago_region_accum_buf_.deviceBuffer);
    ago_region_accum_buf_.clear();
    ago_region_accum_buf_.shrink_to_fit();
    destroyBuffer(ago_structural_cand_buf_.deviceBuffer);
    ago_structural_cand_buf_.clear();
    ago_structural_cand_buf_.shrink_to_fit();
    use_ago_indirect_dispatch_ = false;
    last_ago_summary_ = {};
    ago_prev_mean_gain_ = 0.0f;
    destroyBuffer(treproj_src_depths_.deviceBuffer);
    destroyBuffer(treproj_view_params_.deviceBuffer);
    destroyBuffer(treproj_dst_zbuf_.deviceBuffer);
    destroyBuffer(treproj_dst_weight_.deviceBuffer);
    destroyBuffer(treproj_dst_support_.deviceBuffer);
    destroyBuffer(treproj_dst_depth_.deviceBuffer);
    destroyBuffer(anchored_xyz_ws.deviceBuffer);
    anchored_xyz_ws.clear();
    anchored_xyz_ws.shrink_to_fit();
    num_anchored_splats = 0;
    anchored_xyz_snapshot_valid = false;
    selective_freeze_unfrozen = false;
    splat_states.clear();
    splat_states.shrink_to_fit();
    splat_anchors_host.clear();
    splat_anchors_host.shrink_to_fit();
    use_local_cell_credits_ = false;
    splat_cell_ids_dirty_ = false;
    cell_credits_gpu_dirty_ = false;
    adc_host_mask_readbacks_ = 0;
    splat_cell_ids.clear();
    splat_cell_ids.shrink_to_fit();
    cell_credits_host.clear();
    cell_credits_host.shrink_to_fit();
    cell_eligible_host.clear();
    cell_eligible_host.shrink_to_fit();

    VulkanGSRenderer::cleanup();
}


void VulkanGSTrainer::initialize(const ShaderInputs &spirv_paths, int device_id, bool strict) {

    VulkanGSRenderer::initialize(spirv_paths, device_id, strict);
    
    createComputePipeline(pipeline_ssim_stats, spirv_paths.at("ssim_stats"));
    createComputePipeline(pipeline_ssim_grad, spirv_paths.at("ssim_grad"));
    createComputePipeline(pipeline_ssim_stats_ds2, spirv_paths.at("ssim_stats_ds2"));
    createComputePipeline(pipeline_ssim_grad_ds2, spirv_paths.at("ssim_grad_ds2"));
    createComputePipeline(pipeline_fused_projection_backward_optimizer, spirv_paths.at("fused_projection_backward_optimizer"));
    createComputePipeline(pipeline_default.update_state, spirv_paths.at("default_update_state"));
    createComputePipeline(pipeline_default.compute_grow_mask, spirv_paths.at("default_compute_grow_mask"));
    createComputePipeline(pipeline_default.duplicate, spirv_paths.at("default_duplicate"));
    createComputePipeline(pipeline_default.split, spirv_paths.at("default_split"));
    createComputePipeline(pipeline_default.compute_prune_mask, spirv_paths.at("default_compute_prune_mask"));
    createComputePipeline(pipeline_default.prune, spirv_paths.at("default_prune"));
    createComputePipeline(pipeline_default.prune_mean, spirv_paths.at("default_prune_mean"));
    createComputePipeline(pipeline_default.prune_sh, spirv_paths.at("default_prune_sh"));
    createComputePipeline(pipeline_default.reset_opa, spirv_paths.at("default_reset_opa"));
    createComputePipeline(pipeline_mcmc.inject_noise, spirv_paths.at("mcmc_inject_noise"));
    createComputePipeline(pipeline_mcmc.compute_probs, spirv_paths.at("mcmc_compute_probs"));
    createComputePipeline(pipeline_mcmc.compute_relocation_index_map, spirv_paths.at("mcmc_compute_relocation_index_map"));
    createComputePipeline(pipeline_mcmc.compute_relocation, spirv_paths.at("mcmc_compute_relocation"));
    createComputePipeline(pipeline_mcmc.update_relocation, spirv_paths.at("mcmc_update_relocation"));
    createComputePipeline(pipeline_mcmc.compute_add_index_map, spirv_paths.at("mcmc_compute_add_index_map"));
    createComputePipeline(pipeline_mcmc.compute_add, spirv_paths.at("mcmc_compute_add"));
    createComputePipeline(pipeline_mcmc.update_add, spirv_paths.at("mcmc_update_add"));
    createComputePipeline(pipeline_mcmc.mask_retracted_group, spirv_paths.at("mcmc_mask_retracted_group"));
    createComputePipeline(pipeline_mcmc.clamp_scales, spirv_paths.at("mcmc_clamp_scales"));
    createComputePipeline(pipeline_mcmc.update_group_rows, spirv_paths.at("mcmc_update_group_rows"));
    createComputePipeline(pipeline_mcmc.compact_gather, spirv_paths.at("mcmc_compact_gather"));
    createComputePipeline(pipeline_mcmc.compact_gather_sh, spirv_paths.at("mcmc_compact_gather_sh"));
    createComputePipeline(pipeline_mcmc.decay_opacity_rows, spirv_paths.at("mcmc_decay_opacity_rows"));
    createComputePipeline(pipeline_mcmc.rayguard_observe, spirv_paths.at("mcmc_rayguard_observe"));
    createComputePipeline(pipeline_mcmc.rayguard_apply, spirv_paths.at("mcmc_rayguard_apply"));
    createComputePipeline(pipeline_mcmc.rayguard_remap, spirv_paths.at("mcmc_rayguard_remap"));
    createComputePipeline(pipeline_morton_sort.compute_stats, spirv_paths.at("morton_sort_compute_stats"));
    createComputePipeline(pipeline_morton_sort.generate_keys, spirv_paths.at("morton_sort_generate_keys"));
    createComputePipeline(pipeline_morton_sort.apply_indices, spirv_paths.at("morton_sort_apply_indices"));
    createComputePipeline(pipeline_morton_sort.apply_indices_sh, spirv_paths.at("morton_sort_apply_indices_sh"));
    createComputePipeline(pipeline_morton_sort.update_buffer, spirv_paths.at("morton_sort_update_buffer"));
    createComputePipeline(pipeline_morton_sort.update_buffer_sh, spirv_paths.at("morton_sort_update_buffer_sh"));
    createComputePipeline(pipeline_appearance_init, spirv_paths.at("appearance_init"));
    createComputePipeline(pipeline_ago_select_active_set, spirv_paths.at("ago_select_active_set"));
    createComputePipeline(pipeline_ago_gain_histogram, spirv_paths.at("ago_gain_histogram"));
    createComputePipeline(pipeline_ago_histogram_cutoff, spirv_paths.at("ago_histogram_cutoff"));
    createComputePipeline(pipeline_ago_select_active_set_indirect, spirv_paths.at("ago_select_active_set_indirect"));
    createComputePipeline(pipeline_ago_region_vector_priority, spirv_paths.at("ago_region_vector_priority"));
    createComputePipeline(pipeline_temporal_depth_scatter, spirv_paths.at("temporal_depth_reproject_scatter"));
    createComputePipeline(pipeline_temporal_depth_finalize, spirv_paths.at("temporal_depth_reproject_finalize"));

    // Initialize NonBlockingGpuExecutor with clean teardown drain and real GPU work recorder.
    resizeDeviceBuffer(ago_exec_marker_buf_, 64u);
    resizeDeviceBuffer(per_gaussian_param_masks_buf_, 1u);
    clear_per_gaussian_param_masks();
    if (strict) {
        // Match the existing initialization order. Its nested host guard submits
        // the first empty batch before allocating the work counters.
        beginCommandBatch();
        endCommandBatch();
        reserveDeviceBuffer(work_elim_counters_buf_, 4u);
    }
    {
        DEVICE_GUARD;
        clearDeviceBuffer(work_elim_counters_buf_, 4u);
    }
    {
        void* ptr = nullptr;
        createHostReadbackBuffer(8u * sizeof(uint32_t), work_elim_host_buffer_, work_elim_host_memory_, ptr);
        work_elim_host_ptr_ = static_cast<const volatile uint32_t*>(ptr);
        last_work_elim_recorded_ = false;
    }
    const bool executor_ready = ago_gpu_executor_.init(device, command_queue, queue_family_index, 4u);
    if (strict)
        checkInitialization(executor_ready, "Failed to initialize the native AGO executor");
    ago_gpu_executor_.set_teardown_drain_callback([this]() { waitIdle(); });
    ago_gpu_executor_.set_record_callback(
        [this](VkCommandBuffer cb, const vksplat::ago::AGOAction& action, uint32_t& recorded_ops)
            -> vksplat::ago::SubmitResult {
            using vksplat::ago::SubmitResult;
            if (ago_exec_marker_buf_.deviceBuffer.buffer == VK_NULL_HANDLE) {
                return SubmitResult::REJECTED_NO_EXECUTOR;
            }
            const uint32_t slot = static_cast<uint32_t>(action.action_id % 64u);
            const uint32_t marker = static_cast<uint32_t>(action.action_id & 0xFFFFFFFFu) ^
                                    (static_cast<uint32_t>(action.op) << 24u);
            vkCmdFillBuffer(
                cb,
                ago_exec_marker_buf_.deviceBuffer.buffer,
                static_cast<VkDeviceSize>(slot) * sizeof(uint32_t),
                sizeof(uint32_t),
                marker
            );
            recorded_ops = 1u;
            return SubmitResult::OK;
        }
    );

    rng.seed(42);
}


void VulkanGSTrainer::load_colmap_dataset(
    const TrainerConfig &config,
    VulkanGSPipelineBuffers& buffers,
    size_t expected_bootstrap_splats
) {
    ColmapReader reader;

    std::map<int, ColmapReader::Camera> rawCameras;
    if (std::filesystem::exists(config.sparse_dir + "cameras.bin")) {
        printf("Reading COLMAP cameras from cameras.bin\n");
        rawCameras = reader.readCamerasBinary(config.sparse_dir + "cameras.bin");
    } else if (std::filesystem::exists(config.sparse_dir + "cameras.txt")) {
        printf("Reading COLMAP cameras from cameras.txt\n");
        rawCameras = reader.readCamerasText(config.sparse_dir + "cameras.txt");
    } else throw std::runtime_error("cameras.bin or cameras.txt not found in `" + config.sparse_dir + "`");

    std::map<int, ColmapReader::Image> rawImages;
    if (std::filesystem::exists(config.sparse_dir + "images.bin")) {
        printf("Reading COLMAP images from images.bin\n");
        rawImages = reader.readImagesBinary(config.sparse_dir + "images.bin");
    } else if (std::filesystem::exists(config.sparse_dir + "images.txt")) {
        printf("Reading COLMAP images from images.txt\n");
        rawImages = reader.readImagesText(config.sparse_dir + "images.txt");
    } else throw std::runtime_error("images.bin or images.txt not found in `" + config.sparse_dir + "`");

    std::map<uint64_t, ColmapReader::Point3D> rawPoints;
    if (std::filesystem::exists(config.sparse_dir + "points3D.bin")) {
        printf("Reading COLMAP points from points3D.bin\n");
        rawPoints = reader.readPoints3DBinary(config.sparse_dir + "points3D.bin");
    } else if (std::filesystem::exists(config.sparse_dir + "points3D.txt")) {
        printf("Reading COLMAP points from points3D.txt\n");
        rawPoints = reader.readPoints3DText(config.sparse_dir + "points3D.txt");
    } else throw std::runtime_error("points3D.bin or points3D.txt not found in `" + config.sparse_dir + "`");

    if (expected_bootstrap_splats != 0) {
        if (rawCameras.size() != 1 || rawImages.size() != 2 || rawPoints.size() != expected_bootstrap_splats)
            throw std::invalid_argument("COLMAP bootstrap fixture has unexpected camera, image or seed count");
        const auto& camera = rawCameras.begin()->second;
        if (camera.model != "PINHOLE" || camera.width == 0 || camera.height == 0 ||
            camera.width > 4096 || camera.height > 4096 || camera.params.size() != 4 ||
            !std::all_of(camera.params.begin(), camera.params.end(), [](double value) { return std::isfinite(static_cast<float>(value)); }) ||
            camera.params[0] <= 0.0 || camera.params[1] <= 0.0)
            throw std::invalid_argument("COLMAP bootstrap requires one bounded PINHOLE camera");
        for (const auto& entry : rawImages) {
            const auto& image = entry.second;
            const std::filesystem::path name(image.name);
            if (image.camera_id != rawCameras.begin()->first || name.empty() || name != name.filename() ||
                name == "." || name == "..")
                throw std::invalid_argument("COLMAP bootstrap contains an invalid camera or image path");
        }
    }

    /* Load images, using all available threads */

    dataset_train.clear();
    dataset_val.clear();

    std::vector<ColmapReader::Image> images;
    for (auto item : rawImages)
        images.push_back(item.second);
    std::sort(images.begin(), images.end(),
        [](ColmapReader::Image a, ColmapReader::Image b) { return a.name < b.name; });

    int numImages = (int)images.size();

    // Load camera poses
    std::vector<glm::mat4> c2w_poses(images.size());
    for (int imageIdx = 0; imageIdx < numImages; imageIdx++) {
        auto& rawImage = images[imageIdx];
        glm::mat4 w2c = glm::toMat4(rawImage.qvec);
        w2c[3] = glm::vec4(rawImage.tvec, 1.0f);
        c2w_poses[imageIdx] = glm::inverse(w2c);
    }

    // Load points
    std::vector<glm::vec3> points;
    std::vector<glm::u8vec3> point_rgbs;
    for (auto rawPoint : rawPoints) {
        points.push_back(rawPoint.second.xyz);
        point_rgbs.push_back(rawPoint.second.rgb);
    }
    size_t numPoints = points.size();

    // Normalize. In controlled-init mode, the *shared original prefix*
    // determines the transform, regardless of the appended point placement.
    // Apply that same transform to every point, including added Gaussians.
    const size_t init_reference_count = config.init_reference_count;
    float world_to_normalized_scale = 1.0f;
    if (init_reference_count == 0) {
        dataparser_transform = ColmapReader::normalize_world_space(c2w_poses, points);
        world_to_normalized_scale = glm::length(glm::vec3(dataparser_transform[0]));
    } else {
        if (init_reference_count < 4 || init_reference_count > numPoints)
            throw std::runtime_error("init_reference_count must be between 4 and num_points");
        if (init_reference_count < numPoints &&
            (!(config.init_added_scale_m > 0.0f) || !std::isfinite(config.init_added_scale_m)))
            throw std::runtime_error("Appended Gaussians require a positive finite init_added_scale_m");
        std::vector<glm::vec3> reference_points(points.begin(), points.begin() + init_reference_count);
        dataparser_transform = ColmapReader::normalize_world_space(c2w_poses, reference_points);
        glm::mat3 linear(dataparser_transform);
        glm::vec3 translation(dataparser_transform[3]);
        for (auto &point : points)
            point = linear * point + translation;
        world_to_normalized_scale = glm::length(glm::vec3(dataparser_transform[0]));
        printf("Controlled initialization: reference=%zu, added=%zu, world_to_normalized=%g\n",
               init_reference_count, numPoints - init_reference_count, world_to_normalized_scale);
    }
    const glm::mat3 rot_world_to_norm = glm::mat3(dataparser_transform) /
        std::max(world_to_normalized_scale, 1e-8f);
    const glm::quat q_dp = glm::normalize(glm::quat_cast(rot_world_to_norm));

    const unsigned int numThreads = std::thread::hardware_concurrency();

    // Thread-safe progress tracking
    std::atomic<int> completedImages(0);
    std::mutex progressMutex;
    // Thread-safe dataset containers
    std::mutex datasetMutex;

    // Function to load a single image
    auto loadImageTask = [&](int imageIdx) -> std::pair<DatasetImage, bool> {
        auto& rawImage = images[imageIdx];
        auto& rawCamera = rawCameras[rawImage.camera_id];
        
        Camera camera;
        camera.h = (int)rawCamera.height;
        camera.w = (int)rawCamera.width;

        // Load basic intrinsics (fx, fy, cx, cy)
        if (rawCamera.model == "SIMPLE_PINHOLE" ||
            rawCamera.model == "SIMPLE_RADIAL" ||
            rawCamera.model == "RADIAL" ||
            rawCamera.model == "SIMPLE_RADIAL_FISHEYE" ||
            rawCamera.model == "RADIAL_FISHEYE"
        ) {
            camera.fx = (float)rawCamera.params[0];
            camera.fy = (float)rawCamera.params[0];
            camera.cx = (float)rawCamera.params[1];
            camera.cy = (float)rawCamera.params[2];
        } else if (rawCamera.model == "PINHOLE" ||
            rawCamera.model == "OPENCV" ||
            rawCamera.model == "OPENCV_FISHEYE" ||
            rawCamera.model == "FULL_OPENCV" ||
            rawCamera.model == "FOV" ||
            rawCamera.model == "THIN_PRISM_FISHEYE"
        ) {
            camera.fx = (float)rawCamera.params[0];
            camera.fy = (float)rawCamera.params[1];
            camera.cx = (float)rawCamera.params[2];
            camera.cy = (float)rawCamera.params[3];
        }

        // Load distortion coefficients
        if (rawCamera.model == "SIMPLE_PINHOLE") {  // f cx cy
            camera.model = camera.PINHOLE;
        }
        else if (rawCamera.model == "PINHOLE") {  // fx fy cx cy
            camera.model = camera.PINHOLE;
        }
        else if (rawCamera.model == "SIMPLE_RADIAL" ||
                rawCamera.model == "SIMPLE_RADIAL_FISHEYE") {  // f, cx, cy, k
            camera.model = rawCamera.model == "SIMPLE_RADIAL" ?
                camera.OPENCV : camera.OPENCV_FISHEYE;
            camera.k1 = (float)rawCamera.params[3];
            camera.k2 = 0.0f;
            camera.p1 = 0.0f;
            camera.p2 = 0.0f;
            camera.k3 = 0.0f;
            camera.k4 = 0.0f;
        }
        else if (rawCamera.model == "RADIAL" ||
                rawCamera.model == "RADIAL_FISHEYE") {  // f, cx, cy, k1, k2
            camera.model = rawCamera.model == "RADIAL" ?
                camera.OPENCV : camera.OPENCV_FISHEYE;
            camera.k1 = (float)rawCamera.params[3];
            camera.k2 = (float)rawCamera.params[4];
            camera.p1 = 0.0f;
            camera.p2 = 0.0f;
            camera.k3 = 0.0f;
            camera.k4 = 0.0f;
        }
        else if (rawCamera.model == "OPENCV") {  // fx fy cx cy k1 k2 p1 p2
            camera.model = camera.OPENCV;
            camera.k1 = (float)rawCamera.params[4];
            camera.k2 = (float)rawCamera.params[5];
            camera.p1 = (float)rawCamera.params[6];
            camera.p2 = (float)rawCamera.params[7];
        }
        else if (rawCamera.model == "OPENCV_FISHEYE") {  // fx fy cx cy k1 k2 k3 k4
            camera.model = camera.OPENCV_FISHEYE;
            camera.k1 = (float)rawCamera.params[4];
            camera.k2 = (float)rawCamera.params[5];
            camera.k3 = (float)rawCamera.params[6];
            camera.k4 = (float)rawCamera.params[7];
        }
        else if (rawCamera.model == "FULL_OPENCV") {  // fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6
            // camera.model = camera.FULL_OPENCV;
            camera.model = camera.OPENCV;
            camera.k1 = (float)rawCamera.params[4];
            camera.k2 = (float)rawCamera.params[5];
            camera.p1 = (float)rawCamera.params[6];
            camera.p2 = (float)rawCamera.params[7];
            camera.k3 = (float)rawCamera.params[8];
            camera.k4 = (float)rawCamera.params[9];
            camera.k5 = (float)rawCamera.params[10];
            camera.k6 = (float)rawCamera.params[11];
            if (camera.k3 != 0.0f || camera.k4 != 0.0f || camera.k5 != 0.0f || camera.k6 != 0.0f)
                fprintf(stderr, "WARNING: Camera model FULL_OPENCV is not fully supported\n");
        }
        else if (rawCamera.model == "THIN_PRISM_FISHEYE") {  // fx fy cx cy k1 k2 p1 p2 k3 k4 sx1 sy1
            // camera.model = camera.THIN_PRISM_FISHEYE;
            camera.model = camera.OPENCV_FISHEYE;
            camera.k1 = (float)rawCamera.params[4];
            camera.k2 = (float)rawCamera.params[5];
            camera.p1 = (float)rawCamera.params[6];
            camera.p2 = (float)rawCamera.params[7];
            camera.k3 = (float)rawCamera.params[8];
            camera.k4 = (float)rawCamera.params[9];
            camera.sx1 = (float)rawCamera.params[10];
            camera.sy1 = (float)rawCamera.params[11];
            if (camera.p1 != 0.0f || camera.p2 != 0.0f || camera.sx1 != 0.0f || camera.sy1 != 0.0f)
                fprintf(stderr, "WARNING: Camera model THIN_PRISM_FISHEYE is not fully supported\n");
        }
        else throw std::runtime_error("Unsupported camera model: " + rawCamera.model);

        glm::mat4 c2w = c2w_poses[imageIdx];
        camera.world_view_transform = glm::inverse(c2w);

        int h, w, c;
        if (config.image_dir.compare(config.image_dir.length()-5, 4, "_png") == 0)  // per gsplat
            rawImage.name = rawImage.name.replace(rawImage.name.length()-4, 4, ".png");

      #if 1
        // to be consistent with gsplat, especially on Mip-NeRF 360; TODO: refactor instead of hard code
        int factor = 1;
        std::vector<std::pair<std::string, int>> factor_map = {
            { "images_8", 8 },
            { "images_8_png", 8 },
            { "images_4", 4 },
            { "images_4_png", 4 },
            { "images_2", 2 },
            { "images_2_png", 2 },
        };
        for (auto [key, value] : factor_map)
            if (config.image_dir.length()-1 >= key.length() &&
                config.image_dir.compare(config.image_dir.length()-key.length()-1, key.length(), key) == 0)
                factor = value;
        if (factor != 1) {
            camera.fx /= factor;
            camera.fy /= factor;
            camera.cx /= factor;
            camera.cy /= factor;
            camera.w /= factor;
            camera.h /= factor;
        }
      #endif

        std::string image_path = config.image_dir + rawImage.name;

        std::string mask_path = "";
        if (config.mask_dir != "") {
            std::string mask_dir_prefix = config.mask_dir;
            if (mask_dir_prefix.back() != '/')
                mask_dir_prefix += "/";
            std::vector<std::string> possible_mask_paths = {
                mask_dir_prefix + rawImage.name + ".png", // colmap convention
                mask_dir_prefix + rawImage.name + ".PNG",
            };
            if (rawImage.name.rfind('.') != std::string::npos)
                possible_mask_paths.insert(possible_mask_paths.end(), {
                    mask_dir_prefix + rawImage.name.substr(0, rawImage.name.rfind('.')) + ".png",
                    mask_dir_prefix + rawImage.name.substr(0, rawImage.name.rfind('.')) + ".PNG",
                });
            for (std::string temp_path : possible_mask_paths)
                if (std::filesystem::exists(temp_path)) {
                    mask_path = temp_path;
                    break;
                }
        }

        uint8_t* pixels = stbi_load(image_path.c_str(), &w, &h, &c, 4);
        if (!pixels)
            throw std::runtime_error("Failed to load image: " + image_path);
        if (h != camera.h || w != camera.w) {
            camera.fx *= (float)w / (float)camera.w;
            camera.fy *= (float)h / (float)camera.h;
            camera.cx *= (float)w / (float)camera.w;
            camera.cy *= (float)h / (float)camera.h;
            camera.w = w;
            camera.h = h;
        }

        if (!mask_path.empty()) {
            int mw, mh, mc;
            uint8_t* mask_pixels = stbi_load(mask_path.c_str(), &mw, &mh, &mc, 1);
            if (!mask_pixels)
                throw std::runtime_error("Failed to load mask: " + mask_path);
            if (mw != w || mh != h)
                throw std::runtime_error("Image and mask dimension mismatch: "
                    + image_path + " " + mask_path);
            for (int i = 0; i < w*h; i++)
                pixels[4*i+3] = ((int)pixels[4*i+3] * (int)mask_pixels[i]) >> 8;
            free(mask_pixels);
        }

        DatasetImage image;
        image.image_path = image_path;
        image.mask_path = mask_path;
        image.camera = camera;
        image.buffer.resize(h*w*4);
        image.buffer.assign(&pixels[0], &pixels[h*w*4]);
        
        // Free the stbi allocated memory
        stbi_image_free(pixels);

        // Update progress
        int completed = ++completedImages;
        {
            std::lock_guard<std::mutex> lock(progressMutex);
            printf("Loading image %d/%d%c", completed, numImages,
                completed == numImages ? '\n' : '\r');
            fflush(stdout);
        }

        bool isValidation = (numImages > 1) && (imageIdx % config.eval_interval == 0);
        
        return std::make_pair(std::move(image), isValidation);
    };

    // Create futures for all image loading tasks
    std::vector<std::future<std::pair<DatasetImage, bool>>> futures;
    futures.reserve(numImages);

    // Launch async tasks in batches to avoid overwhelming the system
    const int batchSize = numThreads * 2; // Process 2x threads worth at a time
    for (int startIdx = 0; startIdx < numImages; startIdx += batchSize) {
        int endIdx = std::min(startIdx + batchSize, numImages);
        
        // Launch batch of tasks
        for (int imageIdx = startIdx; imageIdx < endIdx; imageIdx++) {
            futures.emplace_back(std::async(std::launch::async, loadImageTask, imageIdx));
        }
        
        // Wait for this batch to complete before starting the next
        // This prevents too many threads from being created at once
        if (endIdx < numImages) {
            for (int i = startIdx; i < endIdx; i++) {
                auto result = futures[i].get();
                
                std::lock_guard<std::mutex> lock(datasetMutex);
                if (result.second)
                    dataset_val.push_back(std::move(result.first));
                else
                    dataset_train.push_back(std::move(result.first));
            }
        }
    }
    // Collect remaining results
    for (size_t i = (numImages / batchSize) * batchSize; i < futures.size(); i++) {
        auto result = futures[i].get();
        
        std::lock_guard<std::mutex> lock(datasetMutex);
        if (result.second)
            dataset_val.push_back(std::move(result.first));
        else
            dataset_train.push_back(std::move(result.first));
    }

    // Copy to device (cache in GPU VRAM when explicitly requested or when dataset fits comfortably)
    if (config.image_cache_device == TrainerConfig::CacheImage::GPU || dataset_train.size() <= 512) {
        for (auto& im : dataset_train) copyToDevice(im.buffer);
        for (auto& im : dataset_val) copyToDevice(im.buffer);
    }

    // Find scene scale
    // GSplat: all cameras + normalization; Inria: train cameras only, no normalization
    std::vector<glm::vec3> cam_positions;
    for (int i = 0; i < (int)c2w_poses.size(); i++) {
        glm::mat4 pose = c2w_poses[i];
        if (i % config.eval_interval != 0 || true)
            cam_positions.push_back(glm::vec3(pose[3]));
    }
    glm::vec3 scene_center(0.0);
    for (glm::vec3 pos : cam_positions)
        scene_center += pos;
    scene_center /= cam_positions.size();
    scene_scale = 0.0f;
    for (glm::vec3 pos : cam_positions) {
        float dist = glm::distance(pos, scene_center);
        scene_scale = fmax(scene_scale, dist);
    }
    scene_scale = fmax(scene_scale, 1.0f);
    scene_scale *= 1.1f;  // apple-to-apple with Inria/GSplat
    scene_scale *= config.global_scale;
    printf("Scene scale: %f\n", scene_scale);
    fflush(stdout);

    int num_train_mask = 0, num_val_mask = 0;
    for (auto& im : dataset_train)
        num_train_mask += (int)(!im.mask_path.empty());
    for (auto& im : dataset_val)
        num_val_mask += (int)(!im.mask_path.empty());
    if (num_train_mask != 0 || num_val_mask != 0)
        printf("%d train (%d with mask), %d val (%d with mask), ",
            (int)dataset_train.size(), num_train_mask, (int)dataset_val.size(), num_val_mask);
    else
        printf("%d train, %d val, ", (int)dataset_train.size(), (int)dataset_val.size());
    fflush(stdout);

    /* Load point cloud */

    bumpMapGeneration();
    buffers.num_splats = numPoints;
    const int kNumSH = 16;
    const float kSHC0 = 0.28209479177387814f;
    buffers.xyz_ws.resize(3*numPoints);
    buffers.sh_coeffs.resize(kNumSH*3*numPoints);
    buffers.rotations.resize(4*numPoints);
    buffers.scales_opacs.resize(4*numPoints);
    if (numPoints == 0)
        throw std::runtime_error("No point in initial point cloud");

    glm::vec3* xyz_ws = reinterpret_cast<glm::vec3*>(buffers.xyz_ws.data());
    glm::vec3* sh_coeffs = reinterpret_cast<glm::vec3*>(buffers.sh_coeffs.data());
    glm::vec4* rotations = reinterpret_cast<glm::vec4*>(buffers.rotations.data());
    glm::vec4* scales_opacs = reinterpret_cast<glm::vec4*>(buffers.scales_opacs.data());

    std::normal_distribution<float> unit_normal(0.0, 1.0);
    std::uniform_real_distribution<float> unit_uniform(0.0, 1.0);

    // Derive original scales from the same shared prefix in both variants.
    // Legacy behavior uses the complete cloud (init_reference_count == 0).
    const size_t knn_count = init_reference_count ? init_reference_count : numPoints;
    const std::vector<glm::vec3> knn_points(points.begin(), points.begin() + knn_count);
    NearestNeighbors3D knn;
    knn.fit(knn_points);
    auto [distances, indices] = knn.kneighbors(knn_points, 4);
    std::vector<float> dist_avg(numPoints);
    for (size_t i = 0; i < knn_count; ++i) {
        const auto &dists = distances[i];
        float sum_dist2 = 0.0f;
        for (float dist : dists)
            sum_dist2 += dist * dist;
        dist_avg[i] = sqrt(sum_dist2 / float(dists.size() - 1));
    }
    if (init_reference_count && init_reference_count < numPoints) {
        // The CLI scale is in the raw Replica world-coordinate metres.
        // The COLMAP dataparser may rescale the world before initialization.
        const float added_scale = config.init_added_scale_m * world_to_normalized_scale;
        std::fill(dist_avg.begin() + init_reference_count, dist_avg.end(), added_scale);
        printf("Controlled appended Gaussian scale: %g m raw -> %g normalized\n",
               config.init_added_scale_m, added_scale);
    }

    // Estimate normals solely from the shared measured prefix. No GT scan.
    std::vector<glm::vec3> local_normals(knn_count, glm::vec3(0.0f,0.0f,1.0f));
    std::vector<uint8_t> normals_valid(knn_count, 0);
    if (config.init_surface_mode != 0) {
        if (config.init_surface_mode != 1 && config.init_surface_mode != 2)
            throw std::runtime_error("init_surface_mode must be 0/1/2");
        if (!(config.init_normal_scale_ratio > 0.0f && config.init_normal_scale_ratio <= 1.0f))
            throw std::runtime_error("init_normal_scale_ratio must be in (0,1]");
        auto [normal_distances, normal_indices] = knn.kneighbors(knn_points, 12);
        for (size_t i=0; i<knn_count; ++i) {
            const auto& nb=normal_indices[i];
            glm::vec3 best(0.0f);
            float maxarea=0.0f;
            for (size_t j=0; j<nb.size(); ++j) {
                const size_t ia=static_cast<size_t>(nb[j]);
                if (ia>=knn_count || ia==i) continue;
                const glm::vec3 a=knn_points[ia]-knn_points[i];
                for (size_t k=j+1; k<nb.size(); ++k) {
                    const size_t ib=static_cast<size_t>(nb[k]);
                    if (ib>=knn_count || ib==i) continue;
                    const glm::vec3 n=glm::cross(a,knn_points[ib]-knn_points[i]);
                    const float ar=glm::dot(n,n);
                    if (ar>maxarea) { maxarea=ar; best=n; }
                }
            }
            if (maxarea>1e-12f) {
                local_normals[i]=glm::normalize(best);
                normals_valid[i]=1;
            }
        }
        printf("Sceneweave surface-init mode=%d normal ratio=%g\\n",
               config.init_surface_mode,config.init_normal_scale_ratio);
    }

    auto resolveDatasetFile = [&](const std::string& fname) -> std::string {
        std::string p = config.dataset_dir + fname;
        if (!std::filesystem::exists(p) && !config.dataset_dir.empty() &&
            config.dataset_dir.back() != '/') {
            p = config.dataset_dir + "/" + fname;
        }
        return p;
    };

    std::vector<glm::vec3> prior_scales_m;
    std::vector<glm::vec4> prior_quats_wxyz;
    std::vector<float> prior_opacities;
    {
        std::string scales_path = resolveDatasetFile("prior_scales_m.bin");
        if (std::filesystem::exists(scales_path)) {
            std::ifstream f(scales_path, std::ios::binary);
            prior_scales_m.resize(numPoints, glm::vec3(0.0f));
            if (!f.read(reinterpret_cast<char*>(prior_scales_m.data()),
                        static_cast<std::streamsize>(numPoints * sizeof(glm::vec3)))) {
                prior_scales_m.clear();
            }
        }
        std::string quats_path = resolveDatasetFile("prior_quats_wxyz.bin");
        if (std::filesystem::exists(quats_path)) {
            std::ifstream f(quats_path, std::ios::binary);
            prior_quats_wxyz.resize(numPoints, glm::vec4(0.0f));
            if (!f.read(reinterpret_cast<char*>(prior_quats_wxyz.data()),
                        static_cast<std::streamsize>(numPoints * sizeof(glm::vec4)))) {
                prior_quats_wxyz.clear();
            }
        }
        std::string opacs_path = resolveDatasetFile("prior_opacities.bin");
        if (std::filesystem::exists(opacs_path)) {
            std::ifstream f(opacs_path, std::ios::binary);
            prior_opacities.resize(numPoints, 0.0f);
            if (!f.read(reinterpret_cast<char*>(prior_opacities.data()),
                        static_cast<std::streamsize>(numPoints * sizeof(float)))) {
                prior_opacities.clear();
            }
        }
    }

    for (size_t pointIdx = 0; pointIdx < numPoints; pointIdx++) {

        // position
        xyz_ws[pointIdx] = points[pointIdx];

        // quaternion (w, x, y, z) matching Slang quat_to_rotmat
        glm::vec4 quat = glm::normalize(glm::vec4(unit_normal(rng), unit_normal(rng), unit_normal(rng), unit_normal(rng)));
        float scale=config.init_scale * dist_avg[pointIdx];
        float opac=config.init_opacity;
        glm::vec3 radii(scale);
        if (config.init_surface_mode != 0 &&
            pointIdx<knn_count && normals_valid[pointIdx]) {
            radii.z*=config.init_normal_scale_ratio;
            if (config.init_surface_mode==1) {
                const auto n=local_normals[pointIdx];
                const auto ref=std::abs(n.z)<0.9f ?
                    glm::vec3(0.0f,0.0f,1.0f) : glm::vec3(1.0f,0.0f,0.0f);
                const auto t=glm::normalize(glm::cross(ref,n));
                const auto b=glm::normalize(glm::cross(n,t));
                const glm::quat q=glm::quat_cast(glm::mat3(t,b,n));
                quat=glm::vec4(q.w,q.x,q.y,q.z);
            }
        }
        if (!prior_scales_m.empty()) {
            const glm::vec3 ps = prior_scales_m[pointIdx];
            if (ps.x > 0.0f && ps.y > 0.0f && ps.z > 0.0f &&
                std::isfinite(ps.x) && std::isfinite(ps.y) && std::isfinite(ps.z)) {
                radii = ps * world_to_normalized_scale;
            }
        }
        if (!prior_quats_wxyz.empty()) {
            const glm::vec4 pq = prior_quats_wxyz[pointIdx];
            const float pq_norm2 = glm::dot(pq, pq);
            if (pq_norm2 > 1e-8f && std::isfinite(pq_norm2)) {
                const glm::quat q_world = glm::normalize(glm::quat(pq.x, pq.y, pq.z, pq.w));
                const glm::quat q_norm = glm::normalize(q_dp * q_world);
                quat = glm::vec4(q_norm.w, q_norm.x, q_norm.y, q_norm.z);
            }
        }
        if (!prior_opacities.empty()) {
            const float po = prior_opacities[pointIdx];
            if (po > 0.0f && std::isfinite(po)) {
                opac = glm::clamp(po, 0.005f, 0.995f);
            }
        }
        rotations[pointIdx]=quat;
        scales_opacs[pointIdx]=glm::vec4(radii,opac);

        // SH
        glm::vec3* sh_base = &sh_coeffs[kNumSH*pointIdx];
        glm::vec3 albedo = glm::vec3(point_rgbs[pointIdx]) / 255.0f;
        sh_base[0] = (albedo - 0.5f) / kSHC0;
        for (int i = 1; i < kNumSH; i++)
            sh_base[i] = glm::vec3(0.0f);
    }

    num_anchored_splats = 0;
    anchored_xyz_snapshot_valid = false;
    selective_freeze_unfrozen = false;
    pre_freeze_grad_ema = 0.0f;
    splat_states.clear();
    clear_per_gaussian_param_masks();
    splat_anchors_host.clear();
    use_local_cell_credits_ = false;
    splat_cell_ids_dirty_ = false;
    cell_credits_gpu_dirty_ = false;
    adc_host_mask_readbacks_ = 0;
    splat_cell_ids.clear();
    cell_credits_host.clear();
    cell_eligible_host.clear();
    splat_group_ids.assign(numPoints, -1);
    splat_uids.resize(numPoints);
    next_splat_uid_ = 1u;
    for (size_t i = 0; i < numPoints; ++i) {
        splat_uids[i] = next_splat_uid_++;
    }
    if (config.selective_plane_freeze) {
        std::string group_bin_path = resolveDatasetFile("plane_group_ids.bin");
        if (std::filesystem::exists(group_bin_path)) {
            std::ifstream gfile(group_bin_path, std::ios::binary);
            std::vector<int32_t> group_ids(numPoints, -1);
            if (gfile.read(reinterpret_cast<char*>(group_ids.data()),
                           static_cast<std::streamsize>(numPoints * sizeof(int32_t)))) {
                splat_group_ids = group_ids;
                std::vector<size_t> anchored_idx;
                std::vector<size_t> unanchored_idx;
                anchored_idx.reserve(numPoints);
                unanchored_idx.reserve(numPoints);
                for (size_t i = 0; i < numPoints; ++i) {
                    if (group_ids[i] >= 0) anchored_idx.push_back(i);
                    else unanchored_idx.push_back(i);
                }
                num_anchored_splats = anchored_idx.size();
                if (num_anchored_splats > 0 && num_anchored_splats < numPoints) {
                    glm::vec3 bmin(1e30f), bmax(-1e30f);
                    for (size_t i = 0; i < numPoints; ++i) {
                        bmin = glm::min(bmin, xyz_ws[i]);
                        bmax = glm::max(bmax, xyz_ws[i]);
                    }
                    glm::vec3 bspan = glm::max(bmax - bmin, glm::vec3(1e-6f));
                    auto expandBits10 = [](uint32_t v) -> uint32_t {
                        v = (v * 0x00010001u) & 0xFF0000FFu;
                        v = (v * 0x00000101u) & 0x0F00F00Fu;
                        v = (v * 0x00000011u) & 0xC30C30C3u;
                        v = (v * 0x00000005u) & 0x49249249u;
                        return v;
                    };
                    auto mortonKey = [&](size_t idx) -> uint32_t {
                        glm::vec3 u = glm::clamp((xyz_ws[idx] - bmin) / bspan, 0.0f, 1.0f);
                        uint32_t qx = std::min(1023u, static_cast<uint32_t>(u.x * 1024.0f));
                        uint32_t qy = std::min(1023u, static_cast<uint32_t>(u.y * 1024.0f));
                        uint32_t qz = std::min(1023u, static_cast<uint32_t>(u.z * 1024.0f));
                        return (expandBits10(qx) << 2) | (expandBits10(qy) << 1) | expandBits10(qz);
                    };
                    std::stable_sort(anchored_idx.begin(), anchored_idx.end(),
                                     [&](size_t a, size_t b) { return mortonKey(a) < mortonKey(b); });
                    std::stable_sort(unanchored_idx.begin(), unanchored_idx.end(),
                                     [&](size_t a, size_t b) { return mortonKey(a) < mortonKey(b); });
                    std::vector<size_t> perm;
                    perm.reserve(numPoints);
                    perm.insert(perm.end(), anchored_idx.begin(), anchored_idx.end());
                    perm.insert(perm.end(), unanchored_idx.begin(), unanchored_idx.end());
                    std::vector<glm::vec3> new_xyz(numPoints);
                    std::vector<glm::vec3> new_sh(kNumSH * numPoints);
                    std::vector<glm::vec4> new_rot(numPoints);
                    std::vector<glm::vec4> new_so(numPoints);
                    std::vector<int32_t> new_gids(numPoints, -1);
                    for (size_t dst = 0; dst < numPoints; ++dst) {
                        size_t src = perm[dst];
                        new_xyz[dst] = xyz_ws[src];
                        new_rot[dst] = rotations[src];
                        new_so[dst] = scales_opacs[src];
                        new_gids[dst] = group_ids[src];
                        for (int k = 0; k < kNumSH; ++k)
                            new_sh[kNumSH * dst + k] = sh_coeffs[kNumSH * src + k];
                    }
                    std::memcpy(xyz_ws, new_xyz.data(), numPoints * sizeof(glm::vec3));
                    std::memcpy(sh_coeffs, new_sh.data(), kNumSH * numPoints * sizeof(glm::vec3));
                    std::memcpy(rotations, new_rot.data(), numPoints * sizeof(glm::vec4));
                    std::memcpy(scales_opacs, new_so.data(), numPoints * sizeof(glm::vec4));
                    splat_group_ids = std::move(new_gids);
                }
                printf("Selective plane freeze loaded: %zu / %zu anchored planar splats\n",
                       num_anchored_splats, numPoints);
            }
        }
    }

    buffers.reorderSH(buffers.sh_coeffs);

    copyToDevice(buffers.xyz_ws);
    copyToDevice(buffers.sh_coeffs);
    copyToDevice(buffers.rotations);
    copyToDevice(buffers.scales_opacs);
    buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
    copyToDevice(buffers.group_ids);
    ensureGroupBuffersOnDevice(buffers, numPoints);
    if (num_anchored_splats > 0) {
        resizeDeviceBuffer(anchored_xyz_ws, 3 * num_anchored_splats);
    }

    printf("%d initial points\n", (int)numPoints);
    fflush(stdout);
}


void VulkanGSTrainer::camera_to_uniforms(const Camera &cam, VulkanGSRendererUniforms &uniforms) const {
    uniforms.image_height = cam.h;
    uniforms.image_width = cam.w;

    uniforms.grid_height = _CEIL_DIV(cam.h, TILE_HEIGHT);
    uniforms.grid_width = _CEIL_DIV(cam.w, TILE_WIDTH);

    uniforms.camera_model =
        (cam.model == cam.SIMPLE_PINHOLE
            || cam.model == cam.PINHOLE
        ) ? 0 :
        (cam.model == cam.SIMPLE_RADIAL
            || cam.model == cam.RADIAL
            || cam.model == cam.OPENCV
            || cam.model == cam.FULL_OPENCV
        ) ? 1:
        (cam.model == cam.SIMPLE_RADIAL_FISHEYE
            || cam.model == cam.RADIAL_FISHEYE
            || cam.model == cam.OPENCV_FISHEYE
            || cam.model == cam.THIN_PRISM_FISHEYE
        ) ? 2: 0xff;

    uniforms.fx = cam.fx;
    uniforms.fy = cam.fy;
    uniforms.cx = cam.cx;
    uniforms.cy = cam.cy;

    if (cam.model == cam.OPENCV) {
        uniforms.dist_coeffs[0] = cam.k1;
        uniforms.dist_coeffs[1] = cam.k2;
        uniforms.dist_coeffs[2] = cam.p1;
        uniforms.dist_coeffs[3] = cam.p2;
    }
    else if (cam.model == cam.OPENCV_FISHEYE) {
        uniforms.dist_coeffs[0] = cam.k1;
        uniforms.dist_coeffs[1] = cam.k2;
        uniforms.dist_coeffs[2] = cam.k3;
        uniforms.dist_coeffs[3] = cam.k4;
    }
    else if (cam.model != cam.PINHOLE)
        _THROW_ERROR("Unsupported camera model");

    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            uniforms.world_view_transform[4*i+j] = cam.world_view_transform[i][j];

    uniforms.ago_telemetry_enabled = 0u;
    uniforms.depth_loss_scale = 0.0f;
    uniforms.depth_huber_delta = 0.15f;
    uniforms.depth_inv_scale = 1.0f;
    uniforms.render_exclude_flags = 0u;
    uniforms.depth_height = 0u;
    uniforms.depth_width = 0u;
    uniforms.depth_format = 0u;
    uniforms.depth_pad = 0u;
}

float VulkanGSTrainer::get_world_to_normalized_scale() const {
    const float scale = glm::length(glm::vec3(dataparser_transform[0]));
    return (std::isfinite(scale) && scale > 1e-8f) ? scale : 1.0f;
}

void VulkanGSTrainer::pose_to_uniforms(
    int h, int w, float fx, float fy, float cx, float cy,
    const float* c2w_world_row_major,
    VulkanGSRendererUniforms &uniforms
) const {
    Camera camera{};
    camera.model = Camera::PINHOLE;
    camera.h = h;
    camera.w = w;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;

    // Match append_train_image_from_memory / append_val_image_from_memory exactly:
    // row-major 4x4 c2w_world -> column-major glm::mat4 -> dataparser_transform -> world_view_transform.
    glm::mat4 c2w_world(1.0f);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            c2w_world[c][r] = c2w_world_row_major[4 * r + c];

    const float scale = get_world_to_normalized_scale();
    const glm::mat3 rot_dp = glm::mat3(dataparser_transform) / scale;
    const glm::vec3 trans_dp = glm::vec3(dataparser_transform[3]);
    glm::mat4 c2w_norm(1.0f);
    glm::mat3 R_norm = rot_dp * glm::mat3(c2w_world);
    glm::vec3 t_norm = glm::mat3(dataparser_transform) * glm::vec3(c2w_world[3]) + trans_dp;
    c2w_norm[0] = glm::vec4(R_norm[0], 0.0f);
    c2w_norm[1] = glm::vec4(R_norm[1], 0.0f);
    c2w_norm[2] = glm::vec4(R_norm[2], 0.0f);
    c2w_norm[3] = glm::vec4(t_norm, 1.0f);
    camera.world_view_transform = glm::inverse(c2w_norm);

    camera_to_uniforms(camera, uniforms);
}

void VulkanGSTrainer::get_train_camera(size_t idx, VulkanGSRendererUniforms &uniforms) const {
    camera_to_uniforms(dataset_train[idx].camera, uniforms);
}

size_t VulkanGSTrainer::train_tile_count(size_t idx) const {
    const auto& cam = dataset_train[idx].camera;
    return (size_t)_CEIL_DIV(cam.h, TILE_HEIGHT) * _CEIL_DIV(cam.w, TILE_WIDTH);
}

void VulkanGSTrainer::get_val_camera(size_t idx, VulkanGSRendererUniforms &uniforms) const {
    camera_to_uniforms(dataset_val[idx].camera, uniforms);
}


bool VulkanGSTrainer::stepIsDeferrable(const TrainerConfig &config, int step) const {
    // Steps that densify, prune, reset or Morton-sort need host-visible results mid-step (fences, buffer
    // reallocation) and keep the synchronous path; the common step is only forward/backward/optimizer.
    if (config.selective_plane_freeze)
        return false;
    if (config.external_strategy_mode)
        return true;
    const int every = std::max(config.refine_every, 1);
    if (config.strategy == TrainerConfig::Strategy::MCMC) {
        const bool in_window = step < config.refine_stop_iter && step > config.refine_start_iter;
        const bool morton = !(config.mcmc_protect_structural_groups && !splat_group_ids.empty());
        return !(step % every == 0 && (in_window || morton));
    }
    const bool freeze_prune = config.enable_pre_freeze_prune && config.freeze_geometry_after_iter > 0 &&
                              step == config.freeze_geometry_after_iter - 1;
    return step % every != 0 && (config.reset_every <= 0 || step % config.reset_every != 0) && !freeze_prune;
}

VulkanGSTrainer::GatePlan VulkanGSTrainer::buildGatePlan(
    const VulkanGSRendererUniforms& uniforms,
    const VulkanGSPipelineBuffers& buffers,
    int backward_impl
) const {
    // dims must match the dispatch sites (checked against them in executeCompute)
    auto set = [](GatePlan& plan, int slot, std::vector<std::pair<size_t, size_t>> dims) {
        while (dims.size() < 3)
            dims.push_back({1, 1});
        for (int i = 0; i < 3; i++)
            plan.base[slot][i] = (uint32_t)_CEIL_DIV(dims[i].first, dims[i].second);
    };
    GatePlan plan;
    const size_t n = buffers.num_splats;
    set(plan, GATE_GENERATE_KEYS, {{n, 64}});
    const std::vector<std::pair<size_t, size_t>> image_tiles =
        {{uniforms.image_width, TILE_WIDTH}, {uniforms.image_height, TILE_HEIGHT}};
    set(plan, GATE_RASTER_FWD, image_tiles);
    set(plan, GATE_RASTER_BWD, backwardImplIsPerPixel(backward_impl) ? image_tiles :
        std::vector<std::pair<size_t, size_t>>{{uniforms.grid_width*uniforms.grid_height, 1}});
    const bool dispatch_active = use_active_index_dispatch_ && (active_set_generation_ == map_generation_);
    const size_t opt_n = (dispatch_active && active_splat_count_ > 0u && active_splat_count_ < n)
        ? static_cast<size_t>(active_splat_count_) : n;
    set(plan, GATE_OPTIMIZER, {{opt_n, SUBGROUP_SIZE}});
    set(plan, GATE_POST, {{n, 256}});
    return plan;
}


void VulkanGSTrainer::executeComputeSSIMGradient(
    const TrainerConfig &config,
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    size_t train_idx,
    int step
) {
    const size_t w = uniforms.image_width, h = uniforms.image_height;
    const uint32_t ds = (uint32_t)config.ssim_downsample;
    const bool use_ssim = step % config.ssim_every == 0;
    const uint32_t kTwoHalo = 10;
    Uniform32_t shader_uniforms[6];
    shader_uniforms[0].u = (uint32_t)w;
    shader_uniforms[1].u = (uint32_t)h;
    shader_uniforms[2].f = (1.0f - config.ssim_lambda) / (3.0f * w * h);  // l1 grad weight
    // ssim grad weight: mean over the interior of the SSIM grid, split over the ds x ds pixels of a grid pixel
    shader_uniforms[3].f = -config.ssim_lambda / (3.0f * (w/ds-kTwoHalo) * (h/ds-kTwoHalo) * ds * ds);
    shader_uniforms[4].u = use_ssim ? 1u : 0u;
    // Sparse objective: the loss gradient is formed only for the active tiles (L1 restricted to them, SSIM windows
    // still read the full-frame statistics); the other tiles are never read by the raster backward. The tile list
    // indexes 16x16 image tiles, which are the stage-2 workgroups only without downsampling.
    const bool sparse = uniforms.use_tile_list != 0;
    const bool sparse_grad = sparse && ds == 1;
    shader_uniforms[5].u = sparse_grad ? 1u : 0u;

    DEVICE_GUARD;

    auto& train_image = dataset_train[train_idx].buffer;
    if (train_image.deviceBuffer.buffer == VK_NULL_HANDLE) {
        PerfTimer::Timer<PerfTimer::CopyTrainImageToDevice> timer(this);
        std::swap(train_image.deviceBuffer, buffers.ref_image.deviceBuffer);
        copyToDevice(train_image);
        std::swap(train_image.deviceBuffer, buffers.ref_image.deviceBuffer);
    } else {
        copyFromDeviceToDevice(train_image.deviceBuffer, buffers.ref_image.deviceBuffer);
    }
    bufferMemoryBarrier({
        { buffers.pixel_state.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.ref_image.deviceBuffer, TRANSFER_WRITE },
    }, COMPUTE_SHADER_READ);

    PerfTimer::Timer<PerfTimer::ComputeSSIMGradient> timer(this);

    if (sparse)
        executeSelectSparseTiles(uniforms, buffers, config.sparse_tile_quantile, config.sparse_tile_halo);

    const size_t gw = (w+ds-1)/ds, gh = (h+ds-1)/ds;
    auto& ssim_map = buffers._temp_gauss_attr;  // reuse buffer to save VRAM
    const auto map_buffer = resizeDeviceBuffer(ssim_map, 9*(w/ds)*(h/ds));  // also bound (unread) on L1-only steps
    if (use_ssim) {
        {
            PerfTimer::Timer<PerfTimer::_SSIMStats> statsTimer(this);
            executeCompute(
                {{gw, 16}, {gh, 16}},
                shader_uniforms, 6*sizeof(Uniform32_t),
                ds == 1 ? pipeline_ssim_stats : pipeline_ssim_stats_ds2,
                { buffers.pixel_state.deviceBuffer, buffers.ref_image.deviceBuffer, map_buffer }
            );
        }
        bufferMemoryBarrier({
            { ssim_map.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ);
    }
    PerfTimer::Timer<PerfTimer::_SSIMGrad> gradTimer(this);
    executeCompute(
        {{gw, 16}, {gh, 16}},
        shader_uniforms, 6*sizeof(Uniform32_t),
        ds == 1 ? pipeline_ssim_grad : pipeline_ssim_grad_ds2,
        {
            buffers.pixel_state.deviceBuffer,
            buffers.ref_image.deviceBuffer,
            map_buffer,
            resizeDeviceBuffer(buffers.v_pixel_state, 4*w*h),
            sparse_active_tiles,
        },
        -1,
        sparse_grad ? &sparse_args : nullptr
    );
}


void VulkanGSTrainer::set_active_indices_gpu(const std::vector<uint32_t>& active_indices, size_t total_splats) {
    HOST_GUARD;
    active_splat_count_ = static_cast<uint32_t>(active_indices.size());
    use_active_index_dispatch_ = (total_splats > 0 && active_indices.size() < total_splats);
    active_set_generation_ = map_generation_;
    if (use_active_index_dispatch_ && !active_indices.empty()) {
        resizeDeviceBuffer(active_indices_buf_, active_indices.size());
        uploadDeviceSlice(active_indices_buf_.deviceBuffer, 0, active_indices.data(),
                          active_indices.size() * sizeof(uint32_t));
    } else if (active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || active_indices_buf_.deviceSize() == 0) {
        uint32_t dummy = 0u;
        resizeDeviceBuffer(active_indices_buf_, 1);
        uploadDeviceSlice(active_indices_buf_.deviceBuffer, 0, &dummy, sizeof(uint32_t));
    }
}

std::vector<uint32_t> VulkanGSTrainer::get_active_indices_host() {
    HOST_GUARD;
    if (!use_active_index_dispatch_ || active_splat_count_ == 0u ||
        active_set_generation_ != map_generation_ ||
        active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE) {
        return {};
    }
    std::vector<uint32_t> out(active_splat_count_);
    downloadDeviceSlice(active_indices_buf_.deviceBuffer, 0, out.data(),
                        static_cast<size_t>(active_splat_count_) * sizeof(uint32_t));
    return out;
}

void VulkanGSTrainer::set_ago_telemetry_enabled(bool enabled, size_t num_splats) {
    ago_telemetry_enabled_ = enabled;
    if (enabled && num_splats > 0) {
        DEVICE_GUARD;
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * num_splats, true);
    }
}

void VulkanGSTrainer::reset_ago_telemetry(size_t num_splats) {
    DEVICE_GUARD;
    const size_t target_floats = 8 * std::max<size_t>(1, num_splats);
    clearDeviceBuffer(ago_telemetry_buf_, target_floats);
    last_ago_summary_ = {};
    ago_prev_mean_gain_ = 0.0f;
}

std::vector<float> VulkanGSTrainer::get_ago_telemetry_host(size_t num_splats) {
    HOST_GUARD;
    const size_t needed = 8 * num_splats;
    std::vector<float> out(needed, 0.0f);
    if (needed == 0 || ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE) {
        return out;
    }
    const size_t avail = std::min(needed, ago_telemetry_buf_.deviceSize());
    if (avail > 0) {
        downloadDeviceSlice(ago_telemetry_buf_.deviceBuffer, 0, out.data(), avail * sizeof(float));
    }
    return out;
}

void VulkanGSTrainer::set_ago_telemetry_host(const float* data, size_t n_floats) {
    if (data == nullptr || n_floats == 0) {
        if (ago_telemetry_buf_.deviceBuffer.buffer != VK_NULL_HANDLE && ago_telemetry_buf_.deviceSize() > 0) {
            DEVICE_GUARD;
            clearDeviceBuffer(ago_telemetry_buf_, ago_telemetry_buf_.deviceSize());
        }
        return;
    }
    HOST_GUARD;
    resizeDeviceBuffer(ago_telemetry_buf_, n_floats);
    uploadDeviceSlice(ago_telemetry_buf_.deviceBuffer, 0, data, n_floats * sizeof(float));
}

void VulkanGSTrainer::set_per_gaussian_param_masks(const uint32_t* masks, size_t count) {
    require_live_device();
    if (masks == nullptr || count == 0u) {
        clear_per_gaussian_param_masks();
        return;
    }
    if (masks != per_gaussian_param_masks_host_.data())
        per_gaussian_param_masks_host_.assign(masks, masks + count);
    else
        per_gaussian_param_masks_host_.resize(count);
    commitParamMasks();
}

void VulkanGSTrainer::commitParamMasks() {
    if (per_gaussian_param_masks_host_.empty()) {
        per_gaussian_param_mask_count_ = 0u;
        return;
    }
    const size_t n = per_gaussian_param_masks_host_.size();
    // Keep dispatch disabled by the alignment check if the replacement upload fails.
    invalidateParamMaskAlignment();
    HOST_GUARD;
    resizeDeviceBuffer(per_gaussian_param_masks_buf_, n);
    uploadDeviceSlice(per_gaussian_param_masks_buf_.deviceBuffer, 0, per_gaussian_param_masks_host_.data(), n * sizeof(uint32_t));
    per_gaussian_param_mask_count_ = n;
}

void VulkanGSTrainer::invalidateParamMaskAlignment() {
    per_gaussian_param_mask_count_ = std::numeric_limits<size_t>::max();
}

void VulkanGSTrainer::requireAlignedParamMasks(size_t num_splats) const {
    if (per_gaussian_param_mask_count_ != per_gaussian_param_masks_host_.size() ||
        (per_gaussian_param_mask_count_ != 0u && per_gaussian_param_mask_count_ != num_splats)) {
        throw std::runtime_error("per-Gaussian permission masks are out of sync with splats");
    }
}

void VulkanGSTrainer::clear_per_gaussian_param_masks() {
    per_gaussian_param_mask_count_ = 0u;
    per_gaussian_param_masks_host_.clear();
}

void VulkanGSTrainer::refreshActiveIndicesFromParamMasks(size_t total_splats) {
    std::vector<uint32_t> active;
    active.reserve(total_splats);
    const size_t n_masked = std::min(per_gaussian_param_masks_host_.size(), total_splats);
    for (size_t i = 0; i < n_masked; ++i) {
        if (per_gaussian_param_masks_host_[i] != 0u) {
            active.push_back(static_cast<uint32_t>(i));
        }
    }
    for (size_t i = n_masked; i < total_splats; ++i) {
        active.push_back(static_cast<uint32_t>(i));
    }
    set_active_indices_gpu(active, total_splats);
}

void VulkanGSTrainer::reset_work_elimination_counters() {
    DEVICE_GUARD;
    clearDeviceBuffer(work_elim_counters_buf_, 4u);
    active_dispatch_steps_ = 0u;
    active_dispatch_splats_total_ = 0u;
    dense_dispatch_splats_total_ = 0u;
}

VulkanGSTrainer::WorkEliminationReceipt VulkanGSTrainer::get_work_elimination_host_state() const {
    WorkEliminationReceipt out{};
    out.native_per_gaussian_mask_active = (per_gaussian_param_mask_count_ > 0u);
    out.active_dispatch_steps = active_dispatch_steps_;
    out.active_dispatch_splats_total = active_dispatch_splats_total_;
    out.dense_dispatch_splats_total = dense_dispatch_splats_total_;
    out.active_index_dispatch_active =
        (use_active_index_dispatch_ && active_set_generation_ == map_generation_);
    out.current_active_splat_count = out.active_index_dispatch_active ? active_splat_count_ : 0u;
    return out;
}

void VulkanGSTrainer::recordWorkEliminationSnapshot(bool after_dispatch) {
    if (work_elim_counters_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        work_elim_counters_buf_.deviceSize() < 4u ||
        work_elim_host_buffer_ == VK_NULL_HANDLE) {
        throw std::logic_error("Checked optimizer work requires settled resident counter storage");
    }
    DEVICE_GUARD;
    if (!after_dispatch) {
        last_work_elim_recorded_ = false;
    }
    bufferMemoryBarrier({
        { work_elim_counters_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
    }, TRANSFER_READ);
    VkBufferCopy region = {};
    region.srcOffset = 0u;
    region.dstOffset = after_dispatch ? (4u * sizeof(uint32_t)) : 0u;
    region.size = 4u * sizeof(uint32_t);
    vkCmdCopyBuffer(
        command_buffer,
        work_elim_counters_buf_.deviceBuffer.buffer,
        work_elim_host_buffer_,
        1,
        &region
    );
    if (after_dispatch) {
        VkMemoryBarrier to_host = {};
        to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            command_buffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &to_host, 0, nullptr, 0, nullptr
        );
        last_work_elim_recorded_ = true;
    }
}

bool VulkanGSTrainer::readRecordedWorkEliminationCounters(uint32_t before_raw[4], uint32_t after_raw[4]) {
    if (!last_work_elim_recorded_ || work_elim_host_buffer_ == VK_NULL_HANDLE || work_elim_host_ptr_ == nullptr) {
        return false;
    }
    last_work_elim_recorded_ = false;
    VkMappedMemoryRange range = {};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = work_elim_host_memory_;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    const VkResult invalidated = vkInvalidateMappedMemoryRanges(device, 1, &range);
    if (requiresStrictResults() && invalidated != VK_SUCCESS) {
        throw std::runtime_error("Failed to invalidate work-elimination counter readback memory");
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int i = 0; i < 4; ++i) {
        before_raw[i] = work_elim_host_ptr_[i];
        after_raw[i] = work_elim_host_ptr_[4 + i];
    }
    return true;
}

bool VulkanGSTrainer::has_any_frozen_invisible_splat() const {
    if (frozen_invisible_cache_gen_ == map_generation_ &&
        frozen_invisible_cache_size_ == splat_states.size()) {
        return frozen_invisible_cache_val_;
    }
    bool found = false;
    for (uint32_t st : splat_states) {
        if (st != 0xFFFFFFFFu && (st & 0x00040000u) != 0u) {
            found = true;
            break;
        }
    }
    frozen_invisible_cache_gen_ = map_generation_;
    frozen_invisible_cache_size_ = splat_states.size();
    frozen_invisible_cache_val_ = found;
    return found;
}

VulkanGSTrainer::WorkEliminationReceipt VulkanGSTrainer::get_work_elimination_receipt(
    bool after_transfer_write, bool charge_readback
) {
    WorkEliminationReceipt out{};
    out.native_per_gaussian_mask_active = (per_gaussian_param_mask_count_ > 0u);
    out.active_dispatch_steps = active_dispatch_steps_;
    out.active_dispatch_splats_total = active_dispatch_splats_total_;
    out.dense_dispatch_splats_total = dense_dispatch_splats_total_;
    out.active_index_dispatch_active =
        (use_active_index_dispatch_ && active_set_generation_ == map_generation_);
    out.current_active_splat_count = out.active_index_dispatch_active ? active_splat_count_ : 0u;
    if (work_elim_counters_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        work_elim_counters_buf_.deviceSize() < 4u ||
        commandBatchInProgress) {
        if (charge_readback)
            throw std::logic_error("Checked optimizer work requires settled resident counter storage");
        return out;
    }
    uint32_t raw[4] = {0u, 0u, 0u, 0u};
    auto& fences = PerfTimer::work_counters.fence_waits_total;
    const uint64_t fences_before = fences;
    const auto source = charge_readback ? DeviceReadbackSource::TransferAndComputeWrite
        : (after_transfer_write ? DeviceReadbackSource::TransferWrite : DeviceReadbackSource::NoBarrier);
    downloadDeviceSlice(work_elim_counters_buf_.deviceBuffer, 0u, raw, sizeof(raw), source);
    if (!charge_readback)
        fences = fences_before;
    out.skipped_adam_ops = static_cast<uint64_t>(raw[0]);
    out.executed_adam_ops = static_cast<uint64_t>(raw[1]);
    out.skipped_grad_ops = static_cast<uint64_t>(raw[2]);
    out.executed_grad_ops = static_cast<uint64_t>(raw[3]);
    return out;
}

VulkanGSTrainer::AgoActiveSetSummary VulkanGSTrainer::select_ago_active_set_gpu(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    float gain_threshold,
    float newborn_warmup_steps,
    bool exclude_frozen
) {
    const size_t n = buffers.num_splats;
    AgoActiveSetSummary summary{};
    summary.num_gaussians = static_cast<uint32_t>(n);
    summary.gain_threshold = gain_threshold;
    if (n == 0) {
        invalidateActiveIndexDispatch();
        active_set_generation_ = map_generation_;
        summary.active_fraction = 0.0f;
        last_ago_summary_ = summary;
        ago_prev_mean_gain_ = 0.0f;
        return summary;
    }

    ensureGroupBuffersOnDevice(buffers, n);
    if (ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_telemetry_buf_.deviceSize() < 8 * n) {
        DEVICE_GUARD;
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * n, true);
    }
    if (active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || active_indices_buf_.deviceSize() < n) {
        resizeDeviceBuffer(active_indices_buf_, n);
    }
    if (ago_select_summary_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_select_summary_buf_.deviceSize() < 5) {
        resizeDeviceBuffer(ago_select_summary_buf_, 5);
    }

    uint32_t raw_summary[4] = {0u, 0u, 0u, 0u};
    allocStagingBuffer(sizeof(raw_summary));
    {
        std::lock_guard<std::mutex> lock(stager.mutex);
        {
            DEVICE_GUARD;
            vkCmdFillBuffer(
                command_buffer,
                ago_select_summary_buf_.deviceBuffer.buffer,
                0,
                5 * sizeof(uint32_t),
                0u
            );

            Uniform32_t u[10];
            u[0].u = static_cast<uint32_t>(n);
            u[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
            u[2].u = config.mcmc_protect_structural_groups ? 1u : 0u;
            u[3].u = exclude_frozen ? 1u : 0u;
            u[4].f = gain_threshold;
            u[5].f = newborn_warmup_steps;
            u[6].u = 0u;  // mode 0: legacy threshold
            u[7].u = 0u;
            u[8].u = 0u;
            u[9].u = 0u;

            bufferMemoryBarrier({
                { ago_select_summary_buf_.deviceBuffer, TRANSFER_WRITE },
                { ago_telemetry_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { active_indices_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);

            executeCompute(
                {{n, 256}},
                &u, sizeof(u),
                pipeline_ago_select_active_set,
                {
                    ago_telemetry_buf_.deviceBuffer,
                    buffers.splat_state.deviceBuffer,
                    buffers.group_ids.deviceBuffer,
                    buffers.group_state.deviceBuffer,
                    active_indices_buf_.deviceBuffer,
                    ago_select_summary_buf_.deviceBuffer,
                }
            );

            bufferMemoryBarrier({
                { active_indices_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { ago_select_summary_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_COMPUTE_SHADER_READ_WRITE);

            VkBufferCopy copy_region{};
            copy_region.srcOffset = 0;
            copy_region.dstOffset = 0;
            copy_region.size = sizeof(raw_summary);
            vkCmdCopyBuffer(
                command_buffer,
                ago_select_summary_buf_.deviceBuffer.buffer,
                stager.buffer,
                1,
                &copy_region
            );
        }
        HOST_GUARD;
        void* mapped = nullptr;
        vkMapMemory(device, stager.memory, 0, sizeof(raw_summary), 0, &mapped);
        memcpy(raw_summary, mapped, sizeof(raw_summary));
        vkUnmapMemory(device, stager.memory);
    }

    const uint32_t active_cnt = std::min<uint32_t>(raw_summary[0], static_cast<uint32_t>(n));
    float total_gain = 0.0f;
    float max_gain = 0.0f;
    memcpy(&total_gain, &raw_summary[1], sizeof(float));
    const uint32_t eligible_cnt = std::min<uint32_t>(raw_summary[2], static_cast<uint32_t>(n));
    memcpy(&max_gain, &raw_summary[3], sizeof(float));
    if (!std::isfinite(total_gain) || total_gain < 0.0f)
        total_gain = 0.0f;
    if (!std::isfinite(max_gain) || max_gain < 0.0f)
        max_gain = 0.0f;

    const float mean_gain = (eligible_cnt > 0u)
        ? (total_gain / static_cast<float>(eligible_cnt))
        : 0.0f;

    active_set_generation_ = map_generation_;
    if (active_cnt == 0u) {
        // Cleanly fall back to full dispatch so training never stalls on an empty active set
        active_splat_count_ = 0u;
        use_active_index_dispatch_ = false;
        summary.active_count = 0u;
        summary.active_fraction = 0.0f;
        summary.fell_back_to_full = true;
    } else if (active_cnt < static_cast<uint32_t>(n)) {
        active_splat_count_ = active_cnt;
        use_active_index_dispatch_ = true;
        summary.active_count = active_cnt;
        summary.active_fraction = static_cast<float>(active_cnt) / static_cast<float>(n);
        summary.fell_back_to_full = false;
    } else {
        active_splat_count_ = static_cast<uint32_t>(n);
        use_active_index_dispatch_ = false;
        summary.active_count = static_cast<uint32_t>(n);
        summary.active_fraction = 1.0f;
        summary.fell_back_to_full = false;
    }

    summary.eligible_count = eligible_cnt;
    summary.total_predicted_gain = total_gain;
    summary.mean_predicted_gain = mean_gain;
    summary.max_predicted_gain = max_gain;

    last_ago_summary_ = summary;
    ago_prev_mean_gain_ = mean_gain;
    return summary;
}

VulkanGSTrainer::AgoActiveSetSummary VulkanGSTrainer::select_ago_adaptive_active_set_gpu(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    float target_gain_ratio,
    float newborn_warmup_steps,
    bool exclude_frozen
) {
    const float ratio = std::isfinite(target_gain_ratio) ? std::max(0.0f, target_gain_ratio) : 0.0f;
    const float thr = std::max(0.0f, ago_prev_mean_gain_ * ratio);
    return select_ago_active_set_gpu(config, buffers, thr, newborn_warmup_steps, exclude_frozen);
}

VulkanGSTrainer::AgoActiveSetSummary VulkanGSTrainer::select_ago_exact_k_gpu(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    float target_fraction,
    float newborn_warmup_steps,
    bool exclude_frozen
) {
    const size_t n = buffers.num_splats;
    const float frac = std::isfinite(target_fraction) ? std::clamp(target_fraction, 0.0f, 1.0f) : 0.0f;
    AgoActiveSetSummary summary{};
    summary.num_gaussians = static_cast<uint32_t>(n);
    if (n == 0) {
        invalidateActiveIndexDispatch();
        active_set_generation_ = map_generation_;
        summary.active_fraction = 0.0f;
        last_ago_summary_ = summary;
        ago_prev_mean_gain_ = 0.0f;
        return summary;
    }

    ensureGroupBuffersOnDevice(buffers, n);
    if (ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_telemetry_buf_.deviceSize() < 8 * n) {
        DEVICE_GUARD;
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * n, true);
    }
    if (active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || active_indices_buf_.deviceSize() < n) {
        resizeDeviceBuffer(active_indices_buf_, n);
    }
    if (ago_select_summary_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_select_summary_buf_.deviceSize() < 5) {
        resizeDeviceBuffer(ago_select_summary_buf_, 5);
    }
    static constexpr size_t kHistWords = 4u + 512u;  // 16-byte header + 256 mature + 256 newborn bins (2064 B)
    if (ago_hist_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_hist_buf_.deviceSize() < kHistWords) {
        resizeDeviceBuffer(ago_hist_buf_, kHistWords);
    }

    Uniform32_t u[10];
    u[0].u = static_cast<uint32_t>(n);
    u[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
    u[2].u = config.mcmc_protect_structural_groups ? 1u : 0u;
    u[3].u = exclude_frozen ? 1u : 0u;
    u[4].f = 0.0f;
    u[5].f = newborn_warmup_steps;
    u[6].u = 0u;
    u[7].u = 0u;
    u[8].u = 0u;
    u[9].u = 0u;

    // Pass 1: 256-bin log-gain histogram (mature + newborn) + 16-byte summary (2064 B readback)
    uint32_t raw_hist[kHistWords] = {};
    allocStagingBuffer(sizeof(raw_hist));
    {
        std::lock_guard<std::mutex> lock(stager.mutex);
        {
            DEVICE_GUARD;
            vkCmdFillBuffer(
                command_buffer,
                ago_hist_buf_.deviceBuffer.buffer,
                0,
                sizeof(raw_hist),
                0u
            );

            bufferMemoryBarrier({
                { ago_hist_buf_.deviceBuffer, TRANSFER_WRITE },
                { ago_telemetry_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);

            executeCompute(
                {{n, 256}},
                &u, sizeof(u),
                pipeline_ago_gain_histogram,
                {
                    ago_telemetry_buf_.deviceBuffer,
                    buffers.splat_state.deviceBuffer,
                    buffers.group_ids.deviceBuffer,
                    buffers.group_state.deviceBuffer,
                    ago_hist_buf_.deviceBuffer,
                }
            );

            bufferMemoryBarrier({
                { ago_hist_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_COMPUTE_SHADER_READ_WRITE);

            VkBufferCopy copy_region{};
            copy_region.srcOffset = 0;
            copy_region.dstOffset = 0;
            copy_region.size = sizeof(raw_hist);
            vkCmdCopyBuffer(
                command_buffer,
                ago_hist_buf_.deviceBuffer.buffer,
                stager.buffer,
                1,
                &copy_region
            );
        }
        HOST_GUARD;
        void* mapped = nullptr;
        vkMapMemory(device, stager.memory, 0, sizeof(raw_hist), 0, &mapped);
        memcpy(raw_hist, mapped, sizeof(raw_hist));
        vkUnmapMemory(device, stager.memory);
    }

    const uint32_t eligible_cnt = std::min<uint32_t>(raw_hist[0], static_cast<uint32_t>(n));
    float total_gain = 0.0f;
    float max_gain = 0.0f;
    memcpy(&total_gain, &raw_hist[1], sizeof(float));
    const uint32_t newborn_cnt = std::min<uint32_t>(raw_hist[2], eligible_cnt);
    memcpy(&max_gain, &raw_hist[3], sizeof(float));
    if (!std::isfinite(total_gain) || total_gain < 0.0f)
        total_gain = 0.0f;
    if (!std::isfinite(max_gain) || max_gain < 0.0f)
        max_gain = 0.0f;

    const float mean_gain = (eligible_cnt > 0u)
        ? (total_gain / static_cast<float>(eligible_cnt))
        : 0.0f;

    uint32_t target_k = 0u;
    if (eligible_cnt > 0u && frac > 0.0f) {
        if (frac >= 1.0f) {
            target_k = eligible_cnt;
        } else {
            const long rounded = std::lround(static_cast<double>(frac) * static_cast<double>(eligible_cnt));
            target_k = static_cast<uint32_t>(std::clamp<long>(rounded, 1L, static_cast<long>(eligible_cnt)));
        }
    }

    summary.eligible_count = eligible_cnt;
    summary.total_predicted_gain = total_gain;
    summary.mean_predicted_gain = mean_gain;
    summary.max_predicted_gain = max_gain;
    active_set_generation_ = map_generation_;

    if (target_k == 0u) {
        active_splat_count_ = 0u;
        use_active_index_dispatch_ = false;
        summary.active_count = 0u;
        summary.active_fraction = 0.0f;
        summary.gain_threshold = max_gain;
        summary.fell_back_to_full = true;
        last_ago_summary_ = summary;
        ago_prev_mean_gain_ = mean_gain;
        return summary;
    }

    if (target_k >= static_cast<uint32_t>(n)) {
        active_splat_count_ = static_cast<uint32_t>(n);
        use_active_index_dispatch_ = false;
        summary.active_count = static_cast<uint32_t>(n);
        summary.active_fraction = 1.0f;
        summary.gain_threshold = 0.0f;
        summary.fell_back_to_full = false;
        last_ago_summary_ = summary;
        ago_prev_mean_gain_ = mean_gain;
        return summary;
    }

    // Solve exact quantile cut (mode, cutoff_bin, boundary_quota) from the 512-bin histogram
    auto bin_to_threshold = [](uint32_t b) -> float {
        if (b == 0u) return 0.0f;
        const float log2_val = -30.0f + (static_cast<float>(b - 1u) / 254.0f) * 40.0f;
        return std::exp2(log2_val);
    };

    uint32_t mode = 1u;
    uint32_t cutoff_bin = 0u;
    uint32_t boundary_quota = 0u;
    float gain_thr = 0.0f;

    if (newborn_cnt <= target_k) {
        mode = 1u;
        const uint32_t k_mature = target_k - newborn_cnt;
        if (k_mature == 0u) {
            cutoff_bin = 256u;
            boundary_quota = 0u;
            gain_thr = max_gain;
        } else {
            const uint32_t* mature_hist = &raw_hist[4];
            uint32_t cum = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = mature_hist[b];
                if (cum + c >= k_mature) {
                    cutoff_bin = static_cast<uint32_t>(b);
                    boundary_quota = k_mature - cum;
                    break;
                }
                cum += c;
            }
            gain_thr = bin_to_threshold(cutoff_bin);
        }
    } else {
        mode = 2u;
        const uint32_t* nb_hist = &raw_hist[4 + 256];
        uint32_t cum = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = nb_hist[b];
            if (cum + c >= target_k) {
                cutoff_bin = static_cast<uint32_t>(b);
                boundary_quota = target_k - cum;
                break;
            }
            cum += c;
        }
        gain_thr = bin_to_threshold(cutoff_bin);
    }

    // Pass 2: Asynchronous GPU compaction of exact K indices (no second host readback)
    u[4].f = gain_thr;
    u[6].u = mode;
    u[7].u = cutoff_bin;
    u[8].u = boundary_quota;
    u[9].u = 0u;

    {
        DEVICE_GUARD;
        vkCmdFillBuffer(
            command_buffer,
            ago_select_summary_buf_.deviceBuffer.buffer,
            0,
            5 * sizeof(uint32_t),
            0u
        );

        bufferMemoryBarrier({
            { ago_select_summary_buf_.deviceBuffer, TRANSFER_WRITE },
            { active_indices_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        executeCompute(
            {{n, 256}},
            &u, sizeof(u),
            pipeline_ago_select_active_set,
            {
                ago_telemetry_buf_.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                active_indices_buf_.deviceBuffer,
                ago_select_summary_buf_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { active_indices_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            { ago_select_summary_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, TRANSFER_COMPUTE_SHADER_READ_WRITE);
    }

    active_splat_count_ = target_k;
    use_active_index_dispatch_ = true;
    use_ago_indirect_dispatch_ = false;
    summary.active_count = target_k;
    summary.active_fraction = static_cast<float>(target_k) / static_cast<float>(n);
    summary.gain_threshold = gain_thr;
    summary.fell_back_to_full = false;

    last_ago_summary_ = summary;
    ago_prev_mean_gain_ = mean_gain;
    return summary;
}

void VulkanGSTrainer::ensureAgoSelectionBuffers(VulkanGSPipelineBuffers& buffers) {
    const size_t n = buffers.num_splats;
    static constexpr size_t kHistWords = 4u + 512u;
    static constexpr size_t kCutoffIndirectWords = 12u;

    if (ago_cutoff_indirect_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        ago_cutoff_indirect_buf_.deviceSize() < kCutoffIndirectWords) {
        resizeDeviceBuffer(ago_cutoff_indirect_buf_, kCutoffIndirectWords);
    }
    if (n == 0) {
        return;
    }
    ensureGroupBuffersOnDevice(buffers, n);
    if (ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_telemetry_buf_.deviceSize() < 8 * n) {
        DEVICE_GUARD;
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * n, true);
    }
    const size_t padded_indices = _CEIL_ROUND(n, SUBGROUP_SIZE);
    if (active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || active_indices_buf_.deviceSize() < padded_indices) {
        resizeDeviceBuffer(active_indices_buf_, padded_indices);
    }
    if (ago_select_summary_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_select_summary_buf_.deviceSize() < 5) {
        resizeDeviceBuffer(ago_select_summary_buf_, 5);
    }
    if (ago_hist_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_hist_buf_.deviceSize() < kHistWords) {
        resizeDeviceBuffer(ago_hist_buf_, kHistWords);
    }

    // Pre-update AGO descriptor sets outside an active command batch to prevent mid-batch HOST_GUARD splits.
    if (!isCommandBatchInProgress()) {
        const std::vector<_VulkanBuffer> hist_bufs = {
            ago_telemetry_buf_.deviceBuffer,
            buffers.splat_state.deviceBuffer,
            buffers.group_ids.deviceBuffer,
            buffers.group_state.deviceBuffer,
            ago_hist_buf_.deviceBuffer,
        };
        if (pipeline_ago_gain_histogram.buffers != hist_bufs) {
            updateComputeDescriptorSet(pipeline_ago_gain_histogram, hist_bufs);
            pipeline_ago_gain_histogram.buffers = hist_bufs;
        }
        const std::vector<_VulkanBuffer> cutoff_bufs = {
            ago_hist_buf_.deviceBuffer,
            ago_cutoff_indirect_buf_.deviceBuffer,
        };
        if (pipeline_ago_histogram_cutoff.buffers != cutoff_bufs) {
            updateComputeDescriptorSet(pipeline_ago_histogram_cutoff, cutoff_bufs);
            pipeline_ago_histogram_cutoff.buffers = cutoff_bufs;
        }
        const std::vector<_VulkanBuffer> sel_bufs = {
            ago_telemetry_buf_.deviceBuffer,
            buffers.splat_state.deviceBuffer,
            buffers.group_ids.deviceBuffer,
            buffers.group_state.deviceBuffer,
            active_indices_buf_.deviceBuffer,
            ago_select_summary_buf_.deviceBuffer,
            ago_cutoff_indirect_buf_.deviceBuffer,
        };
        if (pipeline_ago_select_active_set_indirect.buffers != sel_bufs) {
            updateComputeDescriptorSet(pipeline_ago_select_active_set_indirect, sel_bufs);
            pipeline_ago_select_active_set_indirect.buffers = sel_bufs;
        }
    }
}

void VulkanGSTrainer::select_ago_active_set_gpu_async(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    float target_fraction,
    float newborn_warmup_steps,
    bool exclude_frozen,
    uint32_t max_budget_splats,
    uint32_t selection_mode,
    float budget_cost_units
) {
    const size_t n = buffers.num_splats;
    const float frac = std::isfinite(target_fraction) ? std::clamp(target_fraction, 0.0f, 1.0f) : 0.0f;
    static constexpr size_t kHistWords = 4u + 512u;
    static constexpr size_t kCutoffIndirectWords = 12u;

    ensureAgoSelectionBuffers(buffers);

    if (n == 0) {
        DEVICE_GUARD;
        vkCmdFillBuffer(
            command_buffer,
            ago_cutoff_indirect_buf_.deviceBuffer.buffer,
            0,
            kCutoffIndirectWords * sizeof(uint32_t),
            0u
        );
        VkBufferMemoryBarrier empty_barrier{};
        empty_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        empty_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        empty_barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        empty_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        empty_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        empty_barrier.buffer = ago_cutoff_indirect_buf_.deviceBuffer.buffer;
        empty_barrier.offset = 0;
        empty_barrier.size = kCutoffIndirectWords * sizeof(uint32_t);
        vkCmdPipelineBarrier(
            command_buffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 1, &empty_barrier, 0, nullptr
        );
        active_splat_count_ = 0u;
        use_active_index_dispatch_ = true;
        use_ago_indirect_dispatch_ = true;
        active_set_generation_ = map_generation_;
        return;
    }

    const size_t padded_indices = _CEIL_ROUND(n, SUBGROUP_SIZE);

    Uniform32_t u_sel[10];
    u_sel[0].u = static_cast<uint32_t>(n);
    u_sel[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
    u_sel[2].u = config.mcmc_protect_structural_groups ? 1u : 0u;
    u_sel[3].u = exclude_frozen ? 1u : 0u;
    u_sel[4].f = 0.0f;
    u_sel[5].f = newborn_warmup_steps;
    u_sel[6].u = 0u;
    u_sel[7].u = 0u;
    u_sel[8].u = 0u;
    u_sel[9].u = 0u;

    Uniform32_t u_cut[6];
    u_cut[0].u = static_cast<uint32_t>(n);
    u_cut[1].u = static_cast<uint32_t>(SUBGROUP_SIZE);
    u_cut[2].f = frac;
    u_cut[3].u = max_budget_splats;
    u_cut[4].u = selection_mode;
    u_cut[5].f = (std::isfinite(budget_cost_units) && budget_cost_units > 0.0f) ? budget_cost_units : 0.0f;

    // Single non-blocking command batch: histogram -> on-device cutoff -> indirect compaction.
    // ZERO synchronous host readbacks.
    const bool outer_batch = isCommandBatchInProgress();
    const bool profile_sel = ago_stage_profiling_enabled_;
    {
        DEVICE_GUARD;
        if (profile_sel) {
            resetAgoTimestamps(kStageQ_AgoSelStart, 2u);
            writeAgoTimestamp(kStageQ_AgoSelStart, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }

        vkCmdFillBuffer(
            command_buffer,
            ago_hist_buf_.deviceBuffer.buffer,
            0,
            kHistWords * sizeof(uint32_t),
            0u
        );
        vkCmdFillBuffer(
            command_buffer,
            ago_select_summary_buf_.deviceBuffer.buffer,
            0,
            5 * sizeof(uint32_t),
            0u
        );
        vkCmdFillBuffer(
            command_buffer,
            ago_cutoff_indirect_buf_.deviceBuffer.buffer,
            0,
            kCutoffIndirectWords * sizeof(uint32_t),
            0u
        );
        // Sentinel-fill active_indices with 0xFFFFFFFF so tail threads in the final
        // indirect workgroup exit cleanly without needing a host-side count.
        vkCmdFillBuffer(
            command_buffer,
            active_indices_buf_.deviceBuffer.buffer,
            0,
            padded_indices * sizeof(uint32_t),
            0xFFFFFFFFu
        );

        bufferMemoryBarrier({
            { ago_hist_buf_.deviceBuffer, TRANSFER_WRITE },
            { ago_select_summary_buf_.deviceBuffer, TRANSFER_WRITE },
            { ago_cutoff_indirect_buf_.deviceBuffer, TRANSFER_WRITE },
            { active_indices_buf_.deviceBuffer, TRANSFER_WRITE },
            { ago_telemetry_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        // Pass 1: 256-bin log-gain histogram (mature + newborn)
        executeCompute(
            {{n, 256}},
            &u_sel, sizeof(u_sel),
            pipeline_ago_gain_histogram,
            {
                ago_telemetry_buf_.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                ago_hist_buf_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { ago_hist_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ);

        // Pass 2: 1-workgroup (256-thread) on-device reverse prefix-sum cutoff & VkDispatchIndirectCommand
        executeCompute(
            {{256, 256}},
            &u_cut, sizeof(u_cut),
            pipeline_ago_histogram_cutoff,
            {
                ago_hist_buf_.deviceBuffer,
                ago_cutoff_indirect_buf_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { ago_cutoff_indirect_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ);

        // Pass 3: GPU-native compaction reading cutoff parameters directly from ago_cutoff_indirect_buf_
        executeCompute(
            {{n, 256}},
            &u_sel, sizeof(u_sel),
            pipeline_ago_select_active_set_indirect,
            {
                ago_telemetry_buf_.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                active_indices_buf_.deviceBuffer,
                ago_select_summary_buf_.deviceBuffer,
                ago_cutoff_indirect_buf_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { active_indices_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            { ago_select_summary_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, TRANSFER_COMPUTE_SHADER_READ_WRITE);

        VkBufferMemoryBarrier indirect_barrier{};
        indirect_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        indirect_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        indirect_barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        indirect_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        indirect_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        indirect_barrier.buffer = ago_cutoff_indirect_buf_.deviceBuffer.buffer;
        indirect_barrier.offset = 0;
        indirect_barrier.size = kCutoffIndirectWords * sizeof(uint32_t);
        vkCmdPipelineBarrier(
            command_buffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 1, &indirect_barrier, 0, nullptr
        );
        if (profile_sel) {
            writeAgoTimestamp(kStageQ_AgoSelEnd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }
    }
    if (profile_sel && !outer_batch) {
        collectAgoSelectionStageTiming();
    }

    active_splat_count_ = static_cast<uint32_t>(n);
    use_active_index_dispatch_ = true;
    use_ago_indirect_dispatch_ = true;
    active_set_generation_ = map_generation_;
}

VulkanGSTrainer::AgoCutoffIndirectState VulkanGSTrainer::get_ago_cutoff_indirect_state() {
    AgoCutoffIndirectState out{};
    static constexpr size_t kCutoffIndirectWords = 12u;
    if (ago_cutoff_indirect_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        ago_cutoff_indirect_buf_.deviceSize() < kCutoffIndirectWords) {
        return out;
    }
    uint32_t raw[kCutoffIndirectWords] = {};
    allocStagingBuffer(sizeof(raw));
    {
        std::lock_guard<std::mutex> lock(stager.mutex);
        {
            DEVICE_GUARD;
            bufferMemoryBarrier({
                { ago_cutoff_indirect_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_READ);
            VkBufferCopy copy_region{};
            copy_region.srcOffset = 0;
            copy_region.dstOffset = 0;
            copy_region.size = sizeof(raw);
            vkCmdCopyBuffer(
                command_buffer,
                ago_cutoff_indirect_buf_.deviceBuffer.buffer,
                stager.buffer,
                1,
                &copy_region
            );
        }
        HOST_GUARD;
        void* mapped = nullptr;
        vkMapMemory(device, stager.memory, 0, sizeof(raw), 0, &mapped);
        memcpy(raw, mapped, sizeof(raw));
        vkUnmapMemory(device, stager.memory);
    }
    out.group_count_x = raw[0];
    out.group_count_y = raw[1];
    out.group_count_z = raw[2];
    out.cutoff_bin = raw[3];
    out.boundary_quota = raw[4];
    out.selected_count = raw[5];
    out.active_set_state = raw[6];
    out.selection_mode = raw[7];
    out.eligible_count = raw[8];
    out.newborn_count = raw[9];
    memcpy(&out.total_predicted_gain, &raw[10], sizeof(float));
    memcpy(&out.max_predicted_gain, &raw[11], sizeof(float));
    return out;
}

std::vector<VulkanGSTrainer::AgoRegionPriorityVector>
VulkanGSTrainer::compute_ago_region_priority_vectors(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    float split_scale_thresh,
    float split_grad_thresh,
    float prune_opacity_thresh,
    float merge_scale_thresh,
    float newborn_warmup_steps
) {
    std::vector<AgoRegionPriorityVector> result;
    const size_t n = buffers.num_splats;
    if (n == 0) {
        return result;
    }

    const auto sizes = dispatchAgoRegionPriorityPass(
        config, buffers, 0u, 0u,
        split_scale_thresh, split_grad_thresh, prune_opacity_thresh,
        merge_scale_thresh, newborn_warmup_steps
    );
    std::vector<uint32_t> raw(sizes.first, 0u);
    downloadDeviceSlice(ago_region_accum_buf_.deviceBuffer, 0, raw.data(), sizes.first * sizeof(uint32_t));

    const uint32_t num_groups = static_cast<uint32_t>(buffers.group_state.deviceSize());
    const uint32_t num_regions = static_cast<uint32_t>(sizes.first / 8u);
    std::vector<uint32_t> host_group_state(num_groups, 0u);
    if (num_groups > 0u) {
        downloadDeviceSlice(
            buffers.group_state.deviceBuffer,
            0,
            host_group_state.data(),
            static_cast<size_t>(num_groups) * sizeof(uint32_t)
        );
    }

    static constexpr float kInvFixed = 1.0f / 10000.0f;
    for (uint32_t r = 0; r < num_regions; ++r) {
        const size_t base = static_cast<size_t>(r) * 8u;
        const uint32_t splat_cnt = raw[base + 0u];
        if (splat_cnt == 0u) {
            continue;
        }
        const uint32_t elig_cnt = raw[base + 1u];
        const float inv_n = kInvFixed / static_cast<float>(std::max<uint32_t>(splat_cnt, 1u));
        AgoRegionPriorityVector v{};
        v.region_id = r;
        v.splat_count = splat_cnt;
        v.eligible_count = elig_cnt;
        v.u_geom = static_cast<float>(raw[base + 2u]) * inv_n;
        v.u_app = static_cast<float>(raw[base + 3u]) * inv_n;
        v.u_split = static_cast<float>(raw[base + 4u]) * inv_n;
        v.u_birth = static_cast<float>(raw[base + 5u]) * inv_n;
        v.u_merge = static_cast<float>(raw[base + 6u]) * inv_n;
        v.u_corr = static_cast<float>(raw[base + 7u]) * inv_n;

        const float comps[6] = { v.u_geom, v.u_app, v.u_split, v.u_birth, v.u_merge, v.u_corr };
        uint32_t dom = 0u;
        float best = comps[0];
        for (uint32_t k = 1u; k < 6u; ++k) {
            if (comps[k] > best) {
                best = comps[k];
                dom = k;
            }
        }
        v.dominant_op = dom;

        uint32_t flags = 0u;
        if (elig_cnt > 0u) flags |= 1u;
        const uint32_t gs = (r < num_groups) ? host_group_state[r] : 0u;
        if (gs == 2u) flags |= 2u;  // FROZEN / LOCKED
        if (gs == 3u) flags |= 4u;  // RETRACTED
        if (v.u_split > 0.0f) flags |= 8u;
        if (v.u_merge > 0.0f) flags |= 16u;
        v.eligibility_flags = flags;
        result.push_back(v);
    }
    return result;
}

std::pair<size_t, size_t> VulkanGSTrainer::dispatchAgoRegionPriorityPass(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    uint32_t max_split,
    uint32_t max_prune,
    float split_scale_thresh,
    float split_grad_thresh,
    float prune_opacity_thresh,
    float merge_scale_thresh,
    float newborn_warmup_steps
) {
    const size_t n = buffers.num_splats;
    ensureGroupBuffersOnDevice(buffers, n);
    if (ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_telemetry_buf_.deviceSize() < 8 * n) {
        DEVICE_GUARD;
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * n, true);
    }

    const uint32_t num_groups = static_cast<uint32_t>(buffers.group_state.deviceSize());
    const uint32_t num_regions = std::max<uint32_t>(1u, std::min<uint32_t>(num_groups, 1024u));
    const size_t accum_words = static_cast<size_t>(num_regions) * 8u;
    const size_t cand_words = std::max<size_t>(4u, 2u + static_cast<size_t>(max_split) + static_cast<size_t>(max_prune));
    if (ago_region_accum_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        ago_region_accum_buf_.deviceSize() < accum_words) {
        resizeDeviceBuffer(ago_region_accum_buf_, accum_words);
    }
    if (ago_structural_cand_buf_.deviceBuffer.buffer == VK_NULL_HANDLE ||
        ago_structural_cand_buf_.deviceSize() < cand_words) {
        resizeDeviceBuffer(ago_structural_cand_buf_, cand_words);
    }

    Uniform32_t u[12];
    u[0].u = static_cast<uint32_t>(n);
    u[1].u = num_regions;
    u[2].u = num_groups;
    u[3].u = (config.mcmc_protect_structural_groups || config.external_strategy_mode) ? 1u : 0u;
    u[4].u = max_split;
    u[5].u = max_prune;
    u[6].f = split_scale_thresh;
    u[7].f = split_grad_thresh;
    u[8].f = prune_opacity_thresh;
    u[9].f = merge_scale_thresh;
    u[10].f = newborn_warmup_steps;
    u[11].u = 0u;

    {
        DEVICE_GUARD;
        vkCmdFillBuffer(
            command_buffer, ago_region_accum_buf_.deviceBuffer.buffer, 0,
            accum_words * sizeof(uint32_t), 0u
        );
        vkCmdFillBuffer(
            command_buffer, ago_structural_cand_buf_.deviceBuffer.buffer, 0,
            cand_words * sizeof(uint32_t), 0u
        );
        bufferMemoryBarrier({
            { ago_region_accum_buf_.deviceBuffer, TRANSFER_WRITE },
            { ago_structural_cand_buf_.deviceBuffer, TRANSFER_WRITE },
            { ago_telemetry_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        executeCompute(
            {{n, 256}},
            &u, sizeof(u),
            pipeline_ago_region_vector_priority,
            {
                ago_telemetry_buf_.deviceBuffer,
                buffers.scales_opacs.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                ago_region_accum_buf_.deviceBuffer,
                ago_structural_cand_buf_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { ago_region_accum_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
            { ago_structural_cand_buf_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, TRANSFER_READ);
    }
    return { accum_words, cand_words };
}

VulkanGSTrainer::AgoStructuralCandidates
VulkanGSTrainer::compute_ago_structural_candidates(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    uint32_t max_split,
    uint32_t max_prune,
    float split_scale_thresh,
    float split_grad_thresh,
    float prune_opacity_thresh,
    float merge_scale_thresh,
    float newborn_warmup_steps
) {
    AgoStructuralCandidates out{};
    if (buffers.num_splats == 0 || (max_split == 0u && max_prune == 0u)) {
        return out;
    }

    const auto sizes = dispatchAgoRegionPriorityPass(
        config, buffers, max_split, max_prune,
        split_scale_thresh, split_grad_thresh, prune_opacity_thresh,
        merge_scale_thresh, newborn_warmup_steps
    );
    std::vector<uint32_t> raw(sizes.second, 0u);
    downloadDeviceSlice(ago_structural_cand_buf_.deviceBuffer, 0, raw.data(), sizes.second * sizeof(uint32_t));

    out.split_candidates_total = raw[0];
    out.prune_candidates_total = raw[1];
    const uint32_t n_split = std::min(out.split_candidates_total, max_split);
    const uint32_t n_prune = std::min(out.prune_candidates_total, max_prune);
    out.split_candidate_indices.assign(raw.begin() + 2u, raw.begin() + 2u + n_split);
    out.prune_candidate_indices.assign(
        raw.begin() + 2u + max_split,
        raw.begin() + 2u + max_split + n_prune
    );
    return out;
}

vksplat::ago::CompletionStatus VulkanGSTrainer::ago_execute_external_op(
    const TrainerConfig& config,
    VulkanGSPipelineBuffers& buffers,
    vksplat::ago::OperationType op,
    int32_t group_id
) {
    using vksplat::ago::CompletionStatus;
    using vksplat::ago::OperationType;
    if (!config.external_strategy_mode) {
        return CompletionStatus::REJECTED_INVALID;
    }
    switch (op) {
        case OperationType::FREEZE:
            if (group_id < 0) {
                return CompletionStatus::REJECTED_INVALID;
            }
            ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
            set_group_state(buffers, group_id, 2u);  // LOCKED (synced directly to GPU)
            return CompletionStatus::OK;
        case OperationType::REOPEN:
            if (group_id < 0) {
                return CompletionStatus::REJECTED_INVALID;
            }
            ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
            set_group_state(buffers, group_id, 0u);  // FREE (synced directly to GPU)
            return CompletionStatus::OK;
        case OperationType::RETRACT:
            if (group_id < 0) {
                return CompletionStatus::REJECTED_INVALID;
            }
            // Syncs group_state=3u to GPU and masks opacity to 0 so retracted splats disappear from renders.
            retract_group_sparse(buffers, group_id);
            return CompletionStatus::OK;
        case OperationType::PRUNE: {
            if (group_id < 0) {
                return CompletionStatus::REJECTED_INVALID;
            }
            // Mark retracted on GPU + compact surviving splats to free slots.
            retract_group_sparse(buffers, group_id);
            size_t surviving = 0u;
            for (size_t i = 0; i < buffers.num_splats; ++i) {
                const int32_t gid = (i < splat_group_ids.size()) ? splat_group_ids[i] : -1;
                const uint32_t st = (i < splat_states.size()) ? splat_states[i] : 0xFFFFFFFFu;
                const bool retracted = (gid >= 0 && static_cast<size_t>(gid) < buffers.group_state.size() &&
                                        buffers.group_state[static_cast<size_t>(gid)] == 3u) || (st == 4u);
                if (!retracted) {
                    ++surviving;
                }
            }
            if (surviving > 0u && surviving < buffers.num_splats && num_anchored_splats == 0u) {
                compact_retracted(buffers);
            }
            return CompletionStatus::OK;
        }
        case OperationType::REFINE:
            // Photometric refinement is handled by the active-set optimizer step.
            return CompletionStatus::OK;
        case OperationType::RELOCATE:
            if (buffers.num_splats == 0u) {
                return CompletionStatus::OK;
            }
            executeMCMCStrategyPass(config, buffers, /*do_relocate=*/true, /*do_add=*/false);
            return CompletionStatus::OK;
        case OperationType::SPLIT:
        case OperationType::CLONE:
            if (buffers.num_splats == 0u) {
                return CompletionStatus::OK;
            }
            executeMCMCStrategyPass(config, buffers, /*do_relocate=*/false, /*do_add=*/true);
            return CompletionStatus::OK;
        default:
            // Explicit error status rather than silently falling back to ADC/MCMC.
            return CompletionStatus::REJECTED_UNSUPPORTED;
    }
}

uint64_t VulkanGSTrainer::ago_offload_snapshot_to_ram(
    VulkanGSPipelineBuffers& buffers,
    bool evict_gpu
) {
    requireAlignedParamMasks(buffers.num_splats);
    HOST_GUARD;
    AgoRamSnapshot snap{};
    snap.num_splats = buffers.num_splats;
    snap.map_generation = map_generation_;
    snap.ago_last_step = ago_last_step_;
    snap.next_splat_uid = next_splat_uid_;

    auto download_raw = [this](const _VulkanBuffer& buf, std::vector<uint8_t>& out) {
        if (buf.buffer == VK_NULL_HANDLE || buf.size == 0u) {
            out.clear();
            return;
        }
        out.resize(buf.size);
        downloadDeviceSlice(buf, 0u, out.data(), buf.size);
    };

    download_raw(buffers.xyz_ws.deviceBuffer, snap.xyz_ws_bytes);
    download_raw(buffers.sh_coeffs.deviceBuffer, snap.sh_coeffs_bytes);
    download_raw(buffers.rotations.deviceBuffer, snap.rotations_bytes);
    download_raw(buffers.scales_opacs.deviceBuffer, snap.scales_opacs_bytes);
    download_raw(buffers.g_xyz_ws.deviceBuffer, snap.g_xyz_ws_bytes);
    download_raw(buffers.g_sh_coeffs_1.deviceBuffer, snap.g_sh_coeffs_1_bytes);
    download_raw(buffers.g_sh_coeffs_2.deviceBuffer, snap.g_sh_coeffs_2_bytes);
    download_raw(buffers.g_rotations.deviceBuffer, snap.g_rotations_bytes);
    download_raw(buffers.g_scales_opacs.deviceBuffer, snap.g_scales_opacs_bytes);

    snap.group_ids = splat_group_ids;
    snap.group_state.assign(buffers.group_state.begin(), buffers.group_state.end());
    snap.splat_state = splat_states;
    snap.splat_entity_ids = splat_entity_ids;
    snap.splat_uids = splat_uids;
    snap.splat_anchors_host = splat_anchors_host;
    snap.per_gaussian_param_masks = per_gaussian_param_masks_host_;

    const size_t snap_num_splats = snap.num_splats;
    const uint64_t id = next_ago_snapshot_id_++;
    ago_ram_snapshots_.emplace(id, std::move(snap));

    if (evict_gpu) {
        waitIdle();
        destroyBuffer(buffers.xyz_ws.deviceBuffer);
        destroyBuffer(buffers.sh_coeffs.deviceBuffer);
        destroyBuffer(buffers.rotations.deviceBuffer);
        destroyBuffer(buffers.scales_opacs.deviceBuffer);
        destroyBuffer(buffers.g_xyz_ws.deviceBuffer);
        destroyBuffer(buffers.g_sh_coeffs_1.deviceBuffer);
        destroyBuffer(buffers.g_sh_coeffs_2.deviceBuffer);
        destroyBuffer(buffers.g_rotations.deviceBuffer);
        destroyBuffer(buffers.g_scales_opacs.deviceBuffer);
        destroyBuffer(buffers.group_ids.deviceBuffer);
        destroyBuffer(buffers.group_state.deviceBuffer);
        destroyBuffer(buffers.splat_state.deviceBuffer);
        destroyBuffer(buffers.splat_anchor.deviceBuffer);
        destroyBuffer(per_gaussian_param_masks_buf_.deviceBuffer);
        clear_per_gaussian_param_masks();
        ago_gpu_evicted_ = true;
        if (snap_num_splats > 0u) {
            ago_evicted_splats_ = snap_num_splats;
        }
        buffers.num_splats = 0u;
        invalidateAllComputeDescriptors();
        invalidateActiveIndexDispatch();
    }
    return id;
}

bool VulkanGSTrainer::ago_restore_snapshot_from_ram(
    VulkanGSPipelineBuffers& buffers,
    uint64_t snapshot_id
) {
    auto it = ago_ram_snapshots_.find(snapshot_id);
    if (it == ago_ram_snapshots_.end()) {
        return false;
    }
    const AgoRamSnapshot& snap = it->second;
    if (!snap.per_gaussian_param_masks.empty() && snap.per_gaussian_param_masks.size() != snap.num_splats)
        throw std::runtime_error("RAM snapshot permission masks are out of sync with splats");
    HOST_GUARD;
    if (has_per_gaussian_param_masks() || !snap.per_gaussian_param_masks.empty())
        invalidateParamMaskAlignment();

    auto upload_raw = [this](_VulkanBuffer& buf, const std::vector<uint8_t>& raw) {
        if (raw.empty()) {
            return;
        }
        resizeDeviceBuffer(buf, raw.size(), true);
        uploadDeviceSlice(buf, 0u, raw.data(), raw.size());
    };

    buffers.num_splats = snap.num_splats;
    upload_raw(buffers.xyz_ws.deviceBuffer, snap.xyz_ws_bytes);
    upload_raw(buffers.sh_coeffs.deviceBuffer, snap.sh_coeffs_bytes);
    upload_raw(buffers.rotations.deviceBuffer, snap.rotations_bytes);
    upload_raw(buffers.scales_opacs.deviceBuffer, snap.scales_opacs_bytes);
    upload_raw(buffers.g_xyz_ws.deviceBuffer, snap.g_xyz_ws_bytes);
    upload_raw(buffers.g_sh_coeffs_1.deviceBuffer, snap.g_sh_coeffs_1_bytes);
    upload_raw(buffers.g_sh_coeffs_2.deviceBuffer, snap.g_sh_coeffs_2_bytes);
    upload_raw(buffers.g_rotations.deviceBuffer, snap.g_rotations_bytes);
    upload_raw(buffers.g_scales_opacs.deviceBuffer, snap.g_scales_opacs_bytes);

    splat_group_ids = snap.group_ids;
    if (!splat_group_ids.empty()) {
        buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
        copyToDevice(buffers.group_ids);
    }
    buffers.group_state.assign(snap.group_state.begin(), snap.group_state.end());
    if (!buffers.group_state.empty()) {
        copyToDevice(buffers.group_state);
    }
    splat_states = snap.splat_state;
    if (!splat_states.empty()) {
        buffers.splat_state.assign(splat_states.begin(), splat_states.end());
        copyToDevice(buffers.splat_state);
    }
    splat_entity_ids = snap.splat_entity_ids;
    splat_uids = snap.splat_uids;
    next_splat_uid_ = snap.next_splat_uid;
    set_per_gaussian_param_masks(snap.per_gaussian_param_masks.data(), snap.per_gaussian_param_masks.size());
    splat_anchors_host = snap.splat_anchors_host;
    if (!splat_anchors_host.empty()) {
        buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.end());
        copyToDevice(buffers.splat_anchor);
    }

    ago_last_step_ = snap.ago_last_step;
    ago_gpu_evicted_ = false;
    ago_evicted_splats_ = 0u;
    invalidateAllComputeDescriptors();
    bumpMapGeneration();
    return true;
}

bool VulkanGSTrainer::ago_drop_ram_snapshot(uint64_t snapshot_id) {
    return ago_ram_snapshots_.erase(snapshot_id) > 0u;
}

size_t VulkanGSTrainer::ago_ram_snapshot_bytes(uint64_t snapshot_id) const {
    auto it = ago_ram_snapshots_.find(snapshot_id);
    return (it == ago_ram_snapshots_.end()) ? 0u : it->second.total_bytes();
}

size_t VulkanGSTrainer::ago_total_ram_snapshot_bytes() const {
    size_t total = 0u;
    for (const auto& kv : ago_ram_snapshots_) {
        total += kv.second.total_bytes();
    }
    return total;
}

size_t VulkanGSTrainer::ago_gpu_device_allocated_bytes(const VulkanGSPipelineBuffers& buffers) const {
    size_t total = 0u;
    // Gaussian parameter buffers
    total += buffers.xyz_ws.deviceBuffer.allocSize;
    total += buffers.sh_coeffs.deviceBuffer.allocSize;
    total += buffers.rotations.deviceBuffer.allocSize;
    total += buffers.scales_opacs.deviceBuffer.allocSize;
    // Adam optimizer moment buffers
    total += buffers.g_xyz_ws.deviceBuffer.allocSize;
    total += buffers.g_sh_coeffs_1.deviceBuffer.allocSize;
    total += buffers.g_sh_coeffs_2.deviceBuffer.allocSize;
    total += buffers.g_rotations.deviceBuffer.allocSize;
    total += buffers.g_scales_opacs.deviceBuffer.allocSize;
    // Group & splat state buffers
    total += buffers.group_ids.deviceBuffer.allocSize;
    total += buffers.group_state.deviceBuffer.allocSize;
    total += buffers.splat_state.deviceBuffer.allocSize;
    total += buffers.splat_anchor.deviceBuffer.allocSize;
    // AGO GPU buffers
    total += active_indices_buf_.deviceBuffer.allocSize;
    total += ago_telemetry_buf_.deviceBuffer.allocSize;
    total += ago_select_summary_buf_.deviceBuffer.allocSize;
    total += ago_hist_buf_.deviceBuffer.allocSize;
    total += ago_cutoff_indirect_buf_.deviceBuffer.allocSize;
    total += ago_region_accum_buf_.deviceBuffer.allocSize;
    total += ago_structural_cand_buf_.deviceBuffer.allocSize;
    total += ago_exec_marker_buf_.deviceBuffer.allocSize;
    total += ago_contrib_step_buf_.deviceBuffer.allocSize;
    total += ago_abs_grad_step_buf_.deviceBuffer.allocSize;
    return total;
}

void VulkanGSTrainer::set_ago_stage_profiling(bool enabled) {
    ago_stage_profiling_enabled_ = enabled;
    if (!enabled) {
        last_ago_stage_timings_ = AgoStageTimings{};
        last_ago_device_counters_ = AgoDeviceCounters{};
    }
}

void VulkanGSTrainer::resetAgoStepStageTimestamps() {
    if (!ago_stage_profiling_enabled_) {
        return;
    }
    resetAgoTimestamps(kStageQ_ProjStart, 10u);
}

void VulkanGSTrainer::collectAgoStageTimings() {
    if (!ago_stage_profiling_enabled_) {
        return;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_ProjStart, kStageQ_ProjEnd)) {
        last_ago_stage_timings_.projection_ms = *v;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_TileStart, kStageQ_TileEnd)) {
        last_ago_stage_timings_.tile_intersect_sort_ms = *v;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_FwdStart, kStageQ_FwdEnd)) {
        last_ago_stage_timings_.forward_raster_ms = *v;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_BwdStart, kStageQ_BwdEnd)) {
        last_ago_stage_timings_.backward_raster_ms = *v;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_OptStart, kStageQ_OptEnd)) {
        last_ago_stage_timings_.optimizer_ms = *v;
    }
    collectAgoSelectionStageTiming();

    uint32_t raw_counters[4] = {0u, 0u, 0u, 0u};
    if (readAgoGpuCounters(raw_counters)) {
        last_ago_device_counters_.gpu_projected_gaussians = static_cast<uint64_t>(raw_counters[0]);
        last_ago_device_counters_.gpu_tile_intersections = static_cast<uint64_t>(raw_counters[1]);
        last_ago_device_counters_.gpu_backward_tiles_executed = static_cast<uint64_t>(raw_counters[2]);
        last_ago_device_counters_.gpu_backward_tiles_skipped = static_cast<uint64_t>(raw_counters[3]);
    }
}

void VulkanGSTrainer::collectAgoSelectionStageTiming() {
    if (!ago_stage_profiling_enabled_) {
        return;
    }
    if (auto v = readTimestampDeltaMsOptional(kStageQ_AgoSelStart, kStageQ_AgoSelEnd)) {
        last_ago_stage_timings_.ago_selection_ms = *v;
    }
}

VulkanGSTrainer::AgoWorkloadFunnel VulkanGSTrainer::compute_ago_workload_funnel(
    const TrainerConfig& config,
    const VulkanGSPipelineBuffers& buffers
) const {
    AgoWorkloadFunnel f{};
    const size_t gpu_n = ago_gpu_evicted_ ? 0u : buffers.num_splats;
    f.gpu_resident_gaussians = gpu_n;
    f.total_stored_gaussians = gpu_n + ago_evicted_splats_;
    f.projection_candidates = gpu_n;
    f.visible_gaussians = (ago_stage_profiling_enabled_ && last_ago_device_counters_.gpu_projected_gaussians.has_value())
        ? std::optional<size_t>(static_cast<size_t>(*last_ago_device_counters_.gpu_projected_gaussians))
        : std::nullopt;

    if (gpu_n == 0u) {
        return f;
    }

    size_t frozen = 0u;
    size_t frozen_invisible = 0u;
    size_t skipped = 0u;
    size_t imagined_only = 0u;
    const size_t n_groups = buffers.group_state.size();
    const size_t n_gids = splat_group_ids.size();
    const size_t n_states = splat_states.size();
    for (size_t i = 0u; i < gpu_n; ++i) {
        const int32_t gid = (i < n_gids) ? splat_group_ids[i] : -1;
        const uint32_t gstate = (gid >= 0 && static_cast<size_t>(gid) < n_groups)
            ? buffers.group_state[static_cast<size_t>(gid)]
            : 0u;
        const uint32_t raw_st = (i < n_states) ? splat_states[i] : 0xFFFFFFFFu;
        const uint32_t st = (raw_st == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (raw_st & 0xFFu);

        const bool is_render_excluded = (gstate == 4u) ||
            (raw_st != 0xFFFFFFFFu && (raw_st & 0x00040000u) != 0u);
        const bool is_frozen = (gstate == 2u) || is_render_excluded;
        const bool is_retracted = (gstate == 3u) || (st == 4u);
        if (is_render_excluded) {
            ++frozen_invisible;
        }
        if (is_frozen) {
            ++frozen;
        }
        if (is_frozen || is_retracted) {
            ++skipped;
            continue;
        }
        const bool is_imagined = (st == 0u) || (st == 0xFFFFFFFFu && gstate == 1u);
        if (is_imagined) {
            ++imagined_only;
        }
    }

    const size_t non_skipped = (gpu_n >= skipped) ? (gpu_n - skipped) : 0u;
    size_t bwd_active = non_skipped;
    if (use_active_index_dispatch_ && !use_ago_indirect_dispatch_) {
        bwd_active = std::min<size_t>(active_splat_count_, non_skipped);
    }

    const bool geom_mask_enabled = (config.ago_param_mask & 0x0Fu) != 0u;
    const size_t geom_eligible = (bwd_active > imagined_only) ? (bwd_active - imagined_only) : 0u;

    f.projection_candidates = (gpu_n >= frozen_invisible) ? (gpu_n - frozen_invisible) : 0u;
    f.frozen_gaussians = frozen;
    f.frozen_invisible_gaussians = frozen_invisible;
    f.backward_active_gaussians = bwd_active;
    f.geometry_updated_gaussians = geom_mask_enabled ? geom_eligible : 0u;
    return f;
}

vksplat::ago::SubmitResult VulkanGSTrainer::ago_gpu_submit_action(
    const vksplat::ago::AGOAction& action
) {
    require_live_device();
    return ago_gpu_executor_.try_submit(action);
}

std::vector<vksplat::ago::CompletionRecord> VulkanGSTrainer::ago_gpu_poll_completions(
    size_t max_count
) {
    std::vector<vksplat::ago::CompletionRecord> out(std::max<size_t>(max_count, 1u));
    const size_t n = ago_gpu_executor_.poll_completed(out.data(), out.size());
    out.resize(n);
    return out;
}

VulkanGSTrainer::TemporalDepthReprojectResult VulkanGSTrainer::reproject_temporal_depth_gpu(
    const float* src_depths,
    size_t num_views,
    int src_h,
    int src_w,
    const float* view_params_16,
    int dst_h,
    int dst_w,
    float dst_fx,
    float dst_fy,
    float dst_cx,
    float dst_cy,
    float max_depth_m,
    float min_depth_m,
    float min_cos_angle
) {
    if (src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0) {
        throw std::invalid_argument("reproject_temporal_depth_gpu: image dimensions must be positive");
    }
    if (!std::isfinite(max_depth_m) || max_depth_m <= 0.0f) {
        throw std::invalid_argument("reproject_temporal_depth_gpu: max_depth_m must be finite and > 0");
    }
    if (!std::isfinite(min_depth_m) || min_depth_m < 0.0f || min_depth_m >= max_depth_m) {
        throw std::invalid_argument("reproject_temporal_depth_gpu: min_depth_m must be in [0, max_depth_m)");
    }

    const auto t_total_0 = std::chrono::steady_clock::now();
    const size_t n_dst = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    TemporalDepthReprojectResult res;
    res.depth.assign(n_dst, 0.0f);
    res.weight.assign(n_dst, 0.0f);
    res.support.assign(n_dst, 0u);
    if (num_views == 0) {
        res.total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_total_0
        ).count();
        return res;
    }

    const size_t total_src = num_views * static_cast<size_t>(src_h) * static_cast<size_t>(src_w);
    resizeDeviceBuffer(treproj_src_depths_, total_src);
    resizeDeviceBuffer(treproj_view_params_, 16 * num_views);
    resizeDeviceBuffer(treproj_dst_zbuf_, n_dst);
    resizeDeviceBuffer(treproj_dst_weight_, n_dst);
    resizeDeviceBuffer(treproj_dst_support_, n_dst);
    resizeDeviceBuffer(treproj_dst_depth_, n_dst);

    uploadDeviceSlice(treproj_src_depths_.deviceBuffer, 0, src_depths, total_src * sizeof(float));
    uploadDeviceSlice(treproj_view_params_.deviceBuffer, 0, view_params_16, 16 * num_views * sizeof(float));

    const size_t depth_bytes = n_dst * sizeof(float);
    const size_t weight_bytes = n_dst * sizeof(float);
    const size_t support_bytes = n_dst * sizeof(uint32_t);
    const size_t total_out_bytes = depth_bytes + weight_bytes + support_bytes;

    allocStagingBuffer(total_out_bytes);
    const auto t_kern_0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(stager.mutex);
        {
            DEVICE_GUARD;
            vkCmdFillBuffer(command_buffer, treproj_dst_zbuf_.deviceBuffer.buffer, 0, n_dst * sizeof(uint32_t), 0x7F800000u);
            vkCmdFillBuffer(command_buffer, treproj_dst_weight_.deviceBuffer.buffer, 0, weight_bytes, 0u);
            vkCmdFillBuffer(command_buffer, treproj_dst_support_.deviceBuffer.buffer, 0, support_bytes, 0u);

            bufferMemoryBarrier({
                { treproj_src_depths_.deviceBuffer, TRANSFER_WRITE },
                { treproj_view_params_.deviceBuffer, TRANSFER_WRITE },
                { treproj_dst_zbuf_.deviceBuffer, TRANSFER_WRITE },
                { treproj_dst_weight_.deviceBuffer, TRANSFER_WRITE },
                { treproj_dst_support_.deviceBuffer, TRANSFER_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);

            Uniform32_t u_scatter[12];
            u_scatter[0].u = static_cast<uint32_t>(num_views);
            u_scatter[1].u = static_cast<uint32_t>(src_h);
            u_scatter[2].u = static_cast<uint32_t>(src_w);
            u_scatter[3].u = static_cast<uint32_t>(dst_h);
            u_scatter[4].u = static_cast<uint32_t>(dst_w);
            u_scatter[5].f = dst_fx;
            u_scatter[6].f = dst_fy;
            u_scatter[7].f = dst_cx;
            u_scatter[8].f = dst_cy;
            u_scatter[9].f = min_depth_m;
            u_scatter[10].f = max_depth_m;
            u_scatter[11].f = min_cos_angle;

            executeCompute(
                {{total_src, 256}},
                &u_scatter, sizeof(u_scatter),
                pipeline_temporal_depth_scatter,
                {
                    treproj_src_depths_.deviceBuffer,
                    treproj_view_params_.deviceBuffer,
                    treproj_dst_zbuf_.deviceBuffer,
                    treproj_dst_weight_.deviceBuffer,
                    treproj_dst_support_.deviceBuffer,
                }
            );

            bufferMemoryBarrier({
                { treproj_dst_zbuf_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { treproj_dst_support_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ);

            Uniform32_t u_fin[4];
            u_fin[0].u = static_cast<uint32_t>(n_dst);
            u_fin[1].u = 0u;
            u_fin[2].u = 0u;
            u_fin[3].u = 0u;

            executeCompute(
                {{n_dst, 256}},
                &u_fin, sizeof(u_fin),
                pipeline_temporal_depth_finalize,
                {
                    treproj_dst_zbuf_.deviceBuffer,
                    treproj_dst_support_.deviceBuffer,
                    treproj_dst_depth_.deviceBuffer,
                }
            );

            bufferMemoryBarrier({
                { treproj_dst_depth_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { treproj_dst_weight_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { treproj_dst_support_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_COMPUTE_SHADER_READ_WRITE);

            VkBufferCopy c0{};
            c0.srcOffset = 0;
            c0.dstOffset = 0;
            c0.size = depth_bytes;
            vkCmdCopyBuffer(command_buffer, treproj_dst_depth_.deviceBuffer.buffer, stager.buffer, 1, &c0);

            VkBufferCopy c1{};
            c1.srcOffset = 0;
            c1.dstOffset = depth_bytes;
            c1.size = weight_bytes;
            vkCmdCopyBuffer(command_buffer, treproj_dst_weight_.deviceBuffer.buffer, stager.buffer, 1, &c1);

            VkBufferCopy c2{};
            c2.srcOffset = 0;
            c2.dstOffset = depth_bytes + weight_bytes;
            c2.size = support_bytes;
            vkCmdCopyBuffer(command_buffer, treproj_dst_support_.deviceBuffer.buffer, stager.buffer, 1, &c2);
        }
        HOST_GUARD;
        const auto t_kern_1 = std::chrono::steady_clock::now();
        res.kernel_ms = std::chrono::duration<double, std::milli>(t_kern_1 - t_kern_0).count();

        void* mapped = nullptr;
        vkMapMemory(device, stager.memory, 0, total_out_bytes, 0, &mapped);
        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        memcpy(res.depth.data(), base, depth_bytes);
        memcpy(res.weight.data(), base + depth_bytes, weight_bytes);
        memcpy(res.support.data(), base + depth_bytes + weight_bytes, support_bytes);
        vkUnmapMemory(device, stager.memory);
    }

    res.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_total_0
    ).count();
    return res;
}

VulkanGSTrainer::AgoActiveSetSummary VulkanGSTrainer::get_ago_step_gain_summary(size_t current_num_gaussians) const {
    AgoActiveSetSummary out = last_ago_summary_;
    if (out.num_gaussians == 0u && current_num_gaussians > 0) {
        out.num_gaussians = static_cast<uint32_t>(current_num_gaussians);
        out.active_count = use_active_index_dispatch_
            ? active_splat_count_
            : static_cast<uint32_t>(current_num_gaussians);
        out.active_fraction = static_cast<float>(out.active_count) / static_cast<float>(current_num_gaussians);
    }
    return out;
}

void VulkanGSTrainer::set_train_depth(
    size_t frame_idx,
    const float* depth_m,
    const float* weight_map,
    int h,
    int w
) {
    if (frame_idx >= dataset_train.size()) {
        throw std::out_of_range("set_train_depth: frame_idx out of range");
    }
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("set_train_depth: depth_m dimensions must be positive");
    }
    upload_train_depth(dataset_train[frame_idx], depth_m, weight_map, h, w);
}

void VulkanGSTrainer::upload_train_depth(
    DatasetImage& img, const float* depth_m, const float* weight_map, int h, int w
) {
    const size_t n_pix = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> packed(2 * n_pix);
    for (size_t i = 0; i < n_pix; ++i) {
        const float d = (std::isfinite(depth_m[i]) && depth_m[i] > 0.0f) ? depth_m[i] : 0.0f;
        float wt = 0.0f;
        if (d > 0.0f) {
            if (weight_map != nullptr) {
                wt = (std::isfinite(weight_map[i]) && weight_map[i] > 0.0f) ? weight_map[i] : 0.0f;
            } else {
                wt = 1.0f;
            }
        }
        packed[2 * i + 0] = d;
        packed[2 * i + 1] = wt;
    }
    const size_t n_bytes = packed.size() * sizeof(float);
    HOST_GUARD;
    if (async_frame_upload) {
        img.depth_weight.clear();
        img.depth_weight.shrink_to_fit();
        resizeDeviceBuffer(img.depth_weight.deviceBuffer, n_bytes);
        uploadDeviceAsync(img.depth_weight.deviceBuffer, packed.data(), n_bytes);
    } else {
        img.depth_weight.resize(2 * n_pix);
        std::memcpy(img.depth_weight.data(), packed.data(), n_bytes);
        copyToDevice(img.depth_weight);
    }
    img.depth_height = static_cast<uint32_t>(h);
    img.depth_width = static_cast<uint32_t>(w);
    img.depth_format = 0u;
    img.has_depth = true;
}

void VulkanGSTrainer::set_train_depth_u16_mm(
    size_t frame_idx,
    const uint16_t* depth_mm,
    int h,
    int w
) {
    if (frame_idx >= dataset_train.size()) {
        throw std::out_of_range("set_train_depth_u16_mm: frame_idx out of range");
    }
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("set_train_depth_u16_mm: dimensions must be positive");
    }
    auto& img = dataset_train[frame_idx];
    const size_t n_pix = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t n_words = (n_pix + 1u) / 2u;
    const size_t n_bytes = n_words * sizeof(uint32_t);
    HOST_GUARD;
    if (async_frame_upload && (n_pix % 2u == 0u)) {
        img.depth_weight.clear();
        img.depth_weight.shrink_to_fit();
        resizeDeviceBuffer(img.depth_weight.deviceBuffer, n_bytes);
        uploadDeviceAsync(img.depth_weight.deviceBuffer, depth_mm, n_bytes);
    } else if (async_frame_upload) {
        std::vector<uint32_t> padded(n_words, 0u);
        std::memcpy(padded.data(), depth_mm, n_pix * sizeof(uint16_t));
        img.depth_weight.clear();
        img.depth_weight.shrink_to_fit();
        resizeDeviceBuffer(img.depth_weight.deviceBuffer, n_bytes);
        uploadDeviceAsync(img.depth_weight.deviceBuffer, padded.data(), n_bytes);
    } else {
        img.depth_weight.assign(n_words, 0u);
        std::memcpy(img.depth_weight.data(), depth_mm, n_pix * sizeof(uint16_t));
        copyToDevice(img.depth_weight);
    }
    img.depth_height = static_cast<uint32_t>(h);
    img.depth_width = static_cast<uint32_t>(w);
    img.depth_format = 1u;
    img.has_depth = true;
}

void VulkanGSTrainer::clear_train_depths() {
    HOST_GUARD;
    for (auto& img : dataset_train) {
        destroyBuffer(img.depth_weight.deviceBuffer);
        img.depth_weight.clear();
        img.depth_weight.shrink_to_fit();
        img.has_depth = false;
    }
}

void VulkanGSTrainer::set_depth_loss_weight(float lambda_depth, float huber_delta) {
    if (!std::isfinite(lambda_depth) || lambda_depth < 0.0f) {
        throw std::invalid_argument("set_depth_loss_weight: lambda_depth must be finite and >= 0");
    }
    if (!std::isfinite(huber_delta) || huber_delta <= 0.0f) {
        throw std::invalid_argument("set_depth_loss_weight: huber_delta must be finite and > 0");
    }
    depth_loss_weight_ = lambda_depth;
    depth_huber_delta_ = huber_delta;
}

void VulkanGSTrainer::executeFusedProjectionBackwardOptimizerStep(
    const TrainerConfig &config,
    const VulkanGSRendererUniforms& uniforms,
    VulkanGSPipelineBuffers& buffers,
    int step
) {
    const size_t num_splats = buffers.num_splats;
    requireAlignedParamMasks(num_splats);
    const bool dispatch_active = use_active_index_dispatch_ && (active_set_generation_ == map_generation_);
    const bool use_indirect_ago = dispatch_active && use_ago_indirect_dispatch_ &&
                                  (ago_cutoff_indirect_buf_.deviceBuffer.buffer != VK_NULL_HANDLE);
    if (num_splats == 0) {
        return;
    }
    if (dispatch_active && !use_indirect_ago && active_splat_count_ == 0u) {
        dense_dispatch_splats_total_ += static_cast<uint64_t>(num_splats);
        ++active_dispatch_steps_;
        return;
    }
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::FusedProjectionBackwardOptimizerStep> timer(this);

    const bool use_active_dispatch =
        use_indirect_ago || (dispatch_active && active_splat_count_ > 0u && active_splat_count_ < num_splats);
    const size_t dispatch_count = use_indirect_ago
        ? num_splats
        : (use_active_dispatch ? static_cast<size_t>(active_splat_count_) : num_splats);
    dense_dispatch_splats_total_ += static_cast<uint64_t>(num_splats);
    active_dispatch_splats_total_ += static_cast<uint64_t>(dispatch_count);
    if (use_active_dispatch) {
        ++active_dispatch_steps_;
    }

    const bool depth_loss_active = (uniforms.depth_loss_scale > 0.0f &&
                                    buffers.v_depths.deviceBuffer.buffer != VK_NULL_HANDLE);
    std::vector<std::pair<_VulkanBuffer, BarrierMask>> opt_barriers = {
        { buffers.tiles_touched.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.v_xy_vs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.v_inv_cov_vs_opacity.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.v_rgb.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    };
    if (ago_telemetry_enabled_ && ago_contrib_step_buf_.deviceBuffer.buffer != VK_NULL_HANDLE) {
        opt_barriers.push_back({ ago_contrib_step_buf_.deviceBuffer, COMPUTE_SHADER_READ_WRITE });
        opt_barriers.push_back({ ago_abs_grad_step_buf_.deviceBuffer, COMPUTE_SHADER_READ_WRITE });
    }
    if (depth_loss_active) {
        opt_barriers.push_back({ buffers.v_depths.deviceBuffer, COMPUTE_SHADER_READ_WRITE });
    }
    bufferMemoryBarrier(opt_barriers, COMPUTE_SHADER_READ);

    VulkanGSFusedProjectionBackwardOptimizerUniforms shaderUniforms;
    shaderUniforms.step = step;
    shaderUniforms.active_sh = (uniforms.camera_model << 8) | uniforms.active_sh;
    shaderUniforms.num_splats = (uint32_t)num_splats;
    shaderUniforms.image_size = (uniforms.image_height << 16) | uniforms.image_width;
    shaderUniforms.fx = uniforms.fx;
    shaderUniforms.fy = uniforms.fy;
    shaderUniforms.cx = uniforms.cx;
    shaderUniforms.cy = uniforms.cy;
    for (int i = 0; i < 4; i++)
        shaderUniforms.dist_coeffs[i] = uniforms.dist_coeffs[i];
    const bool freeze_active = (config.freeze_geometry_after_iter > 0 && step >= config.freeze_geometry_after_iter);
    const bool selective_active = (freeze_active && config.selective_plane_freeze &&
                                   num_anchored_splats > 0 && !selective_freeze_unfrozen);
    const bool global_freeze = (freeze_active && !selective_active &&
                                (!config.selective_plane_freeze || num_anchored_splats == 0));
    const int boost_horizon = (config.freeze_geometry_after_iter > 0)
        ? (config.freeze_geometry_after_iter * 2) : 600;
    const float progress = fminf(float(step) / float(std::max(1, boost_horizon)), 1.0f);
    const float ws_boost = config.enable_lr_boost ? (4.0f * powf(0.20f, progress)) : 1.0f;

    if (selective_active && !anchored_xyz_snapshot_valid && num_anchored_splats <= num_splats) {
        bufferMemoryBarrier({
            { buffers.xyz_ws.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, TRANSFER_READ);
        VkBufferCopy snapCopy{};
        snapCopy.srcOffset = 0;
        snapCopy.dstOffset = 0;
        snapCopy.size = 3 * num_anchored_splats * sizeof(float);
        vkCmdCopyBuffer(
            command_buffer,
            buffers.xyz_ws.deviceBuffer.buffer,
            anchored_xyz_ws.deviceBuffer.buffer,
            1,
            &snapCopy
        );
        bufferMemoryBarrier({
            { anchored_xyz_ws.deviceBuffer, TRANSFER_WRITE },
        }, TRANSFER_READ);
        anchored_xyz_snapshot_valid = true;
    }

    const float feat_decay = config.get_lr_decay(step, config.feature_lr_final_scale);
    const float opac_decay = config.get_lr_decay(step, config.opacity_lr_final_scale);
    const float scale_decay = config.get_lr_decay(step, config.scale_lr_final_scale);

    shaderUniforms.lr_means = global_freeze ? 0.0f : (config.get_means_lr(step, scene_scale) * ws_boost);
    shaderUniforms.lr_quats = config.quats_lr * scale_decay * ws_boost;
    shaderUniforms.lr_scales = config.scales_lr * scale_decay * ws_boost;
    shaderUniforms.lr_opacities = config.opacities_lr * opac_decay * ws_boost;
    shaderUniforms.reg_scale = config.scale_reg / (3*num_splats);
    shaderUniforms.reg_opacity = config.opacity_reg / num_splats;
    shaderUniforms.lr_sh_dc = config.features_dc_lr * feat_decay * (config.enable_lr_boost ? (4.5f * powf(0.25f, progress)) : 1.0f);
    shaderUniforms.lr_sh_rest = config.features_rest_lr * feat_decay * ws_boost;
    for (size_t i = 0; i < 16; i++)
        shaderUniforms.world_view_transform[i] = uniforms.world_view_transform[i];
    ensureGroupBuffersOnDevice(buffers, num_splats);
    shaderUniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
    shaderUniforms.protect_locked_groups =
        (config.mcmc_protect_structural_groups || config.external_strategy_mode) ? 1u : 0u;
    shaderUniforms.num_anchors = static_cast<uint32_t>(buffers.splat_anchor.deviceSize() / 8);
    shaderUniforms.normal_scale_cap = config.surfel_normal_cap_m * scene_scale;
    shaderUniforms.active_splat_count = use_indirect_ago
        ? static_cast<uint32_t>(num_splats)
        : (use_active_dispatch ? active_splat_count_ : static_cast<uint32_t>(num_splats));
    shaderUniforms.use_active_index_dispatch = use_active_dispatch ? 1u : 0u;
    const bool prov_opt_enabled = provenance_counters_enabled_;
    if (prov_opt_enabled) {
        ensureProvenanceBuffersOnDevice(buffers, num_splats);
    }
    shaderUniforms.ago_telemetry_enabled =
        (ago_telemetry_enabled_ ? 1u : 0u) | (prov_opt_enabled ? 2u : 0u);
    shaderUniforms.depth_loss_enabled = depth_loss_active ? 1u : 0u;
    shaderUniforms.ago_param_mask = config.ago_param_mask;
    shaderUniforms.per_gaussian_param_mask_count = static_cast<uint32_t>(per_gaussian_param_mask_count_);
    ago_last_step_ = step;
    if (active_indices_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || active_indices_buf_.deviceSize() == 0) {
        resizeDeviceBuffer(active_indices_buf_, 1);
    }
    if (per_gaussian_param_masks_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || per_gaussian_param_masks_buf_.deviceSize() == 0) {
        resizeDeviceBuffer(per_gaussian_param_masks_buf_, 1);
    }
    if (work_elim_counters_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || work_elim_counters_buf_.deviceSize() < 4u) {
        clearDeviceBuffer(work_elim_counters_buf_, 4u);
    }
    if (use_active_dispatch && !use_indirect_ago) {
        bufferMemoryBarrier({
            { active_indices_buf_.deviceBuffer, TRANSFER_WRITE },
        }, COMPUTE_SHADER_READ);
    }
    if (per_gaussian_param_mask_count_ > 0u) {
        bufferMemoryBarrier({
            { per_gaussian_param_masks_buf_.deviceBuffer, TRANSFER_WRITE },
        }, COMPUTE_SHADER_READ);
        bufferMemoryBarrier({
            { work_elim_counters_buf_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }
    if (prov_opt_enabled) {
        bufferMemoryBarrier({
            { buffers.prov_opt_counts.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }

    // execute compute
    size_t alloc_size = num_splats;
    if (config.strategy == TrainerConfig::Strategy::MCMC)
        alloc_size = std::max(alloc_size, config.mcmc_alloc_cap());
    if (ago_telemetry_enabled_) {
        resizeAndCopyDeviceBuffer(ago_telemetry_buf_, 8 * alloc_size, true);
        if (ago_contrib_step_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_contrib_step_buf_.deviceSize() < num_splats) {
            clearDeviceBuffer(ago_contrib_step_buf_, std::max<size_t>(1, num_splats));
            clearDeviceBuffer(ago_abs_grad_step_buf_, std::max<size_t>(1, num_splats));
        }
    } else if (ago_telemetry_buf_.deviceBuffer.buffer == VK_NULL_HANDLE || ago_telemetry_buf_.deviceSize() == 0) {
        resizeDeviceBuffer(ago_telemetry_buf_, 8);
    }
    const std::vector<DeviceBuffer> opt_buffers = {
        buffers.xyz_ws.deviceBuffer,
        buffers.sh_coeffs.deviceBuffer,
        buffers.rotations.deviceBuffer,
        buffers.scales_opacs.deviceBuffer,
        buffers.tiles_touched.deviceBuffer,
        buffers.v_xy_vs.deviceBuffer,
        buffers.v_inv_cov_vs_opacity.deviceBuffer,
        buffers.v_rgb.deviceBuffer,
        resizeAndCopyDeviceBuffer(buffers.g_xyz_ws, 2*3*alloc_size, true),
        resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_1, 16*3*_CEIL_ROUND(alloc_size,SH_REORDER_SIZE), true),
        resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_2, 16*3*_CEIL_ROUND(alloc_size,SH_REORDER_SIZE), true),
        resizeAndCopyDeviceBuffer(buffers.g_rotations, 2*4*alloc_size, true),
        resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 2*4*alloc_size, true),
        buffers.group_ids.deviceBuffer,
        buffers.group_state.deviceBuffer,
        buffers.splat_state.deviceBuffer,
        buffers.splat_anchor.deviceBuffer,
        active_indices_buf_.deviceBuffer,
        ago_telemetry_buf_.deviceBuffer,
        ago_telemetry_enabled_ ? ago_contrib_step_buf_.deviceBuffer : ago_telemetry_buf_.deviceBuffer,
        ago_telemetry_enabled_ ? ago_abs_grad_step_buf_.deviceBuffer : ago_telemetry_buf_.deviceBuffer,
        depth_loss_active ? buffers.v_depths.deviceBuffer : ago_telemetry_buf_.deviceBuffer,
        per_gaussian_param_masks_buf_.deviceBuffer,
        work_elim_counters_buf_.deviceBuffer,
        prov_opt_enabled ? buffers.prov_opt_counts.deviceBuffer : prov_dummy_buf_,
    };
    if (use_indirect_ago) {
        executeComputeIndirect(
            ago_cutoff_indirect_buf_.deviceBuffer,
            0,
            &shaderUniforms,
            sizeof(shaderUniforms),
            pipeline_fused_projection_backward_optimizer,
            opt_buffers
        );
    } else {
        executeCompute(
            {{dispatch_count, SUBGROUP_SIZE}},
            &shaderUniforms, sizeof(shaderUniforms),
            pipeline_fused_projection_backward_optimizer,
            opt_buffers,
            GATE_OPTIMIZER,
            nullptr
        );
    }
    record_optimizer_dispatch();

    if (selective_active && anchored_xyz_snapshot_valid && num_anchored_splats <= num_splats) {
        bufferMemoryBarrier({
            { buffers.xyz_ws.deviceBuffer, COMPUTE_SHADER_WRITE },
            { anchored_xyz_ws.deviceBuffer, TRANSFER_READ },
        }, TRANSFER_WRITE);
        VkBufferCopy restoreCopy{};
        restoreCopy.srcOffset = 0;
        restoreCopy.dstOffset = 0;
        restoreCopy.size = 3 * num_anchored_splats * sizeof(float);
        vkCmdCopyBuffer(
            command_buffer,
            anchored_xyz_ws.deviceBuffer.buffer,
            buffers.xyz_ws.deviceBuffer.buffer,
            1,
            &restoreCopy
        );
        bufferMemoryBarrier({
            { buffers.xyz_ws.deviceBuffer, TRANSFER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }
}


void VulkanGSTrainer::barrierAllGaussParams(VulkanGSPipelineBuffers& buffers) {
    bufferMemoryBarrier({
        { buffers.xyz_ws.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.sh_coeffs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.rotations.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.g_xyz_ws.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.g_sh_coeffs_1.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.g_sh_coeffs_2.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.g_rotations.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.default_grad.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.default_radii.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
}

void VulkanGSTrainer::dispatchDefaultSplit(
    VulkanGSPipelineBuffers& buffers, const VulkanGSDefaultStrategyUniforms& uniforms,
    const DeviceBuffer& parents
) {
    DEVICE_GUARD;
    memoryBarrier(TRANSFER_COMPUTE_SHADER_READ_WRITE, COMPUTE_SHADER_READ_WRITE);
    executeCompute(
        {{uniforms.num_splats - uniforms.old_num_splats, 256}},
        &uniforms, sizeof(uniforms), pipeline_default.split,
        {
            parents, buffers.xyz_ws.deviceBuffer, buffers.sh_coeffs.deviceBuffer,
            buffers.rotations.deviceBuffer, buffers.scales_opacs.deviceBuffer, buffers.g_xyz_ws.deviceBuffer,
            buffers.g_sh_coeffs_1.deviceBuffer, buffers.g_sh_coeffs_2.deviceBuffer,
            buffers.g_rotations.deviceBuffer, buffers.g_scales_opacs.deviceBuffer,
            buffers.default_grad.deviceBuffer, buffers.default_radii.deviceBuffer,
        }
    );
    barrierAllGaussParams(buffers);
}

void VulkanGSTrainer::applyAdcScaleEdits(
    VulkanGSPipelineBuffers& buffers, const std::vector<AdcScaleEdit>& edits
) {
    if (edits.empty())
        return;

    std::vector<std::array<float, 3>> values;
    std::vector<VkBufferCopy> scales, moments;
    values.reserve(edits.size() + 1);
    scales.reserve(edits.size());
    moments.reserve(2 * edits.size());
    constexpr size_t width = 3 * sizeof(float);
    const auto zero_offset = width * edits.size();
    for (const auto& edit : edits) {
        const size_t param_offset = edit.row * 4 * sizeof(float);
        scales.push_back({width * values.size(), param_offset, width});
        moments.push_back({zero_offset, 2 * param_offset, width});
        moments.push_back({zero_offset, 2 * param_offset + 4 * sizeof(float), width});
        values.push_back(edit.scales);
    }
    values.push_back({});

    auto transfer = begin_shadow_transfer();
    const auto staging = transfer->upload_staging(values.data(), values.size() * width);
    const auto command = transfer->command_buffer();
    const auto barrier = [&](VkPipelineStageFlags source, VkAccessFlags writes,
                             VkPipelineStageFlags target, VkAccessFlags access) {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, access};
        vkCmdPipelineBarrier(command, source, target, 0, 1, &memory, 0, nullptr, 0, nullptr);
    };
    constexpr auto stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr auto writes = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    constexpr auto access = writes | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    barrier(stages, access, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(command, staging, buffers.scales_opacs.deviceBuffer.buffer, scales.size(), scales.data());
    vkCmdCopyBuffer(command, staging, buffers.g_scales_opacs.deviceBuffer.buffer, moments.size(), moments.data());
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, stages, access);
    if (transfer->submit_and_wait() != VK_SUCCESS)
        throw std::runtime_error("Measured ADC scale edits did not settle");
}

bool VulkanGSTrainer::applyPriorOpacityEdits(
    VulkanGSPipelineBuffers& buffers, const std::vector<PriorOpacityEdit>& edits
) {
    if (edits.empty())
        return true;
    if (append_pending)
        waitAppendFence(true);

    std::vector<float> values;
    std::vector<VkBufferCopy> opacs, moments;
    values.reserve(edits.size() + 1);
    opacs.reserve(edits.size());
    moments.reserve(2 * edits.size());
    constexpr size_t width = sizeof(float);
    const auto zero_offset = width * edits.size();
    for (const auto& edit : edits) {
        const size_t row = static_cast<size_t>(edit.row);
        const size_t param_offset = (row * 4 + 3) * sizeof(float);
        opacs.push_back({width * values.size(), param_offset, width});
        moments.push_back({zero_offset, (row * 8 + 3) * sizeof(float), width});
        moments.push_back({zero_offset, (row * 8 + 7) * sizeof(float), width});
        values.push_back(edit.opacity);
    }
    values.push_back(0.0f);

    {
        auto transfer = begin_shadow_transfer();
        const auto staging = transfer->upload_staging(values.data(), values.size() * width);
        const auto command = transfer->command_buffer();
        const auto barrier = [&](VkPipelineStageFlags source, VkAccessFlags writes,
                                 VkPipelineStageFlags target, VkAccessFlags access) {
            VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, access};
            vkCmdPipelineBarrier(command, source, target, 0, 1, &memory, 0, nullptr, 0, nullptr);
        };
        constexpr auto stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto writes = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        constexpr auto access = writes | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        barrier(stages, access, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBuffer(command, staging, buffers.scales_opacs.deviceBuffer.buffer, opacs.size(), opacs.data());
        vkCmdCopyBuffer(command, staging, buffers.g_scales_opacs.deviceBuffer.buffer, moments.size(), moments.data());
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, stages, access);
        if (transfer->submit_and_wait() != VK_SUCCESS)
            throw std::runtime_error("Batched prior opacity edits did not settle");
    }

    // Sparse batched verification readback (1 ShadowTransfer for edited rows only, zero full-map DMAs).
    const size_t live = buffers.num_splats;
    for (const auto& edit : edits) {
        if (static_cast<size_t>(edit.row) >= live)
            return false;
    }
    const size_t k = edits.size();
    std::vector<VkBufferCopy> opac_copies;
    std::vector<VkBufferCopy> moment_copies;
    opac_copies.reserve(k);
    moment_copies.reserve(2 * k);
    for (size_t i = 0; i < k; ++i) {
        const size_t row = static_cast<size_t>(edits[i].row);
        opac_copies.push_back({(row * 4 + 3) * sizeof(float), (i * 3 + 0) * sizeof(float), sizeof(float)});
        moment_copies.push_back({(row * 8 + 3) * sizeof(float), (i * 3 + 1) * sizeof(float), sizeof(float)});
        moment_copies.push_back({(row * 8 + 7) * sizeof(float), (i * 3 + 2) * sizeof(float), sizeof(float)});
    }
    std::vector<float> verified(3 * k, 0.0f);
    {
        auto transfer = begin_shadow_transfer();
        const size_t total_bytes = verified.size() * sizeof(float);
        const auto staging = transfer->allocate_readback(total_bytes);
        const auto command = transfer->command_buffer();
        vkCmdCopyBuffer(command, buffers.scales_opacs.deviceBuffer.buffer, staging,
                        static_cast<uint32_t>(opac_copies.size()), opac_copies.data());
        vkCmdCopyBuffer(command, buffers.g_scales_opacs.deviceBuffer.buffer, staging,
                        static_cast<uint32_t>(moment_copies.size()), moment_copies.data());
        if (transfer->submit_and_wait() != VK_SUCCESS)
            throw std::runtime_error("Sparse prior opacity verification readback did not settle");
        transfer->read_staging(verified.data(), total_bytes);
    }
    const auto fbits = [](float v) {
        uint32_t raw = 0;
        std::memcpy(&raw, &v, sizeof(raw));
        return raw;
    };
    for (size_t i = 0; i < k; ++i) {
        if (fbits(verified[i * 3 + 0]) != fbits(edits[i].opacity) ||
            fbits(verified[i * 3 + 1]) != 0u ||
            fbits(verified[i * 3 + 2]) != 0u)
            return false;
    }
    return true;
}

namespace {
struct CoalescedRowSpan {
    size_t start = 0;
    size_t len = 0;
    size_t packed_off = 0;
};

// Merge sorted row indices with gap <= max_gap into contiguous spans for bulk vkCmdCopyBuffer.
std::vector<CoalescedRowSpan> buildCoalescedRowSpans(
    const std::vector<size_t>& sorted_rows, size_t max_gap, size_t& out_total_rows
) {
    std::vector<CoalescedRowSpan> spans;
    out_total_rows = 0u;
    if (sorted_rows.empty())
        return spans;
    size_t cur_start = sorted_rows[0];
    size_t cur_end = sorted_rows[0] + 1u;
    for (size_t i = 1; i < sorted_rows.size(); ++i) {
        const size_t r = sorted_rows[i];
        if (r < cur_end)
            continue;
        if (r <= cur_end + max_gap) {
            cur_end = r + 1u;
        } else {
            spans.push_back({cur_start, cur_end - cur_start, out_total_rows});
            out_total_rows += (cur_end - cur_start);
            cur_start = r;
            cur_end = r + 1u;
        }
    }
    spans.push_back({cur_start, cur_end - cur_start, out_total_rows});
    out_total_rows += (cur_end - cur_start);
    return spans;
}

size_t lookupSpanPackedRow(const std::vector<CoalescedRowSpan>& spans, size_t row) {
    auto it = std::upper_bound(
        spans.begin(), spans.end(), row,
        [](size_t val, const CoalescedRowSpan& s) { return val < s.start; });
    --it;
    return it->packed_off + (row - it->start);
}
} // namespace

VulkanGSTrainer::VeraBatchResult VulkanGSTrainer::applyVeraBatch(
    VulkanGSPipelineBuffers& buffers, const VeraBatchPlan& plan
) {
    VeraBatchResult result{};
    const size_t n_total = static_cast<size_t>(buffers.num_splats);
    if (n_total == 0u)
        return result;
    if (append_pending)
        waitAppendFence(true);

    const bool has_perm_edits = !plan.state_edits.empty() || !plan.mask_edits.empty() ||
        !plan.initial_param_masks.empty();
    const bool has_suppress = !plan.suppress_rows.empty();
    const bool has_opacity = !plan.opacity_edits.empty();
    const bool has_geo_zeros = !plan.geo_moment_zeros.empty();
    const bool has_anchors = !plan.anchor_rows.empty();
    if (!has_perm_edits && !has_suppress && !has_opacity && !has_geo_zeros && !has_anchors)
        return result;

    // Ensure group/state and Adam moment buffers exist BEFORE opening our single DEVICE_GUARD submission.
    ensureGroupBuffersOnDevice(buffers, n_total);
    if ((has_suppress || has_opacity || has_geo_zeros) &&
        buffers.g_scales_opacs.deviceSize() < 8u * n_total) {
        resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 8u * n_total, true);
    }
    if (has_geo_zeros) {
        if (buffers.g_xyz_ws.deviceSize() < 6u * n_total)
            resizeAndCopyDeviceBuffer(buffers.g_xyz_ws, 6u * n_total, true);
        if (buffers.g_rotations.deviceSize() < 8u * n_total)
            resizeAndCopyDeviceBuffer(buffers.g_rotations, 8u * n_total, true);
    }

    bool full_mask_upload = false;
    if (has_perm_edits) {
        requireAlignedParamMasks(n_total);
        full_mask_upload = !plan.initial_param_masks.empty() ||
            !has_per_gaussian_param_masks() ||
            per_gaussian_param_masks_buf_.deviceSize() < n_total;
        require_live_device();
        HOST_GUARD;
        bumpMapGeneration();
        invalidateParamMaskAlignment();
        if (splat_states.size() < n_total)
            splat_states.resize(n_total, 0xFFFFFFFFu);
        for (const auto& [row, st] : plan.state_edits) {
            if (row < n_total)
                splat_states[row] = st;
        }
        if (!plan.initial_param_masks.empty()) {
            per_gaussian_param_masks_host_ = plan.initial_param_masks;
        } else if (per_gaussian_param_masks_host_.size() != n_total) {
            per_gaussian_param_masks_host_.resize(n_total, TrainerConfig::PG_PARAM_ALL);
        }
        for (const auto& [row, mask] : plan.mask_edits) {
            if (row < n_total)
                per_gaussian_param_masks_host_[row] = mask;
        }
        if (full_mask_upload) {
            resizeDeviceBuffer(per_gaussian_param_masks_buf_, n_total);
        }
    }

    std::vector<_VulkanBuffer> decay_buffers;
    if (has_suppress) {
        resizeDeviceBuffer(group_op_rows, plan.suppress_rows.size());
        decay_buffers = {
            group_op_rows.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
            buffers.g_scales_opacs.deviceBuffer,
            buffers.group_ids.deviceBuffer,
            buffers.group_state.deviceBuffer,
            buffers.splat_state.deviceBuffer,
        };
        if (pipeline_mcmc.decay_opacity_rows.buffers != decay_buffers) {
            HOST_GUARD;
            updateComputeDescriptorSet(pipeline_mcmc.decay_opacity_rows, decay_buffers);
            pipeline_mcmc.decay_opacity_rows.buffers = decay_buffers;
        }
    }

    // Pack ONE contiguous host upload buffer (all 4-byte words):
    // [0..kZeroWords): 256*8 zero words for coalesced Adam moment resets
    // [suppress_off..): suppress_rows (uint32_t[])
    // [state_off..): state_edits values (uint32_t[], contiguous runs coalesced)
    // [mask_off..): full masks or sparse mask_edits values (uint32_t[], contiguous runs coalesced)
    // [opac_off..): opacity_edits float values (as uint32_t[])
    constexpr size_t kZeroBlockRows = 256u;
    constexpr size_t kZeroWords = kZeroBlockRows * 8u;
    const size_t mask_word_count = full_mask_upload ? n_total : plan.mask_edits.size();
    std::vector<uint32_t> upload_words;
    upload_words.reserve(kZeroWords + plan.suppress_rows.size() + plan.state_edits.size() +
                         mask_word_count + plan.opacity_edits.size());
    upload_words.resize(kZeroWords, 0u);

    const size_t suppress_byte_off = upload_words.size() * sizeof(uint32_t);
    if (has_suppress)
        upload_words.insert(upload_words.end(), plan.suppress_rows.begin(), plan.suppress_rows.end());

    std::vector<VkBufferCopy> state_copies;
    state_copies.reserve(plan.state_edits.size());
    for (const auto& [row, st] : plan.state_edits) {
        const size_t src_off = upload_words.size() * sizeof(uint32_t);
        const size_t dst_off = static_cast<size_t>(row) * sizeof(uint32_t);
        upload_words.push_back(st);
        if (!state_copies.empty() &&
            state_copies.back().srcOffset + state_copies.back().size == src_off &&
            state_copies.back().dstOffset + state_copies.back().size == dst_off) {
            state_copies.back().size += sizeof(uint32_t);
        } else {
            state_copies.push_back({src_off, dst_off, sizeof(uint32_t)});
        }
    }

    std::vector<VkBufferCopy> mask_copies;
    if (full_mask_upload) {
        const size_t src_off = upload_words.size() * sizeof(uint32_t);
        upload_words.insert(upload_words.end(), per_gaussian_param_masks_host_.begin(),
                            per_gaussian_param_masks_host_.end());
        mask_copies.push_back({src_off, 0u, n_total * sizeof(uint32_t)});
    } else if (!plan.mask_edits.empty()) {
        mask_copies.reserve(plan.mask_edits.size());
        for (const auto& [row, mask] : plan.mask_edits) {
            const size_t src_off = upload_words.size() * sizeof(uint32_t);
            const size_t dst_off = static_cast<size_t>(row) * sizeof(uint32_t);
            upload_words.push_back(mask);
            if (!mask_copies.empty() &&
                mask_copies.back().srcOffset + mask_copies.back().size == src_off &&
                mask_copies.back().dstOffset + mask_copies.back().size == dst_off) {
                mask_copies.back().size += sizeof(uint32_t);
            } else {
                mask_copies.push_back({src_off, dst_off, sizeof(uint32_t)});
            }
        }
    }

    std::vector<VkBufferCopy> opac_copies, g_so_copies, g_xyz_copies, g_rot_copies;
    opac_copies.reserve(plan.opacity_edits.size());
    g_so_copies.reserve(2u * plan.opacity_edits.size() + 2u * plan.geo_moment_zeros.size());
    g_xyz_copies.reserve(plan.geo_moment_zeros.size());
    g_rot_copies.reserve(plan.geo_moment_zeros.size());
    for (const auto& edit : plan.opacity_edits) {
        const size_t row = static_cast<size_t>(edit.row);
        const size_t src_off = upload_words.size() * sizeof(uint32_t);
        uint32_t bits = 0u;
        std::memcpy(&bits, &edit.opacity, sizeof(bits));
        upload_words.push_back(bits);
        opac_copies.push_back({src_off, (row * 4u + 3u) * sizeof(float), sizeof(float)});
        g_so_copies.push_back({0u, (row * 8u + 3u) * sizeof(float), sizeof(float)});
        g_so_copies.push_back({0u, (row * 8u + 7u) * sizeof(float), sizeof(float)});
    }
    auto geo_sorted = plan.geo_moment_zeros;
    std::sort(geo_sorted.begin(), geo_sorted.end(),
              [](const auto& a, const auto& b) { return a.row < b.row; });
    for (const auto& edit : geo_sorted) {
        const size_t row = static_cast<size_t>(edit.row);
        if (edit.mask & TrainerConfig::PG_PARAM_POS) {
            const size_t dst = row * 6u * sizeof(float);
            const size_t sz = 6u * sizeof(float);
            if (!g_xyz_copies.empty() &&
                g_xyz_copies.back().dstOffset + g_xyz_copies.back().size == dst &&
                g_xyz_copies.back().size + sz <= kZeroWords * sizeof(uint32_t)) {
                g_xyz_copies.back().size += sz;
            } else {
                g_xyz_copies.push_back({0u, dst, sz});
            }
        }
        if (edit.mask & TrainerConfig::PG_PARAM_SCALE) {
            g_so_copies.push_back({0u, (row * 8u + 0u) * sizeof(float), 3u * sizeof(float)});
            g_so_copies.push_back({0u, (row * 8u + 4u) * sizeof(float), 3u * sizeof(float)});
        }
        if (edit.mask & TrainerConfig::PG_PARAM_ROT) {
            const size_t dst = row * 8u * sizeof(float);
            const size_t sz = 8u * sizeof(float);
            if (!g_rot_copies.empty() &&
                g_rot_copies.back().dstOffset + g_rot_copies.back().size == dst &&
                g_rot_copies.back().size + sz <= kZeroWords * sizeof(uint32_t)) {
                g_rot_copies.back().size += sz;
            } else {
                g_rot_copies.push_back({0u, dst, sz});
            }
        }
    }

    const size_t upload_bytes = upload_words.size() * sizeof(uint32_t);
    const size_t readback_off = ((upload_bytes + 15u) / 16u) * 16u;
    const size_t n_anchors = plan.anchor_rows.size();
    std::vector<CoalescedRowSpan> anchor_spans;
    size_t anchor_span_rows = 0u;
    if (has_anchors) {
        std::vector<size_t> sorted_ar(n_anchors);
        for (size_t i = 0; i < n_anchors; ++i)
            sorted_ar[i] = static_cast<size_t>(plan.anchor_rows[i]);
        std::sort(sorted_ar.begin(), sorted_ar.end());
        anchor_spans = buildCoalescedRowSpans(sorted_ar, 256u, anchor_span_rows);
    }
    const size_t anchor_so_off = readback_off + anchor_span_rows * 3u * sizeof(float);
    const size_t readback_bytes = anchor_span_rows * 7u * sizeof(float);
    const size_t total_stager_bytes = std::max<size_t>(readback_off + readback_bytes, 32u);

    std::vector<VkBufferCopy> anchor_xyz_copies, anchor_so_copies;
    if (has_anchors) {
        anchor_xyz_copies.reserve(anchor_spans.size());
        anchor_so_copies.reserve(anchor_spans.size());
        for (const auto& sp : anchor_spans) {
            anchor_xyz_copies.push_back({sp.start * 3u * sizeof(float),
                                         readback_off + sp.packed_off * 3u * sizeof(float),
                                         sp.len * 3u * sizeof(float)});
            anchor_so_copies.push_back({sp.start * 4u * sizeof(float),
                                        anchor_so_off + sp.packed_off * 4u * sizeof(float),
                                        sp.len * 4u * sizeof(float)});
        }
    }

    allocStagingBuffer(total_stager_bytes);
    std::lock_guard<std::mutex> lock(stager.mutex);
    {
        HOST_GUARD;
        void* mapped = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, upload_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                            "Failed to map stager for applyVeraBatch upload");
        std::memcpy(mapped, upload_words.data(), upload_bytes);
        vkUnmapMemory(device, stager.memory);
    }

    const bool do_ts = plan.record_gpu_timestamps && timestamp_queries_enabled &&
        ago_timestamp_query_pool_ != VK_NULL_HANDLE;
    const uint64_t fences_before = PerfTimer::work_counters.fence_waits_total;
    SubmissionProbe submissions(*this, true);
    {
        DEVICE_GUARD;
        if (do_ts) {
            vkCmdResetQueryPool(command_buffer, ago_timestamp_query_pool_, 0u, 2u);
            vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ago_timestamp_query_pool_, 0u);
        }

        // 1. Optional anchor pose capture into readback slice of stager (positions/scales untouched by VERA edits).
        if (has_anchors) {
            bufferMemoryBarrier({
                { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
                { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
            }, TRANSFER_READ);
            vkCmdCopyBuffer(command_buffer, buffers.xyz_ws.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(anchor_xyz_copies.size()), anchor_xyz_copies.data());
            vkCmdCopyBuffer(command_buffer, buffers.scales_opacs.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(anchor_so_copies.size()), anchor_so_copies.data());
        }

        // 2. Single transfer barrier before ALL batched writes.
        memoryBarrier(TRANSFER_COMPUTE_SHADER_READ_WRITE, TRANSFER_WRITE);

        if (has_suppress) {
            VkBufferCopy sup_copy{suppress_byte_off, 0u, plan.suppress_rows.size() * sizeof(uint32_t)};
            vkCmdCopyBuffer(command_buffer, stager.buffer, group_op_rows.deviceBuffer.buffer, 1u, &sup_copy);
        }
        if (!state_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.splat_state.deviceBuffer.buffer,
                            static_cast<uint32_t>(state_copies.size()), state_copies.data());
        }
        if (!mask_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, per_gaussian_param_masks_buf_.deviceBuffer.buffer,
                            static_cast<uint32_t>(mask_copies.size()), mask_copies.data());
        }
        if (!opac_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.scales_opacs.deviceBuffer.buffer,
                            static_cast<uint32_t>(opac_copies.size()), opac_copies.data());
        }
        if (!g_so_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_scales_opacs.deviceBuffer.buffer,
                            static_cast<uint32_t>(g_so_copies.size()), g_so_copies.data());
        }
        if (!g_xyz_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_xyz_ws.deviceBuffer.buffer,
                            static_cast<uint32_t>(g_xyz_copies.size()), g_xyz_copies.data());
        }
        if (!g_rot_copies.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_rotations.deviceBuffer.buffer,
                            static_cast<uint32_t>(g_rot_copies.size()), g_rot_copies.data());
        }

        // 3. ONE scatter dispatch for all suppressed rows (exact mcmc_decay_opacity_rows shader).
        if (has_suppress) {
            constexpr float kDeltaLogit = 12.0f;
            constexpr float kFloor = 1e-4f;
            Uniform32_t uniforms[6];
            uniforms[0].u = static_cast<uint32_t>(plan.suppress_rows.size());
            uniforms[1].f = kDeltaLogit;
            uniforms[2].f = kFloor;
            uniforms[3].u = 1u;  // reset_moments = true
            uniforms[4].u = 0u;  // respect_protected_states = false (host verified eligibility)
            uniforms[5].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
            bufferMemoryBarrier({
                { group_op_rows.deviceBuffer, TRANSFER_WRITE },
                { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.g_scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
            executeCompute(
                {{plan.suppress_rows.size(), 64}},
                &uniforms, sizeof(uniforms),
                pipeline_mcmc.decay_opacity_rows,
                decay_buffers
            );
            result.scatter_dispatches = 1u;
        }

        // 4. Final visibility barrier (and host-read barrier if reading back anchors).
        memoryBarrier(TRANSFER_COMPUTE_SHADER_WRITE, TRANSFER_COMPUTE_SHADER_READ_WRITE);
        if (has_anchors) {
            VkBufferMemoryBarrier to_host{};
            to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_host.buffer = stager.buffer;
            to_host.offset = readback_off;
            to_host.size = readback_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &to_host, 0, nullptr);
        }
        if (do_ts) {
            vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ago_timestamp_query_pool_, 1u);
        }
    }
    // Single synchronous submit + wait via HOST_GUARD.
    HOST_GUARD;

    if (has_perm_edits) {
        per_gaussian_param_mask_count_ = n_total;
        group_buffers_synced_gen_ = map_generation_;
        group_buffers_synced_states_ = splat_states.size();
    }

    result.queue_submissions = submissions.count;
    result.fence_waits = PerfTimer::work_counters.fence_waits_total - fences_before;
    result.host_upload_bytes = upload_bytes;

    if (has_anchors) {
        void* mapped = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, total_stager_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                            "Failed to map stager for applyVeraBatch anchor readback");
        const auto* base = static_cast<const uint8_t*>(mapped);
        result.anchor_xyz.resize(3u * n_anchors);
        result.anchor_scales.resize(3u * n_anchors);
        const auto* xyz_ptr = reinterpret_cast<const float*>(base + readback_off);
        const auto* so_ptr = reinterpret_cast<const float*>(base + anchor_so_off);
        for (size_t i = 0; i < n_anchors; ++i) {
            const size_t packed = lookupSpanPackedRow(anchor_spans, static_cast<size_t>(plan.anchor_rows[i]));
            result.anchor_xyz[3u * i + 0u] = xyz_ptr[3u * packed + 0u];
            result.anchor_xyz[3u * i + 1u] = xyz_ptr[3u * packed + 1u];
            result.anchor_xyz[3u * i + 2u] = xyz_ptr[3u * packed + 2u];
            result.anchor_scales[3u * i + 0u] = so_ptr[4u * packed + 0u];
            result.anchor_scales[3u * i + 1u] = so_ptr[4u * packed + 1u];
            result.anchor_scales[3u * i + 2u] = so_ptr[4u * packed + 2u];
        }
        vkUnmapMemory(device, stager.memory);
    }

    if (do_ts) {
        uint64_t ts[2] = {0u, 0u};
        if (vkGetQueryPoolResults(device, ago_timestamp_query_pool_, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            result.gpu_time_ms = static_cast<double>(ts[1] - ts[0]) * timestamp_period_ns_ * 1e-6;
        }
    }

    return result;
}

std::vector<uint32_t> VulkanGSTrainer::readLiveOpacityBitsSparse(
    VulkanGSPipelineBuffers& buffers, const std::vector<size_t>& row_indices
) {
    if (append_pending)
        waitAppendFence(true);
    const size_t k = row_indices.size();
    const size_t live = buffers.num_splats;
    std::vector<uint32_t> out(k, 0u);
    if (k == 0u || live == 0u)
        return out;

    std::vector<size_t> sorted_rows = row_indices;
    for (size_t row : sorted_rows) {
        if (row >= live)
            throw std::out_of_range("readLiveOpacityBitsSparse row index out of range");
    }
    std::sort(sorted_rows.begin(), sorted_rows.end());
    size_t span_rows = 0u;
    const auto spans = buildCoalescedRowSpans(sorted_rows, 256u, span_rows);

    std::vector<VkBufferCopy> copies;
    copies.reserve(spans.size());
    for (const auto& sp : spans) {
        copies.push_back({sp.start * 4u * sizeof(float), sp.packed_off * 4u * sizeof(float),
                          sp.len * 4u * sizeof(float)});
    }
    const size_t total_bytes = span_rows * 4u * sizeof(float);
    allocStagingBuffer(total_bytes);
    std::lock_guard<std::mutex> lock(stager.mutex);
    {
        DEVICE_GUARD;
        bufferMemoryBarrier({{buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE}}, TRANSFER_READ);
        vkCmdCopyBuffer(command_buffer, buffers.scales_opacs.deviceBuffer.buffer, stager.buffer,
                        static_cast<uint32_t>(copies.size()), copies.data());
        VkBufferMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.buffer = stager.buffer;
        to_host.offset = 0u;
        to_host.size = total_bytes;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &to_host, 0, nullptr);
    }
    HOST_GUARD;
    void* mapped = nullptr;
    checkInitialization(vkMapMemory(device, stager.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                        "Failed to map stager for readLiveOpacityBitsSparse");
    const auto* so_words = static_cast<const uint32_t*>(mapped);
    for (size_t i = 0; i < k; ++i) {
        const size_t packed = lookupSpanPackedRow(spans, row_indices[i]);
        out[i] = so_words[packed * 4u + 3u];
    }
    vkUnmapMemory(device, stager.memory);
    return out;
}

std::vector<float> VulkanGSTrainer::readLiveOpacities(VulkanGSPipelineBuffers& buffers) {
    if (append_pending)
        waitAppendFence(true);
    const size_t live = buffers.num_splats;
    std::vector<float> opacities(live, 0.0f);
    if (live == 0)
        return opacities;
    std::vector<float> scales_opacs(4 * live);
    downloadDeviceSlice(buffers.scales_opacs.deviceBuffer, 0, scales_opacs.data(),
                        scales_opacs.size() * sizeof(float),
                        DeviceReadbackSource::TransferAndComputeWrite);
    for (size_t i = 0; i < live; ++i)
        opacities[i] = scales_opacs[i * 4 + 3];
    return opacities;
}

void VulkanGSTrainer::zeroPriorGeoMoments(
    VulkanGSPipelineBuffers& buffers, const std::vector<PriorGeoMomentZero>& edits
) {
    if (edits.empty())
        return;
    if (append_pending)
        waitAppendFence(true);

    std::vector<VkBufferCopy> xyz_copies, scale_copies, rot_copies;
    xyz_copies.reserve(edits.size());
    scale_copies.reserve(2 * edits.size());
    rot_copies.reserve(edits.size());
    for (const auto& edit : edits) {
        const size_t row = static_cast<size_t>(edit.row);
        if (edit.mask & TrainerConfig::PG_PARAM_POS)
            xyz_copies.push_back({0, row * 6 * sizeof(float), 6 * sizeof(float)});
        if (edit.mask & TrainerConfig::PG_PARAM_SCALE) {
            // Zero scale m[0..2] and v[4..6] while leaving opacity moments [3, 7] untouched.
            scale_copies.push_back({0, (row * 8 + 0) * sizeof(float), 3 * sizeof(float)});
            scale_copies.push_back({0, (row * 8 + 4) * sizeof(float), 3 * sizeof(float)});
        }
        if (edit.mask & TrainerConfig::PG_PARAM_ROT)
            rot_copies.push_back({0, row * 8 * sizeof(float), 8 * sizeof(float)});
    }
    if (xyz_copies.empty() && scale_copies.empty() && rot_copies.empty())
        return;

    const float zeros[8]{0, 0, 0, 0, 0, 0, 0, 0};
    auto transfer = begin_shadow_transfer();
    const auto staging = transfer->upload_staging(zeros, sizeof(zeros));
    const auto command = transfer->command_buffer();
    const auto barrier = [&](VkPipelineStageFlags source, VkAccessFlags writes,
                             VkPipelineStageFlags target, VkAccessFlags access) {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, access};
        vkCmdPipelineBarrier(command, source, target, 0, 1, &memory, 0, nullptr, 0, nullptr);
    };
    constexpr auto stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr auto writes = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    constexpr auto access = writes | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    barrier(stages, access, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (!xyz_copies.empty())
        vkCmdCopyBuffer(command, staging, buffers.g_xyz_ws.deviceBuffer.buffer,
                        static_cast<uint32_t>(xyz_copies.size()), xyz_copies.data());
    if (!scale_copies.empty())
        vkCmdCopyBuffer(command, staging, buffers.g_scales_opacs.deviceBuffer.buffer,
                        static_cast<uint32_t>(scale_copies.size()), scale_copies.data());
    if (!rot_copies.empty())
        vkCmdCopyBuffer(command, staging, buffers.g_rotations.deviceBuffer.buffer,
                        static_cast<uint32_t>(rot_copies.size()), rot_copies.data());
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, stages, access);
    if (transfer->submit_and_wait() != VK_SUCCESS)
        throw std::runtime_error("Batched prior geo moment zeroing did not settle");
}

void VulkanGSTrainer::readLivePoses(
    VulkanGSPipelineBuffers& buffers, std::vector<float>& xyz_out,
    std::vector<float>& scales_opacs_out, std::vector<float>& rotations_out
) {
    if (append_pending)
        waitAppendFence(true);
    const size_t live = buffers.num_splats;
    xyz_out.assign(3 * live, 0.0f);
    scales_opacs_out.assign(4 * live, 0.0f);
    rotations_out.assign(4 * live, 0.0f);
    if (live == 0)
        return;
    downloadDeviceSlice(buffers.xyz_ws.deviceBuffer, 0, xyz_out.data(),
                        xyz_out.size() * sizeof(float),
                        DeviceReadbackSource::TransferAndComputeWrite);
    downloadDeviceSlice(buffers.scales_opacs.deviceBuffer, 0, scales_opacs_out.data(),
                        scales_opacs_out.size() * sizeof(float),
                        DeviceReadbackSource::TransferAndComputeWrite);
    downloadDeviceSlice(buffers.rotations.deviceBuffer, 0, rotations_out.data(),
                        rotations_out.size() * sizeof(float),
                        DeviceReadbackSource::TransferAndComputeWrite);
}

void VulkanGSTrainer::readLivePosesSparse(
    VulkanGSPipelineBuffers& buffers, const std::vector<size_t>& row_indices,
    std::vector<float>& xyz_out, std::vector<float>& scales_opacs_out,
    std::vector<float>& rotations_out
) {
    if (append_pending)
        waitAppendFence(true);
    const size_t k = row_indices.size();
    const size_t live = buffers.num_splats;
    xyz_out.assign(3 * k, 0.0f);
    scales_opacs_out.assign(4 * k, 0.0f);
    rotations_out.assign(4 * k, 0.0f);
    if (k == 0 || live == 0)
        return;

    std::vector<size_t> sorted_rows = row_indices;
    for (size_t row : sorted_rows) {
        if (row >= live)
            throw std::out_of_range("readLivePosesSparse row index out of range");
    }
    std::sort(sorted_rows.begin(), sorted_rows.end());
    size_t span_rows = 0u;
    const auto spans = buildCoalescedRowSpans(sorted_rows, 256u, span_rows);

    std::vector<VkBufferCopy> xyz_copies, so_copies, rot_copies;
    xyz_copies.reserve(spans.size());
    so_copies.reserve(spans.size());
    rot_copies.reserve(spans.size());
    const size_t so_base_floats = 3u * span_rows;
    const size_t rot_base_floats = 7u * span_rows;
    for (const auto& sp : spans) {
        xyz_copies.push_back({sp.start * 3u * sizeof(float), sp.packed_off * 3u * sizeof(float),
                              sp.len * 3u * sizeof(float)});
        so_copies.push_back({sp.start * 4u * sizeof(float), (so_base_floats + sp.packed_off * 4u) * sizeof(float),
                             sp.len * 4u * sizeof(float)});
        rot_copies.push_back({sp.start * 4u * sizeof(float), (rot_base_floats + sp.packed_off * 4u) * sizeof(float),
                              sp.len * 4u * sizeof(float)});
    }

    const size_t total_bytes = 11u * span_rows * sizeof(float);
    allocStagingBuffer(total_bytes);
    std::lock_guard<std::mutex> lock(stager.mutex);
    {
        DEVICE_GUARD;
        bufferMemoryBarrier({
            { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
            { buffers.rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_WRITE },
        }, TRANSFER_READ);
        vkCmdCopyBuffer(command_buffer, buffers.xyz_ws.deviceBuffer.buffer, stager.buffer,
                        static_cast<uint32_t>(xyz_copies.size()), xyz_copies.data());
        vkCmdCopyBuffer(command_buffer, buffers.scales_opacs.deviceBuffer.buffer, stager.buffer,
                        static_cast<uint32_t>(so_copies.size()), so_copies.data());
        vkCmdCopyBuffer(command_buffer, buffers.rotations.deviceBuffer.buffer, stager.buffer,
                        static_cast<uint32_t>(rot_copies.size()), rot_copies.data());
        VkBufferMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.buffer = stager.buffer;
        to_host.offset = 0u;
        to_host.size = total_bytes;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &to_host, 0, nullptr);
    }
    HOST_GUARD;
    void* mapped = nullptr;
    checkInitialization(vkMapMemory(device, stager.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                        "Failed to map stager for readLivePosesSparse");
    const auto* packed = static_cast<const float*>(mapped);
    const float* xyz_src = packed;
    const float* so_src = packed + so_base_floats;
    const float* rot_src = packed + rot_base_floats;
    for (size_t i = 0; i < k; ++i) {
        const size_t p = lookupSpanPackedRow(spans, row_indices[i]);
        std::memcpy(&xyz_out[3u * i], &xyz_src[3u * p], 3u * sizeof(float));
        std::memcpy(&scales_opacs_out[4u * i], &so_src[4u * p], 4u * sizeof(float));
        std::memcpy(&rotations_out[4u * i], &rot_src[4u * p], 4u * sizeof(float));
    }
    vkUnmapMemory(device, stager.memory);
}

void VulkanGSTrainer::applyPriorPoseClamps(
    VulkanGSPipelineBuffers& buffers, const std::vector<PriorPoseClampEdit>& edits
) {
    if (edits.empty())
        return;
    if (append_pending)
        waitAppendFence(true);

    // Small batches: single direct upload submission without readback.
    if (edits.size() < 32u) {
        std::vector<float> values(6, 0.0f);
        std::vector<VkBufferCopy> xyz_copies, g_xyz_copies, scale_copies, g_scale_copies;
        for (const auto& edit : edits) {
            const size_t row = static_cast<size_t>(edit.row);
            if (edit.clamp_pos) {
                const size_t off = values.size() * sizeof(float);
                values.insert(values.end(), edit.xyz, edit.xyz + 3);
                xyz_copies.push_back({off, row * 3u * sizeof(float), 3u * sizeof(float)});
                g_xyz_copies.push_back({0u, row * 6u * sizeof(float), 6u * sizeof(float)});
            }
            if (edit.clamp_scale) {
                const size_t off = values.size() * sizeof(float);
                values.insert(values.end(), edit.scale, edit.scale + 3);
                scale_copies.push_back({off, row * 4u * sizeof(float), 3u * sizeof(float)});
                g_scale_copies.push_back({0u, (row * 8u + 0u) * sizeof(float), 3u * sizeof(float)});
                g_scale_copies.push_back({0u, (row * 8u + 4u) * sizeof(float), 3u * sizeof(float)});
            }
        }
        if (xyz_copies.empty() && scale_copies.empty())
            return;
        const size_t upload_bytes = values.size() * sizeof(float);
        allocStagingBuffer(upload_bytes);
        std::lock_guard<std::mutex> lock(stager.mutex);
        {
            HOST_GUARD;
            void* mapped = nullptr;
            checkInitialization(vkMapMemory(device, stager.memory, 0, upload_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                                "Failed to map stager for applyPriorPoseClamps");
            std::memcpy(mapped, values.data(), upload_bytes);
            vkUnmapMemory(device, stager.memory);
        }
        {
            DEVICE_GUARD;
            memoryBarrier(TRANSFER_COMPUTE_SHADER_READ_WRITE, TRANSFER_WRITE);
            if (!xyz_copies.empty()) {
                vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.xyz_ws.deviceBuffer.buffer,
                                static_cast<uint32_t>(xyz_copies.size()), xyz_copies.data());
                vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_xyz_ws.deviceBuffer.buffer,
                                static_cast<uint32_t>(g_xyz_copies.size()), g_xyz_copies.data());
            }
            if (!scale_copies.empty()) {
                vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.scales_opacs.deviceBuffer.buffer,
                                static_cast<uint32_t>(scale_copies.size()), scale_copies.data());
                vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_scales_opacs.deviceBuffer.buffer,
                                static_cast<uint32_t>(g_scale_copies.size()), g_scale_copies.data());
            }
            memoryBarrier(TRANSFER_WRITE, TRANSFER_COMPUTE_SHADER_READ_WRITE);
        }
        HOST_GUARD;
        return;
    }

    // Large batches (>= 32 rows): span-coalesced read-modify-write so AMD RADV executes O(num_spans)
    // bulk copies instead of O(5 * K) tiny 12-byte VkBufferCopy regions (bit-exact on all untouched fields).
    std::vector<size_t> pos_rows, scale_rows;
    pos_rows.reserve(edits.size());
    scale_rows.reserve(edits.size());
    for (const auto& e : edits) {
        if (e.clamp_pos) pos_rows.push_back(static_cast<size_t>(e.row));
        if (e.clamp_scale) scale_rows.push_back(static_cast<size_t>(e.row));
    }
    if (pos_rows.empty() && scale_rows.empty())
        return;
    std::sort(pos_rows.begin(), pos_rows.end());
    std::sort(scale_rows.begin(), scale_rows.end());
    size_t pos_span_rows = 0u, scale_span_rows = 0u;
    const auto pos_spans = buildCoalescedRowSpans(pos_rows, 256u, pos_span_rows);
    const auto scale_spans = buildCoalescedRowSpans(scale_rows, 256u, scale_span_rows);

    const size_t xyz_off = 0u;
    const size_t g_xyz_off = xyz_off + pos_span_rows * 3u * sizeof(float);
    const size_t so_off = g_xyz_off + pos_span_rows * 6u * sizeof(float);
    const size_t g_so_off = so_off + scale_span_rows * 4u * sizeof(float);
    const size_t total_bytes = g_so_off + scale_span_rows * 8u * sizeof(float);

    std::vector<VkBufferCopy> r_xyz, w_xyz, r_gxyz, w_gxyz, r_so, w_so, r_gso, w_gso;
    for (const auto& sp : pos_spans) {
        const size_t b_xyz = sp.len * 3u * sizeof(float);
        const size_t s_xyz = xyz_off + sp.packed_off * 3u * sizeof(float);
        const size_t d_xyz = sp.start * 3u * sizeof(float);
        r_xyz.push_back({d_xyz, s_xyz, b_xyz});
        w_xyz.push_back({s_xyz, d_xyz, b_xyz});

        const size_t b_g = sp.len * 6u * sizeof(float);
        const size_t s_g = g_xyz_off + sp.packed_off * 6u * sizeof(float);
        const size_t d_g = sp.start * 6u * sizeof(float);
        r_gxyz.push_back({d_g, s_g, b_g});
        w_gxyz.push_back({s_g, d_g, b_g});
    }
    for (const auto& sp : scale_spans) {
        const size_t b_so = sp.len * 4u * sizeof(float);
        const size_t s_so = so_off + sp.packed_off * 4u * sizeof(float);
        const size_t d_so = sp.start * 4u * sizeof(float);
        r_so.push_back({d_so, s_so, b_so});
        w_so.push_back({s_so, d_so, b_so});

        const size_t b_g = sp.len * 8u * sizeof(float);
        const size_t s_g = g_so_off + sp.packed_off * 8u * sizeof(float);
        const size_t d_g = sp.start * 8u * sizeof(float);
        r_gso.push_back({d_g, s_g, b_g});
        w_gso.push_back({s_g, d_g, b_g});
    }

    allocStagingBuffer(total_bytes);
    std::lock_guard<std::mutex> lock(stager.mutex);
    {
        DEVICE_GUARD;
        memoryBarrier(TRANSFER_COMPUTE_SHADER_WRITE, TRANSFER_READ);
        if (!r_xyz.empty()) {
            vkCmdCopyBuffer(command_buffer, buffers.xyz_ws.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(r_xyz.size()), r_xyz.data());
            vkCmdCopyBuffer(command_buffer, buffers.g_xyz_ws.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(r_gxyz.size()), r_gxyz.data());
        }
        if (!r_so.empty()) {
            vkCmdCopyBuffer(command_buffer, buffers.scales_opacs.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(r_so.size()), r_so.data());
            vkCmdCopyBuffer(command_buffer, buffers.g_scales_opacs.deviceBuffer.buffer, stager.buffer,
                            static_cast<uint32_t>(r_gso.size()), r_gso.data());
        }
        VkBufferMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.buffer = stager.buffer;
        to_host.offset = 0u;
        to_host.size = total_bytes;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &to_host, 0, nullptr);
    }
    {
        HOST_GUARD;
        void* mapped = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                            "Failed to map stager for applyPriorPoseClamps span patch");
        auto* base = static_cast<uint8_t*>(mapped);
        auto* xyz_buf = reinterpret_cast<float*>(base + xyz_off);
        auto* gxyz_buf = reinterpret_cast<float*>(base + g_xyz_off);
        auto* so_buf = reinterpret_cast<float*>(base + so_off);
        auto* gso_buf = reinterpret_cast<float*>(base + g_so_off);
        for (const auto& edit : edits) {
            const size_t row = static_cast<size_t>(edit.row);
            if (edit.clamp_pos) {
                const size_t p = lookupSpanPackedRow(pos_spans, row);
                std::memcpy(&xyz_buf[3u * p], edit.xyz, 3u * sizeof(float));
                std::memset(&gxyz_buf[6u * p], 0, 6u * sizeof(float));
            }
            if (edit.clamp_scale) {
                const size_t p = lookupSpanPackedRow(scale_spans, row);
                std::memcpy(&so_buf[4u * p], edit.scale, 3u * sizeof(float));
                std::memset(&gso_buf[8u * p + 0u], 0, 3u * sizeof(float));
                std::memset(&gso_buf[8u * p + 4u], 0, 3u * sizeof(float));
            }
        }
        vkUnmapMemory(device, stager.memory);
    }
    {
        DEVICE_GUARD;
        memoryBarrier(TRANSFER_COMPUTE_SHADER_READ_WRITE, TRANSFER_WRITE);
        if (!w_xyz.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.xyz_ws.deviceBuffer.buffer,
                            static_cast<uint32_t>(w_xyz.size()), w_xyz.data());
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_xyz_ws.deviceBuffer.buffer,
                            static_cast<uint32_t>(w_gxyz.size()), w_gxyz.data());
        }
        if (!w_so.empty()) {
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.scales_opacs.deviceBuffer.buffer,
                            static_cast<uint32_t>(w_so.size()), w_so.data());
            vkCmdCopyBuffer(command_buffer, stager.buffer, buffers.g_scales_opacs.deviceBuffer.buffer,
                            static_cast<uint32_t>(w_gso.size()), w_gso.data());
        }
        memoryBarrier(TRANSFER_WRITE, TRANSFER_COMPUTE_SHADER_READ_WRITE);
    }
    HOST_GUARD;
}

void VulkanGSTrainer::compactFadedPriors(
    VulkanGSPipelineBuffers& buffers, const std::vector<uint32_t>& keep
) {
    if (append_pending)
        waitAppendFence(true);
    if (keep.size() != buffers.num_splats)
        compact_by_keep_indices(buffers, keep, /*bump_generation=*/true);
}

void VulkanGSTrainer::applyMeasuredAdc(
    VulkanGSPipelineBuffers& buffers, int32_t measured_group, const std::vector<uint32_t>& keep,
    const std::vector<uint32_t>& split, const std::vector<AdcScaleEdit>& scale_edits
) {
    const auto old_count = buffers.num_splats;
    applyAdcScaleEdits(buffers, scale_edits);
    if (keep.size() != old_count)
        compact_by_keep_indices(buffers, keep, split.empty());
    if (!split.empty()) {
        // The stock split shader writes all child parameters. The shared append
        // path reserves storage and installs the UID, role and permission tables.
        const std::vector<int32_t> groups(split.size(), measured_group);
        const auto first_child = buffers.num_splats;
        append_splats_preserving_optimizer(buffers, nullptr, nullptr, nullptr, nullptr, nullptr,
                                           groups.data(), split.size());
        settleAppendRecording();
        resizeDeviceBuffer(group_op_rows, split.size());
        uploadDeviceSlice(group_op_rows.deviceBuffer, 0, split.data(), split.size() * sizeof(uint32_t));
        VulkanGSDefaultStrategyUniforms uniforms{};
        uniforms.num_splats = static_cast<uint32_t>(buffers.num_splats);
        uniforms.old_num_splats = static_cast<uint32_t>(first_child);
        uniforms.seed = std::uniform_int_distribution<uint32_t>()(rng);
        dispatchDefaultSplit(buffers, uniforms, group_op_rows.deviceBuffer);
    } else if (keep.size() == old_count && !scale_edits.empty()) {
        bumpMapGeneration();
    }
}

void VulkanGSTrainer::executeDefaultPostBackward(
    const TrainerConfig &config,
    const VulkanGSRendererUniforms& renderer_uniforms,
    VulkanGSPipelineBuffers& buffers,
    int step
) {
    if (config.external_strategy_mode) {
        return;
    }
    requireAlignedParamMasks(buffers.num_splats);
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::DefaultPostBackward> timer(this);

    size_t num_splats = buffers.num_splats;
    if (num_splats == 0)
        return;
    const bool pg_mask_active = has_per_gaussian_param_masks();
    const uint32_t width = renderer_uniforms.image_width;
    const uint32_t height = renderer_uniforms.image_height;

    VulkanGSDefaultStrategyUniforms uniforms{};
    uniforms.num_splats = (uint32_t)num_splats;
    uniforms.old_num_splats = (uint32_t)num_splats;
    uniforms.seed = std::uniform_int_distribution<uint32_t>()(rng);
    uniforms.image_width = width;
    uniforms.image_height = height;
    uniforms.step = step;
    uniforms.prune_opa = config.prune_opa;
    uniforms.grow_grad2d = config.grow_grad2d;
    uniforms.grow_scale3d = config.grow_scale3d * scene_scale;
    uniforms.grow_scale2d = config.grow_scale2d;
    uniforms.prune_scale3d = config.prune_scale3d * scene_scale;
    uniforms.prune_scale2d = config.prune_scale2d;
    uniforms.refine_scale2d_stop_iter = config.refine_scale2d_stop_iter;
    uniforms.refine_start_iter = config.refine_start_iter;
    uniforms.refine_stop_iter = config.refine_stop_iter;
    uniforms.reset_every = config.reset_every;
    uniforms.refine_every = config.refine_every;
    uniforms.pause_refine_after_reset = config.pause_refine_after_reset >= 0 ?
        config.pause_refine_after_reset :
        (int32_t)dataset_train.size() + uniforms.refine_every;
    uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
    uniforms.protect_structural_groups = config.mcmc_protect_structural_groups ? 1u : 0u;
    uniforms.structural_reset_opa = config.structural_reset_opa;

    const bool freeze_active = (config.freeze_geometry_after_iter > 0 &&
                                step >= config.freeze_geometry_after_iter);
    const bool selective_active = (freeze_active && config.selective_plane_freeze &&
                                   num_anchored_splats > 0 && !selective_freeze_unfrozen);
    if (step >= uniforms.refine_stop_iter || (freeze_active && !selective_active))
        return;

    bufferMemoryBarrier({
        { buffers.v_xy_vs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.radii.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.default_grad.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.default_radii.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);

    executeCompute(
        {{num_splats, 256}},
        &uniforms, sizeof(uniforms),
        pipeline_default.update_state,
        {
            buffers.v_xy_vs.deviceBuffer,
            buffers.radii.deviceBuffer,
            resizeDeviceBuffer(buffers.default_grad, 2*num_splats),
            resizeDeviceBuffer(buffers.default_radii, num_splats),
        },
        GATE_POST
    );
    bufferMemoryBarrier({
        { buffers.default_grad.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        { buffers.default_radii.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ);

    const bool freeze_prune_step = (config.enable_pre_freeze_prune &&
                                    config.freeze_geometry_after_iter > 0 &&
                                    step == config.freeze_geometry_after_iter - 1);
    if ((step > uniforms.refine_start_iter
         && step % uniforms.refine_every == 0
         && (step % uniforms.reset_every >= uniforms.pause_refine_after_reset))
        || freeze_prune_step
    ) {
        // grow GS (skip growth on the pre-freeze compaction step)
        int num_dupli = 0;
        int num_split = 0;
        if (!freeze_prune_step) {
            ensureGroupBuffersOnDevice(buffers, num_splats);
            ensureCellCreditBuffersOnDevice(buffers, num_splats);
            if (buffers.default_spec_remaining.deviceBuffer.buffer == VK_NULL_HANDLE)
                resizeDeviceBuffer(buffers.default_spec_remaining, 1);

            size_t cur_spec = 0;
            if (!splat_group_ids.empty()) {
                const size_t n_g = std::min(num_splats, splat_group_ids.size());
                for (size_t i = 0; i < n_g; ++i) {
                    if (splat_group_ids[i] >= 0)
                        ++cur_spec;
                }
            }
            const bool has_spec_cap = (config.cap_speculative_max > 0);
            const size_t allow_spec = has_spec_cap
                ? ((cur_spec < static_cast<size_t>(config.cap_speculative_max))
                    ? (static_cast<size_t>(config.cap_speculative_max) - cur_spec)
                    : 0)
                : std::numeric_limits<size_t>::max();
            if (has_spec_cap) {
                const uint32_t init_spec = static_cast<uint32_t>(
                    std::min<size_t>(allow_spec, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
                vkCmdFillBuffer(command_buffer, buffers.default_spec_remaining.deviceBuffer.buffer,
                                0, sizeof(int32_t), init_spec);
            }

            uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
            uniforms.has_splat_states = (!splat_states.empty()) ? 1u : 0u;
            uniforms.has_splat_gids = (!splat_group_ids.empty()) ? 1u : 0u;
            uniforms.use_local_cell_credits = use_local_cell_credits_ ? 1u : 0u;
            uniforms.has_spec_cap = has_spec_cap ? 1u : 0u;
            uniforms.num_cells = use_local_cell_credits_ ? static_cast<uint32_t>(cell_credits_host.size()) : 0u;

            bufferMemoryBarrier({
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_cell_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.cell_credits.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.default_spec_remaining.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);

            executeCompute(
                {{num_splats, 256}},
                &uniforms, sizeof(uniforms),
                pipeline_default.compute_grow_mask,
                {
                    buffers.default_grad.deviceBuffer,
                    buffers.default_radii.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                    resizeDeviceBuffer(buffers.default_dupli_mask, num_splats),
                    resizeDeviceBuffer(buffers.default_split_mask, num_splats),
                    buffers.splat_state.deviceBuffer,
                    buffers.group_ids.deviceBuffer,
                    buffers.splat_cell_ids.deviceBuffer,
                    buffers.cell_credits.deviceBuffer,
                    buffers.default_spec_remaining.deviceBuffer,
                }
            );
            if (use_local_cell_credits_ && !cell_credits_host.empty())
                cell_credits_gpu_dirty_ = true;

            if (config.selective_plane_freeze && num_anchored_splats > 0 &&
                num_anchored_splats <= num_splats) {
                bufferMemoryBarrier({
                    { buffers.default_dupli_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
                    { buffers.default_split_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
                }, TRANSFER_WRITE);
                vkCmdFillBuffer(command_buffer, buffers.default_dupli_mask.deviceBuffer.buffer,
                                0, num_anchored_splats * sizeof(int32_t), 0u);
                vkCmdFillBuffer(command_buffer, buffers.default_split_mask.deviceBuffer.buffer,
                                0, num_anchored_splats * sizeof(int32_t), 0u);
                bufferMemoryBarrier({
                    { buffers.default_dupli_mask.deviceBuffer, TRANSFER_WRITE },
                    { buffers.default_split_mask.deviceBuffer, TRANSFER_WRITE },
                    { buffers.cell_credits.deviceBuffer, COMPUTE_SHADER_WRITE },
                    { buffers.default_spec_remaining.deviceBuffer, COMPUTE_SHADER_WRITE },
                }, COMPUTE_SHADER_READ);
            } else {
                bufferMemoryBarrier({
                    { buffers.default_dupli_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
                    { buffers.default_split_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
                    { buffers.cell_credits.deviceBuffer, COMPUTE_SHADER_WRITE },
                    { buffers.default_spec_remaining.deviceBuffer, COMPUTE_SHADER_WRITE },
                }, COMPUTE_SHADER_READ);
            }

            num_dupli = executeSum(buffers, buffers.default_dupli_mask);
            num_split = executeSum(buffers, buffers.default_split_mask);

            const size_t growth_cap_lim = get_growth_cap();
            const size_t effective_cap = (config.cap_max > 0)
                ? std::min(static_cast<size_t>(config.cap_max), growth_cap_lim)
                : growth_cap_lim;
            const bool has_eff_cap = effective_cap < std::numeric_limits<size_t>::max();
            if (has_eff_cap && (num_splats + static_cast<size_t>(num_dupli + num_split) > effective_cap)) {
                ++adc_host_mask_readbacks_;
                copyFromDevice(buffers.default_dupli_mask);
                copyFromDevice(buffers.default_split_mask);
                copyFromDevice(buffers.default_grad);
                auto score_of = [&](size_t i) -> float {
                    if (2 * i + 1 >= buffers.default_grad.size())
                        return 0.0f;
                    return buffers.default_grad[2 * i] / std::max(buffers.default_grad[2 * i + 1], 1.0f);
                };
                const size_t allow_tot = (num_splats < effective_cap) ? (effective_cap - num_splats) : 0;
                std::vector<std::pair<float, size_t>> cand;
                cand.reserve(static_cast<size_t>(num_dupli + num_split));
                for (size_t i = 0; i < num_splats; ++i) {
                    const bool d = (i < buffers.default_dupli_mask.size() && buffers.default_dupli_mask[i] != 0);
                    const bool s = (i < buffers.default_split_mask.size() && buffers.default_split_mask[i] != 0);
                    if (d && s)
                        buffers.default_dupli_mask[i] = 0;
                    if (d || s)
                        cand.push_back({score_of(i), i});
                }
                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                size_t used = 0;
                size_t used_spec = 0;
                std::vector<int32_t> credit_refunds;
                if (use_local_cell_credits_)
                    credit_refunds.assign(cell_credits_host.size(), 0);
                for (const auto& [sc, idx] : cand) {
                    const size_t want = static_cast<size_t>((buffers.default_dupli_mask[idx] ? 1 : 0) +
                                                            (buffers.default_split_mask[idx] ? 1 : 0));
                    const bool is_spec = (idx < splat_group_ids.size() && splat_group_ids[idx] >= 0);
                    if (used + want <= allow_tot && (!is_spec || used_spec + want <= allow_spec)) {
                        used += want;
                        if (is_spec)
                            used_spec += want;
                    } else {
                        buffers.default_dupli_mask[idx] = 0;
                        buffers.default_split_mask[idx] = 0;
                        if (use_local_cell_credits_ && idx < splat_cell_ids.size()) {
                            int32_t cid = splat_cell_ids[idx];
                            if (cid >= 0 && static_cast<size_t>(cid) < credit_refunds.size())
                                credit_refunds[cid] += 1;
                        }
                    }
                }
                if (use_local_cell_credits_ && !credit_refunds.empty()) {
                    copyFromDevice(buffers.cell_credits);
                    for (size_t c = 0; c < credit_refunds.size() && c < buffers.cell_credits.size(); ++c)
                        buffers.cell_credits[c] += credit_refunds[c];
                    copyToDevice(buffers.cell_credits);
                }
                copyToDevice(buffers.default_dupli_mask);
                copyToDevice(buffers.default_split_mask);
                bufferMemoryBarrier({
                    { buffers.default_dupli_mask.deviceBuffer, TRANSFER_WRITE },
                    { buffers.default_split_mask.deviceBuffer, TRANSFER_WRITE },
                    { buffers.cell_credits.deviceBuffer, TRANSFER_WRITE },
                }, COMPUTE_SHADER_READ);
                num_dupli = executeSum(buffers, buffers.default_dupli_mask);
                num_split = executeSum(buffers, buffers.default_split_mask);
            }
        }

        const bool had_active_dispatch =
            use_active_index_dispatch_ &&
            !use_ago_indirect_dispatch_ &&
            (active_set_generation_ == map_generation_);

        auto syncHostMetadataSize = [&](size_t expected_n) {
            if (!splat_group_ids.empty() && splat_group_ids.size() != expected_n)
                splat_group_ids.resize(expected_n, -1);
            if (!splat_entity_ids.empty() && splat_entity_ids.size() != expected_n)
                splat_entity_ids.resize(expected_n, -1);
            if (!splat_states.empty() && splat_states.size() != expected_n)
                splat_states.resize(expected_n, 5u);
            if (!splat_anchors_host.empty() && splat_anchors_host.size() != 8 * expected_n)
                splat_anchors_host.resize(8 * expected_n, 0.0f);
            if (use_local_cell_credits_ && splat_cell_ids.size() != expected_n)
                splat_cell_ids.resize(expected_n, -1);
            if (!per_gaussian_param_masks_host_.empty() && per_gaussian_param_masks_host_.size() != expected_n)
                per_gaussian_param_masks_host_.resize(expected_n, 63u);
        };

        if (num_dupli + num_split > 0) {
            if (has_per_gaussian_param_masks())
                invalidateParamMaskAlignment();
            size_t new_num_splats = num_splats + num_dupli + num_split;
            barrierAllGaussParams(buffers);
            resizeAndCopyDeviceBuffer(buffers.xyz_ws, 3*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.sh_coeffs, 16*3*_CEIL_ROUND(new_num_splats,SH_REORDER_SIZE), false);
            resizeAndCopyDeviceBuffer(buffers.rotations, 4*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.scales_opacs, 4*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.g_xyz_ws, 3*2*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_1, 16*3*_CEIL_ROUND(new_num_splats,SH_REORDER_SIZE), false);
            resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_2, 16*3*_CEIL_ROUND(new_num_splats,SH_REORDER_SIZE), false);
            resizeAndCopyDeviceBuffer(buffers.g_rotations, 4*2*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 4*2*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.default_grad, 2*new_num_splats, false);
            resizeAndCopyDeviceBuffer(buffers.default_radii, new_num_splats, false);
            buffers.num_splats = new_num_splats;
            bumpMapGeneration();
            barrierAllGaussParams(buffers);
            syncHostMetadataSize(num_splats);
        }

        auto propagateSpawnedMetadata = [&](size_t base_n, int count) {
            if (count <= 0)
                return;
            // Always assign fresh monotonic UIDs to newly spawned duplicate/split children
            if (splat_uids.size() < base_n) {
                size_t old_sz = splat_uids.size();
                splat_uids.resize(base_n);
                for (size_t i = old_sz; i < base_n; ++i)
                    splat_uids[i] = next_splat_uid_++;
            }
            splat_uids.resize(base_n + static_cast<size_t>(count));
            for (int k = 0; k < count; ++k) {
                splat_uids[base_n + static_cast<size_t>(k)] = next_splat_uid_++;
            }
            if (splat_group_ids.empty() && splat_entity_ids.empty() && splat_states.empty() &&
                splat_anchors_host.empty() && !use_local_cell_credits_ && !pg_mask_active)
                return;
            syncHostMetadataSize(base_n);
            copyFromDevice(buffers._temp_indices);
            auto extendScalar = [&](auto& vec, auto fill) {
                vec.resize(base_n + static_cast<size_t>(count), fill);
                for (int k = 0; k < count && (size_t)k < buffers._temp_indices.size(); ++k) {
                    int32_t src = buffers._temp_indices[k];
                    if (src >= 0 && (size_t)src < base_n)
                        vec[base_n + static_cast<size_t>(k)] = vec[src];
                }
            };
            if (!splat_group_ids.empty()) extendScalar(splat_group_ids, int32_t(-1));
            if (!splat_entity_ids.empty()) extendScalar(splat_entity_ids, int32_t(-1));
            if (!splat_states.empty()) extendScalar(splat_states, uint32_t(5u));
            if (pg_mask_active) extendScalar(per_gaussian_param_masks_host_, uint32_t(0u));
            if (use_local_cell_credits_) extendScalar(splat_cell_ids, int32_t(-1));
            if (!splat_anchors_host.empty()) {
                splat_anchors_host.resize(8 * (base_n + static_cast<size_t>(count)), 0.0f);
                for (int k = 0; k < count && (size_t)k < buffers._temp_indices.size(); ++k) {
                    int32_t src = buffers._temp_indices[k];
                    if (src >= 0 && (size_t)src < base_n)
                        std::memcpy(&splat_anchors_host[8 * (base_n + static_cast<size_t>(k))], &splat_anchors_host[8 * src], 8 * sizeof(float));
                }
            }
        };

        if (num_dupli > 0) {
            executeWhere(buffers, buffers.default_dupli_mask, buffers._temp_indices);
            bufferMemoryBarrier({
                { buffers._temp_indices.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            }, TRANSFER_COMPUTE_SHADER_READ);

            uniforms.num_splats = (uint32_t)(num_splats + num_dupli);
            uniforms.old_num_splats = (uint32_t)(num_splats);
            executeCompute(
                {{num_dupli, 256}},
                &uniforms, sizeof(uniforms),
                pipeline_default.duplicate,
                {
                    buffers._temp_indices.deviceBuffer,
                    buffers.xyz_ws.deviceBuffer,
                    buffers.sh_coeffs.deviceBuffer,
                    buffers.rotations.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                    buffers.g_xyz_ws.deviceBuffer,
                    buffers.g_sh_coeffs_1.deviceBuffer,
                    buffers.g_sh_coeffs_2.deviceBuffer,
                    buffers.g_rotations.deviceBuffer,
                    buffers.g_scales_opacs.deviceBuffer,
                    buffers.default_grad.deviceBuffer,
                    buffers.default_radii.deviceBuffer,
                }
            );
            barrierAllGaussParams(buffers);
            propagateSpawnedMetadata(num_splats, num_dupli);
        }

        if (num_split > 0) {
            executeWhere(buffers, buffers.default_split_mask, buffers._temp_indices);
            uniforms.num_splats = (uint32_t)(num_splats + num_dupli + num_split);
            uniforms.old_num_splats = (uint32_t)(num_splats + num_dupli);
            dispatchDefaultSplit(buffers, uniforms, buffers._temp_indices.deviceBuffer);
            propagateSpawnedMetadata(num_splats + static_cast<size_t>(num_dupli), num_split);
        }

        // prune GS

        num_splats = buffers.num_splats;
        syncHostMetadataSize(num_splats);
        if (num_dupli + num_split > 0) {
            if (!splat_group_ids.empty()) {
                buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
                copyToDevice(buffers.group_ids);
            }
            if (!splat_states.empty()) {
                buffers.splat_state.assign(splat_states.begin(), splat_states.end());
                copyToDevice(buffers.splat_state);
            }
        }
        ensureGroupBuffersOnDevice(buffers, num_splats);
        uniforms.num_splats = (uint32_t)num_splats;
        uniforms.old_num_splats = (uint32_t)num_splats;
        uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
        uniforms.protect_structural_groups = config.mcmc_protect_structural_groups ? 1u : 0u;
        uniforms.has_splat_states = (!splat_states.empty()) ? 1u : 0u;
        uniforms.has_splat_gids = (!splat_group_ids.empty()) ? 1u : 0u;
        uniforms.structural_reset_opa = config.structural_reset_opa;
        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers.default_radii.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ);
        executeCompute(
            {{num_splats, 256}},
            &uniforms, sizeof(uniforms),
            pipeline_default.compute_prune_mask,
            {
                buffers.scales_opacs.deviceBuffer,
                buffers.default_radii.deviceBuffer,
                resizeDeviceBuffer(buffers.default_keep_mask, num_splats),
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
            }
        );
        if (config.selective_plane_freeze && num_anchored_splats > 0 &&
            num_anchored_splats <= num_splats) {
            bufferMemoryBarrier({
                { buffers.default_keep_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_WRITE);
            vkCmdFillBuffer(command_buffer, buffers.default_keep_mask.deviceBuffer.buffer,
                            0, num_anchored_splats * sizeof(int32_t), 1u);
            bufferMemoryBarrier({
                { buffers.default_keep_mask.deviceBuffer, TRANSFER_WRITE },
            }, COMPUTE_SHADER_READ);
            if (!splat_states.empty() || !splat_group_ids.empty()) {
                copyFromDevice(buffers.default_keep_mask);
                bool modified_keep = false;
                for (size_t i = 0; i < num_anchored_splats && i < buffers.default_keep_mask.size(); ++i) {
                    int32_t gid = (i < splat_group_ids.size()) ? splat_group_ids[i] : -1;
                    uint32_t st = (i < splat_states.size()) ? splat_states[i] : 0xFFFFFFFFu;
                    bool grp_ret = (gid >= 0 && (size_t)gid < buffers.group_state.size() && buffers.group_state[gid] == 3u);
                    if (grp_ret || st == 4u) {
                        if (buffers.default_keep_mask[i] != 0) {
                            buffers.default_keep_mask[i] = 0;
                            modified_keep = true;
                        }
                    }
                }
                if (modified_keep) {
                    copyToDevice(buffers.default_keep_mask);
                    bufferMemoryBarrier({
                        { buffers.default_keep_mask.deviceBuffer, TRANSFER_WRITE },
                    }, COMPUTE_SHADER_READ);
                }
            }
        } else {
            bufferMemoryBarrier({
                { buffers.default_keep_mask.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ);
        }

        int num_keep = executeSum(buffers, buffers.default_keep_mask);
        int num_prune = (int)num_splats - num_keep;

        if (num_prune > 0) {
            if (has_per_gaussian_param_masks())
                invalidateParamMaskAlignment();
            if (!splat_group_ids.empty() || !splat_entity_ids.empty() || !splat_states.empty() ||
                !splat_anchors_host.empty() || use_local_cell_credits_ || !splat_uids.empty() ||
                pg_mask_active) {
                syncHostMetadataSize(num_splats);
                copyFromDevice(buffers.default_keep_mask);
                auto filterScalar = [&](auto& vec, auto fill) {
                    using Elem = typename std::remove_reference_t<decltype(vec)>::value_type;
                    std::vector<Elem> kept;
                    kept.reserve(num_keep);
                    for (size_t i = 0; i < num_splats && i < buffers.default_keep_mask.size(); ++i) {
                        if (buffers.default_keep_mask[i])
                            kept.push_back(i < vec.size() ? vec[i] : fill);
                    }
                    kept.resize(num_keep, fill);
                    vec = std::move(kept);
                };
                if (!splat_group_ids.empty()) filterScalar(splat_group_ids, int32_t(-1));
                if (!splat_entity_ids.empty()) filterScalar(splat_entity_ids, int32_t(-1));
                if (!splat_uids.empty()) filterScalar(splat_uids, uint64_t(0u));
                if (!splat_states.empty()) filterScalar(splat_states, uint32_t(5u));
                if (pg_mask_active) filterScalar(per_gaussian_param_masks_host_, uint32_t(0u));
                if (use_local_cell_credits_) filterScalar(splat_cell_ids, int32_t(-1));
                if (!splat_anchors_host.empty()) {
                    std::vector<float> kept_anc(8 * num_keep, 0.0f);
                    size_t dst_k = 0;
                    size_t n_anc = splat_anchors_host.size() / 8;
                    for (size_t i = 0; i < num_splats && i < buffers.default_keep_mask.size() && dst_k < (size_t)num_keep; ++i) {
                        if (buffers.default_keep_mask[i]) {
                            if (i < n_anc)
                                std::memcpy(&kept_anc[8 * dst_k], &splat_anchors_host[8 * i], 8 * sizeof(float));
                            ++dst_k;
                        }
                    }
                    splat_anchors_host = std::move(kept_anc);
                }
            }
            executeCumsum(buffers, buffers.default_keep_mask, buffers._temp_indices);
            
            enum PruneType {
                Default, Sh, Mean
            };
            auto applyPrune = [&](Buffer<float> &buffer, uint32_t stride, PruneType type=Default) {
                uniforms.old_num_splats = (uint32_t)(num_splats);
                uniforms.num_splats = stride / (type == Sh ? 12*4 : type == Mean ? 3 : 1);  // stride
                size_t num_keep_ceil = num_keep,
                    num_splats_ceil = num_splats;
                if (type == Sh || type == Mean) {
                    size_t REORDER_SIZE = type == Sh ? SH_REORDER_SIZE : 1;
                    num_keep_ceil = _CEIL_ROUND(num_keep, REORDER_SIZE);
                    num_splats_ceil = _CEIL_ROUND(num_splats, REORDER_SIZE);
                }
                resizeDeviceBuffer(buffers._temp_gauss_attr, num_keep_ceil*stride);
                executeCompute(
                    {{num_splats_ceil*(type == Default ? stride : 1), 256}},
                    &uniforms, sizeof(uniforms),
                    type == Mean ? pipeline_default.prune_mean :
                        type == Sh ? pipeline_default.prune_sh :
                        pipeline_default.prune,
                    {
                        buffers.default_keep_mask.deviceBuffer,
                        buffers._temp_indices.deviceBuffer,
                        buffer.deviceBuffer,
                        buffers._temp_gauss_attr.deviceBuffer,
                    }
                );
                bufferMemoryBarrier({
                    { buffers._temp_gauss_attr.deviceBuffer, COMPUTE_SHADER_WRITE }
                }, TRANSFER_COMPUTE_SHADER_READ_WRITE);
                copyFromDeviceToDevice(buffers._temp_gauss_attr.deviceBuffer, buffer.deviceBuffer);
                bufferMemoryBarrier({
                    { buffer.deviceBuffer, COMPUTE_SHADER_WRITE }
                }, TRANSFER_READ_WRITE);
            };
            applyPrune(buffers.sh_coeffs, 16*3, Sh);  // do the largest first since buffers._temp_indices reallocs are lazy
            applyPrune(buffers.g_sh_coeffs_1, 16*3, Sh);
            applyPrune(buffers.g_sh_coeffs_2, 16*3, Sh);
            applyPrune(buffers.xyz_ws, 3, Mean);
            applyPrune(buffers.rotations, 4);
            applyPrune(buffers.scales_opacs, 4);
            applyPrune(buffers.g_xyz_ws, 3*2, Mean);
            applyPrune(buffers.g_rotations, 4*2);
            applyPrune(buffers.g_scales_opacs, 4*2);
            // running states - default_grad will be cleared anyway, default_radii might be needed
            if (!(config.refine_scale2d_stop_iter > 0))
                applyPrune(buffers.default_radii, 1);
            #undef applyPrune
            barrierAllGaussParams(buffers);

            buffers.num_splats = num_keep;
            bumpMapGeneration();
        }
        if (num_dupli + num_split > 0 || num_prune > 0) {
            if (!splat_group_ids.empty()) {
                splat_group_ids.resize(buffers.num_splats, -1);
                buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
                copyToDevice(buffers.group_ids);
                syncGroupStateSize(buffers, splat_group_ids.data(), splat_group_ids.size());
                bufferMemoryBarrier({
                    { buffers.group_ids.deviceBuffer, TRANSFER_WRITE },
                }, COMPUTE_SHADER_READ_WRITE);
            }
            if (!splat_entity_ids.empty()) {
                splat_entity_ids.resize(buffers.num_splats, -1);
            }
            if (!splat_states.empty()) {
                splat_states.resize(buffers.num_splats, 5u);
                if (buffers.num_splats > 0)
                    buffers.splat_state.assign(splat_states.begin(), splat_states.end());
                else
                    buffers.splat_state.assign(1, 5u);
                copyToDevice(buffers.splat_state);
                bufferMemoryBarrier({
                    { buffers.splat_state.deviceBuffer, TRANSFER_WRITE },
                }, COMPUTE_SHADER_READ_WRITE);
            }
            if (!splat_anchors_host.empty()) {
                splat_anchors_host.resize(8 * buffers.num_splats, 0.0f);
                if (buffers.num_splats > 0) {
                    buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.end());
                    copyToDevice(buffers.splat_anchor);
                    bufferMemoryBarrier({
                        { buffers.splat_anchor.deviceBuffer, TRANSFER_WRITE },
                    }, COMPUTE_SHADER_READ_WRITE);
                } else if (buffers.splat_anchor.deviceBuffer.buffer != VK_NULL_HANDLE) {
                    buffers.splat_anchor.deviceBuffer.size = 0;
                }
            }
            if (use_local_cell_credits_) {
                splat_cell_ids.resize(buffers.num_splats, -1);
                if (buffers.num_splats > 0) {
                    buffers.splat_cell_ids.assign(splat_cell_ids.begin(), splat_cell_ids.end());
                } else {
                    buffers.splat_cell_ids.assign(1, -1);
                }
                copyToDevice(buffers.splat_cell_ids);
                splat_cell_ids_dirty_ = false;
                bufferMemoryBarrier({
                    { buffers.splat_cell_ids.deviceBuffer, TRANSFER_WRITE },
                }, COMPUTE_SHADER_READ_WRITE);
            }
            if (pg_mask_active) {
                commitParamMasks();
                if (had_active_dispatch && buffers.num_splats > 0)
                    refreshActiveIndicesFromParamMasks(buffers.num_splats);
            }
        }

        // reset running states
        clearDeviceBuffer(buffers.default_grad, 2*buffers.num_splats);
        if (config.refine_scale2d_stop_iter > 0)
            clearDeviceBuffer(buffers.default_radii, buffers.num_splats);
        bufferMemoryBarrier({
            { buffers.default_grad.deviceBuffer, TRANSFER_WRITE },
            { buffers.default_radii.deviceBuffer, TRANSFER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        printf("\n%d dupli, %d split, %d prune -> %d splats\n",
            num_dupli, num_split, num_prune, (int)buffers.num_splats);
        fflush(stdout);
    }

    // reset opacity
    if (step % uniforms.reset_every == 0 && step > 0 &&
        (config.stop_reset_at == -1 || step <= config.stop_reset_at)
    ) {
        num_splats = buffers.num_splats;
        ensureGroupBuffersOnDevice(buffers, num_splats);
        uniforms.num_splats = (uint32_t)num_splats;
        uniforms.old_num_splats = (uint32_t)num_splats;
        uniforms.num_groups = (uint32_t)buffers.group_state.deviceSize();
        uniforms.protect_structural_groups = config.mcmc_protect_structural_groups ? 1u : 0u;
        uniforms.has_splat_states = (!splat_states.empty()) ? 1u : 0u;
        uniforms.has_splat_gids = (!splat_group_ids.empty()) ? 1u : 0u;
        uniforms.structural_reset_opa = config.structural_reset_opa;
        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_splats, 256}},
            &uniforms, sizeof(uniforms),
            pipeline_default.reset_opa,
            {
                buffers.scales_opacs.deviceBuffer,
                buffers.g_scales_opacs.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        if ((!splat_group_ids.empty() || !splat_states.empty()) && buffers.group_state.deviceSize() > 0) {
            ensureGroupBuffersOnDevice(buffers, num_splats);
            Uniform32_t ret_u[2];
            ret_u[0].u = static_cast<uint32_t>(num_splats);
            ret_u[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
            executeCompute(
                {{num_splats, 256}},
                &ret_u, sizeof(ret_u),
                pipeline_mcmc.mask_retracted_group,
                {
                    buffers.group_ids.deviceBuffer,
                    buffers.group_state.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                    buffers.splat_state.deviceBuffer,
                }
            );
            bufferMemoryBarrier({
                { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ);
        }
        printf("\nreset opacity\n");
        fflush(stdout);
    }

  #if 1
    if (step % config.refine_every == 0 && !(config.selective_plane_freeze && num_anchored_splats > 0)) {
        executeMortonSorting(renderer_uniforms, buffers);
    }
  #endif
}


void VulkanGSTrainer::executeMCMCStrategyPass(
    const TrainerConfig &config,
    VulkanGSPipelineBuffers& buffers,
    bool do_relocate,
    bool do_add
) {
    requireAlignedParamMasks(buffers.num_splats);
    DEVICE_GUARD;
    const size_t kGroupSize = 256;
    const size_t kGroupSizeSparse = 64;
    size_t num_splats = buffers.num_splats;
    if (num_splats == 0 || (!do_relocate && !do_add))
        return;
    const bool pg_mask_active = has_per_gaussian_param_masks();

    Uniform32_t uniforms[8];
    uniforms[0].u = (uint32_t)num_splats;
    uniforms[1].u = 0;  // num_add
    uniforms[2].u = std::uniform_int_distribution<uint32_t>()(rng);
    uniforms[3].f = config.min_opacity;
    uniforms[4].u = config.mcmc_protect_structural_groups ? 1u : 0u;

    ensureGroupBuffersOnDevice(buffers, num_splats);
    ensureCellCreditBuffersOnDevice(buffers, num_splats);
    uniforms[5].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
    uniforms[6].u = 0u;
    uniforms[7].u = 0u;

    int32_t num_relocate = 0;
    size_t num_add = 0;

    if (do_relocate) {
        // Relocation */

        // 1) Compute relocation probabilities for all Gaussians (preferring corroborated multi-view cells when active)
        uniforms[6].u = use_local_cell_credits_ ? 1u : 0u;
        uniforms[7].u = use_local_cell_credits_ ? static_cast<uint32_t>(cell_eligible_host.size()) : 0u;
        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_cell_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.cell_eligible.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ);
        executeCompute(
            {{num_splats, kGroupSize}},
            &uniforms, 8*sizeof(Uniform32_t),
            pipeline_mcmc.compute_probs,
            {
                buffers.scales_opacs.deviceBuffer,
                resizeDeviceBuffer(buffers.mcmc_sample_probs, num_splats),
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                buffers.splat_cell_ids.deviceBuffer,
                buffers.cell_eligible.deviceBuffer,
            }
        );

        // 2) Prefix sum the probability array
        bufferMemoryBarrier({
            { buffers.mcmc_sample_probs.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ);
        int32_t total_prob_reloc = executeSum(buffers, buffers.mcmc_sample_probs);
        if (total_prob_reloc > 0) {
            executeCumsum(
                buffers,
                buffers.mcmc_sample_probs,
                buffers.mcmc_sample_probs_cumsum
            );

            // 3) Compute relocation index map
            clearDeviceBuffer(buffers.mcmc_n_idx_buffer, num_splats);
            bufferMemoryBarrier({
                { buffers.mcmc_sample_probs_cumsum.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
                { buffers.mcmc_n_idx_buffer.deviceBuffer, TRANSFER_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
            executeCompute(
                {{num_splats, kGroupSize}},
                &uniforms, 8*sizeof(Uniform32_t),
                pipeline_mcmc.compute_relocation_index_map,
                {
                    buffers.mcmc_sample_probs.deviceBuffer,
                    buffers.mcmc_sample_probs_cumsum.deviceBuffer,
                    resizeDeviceBuffer(buffers.mcmc_index_map, num_splats),
                    buffers.mcmc_n_idx_buffer.deviceBuffer,
                    buffers.group_ids.deviceBuffer,
                    buffers.group_state.deviceBuffer,
                    buffers.splat_state.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                }
            );

            num_relocate = executeSum(buffers, buffers.mcmc_n_idx_buffer);
        }

        const bool protect_groups = config.mcmc_protect_structural_groups && !splat_group_ids.empty();

        if (num_relocate > 0) {
            if (has_per_gaussian_param_masks())
                invalidateParamMaskAlignment();

            // 4) Compute attributes for Gaussians relocated to
            barrierAllGaussParams(buffers);
            executeCompute(
                {{num_splats, kGroupSizeSparse}},
                &uniforms, 8*sizeof(Uniform32_t),
                pipeline_mcmc.compute_relocation,
                {
                    buffers.mcmc_n_idx_buffer.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                    buffers.g_xyz_ws.deviceBuffer,
                    buffers.g_sh_coeffs_1.deviceBuffer,
                    buffers.g_sh_coeffs_2.deviceBuffer,
                    buffers.g_rotations.deviceBuffer,
                    buffers.g_scales_opacs.deviceBuffer,
                }
            );

            // 5) Update attributes for Gaussians relocated from
            barrierAllGaussParams(buffers);
            executeCompute(
                {{num_splats, kGroupSizeSparse}},
                &uniforms, 8*sizeof(Uniform32_t),
                pipeline_mcmc.update_relocation,
                {
                    buffers.mcmc_index_map.deviceBuffer,
                    buffers.xyz_ws.deviceBuffer,
                    buffers.sh_coeffs.deviceBuffer,
                    buffers.rotations.deviceBuffer,
                    buffers.scales_opacs.deviceBuffer,
                    buffers.g_xyz_ws.deviceBuffer,
                    buffers.g_sh_coeffs_1.deviceBuffer,
                    buffers.g_sh_coeffs_2.deviceBuffer,
                    buffers.g_rotations.deviceBuffer,
                    buffers.g_scales_opacs.deviceBuffer,
                }
            );

            // MC-1: Update splat_group_ids, splat_entity_ids, splat_uids, splat_states, splat_anchors_host, splat_cell_ids, per_gaussian_param_masks for relocated dead splats
            const bool had_active_dispatch_reloc =
                use_active_index_dispatch_ &&
                !use_ago_indirect_dispatch_ &&
                (active_set_generation_ == map_generation_);
            bumpMapGeneration();
            if (!splat_group_ids.empty() || !splat_states.empty() || use_local_cell_credits_ || !splat_uids.empty() || pg_mask_active) {
                copyFromDevice(buffers.mcmc_index_map);
                if (!splat_group_ids.empty() && splat_group_ids.size() < num_splats)
                    splat_group_ids.resize(num_splats, -1);
                if (!splat_entity_ids.empty() && splat_entity_ids.size() < num_splats)
                    splat_entity_ids.resize(num_splats, -1);
                if (splat_uids.size() < num_splats) {
                    size_t old_sz = splat_uids.size();
                    splat_uids.resize(num_splats);
                    for (size_t k = old_sz; k < num_splats; ++k)
                        splat_uids[k] = next_splat_uid_++;
                }
                if (!splat_states.empty() && splat_states.size() < num_splats)
                    splat_states.resize(num_splats, 0xFFFFFFFFu);
                if (!splat_anchors_host.empty() && splat_anchors_host.size() < 8 * num_splats)
                    splat_anchors_host.resize(8 * num_splats, 0.0f);
                if (use_local_cell_credits_ && splat_cell_ids.size() < num_splats)
                    splat_cell_ids.resize(num_splats, -1);
                std::vector<int32_t> old_gids = splat_group_ids;
                std::vector<int32_t> old_eids = splat_entity_ids;
                std::vector<uint32_t> old_sts = splat_states;
                std::vector<float> old_anc = splat_anchors_host;
                std::vector<int32_t> old_cids = splat_cell_ids;
                std::vector<uint32_t> old_masks = per_gaussian_param_masks_host_;
                for (size_t i = 0; i < num_splats && i < buffers.mcmc_index_map.size(); ++i) {
                    int32_t src = buffers.mcmc_index_map[i];
                    if (src >= 0 && (size_t)src < num_splats && (size_t)src != i) {
                        uint32_t st_i = (!old_sts.empty() && i < old_sts.size()) ? old_sts[i] : 0xFFFFFFFFu;
                        int32_t gid_i = (!old_gids.empty() && i < old_gids.size()) ? old_gids[i] : -1;
                        if (st_i == 0u || st_i == 1u || (st_i == 0xFFFFFFFFu && protect_groups && gid_i >= 0)) {
                            continue;
                        }
                        if (!splat_group_ids.empty()) {
                            splat_group_ids[i] = old_gids[src];
                        }
                        if (!splat_entity_ids.empty()) {
                            splat_entity_ids[i] = old_eids[src];
                        }
                        // Relocated dead splat becomes a brand-new Gaussian identity (never inherits old evidence)
                        splat_uids[i] = next_splat_uid_++;
                        if (!splat_states.empty()) {
                            splat_states[i] = old_sts[src];
                        }
                        if (!splat_anchors_host.empty()) {
                            std::memcpy(&splat_anchors_host[8 * i], &old_anc[8 * src], 8 * sizeof(float));
                        }
                        if (use_local_cell_credits_) {
                            splat_cell_ids[i] = old_cids[src];
                        }
                        if (pg_mask_active) {
                            uint32_t new_mask = old_masks[src];
                            const uint32_t src_st = (!old_sts.empty() && (size_t)src < old_sts.size()) ? old_sts[src] : 0xFFFFFFFFu;
                            if (new_mask == 0u && src_st != 0u && src_st != 4u) {
                                new_mask = (src_st == 3u) ? 56u : 63u;
                            }
                            per_gaussian_param_masks_host_[i] = new_mask;
                        }
                    }
                }
                if (!splat_group_ids.empty()) {
                    buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.begin() + num_splats);
                    copyToDevice(buffers.group_ids);
                }
                if (!splat_states.empty()) {
                    buffers.splat_state.assign(splat_states.begin(), splat_states.begin() + num_splats);
                    copyToDevice(buffers.splat_state);
                }
                if (!splat_anchors_host.empty()) {
                    buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.begin() + 8 * num_splats);
                    copyToDevice(buffers.splat_anchor);
                }
                if (use_local_cell_credits_) {
                    buffers.splat_cell_ids.assign(splat_cell_ids.begin(), splat_cell_ids.begin() + num_splats);
                    copyToDevice(buffers.splat_cell_ids);
                    splat_cell_ids_dirty_ = false;
                }
                if (pg_mask_active) {
                    commitParamMasks();
                    if (had_active_dispatch_reloc)
                        refreshActiveIndicesFromParamMasks(num_splats);
                }
            }
            mcmc_relocated_count += (size_t)num_relocate;
        }
    }

    if (do_add) {
        // Add more GS */

        const size_t effective_cap = (config.cap_max > 0)
            ? std::min(static_cast<size_t>(config.cap_max), get_growth_cap())
            : get_growth_cap();
        size_t new_num_splats = std::min((size_t)(config.grow_factor * num_splats), effective_cap);
        num_add = std::max(new_num_splats, num_splats) - num_splats;
        if (num_add > 0 && use_local_cell_credits_) {
            if (cell_credits_gpu_dirty_)
                (void)get_local_cell_credits(buffers);
            const size_t n_cells = cell_credits_host.size();
            std::vector<uint8_t> cell_has_parent(n_cells, 0);
            for (size_t i = 0; i < num_splats; ++i) {
                const int32_t cid = (i < splat_cell_ids.size()) ? splat_cell_ids[i] : -1;
                if (cid < 0 || static_cast<size_t>(cid) >= n_cells || cell_credits_host[cid] <= 0 || cell_has_parent[cid])
                    continue;
                const uint32_t st = (!splat_states.empty() && i < splat_states.size()) ? splat_states[i] : 0xFFFFFFFFu;
                if (st == 0u || st == 1u || st == 4u)
                    continue;
                if (st != 2u && st != 3u && st != 5u) {
                    const int32_t gid = (!splat_group_ids.empty() && i < splat_group_ids.size()) ? splat_group_ids[i] : -1;
                    if (gid >= 0) {
                        if (config.mcmc_protect_structural_groups)
                            continue;
                        if (static_cast<size_t>(gid) < buffers.group_state.size() &&
                            (buffers.group_state[gid] == 1u || buffers.group_state[gid] == 3u))
                            continue;
                    }
                }
                cell_has_parent[cid] = 1;
            }
            size_t total_positive_cell_credits = 0;
            for (size_t c = 0; c < n_cells; ++c) {
                if (cell_has_parent[c] && cell_credits_host[c] > 0)
                    total_positive_cell_credits += static_cast<size_t>(cell_credits_host[c]);
            }
            num_add = std::min(num_add, total_positive_cell_credits);
            new_num_splats = num_splats + num_add;
        }
        if (num_add > 0) {
            uniforms[1].u = (uint32_t)num_add;
            uniforms[6].u = use_local_cell_credits_ ? 1u : 0u;
            uniforms[7].u = use_local_cell_credits_ ? static_cast<uint32_t>(cell_credits_host.size()) : 0u;
            
            // 1) Compute add donor probabilities for all Gaussians (zeroing cells with credit <= 0)
            bufferMemoryBarrier({
                { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
                { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.splat_cell_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { buffers.cell_credits.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            }, COMPUTE_SHADER_READ);
            executeCompute(
                {{num_splats, kGroupSize}},
                &uniforms, 8*sizeof(Uniform32_t),
                pipeline_mcmc.compute_probs,
                {
                    buffers.scales_opacs.deviceBuffer,
                    resizeDeviceBuffer(buffers.mcmc_sample_probs, num_splats),
                    buffers.group_ids.deviceBuffer,
                    buffers.group_state.deviceBuffer,
                    buffers.splat_state.deviceBuffer,
                    buffers.splat_cell_ids.deviceBuffer,
                    buffers.cell_credits.deviceBuffer,
                }
            );

            // 2) Prefix sum the probability array
            bufferMemoryBarrier({
                { buffers.mcmc_sample_probs.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ);
            int32_t total_prob_add = executeSum(buffers, buffers.mcmc_sample_probs);
            if (total_prob_add > 0) {
                executeCumsum(
                    buffers,
                    buffers.mcmc_sample_probs,
                    buffers.mcmc_sample_probs_cumsum
                );

                if (has_per_gaussian_param_masks())
                    invalidateParamMaskAlignment();

                // 3) [dN] Compute add index map
                clearDeviceBuffer(buffers.mcmc_n_idx_buffer, num_splats);
                bufferMemoryBarrier({
                    { buffers.mcmc_sample_probs_cumsum.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
                    { buffers.mcmc_n_idx_buffer.deviceBuffer, TRANSFER_WRITE },
                }, COMPUTE_SHADER_READ_WRITE);
                executeCompute(
                    {{num_add, kGroupSize}},
                    &uniforms, 8*sizeof(Uniform32_t),
                    pipeline_mcmc.compute_add_index_map,
                    {
                        buffers.mcmc_sample_probs_cumsum.deviceBuffer,
                        resizeDeviceBuffer(buffers.mcmc_index_map, num_add),
                        buffers.mcmc_n_idx_buffer.deviceBuffer,
                    }
                );

                // 4) [N] Compute attributes for Gaussians added to
                bufferMemoryBarrier({
                    { buffers.mcmc_n_idx_buffer.deviceBuffer, COMPUTE_SHADER_WRITE },
                }, COMPUTE_SHADER_READ);
                executeCompute(
                    {{num_splats, kGroupSizeSparse}},
                    &uniforms, 8*sizeof(Uniform32_t),
                    pipeline_mcmc.compute_add,
                    {
                        buffers.mcmc_n_idx_buffer.deviceBuffer,
                        buffers.scales_opacs.deviceBuffer,
                    }
                );

                // 5) [dN] Update attributes for Gaussians added from
                size_t alloc_size = new_num_splats;
                if (config.strategy == TrainerConfig::Strategy::MCMC)
                    alloc_size = std::max(alloc_size, config.mcmc_alloc_cap());
                barrierAllGaussParams(buffers);
                executeCompute(
                    {{num_add, kGroupSize}},
                    &uniforms, 8*sizeof(Uniform32_t),
                    pipeline_mcmc.update_add,
                    {
                        buffers.mcmc_index_map.deviceBuffer,
                        resizeAndCopyDeviceBuffer(buffers.xyz_ws, 3*alloc_size, false),
                        resizeAndCopyDeviceBuffer(buffers.sh_coeffs, 16*3*_CEIL_ROUND(alloc_size,SH_REORDER_SIZE), false),
                        resizeAndCopyDeviceBuffer(buffers.rotations, 4*alloc_size, false),
                        resizeAndCopyDeviceBuffer(buffers.scales_opacs, 4*alloc_size, false),
                        resizeAndCopyDeviceBuffer(buffers.g_xyz_ws, 3*2*alloc_size, false),
                        resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_1, 16*3*_CEIL_ROUND(alloc_size,SH_REORDER_SIZE), false),
                        resizeAndCopyDeviceBuffer(buffers.g_sh_coeffs_2, 16*3*_CEIL_ROUND(alloc_size,SH_REORDER_SIZE), false),
                        resizeAndCopyDeviceBuffer(buffers.g_rotations, 4*2*alloc_size, false),
                        resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 4*2*alloc_size, false),
                    }
                );

                resizeAndCopyDeviceBuffer(buffers.group_ids, alloc_size, false);
                resizeAndCopyDeviceBuffer(buffers.splat_state, alloc_size, false);
                if (!splat_anchors_host.empty())
                    resizeAndCopyDeviceBuffer(buffers.splat_anchor, 8 * alloc_size, false);
                if (use_local_cell_credits_)
                    resizeAndCopyDeviceBuffer(buffers.splat_cell_ids, alloc_size, false);
                if (splat_uids.size() < num_splats) {
                    size_t old_sz = splat_uids.size();
                    splat_uids.resize(num_splats);
                    for (size_t k = old_sz; k < num_splats; ++k)
                        splat_uids[k] = next_splat_uid_++;
                }
                splat_uids.resize(new_num_splats);
                for (size_t k = 0; k < num_add; ++k) {
                    splat_uids[num_splats + k] = next_splat_uid_++;
                }
                const bool had_active_dispatch_add =
                    use_active_index_dispatch_ &&
                    !use_ago_indirect_dispatch_ &&
                    (active_set_generation_ == map_generation_);
                if (!splat_group_ids.empty() || !splat_states.empty() || use_local_cell_credits_ || pg_mask_active) {
                    copyFromDevice(buffers.mcmc_index_map);
                    if (pg_mask_active)
                        per_gaussian_param_masks_host_.resize(new_num_splats, 0u);
                    if (!splat_group_ids.empty()) {
                        if (splat_group_ids.size() < num_splats)
                            splat_group_ids.resize(num_splats, -1);
                        splat_group_ids.resize(new_num_splats, -1);
                    }
                    if (!splat_entity_ids.empty()) {
                        if (splat_entity_ids.size() < num_splats)
                            splat_entity_ids.resize(num_splats, -1);
                        splat_entity_ids.resize(new_num_splats, -1);
                    }
                    if (!splat_states.empty()) {
                        if (splat_states.size() < num_splats)
                            splat_states.resize(num_splats, 0xFFFFFFFFu);
                        splat_states.resize(new_num_splats, 5u);
                    }
                    if (!splat_anchors_host.empty()) {
                        if (splat_anchors_host.size() < 8 * num_splats)
                            splat_anchors_host.resize(8 * num_splats, 0.0f);
                        splat_anchors_host.resize(8 * new_num_splats, 0.0f);
                    }
                    if (use_local_cell_credits_) {
                        if (splat_cell_ids.size() < num_splats)
                            splat_cell_ids.resize(num_splats, -1);
                        splat_cell_ids.resize(new_num_splats, -1);
                    }
                    for (size_t k = 0; k < num_add && k < buffers.mcmc_index_map.size(); ++k) {
                        int32_t src = buffers.mcmc_index_map[k];
                        if (src >= 0 && (size_t)src < num_splats) {
                            if (!splat_group_ids.empty()) {
                                splat_group_ids[num_splats + k] = splat_group_ids[src];
                            }
                            if (!splat_entity_ids.empty()) {
                                splat_entity_ids[num_splats + k] = splat_entity_ids[src];
                            }
                            if (!splat_states.empty()) {
                                splat_states[num_splats + k] = splat_states[src];
                            }
                            if (!splat_anchors_host.empty()) {
                                std::memcpy(&splat_anchors_host[8 * (num_splats + k)], &splat_anchors_host[8 * src], 8 * sizeof(float));
                            }
                            if (use_local_cell_credits_) {
                                int32_t cid = splat_cell_ids[src];
                                splat_cell_ids[num_splats + k] = cid;
                                if (cid >= 0 && static_cast<size_t>(cid) < cell_credits_host.size())
                                    cell_credits_host[cid] = std::max<int32_t>(0, cell_credits_host[cid] - 1);
                            }
                            if (pg_mask_active) {
                                uint32_t new_mask = per_gaussian_param_masks_host_[src];
                                const uint32_t src_st = (!splat_states.empty() && (size_t)src < splat_states.size()) ? splat_states[src] : 0xFFFFFFFFu;
                                if (new_mask == 0u && src_st != 0u && src_st != 4u) {
                                    new_mask = (src_st == 3u) ? 56u : 63u;
                                }
                                per_gaussian_param_masks_host_[num_splats + k] = new_mask;
                            }
                        }
                    }
                    if (!splat_group_ids.empty()) {
                        uploadDeviceSlice(
                            buffers.group_ids.deviceBuffer,
                            num_splats * sizeof(int32_t),
                            splat_group_ids.data() + num_splats,
                            num_add * sizeof(int32_t)
                        );
                    } else {
                        std::vector<int32_t> neg_ones(num_add, -1);
                        uploadDeviceSlice(
                            buffers.group_ids.deviceBuffer,
                            num_splats * sizeof(int32_t),
                            neg_ones.data(),
                            num_add * sizeof(int32_t)
                        );
                    }
                    if (!splat_states.empty()) {
                        uploadDeviceSlice(
                            buffers.splat_state.deviceBuffer,
                            num_splats * sizeof(uint32_t),
                            splat_states.data() + num_splats,
                            num_add * sizeof(uint32_t)
                        );
                    } else {
                        std::vector<uint32_t> def_st(num_add, 0xFFFFFFFFu);
                        uploadDeviceSlice(
                            buffers.splat_state.deviceBuffer,
                            num_splats * sizeof(uint32_t),
                            def_st.data(),
                            num_add * sizeof(uint32_t)
                        );
                    }
                    if (!splat_anchors_host.empty()) {
                        uploadDeviceSlice(
                            buffers.splat_anchor.deviceBuffer,
                            8 * num_splats * sizeof(float),
                            splat_anchors_host.data() + 8 * num_splats,
                            8 * num_add * sizeof(float)
                        );
                    }
                    if (use_local_cell_credits_) {
                        uploadDeviceSlice(
                            buffers.splat_cell_ids.deviceBuffer,
                            num_splats * sizeof(int32_t),
                            splat_cell_ids.data() + num_splats,
                            num_add * sizeof(int32_t)
                        );
                        splat_cell_ids_dirty_ = false;
                        if (!cell_credits_host.empty()) {
                            buffers.cell_credits.assign(cell_credits_host.begin(), cell_credits_host.end());
                            copyToDevice(buffers.cell_credits);
                            cell_credits_gpu_dirty_ = false;
                        }
                    }
                } else {
                    std::vector<int32_t> neg_ones(num_add, -1);
                    uploadDeviceSlice(
                        buffers.group_ids.deviceBuffer,
                        num_splats * sizeof(int32_t),
                        neg_ones.data(),
                        num_add * sizeof(int32_t)
                    );
                    std::vector<uint32_t> def_st(num_add, 0xFFFFFFFFu);
                    uploadDeviceSlice(
                        buffers.splat_state.deviceBuffer,
                        num_splats * sizeof(uint32_t),
                        def_st.data(),
                        num_add * sizeof(uint32_t)
                    );
                }
                buffers.num_splats = new_num_splats;
                bumpMapGeneration();
                if (pg_mask_active) {
                    commitParamMasks();
                    if (had_active_dispatch_add)
                        refreshActiveIndicesFromParamMasks(new_num_splats);
                }
                mcmc_added_count += num_add;
            } else {
                num_add = 0;
            }
        }
    }

    printf("\n%d relocate, %d add -> %d splats\n", num_relocate, (int)num_add, (int)buffers.num_splats);
    fflush(stdout);
}


void VulkanGSTrainer::executeMCMCPostBackward(
    const TrainerConfig &config,
    const VulkanGSRendererUniforms& renderer_uniforms,
    VulkanGSPipelineBuffers& buffers,
    int step
) {
    if (config.external_strategy_mode) {
        return;
    }
    DEVICE_GUARD;
    PerfTimer::Timer<PerfTimer::MCMCPostBackward> timer(this);

    const size_t kGroupSize = 256;
    size_t num_splats = buffers.num_splats;
    if (num_splats == 0)
        return;

    Uniform32_t uniforms[8];
    uniforms[2].u = std::uniform_int_distribution<uint32_t>()(rng);

    // refinement
    if (
        step < config.refine_stop_iter && step > config.refine_start_iter
        && step % config.refine_every == 0
    ) {
        executeMCMCStrategyPass(config, buffers, /*do_relocate=*/true, /*do_add=*/true);
    }

  #if 1
    if (step % config.refine_every == 0 && !(config.mcmc_protect_structural_groups && !splat_group_ids.empty())) {
        executeMortonSorting(renderer_uniforms, buffers);
    }
  #endif

    // inject noise (structural group protection handled directly on GPU via group_ids)
    uniforms[0].u = (uint32_t)buffers.num_splats;
    uniforms[1].u = uniforms[2].u;  // seed
    uniforms[2].u = renderer_uniforms.image_width;
    uniforms[3].u = renderer_uniforms.image_height;
    uniforms[4].f = config.noise_lr * config.get_means_lr(step, scene_scale);
    uniforms[5].u = config.mcmc_protect_structural_groups ? 1u : 0u;
    uniforms[6].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
    bufferMemoryBarrier({
        { buffers.rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
    executeCompute(
        {{buffers.num_splats, kGroupSize}},
        &uniforms, 7*sizeof(Uniform32_t),
        pipeline_mcmc.inject_noise,
        {
            buffers.radii.deviceBuffer,
            buffers.rotations.deviceBuffer,
            buffers.xyz_ws.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
            buffers.group_ids.deviceBuffer,
            buffers.group_state.deviceBuffer,
            buffers.splat_state.deviceBuffer,
        },
        GATE_POST
    );

}


void VulkanGSTrainer::executeMortonSorting(
    const VulkanGSRendererUniforms &uniforms,
    VulkanGSPipelineBuffers& buffers
) {
    requireAlignedParamMasks(buffers.num_splats);
    // PerfTimer::Timer<PerfTimer::MortonSorting> timer(this);
    DEVICE_GUARD;
    const bool pg_mask_active = has_per_gaussian_param_masks();
    if (pg_mask_active)
        invalidateParamMaskAlignment();

    const bool had_active_dispatch_sort =
        use_active_index_dispatch_ &&
        !use_ago_indirect_dispatch_ &&
        (active_set_generation_ == map_generation_);
    bumpMapGeneration();
    uint32_t num_splats = (uint32_t)buffers.num_splats;

    barrierAllGaussParams(buffers);
    executeCompute(
        {{num_splats, SUBGROUP_SIZE*SUBGROUP_SIZE}},
        &num_splats, sizeof(uint32_t),
        pipeline_morton_sort.compute_stats,
        {
            buffers.xyz_ws.deviceBuffer,
            clearDeviceBuffer(buffers._temp_sum, 6),
        }
    );

    bufferMemoryBarrier({
        { buffers._temp_sum.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);
    executeCompute(
        {{num_splats, 256}},
        &num_splats, sizeof(uint32_t),
        pipeline_morton_sort.generate_keys,
        {
            buffers.xyz_ws.deviceBuffer,
            buffers._temp_sum.deviceBuffer,
            resizeDeviceBuffer(buffers.unsorted_keys(), num_splats),
            resizeDeviceBuffer(buffers.unsorted_gauss_idx(), num_splats)
        }
    );

    writeIsectCount(num_splats);  // the sort kernels read the key count from a buffer
    // TODO: fix double timer count
    executeSort(uniforms, buffers, 32);

    bufferMemoryBarrier({
        { buffers.sorted_gauss_idx().deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ);

    auto applyIndex = [&](Buffer<float> &buffer, uint32_t stride, bool is_sh=false) {
        if (buffer.deviceSize() == 0)
            return;
        if (SH_REORDER_SIZE == 1)
            is_sh = false;
        uint32_t num_splats_ceil = _CEIL_ROUND(num_splats, is_sh ? SH_REORDER_SIZE : 1);
        for (int offset = 0; offset < (is_sh ? 12 : 1); ++offset) {
            uint32_t uniform[2] = {
                num_splats_ceil,
                is_sh ? offset : stride
            };
            executeCompute(
                {{num_splats_ceil*(is_sh ? 1 : stride), 1024}},
                &uniform, 2*sizeof(uniform),
                is_sh ? pipeline_morton_sort.apply_indices_sh :
                    pipeline_morton_sort.apply_indices,
                {
                    buffers.sorted_gauss_idx().deviceBuffer,
                    buffer.deviceBuffer,
                    resizeDeviceBuffer(buffers._temp_gauss_attr, (is_sh ? 4 : stride)*num_splats_ceil)
                }
            );
            bufferMemoryBarrier({
                { buffer.deviceBuffer, COMPUTE_SHADER_READ },
                { buffers._temp_gauss_attr.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
            executeCompute(
                {{num_splats_ceil*(is_sh ? 1 : stride), 1024}},
                &uniform, 2*sizeof(uniform),
                is_sh ? pipeline_morton_sort.update_buffer_sh :
                    pipeline_morton_sort.update_buffer,
                {
                    buffers._temp_gauss_attr.deviceBuffer,
                    buffer.deviceBuffer,
                }
            );
            bufferMemoryBarrier({
                { buffers._temp_gauss_attr.deviceBuffer, COMPUTE_SHADER_READ },
            }, COMPUTE_SHADER_WRITE);
            // copyFromDeviceToDevice(buffers._temp_gauss_attr, buffer);
        }
    };

    barrierAllGaussParams(buffers);
    applyIndex(buffers.sh_coeffs, 12*4, true);  // do the largest first since buffers._temp_indices reallocs are lazy
    applyIndex(buffers.g_sh_coeffs_1, 12*4, true);
    applyIndex(buffers.g_sh_coeffs_2, 12*4, true);
    applyIndex(buffers.xyz_ws, 3);
    applyIndex(buffers.rotations, 4);
    applyIndex(buffers.scales_opacs, 4);
    applyIndex(buffers.g_xyz_ws, 3*2);
    applyIndex(buffers.g_rotations, 4*2);
    applyIndex(buffers.g_scales_opacs, 4*2);
    applyIndex(buffers.default_radii, 1);
    applyIndex(buffers.default_grad, 2);
    auto applyIndexU32 = [&](Buffer<uint32_t> &buffer) {
        if (buffer.deviceSize() < num_splats)
            return;
        uint32_t uniform[2] = { static_cast<uint32_t>(num_splats), 1u };
        executeCompute(
            {{num_splats, 1024}},
            &uniform, 2 * sizeof(uniform),
            pipeline_morton_sort.apply_indices,
            {
                buffers.sorted_gauss_idx().deviceBuffer,
                buffer.deviceBuffer,
                resizeDeviceBuffer(buffers._temp_gauss_attr, num_splats)
            }
        );
        bufferMemoryBarrier({
            { buffer.deviceBuffer, COMPUTE_SHADER_READ },
            { buffers._temp_gauss_attr.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{num_splats, 1024}},
            &uniform, 2 * sizeof(uniform),
            pipeline_morton_sort.update_buffer,
            {
                buffers._temp_gauss_attr.deviceBuffer,
                buffer.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { buffers._temp_gauss_attr.deviceBuffer, COMPUTE_SHADER_READ },
        }, COMPUTE_SHADER_WRITE);
    };
    if (provenance_counters_enabled_) {
        applyIndexU32(buffers.prov_vis_counts);
        applyIndexU32(buffers.prov_opt_counts);
    }
    barrierAllGaussParams(buffers);

    // MC-1: Permute splat_group_ids, splat_entity_ids, splat_uids, splat_states, splat_anchors_host, splat_cell_ids, and per_gaussian_param_masks to match Morton-sorted order
    if (!splat_group_ids.empty() || !splat_entity_ids.empty() || !splat_states.empty() ||
        !splat_anchors_host.empty() || use_local_cell_credits_ || !splat_uids.empty() ||
        pg_mask_active) {
        copyFromDevice(buffers.sorted_gauss_idx());
        const auto& idx_buf = buffers.sorted_gauss_idx();
        auto permuteScalar = [&](auto& vec, auto fill) {
            using Elem = typename std::remove_reference_t<decltype(vec)>::value_type;
            if (vec.size() != num_splats)
                vec.resize(num_splats, fill);
            std::vector<Elem> out(num_splats, fill);
            for (uint32_t i = 0; i < num_splats && i < idx_buf.size(); ++i) {
                int32_t src = idx_buf[i];
                if (src >= 0 && (size_t)src < vec.size())
                    out[i] = vec[src];
            }
            vec = std::move(out);
        };
        if (!splat_group_ids.empty()) {
            permuteScalar(splat_group_ids, int32_t(-1));
            buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
            copyToDevice(buffers.group_ids);
        }
        if (!splat_entity_ids.empty()) {
            permuteScalar(splat_entity_ids, int32_t(-1));
        }
        if (!splat_uids.empty()) {
            permuteScalar(splat_uids, uint64_t(0u));
        }
        if (!splat_states.empty()) {
            permuteScalar(splat_states, uint32_t(5u));
            buffers.splat_state.assign(splat_states.begin(), splat_states.end());
            copyToDevice(buffers.splat_state);
        }
        if (!splat_anchors_host.empty()) {
            if (splat_anchors_host.size() != 8 * num_splats)
                splat_anchors_host.resize(8 * num_splats, 0.0f);
            std::vector<float> new_anc(8 * num_splats, 0.0f);
            size_t n_anc = splat_anchors_host.size() / 8;
            for (uint32_t i = 0; i < num_splats && i < idx_buf.size(); ++i) {
                int32_t src = idx_buf[i];
                if (src >= 0 && (size_t)src < n_anc)
                    std::memcpy(&new_anc[8 * i], &splat_anchors_host[8 * src], 8 * sizeof(float));
            }
            splat_anchors_host = std::move(new_anc);
            buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.end());
            copyToDevice(buffers.splat_anchor);
        }
        if (use_local_cell_credits_) {
            permuteScalar(splat_cell_ids, int32_t(-1));
            if (num_splats > 0) {
                buffers.splat_cell_ids.assign(splat_cell_ids.begin(), splat_cell_ids.end());
                copyToDevice(buffers.splat_cell_ids);
            }
            splat_cell_ids_dirty_ = false;
        }
        if (pg_mask_active) {
            permuteScalar(per_gaussian_param_masks_host_, uint32_t(0u));
            commitParamMasks();
            if (had_active_dispatch_sort && num_splats > 0)
                refreshActiveIndicesFromParamMasks(num_splats);
        }
    }

}



void VulkanGSTrainer::writePLY(std::string filename, VulkanGSPipelineBuffers& buffers) {

    size_t num_splats = buffers.num_splats;
    copyFromDevice(buffers.xyz_ws);
    copyFromDevice(buffers.sh_coeffs);
    copyFromDevice(buffers.rotations);
    copyFromDevice(buffers.scales_opacs);
    buffers.undoReorderSH(buffers.sh_coeffs, buffers.num_splats);

    std::vector<float> ply_scales_opacs(buffers.scales_opacs.begin(),
                                        buffers.scales_opacs.begin() + 4 * num_splats);
    for (size_t i = 0; i < num_splats; i++) {
        float* p = &ply_scales_opacs[4*i];
        p[0] = logf(std::max(p[0], 1e-8f));
        p[1] = logf(std::max(p[1], 1e-8f));
        p[2] = logf(std::max(p[2], 1e-8f));
        float opa = std::clamp(p[3], 1e-6f, 1.0f - 1e-6f);
        p[3] = logf(opa / (1.0f - opa));
    }

    FILE* fp = fopen(filename.c_str(), "wb");
    if (!fp) throw std::runtime_error("writePLY: file open failed " + filename);

    struct PLYComponent {
        int n;
        float* buf;
        std::vector<std::string> names;
        std::vector<int> permute;
    };
    std::vector<PLYComponent> components({
        { 3, buffers.xyz_ws.data(), { "x", "y", "z" }, { 0, 1, 2 } },
        // { 3, nullptr, { "nx", "ny", "nz" }, { 0, 1, 2 } },
        { 48, buffers.sh_coeffs.data(),
            // [f"f_dc_{i}" if i<3 else f"f_rest_{i-3}" for i in range(48)]
            { "f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0", "f_rest_1", "f_rest_2", "f_rest_3", "f_rest_4", "f_rest_5", "f_rest_6", "f_rest_7", "f_rest_8", "f_rest_9", "f_rest_10", "f_rest_11", "f_rest_12", "f_rest_13", "f_rest_14", "f_rest_15", "f_rest_16", "f_rest_17", "f_rest_18", "f_rest_19", "f_rest_20", "f_rest_21", "f_rest_22", "f_rest_23", "f_rest_24", "f_rest_25", "f_rest_26", "f_rest_27", "f_rest_28", "f_rest_29", "f_rest_30", "f_rest_31", "f_rest_32", "f_rest_33", "f_rest_34", "f_rest_35", "f_rest_36", "f_rest_37", "f_rest_38", "f_rest_39", "f_rest_40", "f_rest_41", "f_rest_42", "f_rest_43", "f_rest_44" },
            // [i if i < 3 else (i%3)*15+(i//3)+2 for i in range(48)]
            { 0, 1, 2, 3, 18, 33, 4, 19, 34, 5, 20, 35, 6, 21, 36, 7, 22, 37, 8, 23, 38, 9, 24, 39, 10, 25, 40, 11, 26, 41, 12, 27, 42, 13, 28, 43, 14, 29, 44, 15, 30, 45, 16, 31, 46, 17, 32, 47 }
        },
        { 4, ply_scales_opacs.data(), { "opacity", "scale_0", "scale_1", "scale_2" }, { 1, 2, 3, 0 } },
        { 4, buffers.rotations.data(), { "rot_0", "rot_1", "rot_2", "rot_3" }, { 0, 1, 2, 3 } },
    });
    std::vector<int> offsets = { 0 };
    for (PLYComponent& comp : components)
        offsets.push_back(offsets.back() + comp.n);

    fprintf(fp, "ply\n");
    fprintf(fp, "format binary_little_endian 1.0\n");
    fprintf(fp, "element vertex %d\n", (int)num_splats);
    for (PLYComponent& comp : components) {
        for (std::string name : comp.names)
            fprintf(fp, "property float %s\n", name.c_str());
    }
    fprintf(fp, "end_header\n");

    float buf[256];
    for (size_t si = 0; si < num_splats; si++) {
        for (int ci = 0; ci < (int)components.size(); ci++) {
            PLYComponent &comp = components[ci];
            int offset = offsets[ci];
            float* data = &comp.buf[si*comp.n];
            for (int i = 0; i < comp.n; i++)
                buf[offset+comp.permute[i]] = data[i];
        }
        fwrite(buf, sizeof(float), offsets.back(), fp);
    }

    fclose(fp);
    buffers.reorderSH(buffers.sh_coeffs);
}

void VulkanGSTrainer::clear_train_images() {
    HOST_GUARD;
    for (auto& img : dataset_train) {
        destroyBuffer(img.buffer.deviceBuffer);
        destroyBuffer(img.depth_weight.deviceBuffer);
    }
    dataset_train.clear();
}

void VulkanGSTrainer::clear_val_images() {
    HOST_GUARD;
    for (auto& img : dataset_val) {
        destroyBuffer(img.buffer.deviceBuffer);
    }
    dataset_val.clear();
}

// Keyframe image to the device. Async: one memcpy into a persistent staging slot and a fence-free transfer
// submission (no host copy is kept; the device buffer is the only copy). Sync: host copy + blocking upload.
void VulkanGSTrainer::uploadFrameImage(Buffer<uint8_t>& image, const uint8_t* rgba_pixels, size_t n_bytes) {
    if (!async_frame_upload) {
        image.resize(n_bytes);
        image.assign(rgba_pixels, rgba_pixels + n_bytes);
        copyToDevice(image);
        return;
    }
    image.clear();
    image.shrink_to_fit();  // a stale host copy of a replaced slot must not be served by get_train_image
    resizeDeviceBuffer(image.deviceBuffer, n_bytes);
    uploadDeviceAsync(image.deviceBuffer, rgba_pixels, n_bytes);
}

size_t VulkanGSTrainer::append_train_image_from_memory(
    const std::string& image_name,
    const uint8_t* rgba_pixels,
    int h,
    int w,
    float fx,
    float fy,
    float cx,
    float cy,
    const float* c2w_world_row_major,
    const float* depth_m
) {
    if (depth_m && async_frame_upload)
        throw std::invalid_argument("Paired RGB-D admission requires synchronous upload");
    HOST_GUARD;
    Camera camera{};
    camera.model = Camera::PINHOLE;
    camera.h = h;
    camera.w = w;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;

    // Convert row-major 4x4 c2w_world to column-major glm::mat4
    glm::mat4 c2w_world(1.0f);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            c2w_world[c][r] = c2w_world_row_major[4 * r + c];

    // Apply dataparser_transform exactly as ColmapReader::normalize_world_space does:
    // scale translation, rotate camera basis
    const float scale = glm::length(glm::vec3(dataparser_transform[0]));
    const glm::mat3 rot_dp = glm::mat3(dataparser_transform) / std::max(scale, 1e-8f);
    const glm::vec3 trans_dp = glm::vec3(dataparser_transform[3]);
    glm::mat4 c2w_norm(1.0f);
    glm::mat3 R_norm = rot_dp * glm::mat3(c2w_world);
    glm::vec3 t_norm = glm::mat3(dataparser_transform) * glm::vec3(c2w_world[3]) + trans_dp;
    c2w_norm[0] = glm::vec4(R_norm[0], 0.0f);
    c2w_norm[1] = glm::vec4(R_norm[1], 0.0f);
    c2w_norm[2] = glm::vec4(R_norm[2], 0.0f);
    c2w_norm[3] = glm::vec4(t_norm, 1.0f);
    camera.world_view_transform = glm::inverse(c2w_norm);

    DatasetImage image;
    image.image_path = image_name;
    image.mask_path = "";
    image.camera = camera;
    const size_t n_bytes = static_cast<size_t>(h) * static_cast<size_t>(w) * 4;
    try {
        uploadFrameImage(image.buffer, rgba_pixels, n_bytes);
        if (depth_m)
            upload_train_depth(image, depth_m, nullptr, h, w);
        dataset_train.push_back(std::move(image));
    } catch (...) {
        if (strict_initialization_) {
            waitIdle();
            destroyBuffer(image.buffer.deviceBuffer);
            destroyBuffer(image.depth_weight.deviceBuffer);
        }
        throw;
    }
    return dataset_train.size() - 1;
}

void VulkanGSTrainer::read_train_rgbd(
    size_t slot, uint8_t* rgba, size_t rgba_bytes, float* depth_weight, size_t depth_weight_values
) {
    if (slot >= num_train())
        throw std::invalid_argument("RGB-D readback slot is not present");
    const auto& image = dataset_train[slot];
    const size_t pixels = static_cast<size_t>(image.camera.w) * image.camera.h;
    if (!rgba || !depth_weight || !image.has_depth || image.depth_format != 0 ||
        image.depth_width != static_cast<uint32_t>(image.camera.w) ||
        image.depth_height != static_cast<uint32_t>(image.camera.h) ||
        rgba_bytes != 4 * pixels || depth_weight_values != 2 * pixels ||
        image.buffer.deviceBuffer.size != rgba_bytes || image.depth_weight.deviceSize() != depth_weight_values ||
        image.buffer.deviceBuffer.buffer == VK_NULL_HANDLE || image.depth_weight.deviceBuffer.buffer == VK_NULL_HANDLE)
        throw std::invalid_argument("RGB-D readback buffers do not match the stored frame");
    const bool prior_strict = strict_initialization_;
    strict_initialization_ = true;
    try {
        downloadDeviceSlice(image.buffer.deviceBuffer, 0, rgba, rgba_bytes, true);
        downloadDeviceSlice(image.depth_weight.deviceBuffer, 0, depth_weight, depth_weight_values * sizeof(float), true);
    } catch (...) {
        strict_initialization_ = prior_strict;
        throw;
    }
    strict_initialization_ = prior_strict;
}

size_t VulkanGSTrainer::append_val_image_from_memory(
    const std::string& image_name,
    const uint8_t* rgba_pixels,
    int h,
    int w,
    float fx,
    float fy,
    float cx,
    float cy,
    const float* c2w_world_row_major
) {
    HOST_GUARD;
    Camera camera{};
    camera.model = Camera::PINHOLE;
    camera.h = h;
    camera.w = w;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;

    glm::mat4 c2w_world(1.0f);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            c2w_world[c][r] = c2w_world_row_major[4 * r + c];

    const float scale = glm::length(glm::vec3(dataparser_transform[0]));
    const glm::mat3 rot_dp = glm::mat3(dataparser_transform) / std::max(scale, 1e-8f);
    const glm::vec3 trans_dp = glm::vec3(dataparser_transform[3]);
    glm::mat4 c2w_norm(1.0f);
    glm::mat3 R_norm = rot_dp * glm::mat3(c2w_world);
    glm::vec3 t_norm = glm::mat3(dataparser_transform) * glm::vec3(c2w_world[3]) + trans_dp;
    c2w_norm[0] = glm::vec4(R_norm[0], 0.0f);
    c2w_norm[1] = glm::vec4(R_norm[1], 0.0f);
    c2w_norm[2] = glm::vec4(R_norm[2], 0.0f);
    c2w_norm[3] = glm::vec4(t_norm, 1.0f);
    camera.world_view_transform = glm::inverse(c2w_norm);

    DatasetImage image;
    image.image_path = image_name;
    image.mask_path = "";
    image.camera = camera;
    const size_t n_bytes = static_cast<size_t>(h) * static_cast<size_t>(w) * 4;
    uploadFrameImage(image.buffer, rgba_pixels, n_bytes);

    dataset_val.push_back(std::move(image));
    return dataset_val.size() - 1;
}

void VulkanGSTrainer::replace_train_image_from_memory(
    size_t train_idx,
    const std::string& image_name,
    const uint8_t* rgba_pixels,
    int h,
    int w,
    float fx,
    float fy,
    float cx,
    float cy,
    const float* c2w_world_row_major
) {
    HOST_GUARD;
    if (train_idx >= dataset_train.size()) {
        throw std::runtime_error("replace_train_image_from_memory: train_idx out of range");
    }
    auto& slot = dataset_train[train_idx];
    if (slot.has_depth) {
        destroyBuffer(slot.depth_weight.deviceBuffer);
        slot.depth_weight.clear();
        slot.depth_weight.shrink_to_fit();
        slot.has_depth = false;
    }
    slot.image_path = image_name;
    slot.camera.model = Camera::PINHOLE;
    slot.camera.h = h;
    slot.camera.w = w;
    slot.camera.fx = fx;
    slot.camera.fy = fy;
    slot.camera.cx = cx;
    slot.camera.cy = cy;

    glm::mat4 c2w_world(1.0f);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            c2w_world[c][r] = c2w_world_row_major[4 * r + c];

    const float scale = glm::length(glm::vec3(dataparser_transform[0]));
    const glm::mat3 rot_dp = glm::mat3(dataparser_transform) / std::max(scale, 1e-8f);
    const glm::vec3 trans_dp = glm::vec3(dataparser_transform[3]);
    glm::mat4 c2w_norm(1.0f);
    glm::mat3 R_norm = rot_dp * glm::mat3(c2w_world);
    glm::vec3 t_norm = glm::mat3(dataparser_transform) * glm::vec3(c2w_world[3]) + trans_dp;
    c2w_norm[0] = glm::vec4(R_norm[0], 0.0f);
    c2w_norm[1] = glm::vec4(R_norm[1], 0.0f);
    c2w_norm[2] = glm::vec4(R_norm[2], 0.0f);
    c2w_norm[3] = glm::vec4(t_norm, 1.0f);
    slot.camera.world_view_transform = glm::inverse(c2w_norm);

    const size_t n_bytes = static_cast<size_t>(h) * static_cast<size_t>(w) * 4;
    uploadFrameImage(slot.buffer, rgba_pixels, n_bytes);
}

void VulkanGSTrainer::syncGroupStateSize(
    VulkanGSPipelineBuffers& buffers,
    const int32_t* gids,
    size_t count
) {
    int32_t max_gid = -1;
    if (gids != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            if (gids[i] > max_gid)
                max_gid = gids[i];
        }
    }
    size_t required = (max_gid >= 0) ? (size_t)(max_gid + 1) : 1;
    size_t old_dev_count = buffers.group_state.deviceSize();
    if (buffers.group_state.deviceBuffer.buffer == VK_NULL_HANDLE || old_dev_count < required) {
        resizeAndCopyDeviceBuffer(buffers.group_state, required, false);
        size_t grow_count = required - old_dev_count;
        std::vector<uint32_t> zeros(grow_count, 0u);
        uploadDeviceSlice(
            buffers.group_state.deviceBuffer,
            old_dev_count * sizeof(uint32_t),
            zeros.data(),
            grow_count * sizeof(uint32_t)
        );
        if (buffers.group_state.size() < required)
            buffers.group_state.resize(required, 0u);
    }
}

void VulkanGSTrainer::ensureGroupBuffersOnDevice(
    VulkanGSPipelineBuffers& buffers,
    size_t num_splats
) {
    if (group_buffers_synced_gen_ == map_generation_ &&
        group_buffers_synced_splats_ == num_splats &&
        group_buffers_synced_gids_ == splat_group_ids.size() &&
        group_buffers_synced_states_ == splat_states.size() &&
        group_buffers_synced_groups_ == buffers.group_state.size() &&
        group_buffers_synced_anchors_ == splat_anchors_host.size() &&
        buffers.group_ids.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.group_state.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.splat_state.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.splat_anchor.deviceBuffer.buffer != VK_NULL_HANDLE &&
        buffers.group_ids.deviceSize() >= num_splats &&
        buffers.splat_state.deviceSize() >= num_splats &&
        buffers.group_state.deviceSize() >= buffers.group_state.size()) {
        return;
    }
    if (num_splats > 0 && (buffers.group_ids.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.group_ids.deviceBuffer.size < num_splats * sizeof(int32_t))) {
        size_t old_dev_count = buffers.group_ids.deviceSize();
        if (!splat_group_ids.empty()) {
            if (splat_group_ids.size() < num_splats)
                splat_group_ids.resize(num_splats, -1);
            buffers.group_ids.assign(splat_group_ids.begin(), splat_group_ids.end());
            copyToDevice(buffers.group_ids);
        } else {
            resizeAndCopyDeviceBuffer(buffers.group_ids, num_splats, false);
            if (num_splats > old_dev_count) {
                std::vector<int32_t> neg_ones(num_splats - old_dev_count, -1);
                uploadDeviceSlice(
                    buffers.group_ids.deviceBuffer,
                    old_dev_count * sizeof(int32_t),
                    neg_ones.data(),
                    neg_ones.size() * sizeof(int32_t)
                );
            }
        }
    } else if (num_splats == 0 && buffers.group_ids.deviceBuffer.buffer == VK_NULL_HANDLE) {
        buffers.group_ids.assign(1, -1);
        copyToDevice(buffers.group_ids);
    }
    syncGroupStateSize(buffers, splat_group_ids.data(), splat_group_ids.size());

    // Ensure splat_state on device (defaults to 0xFFFFFFFFu = LEGACY_GROUP fallback when unset)
    if (num_splats > 0 && (buffers.splat_state.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.splat_state.deviceBuffer.size < num_splats * sizeof(uint32_t))) {
        size_t old_dev_count = buffers.splat_state.deviceSize();
        if (!splat_states.empty()) {
            if (splat_states.size() < num_splats)
                splat_states.resize(num_splats, 0xFFFFFFFFu);
            buffers.splat_state.assign(splat_states.begin(), splat_states.end());
            copyToDevice(buffers.splat_state);
        } else {
            resizeAndCopyDeviceBuffer(buffers.splat_state, num_splats, false);
            if (num_splats > old_dev_count) {
                std::vector<uint32_t> def_st(num_splats - old_dev_count, 0xFFFFFFFFu);
                uploadDeviceSlice(
                    buffers.splat_state.deviceBuffer,
                    old_dev_count * sizeof(uint32_t),
                    def_st.data(),
                    def_st.size() * sizeof(uint32_t)
                );
            }
        }
    } else if (buffers.splat_state.deviceBuffer.buffer == VK_NULL_HANDLE) {
        buffers.splat_state.assign(1, 0xFFFFFFFFu);
        copyToDevice(buffers.splat_state);
    }

    // Ensure splat_anchor has at least a valid dummy 8-float allocation when empty, or full 8*N when populated
    if (!splat_anchors_host.empty()) {
        if (splat_anchors_host.size() < 8 * num_splats)
            splat_anchors_host.resize(8 * num_splats, 0.0f);
        if (buffers.splat_anchor.deviceBuffer.buffer == VK_NULL_HANDLE ||
            buffers.splat_anchor.deviceBuffer.size < 8 * num_splats * sizeof(float)) {
            buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.begin() + 8 * num_splats);
            copyToDevice(buffers.splat_anchor);
        }
    } else if (buffers.splat_anchor.deviceBuffer.buffer == VK_NULL_HANDLE) {
        buffers.splat_anchor.assign(8, 0.0f);
        copyToDevice(buffers.splat_anchor);
        buffers.splat_anchor.deviceBuffer.size = 0;  // num_anchors = 0 in shader
    }
    group_buffers_synced_gen_ = map_generation_;
    group_buffers_synced_splats_ = num_splats;
    group_buffers_synced_gids_ = splat_group_ids.size();
    group_buffers_synced_states_ = splat_states.size();
    group_buffers_synced_groups_ = buffers.group_state.size();
    group_buffers_synced_anchors_ = splat_anchors_host.size();
}

void VulkanGSTrainer::ensureProvenanceBuffersOnDevice(
    VulkanGSPipelineBuffers& buffers,
    size_t num_splats
) {
    if (!provenance_counters_enabled_ || num_splats == 0) {
        return;
    }
    const size_t new_bytes = num_splats * sizeof(uint32_t);
    auto ensure_one = [&](Buffer<uint32_t>& buf) {
        _VulkanBuffer& db = buf.deviceBuffer;
        if (db.buffer != VK_NULL_HANDLE && db.size >= new_bytes) {
            return;
        }
        DEVICE_GUARD;
        const size_t old_bytes = db.size;
        if (db.allocSize < new_bytes) {
            _VulkanBuffer fresh;
            createBuffer(std::max(new_bytes, size_t{256}), fresh);
            if (db.buffer != VK_NULL_HANDLE) {
                if (old_bytes > 0) {
                    bufferMemoryBarrier({{ db, TRANSFER_COMPUTE_SHADER_READ_WRITE }}, TRANSFER_READ);
                    VkBufferCopy region{0, 0, old_bytes};
                    vkCmdCopyBuffer(command_buffer, db.buffer, fresh.buffer, 1, &region);
                }
                retireDeviceBuffer(db);
            }
            db = fresh;
        }
        db.size = new_bytes;
        if (new_bytes > old_bytes) {
            vkCmdFillBuffer(command_buffer, db.buffer, old_bytes, new_bytes - old_bytes, 0u);
        }
        bufferMemoryBarrier({{ db, TRANSFER_WRITE }}, TRANSFER_COMPUTE_SHADER_READ_WRITE);
    };
    ensure_one(buffers.prov_vis_counts);
    ensure_one(buffers.prov_opt_counts);
}

void VulkanGSTrainer::readProvenanceCounters(
    VulkanGSPipelineBuffers& buffers,
    uint32_t* out_vis,
    uint32_t* out_opt,
    size_t num_splats
) {
    if (num_splats == 0) {
        return;
    }
    if (!provenance_counters_enabled_ ||
        buffers.prov_vis_counts.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.prov_opt_counts.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.prov_vis_counts.deviceSize() < num_splats ||
        buffers.prov_opt_counts.deviceSize() < num_splats) {
        std::memset(out_vis, 0, num_splats * sizeof(uint32_t));
        std::memset(out_opt, 0, num_splats * sizeof(uint32_t));
        return;
    }
    if (append_pending) {
        waitAppendFence(true);
    }
    const size_t one_bytes = num_splats * sizeof(uint32_t);
    const size_t total_bytes = 2u * one_bytes;
    allocStagingBuffer(total_bytes);
    std::lock_guard<std::mutex> lock(stager.mutex);
    {
        DEVICE_GUARD;
        bufferMemoryBarrier({
            { buffers.prov_vis_counts.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.prov_opt_counts.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, TRANSFER_READ);
        VkBufferCopy c0{0, 0, one_bytes};
        VkBufferCopy c1{0, one_bytes, one_bytes};
        vkCmdCopyBuffer(command_buffer, buffers.prov_vis_counts.deviceBuffer.buffer, stager.buffer, 1, &c0);
        vkCmdCopyBuffer(command_buffer, buffers.prov_opt_counts.deviceBuffer.buffer, stager.buffer, 1, &c1);
        VkBufferMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.buffer = stager.buffer;
        to_host.offset = 0;
        to_host.size = total_bytes;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &to_host, 0, nullptr);
    }
    {
        HOST_GUARD;
        void* mapped = nullptr;
        checkInitialization(vkMapMemory(device, stager.memory, 0, total_bytes, 0, &mapped) == VK_SUCCESS && mapped,
                            "Failed to map stager for readProvenanceCounters");
        const auto* base = static_cast<const uint8_t*>(mapped);
        std::memcpy(out_vis, base, one_bytes);
        std::memcpy(out_opt, base + one_bytes, one_bytes);
        vkUnmapMemory(device, stager.memory);
    }
}

void VulkanGSTrainer::ensureCellCreditBuffersOnDevice(
    VulkanGSPipelineBuffers& buffers,
    size_t num_splats
) {
    if (use_local_cell_credits_) {
        if (splat_cell_ids.size() < num_splats) {
            splat_cell_ids.resize(num_splats, -1);
            splat_cell_ids_dirty_ = true;
        }
        const size_t want_elems = std::max<size_t>(1, num_splats);
        if (splat_cell_ids_dirty_ ||
            buffers.splat_cell_ids.deviceBuffer.buffer == VK_NULL_HANDLE ||
            buffers.splat_cell_ids.deviceBuffer.size < want_elems * sizeof(int32_t)) {
            if (num_splats > 0) {
                buffers.splat_cell_ids.assign(splat_cell_ids.begin(), splat_cell_ids.begin() + num_splats);
            } else {
                buffers.splat_cell_ids.assign(1, -1);
            }
            copyToDevice(buffers.splat_cell_ids);
            splat_cell_ids_dirty_ = false;
        }
        if (buffers.cell_credits.deviceBuffer.buffer == VK_NULL_HANDLE) {
            if (!cell_credits_host.empty())
                buffers.cell_credits.assign(cell_credits_host.begin(), cell_credits_host.end());
            else
                buffers.cell_credits.assign(1, 0);
            copyToDevice(buffers.cell_credits);
        }
        if (buffers.cell_eligible.deviceBuffer.buffer == VK_NULL_HANDLE) {
            if (!cell_eligible_host.empty())
                buffers.cell_eligible.assign(cell_eligible_host.begin(), cell_eligible_host.end());
            else
                buffers.cell_eligible.assign(1, 0);
            copyToDevice(buffers.cell_eligible);
        }
    } else {
        if (buffers.splat_cell_ids.deviceBuffer.buffer == VK_NULL_HANDLE) {
            buffers.splat_cell_ids.assign(1, -1);
            copyToDevice(buffers.splat_cell_ids);
        }
        if (buffers.cell_credits.deviceBuffer.buffer == VK_NULL_HANDLE) {
            buffers.cell_credits.assign(1, 0);
            copyToDevice(buffers.cell_credits);
        }
        if (buffers.cell_eligible.deviceBuffer.buffer == VK_NULL_HANDLE) {
            buffers.cell_eligible.assign(1, 0);
            copyToDevice(buffers.cell_eligible);
        }
    }
}

void VulkanGSTrainer::set_local_cell_credits(
    VulkanGSPipelineBuffers& buffers,
    const int32_t* cell_ids,
    size_t n_splats,
    const int32_t* credits,
    size_t n_cells,
    const int32_t* eligible_override
) {
    HOST_GUARD;
    use_local_cell_credits_ = true;
    if (cell_ids != nullptr && n_splats > 0)
        splat_cell_ids.assign(cell_ids, cell_ids + n_splats);
    else
        splat_cell_ids.clear();
    if (buffers.num_splats > 0 && splat_cell_ids.size() != buffers.num_splats)
        splat_cell_ids.resize(buffers.num_splats, -1);

    if (credits != nullptr && n_cells > 0) {
        cell_credits_host.assign(credits, credits + n_cells);
        cell_eligible_host.resize(n_cells);
        for (size_t c = 0; c < n_cells; ++c) {
            cell_eligible_host[c] = (eligible_override != nullptr)
                ? (eligible_override[c] > 0 ? 1 : 0)
                : (credits[c] > 0 ? 1 : 0);
        }
    } else {
        cell_credits_host.clear();
        cell_eligible_host.clear();
    }

    const size_t n_upload = std::max<size_t>(buffers.num_splats, splat_cell_ids.size());
    if (n_upload > 0)
        buffers.splat_cell_ids.assign(splat_cell_ids.begin(), splat_cell_ids.begin() + n_upload);
    else
        buffers.splat_cell_ids.assign(1, -1);
    copyToDevice(buffers.splat_cell_ids);
    splat_cell_ids_dirty_ = false;

    if (!cell_credits_host.empty()) {
        buffers.cell_credits.assign(cell_credits_host.begin(), cell_credits_host.end());
        buffers.cell_eligible.assign(cell_eligible_host.begin(), cell_eligible_host.end());
    } else {
        buffers.cell_credits.assign(1, 0);
        buffers.cell_eligible.assign(1, 0);
    }
    copyToDevice(buffers.cell_credits);
    copyToDevice(buffers.cell_eligible);
    cell_credits_gpu_dirty_ = false;
}

void VulkanGSTrainer::clear_local_cell_credits() {
    use_local_cell_credits_ = false;
    splat_cell_ids_dirty_ = false;
    cell_credits_gpu_dirty_ = false;
    splat_cell_ids.clear();
    cell_credits_host.clear();
    cell_eligible_host.clear();
}

std::vector<int32_t> VulkanGSTrainer::get_local_cell_credits(VulkanGSPipelineBuffers& buffers) {
    if (!use_local_cell_credits_ || cell_credits_host.empty())
        return {};
    if (cell_credits_gpu_dirty_ && buffers.cell_credits.deviceBuffer.buffer != VK_NULL_HANDLE) {
        HOST_GUARD;
        copyFromDevice(buffers.cell_credits);
        const size_t n = std::min(cell_credits_host.size(), buffers.cell_credits.size());
        for (size_t c = 0; c < n; ++c)
            cell_credits_host[c] = buffers.cell_credits[c];
        cell_credits_gpu_dirty_ = false;
    }
    return cell_credits_host;
}

void VulkanGSTrainer::set_group_states(
    VulkanGSPipelineBuffers& buffers,
    const int32_t* gids,
    const uint32_t* states,
    size_t count
) {
    if (count == 0)
        return;
    HOST_GUARD;
    bumpMapGeneration();
    int32_t lo = gids[0], hi = gids[0];
    for (size_t i = 1; i < count; ++i) {
        lo = std::min(lo, gids[i]);
        hi = std::max(hi, gids[i]);
    }
    if (lo < 0)
        throw std::invalid_argument("group_id must be >= 0");
    const size_t required = static_cast<size_t>(hi) + 1;
    size_t old_dev_count = buffers.group_state.deviceSize();
    if (buffers.group_state.deviceBuffer.buffer == VK_NULL_HANDLE || old_dev_count < required) {
        resizeAndCopyDeviceBuffer(buffers.group_state, required, false);
        size_t grow_count = required - old_dev_count;
        std::vector<uint32_t> zeros(grow_count, 0u);
        uploadDeviceSlice(
            buffers.group_state.deviceBuffer,
            old_dev_count * sizeof(uint32_t),
            zeros.data(),
            grow_count * sizeof(uint32_t)
        );
    }
    if (buffers.group_state.size() < required)
        buffers.group_state.resize(required, 0u);
    for (size_t i = 0; i < count; ++i) {
        buffers.group_state[gids[i]] = states[i];
        if (states[i] != 4u) {
            saved_group_state_before_exclude_.erase(gids[i]);
        }
    }
    // one upload covering the touched range, taken from the host mirror
    uploadDeviceSlice(
        buffers.group_state.deviceBuffer,
        static_cast<size_t>(lo) * sizeof(uint32_t),
        &buffers.group_state[lo],
        (required - static_cast<size_t>(lo)) * sizeof(uint32_t)
    );
}

void VulkanGSTrainer::set_group_state(
    VulkanGSPipelineBuffers& buffers,
    int32_t group_id,
    uint32_t state
) {
    set_group_states(buffers, &group_id, &state, 1);
}

void VulkanGSTrainer::settleLegacyGroupTransfers(const VulkanGSPipelineBuffers& buffers) {
    DEVICE_GUARD;
    bufferMemoryBarrier({{buffers.group_ids.deviceBuffer, TRANSFER_WRITE},
                         {buffers.group_state.deviceBuffer, TRANSFER_WRITE}}, TRANSFER_COMPUTE_SHADER_READ);
}

void VulkanGSTrainer::ago_set_group_render_excluded(
    VulkanGSPipelineBuffers& buffers,
    int32_t group_id,
    bool excluded
) {
    if (group_id < 0)
        throw std::invalid_argument("group_id must be >= 0");
    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
    const size_t gid = static_cast<size_t>(group_id);
    const uint32_t current = (gid < buffers.group_state.size()) ? buffers.group_state[gid] : 0u;
    if (excluded) {
        if (current != 4u) {
            saved_group_state_before_exclude_[group_id] = current;
        }
        set_group_state(buffers, group_id, 4u);  // GROUP_STATE_EXCLUDED_RENDER (FROZEN_INVISIBLE)
    } else {
        uint32_t restored = 0u;
        auto it = saved_group_state_before_exclude_.find(group_id);
        if (it != saved_group_state_before_exclude_.end()) {
            restored = it->second;
            saved_group_state_before_exclude_.erase(it);
        } else if (current != 4u) {
            restored = current;
        }
        set_group_state(buffers, group_id, restored);
    }
}

void VulkanGSTrainer::set_splat_states_sparse(
    VulkanGSPipelineBuffers& buffers,
    const uint32_t* rows,
    const uint32_t* states,
    size_t count
) {
    if (count == 0 || buffers.num_splats == 0)
        return;
    HOST_GUARD;
    bumpMapGeneration();
    if (splat_states.size() < buffers.num_splats)
        splat_states.resize(buffers.num_splats, 0xFFFFFFFFu);
    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
    uint32_t lo = buffers.num_splats, hi = 0;
    bool any_contra = false;
    for (size_t k = 0; k < count; ++k) {
        uint32_t r = rows[k];
        if (r < buffers.num_splats) {
            splat_states[r] = states[k];
            lo = std::min(lo, r);
            hi = std::max(hi, r);
            if (states[k] == 4u)
                any_contra = true;
        }
    }
    if (lo <= hi) {
        uploadDeviceSlice(
            buffers.splat_state.deviceBuffer,
            static_cast<size_t>(lo) * sizeof(uint32_t),
            &splat_states[lo],
            static_cast<size_t>(hi - lo + 1) * sizeof(uint32_t)
        );
    }
    if (any_contra) {
        DEVICE_GUARD;
        Uniform32_t u[2];
        u[0].u = static_cast<uint32_t>(buffers.num_splats);
        u[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
        bufferMemoryBarrier({
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{buffers.num_splats, 256}},
            &u, sizeof(u),
            pipeline_mcmc.mask_retracted_group,
            {
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.scales_opacs.deviceBuffer,
                buffers.splat_state.deviceBuffer,
            }
        );
        bufferMemoryBarrier({{ buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE }}, COMPUTE_SHADER_READ_WRITE);
    }
}

size_t VulkanGSTrainer::set_splat_states_by_uid(
    VulkanGSPipelineBuffers& buffers,
    const uint64_t* uids,
    const uint32_t* states,
    size_t count,
    uint64_t expected_map_generation
) {
    if (expected_map_generation != get_map_generation()) {
        throw std::runtime_error(
            "Stale map_generation in set_splat_states_by_uid: expected " +
            std::to_string(expected_map_generation) + ", current " +
            std::to_string(get_map_generation())
        );
    }
    if (count == 0 || buffers.num_splats == 0 || uids == nullptr || states == nullptr)
        return 0u;
    const size_t n_live = std::min(static_cast<size_t>(buffers.num_splats), splat_uids.size());
    std::unordered_map<uint64_t, uint32_t> uid_to_row;
    uid_to_row.reserve(n_live);
    for (size_t r = 0; r < n_live; ++r) {
        if (splat_uids[r] != 0u)
            uid_to_row[splat_uids[r]] = static_cast<uint32_t>(r);
    }
    std::vector<uint32_t> rows;
    std::vector<uint32_t> resolved_states;
    rows.reserve(count);
    resolved_states.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        auto it = uid_to_row.find(uids[k]);
        if (it == uid_to_row.end())
            continue;
        rows.push_back(it->second);
        resolved_states.push_back(states[k]);
    }
    if (!rows.empty()) {
        set_splat_states_sparse(buffers, rows.data(), resolved_states.data(), rows.size());
    }
    return rows.size();
}

size_t VulkanGSTrainer::set_splat_states_and_param_masks_by_uid(
    VulkanGSPipelineBuffers& buffers,
    const uint64_t* uids,
    const uint32_t* states,
    const uint32_t* param_masks,
    size_t count,
    uint64_t expected_map_generation
) {
    if (expected_map_generation != get_map_generation()) {
        throw std::runtime_error(
            "Stale map_generation in set_splat_states_and_param_masks_by_uid: expected " +
            std::to_string(expected_map_generation) + ", current " +
            std::to_string(get_map_generation())
        );
    }
    if (count == 0 || buffers.num_splats == 0 || uids == nullptr || states == nullptr || param_masks == nullptr)
        return 0u;
    const size_t n_live = std::min(static_cast<size_t>(buffers.num_splats), splat_uids.size());
    std::vector<uint32_t> rows;
    std::vector<uint32_t> resolved_states;
    std::vector<uint32_t> resolved_masks;
    rows.reserve(count);
    resolved_states.reserve(count);
    resolved_masks.reserve(count);
    if (std::is_sorted(splat_uids.begin(), splat_uids.begin() + n_live)) {
        const auto begin_it = splat_uids.begin();
        const auto end_it = splat_uids.begin() + n_live;
        for (size_t k = 0; k < count; ++k) {
            if (uids[k] == 0u)
                continue;
            const auto it = std::lower_bound(begin_it, end_it, uids[k]);
            if (it == end_it || *it != uids[k])
                continue;
            rows.push_back(static_cast<uint32_t>(it - begin_it));
            resolved_states.push_back(states[k]);
            resolved_masks.push_back(param_masks[k]);
        }
    } else {
        std::unordered_map<uint64_t, uint32_t> uid_to_row;
        uid_to_row.reserve(n_live);
        for (size_t r = 0; r < n_live; ++r) {
            if (splat_uids[r] != 0u)
                uid_to_row[splat_uids[r]] = static_cast<uint32_t>(r);
        }
        for (size_t k = 0; k < count; ++k) {
            auto it = uid_to_row.find(uids[k]);
            if (it == uid_to_row.end())
                continue;
            rows.push_back(it->second);
            resolved_states.push_back(states[k]);
            resolved_masks.push_back(param_masks[k]);
        }
    }
    if (rows.empty())
        return 0u;

    const size_t n_total = static_cast<size_t>(buffers.num_splats);
    requireAlignedParamMasks(n_total);
    const bool full_upload = !has_per_gaussian_param_masks() ||
        per_gaussian_param_masks_buf_.deviceSize() < n_total;
    require_live_device();
    invalidateParamMaskAlignment();
    set_splat_states_sparse(buffers, rows.data(), resolved_states.data(), rows.size());

    HOST_GUARD;
    constexpr uint32_t kPgMaskAll = TrainerConfig::PG_PARAM_ALL;
    if (per_gaussian_param_masks_host_.size() < n_total) {
        per_gaussian_param_masks_host_.resize(n_total, kPgMaskAll);
    } else if (per_gaussian_param_masks_host_.size() > n_total) {
        per_gaussian_param_masks_host_.resize(n_total);
    }
    uint32_t lo = static_cast<uint32_t>(n_total);
    uint32_t hi = 0u;
    for (size_t k = 0; k < rows.size(); ++k) {
        const uint32_t r = rows[k];
        per_gaussian_param_masks_host_[r] = resolved_masks[k];
        lo = std::min(lo, r);
        hi = std::max(hi, r);
    }
    if (full_upload) {
        resizeDeviceBuffer(per_gaussian_param_masks_buf_, n_total);
        uploadDeviceSlice(
            per_gaussian_param_masks_buf_.deviceBuffer,
            0u,
            per_gaussian_param_masks_host_.data(),
            n_total * sizeof(uint32_t)
        );
    } else if (lo <= hi) {
        uploadDeviceSlice(
            per_gaussian_param_masks_buf_.deviceBuffer,
            static_cast<size_t>(lo) * sizeof(uint32_t),
            &per_gaussian_param_masks_host_[lo],
            static_cast<size_t>(hi - lo + 1u) * sizeof(uint32_t)
        );
    }
    per_gaussian_param_mask_count_ = n_total;
    return rows.size();
}

void VulkanGSTrainer::set_splat_anchors(
    VulkanGSPipelineBuffers& buffers,
    const float* anchors_8,
    size_t count
) {
    HOST_GUARD;
    if (count == 0) {
        splat_anchors_host.clear();
        if (buffers.splat_anchor.deviceBuffer.buffer != VK_NULL_HANDLE)
            buffers.splat_anchor.deviceBuffer.size = 0;
        return;
    }
    splat_anchors_host.assign(anchors_8, anchors_8 + 8 * count);
    if (buffers.num_splats > 0 && splat_anchors_host.size() != 8 * buffers.num_splats)
        splat_anchors_host.resize(8 * buffers.num_splats, 0.0f);
    buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.end());
    copyToDevice(buffers.splat_anchor);
}

void VulkanGSTrainer::set_splat_anchors_sparse(
    VulkanGSPipelineBuffers& buffers,
    const uint32_t* rows,
    const float* anchors_8,
    size_t count
) {
    if (count == 0 || buffers.num_splats == 0)
        return;
    HOST_GUARD;
    if (splat_anchors_host.size() < 8 * buffers.num_splats)
        splat_anchors_host.resize(8 * buffers.num_splats, 0.0f);
    if (buffers.splat_anchor.deviceBuffer.buffer == VK_NULL_HANDLE ||
        buffers.splat_anchor.deviceBuffer.allocSize < 8 * buffers.num_splats * sizeof(float)) {
        buffers.splat_anchor.assign(splat_anchors_host.begin(), splat_anchors_host.begin() + 8 * buffers.num_splats);
        copyToDevice(buffers.splat_anchor);
    }
    buffers.splat_anchor.deviceBuffer.size = 8 * buffers.num_splats * sizeof(float);
    uint32_t lo = buffers.num_splats, hi = 0;
    for (size_t k = 0; k < count; ++k) {
        uint32_t r = rows[k];
        if (r < buffers.num_splats) {
            std::memcpy(&splat_anchors_host[8 * r], &anchors_8[8 * k], 8 * sizeof(float));
            lo = std::min(lo, r);
            hi = std::max(hi, r);
        }
    }
    if (lo <= hi) {
        uploadDeviceSlice(
            buffers.splat_anchor.deviceBuffer,
            8 * static_cast<size_t>(lo) * sizeof(float),
            &splat_anchors_host[8 * lo],
            8 * static_cast<size_t>(hi - lo + 1) * sizeof(float)
        );
    }
}

void VulkanGSTrainer::reanchor_splats_sparse(
    VulkanGSPipelineBuffers& buffers,
    const uint32_t* rows,
    const float* xyz,
    const float* scales,
    const float* quats,
    const float* sh_dc,
    const uint32_t* states,
    size_t count
) {
    require_live_device();
    if (count == 0 || buffers.num_splats == 0)
        return;
    bumpMapGeneration();
    std::vector<uint32_t> valid_rows;
    std::vector<float> values;
    valid_rows.reserve(count);
    values.reserve(10 * count);
    for (size_t k = 0; k < count; ++k) {
        uint32_t r = rows[k];
        if (r >= buffers.num_splats)
            continue;
        valid_rows.push_back(r);
        size_t base = values.size();
        values.resize(base + 10);
        std::memcpy(&values[base + 0], xyz + 3 * k, 3 * sizeof(float));
        std::memcpy(&values[base + 3], scales + 3 * k, 3 * sizeof(float));
        std::memcpy(&values[base + 6], quats + 4 * k, 4 * sizeof(float));
    }
    const size_t n_valid = valid_rows.size();
    if (n_valid == 0)
        return;

    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
    const size_t alloc_n = buffers.num_splats;
    resizeAndCopyDeviceBuffer(buffers.g_xyz_ws, 2 * 3 * alloc_n, true);
    resizeAndCopyDeviceBuffer(buffers.g_rotations, 2 * 4 * alloc_n, true);
    resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 2 * 4 * alloc_n, true);

    resizeDeviceBuffer(group_op_rows, n_valid);
    resizeDeviceBuffer(group_op_vals, 10 * n_valid);
    uploadDeviceSlice(group_op_rows.deviceBuffer, 0, valid_rows.data(), n_valid * sizeof(uint32_t));
    uploadDeviceSlice(group_op_vals.deviceBuffer, 0, values.data(), values.size() * sizeof(float));

    {
        DEVICE_GUARD;
        Uniform32_t uniforms[1];
        uniforms[0].u = static_cast<uint32_t>(n_valid);
        bufferMemoryBarrier({
            { group_op_rows.deviceBuffer, TRANSFER_WRITE },
            { group_op_vals.deviceBuffer, TRANSFER_WRITE },
            { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.g_xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.g_rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{n_valid, 64}},
            &uniforms, sizeof(uniforms),
            pipeline_mcmc.update_group_rows,
            {
                group_op_rows.deviceBuffer,
                group_op_vals.deviceBuffer,
                buffers.xyz_ws.deviceBuffer,
                buffers.rotations.deviceBuffer,
                buffers.scales_opacs.deviceBuffer,
                buffers.g_xyz_ws.deviceBuffer,
                buffers.g_rotations.deviceBuffer,
                buffers.g_scales_opacs.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { buffers.xyz_ws.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.rotations.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_xyz_ws.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_rotations.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }

    if (sh_dc != nullptr) {
        HOST_GUARD;
        static constexpr size_t kShDim = 12;
        for (size_t k = 0; k < count; ++k) {
            uint32_t r = rows[k];
            if (r >= buffers.num_splats)
                continue;
            size_t block = r / SH_REORDER_SIZE;
            size_t lane = r % SH_REORDER_SIZE;
            size_t byte_off = (block * kShDim * SH_REORDER_SIZE + lane) * 4 * sizeof(float);
            uploadDeviceSlice(buffers.sh_coeffs.deviceBuffer, byte_off, sh_dc + 3 * k, 3 * sizeof(float));
        }
    }

    if (states != nullptr) {
        set_splat_states_sparse(buffers, rows, states, count);
    }
}

VulkanGSTrainer::ReanchorByUidReceipt VulkanGSTrainer::reanchor_splats_by_uid(
    VulkanGSPipelineBuffers& buffers,
    const uint64_t* uids,
    uint64_t expected_map_generation,
    const float* xyz,
    const float* scales,
    const float* quats,
    const float* sh_dc,
    const uint32_t* states,
    size_t count
) {
    require_live_device();
    ReanchorByUidReceipt rc;
    rc.proposed = count;
    rc.map_generation = map_generation_;
    if (count == 0 || buffers.num_splats == 0 || uids == nullptr)
        return rc;
    if (expected_map_generation != 0u && expected_map_generation != map_generation_) {
        rc.rejected_stale_generation = true;
        rc.missing_uids = count;
        return rc;
    }
    const size_t n_live = std::min(static_cast<size_t>(buffers.num_splats), splat_uids.size());
    std::unordered_map<uint64_t, uint32_t> uid_to_row;
    uid_to_row.reserve(n_live);
    for (size_t r = 0; r < n_live; ++r) {
        if (splat_uids[r] != 0u)
            uid_to_row[splat_uids[r]] = static_cast<uint32_t>(r);
    }
    std::vector<uint32_t> rows;
    std::vector<float> r_xyz;
    std::vector<float> r_scales;
    std::vector<float> r_quats;
    std::vector<float> r_dc;
    std::vector<uint32_t> r_states;
    rows.reserve(count);
    r_xyz.reserve(3 * count);
    r_scales.reserve(3 * count);
    r_quats.reserve(4 * count);
    if (sh_dc != nullptr) r_dc.reserve(3 * count);
    if (states != nullptr) r_states.reserve(count);

    for (size_t k = 0; k < count; ++k) {
        auto it = uid_to_row.find(uids[k]);
        if (it == uid_to_row.end()) {
            rc.missing_uids++;
            continue;
        }
        rows.push_back(it->second);
        r_xyz.insert(r_xyz.end(), xyz + 3 * k, xyz + 3 * k + 3);
        r_scales.insert(r_scales.end(), scales + 3 * k, scales + 3 * k + 3);
        r_quats.insert(r_quats.end(), quats + 4 * k, quats + 4 * k + 4);
        if (sh_dc != nullptr)
            r_dc.insert(r_dc.end(), sh_dc + 3 * k, sh_dc + 3 * k + 3);
        if (states != nullptr)
            r_states.push_back(states[k]);
    }
    if (!rows.empty()) {
        reanchor_splats_sparse(
            buffers,
            rows.data(),
            r_xyz.data(),
            r_scales.data(),
            r_quats.data(),
            sh_dc != nullptr ? r_dc.data() : nullptr,
            states != nullptr ? r_states.data() : nullptr,
            rows.size()
        );
        rc.applied = rows.size();
        rc.map_generation = map_generation_;
    }
    return rc;
}

VulkanGSTrainer::DecayOpacityStats VulkanGSTrainer::decay_opacities_sparse(
    VulkanGSPipelineBuffers& buffers,
    const uint32_t* rows,
    size_t count,
    float delta_logit,
    float min_opacity,
    bool reset_moments,
    bool respect_protected_states
) {
    if (!std::isfinite(delta_logit) || delta_logit < 0.0f) {
        throw std::invalid_argument("decay_opacities_sparse: delta_logit must be finite and >= 0");
    }
    if (!std::isfinite(min_opacity) || min_opacity <= 0.0f || min_opacity >= 1.0f) {
        throw std::invalid_argument("decay_opacities_sparse: min_opacity must be finite and in (0, 1)");
    }
    DecayOpacityStats stats;
    stats.proposed = count;
    if (count == 0 || buffers.num_splats == 0 || rows == nullptr) {
        stats.skipped_out_of_range = (buffers.num_splats == 0) ? count : 0;
        return stats;
    }
    std::vector<uint32_t> valid_rows;
    valid_rows.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        uint32_t r = rows[k];
        if (r < buffers.num_splats) {
            valid_rows.push_back(r);
        } else {
            stats.skipped_out_of_range++;
        }
    }
    if (valid_rows.empty())
        return stats;
    std::sort(valid_rows.begin(), valid_rows.end());
    valid_rows.erase(std::unique(valid_rows.begin(), valid_rows.end()), valid_rows.end());
    stats.deduped = valid_rows.size();

    std::vector<uint32_t> eligible_rows;
    eligible_rows.reserve(valid_rows.size());
    for (uint32_t r : valid_rows) {
        bool prot = false;
        if (respect_protected_states) {
            if (r < splat_states.size()) {
                uint32_t base = splat_states[r] & 0xFFFFu;
                if (base == 0u || base == 1u || base == 3u)
                    prot = true;
            }
            if (!prot && r < splat_group_ids.size()) {
                int32_t gid = splat_group_ids[r];
                if (gid >= 0 && static_cast<size_t>(gid) < buffers.group_state.size()) {
                    uint32_t gst = buffers.group_state[gid];
                    if (gst == 1u || gst == 2u)
                        prot = true;
                }
            }
        }
        if (prot) {
            stats.skipped_protected++;
        } else {
            eligible_rows.push_back(r);
        }
    }
    stats.applied = eligible_rows.size();
    if (eligible_rows.empty())
        return stats;

    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);
    resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 2 * 4 * buffers.num_splats, true);
    dispatchOpacityDecayRows(buffers, eligible_rows.data(), eligible_rows.size(), delta_logit, min_opacity,
                             reset_moments, respect_protected_states);
    return stats;
}

void VulkanGSTrainer::dispatchOpacityDecayRows(
    VulkanGSPipelineBuffers& buffers, const uint32_t* rows, size_t count,
    float delta_logit, float min_opacity, bool reset_moments, bool respect_protected_states
) {
    resizeDeviceBuffer(group_op_rows, count);
    uploadDeviceSlice(group_op_rows.deviceBuffer, 0, rows, count * sizeof(uint32_t));

    {
        DEVICE_GUARD;
        Uniform32_t uniforms[6];
        uniforms[0].u = static_cast<uint32_t>(count);
        uniforms[1].f = delta_logit;
        uniforms[2].f = min_opacity;
        uniforms[3].u = reset_moments ? 1u : 0u;
        uniforms[4].u = respect_protected_states ? 1u : 0u;
        uniforms[5].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
        bufferMemoryBarrier({
            { group_op_rows.deviceBuffer, TRANSFER_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{count, 64}},
            &uniforms, sizeof(uniforms),
            pipeline_mcmc.decay_opacity_rows,
            {
                group_op_rows.deviceBuffer,
                buffers.scales_opacs.deviceBuffer,
                buffers.g_scales_opacs.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }
}

VulkanGSTrainer::DecayByUidReceipt VulkanGSTrainer::decay_opacities_by_uid(
    VulkanGSPipelineBuffers& buffers,
    const uint64_t* uids,
    size_t count,
    uint64_t expected_map_generation,
    float delta_logit,
    float min_opacity,
    bool reset_moments,
    bool respect_protected_states
) {
    if (!std::isfinite(delta_logit) || delta_logit < 0.0f) {
        throw std::invalid_argument("decay_opacities_by_uid: delta_logit must be finite and >= 0");
    }
    if (!std::isfinite(min_opacity) || min_opacity <= 0.0f || min_opacity >= 1.0f) {
        throw std::invalid_argument("decay_opacities_by_uid: min_opacity must be finite and in (0, 1)");
    }
    DecayByUidReceipt rc;
    rc.proposed = count;
    rc.map_generation = map_generation_;
    if (count == 0 || uids == nullptr)
        return rc;
    if (expected_map_generation != 0u && expected_map_generation != map_generation_) {
        rc.rejected_stale_generation = true;
        rc.missing_uids = count;
        return rc;
    }
    if (buffers.num_splats == 0) {
        rc.missing_uids = count;
        return rc;
    }
    const size_t n_live = std::min(static_cast<size_t>(buffers.num_splats), splat_uids.size());
    std::unordered_map<uint64_t, uint32_t> uid_to_row;
    uid_to_row.reserve(n_live);
    for (size_t r = 0; r < n_live; ++r) {
        if (splat_uids[r] != 0u)
            uid_to_row[splat_uids[r]] = static_cast<uint32_t>(r);
    }
    std::vector<uint32_t> rows;
    rows.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        auto it = uid_to_row.find(uids[k]);
        if (it == uid_to_row.end()) {
            rc.missing_uids++;
            continue;
        }
        rows.push_back(it->second);
    }
    if (!rows.empty()) {
        auto st = decay_opacities_sparse(
            buffers,
            rows.data(),
            rows.size(),
            delta_logit,
            min_opacity,
            reset_moments,
            respect_protected_states
        );
        rc.applied = st.applied;
        rc.skipped_protected = st.skipped_protected;
        rc.map_generation = map_generation_;
    }
    return rc;
}

VulkanGSTrainer::CheckedC7bReceipt VulkanGSTrainer::checked_c7b_opacity_by_uid(
    VulkanGSPipelineBuffers& buffers, uint64_t uid, uint64_t expected_generation,
    int32_t expected_group, std::optional<uint32_t> expected_opacity_bits, bool allow_metric_verified
) {
    constexpr float delta_logit = 12.0f;
    constexpr float floor = 1e-4f;
    constexpr double relative_tolerance = 5e-6;
    CheckedC7bReceipt receipt;
    receipt.proposed = 1;
    receipt.map_generation = map_generation_;
    if (!expected_generation || expected_generation != map_generation_) {
        receipt.rejected_stale_generation = true;
        receipt.missing_uids = 1;
        return receipt;
    }
    if (!uid || device == VK_NULL_HANDLE || splat_uids.size() != buffers.num_splats) {
        receipt.missing_uids = 1;
        return receipt;
    }
    const auto found = std::find(splat_uids.begin(), splat_uids.end(), uid);
    if (found == splat_uids.end()) {
        receipt.missing_uids = 1;
        return receipt;
    }
    receipt.skipped_protected = 1;
    if (isCommandBatchInProgress() || expected_group < 0 ||
        std::find(found + 1, splat_uids.end(), uid) != splat_uids.end())
        return receipt;
    const size_t row = static_cast<size_t>(found - splat_uids.begin());
    const size_t group = static_cast<size_t>(expected_group);
    const auto covers = [](const auto& buffer, size_t count) {
        return buffer.deviceBuffer.buffer != VK_NULL_HANDLE && buffer.deviceSize() >= count;
    };
    // Require a resident state word as well as a matching IMAGINED group.
    if (row > std::numeric_limits<uint32_t>::max() || !covers(buffers.group_ids, row + 1) ||
        !covers(buffers.group_state, group + 1) || !covers(buffers.splat_state, row + 1) ||
        !covers(buffers.scales_opacs, 4 * (row + 1)))
        return receipt;
    if (expected_opacity_bits && !covers(buffers.g_scales_opacs, 8 * (row + 1)))
        return receipt;

    const auto bits = [](float value) {
        uint32_t raw;
        std::memcpy(&raw, &value, sizeof(raw));
        return raw;
    };
    const auto read = [&](const auto& buffer, size_t index, auto& data) {
        SubmissionProbe submissions(*this, true);
        downloadDeviceSlice(buffer.deviceBuffer, index * sizeof(uint32_t), &data, sizeof(data),
                            DeviceReadbackSource::TransferAndComputeWrite);
        receipt.verification_submissions += submissions.count;
    };
    // Python initializes the trainer in legacy mode. Require checked dispatch,
    // allocation and host readback for this operation without changing training.
    struct RestoreChecks {
        bool& flag;
        bool original;
        ~RestoreChecks() { flag = original; }
    } restore{strict_initialization_, strict_initialization_};
    strict_initialization_ = true;
    try {
        if (append_pending)
            waitAppendFence(true);
        int32_t device_group = -1;
        read(buffers.group_ids, row, device_group);
        if (device_group != expected_group)
            return receipt;
        uint32_t group_state = 0;
        read(buffers.group_state, group, group_state);
        if (group_state != 1u) // IMAGINED
            return receipt;
        uint32_t raw_state = 0;
        read(buffers.splat_state, row, raw_state);
        // Match Slang's splat_base_state and is_splat_frozen_invisible.
        constexpr uint32_t legacy_group = 0xFFFFFFFFu;
        constexpr uint32_t base_state_mask = 0xFFFFu;
        constexpr uint32_t frozen_invisible = 0x00040000u;
        const uint32_t base_state = raw_state & base_state_mask;
        const bool eligible = base_state == 0u || (allow_metric_verified && base_state == 3u);
        if (raw_state != legacy_group && (!eligible || (raw_state & frozen_invisible)))
            return receipt;

        std::array<float, 4> before{};
        read(buffers.scales_opacs, 4 * row, before);
        const float opacity = before[3];
        if (!std::isfinite(opacity) || opacity <= floor)
            return receipt;
        const uint32_t before_bits = bits(opacity);
        if (!expected_opacity_bits) {
            receipt.opacity_bits = before_bits;
            receipt.skipped_protected = 0;
            return receipt;
        }
        if (*expected_opacity_bits != before_bits)
            return receipt;

        std::array<float, 8> moments{};
        read(buffers.g_scales_opacs, 8 * row, moments);
        const uint32_t index = static_cast<uint32_t>(row);
        const uint64_t backwards_before = PerfTimer::work_counters.backward_dispatches;
        {
            SubmissionProbe submissions(*this, true);
            dispatchOpacityDecayRows(buffers, &index, 1, delta_logit, floor, true, false);
            receipt.queue_submissions = submissions.count;
        }
        std::array<float, 4> after{};
        std::array<float, 8> moments_after{};
        read(buffers.scales_opacs, 4 * row, after);
        read(buffers.g_scales_opacs, 8 * row, moments_after);
        receipt.backward_dispatches = PerfTimer::work_counters.backward_dispatches - backwards_before;

        // The shader clamps p and the logit. Read the actual bits because the
        // portable log/exp approximation can differ from host libm.
        const double p = std::clamp(opacity, 1e-7f, 1.0f - 1e-7f);
        const double logit = std::clamp(std::log(p / (1.0 - p)) - delta_logit, -20.0, 20.0);
        const double decayed = 1.0 / (1.0 + std::exp(-logit));
        const double expected = std::max<double>(decayed, floor);
        const bool valid_opacity = decayed < floor * (1.0 - relative_tolerance)
            ? bits(after[3]) == bits(floor)
            : std::abs(after[3] - expected) <= relative_tolerance * expected;
        moments[3] = moments[7] = 0.0f;
        if (!receipt.queue_submissions || receipt.backward_dispatches || map_generation_ != expected_generation ||
            !std::isfinite(after[3]) || after[3] >= opacity || after[3] < floor || !valid_opacity ||
            std::memcmp(before.data(), after.data(), 3 * sizeof(float)) != 0 ||
            std::memcmp(moments.data(), moments_after.data(), sizeof(moments)) != 0)
            throw std::runtime_error("C7b targeted opacity and Adam settlement could not be verified");

        receipt.opacity_before_bits = before_bits;
        receipt.opacity_bits = bits(after[3]);
        receipt.adam_m_after_bits = bits(moments_after[3]);
        receipt.adam_v_after_bits = bits(moments_after[7]);
        receipt.applied = 1;
        receipt.skipped_protected = 0;
        return receipt;
    } catch (...) {
        discardCommandBatch();
        if (!drainFailedSession(/*allow_append_fence=*/false))
            throw std::runtime_error("C7b Vulkan work could not be retired safely");
        throw;
    }
}

std::vector<int32_t> VulkanGSTrainer::read_device_group_tail_checked(
    const VulkanGSPipelineBuffers& buffers, size_t first_row, uint64_t expected_generation
) {
    if (device == VK_NULL_HANDLE || isCommandBatchInProgress())
        throw std::runtime_error("Checked group readback requires an initialized, idle device owner");
    if (!expected_generation || expected_generation != map_generation_)
        throw std::invalid_argument("Checked group readback generation is stale");
    const size_t count = buffers.num_splats;
    if (first_row >= count || splat_uids.size() != count ||
        buffers.group_ids.deviceBuffer.buffer == VK_NULL_HANDLE || buffers.group_ids.deviceSize() < count)
        throw std::invalid_argument("Checked group readback range does not match the live map");

    std::vector<int32_t> groups(count - first_row);
    const bool prior_strict = strict_initialization_;
    strict_initialization_ = true;
    try {
        if (append_pending)
            waitAppendFence(true);
        downloadDeviceSlice(buffers.group_ids.deviceBuffer, first_row * sizeof(int32_t),
                            groups.data(), groups.size() * sizeof(int32_t),
                            DeviceReadbackSource::TransferAndComputeWrite);
        if (map_generation_ != expected_generation)
            throw std::runtime_error("Checked group readback generation changed");
    } catch (...) {
        discardCommandBatch();
        strict_initialization_ = prior_strict;
        if (!drainFailedSession(/*allow_append_fence=*/false)) {
            commandBatchStateUnknown_ = true;
            throw std::runtime_error("Checked group readback work could not be retired safely");
        }
        throw;
    }
    strict_initialization_ = prior_strict;
    return groups;
}

void VulkanGSTrainer::reset_rayguard_evidence_gpu() {
    rayguard_uids_.clear();
}

void VulkanGSTrainer::syncRayGuardEvidenceOnDevice(VulkanGSPipelineBuffers& buffers) {
    const size_t n = buffers.num_splats;
    if (n == 0) {
        rayguard_uids_.clear();
        return;
    }
    if (splat_uids.size() < n) {
        size_t old_sz = splat_uids.size();
        splat_uids.resize(n);
        for (size_t i = old_sz; i < n; ++i)
            splat_uids[i] = next_splat_uid_++;
    }
    if (rayguard_uids_.size() == n &&
        std::equal(rayguard_uids_.begin(), rayguard_uids_.end(), splat_uids.begin()) &&
        rayguard_ev_.deviceSize() >= 12 * n) {
        return;
    }

    // Fast path: pure append (prefix identical, n > old_n) -> grow GPU buffer zero-filled in place
    if (!rayguard_uids_.empty() && n > rayguard_uids_.size() &&
        rayguard_ev_.deviceSize() >= 12 * rayguard_uids_.size() &&
        std::equal(rayguard_uids_.begin(), rayguard_uids_.end(), splat_uids.begin())) {
        resizeAndCopyDeviceBuffer(rayguard_ev_, 12 * n, true);
        rayguard_uids_.assign(splat_uids.begin(), splat_uids.begin() + n);
        return;
    }

    // Initial allocation (no prior evidence): zero-allocate 12*N floats on GPU
    if (rayguard_uids_.empty() || rayguard_ev_.deviceSize() < 12 * rayguard_uids_.size()) {
        std::vector<float> zeros(12 * n, 0.0f);
        resizeDeviceBuffer(rayguard_ev_, 12 * n);
        uploadDeviceSlice(rayguard_ev_.deviceBuffer, 0, zeros.data(), zeros.size() * sizeof(float));
        rayguard_uids_.assign(splat_uids.begin(), splat_uids.begin() + n);
        return;
    }

    // General UID-keyed remap (handles Morton sort, ADC prune, MCMC relocation, compact_retracted)
    const size_t old_n = rayguard_uids_.size();
    std::vector<std::pair<uint64_t, uint32_t>> old_sorted(old_n);
    for (size_t i = 0; i < old_n; ++i)
        old_sorted[i] = {rayguard_uids_[i], static_cast<uint32_t>(i)};
    std::sort(old_sorted.begin(), old_sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<uint32_t> remap_src(n, 0xFFFFFFFFu);
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = splat_uids[i];
        auto it = std::lower_bound(
            old_sorted.begin(), old_sorted.end(), u,
            [](const auto& a, uint64_t val) { return a.first < val; }
        );
        if (it != old_sorted.end() && it->first == u) {
            remap_src[i] = it->second;
        }
    }

    resizeDeviceBuffer(group_op_rows, n);
    uploadDeviceSlice(group_op_rows.deviceBuffer, 0, remap_src.data(), n * sizeof(uint32_t));
    resizeDeviceBuffer(rayguard_ev_scratch_, 12 * n);
    {
        DEVICE_GUARD;
        Uniform32_t u_rm[1];
        u_rm[0].u = static_cast<uint32_t>(n);
        bufferMemoryBarrier({
            { group_op_rows.deviceBuffer, TRANSFER_WRITE },
            { rayguard_ev_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { rayguard_ev_scratch_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{n, 256}},
            &u_rm, sizeof(u_rm),
            pipeline_mcmc.rayguard_remap,
            {
                group_op_rows.deviceBuffer,
                rayguard_ev_.deviceBuffer,
                rayguard_ev_scratch_.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { rayguard_ev_scratch_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }
    std::swap(rayguard_ev_, rayguard_ev_scratch_);
    rayguard_uids_.assign(splat_uids.begin(), splat_uids.begin() + n);
}

void VulkanGSTrainer::invalidate_rayguard_contradictions_gpu(VulkanGSPipelineBuffers& buffers) {
    const size_t n = buffers.num_splats;
    if (n == 0 || rayguard_uids_.empty())
        return;
    syncRayGuardEvidenceOnDevice(buffers);
    ensureGroupBuffersOnDevice(buffers, n);
    resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 2 * 4 * n, true);
    resizeDeviceBuffer(rayguard_stats_, 4);
    {
        DEVICE_GUARD;
        Uniform32_t u[12] = {};
        u[0].u = static_cast<uint32_t>(n);
        u[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
        u[2].u = 1u;  // mode=1: invalidate contradictions, preserve support_hits
        bufferMemoryBarrier({
            { rayguard_ev_.deviceBuffer, COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
        executeCompute(
            {{n, 256}},
            &u, sizeof(u),
            pipeline_mcmc.rayguard_apply,
            {
                buffers.scales_opacs.deviceBuffer,
                buffers.g_scales_opacs.deviceBuffer,
                rayguard_ev_.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                rayguard_stats_.deviceBuffer,
            }
        );
        bufferMemoryBarrier({
            { rayguard_ev_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);
    }
}

VulkanGSTrainer::DecayOpacityStats VulkanGSTrainer::observe_and_apply_rayguard_gpu(
    VulkanGSPipelineBuffers& buffers,
    const float* depth_m,
    int height,
    int width,
    float fx,
    float fy,
    float cx,
    float cy,
    const float* n2c_3x4_row_major,
    const float* cam_o_norm_3,
    float dp_inv_scale,
    int current_step,
    float delta_logit,
    float min_opacity,
    bool reset_moments,
    bool respect_protected_states,
    int min_rays,
    float min_baseline_m,
    float min_parallax_deg,
    float surface_protect_m,
    int cooldown_steps
) {
    if (!std::isfinite(delta_logit) || delta_logit < 0.0f) {
        throw std::invalid_argument("observe_and_apply_rayguard_gpu: delta_logit must be finite and >= 0");
    }
    if (!std::isfinite(min_opacity) || min_opacity <= 0.0f || min_opacity >= 1.0f) {
        throw std::invalid_argument("observe_and_apply_rayguard_gpu: min_opacity must be finite and in (0, 1)");
    }
    DecayOpacityStats stats;
    const size_t n = buffers.num_splats;
    if (n == 0 || depth_m == nullptr || height <= 0 || width <= 0)
        return stats;

    syncRayGuardEvidenceOnDevice(buffers);
    ensureGroupBuffersOnDevice(buffers, n);
    resizeAndCopyDeviceBuffer(buffers.g_scales_opacs, 2 * 4 * n, true);

    const size_t n_pix = static_cast<size_t>(height) * static_cast<size_t>(width);
    resizeDeviceBuffer(rayguard_depth_, n_pix);
    uploadDeviceSlice(rayguard_depth_.deviceBuffer, 0, depth_m, n_pix * sizeof(float));

    uint32_t zero_stats[4] = {0u, 0u, 0u, 0u};
    resizeDeviceBuffer(rayguard_stats_, 4);
    uploadDeviceSlice(rayguard_stats_.deviceBuffer, 0, zero_stats, sizeof(zero_stats));

    const float min_1mcos = 1.0f - std::cos(min_parallax_deg * 3.14159265358979323846f / 180.0f);
    {
        DEVICE_GUARD;
        PerfTimer::Timer<PerfTimer::RayGuard> timer(this);
        Uniform32_t u_obs[25];
        u_obs[0].u = static_cast<uint32_t>(n);
        u_obs[1].u = static_cast<uint32_t>(width);
        u_obs[2].u = static_cast<uint32_t>(height);
        u_obs[3].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
        u_obs[4].f = fx;
        u_obs[5].f = fy;
        u_obs[6].f = cx;
        u_obs[7].f = cy;
        u_obs[8].f = surface_protect_m;
        u_obs[9].f = dp_inv_scale;
        u_obs[10].f = cam_o_norm_3[0];
        u_obs[11].f = cam_o_norm_3[1];
        u_obs[12].f = cam_o_norm_3[2];
        for (int k = 0; k < 12; ++k)
            u_obs[13 + k].f = n2c_3x4_row_major[k];

        bufferMemoryBarrier({
            { rayguard_depth_.deviceBuffer, TRANSFER_WRITE },
            { rayguard_stats_.deviceBuffer, TRANSFER_WRITE },
            { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
            { rayguard_ev_.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        executeCompute(
            {{n, 256}},
            &u_obs, sizeof(u_obs),
            pipeline_mcmc.rayguard_observe,
            {
                buffers.xyz_ws.deviceBuffer,
                buffers.scales_opacs.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                rayguard_depth_.deviceBuffer,
                rayguard_ev_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { rayguard_ev_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, COMPUTE_SHADER_READ_WRITE);

        Uniform32_t u_app[12];
        u_app[0].u = static_cast<uint32_t>(n);
        u_app[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());
        u_app[2].u = 0u;  // mode=0: apply
        u_app[3].u = reset_moments ? 1u : 0u;
        u_app[4].u = respect_protected_states ? 1u : 0u;
        u_app[5].f = static_cast<float>(min_rays);
        u_app[6].f = min_baseline_m;
        u_app[7].f = min_1mcos;
        u_app[8].f = delta_logit;
        u_app[9].f = min_opacity;
        u_app[10].f = static_cast<float>(current_step);
        u_app[11].f = static_cast<float>(cooldown_steps);

        executeCompute(
            {{n, 256}},
            &u_app, sizeof(u_app),
            pipeline_mcmc.rayguard_apply,
            {
                buffers.scales_opacs.deviceBuffer,
                buffers.g_scales_opacs.deviceBuffer,
                rayguard_ev_.deviceBuffer,
                buffers.group_ids.deviceBuffer,
                buffers.group_state.deviceBuffer,
                buffers.splat_state.deviceBuffer,
                rayguard_stats_.deviceBuffer,
            }
        );

        bufferMemoryBarrier({
            { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
            { rayguard_ev_.deviceBuffer, COMPUTE_SHADER_WRITE },
            { rayguard_stats_.deviceBuffer, COMPUTE_SHADER_WRITE },
        }, TRANSFER_COMPUTE_SHADER_READ_WRITE);
    }

    uint32_t out_stats[4] = {0u, 0u, 0u, 0u};
    downloadDeviceSlice(rayguard_stats_.deviceBuffer, 0, out_stats, sizeof(out_stats));
    stats.proposed = out_stats[0];
    stats.deduped = out_stats[0];
    stats.skipped_protected = out_stats[1];
    stats.applied = out_stats[2];
    return stats;
}

void VulkanGSTrainer::retract_group_sparse(
    VulkanGSPipelineBuffers& buffers,
    int32_t group_id
) {
    set_group_state(buffers, group_id, 3u);
    if (buffers.num_splats == 0)
        return;

    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);

    DEVICE_GUARD;
    const size_t kGroupSize = 256;
    Uniform32_t uniforms[2];
    uniforms[0].u = static_cast<uint32_t>(buffers.num_splats);
    uniforms[1].u = static_cast<uint32_t>(buffers.group_state.deviceSize());

    bufferMemoryBarrier({
        { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.group_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.splat_state.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
    executeCompute(
        {{buffers.num_splats, kGroupSize}},
        &uniforms, 2 * sizeof(Uniform32_t),
        pipeline_mcmc.mask_retracted_group,
        {
            buffers.group_ids.deviceBuffer,
            buffers.group_state.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
            buffers.splat_state.deviceBuffer,
        }
    );
    bufferMemoryBarrier({
        { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
}

void VulkanGSTrainer::clamp_scales(
    VulkanGSPipelineBuffers& buffers,
    float max_scale,
    float tangent_cap
) {
    if (buffers.num_splats == 0)
        return;
    ensureGroupBuffersOnDevice(buffers, buffers.num_splats);

    DEVICE_GUARD;
    Uniform32_t uniforms[3];
    uniforms[0].u = static_cast<uint32_t>(buffers.num_splats);
    uniforms[1].f = max_scale;
    uniforms[2].f = tangent_cap;

    bufferMemoryBarrier({
        { buffers.group_ids.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
    executeCompute(
        {{buffers.num_splats, 256}},
        &uniforms, sizeof(uniforms),
        pipeline_mcmc.clamp_scales,
        {
            buffers.group_ids.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
        }
    );
    bufferMemoryBarrier({
        { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
}

void VulkanGSTrainer::update_group_sparse(
    VulkanGSPipelineBuffers& buffers,
    int32_t group_id,
    const float* xyz,
    const float* scales,
    const float* quats,
    size_t count
) {
    std::vector<uint32_t> rows;
    const size_t n_splats = std::min(buffers.num_splats, splat_group_ids.size());
    for (size_t i = 0; i < n_splats; ++i) {
        if (splat_group_ids[i] == group_id)
            rows.push_back(static_cast<uint32_t>(i));
    }
    if (rows.size() != count)
        throw std::invalid_argument("update_group_sparse: group " + std::to_string(group_id) + " has " +
            std::to_string(rows.size()) + " splats, got " + std::to_string(count) + " rows");
    if (count == 0)
        return;

    std::vector<float> values(10 * count);
    for (size_t k = 0; k < count; ++k) {
        std::memcpy(&values[10 * k + 0], xyz + 3 * k, 3 * sizeof(float));
        std::memcpy(&values[10 * k + 3], scales + 3 * k, 3 * sizeof(float));
        std::memcpy(&values[10 * k + 6], quats + 4 * k, 4 * sizeof(float));
    }
    resizeDeviceBuffer(group_op_rows, count);
    resizeDeviceBuffer(group_op_vals, 10 * count);
    uploadDeviceSlice(group_op_rows.deviceBuffer, 0, rows.data(), count * sizeof(uint32_t));
    uploadDeviceSlice(group_op_vals.deviceBuffer, 0, values.data(), values.size() * sizeof(float));

    DEVICE_GUARD;
    Uniform32_t uniforms[1];
    uniforms[0].u = static_cast<uint32_t>(count);
    bufferMemoryBarrier({
        { group_op_rows.deviceBuffer, TRANSFER_WRITE },
        { group_op_vals.deviceBuffer, TRANSFER_WRITE },
        { buffers.xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.g_xyz_ws.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.g_rotations.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
        { buffers.g_scales_opacs.deviceBuffer, TRANSFER_COMPUTE_SHADER_READ_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
    executeCompute(
        {{count, 64}},
        &uniforms, sizeof(uniforms),
        pipeline_mcmc.update_group_rows,
        {
            group_op_rows.deviceBuffer,
            group_op_vals.deviceBuffer,
            buffers.xyz_ws.deviceBuffer,
            buffers.rotations.deviceBuffer,
            buffers.scales_opacs.deviceBuffer,
            buffers.g_xyz_ws.deviceBuffer,
            buffers.g_rotations.deviceBuffer,
            buffers.g_scales_opacs.deviceBuffer,
        }
    );
    bufferMemoryBarrier({
        { buffers.xyz_ws.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.rotations.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.g_xyz_ws.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.g_rotations.deviceBuffer, COMPUTE_SHADER_WRITE },
        { buffers.g_scales_opacs.deviceBuffer, COMPUTE_SHADER_WRITE },
    }, COMPUTE_SHADER_READ_WRITE);
}

std::vector<int32_t> VulkanGSTrainer::compact_by_keep_indices(
    VulkanGSPipelineBuffers& buffers,
    const std::vector<uint32_t>& keep, bool publish_generation
) {
    const size_t old_n = buffers.num_splats;
    requireAlignedParamMasks(old_n);
    const size_t new_n = keep.size();
    std::vector<int32_t> index_map(old_n, -1);
    bool is_identity = (new_n == old_n);
    for (size_t k = 0; k < new_n; ++k) {
        const uint32_t src = keep[k];
        if (src >= old_n) {
            throw std::out_of_range("compact_by_keep_indices: keep index out of range");
        }
        index_map[src] = static_cast<int32_t>(k);
        if (is_identity && src != static_cast<uint32_t>(k)) {
            is_identity = false;
        }
    }
    if (is_identity)
        return index_map;
    if (new_n == 0)
        throw std::invalid_argument("compact_by_keep_indices: cannot compact down to 0 splats");
    if (num_anchored_splats > 0)
        throw std::invalid_argument("compact_by_keep_indices: not supported with an anchored-splat snapshot");

    // Capture explicit active-index dispatch state before bumpMapGeneration() invalidates it.
    const bool had_active_dispatch =
        use_active_index_dispatch_ &&
        !use_ago_indirect_dispatch_ &&
        (active_set_generation_ == map_generation_);
    std::vector<uint32_t> old_active_indices;
    if (had_active_dispatch) {
        old_active_indices = get_active_indices_host();
    }

    std::vector<uint32_t> kept_masks;
    if (has_per_gaussian_param_masks()) {
        kept_masks.reserve(new_n);
        for (const uint32_t row : keep)
            kept_masks.push_back(per_gaussian_param_masks_host_[row]);
        invalidateParamMaskAlignment();
    }
    ensureGroupBuffersOnDevice(buffers, old_n);
    resizeDeviceBuffer(group_op_rows, new_n);
    uploadDeviceSlice(group_op_rows.deviceBuffer, 0, keep.data(), new_n * sizeof(uint32_t));

    // (buffer, 32-bit words per splat, SH block layout) of every per-splat buffer
    const std::vector<std::tuple<_VulkanBuffer*, uint32_t, bool>> targets = {
        {&buffers.sh_coeffs.deviceBuffer, 0, true}, {&buffers.g_sh_coeffs_1.deviceBuffer, 0, true},
        {&buffers.g_sh_coeffs_2.deviceBuffer, 0, true}, {&buffers.xyz_ws.deviceBuffer, 3, false},
        {&buffers.rotations.deviceBuffer, 4, false}, {&buffers.scales_opacs.deviceBuffer, 4, false},
        {&buffers.group_ids.deviceBuffer, 1, false}, {&buffers.splat_state.deviceBuffer, 1, false},
        {&buffers.splat_cell_ids.deviceBuffer, 1, false},
        {&buffers.splat_anchor.deviceBuffer, 8, false}, {&buffers.g_xyz_ws.deviceBuffer, 6, false},
        {&buffers.g_rotations.deviceBuffer, 8, false}, {&buffers.g_scales_opacs.deviceBuffer, 8, false},
        {&buffers.default_grad.deviceBuffer, 2, false}, {&buffers.default_radii.deviceBuffer, 1, false},
        {&ago_telemetry_buf_.deviceBuffer, 8, false}, {&ago_contrib_step_buf_.deviceBuffer, 1, false},
        {&ago_abs_grad_step_buf_.deviceBuffer, 1, false},
        {&buffers.prov_vis_counts.deviceBuffer, 1, false},
        {&buffers.prov_opt_counts.deviceBuffer, 1, false},
    };
    auto new_bytes_of = [&](uint32_t words, bool sh) {
        return sh ? _CEIL_ROUND(new_n, SH_REORDER_SIZE) * 12 * 4 * sizeof(float) : new_n * words * sizeof(uint32_t);
    };
    size_t scratch_bytes = 0;
    for (auto& [db, words, sh] : targets) {
        if (db->buffer != VK_NULL_HANDLE && new_bytes_of(words, sh) <= db->size)
            scratch_bytes = std::max(scratch_bytes, (size_t)db->size);
    }
    resizeDeviceBuffer(compact_scratch, _CEIL_DIV(scratch_bytes, sizeof(uint32_t)));

    {
        DEVICE_GUARD;
        // per buffer: copy the old contents to the scratch buffer, then gather the survivors back in place
        for (auto& [db, words, sh] : targets) {
            const size_t new_bytes = new_bytes_of(words, sh);
            if (db->buffer == VK_NULL_HANDLE || new_bytes > db->size)
                continue;  // never sized for all splats (e.g. unused densification statistics)
            const size_t padded = _CEIL_ROUND(new_n, SH_REORDER_SIZE);
            bufferMemoryBarrier({
                { *db, TRANSFER_COMPUTE_SHADER_READ_WRITE },
                { compact_scratch.deviceBuffer, COMPUTE_SHADER_READ },
                { group_op_rows.deviceBuffer, TRANSFER_WRITE },
            }, TRANSFER_READ_WRITE);
            copyFromDeviceToDevice(*db, compact_scratch.deviceBuffer);
            bufferMemoryBarrier({
                { compact_scratch.deviceBuffer, TRANSFER_WRITE },
                { *db, TRANSFER_READ },
                { group_op_rows.deviceBuffer, TRANSFER_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
            Uniform32_t uniforms[2];
            uniforms[0].u = static_cast<uint32_t>(new_n);
            uniforms[1].u = sh ? static_cast<uint32_t>(padded) : words;
            executeCompute(
                {{sh ? padded * 12 : new_n * words, 256}},
                &uniforms, sizeof(uniforms),
                sh ? pipeline_mcmc.compact_gather_sh : pipeline_mcmc.compact_gather,
                { group_op_rows.deviceBuffer, compact_scratch.deviceBuffer, *db }
            );
            db->size = new_bytes;  // logical size follows the splat count; growth later zero-fills
        }
        barrierAllGaussParams(buffers);
        bufferMemoryBarrier({{ buffers.group_ids.deviceBuffer, COMPUTE_SHADER_WRITE }}, COMPUTE_SHADER_READ);
    }

    auto remap = [&](std::vector<int32_t>& v) {
        if (v.empty())
            return;
        v.resize(old_n, -1);
        std::vector<int32_t> out(new_n);
        for (size_t k = 0; k < new_n; ++k)
            out[k] = v[keep[k]];
        v = std::move(out);
    };
    remap(splat_group_ids);
    remap(splat_entity_ids);
    if (!splat_uids.empty()) {
        if (splat_uids.size() < old_n) {
            size_t old_sz = splat_uids.size();
            splat_uids.resize(old_n);
            for (size_t k = old_sz; k < old_n; ++k)
                splat_uids[k] = next_splat_uid_++;
        }
        std::vector<uint64_t> out_uid(new_n);
        for (size_t k = 0; k < new_n; ++k)
            out_uid[k] = splat_uids[keep[k]];
        splat_uids = std::move(out_uid);
    }
    if (use_local_cell_credits_)
        remap(splat_cell_ids);
    if (!splat_states.empty()) {
        splat_states.resize(old_n, 0xFFFFFFFFu);
        std::vector<uint32_t> out_st(new_n);
        for (size_t k = 0; k < new_n; ++k)
            out_st[k] = splat_states[keep[k]];
        splat_states = std::move(out_st);
    }
    if (!splat_anchors_host.empty()) {
        splat_anchors_host.resize(8 * old_n, 0.0f);
        std::vector<float> out_anc(8 * new_n, 0.0f);
        for (size_t k = 0; k < new_n; ++k)
            std::memcpy(&out_anc[8 * k], &splat_anchors_host[8 * keep[k]], 8 * sizeof(float));
        splat_anchors_host = std::move(out_anc);
    }
    if (!kept_masks.empty()) {
        per_gaussian_param_masks_host_ = std::move(kept_masks);
        commitParamMasks();
    }
    buffers.num_splats = new_n;
    if (publish_generation)
        bumpMapGeneration();
    else
        invalidateActiveIndexDispatch();

    if (had_active_dispatch && publish_generation) {
        std::vector<uint32_t> remapped_active;
        remapped_active.reserve(old_active_indices.size());
        for (uint32_t old_idx : old_active_indices) {
            if (old_idx < old_n) {
                const int32_t new_idx = index_map[old_idx];
                if (new_idx >= 0) {
                    remapped_active.push_back(static_cast<uint32_t>(new_idx));
                }
            }
        }
        set_active_indices_gpu(remapped_active, new_n);
    }
    return index_map;
}

std::vector<int32_t> VulkanGSTrainer::compact_retracted(VulkanGSPipelineBuffers& buffers) {
    const size_t old_n = buffers.num_splats;
    std::vector<uint32_t> keep;
    keep.reserve(old_n);
    for (size_t i = 0; i < old_n; ++i) {
        const int32_t gid = i < splat_group_ids.size() ? splat_group_ids[i] : -1;
        const uint32_t st = i < splat_states.size() ? splat_states[i] : 0xFFFFFFFFu;
        const bool retracted = (gid >= 0 && (size_t)gid < buffers.group_state.size() && buffers.group_state[gid] == 3u) || (st == 4u);
        if (!retracted) {
            keep.push_back(static_cast<uint32_t>(i));
        }
    }
    if (keep.empty() && old_n > 0)
        throw std::invalid_argument("compact_retracted: every splat is retracted");
    return compact_by_keep_indices(buffers, keep);
}

VulkanGSTrainer::RemoveUidsResult VulkanGSTrainer::remove_uids(
    VulkanGSPipelineBuffers& buffers,
    const std::vector<uint64_t>& uids_to_remove,
    size_t protected_prefix_count
) {
    const size_t old_n = buffers.num_splats;
    RemoveUidsResult result{};
    result.surviving_count = old_n;
    result.new_map_generation = map_generation_;
    if (uids_to_remove.empty() || old_n == 0u || splat_uids.empty()) {
        return result;
    }

    std::unordered_set<uint64_t> remove_set(uids_to_remove.begin(), uids_to_remove.end());
    const size_t prot_limit = std::min(protected_prefix_count, old_n);
    std::vector<uint32_t> keep;
    keep.reserve(old_n);
    for (size_t i = 0; i < old_n; ++i) {
        const bool matched = (i < splat_uids.size()) && (remove_set.find(splat_uids[i]) != remove_set.end());
        if (matched) {
            if (i < prot_limit) {
                ++result.rejected_protected_count;
                keep.push_back(static_cast<uint32_t>(i));
            } else {
                result.reclaimed_uids.push_back(splat_uids[i]);
            }
        } else {
            keep.push_back(static_cast<uint32_t>(i));
        }
    }

    if (result.reclaimed_uids.empty()) {
        return result;
    }
    if (keep.empty()) {
        throw std::invalid_argument("remove_uids: cannot compact down to 0 splats");
    }

    compact_by_keep_indices(buffers, keep);
    result.reclaimed_count = result.reclaimed_uids.size();
    result.surviving_count = buffers.num_splats;
    result.new_map_generation = map_generation_;
    return result;
}

std::vector<VulkanGSTrainer::GeometryPermission> VulkanGSTrainer::read_checked_geometry_permissions(
    const VulkanGSPipelineBuffers& buffers, const uint64_t* uids, size_t count, bool allow_implicit_masks
) {
    settled_optimizer_cursor();
    const size_t n = buffers.num_splats;
    if (!uids || !count || count > n || splat_uids.size() != n || splat_group_ids.size() != n)
        throw std::invalid_argument("Geometry permission read requires complete live UID and group tables");
    const bool implicit_masks = allow_implicit_masks && per_gaussian_param_mask_count_ == 0;
    if (!implicit_masks && per_gaussian_param_mask_count_ != n)
        throw std::invalid_argument("Geometry permission read requires concrete resident parameter masks");

    std::vector<size_t> rows(count, SIZE_MAX);
    if (std::is_sorted(splat_uids.begin(), splat_uids.end())) {
        std::unordered_set<uint64_t> seen;
        seen.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!uids[i] || !seen.insert(uids[i]).second)
                throw std::invalid_argument("Geometry permission UIDs must be unique and nonzero");
            const auto it = std::lower_bound(splat_uids.begin(), splat_uids.end(), uids[i]);
            if (it == splat_uids.end() || *it != uids[i])
                continue;
            const size_t row = static_cast<size_t>(it - splat_uids.begin());
            if (row + 1u < n && splat_uids[row + 1u] == uids[i])
                throw std::logic_error("Duplicate live geometry permission UID");
            rows[i] = row;
        }
    } else {
        std::unordered_map<uint64_t, size_t> targets;
        targets.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!uids[i] || !targets.emplace(uids[i], i).second)
                throw std::invalid_argument("Geometry permission UIDs must be unique and nonzero");
        }
        for (size_t row = 0; row < n; ++row) {
            const auto requested = targets.find(splat_uids[row]);
            if (requested == targets.end())
                continue;
            auto& dst = rows[requested->second];
            if (dst != SIZE_MAX)
                throw std::logic_error("Duplicate live geometry permission UID");
            dst = row;
        }
    }
    for (const size_t row : rows) {
        if (row == SIZE_MAX || splat_group_ids[row] < 0)
            throw std::invalid_argument("Geometry permission UID must identify a resident grouped row");
    }

    std::vector<GeometryPermission> permissions(count);
    auto transfer = begin_shadow_transfer();
    const auto command = transfer->command_buffer();
    const size_t bytes = count * sizeof(GeometryPermission);
    const auto staging = transfer->allocate_readback(bytes);
    const auto copy_word = [&](const DeviceBuffer& src, size_t word, size_t byte_offset) {
        if (src.buffer == VK_NULL_HANDLE || word >= src.size / sizeof(uint32_t))
            throw std::invalid_argument("Geometry permission buffer does not cover the requested UID");
        const VkBufferCopy copy{word * sizeof(uint32_t), byte_offset, sizeof(uint32_t)};
        vkCmdCopyBuffer(command, src.buffer, staging, 1, &copy);
    };
    for (size_t i = 0; i < count; ++i) {
        const size_t row = rows[i];
        const size_t offset = i * sizeof(GeometryPermission);
        copy_word(buffers.group_ids.deviceBuffer, row, offset + offsetof(GeometryPermission, group_id));
        copy_word(buffers.group_state.deviceBuffer, static_cast<size_t>(splat_group_ids[row]),
                  offset + offsetof(GeometryPermission, group_state));
        copy_word(buffers.splat_state.deviceBuffer, row, offset + offsetof(GeometryPermission, splat_state));
        if (!implicit_masks)
            copy_word(per_gaussian_param_masks_buf_.deviceBuffer, row, offset + offsetof(GeometryPermission, param_mask));
        if (row < buffers.splat_anchor.deviceSize() / 8) {
            copy_word(buffers.splat_anchor.deviceBuffer, 8 * row + 3,
                      offset + offsetof(GeometryPermission, depth_anchor_weight));
            copy_word(buffers.splat_anchor.deviceBuffer, 8 * row + 7,
                      offset + offsetof(GeometryPermission, plane_anchor_weight));
        }
    }
    const VkResult result = transfer->submit_and_wait();
    if (result != VK_SUCCESS) {
        if (transfer->submission_unconfirmed())
            throw std::runtime_error("Geometry permission readback unconfirmed; device quarantined");
        throw std::runtime_error("Geometry permission readback command recording failed");
    }
    transfer->read_staging(permissions.data(), bytes);
    for (size_t i = 0; i < count; ++i) {
        if (permissions[i].group_id != splat_group_ids[rows[i]])
            throw std::logic_error("Resident geometry permission group disagrees with live UID membership");
        if (implicit_masks)
            permissions[i].param_mask = TrainerConfig::PG_PARAM_ALL;
        if (rows[i] >= buffers.splat_anchor.deviceSize() / 8) {
            permissions[i].depth_anchor_weight = 0.0f;
            permissions[i].plane_anchor_weight = 0.0f;
        }
    }
    return permissions;
}

void VulkanGSTrainer::apply_gaussian_transaction(
    VulkanGSPipelineBuffers& buffers, uint64_t generation,
    const uint64_t* retract_uids, size_t n_retract,
    const GaussianRows& updates, const GaussianRows& inserts,
    const uint64_t* tentative_uids, size_t n_tentative,
    const uint64_t* verified_uids, size_t n_verified,
    const std::function<void(uint64_t, size_t)>& before_publish,
    TransactionFault fault,
    const CheckedGeometryRows* geometry
) {
    require_live_device();
    if (generation != map_generation_)
        throw std::invalid_argument("Stale native map generation");
    const size_t old_n = buffers.num_splats;
    const bool changes_rows = n_retract || updates.count || inserts.count;
    if (!geometry && !changes_rows && !n_tentative && !n_verified) {
        before_publish(generation, old_n);
        return;
    }
    if (device == VK_NULL_HANDLE)
        throw std::logic_error("Native Gaussian transaction requires an initialized pipeline");
    if (num_anchored_splats || ago_gpu_evicted_ || gateActive())
        throw std::logic_error("Native Gaussian transaction requires a resident map without an anchored snapshot or active gate");
    if (changes_rows && (has_per_gaussian_param_masks() || use_active_index_dispatch_ || use_ago_indirect_dispatch_))
        throw std::invalid_argument("Full-row transaction does not support a map with row-indexed permissions or dispatch");
    if (geometry && (changes_rows || n_tentative || n_verified || !geometry->count || !generation))
        throw std::invalid_argument("Checked geometry requires an explicit, nonempty geometry-only transaction");
    if (splat_uids.size() != old_n)
        throw std::logic_error("Native Gaussian transaction requires complete live UIDs");
    constexpr size_t max_shader_rows = UINT32_MAX / 48;
    if (n_retract > old_n)
        throw std::invalid_argument("Too many native Gaussian retractions");
    const size_t n_survivors = old_n - n_retract;
    if (n_survivors > max_shader_rows || updates.count > n_survivors ||
        inserts.count > max_shader_rows - n_survivors || generation == UINT64_MAX ||
        (geometry && geometry->count > old_n))
        throw std::invalid_argument("Invalid native Gaussian transaction size");

    std::unordered_map<uint64_t, size_t> live_rows;
    live_rows.reserve(old_n);
    for (size_t row = 0; row < old_n; ++row) {
        if (splat_uids[row] == 0 || !live_rows.emplace(splat_uids[row], row).second)
            throw std::logic_error("Live native UIDs must be unique and nonzero");
    }
    constexpr size_t missing = SIZE_MAX;
    std::vector<bool> removed(old_n, false);
    std::vector<size_t> updated(old_n, missing);
    const auto lookup = [&](uint64_t uid) {
        auto it = live_rows.find(uid);
        if (it == live_rows.end())
            throw std::invalid_argument("Native edit UID is not live");
        return it->second;
    };
    for (size_t i = 0; i < n_retract; ++i) {
        const size_t row = lookup(retract_uids[i]);
        if (removed[row])
            throw std::invalid_argument("Duplicate native retraction UID");
        removed[row] = true;
    }
    for (size_t i = 0; i < updates.count; ++i) {
        const size_t row = lookup(updates.uids[i]);
        if (removed[row] || updated[row] != missing)
            throw std::invalid_argument("Duplicate native edit UID");
        updated[row] = i;
    }
    if (geometry) {
        if (geometry->optimizer_cursor != settled_optimizer_cursor())
            throw std::invalid_argument("Stale optimizer cursor for checked geometry");
        if (use_ago_indirect_dispatch_)
            throw std::invalid_argument("Checked geometry requires settled non-indirect dispatch");
        const auto permissions = read_checked_geometry_permissions(buffers, geometry->uids, geometry->count);
        // PREDICTED_UNOBSERVED may carry representation bits only. Legacy or observed rows,
        // frozen-invisible flags, protected groups and physical anchors cannot be reanchored.
        constexpr uint32_t representation_bits = 0x00030000u;
        constexpr uint32_t known_param_bits = 63u;
        constexpr uint32_t geometry_writes = 1u | 4u; // PG_MASK_POS | PG_MASK_ROT
        for (size_t i = 0; i < geometry->count; ++i) {
            const auto& permission = permissions[i];
            if (permission.group_id != geometry->groups[i] || permission.group_state > 1u ||
                permission.splat_state != geometry->states[i] || (permission.splat_state & ~representation_bits) ||
                permission.param_mask != geometry->masks[i] || (permission.param_mask & ~known_param_bits) ||
                (permission.param_mask & geometry_writes) != geometry_writes ||
                permission.depth_anchor_weight != 0.0f || permission.plane_anchor_weight != 0.0f)
                throw std::invalid_argument("Checked geometry UID is stale, observed or protected");
            updated[lookup(geometry->uids[i])] = i;
        }
    }
    // Native evidence states match utils.slang. The foreground owns physical admission.
    constexpr uint32_t predicted_unobserved = 0u;
    constexpr uint32_t metric_verified = 3u;
    std::vector<bool> verify(old_n, false);
    for (size_t i = 0; i < n_verified; ++i) {
        const size_t row = lookup(verified_uids[i]);
        if (removed[row] || updated[row] != missing || verify[row] ||
            row >= splat_states.size() || splat_states[row] != predicted_unobserved)
            throw std::invalid_argument("Verification requires a live untouched tentative UID");
        verify[row] = true;
    }
    auto next_uid = next_splat_uid_;
    std::unordered_set<uint64_t> input_uids;
    for (size_t i = 0; i < inserts.count; ++i) {
        const auto uid = inserts.uids[i];
        if (uid < next_splat_uid_ || uid == UINT64_MAX || live_rows.count(uid) ||
            !input_uids.insert(uid).second)
            throw std::invalid_argument("New native UID must be fresh and unique");
        next_uid = std::max(next_uid, uid + 1);
    }

    std::unordered_set<uint64_t> tentative;
    for (size_t i = 0; i < n_tentative; ++i)
        if (!input_uids.count(tentative_uids[i]) || !tentative.insert(tentative_uids[i]).second)
            throw std::invalid_argument("Tentative UID must identify one insertion");

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical_device, &properties);
    const size_t maximum_bytes = properties.limits.maxStorageBufferRange;
    const size_t new_n = n_survivors + inserts.count;
    const size_t sh_words = _CEIL_ROUND(new_n, SH_REORDER_SIZE) * 48;
    if (sh_words > maximum_bytes / sizeof(float))
        throw std::invalid_argument("Native Gaussian transaction exceeds the device storage buffer range");

    std::vector<size_t> old_rows;
    std::vector<uint64_t> uids;
    std::vector<int32_t> groups, entities, cells;
    std::vector<uint32_t> states;
    std::vector<float> anchors;
    std::vector<uint32_t> group_state(buffers.group_state.begin(), buffers.group_state.end());
    old_rows.reserve(new_n);
    uids.reserve(new_n);
    groups.reserve(new_n);
    states.reserve(new_n);
    if (!splat_entity_ids.empty())
        entities.reserve(new_n);
    if (use_local_cell_credits_)
        cells.reserve(new_n);
    if (!splat_anchors_host.empty())
        anchors.reserve(8 * new_n);

    const auto get = [](const auto& values, size_t i, auto fallback) {
        return i < values.size() ? values[i] : fallback;
    };
    const auto group_permission = [&](int32_t gid) {
        return gid < 0 ? 0u : get(group_state, static_cast<size_t>(gid), 0u);
    };
    for (size_t src = 0; src < old_n; ++src) {
        if (removed[src])
            continue;
        if (geometry) {
            old_rows.push_back(src);
            continue;
        }
        const auto edit = updated[src];
        const int32_t old_group = get(splat_group_ids, src, int32_t(-1));
        const int32_t group = edit == missing ? old_group : updates.groups[edit];
        const uint32_t state = get(splat_states, src, uint32_t(UINT32_MAX));
        if (edit != missing && (group_permission(old_group) != 0u || group_permission(group) != 0u ||
                                (state != UINT32_MAX && state != 2u && state != metric_verified && state != 5u)))
            throw std::invalid_argument("Native Gaussian update would bypass an existing permission");
        if (verify[src] && group_permission(old_group) != 0u)
            throw std::invalid_argument("Verification cannot override a group permission");
        old_rows.push_back(src);
        uids.push_back(splat_uids[src]);
        groups.push_back(group);
        states.push_back(verify[src] ? metric_verified : state);
        if (!splat_entity_ids.empty())
            entities.push_back(get(splat_entity_ids, src, int32_t(-1)));
        if (use_local_cell_credits_)
            cells.push_back(get(splat_cell_ids, src, int32_t(-1)));
        if (!splat_anchors_host.empty())
            for (size_t k = 0; k < 8; ++k)
                anchors.push_back(get(splat_anchors_host, 8 * src + k, 0.0f));
    }
    for (size_t i = 0; i < inserts.count; ++i) {
        const int32_t group = inserts.groups[i];
        if (group_permission(group) != 0u)
            throw std::invalid_argument("Native Gaussian insertion requests a non-active group permission");
        old_rows.push_back(missing);
        uids.push_back(inserts.uids[i]);
        groups.push_back(group);
        states.push_back(tentative.count(inserts.uids[i]) ? predicted_unobserved : UINT32_MAX);
        if (!splat_entity_ids.empty())
            entities.push_back(-1);
        if (use_local_cell_credits_)
            cells.push_back(-1);
        if (!splat_anchors_host.empty())
            anchors.insert(anchors.end(), 8, 0.0f);
    }
    const auto max_group = std::max_element(groups.begin(), groups.end());
    const size_t required_groups = max_group == groups.end() || *max_group < 0 ? 1 : size_t(*max_group) + 1;
    if (required_groups > maximum_bytes / sizeof(uint32_t))
        throw std::invalid_argument("Native Gaussian group exceeds the device storage buffer range");
    group_state.resize(std::max(group_state.size(), required_groups), 0u);

    struct Destination {
        DeviceBuffer& live;
        size_t slot;
        std::vector<VkBufferCopy> uploads;
    };
    auto transfer = begin_shadow_transfer();
    const auto command = transfer->command_buffer();
    std::vector<Destination> destinations;
    std::vector<uint32_t> staging;
    const auto add_copy = [](std::vector<VkBufferCopy>& copies, size_t src, size_t dst, size_t words) {
        constexpr size_t word_bytes = sizeof(uint32_t);
        const VkBufferCopy next{src * word_bytes, dst * word_bytes, words * word_bytes};
        if (!copies.empty() &&
            copies.back().srcOffset + copies.back().size == next.srcOffset &&
            copies.back().dstOffset + copies.back().size == next.dstOffset)
            copies.back().size += next.size;
        else
            copies.push_back(next);
    };
    const auto stage_copy = [&](Destination& dst, const void* data, size_t words, size_t offset) {
        const size_t start = staging.size();
        staging.resize(start + words);
        std::memcpy(staging.data() + start, data, words * sizeof(uint32_t));
        add_copy(dst.uploads, start, offset, words);
    };
    const auto target = [&](DeviceBuffer& live, size_t words) -> Destination& {
        const size_t slot = transfer->allocate_device(words * sizeof(uint32_t), geometry ? live.allocSize : 0);
        const auto& shadow = transfer->device_buffer(slot);
        // Clear new Adam/telemetry/densification rows and the unused lanes of packed SH.
        vkCmdFillBuffer(command, shadow.buffer, 0, shadow.allocSize, 0u);
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = shadow.buffer;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
        return destinations.emplace_back(Destination{live, slot, {}});
    };
    const auto write_attributes = [&](DeviceBuffer& live, size_t width, bool packed_sh,
                                      const auto& value, bool parameters) {
        const size_t live_words = live.size / sizeof(uint32_t);
        const size_t row_words = packed_sh ? sh_words : new_n * width;
        auto& dst = target(live, geometry ? live_words : row_words);
        const size_t bands = packed_sh ? 12 : 1;
        const size_t chunk = width / bands;
        const auto offset = [&](size_t row, size_t band) {
            if (!packed_sh)
                return width * row;
            constexpr size_t block = SH_REORDER_SIZE;
            return ((row / block * 12 + band) * block + row % block) * 4;
        };
        std::vector<VkBufferCopy> copies;
        const auto row_block = packed_sh ? size_t(SH_REORDER_SIZE) : std::max(size_t(1), new_n);
        for (size_t base = 0; base < new_n; base += row_block) {
            for (size_t band = 0; band < bands; ++band) {
                for (size_t row = base; row < std::min(base + row_block, new_n); ++row) {
                    const size_t old = old_rows[row];
                    const size_t edit = old == missing ? missing : updated[old];
                    const size_t dest_offset = offset(row, band);
                    if (old != missing && edit == missing) {
                        const size_t source = offset(old, band);
                        if (live.buffer != VK_NULL_HANDLE && (source + chunk) * sizeof(uint32_t) <= live.size)
                            add_copy(copies, source, dest_offset, chunk);
                        else if (parameters)
                            throw std::logic_error("Incomplete live Gaussian parameter buffer");
                    } else if (parameters) {
                        const size_t row_in_edit = old == missing ? row - (new_n - inserts.count) : edit;
                        value(old == missing ? inserts : updates, row_in_edit, band, [&](const float* data) {
                            stage_copy(dst, data, chunk, dest_offset);
                        });
                    }
                }
            }
        }
        if (geometry && live_words > row_words)
            add_copy(copies, row_words, row_words, live_words - row_words);
        if (!copies.empty())
            vkCmdCopyBuffer(command, live.buffer, transfer->device_buffer(dst.slot).buffer,
                            static_cast<uint32_t>(copies.size()), copies.data());
    };

    if (geometry) {
        const auto edit_geometry = [&](DeviceBuffer& parameter, DeviceBuffer& moments, size_t width, const float* values) {
            if (parameter.buffer == VK_NULL_HANDLE || parameter.size < new_n * width * sizeof(float) ||
                moments.buffer == VK_NULL_HANDLE || moments.size < 2 * new_n * width * sizeof(float))
                throw std::logic_error("Checked geometry requires complete settled geometry and optimizer buffers");
            write_attributes(parameter, width, false,
                [&](const GaussianRows&, size_t i, size_t, const auto& write) { write(values + width * i); }, true);
            write_attributes(moments, 2 * width, false, [](const auto&, size_t, size_t, const auto&) {}, false);
        };
        edit_geometry(buffers.xyz_ws.deviceBuffer, buffers.g_xyz_ws.deviceBuffer, 3, geometry->xyz);
        edit_geometry(buffers.rotations.deviceBuffer, buffers.g_rotations.deviceBuffer, 4, geometry->rotation);
    } else if (changes_rows) {
        write_attributes(buffers.xyz_ws.deviceBuffer, 3, false,
            [](const GaussianRows& rows, size_t i, size_t, const auto& write) { write(rows.xyz + 3 * i); }, true);
        write_attributes(buffers.rotations.deviceBuffer, 4, false,
            [](const GaussianRows& rows, size_t i, size_t, const auto& write) { write(rows.rotation + 4 * i); }, true);
        write_attributes(buffers.scales_opacs.deviceBuffer, 4, false,
            [](const GaussianRows& rows, size_t i, size_t, const auto& write) {
                const float value[]{rows.scale[3 * i], rows.scale[3 * i + 1], rows.scale[3 * i + 2], rows.opacity[i]};
                write(value);
            }, true);
        write_attributes(buffers.sh_coeffs.deviceBuffer, 48, true,
            [](const GaussianRows& rows, size_t i, size_t band, const auto& write) { write(rows.sh + 48 * i + 4 * band); }, true);

        const auto zero_changed = [&](DeviceBuffer& live, size_t width, bool packed_sh = false) {
            write_attributes(live, width, packed_sh, [](const auto&, size_t, size_t, const auto&) {}, false);
        };
        zero_changed(buffers.g_xyz_ws.deviceBuffer, 6);
        zero_changed(buffers.g_rotations.deviceBuffer, 8);
        zero_changed(buffers.g_scales_opacs.deviceBuffer, 8);
        zero_changed(buffers.g_sh_coeffs_1.deviceBuffer, 48, true);
        zero_changed(buffers.g_sh_coeffs_2.deviceBuffer, 48, true);
        zero_changed(buffers.default_grad.deviceBuffer, 2);
        zero_changed(buffers.default_radii.deviceBuffer, 1);
        if (ago_telemetry_enabled_ || ago_telemetry_buf_.deviceBuffer.buffer != VK_NULL_HANDLE)
            zero_changed(ago_telemetry_buf_.deviceBuffer, 8);
    }

    const auto stage_vector = [&](DeviceBuffer& live, const auto& values) {
        auto& dst = target(live, values.size());
        if (!values.empty())
            stage_copy(dst, values.data(), values.size(), 0);
    };
    if (!geometry)
        stage_vector(buffers.splat_state.deviceBuffer, states);
    if (changes_rows) {
        stage_vector(buffers.group_ids.deviceBuffer, groups);
        stage_vector(buffers.group_state.deviceBuffer, group_state);
        if (use_local_cell_credits_)
            stage_vector(buffers.splat_cell_ids.deviceBuffer, cells);
        if (!splat_anchors_host.empty())
            stage_vector(buffers.splat_anchor.deviceBuffer, anchors);
    }

    if (!staging.empty()) {
        auto stage = transfer->upload_staging(staging.data(), staging.size() * sizeof(uint32_t));
        for (const auto& dst : destinations) {
            if (!dst.uploads.empty())
                vkCmdCopyBuffer(command, stage, transfer->device_buffer(dst.slot).buffer,
                                static_cast<uint32_t>(dst.uploads.size()), dst.uploads.data());
        }
    }
    if (fault == TransactionFault::BeforeSubmit)
        throw std::runtime_error("Injected Gaussian transaction failure before submission");
    const VkResult result = transfer->submit_and_wait(fault == TransactionFault::Unconfirmed);
    if (result != VK_SUCCESS) {
        if (transfer->submission_unconfirmed())
            throw std::runtime_error("Native Gaussian submission unconfirmed; device quarantined");
        throw std::runtime_error("Native Gaussian shadow command recording failed");
    }
    if (fault == TransactionFault::AfterFence)
        throw std::runtime_error("Injected Gaussian transaction failure after fence");
    for (const auto& dst : destinations) {
        if (!transfer->can_publish(dst.slot))
            throw std::logic_error("Invalid Gaussian shadow buffer at publication");
    }
    if (fault == TransactionFault::BeforePublication)
        throw std::runtime_error("Injected Gaussian transaction failure before publication");

    // Old GPU and host state remain live throughout the caller's paired host commit.
    // From callback return through publication, only non-allocating operations remain.
    before_publish(generation + 1, new_n);
    for (auto& dst : destinations)
        transfer->publish(dst.slot, dst.live);
    if (!geometry)
        splat_states.swap(states);
    if (changes_rows) {
        splat_uids.swap(uids);
        splat_group_ids.swap(groups);
        splat_entity_ids.swap(entities);
        splat_cell_ids.swap(cells);
        splat_anchors_host.swap(anchors);
        buffers.group_state.swap(group_state);
        buffers.num_splats = new_n;
        next_splat_uid_ = next_uid;
        splat_cell_ids_dirty_ = false;
    }
    invalidateAllComputeDescriptors();
    if (geometry) {
        // Explicit indices still describe the same rows and permissions.
        if (use_active_index_dispatch_ && active_set_generation_ == generation)
            active_set_generation_ = generation + 1;
        map_generation_ = generation + 1;
    } else {
        bumpMapGeneration();
    }
}

void VulkanGSTrainer::replace_gaussian_parameters(
    VulkanGSPipelineBuffers& buffers, const float* xyz, const float* rotations,
    const float* scales, const float* opacity, const float* sh, size_t mcmc_capacity
) {
    const size_t count = buffers.num_splats;
    buffers.xyz_ws.assign(xyz, xyz + 3 * count);
    buffers.rotations.assign(rotations, rotations + 4 * count);
    buffers.assignScalesOpacs(buffers.scales_opacs, count, scales, opacity);
    buffers.sh_coeffs.assign(sh, sh + 48 * count);
    buffers.reorderSH(buffers.sh_coeffs);

    if (mcmc_capacity != 0) {
        resizeDeviceBuffer(buffers.xyz_ws, 3 * mcmc_capacity);
        resizeDeviceBuffer(buffers.sh_coeffs, 48 * mcmc_capacity);
        resizeDeviceBuffer(buffers.rotations, 4 * mcmc_capacity);
        resizeDeviceBuffer(buffers.scales_opacs, 4 * mcmc_capacity);
    }
    copyToDevice(buffers.xyz_ws);
    copyToDevice(buffers.sh_coeffs);
    copyToDevice(buffers.rotations);
    copyToDevice(buffers.scales_opacs);
    bumpMapGeneration();
}

// Reserved-capacity append. The logical splat count (buffers.num_splats, uniforms, dispatch sizes) is
// separate from the allocated capacity of every per-splat buffer, which grows geometrically (x1.5) and is
// copied on device only when exceeded. All new-splat attributes go through one persistent host-visible
// staging buffer and one dedicated command buffer, submitted without a fence wait: queue order plus a
// trailing memory barrier serialize it before the next train step. Replaced buffers are retired and freed
// once the append fence has signalled. The SH block layout is written in place (no tail readback).
size_t VulkanGSTrainer::append_splats_preserving_optimizer(
    VulkanGSPipelineBuffers& buffers,
    const float* new_xyz_norm,
    const float* new_sh_coeffs,
    const float* new_rotations,
    const float* new_scales,
    const float* new_opacities,
    const int32_t* new_group_ids,
    size_t n_add,
    const uint32_t* new_splat_states,
    const uint32_t* new_param_masks
) {
    HOST_GUARD;
    if (n_add == 0)
        return buffers.num_splats;

    auto& counters = PerfTimer::work_counters;
    const uint64_t fence_waits_before = counters.fence_waits_total;

    const size_t old_n = buffers.num_splats;
    const size_t new_n = old_n + n_add;
    requireAlignedParamMasks(old_n);
    const bool masks_active = has_per_gaussian_param_masks();
    const bool upload_masks = masks_active || new_param_masks != nullptr;
    const size_t mask_first = masks_active ? old_n : 0;
    const size_t mask_bytes = upload_masks ? (new_n - mask_first) * sizeof(uint32_t) : 0;
    if (upload_masks)
        per_gaussian_param_masks_host_.reserve(new_n);
    constexpr size_t kShVec4 = 12;  // 16 SH coefficients * 3 channels = 12 float4 per splat
    constexpr size_t R = SH_REORDER_SIZE;

    ensureGroupBuffersOnDevice(buffers, old_n);
    if (use_local_cell_credits_)
        ensureCellCreditBuffersOnDevice(buffers, old_n);

    std::vector<int32_t> add_gids(n_add, -1);
    if (new_group_ids != nullptr)
        std::memcpy(add_gids.data(), new_group_ids, n_add * sizeof(int32_t));
    int32_t max_gid = -1;
    for (int32_t g : add_gids)
        max_gid = std::max(max_gid, g);
    const size_t required_groups = (max_gid >= 0) ? (size_t)(max_gid + 1) : 1;

    // SH staging, in float4 units: one contiguous run per (reorder group, coefficient). The last group is
    // padded with zeros up to R so the unused lanes of the final block stay defined.
    const size_t g_first = old_n / R, g_last = (new_n - 1) / R;
    const size_t sh_vec4 = (R > 1 ? ((g_last - g_first + 1) * R - old_n % R) : n_add) * kShVec4;

    std::vector<uint32_t> add_sst(n_add, 0xFFFFFFFFu);
    if (new_splat_states != nullptr) {
        std::memcpy(add_sst.data(), new_splat_states, n_add * sizeof(uint32_t));
    } else if (!splat_states.empty()) {
        // Defer grouped splats (gid >= 0) to group_state (0xFFFFFFFFu = LEGACY_GROUP) so
        // NORMAL measured groups (e.g., NEW_RESIDUAL=3) are NEVER frozen as PREDICTED_UNOBSERVED (0u),
        // while IMAGINED groups (group_state==1) stay frozen until explicitly unlocked per-splat.
        for (size_t i = 0; i < n_add; ++i)
            add_sst[i] = (add_gids[i] >= 0) ? 0xFFFFFFFFu : 5u;
    }

    std::vector<uint32_t> add_masks;
    if (upload_masks) {
        if (new_param_masks) {
            add_masks.assign(new_param_masks, new_param_masks + n_add);
        } else {
            add_masks.resize(n_add, TrainerConfig::PG_PARAM_ALL);
            for (size_t i = 0; i < n_add; ++i) {
                const uint32_t state = add_sst[i] & 0xFFFFu;
                if (state == 0u || state == 4u)
                    add_masks[i] = 0u;
            }
        }
    }

    // A native GPU split owns every new parameter write and needs only the
    // shared growth, optimizer storage and metadata tail.
    const bool upload_params = new_xyz_norm != nullptr;
    const size_t off_xyz = 0;
    const size_t off_rot = off_xyz + (upload_params ? 3 * n_add * sizeof(float) : 0);
    const size_t off_so = off_rot + (upload_params ? 4 * n_add * sizeof(float) : 0);
    const size_t off_gid = off_so + (upload_params ? 4 * n_add * sizeof(float) : 0);
    const size_t off_sst = off_gid + n_add * sizeof(int32_t);
    const size_t off_cid = off_sst + n_add * sizeof(uint32_t);
    const size_t cid_bytes = use_local_cell_credits_ ? n_add * sizeof(int32_t) : 0;
    const bool preserve_active_idx =
        use_active_index_dispatch_ && !use_ago_indirect_dispatch_ &&
        (active_set_generation_ == map_generation_) &&
        (static_cast<size_t>(active_splat_count_) <= old_n);
    const uint32_t old_active_count = active_splat_count_;
    std::vector<uint32_t> add_active;
    if (preserve_active_idx) {
        add_active.reserve(n_add);
        for (size_t k = 0; k < n_add; ++k) {
            if (!upload_masks || add_masks[k] != 0u) {
                add_active.push_back(static_cast<uint32_t>(old_n + k));
            }
        }
    }
    const size_t off_act = off_cid + cid_bytes;
    const size_t act_bytes = add_active.size() * sizeof(uint32_t);
    const size_t off_masks = off_act + act_bytes;
    const size_t off_sh = off_masks + mask_bytes;
    const size_t sh_bytes = (new_sh_coeffs != nullptr) ? (sh_vec4 * 4 * sizeof(float)) : 0;
    const size_t staging_bytes = off_sh + sh_bytes;

    uint8_t* stage = beginAppendRecording(staging_bytes);
    const VkCommandBuffer cb = appendCommandBuffer();
    const VkBuffer src = appendStagingBuffer();

    if (upload_params) {
        std::memcpy(stage + off_xyz, new_xyz_norm, 3 * n_add * sizeof(float));
        std::memcpy(stage + off_rot, new_rotations, 4 * n_add * sizeof(float));
        auto* st_so = reinterpret_cast<float*>(stage + off_so);
        for (size_t i = 0; i < n_add; ++i) {
            std::copy_n(new_scales + 3 * i, 3, st_so + 4 * i);
            st_so[4 * i + 3] = new_opacities[i];
        }
    }
    std::memcpy(stage + off_gid, add_gids.data(), n_add * sizeof(int32_t));
    std::memcpy(stage + off_sst, add_sst.data(), n_add * sizeof(uint32_t));
    if (use_local_cell_credits_)
        std::fill_n(reinterpret_cast<int32_t*>(stage + off_cid), n_add, -1);
    if (!add_active.empty()) {
        std::memcpy(stage + off_act, add_active.data(), act_bytes);
    }
    const auto staged_masks = reinterpret_cast<uint32_t*>(stage + off_masks);
    if (upload_masks) {
        std::fill_n(staged_masks, old_n - mask_first, TrainerConfig::PG_PARAM_ALL);
        std::copy(add_masks.begin(), add_masks.end(), staged_masks + old_n - mask_first);
    }

    struct Vec4 { float v[4]; };
    std::vector<VkBufferCopy> sh_regions;
    if (new_sh_coeffs != nullptr) {
        Vec4* st_sh = reinterpret_cast<Vec4*>(stage + off_sh);
        const Vec4* in_sh = reinterpret_cast<const Vec4*>(new_sh_coeffs);
        if (R <= 1) {
            std::memcpy(st_sh, in_sh, n_add * kShVec4 * sizeof(Vec4));
            sh_regions.push_back({off_sh, old_n * kShVec4 * sizeof(Vec4), n_add * kShVec4 * sizeof(Vec4)});
        } else {
            size_t cursor = 0;  // float4 units inside the SH staging area
            for (size_t g = g_first; g <= g_last; ++g) {
                const size_t j_lo = (g == g_first) ? old_n % R : 0;
                for (size_t k = 0; k < kShVec4; ++k) {
                    for (size_t j = j_lo; j < R; ++j) {
                        const size_t gi = g * R + j;
                        if (gi < new_n)
                            st_sh[cursor + (j - j_lo)] = in_sh[(gi - old_n) * kShVec4 + k];
                        else
                            st_sh[cursor + (j - j_lo)] = Vec4{{0.f, 0.f, 0.f, 0.f}};
                    }
                    sh_regions.push_back({
                        off_sh + cursor * sizeof(Vec4),
                        ((g * kShVec4 + k) * R + j_lo) * sizeof(Vec4),
                        (R - j_lo) * sizeof(Vec4)});
                    cursor += R - j_lo;
                }
            }
        }
    }

    bool reallocated = false;
    auto grow_allocation = [&](_VulkanBuffer& buffer, size_t new_bytes, size_t preserve_bytes) {
        if (buffer.allocSize >= new_bytes)
            return;
        const size_t grown = buffer.allocSize == 0 ? 2 * new_bytes : buffer.allocSize + (buffer.allocSize >> 1);
        _VulkanBuffer fresh;
        createBuffer(std::max({new_bytes, grown, size_t{4096}}), fresh);
        if (buffer.buffer != VK_NULL_HANDLE) {
            try {
                retireDeviceBuffer(buffer);
            } catch (...) {
                destroyBuffer(fresh);
                throw;
            }
            if (preserve_bytes > 0) {
                VkBufferCopy region{0, 0, preserve_bytes};
                vkCmdCopyBuffer(cb, buffer.buffer, fresh.buffer, 1, &region);
            }
        }
        buffer = fresh;
        reallocated = true;
    };
    auto grow = [&](auto& buf, size_t new_elems, bool zero_new) {
        using T = typename std::remove_reference_t<decltype(buf)>::value_type;
        _VulkanBuffer& db = buf.deviceBuffer;
        const size_t old_bytes = db.size;
        const size_t new_bytes = new_elems * sizeof(T);
        grow_allocation(db, new_bytes, old_bytes);
        db.size = new_bytes;
        if (zero_new && new_bytes > old_bytes)
            vkCmdFillBuffer(cb, db.buffer, old_bytes, new_bytes - old_bytes, 0u);
    };
    auto upload = [&](Buffer<float>& buf, size_t src_off, size_t dst_byte, size_t bytes) {
        VkBufferCopy region{src_off, dst_byte, bytes};
        vkCmdCopyBuffer(cb, src, buf.deviceBuffer.buffer, 1, &region);
    };

    // parameters (new region fully overwritten below; zero SH tail when filled on GPU)
    grow(buffers.xyz_ws, 3 * new_n, false);
    const _VulkanBuffer& sh_buffer = buffers.sh_coeffs.deviceBuffer;
    const VkBuffer old_sh_buffer = sh_buffer.buffer;
    const VkDeviceSize old_sh_bytes = sh_buffer.size;
    grow(buffers.sh_coeffs, kShVec4 * 4 * _CEIL_ROUND(new_n, SH_REORDER_SIZE), new_sh_coeffs == nullptr);
    grow(buffers.rotations, 4 * new_n, false);
    grow(buffers.scales_opacs, 4 * new_n, false);
    grow(buffers.group_ids, new_n, false);
    grow(buffers.splat_state, new_n, false);
    if (upload_masks) {
        // A failed append must never leave the old count usable with a replaced buffer.
        invalidateParamMaskAlignment();
        auto& mask_buffer = per_gaussian_param_masks_buf_.deviceBuffer;
        const size_t bytes = new_n * sizeof(uint32_t);
        grow_allocation(mask_buffer, bytes, mask_first * sizeof(uint32_t));
        mask_buffer.size = bytes;
        const VkBufferCopy region{off_masks, mask_first * sizeof(uint32_t), mask_bytes};
        vkCmdCopyBuffer(cb, src, mask_buffer.buffer, 1, &region);
    }
    if (use_local_cell_credits_)
        grow(buffers.splat_cell_ids, new_n, false);
    if (preserve_active_idx && !add_active.empty()) {
        const size_t active_new_elems = static_cast<size_t>(old_active_count) + add_active.size();
        const size_t active_copy_bytes = static_cast<size_t>(old_active_count) * sizeof(uint32_t);
        const size_t active_new_bytes = active_new_elems * sizeof(uint32_t);
        _VulkanBuffer& adb = active_indices_buf_.deviceBuffer;
        grow_allocation(adb, active_new_bytes, active_copy_bytes);
        adb.size = active_new_bytes;
    }
    if (!splat_anchors_host.empty())
        grow(buffers.splat_anchor, 8 * new_n, true);
    // optimizer moments and densification statistics of existing splats are preserved, new ones start at zero
    grow(buffers.g_xyz_ws, 2 * 3 * new_n, true);
    grow(buffers.g_sh_coeffs_1, 16 * 3 * _CEIL_ROUND(new_n, SH_REORDER_SIZE), true);
    grow(buffers.g_sh_coeffs_2, 16 * 3 * _CEIL_ROUND(new_n, SH_REORDER_SIZE), true);
    grow(buffers.g_rotations, 2 * 4 * new_n, true);
    grow(buffers.g_scales_opacs, 2 * 4 * new_n, true);
    grow(buffers.default_grad, 2 * new_n, true);
    grow(buffers.default_radii, new_n, true);
    if (provenance_counters_enabled_) {
        auto grow_exact_u32 = [&](Buffer<uint32_t>& buf, size_t elems) {
            _VulkanBuffer& db = buf.deviceBuffer;
            const size_t old_bytes = db.size;
            const size_t new_bytes = elems * sizeof(uint32_t);
            if (db.allocSize < new_bytes) {
                _VulkanBuffer fresh;
                createBuffer(std::max(new_bytes, size_t{256}), fresh);
                if (db.buffer != VK_NULL_HANDLE) {
                    try {
                        retireDeviceBuffer(db);
                    } catch (...) {
                        destroyBuffer(fresh);
                        throw;
                    }
                    if (old_bytes > 0) {
                        VkBufferCopy region{0, 0, old_bytes};
                        vkCmdCopyBuffer(cb, db.buffer, fresh.buffer, 1, &region);
                    }
                }
                db = fresh;
                reallocated = true;
            }
            db.size = new_bytes;
            if (new_bytes > old_bytes) {
                vkCmdFillBuffer(cb, db.buffer, old_bytes, new_bytes - old_bytes, 0u);
            }
        };
        grow_exact_u32(buffers.prov_vis_counts, new_n);
        grow_exact_u32(buffers.prov_opt_counts, new_n);
    }

    // group state: new groups start normal (0)
    const size_t old_groups = buffers.group_state.deviceSize();
    if (old_groups < required_groups) {
        grow(buffers.group_state, required_groups, false);
        vkCmdFillBuffer(cb, buffers.group_state.deviceBuffer.buffer, old_groups * sizeof(uint32_t),
            (required_groups - old_groups) * sizeof(uint32_t), 0u);
        if (buffers.group_state.size() < required_groups)
            buffers.group_state.resize(required_groups, 0u);
    }

    if (upload_params) {
        upload(buffers.xyz_ws, off_xyz, 3 * old_n * sizeof(float), 3 * n_add * sizeof(float));
        upload(buffers.rotations, off_rot, 4 * old_n * sizeof(float), 4 * n_add * sizeof(float));
        upload(buffers.scales_opacs, off_so, 4 * old_n * sizeof(float), 4 * n_add * sizeof(float));
    }
    {
        VkBufferCopy region{off_gid, old_n * sizeof(int32_t), n_add * sizeof(int32_t)};
        vkCmdCopyBuffer(cb, src, buffers.group_ids.deviceBuffer.buffer, 1, &region);
    }
    {
        VkBufferCopy region{off_sst, old_n * sizeof(uint32_t), n_add * sizeof(uint32_t)};
        vkCmdCopyBuffer(cb, src, buffers.splat_state.deviceBuffer.buffer, 1, &region);
    }
    if (use_local_cell_credits_) {
        VkBufferCopy region{off_cid, old_n * sizeof(int32_t), n_add * sizeof(int32_t)};
        vkCmdCopyBuffer(cb, src, buffers.splat_cell_ids.deviceBuffer.buffer, 1, &region);
    }
    if (preserve_active_idx && !add_active.empty()) {
        VkBufferCopy region{off_act, static_cast<size_t>(old_active_count) * sizeof(uint32_t), act_bytes};
        vkCmdCopyBuffer(cb, src, active_indices_buf_.deviceBuffer.buffer, 1, &region);
    }
    if (!sh_regions.empty()) {
        const VkDeviceSize first_upload_byte = sh_regions.front().dstOffset;
        if (old_sh_buffer != VK_NULL_HANDLE && old_sh_buffer != sh_buffer.buffer && old_sh_bytes > first_upload_byte) {
            // Growth copied the old SH block including padding. Order the upload that overwrites that padding.
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = sh_buffer.buffer;
            barrier.offset = first_upload_byte;
            barrier.size = old_sh_bytes - first_upload_byte;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 1, &barrier, 0, nullptr);
        }
        vkCmdCopyBuffer(cb, src, sh_buffer.buffer, (uint32_t)sh_regions.size(), sh_regions.data());
    }

    submitAppendRecording();

    if (splat_group_ids.size() < old_n)
        splat_group_ids.resize(old_n, -1);
    splat_group_ids.resize(new_n, -1);
    std::memcpy(splat_group_ids.data() + old_n, add_gids.data(), n_add * sizeof(int32_t));
    if (splat_uids.size() < old_n) {
        size_t old_sz = splat_uids.size();
        splat_uids.resize(old_n);
        for (size_t k = old_sz; k < old_n; ++k)
            splat_uids[k] = next_splat_uid_++;
    }
    splat_uids.resize(new_n);
    for (size_t k = 0; k < n_add; ++k) {
        splat_uids[old_n + k] = next_splat_uid_++;
    }
    if (new_splat_states != nullptr || !splat_states.empty()) {
        if (splat_states.size() < old_n)
            splat_states.resize(old_n, 0xFFFFFFFFu);
        splat_states.resize(new_n, 0xFFFFFFFFu);
        std::memcpy(splat_states.data() + old_n, add_sst.data(), n_add * sizeof(uint32_t));
    }
    if (upload_masks) {
        per_gaussian_param_masks_host_.resize(new_n);
        std::copy_n(staged_masks, new_n - mask_first, per_gaussian_param_masks_host_.data() + mask_first);
        per_gaussian_param_mask_count_ = new_n;
    }
    if (!splat_anchors_host.empty())
        splat_anchors_host.resize(8 * new_n, 0.0f);
    if (use_local_cell_credits_) {
        if (splat_cell_ids.size() < old_n)
            splat_cell_ids.resize(old_n, -1);
        splat_cell_ids.resize(new_n, -1);
        splat_cell_ids_dirty_ = false;
    }
    buffers.num_splats = new_n;
    bumpMapGeneration();
    if (preserve_active_idx) {
        active_splat_count_ = static_cast<uint32_t>(static_cast<size_t>(old_active_count) + add_active.size());
        use_active_index_dispatch_ = (new_n > 0 && static_cast<size_t>(active_splat_count_) < new_n);
        active_set_generation_ = map_generation_;
    }

    if (reallocated)
        counters.append_reallocs++;
    counters.append_fence_waits += counters.fence_waits_total - fence_waits_before;
    return buffers.num_splats;
}

static double computeAppearanceWlsRmse(
    const std::vector<int32_t>& obs_count,
    const std::vector<float>& weight_sum,
    const std::vector<float>& se_num_vec,
    size_t* n_valid_out = nullptr
) {
    const size_t n_points = obs_count.size();
    bool any_multi = false;
    size_t n_valid = 0;
    for (size_t i = 0; i < n_points; ++i) {
        if (obs_count[i] > 0)
            ++n_valid;
        if (obs_count[i] >= 2)
            any_multi = true;
    }
    if (n_valid_out != nullptr)
        *n_valid_out = n_valid;

    double se_num_total = 0.0;
    double se_den_total = 0.0;
    for (size_t i = 0; i < n_points; ++i) {
        const bool use = any_multi ? (obs_count[i] >= 2) : (obs_count[i] > 0);
        if (use) {
            se_num_total += static_cast<double>(se_num_vec[i]);
            se_den_total += static_cast<double>(weight_sum[i]);
        }
    }
    return (se_den_total > 0.0) ? std::sqrt(std::max(se_num_total, 0.0) / se_den_total) : 0.0;
}

double VulkanGSTrainer::runAppearanceInitKernel(
    const float* means_world,
    const float* normals_world,
    size_t n_points,
    const uint8_t* rgb_views_u8,
    size_t n_views,
    int h_rgb,
    int w_rgb,
    int rgb_channels,
    const float* depth_views_f32,
    int h_d,
    int w_d,
    const float* view_params_24,
    const float* fallback_rgb_f32,
    int sh_degree,
    float reg_lambda,
    float depth_tol_m,
    float min_cos_angle,
    const _VulkanBuffer& target_sh_buf,
    bool write_reordered_sh,
    uint32_t sh_dst_offset
) {
    // Upload inputs to reusable device buffers
    resizeDeviceBuffer(appear_means_, 3 * n_points);
    uploadDeviceSlice(appear_means_.deviceBuffer, 0, means_world, 3 * n_points * sizeof(float));

    const bool has_normals = (normals_world != nullptr);
    if (has_normals) {
        resizeDeviceBuffer(appear_normals_, 3 * n_points);
        uploadDeviceSlice(appear_normals_.deviceBuffer, 0, normals_world, 3 * n_points * sizeof(float));
    } else {
        float dummy_n[3] = {0.0f, 0.0f, 0.0f};
        resizeDeviceBuffer(appear_normals_, 3);
        uploadDeviceSlice(appear_normals_.deviceBuffer, 0, dummy_n, sizeof(dummy_n));
    }

    resizeDeviceBuffer(appear_fallback_, 3 * n_points);
    uploadDeviceSlice(appear_fallback_.deviceBuffer, 0, fallback_rgb_f32, 3 * n_points * sizeof(float));

    if (n_views > 0) {
        resizeDeviceBuffer(appear_view_params_, 24 * n_views);
        uploadDeviceSlice(appear_view_params_.deviceBuffer, 0, view_params_24, 24 * n_views * sizeof(float));

        const size_t rgb_bytes = n_views * static_cast<size_t>(h_rgb) * static_cast<size_t>(w_rgb) * static_cast<size_t>(rgb_channels);
        const size_t rgb_padded = ((rgb_bytes + 7u) & ~size_t(3u)) + 4u;
        resizeDeviceBuffer(appear_rgb_u8_, rgb_padded);
        uploadDeviceSlice(appear_rgb_u8_.deviceBuffer, 0, rgb_views_u8, rgb_bytes);
        if (rgb_padded > rgb_bytes) {
            uint8_t zeros[12] = {};
            uploadDeviceSlice(appear_rgb_u8_.deviceBuffer, rgb_bytes, zeros, rgb_padded - rgb_bytes);
        }

        const size_t depth_elems = n_views * static_cast<size_t>(h_d) * static_cast<size_t>(w_d);
        resizeDeviceBuffer(appear_depth_f32_, depth_elems);
        uploadDeviceSlice(appear_depth_f32_.deviceBuffer, 0, depth_views_f32, depth_elems * sizeof(float));
    } else {
        float dummy_vp[24] = {};
        uint8_t dummy_rgb[16] = {};
        float dummy_d = 0.0f;
        resizeDeviceBuffer(appear_view_params_, 24);
        uploadDeviceSlice(appear_view_params_.deviceBuffer, 0, dummy_vp, sizeof(dummy_vp));
        resizeDeviceBuffer(appear_rgb_u8_, 16);
        uploadDeviceSlice(appear_rgb_u8_.deviceBuffer, 0, dummy_rgb, sizeof(dummy_rgb));
        resizeDeviceBuffer(appear_depth_f32_, 1);
        uploadDeviceSlice(appear_depth_f32_.deviceBuffer, 0, &dummy_d, sizeof(dummy_d));
    }

    // Allocate auxiliary output buffers
    resizeDeviceBuffer(appear_out_rgb_, 3 * n_points);
    resizeDeviceBuffer(appear_out_obs_, n_points);
    resizeDeviceBuffer(appear_out_wsum_, n_points);
    resizeDeviceBuffer(appear_out_se_, n_points);

    const double gpu_t0_s = PerfTimer::get_stage_total_time_s(PerfTimer::AppearanceInit);
    auto t_kern_0 = std::chrono::steady_clock::now();
    {
        DEVICE_GUARD;
        PerfTimer::Timer<PerfTimer::AppearanceInit> timer(this);

        Uniform32_t u[14];
        u[0].u = static_cast<uint32_t>(n_points);
        u[1].u = static_cast<uint32_t>(n_views);
        u[2].u = static_cast<uint32_t>(std::max(h_rgb, 1));
        u[3].u = static_cast<uint32_t>(std::max(w_rgb, 1));
        u[4].u = static_cast<uint32_t>(std::max(h_d, 1));
        u[5].u = static_cast<uint32_t>(std::max(w_d, 1));
        u[6].u = static_cast<uint32_t>(rgb_channels > 0 ? rgb_channels : 3);
        u[7].u = has_normals ? 1u : 0u;
        u[8].u = static_cast<uint32_t>(sh_degree);
        u[9].f = reg_lambda;
        u[10].f = depth_tol_m;
        u[11].f = min_cos_angle;
        u[12].u = write_reordered_sh ? 1u : 0u;
        u[13].u = sh_dst_offset;

        bufferMemoryBarrier({
            { appear_means_.deviceBuffer, TRANSFER_WRITE },
            { appear_normals_.deviceBuffer, TRANSFER_WRITE },
            { appear_fallback_.deviceBuffer, TRANSFER_WRITE },
            { appear_view_params_.deviceBuffer, TRANSFER_WRITE },
            { appear_rgb_u8_.deviceBuffer, TRANSFER_WRITE },
            { appear_depth_f32_.deviceBuffer, TRANSFER_WRITE },
        }, COMPUTE_SHADER_READ);
        if (write_reordered_sh) {
            bufferMemoryBarrier({
                { target_sh_buf, TRANSFER_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
        }

        executeCompute(
            {{n_points, 256}},
            &u, sizeof(u),
            pipeline_appearance_init,
            {
                appear_means_.deviceBuffer,
                appear_normals_.deviceBuffer,
                appear_fallback_.deviceBuffer,
                appear_view_params_.deviceBuffer,
                appear_rgb_u8_.deviceBuffer,
                appear_depth_f32_.deviceBuffer,
                target_sh_buf,
                appear_out_rgb_.deviceBuffer,
                appear_out_obs_.deviceBuffer,
                appear_out_wsum_.deviceBuffer,
                appear_out_se_.deviceBuffer,
            }
        );

        if (write_reordered_sh) {
            bufferMemoryBarrier({
                { target_sh_buf, COMPUTE_SHADER_WRITE },
            }, COMPUTE_SHADER_READ_WRITE);
            bufferMemoryBarrier({
                { appear_out_obs_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { appear_out_wsum_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { appear_out_se_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_READ);
        } else {
            bufferMemoryBarrier({
                { target_sh_buf, COMPUTE_SHADER_WRITE },
                { appear_out_rgb_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { appear_out_obs_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { appear_out_wsum_.deviceBuffer, COMPUTE_SHADER_WRITE },
                { appear_out_se_.deviceBuffer, COMPUTE_SHADER_WRITE },
            }, TRANSFER_READ);
        }
    }
    auto t_kern_1 = std::chrono::steady_clock::now();
    const double gpu_t1_s = PerfTimer::get_stage_total_time_s(PerfTimer::AppearanceInit);
    const double host_kern_ms = std::chrono::duration<double, std::milli>(t_kern_1 - t_kern_0).count();
    return (gpu_t1_s > gpu_t0_s) ? ((gpu_t1_s - gpu_t0_s) * 1000.0) : host_kern_ms;
}

VulkanGSTrainer::AppearanceInitResult VulkanGSTrainer::project_and_fit_sh_vulkan(
    const float* means_world,
    const float* normals_world,
    size_t n_points,
    const uint8_t* rgb_views_u8,
    size_t n_views,
    int h_rgb,
    int w_rgb,
    int rgb_channels,
    const float* depth_views_f32,
    int h_d,
    int w_d,
    const float* view_params_24,
    const float* fallback_rgb_f32,
    int sh_degree,
    float reg_lambda,
    float depth_tol_m,
    float min_cos_angle
) {
    if (sh_degree < 0 || sh_degree > 1) {
        throw std::invalid_argument("project_and_fit_sh_vulkan: sh_degree must be 0 or 1");
    }
    if (!std::isfinite(reg_lambda) || reg_lambda < 0.0f) {
        throw std::invalid_argument("project_and_fit_sh_vulkan: reg_lambda must be finite and >= 0");
    }
    if (!std::isfinite(depth_tol_m) || depth_tol_m < 0.0f) {
        throw std::invalid_argument("project_and_fit_sh_vulkan: depth_tol_m must be finite and >= 0");
    }
    if (!std::isfinite(min_cos_angle)) {
        throw std::invalid_argument("project_and_fit_sh_vulkan: min_cos_angle must be finite");
    }

    auto t_total_0 = std::chrono::steady_clock::now();
    AppearanceInitResult res;
    res.sh_coeffs.assign(n_points * 48, 0.0f);
    res.rgb_init.assign(n_points * 3, 0.5f);
    res.obs_count.assign(n_points, 0);
    res.weight_sum.assign(n_points, 0.0f);

    constexpr float kShC0 = 0.28209479177387814f;
    if (n_points == 0 || n_views == 0) {
        if (n_points > 0 && fallback_rgb_f32 != nullptr) {
            for (size_t i = 0; i < n_points; ++i) {
                for (int c = 0; c < 3; ++c) {
                    float v = std::clamp(fallback_rgb_f32[3 * i + c], 0.0f, 1.0f);
                    res.rgb_init[3 * i + c] = v;
                    res.sh_coeffs[48 * i + c] = (v - 0.5f) / kShC0;
                }
            }
        }
        auto t_total_1 = std::chrono::steady_clock::now();
        res.total_wall_ms = std::chrono::duration<double, std::milli>(t_total_1 - t_total_0).count();
        return res;
    }

    if (h_rgb <= 0 || w_rgb <= 0 || h_d <= 0 || w_d <= 0 || (rgb_channels != 3 && rgb_channels != 4)) {
        throw std::invalid_argument("project_and_fit_sh_vulkan: invalid image/depth dimensions or rgb_channels");
    }

    resizeDeviceBuffer(appear_out_sh_, 48 * n_points);
    res.kernel_wall_ms = runAppearanceInitKernel(
        means_world, normals_world, n_points,
        rgb_views_u8, n_views, h_rgb, w_rgb, rgb_channels,
        depth_views_f32, h_d, w_d,
        view_params_24, fallback_rgb_f32,
        sh_degree, reg_lambda, depth_tol_m, min_cos_angle,
        appear_out_sh_.deviceBuffer, false, 0u
    );

    std::vector<float> se_num_vec(n_points, 0.0f);
    downloadDeviceSlice(appear_out_sh_.deviceBuffer, 0, res.sh_coeffs.data(), 48 * n_points * sizeof(float));
    downloadDeviceSlice(appear_out_rgb_.deviceBuffer, 0, res.rgb_init.data(), 3 * n_points * sizeof(float));
    downloadDeviceSlice(appear_out_obs_.deviceBuffer, 0, res.obs_count.data(), n_points * sizeof(int32_t));
    downloadDeviceSlice(appear_out_wsum_.deviceBuffer, 0, res.weight_sum.data(), n_points * sizeof(float));
    downloadDeviceSlice(appear_out_se_.deviceBuffer, 0, se_num_vec.data(), n_points * sizeof(float));

    res.wls_sh_fit_rmse = computeAppearanceWlsRmse(res.obs_count, res.weight_sum, se_num_vec);

    auto t_total_1 = std::chrono::steady_clock::now();
    res.total_wall_ms = std::max(
        std::chrono::duration<double, std::milli>(t_total_1 - t_total_0).count(),
        res.kernel_wall_ms
    );
    return res;
}

VulkanGSTrainer::AppendAndInitSurfelsResult VulkanGSTrainer::append_and_init_surfels_vulkan(
    VulkanGSPipelineBuffers& buffers,
    const float* means_world,
    const float* normals_world,
    const float* xyz_norm,
    const float* scales_norm,
    const float* quats_norm,
    const float* opacities,
    const int32_t* group_ids,
    const uint32_t* new_splat_states,
    const float* fallback_rgb_f32,
    size_t n_add,
    const uint8_t* rgb_views_u8,
    size_t n_views,
    int h_rgb,
    int w_rgb,
    int rgb_channels,
    const float* depth_views_f32,
    int h_d,
    int w_d,
    const float* view_params_24,
    int sh_degree,
    float reg_lambda,
    float depth_tol_m,
    float min_cos_angle
) {
    if (sh_degree < 0 || sh_degree > 1) {
        throw std::invalid_argument("append_and_init_surfels_vulkan: sh_degree must be 0 or 1");
    }
    if (!std::isfinite(reg_lambda) || reg_lambda < 0.0f) {
        throw std::invalid_argument("append_and_init_surfels_vulkan: sh_reg must be finite and >= 0");
    }
    if (!std::isfinite(depth_tol_m) || depth_tol_m < 0.0f) {
        throw std::invalid_argument("append_and_init_surfels_vulkan: depth_tol must be finite and >= 0");
    }
    if (!std::isfinite(min_cos_angle)) {
        throw std::invalid_argument("append_and_init_surfels_vulkan: min_cos_angle must be finite");
    }
    if (n_views > 0 && (h_rgb <= 0 || w_rgb <= 0 || h_d <= 0 || w_d <= 0 || (rgb_channels != 3 && rgb_channels != 4))) {
        throw std::invalid_argument("append_and_init_surfels_vulkan: invalid image/depth dimensions or rgb_channels");
    }

    auto t_total_0 = std::chrono::steady_clock::now();
    AppendAndInitSurfelsResult res;
    if (n_add == 0) {
        auto t_total_1 = std::chrono::steady_clock::now();
        res.total_ms = std::chrono::duration<double, std::milli>(t_total_1 - t_total_0).count();
        return res;
    }

    const size_t old_n = buffers.num_splats;
    // Grow all buffers (preserving existing optimizer state) and upload non-SH attributes;
    // buffers.sh_coeffs is grown on GPU and populated directly by appearance_init.slang below.
    append_splats_preserving_optimizer(
        buffers,
        xyz_norm,
        nullptr,
        quats_norm,
        scales_norm,
        opacities,
        group_ids,
        n_add,
        new_splat_states
    );

    res.kernel_ms = runAppearanceInitKernel(
        means_world, normals_world, n_add,
        rgb_views_u8, n_views, h_rgb, w_rgb, rgb_channels,
        depth_views_f32, h_d, w_d,
        view_params_24, fallback_rgb_f32,
        sh_degree, reg_lambda, depth_tol_m, min_cos_angle,
        buffers.sh_coeffs.deviceBuffer, true, static_cast<uint32_t>(old_n)
    );

    // Download only lightweight scalar diagnostics (no SH / RGB host readback!)
    std::vector<int32_t> obs_count(n_add, 0);
    std::vector<float> weight_sum(n_add, 0.0f);
    std::vector<float> se_num_vec(n_add, 0.0f);
    downloadDeviceSlice(appear_out_obs_.deviceBuffer, 0, obs_count.data(), n_add * sizeof(int32_t));
    downloadDeviceSlice(appear_out_wsum_.deviceBuffer, 0, weight_sum.data(), n_add * sizeof(float));
    downloadDeviceSlice(appear_out_se_.deviceBuffer, 0, se_num_vec.data(), n_add * sizeof(float));

    res.n_appended = n_add;
    res.mean_wls_rmse = computeAppearanceWlsRmse(obs_count, weight_sum, se_num_vec, &res.n_valid_sh);

    auto t_total_1 = std::chrono::steady_clock::now();
    res.total_ms = std::max(
        std::chrono::duration<double, std::milli>(t_total_1 - t_total_0).count(),
        res.kernel_ms
    );
    return res;
}
