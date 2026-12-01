#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "gs_pipeline.h"

// Optional Vulkan ray-query scene on the VkSplat device (VK_KHR_acceleration_structure + ray_query).
//
//  * triangle BLAS from a vertex/index buffer (measured depth-mesh proxy, SAGE surface quads),
//  * Gaussian AABB BLAS built straight from the live xyz_ws / rotations / scales_opacs device buffers (a compute
//    kernel writes one conservative k-sigma AABB per splat; no CPU readback), with in-place refit,
//  * one TLAS with up to two instances (mask 0x1 triangles, mask 0x2 Gaussians) that keeps both BLAS alive,
//  * inline ray-query kernels whose inputs and results stay in device buffers.
//
// All members run on the device queue of the owning VulkanGSPipeline and record into its command batch (an op
// that is the outermost batch submits and waits like every other VkSplat op; inside an outer batch it only
// records). The owning pipeline destroys the scene in cleanup() while the device is alive.
struct RTTimings {
    // GPU timestamps of the most recent op of each kind in ms; -1 if not measured (op ran inside an outer batch)
    double aabb_ms = -1.0;
    double blas_ms = -1.0;
    double tlas_ms = -1.0;
    double build_total_ms = -1.0;  // AABB kernel + BLAS + TLAS of the last triangle / Gaussian build or refit
    double trace_ms = -1.0;        // last query dispatch (of a batch: the last query)
    double batch_gpu_ms = -1.0;    // last rt_batch: first to last GPU timestamp (staged inputs .. last query / readback copy)
    // GPU ms of each query of the last batch, indexed by RTScene::QueryKind; -1 if the query was not in the batch
    double batch_query_ms[4] = {-1.0, -1.0, -1.0, -1.0};
};

struct RTStats {
    uint64_t triangle_builds = 0, gaussian_builds = 0, gaussian_refits = 0, tlas_builds = 0, queries = 0;
    uint64_t as_allocations = 0;   // storage (re)allocations; flat across rebuilds/refits of an unchanged-size scene
    size_t as_bytes = 0, scratch_bytes = 0, aabb_bytes = 0;
    uint32_t triangles = 0, gaussians = 0;
    bool gaussian_updatable = false;
};

class RTScene {
public:
    enum class Res { TRI_T, TRI_PRIM, TRI_INST, G_T, G_IDX, G_NRM, FS_T, FS_CLS, DN_IDX, DN_DIST, COUNT };
    enum class QueryKind { GAUSSIAN = 0, NEAREST = 1, FREE_SPACE = 2, DONOR = 3 };

    // One query of a batch (rt_batch). Fields not used by a kind are ignored. Inputs (null = keep the resident ones)
    // are staged into the batch's single submit; rays are shared by GAUSSIAN and NEAREST (give them once).
    struct BatchQuery {
        QueryKind kind = QueryKind::GAUSSIAN;
        float tmin = 1e-4f, tmax = 1e6f, alpha_thr = 0.1f, eps = 0.02f, phase = 0.0f, lift = 0.0f;
        uint32_t num_rays = 8;                                  // DONOR rays per sample
        const float *origins = nullptr, *directions = nullptr;  // (n_rays, 3) each (GAUSSIAN / NEAREST)
        size_t n_rays = 0;
        const float *points = nullptr, *normals = nullptr;      // DONOR samples (n_points) / FREE_SPACE points
        size_t n_points = 0;
        const float *cameras = nullptr;                         // FREE_SPACE cameras (n_cams)
        size_t n_cams = 0;
    };

    explicit RTScene(VulkanGSPipeline& vk);
    ~RTScene();
    RTScene(const RTScene&) = delete;
    RTScene& operator=(const RTScene&) = delete;

    // Compiles the five RT compute pipelines; ready() is false until this succeeded.
    void createPipelines(const std::map<std::string, std::string>& spirv_paths);
    bool ready() const { return ready_; }
    void release();

    // --- scene -------------------------------------------------------------------------------------------------
    void buildTriangles(const float* vertices, size_t num_vertices, const uint32_t* indices, size_t num_triangles,
                        bool prefer_fast_trace);
    // Optional per-splat eligibility (0: excluded from the Gaussian BLAS, e.g. predicted splats that must not donate).
    // The mask is a host snapshot; null clears it. Applied at the next buildGaussians / refitGaussians.
    void setGaussianMask(const uint32_t* mask, size_t count);
    // alpha_min > 0 makes the AABB extent opacity aware, k_i = min(k_sigma, sqrt(2 ln(opacity_i / alpha_min))), and
    // culls splats below it: exact for every query with alpha_thr >= alpha_min (smaller thresholds are rejected).
    // alpha_min = 0 restores the plain k_sigma boxes (valid for any alpha_thr reachable within k_sigma).
    // max_updates > 0 (python default 16; 0 = never) forces a full in-place rebuild after that many consecutive UPDATE refits (UPDATE keeps the
    // build-time BVH topology, which degrades when box extents change a lot, e.g. opacities growing during training).
    void buildGaussians(VulkanGSPipelineBuffers& b, float k_sigma, float opacity_min, bool allow_update,
                        bool prefer_fast_trace, float alpha_min, uint32_t max_updates);
    // Recomputes the AABBs from the live buffers and refits (UPDATE) the BLAS, or rebuilds it when the splat count
    // changed / no update flag / force_rebuild. Returns true when the in-place update path was used.
    bool refitGaussians(VulkanGSPipelineBuffers& b, bool force_rebuild);
    bool hasTriangles() const { return tri_.handle != VK_NULL_HANDLE; }
    bool hasGaussians() const { return gauss_.handle != VK_NULL_HANDLE; }

    // --- queries (inputs are uploaded once and stay resident; results stay in device buffers) ----------------------
    void setRays(const float* origins, const float* directions, size_t n);   // (n,3) each
    void setPoints(const float* points, size_t n);                           // (n,3)
    void setNormals(const float* normals, size_t n);                         // (n,3)
    void setCameras(const float* cams, size_t n);                            // (n,3)
    void setFreeSpacePoints(const float* points, size_t n);                  // (n,3), separate from the donor samples
    size_t numRays() const { return n_rays_; }
    size_t numPoints() const { return n_points_; }
    size_t numFreeSpacePoints() const { return n_fpts_; }
    size_t numCameras() const { return n_cams_; }

    void traceNearest(float tmin, float tmax);
    void traceGaussians(VulkanGSPipelineBuffers& b, float tmin, float tmax, float alpha_thr);
    void freeSpaceCheck(float eps, float tmin, float tmax);
    void donorQuery(VulkanGSPipelineBuffers& b, uint32_t num_rays, float tmin, float tmax, float alpha_thr,
                    float phase, float lift);

    // One submit + one fence for a whole SceneWeave tick: stage the inputs, optionally refit the Gaussian BLAS, run
    // the queries in order (at most one per kind), and optionally copy the results into a host-visible buffer that
    // batchResult() reads without any further GPU synchronization. Returns true when the refit used the UPDATE path.
    bool runBatch(VulkanGSPipelineBuffers& b, bool refit, bool force_rebuild, const std::vector<BatchQuery>& queries,
                  bool fetch);
    // Copies a result of the last runBatch(fetch=true) (host memory only; no GPU wait).
    void batchResult(Res r, void* dst, size_t bytes) const;

    // Explicit device -> host readback of a result buffer (tests / benches only); returns the element count.
    size_t resultCount(Res r) const { return res_count_[(size_t)r]; }
    size_t resultBytes(Res r) const { return res_[(size_t)r].size; }
    void fetch(Res r, void* dst, size_t bytes);

    const RTTimings& timings() const { return timings_; }
    RTStats stats() const;

private:
    struct Accel {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        _VulkanBuffer storage;
        VkDeviceAddress address = 0;
        VkDeviceSize storage_size = 0;
        VkDeviceSize build_scratch = 0, update_scratch = 0;
        uint32_t prim_capacity = 0;   // primitive count the storage / scratch were sized for
        uint32_t prims = 0;           // primitives of the last build
        VkBuildAccelerationStructureFlagsKHR flags = 0;
    };

    using _ComputePipeline = VulkanGSPipeline::_ComputePipeline;
    VulkanGSPipeline& vk_;
    bool ready_ = false;
    bool released_ = false;
    VkDeviceSize scratch_align_ = 128;
    double timestamp_period_ns_ = 1.0;
    uint64_t timestamp_mask_ = ~0ull;

    _ComputePipeline pl_aabb_, pl_nearest_, pl_gauss_, pl_free_, pl_donor_;
    std::vector<_ComputePipeline*> pipelines_;
    std::vector<_VulkanBuffer> args_;  // reused dispatch argument list

    Accel tri_, gauss_, tlas_;
    _VulkanBuffer tri_vtx_, tri_idx_, aabb_, scratch_, instances_, eligible_, dummy_;
    bool use_eligible_ = false;
    size_t eligible_count_ = 0;
    std::vector<uint32_t> eligible_host_;
    float gauss_k_sigma_ = 3.0f, gauss_opacity_min_ = 0.01f, gauss_alpha_min_ = 0.0f;
    uint32_t gauss_max_updates_ = 0, gauss_updates_since_build_ = 0;
    bool gauss_allow_update_ = false;
    size_t aabb_capacity_ = 0;

    _VulkanBuffer in_o_, in_d_, in_pts_, in_nrm_, in_fpts_, in_cam_;   // donor samples / free-space points are separate
    size_t n_rays_ = 0, n_points_ = 0, n_fpts_ = 0, n_cams_ = 0;
    // cached AS build sizes (the driver query is skipped while capacity and flags are unchanged)
    VkAccelerationStructureBuildSizesInfoKHR gauss_sizes_ = {};
    uint32_t gauss_sizes_capacity_ = 0;
    VkBuildAccelerationStructureFlagsKHR gauss_sizes_flags_ = 0;
    // TLAS instance data last written (skipped while both BLAS addresses are unchanged)
    VkDeviceAddress inst_tri_addr_ = 0, inst_gauss_addr_ = 0;

    // persistent host-visible staging for batched uploads (front) and readbacks (back); one batch at a time
    VkBuffer stage_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem_ = VK_NULL_HANDLE;
    char* stage_ptr_ = nullptr;
    size_t stage_size_ = 0;
    std::array<size_t, (size_t)Res::COUNT> batch_out_off_{};
    std::array<bool, (size_t)Res::COUNT> batch_out_valid_{};
    std::array<_VulkanBuffer, (size_t)Res::COUNT> res_;
    std::array<size_t, (size_t)Res::COUNT> res_count_{};

    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    static constexpr uint32_t kQueries = 16;
    RTTimings timings_;
    RTStats stats_;

    void ensureBuffer(_VulkanBuffer& b, size_t bytes, VkBufferUsageFlags extra = 0, bool device_address = false);
    void ensureResult(Res r, size_t count, size_t elem_bytes);
    void ensureAccel(Accel& a, VkAccelerationStructureTypeKHR type, VkDeviceSize needed);
    void ensureScratch(VkDeviceSize needed);
    void destroyAccel(Accel& a);
    VkDeviceAddress scratchAddress() const;
    static VkDeviceAddress bufferAddress(VulkanGSPipeline& vk, const _VulkanBuffer& b);
    void barrier();
    void stamp(uint32_t index);
    bool readStamps(uint32_t count, double* ms_from_first);
    VkAccelerationStructureBuildSizesInfoKHR queryTlasSizes(VkBuildAccelerationStructureFlagsKHR flags);
    VkAccelerationStructureBuildSizesInfoKHR queryBlasSizes(const VkAccelerationStructureGeometryKHR& geom,
        VkBuildAccelerationStructureFlagsKHR flags, uint32_t max_prims);
    void bindTLAS();
    void rebuildTLAS();   // records the 1-2 instance TLAS build (callers hold a DeviceGuard)
    void recordBlas(Accel& a, const VkAccelerationStructureGeometryKHR& geom, uint32_t prims, bool update);
    // Gaussian refit split into a host half (validation, buffer / AS sizing; no commands) and a recording half.
    struct GaussPlan {
        VkAccelerationStructureGeometryKHR geom = {};
        uint32_t n = 0;
        bool update = false;
    };
    GaussPlan prepareGaussians(VulkanGSPipelineBuffers& b, bool force_rebuild);
    void recordGaussians(VulkanGSPipelineBuffers& b, const GaussPlan& plan, uint32_t& stamp_index);
    void commitGaussians(const GaussPlan& plan);
    bool gaussianPass(VulkanGSPipelineBuffers& b, bool force_rebuild);
    void runAabbKernel(VulkanGSPipelineBuffers& b, size_t n);
    // Query = host sizing half (ensureResult, validation) + recording half (args + dispatch).
    void sizeQuery(const BatchQuery& q);
    void recordQuery(const VulkanGSPipelineBuffers* b, const BatchQuery& q);   // b: Gaussian / donor queries only
    void ensureStage(size_t bytes);
    void stageVec3(_VulkanBuffer& dst, const float* data, size_t n, size_t& offset);
    void requireScene(bool need_triangles, bool need_gaussians) const;
    void uploadVec3(_VulkanBuffer& dst, const float* data, size_t n);
};
