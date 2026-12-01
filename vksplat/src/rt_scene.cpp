#include "rt_scene.h"

#include <algorithm>
#include <cstring>

uint32_t findMemoryType(VkPhysicalDevice physical_device, uint32_t type_filter, VkMemoryPropertyFlags properties);  // buffer.cpp

namespace {

constexpr VkBufferUsageFlags kAsInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

struct NearestUniforms { uint32_t num_rays, cull_mask; float tmin, tmax; };
struct GaussianUniforms { uint32_t num_rays; float tmin, tmax, alpha_thr; };
struct FreeSpaceUniforms { uint32_t num_points, num_cams; float eps, tmax, tmin; };
struct DonorUniforms { uint32_t num_points, num_rays; float tmin, tmax, alpha_thr, phase, lift; };
struct AabbUniforms { uint32_t num_splats, use_eligible; float k_sigma, opacity_min, alpha_min; };

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("vksplat RT: " + msg); }

}  // namespace


RTScene::RTScene(VulkanGSPipeline& vk)
    : vk_(vk),
      pl_aabb_(std::vector<int>{0, 1, 2, 3, 4}, -1),
      pl_nearest_(std::vector<int>{0, 1, 2, 3, 4}, 5),
      pl_gauss_(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}, 8),
      pl_free_(std::vector<int>{0, 1, 2, 3}, 4),
      pl_donor_(std::vector<int>{0, 1, 2, 3, 4, 5, 6}, 7)
{
    pipelines_ = {&pl_aabb_, &pl_nearest_, &pl_gauss_, &pl_free_, &pl_donor_};

    VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {};
    as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2 = {};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &as_props;
    vkGetPhysicalDeviceProperties2(vk_.physical_device, &props2);
    scratch_align_ = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 16);
    timestamp_period_ns_ = props2.properties.limits.timestampPeriod;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vk_.physical_device, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(vk_.physical_device, &nq, qf.data());
    const uint32_t bits = vk_.queue_family_index < nq ? qf[vk_.queue_family_index].timestampValidBits : 0;
    timestamp_mask_ = (bits == 0 || bits >= 64) ? ~0ull : ((1ull << bits) - 1ull);

    VkQueryPoolCreateInfo qi = {};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = kQueries;
    if (vkCreateQueryPool(vk_.device, &qi, nullptr, &query_pool_) != VK_SUCCESS)
        fail("cannot create the timestamp query pool");
}

RTScene::~RTScene() {
    release();
}

void RTScene::createPipelines(const std::map<std::string, std::string>& spirv_paths) {
    auto make = [&](_ComputePipeline& p, const char* name) {
        vk_.createComputePipeline(p, spirv_paths.at(name), 0, /*compatible_subgroup_size=*/false);
    };
    make(pl_aabb_, "rt_aabb");
    make(pl_nearest_, "rt_nearest_hit");
    make(pl_gauss_, "rt_gaussian_hit");
    make(pl_free_, "rt_free_space");
    make(pl_donor_, "rt_donor_query");
    ensureBuffer(dummy_, 16);
    ready_ = true;
}

void RTScene::release() {
    if (released_)
        return;
    released_ = true;
    ready_ = false;
    if (vk_.device == VK_NULL_HANDLE)
        return;
    HostGuard hg(&vk_);
    vkDeviceWaitIdle(vk_.device);
    destroyAccel(tri_);
    destroyAccel(gauss_);
    destroyAccel(tlas_);
    for (_VulkanBuffer* b : {&tri_vtx_, &tri_idx_, &aabb_, &scratch_, &instances_, &eligible_, &dummy_,
                             &in_o_, &in_d_, &in_pts_, &in_nrm_, &in_fpts_, &in_cam_})
        vk_.destroyBuffer(*b);
    if (stage_buf_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(vk_.device, stage_buf_, nullptr);
        vkFreeMemory(vk_.device, stage_mem_, nullptr);   // also unmaps
        stage_buf_ = VK_NULL_HANDLE;
        stage_mem_ = VK_NULL_HANDLE;
        stage_ptr_ = nullptr;
    }
    for (auto& b : res_)
        vk_.destroyBuffer(b);
    auto& all = vk_.all_compute_pipelines;
    for (_ComputePipeline* p : pipelines_) {
        all.erase(std::remove(all.begin(), all.end(), p), all.end());
        vk_.destroyComputePipeline(*p);
    }
    if (query_pool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(vk_.device, query_pool_, nullptr);
        query_pool_ = VK_NULL_HANDLE;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// buffers, acceleration-structure storage, barriers, timestamps
// ---------------------------------------------------------------------------------------------------------------

void RTScene::ensureBuffer(_VulkanBuffer& b, size_t bytes, VkBufferUsageFlags extra, bool device_address) {
    bytes = std::max<size_t>(bytes, 16);
    if (b.allocSize < bytes) {
        const size_t capacity = std::max(bytes, b.allocSize + (b.allocSize >> 1));
        HostGuard hg(&vk_);  // the GPU must be done with the old buffer
        vk_.destroyBuffer(b);
        vk_.createBufferEx(capacity, b, extra, device_address);
    }
    b.size = bytes;
}

void RTScene::ensureResult(Res r, size_t count, size_t elem_bytes) {
    ensureBuffer(res_[(size_t)r], count * elem_bytes);
    res_count_[(size_t)r] = count;
}

void RTScene::destroyAccel(Accel& a) {
    if (a.handle != VK_NULL_HANDLE) {
        vk_.rt_fn.destroy(vk_.device, a.handle, nullptr);
        a.handle = VK_NULL_HANDLE;
    }
    vk_.destroyBuffer(a.storage);
    a.address = 0;
    a.storage_size = 0;
}

void RTScene::ensureAccel(Accel& a, VkAccelerationStructureTypeKHR type, VkDeviceSize needed) {
    if (a.handle != VK_NULL_HANDLE && a.storage_size >= needed)
        return;
    HostGuard hg(&vk_);  // a TLAS may still reference the old BLAS in an earlier command of an outer batch
    destroyAccel(a);
    vk_.createBufferEx(needed, a.storage, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true);
    VkAccelerationStructureCreateInfoKHR ci = {};
    ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    ci.buffer = a.storage.buffer;
    ci.offset = 0;
    ci.size = needed;
    ci.type = type;
    if (vk_.rt_fn.create(vk_.device, &ci, nullptr, &a.handle) != VK_SUCCESS)
        fail("vkCreateAccelerationStructureKHR failed");
    VkAccelerationStructureDeviceAddressInfoKHR ai = {};
    ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    ai.accelerationStructure = a.handle;
    a.address = vk_.rt_fn.address(vk_.device, &ai);
    a.storage_size = needed;
    stats_.as_allocations++;
}

void RTScene::ensureScratch(VkDeviceSize needed) {
    ensureBuffer(scratch_, needed + scratch_align_, 0, true);
}

VkDeviceAddress RTScene::bufferAddress(VulkanGSPipeline& vk, const _VulkanBuffer& b) {
    VkBufferDeviceAddressInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bi.buffer = b.buffer;
    return vkGetBufferDeviceAddress(vk.device, &bi);
}

VkDeviceAddress RTScene::scratchAddress() const {
    const VkDeviceAddress a = bufferAddress(vk_, scratch_);
    return (a + scratch_align_ - 1) / scratch_align_ * scratch_align_;
}

// One conservative global barrier between ops; the RT ops are few and large, so the cost is irrelevant.
void RTScene::barrier() {
    VkMemoryBarrier mb = {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    mb.dstAccessMask = mb.srcAccessMask;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    vkCmdPipelineBarrier(vk_.command_buffer, stages, stages, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void RTScene::stamp(uint32_t index) {
    vkCmdWriteTimestamp(vk_.command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, index);
}

bool RTScene::readStamps(uint32_t count, double* ms_from_first) {
    uint64_t ts[kQueries] = {};
    if (vkGetQueryPoolResults(vk_.device, query_pool_, 0, count, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return false;
    for (uint32_t i = 0; i < count; ++i)
        ms_from_first[i] = double((ts[i] - ts[0]) & timestamp_mask_) * timestamp_period_ns_ * 1e-6;
    return true;
}

void RTScene::bindTLAS() {
    for (_ComputePipeline* p : {&pl_nearest_, &pl_gauss_, &pl_free_, &pl_donor_}) {
        p->as_handle = tlas_.handle;
        p->as_dirty = true;
    }
}

void RTScene::requireScene(bool need_triangles, bool need_gaussians) const {
    if (!ready_)
        fail("ray queries are unavailable on this device");
    if (need_triangles && !hasTriangles())
        fail("no triangle scene built (build_rt_triangles)");
    if (need_gaussians && !hasGaussians())
        fail("no Gaussian scene built (build_rt_gaussians)");
}

// ---------------------------------------------------------------------------------------------------------------
// acceleration-structure builds
// ---------------------------------------------------------------------------------------------------------------

void RTScene::recordBlas(Accel& a, const VkAccelerationStructureGeometryKHR& geom, uint32_t prims, bool update) {
    VkAccelerationStructureBuildGeometryInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = a.flags;
    info.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.srcAccelerationStructure = update ? a.handle : VK_NULL_HANDLE;
    info.dstAccelerationStructure = a.handle;
    info.geometryCount = 1;
    info.pGeometries = &geom;
    info.scratchData.deviceAddress = scratchAddress();
    VkAccelerationStructureBuildRangeInfoKHR range = {};
    range.primitiveCount = prims;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vk_.rt_fn.cmd_build(vk_.command_buffer, 1, &info, &ranges);
}

// Records the 1-2 instance TLAS build (callers hold a DeviceGuard and have created tlas_ / instances_ already).
void RTScene::rebuildTLAS() {
    VkAccelerationStructureInstanceKHR inst[2];
    std::memset(inst, 0, sizeof(inst));
    uint32_t count = 0;
    auto add = [&](const Accel& a, uint32_t mask, uint32_t custom_index) {
        if (a.handle == VK_NULL_HANDLE)
            return;
        VkAccelerationStructureInstanceKHR& i = inst[count++];
        i.transform.matrix[0][0] = i.transform.matrix[1][1] = i.transform.matrix[2][2] = 1.0f;
        i.instanceCustomIndex = custom_index;
        i.mask = mask;
        i.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        i.accelerationStructureReference = a.address;
    };
    add(tri_, 0x1u, 0u);
    add(gauss_, 0x2u, 1u);
    // the instance records only change with a BLAS address; an UPDATE refit keeps both, so skip the copy + barrier
    if (inst_tri_addr_ != tri_.address || inst_gauss_addr_ != gauss_.address) {
        vkCmdUpdateBuffer(vk_.command_buffer, instances_.buffer, 0, count * sizeof(inst[0]), inst);
        barrier();
        inst_tri_addr_ = tri_.address;
        inst_gauss_addr_ = gauss_.address;
    }

    VkAccelerationStructureGeometryKHR geom = {};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;
    geom.geometry.instances.data.deviceAddress = bufferAddress(vk_, instances_);

    VkAccelerationStructureBuildGeometryInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = tlas_.flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.dstAccelerationStructure = tlas_.handle;
    info.geometryCount = 1;
    info.pGeometries = &geom;
    info.scratchData.deviceAddress = scratchAddress();
    VkAccelerationStructureBuildRangeInfoKHR range = {};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vk_.rt_fn.cmd_build(vk_.command_buffer, 1, &info, &ranges);
    stats_.tlas_builds++;
}

// Creates the persistent TLAS (sized for two instances, so its handle never changes) and its instance buffer.
VkAccelerationStructureBuildSizesInfoKHR RTScene::queryTlasSizes(VkBuildAccelerationStructureFlagsKHR flags) {
    VulkanGSPipeline& vk = vk_;
    VkAccelerationStructureGeometryKHR geom = {};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geom;
    const uint32_t max_instances = 2;
    VkAccelerationStructureBuildSizesInfoKHR sizes = {};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vk.rt_fn.build_sizes(vk.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &max_instances, &sizes);
    return sizes;
}

VkAccelerationStructureBuildSizesInfoKHR RTScene::queryBlasSizes(
    const VkAccelerationStructureGeometryKHR& geom, VkBuildAccelerationStructureFlagsKHR flags, uint32_t max_prims
) {
    VulkanGSPipeline& vk = vk_;
    VkAccelerationStructureBuildGeometryInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geom;
    VkAccelerationStructureBuildSizesInfoKHR sizes = {};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vk.rt_fn.build_sizes(vk.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &max_prims, &sizes);
    return sizes;
}

void RTScene::buildTriangles(
    const float* vertices, size_t num_vertices, const uint32_t* indices, size_t num_triangles, bool prefer_fast_trace
) {
    requireScene(false, false);
    if (num_vertices == 0 || num_triangles == 0)
        fail("empty triangle mesh");
    for (size_t i = 0; i < 3 * num_triangles; ++i)
        if (indices[i] >= num_vertices)
            fail("triangle index out of range");

    ensureBuffer(tri_vtx_, 12 * num_vertices, kAsInput, true);
    ensureBuffer(tri_idx_, 12 * num_triangles, kAsInput, true);
    vk_.uploadDeviceSlice(tri_vtx_, 0, vertices, 12 * num_vertices);
    vk_.uploadDeviceSlice(tri_idx_, 0, indices, 12 * num_triangles);

    VkAccelerationStructureGeometryKHR geom = {};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = geom.geometry.triangles;
    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = bufferAddress(vk_, tri_vtx_);
    t.vertexStride = 12;
    t.maxVertex = (uint32_t)(num_vertices - 1);
    t.indexType = VK_INDEX_TYPE_UINT32;
    t.indexData.deviceAddress = bufferAddress(vk_, tri_idx_);

    tri_.flags = prefer_fast_trace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                                   : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    const auto sizes = queryBlasSizes(geom, tri_.flags, (uint32_t)num_triangles);
    ensureAccel(tri_, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize);
    tri_.prim_capacity = tri_.prims = (uint32_t)num_triangles;
    tri_.build_scratch = sizes.buildScratchSize;

    if (tlas_.handle == VK_NULL_HANDLE) {
        tlas_.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        const auto ts = queryTlasSizes(tlas_.flags);
        ensureAccel(tlas_, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, ts.accelerationStructureSize);
        tlas_.build_scratch = ts.buildScratchSize;
        ensureBuffer(instances_, 2 * sizeof(VkAccelerationStructureInstanceKHR), kAsInput, true);
        bindTLAS();
    }
    ensureScratch(std::max(tri_.build_scratch, tlas_.build_scratch));

    const bool nested = vk_.isCommandBatchInProgress();
    {
        DeviceGuard dg(&vk_);
        vkCmdResetQueryPool(vk_.command_buffer, query_pool_, 0, kQueries);
        barrier();
        stamp(0);
        recordBlas(tri_, geom, (uint32_t)num_triangles, false);
        barrier();
        stamp(1);
        rebuildTLAS();
        barrier();
        stamp(2);
    }
    stats_.triangle_builds++;
    stats_.triangles = (uint32_t)num_triangles;
    double ms[3];
    if (!nested && readStamps(3, ms)) {
        timings_.aabb_ms = -1.0;
        timings_.blas_ms = ms[1] - ms[0];
        timings_.tlas_ms = ms[2] - ms[1];
        timings_.build_total_ms = ms[2];
    }
}

void RTScene::setGaussianMask(const uint32_t* mask, size_t count) {
    if (mask == nullptr || count == 0) {
        use_eligible_ = false;
        eligible_count_ = 0;
        return;
    }
    ensureBuffer(eligible_, 4 * count);
    vk_.uploadDeviceSlice(eligible_, 0, mask, 4 * count);
    use_eligible_ = true;
    eligible_count_ = count;
}

void RTScene::runAabbKernel(VulkanGSPipelineBuffers& b, size_t n) {
    AabbUniforms u = {(uint32_t)n, use_eligible_ ? 1u : 0u, gauss_k_sigma_, gauss_opacity_min_, gauss_alpha_min_};
    args_.assign({b.xyz_ws.deviceBuffer, b.rotations.deviceBuffer, b.scales_opacs.deviceBuffer,
                  use_eligible_ ? eligible_ : dummy_, aabb_});
    vk_.executeCompute({{n, 256}}, &u, sizeof(u), pl_aabb_, args_);
}

// Shared by buildGaussians / refitGaussians.
bool RTScene::refitGaussians(VulkanGSPipelineBuffers& b, bool force_rebuild) {
    requireScene(false, true);
    return gaussianPass(b, force_rebuild);
}

// Host half of a Gaussian refit: validation and every allocation / driver size query, no command recording.
// `update` requests the in-place UPDATE path; it is taken only when the BLAS was built with ALLOW_UPDATE, the
// primitive count is unchanged and no storage had to be reallocated.
RTScene::GaussPlan RTScene::prepareGaussians(VulkanGSPipelineBuffers& b, bool force_rebuild) {
    requireScene(false, false);
    const size_t n = b.num_splats;
    if (n == 0)
        fail("no splats");
    if (b.xyz_ws.deviceBuffer.buffer == VK_NULL_HANDLE || b.rotations.deviceBuffer.buffer == VK_NULL_HANDLE ||
        b.scales_opacs.deviceBuffer.buffer == VK_NULL_HANDLE)
        fail("splat device buffers are not allocated");
    if (use_eligible_ && eligible_count_ != n)
        fail("Gaussian eligibility mask length does not match the splat count");

    // AABB buffer + BLAS storage are sized for a capacity above the current count, so appends rebuild in place
    const bool grow = n > gauss_.prim_capacity;
    const uint32_t capacity = grow ? (uint32_t)(n + n / 4 + 64) : gauss_.prim_capacity;
    const uint64_t allocs_before = stats_.as_allocations;
    const size_t aabb_before = aabb_.allocSize;
    ensureBuffer(aabb_, 24 * (size_t)capacity, kAsInput, true);

    GaussPlan plan;
    plan.n = (uint32_t)n;
    plan.geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    plan.geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    plan.geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    plan.geom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    plan.geom.geometry.aabbs.data.deviceAddress = bufferAddress(vk_, aabb_);
    plan.geom.geometry.aabbs.stride = 24;

    // the driver size query depends only on (capacity, flags): cache it across refits
    if (gauss_sizes_capacity_ != capacity || gauss_sizes_flags_ != gauss_.flags) {
        gauss_sizes_ = queryBlasSizes(plan.geom, gauss_.flags, capacity);
        gauss_sizes_capacity_ = capacity;
        gauss_sizes_flags_ = gauss_.flags;
    }
    ensureAccel(gauss_, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, gauss_sizes_.accelerationStructureSize);
    gauss_.prim_capacity = capacity;
    gauss_.build_scratch = gauss_sizes_.buildScratchSize;
    gauss_.update_scratch = gauss_sizes_.updateScratchSize;

    const bool reallocated = grow || aabb_.allocSize != aabb_before || stats_.as_allocations != allocs_before;
    plan.update = gauss_allow_update_ && !force_rebuild && !reallocated && n == gauss_.prims &&
                  !(gauss_max_updates_ > 0 && gauss_updates_since_build_ >= gauss_max_updates_);

    if (tlas_.handle == VK_NULL_HANDLE) {
        tlas_.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        const auto ts = queryTlasSizes(tlas_.flags);
        ensureAccel(tlas_, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, ts.accelerationStructureSize);
        tlas_.build_scratch = ts.buildScratchSize;
        ensureBuffer(instances_, 2 * sizeof(VkAccelerationStructureInstanceKHR), kAsInput, true);
        bindTLAS();
    }
    ensureScratch(std::max({gauss_.build_scratch, gauss_.update_scratch, tlas_.build_scratch}));
    return plan;
}

// Recording half: AABB kernel -> BLAS build / UPDATE -> TLAS, one timestamp after each (stamp_index advances 3).
// The caller holds a DeviceGuard and has issued the barrier for the optimizer's / staged writes.
void RTScene::recordGaussians(VulkanGSPipelineBuffers& b, const GaussPlan& plan, uint32_t& stamp_index) {
    runAabbKernel(b, plan.n);
    barrier();
    stamp(stamp_index++);
    recordBlas(gauss_, plan.geom, plan.n, plan.update);
    barrier();
    stamp(stamp_index++);
    rebuildTLAS();
    barrier();
    stamp(stamp_index++);
}

void RTScene::commitGaussians(const GaussPlan& plan) {
    gauss_.prims = plan.n;
    stats_.gaussians = plan.n;
    stats_.gaussian_updatable = gauss_allow_update_;
    if (plan.update) { stats_.gaussian_refits++; gauss_updates_since_build_++; }
    else { stats_.gaussian_builds++; gauss_updates_since_build_ = 0; }
}

bool RTScene::gaussianPass(VulkanGSPipelineBuffers& b, bool force_rebuild) {
    const GaussPlan plan = prepareGaussians(b, force_rebuild);
    const bool nested = vk_.isCommandBatchInProgress();
    uint32_t si = 0;
    {
        DeviceGuard dg(&vk_);
        vkCmdResetQueryPool(vk_.command_buffer, query_pool_, 0, kQueries);
        barrier();  // the optimizer's writes to the splat buffers
        stamp(si++);
        recordGaussians(b, plan, si);
    }
    commitGaussians(plan);
    double ms[4];
    if (!nested && readStamps(4, ms)) {
        timings_.aabb_ms = ms[1] - ms[0];
        timings_.blas_ms = ms[2] - ms[1];
        timings_.tlas_ms = ms[3] - ms[2];
        timings_.build_total_ms = ms[3];
    }
    return plan.update;
}

void RTScene::buildGaussians(
    VulkanGSPipelineBuffers& b, float k_sigma, float opacity_min, bool allow_update, bool prefer_fast_trace,
    float alpha_min, uint32_t max_updates
) {
    requireScene(false, false);
    if (!(k_sigma > 0.0f))
        fail("k_sigma must be positive");
    if (!(alpha_min >= 0.0f) || alpha_min >= 1.0f)
        fail("alpha_min must be in [0, 1)");
    gauss_k_sigma_ = k_sigma;
    gauss_opacity_min_ = opacity_min;
    gauss_alpha_min_ = alpha_min;
    gauss_max_updates_ = max_updates;
    gauss_allow_update_ = allow_update;
    gauss_.flags = (allow_update ? (VkBuildAccelerationStructureFlagsKHR)VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
                                 : (VkBuildAccelerationStructureFlagsKHR)0) |
                   (prefer_fast_trace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                                      : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR);
    // force a fresh, correctly sized structure for the new flags
    {
        HostGuard hg(&vk_);
        destroyAccel(gauss_);
        gauss_.prim_capacity = gauss_.prims = 0;
    }
    // The TLAS still points at the destroyed BLAS until refitGaussians() rebuilds it in the same op.
    gaussianPass(b, /*force_rebuild=*/true);
}

// ---------------------------------------------------------------------------------------------------------------
// queries
// ---------------------------------------------------------------------------------------------------------------

void RTScene::uploadVec3(_VulkanBuffer& dst, const float* data, size_t n) {
    ensureBuffer(dst, 12 * n);
    vk_.uploadDeviceSlice(dst, 0, data, 12 * n);
}

void RTScene::setRays(const float* origins, const float* directions, size_t n) {
    requireScene(false, false);
    uploadVec3(in_o_, origins, n);
    uploadVec3(in_d_, directions, n);
    n_rays_ = n;
}
void RTScene::setPoints(const float* points, size_t n) {
    requireScene(false, false);
    uploadVec3(in_pts_, points, n);
    n_points_ = n;
}
void RTScene::setNormals(const float* normals, size_t n) {
    requireScene(false, false);
    uploadVec3(in_nrm_, normals, n);
}
void RTScene::setCameras(const float* cams, size_t n) {
    requireScene(false, false);
    uploadVec3(in_cam_, cams, n);
    n_cams_ = n;
}
void RTScene::setFreeSpacePoints(const float* points, size_t n) {
    requireScene(false, false);
    uploadVec3(in_fpts_, points, n);
    n_fpts_ = n;
}

// Host half of one query: validation and result sizing (may reallocate; never called inside a recording).
void RTScene::sizeQuery(const BatchQuery& q) {
    switch (q.kind) {
    case QueryKind::NEAREST:
        requireScene(true, false);
        if (n_rays_ == 0)
            fail("no rays uploaded");
        ensureResult(Res::TRI_T, n_rays_, 4);
        ensureResult(Res::TRI_PRIM, n_rays_, 4);
        ensureResult(Res::TRI_INST, n_rays_, 4);
        break;
    case QueryKind::GAUSSIAN:
        requireScene(false, true);
        if (n_rays_ == 0)
            fail("no rays uploaded");
        if (q.alpha_thr < gauss_alpha_min_ * (1.0f - 1e-6f))
            fail("alpha_thr is below the alpha_min the Gaussian BLAS was built for; rebuild with a smaller alpha_min");
        ensureResult(Res::G_T, n_rays_, 4);
        ensureResult(Res::G_IDX, n_rays_, 4);
        ensureResult(Res::G_NRM, n_rays_, 12);
        break;
    case QueryKind::FREE_SPACE:
        requireScene(true, false);
        if (n_fpts_ == 0 || n_cams_ == 0)
            fail("no points / cameras uploaded");
        ensureResult(Res::FS_T, n_fpts_ * n_cams_, 4);
        ensureResult(Res::FS_CLS, n_fpts_ * n_cams_, 4);
        break;
    case QueryKind::DONOR:
        requireScene(false, true);
        if (n_points_ == 0 || q.num_rays == 0)
            fail("no points uploaded / zero rays per point");
        if (q.alpha_thr < gauss_alpha_min_ * (1.0f - 1e-6f))
            fail("alpha_thr is below the alpha_min the Gaussian BLAS was built for; rebuild with a smaller alpha_min");
        ensureResult(Res::DN_IDX, n_points_ * q.num_rays, 4);
        ensureResult(Res::DN_DIST, n_points_ * q.num_rays, 4);
        break;
    }
}

// Recording half of one query: bind the resident buffers and dispatch (callers hold a DeviceGuard).
void RTScene::recordQuery(const VulkanGSPipelineBuffers* b, const BatchQuery& q) {
    auto R = [&](Res r) -> _VulkanBuffer& { return res_[(size_t)r]; };
    switch (q.kind) {
    case QueryKind::NEAREST: {
        NearestUniforms u = {(uint32_t)n_rays_, 0x1u, q.tmin, q.tmax};
        args_.assign({in_o_, in_d_, R(Res::TRI_T), R(Res::TRI_PRIM), R(Res::TRI_INST)});
        vk_.executeCompute({{n_rays_, 256}}, &u, sizeof(u), pl_nearest_, args_);
        break;
    }
    case QueryKind::GAUSSIAN: {
        GaussianUniforms u = {(uint32_t)n_rays_, q.tmin, q.tmax, q.alpha_thr};
        args_.assign({in_o_, in_d_, b->xyz_ws.deviceBuffer, b->rotations.deviceBuffer, b->scales_opacs.deviceBuffer,
                      R(Res::G_T), R(Res::G_IDX), R(Res::G_NRM)});
        vk_.executeCompute({{n_rays_, 256}}, &u, sizeof(u), pl_gauss_, args_);
        break;
    }
    case QueryKind::FREE_SPACE: {
        FreeSpaceUniforms u = {(uint32_t)n_fpts_, (uint32_t)n_cams_, q.eps, q.tmax, q.tmin};
        args_.assign({in_fpts_, in_cam_, R(Res::FS_T), R(Res::FS_CLS)});
        vk_.executeCompute({{n_fpts_ * n_cams_, 256}}, &u, sizeof(u), pl_free_, args_);
        break;
    }
    case QueryKind::DONOR: {
        DonorUniforms u = {(uint32_t)n_points_, q.num_rays, q.tmin, q.tmax, q.alpha_thr, q.phase, q.lift};
        args_.assign({in_pts_, in_nrm_, b->xyz_ws.deviceBuffer, b->rotations.deviceBuffer, b->scales_opacs.deviceBuffer,
                      R(Res::DN_IDX), R(Res::DN_DIST)});
        vk_.executeCompute({{n_points_ * q.num_rays, 256}}, &u, sizeof(u), pl_donor_, args_);
        break;
    }
    }
}

// Single-query ops: sizing, then one timed dispatch (its own submit unless an outer batch is open).
#define RT_SINGLE_QUERY(BUFFERS, SPEC)                                                            \
    {                                                                                             \
        sizeQuery(SPEC);                                                                          \
        const bool nested = vk_.isCommandBatchInProgress();                                       \
        {                                                                                         \
            DeviceGuard dg(&vk_);                                                                 \
            vkCmdResetQueryPool(vk_.command_buffer, query_pool_, 0, kQueries);                    \
            barrier();                                                                            \
            stamp(0);                                                                             \
            recordQuery(BUFFERS, SPEC);                                                           \
            barrier();                                                                            \
            stamp(1);                                                                             \
        }                                                                                         \
        stats_.queries++;                                                                         \
        double ms[2];                                                                             \
        if (!nested && readStamps(2, ms))                                                         \
            timings_.trace_ms = ms[1] - ms[0];                                                    \
    }

void RTScene::traceNearest(float tmin, float tmax) {
    BatchQuery q;
    q.kind = QueryKind::NEAREST;
    q.tmin = tmin;
    q.tmax = tmax;
    RT_SINGLE_QUERY(nullptr, q);
}

void RTScene::traceGaussians(VulkanGSPipelineBuffers& b, float tmin, float tmax, float alpha_thr) {
    BatchQuery q;
    q.kind = QueryKind::GAUSSIAN;
    q.tmin = tmin;
    q.tmax = tmax;
    q.alpha_thr = alpha_thr;
    RT_SINGLE_QUERY(&b, q);
}

void RTScene::freeSpaceCheck(float eps, float tmin, float tmax) {
    BatchQuery q;
    q.kind = QueryKind::FREE_SPACE;
    q.eps = eps;
    q.tmin = tmin;
    q.tmax = tmax;
    RT_SINGLE_QUERY(nullptr, q);
}

void RTScene::donorQuery(
    VulkanGSPipelineBuffers& b, uint32_t num_rays, float tmin, float tmax, float alpha_thr, float phase, float lift
) {
    BatchQuery q;
    q.kind = QueryKind::DONOR;
    q.num_rays = num_rays;
    q.tmin = tmin;
    q.tmax = tmax;
    q.alpha_thr = alpha_thr;
    q.phase = phase;
    q.lift = lift;
    RT_SINGLE_QUERY(&b, q);
}

// ---------------------------------------------------------------------------------------------------------------
// batched tick: staged inputs + refit + queries + readback copies in ONE submit / fence
// ---------------------------------------------------------------------------------------------------------------

void RTScene::ensureStage(size_t bytes) {
    bytes = std::max<size_t>(bytes, 4096);
    if (stage_size_ >= bytes)
        return;
    const size_t capacity = std::max(bytes, stage_size_ + (stage_size_ >> 1));
    HostGuard hg(&vk_);  // the previous staging buffer may still be referenced by an earlier command of an outer batch
    if (stage_buf_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(vk_.device, stage_buf_, nullptr);
        vkFreeMemory(vk_.device, stage_mem_, nullptr);
        stage_buf_ = VK_NULL_HANDLE;
        stage_mem_ = VK_NULL_HANDLE;
        stage_ptr_ = nullptr;
        stage_size_ = 0;
    }
    VkBufferCreateInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = capacity;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(vk_.device, &bi, nullptr, &stage_buf_) != VK_SUCCESS)
        fail("cannot create the batch staging buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk_.device, stage_buf_, &req);
    // prefer HOST_CACHED: readbacks from write-combined memory run at ~100 MB/s (measured ~25 ms for 3 MB)
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = findMemoryType(vk_.physical_device, req.memoryTypeBits, kHost | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type == UINT32_MAX)
        type = findMemoryType(vk_.physical_device, req.memoryTypeBits, kHost);
    VkMemoryAllocateInfo ai = {};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vkAllocateMemory(vk_.device, &ai, nullptr, &stage_mem_) != VK_SUCCESS ||
        vkBindBufferMemory(vk_.device, stage_buf_, stage_mem_, 0) != VK_SUCCESS ||
        vkMapMemory(vk_.device, stage_mem_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        vkDestroyBuffer(vk_.device, stage_buf_, nullptr);
        if (stage_mem_ != VK_NULL_HANDLE)
            vkFreeMemory(vk_.device, stage_mem_, nullptr);
        stage_buf_ = VK_NULL_HANDLE;
        stage_mem_ = VK_NULL_HANDLE;
        fail("cannot allocate the batch staging memory");
    }
    stage_ptr_ = static_cast<char*>(mapped);
    stage_size_ = capacity;
}

// Copies `n` vec3 into the staging buffer at `offset` and records the staging -> device copy (DeviceGuard held).
void RTScene::stageVec3(_VulkanBuffer& dst, const float* data, size_t n, size_t& offset) {
    const size_t bytes = 12 * n;
    std::memcpy(stage_ptr_ + offset, data, bytes);
    VkBufferCopy c = {offset, 0, bytes};
    vkCmdCopyBuffer(vk_.command_buffer, stage_buf_, dst.buffer, 1, &c);
    offset += (bytes + 15) & ~size_t(15);
}

bool RTScene::runBatch(
    VulkanGSPipelineBuffers& b, bool refit, bool force_rebuild, const std::vector<BatchQuery>& queries, bool fetch
) {
    requireScene(false, false);
    if (queries.size() > 4)
        fail("a batch holds at most one query per kind");
    bool seen[4] = {};
    for (const BatchQuery& q : queries) {
        if (seen[(size_t)q.kind])
            fail("a batch holds at most one query per kind");
        seen[(size_t)q.kind] = true;
    }
    const bool nested = vk_.isCommandBatchInProgress();
    if (fetch && nested)
        fail("rt_batch(fetch=True) cannot run inside an outer command batch (results are not complete yet)");

    // ---- host half: every allocation, size query and validation happens before any command is recorded ----------
    GaussPlan plan;
    if (refit)
        plan = prepareGaussians(b, force_rebuild);
    size_t in_bytes = 0;
    auto reserve = [&](size_t n) { in_bytes += (12 * n + 15) & ~size_t(15); };
    for (const BatchQuery& q : queries) {
        switch (q.kind) {
        case QueryKind::GAUSSIAN:
        case QueryKind::NEAREST:
            if (q.origins) {
                if (!q.directions || q.n_rays == 0)
                    fail("rays need origins and directions");
                ensureBuffer(in_o_, 12 * q.n_rays);
                ensureBuffer(in_d_, 12 * q.n_rays);
                n_rays_ = q.n_rays;
                reserve(q.n_rays);
                reserve(q.n_rays);
            }
            break;
        case QueryKind::FREE_SPACE:
            if (q.points) {
                ensureBuffer(in_fpts_, 12 * q.n_points);
                n_fpts_ = q.n_points;
                reserve(q.n_points);
            }
            if (q.cameras) {
                ensureBuffer(in_cam_, 12 * q.n_cams);
                n_cams_ = q.n_cams;
                reserve(q.n_cams);
            }
            break;
        case QueryKind::DONOR:
            if (q.points) {
                if (!q.normals)
                    fail("donor samples need normals");
                ensureBuffer(in_pts_, 12 * q.n_points);
                ensureBuffer(in_nrm_, 12 * q.n_points);
                n_points_ = q.n_points;
                reserve(q.n_points);
                reserve(q.n_points);
            }
            break;
        }
    }
    for (const BatchQuery& q : queries)
        sizeQuery(q);
    batch_out_valid_.fill(false);
    size_t out_bytes = 0;
    auto place = [&](Res r) {
        batch_out_off_[(size_t)r] = in_bytes + out_bytes;
        batch_out_valid_[(size_t)r] = true;
        out_bytes += (res_[(size_t)r].size + 15) & ~size_t(15);
    };
    if (fetch) {
        for (const BatchQuery& q : queries) {
            switch (q.kind) {
            case QueryKind::NEAREST: place(Res::TRI_T); place(Res::TRI_PRIM); place(Res::TRI_INST); break;
            case QueryKind::GAUSSIAN: place(Res::G_T); place(Res::G_IDX); place(Res::G_NRM); break;
            case QueryKind::FREE_SPACE: place(Res::FS_T); place(Res::FS_CLS); break;
            case QueryKind::DONOR: place(Res::DN_IDX); place(Res::DN_DIST); break;
            }
        }
    }
    ensureStage(in_bytes + out_bytes);

    // ---- recording half: one submit, one fence --------------------------------------------------------------------
    uint32_t si = 0;
    uint32_t query_stamp[4] = {};
    {
        DeviceGuard dg(&vk_);
        vkCmdResetQueryPool(vk_.command_buffer, query_pool_, 0, kQueries);
        size_t off = 0;
        for (const BatchQuery& q : queries) {
            switch (q.kind) {
            case QueryKind::GAUSSIAN:
            case QueryKind::NEAREST:
                if (q.origins) {
                    stageVec3(in_o_, q.origins, q.n_rays, off);
                    stageVec3(in_d_, q.directions, q.n_rays, off);
                }
                break;
            case QueryKind::FREE_SPACE:
                if (q.points) stageVec3(in_fpts_, q.points, q.n_points, off);
                if (q.cameras) stageVec3(in_cam_, q.cameras, q.n_cams, off);
                break;
            case QueryKind::DONOR:
                if (q.points) {
                    stageVec3(in_pts_, q.points, q.n_points, off);
                    stageVec3(in_nrm_, q.normals, q.n_points, off);
                }
                break;
            }
        }
        barrier();  // staged inputs + the optimizer's writes to the splat buffers
        stamp(si++);
        if (refit)
            recordGaussians(b, plan, si);
        for (const BatchQuery& q : queries) {
            recordQuery(&b, q);
            barrier();
            query_stamp[(size_t)q.kind] = si;
            stamp(si++);
        }
        if (fetch) {
            for (size_t r = 0; r < (size_t)Res::COUNT; ++r) {
                if (!batch_out_valid_[r])
                    continue;
                VkBufferCopy c = {0, batch_out_off_[r], res_[r].size};
                vkCmdCopyBuffer(vk_.command_buffer, res_[r].buffer, stage_buf_, 1, &c);
            }
        }
    }  // submit + fence wait (unless an outer batch is open)
    if (refit)
        commitGaussians(plan);
    stats_.queries += queries.size();
    double ms[kQueries];
    if (!nested && readStamps(si, ms)) {
        const uint32_t g0 = 1;  // stamp 0 is the start, refit stamps follow
        if (refit) {
            timings_.aabb_ms = ms[g0] - ms[0];
            timings_.blas_ms = ms[g0 + 1] - ms[g0];
            timings_.tlas_ms = ms[g0 + 2] - ms[g0 + 1];
            timings_.build_total_ms = ms[g0 + 2] - ms[0];
        }
        uint32_t prev = refit ? g0 + 2 : 0;
        for (const BatchQuery& q : queries) {
            const uint32_t k = query_stamp[(size_t)q.kind];
            timings_.batch_query_ms[(size_t)q.kind] = ms[k] - ms[prev];
            timings_.trace_ms = ms[k] - ms[prev];
            prev = k;
        }
        timings_.batch_gpu_ms = ms[si - 1] - ms[0];
    }
    return refit && plan.update;
}

void RTScene::batchResult(Res r, void* dst, size_t bytes) const {
    if (!batch_out_valid_[(size_t)r] || bytes > res_[(size_t)r].size)
        fail("result was not fetched by the last batch");
    std::memcpy(dst, stage_ptr_ + batch_out_off_[(size_t)r], bytes);
}

void RTScene::fetch(Res r, void* dst, size_t bytes) {
    vk_.downloadDeviceSlice(res_[(size_t)r], 0, dst, bytes);
}

RTStats RTScene::stats() const {
    RTStats s = stats_;
    s.as_bytes = (size_t)(tri_.storage_size + gauss_.storage_size + tlas_.storage_size);
    s.scratch_bytes = scratch_.allocSize;
    s.aabb_bytes = aabb_.allocSize;
    return s;
}
