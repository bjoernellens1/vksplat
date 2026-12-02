#pragma once

#include "gs_pipeline.h"
#include "perf_timer.h"

#include <algorithm>
#include <stdexcept>

namespace vksplat::native {

inline constexpr size_t kTransferChunkBytes = 1u << 20;

template<typename Copy>
size_t transferChunks(size_t bytes, Copy copy) {
    size_t count = 0;
    for (size_t offset = 0; offset < bytes;) {
        const size_t size = std::min(kTransferChunkBytes, bytes - offset);
        copy(offset, size);
        offset += size;
        ++count;
    }
    return count;
}

inline void requireSettled(const VulkanGSPipeline::SubmissionProbe& submissions, uint64_t starting_fences,
                           size_t expected) {
    if (submissions.count != expected || PerfTimer::work_counters.fence_waits_total - starting_fences != expected)
        throw std::runtime_error("Measured checkpoint transfers did not settle");
}

}  // namespace vksplat::native
