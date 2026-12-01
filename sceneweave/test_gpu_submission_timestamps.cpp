#include "../vksplat/src/gpu_submission_timestamps.h"

#include <cassert>
#include <limits>

using vksplat::GpuSubmissionTimestamp;

int main() {
    GpuSubmissionTimestamp sample;
    sample.start_tick = 250;
    sample.finish_tick = 253;
    sample.device_anchor_tick = 3;
    sample.cpu_anchor_ns = 1200;
    sample.max_deviation_ns = 4;
    sample.submit_before_ns = 1050;
    sample.fence_after_ns = 1180;
    sample.sample_before_ns = 1190;
    sample.sample_after_ns = 1210;
    assert(sample.is_correlated(8, 10.0));

    auto invalid = sample;
    invalid.finish_tick = 200;
    assert(!invalid.is_correlated(8, 10.0));
    invalid = sample;
    invalid.sample_after_ns = sample.submit_before_ns + 1280;
    assert(!invalid.is_correlated(8, 10.0));
    invalid = sample;
    invalid.cpu_anchor_ns = 1188;
    assert(!invalid.is_correlated(8, 10.0));
    invalid = sample;
    invalid.submit_before_ns = 1140;
    assert(!invalid.is_correlated(8, 10.0));
    invalid = sample;
    invalid.submit_before_ns = 1111;
    invalid.fence_after_ns = 1139;
    assert(!invalid.is_correlated(8, 10.0));
    assert(!sample.is_correlated(0, 10.0));
    assert(!sample.is_correlated(8, std::numeric_limits<double>::quiet_NaN()));

    sample.start_tick = std::numeric_limits<uint64_t>::max() - 5;
    sample.finish_tick = std::numeric_limits<uint64_t>::max() - 2;
    assert(sample.is_correlated(64, 10.0));
}
