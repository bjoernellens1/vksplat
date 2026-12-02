#pragma once

#include <cmath>
#include <cstdint>

namespace vksplat {

struct GpuSubmissionTimestamp {
    uint64_t submission_id = 0;
    uint64_t start_tick = 0, finish_tick = 0, device_anchor_tick = 0;
    uint64_t submit_before_ns = 0, fence_after_ns = 0;
    uint64_t cpu_anchor_ns = 0, sample_before_ns = 0, sample_after_ns = 0;
    uint64_t max_deviation_ns = 0;
    bool query_available = false;
    bool calibration_available = false;
    const char* unavailable_reason = nullptr;

    bool is_correlated(uint32_t valid_bits, double period_ns) const noexcept {
        if (valid_bits == 0 || valid_bits > 64 || !std::isfinite(period_ns) || period_ns <= 0 ||
            submit_before_ns == 0 || fence_after_ns < submit_before_ns ||
            sample_before_ns < fence_after_ns || cpu_anchor_ns < sample_before_ns ||
            sample_after_ns < cpu_anchor_ns) {
            return false;
        }
        const uint64_t half = UINT64_C(1) << (valid_bits - 1);
        const uint64_t mask = half | (half - 1);
        const uint64_t start_age = (device_anchor_tick - start_tick) & mask;
        const uint64_t finish_age = (device_anchor_tick - finish_tick) & mask;
        const auto host_span = static_cast<long double>(sample_after_ns - submit_before_ns);
        if (start_age >= half || finish_age > start_age ||
            host_span + max_deviation_ns >= static_cast<long double>(half) * period_ns) {
            return false;
        }
        const auto submit_age = static_cast<long double>(cpu_anchor_ns - submit_before_ns);
        const auto fence_age = static_cast<long double>(cpu_anchor_ns - fence_after_ns);
        // The driver deviation bounds one shared clock offset for both endpoints.
        const auto device_duration = static_cast<long double>(start_age - finish_age) * period_ns;
        return device_duration <= static_cast<long double>(fence_after_ns - submit_before_ns) &&
               static_cast<long double>(start_age) * period_ns <= submit_age + max_deviation_ns &&
               static_cast<long double>(finish_age) * period_ns + max_deviation_ns >= fence_age;
    }
};

}  // namespace vksplat
