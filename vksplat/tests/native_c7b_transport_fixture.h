#ifndef VKSPLAT_NATIVE_C7B_TRANSPORT_FIXTURE_H
#define VKSPLAT_NATIVE_C7B_TRANSPORT_FIXTURE_H

#include "vksplat_session.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkSplatC7bFixtureSeedReceiptV1 {
    uint64_t generation;
    uint64_t target_uid;
    uint64_t live_splats;
    uint64_t measured_uid;
    uint64_t verified_uids[4];
    uint32_t opacity_bits;
    uint32_t reserved;
} VkSplatC7bFixtureSeedReceiptV1;

typedef struct VkSplatC7bFixtureEditV1 {
    uint64_t expected_generation;
    uint64_t target_uid;
    uint32_t expected_opacity_bits;
    uint32_t reserved;
} VkSplatC7bFixtureEditV1;

typedef struct VkSplatC7bFixtureEditReceiptV1 {
    uint64_t generation;
    uint64_t committed_uid;
    uint64_t queue_submissions;
    uint64_t backward_dispatches;
    float opacity_before;
    float opacity_after;
    float adam_m_before;
    float adam_v_before;
    float adam_m_after;
    float adam_v_after;
} VkSplatC7bFixtureEditReceiptV1;

/* Fixture library only. Starting with the muted 16-row COLMAP seed at
 * generation 3, create the fixed synthetic prior and measured controls. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_seed_c7b_transport_fixture_v1(
    VkSplatSession *session, VkSplatC7bFixtureSeedReceiptV1 *out
);

/* Execute the stock C7b edit once against the session's single authorized UID.
 * The request and receipt must not overlap. On failure the receipt is unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_apply_c7b_transport_fixture_v1(
    VkSplatSession *session, const VkSplatC7bFixtureEditV1 *input, VkSplatC7bFixtureEditReceiptV1 *out
);

/* Read real Adam buffers at the fixture generation before or after its edit,
 * without running an optimizer. The measured Adam output layout applies. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_c7b_transport_fixture_adam_v1(
    VkSplatSession *session, uint64_t expected_generation, const VkSplatMeasuredAdamOutputV1 *output
);

#ifdef __cplusplus
}
#endif
#endif
