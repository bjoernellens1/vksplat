#ifndef VKSPLAT_SESSION_H
#define VKSPLAT_SESSION_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(VKSPLAT_SESSION_BUILD)
#    define VKSPLAT_SESSION_API __declspec(dllexport)
#  else
#    define VKSPLAT_SESSION_API __declspec(dllimport)
#  endif
#else
#  define VKSPLAT_SESSION_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkSplatSession VkSplatSession;
typedef int32_t VkSplatSessionStatus;

enum {
    VKSPLAT_SESSION_OK = 0,
    VKSPLAT_SESSION_INVALID_ARGUMENT = 1,
    VKSPLAT_SESSION_OUT_OF_MEMORY = 2,
    VKSPLAT_SESSION_INTERNAL_ERROR = 3,
    VKSPLAT_SESSION_VULKAN_ERROR = 4,
    VKSPLAT_SESSION_VULKAN_SESSION_ACTIVE = 5,
    VKSPLAT_SESSION_BAD_STATE = 6,
    VKSPLAT_SESSION_STALE_GENERATION = 7,
    VKSPLAT_SESSION_BOOTSTRAP_ERROR = 8,
    VKSPLAT_SESSION_CAPACITY_EXCEEDED = 9,
    VKSPLAT_SESSION_OPTIMIZER_QUARANTINED = 10,
    VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR = 11,
    VKSPLAT_SESSION_RENDER_QUARANTINED = 12,
    VKSPLAT_SESSION_CHECKPOINT_QUARANTINED = 13,
};

VKSPLAT_SESSION_API uint32_t vksplat_session_abi_version(void);
VKSPLAT_SESSION_API uint32_t vksplat_session_abi_minor_version(void);

/* Creates the trainer's host state without a device. Each live session has
 * one serialized caller, which must release it exactly once and keep it alive
 * across reads. Destroy also releases a successfully initialized device. If a
 * failed driver cannot confirm retirement through device, queue, or append
 * fence, destroy retains the quarantined device until process exit. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_create(VkSplatSession **out);
VKSPLAT_SESSION_API void vksplat_session_destroy(VkSplatSession *session);

/* Reads the trainer's map generation. On failure, generation is unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_map_generation(
    const VkSplatSession *session,
    uint64_t *generation
);

typedef struct VkSplatSpirvV1 {
    const char *name;
    const uint32_t *words;
    uint32_t word_count;
} VkSplatSpirvV1;

/* Returns the compiled v1 role at index, or NULL after the last role. */
VKSPLAT_SESSION_API const char *vksplat_session_shader_name_v1(uint32_t index);

/* Returns the v1 roles plus both ordered packed-depth roles, in order. */
VKSPLAT_SESSION_API const char *vksplat_session_ordered_depth_shader_name_v1(uint32_t index);

/* Opens the requested nonnegative Vulkan device ordinal. The caller must
 * authenticate the shader bytes and supply the exact base or ordered
 * packed-depth v1 role list in order.
 * Names are NUL-terminated. Words are aligned and stay readable for this call.
 * The result owns its shader data. Failure leaves *out NULL. Only one C ABI
 * Vulkan session may be active at a time in this library instance. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_create_vulkan_v1(
    int32_t device_ordinal,
    const VkSplatSpirvV1 *shaders,
    uint32_t shader_count,
    VkSplatSession **out
);

typedef struct VkSplatDeviceInfoV1 {
    uint8_t device_uuid[16];
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint32_t queue_family;
    uint64_t initialization_submissions;
    uint64_t train_slots;
    uint64_t validation_slots;
} VkSplatDeviceInfoV1;

/* Returns the selected physical identity and initial work from a ready device
 * session. Host-only sessions and invalid calls leave info unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_device_info_v1(
    const VkSplatSession *session, VkSplatDeviceInfoV1 *info
);

/* Reads the current trainer slot counts of a usable Vulkan session. Output
 * pointers must be aligned and disjoint. Both outputs are unchanged on error. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_live_slots_v1(
    const VkSplatSession *session, uint64_t *train_slots, uint64_t *validation_slots
);

typedef struct VkSplatColmapBootstrapV1 {
    const char *dataset_dir;
    uint32_t dataset_dir_bytes;
    uint64_t expected_generation;
    uint32_t expected_seed_splats;
    float global_scale;
    float init_scale;
    float init_opacity;
} VkSplatColmapBootstrapV1;

typedef struct VkSplatColmapBootstrapReceiptV1 {
    uint64_t map_generation;
    uint64_t first_uid;
    uint64_t last_uid;
    uint64_t queue_submissions;
    uint32_t seed_splats;
    uint32_t train_slots;
    uint32_t validation_slots;
    float world_to_normalized_row_major[16];
} VkSplatColmapBootstrapReceiptV1;

/* Loads a caller-authenticated two-image synthetic COLMAP bootstrap from
 * images/ and sparse/0/. The absolute UTF-8 path is byte-counted without NUL.
 * Uses the incumbent isotropic initial map, eval interval 8 and empty masks.
 * Clears the synthetic training slot and retains the incumbent validation slot.
 * Requires a ready, unseeded device session. No input pointer is retained.
 * Invalid arguments, stale generation and wrong state leave out unchanged.
 * A failure after entering the trainer quarantines map state until destroy. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_bootstrap_colmap_v1(
    VkSplatSession *session,
    const VkSplatColmapBootstrapV1 *bootstrap,
    VkSplatColmapBootstrapReceiptV1 *out
);

typedef struct VkSplatStreamingBootstrapReceiptV1 {
    uint64_t map_generation_before;
    uint64_t map_generation_after;
    uint64_t first_uid;
    uint64_t last_uid;
    uint64_t settled_uploads;
    uint32_t seed_splats;
} VkSplatStreamingBootstrapReceiptV1;

/* Applies the incumbent incremental mapper's zero-opacity parameter reset to
 * all bootstrap rows before any RGB-D admission. UIDs, group assignments and
 * optimizer state are preserved. May be called only once. Failure leaves out
 * unchanged and quarantines the session if native work began. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_mute_bootstrap_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_seed_splats,
    VkSplatStreamingBootstrapReceiptV1 *out
);

typedef struct VkSplatRgbdFrameV1 {
    const char *source_id;
    uint32_t source_id_bytes;
    double timestamp_s;
    uint64_t expected_generation;
    uint64_t expected_train_slot;
    uint32_t width;
    uint32_t height;
    float fx, fy, cx, cy;
    float c2w_row_major[16];
    const uint8_t *rgba;
    uint64_t rgba_bytes;
    const float *depth_m;
    uint64_t depth_values;
} VkSplatRgbdFrameV1;

typedef struct VkSplatRgbdReceiptV1 {
    double timestamp_s;
    uint64_t map_generation_before;
    uint64_t map_generation_after;
    uint64_t train_slot;
    uint64_t train_slots;
    uint64_t settled_copy_submissions;
    uint64_t rgba_bytes;
    uint64_t depth_weight_bytes;
    float world_to_camera_normalized_row_major[16];
} VkSplatRgbdReceiptV1;

/* Appends one owned, calibrated frame to a seeded session. Both arrays are
 * tight and share the registered grid: uint8 RGBA and FP32 metres. Invalid
 * depth samples have zero weight as in set_train_depth. The source identifier
 * length excludes NUL. The caller retains inputs for the duration of the call.
 * Success requires both synchronous copies to settle. Failure leaves out
 * unchanged. A failure during native work quarantines the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_admit_rgbd_v1(
    VkSplatSession *session, const VkSplatRgbdFrameV1 *input, VkSplatRgbdReceiptV1 *out
);

typedef struct VkSplatRgbdU16FrameV1 {
    VkSplatRgbdFrameV1 frame; /* Tight RGBA and calibration. depth_m and depth_values must be zero. */
    uint32_t depth_width;
    uint32_t depth_height;
    const uint16_t *depth_mm;
    uint64_t depth_values;
} VkSplatRgbdU16FrameV1;

typedef struct VkSplatRgbdU16ReceiptV1 {
    VkSplatRgbdReceiptV1 frame;
    uint32_t depth_width;
    uint32_t depth_height;
    uint32_t depth_format; /* 1: native packed millimetres. */
    uint32_t reserved;
} VkSplatRgbdU16ReceiptV1;

/* Appends tight RGB and its registered native-grid uint16 millimetre operand.
 * The caller supplies depth aligned to the RGB optical frame. The trainer
 * uses its incumbent integer image-to-depth lookup and treats zero as missing.
 * Both spans stay valid until synchronous return. The receipt reports the full packed
 * device byte count, including a zero high half-word for odd sample counts.
 * The weight/optimizer policy is unchanged. The FP32 diagnostic and measured
 * checkpoint interfaces cannot export this format. Failure leaves out
 * unchanged. A failure during native work quarantines the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_admit_rgbd_u16_v1(
    VkSplatSession *session, const VkSplatRgbdU16FrameV1 *input, VkSplatRgbdU16ReceiptV1 *out
);

/* Diagnostic readback from a settled slot. Returns tight RGBA8 and
 * interleaved FP32 (metres, weight) from the renderer's device buffers.
 * On failure, both destination spans are unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_rgbd_v1(
    VkSplatSession *session, uint64_t expected_generation, uint64_t slot,
    uint8_t *rgba, uint64_t rgba_bytes, float *depth_weight, uint64_t depth_weight_values
);

typedef struct VkSplatRgbdU16ReadV1 {
    uint64_t expected_generation;
    uint64_t train_slot;
    uint32_t rgb_width, rgb_height;
    uint32_t depth_width, depth_height;
    uint8_t *rgba;
    uint64_t rgba_bytes;
    uint32_t *depth_words;
    uint64_t depth_word_count;
} VkSplatRgbdU16ReadV1;

typedef struct VkSplatRgbdU16ReadReceiptV1 {
    uint64_t map_generation;
    uint64_t train_slot;
    uint64_t settled_copy_submissions;
    uint64_t rgba_bytes;
    uint64_t depth_word_count;
    uint32_t rgb_width, rgb_height;
    uint32_t depth_width, depth_height;
    uint32_t depth_format; /* 1: native packed millimetres. */
    uint32_t reserved;
} VkSplatRgbdU16ReadReceiptV1;

/* Explicit diagnostic readback of tight RGB and packed device words from one
 * registered slot. Expected grid sizes and output lengths must equal the
 * resident values. Each word has two uint16 millimetre samples, low half
 * first, with a zero high half for an odd final sample. Request, receipt and
 * destination spans must be distinct. Failure leaves all outputs unchanged
 * and quarantines the session if native work began. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_rgbd_u16_v1(
    VkSplatSession *session, const VkSplatRgbdU16ReadV1 *input, VkSplatRgbdU16ReadReceiptV1 *out
);

typedef struct VkSplatMeasuredRenderV1 {
    uint64_t expected_generation;
    uint64_t train_slot;
    uint32_t width;
    uint32_t height;
} VkSplatMeasuredRenderV1;

typedef struct VkSplatMeasuredRenderOutputV1 {
    uint64_t pixel_count;
    float *rgb;
    float *depth_expected;
    float *depth_first_surface;
    float *alpha;
} VkSplatMeasuredRenderOutputV1;

typedef struct VkSplatMeasuredRenderReceiptV1 {
    uint64_t train_slot;
    uint64_t map_generation;
    uint64_t queue_submissions;
    uint64_t forward_passes;
    uint64_t backward_dispatches;
    uint64_t tile_intersections;
    uint32_t width;
    uint32_t height;
    float world_to_camera_normalized_row_major[16];
} VkSplatMeasuredRenderReceiptV1;

/* Renders a registered training slot at its admitted grid and the requested
 * map generation. Outputs are row-major FP32, with 3*pixel_count interleaved
 * RGB values and pixel_count values per other span. Both depths are camera-Z
 * in world metres. Inputs, outputs and receipt must be distinct caller-owned
 * spans. Success settles one forward and no backward work. Outputs remain
 * unchanged on failure. A native work failure quarantines the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_render_measured_v1(
    VkSplatSession *session, const VkSplatMeasuredRenderV1 *input,
    const VkSplatMeasuredRenderOutputV1 *output, VkSplatMeasuredRenderReceiptV1 *receipt
);

typedef struct VkSplatCalibratedCameraRenderV1 {
    uint64_t expected_generation;
    uint32_t width;
    uint32_t height;
    float fx;
    float fy;
    float cx;
    float cy;
    float c2w_row_major[16];
} VkSplatCalibratedCameraRenderV1;

/* Renders a calibrated pinhole camera on a seeded map. The row-major rigid
 * camera-to-world pose uses world metres and +Z forward. The camera has no
 * train slot and requires no image input. Success returns train_slot ==
 * UINT64_MAX with the same RGB-D/alpha output layout as render_measured_v1.
 * Argument, generation and known pre-work refusals leave the owner usable.
 * All failures leave output untouched. RENDER_QUARANTINED indicates that
 * native settlement is unproved or the session was already quarantined. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_render_calibrated_camera_v1(
    VkSplatSession *session, const VkSplatCalibratedCameraRenderV1 *input,
    const VkSplatMeasuredRenderOutputV1 *output, VkSplatMeasuredRenderReceiptV1 *receipt
);

typedef struct VkSplatMeasuredAppendV1 {
    uint64_t expected_generation;
    uint64_t train_slot;
    uint64_t splat_count;
    const float *xyz_normalized;
    uint64_t xyz_values;
    const float *sh;
    uint64_t sh_values;
    const float *rotations_wxyz;
    uint64_t rotation_values;
    const float *scales_normalized;
    uint64_t scale_values;
    const float *opacity;
    uint64_t opacity_values;
} VkSplatMeasuredAppendV1;

typedef struct VkSplatMeasuredAppendReceiptV1 {
    uint64_t train_slot;
    uint64_t map_generation_before;
    uint64_t map_generation_after;
    uint64_t live_splats;
    uint64_t settled_submissions;
} VkSplatMeasuredAppendReceiptV1;

/* Appends prepared, normalized measured residuals (active group 3) for the
 * most recently admitted slot, once per slot. Arrays are tightly packed at
 * 3 XYZ, 48 SH, 4 quaternion, 3 linear scale and 1 opacity values per row.
 * Output spans must be distinct and must not alias any input. A complete,
 * settled append returns exactly splat_count UIDs. Failure leaves outputs
 * unchanged. On a mixed map the new rows have measured state 1 and full
 * permissions. Existing UIDs, groups, permissions and Adam moments are
 * retained, new Adam moments are zero, and the optimizer cursor is unchanged.
 * A failure during native work quarantines the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_append_measured_v1(
    VkSplatSession *session, const VkSplatMeasuredAppendV1 *input,
    uint64_t *uids, uint64_t uid_count, VkSplatMeasuredAppendReceiptV1 *out
);

typedef struct VkSplatSpeculativeAppendV1 {
    uint64_t expected_generation, splat_count;
    uint32_t expected_optimizer_step, reserved;
    const float *xyz_normalized;
    uint64_t xyz_values;
    const float *sh;
    uint64_t sh_values;
    const float *rotations_wxyz;
    uint64_t rotation_values;
    const float *scales_normalized;
    uint64_t scale_values;
    const float *opacity;
    uint64_t opacity_values;
} VkSplatSpeculativeAppendV1;

typedef struct VkSplatSpeculativeAppendReceiptV1 {
    uint64_t generation_before, generation_after, live_splats, first_uid, last_uid;
    uint64_t queue_submissions, forward_passes, backward_dispatches;
    uint32_t optimizer_step;
    int32_t group_id;
} VkSplatSpeculativeAppendReceiptV1;

/* Append stock normalized rows, settle a new session-owned IMAGINED group,
 * and return its contiguous stable UIDs. Success advances generation twice
 * without optimization. Refusals leave outputs unchanged. Requests, row
 * arrays and destinations must be distinct caller-owned spans. Status 10
 * indicates uncertain native work and quarantines the handle. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_append_speculative_zero_step_v1(
    VkSplatSession *session, const VkSplatSpeculativeAppendV1 *input,
    uint64_t *uids, uint64_t uid_count, VkSplatSpeculativeAppendReceiptV1 *out
);

typedef struct VkSplatC7bTargetV1 {
    uint64_t expected_generation, uid;
    uint32_t expected_optimizer_step;
    int32_t expected_group;
} VkSplatC7bTargetV1;

typedef struct VkSplatC7bOpacityReceiptV1 {
    uint64_t generation, uid, queue_submissions;
    uint32_t optimizer_step;
    int32_t group_id;
    uint32_t opacity_bits, reserved;
} VkSplatC7bOpacityReceiptV1;

typedef struct VkSplatC7bEditV1 {
    VkSplatC7bTargetV1 target;
    uint32_t expected_opacity_bits, reserved;
} VkSplatC7bEditV1;

typedef struct VkSplatC7bEditReceiptV1 {
    uint64_t generation, committed_uid, queue_submissions, edit_submissions;
    uint64_t forward_passes, backward_dispatches;
    uint32_t optimizer_step;
    int32_t group_id;
    uint32_t opacity_before_bits, opacity_after_bits, adam_m_after_bits, adam_v_after_bits;
} VkSplatC7bEditReceiptV1;

/* Read the actual settled opacity of an eligible UID appended on this handle.
 * Requires the current generation, optimizer cursor and exclusive group. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_c7b_opacity_v1(
    VkSplatSession *session, const VkSplatC7bTargetV1 *input, VkSplatC7bOpacityReceiptV1 *out
);

/* Apply one stock C7b suppression at the exact opacity preimage. Callers must
 * establish causal VERA authority for this UID independently of its group.
 * The resident group and row role are checked again. Eligible priors are
 * legacy IMAGINED, unverified (0), or metric verified (3). Success reaches
 * the exact floor and zeros opacity Adam moments without advancing generation or cursor.
 * queue_submissions includes verification; edit_submissions counts the write
 * interval. Refusals leave the receipt unchanged. Status 10 is quarantine. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_apply_c7b_v1(
    VkSplatSession *session, const VkSplatC7bEditV1 *input, VkSplatC7bEditReceiptV1 *out
);

typedef struct VkSplatMeasuredMapOutputV1 {
    uint64_t splat_count;
    uint64_t *uids;
    float *xyz_normalized;
    float *sh;
    float *rotations_wxyz;
    float *scales_opacity;
    int32_t *device_group_ids;
} VkSplatMeasuredMapOutputV1;

/* Diagnostic snapshot of the settled measured map, including
 * bootstrap rows. splat_count must equal the current live count and cannot
 * exceed 1,048,576. Destinations must be distinct spans of splat_count rows
 * and must not overlap the descriptor. Row widths are 1 UID, 3 XYZ,
 * 48 logical SH, 4 WXYZ, 4 scale/opacity
 * and 1 group ID. Groups and parameters come from actual device buffers.
 * Output arrays stay unchanged on failure, and a failed device read
 * quarantines the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_measured_map_v1(
    VkSplatSession *session, uint64_t expected_generation, const VkSplatMeasuredMapOutputV1 *output
);

enum {
    VKSPLAT_MEASURED_OPTIMIZER_CONCURRENT = 0,
    VKSPLAT_MEASURED_OPTIMIZER_WINDOWED = 1,
    VKSPLAT_MEASURED_OPTIMIZER_EXTENDED_WINDOWED = 2,
    VKSPLAT_MEASURED_OPTIMIZER_STREAMING_WINDOWED = 3,
};

typedef struct VkSplatMeasuredOptimizeV1 {
    uint64_t expected_generation;
    uint64_t train_slot;
    uint32_t optimizer_step;
    uint32_t backward_mode;
} VkSplatMeasuredOptimizeV1;

typedef struct VkSplatMeasuredOptimizeReceiptV1 {
    uint64_t train_slot;
    uint64_t map_generation;
    uint64_t live_splats;
    uint64_t queue_submissions;
    uint64_t forward_passes;
    uint64_t backward_dispatches;
    uint64_t backward_tiles;
    uint64_t tile_intersections;
    uint32_t optimizer_step;
    uint32_t backward_mode;
    float loss_l1;
} VkSplatMeasuredOptimizeReceiptV1;

/* Runs one explicit synchronous RGB optimization step on the latest measured
 * append. Steps start at 1 and advance only after success, with at most one
 * step per appended slot. Windowed modes require a completed deterministic
 * backward receipt. Extended mode uses 960x720. Extended and streaming modes
 * require no legacy group freeze. Streaming mode supports up to 262144 live
 * rows and 16384 raster tiles subject to the signed 32-bit prefix extent.
 * It caps whole-tile windows at the actual tile count and batches at most 8,
 * subject to device limits and the fixed backward scratch budget.
 * A capacity rejection returns
 * CAPACITY_EXCEEDED. A failure during native work quarantines the session and
 * leaves the output unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_optimize_measured_v1(
    VkSplatSession *session, const VkSplatMeasuredOptimizeV1 *input, VkSplatMeasuredOptimizeReceiptV1 *out
);

typedef struct VkSplatMode1ProtectedGroupRowV1 {
    uint64_t uid;
    uint32_t state; /* Legacy IMAGINED (1) or LOCKED (2). */
    uint32_t reserved;
} VkSplatMode1ProtectedGroupRowV1;

typedef struct VkSplatMode1ProtectedGroupsV1 {
    uint64_t expected_generation;
    uint32_t expected_optimizer_step;
    uint32_t reserved;
    uint64_t row_count;
    const VkSplatMode1ProtectedGroupRowV1 *rows;
} VkSplatMode1ProtectedGroupsV1;

typedef struct VkSplatMode1ProtectedGroupsReceiptV1 {
    uint64_t map_generation_before;
    uint64_t map_generation_after;
    uint64_t row_count;
    uint64_t queue_submissions;
    uint32_t optimizer_step;
    uint32_t freeze_flags;
    uint32_t device_group_states[4];
} VkSplatMode1ProtectedGroupsReceiptV1;

/* From the ordinary measured profile, assign unique measured UIDs to fixed
 * legacy groups 1 and 2. Compare the actual device membership and states before
 * and after the edit. The historical setters advance generation twice and
 * retain the current optimizer cursor and per-row permissions.
 * Outputs stay unchanged on refusal. Release an OPTIMIZER_QUARANTINED owner. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_set_mode1_protected_groups_v1(
    VkSplatSession *session, const VkSplatMode1ProtectedGroupsV1 *input,
    VkSplatMode1ProtectedGroupsReceiptV1 *out
);

typedef struct VkSplatTrainSlotOptimizeV1 {
    uint64_t expected_generation;
    uint64_t train_slot;
    uint32_t expected_optimizer_step;
    uint32_t backward_mode;
} VkSplatTrainSlotOptimizeV1;

/* Runs one checked RGB optimizer step on any registered resident train slot.
 * Requires a muted bootstrap and resident measured residuals. The selected
 * slot can be repeated or used without an append at that slot. The expected
 * optimizer step is the exact committed global cursor, initially zero and
 * shared with optimize_measured_v1. Success returns the next committed step.
 * Generation, UID order, permissions and append state stay fixed. Authored
 * legacy groups use Windowed mode. Permission readbacks are outside the
 * optimizer work receipt. Input and output spans must be distinct.
 * All errors leave the output
 * unchanged. Argument, generation, cursor, and known pre-work refusals leave
 * the session usable. OPTIMIZER_QUARANTINED means settlement is unproved
 * or the session was already quarantined; release that session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_optimize_train_slot_v1(
    VkSplatSession *session, const VkSplatTrainSlotOptimizeV1 *input, VkSplatMeasuredOptimizeReceiptV1 *out
);

typedef struct VkSplatTrainSlotDepthOptimizeV1 {
    VkSplatTrainSlotOptimizeV1 step; /* Concurrent (0), or StreamingWindowed (3) with both ordered depth shaders. */
    float depth_weight;
    float depth_huber_delta_m;
} VkSplatTrainSlotDepthOptimizeV1;

typedef struct VkSplatTrainSlotDepthOptimizeReceiptV1 {
    VkSplatMeasuredOptimizeReceiptV1 step;
    float applied_depth_weight;
    float applied_depth_huber_delta_m;
    float depth_loss_scale;
    float depth_inv_scale;
    uint32_t depth_width, depth_height, depth_format, reserved;
} VkSplatTrainSlotDepthOptimizeReceiptV1;

/* Runs one PerSplat step using the selected resident packed-u16 depth
 * slot and positive finite depth weight and Huber delta. StreamingWindowed
 * requires the opt-in shader role list and uses bounded ordered FP32 sums. The existing
 * global optimizer cursor prevents repeating an accepted request. Explicit
 * later work may use the same slot with the new cursor. Applied depth
 * settings are restored after the call. step.loss_l1 is the existing RGB
 * diagnostic. All refusals leave out unchanged. OPTIMIZER_QUARANTINED
 * means the session must be released. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_optimize_train_slot_depth_v1(
    VkSplatSession *session, const VkSplatTrainSlotDepthOptimizeV1 *input,
    VkSplatTrainSlotDepthOptimizeReceiptV1 *out
);

typedef struct VkSplatUidPermissionRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t expected_state, expected_mask, new_state, new_mask, reserved;
} VkSplatUidPermissionRowV1;

typedef struct VkSplatUidPermissionBatchV1 {
    uint64_t expected_generation;
    const VkSplatUidPermissionRowV1 *rows;
    uint32_t row_count, expected_optimizer_step;
} VkSplatUidPermissionBatchV1;

typedef struct VkSplatUidPermissionReceiptV1 {
    uint64_t generation_before, generation_after, queue_submissions;
    uint32_t optimizer_step, committed_count;
} VkSplatUidPermissionReceiptV1;

/* Applies a complete batch of caller-authorized, appearance-only transitions
 * on retained speculative UIDs. Requires the exact current generation, cursor,
 * owned group, raw state and mask preimages. State 3 is METRIC_VERIFIED and
 * the allowed nonzero mask is a subset of 0x38 (opacity and SH). A fresh
 * legacy row uses UINT32_MAX and mask 63 before any explicit masks exist.
 * The first commit installs the mixed profile: zero masks for the muted seed
 * and unverified priors, and full masks for measured rows. Later unverified
 * rows have mask zero. A first batch with row_count == 0 and rows == NULL
 * activates this profile with every prior in state 0 and committed_count 0.
 * Suppressed UIDs are ineligible for promotion. Success advances the
 * generation once and preserves UIDs, groups and the optimizer cursor.
 * Input spans and output must not alias. Refusals leave output unchanged.
 * OPTIMIZER_QUARANTINED means settlement is unproved; release the session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_set_uid_permissions_v1(
    VkSplatSession *session, const VkSplatUidPermissionBatchV1 *input,
    VkSplatUidPermissionReceiptV1 *out
);

typedef struct VkSplatMixedOptimizeReceiptV1 {
    VkSplatTrainSlotDepthOptimizeReceiptV1 depth;
    uint64_t dispatched_rows, dense_rows;
    uint64_t skipped_adam_ops, executed_adam_ops, skipped_grad_ops, executed_grad_ops;
} VkSplatMixedOptimizeReceiptV1;

/* Runs one checked mixed-map step on a resident slot after a permission
 * commit. Concurrent mode (0) supports RGB with both depth settings zero, or
 * packed depth with both settings positive. Active rows derive from the
 * settled masks. Receipt rows are the fused dispatch extent. Shader counters
 * report permission decisions for Adam parameter families and gradient
 * branches on rows with a nonzero differential. These are counts of logical
 * work. The nested step reports raster work and charged submissions. A
 * settled empty view advances the cursor after measuring its background L1,
 * with zero intersections, backward work, fused dispatch rows and Adam ops.
 * Train slot, generation and cursor use the same contract as the checked
 * measured optimizer. All refusals leave output unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_optimize_mixed_train_slot_v1(
    VkSplatSession *session, const VkSplatTrainSlotDepthOptimizeV1 *input,
    VkSplatMixedOptimizeReceiptV1 *out
);

enum {
    VKSPLAT_ADC_ENABLE_SPLIT = 1u << 0,
    VKSPLAT_ADC_ENABLE_PRUNE = 1u << 1,
    VKSPLAT_ADC_ENABLE_ROD_CLAMP = 1u << 2,
    VKSPLAT_ADC_ENABLE_ALL = 7u,
};

typedef struct VkSplatAdcStepConfigV1 {
    uint64_t expected_map_generation;
    float split_grad_thresh;
    float split_scale_thresh;
    float prune_opacity_thresh;
    float max_scale_normalized;
    float max_rod_ratio;
    uint32_t max_splits;
    uint32_t flags;
} VkSplatAdcStepConfigV1;

typedef struct VkSplatAdcStepReceiptV1 {
    uint64_t generation_before, generation_after;
    uint64_t live_splats_before, live_splats_after;
    uint64_t splits_applied, pruned_measured, rods_clamped, protected_priors_untouched;
} VkSplatAdcStepReceiptV1;

/* Measured group 3 only. Split uses the most recent settled concurrent
 * projected gradient at this generation. Scale is linear and normalized.
 * Compaction preserves surviving UIDs independently of their row indices.
 * An edited packet advances generation once and retains the optimizer cursor.
 * A settled no-op keeps the generation. Refusals leave the receipt unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_adc_step_v1(
    VkSplatSession* session, const VkSplatAdcStepConfigV1* config, VkSplatAdcStepReceiptV1* out
);

typedef struct VkSplatCommitOpacityRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t target_opacity_bits;
} VkSplatCommitOpacityRowV1;

typedef struct VkSplatCommitOpacityBatchV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
    uint64_t row_count;
    const VkSplatCommitOpacityRowV1 *rows;
} VkSplatCommitOpacityBatchV1;

typedef struct VkSplatCommitOpacityReceiptV1 {
    uint64_t map_generation;
    uint64_t optimizer_step;
    uint64_t applied_count;
    uint64_t queue_submissions;
} VkSplatCommitOpacityReceiptV1;

/* Batched verify-then-commit opacity update for active prior UIDs.
 * Sets each listed prior UID's linear opacity to target_opacity_bits in one GPU
 * transfer submission (zeroing its opacity Adam moments), bounded strictly below
 * the C7b decay ceiling (0.0001 < target_opacity <= 0.94). Checks generation,
 * optimizer step, speculative group ownership, and non-suppression. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_commit_prior_opacity_v1(
    VkSplatSession *session, const VkSplatCommitOpacityBatchV1 *input,
    VkSplatCommitOpacityReceiptV1 *out
);

typedef struct VkSplatCompactPriorsInputV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
} VkSplatCompactPriorsInputV1;

typedef struct VkSplatCompactPriorsReceiptV1 {
    uint64_t generation_before;
    uint64_t generation_after;
    uint64_t live_splats_before;
    uint64_t live_splats_after;
    uint64_t compacted_prior_rows;
} VkSplatCompactPriorsReceiptV1;

/* Physically compacts/removes previously suppressed (opacity-0) prior rows from
 * the live GPU buffers in one batched compaction pass, preserving all surviving
 * UIDs and advancing map_generation once if at least one row was removed. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_compact_faded_priors_v1(
    VkSplatSession *session, const VkSplatCompactPriorsInputV1 *input,
    VkSplatCompactPriorsReceiptV1 *out
);

typedef struct VkSplatRefinePriorMaskRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t new_mask; /* Nonzero subset of 0x37 (POS|SCALE|ROT|SH_DC|SH_REST; NO opacity bit 0x08). */
} VkSplatRefinePriorMaskRowV1;

typedef struct VkSplatRefinePriorMaskBatchV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
    uint64_t row_count;
    const VkSplatRefinePriorMaskRowV1 *rows;
} VkSplatRefinePriorMaskBatchV1;

typedef struct VkSplatRefinePriorMaskReceiptV1 {
    uint64_t generation_before;
    uint64_t generation_after;
    uint64_t optimizer_step;
    uint64_t applied_count;
    uint64_t queue_submissions;
} VkSplatRefinePriorMaskReceiptV1;

/* Additive ABI 1.2 (I1b): enables position/scale/rotation refinement on active
 * metric-verified (state == 3, non-frozen, non-suppressed) prior UIDs in one
 * batched mask update with Adam moment zeroing, trust-region anchor capture,
 * and post-commit permission readback. Opacity bit (0x08) is forbidden so
 * committed opacity cannot drift past the C7b ceiling. Advances map_generation once. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_set_committed_prior_refine_mask_v1(
    VkSplatSession *session, const VkSplatRefinePriorMaskBatchV1 *input,
    VkSplatRefinePriorMaskReceiptV1 *out
);

typedef struct VkSplatPriorPoseSyncRowV1 {
    uint64_t uid;
    float xyz_normalized[3];
    float scales_normalized[3];
    float rotations_wxyz[4];
    uint32_t clamped_flags; /* bit 0: pos clamped, bit 1: scale clamped */
    uint32_t reserved;
} VkSplatPriorPoseSyncRowV1;

typedef struct VkSplatPriorPoseSyncBatchV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
    float max_drift_normalized; /* > 0 clamps ||xyz - anchor|| <= max_drift_normalized */
    float max_scale_ratio;      /* > 1.0 clamps scale in [anchor/r, anchor*r] */
    uint64_t row_count;
    VkSplatPriorPoseSyncRowV1 *rows; /* in: uid; out: live (post-clamp) pose + clamped_flags */
} VkSplatPriorPoseSyncBatchV1;

typedef struct VkSplatPriorPoseSyncReceiptV1 {
    uint64_t map_generation;
    uint64_t optimizer_step;
    uint64_t synced_count;
    uint64_t clamped_count;
    uint64_t queue_submissions;
} VkSplatPriorPoseSyncReceiptV1;

/* Additive ABI 1.2 (I1b): one batched pose readback + trust-region anchor clamp
 * for registered geo-refined prior UIDs. Clamps position drift and scale ratio
 * against each UID's captured anchor, writes back clamped rows in one transfer
 * (zeroing clamped Adam moments), and returns live poses to keep host caches fresh. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_sync_and_clamp_refined_priors_v1(
    VkSplatSession *session, VkSplatPriorPoseSyncBatchV1 *input,
    VkSplatPriorPoseSyncReceiptV1 *out
);

typedef enum VkSplatMeasuredSplatStateV1 {
    VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN = 1,
    VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE = 5,
} VkSplatMeasuredSplatStateV1;

/* Additive ABI 1.3: configures the per-splat state stamped on newly appended
 * measured rows in mixed mode. Default is VKSPLAT_MEASURED_SPLAT_STATE_LEGACY_UNCERTAIN (1)
 * for bit-identical compatibility with earlier builds; set to
 * VKSPLAT_MEASURED_SPLAT_STATE_MEASURED_FREE (5) so mixed-mode measured splats
 * receive full 1.0x opacity LR and MCMC/ADC pruning eligibility matching measured-only runs.
 * Pure host configuration (zero GPU syncs); must be called before any measured or
 * speculative rows are appended. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_set_measured_splat_state_v1(
    VkSplatSession *session, uint32_t measured_splat_state
);

VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_measured_splat_state_v1(
    const VkSplatSession *session, uint32_t *out_measured_splat_state
);

enum {
    VKSPLAT_VERA_BATCH_FLAG_VERIFY_PREIMAGE = 1u << 0,
    VKSPLAT_VERA_BATCH_FLAG_GPU_TIMESTAMPS = 1u << 1,
};

typedef struct VkSplatVeraSuppressRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t expected_opacity_bits; /* 0 = skip host opacity preimage check; nonzero = must reach C7b floor */
} VkSplatVeraSuppressRowV1;

typedef struct VkSplatVeraPromoteRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t expected_state;
    uint32_t expected_mask;
    uint32_t new_state; /* Must be 3 (METRIC_VERIFIED). */
    uint32_t new_mask;  /* Nonzero subset of 0x38 (appearance-only). */
    uint32_t reserved;
} VkSplatVeraPromoteRowV1;

typedef struct VkSplatVeraCommitOpacityRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t target_opacity_bits; /* (1e-4, 0.94] */
} VkSplatVeraCommitOpacityRowV1;

typedef struct VkSplatVeraRefineMaskRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t new_mask; /* Nonzero subset of 0x37 (NO opacity bit 0x08). */
} VkSplatVeraRefineMaskRowV1;

typedef struct VkSplatVeraBatchInputV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
    uint64_t suppress_count;
    const VkSplatVeraSuppressRowV1 *suppress_rows;
    uint64_t promote_count;
    const VkSplatVeraPromoteRowV1 *promote_rows;
    uint64_t commit_opacity_count;
    const VkSplatVeraCommitOpacityRowV1 *commit_opacity_rows;
    uint64_t refine_mask_count;
    const VkSplatVeraRefineMaskRowV1 *refine_mask_rows;
    uint32_t flags;
    uint32_t reserved;
} VkSplatVeraBatchInputV1;

typedef struct VkSplatVeraBatchReceiptV1 {
    uint64_t generation_before;
    uint64_t generation_after;
    uint64_t optimizer_step;
    uint64_t suppressed_count;
    uint64_t promoted_count;
    uint64_t committed_opacity_count;
    uint64_t refined_mask_count;
    uint64_t queue_submissions;
    uint64_t fence_waits;
    uint64_t scatter_dispatches;
    uint64_t host_upload_bytes;
    double gpu_time_ms;
} VkSplatVeraBatchReceiptV1;

/* Additive ABI 1.4: applies an entire frame or epoch of VERA verdicts
 * (C7b suppressions, appearance-only promotions, commit-opacity updates,
 * and geometry refine-mask + anchor-capture + geo-moment-zero edits)
 * in ONE packed upload, ONE scatter dispatch (mcmc_decay_opacity_rows),
 * and ONE Vulkan submission/fence wait. Zero per-UID submissions or waits.
 * Host resolves semantic order before upload (suppress < promote < commit < refine;
 * overlapping suppress+promote or suppress+commit fails closed with BAD_STATE;
 * promote+refine on the same UID writes the final refine mask once).
 * Advances map_generation once if promote_count > 0 || refine_mask_count > 0. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_apply_vera_batch_v1(
    VkSplatSession *session, const VkSplatVeraBatchInputV1 *input,
    VkSplatVeraBatchReceiptV1 *out
);

typedef struct VkSplatPriorOpacityReadRowV1 {
    uint64_t uid;
    int32_t expected_group;
    uint32_t opacity_bits; /* out: live device opacity bits */
} VkSplatPriorOpacityReadRowV1;

typedef struct VkSplatPriorOpacityReadBatchV1 {
    uint64_t expected_generation;
    uint64_t expected_optimizer_step;
    uint64_t row_count;
    VkSplatPriorOpacityReadRowV1 *rows;
} VkSplatPriorOpacityReadBatchV1;

/* Additive ABI 1.4: batched sparse readback of live device opacity bits for
 * speculative/verified prior UIDs in ONE Vulkan submission. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_prior_opacities_v1(
    VkSplatSession *session, VkSplatPriorOpacityReadBatchV1 *input,
    uint64_t *out_queue_submissions
);

typedef struct VkSplatProvenanceCountersOutputV1 {
    uint64_t splat_count;
    uint64_t *uids;               /* out: live UID per row (splat_count) */
    uint32_t *n_frames_visible;   /* out: visible forward count per row (splat_count) */
    uint32_t *n_opt_steps;        /* out: nonzero-grad optimizer step count per row (splat_count) */
} VkSplatProvenanceCountersOutputV1;

typedef struct VkSplatSplitLineagePairV1 {
    uint64_t child_uid;
    uint64_t parent_uid;
} VkSplatSplitLineagePairV1;

/* Additive ABI 1.5 (W14): enables/disables opt-in GPU per-splat provenance
 * counters (2 x u32 = 8 B/splat; plain RMW in projection_forward and
 * fused_projection_backward_optimizer with zero atomics and zero extra dispatches).
 * Default is disabled (0). Pure host configuration (zero GPU syncs). */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_set_provenance_counters_v1(
    VkSplatSession *session, uint32_t enabled
);

VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_get_provenance_counters_enabled_v1(
    const VkSplatSession *session, uint32_t *out_enabled
);

/* Additive ABI 1.5 (W14): batched readback of live GPU provenance counters
 * (n_frames_visible and n_opt_steps) plus live UIDs in ONE Vulkan transfer
 * submission (8 B * splat_count). Call only at checkpoints, export, or explicit
 * query — never in the frame/step hot path. Failure leaves outputs unchanged. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_provenance_counters_v1(
    VkSplatSession *session, uint64_t expected_generation,
    const VkSplatProvenanceCountersOutputV1 *output
);

/* Additive ABI 1.5 (W14): pure host read of (child_uid, parent_uid) split pairs
 * emitted by the most recent vksplat_session_adc_step_v1 at expected_generation.
 * Zero GPU work or syncs. If pairs == NULL and pair_capacity == 0, writes the
 * required count to *out_pair_count and returns OK. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_last_adc_lineage_v1(
    const VkSplatSession *session, uint64_t expected_generation,
    VkSplatSplitLineagePairV1 *pairs, uint64_t pair_capacity, uint64_t *out_pair_count
);

typedef struct VkSplatMeasuredAdamOutputV1 {
    uint64_t splat_count;
    uint64_t sh_values;
    float *xyz;
    float *sh_first;
    float *sh_second;
    float *rotations;
    float *scales_opacity;
} VkSplatMeasuredAdamOutputV1;

/* Reads the five raw settled Adam buffers after the last optimized slot.
 * XYZ uses 6 FP32 values per row and rotation and scale/opacity use 8 each.
 * Both SH spans contain sh_values floats in the device's padded layout.
 * Destination arrays and the descriptor must not overlap. On failure all
 * destination arrays remain untouched. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_measured_adam_v1(
    VkSplatSession *session, uint64_t expected_generation, uint64_t train_slot,
    const VkSplatMeasuredAdamOutputV1 *output
);

/* Reads the same raw Adam spans at an exact successful optimizer boundary,
 * independently of admission and append slots. The session's current map
 * generation and positive committed optimizer cursor must match that boundary.
 * Following a map-generation change, optimize again before requesting a
 * snapshot. All spans, including the output descriptor, must be disjoint.
 * Failures leave all destination arrays untouched. OPTIMIZER_QUARANTINED
 * means native settlement is unproved or the session was already quarantined. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_adam_at_cursor_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    const VkSplatMeasuredAdamOutputV1 *output
);

/* Diagnostic raw Adam readback for a settled map with checked speculative
 * rows. Uses the current generation and cursor, including cursor zero, and
 * verifies resident group membership against the session's UID ownership.
 * Only synchronous transfer readbacks are recorded. The layout and disjoint
 * span rules are those of read_adam_at_cursor_v1. All destination arrays
 * remain untouched on failure. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_read_speculative_adam_at_boundary_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    const VkSplatMeasuredAdamOutputV1 *output
);

typedef int32_t (*VkSplatCheckpointReadAtV1)(void* context, uint64_t offset, uint8_t* output, uint64_t byte_count);
typedef int32_t (*VkSplatCheckpointWriteV1)(void* context, const uint8_t* input, uint64_t byte_count);
typedef int32_t (*VkSplatCheckpointVerifySlotV1)(void* context, uint64_t train_slot,
                                                 const char* source_id, uint32_t source_id_bytes);

typedef int32_t (*VkSplatCheckpointVerifyPackedSlotV1)(void* context, uint64_t train_slot,
    const char* source_id, uint32_t source_id_bytes, uint32_t rgb_width, uint32_t rgb_height,
    uint32_t depth_width, uint32_t depth_height);

typedef struct VkSplatMeasuredCheckpointInfoV1 {
    uint64_t native_bytes;
    uint64_t map_generation;
    uint64_t live_splats;
    uint64_t train_slots;
    uint64_t validation_slots;
    uint64_t last_append_slot;
    uint64_t last_optimized_slot;
    uint64_t last_optimized_append_slot;
    uint64_t last_optimized_generation;
    uint64_t last_uid;
    uint64_t next_uid;
    uint64_t last_timestamp_bits;
    uint32_t optimizer_step;
    uint32_t muted_seed_splats;
    float world_to_normalized_row_major[16];
    float scene_scale;
    uint32_t reserved;
} VkSplatMeasuredCheckpointInfoV1;

/* Checkpoint callbacks return zero on success and must not re-enter the session.
 * Reads and writes request at most 1 MiB per callback. The reader must supply
 * stable, authenticated bytes across validation and restore. The verifier is
 * called once per slot in order in each preflight. Validation requires no
 * session or Vulkan. Restore takes a fresh unpublished, muted seed candidate
 * and requires an exact match to the caller's expected boundary before any
 * uploads. An incompatible boundary fails with BAD_STATE. Failed calls leave
 * the output descriptor untouched. Release any CHECKPOINT_QUARANTINED session. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_checkpoint_info_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatMeasuredCheckpointInfoV1 *out
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_write_checkpoint_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatCheckpointWriteV1 write, void* context
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_validate_checkpoint_v1(
    uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at, VkSplatCheckpointVerifySlotV1 verify_slot,
    void* context, VkSplatMeasuredCheckpointInfoV1 *out
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_restore_checkpoint_v2(
    VkSplatSession *candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifySlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1 *expected, VkSplatMeasuredCheckpointInfoV1 *out
);

typedef struct VkSplatMeasuredCheckpointWorkV1 {
    uint64_t queue_submissions;
    uint64_t fence_waits;
    uint64_t forward_passes;
    uint64_t backward_dispatches;
} VkSplatMeasuredCheckpointWorkV1;

/* Checked restore with a settled work receipt. Queue submissions count
 * checked transfers. Fence and render counters cover the transfer and
 * publication interval, excluding seed initialization and host preflight.
 * Unexpected forward/backward work quarantines the candidate. Both disjoint
 * outputs are required and remain unchanged on failure. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_restore_checkpoint_v3(
    VkSplatSession *candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifySlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1 *expected, VkSplatMeasuredCheckpointInfoV1 *out,
    VkSplatMeasuredCheckpointWorkV1 *work
);

/* Distinct packed profile. Every historical slot must be format 1 with
 * exact packed u16 millimetres on its registered depth grid. Odd final words
 * require zero in the upper half. The same callback, preflight, and work
 * settlement rules apply. Loss policy belongs to the calling application. */
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_packed_checkpoint_info_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatMeasuredCheckpointInfoV1 *out
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_write_packed_checkpoint_v1(
    VkSplatSession *session, uint64_t expected_generation, uint32_t expected_optimizer_step,
    VkSplatCheckpointWriteV1 write, void* context
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_validate_packed_checkpoint_v1(
    uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at, VkSplatCheckpointVerifyPackedSlotV1 verify_slot,
    void* context, VkSplatMeasuredCheckpointInfoV1 *out
);
VKSPLAT_SESSION_API VkSplatSessionStatus vksplat_session_restore_packed_checkpoint_v1(
    VkSplatSession *candidate, uint64_t native_bytes, VkSplatCheckpointReadAtV1 read_at,
    VkSplatCheckpointVerifyPackedSlotV1 verify_slot, void* context,
    const VkSplatMeasuredCheckpointInfoV1 *expected, VkSplatMeasuredCheckpointInfoV1 *out,
    VkSplatMeasuredCheckpointWorkV1 *work
);

#ifdef __cplusplus
}
#endif
#endif
