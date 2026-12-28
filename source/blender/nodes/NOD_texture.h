/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_node.hh"

#include "DNA_texture_types.h"
#include "DNA_space_enums.h"
#include "DNA_userdef_types.h"

struct Main;
struct Image;
struct ImageUser;
struct ColorManagedViewSettings;
struct ColorManagedDisplaySettings;

namespace blender {

extern struct bke::bNodeTreeType *ntreeType_Texture;

void ntreeTexCheckCyclics(struct bNodeTree *ntree);
struct bNodeTreeExec *ntreeTexBeginExecTree(struct bNodeTree *ntree);
void ntreeTexEndExecTree(struct bNodeTreeExec *exec);
int ntreeTexExecTree(struct bNodeTree *ntree,
                     struct TexResult *target,
                     const float co[3],
                     short thread,
                     const struct bNode *output,
                     int cfra,
                     int preview,
                     struct MTex *mtex,
                     const bNode *viewer = nullptr);
/* Maximum classic Output resolution per axis. Presets go up to 4096 and custom values are
 * clamped to the same safe limit. */
constexpr int TEX_NODE_OUTPUT_RESOLUTION_MAX = 4096;

/**
 * Resolution of a classic Output node. Invalid/legacy values resolve to 512x512.
 */
void ntreeTexOutputResolution(const bNode *output, int &width, int &height);
/**
 * Decode a stored resolution setting: 128..4096 presets, 0 is the 512 preset and -1 is Custom
 * (\a custom_width x \a custom_height clamped to the safe limit). Invalid values resolve to 512x512.
 */
void ntreeTexResolveResolution(const int resolution,
                               const int custom_width,
                               const int custom_height,
                               int &width,
                               int &height);
/**
 * Resolution of a Viewer node. A Viewer that pins its own resolution uses it; otherwise it
 * inherits the resolution of \a reference_output (512x512 when null).
 */
void ntreeTexViewerResolution(const bNode *viewer,
                              const bNode *reference_output,
                              int &width,
                              int &height);
/** True when the Viewer node pins its own resolution instead of inheriting the reference Output. */
bool ntreeTexViewerResolutionPinned(const bNode *viewer);
/**
 * Default classic Output node: output index 1, otherwise the first Output node.
 */
const bNode *ntreeTexDefaultOutput(const bNodeTree *ntree);
/**
 * First Viewer node, optionally preferring a given node when it is a Viewer.
 */
const bNode *ntreeTexFindViewer(const bNodeTree *ntree, const bNode *preferred = nullptr);
/**
 * Resolution for a given tree: a valid preferred Output, else the default Output, else 512x512.
 */
void ntreeTexTreeResolution(const bNodeTree *ntree,
                            const bNode *preferred_output,
                            int &width,
                            int &height);
/**
 * Resolution carried by the Texture Preview panel: the selected Output, else the default Output.
 */
void ntreeTexPreviewSize(const Tex *tex, int &width, int &height);
/**
 * Monotonic-ish state token for a texture node tree and its referenced nested node trees.
 * Used by preview caches to invalidate only when the evaluated graph changes.
 */
/** Hash dependencies of one output. Use the whole tree for an unknown target. */
uint64_t ntreeTexBranchState(const bNodeTree *tree, int identifier, bool preview);
uint64_t ntreeTexTreeState(const bNodeTree *ntree);
/**
 * Like #ntreeTexTreeState, but excludes preview refresh counters so consumers that update an
 * output's own data-block do not invalidate their input cache just because the tree was tagged.
 */
uint64_t ntreeTexGraphState(const bNodeTree *ntree);
/**
 * Create a private localized copy of a texture for asynchronous preview evaluation.
 * Nested Texture node references are copied recursively as well; all copies are appended to
 * \a r_copies and must be released with #ntreeTexPreviewSnapshotFree.
 */
Tex *ntreeTexPreviewSnapshot(const Tex *tex, Vector<Tex *> &r_copies);
void ntreeTexPreviewSnapshotFree(Vector<Tex *> &copies);

/**
 * Evaluate the requested Viewer, Output or Image Output into an RGBA float image.
 * Without an explicit target all consumers follow #tex_preview_resolve_target.
 * Pixels are scene-linear and premultiplied by alpha when the preview shows transparency.
 * Returns false when cancelled through stop or when the tree cannot be evaluated.
 */
bool ntreeTexPreviewEval(Tex *tex,
                         int width,
                         int height,
                         int cfra,
                         float *r_rect,
                         const bNode *target = nullptr,
                         const bool *stop = nullptr);

/**
 * Bake the branch connected to an Image Output node of a texture node tree into a native
 * image data-block. Reuses the classic procedural evaluator. The image is created on demand,
 * updated in place when owned, and packed in the .blend file.
 */
bool ntreeTexBakeImageOutput(struct Main *bmain,
                             struct bNodeTree *ntree,
                             struct bNode *node,
                             int cfra,
                             struct Image **r_image,
                             char *r_error,
                             size_t r_error_size);



/** Per-texture evaluation backend selection (#Tex::eval_backend). */
enum TexEvalBackendSetting : uint8_t {
  TEX_EVAL_BACKEND_AUTO = 0,
  TEX_EVAL_BACKEND_CPU = 1,
  TEX_EVAL_BACKEND_GPU = 2,
};

/** Backend requested by the global texture evaluation preference, without collapsing GPU to
 * AUTO: the explicit request is preserved so it can be part of the cache identity and reported
 * back through the evaluation diagnostics. */
inline TexEvalBackendSetting tex_eval_backend_setting()
{
  switch (U.texture_eval_backend) {
    case TEX_EVAL_BACKEND_CPU:
      return TEX_EVAL_BACKEND_CPU;
    case TEX_EVAL_BACKEND_GPU:
      return TEX_EVAL_BACKEND_GPU;
    default:
      return TEX_EVAL_BACKEND_AUTO;
  }
}

/** Backend actually used by the last evaluation. */
enum TexEvalBackendUsed : uint8_t {
  TEX_EVAL_USED_NONE = 0,
  TEX_EVAL_USED_CPU = 1,
  TEX_EVAL_USED_GPU = 2,
};

/** Reason why GPU evaluation was not used (diagnostics). */
enum TexEvalFallback : int {
  TEX_EVAL_FALLBACK_NONE = 0,
  TEX_EVAL_FALLBACK_CPU_FORCED = 1,
  TEX_EVAL_FALLBACK_UNSUPPORTED_NODE = 2,
  TEX_EVAL_FALLBACK_CYCLES = 3,
  TEX_EVAL_FALLBACK_NO_GPU_BACKEND = 4,
  TEX_EVAL_FALLBACK_NO_CONTEXT = 5,
  TEX_EVAL_FALLBACK_COMPILE_ERROR = 6,
  TEX_EVAL_FALLBACK_EXEC_ERROR = 7,
  TEX_EVAL_FALLBACK_INVALID_TARGET = 8,
  TEX_EVAL_FALLBACK_EMPTY = 9,
};

/* -------------------------------------------------------------------- */
/** \name Published output contract
 * All consumers (Viewer, Image Output, EEVEE/Cycles materialization, Geometry Nodes) read the
 * published result through this contract and #TexTextureResult. No consumer needs to know the
 * interior of the editor (DNA custom fields, channel packing, evaluator selection).
 * \{ */

/** Node kind that publishes an output of a texture node tree. */
enum TexOutputKind : int {
  TEX_OUTPUT_KIND_OUTPUT = 0,
  TEX_OUTPUT_KIND_IMAGE_OUTPUT = 1,
  TEX_OUTPUT_KIND_VIEWER = 2,
};

/** How the published result represents alpha. The value contract is always straight alpha. */
enum TexOutputAlphaMode : int {
  TEX_OUTPUT_ALPHA_NONE = 0,
  TEX_OUTPUT_ALPHA_STRAIGHT = 1,
  /** RGB is independent of alpha (channel-packed storage, handle level only). */
  TEX_OUTPUT_ALPHA_PACKED = 2,
};

/** Edge addressing of the canonical domain [-1, 1]. */
enum TexOutputEdge : int {
  TEX_OUTPUT_EDGE_CLIP = 0,
  TEX_OUTPUT_EDGE_EXTEND = 1,
  TEX_OUTPUT_EDGE_REPEAT = 2,
};

/** Interpolation used when a consumer samples the published result. */
enum TexOutputInterpolation : int {
  TEX_OUTPUT_INTERP_NEAREST = 0,
  TEX_OUTPUT_INTERP_BILINEAR = 1,
  TEX_OUTPUT_INTERP_BICUBIC = 2,
};

/** Storage precision of the published pixels (handle level, not part of the value contract). */
enum TexOutputPixelFormat : int {
  TEX_OUTPUT_PIXEL_FLOAT = 0,
  TEX_OUTPUT_PIXEL_BYTE = 1,
};

/**
 * Published contract of one output of a texture node tree: value type and channel, resolution,
 * canonical domain, edge addressing, alpha and storage encoding.
 *
 * The *value contract* is always scene-linear, straight alpha and halo free. Encoding decisions
 * (sRGB byte output, packed alpha, byte buffers) belong to the *storage handle* described by
 * #pixel_format / #scene_linear / #encode_srgb and never modify the value contract.
 * Legacy blends may carry zero in unused custom fields: every zero resolves to its default.
 */
struct TexOutputContract {
  int kind = TEX_OUTPUT_KIND_OUTPUT;
  const bNode *node = nullptr;
  /** Unique output identifier inside the tree (bNode::identifier). */
  int identifier = 0;
  /** Legacy texture output index (bNode::custom1), 0 when unassigned. */
  int output_index = 0;
  char name[64] = "";

  /** Published resolution in pixels, clamped to TEX_NODE_OUTPUT_RESOLUTION_MAX. */
  int width = 512;
  int height = 512;
  bool resolution_locked = false;
  bool has_custom_resolution = false;

  /** Canonical node domain mapped to the normalized image [0, 1]. */
  float x_min = -1.0f;
  float x_max = 1.0f;
  float y_min = -1.0f;
  float y_max = 1.0f;
  float z_offset = 0.0f;

  /** Selected channel (#TextureChannel). */
  int channel = 0;
  /** Value socket type published (eNodeSocketDatatype: RGBA, FLOAT or VECTOR). */
  short target_type = 0;

  /** Edge addressing of the canonical domain. */
  int edge_x = TEX_OUTPUT_EDGE_CLIP;
  int edge_y = TEX_OUTPUT_EDGE_CLIP;
  int interpolation = TEX_OUTPUT_INTERP_BILINEAR;
  /** Border/tiling policy of the whole tree. */
  bool tileable = false;

  /** Alpha contract. */
  bool has_alpha = false;
  int alpha_mode = TEX_OUTPUT_ALPHA_NONE;

  /** Storage encoding of the published handle. */
  int pixel_format = TEX_OUTPUT_PIXEL_FLOAT;
  bool scene_linear = true;
  bool encode_srgb = false;

  /** Image Output only: the node owns/bakes a native image data-block. */
  bool owns_image = false;
};

/** Resolve the output node a consumer should read: a valid \a preferred node, else the active
 * Output/Viewer, else the default classic Output. Returns nullptr when the tree has no output. */
const bNode *tex_output_resolve_target(const bNodeTree *ntree, const bNode *preferred);

/**
 * Fill the published contract of \a output. Accepts classic Output, Image Output and Viewer
 * nodes. Returns false with a diagnostic when the node is not an output of \a ntree.
 */
bool tex_output_contract_get(const bNodeTree *ntree,
                             const bNode *output,
                             TexOutputContract &r_contract,
                             char *r_error,
                             size_t r_error_size);

/** Stable digest of the contract fields (used as part of published cache identities). */
uint64_t tex_output_contract_digest(const TexOutputContract &contract);

/* -------------------------------------------------------------------- */
/** \name Viewer display policy
 * One central place that decides how a texture value is converted to display values for the
 * Texture Viewer (Image Editor) and the inline Texture Viewer node thumbnails (Texture Node
 * Editor). The decision is made from the semantics of the value, never from the scene color
 * management, and it is applied only at draw time: stored pixels and published values are never
 * modified.
 * \{ */

/** Semantic of a texture value. Determines the default display transform. */
enum TexOutputSemantic : int {
  /** Scalar or channel-packed data map (height, mask, roughness, AO, ...): show stored values. */
  TEX_OUTPUT_SEMANTIC_DATA = 0,
  /** Color (albedo, tint, procedural color pattern): show with display encoding, no tone map. */
  TEX_OUTPUT_SEMANTIC_COLOR = 1,
  /** Normal vector, shown in its stored encoding (raw, like a Non-Color normal map). */
  TEX_OUTPUT_SEMANTIC_NORMAL = 2,
  /** Coordinate/vector value, shown as stored values (raw). */
  TEX_OUTPUT_SEMANTIC_VECTOR = 3,
};

/** Display transform applied when drawing a texture value in the Texture Viewer. */
enum TexViewerTransform : int {
  /** Stored values shown as-is: no display encoding, no tone mapping, no exposure/gamma. */
  TEX_VIEWER_TRANSFORM_RAW = 0,
  /** Display encoding without tone mapping (sRGB "Standard"): color, unaffected by the scene. */
  TEX_VIEWER_TRANSFORM_SRGB = 1,
  /** The scene color management (view transform, look, exposure, gamma). */
  TEX_VIEWER_TRANSFORM_SCENE = 2,
};

/** Semantic of the value published by an output \a socket of a texture node tree. */
TexOutputSemantic tex_socket_semantic_get(const bNodeTree *ntree, const bNodeSocket *socket);

/** Semantic of the value displayed by \a output (Viewer, Output or Image Output node). */
TexOutputSemantic tex_output_semantic_get(const bNodeTree *ntree, const bNode *output);

/** Semantic of a legacy (non-node) texture data-block. */
TexOutputSemantic tex_texture_semantic_get(const Tex *texture);

/** Resolve the preview branch, without changing the texture's published output. */
const bNode *tex_preview_resolve_target(const Tex *tex);

/** Group instances are ordered from the root to the displayed tree. */
TexViewerTransform tex_preview_transform(const bNodeTree *tree,
                                         const bNode *target,
                                         eTexViewerDisplay display,
                                         Span<const bNode *> instances = {});

/** Stable identifier of a display transform (RNA enum identifier). */
const char *tex_viewer_transform_name(TexViewerTransform transform);

/**
 * Build the color management settings used to draw a texture value with \a transform, from the
 * scene settings (display device and emulation are kept). Shared by the Texture Viewer and the
 * inline Texture Viewer node thumbnails.
 */
void tex_viewer_color_management_get(TexViewerTransform transform,
                                     const ColorManagedViewSettings *scene_view,
                                     const ColorManagedDisplaySettings *scene_display,
                                     ColorManagedViewSettings *r_view,
                                     ColorManagedDisplaySettings *r_display);

/** \} */

/**
 * One socket published by a texture resource to consumer nodes (Shader Editor and Geometry
 * Nodes `ShaderNodeTexProcedural`).
 *
 * A concrete selected Output publishes only its connected channel (Color, Alpha, Value or Vector).
 * With no selection (the selector's Default value), every connected channel of every classic
 * Output of the texture node tree is published in tree order. A channel is published only while
 * its corresponding input on the Output node has a link; unconnected channels are not exposed.
 * Legacy non-node textures publish the historical Color, Value and Alpha sockets.
 */
struct TexPublishedSocket {
  /** Classic Output node that produces this socket. Null for legacy non-node textures. */
  const bNode *output_node = nullptr;
  /** Socket datatype: SOCK_RGBA (Color), SOCK_FLOAT (Value / Alpha) or SOCK_VECTOR. */
  short type = SOCK_RGBA;
  /** True when this socket is the Alpha companion of a Color output. */
  bool alpha = false;
  /** Display name on the consumer node. */
  char name[128] = "";
  /** Stable unique socket identifier (kept when an Output node is renamed). */
  char identifier[64] = "";
};

/**
 * Enumerate the sockets a texture publishes to its consumers, in declaration order.
 * A concrete selected Output keeps the generic channel names (Color/Alpha, Value, Vector).
 * Default (no concrete selection) lists every connected channel of every classic Output,
 * named after its Output node (Alpha as `<name>_Alpha`). Unconnected channels are omitted, so a
 * node tree with no connected Output inputs publishes no sockets. Returns the legacy
 * Color/Value/Alpha set for non-node textures.
 * Pass a classic Output node identifier, or zero for Default. Missing IDs resolve to Default.
 * This function never consults the texture selection.
 */
Vector<TexPublishedSocket> tex_published_sockets_get(const Tex *texture, int output_id);

/** Procedural consumer nodes store a full Output identifier in their two DNA shorts. */
inline int tex_consumer_output_id(const bNode &node)
{
  return (uint32_t(uint16_t(node.custom2)) << 16) | uint16_t(node.custom1);
}

inline void tex_consumer_output_id_set(bNode &node, const int id)
{
  node.custom1 = int16_t(id & 0xffff);
  node.custom2 = int16_t(uint32_t(id) >> 16);
}

/** True when this backend function is available (declared here for contract consumers). */
bool tree_is_tileable(const bNodeTree &ntree);

/**
 * Published result of one texture output: contract, cached image, evaluation state and
 * diagnostics. Consumers sample #image with #image_user; the storage belongs to the texture
 * result cache until released through #tex_material_cache_* / #tex_texture_result_clear.
 */
struct TexTextureResult {
  bool valid = false;
  char error[256] = "";
  TexOutputContract contract;
  const bNode *output_node = nullptr;
  Image *image = nullptr;
  ImageUser *image_user = nullptr;
  int width = 0;
  int height = 0;
  int cfra = 1;
  float z_offset = 0.0f;
  /** Graph state token of the evaluated tree. */
  uint64_t tree_state = 0;
  /** Identity of the cached result (tree state + contract + frame). */
  uint64_t revision = 0;
  uint8_t backend_used = TEX_EVAL_USED_NONE;
  int fallback_reason = TEX_EVAL_FALLBACK_NONE;
};

/**
 * Evaluate and cache the published result of one texture output. \a output may be nullptr to
 * use the resolved target. \a width/\a height <= 0 use the contract resolution. Every consumer
 * receives the same pixels, domain and alpha for the same state.
 */
bool tex_texture_result_get(const struct Tex &texture,
                            const bNode *output,
                            int cfra,
                            int width,
                            int height,
                            float z_offset,
                            TexTextureResult &r_result);

/** Copy published RGBA pixels, sampling bilinearly for a different preview size. */
bool tex_texture_result_copy(const Tex &texture,
                             const bNode &output,
                             int cfra,
                             int width,
                             int height,
                             float *rgba);

/** Drop the auxiliary result storage (Image Output image users). */
void tex_texture_result_clear();

/** \} */

/** Description of one output of a GPU evaluation request. */
struct TexEvalTarget {
  /** Node whose input socket is read (Output, Viewer, Image Output, etc.). */
  const bNode *node = nullptr;
  /** Input socket index read as an RGBA color. */
  int color_input_index = 0;
  /** Optional input socket index read as a float alpha. -1 uses the color alpha. */
  int alpha_input_index = -1;
};

/** Execution domain of a GPU evaluation request. */
struct TexEvalOptions {
  /** Output region size in pixels. */
  int width = 0;
  int height = 0;
  int cfra = 1;
  float z_offset = 0.0f;
  /** Origin of the region inside the full image, and full image size (tile evaluation). */
  int origin_x = 0;
  int origin_y = 0;
  int full_width = 0;
  int full_height = 0;
  /** Procedural coordinate domain mapped to normalized image [0, 1]. */
  float x_min = -1.0f;
  float x_max = 1.0f;
  float y_min = -1.0f;
  float y_max = 1.0f;
};

/** Diagnostics collected during one evaluation. */
struct TexEvalStats {
  /** Backend requested for the evaluation: 0 AUTO, 1 CPU, 2 GPU (see #TexEvalBackendSetting). */
  uint8_t backend_requested = TEX_EVAL_BACKEND_AUTO;
  uint8_t backend_used = TEX_EVAL_USED_NONE;
  int fallback_reason = TEX_EVAL_FALLBACK_NONE;
  int nodes_evaluated = 0;
  bool cache_hit = false;
  double compile_ms = 0.0;
  double eval_ms = 0.0;
  double transfer_ms = 0.0;
  float vram_mb = 0.0f;
};

/** Maximum number of targets evaluated in a single GPU dispatch. */
constexpr int TEX_GPU_MAX_TARGETS = 4;

/**
 * Create the persistent secondary GPU context if needed. Must be called from the main thread
 * before any asynchronous (job) evaluation can use the GPU backend.
 * Returns true when a GPU evaluator is available.
 */
bool tex_gpu_ensure_context();
bool tex_gpu_is_available();

/**
 * Evaluate \a targets of \a ntree using the native GPU backend.
 * Each target writes width*height RGBA floats (scene-linear, straight alpha) to its rect.
 * Returns false (and fills stats/error) when the tree cannot be compiled or executed on GPU;
 * the caller is expected to fall back to the CPU evaluator in that case.
 */
bool tex_gpu_evaluate(bNodeTree *ntree,
                      Span<TexEvalTarget> targets,
                      const TexEvalOptions &options,
                      float *const *r_rects,
                      TexEvalStats *r_stats,
                      char *r_error,
                      size_t error_size);

/** Resolve the requested backend for a texture, taking device/graph support into account. */
bool tex_gpu_graph_supported(bNodeTree *ntree,
                             Span<TexEvalTarget> targets,
                             int *r_fallback_reason = nullptr);

/** Per-node GPU support in texture trees (compute/preview backend, non-material mode). */
bool tex_gpu_node_supported(const bNode *node);

/** Store evaluation diagnostics in the texture runtime (for RNA/UI). */
void tex_gpu_store_stats(Tex *tex, const TexEvalStats &stats, uint8_t backend_used);

/** Drop cached shaders/programs (called on file reload / cache invalidation). */
void tex_gpu_cache_clear();

/** Release the GPU cache and the persistent secondary context (called on Blender exit). */
void tex_gpu_shutdown();

/* -------------------------------------------------------------------- */
/** \name Material evaluation of Texture Node Trees
 * \{ */

/** Materialized float image for one published output of a texture. */
struct TexMaterializedOutput {
  struct Image *image = nullptr;
  struct ImageUser *image_user = nullptr;
  int width = 0;
  int height = 0;
  /** Backend that produced the current pixels (cached along with them). */
  uint8_t backend_used = TEX_EVAL_USED_NONE;
  int fallback_reason = TEX_EVAL_FALLBACK_NONE;
};

/** Evaluate and cache the published output of a texture as a generated float image.
 * The image lifetime is managed by the texture material cache. \a width/height <= 0 use the
 * classic Output node resolution. Returns false with an explicit diagnostic on unsupported
 * trees or evaluation failure. */
bool tex_material_materialize_output(const struct Tex &texture,
                                     const struct bNode &output_node,
                                     int cfra,
                                     int width,
                                     int height,
                                     float z_offset,
                                     TexMaterializedOutput &r_result,
                                     char *r_error,
                                     size_t r_error_size);

/** Process-wide materialized texture output cache counters. Lookups count every request for a
 * cached output, reuses count requests served without regenerating pixels, generations count
 * pixel buffers published into cache entries, invalidations count previously published buffers
 * released because the tree, inputs, image content or evaluation context changed, and releases
 * count entries destroyed when textures are removed or the cache is cleared. */
struct TexMaterializeCacheStats {
  uint64_t lookups = 0;
  uint64_t reuses = 0;
  uint64_t generations = 0;
  uint64_t invalidations = 0;
  uint64_t entry_releases = 0;
  uint64_t buffer_releases = 0;
  uint64_t live_entries = 0;
  uint64_t live_bytes = 0;
};

/** Release all materialized images owned by one texture. */
void tex_material_cache_release_texture(const struct Tex *texture);

/** Release cached pixel buffers whose evaluation depends on \a ntree. Entries stay allocated as
 * empty handles so following evaluations regenerate them in place without invalidating handles
 * already referenced by consumers. */
void tex_material_cache_invalidate_tree(const struct bNodeTree *ntree);

/** Content/state fingerprint of the image datablocks referenced by a tree. Changes to pixels,
 * packed files, generation settings or image metadata alter the fingerprint so materialized
 * outputs and revisions invalidate. */
uint64_t tex_material_tree_dependency_state(const bNodeTree &ntree);

/** Snapshot the materialized cache counters and current allocated pixel memory. */
void tex_material_cache_stats_get(TexMaterializeCacheStats *r_stats);

/** Release every materialized material image (called on cache clear and Blender exit). */
void tex_material_cache_clear();

/** \} */

}  // namespace blender
