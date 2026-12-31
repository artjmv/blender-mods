/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

#include "node_texture_profiler.hh"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"  // IWYU pragma: export

#include "node_texture_register.hh"  // IWYU pragma: export

#include "BLT_translation.hh"  // IWYU pragma: export

#include "RE_texture.h"

namespace blender {

struct bNodeThreadStack;
struct bNodeSocket;

namespace texture_flood_fill {
struct FloodFillData;
}

/** Cached extrema of an Auto Levels node (MSK04) for the current evaluation context. The
 * context lives for one bake/preview/materialization pass, so changing a single input extremum
 * between passes creates a fresh cache and always re-evaluates. */
struct TexAutoLevelsEntry {
  const bNode *node = nullptr;
  int width = 0;
  int height = 0;
  int cfra = 0;
  int method = 0;
  float min_rgb[3] = {0.0f, 0.0f, 0.0f};
  float max_rgb[3] = {0.0f, 0.0f, 0.0f};
};

struct TexBevelField {
  const bNode *node = nullptr;
  int width = 0, height = 0;
  float threshold = 0;
  std::unique_ptr<std::once_flag[]> ready;
  /* Mask minus threshold per pixel (sign denotes foreground). */
  std::vector<float> phi;
  /* Distance in pixels from each pixel to the nearest horizontal contour crossing on its row;
   * subpixel reconstruction of the mask/threshold isovalue. */
  std::vector<float> row_dx;
};

/** One materialized intermediate grid (e.g. a filter node input or its edge field).
 * Immutable once published into a TexEvalGridSlot. */
struct TexEvalGridBuffer {
  int width = 0;
  int height = 0;
  /* Number of interleaved float channels per grid cell. Scalar grids use 1; RGBA grids use 4
   * with channel c of cell (px, py) stored at (py * width + px) * channels + c. */
  int channels = 1;
  std::vector<float> values;
};

struct TexEvalGridSlot {
  std::mutex mutex;
  std::shared_ptr<const TexEvalGridBuffer> buffer;
};

/* Shared build slot for the Bucket Fill Core analysis: the first thread to ask for a node's
 * analysis builds it (sampling the grid in parallel); concurrent pixel threads wait on the
 * shared future instead of duplicating the O(N) build. */
struct FloodFillAnalysisSlot {
  std::promise<std::shared_ptr<const texture_flood_fill::FloodFillData>> promise;
  std::shared_future<std::shared_ptr<const texture_flood_fill::FloodFillData>> future;
  FloodFillAnalysisSlot() : future(promise.get_future()) {}
};

struct TexEvalCache {
  std::vector<std::unique_ptr<TexBevelField>> bevel_fields;
  std::mutex mutex;
  std::vector<TexAutoLevelsEntry> auto_levels;
  /* Materialized intermediate grids of this evaluation pass, keyed by owner node, kind,
   * resolution, frame and z offset. Filter nodes such as Edge Detect sample the same grid cell
   * many times per output pixel and across neighboring pixels; a materialized float grid keeps
   * the upstream graph evaluated once per grid cell and removes per-probe cache lookups. */
  std::mutex grid_mutex;
  std::unordered_map<uint64_t, std::shared_ptr<TexEvalGridSlot>> grid_slots;
  /* Bucket Fill Core (REG01) global connected-component analyses for this pass, keyed by owner
   * node. One analysis per node serves every output socket and every pixel of the pass; the
   * cache lifetime is the pass, so input/prop changes in later passes re-analyse. Recursive:
   * the build (held under this lock so concurrent pixel threads cannot duplicate it) samples
   * upstream inputs, which may contain other Flood Fill nodes on the same thread. */
  std::recursive_mutex flood_fill_mutex;
  std::unordered_map<const void *, std::shared_ptr<const texture_flood_fill::FloodFillData>>
      flood_fill_analyses;
  std::unordered_map<const void *, std::shared_ptr<FloodFillAnalysisSlot>>
      flood_fill_slots;
};

/** Kind of intermediate value in the evaluation grid cache. Part of the cache identity so
 * different intermediate functions of the same node do not alias. */
enum TexEvalGridKind : int {
  TEX_EVAL_GRID_COLOR = 0,
  TEX_EVAL_GRID_EDGE = 1,
  /* Scalar field (e.g. the Slope input of Slope Blur). */
  TEX_EVAL_GRID_VALUE = 2,
  /* Interleaved RGBA grid (4 channels per cell). */
  TEX_EVAL_GRID_RGBA = 3,
};

/** Build the cache key of one grid evaluation of \a owner (a node pointer). */
uint64_t tex_eval_grid_key(const void *owner,
                           TexEvalGridKind kind,
                           int px,
                           int py,
                           int grid_width,
                           int grid_height,
                           int resolution_x,
                           int resolution_y,
                           int cfra,
                           float z_offset);

/** Return (materializing once per pass) the float grid identified by \a owner, \a kind,
 * dimensions, resolution, frame and z offset. \a fill populates \a values with
 * width * height * channels interleaved samples and returns false when cancelled; a cancelled
 * fill is not cached. Returns null when \a cache is null, a dimension is non-positive or the
 * fill was cancelled. */
using TexEvalGridFill = std::function<bool(std::vector<float> &values)>;
std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_get(TexEvalCache *cache,
                                                           const void *owner,
                                                           TexEvalGridKind kind,
                                                           int width,
                                                           int height,
                                                           int resolution_x,
                                                           int resolution_y,
                                                           int cfra,
                                                           float z_offset,
                                                           const TexEvalGridFill &fill,
                                                           int channels = 1);

struct TexCallData {
  TexResult *target;
  /* float[3] */
  const float *co;

  const bNode *viewer = nullptr;
  bool do_preview;
  bool do_manage;
  short thread;
  /** Output node selected for this evaluation. Null skips classic outputs during preview. */
  const bNode *output = nullptr;
  int cfra;

  const MTex *mtex;
  TexEvalCache *eval_cache = nullptr;
};

struct TexParams {
  const float *co;
  const float *previewco;
  int cfra;

  /* optional. we don't really want these here, but image
   * textures need to do mapping & color correction */
  const MTex *mtex;

  /* Optional resolution of the image being evaluated. Consumers that bake or preview a pixel
   * grid (Image Output, Viewer) fill these so pixel-sized operators (Blur, Bilateral Blur,
   * Dilate/Erode, Filter) express radii in real output pixels. Zero means the consumer did not
   * provide a resolution and those operators fall back to their 1024x1024 reference grid. */
  int resolution_x = 0;
  int resolution_y = 0;

  /* Optional per-pass cache shared by every pixel/thread of one evaluation. */
  TexEvalCache *eval_cache = nullptr;
};

using TexFn = void (*)(float *out, TexParams *params, bNode *node, bNodeStack **in, short thread);

/** Same as #tex_eval_grid_get, but materializes a private grid when no shared evaluation cache
 * is available (classic per-pixel callers). Returns null only when cancelled or the dimensions
 * are invalid. */
std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_get_or_local(
    const TexParams *params,
    bNode *node,
    TexEvalGridKind kind,
    int width,
    int height,
    int channels,
    const TexEvalGridFill &fill);

/** Materialize an RGBA input stack once per evaluation grid cell. Filter nodes that read the
 * same upstream cells from many output pixels use this so the upstream graph is evaluated once
 * per cell instead of once per tap. */
std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_materialize_rgba(const TexParams *params,
                                                                    bNode *node,
                                                                    bNodeStack *in,
                                                                    short thread,
                                                                    int width,
                                                                    int height);

extern thread_local std::vector<TexProfilerGroup> tex_profiler_cpu_groups;

struct TexDelegate {
  std::string profiler_key;
  std::vector<TexProfilerGroup> profiler_groups;
  TexCallData *cdata;
  TexFn fn;
  bNode *node;
  bNodeStack *in[MAX_SOCKET];
  int type;
};

bool tex_eval_is_cancelled();
void tex_eval_set_cancel_source(const bool *stop);
const bool *tex_eval_get_cancel_source();

bool tex_node_poll_default(const bke::bNodeType *ntype,
                           const bNodeTree *ntree,
                           const char **r_disabled_hint);
/* Legacy nodes: kept registered (existing trees load/evaluate) but hidden
 * from add/search menus. */
bool tex_node_poll_hidden(const bke::bNodeType *ntype,
                          const bNodeTree *ntree,
                          const char **r_disabled_hint);
void tex_node_type_base(bke::bNodeType *ntype,
                        UString idname,
                        std::optional<int16_t> legacy_type = std::nullopt);

/** Set up the output socket of a true signed-distance generator: labeled "SDF" and drawn in the
 * turquoise signed-distance color. The socket keeps its Float type and its legacy identifier
 * ("Distance") so existing links, saved files and consumers that look sockets up by name remain
 * compatible. */
void tex_sdf_output_socket_init(bNodeSocket *socket);

/** Whether the generator node complements its Mask and signed distance outputs (#NodeTexBase). */
bool tex_generator_invert_get(const bNode *node);

void tex_input_rgba(float *out, bNodeStack *in, TexParams *params, short thread);
void tex_input_vec(float *out, bNodeStack *in, TexParams *params, short thread);
/**
 * Evaluate \a in and convert it to \a target_type. Float outputs convert Color sources using
 * the mean RGB, matching the legacy Value semantics. Vector outputs keep raw XYZ components.
 */
void tex_input_channel(float *out,
                       bNodeStack *in,
                       eNodeSocketDatatype target_type,
                       TexParams *params,
                       short thread);
float tex_input_value(bNodeStack *in, TexParams *params, short thread);
/** Whether \a socket has an active (not muted) link that feeds it a value. Unlinked and muted
 * sockets fall back to their default value and are reported as not connected. */
bool tex_socket_is_connected(const bNodeSocket *socket);

void tex_output(bNode *node,
                bNodeExecData *execdata,
                bNodeStack **in,
                bNodeStack *out,
                TexFn texfn,
                TexCallData *data);

void params_from_cdata(TexParams *out, TexCallData *in);

bNodeThreadStack *ntreeGetThreadStack(bNodeTreeExec *exec, int thread);
void ntreeReleaseThreadStack(bNodeThreadStack *nts);
bool ntreeExecThreadNodes(bNodeTreeExec *exec,
                          bNodeThreadStack *nts,
                          void *callerdata,
                          int thread);

bNodeTreeExec *ntreeTexBeginExecTree_internal(bNodeExecContext *context,
                                              bNodeTree *ntree,
                                              bNodeInstanceKey parent_key);
void ntreeTexEndExecTree_internal(bNodeTreeExec *exec);

}  // namespace blender
