/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"  // IWYU pragma: export

#include "node_texture_register.hh"  // IWYU pragma: export

#include "BLT_translation.hh"  // IWYU pragma: export

#include "RE_texture.h"

namespace blender {

struct bNodeThreadStack;
struct bNodeSocket;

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
  /* Signed horizontal offsets in pixels. Sign denotes foreground. */
  std::vector<int> offsets;
};

struct TexEvalCache {
  std::vector<std::unique_ptr<TexBevelField>> bevel_fields;
  std::mutex mutex;
  std::vector<TexAutoLevelsEntry> auto_levels;
};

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

struct TexDelegate {
  TexCallData *cdata;
  TexFn fn;
  bNode *node;
  bNodeStack *in[MAX_SOCKET];
  int type;
};

bool tex_node_poll_default(const bke::bNodeType *ntype,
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
