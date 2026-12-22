/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Auto Levels color adjustment for the Texture Node Editor (task MSK04).
 *
 * Sockets:
 * - Color (RGBA): image to normalize.
 * - Color (RGBA): normalized image; alpha is copied unchanged.
 *
 * Properties:
 * - method: Luminance (one global luminance range applied to RGB) or Channel (independent
 *   global ranges per RGB channel), stored in `custom1` bit 0.
 * - clamp_output: optionally clamp the normalized RGB to [0, 1], stored in `custom2` bit 0.
 *
 * Backends:
 * - CPU (`evaluate`): global min/max scan cached per evaluation context, then per-pixel
 *   normalization with a constant-image / infinite-range guard.
 * - GPU: `OpClass::Global`, three compute stages in one pass (block reduction, final
 *   reduction, apply). See `node_texture_auto_levels_math.hh`.
 * - Materials EEVEE/Cycles: no pixel grid, diagnostic pass-through like other Global nodes.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "BKE_node.hh"
#include "DNA_texture_types.h"
#include "RNA_access.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"
#include "IMB_colormanagement.hh"

#include "node_texture_auto_levels_math.hh"
#include "node_texture_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_auto_levels_node {

using texture_auto_levels::Method;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static bool clamp_output_of(const bNode *node)
{
  return (node->custom2 & 1) != 0;
}

/* `custom1` bit 0 holds the method; `custom2` bit 0 is clamp_output. */

static void compute_extrema(const bNode *node,
                            TexParams *p,
                            bNodeStack **in,
                            const short thread,
                            float min_rgb[3],
                            float max_rgb[3])
{
  using namespace texture_blur;
  const int method = texture_auto_levels::unpack_method(node->custom1);
  const int width = grid_extent(p->resolution_x);
  const int height = grid_extent(p->resolution_y);
  float lum[3] = {0.2126f, 0.7152f, 0.0722f};
  IMB_colormanagement_get_luminance_coefficients(lum);
  float block_min[3] = {1e30f, 1e30f, 1e30f};
  float block_max[3] = {-1e30f, -1e30f, -1e30f};
  for (int py = 0; py < height; py++) {
    const int qy = grid_resolve(py, height, false);
    for (int px = 0; px < width; px++) {
      const int qx = grid_resolve(px, width, false);
      float co[3];
      co[0] = grid_coordinate(qx, width);
      co[1] = grid_coordinate(qy, height);
      co[2] = p->co[2];
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      float rgba[4];
      tex_input_rgba(rgba, in[0], &np, thread);
      if (method == int(Method::Luminance)) {
        const float l = lum[0] * rgba[0] + lum[1] * rgba[1] + lum[2] * rgba[2];
        block_min[0] = std::min(block_min[0], l);
        block_max[0] = std::max(block_max[0], l);
      }
      else {
        for (int c = 0; c < 3; c++) {
          block_min[c] = std::min(block_min[c], rgba[c]);
          block_max[c] = std::max(block_max[c], rgba[c]);
        }
      }
    }
  }
  if (method == int(Method::Luminance)) {
    min_rgb[0] = min_rgb[1] = min_rgb[2] = block_min[0];
    max_rgb[0] = max_rgb[1] = max_rgb[2] = block_max[0];
  }
  else {
    for (int c = 0; c < 3; c++) {
      min_rgb[c] = block_min[c];
      max_rgb[c] = block_max[c];
    }
  }
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_blur;
  const int method = texture_auto_levels::unpack_method(node->custom1);
  const int width = grid_extent(p->resolution_x);
  const int height = grid_extent(p->resolution_y);
  const int cfra = p->cfra;
  float min_rgb[3];
  float max_rgb[3];
  bool cached = false;
  std::vector<TexEvalCache *> caches;
  if (p->eval_cache != nullptr) {
    caches.push_back(p->eval_cache);
  }
  for (TexEvalCache *cache : caches) {
    std::lock_guard lock(cache->mutex);
    for (const TexAutoLevelsEntry &entry : cache->auto_levels) {
      if (entry.node == node && entry.width == width && entry.height == height &&
          entry.cfra == cfra && entry.method == method) {
        std::memcpy(min_rgb, entry.min_rgb, sizeof(min_rgb));
        std::memcpy(max_rgb, entry.max_rgb, sizeof(max_rgb));
        cached = true;
        break;
      }
    }
    if (cached) {
      break;
    }
  }
  if (!cached) {
    compute_extrema(node, p, in, thread, min_rgb, max_rgb);
    if (!caches.empty()) {
      TexEvalCache *cache = caches[0];
      std::lock_guard lock(cache->mutex);
      TexAutoLevelsEntry entry;
      entry.node = node;
      entry.width = width;
      entry.height = height;
      entry.cfra = cfra;
      entry.method = method;
      std::memcpy(entry.min_rgb, min_rgb, sizeof(min_rgb));
      std::memcpy(entry.max_rgb, max_rgb, sizeof(max_rgb));
      cache->auto_levels.push_back(entry);
    }
  }

  float src[4];
  tex_input_rgba(src, in[0], p, thread);
  out[0] = src[0];
  out[1] = src[1];
  out[2] = src[2];
  out[3] = src[3];
  const bool clamp_output = clamp_output_of(node);
  if (method == int(Method::Luminance)) {
    const float span = max_rgb[0] - min_rgb[0];
    if (texture_auto_levels::has_valid_span(span)) {
      for (int c = 0; c < 3; c++) {
        out[c] = (src[c] - min_rgb[0]) / span;
        if (clamp_output) {
          out[c] = std::clamp(out[c], 0.0f, 1.0f);
        }
      }
    }
  }
  else {
    for (int c = 0; c < 3; c++) {
      const float span = max_rgb[c] - min_rgb[c];
      if (texture_auto_levels::has_valid_span(span)) {
        out[c] = (src[c] - min_rgb[c]) / span;
        if (clamp_output) {
          out[c] = std::clamp(out[c], 0.0f, 1.0f);
        }
      }
    }
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], evaluate, static_cast<TexCallData *>(data));
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(texture_auto_levels::pack_properties(int(Method::Luminance)));
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(texture_auto_levels::pack_properties(
      texture_auto_levels::unpack_method(node->custom1)));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "method", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Method"), ICON_NONE);
  layout.prop(ptr,
              "clamp_output",
              ui::ITEM_R_SPLIT_EMPTY_NAME,
              IFACE_("Clamp Output"),
              ICON_NONE);
}

}  // namespace blender::texture_auto_levels_node

void register_node_type_tex_auto_levels()
{
  using namespace blender::texture_auto_levels_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeAutoLevels"_ustr, TEX_NODE_AUTO_LEVELS);
  ntype.ui_name = "Auto Levels";
  ntype.ui_description =
      "Normalize luminance or each RGB channel using the global minimum and maximum";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = 160;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
