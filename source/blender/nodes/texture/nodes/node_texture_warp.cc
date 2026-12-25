/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Warp image deformation for the Texture Node Editor (task WRP01), inspired by the Substance
 * Designer Warp node: the Height input drives a central-difference gradient and the linkable
 * Intensity (relative UV, tile fraction) decides how far the Color input is displaced along
 * that gradient.
 *
 * Sockets:
 * - Color (Color): image to deform.
 * - Height (Float): height field; its gradient drives the displacement. Flat (default 0) is the
 *   identity.
 * - Intensity (Float, relative UV tile fraction per height-per-UV gradient): signed
 *   displacement scale. Negative values invert the direction. Default 8/1024, soft range
 *   +/-64/1024, clamped to +/-1.0; non-finite values act as 0.
 *
 * Properties:
 * - tileable: wraps the height taps and the displaced Color sample across the tile boundaries
 *   (period of one image width/height) instead of clamping to the border.
 *
 * Units and borders are documented in `node_texture_warp_math.hh`.
 *
 * Backends:
 * - CPU (`evaluate` below): classic per-coordinate evaluator. When the consumer fills
 *   #TexParams::resolution_x / resolution_y (Image Output and Viewer) it uses the real pixel
 *   grid, otherwise the shared 1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Color and Height inputs are materialized
 *   whole and sampled through the GPU04 sampling library with bilinear filtering for Color and
 *   nearest pixel-center taps for Height. The emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is not supported there yet and the
 *   existing procedural material fallback applies (same policy as COM01-COM04).
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_util.hh"
#include "node_texture_warp_math.hh"

namespace blender {
namespace texture_warp_node {

using namespace texture_warp;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT, N_("Height"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     -kSoftIntensity,
     kSoftIntensity,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01-COM04. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_height = [&](const int dx, const int dy) -> float {
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    return tex_input_value(in[1], &np, thread);
  };

  float gx, gy;
  height_gradient(sample_height(-1, 0),
                  sample_height(1, 0),
                  sample_height(0, -1),
                  sample_height(0, 1),
                  width,
                  height,
                  gx,
                  gy);
  const float intensity = tex_input_value(in[2], p, thread);
  float dx_uv, dy_uv;
  displacement_uv(gx, gy, intensity, dx_uv, dy_uv);

  if (dx_uv == 0.0f && dy_uv == 0.0f) {
    /* Exact identity for a constant height or zero/negligible Intensity. */
    tex_input_rgba(out, in[0], p, thread);
    return;
  }

  /* Convert the relative UV displacement to pixels only at sampling time. Bilinear sample of the
   * Color input at the displaced pixel-center coordinate. Evaluating the four pixel-center taps
   * (wrapped when Tileable, clamped to the border otherwise) matches the materialized GPU pass
   * instead of extrapolating upstream fields across the tile seam. */
  const float sample_x = float(center_x) + dx_uv * float(width);
  const float sample_y = float(center_y) + dy_uv * float(height);
  const int x0 = int(std::floor(sample_x));
  const int y0 = int(std::floor(sample_y));
  const float fx = sample_x - float(x0);
  const float fy = sample_y - float(y0);
  float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int j = 0; j < 2; j++) {
    const float wy = (j == 0) ? (1.0f - fy) : fy;
    if (wy == 0.0f) {
      continue;
    }
    const int ty = texture_blur::grid_resolve(y0 + j, height, tileable);
    for (int i = 0; i < 2; i++) {
      const float wx = (i == 0) ? (1.0f - fx) : fx;
      const float weight = wx * wy;
      if (weight == 0.0f) {
        continue;
      }
      const int tx = texture_blur::grid_resolve(x0 + i, width, tileable);
      float co[3];
      co[0] = texture_blur::grid_coordinate(tx, width);
      co[1] = texture_blur::grid_coordinate(ty, height);
      co[2] = p->co[2];
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      float tap[4];
      tex_input_rgba(tap, in[0], &np, thread);
      for (int c = 0; c < 4; c++) {
        accum[c] += tap[c] * weight;
      }
    }
  }
  for (int c = 0; c < 4; c++) {
    out[c] = accum[c];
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
  node->custom1 = 0;
  node->custom2 = 0;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_warp_node

void register_node_type_tex_warp()
{
  using namespace texture_warp_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeWarp"_ustr, TEX_NODE_WARP);
  ntype.ui_name = "Warp";
  ntype.ui_description =
      "Displace an image along the gradient of a height field scaled by Intensity";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
