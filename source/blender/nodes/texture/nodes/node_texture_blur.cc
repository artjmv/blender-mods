/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Blur filter for the Texture Node Editor, inspired by the Blur filter of Substance Designer
 * and following the Blur node of the compositor. The input is convolved with a symmetric
 * kernel evaluated on the normalized distance to the center, with a per-axis radius expressed
 * in pixels at the evaluated resolution.
 *
 * Backends:
 * - CPU (`evaluate` below): the classic per-coordinate evaluator has no resolution, so the
 *   radius is interpreted on a reference grid of `kReferenceResolution` pixels over the
 *   [-1, 1] domain (see `node_texture_blur_math.hh`). Every tap is snapped to a reference
 *   pixel center, so at 1024x1024 the result matches the GPU pass sample for sample.
 * - GPU compute: classified `OpClass::Global`; the emitted pass reads its input image through
 *   the GPU04 sampling library, wrapping when the tree is Tileable and clamping at the border
 *   otherwise.
 * - Material code generation (EEVEE) and Cycles: a per-shading-point evaluation has no pixel
 *   grid, so the node is rejected there (`node_supported` false in material mode, explicit
 *   failure in the Cycles lowering) and the material gets its diagnostic/magenta fallback.
 */

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_blur_node {

using texture_blur::BlurFilter;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT,
     N_("Size X"),
     4.0f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     float(texture_blur::kMaxRadiusPixels),
     PROP_PIXEL},
    {SOCK_FLOAT,
     N_("Size Y"),
     4.0f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     float(texture_blur::kMaxRadiusPixels),
     PROP_PIXEL},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static int blur_filter(const bNode *node)
{
  return texture_blur::filter_is_valid(node->custom1) ? node->custom1 : int(BlurFilter::Gauss);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int filter = blur_filter(node);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float radius_x = texture_blur::clamp_radius(tex_input_value(in[1], p, thread));
  const float radius_y = texture_blur::clamp_radius(tex_input_value(in[2], p, thread));
  const int nx = texture_blur::tap_count(radius_x);
  const int ny = texture_blur::tap_count(radius_y);

  if (nx == 0 && ny == 0) {
    tex_input_rgba(out, in[0], p, thread);
    return;
  }

  /* Real evaluation resolution when the consumer provides one (Image Output / Viewer),
   * otherwise the historical 1024x1024 reference grid. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto tap = [&](const int dx,
                 const int dy,
                 const float weight,
                 float acc[4]) {
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    for (int c = 0; c < 4; c++) {
      acc[c] += weight * rgba[c];
    }
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float total = 0.0f;

  const float center_weight = texture_blur::filter_weight(filter, 0.0f);
  tap(0, 0, center_weight, acc);
  total += center_weight;

  for (int x = 1; x <= nx; x++) {
    const float weight = texture_blur::filter_weight(filter, float(x) / radius_x);
    total += 2.0f * weight;
    tap(x, 0, weight, acc);
    tap(-x, 0, weight, acc);
  }
  for (int y = 1; y <= ny; y++) {
    const float weight = texture_blur::filter_weight(filter, float(y) / radius_y);
    total += 2.0f * weight;
    tap(0, y, weight, acc);
    tap(0, -y, weight, acc);
  }
  for (int y = 1; y <= ny; y++) {
    for (int x = 1; x <= nx; x++) {
      const float gx = float(x) / radius_x;
      const float gy = float(y) / radius_y;
      /* Box is the separable square window (Chebyshev distance); every other kernel is
       * evaluated on the isotropic normalized distance, matching the compositor weights. */
      const float dist = filter == int(BlurFilter::Box) ? std::max(gx, gy) :
                                                          std::sqrt(gx * gx + gy * gy);
      const float weight = texture_blur::filter_weight(filter, dist);
      total += 4.0f * weight;
      tap(x, y, weight, acc);
      tap(-x, y, weight, acc);
      tap(x, -y, weight, acc);
      tap(-x, -y, weight, acc);
    }
  }

  if (total > 0.0f) {
    const float inv = 1.0f / total;
    for (int c = 0; c < 4; c++) {
      out[c] = acc[c] * inv;
    }
  }
  else {
    tex_input_rgba(out, in[0], p, thread);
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
  node->custom1 = int16_t(BlurFilter::Gauss);
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  if (!texture_blur::filter_is_valid(node->custom1)) {
    node->custom1 = int16_t(BlurFilter::Gauss);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "filter_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Type"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_blur_node

void register_node_type_tex_blur()
{
  using namespace texture_blur_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeBlur"_ustr, TEX_NODE_BLUR);
  ntype.ui_name = "Blur";
  ntype.ui_description = "Blur an image with a symmetric pixel-radius kernel";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 160;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
