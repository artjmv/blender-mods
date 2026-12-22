/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Fixed 3x3 convolution Filter node for the Texture Node Editor (task COM04), inspired by the
 * Filter node of the compositor (`CompositorNodeFilter`) and by Substance Designer.
 *
 * Sockets:
 * - Color (RGBA): input image.
 * - Factor (Float, 0..1): linear mix between the center color (0) and the filtered color (1).
 * - Color (RGBA): output image.
 *
 * Properties:
 * - filter_type: Soften, Box Sharpen, Laplace, Sobel, Prewitt, Kirsch, Shadow or Diamond
 *   Sharpen (kernels and semantics of the compositor Filter node).
 * - tileable: wraps neighbor reads across the tile boundaries instead of clamping to the
 *   border.
 *
 * Backends:
 * - CPU (`evaluate` below): classic per-coordinate evaluator on the same 1024x1024 reference
 *   grid as COM01-COM03, using `node_texture_filter_math.hh`.
 * - GPU compute: classified `OpClass::Neighborhood` with radius 1 (fixed 3x3 kernel), so the
 *   planner materializes the input with a one-pixel halo ring. The emitted pass reads the
 *   nominal rectangle through the GPU04 sampling library with Repeat when the tree is Tileable
 *   and Extend (clamped border) otherwise, matching the compositor.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is rejected there until GPU06
 *   materialization, exactly like COM01-COM03.
 */

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_filter_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_filter_node {

using texture_filter::FilterType;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT, N_("Factor"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static int filter_type_of(const bNode *node)
{
  return texture_filter::filter_is_valid(node->custom1) ? node->custom1 :
                                                          int(FilterType::Soften);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int type = filter_type_of(node);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float factor = tex_input_value(in[1], p, thread);

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01-COM03. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample = [&](const int dx, const int dy, float tap[4]) {
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    tex_input_rgba(tap, in[0], &np, thread);
  };

  float center[4];
  sample(0, 0, center);
  texture_filter::apply_filter(type, factor, center, sample, out);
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
  node->custom1 = int16_t(FilterType::Soften);
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  if (!texture_filter::filter_is_valid(node->custom1)) {
    node->custom1 = int16_t(FilterType::Soften);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "filter_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Type"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_filter_node

void register_node_type_tex_filter()
{
  using namespace texture_filter_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeFilter"_ustr, TEX_NODE_FILTER);
  ntype.ui_name = "Filter";
  ntype.ui_description = "Apply common image enhancement filters";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
