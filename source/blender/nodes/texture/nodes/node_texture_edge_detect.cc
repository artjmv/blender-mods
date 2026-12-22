/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Edge Detect for the Texture Node Editor (task DST03).
 *
 * Width and Roundness use a fixed 512-unit short side. The first pass shrinks
 * constant regions by half the gap plus the rounding radius. The second restores
 * the radius with a disk, rounding corners without widening straight gaps.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_edge_detect_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_edge_detect_node {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Width"), 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 32.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Roundness"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 32.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Edge")},
    {-1, ""},
};

/* `custom1` bit 0: Invert. `custom2` bit 0: TEX_TILE_ON. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_edge_detect;

  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);
  const float gap = tex_input_value(in[2], p, thread);
  const float roundness = tex_input_value(in[3], p, thread);

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = std::clamp(texture_blur::grid_index(p->co[0], width), 0, width - 1);
  const int center_y = std::clamp(texture_blur::grid_index(p->co[1], height), 0, height - 1);

  auto sample_at = [&](const int px, const int py) -> float {
    float co[3];
    co[0] = texture_blur::grid_coordinate(px, width);
    co[1] = texture_blur::grid_coordinate(py, height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  out[0] = edge_detect_value(width,
                             height,
                             center_x,
                             center_y,
                             tileable,
                             threshold,
                             gap,
                             roundness,
                             sample_at);
  if (node->custom1 & 1) {
    out[0] = 1.0f - out[0];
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
  node->custom2 = TEX_TILE_ON;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_edge_detect_node

void register_node_type_tex_edge_detect()
{
  using namespace texture_edge_detect_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeEdgeDetect"_ustr, TEX_NODE_EDGE_DETECT);
  ntype.ui_name = "Edge Detect";
  ntype.ui_description =
      "Detect mask differences and round region corners. Width and Roundness use 512 units "
      "along the shorter side";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
