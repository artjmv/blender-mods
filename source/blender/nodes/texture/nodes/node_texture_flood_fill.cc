/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Flood Fill for the Texture Node Editor (task REG01).
 *
 * Sockets:
 * - Mask (Float): scalar mask (red channel for Color/Vector links).
 * - Threshold (Float): a pixel is foreground when Mask > Threshold (strict comparison).
 * - Region (Float): 0 for background pixels, otherwise `root + 1` where `root` is the smallest
 *   row-major linear pixel index of the connected foreground region containing the pixel.
 *
 * Properties:
 * - connectivity: 4 (orthogonal neighbours) or 8 (orthogonal + diagonal neighbours).
 * - tileable: wraps both axes modulo the image size (toroidal connected components);
 *   otherwise regions are clipped to the image rectangle.
 *
 * Backends:
 * - CPU (`evaluate` below): per-coordinate connected-component labelling on the 1024 reference
 *   grid or the consumer resolution, using `node_texture_flood_fill_math.hh`.
 * - GPU compute: classified `OpClass::Global`. The dispatcher runs an initialization stage
 *   (label = pixel index + 1 for foreground pixels) followed by an iterative min-label
 *   propagation with pointer jumping on scratch label textures until convergence.
 * - Materials EEVEE/Cycles: no pixel grid, rejected until GPU06 materialization, like
 *   COM01/COM02/COM03/DST01.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_flood_fill_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_flood_fill_node {

using texture_flood_fill::Connectivity;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Region")},
    {-1, ""},
};

/* `custom1` low bit holds the connectivity enum, `custom2` bit 0 is TEX_TILE_ON. */

static int connectivity_of(const bNode *node)
{
  return texture_flood_fill::unpack_connectivity(node->custom1);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_flood_fill;

  const int connectivity = connectivity_of(node);
  const bool eight_connected = is_eight_connected(connectivity);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_at = [&](const int px, const int py) -> float {
    float co[3];
    co[0] = texture_blur::grid_coordinate(texture_blur::grid_resolve(px, width, false), width);
    co[1] = texture_blur::grid_coordinate(texture_blur::grid_resolve(py, height, false), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  out[0] = float(region_label_at(width,
                                 height,
                                 center_x,
                                 center_y,
                                 tileable,
                                 threshold,
                                 eight_connected,
                                 sample_at));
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
  node->custom1 = int16_t(texture_flood_fill::pack_properties(int(Connectivity::Four)));
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(texture_flood_fill::pack_properties(
      texture_flood_fill::unpack_connectivity(node->custom1)));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "connectivity", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Connectivity"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_flood_fill_node

void register_node_type_tex_flood_fill()
{
  using namespace texture_flood_fill_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeFloodFill"_ustr, TEX_NODE_FLOOD_FILL);
  ntype.ui_name = "Flood Fill";
  ntype.ui_description = "Label connected regions of a mask";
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
