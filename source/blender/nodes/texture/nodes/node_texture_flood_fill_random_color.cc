/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Flood Fill to Random Color for the Texture Node Editor (task REG02).
 *
 * Sockets:
 * - Mask (Float): scalar mask (red channel for Color/Vector links).
 * - Threshold (Float): a pixel is foreground when Mask > Threshold (strict comparison).
 * - Seed (Float): integer-quantized seed mixed into the per-region color hash.
 * - Background (Color): RGBA value kept on background pixels (alpha included).
 * - Color (Color): deterministic color per foreground region, Background elsewhere.
 *
 * Properties:
 * - connectivity: 4 (orthogonal neighbours) or 8 (orthogonal + diagonal neighbours).
 * - tileable: wraps both axes modulo the image size (toroidal connected components);
 *   otherwise regions are clipped to the image rectangle.
 *
 * Backends:
 * - CPU (`evaluate` below): per-coordinate connected-component labelling on the reference grid
 *   using `node_texture_flood_fill_math.hh` plus the deterministic label hash in
 *   `node_texture_flood_fill_random_color_math.hh`.
 * - GPU compute: classified `OpClass::Global`; reuses the REG01 label propagation stages of
 *   `node_texture_gpu.cc` and maps the converged label to a color in the final stage.
 * - Materials EEVEE/Cycles: no pixel grid, rejected until GPU06 materialization, like REG01.
 */

#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_flood_fill_math.hh"
#include "node_texture_flood_fill_random_color_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_flood_fill_random_color_node {

using texture_flood_fill::Connectivity;
using namespace texture_flood_fill_random_color;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Seed"), 0.0f, 0.0f, 0.0f, 0.0f, -SEED_LIMIT, SEED_LIMIT, PROP_NONE},
    {SOCK_RGBA, N_("Background"), 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

/* `custom1` low bit holds the connectivity enum, `custom2` bit 0 is TEX_TILE_ON. */

static int connectivity_of(const bNode *node)
{
  return texture_flood_fill::unpack_connectivity(node->custom1);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int connectivity = connectivity_of(node);
  const bool eight_connected = texture_flood_fill::is_eight_connected(connectivity);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);
  const float seed = tex_input_value(in[2], p, thread);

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

  const int label = texture_flood_fill::region_label_at(width,
                                                         height,
                                                         center_x,
                                                         center_y,
                                                         tileable,
                                                         threshold,
                                                         eight_connected,
                                                         sample_at);
  if (label > 0) {
    color_for_label(float(label), seed, out);
  }
  else {
    tex_input_rgba(out, in[3], p, thread);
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

}  // namespace texture_flood_fill_random_color_node

void register_node_type_tex_flood_fill_random_color()
{
  using namespace texture_flood_fill_random_color_node;
  static bke::bNodeType ntype;

  tex_node_type_base(
      &ntype, "TextureNodeFloodFillRandomColor"_ustr, TEX_NODE_FLOOD_FILL_RANDOM_COLOR);
  ntype.ui_name = "Flood Fill to Random Color";
  ntype.ui_description = "Assign a deterministic color to each connected mask region";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
