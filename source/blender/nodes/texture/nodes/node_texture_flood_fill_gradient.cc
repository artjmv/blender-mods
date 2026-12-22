/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Flood Fill to Gradient for the Texture Node Editor (task REG03).
 *
 * Sockets:
 * - Mask (Float): scalar mask (red channel for Color/Vector links).
 * - Threshold (Float): foreground when Mask > Threshold (strict comparison).
 * - Seed (Float): integer-quantized seed; nonzero values add a deterministic per-region
 *   variation angle derived from label and seed, 0 disables variation.
 * - Angle (Float, Blender angle units / radians, shown in degrees): base gradient direction
 *   (0 = +X, counter-clockwise), sampled at the region root.
 * - Gradient (Float): normalized per-region gradient in [0, 1], 0.5 on a degenerate projection
 *   (single-pixel or line perpendicular to the direction), 0 on background.
 *
 * Properties:
 * - connectivity: 4 or 8 neighbours (`custom1` bit 0).
 * - tileable: toroidal regions and periodic local root-relative coordinates (`custom2` bit 0).
 * - invert: maps foreground gradients to 1 - g (`custom1` bit 1); background stays 0.
 *
 * CPU (`evaluate`) uses the shared BFS in `node_texture_flood_fill_gradient_math.hh`; GPU compute
 * reuses the REG01 label propagation of `node_texture_gpu.cc`, adds a per-label projection
 * extents reduction stage and a final mapping stage that mirrors the CPU arithmetic.
 */

#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_flood_fill_math.hh"
#include "node_texture_flood_fill_gradient_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_flood_fill_gradient_node {

using texture_flood_fill::Connectivity;
using namespace texture_flood_fill_gradient;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Seed"), 0.0f, 0.0f, 0.0f, 0.0f, -SEED_LIMIT, SEED_LIMIT, PROP_NONE},
    {SOCK_FLOAT, N_("Angle"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Gradient")},
    {-1, ""},
};

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int connectivity = texture_flood_fill::unpack_connectivity(node->custom1);
  const bool eight_connected = texture_flood_fill::is_eight_connected(connectivity);
  const bool invert = unpack_invert(node->custom1);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_at = [&](const int px, const int py) -> float {
    const float co[3] = {
        texture_blur::grid_coordinate(texture_blur::grid_resolve(px, width, false), width),
        texture_blur::grid_coordinate(texture_blur::grid_resolve(py, height, false), height),
        p->co[2]};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  auto sample_angle = [&](const int px, const int py) -> float {
    const float co[3] = {
        texture_blur::grid_coordinate(texture_blur::grid_resolve(px, width, false), width),
        texture_blur::grid_coordinate(texture_blur::grid_resolve(py, height, false), height),
        p->co[2]};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    return tex_input_value(in[3], &np, thread);
  };

  auto sample_seed = [&](const int px, const int py) -> float {
    const float co[3] = {
        texture_blur::grid_coordinate(texture_blur::grid_resolve(px, width, false), width),
        texture_blur::grid_coordinate(texture_blur::grid_resolve(py, height, false), height),
        p->co[2]};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    return tex_input_value(in[2], &np, thread);
  };

  *out = gradient_at(width,
                     height,
                     center_x,
                     center_y,
                     tileable,
                     threshold,
                     eight_connected,
                     invert,
                     sample_at,
                     sample_angle,
                     sample_seed);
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
  node->custom1 = int16_t(pack_properties(int(Connectivity::Four), false));
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  const int connectivity = texture_flood_fill::unpack_connectivity(node->custom1);
  const bool invert = unpack_invert(node->custom1);
  node->custom1 = int16_t(pack_properties(connectivity, invert));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "connectivity", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Connectivity"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
  layout.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert"), ICON_NONE);
}

}  // namespace texture_flood_fill_gradient_node

void register_node_type_tex_flood_fill_gradient()
{
  using namespace texture_flood_fill_gradient_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeFloodFillGradient"_ustr, TEX_NODE_FLOOD_FILL_GRADIENT);
  ntype.ui_name = "Flood Fill to Gradient";
  ntype.ui_description = "Assign a normalized gradient to each connected mask region";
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
