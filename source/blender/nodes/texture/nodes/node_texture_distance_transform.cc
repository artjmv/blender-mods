/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Distance Transform for the Texture Node Editor (task DST01).
 *
 * Sockets:
 * - Mask (Float): scalar mask (red channel for Color/Vector links).
 * - Threshold (Float): a pixel is a foreground seed when Mask > Threshold.
 * - Distance (Float): exact Euclidean distance to the closest seed, in pixels or normalized to
 *   the domain maximum.
 *
 * Properties:
 * - units: Pixels or Normalized.
 * - tileable: wraps both axes modulo the image size (toroidal distance); otherwise clips to
 *   the image rectangle.
 *
 * Backends:
 * - CPU (`evaluate` below): per-coordinate evaluator using the shared separable exact
 *   algorithm of `node_texture_distance_transform_math.hh` on the 1024 reference grid or the
 *   consumer resolution.
 * - GPU compute: classified `OpClass::Global`. The dispatcher runs two compute stages inside
 *   one Global pass: stage 1 stores the horizontal squared distance per pixel into a scratch
 *   texture, stage 2 combines the rows into the final distance. The same scratch approach is
 *   meant to be reused by the Bevel node (DST02).
 * - Materials EEVEE/Cycles: no pixel grid, rejected until GPU06 materialization, like
 *   COM01/COM02/COM03.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_distance_transform_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_distance_transform_node {

using texture_distance_transform::Units;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Distance")},
    {-1, ""},
};

/* `custom1` low bits hold the units enum, `custom2` bit 0 is TEX_TILE_ON. */

static int units_of(const bNode *node)
{
  return texture_distance_transform::unpack_units(node->custom1);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_distance_transform;

  const int units = units_of(node);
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

  const float pixels = exact_distance_transform_pixels(
      width, height, center_x, center_y, tileable, threshold, sample_at);
  out[0] = normalize_distance(pixels, width, height, tileable, units);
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
  node->custom1 = int16_t(texture_distance_transform::pack_properties(int(Units::Pixels)));
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(
      texture_distance_transform::pack_properties(texture_distance_transform::unpack_units(
          node->custom1)));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "units", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Units"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_distance_transform_node

void register_node_type_tex_distance_transform()
{
  using namespace texture_distance_transform_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeDistanceTransform"_ustr, TEX_NODE_DISTANCE_TRANSFORM);
  ntype.ui_name = "Distance Transform";
  ntype.ui_description = "Exact Euclidean distance to the closest mask pixel";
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
