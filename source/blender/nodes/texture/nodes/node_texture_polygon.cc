/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Polygon generator node for the Texture Node Editor, inspired by the shape generators of
 * Substance Designer but integrated with the continuous procedural coordinate space of the
 * texture evaluator.
 *
 * The node outputs the signed distance field of a regular polygon (labeled "SDF", identifier
 * `Distance`) and its coverage mask (`Mask`). Both come from the exact folded-sector distance to
 * one edge segment, so the zero set matches a regular polygon for every side count without
 * polygonal approximation. The Invert toggle complements both outputs (mask becomes `1 - mask`
 * and the field changes sign), swapping inside and outside.
 * Convex corners can be rounded by offsetting an inner polygon and adding a disk radius.
 *
 * Evaluation is pointwise (no neighbor sampling). The generator domain is split into a Tiling x
 * Tiling grid of equal cells; each cell evaluates one centered polygon in its own local [-1, 1)
 * coordinates, so Radius, Rotation and Corner Radius stay local to every cell. With Tiling = 1
 * there is a single centered polygon and the local coordinate wraps with period two.
 */

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "MEM_guardedalloc.h"

#include "node_texture_polygon_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {
namespace texture_polygon {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Radius"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Rotation"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT, N_("Corner Radius"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Softness"), 0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Mask")},
    {SOCK_FLOAT, N_("Distance")},
    {-1, ""},
};

static constexpr float POLYGON_EPSILON = 1.0e-6f;

/** Signed distance field of a regular polygon in local (unwrapped) coordinate space. */
static float polygon_sdf(const float px,
                         const float py,
                         const float radius,
                         const float rotation,
                         const float corner,
                         const int sides)
{
  const PolygonConstants pc = polygon_constants(sides);
  const float r = clamp_radius(radius);
  /* Rounding removes `corner` from the apothem and adds a disk of the same radius back. */
  const float rr = std::clamp(corner, 0.0f, r * pc.cos_half);
  const float inner_radius = std::max(r - rr / pc.cos_half, 0.0f);

  /* Fold the sample into the fundamental wedge between a vertex axis and an edge-midpoint axis.
   * Positive Rotation rotates the shape counterclockwise; Rotation zero points a vertex to +Y. */
  const float angle = std::atan2(py, px) - (rotation + pc.rotation_offset);
  float m = angle - pc.sector * std::floor(angle / pc.sector);
  m = std::min(m, pc.sector - m);

  const float rho = std::sqrt(px * px + py * py);
  const float qx = rho * std::cos(m);
  const float qy = rho * std::sin(m);

  const float dline = qx * pc.cos_half + qy * pc.sin_half - inner_radius * pc.cos_half;
  const float proj = -qx * pc.sin_half + qy * pc.cos_half;
  const float u = std::clamp(proj, -inner_radius * pc.sin_half, 0.0f);

  /* Vector from the closest point of the half edge (midpoint to vertex) to the sample. */
  const float dx = dline * pc.cos_half + (proj - u) * (-pc.sin_half);
  const float dy = dline * pc.sin_half + (proj - u) * pc.cos_half;
  const float inner_distance = std::sqrt(dx * dx + dy * dy);
  const float signed_inner = (dline < 0.0f) ? -inner_distance : inner_distance;
  return signed_inner - rr;
}

struct PolygonSample {
  float mask;
  float distance;
};

static PolygonSample evaluate_polygon(const float coord[3],
                                      const float radius,
                                      const float rotation,
                                      const float corner,
                                      const float softness,
                                      const int sides,
                                      const int tiling,
                                      const bool invert)
{
  const float px = tile_local_axis(coord[0], tiling);
  const float py = tile_local_axis(coord[1], tiling);

  float distance = polygon_sdf(px, py, radius, rotation, corner, sides);
  /* Invert swaps inside and outside: the signed distance changes sign, and the coverage mask is
   * its complement (identical to evaluating the smoothstep with the negated distance). */
  if (invert) {
    distance = -distance;
  }
  float mask;
  if (softness <= POLYGON_EPSILON) {
    mask = distance <= 0.0f ? 1.0f : 0.0f;
  }
  else {
    const float t = std::clamp(0.5f - distance / softness, 0.0f, 1.0f);
    mask = t * t * (3.0f - 2.0f * t);
  }
  return PolygonSample{mask, distance};
}

static PolygonSample sample_node(TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const float radius = tex_input_value(in[0], p, thread);
  const float rotation = tex_input_value(in[1], p, thread);
  const float corner = tex_input_value(in[2], p, thread);
  const float softness = tex_input_value(in[3], p, thread);
  return evaluate_polygon(p->co,
                          radius,
                          rotation,
                          corner,
                          softness,
                          clamp_sides(int(node->custom2)),
                          clamp_tiling(int(node->custom1)),
                          tex_generator_invert_get(node));
}

static void mask_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  *out = sample_node(p, node, in, thread).mask;
}

static void distance_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  *out = sample_node(p, node, in, thread).distance;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], &mask_fn, static_cast<TexCallData *>(data));
  tex_output(node, execdata, in, out[1], &distance_fn, static_cast<TexCallData *>(data));
}

static void polygon_init(bNodeTree * /*ntree*/, bNode *node)
{
  NodeTexBase *base = MEM_new<NodeTexBase>(__func__);
  BKE_texture_mapping_default(&base->tex_mapping, TEXMAP_TYPE_POINT);
  BKE_texture_colormapping_default(&base->color_mapping);
  base->tile_flags = 0;
  node->storage = base;
  node->custom1 = MIN_TILING;
  node->custom2 = 6;
}

static void polygon_update(bNodeTree * /*ntree*/, bNode *node)
{
  /* Files or RNA edits may leave the generator controls out of range. */
  if (node->custom1 < MIN_TILING || node->custom1 > MAX_TILING) {
    node->custom1 = int16_t(clamp_tiling(int(node->custom1)));
  }
  if (node->custom2 < 3 || node->custom2 > 64) {
    node->custom2 = int16_t(clamp_sides(int(node->custom2)));
  }
  if (bNodeSocket *distance = bke::node_find_socket(*node, SOCK_OUT, "Distance"_ustr)) {
    tex_sdf_output_socket_init(distance);
  }
}

static void polygon_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "sides", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Sides"), ICON_NONE);
  layout.prop(ptr, "tiling", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tiling"), ICON_NONE);
  layout.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert"), ICON_NONE);
}

}  // namespace texture_polygon

void register_node_type_tex_polygon()
{
  using namespace texture_polygon;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodePolygon"_ustr, TEX_NODE_POLYGON);
  ntype.ui_name = "Polygon";
  ntype.ui_description = "Generate a regular polygon mask and signed distance field";
  ntype.nclass = NODE_CLASS_PATTERN;
  ntype.default_width = 160;
  ntype.draw_buttons = polygon_draw_buttons;
  ntype.initfunc = polygon_init;
  ntype.updatefunc = polygon_update;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_type_storage(ntype,
                         "NodeTexBase",
                         node_free_standard_storage<NodeTexBase>,
                         node_copy_standard_storage<NodeTexBase>);
  bke::node_register_type(ntype);
}

}  // namespace blender
