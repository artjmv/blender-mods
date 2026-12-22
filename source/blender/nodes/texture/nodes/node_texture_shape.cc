/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shape generator node for the Texture Node Editor, inspired by the Shape generator of
 * Substance Designer but integrated with the continuous procedural coordinate space of the
 * texture evaluator.
 *
 * GEN01 extension: 33 procedural shapes grouped by category (plus the legacy Pentagon id 4),
 * shared mathematical SDF/profile library, dynamic per-shape sockets and four outputs:
 * Mask (Float), Distance (Float, labeled "SDF"), Height (Float) and Local Vector (Vector).
 * The Invert toggle complements Mask and negates Distance, swapping inside and outside; Height
 * and Local Vector are unaffected.
 *
 * CPU evaluation delegates to `node_texture_shape_math.hh`; GLSL emission uses the shared
 * library `node_texture_shape_glsl.hh`; Cycles uses the SVM node implemented in
 * `intern/cycles/kernel/svm/shape.h`.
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

#include "node_texture_shape_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {
namespace texture_shape_node {

using namespace blender::texture_shape;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_VECTOR,
     N_("Vector"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_NONE},
    {SOCK_VECTOR,
     N_("Position"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_TRANSLATION},
    {SOCK_VECTOR, N_("Size"), 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 100.0f, PROP_XYZ},
    {SOCK_FLOAT, N_("Rotation"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT, N_("Softness"), 0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Sides"), 6.0f, 0.0f, 0.0f, 0.0f, 3.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Points"), 5.0f, 0.0f, 0.0f, 0.0f, 3.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Inner Radius"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Outer Radius"), 1.0f, 0.0f, 0.0f, 0.0f, 0.001f, 4.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Roundness"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Corner Radius"), 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Thickness"), 0.25f, 0.0f, 0.0f, 0.0f, 0.001f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Start Angle"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT,
     N_("Sweep Angle"),
     float(PI_D),
     0.0f,
     0.0f,
     0.0f,
     -1000.0f,
     1000.0f,
     PROP_ANGLE},
    {SOCK_FLOAT, N_("Offset"), 0.0f, 0.0f, 0.0f, 0.0f, -10.0f, 10.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Falloff"), 1.0f, 0.0f, 0.0f, 0.0f, 0.01f, 8.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Profile Height"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Sharpness"), 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 16.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Sigma"), 0.25f, 0.0f, 0.0f, 0.0f, 0.001f, 4.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Intensity"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Phase"), 0.0f, 0.0f, 0.0f, 0.0f, -100.0f, 100.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Repetitions"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Frequency"), 2.0f, 0.0f, 0.0f, 0.0f, 0.01f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Amplitude"), 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Contrast"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Distribution"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Exponent"), 2.0f, 0.0f, 0.0f, 0.0f, 0.05f, 32.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Bevel Width"), 0.15f, 0.0f, 0.0f, 0.0f, 0.001f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Bevel Profile"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Head Width"), 0.6f, 0.0f, 0.0f, 0.0f, 0.01f, 1.5f, PROP_NONE},
    {SOCK_FLOAT, N_("Head Length"), 0.4f, 0.0f, 0.0f, 0.0f, 0.05f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Shaft Width"), 0.3f, 0.0f, 0.0f, 0.0f, 0.01f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Mask")},
    {SOCK_FLOAT, N_("Distance")},
    {SOCK_FLOAT, N_("Height")},
    {SOCK_VECTOR, N_("Local Vector")},
    {-1, ""},
};

/** Read all socket values into ShapeParams. */
static ShapeParams read_params(TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  ShapeParams prm;
  prm.shape = int(node->custom1);
  const NodeTexBase *base = static_cast<const NodeTexBase *>(node->storage);
  prm.tile_flags = base != nullptr ? int(base->tile_flags) : 0;

  float position[3];
  float size[3];
  tex_input_vec(position, in[SH_SOCK_POSITION], p, thread);
  tex_input_vec(size, in[SH_SOCK_SIZE], p, thread);
  prm.position_x = position[0];
  prm.position_y = position[1];
  prm.size_x = size[0];
  prm.size_y = size[1];
  prm.rotation = tex_input_value(in[SH_SOCK_ROTATION], p, thread);
  prm.softness = tex_input_value(in[SH_SOCK_SOFTNESS], p, thread);
  prm.sides = tex_input_value(in[SH_SOCK_SIDES], p, thread);
  prm.points = tex_input_value(in[SH_SOCK_POINTS], p, thread);
  prm.inner_radius = tex_input_value(in[SH_SOCK_INNER_RADIUS], p, thread);
  prm.outer_radius = tex_input_value(in[SH_SOCK_OUTER_RADIUS], p, thread);
  prm.roundness = tex_input_value(in[SH_SOCK_ROUNDNESS], p, thread);
  prm.corner_radius = tex_input_value(in[SH_SOCK_CORNER_RADIUS], p, thread);
  prm.thickness = tex_input_value(in[SH_SOCK_THICKNESS], p, thread);
  prm.start_angle = tex_input_value(in[SH_SOCK_START_ANGLE], p, thread);
  prm.sweep_angle = tex_input_value(in[SH_SOCK_SWEEP_ANGLE], p, thread);
  prm.offset = tex_input_value(in[SH_SOCK_OFFSET], p, thread);
  prm.falloff = tex_input_value(in[SH_SOCK_FALLOFF], p, thread);
  prm.profile_height = tex_input_value(in[SH_SOCK_PROFILE_HEIGHT], p, thread);
  prm.sharpness = tex_input_value(in[SH_SOCK_SHARPNESS], p, thread);
  prm.sigma = tex_input_value(in[SH_SOCK_SIGMA], p, thread);
  prm.intensity = tex_input_value(in[SH_SOCK_INTENSITY], p, thread);
  prm.phase = tex_input_value(in[SH_SOCK_PHASE], p, thread);
  prm.repetitions = tex_input_value(in[SH_SOCK_REPETITIONS], p, thread);
  prm.frequency = tex_input_value(in[SH_SOCK_FREQUENCY], p, thread);
  prm.amplitude = tex_input_value(in[SH_SOCK_AMPLITUDE], p, thread);
  prm.contrast = tex_input_value(in[SH_SOCK_CONTRAST], p, thread);
  prm.distribution = tex_input_value(in[SH_SOCK_DISTRIBUTION], p, thread);
  prm.exponent = tex_input_value(in[SH_SOCK_EXPONENT], p, thread);
  prm.bevel_width = tex_input_value(in[SH_SOCK_BEVEL_WIDTH], p, thread);
  prm.bevel_profile = tex_input_value(in[SH_SOCK_BEVEL_PROFILE], p, thread);
  prm.head_width = tex_input_value(in[SH_SOCK_HEAD_WIDTH], p, thread);
  prm.head_length = tex_input_value(in[SH_SOCK_HEAD_LENGTH], p, thread);
  prm.shaft_width = tex_input_value(in[SH_SOCK_SHAFT_WIDTH], p, thread);
  return prm;
}

static ShapeSample sample_node(TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float coord[3];
  const bNodeSocket *coord_sock = static_cast<const bNodeSocket *>(node->inputs.first());
  const bNodeLink *link = coord_sock != nullptr ? coord_sock->link : nullptr;
  const bool linked = link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
                      (link->flag & NODE_LINK_VALID);
  if (linked) {
    tex_input_vec(coord, in[SH_SOCK_VECTOR], p, thread);
  }
  else {
    /* Unlinked Vector samples the implicit procedural coordinate like modern texture nodes. */
    copy_v3_v3(coord, p->co);
  }
  const ShapeParams prm = read_params(p, node, in, thread);
  ShapeSample sample = evaluate_shape(coord[0], coord[1], prm);
  /* Invert swaps inside and outside: the coverage mask is complemented and the signed distance
   * field changes sign. Height and Local Vector describe the shape itself, so they stay as is. */
  if (tex_generator_invert_get(node)) {
    sample.mask = 1.0f - sample.mask;
    sample.distance = -sample.distance;
  }
  return sample;
}

static void mask_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  *out = sample_node(p, node, in, thread).mask;
}

static void distance_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  *out = sample_node(p, node, in, thread).distance;
}

static void height_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  *out = sample_node(p, node, in, thread).height;
}

static void local_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const ShapeSample s = sample_node(p, node, in, thread);
  out[0] = s.local_x;
  out[1] = s.local_y;
  out[2] = 0.0f;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *call = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], mask_fn, call);
  tex_output(node, execdata, in, out[1], distance_fn, call);
  tex_output(node, execdata, in, out[2], height_fn, call);
  tex_output(node, execdata, in, out[3], local_fn, call);
}

static bNodeSocket *shape_socket_at(bNode *node, const int index)
{
  int k = 0;
  for (bNodeSocket *sock = static_cast<bNodeSocket *>(node->inputs.first()); sock != nullptr;
       sock = sock->next, k++)
  {
    if (k == index) {
      return sock;
    }
  }
  return nullptr;
}

static void apply_socket_visibility(bNode *node)
{
  const int shape = int(node->custom1);
  int index = 0;
  for (bNodeSocket *sock = static_cast<bNodeSocket *>(node->inputs.first()); sock != nullptr;
       sock = sock->next, index++)
  {
    if (shape_socket_visible(shape, index)) {
      sock->flag &= ~SOCK_UNAVAIL;
    }
    else {
      sock->flag |= SOCK_UNAVAIL;
    }
  }
}

static void shape_init(bNodeTree * /*ntree*/, bNode *node)
{
  NodeTexBase *base = MEM_new<NodeTexBase>(__func__);
  BKE_texture_mapping_default(&base->tex_mapping, TEXMAP_TYPE_POINT);
  BKE_texture_colormapping_default(&base->color_mapping);
  base->tile_flags = 0;
  node->storage = base;
  node->custom1 = TEX_SHAPE_CIRCLE;
  node->custom2 = 5;
  node->custom3 = 5;
  apply_socket_visibility(node);
}

static void shape_update(bNodeTree * /*ntree*/, bNode *node)
{
  if (node->custom1 < TEX_SHAPE_CIRCLE || node->custom1 >= TEX_SHAPE_MAX) {
    node->custom1 = int16_t(std::clamp(int(node->custom1),
                                       int(TEX_SHAPE_CIRCLE),
                                       int(TEX_SHAPE_MAX) - 1));
  }
  if (node->custom2 < 3 || node->custom2 > 16) {
    node->custom2 = int16_t(std::clamp(int(node->custom2), 3, 16));
  }

  /* Keep legacy `star_points` (custom2, saved in old .blend files) and the Points socket in
   * sync without overwriting user edits on either side. `custom3` stores the last synced value. */
  bNodeSocket *points_sock = shape_socket_at(node, SH_SOCK_POINTS);
  if (points_sock != nullptr && points_sock->default_value != nullptr &&
      points_sock->type == SOCK_FLOAT)
  {
    auto *dv = static_cast<bNodeSocketValueFloat *>(points_sock->default_value);
    const int sock_points = int(std::floor(dv->value + 0.5f));
    if (node->custom3 != node->custom2) {
      /* RNA property or legacy file changed custom2. */
      dv->value = float(std::clamp(int(node->custom2), 3, 64));
      node->custom3 = node->custom2;
    }
    else if (sock_points != int(node->custom3)) {
      node->custom2 = int16_t(std::clamp(sock_points, 3, 16));
      node->custom3 = node->custom2;
    }
  }
  if (bNodeSocket *distance = bke::node_find_socket(*node, SOCK_OUT, "Distance"_ustr)) {
    tex_sdf_output_socket_init(distance);
  }
  apply_socket_visibility(node);
}

static void shape_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  layout.prop(ptr, "shape", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Shape"), ICON_NONE);
  if (node->storage == nullptr) {
    return;
  }
  ui::Layout &col = layout.column(false);
  col.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
  if (RNA_boolean_get(ptr, "tileable")) {
    ui::Layout &row = col.row(false);
    row.prop(ptr, "tile_x", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("X"), ICON_NONE);
    row.prop(ptr, "tile_y", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("Y"), ICON_NONE);
  }
  col.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert"), ICON_NONE);
}

}  // namespace texture_shape_node

void register_node_type_tex_shape()
{
  using namespace texture_shape_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeShape"_ustr, TEX_NODE_SHAPE);
  ntype.ui_name = "Shape";
  ntype.ui_description = "Generate a procedural shape mask, distance field, height and local coordinates";
  ntype.nclass = NODE_CLASS_PATTERN;
  ntype.default_width = 180;
  ntype.draw_buttons = shape_draw_buttons;
  ntype.initfunc = shape_init;
  ntype.updatefunc = shape_update;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_type_storage(ntype,
                         "NodeTexBase",
                         node_free_standard_storage<NodeTexBase>,
                         node_copy_standard_storage<NodeTexBase>);
  bke::node_register_type(ntype);
}

}  // namespace blender
