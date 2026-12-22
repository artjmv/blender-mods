/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Random Transform node for the Texture Node Editor, inspired by the distribution generators of
 * Substance Designer. The node maps procedural coordinates into a per-cell random frame: each
 * cell of the Tiles grid receives a deterministic pseudo-random offset, rotation and scale
 * derived from the integer cell index and Seed, so downstream generators (Shape, Pattern, ...)
 * can be scattered over the surface without neighbour sampling. The extended controls add a
 * Pivot, Translation, uniform or per-axis (X/Y) Scale, quantized Rotation (Rotation Step, in
 * radians) and a per-cell Mirror flip; every property reads its own independent channel of the
 * cell hash, seeded by the cell index and Seed.
 *
 * Evaluation is pointwise. With Tileable enabled the coordinate is wrapped per axis to [-1, 1)
 * (period two units) before the cell grid is evaluated, so the output is strictly periodic on
 * the enabled axes. The hash and the transform are identical in CPU, GLSL (compute / EEVEE
 * material) and Cycles.
 */

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "MEM_guardedalloc.h"

#include "node_texture_random_transform_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {
namespace texture_random_transform {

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
    {SOCK_VECTOR, N_("Tiles"), 4.0f, 4.0f, 1.0f, 0.0f, 1.0f, 1024.0f, PROP_XYZ},
    {SOCK_FLOAT, N_("Seed"), 0.0f, 0.0f, 0.0f, 0.0f, -1000000.0f, 1000000.0f, PROP_NONE},
    {SOCK_VECTOR,
     N_("Offset Min"),
     -0.1f,
     -0.1f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_TRANSLATION},
    {SOCK_VECTOR,
     N_("Offset Max"),
     0.1f,
     0.1f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_TRANSLATION},
    {SOCK_FLOAT, N_("Rotation Min"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT, N_("Rotation Max"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT, N_("Scale Min"), 1.0f, 0.0f, 0.0f, 0.0f, 0.001f, 1000.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Scale Max"), 1.0f, 0.0f, 0.0f, 0.0f, 0.001f, 1000.0f, PROP_NONE},
    {SOCK_VECTOR,
     N_("Pivot"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_TRANSLATION},
    {SOCK_VECTOR,
     N_("Translation"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_TRANSLATION},
    {SOCK_FLOAT, N_("Rotation Step"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1000.0f, PROP_ANGLE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_VECTOR, N_("Vector")},
    {-1, ""},
};

/** Smallest allowed random scale; mirrors `max(scale, 1e-4)` in GLSL and Cycles. */
static constexpr float RANDOM_SCALE_EPSILON = 1.0e-4f;

/** `node->custom1` flags (stored on the node, hashed into the GPU cache revision). */
static constexpr int RT_FLAG_PER_AXIS_SCALE = 1 << 0;
static constexpr int RT_FLAG_MIRROR = 1 << 1;

static void evaluate_random_transform(float out[3],
                                      const float coord[3],
                                      const float tiles[3],
                                      const float seed,
                                      const float offset_min[3],
                                      const float offset_max[3],
                                      const float rotation_min,
                                      const float rotation_max,
                                      const float scale_min,
                                      const float scale_max,
                                      const float pivot[3],
                                      const float translation[3],
                                      const float rotation_step,
                                      const int custom_flags,
                                      const int tile_flags)
{
  float qx = coord[0];
  float qy = coord[1];
  if (tile_flags & TEX_TILE_ON) {
    if ((tile_flags & TEX_TILE_X_OFF) == 0) {
      qx = wrap_axis(qx);
    }
    if ((tile_flags & TEX_TILE_Y_OFF) == 0) {
      qy = wrap_axis(qy);
    }
  }

  /* Tiles is the number of cells across the two-unit coordinate period. */
  const float tx = std::max(tiles[0], 1.0f);
  const float ty = std::max(tiles[1], 1.0f);
  const float step_x = 2.0f / tx;
  const float step_y = 2.0f / ty;
  /* Cell index (integer-valued float) and its center in the [-1, 1] grid. */
  const float cell_x = std::floor((qx + 1.0f) * 0.5f * tx);
  const float cell_y = std::floor((qy + 1.0f) * 0.5f * ty);
  const float center_x = -1.0f + (cell_x + 0.5f) * step_x;
  const float center_y = -1.0f + (cell_y + 0.5f) * step_y;

  const float hash_state = cell_hash(cell_x, cell_y, std::floor(seed));
  const float r_offset_x = cell_channel(hash_state, CH_OFFSET_X);
  const float r_offset_y = cell_channel(hash_state, CH_OFFSET_Y);
  const float r_rotation = cell_channel(hash_state, CH_ROTATION);
  const float r_scale = cell_channel(hash_state, CH_SCALE);

  const float offset_x = offset_min[0] + (offset_max[0] - offset_min[0]) * r_offset_x;
  const float offset_y = offset_min[1] + (offset_max[1] - offset_min[1]) * r_offset_y;
  const float rotation = quantize_rotation(
      rotation_min + (rotation_max - rotation_min) * r_rotation, rotation_step);
  const float scale_raw = scale_min + (scale_max - scale_min) * r_scale;
  float scale_x = std::max(scale_raw, RANDOM_SCALE_EPSILON);
  float scale_y = scale_x;
  if (custom_flags & RT_FLAG_PER_AXIS_SCALE) {
    /* The Y channel is independent of the X/uniform scale channel. */
    const float r_scale_y = cell_channel(hash_state, CH_SCALE_Y);
    const float scale_y_raw = scale_min + (scale_max - scale_min) * r_scale_y;
    scale_y = std::max(scale_y_raw, RANDOM_SCALE_EPSILON);
  }

  float dx = qx - center_x - offset_x - translation[0] - pivot[0];
  float dy = qy - center_y - offset_y - translation[1] - pivot[1];
  if (custom_flags & RT_FLAG_MIRROR) {
    dx *= mirror_sign(cell_channel(hash_state, CH_MIRROR_X));
    dy *= mirror_sign(cell_channel(hash_state, CH_MIRROR_Y));
  }
  const float cos_r = std::cos(rotation);
  const float sin_r = std::sin(rotation);
  /* Inverse transform so a downstream shape rotated by `rotation` appears rotated by +rotation
   * around the pivot, matching the convention of the Shape generator. */
  const float local_x = cos_r * dx + sin_r * dy;
  const float local_y = -sin_r * dx + cos_r * dy;

  out[0] = local_x / scale_x + pivot[0];
  out[1] = local_y / scale_y + pivot[1];
  out[2] = coord[2];
}

static void colorfn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const NodeTexBase *base = static_cast<const NodeTexBase *>(node->storage);
  const int tile_flags = base != nullptr ? int(base->tile_flags) : 0;

  float coord[3];
  const bNodeSocket *coord_sock = static_cast<const bNodeSocket *>(node->inputs.first());
  const bNodeLink *link = coord_sock != nullptr ? coord_sock->link : nullptr;
  const bool linked = link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
                      (link->flag & NODE_LINK_VALID);
  if (linked) {
    tex_input_vec(coord, in[0], p, thread);
  }
  else {
    /* Unlinked Vector samples the implicit procedural coordinate like Shape/modern nodes. */
    copy_v3_v3(coord, p->co);
  }

  float tiles[3];
  float offset_min[3];
  float offset_max[3];
  tex_input_vec(tiles, in[1], p, thread);
  const float seed = tex_input_value(in[2], p, thread);
  tex_input_vec(offset_min, in[3], p, thread);
  tex_input_vec(offset_max, in[4], p, thread);
  const float rotation_min = tex_input_value(in[5], p, thread);
  const float rotation_max = tex_input_value(in[6], p, thread);
  const float scale_min = tex_input_value(in[7], p, thread);
  const float scale_max = tex_input_value(in[8], p, thread);

  float pivot[3] = {0.0f, 0.0f, 0.0f};
  float translation[3] = {0.0f, 0.0f, 0.0f};
  float rotation_step = 0.0f;
  const int count = BLI_listbase_count(&node->inputs);
  if (count >= 12) {
    tex_input_vec(pivot, in[9], p, thread);
    tex_input_vec(translation, in[10], p, thread);
    rotation_step = tex_input_value(in[11], p, thread);
  }

  evaluate_random_transform(out,
                            coord,
                            tiles,
                            seed,
                            offset_min,
                            offset_max,
                            rotation_min,
                            rotation_max,
                            scale_min,
                            scale_max,
                            pivot,
                            translation,
                            rotation_step,
                            int(node->custom1),
                            tile_flags);
  out[3] = 1.0f;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], colorfn, static_cast<TexCallData *>(data));
}

static void random_transform_init(bNodeTree * /*ntree*/, bNode *node)
{
  NodeTexBase *base = MEM_new<NodeTexBase>(__func__);
  BKE_texture_mapping_default(&base->tex_mapping, TEXMAP_TYPE_POINT);
  BKE_texture_colormapping_default(&base->color_mapping);
  base->tile_flags = 0;
  node->custom1 = 0;
  node->storage = base;
}

static void random_transform_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  if (ptr->data == nullptr) {
    return;
  }
  const bNode *node = static_cast<const bNode *>(ptr->data);
  if (node->storage == nullptr) {
    return;
  }
  ui::Layout &col = layout.column(false);
  col.prop(ptr, "per_axis_scale", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Per-Axis Scale"), ICON_NONE);
  col.prop(ptr, "mirror", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Mirror"), ICON_NONE);
  col.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
  if (RNA_boolean_get(ptr, "tileable")) {
    ui::Layout &row = col.row(false);
    row.prop(
        ptr, "tile_x", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("X"), ICON_NONE);
    row.prop(
        ptr, "tile_y", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("Y"), ICON_NONE);
  }
}

}  // namespace texture_random_transform

void register_node_type_tex_random_transform()
{
  using namespace texture_random_transform;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeRandomTransform"_ustr, TEX_NODE_RANDOM_TRANSFORM);
  ntype.ui_name = "Random Transform";
  ntype.ui_description =
      "Transform coordinates with a pseudo-random offset, rotation, scale, pivot, translation "
      "and mirror per tile cell";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.default_width = 180;
  ntype.draw_buttons = random_transform_draw_buttons;
  ntype.initfunc = random_transform_init;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_type_storage(ntype,
                         "NodeTexBase",
                         node_free_standard_storage<NodeTexBase>,
                         node_copy_standard_storage<NodeTexBase>);
  bke::node_register_type(ntype);
}

}  // namespace blender
