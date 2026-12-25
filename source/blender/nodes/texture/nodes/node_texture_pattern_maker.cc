/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Pattern Maker generator node for the Texture Node Editor. Unlike Pattern, it carries no
 * built-in figures: it builds a deterministic cell grid (with optional row offset, cell margin
 * and mirror/checker layout modes) and samples its input Texture around the center of each
 * cell, mapping every cell to a local coordinate in [-1, 1]. The Background color shows through
 * the margin band and through the swapped cells of the Checker Swap mode.
 *
 * The node is pointwise and periodic in the coordinate space with a period of two coordinate
 * units, matching the reference frame of the Pattern families. The cell grid and the per-cell
 * hash are shared by CPU, GLSL (compute and material backends) and Cycles.
 */

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_pattern_maker_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {
namespace texture_pattern_maker_node {

using namespace blender::texture_pattern_maker;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Texture"), 0.0f, 0.0f, 0.0f, 1.0f},
    {SOCK_VECTOR,
     N_("Vector"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_NONE},
    {SOCK_FLOAT, N_("Repeat X"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Repeat Y"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Row Offset"), 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Offset X"), 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, 2.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Offset Y"), 0.0f, 0.0f, 0.0f, 0.0f, -2.0f, 2.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Rotation"), 0.0f, 0.0f, 0.0f, 0.0f, -360.0f, 360.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Scale X"), 1.0f, 0.0f, 0.0f, 0.0f, -64.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Scale Y"), 1.0f, 0.0f, 0.0f, 0.0f, -64.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Margin"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.49f, PROP_FACTOR},
    {SOCK_RGBA, N_("Background"), 0.0f, 0.0f, 0.0f, 1.0f},
    {SOCK_FLOAT, N_("Random Offset X"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Random Offset Y"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Random Rotation"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 360.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Random Scale X"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.95f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Random Scale Y"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.95f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Seed"), 0.0f, 0.0f, 0.0f, 0.0f, -10000.0f, 10000.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Value Random"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {SOCK_FLOAT, N_("Alpha")},
    {SOCK_FLOAT, N_("Random")},
    {SOCK_FLOAT, N_("Value")},
    {-1, ""},
};

static void read_coord(float coord[3], bNode *node, TexParams *p, bNodeStack **in, short thread)
{
  const bNodeSocket *coord_sock = static_cast<const bNodeSocket *>(node->inputs.first());
  if (coord_sock != nullptr) {
    coord_sock = coord_sock->next;
  }
  const bNodeLink *link = coord_sock != nullptr ? coord_sock->link : nullptr;
  const bool linked = link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
                      (link->flag & NODE_LINK_VALID);
  if (linked) {
    tex_input_vec(coord, in[1], p, thread);
  }
  else {
    /* Unlinked Vector samples the implicit procedural coordinate like modern texture nodes. */
    copy_v3_v3(coord, p->co);
  }
}

static CellSample read_sample(bNode *node, TexParams *p, bNodeStack **in, short thread)
{
  float coord[3];
  read_coord(coord, node, p, in, thread);

  Settings settings;
  settings.repeat_x = tex_input_value(in[2], p, thread);
  settings.repeat_y = tex_input_value(in[3], p, thread);
  settings.row_offset = tex_input_value(in[4], p, thread);
  settings.offset_x = tex_input_value(in[5], p, thread);
  settings.offset_y = tex_input_value(in[6], p, thread);
  settings.rotation = tex_input_value(in[7], p, thread);
  settings.scale_x = tex_input_value(in[8], p, thread);
  settings.scale_y = tex_input_value(in[9], p, thread);
  settings.margin = tex_input_value(in[10], p, thread);
  settings.random_offset_x = tex_input_value(in[12], p, thread);
  settings.random_offset_y = tex_input_value(in[13], p, thread);
  settings.random_rotation = tex_input_value(in[14], p, thread);
  settings.random_scale_x = tex_input_value(in[15], p, thread);
  settings.random_scale_y = tex_input_value(in[16], p, thread);
  settings.seed = tex_input_value(in[17], p, thread);
  settings.value_random = tex_input_value(in[18], p, thread);
  settings.mode = std::clamp(int(node->custom1), 0, int(TEX_PATTERN_MAKER_MAX) - 1);
  return evaluate_cell(coord, settings);
}

static void sample_coord(TexParams *p, const CellSample &sample, float coord[3])
{
  coord[0] = sample.local[0];
  coord[1] = sample.local[1];
  coord[2] = p->co[2];
}

static void colorfn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const CellSample sample = read_sample(node, p, in, thread);
  if (sample.background > 0.5f) {
    tex_input_rgba(out, in[11], p, thread);
    return;
  }
  float coord[3];
  sample_coord(p, sample, coord);
  TexParams np = *p;
  np.co = coord;
  tex_input_rgba(out, in[0], &np, thread);
}

static void alpha_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const CellSample sample = read_sample(node, p, in, thread);
  if (sample.background > 0.5f) {
    float background[4];
    tex_input_rgba(background, in[11], p, thread);
    *out = background[3];
    return;
  }
  float coord[3];
  sample_coord(p, sample, coord);
  TexParams np = *p;
  np.co = coord;
  float col[4];
  tex_input_rgba(col, in[0], &np, thread);
  *out = col[3];
}

static void random_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const CellSample sample = read_sample(node, p, in, thread);
  *out = sample.random;
}

static void value_fn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const CellSample sample = read_sample(node, p, in, thread);
  if (sample.background > 0.5f) {
    *out = 0.0f;
    return;
  }
  float coord[3];
  sample_coord(p, sample, coord);
  TexParams np = *p;
  np.co = coord;
  float col[4];
  tex_input_rgba(col, in[0], &np, thread);
  *out = col[3] > 0.0f ? sample.value : 0.0f;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], colorfn, static_cast<TexCallData *>(data));
  tex_output(node, execdata, in, out[1], alpha_fn, static_cast<TexCallData *>(data));
  tex_output(node, execdata, in, out[2], random_fn, static_cast<TexCallData *>(data));
  tex_output(node, execdata, in, out[3], value_fn, static_cast<TexCallData *>(data));
}

static void pattern_maker_init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = TEX_PATTERN_MAKER_NONE;
  node->custom2 = 0;
}

static void pattern_maker_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "mode", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
}

}  // namespace texture_pattern_maker_node

void register_node_type_tex_pattern_maker()
{
  using namespace texture_pattern_maker_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodePatternMaker"_ustr, TEX_NODE_PATTERN_MAKER);
  ntype.ui_name = "Pattern Maker";
  ntype.ui_description =
      "Build a deterministic pattern from a sampled input texture without built-in figures";
  ntype.nclass = NODE_CLASS_PATTERN;
  ntype.default_width = 220;
  ntype.draw_buttons = pattern_maker_draw_buttons;
  ntype.initfunc = pattern_maker_init;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_register_type(ntype);
}

}  // namespace blender
