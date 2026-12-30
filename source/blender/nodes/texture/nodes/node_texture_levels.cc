/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Levels color adjustment for the Texture Node Editor, inspired by the Levels filter of
 * Substance Designer. Each RGB channel is normalized from an input range, optionally clamped to
 * [0, 1], shaped by a midtone gamma and remapped into an output range. Alpha is preserved.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"
#include "RNA_access.hh"

#include "UI_interface_c.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_levels {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    /* Values are edited from the histogram ramp in draw_buttons; SOCK_HIDE_VALUE keeps
     * the socket rows link-only. Ranges stay wide so linked/HDR values outside [0, 1]
     * keep working exactly as before. */
    {SOCK_FLOAT, N_("Input Min"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_NONE, SOCK_HIDDEN},
    {SOCK_FLOAT, N_("Input Max"), 1.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_NONE, SOCK_HIDDEN},
    {SOCK_FLOAT, N_("Gamma"), 1.0f, 0.0f, 0.0f, 0.0f, 0.001f, 10.0f, PROP_NONE, SOCK_HIDDEN},
    {SOCK_FLOAT, N_("Output Min"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_NONE, SOCK_HIDDEN},
    {SOCK_FLOAT, N_("Output Max"), 1.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_NONE, SOCK_HIDDEN},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static float adjust_channel(const float value,
                            const float in_min,
                            const float in_max,
                            const float gamma,
                            const float out_min,
                            const float out_max,
                            const bool clamp_output)
{
  const float span = in_max - in_min;
  /* A degenerate input range maps everything to the start of the range. */
  float t = span == 0.0f ? 0.0f : (value - in_min) / span;
  if (clamp_output) {
    t = std::clamp(t, 0.0f, 1.0f);
  }
  /* Gamma follows the Levels convention (x^(1/gamma)); values <= 0 disable the adjustment.
   * Non-positive values are left untouched, matching math::safe_pow and the Cycles Gamma node. */
  const float safe_gamma = gamma > 0.0f ? gamma : 1.0f;
  if (t > 0.0f) {
    t = std::pow(t, 1.0f / safe_gamma);
  }
  return out_min + t * (out_max - out_min);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  tex_input_rgba(out, in[0], p, thread);
  const float in_min = tex_input_value(in[1], p, thread);
  const float in_max = tex_input_value(in[2], p, thread);
  const float gamma = tex_input_value(in[3], p, thread);
  const float out_min = tex_input_value(in[4], p, thread);
  const float out_max = tex_input_value(in[5], p, thread);
  const bool clamp_output = (node->custom1 & 1) != 0;
  for (int i = 0; i < 3; i++) {
    out[i] = adjust_channel(
        out[i], in_min, in_max, gamma, out_min, out_max, clamp_output);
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
  node->custom1 = 1; /* Clamp output enabled by default. */
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  /* Substance-style histogram ramp: 3 draggable handles on top (input min / gamma /
   * input max) and 2 at the bottom (output min / output max), bound to the sockets. */
  ui::template_levels_histogram(&layout, ptr);
  ui::Layout &row = layout.row(false);
  row.prop(ptr, "clamp_output", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Clamp"), ICON_NONE);
  PointerRNA op_ptr = row.op("NODE_OT_levels_output_invert", IFACE_("Invert"), ICON_NONE);
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  RNA_string_set(&op_ptr, "node_name", node.name);
}

}  // namespace texture_levels

void register_node_type_tex_levels()
{
  using namespace texture_levels;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeLevels"_ustr, TEX_NODE_LEVELS);
  ntype.ui_name = "Levels";
  ntype.ui_description = "Remap color values with input and output ranges and midtone gamma";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = 220;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
