/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "node_texture_util.hh"

namespace blender::texture_value_select {

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Grayscale"_ustr)
      .default_value(0.0f)
      .description("Value to test against the selection");
  b.add_input<nodes::decl::Float>("Position"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Center of the selected range");
  b.add_input<nodes::decl::Float>("Range"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Width of the selection measured at half weight");
  b.add_input<nodes::decl::Float>("Contrast"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Sharpen the selection edges up to a binary mask");
  b.add_output<nodes::decl::Float>("Grayscale"_ustr).description("Selection weight");
}

static void evaluate(float *out, TexParams *params, bNode *, bNodeStack **in, short thread)
{
  const float value = tex_input_value(in[0], params, thread);
  const float position = std::clamp(tex_input_value(in[1], params, thread), 0.0f, 1.0f);
  const float width = std::clamp(tex_input_value(in[2], params, thread), 0.0f, 1.0f);
  const float contrast = std::clamp(tex_input_value(in[3], params, thread), 0.0f, 1.0f);
  /* Keep the half-weight boundary fixed as the falloff narrows. */
  const float feather = width * (1.0f - contrast);
  const float margin = 0.5f * (width + feather) - std::abs(value - position);
  *out = feather > 0.0f ? std::clamp(margin / feather, 0.0f, 1.0f) : float(margin >= 0.0f);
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

}  // namespace blender::texture_value_select

namespace blender {

void register_node_type_tex_value_select()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeValueSelect"_ustr, TEX_NODE_VALUE_SELECT);
  ntype.ui_name = "Value Select";
  ntype.ui_description = "Select a band of grayscale values and control the softness of its edges";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_value_select::declare;
  ntype.exec_fn = texture_value_select::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
