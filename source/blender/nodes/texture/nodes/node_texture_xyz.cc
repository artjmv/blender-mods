/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_texture_util.hh"

namespace blender {
namespace texture_xyz {

static void combine(float *out, TexParams *p, bNode * /*node*/, bNodeStack **in, short thread)
{
  for (int i = 0; i < 3; i++) {
    out[i] = tex_input_value(in[i], p, thread);
  }
}

template<int Component>
static void separate(float *out, TexParams *p, bNode * /*node*/, bNodeStack **in, short thread)
{
  float value[3];
  tex_input_vec(value, in[0], p, thread);
  *out = value[Component];
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *call = static_cast<TexCallData *>(data);
  if (node->type_legacy == TEX_NODE_COMBINE_XYZ) {
    tex_output(node, execdata, in, out[0], combine, call);
    return;
  }
  tex_output(node, execdata, in, out[0], separate<0>, call);
  tex_output(node, execdata, in, out[1], separate<1>, call);
  tex_output(node, execdata, in, out[2], separate<2>, call);
}

}  // namespace texture_xyz

void register_node_type_tex_combine_xyz()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeCombineXYZ"_ustr, TEX_NODE_COMBINE_XYZ);
  ntype.ui_name = "Combine XYZ";
  ntype.ui_description = "Create a vector from its X, Y and Z components";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = bke::node_type_find("ShaderNodeCombineXYZ"_ustr)->declare;
  ntype.exec_fn = texture_xyz::exec;
  bke::node_register_type(ntype);
}

void register_node_type_tex_separate_xyz()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeSeparateXYZ"_ustr, TEX_NODE_SEPARATE_XYZ);
  ntype.ui_name = "Separate XYZ";
  ntype.ui_description = "Split a vector into its X, Y and Z components";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = bke::node_type_find("ShaderNodeSeparateXYZ"_ustr)->declare;
  ntype.exec_fn = texture_xyz::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
