/* SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>

#include "BLI_math_base.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_color_adjust {

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  tex_input_rgba(out, in[0], p, thread);
  const float factor = tex_input_value(in[1], p, thread);
  if (node->type_legacy == TEX_NODE_GAMMA) {
    for (int i = 0; i < 3; i++) {
      out[i] = math::safe_pow(out[i], factor);
    }
    return;
  }

  /* Match gpu_shader_material_bright_contrast. Preserve alpha and HDR highlights. */
  const float contrast = tex_input_value(in[2], p, thread);
  const float offset = factor - 0.5f * contrast;
  for (int i = 0; i < 3; i++) {
    out[i] = std::max((1.0f + contrast) * out[i] + offset, 0.0f);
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

static void register_adjustment(bke::bNodeType &ntype, const UString shader_id)
{
  const bke::bNodeType *shader = bke::node_type_find(shader_id);
  BLI_assert(shader != nullptr);
  ntype.ui_name = shader->ui_name;
  ntype.ui_description = shader->ui_description;
  ntype.nclass = shader->nclass;
  ntype.declare = shader->declare;
  ntype.default_width = shader->default_width;
  ntype.exec_fn = exec;
  bke::node_register_type(ntype);
}

}  // namespace texture_color_adjust

void register_node_type_tex_gamma()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeGamma"_ustr, TEX_NODE_GAMMA);
  texture_color_adjust::register_adjustment(ntype, "ShaderNodeGamma"_ustr);
}

void register_node_type_tex_brightcontrast()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeBrightContrast"_ustr, TEX_NODE_BRIGHTCONTRAST);
  texture_color_adjust::register_adjustment(ntype, "ShaderNodeBrightContrast"_ustr);
}

}  // namespace blender
