/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "node_shader_util.hh"

namespace blender {
namespace nodes::node_shader_scene_depth_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Float>("Depth"_ustr).description("View-space depth of the opaque scene");
}

static int node_shader_gpu(GPUMaterial *mat,
                           bNode *node,
                           bNodeExecData * /*execdata*/,
                           GPUNodeStack *in,
                           GPUNodeStack *out)
{
  GPU_material_flag_set(mat, GPU_MATFLAG_RAYCAST);
  return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                   node,
                                   "node_scene_depth",
                                   in,
                                   out,
                                   {GPU_kernel_globals(), GPU_shading_data()});
}

}  // namespace nodes::node_shader_scene_depth_cc

void register_node_type_sh_scene_depth()
{
  namespace file_ns = nodes::node_shader_scene_depth_cc;

  static bke::bNodeType ntype;
  sh_node_type_base(&ntype, "ShaderNodeSceneDepth"_ustr);
  ntype.ui_name = "Scene Depth";
  ntype.ui_description = "Read the view-space depth of the opaque scene at the current pixel";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.add_ui_poll = object_eevee_shader_nodes_poll;
  ntype.declare = file_ns::node_declare;
  ntype.gpu_fn = file_ns::node_shader_gpu;

  bke::node_register_type(ntype);
}

}  // namespace blender
