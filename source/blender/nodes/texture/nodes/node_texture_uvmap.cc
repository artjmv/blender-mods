/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * UV Map (Texture Editor).
 *
 * Exposes the UV coordinates of the procedural texture domain as a Vector output, matching the
 * Shader Editor UV Map node convention: XY in [0, 1] with Z = 0. The texture domain spans
 * [-1, 1] in XY (see `TextureNodeImage` unlinked sampling), so `uv = (co.xy + 1) * 0.5`. This
 * replaces the legacy Coordinates node + manual remap chain for texture trees. The arithmetic is
 * emitted identically by the GPU evaluator (`node_texture_gpu.cc`) and cached by the CPU
 * materializer used by EEVEE and Cycles.
 */

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"

#include "NOD_socket_declarations.hh"

#include "node_texture_util.hh"

namespace blender {

namespace {

void uvfn(float *out, TexParams *p, bNode * /*node*/, bNodeStack ** /*in*/, short /*thread*/)
{
  out[0] = (p->co[0] + 1.0f) * 0.5f;
  out[1] = (p->co[1] + 1.0f) * 0.5f;
  out[2] = 0.0f;
}

void exec(void *data,
          int /*thread*/,
          bNode *node,
          bNodeExecData *execdata,
          bNodeStack **in,
          bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], uvfn, static_cast<TexCallData *>(data));
}

void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_output<nodes::decl::Vector>("UV"_ustr)
      .description("UV coordinates of the texture domain in [0, 1], with Z = 0");
}

}  // namespace

void register_node_type_tex_uvmap()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeUVMap"_ustr, TEX_NODE_UVMAP);
  ntype.ui_name = "UV Map";
  ntype.ui_description = "UV coordinates of the texture domain in [0, 1], with Z = 0";
  ntype.enum_name_legacy = "UVMAP";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = declare;
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
