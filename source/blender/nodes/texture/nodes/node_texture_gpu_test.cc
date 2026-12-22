/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Internal hidden validation node for the GPU multipass pipeline (GPU05).
 * On GPU it runs as a Neighborhood pass with radius 1: a 3x3 box average of its input image,
 * read through the GPU04 sampling library (Repeat when Tileable, Halo/Clip otherwise).
 * The CPU evaluator is a plain pass-through; parity tests build the CPU oracle with the
 * GPU04 reference sampler. The node is intentionally not exposed in the Add menu.
 */

#include "node_texture_util.hh"

namespace blender {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static void evaluate(float *out, TexParams *p, bNode * /*node*/, bNodeStack **in, short thread)
{
  tex_input_rgba(out, in[0], p, thread);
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
  node->custom1 = 0;
}

void register_node_type_tex_gpu_test()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeGPUTest"_ustr, TEX_NODE_GPU_TEST);
  ntype.ui_name = "GPU Internal Test";
  ntype.ui_description = "Internal validation node for GPU multipass neighbor sampling";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 160;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
