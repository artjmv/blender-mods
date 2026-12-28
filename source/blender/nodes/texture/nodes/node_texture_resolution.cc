/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Texture Resolution: outputs the current evaluation grid resolution and the
 * UV size of one pixel (1 / min(width, height)), matching the pixel size used
 * by relative-size texture nodes such as Edge Detect and Dilate/Erode.
 */

#include "node_texture_blur_math.hh"
#include "node_texture_units.hh"
#include "node_texture_util.hh"

#include "BKE_node.hh"

namespace blender {

using bke::bNodeSocketTemplate;

static bNodeSocketTemplate inputs[1] = {
    {-1, ""},
};

static bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Resolution X")},
    {SOCK_FLOAT, N_("Resolution Y")},
    {SOCK_FLOAT, N_("Pixel Size")},
    {-1, ""},
};

static void valuefn_x(float *out, TexParams *p, bNode * /*node*/, bNodeStack ** /*in*/, short /*thread*/)
{
  *out = float(texture_blur::grid_extent(p->resolution_x));
}

static void valuefn_y(float *out, TexParams *p, bNode * /*node*/, bNodeStack ** /*in*/, short /*thread*/)
{
  *out = float(texture_blur::grid_extent(p->resolution_y));
}

static void valuefn_pixel(float *out, TexParams *p, bNode * /*node*/, bNodeStack ** /*in*/, short /*thread*/)
{
  const int w = texture_blur::grid_extent(p->resolution_x);
  const int h = texture_blur::grid_extent(p->resolution_y);
  *out = texture_units::pixel_size_uv(w, h);
}

static void exec(void *data, int /*thread*/, bNode *node, bNodeExecData *execdata, bNodeStack **in, bNodeStack **out)
{
  TexCallData *tex_call_data = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], &valuefn_x, tex_call_data);
  tex_output(node, execdata, in, out[1], &valuefn_y, tex_call_data);
  tex_output(node, execdata, in, out[2], &valuefn_pixel, tex_call_data);
}

void register_node_type_tex_texture_resolution()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeTextureResolution"_ustr, TEX_NODE_TEXTURE_RESOLUTION);
  ntype.ui_name = "Texture Resolution";
  ntype.ui_description = "Current texture resolution and UV pixel size";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.default_width = 160;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;
  bke::node_register_type(ntype);
}

} // namespace blender
