/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include "node_texture_util.hh"

#include "BKE_texture.h"
#include "BKE_material.hh"
#include "BKE_node_runtime.hh"

#include "BLI_math_vector_c.hh"

#include "DNA_material_types.h"

#include "RE_texture.h"

namespace blender {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color1"), 1.0f, 1.0f, 1.0f, 1.0f},
    {SOCK_RGBA, N_("Color2"), 0.0f, 0.0f, 0.0f, 1.0f},
    {SOCK_VECTOR, N_("Vector")},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {SOCK_FLOAT, N_("Value")},
    {SOCK_FLOAT, N_("Alpha")},
    {-1, ""},
};

enum class Channel { Color, Value, Alpha };

template<Channel channel>
static void sample(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  Tex *texture = id_cast<Tex *>(node->id);
  if (!texture || node->custom2 || !node->runtime->need_exec) {
    if constexpr (channel == Channel::Color) {
      zero_v4(out);
    }
    else {
      *out = 0;
    }
    return;
  }

  float co[3];
  const bNodeSocket *vec_socket = static_cast<const bNodeSocket *>(node->inputs.first());
  for (int i = 0; vec_socket != nullptr && i < 2; i++) {
    vec_socket = static_cast<const bNodeSocket *>(vec_socket->next);
  }
  const bool vector_linked = vec_socket != nullptr && vec_socket->link != nullptr &&
                             !(vec_socket->link->flag & NODE_LINK_MUTED) &&
                             vec_socket->link->fromnode != nullptr;
  if (vector_linked && in[2] != nullptr) {
    tex_input_vec(co, in[2], p, thread);
  }
  else {
    copy_v3_v3(co, p->co);
  }
  TexResult result{};
  const int type = multitex_nodes(texture, co, &result, thread, nullptr, nullptr);
  if constexpr (channel == Channel::Value) {
    *out = result.tin;
  }
  else if constexpr (channel == Channel::Alpha) {
    *out = result.talpha ? result.trgba[3] : 1.0f;
  }
  else if (type & TEX_RGB) {
    copy_v4_v4(out, result.trgba);
  }
  else {
    float col2[4];
    tex_input_rgba(out, in[0], p, thread);
    tex_input_rgba(col2, in[1], p, thread);
    ramp_blend(MA_RAMP_BLEND, out, result.tin, col2);
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  auto *call = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], &sample<Channel::Color>, call);
  tex_output(node, execdata, in, out[1], &sample<Channel::Value>, call);
  tex_output(node, execdata, in, out[2], &sample<Channel::Alpha>, call);
}

void register_node_type_tex_texture()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeTexture"_ustr, TEX_NODE_TEXTURE);
  ntype.ui_name = "Texture";
  ntype.default_width = bke::NodeWidth::_240;
  ntype.enum_name_legacy = "TEXTURE";
  ntype.nclass = NODE_CLASS_INPUT;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;
  ntype.flag |= NODE_PREVIEW;
  ntype.poll = tex_node_poll_hidden;

  bke::node_register_type(ntype);
}

}  // namespace blender
