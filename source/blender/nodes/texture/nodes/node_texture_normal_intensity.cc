/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include <cmath>

#include "node_texture_util.hh"

namespace blender {

/* Normal Intensity.
 *
 * Encoded tangent-space normal map in, slope scaled by Intensity and renormalized.
 * Encoding: rgb = normal * 0.5 + 0.5, flat normal = (0.5, 0.5, 1.0). Alpha is preserved.
 *
 *   n.xy = (rgb.xy * 2 - 1) * Intensity
 *   n.z  = rgb.z * 2 - 1
 *   if (length(n) > 0) n /= length(n); else n = (0, 0, 1);
 *   out  = (n * 0.5 + 0.5, alpha)
 *
 * Pointwise: no neighbors, no coordinate dependence, so it is tileable by construction and can be
 * evaluated per pixel on CPU or GPU. The GPU emitter in node_texture_gpu.cc implements the same
 * formula. */

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Normal"), 0.5f, 0.5f, 1.0f, 1.0f},
    {SOCK_FLOAT, N_("Intensity"), 1.0f, 0.0f, 0.0f, 0.0f, -10.0f, 10.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Normal")},
    {-1, ""},
};

static void normal_intensity(float *out,
                             TexParams *p,
                             bNode * /*node*/,
                             bNodeStack **in,
                             short thread)
{
  float color[4];
  tex_input_rgba(color, in[0], p, thread);
  const float intensity = tex_input_value(in[1], p, thread);

  float x = (color[0] * 2.0f - 1.0f) * intensity;
  float y = (color[1] * 2.0f - 1.0f) * intensity;
  float z = color[2] * 2.0f - 1.0f;
  const float len = std::sqrt(x * x + y * y + z * z);
  if (len > 0.0f) {
    const float inv = 1.0f / len;
    x *= inv;
    y *= inv;
    z *= inv;
  }
  else {
    x = 0.0f;
    y = 0.0f;
    z = 1.0f;
  }

  out[0] = x * 0.5f + 0.5f;
  out[1] = y * 0.5f + 0.5f;
  out[2] = z * 0.5f + 0.5f;
  out[3] = color[3];
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], normal_intensity, static_cast<TexCallData *>(data));
}

void register_node_type_tex_normal_intensity()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeNormalIntensity"_ustr, TEX_NODE_NORMAL_INTENSITY);
  ntype.ui_name = "Normal Intensity";
  ntype.ui_description = "Scale the slope of a tangent-space normal map by an intensity factor";
  ntype.enum_name_legacy = "NORMAL_INTENSITY";
  ntype.nclass = NODE_CLASS_CONVERTER;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
