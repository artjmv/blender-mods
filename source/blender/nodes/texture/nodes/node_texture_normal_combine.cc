/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR05 · Normal Combine (Texture Editor).
 *
 * Combines two encoded tangent-space normal maps by adding their partial-derivative slopes and
 * rebuilding the Z component:
 *
 *   a = normalize(2 * A.rgb - 1)         (zero length falls back to (0, 0, 1))
 *   b = normalize(2 * B.rgb - 1)         (zero length falls back to (0, 0, 1))
 *   slope = a.xy / max(a.z, 1e-4) + Strength * b.xy / max(b.z, 1e-4)
 *   n = normalize(slope.x, slope.y, 1)
 *   out = (n * 0.5 + 0.5, A.a * B.a)
 *
 * The operation is purely pointwise: it never reads the procedural coordinate, so it preserves
 * the periodicity of Tileable inputs. The exact same arithmetic (including the guards) is emitted
 * in GLSL by node_texture_gpu.cc and lowered to Cycles nodes in intern/cycles/blender/shader.cpp.
 */

#include <cmath>

#include "node_texture_util.hh"

namespace blender {

namespace {

/* Keep in sync with the GLSL emitter (node_texture_gpu.cc) and the Cycles lowering
 * (intern/cycles/blender/shader.cpp). */
constexpr float NORMAL_EPSILON_SQ = 1e-12f;
constexpr float NORMAL_MIN_Z = 1e-4f;

void decode_normal_safe(float r[3], const float rgb[3])
{
  const float v[3] = {rgb[0] * 2.0f - 1.0f, rgb[1] * 2.0f - 1.0f, rgb[2] * 2.0f - 1.0f};
  const float len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (len_sq > NORMAL_EPSILON_SQ) {
    const float inv_len = 1.0f / std::sqrt(len_sq);
    r[0] = v[0] * inv_len;
    r[1] = v[1] * inv_len;
    r[2] = v[2] * inv_len;
    return;
  }
  r[0] = 0.0f;
  r[1] = 0.0f;
  r[2] = 1.0f;
}

void normal_combine(float *out,
                    TexParams *p,
                    bNode * /*node*/,
                    bNodeStack **in,
                    short thread)
{
  float ca[4], cb[4];
  tex_input_rgba(ca, in[0], p, thread);
  tex_input_rgba(cb, in[1], p, thread);
  const float strength = tex_input_value(in[2], p, thread);

  float a[3], b[3];
  decode_normal_safe(a, ca);
  decode_normal_safe(b, cb);

  const float za = a[2] > NORMAL_MIN_Z ? a[2] : NORMAL_MIN_Z;
  const float zb = b[2] > NORMAL_MIN_Z ? b[2] : NORMAL_MIN_Z;
  const float sx = a[0] / za + strength * (b[0] / zb);
  const float sy = a[1] / za + strength * (b[1] / zb);
  const float len = std::sqrt(sx * sx + sy * sy + 1.0f);
  const float inv_len = 1.0f / len;

  out[0] = sx * inv_len * 0.5f + 0.5f;
  out[1] = sy * inv_len * 0.5f + 0.5f;
  out[2] = inv_len * 0.5f + 0.5f;
  out[3] = ca[3] * cb[3];
}

void exec(void *data,
          int /*thread*/,
          bNode *node,
          bNodeExecData *execdata,
          bNodeStack **in,
          bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], normal_combine, static_cast<TexCallData *>(data));
}

}  // namespace

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Normal A"), 0.5f, 0.5f, 1.0f, 1.0f},
    {SOCK_RGBA, N_("Normal B"), 0.5f, 0.5f, 1.0f, 1.0f},
    {SOCK_FLOAT, N_("Strength"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, PROP_FACTOR},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Normal")},
    {-1, ""},
};

void register_node_type_tex_normal_combine()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeNormalCombine"_ustr, TEX_NODE_NORMAL_COMBINE);
  ntype.ui_name = "Normal Combine";
  ntype.ui_description = "Combine two tangent-space normal maps by adding their slopes";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
