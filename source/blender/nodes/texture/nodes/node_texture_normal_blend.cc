/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR04 · Normal Blend (Texture Editor).
 *
 * Blends two tangent-space normal maps with a mask. The operation is purely pointwise (it never
 * reads the procedural coordinate), so it preserves the periodicity of Tileable inputs.
 */

#include <algorithm>
#include <cmath>

#include "BLI_math_vector_c.hh"
#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_blend {

/* Blend modes stored in bNode.custom1. Keep in sync with the RNA enum and with the GPU / Cycles
 * adapters. */
enum eNormalBlendMode {
  NORMAL_BLEND_WHITEOUT = 0,
  NORMAL_BLEND_REORIENTED = 1,
  NORMAL_BLEND_UDN = 2,
  NORMAL_BLEND_MIX = 3,
  NORMAL_BLEND_MODE_MAX = 4,
};

/* Squared length threshold below which a normal is considered degenerate. Matches the GLSL and
 * Cycles lowering exactly so zero-length inputs fall back to (0, 0, 1) everywhere. */
static constexpr float NORMAL_EPSILON_SQ = 1e-12f;

static void normalize_safe(float r[3], const float v[3])
{
  const float len_sq = dot_v3v3(v, v);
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

static void blend_normals(float r[3], const float a[3], const float b[3], const int mode)
{
  switch (mode) {
    case NORMAL_BLEND_REORIENTED: {
      /* Reoriented Normal Mapping (Barré-Brisebois & Hill):
       *   t = a + (0, 0, 1); u = b * (-1, -1, 1);
       *   r = normalize(t * dot(t, u) - u * t.z) */
      const float t[3] = {a[0], a[1], a[2] + 1.0f};
      const float u[3] = {-b[0], -b[1], b[2]};
      const float d = dot_v3v3(t, u);
      const float blended[3] = {
          t[0] * d - u[0] * t[2], t[1] * d - u[1] * t[2], t[2] * d - u[2] * t[2]};
      normalize_safe(r, blended);
      break;
    }
    case NORMAL_BLEND_UDN: {
      /* Unified Normal Distribution: add XY and keep the base Z. */
      const float blended[3] = {a[0] + b[0], a[1] + b[1], a[2]};
      normalize_safe(r, blended);
      break;
    }
    case NORMAL_BLEND_WHITEOUT:
    default: {
      /* Whiteout: sum XY and multiply Z. */
      const float blended[3] = {a[0] + b[0], a[1] + b[1], a[2] * b[2]};
      normalize_safe(r, blended);
      break;
    }
  }
}

static void normal_blend(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float a_raw[3], b_raw[3];
  float a[3], b[3];
  tex_input_channel(a_raw, in[0], SOCK_VECTOR, p, thread);
  tex_input_channel(b_raw, in[1], SOCK_VECTOR, p, thread);
  const float mask = tex_input_value(in[2], p, thread);
  const float opacity = tex_input_value(in[3], p, thread);

  normalize_safe(a, a_raw);
  normalize_safe(b, b_raw);

  const int mode = std::clamp(int(node->custom1), 0, NORMAL_BLEND_MODE_MAX - 1);
  const float weight = std::clamp(mask * opacity, 0.0f, 1.0f);

  float mixed[3];
  if (mode == NORMAL_BLEND_MIX) {
    mixed[0] = a[0] + (b[0] - a[0]) * weight;
    mixed[1] = a[1] + (b[1] - a[1]) * weight;
    mixed[2] = a[2] + (b[2] - a[2]) * weight;
  }
  else {
    float blended[3];
    blend_normals(blended, a, b, mode);
    mixed[0] = a[0] + (blended[0] - a[0]) * weight;
    mixed[1] = a[1] + (blended[1] - a[1]) * weight;
    mixed[2] = a[2] + (blended[2] - a[2]) * weight;
  }
  normalize_safe(out, mixed);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], normal_blend, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Vector>("Normal A"_ustr)
      .default_value({0.0f, 0.0f, 1.0f})
      .min(-1.0f)
      .max(1.0f)
      .subtype(PROP_DIRECTION)
      .description("Base tangent-space normal");
  b.add_input<nodes::decl::Vector>("Normal B"_ustr)
      .default_value({0.0f, 0.0f, 1.0f})
      .min(-1.0f)
      .max(1.0f)
      .subtype(PROP_DIRECTION)
      .description("Detail tangent-space normal");
  b.add_input<nodes::decl::Float>("Mask"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend weight between Normal A and the blended result");
  b.add_input<nodes::decl::Float>("Opacity"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Overall strength applied to the mask");
  b.add_output<nodes::decl::Vector>("Normal"_ustr)
      .subtype(PROP_DIRECTION)
      .description("Normalized blended tangent-space normal");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "blend_mode", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = short(NORMAL_BLEND_WHITEOUT);
}

}  // namespace texture_normal_blend

void register_node_type_tex_normal_blend()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNormalBlend"_ustr, TEX_NODE_NORMAL_BLEND);
  ntype.ui_name = "Normal Blend";
  ntype.ui_description = "Blend two tangent-space normal maps using a mask";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_normal_blend::declare;
  ntype.initfunc = texture_normal_blend::init;
  ntype.draw_buttons = texture_normal_blend::draw_buttons;
  ntype.exec_fn = texture_normal_blend::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
