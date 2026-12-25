/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR04 · Normal Blend (Texture Editor).
 *
 * Blends two tangent-space normal maps stored as linear RGBA data. Each normal input and the
 * output have an independent Normal Format selector (OpenGL +Y default, DirectX -Y); inputs are
 * decoded to the common OpenGL signed convention, safely normalized, blended and encoded once.
 * The operation is purely pointwise (it never reads the procedural coordinate), so it preserves
 * the periodicity of Tileable inputs.
 */

#include <algorithm>
#include <cmath>

#include "BLI_math_vector_c.hh"
#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_normal_blend_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_blend {

static void normal_blend(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float ca[4], cb[4];
  tex_input_rgba(ca, in[0], p, thread);
  tex_input_rgba(cb, in[1], p, thread);
  const float factor = tex_input_value(in[2], p, thread);
  const float mask = tex_input_value(in[3], p, thread);

  float a[3], b[3];
  decode_normal_safe(a,
                     ca,
                     normal_format_is_directx(node->custom2, NORMAL_FORMAT_A_BIT));
  decode_normal_safe(b,
                     cb,
                     normal_format_is_directx(node->custom2, NORMAL_FORMAT_B_BIT));

  const int mode = std::clamp(int(node->custom1), 0, NORMAL_BLEND_MODE_MAX - 1);
  const float weight = std::clamp(factor * mask, 0.0f, 1.0f);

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
  float final[3];
  normalize_normal_safe(final, mixed);
  encode_normal(out,
                final,
                normal_format_is_directx(node->custom2, NORMAL_FORMAT_OUTPUT_BIT),
                ca[3]);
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
  b.add_input<nodes::decl::Color>("Normal A"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Base tangent-space normal map, encoded as linear RGB data");
  b.add_input<nodes::decl::Color>("Normal B"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Detail tangent-space normal map, encoded as linear RGB data");
  b.add_input<nodes::decl::Float>("Factor"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend factor applied together with the per-pixel Mask");
  b.add_input<nodes::decl::Float>("Mask"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Per-pixel blend mask multiplied by Factor");
  b.add_output<nodes::decl::Color>("Normal"_ustr)
      .description("Normalized blended tangent-space normal map, encoded as linear RGB data");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "blend_mode", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
  layout.prop(ptr,
              "normal_format_a",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Normal A"),
              ICON_NONE);
  layout.prop(ptr,
              "normal_format_b",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Normal B"),
              ICON_NONE);
  layout.prop(ptr,
              "normal_format_output",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Output"),
              ICON_NONE);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = short(NORMAL_BLEND_WHITEOUT);
  node->custom2 = 0;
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
