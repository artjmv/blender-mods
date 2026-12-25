/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR05 · Normal Combine (Texture Editor).
 *
 * Combines two tangent-space normal maps stored as linear RGBA data by adding their
 * partial-derivative slopes and rebuilding the Z component:
 *
 *   a = normalize(decode(A.rgb, format A))      (zero length falls back to (0, 0, 1))
 *   b = normalize(decode(B.rgb, format B))      (zero length falls back to (0, 0, 1))
 *   slope = a.xy / max(a.z, 1e-4) + Strength * b.xy / max(b.z, 1e-4)
 *   n = normalize(slope.x, slope.y, 1)
 *   out = (encode(n, format output), A.a * B.a)
 *
 * Each normal input and the output have an independent Normal Format selector (OpenGL +Y
 * default, DirectX -Y); inputs are decoded to the common OpenGL signed convention, combined and
 * encoded once. The operation is purely pointwise: it never reads the procedural coordinate, so
 * it preserves the periodicity of Tileable inputs. The exact same arithmetic is emitted in GLSL
 * by node_texture_gpu.cc and lowered to Cycles nodes in intern/cycles/blender/shader.cpp.
 */

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_normal_combine_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_combine {

static void normal_combine(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float ca[4], cb[4];
  tex_input_rgba(ca, in[0], p, thread);
  tex_input_rgba(cb, in[1], p, thread);
  const float strength = tex_input_value(in[2], p, thread);

  combine_normals(out,
                  ca,
                  cb,
                  strength,
                  normal_format_is_directx(node->custom2, NORMAL_COMBINE_FORMAT_A_BIT),
                  normal_format_is_directx(node->custom2, NORMAL_COMBINE_FORMAT_B_BIT),
                  normal_format_is_directx(node->custom2, NORMAL_COMBINE_FORMAT_OUTPUT_BIT));
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], normal_combine, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Color>("Normal A"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Base tangent-space normal map, encoded as linear RGB data");
  b.add_input<nodes::decl::Color>("Normal B"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Detail tangent-space normal map, encoded as linear RGB data");
  b.add_input<nodes::decl::Float>("Strength"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(4.0f)
      .subtype(PROP_FACTOR)
      .description("Weight of the detail slopes added to the base slopes");
  b.add_output<nodes::decl::Color>("Normal"_ustr)
      .description("Normalized combined tangent-space normal map, encoded as linear RGB data");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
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
  node->custom2 = 0;
}

}  // namespace texture_normal_combine

void register_node_type_tex_normal_combine()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNormalCombine"_ustr, TEX_NODE_NORMAL_COMBINE);
  ntype.ui_name = "Normal Combine";
  ntype.ui_description =
      "Combine two tangent-space normal maps by adding their partial-derivative slopes";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_normal_combine::declare;
  ntype.initfunc = texture_normal_combine::init;
  ntype.draw_buttons = texture_normal_combine::draw_buttons;
  ntype.exec_fn = texture_normal_combine::exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
