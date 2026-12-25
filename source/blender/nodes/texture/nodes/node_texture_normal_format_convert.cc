/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR08 · Normal Format Convert (Texture Editor).
 *
 * Converts a tangent-space normal map between the OpenGL (+Y) and DirectX (-Y) green-channel
 * conventions with independent Source and Target selectors:
 *
 *   source == target: out = in                                  (exact identity)
 *   source != target: out = (r, 1 - g, b, a)                     (green inverted once)
 *
 * RGB is linear data, so no color-space conversion is applied, R/B/alpha are preserved and
 * transparent pixels follow the same pointwise rule. The node is purely pointwise and never
 * reads the procedural coordinate, so it preserves the periodicity of Tileable inputs. The exact
 * same arithmetic is emitted in GLSL by node_texture_gpu.cc and lowered to Cycles nodes in
 * intern/cycles/blender/shader.cpp.
 */

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_normal_format_convert_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_format_convert {

static void convert(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  tex_input_rgba(color, in[0], p, thread);
  convert_normal_format(
      out,
      color,
      normal_format_is_directx(node->custom2, NORMAL_FORMAT_CONVERT_SOURCE_BIT),
      normal_format_is_directx(node->custom2, NORMAL_FORMAT_CONVERT_TARGET_BIT));
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], convert, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Color>("Normal"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Tangent-space normal map, encoded as linear RGB data");
  b.add_output<nodes::decl::Color>("Normal"_ustr)
      .description("Normal map in the target convention, encoded as linear RGB data");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr,
              "normal_format_source",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Source"),
              ICON_NONE);
  layout.prop(ptr,
              "normal_format_target",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Target"),
              ICON_NONE);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom2 = 0;
}

}  // namespace texture_normal_format_convert

void register_node_type_tex_normal_format_convert()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNormalFormatConvert"_ustr, TEX_NODE_NORMAL_FORMAT_CONVERT);
  ntype.ui_name = "Normal Format Convert";
  ntype.ui_description =
      "Convert a tangent-space normal map between OpenGL (+Y) and DirectX (-Y) formats";
  ntype.enum_name_legacy = "NORMAL_FORMAT_CONVERT";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_normal_format_convert::declare;
  ntype.initfunc = texture_normal_format_convert::init;
  ntype.draw_buttons = texture_normal_format_convert::draw_buttons;
  ntype.exec_fn = texture_normal_format_convert::exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
