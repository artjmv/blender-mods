/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR06 · Normal Intensity (Texture Editor).
 *
 * Scales the XY slope of a tangent-space normal map (stored as linear RGBA data) by an
 * intensity factor and safely renormalizes:
 *
 *   n = decode(Normal.rgb, format input)       (DirectX negates Y to common OpenGL)
 *   n.xy *= Intensity; if (Intensity == 0) n = (0, 0, 1)
 *   n = length(n)^2 > 1e-12 ? normalize(n) : (0, 0, 1)
 *   out = (encode(n, format output), Normal.a) (DirectX output negates Y once)
 *
 * The Normal input and output have independent Normal Format selectors (OpenGL +Y default,
 * DirectX -Y). The node is purely pointwise and never reads the procedural coordinate, so it
 * preserves the periodicity of Tileable inputs. The exact same arithmetic is emitted in GLSL by
 * node_texture_gpu.cc and lowered to Cycles nodes in intern/cycles/blender/shader.cpp.
 */

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_normal_intensity_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_intensity {

static void normal_intensity(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  tex_input_rgba(color, in[0], p, thread);
  const float intensity = tex_input_value(in[1], p, thread);
  intensity_normal(out,
                   color,
                   intensity,
                   normal_format_is_directx(node->custom2, NORMAL_INTENSITY_FORMAT_INPUT_BIT),
                   normal_format_is_directx(node->custom2, NORMAL_INTENSITY_FORMAT_OUTPUT_BIT));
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

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Color>("Normal"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Tangent-space normal map, encoded as linear RGB data");
  b.add_input<nodes::decl::Float>("Intensity"_ustr)
      .default_value(1.0f)
      .min(-10.0f)
      .max(10.0f)
      .description("Scale applied to the XY slope: 0 is flat, 1 preserves, >1 strengthens");
  b.add_output<nodes::decl::Color>("Normal"_ustr)
      .description("Renormalized tangent-space normal map, encoded as linear RGB data");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr,
              "normal_format_input",
              ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND,
              IFACE_("Input"),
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

}  // namespace texture_normal_intensity

void register_node_type_tex_normal_intensity()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNormalIntensity"_ustr, TEX_NODE_NORMAL_INTENSITY);
  ntype.ui_name = "Normal Intensity";
  ntype.ui_description =
      "Scale the slope of a tangent-space normal map, with independent OpenGL/DirectX formats";
  ntype.enum_name_legacy = "NORMAL_INTENSITY";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_normal_intensity::declare;
  ntype.initfunc = texture_normal_intensity::init;
  ntype.draw_buttons = texture_normal_intensity::draw_buttons;
  ntype.exec_fn = texture_normal_intensity::exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
