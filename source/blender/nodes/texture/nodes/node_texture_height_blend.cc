/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR01 · Height Blend (Texture Editor).
 *
 * Height-driven blend of two input maps, inspired by the Height Blend blending mode of
 * Substance Designer. The foreground and background values are mixed with a weight derived from
 * the difference of their height inputs, so that the foreground only takes over where it is above
 * the background (and vice versa), with a controllable transition.
 *
 * The operation is purely pointwise: it never reads the procedural coordinate, so it preserves the
 * periodicity of Tileable inputs and is shared between CPU, GLSL (compute and material) and the
 * Cycles lowering.
 *
 * Formula (everything in float):
 *   d = Height Foreground - Height Background
 *   c = max(Height Contrast, 0)
 *   o = clamp(Opacity, 0, 1)
 *   w = clamp(d * c + Height Offset + 0.5, 0, 1) * o
 *   Color  = Background + (Foreground - Background) * w     (all four channels, alpha included)
 *   Height = Height Background + d * w
 *
 * With the default inputs (Offset 0, Contrast 1, Opacity 1) the weight is 0.5 when both heights
 * are equal and saturates to 0 or 1 as soon as the height difference reaches 0.5, which gives a
 * smooth per-pixel selection between the two maps. Height Offset shifts the balance (+0.5 selects
 * the foreground everywhere by default) and Height Contrast widens or narrows the transition
 * (0 makes the weight constant, larger values harden it).
 */

#include <algorithm>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_height_blend {

struct BlendInputs {
  float fg[4];
  float bg[4];
  float height_fg;
  float height_bg;
  float weight;
};

static BlendInputs read_inputs(TexParams *params, bNodeStack **in, short thread)
{
  BlendInputs b;
  tex_input_rgba(b.fg, in[0], params, thread);
  tex_input_rgba(b.bg, in[1], params, thread);
  b.height_fg = tex_input_value(in[2], params, thread);
  b.height_bg = tex_input_value(in[3], params, thread);
  const float offset = tex_input_value(in[4], params, thread);
  const float contrast = std::max(tex_input_value(in[5], params, thread), 0.0f);
  const float opacity = std::clamp(tex_input_value(in[6], params, thread), 0.0f, 1.0f);
  b.weight = std::clamp((b.height_fg - b.height_bg) * contrast + offset + 0.5f, 0.0f, 1.0f) *
             opacity;
  return b;
}

static void height_blend_color(float *out,
                               TexParams *params,
                               bNode * /*node*/,
                               bNodeStack **in,
                               short thread)
{
  const BlendInputs b = read_inputs(params, in, thread);
  for (int i = 0; i < 4; i++) {
    out[i] = b.bg[i] + (b.fg[i] - b.bg[i]) * b.weight;
  }
}

static void height_blend_height(float *out,
                                TexParams *params,
                                bNode * /*node*/,
                                bNodeStack **in,
                                short thread)
{
  const BlendInputs b = read_inputs(params, in, thread);
  *out = b.height_bg + (b.height_fg - b.height_bg) * b.weight;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *cdata = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], height_blend_color, cdata);
  tex_output(node, execdata, in, out[1], height_blend_height, cdata);
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Color>("Foreground"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .description("Map shown where the foreground height wins");
  b.add_input<nodes::decl::Color>("Background"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .description("Map shown where the background height wins");
  b.add_input<nodes::decl::Float>("Height Foreground"_ustr)
      .default_value(0.5f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Height driving the foreground (mean RGB when a color is linked)");
  b.add_input<nodes::decl::Float>("Height Background"_ustr)
      .default_value(0.5f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Height driving the background (mean RGB when a color is linked)");
  b.add_input<nodes::decl::Float>("Height Offset"_ustr)
      .default_value(0.0f)
      .min(-0.5f)
      .max(0.5f)
      .subtype(PROP_FACTOR)
      .description("Balance of the height comparison: +0.5 favors the foreground, -0.5 the background");
  b.add_input<nodes::decl::Float>("Height Contrast"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Gain applied to the height difference: 0 flattens it, larger values harden the blend");
  b.add_input<nodes::decl::Float>("Opacity"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Overall amount of the blend: 0 keeps the background, 1 applies the full weight");
  b.add_output<nodes::decl::Color>("Color"_ustr)
      .description("Blended map (alpha is blended with the same weight)");
  b.add_output<nodes::decl::Float>("Height"_ustr)
      .description("Height of the blended result, for chaining further blends");
}

}  // namespace texture_height_blend

void register_node_type_tex_height_blend()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeHeightBlend"_ustr, TEX_NODE_HEIGHT_BLEND);
  ntype.ui_name = "Height Blend";
  ntype.ui_description =
      "Blend two maps with a weight derived from the difference of their height inputs";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_height_blend::declare;
  ntype.exec_fn = texture_height_blend::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
