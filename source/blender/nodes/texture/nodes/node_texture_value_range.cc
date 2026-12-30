/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * MSK02 · Value Range (Texture Editor).
 *
 * Pointwise remap of a scalar in [0, 1] into a reduced and shifted output range, matching the
 * Histogram Range filter of Substance Designer (called Value Range in Blender). The operation never reads the procedural
 * coordinate, so it preserves the periodicity of Tileable inputs and is shared exactly between
 * CPU, GLSL (compute and material) and the Cycles lowering.
 *
 * Formula (everything in float, matching the Substance graph):
 *   out_high = min(Position + Range * 0.5, Position * 2)
 *   out_low  = max(Position - Range * 0.5, Position * 2 - 1)
 *   out      = out_low + clamp(Value, 0, 1) * (out_high - out_low)
 *
 * The output window is centered on Position with width Range, reduced further near the ends so
 * Position 0 maps to black and Position 1 maps to white. Range 1 at Position 0.5 is the identity
 * and Range 0 outputs the constant Position. Outputs are not clamped, so windows near the ends
 * can produce values outside [0, 1] (for example Position 0.9, Range 1 outputs up to 1.4).
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_c.hh"
#include "UI_interface_layout.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_value_range {

static float range_value(const float value, const float range, const float position)
{
  const float half_range = range * 0.5f;
  const float out_high = std::min(position + half_range, position * 2.0f);
  const float out_low = std::max(position - half_range, position * 2.0f - 1.0f);
  const float t = std::clamp(value, 0.0f, 1.0f);
  return out_low + t * (out_high - out_low);
}

static void value_range(float *out,
                            TexParams *p,
                            bNode * /*node*/,
                            bNodeStack **in,
                            short thread)
{
  const float value = tex_input_value(in[0], p, thread);
  const float range = tex_input_value(in[1], p, thread);
  const float position = tex_input_value(in[2], p, thread);
  *out = range_value(value, range, position);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], value_range, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Grayscale"_ustr)
      .default_value(0.5f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Input value to remap (channel X when a color or vector is linked)");
  b.add_input<nodes::decl::Float>("Range"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Width of the output range");
  b.add_input<nodes::decl::Float>("Position"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Offset of the output range, setting its midpoint");
  b.add_output<nodes::decl::Float>("Grayscale"_ustr)
      .description("Value remapped into the reduced output range");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  /* Live feedback ramp: output gray for input 0..1 with current parameters. */
  ui::template_levels_histogram(&layout, ptr);
}

}  // namespace texture_value_range

void register_node_type_tex_value_range()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeValueRange"_ustr, TEX_NODE_VALUE_RANGE);
  ntype.ui_name = "Value Range";
  ntype.ui_description =
      "Reduce and offset the range of values with Range and Position";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_value_range::declare;
  ntype.draw_buttons = texture_value_range::draw_buttons;
  ntype.exec_fn = texture_value_range::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
