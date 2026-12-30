/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * MSK01 · Value Scan (Texture Editor).
 *
 * Pointwise remap of a scalar, matching the Histogram Scan filter of Substance Designer (called Value Scan in Blender). The
 * filter is authored there as a Levels adjustment driven by Position, Contrast and Invert
 * Position. The operation never reads the procedural coordinate, so it preserves the
 * periodicity of Tileable inputs and is shared exactly between CPU, GLSL (compute and material)
 * and the Cycles lowering.
 *
 * Formula (everything in float, matching the Substance graph):
 *   p        = InvertPosition ? Position : 1 - Position
 *   a        = min(p * 2, 1)
 *   b        = max(p * 2 - 1, 0)
 *   c        = clamp(Contrast * 0.5, 0, 1)
 *   in_low   = lerp(b, a, c)
 *   in_high  = lerp(a, b, c)
 *   out      = clamp((Value - in_low) / (in_high - in_low), 0, 1)
 *
 * The window is centered on p with half width min(p, 1 - p) * (1 - Contrast). Contrast 0 at
 * Position 0.5 is the identity, Contrast 1 collapses the window to a hard threshold centered on
 * p, and Invert Position mirrors the window around 0.5 (0.9 behaves like 0.1). A degenerate
 * window selects 0 below its threshold and 1 at or above it.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_c.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_value_scan {

/* Stored in bNode.custom1. Bit 0 toggles the inversion of Position. Keep in sync with the RNA
 * definition and the GLSL / Cycles adapters. */
enum eValueScanFlags {
  VALUE_SCAN_INVERT_POSITION = 1 << 0,
};

static float scan_value(const float value,
                        const float position,
                        const float contrast,
                        const bool invert_position)
{
  const float p = invert_position ? position : 1.0f - position;
  const float a = std::min(p * 2.0f, 1.0f);
  const float b = std::max(p * 2.0f - 1.0f, 0.0f);
  const float c = std::clamp(contrast * 0.5f, 0.0f, 1.0f);
  const float in_low = b + c * (a - b);
  const float in_high = a - c * (a - b);
  const float span = in_high - in_low;
  if (span == 0.0f) {
    return value < in_low ? 0.0f : 1.0f;
  }
  return std::clamp((value - in_low) / span, 0.0f, 1.0f);
}

static void value_scan(float *out,
                           TexParams *p,
                           bNode *node,
                           bNodeStack **in,
                           short thread)
{
  const float value = tex_input_value(in[0], p, thread);
  const float position = tex_input_value(in[1], p, thread);
  const float contrast = tex_input_value(in[2], p, thread);
  const bool invert_position = (node->custom1 & VALUE_SCAN_INVERT_POSITION) != 0;
  *out = scan_value(value, position, contrast, invert_position);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], value_scan, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Grayscale"_ustr)
      .default_value(0.5f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Input value to remap (channel X when a color or vector is linked)");
  b.add_input<nodes::decl::Float>("Position"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Center of the scan window along the input range");
  b.add_input<nodes::decl::Float>("Contrast"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "Window width control: 0 widest ramp, 1 a hard threshold centered on Position");
  b.add_output<nodes::decl::Float>("Grayscale"_ustr)
      .description("Remapped value in the 0-1 range");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  /* Live feedback ramp: output gray for input 0..1 with current parameters. */
  ui::template_levels_histogram(&layout, ptr);
  layout.prop(ptr, "invert_position", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert Position"), ICON_NONE);
}

}  // namespace texture_value_scan

void register_node_type_tex_value_scan()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeValueScan"_ustr, TEX_NODE_VALUE_SCAN);
  ntype.ui_name = "Value Scan";
  ntype.ui_description =
      "Remap values with a control window positioned by Position and narrowed by Contrast";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_value_scan::declare;
  ntype.draw_buttons = texture_value_scan::draw_buttons;
  ntype.exec_fn = texture_value_scan::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
