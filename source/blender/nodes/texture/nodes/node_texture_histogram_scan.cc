/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * MSK01 · Histogram Scan (Texture Editor).
 *
 * Pointwise remap of a scalar with a moving scan window, inspired by the Histogram Scan filter of
 * Substance Designer. The operation never reads the procedural coordinate, so it preserves the
 * periodicity of Tileable inputs and is shared exactly between CPU, GLSL (compute and material)
 * and the Cycles lowering.
 *
 * Formula (everything in float):
 *   c = Contrast
 *   if c >= 1:  r = (Value < Position) ? 0 : 1            (hard threshold)
 *   else:       r = clamp((Value - Position) / (1 - c) + 0.5, 0, 1)
 *   if Invert:  r = 1 - r
 *
 * The window width is (1 - c): Contrast 0 keeps a unit-wide ramp centered on Position, negative
 * values widen it (lower contrast), values up to 1 narrow it until the hard threshold.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_histogram_scan {

/* Stored in bNode.custom1. Bit 0 toggles the inversion. Keep in sync with the RNA definition and
 * the GLSL / Cycles adapters. */
enum eHistogramScanFlags {
  HISTOGRAM_SCAN_INVERT = 1 << 0,
};

static float scan_value(const float value,
                        const float position,
                        const float contrast,
                        const bool invert)
{
  float r;
  if (contrast >= 1.0f) {
    r = (value < position) ? 0.0f : 1.0f;
  }
  else {
    r = std::clamp((value - position) / (1.0f - contrast) + 0.5f, 0.0f, 1.0f);
  }
  return invert ? 1.0f - r : r;
}

static void histogram_scan(float *out,
                           TexParams *p,
                           bNode *node,
                           bNodeStack **in,
                           short thread)
{
  const float value = tex_input_value(in[0], p, thread);
  const float position = tex_input_value(in[1], p, thread);
  const float contrast = tex_input_value(in[2], p, thread);
  const bool invert = (node->custom1 & HISTOGRAM_SCAN_INVERT) != 0;
  *out = scan_value(value, position, contrast, invert);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], histogram_scan, static_cast<TexCallData *>(data));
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
      .min(-1.0f)
      .max(1.0f)
      .description(
          "Window width control: -1 widest ramp, 0 unit-wide ramp, 1 or more a hard threshold");
  b.add_output<nodes::decl::Float>("Grayscale"_ustr)
      .description("Remapped value in the 0-1 range");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = 0;
}

}  // namespace texture_histogram_scan

void register_node_type_tex_histogram_scan()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeHistogramScan"_ustr, TEX_NODE_HISTOGRAM_SCAN);
  ntype.ui_name = "Histogram Scan";
  ntype.ui_description =
      "Remap values with a moving scan window controlled by Position and Contrast";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_histogram_scan::declare;
  ntype.initfunc = texture_histogram_scan::init;
  ntype.draw_buttons = texture_histogram_scan::draw_buttons;
  ntype.exec_fn = texture_histogram_scan::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
