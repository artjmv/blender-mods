/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * MSK02 · Histogram Range (Texture Editor).
 *
 * Pointwise remap of a scalar from a source range to a destination range, inspired by the
 * Histogram Range filter of Substance Designer. The operation never reads the procedural
 * coordinate, so it preserves the periodicity of Tileable inputs and is shared exactly between
 * CPU, GLSL (compute and material) and the Cycles lowering.
 *
 * Formula (everything in float):
 *   span = SourceMax - SourceMin
 *   t    = (span == 0) ? 0 : (Value - SourceMin) / span
 *   if Clamp: t = clamp(t, 0, 1)
 *   out  = DestMin + t * (DestMax - DestMin)
 *
 * A degenerate source range (SourceMin == SourceMax) yields DestMin, matching the Levels node.
 * Inverted ranges (SourceMin > SourceMax or DestMin > DestMax) are not sorted: they simply
 * produce a negative slope, which mirrors the input or the output.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_histogram_range {

/* Stored in bNode.custom1. Bit 0 toggles clamping of the normalized position. Keep in sync with
 * the RNA definition and the GLSL / Cycles adapters. */
enum eHistogramRangeFlags {
  HISTOGRAM_RANGE_CLAMP = 1 << 0,
};

static float range_value(const float value,
                         const float src_min,
                         const float src_max,
                         const float dst_min,
                         const float dst_max,
                         const bool clamp_output)
{
  const float span = src_max - src_min;
  float t = (span == 0.0f) ? 0.0f : (value - src_min) / span;
  if (clamp_output) {
    t = std::clamp(t, 0.0f, 1.0f);
  }
  return dst_min + t * (dst_max - dst_min);
}

static void histogram_range(float *out,
                            TexParams *p,
                            bNode *node,
                            bNodeStack **in,
                            short thread)
{
  const float value = tex_input_value(in[0], p, thread);
  const float src_min = tex_input_value(in[1], p, thread);
  const float src_max = tex_input_value(in[2], p, thread);
  const float dst_min = tex_input_value(in[3], p, thread);
  const float dst_max = tex_input_value(in[4], p, thread);
  const bool clamp_output = (node->custom1 & HISTOGRAM_RANGE_CLAMP) != 0;
  *out = range_value(value, src_min, src_max, dst_min, dst_max, clamp_output);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], histogram_range, static_cast<TexCallData *>(data));
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Grayscale"_ustr)
      .default_value(0.5f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Input value to remap (channel X when a color or vector is linked)");
  b.add_input<nodes::decl::Float>("Source Min"_ustr)
      .default_value(0.0f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Lower bound of the input range");
  b.add_input<nodes::decl::Float>("Source Max"_ustr)
      .default_value(1.0f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Upper bound of the input range");
  b.add_input<nodes::decl::Float>("Destination Min"_ustr)
      .default_value(0.0f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Value mapped from Source Min");
  b.add_input<nodes::decl::Float>("Destination Max"_ustr)
      .default_value(1.0f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Value mapped from Source Max");
  b.add_output<nodes::decl::Float>("Grayscale"_ustr)
      .description("Value remapped to the destination range");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "clamp", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = HISTOGRAM_RANGE_CLAMP; /* Clamp enabled by default. */
}

}  // namespace texture_histogram_range

void register_node_type_tex_histogram_range()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeHistogramRange"_ustr, TEX_NODE_HISTOGRAM_RANGE);
  ntype.ui_name = "Histogram Range";
  ntype.ui_description =
      "Remap values from a source range to a destination range, optionally clamped";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_histogram_range::declare;
  ntype.initfunc = texture_histogram_range::init;
  ntype.draw_buttons = texture_histogram_range::draw_buttons;
  ntype.exec_fn = texture_histogram_range::exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
