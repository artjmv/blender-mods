/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Slope Blur image deformation for the Texture Node Editor (task WRP04), inspired by the
 * Substance Designer Slope Blur node: the Slope input drives a central-difference gradient and
 * the Color input is sampled iteratively along that gradient direction, combining the samples
 * channel-wise.
 *
 * Sockets:
 * - Color (Color): image to blur.
 * - Slope (Float): slope field; its gradient drives the direction and extent of every sample.
 *   Flat (default 0) is the identity.
 * - Intensity (Float, dimensionless): signed total displacement as a fraction of one image tile
 *   per unit of normalized slope gradient. Negative values invert the direction. Clamped to
 *   +/-kMaxIntensity, non-finite values act as 0.
 *
 * Properties:
 * - samples: number of iterative samples along the gradient direction, clamped to [1, 64],
 *   default 8. The samples sweep from the pixel center to the full Intensity-scaled
 *   displacement, so samples == 1 is the identity.
 * - combine: channel-wise combination of the iterative samples: Average (default), Maximum or
 *   Minimum.
 * - tileable: wraps the slope taps and every displaced Color sample across the tile boundaries
 *   (period of one image width/height) instead of clamping to the border.
 *
 * All semantics, storage bits and unit conventions are documented in
 * `node_texture_slope_blur_math.hh`.
 *
 * Backends:
 * - CPU (`evaluate` below): classic per-coordinate evaluator. When the consumer fills
 *   #TexParams::resolution_x / resolution_y (Image Output and Viewer) it uses the real pixel
 *   grid, otherwise the shared 1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Color input is materialized whole and sampled
 *   through the GPU04 sampling library with bilinear filtering once per iterative sample, while
 *   Slope neighbor taps and Intensity are read at pixel centers (nearest pass tap or pointwise
 *   expression). The emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node follows the WRP01-WRP03 policy: the
 *   existing procedural material fallback applies and Cycles explicitly reports it unsupported
 *   until GPU06 materializes the texture image.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_slope_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_slope_blur_node {

using namespace texture_slope_blur;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT, N_("Slope"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     -kSoftIntensity,
     kSoftIntensity,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

/** Bilinear sample of the Color input at `(center + (dx, dy))`, copying the Warp border
 * semantics: taps wrap when Tileable, clamp to the border pixel otherwise. */
static void sample_color(float out[4],
                         bNodeStack **in,
                         const TexParams *p,
                         const short thread,
                         const int width,
                         const int height,
                         const int center_x,
                         const int center_y,
                         const float dx,
                         const float dy,
                         const bool tileable)
{
  const float sample_x = float(center_x) + dx;
  const float sample_y = float(center_y) + dy;
  const int x0 = int(std::floor(sample_x));
  const int y0 = int(std::floor(sample_y));
  const float fx = sample_x - float(x0);
  const float fy = sample_y - float(y0);
  for (int c = 0; c < 4; c++) {
    out[c] = 0.0f;
  }
  for (int j = 0; j < 2; j++) {
    const float wy = (j == 0) ? (1.0f - fy) : fy;
    if (wy == 0.0f) {
      continue;
    }
    const int ty = texture_blur::grid_resolve(y0 + j, height, tileable);
    for (int i = 0; i < 2; i++) {
      const float wx = (i == 0) ? (1.0f - fx) : fx;
      const float weight = wx * wy;
      if (weight == 0.0f) {
        continue;
      }
      const int tx = texture_blur::grid_resolve(x0 + i, width, tileable);
      float co[3];
      co[0] = texture_blur::grid_coordinate(tx, width);
      co[1] = texture_blur::grid_coordinate(ty, height);
      co[2] = p->co[2];
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      float tap[4];
      tex_input_rgba(tap, in[0], &np, thread);
      for (int c = 0; c < 4; c++) {
        out[c] += tap[c] * weight;
      }
    }
  }
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const int samples = samples_from_custom2(int(node->custom2));
  const int combine = combine_from_custom1(int(node->custom1));

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01-COM04. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_slope = [&](const int dx, const int dy) -> float {
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    return tex_input_value(in[1], &np, thread);
  };

  float gx, gy;
  slope_gradient_uv(sample_slope(-1, 0),
                    sample_slope(1, 0),
                    sample_slope(0, -1),
                    sample_slope(0, 1),
                    width,
                    height,
                    gx,
                    gy);
  const float intensity = tex_input_value(in[2], p, thread);
  float dx_uv, dy_uv;
  displacement_uv(gx, gy, intensity, dx_uv, dy_uv);
  const float dx = dx_uv * float(width);
  const float dy = dy_uv * float(height);

  if (dx == 0.0f && dy == 0.0f) {
    /* Exact identity for a flat Slope or zero/negligible Intensity, for any Samples/Combine. */
    tex_input_rgba(out, in[0], p, thread);
    return;
  }

  float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < samples; k++) {
    const float fraction = sample_fraction(k, samples);
    float sample[4];
    sample_color(sample,
                 in,
                 p,
                 thread,
                 width,
                 height,
                 center_x,
                 center_y,
                 dx * fraction,
                 dy * fraction,
                 tileable);
    combine_accumulate(accum, sample, k, combine);
  }
  combine_finalize(accum, samples, combine);
  for (int c = 0; c < 4; c++) {
    out[c] = accum[c];
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], evaluate, static_cast<TexCallData *>(data));
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = short(kDefaultCombine);
  node->custom2 = short(pack_samples(0, kDefaultSamples));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "combine", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Combine"), ICON_NONE);
  layout.prop(ptr, "samples", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Samples"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_slope_blur_node

void register_node_type_tex_slope_blur()
{
  using namespace texture_slope_blur_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeSlopeBlur"_ustr, TEX_NODE_SLOPE_BLUR);
  ntype.ui_name = "Slope Blur";
  ntype.ui_description =
      "Blur an image by sampling iteratively along the gradient of a slope field and combining "
      "the samples";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
