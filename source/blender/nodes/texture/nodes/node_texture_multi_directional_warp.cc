/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Multi Directional Warp image deformation for the Texture Node Editor (task WRP03). It reuses
 * the Directional Warp (WRP02) math once per direction over `N` equally spaced angles around the
 * base Angle and combines the resulting RGBA samples.
 *
 * Sockets (same as Directional Warp):
 * - Color (Color): image to deform.
 * - Displacement (Float): scalar displacement map; each value scales the displacement. Zero
 *   (default) is the identity.
 * - Intensity (Float, pixels per unit map value): signed displacement scale. Negative values
 *   invert every direction. Clamped to +/-1024, non-finite values act as 0.
 * - Angle (Float, Blender angle units / radians, shown in degrees): base direction of the first
 *   direction; direction `k` (0..N-1) uses `angle + 2*pi*k/N` counter-clockwise from +X in pixel
 *   space. Non-finite angles act as 0.
 *
 * Properties:
 * - directions: number of directions N, clamped to [1, 16], default 4.
 * - combine: channel-wise combination of the N directional samples:
 *     Average (default), Maximum or Minimum.
 * - tileable: wraps each displaced Color sample across the tile boundaries (period of one image
 *   width/height) instead of clamping to the border.
 *
 * With N == 1 the node is exactly Directional Warp (WRP02) for any combination mode. All
 * semantics, storage bits and unit conventions are documented in
 * `node_texture_multi_directional_warp_math.hh`.
 *
 * Backends:
 * - CPU (`evaluate` below): classic per-coordinate evaluator. When the consumer fills
 *   #TexParams::resolution_x / resolution_y (Image Output and Viewer) it uses the real pixel
 *   grid, otherwise the shared 1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Color input is materialized whole and sampled
 *   through the GPU04 sampling library with bilinear filtering once per direction, while
 *   Displacement, Intensity and Angle are read at the current pixel center (nearest pass tap or
 *   pointwise expression). The emitted GLSL mirrors the CPU math and reuses the Directional Warp
 *   displacement formula.
 * - Materials EEVEE/Cycles: no pixel grid, so the node follows the WRP02 policy: the existing
 *   procedural material fallback applies and Cycles explicitly reports it unsupported until
 *   GPU06 materializes the texture image.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_directional_warp_math.hh"
#include "node_texture_multi_directional_warp_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_multi_directional_warp_node {

using namespace texture_directional_warp;
using namespace texture_multi_directional_warp;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT, N_("Displacement"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     -kSoftIntensity,
     kSoftIntensity,
     PROP_PIXEL},
    {SOCK_FLOAT,
     N_("Angle"),
     kDefaultAngle,
     0.0f,
     0.0f,
     0.0f,
     -1000.0f,
     1000.0f,
     PROP_ANGLE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

/** Bilinear sample of the Color input at `(center + (dx, dy))`, copying the Directional Warp
 * border semantics: taps wrap when Tileable, clamp to the border pixel otherwise. */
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
  const int directions = directions_from_custom2(int(node->custom2));
  const int combine = combine_from_custom1(int(node->custom1));

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01-COM04. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  const float map_value = tex_input_value(in[1], p, thread);
  const float intensity = tex_input_value(in[2], p, thread);
  const float base_angle = tex_input_value(in[3], p, thread);

  /* Exact identity for an empty displacement map or zero Intensity, for any N and combine mode.
   * This also matches Directional Warp (WRP02) at N == 1. */
  if (clamp_intensity(intensity) == 0.0f || sanitize_map(map_value) == 0.0f) {
    tex_input_rgba(out, in[0], p, thread);
    return;
  }

  float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < directions; k++) {
    const float angle = direction_angle(base_angle, k, directions);
    float dx, dy;
    displacement_pixels(map_value, intensity, angle, dx, dy);
    float sample[4];
    sample_color(sample,
                 in,
                 p,
                 thread,
                 width,
                 height,
                 center_x,
                 center_y,
                 dx,
                 dy,
                 tileable);
    combine_accumulate(accum, sample, k, combine);
  }
  combine_finalize(accum, directions, combine);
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
  node->custom2 = short(pack_directions(0, kDefaultDirections));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "combine", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Combine"), ICON_NONE);
  layout.prop(ptr, "directions", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Directions"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_multi_directional_warp_node

void register_node_type_tex_multi_directional_warp()
{
  using namespace texture_multi_directional_warp_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype,
                     "TextureNodeMultiDirectionalWarp"_ustr,
                     TEX_NODE_MULTI_DIRECTIONAL_WARP);
  ntype.ui_name = "Multi Directional Warp";
  ntype.ui_description =
      "Combine several Directional Warp samples around a base angle scaled by a scalar "
      "displacement map and Intensity";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
