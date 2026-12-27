/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Value to AO for the Texture Node Editor (task PBR03).
 *
 * Horizon-based ambient occlusion of a scalar Value height field. Per pixel the local
 * surface tangent is reconstructed from central gradients, evenly spaced directions are
 * marched radially with bilinear Value taps, and each direction contributes the horizon
 * elevation above the local tangent plane (raised to a minimum of Bias), attenuated by the
 * distance at which the horizon was reached:
 *
 *   tangent = dot(gradient(Value * Depth), direction)
 *   base    = max(tangent, tan(Bias))
 *   occl    = max(sin(atan(horizon)) - sin(atan(base)), 0) * (1 - horizon_distance / Radius)
 *   AO      = clamp(1 - Strength * mean(occl), 0, 1)
 *
 * Sockets:
 * - Value (Float): scalar value field (red channel for Color/Vector links). Default 0.5.
 * - Radius (Float): sampling radius in domain units (fraction of the image width, or meters
 *   when Use World Units is on). Clamped to [0, 64], default 0.15.
 * - Strength (Float): occlusion intensity multiplier. 0 yields exactly 1. Clamped to
 *   [0, 100], non-finite values count as 1.
 * - Bias (Float): minimum elevation angle in degrees above the local tangent plane that
 *   counts as an occluder. Clamped to [0, 89], non-finite values count as 0.
 * - AO (Float): output ambient occlusion in [0, 1], 1 = unoccluded.
 *
 * Properties:
 * - quality: directions per pixel, 4/8/16/32/64/128 samples (default 16).
 * - depth: vertical extent of a full Value unit in domain units (meters in world mode),
 *   default 0.3, clamped to [0.0001, 10].
 * - non_square: sample a pixel-isotropic disc on non-square images (domain width = W pixels on
 *   both axes) instead of a UV circle.
 * - use_world_units: interpret Radius and Depth in meters on a 1 m wide domain.
 * - tileable: wrap taps across the tile boundaries.
 *
 * Reuse:
 * - Shared pixel-grid helpers of COM01 (`node_texture_blur_math.hh`) and the cached evaluation
 *   grid of PBR02 (`tex_eval_grid_get`).
 *
 * Backends:
 * - CPU (`evaluate`): shared reference in `node_texture_value_to_ao_math.hh`. Uses the real
 *   pixel grid when the consumer provides a resolution (Image Output/Viewer), otherwise the
 *   shared 1024x1024 reference grid.
 * - GPU compute: classified `OpClass::Global`; the Value input is materialized whole and
 *   tapped bilinearly at pixel centers with the GPU04 border rules (Repeat when Tileable,
 *   Extend otherwise), while Radius/Strength/Bias are read at the current pixel. The emitted
 *   GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is not supported there yet and the
 *   diagnostic fallback applies (AO is 1, Cycles fails explicitly in
 *   intern/cycles/blender/shader.cpp, same policy as PBR02/COM01-COM04).
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "DNA_texture_types.h"

#include "UI_interface_layout.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_util.hh"
#include "node_texture_value_to_ao_math.hh"

namespace blender {
namespace texture_value_to_ao_node {

using namespace texture_value_to_ao;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Value"), kDefaultValue, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Radius"), kDefaultRadius, 0.0f, 0.0f, 0.0f, 0.0f, kMaxRadius, PROP_NONE},
    {SOCK_FLOAT, N_("Strength"), kDefaultStrength, 0.0f, 0.0f, 0.0f, 0.0f, kMaxStrength, PROP_NONE},
    {SOCK_FLOAT, N_("Bias"), kDefaultBiasDeg, 0.0f, 0.0f, 0.0f, 0.0f, kMaxBiasDeg, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("AO"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

/* `custom1` bits 0..2: Quality index (0..5). `custom2` bit 0: TEX_TILE_ON, bit 1: Non Square,
 * bit 3: Use World Units. `custom3`: Depth. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  if (tex_eval_is_cancelled()) {
    out[0] = 1.0f;
    return;
  }

  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool non_square = (node->custom2 & NON_SQUARE_BIT) != 0;
  const int samples = node_samples(node);
  const float radius = sanitize_radius(tex_input_value(in[1], p, thread));
  const float strength = sanitize_strength(tex_input_value(in[2], p, thread));
  const float bias = sanitize_bias_deg(tex_input_value(in[3], p, thread));
  const float depth = sanitize_depth(node->custom3);

  /* Zero strength leaves every pixel unoccluded. */
  if (strength <= 0.0f) {
    out[0] = 1.0f;
    return;
  }

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float grid_z = p->co[2];

  std::shared_ptr<const TexEvalGridBuffer> input_grid;
  if (p->eval_cache != nullptr) {
    auto fill_input = [&](std::vector<float> &values) -> bool {
      for (int py = 0; py < height; ++py) {
        if (tex_eval_is_cancelled()) {
          return false;
        }
        float co[3] = {p->co[0], texture_blur::grid_coordinate(py, height), grid_z};
        for (int px = 0; px < width; ++px) {
          co[0] = texture_blur::grid_coordinate(px, width);
          TexParams np = *p;
          np.co = co;
          np.previewco = co;
          float rgba[4];
          tex_input_rgba(rgba, in[0], &np, thread);
          const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
          values[base + 0] = rgba[0];
          values[base + 1] = rgba[1];
          values[base + 2] = rgba[2];
          values[base + 3] = rgba[3];
        }
      }
      return true;
    };
    input_grid = tex_eval_grid_get(p->eval_cache,
                                   node,
                                   TEX_EVAL_GRID_RGBA,
                                   width,
                                   height,
                                   p->resolution_x,
                                   p->resolution_y,
                                   p->cfra,
                                   grid_z,
                                   fill_input,
                                   4);
    if (input_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = 1.0f;
      return;
    }
  }

  auto fetch_cell = [&](const int ix, const int iy, float rgba[4]) {
    const int rx = texture_blur::grid_resolve(ix, width, tileable);
    const int ry = texture_blur::grid_resolve(iy, height, tileable);
    if (input_grid != nullptr) {
      const size_t base = (size_t(ry) * size_t(width) + size_t(rx)) * 4;
      rgba[0] = input_grid->values[base + 0];
      rgba[1] = input_grid->values[base + 1];
      rgba[2] = input_grid->values[base + 2];
      rgba[3] = input_grid->values[base + 3];
      return;
    }
    const float co[3] = {texture_blur::grid_coordinate(rx, width),
                         texture_blur::grid_coordinate(ry, height),
                         grid_z};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    tex_input_rgba(rgba, in[0], &np, thread);
  };

  auto sample_value = [&](const float pixel_x, const float pixel_y) -> float {
    const float ix0 = std::floor(pixel_x);
    const float iy0 = std::floor(pixel_y);
    const float fx = pixel_x - ix0;
    const float fy = pixel_y - iy0;
    const int bx = int(ix0);
    const int by = int(iy0);
    float value = 0.0f;
    for (int j = 0; j < 2; ++j) {
      const float wy = (j == 0) ? (1.0f - fy) : fy;
      for (int i = 0; i < 2; ++i) {
        const float wx = (i == 0) ? (1.0f - fx) : fx;
        float tap[4];
        fetch_cell(bx + i, by + j, tap);
        value += wx * wy * tap[0];
      }
    }
    return value;
  };

  const float px = (p->co[0] * 0.5f + 0.5f) * float(width) - 0.5f;
  const float py = (p->co[1] * 0.5f + 0.5f) * float(height) - 0.5f;
  const int center_x = int(std::floor(px + 0.5f));
  const int center_y = int(std::floor(py + 0.5f));

  const float center_value = sample_value(float(center_x), float(center_y));
  const float tan_bias = std::tan(bias * (kPi / 180.0f));

  const float pixels_x = float(width);
  const float pixels_y = float(height);
  const float two_pi = 2.0f * kPi;

  /* Local surface tangent reconstructed from central differences of the elevation field. */
  const float gradient_x = (sample_value(float(center_x + 1), float(center_y)) -
                            sample_value(float(center_x - 1), float(center_y))) *
                           depth * pixels_x * 0.5f;
  const float gradient_y = (sample_value(float(center_x), float(center_y + 1)) -
                            sample_value(float(center_x), float(center_y - 1))) *
                           depth * (non_square ? pixels_x : pixels_y) * 0.5f;

  float occ_sum = 0.0f;
  for (int k = 0; k < samples; ++k) {
    const float angle = two_pi * float(k) / float(samples);
    const float dir_x = std::cos(angle);
    const float dir_y = std::sin(angle);
    const float tangent = gradient_x * dir_x + gradient_y * dir_y;
    const float base = std::max(tangent, tan_bias);
    float horizon = base;
    float horizon_distance = 0.0f;
    for (int j = 1; j <= kRaySteps; ++j) {
      const float t = radius * float(j) / float(kRaySteps);
      float off_x, off_y;
      tap_pixel_offset(dir_x, dir_y, t, pixels_x, pixels_y, non_square, off_x, off_y);
      const float v_tap = sample_value(float(center_x) + off_x, float(center_y) + off_y);
      const float dz = (v_tap - center_value) * depth;
      const float slope = (t > kMinDistance) ? (dz / t) : base;
      if (slope > horizon + kHorizonEpsilon) {
        horizon = slope;
        horizon_distance = t;
      }
    }
    occ_sum += horizon_occlusion(horizon, base) *
               distance_attenuation(horizon_distance, radius);
  }

  out[0] = std::clamp(1.0f - strength * (occ_sum / float(samples)), 0.0f, 1.0f);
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
  node->custom1 = int16_t(kQualityIndexDefault << QUALITY_SHIFT);
  node->custom2 = int16_t(NON_SQUARE_BIT);
  node->custom3 = kDefaultDepth;
  node->custom4 = 0.0f;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "quality", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Quality"), 0);
  layout.prop(ptr, "use_world_units", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Use World Units"), 0);
  layout.prop(ptr, "depth", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Depth"), 0);
  layout.prop(ptr, "non_square", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Non Square"), 0);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), 0);
}

}  // namespace texture_value_to_ao_node

void register_node_type_tex_value_to_ao()
{
  using namespace texture_value_to_ao_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeValueToAO"_ustr, TEX_NODE_VALUE_TO_AO);
  ntype.ui_name = "Value to AO";
  ntype.ui_description =
      "Estimate ambient occlusion from a scalar value field with directional horizon sampling";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
