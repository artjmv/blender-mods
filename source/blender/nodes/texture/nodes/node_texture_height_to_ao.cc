/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Height to AO for the Texture Node Editor (task PBR03).
 *
 * Directional horizon sampling of the Height field. Per pixel a set of evenly spaced
 * directions is marched radially with bilinear Height taps; each tap contributes the tangent
 * of its elevation above the pixel, corrected by the local surface plane of the optional
 * Normal map. The per-direction horizon is reduced through the angle Bias into an occlusion
 * sine and averaged:
 *
 *   AO = clamp(1 - Strength * mean(sin(max(0, atan(horizon) - Bias))), 0, 1)
 *
 * Sockets:
 * - Height (Float): scalar height field (red channel for Color/Vector links). Default 0.5.
 * - Normal (RGBA): optional encoded tangent-space normal of the Height field, in Normal Format
 *   (OpenGL +Y or DirectX -Y). Lifting the local plane removes self-occlusion from slopes that
 *   already carry their normal map. Default (0.5, 0.5, 1.0, 1.0) is the flat normal.
 * - Radius (Float): sampling radius in domain units (fraction of the image width, or meters
 *   when Use World Units is on). Clamped to [0, 64], default 1.
 * - Strength (Float): occlusion intensity multiplier. 0 yields exactly 1. Clamped to
 *   [0, 100], non-finite values count as 1.
 * - Bias (Float): angle bias in degrees subtracted from every horizon angle before the
 *   occlusion sine. Clamped to [0, 89], non-finite values count as 30.
 * - AO (Float): output ambient occlusion in [0, 1], 1 = unoccluded.
 *
 * Properties:
 * - quality: directions per pixel, 4/8/16/32/64/128 samples (default 8).
 * - height_depth: vertical extent of a full height unit in domain units (meters in world
 *   mode), default 0.1, clamped to [0.0001, 10].
 * - non_square: sample a pixel-isotropic disc on non-square images (domain width = W pixels on
 *   both axes) instead of a UV circle.
 * - gpu_optimization: halve the radial taps per direction (2 instead of 4).
 * - use_world_units: interpret Radius and Height Depth in meters on a 1 m wide domain.
 * - normal_format: tangent space convention of the auxiliary Normal input.
 * - tileable: wrap taps across the tile boundaries.
 *
 * Reuse:
 * - Shared pixel-grid helpers of COM01 (`node_texture_blur_math.hh`) and the cached evaluation
 *   grid of PBR02 (`tex_eval_grid_get`).
 *
 * Backends:
 * - CPU (`evaluate`): shared reference in `node_texture_height_to_ao_math.hh`. Uses the real
 *   pixel grid when the consumer provides a resolution (Image Output/Viewer), otherwise the
 *   shared 1024x1024 reference grid.
 * - GPU compute: classified `OpClass::Global`; the Height input is materialized whole and
 *   tapped bilinearly at pixel centers with the GPU04 border rules (Repeat when Tileable,
 *   Extend otherwise), while Normal/Radius/Strength/Bias are read at the current pixel. The
 *   emitted GLSL mirrors the CPU math.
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
#include "node_texture_height_to_ao_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_height_to_ao_node {

using namespace texture_height_to_ao;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Height"), kDefaultHeight, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_RGBA,
     N_("Normal"),
     0.5f,
     0.5f,
     1.0f,
     1.0f,
     0.0f,
     1.0f,
     PROP_NONE},
    {SOCK_FLOAT, N_("Radius"), kDefaultRadius, 0.0f, 0.0f, 0.0f, 0.0f, kMaxRadius, PROP_NONE},
    {SOCK_FLOAT, N_("Strength"), kDefaultStrength, 0.0f, 0.0f, 0.0f, 0.0f, kMaxStrength, PROP_NONE},
    {SOCK_FLOAT, N_("Bias"), kDefaultBiasDeg, 0.0f, 0.0f, 0.0f, 0.0f, kMaxBiasDeg, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("AO"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

/* `custom1` bit 0: Normal Format (0 OpenGL, 1 DirectX); bits 1..3: Quality index (0..5).
 * `custom2` bit 0: TEX_TILE_ON; bit 1: Non Square; bit 2: GPU Optimization; bit 3: Use World
 * Units. `custom3`: Height Depth. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  if (tex_eval_is_cancelled()) {
    out[0] = 1.0f;
    return;
  }

  const bool directx = (node->custom1 & 1) != 0;
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool non_square = (node->custom2 & NON_SQUARE_BIT) != 0;
  const int samples = node_samples(node);
  const int ray_steps = node_ray_steps(node);
  const float radius = sanitize_radius(tex_input_value(in[2], p, thread));
  const float strength = sanitize_strength(tex_input_value(in[3], p, thread));
  const float bias = sanitize_bias_deg(tex_input_value(in[4], p, thread));
  const float height_depth = sanitize_height_depth(node->custom3);
  float normal_rgba[4];
  tex_input_rgba(normal_rgba, in[1], p, thread);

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

  auto sample_height = [&](const float pixel_x, const float pixel_y) -> float {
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

  const float center_h = sample_height(float(center_x), float(center_y));

  float nx, ny, nz;
  decode_normal(normal_rgba, directx, nx, ny, nz);
  const float plane_gx = (nz > kMinNormalZ) ? -nx / nz : 0.0f;
  const float plane_gy = (nz > kMinNormalZ) ? -ny / nz : 0.0f;
  const float tan_bias = std::tan(bias * (kPi / 180.0f));

  const float pixels_x = float(width);
  const float pixels_y = float(height);
  const float two_pi = 2.0f * kPi;

  float occ_sum = 0.0f;
  for (int k = 0; k < samples; ++k) {
    const float angle = two_pi * float(k) / float(samples);
    const float dir_x = std::cos(angle);
    const float dir_y = std::sin(angle);
    float horizon = 0.0f;
    for (int j = 1; j <= ray_steps; ++j) {
      const float t = radius * float(j) / float(ray_steps);
      float off_x, off_y;
      tap_pixel_offset(dir_x, dir_y, t, pixels_x, pixels_y, non_square, off_x, off_y);
      const float h_tap = sample_height(float(center_x) + off_x, float(center_y) + off_y);
      const float du = off_x / pixels_x;
      const float dv = off_y / pixels_y;
      const float dz = (h_tap - center_h) * height_depth - (plane_gx * du + plane_gy * dv);
      const float tangent = (t > kMinDistance) ? (dz / t) : 0.0f;
      horizon = std::max(horizon, tangent);
    }
    occ_sum += horizon_occlusion(horizon, tan_bias);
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
  node->custom1 = int16_t((kQualityIndexDefault << QUALITY_SHIFT) | FORMAT_OPENGL);
  node->custom2 = int16_t(NON_SQUARE_BIT);
  node->custom3 = kDefaultHeightDepth;
  node->custom4 = 0.0f;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "quality", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Quality"), 0);
  layout.prop(ptr,
              "normal_format",
              ui::ITEM_R_SPLIT_EMPTY_NAME,
              IFACE_("Normal Format"),
              0);
  layout.prop(ptr, "use_world_units", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Use World Units"), 0);
  layout.prop(ptr, "height_depth", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Height Depth"), 0);
  layout.prop(ptr, "non_square", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Non Square"), 0);
  layout.prop(ptr,
              "gpu_optimization",
              ui::ITEM_R_SPLIT_EMPTY_NAME,
              IFACE_("GPU Optimization"),
              0);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), 0);
}

}  // namespace texture_height_to_ao_node

void register_node_type_tex_height_to_ao()
{
  using namespace texture_height_to_ao_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeHeightToAO"_ustr, TEX_NODE_HEIGHT_TO_AO);
  ntype.ui_name = "Height to AO";
  ntype.ui_description =
      "Estimate ambient occlusion from a height field with directional horizon sampling";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
