/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** Distribution of external RGBA patterns.
 */

#pragma once

#include "node_texture_tile_sampler_math.hh"

namespace blender::texture_scatter {
using namespace texture_distribution;
using ScatterResult = texture_tile_sampler::TileSamplerResult;

/** All placement maps use the same point per instance. Offsets are measured in cells. */
template<typename Field, typename Vector>
inline bool map_cell(texture_tile_sampler::TileSamplerCell &cell,
                     const TileParams &grid,
                     const float cx,
                     const float cy,
                     const bool repeat,
                     const bool vector_active,
                     Field &field,
                     Vector &vector_at)
{
  const float x = repeat ? tg_wrap_int(cell.center[0] + 1, 2) - 1 : cell.center[0];
  const float y = repeat ? tg_wrap_int(cell.center[1] + 1, 2) - 1 : cell.center[1];
  const float hx = repeat ? tg_wrap_int(cx, grid.amount_x) : std::clamp(cx, -kMaxCellIndex, kMaxCellIndex);
  const float hy = repeat ? tg_wrap_int(cy, grid.amount_y) : std::clamp(cy, -kMaxCellIndex, kMaxCellIndex);
  /* Density upper-bound reject first: the distribution factor
   * (1 + distribution * (magnitude - 1)) lies in [0, 1], so the effective
   * threshold never exceeds the raw density. Cells rejected here skip the
   * vector fields entirely; the fields are pure point evaluations, so the
   * surviving values and the accept/reject outcome are unchanged. */
  const float density = std::clamp(field(9, x, y) * field(10, x, y), 0.0f, 1.0f);
  const float density_rand = tg_rand(hx, hy, grid.seed, 7.0f);
  if (density_rand >= density) {
    return false;
  }
  float v[2] = {};
  const float strength = field(18, x, y);
  const float rotation = field(19, x, y);
  const float scale = field(20, x, y);
  const float distribution = vector_active ? std::clamp(field(21, x, y), 0.0f, 1.0f) : 0.0f;
  if (vector_active && (strength != 0 || rotation != 0 || scale != 0 || distribution != 0)) {
    vector_at(x, y, v);
  }
  const float magnitude = std::min(1.0f, std::sqrt(v[0] * v[0] + v[1] * v[1]));
  if (density_rand >= density * (1.0f + distribution * (magnitude - 1.0f))) {
    return false;
  }
  cell.rotation += field(14, x, y) * kTwoPi;
  const float distance = field(15, x, y) * field(16, x, y);
  for (int i = 0; i < 2; i++) {
    cell.stretch[i] = std::max(0.0f, 1.0f + scale * v[i]);
  }
  const float dx = distance * std::cos(cell.rotation) + v[0] * strength;
  const float dy = distance * std::sin(cell.rotation) + v[1] * strength;
  if (v[0] * v[0] + v[1] * v[1] > 1e-10f) {
    cell.rotation += std::atan2(v[1], v[0]) * rotation;
  }
  cell.scale *= std::max(0.0f, field(13, x, y));
  cell.off[0] += 2 * dx;
  cell.off[1] += 2 * dy;
  cell.center[0] += 2 * dx / grid.amount_x;
  cell.center[1] += 2 * dy / grid.amount_y;
  const float mx = repeat ? tg_wrap_int(cell.center[0] + 1, 2) - 1 : cell.center[0];
  const float my = repeat ? tg_wrap_int(cell.center[1] + 1, 2) - 1 : cell.center[1];
  const float mask = field(11, mx, my);
  return mask > 0 && mask >= field(12, mx, my);
}

/** Composite the scatter layer over the background with the Blend factor (Porter-Duff over).
 * \a bg is straight RGBA; \a out_color receives straight RGBA and \a out_mask the final alpha. */
inline void sc_composite(const ScatterResult &layer,
                         const float bg[4],
                         const float blend_in,
                         float out_color[4],
                         float &out_mask)
{
  const float blend = std::clamp(blend_in, 0.0f, 1.0f);
  const float la = layer.mask * blend;
  const float ba = bg[3];
  const float out_a = la + ba * (1.0f - la);
  if (out_a > 0.0f) {
    for (int c = 0; c < 3; c++) {
      out_color[c] = (layer.color[c] * la + bg[c] * ba * (1.0f - la)) / out_a;
    }
  }
  else {
    out_color[0] = 0.0f;
    out_color[1] = 0.0f;
    out_color[2] = 0.0f;
  }
  out_color[3] = out_a;
  out_mask = out_a;
}

}  // namespace blender::texture_scatter
