/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** Distribution of external RGBA patterns.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "node_texture_distribution_math.hh"

namespace blender {
namespace texture_tile_sampler {

using namespace texture_distribution;

/** Maximum overlap ring radius (cells sampled in every direction).
 *
 * Sized so the largest tile (Size 8 at the default Scale Map of 1, plus full position
 * random) is fully covered: its reach is about 12.3 local units, which needs 6 rings.
 * Scatter auto-expands \a Overlap to that requirement; a smaller user value would clip
 * tiles coming from cells beyond the visited rings. */
constexpr int kMaxOverlap = 6;

/** Parameters of one point evaluation. */
struct TileSamplerParams {
  TileParams tile;
  /** Overlap ring radius in cells, clamped to [0, kMaxOverlap]. */
  int overlap = 1;
  float order_random = 0.0f;
  /** Repeat the cell grid and cell random stream across the [-1, 1) period. */
  bool tileable = false;
  /** Conservative geometric pre-reject, applied before placement when enabled.
   * Valid only when placement can be bounded: the placed tile's coverage is
   * contained in a circle of radius
   * `1.415 * cell.scale * geo_scale_mult + 2 * geo_move` (in local units)
   * around the unplaced offset point. `geo_scale_mult` bounds the placed
   * scale multiplier (stretch is 1) and `geo_move` bounds the placed center
   * displacement length. Any rotation is covered by the bounding circle. */
  bool geo_precheck = false;
  float geo_scale_mult = 1.0f;
  float geo_move = 0.0f;
};

/** Per-cell transform and random channels, independent of the sample point. */
struct TileSamplerCell {
  float choice;
  float stretch[2] = {1.0f, 1.0f};
  /** Per-tile center in coordinate space. */
  float center[2] = {0.0f, 0.0f};
  /** Per-tile rotation in radians. */
  float rotation = 0.0f;
  /** Per-tile size as a fraction of the cell (0 disables the tile). */
  float scale = 0.0f;
  /** Per-tile value in [1 - value_random, 1]. */
  float value = 1.0f;
  /** Local offset of the tile center inside the cell, in [-1, 1] local units. */
  float off[2] = {0.0f, 0.0f};
};

/** One contributing cell of the overlapping composite. */
struct TileSamplerHit {
  float mask = 0.0f;
  float value = 1.0f;
  float position[2] = {0.0f, 0.0f};
  float rotation = 0.0f;
  float scale = 0.0f;
  /** Pattern coordinate of the sample point in the tile's local (unit shape) space. */
  float local[2] = {0.0f, 0.0f};
};

/** Result of one point evaluation. */
struct TileSamplerResult {
  /** Premultiplied-free straight RGBA color. */
  float color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  /** Accumulated coverage in [0, 1]. */
  float mask = 0.0f;
  /** Coverage-weighted per-tile random value (0 where uncovered). */
  float value = 0.0f;
  /** Coverage-weighted tile position. */
  float position[2] = {0.0f, 0.0f};
  /** Coverage-weighted tile rotation in radians. */
  float rotation = 0.0f;
  /** Coverage-weighted tile scale. */
  float scale = 0.0f;
};

inline int ts_overlap_rings(const float overlap)
{
  if (!(overlap > 0.0f)) {
    return 0;
  }
  return int(std::clamp(std::floor(overlap + 0.5f), 0.0f, float(kMaxOverlap)));
}

/** Normalize parameters exactly like `tg_evaluate`. */
inline TileParams ts_tile_params(const TileSamplerParams &prm)
{
  TileParams tile;
  tile.amount_x = std::clamp(prm.tile.amount_x, 1.0f, kMaxAmount);
  tile.amount_y = std::clamp(prm.tile.amount_y, 1.0f, kMaxAmount);
  tile.size = std::max(prm.tile.size, 0.0f);
  tile.position_random = std::clamp(prm.tile.position_random, 0.0f, 1.0f);
  tile.rotation = prm.tile.rotation;
  tile.rotation_random = std::clamp(prm.tile.rotation_random, 0.0f, 1.0f);
  tile.scale_random = std::clamp(prm.tile.scale_random, 0.0f, 1.0f);
  tile.value_random = std::clamp(prm.tile.value_random, 0.0f, 1.0f);
  tile.seed = std::floor(std::clamp(prm.tile.seed, -kMaxSeed, kMaxSeed));
  return tile;
}

/** Transform and random channels of cell (cell_x, cell_y). Mirrors the `tg_evaluate` prologue.
 * The hash key wraps across the grid period when \a tileable, so periodic cells share the same
 * random stream, and is clamped otherwise (far out-of-domain cells stay exact). */
inline TileSamplerCell ts_cell(const float cell_x,
                               const float cell_y,
                               const TileParams &prm,
                               const bool tileable)
{
  TileSamplerCell cell;
  float hash_x = cell_x;
  float hash_y = cell_y;
  if (tileable) {
    hash_x = tg_wrap_int(cell_x, prm.amount_x);
    hash_y = tg_wrap_int(cell_y, prm.amount_y);
  }
  else {
    hash_x = std::clamp(cell_x, -kMaxCellIndex, kMaxCellIndex);
    hash_y = std::clamp(cell_y, -kMaxCellIndex, kMaxCellIndex);
  }

  cell.choice = tg_rand(hash_x, hash_y, prm.seed, 6.0f);
  const float r_pos_x = tg_rand(hash_x, hash_y, prm.seed, 1.0f);
  const float r_pos_y = tg_rand(hash_x, hash_y, prm.seed, 2.0f);
  const float r_rot = tg_rand(hash_x, hash_y, prm.seed, 3.0f);
  const float r_scl = tg_rand(hash_x, hash_y, prm.seed, 4.0f);
  const float r_val = tg_rand(hash_x, hash_y, prm.seed, 5.0f);

  const float off_x = (r_pos_x - 0.5f) * 2.0f * prm.position_random;
  const float off_y = (r_pos_y - 0.5f) * 2.0f * prm.position_random;
  const float theta = prm.rotation + (r_rot - 0.5f) * kTwoPi * prm.rotation_random;
  const float scale = prm.size * (1.0f - prm.scale_random * r_scl);

  const float cell_w = 2.0f / prm.amount_x;
  const float cell_h = 2.0f / prm.amount_y;
  cell.center[0] = -1.0f + (cell_x + 0.5f) * cell_w + off_x * (cell_w * 0.5f);
  cell.center[1] = -1.0f + (cell_y + 0.5f) * cell_h + off_y * (cell_h * 0.5f);
  cell.rotation = theta;
  cell.scale = scale;
  cell.value = 1.0f - prm.value_random * (1.0f - r_val);
  cell.off[0] = off_x;
  cell.off[1] = off_y;
  return cell;
}

/**
 * Evaluate one candidate cell at the point whose local coordinates inside its own base cell are
 * (\a ux, \a uy), given the cell offset (\a ox, \a oy) in cells from the base cell.
 *
 * The normalization channels (value/rotation/scale) are returned for every valid tile, while
 * `mask` is the shape coverage at the point (zero outside the tile).
 */
inline TileSamplerHit ts_cell_hit(const float ux,
                                  const float uy,
                                  const int ox,
                                  const int oy,
                                  const TileSamplerCell &cell)
{
  TileSamplerHit hit;
  hit.value = cell.value;
  hit.position[0] = cell.center[0];
  hit.position[1] = cell.center[1];
  hit.rotation = cell.rotation;
  const float width = cell.scale * cell.stretch[0];
  const float height = cell.scale * cell.stretch[1];
  hit.scale = cell.scale * std::sqrt(cell.stretch[0] * cell.stretch[1]);
  if (!(width > 1.0e-6f && height > 1.0e-6f)) {
    return hit;
  }
  /* The sample point is expressed in the candidate cell's local space, which is the base cell
   * local coordinate shifted by the two local units that separate neighbouring cells. */
  const float ux_c = ux - 2.0f * float(ox);
  const float uy_c = uy - 2.0f * float(oy);
  const float cos_t = std::cos(cell.rotation);
  const float sin_t = std::sin(cell.rotation);
  const float px = ux_c - cell.off[0];
  const float py = uy_c - cell.off[1];
  const float qx = cos_t * px + sin_t * py;
  const float qy = -sin_t * px + cos_t * py;
  const float vx = qx / width;
  const float vy = qy / height;
  hit.mask = std::max(std::fabs(vx), std::fabs(vy)) <= 1.0f ? 1.0f : 0.0f;
  hit.local[0] = vx;
  hit.local[1] = vy;
  return hit;
}

/**
 * Composite every tile covering one sample point. The pattern is supplied through \a sampler,
 * called at coordinate (\a sx, \a sy) and filling \a rgba (straight RGBA). Cells are layered in
 * row-major order at zero randomness and by seeded priority otherwise, with the Porter-
 * Duff "over" operator, so the compositing order is deterministic across CPU and GPU.
 */
template<typename PatternSampler, typename Placement>
TileSamplerResult ts_evaluate(const float coord_x,
                              const float coord_y,
                              const TileSamplerParams &raw,
                              PatternSampler &&sampler, Placement &&place)
{
  TileSamplerResult res;
  const TileParams prm = ts_tile_params(raw);
  const int overlap = std::clamp(raw.overlap, 0, kMaxOverlap);

  const float fx = (coord_x + 1.0f) * 0.5f * prm.amount_x;
  const float fy = (coord_y + 1.0f) * 0.5f * prm.amount_y;
  const float base_cell_x = std::floor(fx);
  const float base_cell_y = std::floor(fy);
  /* Local coordinates inside the base cell, in [-1, 1). */
  const float ux = (fx - base_cell_x) * 2.0f - 1.0f;
  const float uy = (fy - base_cell_y) * 2.0f - 1.0f;

  float accum_alpha = 0.0f;
  float accum_rgb[3] = {0.0f, 0.0f, 0.0f};
  float accum_value = 0.0f;
  float accum_pos_x = 0.0f;
  float accum_pos_y = 0.0f;
  float accum_rot = 0.0f;
  float accum_scale = 0.0f;
  float accum_weight = 0.0f;

  /* A stable per-cell priority keeps the same stacking order across pixel and cell
   * boundaries. The low bits break ties in row order and recover the original offset.
   * Keep the fixed row pitch independent of the number of neighbors being visited. */
  constexpr int pitch = 2 * kMaxOverlap + 1;
  static_assert(pitch * pitch <= 256);
  const int side = 2 * overlap + 1;
  const int count = side * side;
  const int amount = int(std::clamp(raw.order_random, 0.0f, 1.0f) * 1024.0f + 0.5f);
  int order[pitch * pitch];
  if (amount && count > 1) {
    for (int i = 0; i < count; i++) {
      const int x = i % side, y = i / side;
      float hx = base_cell_x + float(x - overlap);
      float hy = base_cell_y + float(y - overlap);
      hx = raw.tileable ? tg_wrap_int(hx, prm.amount_x) : std::clamp(hx, -kMaxCellIndex, kMaxCellIndex);
      hy = raw.tileable ? tg_wrap_int(hy, prm.amount_y) : std::clamp(hy, -kMaxCellIndex, kMaxCellIndex);
      const int random = int(tg_rand(hx, hy, prm.seed, 8.0f) * kOutMod + 0.5f);
      const int priority = (1024 - amount) * (y * pitch + x) * 100 + amount * random;
      order[i] = priority * (pitch * pitch) + i;
    }
    std::sort(order, order + count);
  }

  for (int i = 0; i < count; i++) {
    const int offset = amount && count > 1 ? order[i] % (pitch * pitch) : i;
    const int ox = offset % side - overlap;
    const int oy = offset / side - overlap;
    const float cell_x = base_cell_x + float(ox);
    const float cell_y = base_cell_y + float(oy);
    TileSamplerCell cell = ts_cell(cell_x, cell_y, prm, raw.tileable);
    if (raw.geo_precheck) {
      const float px = (ux - 2.0f * float(ox)) - cell.off[0];
      const float py = (uy - 2.0f * float(oy)) - cell.off[1];
      const float bound = 1.415f * cell.scale * raw.geo_scale_mult + 2.0f * raw.geo_move;
      if (px * px + py * py > bound * bound) {
        continue;
      }
    }
    if (!place(cell, prm, cell_x, cell_y)) {
      continue;
    }
    const TileSamplerHit hit = ts_cell_hit(ux, uy, ox, oy, cell);
    if (!(hit.mask > 0.0f)) {
      continue;
    }
    float pattern[4];
    sampler(hit.local[0], hit.local[1], cell.choice, hit.rotation, pattern);
    const float alpha = hit.mask * pattern[3];
    if (!(alpha > 0.0f)) {
      continue;
    }
    /* Porter-Duff "over" on premultiplied RGB, converted back to straight at the end. */
    for (int c = 0; c < 3; c++) {
      accum_rgb[c] = pattern[c] * alpha + accum_rgb[c] * (1.0f - alpha);
    }
    accum_alpha = alpha + accum_alpha * (1.0f - alpha);
    accum_value = hit.value * alpha + accum_value * (1.0f - alpha);
    accum_pos_x = hit.position[0] * alpha + accum_pos_x * (1.0f - alpha);
    accum_pos_y = hit.position[1] * alpha + accum_pos_y * (1.0f - alpha);
    accum_rot = hit.rotation * alpha + accum_rot * (1.0f - alpha);
    accum_scale = hit.scale * alpha + accum_scale * (1.0f - alpha);
    accum_weight = alpha + accum_weight * (1.0f - alpha);
  }

  res.mask = accum_alpha;
  res.value = accum_value;
  if (accum_alpha > 0.0f) {
    res.color[0] = accum_rgb[0] / accum_alpha;
    res.color[1] = accum_rgb[1] / accum_alpha;
    res.color[2] = accum_rgb[2] / accum_alpha;
    res.value = accum_value / accum_alpha;
  }
  res.color[3] = accum_alpha;
  if (accum_weight > 0.0f) {
    res.position[0] = accum_pos_x / accum_weight;
    res.position[1] = accum_pos_y / accum_weight;
    res.rotation = accum_rot / accum_weight;
    res.scale = accum_scale / accum_weight;
  }
  return res;
}

}  // namespace texture_tile_sampler
}  // namespace blender
