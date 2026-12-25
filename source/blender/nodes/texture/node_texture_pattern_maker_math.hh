/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Deterministic cell grid shared by the Pattern Maker generator. The cell layout mirrors the
 * periodic period of two coordinate units used by the Pattern families so the transformed
 * coordinate handed to the sampled input texture stays within the same reference frame.
 * The same math lives in the GPU emitter (`node_texture_gpu.cc`) and in the Cycles lowering
 * (`intern/cycles/blender/shader.cpp`); keep the three implementations in sync.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "node_texture_distribution_math.hh"

namespace blender {
namespace texture_pattern_maker {

struct Settings {
  float repeat_x = 4.0f;
  float repeat_y = 4.0f;
  /* Per-row cell stagger (Brick-like offset); independent from the local X/Y offsets. */
  float row_offset = 0.0f;
  float offset_x = 0.0f;
  float offset_y = 0.0f;
  /* Rotation in degrees of the tile inside each cell (Scatter-style inverse placement). */
  float rotation = 0.0f;
  /* Tile size inside each cell: the cell coordinate is divided by the scale before sampling. */
  float scale_x = 1.0f;
  float scale_y = 1.0f;
  float margin = 0.0f;
  /* Per-cell random variation: offset in local units, rotation in degrees, scale variation
   * as a fraction of the base scale (0.95 keeps the multiplicative factor positive). */
  float random_offset_x = 0.0f;
  float random_offset_y = 0.0f;
  float random_rotation = 0.0f;
  float random_scale_x = 0.0f;
  float random_scale_y = 0.0f;
  float seed = 0.0f;
  /* Scatter-style per-cell value modulation: 0 keeps the value at 1, 1 makes it fully random. */
  float value_random = 0.0f;
  int mode = TEX_PATTERN_MAKER_NONE;
};

struct CellSample {
  /* Coordinate handed to the sampled input texture; outside [-1, 1] uses Background. */
  float local[2];
  /* 1 when the cell shows the Background color instead of the sampled texture. */
  float background;
  /* Deterministic per-cell random in [0, 1). */
  float random;
  /* Per-cell value in [1 - value_random, 1], matching the Scatter Value output. */
  float value;
};

inline bool uses_even_x(const int mode)
{
  return mode == TEX_PATTERN_MAKER_MIRROR_X || mode == TEX_PATTERN_MAKER_CHECKER_MIRROR ||
         mode == TEX_PATTERN_MAKER_CHECKER_SWAP;
}

inline bool uses_even_y(const int mode)
{
  return mode == TEX_PATTERN_MAKER_MIRROR_Y || mode == TEX_PATTERN_MAKER_CHECKER_MIRROR ||
         mode == TEX_PATTERN_MAKER_CHECKER_SWAP;
}

inline float wrap_index(const float value, const float period)
{
  return value - period * std::floor(value / period);
}

inline CellSample evaluate_cell(const float coord[2], const Settings &settings)
{
  const float rx = std::clamp(settings.repeat_x, 1.0f, 64.0f);
  const float ry = std::clamp(settings.repeat_y, 1.0f, 64.0f);
  const float nx = uses_even_x(settings.mode) ?
                       2.0f * std::clamp(std::floor(rx * 0.5f + 0.5f), 1.0f, 32.0f) :
                       std::clamp(std::floor(rx + 0.5f), 1.0f, 64.0f);
  const float ny = uses_even_y(settings.mode) ?
                       2.0f * std::clamp(std::floor(ry * 0.5f + 0.5f), 1.0f, 32.0f) :
                       std::clamp(std::floor(ry + 0.5f), 1.0f, 64.0f);

  const float row_offset = std::clamp(settings.row_offset, -1.0f, 1.0f);
  const float qy = coord[1] * 0.5f * ny;
  const float row = std::floor(qy);
  const float row_parity = row - 2.0f * std::floor(row * 0.5f);
  const float qx = coord[0] * 0.5f * nx - row_parity * row_offset;
  const float cell_x = std::floor(qx);
  const float cell_y = row;
  const float fx = qx - cell_x;
  const float fy = qy - cell_y;
  const float parity_x = cell_x - 2.0f * std::floor(cell_x * 0.5f);
  const float checker = (cell_x + cell_y) - 2.0f * std::floor((cell_x + cell_y) * 0.5f);

  float sx = fx;
  float sy = fy;
  switch (settings.mode) {
    case TEX_PATTERN_MAKER_MIRROR_X:
      if (parity_x > 0.5f) {
        sx = 1.0f - fx;
      }
      break;
    case TEX_PATTERN_MAKER_MIRROR_Y:
      if (row_parity > 0.5f) {
        sy = 1.0f - fy;
      }
      break;
    case TEX_PATTERN_MAKER_CHECKER_MIRROR:
      if (checker > 0.5f) {
        sx = 1.0f - fx;
        sy = 1.0f - fy;
      }
      break;
    default:
      break;
  }

  const float margin = std::clamp(settings.margin, 0.0f, 0.49f);
  const bool covered = fx >= margin && fx <= 1.0f - margin && fy >= margin &&
                       fy <= 1.0f - margin;
  const bool swapped = settings.mode == TEX_PATTERN_MAKER_CHECKER_SWAP && checker > 0.5f;
  const float scale = 1.0f - 2.0f * margin;

  const float base_x = (sx - 0.5f) * 2.0f * scale;
  const float base_y = (sy - 0.5f) * 2.0f * scale;

  const float wx = wrap_index(cell_x, nx);
  const float wy = wrap_index(cell_y, ny);
  const float seed = settings.seed;
  auto rand_channel = [&](const float channel) {
    return texture_distribution::tg_rand(wx, wy, seed, channel);
  };
  auto signed_rand = [&](const float channel) { return rand_channel(channel) * 2.0f - 1.0f; };

  const float off_x = std::clamp(settings.offset_x, -2.0f, 2.0f) +
                      std::clamp(settings.random_offset_x, 0.0f, 2.0f) * signed_rand(2.0f);
  const float off_y = std::clamp(settings.offset_y, -2.0f, 2.0f) +
                      std::clamp(settings.random_offset_y, 0.0f, 2.0f) * signed_rand(3.0f);
  const float random_scale_x = std::clamp(settings.random_scale_x, 0.0f, 0.95f);
  const float random_scale_y = std::clamp(settings.random_scale_y, 0.0f, 0.95f);
  const float scl_x = std::clamp(settings.scale_x, -64.0f, 64.0f) *
                      (1.0f + random_scale_x * signed_rand(5.0f));
  const float scl_y = std::clamp(settings.scale_y, -64.0f, 64.0f) *
                      (1.0f + random_scale_y * signed_rand(6.0f));
  const float angle_deg = std::clamp(settings.rotation, -360.0f, 360.0f) +
                          std::clamp(settings.random_rotation, 0.0f, 360.0f) *
                              signed_rand(4.0f);
  const float angle = angle_deg * 0.017453292519943295f;
  CellSample sample;
  sample.random = rand_channel(1.0f);
  sample.value = 1.0f - std::clamp(settings.value_random, 0.0f, 1.0f) * (1.0f - sample.random);
  /* Inverse placement like Scatter: the cell point is offset, rotated by -angle and divided by
   * the scale before it is handed to the input texture, so scale and rotation act on the tile
   * itself. A zero scale collapses the tile and shows Background. */
  if (std::fabs(scl_x) <= 1.0e-6f || std::fabs(scl_y) <= 1.0e-6f) {
    sample.local[0] = 0.0f;
    sample.local[1] = 0.0f;
    sample.background = 1.0f;
    return sample;
  }
  const float px = base_x - off_x;
  const float py = base_y - off_y;
  const float ca = std::cos(angle);
  const float sa = std::sin(angle);
  sample.local[0] = (ca * px + sa * py) / scl_x;
  sample.local[1] = (-sa * px + ca * py) / scl_y;
  /* Only the canonical [-1, 1] frame belongs to this tile, matching the Scatter tile clip.
   * Periodic generators such as Polygon would wrap outside it and show fragments of the next
   * period at the cell seam, so those samples fall to Background. */
  const bool in_frame = std::fabs(sample.local[0]) <= 1.0f &&
                        std::fabs(sample.local[1]) <= 1.0f;
  sample.background = (!covered || swapped || !in_frame) ? 1.0f : 0.0f;
  return sample;
}

}  // namespace texture_pattern_maker
}  // namespace blender
