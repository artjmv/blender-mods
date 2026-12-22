/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

namespace blender::texture_bevel {

/* Bits 4-5 in custom2. Signed is zero so the tile flag alone selects Signed. */
enum class Direction : short { Signed = 0, Inside = 16, Outside = 32, Both = 48 };

inline Direction resolved_direction(int flags, float distance)
{
  const Direction direction = Direction(flags & 48);
  return direction == Direction::Signed ? (distance < 0 ? Direction::Inside : Direction::Outside) : direction;
}

/* Find the closest opposite pixel in UV space. Stop at the ramp plateau. */
template<typename Sample>
float height_at(int x,
                int y,
                int w,
                int h,
                float distance,
                int flags,
                int profile,
                float a,
                float b,
                Sample mask)
{
  const bool fg = mask(x, y);
  const Direction direction = resolved_direction(flags, distance);
  if (distance == 0 || (direction != Direction::Both && fg == (direction == Direction::Outside)))
    return float(fg);
  const float radius = std::abs(distance);
  float best = radius * radius;
  const bool angular = flags & TEX_BEVEL_ANGULAR;
  for (int j = 0; j < h; j++) {
    const float v = float(j) / h;
    if (v * v >= best)
      break;
    for (int sy = -1; sy <= 1; sy += 2) {
      if (j == 0 && sy == 1)
        continue;
      for (int i = 0; i < w; i++) {
        const float u = float(i) / w;
        const float d = angular ? std::max(u * u, v * v) : u * u + v * v;
        if (d >= best)
          break;
        if (mask(x - i, y + sy * j) != fg || (i && mask(x + i, y + sy * j) != fg)) {
          best = d;
          break;
        }
      }
    }
  }
  float t = std::min(1.0f, std::sqrt(best) / radius);
  if (direction == Direction::Both) {
    t = 0.5f + (fg ? 0.5f : -0.5f) * t;
  }
  else if (!fg) {
    t = 1 - t;
  }
  const float u = 1 - t;
  if (flags & TEX_BEVEL_CURVE)
    return t * t * t + 3 * t * u * (u * a + t * b);
  if (profile == TEX_BEVEL_PROFILE_ROUND)
    return std::sqrt(std::max(0.0f, 1 - u * u));
  if (profile == TEX_BEVEL_PROFILE_SMOOTH)
    return t * t * (3 - 2 * t);
  return t;
}

}  // namespace blender::texture_bevel
