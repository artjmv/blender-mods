/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Reference math for the Normal to Curvature texture node.
 *
 * The node reads a tangent-space normal map (linear RGBA, Z in blue, green according to the
 * Normal Format property) and returns the divergence of the tangent normal XY components:
 *
 *   curvature = d(nx)/dx + d(ny)/dy
 *
 * For a height field `h`, `nx = -hx / len` and `ny = -hy / len`, so the divergence is positive
 * over convex features and negative over concave features. The result is encoded around 0.5 and
 * clamped to [0, 1], matching the Height Curvature node convention (1 convex, 0 concave).
 *
 * Algorithms:
 * - Smooth (0): central difference of the normalized tangent normal components at +/-1 pixel.
 * - Sobel (1): 3x3 Sobel divergence of the normalized tangent normal components.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_normal_to_curvature {

constexpr int kAlgorithmSmooth = 0;
constexpr int kAlgorithmSobel = 1;

constexpr float kDefaultIntensity = 1.0f;
constexpr float kMaxIntensity = 100.0f;

inline float sanitize_intensity(const float intensity)
{
  if (!std::isfinite(intensity)) {
    return kDefaultIntensity;
  }
  return std::clamp(intensity, 0.0f, kMaxIntensity);
}

/** Decode linear RGBA tangent normal data into normalized XY components. Invalid or zero
 * vectors fall back to a flat normal (0, 0, 1). */
inline void decode_normal_xy(const float rgba[4], const bool directx, float out_xy[2])
{
  float nx = rgba[0] * 2.0f - 1.0f;
  float ny = rgba[1] * 2.0f - 1.0f;
  float nz = rgba[2] * 2.0f - 1.0f;
  if (!std::isfinite(nx)) {
    nx = 0.0f;
  }
  if (!std::isfinite(ny)) {
    ny = 0.0f;
  }
  if (!std::isfinite(nz)) {
    nz = 1.0f;
  }
  if (directx) {
    ny = -ny;
  }
  const float len2 = nx * nx + ny * ny + nz * nz;
  if (len2 > 1e-12f) {
    const float inv_len = 1.0f / std::sqrt(len2);
    nx *= inv_len;
    ny *= inv_len;
  }
  else {
    nx = 0.0f;
    ny = 0.0f;
  }
  out_xy[0] = nx;
  out_xy[1] = ny;
}

/** Normalized tangent normal XY at pixel `(px, py)` with Tileable wrapping or border clamping. */
template<typename FetchFn>
inline void normal_xy_at(const FetchFn &fetch,
                         const int width,
                         const int height,
                         const bool tileable,
                         const int px,
                         const int py,
                         const bool directx,
                         float out_xy[2])
{
  auto resolve = [&](const int index, const int extent) -> int {
    if (tileable) {
      int wrapped = index % extent;
      return wrapped < 0 ? wrapped + extent : wrapped;
    }
    return std::clamp(index, 0, extent - 1);
  };
  const int x = resolve(px, width);
  const int y = resolve(py, height);
  float rgba[4];
  fetch(x, y, rgba);
  decode_normal_xy(rgba, directx, out_xy);
}

/** Central-difference normal divergence. `fetch(px, py, rgba)` returns linear RGBA. */
template<typename FetchFn>
inline float curvature_smooth(const FetchFn &fetch,
                              const int width,
                              const int height,
                              const bool tileable,
                              const int center_x,
                              const int center_y,
                              const bool directx,
                              const float intensity_in)
{
  const float intensity = sanitize_intensity(intensity_in);
  float left[2];
  float right[2];
  float down[2];
  float up[2];
  normal_xy_at(fetch, width, height, tileable,
               center_x - 1, center_y, directx, left);
  normal_xy_at(fetch, width, height, tileable,
               center_x + 1, center_y, directx, right);
  normal_xy_at(fetch, width, height, tileable,
               center_x, center_y - 1, directx, down);
  normal_xy_at(fetch, width, height, tileable,
               center_x, center_y + 1, directx, up);
  const float div = 0.5f * (right[0] - left[0]) + 0.5f * (up[1] - down[1]);
  return std::clamp(0.5f + div * intensity, 0.0f, 1.0f);
}

/** Sobel divergence of the normalized tangent normal XY components. */
template<typename FetchFn>
inline float curvature_sobel(const FetchFn &fetch,
                             const int width,
                             const int height,
                             const bool tileable,
                             const int center_x,
                             const int center_y,
                             const bool directx,
                             const float intensity_in)
{
  const float intensity = sanitize_intensity(intensity_in);
  float div = 0.0f;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      float n[2];
      normal_xy_at(fetch, width, height, tileable,
                   center_x + dx, center_y + dy, directx, n);
      const float sx = float(dx) * float(dy == 0 ? 2 : 1);
      const float sy = float(dy) * float(dx == 0 ? 2 : 1);
      div += sx * n[0] + sy * n[1];
    }
  }
  div *= (1.0f / 8.0f);
  return std::clamp(0.5f + div * intensity, 0.0f, 1.0f);
}

}  // namespace blender::texture_normal_to_curvature
