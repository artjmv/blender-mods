/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Reference math for the Curvature texture node (task AGE01).
 *
 * Two algorithms share one Height input and one scalar output:
 * - Smooth (0): height Laplacian integrated over a disc, following the Smooth Curvature 2
 *   formulation of Material Maker (`quality` x `quality` diagonal taps over the Radius).
 * - Sobel (1): the Height is converted to tangent-space normals with the PBR02 centered 3x3
 *   Scharr operator and the curvature is the Sobel divergence of the normal XY components,
 *   following the Curvature Sobel idea of Substance Designer.
 *
 * Smooth returns 1 (white) for convex height features, 0 (black) for concave features and 0.5
 * for flat areas. Sobel uses the same sign convention.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_curvature {

constexpr int kAlgorithmSmooth = 0;
constexpr int kAlgorithmSobel = 1;

constexpr float kDefaultHeight = 0.5f;
constexpr float kDefaultIntensity = 1.0f;
constexpr float kMaxIntensity = 100.0f;
constexpr float kDefaultRadius = 4.0f;
constexpr float kMinRadius = 1.0f;
constexpr float kMaxRadius = 64.0f;
constexpr int kDefaultQuality = 4;
constexpr int kMinQuality = 2;
constexpr int kMaxQuality = 16;

inline int sanitize_quality(const float quality)
{
  if (!std::isfinite(quality)) {
    return kDefaultQuality;
  }
  return std::clamp(int(std::floor(quality + 0.5f)), kMinQuality, kMaxQuality);
}

inline float sanitize_radius(const float radius)
{
  if (!std::isfinite(radius)) {
    return kDefaultRadius;
  }
  return std::clamp(radius, kMinRadius, kMaxRadius);
}

inline float sanitize_intensity(const float intensity)
{
  if (!std::isfinite(intensity)) {
    return kDefaultIntensity;
  }
  return std::clamp(intensity, 0.0f, kMaxIntensity);
}

/** Bilinear height fetch at a fractional pixel index. Border taps wrap when Tileable and clamp
 * otherwise, matching the GPU04 `bl_ts_sample_pixel_center` interpolation=1 path. */
template<typename FetchFn>
inline float sample_height(const FetchFn &fetch,
                           const int width,
                           const int height,
                           const bool tileable,
                           const float x,
                           const float y)
{
  const float bx = std::floor(x);
  const float by = std::floor(y);
  const float fx = x - bx;
  const float fy = y - by;
  const int ix0 = int(bx);
  const int iy0 = int(by);

  auto resolve = [&](const int index, const int extent) -> int {
    if (tileable) {
      int wrapped = index % extent;
      return wrapped < 0 ? wrapped + extent : wrapped;
    }
    return std::clamp(index, 0, extent - 1);
  };

  const int x0 = resolve(ix0, width);
  const int x1 = resolve(ix0 + 1, width);
  const int y0 = resolve(iy0, height);
  const int y1 = resolve(iy0 + 1, height);

  const float v00 = fetch(x0, y0);
  const float v10 = fetch(x1, y0);
  const float v01 = fetch(x0, y1);
  const float v11 = fetch(x1, y1);
  const float top = v00 * (1.0f - fx) + v10 * fx;
  const float bottom = v01 * (1.0f - fx) + v11 * fx;
  return top * (1.0f - fy) + bottom * fy;
}

/** Smooth Curvature 2 style discrete Laplacian accumulated over a disc of `radius` pixels with a
 * `quality` x `quality` sub-grid. Result is encoded around 0.5 and clamped to [0, 1]. */
template<typename FetchFn>
inline float curvature_smooth(const FetchFn &fetch,
                              const int width,
                              const int height,
                              const bool tileable,
                              const int center_x,
                              const int center_y,
                              const float radius_in,
                              const float quality_in,
                              const float strength_in)
{
  const float r = sanitize_radius(radius_in);
  const int q = sanitize_quality(quality_in);
  const float strength = sanitize_intensity(strength_in);
  const float step = r / float(q);
  const float cx = float(center_x);
  const float cy = float(center_y);

  auto height_at = [&](const float dx, const float dy) {
    return sample_height(fetch, width, height, tileable, cx + dx, cy + dy);
  };

  const float h4 = 4.0f * height_at(0.0f, 0.0f);
  float acc = 0.0f;
  for (int oy = 0; oy < q; oy++) {
    for (int ox = 0; ox < q; ox++) {
      const float x = float(ox) * step;
      const float y = float(oy) * step;
      /* Sum of the four diagonal corners (+x,+y), (-x,-y), (+x,-y), (-x,+y). */
      const float corners = height_at(x, y) + height_at(-x, -y) + height_at(x, -y) +
                            height_at(-x, y);
      const float weight = (r - std::sqrt(x * x + y * y)) / r;
      acc += (h4 - corners) * weight;
    }
  }
  const float mean = acc / float(q * q);
  const float out = 0.5f + (mean * strength) / r;
  return std::clamp(out, 0.0f, 1.0f);
}

/** Tangent normal XY from the PBR02 centered Scharr height gradient at an offset. */
template<typename FetchFn>
inline void normal_xy_at(const FetchFn &fetch,
                         const int width,
                         const int height,
                         const bool tileable,
                         const float center_x,
                         const float center_y,
                         float out_xy[2])
{
  float gx = 0.0f;
  float gy = 0.0f;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      const float h = sample_height(
          fetch, width, height, tileable, center_x + float(dx), center_y + float(dy));
      gx += float(dx) * float(dy == 0 ? 10 : 3) * h;
      gy += float(dy) * float(dx == 0 ? 10 : 3) * h;
    }
  }
  gx *= (1.0f / 32.0f);
  gy *= (1.0f / 32.0f);
  const float nx = -gx;
  const float ny = -gy;
  const float inv_len = 1.0f / std::sqrt(nx * nx + ny * ny + 1.0f);
  out_xy[0] = nx * inv_len;
  out_xy[1] = ny * inv_len;
}

/** Sobel divergence of the normal XY components, computed from the centered 3x3 normals. */
template<typename FetchFn>
inline float curvature_sobel(const FetchFn &fetch,
                             const int width,
                             const int height,
                             const bool tileable,
                             const int center_x,
                             const int center_y,
                             const float intensity_in)
{
  const float intensity = sanitize_intensity(intensity_in);
  const float cx = float(center_x);
  const float cy = float(center_y);

  float div = 0.0f;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      float n[2];
      normal_xy_at(fetch, width, height, tileable, cx + float(dx), cy + float(dy), n);
      const float sx = float(dx) * float(dy == 0 ? 2 : 1);
      const float sy = float(dy) * float(dx == 0 ? 2 : 1);
      div += sx * n[0] + sy * n[1];
    }
  }
  div *= (1.0f / 8.0f);
  const float out = 0.5f + div * intensity;
  return std::clamp(out, 0.0f, 1.0f);
}

}  // namespace blender::texture_curvature
