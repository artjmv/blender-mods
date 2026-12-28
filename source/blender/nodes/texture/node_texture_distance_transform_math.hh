/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Distance Transform operation used by the Texture Node Editor
 * (DST01).
 *
 * Definition:
 * - Input mask is a scalar field (the red channel for Color/Vector links, matching COM03).
 * - A pixel is a foreground seed when `mask > threshold` (strict comparison).
 * - The output is the exact Euclidean distance, in pixels, from each pixel to the closest
 *   foreground seed. It is computed with the separable exact algorithm: for every row the
 *   horizontal squared distance to the nearest seed is computed (`O(W)`), then the vertical
 *   minimum over rows of `row_sq + dy^2` is taken (`O(H)`). No jump flooding approximation is
 *   used, so the result matches the brute-force Euclidean distance up to float rounding.
 * - When the mask has no foreground seed the distance is the maximum distance of the domain:
 *   `sqrt((W - 1)^2 + (H - 1)^2)` for a clipped domain and `0.5 * sqrt(W^2 + H^2)` for a
 *   periodic (tileable) domain.
 * - Tileable wraps both axes modulo the image size, so distances are toroidal and the domain
 *   maximum is half the diagonal. Non-tileable clips to the image rectangle.
 * - Units: Pixels returns the pixel distance; Normalized divides by the domain maximum described
 *   above (empty mask returns 1, except a 1x1 clipped domain which returns 0).
 * - Signed mode: the output is negative inside the mask (`mask > threshold`) and positive
 *   outside, with magnitude equal to the exact distance to the closest pixel of the opposite
 *   class. A full mask has no background pixel and returns the negative domain maximum; an empty
 *   mask has no foreground pixel and returns the positive domain maximum. Normalized units divide
 *   the signed distance by the same domain maximum, so a full/empty mask returns -1/+1.
 *
 * The GPU implementation mirrors these functions with two compute stages sharing one Global
 * pass: stage 1 writes the horizontal squared distance per pixel into an intermediate scratch
 * texture, stage 2 combines the rows into the final distance. The CPU evaluator runs the same
 * separable algorithm per output pixel.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace blender::texture_distance_transform {

enum class Units : short {
  Pixels = 0,
  Normalized = 1,
};

constexpr int kUnitsBits = 0x3;

inline int unpack_units(const int custom1)
{
  return custom1 & kUnitsBits;
}

inline int pack_properties(const int units)
{
  return units & kUnitsBits;
}

inline int wrap_index(const int index, const int extent)
{
  const int m = index % extent;
  return m < 0 ? m + extent : m;
}

/** Maximum pixel distance of the domain: the largest output of an empty mask. */
inline float max_distance_pixels(const int width, const int height, const bool tileable)
{
  const float w = float(std::max(width, 1));
  const float h = float(std::max(height, 1));
  if (tileable) {
    return 0.5f * std::sqrt(w * w + h * h);
  }
  const float dx = float(std::max(width - 1, 0));
  const float dy = float(std::max(height - 1, 0));
  return std::sqrt(dx * dx + dy * dy);
}

inline float normalize_distance(const float pixels,
                                const int width,
                                const int height,
                                const bool tileable,
                                const int units)
{
  if (units != int(Units::Normalized)) {
    return pixels;
  }
  const float max_dist = max_distance_pixels(width, height, tileable);
  return max_dist > 1e-6f ? pixels / max_dist : 0.0f;
}

/** Selects whether `value` belongs to the seed class: foreground when `seed_foreground` is
 * true, background otherwise. NaN fails the strict foreground comparison and is background. */
inline bool is_seed(const float value, const float threshold, const bool seed_foreground)
{
  return (value > threshold) == seed_foreground;
}

/** Squared horizontal distance from column `x` of row `y` to the nearest seed pixel (foreground
 * when `seed_foreground` is true, background otherwise). Returns +infinity when the row has no
 * seed. `sample_at(px, py)` receives in-domain pixel coordinates. */
template<typename Sample>
float horizontal_distance_sq(const int width,
                             const int x,
                             const int y,
                             const bool tileable,
                             const float threshold,
                             const bool seed_foreground,
                             Sample sample_at)
{
  if (is_seed(sample_at(x, y), threshold, seed_foreground)) {
    return 0.0f;
  }
  if (tileable) {
    const int max_d = width / 2;
    for (int d = 1; d <= max_d; d++) {
      const int xl = wrap_index(x - d, width);
      const int xr = wrap_index(x + d, width);
      if (is_seed(sample_at(xl, y), threshold, seed_foreground) ||
          is_seed(sample_at(xr, y), threshold, seed_foreground))
      {
        return float(d * d);
      }
    }
    return std::numeric_limits<float>::infinity();
  }
  for (int d = 1; d < width; d++) {
    if (x - d >= 0 && is_seed(sample_at(x - d, y), threshold, seed_foreground)) {
      return float(d * d);
    }
    if (x + d < width && is_seed(sample_at(x + d, y), threshold, seed_foreground)) {
      return float(d * d);
    }
    if (x - d < 0 && x + d >= width) {
      break;
    }
  }
  return std::numeric_limits<float>::infinity();
}

/** Exact Euclidean distance in pixels from pixel `(x, y)` to the closest seed pixel
 * (foreground when `seed_foreground` is true, background otherwise). */
template<typename Sample>
float exact_distance_transform_pixels(const int width,
                                      const int height,
                                      const int x,
                                      const int y,
                                      const bool tileable,
                                      const float threshold,
                                      const bool seed_foreground,
                                      Sample sample_at)
{
  if (is_seed(sample_at(x, y), threshold, seed_foreground)) {
    return 0.0f;
  }
  float best = std::numeric_limits<float>::infinity();
  if (tileable) {
    const int max_d = height / 2;
    for (int d = 0; d <= max_d; d++) {
      const float dd = float(d * d);
      if (dd >= best) {
        break;
      }
      const int r0 = wrap_index(y - d, height);
      const float g0 = horizontal_distance_sq(
          width, x, r0, true, threshold, seed_foreground, sample_at);
      if (std::isfinite(g0)) {
        best = std::min(best, g0 + dd);
      }
      if (d > 0) {
        const int r1 = wrap_index(y + d, height);
        if (r1 != r0) {
          const float g1 = horizontal_distance_sq(
            width, x, r1, true, threshold, seed_foreground, sample_at);
          if (std::isfinite(g1)) {
            best = std::min(best, g1 + dd);
          }
        }
      }
    }
  }
  else {
    for (int d = 0; d < height; d++) {
      const float dd = float(d * d);
      if (dd >= best) {
        break;
      }
      if (y - d >= 0) {
        const float g0 = horizontal_distance_sq(
            width, x, y - d, false, threshold, seed_foreground, sample_at);
        if (std::isfinite(g0)) {
          best = std::min(best, g0 + dd);
        }
      }
      if (d > 0 && y + d < height) {
        const float g1 = horizontal_distance_sq(
            width, x, y + d, false, threshold, seed_foreground, sample_at);
        if (std::isfinite(g1)) {
          best = std::min(best, g1 + dd);
        }
      }
      if (y - d < 0 && y + d >= height) {
        break;
      }
    }
  }
  if (!std::isfinite(best)) {
    return max_distance_pixels(width, height, tileable);
  }
  return std::sqrt(best);
}

/** Exact signed Euclidean distance in pixels from pixel `(x, y)`: negative inside the mask
 * (`mask > threshold`), positive outside, with magnitude equal to the distance to the closest
 * pixel of the opposite class. Falls back to the signed domain maximum when the opposite class
 * does not exist anywhere in the domain. */
template<typename Sample>
float exact_signed_distance_transform_pixels(const int width,
                                             const int height,
                                             const int x,
                                             const int y,
                                             const bool tileable,
                                             const float threshold,
                                             Sample sample_at)
{
  const bool inside = sample_at(x, y) > threshold;
  const float pixels = exact_distance_transform_pixels(
      width, height, x, y, tileable, threshold, !inside, sample_at);
  return inside ? -pixels : pixels;
}

/** Visit each offset once, stopping when the next square cannot improve the result. */
template<typename Sample>
float exact_distance_to_different_pixels(const int width,
                                        const int height,
                                        const int x,
                                        const int y,
                                        const bool tileable,
                                        const float threshold,
                                        Sample sample_at,
                                        const float limit = 0.0f)
{
  if (width <= 0 || height <= 0) {
    return 0.0f;
  }
  const float center = sample_at(x, y);
  const int xmin = tileable ? -(width / 2) : -x;
  const int xmax = tileable ? (width - 1) / 2 : width - 1 - x;
  const int ymin = tileable ? -(height / 2) : -y;
  const int ymax = tileable ? (height - 1) / 2 : height - 1 - y;
  const int rings = std::max({-xmin, xmax, -ymin, ymax});
  float best = limit > 0.0f ? limit * limit : std::numeric_limits<float>::infinity();
  auto probe = [&](const int dx, const int dy) {
    const float d2 = float(dx) * dx + float(dy) * dy;
    if (d2 >= best) {
      return;
    }
    const int px = tileable ? wrap_index(x + dx, width) : x + dx;
    const int py = tileable ? wrap_index(y + dy, height) : y + dy;
    if (std::abs(sample_at(px, py) - center) > threshold) {
      best = d2;
    }
  };
  for (int r = 1; r <= rings && float(r) * r < best; r++) {
    for (const int side : {-r, r}) {
      if (side >= ymin && side <= ymax) {
        for (int dx = std::max(-r, xmin); dx <= std::min(r, xmax); dx++) {
          probe(dx, side);
        }
      }
      if (side >= xmin && side <= xmax) {
        for (int dy = std::max(1 - r, ymin); dy <= std::min(r - 1, ymax); dy++) {
          probe(side, dy);
        }
      }
    }
  }
  return std::isfinite(best) ? std::sqrt(best) : max_distance_pixels(width, height, tileable);
}

}  // namespace blender::texture_distance_transform
