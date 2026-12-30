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
                             Sample sample_at,
                             int *nearest_x = nullptr)
{
  if (is_seed(sample_at(x, y), threshold, seed_foreground)) {
    if (nearest_x) {
      *nearest_x = x;
    }
    return 0.0f;
  }
  if (tileable) {
    const int max_d = width / 2;
    for (int d = 1; d <= max_d; d++) {
      const int xl = wrap_index(x - d, width);
      const int xr = wrap_index(x + d, width);
      const bool left = is_seed(sample_at(xl, y), threshold, seed_foreground);
      if (left || is_seed(sample_at(xr, y), threshold, seed_foreground)) {
        if (nearest_x) {
          *nearest_x = left ? xl : xr;
        }
        return float(d * d);
      }
    }
    return std::numeric_limits<float>::infinity();
  }
  for (int d = 1; d < width; d++) {
    if (x - d >= 0 && is_seed(sample_at(x - d, y), threshold, seed_foreground)) {
      if (nearest_x) {
        *nearest_x = x - d;
      }
      return float(d * d);
    }
    if (x + d < width && is_seed(sample_at(x + d, y), threshold, seed_foreground)) {
      if (nearest_x) {
        *nearest_x = x + d;
      }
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
                                      Sample sample_at,
                                      int *nearest_seed = nullptr)
{
  if (is_seed(sample_at(x, y), threshold, seed_foreground)) {
    if (nearest_seed) {
      nearest_seed[0] = x;
      nearest_seed[1] = y;
    }
    return 0.0f;
  }
  float best = std::numeric_limits<float>::infinity();
  const auto consider_row = [&](const int row, const float dy_sq) {
    int seed_x = 0;
    const float dx_sq = horizontal_distance_sq(
        width, x, row, tileable, threshold, seed_foreground, sample_at, &seed_x);
    if (dx_sq + dy_sq < best) {
      best = dx_sq + dy_sq;
      if (nearest_seed) {
        nearest_seed[0] = seed_x;
        nearest_seed[1] = row;
      }
    }
  };
  const int max_d = tileable ? height / 2 : height - 1;
  for (int d = 0; d <= max_d; d++) {
    const float dy_sq = float(d * d);
    if (dy_sq >= best) {
      break;
    }
    const int above = tileable ? wrap_index(y - d, height) : y - d;
    const int below = tileable ? wrap_index(y + d, height) : y + d;
    if (above >= 0) {
      consider_row(above, dy_sq);
    }
    if (d > 0 && below < height && below != above) {
      consider_row(below, dy_sq);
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
