/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Warp image deformation used by the Texture Node Editor (task WRP01).
 *
 * Semantics (identical for CPU, GPU compute and the independent numpy reference):
 *
 * - The Height input is a scalar field materialized on the evaluated pixel grid. Its gradient is
 *   the central difference in pixel units:
 *       gx = (H(x + 1, y) - H(x - 1, y)) / 2
 *       gy = (H(x, y + 1) - H(x, y - 1)) / 2
 *   so the gradient unit is "height units per pixel". Non-finite height taps count as 0.
 * - The Intensity input is linkable and expressed in pixels of displacement per unit of height
 *   slope ("pixels per height-unit/pixel"). It is clamped to +/-kMaxIntensity and non-finite
 *   values count as 0 (identity).
 * - The Color input is sampled at the displaced pixel position
 *       (x, y) + clamp(Intensity * (gx, gy), -kMaxDisplacementPixels, +kMaxDisplacementPixels)
 *   with bilinear filtering. A constant height has a zero gradient, which makes Warp an exact
 *   identity (the sample stays on the pixel center).
 * - Borders:
 *   - Tileable wraps both the gradient taps and the displaced sample with a period of one image
 *     width/height (Repeat).
 *   - Otherwise gradient taps clamp to the first/last pixel (Extend) and the displaced sample
 *     clamps bilinearly to the border pixel centers; nothing is zero-padded.
 *
 * Units: all pixel quantities refer to the evaluation resolution supplied by the consumer
 * (Image Output/Viewer), or to the shared 1024x1024 reference grid when no resolution is
 * provided, exactly like COM01-COM04.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "node_texture_blur_math.hh"

namespace blender::texture_warp {

/** Fallback reference grid used by the classic CPU evaluator when the consumer provides no
 * resolution: the same 1024x1024 grid as COM01-COM04. */
constexpr int kReferenceResolution = texture_blur::kReferenceResolution;

/** Largest absolute Intensity accepted by CPU and GPU (pixels per unit height slope). */
constexpr float kMaxIntensity = 1024.0f;

/** Largest absolute displacement per axis, in pixels, after multiplying Intensity by the
 * height gradient. Keeps sampling coordinates and integer pixel indices finite. */
constexpr float kMaxDisplacementPixels = 4096.0f;

/** Default Intensity socket value, in pixels per unit height slope. */
constexpr float kDefaultIntensity = 8.0f;

/** Soft UI range of the Intensity socket. */
constexpr float kSoftIntensity = 64.0f;

/** Sanitize a height value: non-finite values count as 0 (flat). */
inline float sanitize_height(const float height)
{
  return std::isfinite(height) ? height : 0.0f;
}

/** Sanitize Intensity: non-finite values become 0 (identity), finite values are clamped. */
inline float clamp_intensity(const float intensity)
{
  if (!std::isfinite(intensity)) {
    return 0.0f;
  }
  return std::clamp(intensity, -kMaxIntensity, kMaxIntensity);
}

/** Central-difference height gradient in height units per pixel. */
inline void height_gradient(const float h_left,
                            const float h_right,
                            const float h_down,
                            const float h_up,
                            float &gx,
                            float &gy)
{
  gx = (sanitize_height(h_right) - sanitize_height(h_left)) * 0.5f;
  gy = (sanitize_height(h_up) - sanitize_height(h_down)) * 0.5f;
}

/** Displacement in pixels for a gradient (height per pixel) and Intensity (pixels per slope). */
inline void displacement_pixels(const float gx,
                                const float gy,
                                const float intensity,
                                float &dx,
                                float &dy)
{
  const float scale = clamp_intensity(intensity);
  dx = std::clamp(scale * gx, -kMaxDisplacementPixels, kMaxDisplacementPixels);
  dy = std::clamp(scale * gy, -kMaxDisplacementPixels, kMaxDisplacementPixels);
  /* Guard against overflow from extreme finite height values. */
  if (!std::isfinite(dx)) {
    dx = 0.0f;
  }
  if (!std::isfinite(dy)) {
    dy = 0.0f;
  }
}

/** Wrap a coordinate into [-1, 1) with a period of two coordinate units (one image tile). */
inline float wrap_domain_coordinate(const float coordinate)
{
  const float r = std::fmod(coordinate + 1.0f, 2.0f);
  return (r < 0.0f ? r + 2.0f : r) - 1.0f;
}

/** Apply the border rule to a displaced coordinate in the [-1, 1] domain. Tileable wraps,
 * otherwise the coordinate clamps to the first/last pixel center of the grid. */
inline float resolve_sample_coordinate(const float coordinate,
                                       const int extent,
                                       const bool tileable)
{
  if (!std::isfinite(coordinate)) {
    return 0.0f;
  }
  if (tileable) {
    return wrap_domain_coordinate(coordinate);
  }
  const float lo = texture_blur::grid_coordinate(0, extent);
  const float hi = texture_blur::grid_coordinate(extent - 1, extent);
  return std::clamp(coordinate, lo, hi);
}

}  // namespace blender::texture_warp
