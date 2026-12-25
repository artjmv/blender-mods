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
 *   the central difference converted to height per normalized UV:
 *       gx = (H(x + 1, y) - H(x - 1, y)) * 0.5 * width
 *       gy = (H(x, y + 1) - H(x, y - 1)) * 0.5 * height
 *   so the gradient unit is "height units per full tile" (height per normalized UV) and is
 *   resolution independent. Non-finite height taps count as 0.
 * - The Intensity input is linkable and expressed as a tile fraction of displacement per unit
 *   of height-per-UV gradient. It is clamped to +/-kMaxIntensity and non-finite values count
 *   as 0 (identity). Default and soft range are expressed relative to the 1024 reference grid.
 * - The displacement is computed in UV and clamped to +/-kMaxDisplacement (tile fractions):
 *       (u, v) + clamp(Intensity * (gx, gy), -kMaxDisplacement, +kMaxDisplacement)
 *   and converted to pixels only when sampling the Color input
 *       (x, y) + (dx_uv * width, dy_uv * height)
 *   with bilinear filtering. A constant height has a zero gradient, which makes Warp an exact
 *   identity (the sample stays on the pixel center).
 * - Borders:
 *   - Tileable wraps both the gradient taps and the displaced sample with a period of one image
 *     width/height (Repeat).
 *   - Otherwise gradient taps clamp to the first/last pixel (Extend) and the displaced sample
 *     clamps bilinearly to the border pixel centers; nothing is zero-padded.
 *
 * Units: Intensity and displacement are relative UV (tile fractions), so 1.0 corresponds to a
 * full tile along the axis (1024 pixels on the shared reference grid). The evaluation
 * resolution supplied by the consumer (Image Output/Viewer) is only used to convert height taps
 * to UV gradients and the final UV displacement to pixels; without a resolution the shared
 * 1024x1024 reference grid is used, exactly like COM01-COM04.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "node_texture_blur_math.hh"

namespace blender::texture_warp {

/** Fallback reference grid used by the classic CPU evaluator when the consumer provides no
 * resolution: the same 1024x1024 grid as COM01-COM04. */
constexpr int kReferenceResolution = texture_blur::kReferenceResolution;

/** Largest absolute Intensity accepted by CPU and GPU, as a tile fraction per unit of
 * height-per-UV gradient. */
constexpr float kMaxIntensity = 1.0f;

/** Largest absolute displacement per axis, as a tile fraction (UV), after multiplying
 * Intensity by the height gradient. Converted to pixels only at sampling time. */
constexpr float kMaxDisplacement = 4.0f;

/** Default Intensity socket value: 8 pixels on the 1024 reference grid (8 / 1024 UV). */
constexpr float kDefaultIntensity = 8.0f / float(kReferenceResolution);

/** Soft UI range of the Intensity socket: 64 pixels on the 1024 reference grid. */
constexpr float kSoftIntensity = 64.0f / float(kReferenceResolution);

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

/** Central-difference height gradient in height units per normalized UV (full tile). */
inline void height_gradient(const float h_left,
                            const float h_right,
                            const float h_down,
                            const float h_up,
                            const int width,
                            const int height,
                            float &gx,
                            float &gy)
{
  gx = (sanitize_height(h_right) - sanitize_height(h_left)) * 0.5f * float(width);
  gy = (sanitize_height(h_up) - sanitize_height(h_down)) * 0.5f * float(height);
}

/** Displacement as a tile fraction (UV) for a height-per-UV gradient and Intensity. */
inline void displacement_uv(const float gx,
                            const float gy,
                            const float intensity,
                            float &dx,
                            float &dy)
{
  const float scale = clamp_intensity(intensity);
  dx = std::clamp(scale * gx, -kMaxDisplacement, kMaxDisplacement);
  dy = std::clamp(scale * gy, -kMaxDisplacement, kMaxDisplacement);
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
