/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Directional Warp image deformation used by the Texture Node Editor
 * (task WRP02).
 *
 * Semantics (identical for CPU, GPU compute and the independent numpy reference):
 *
 * - The Displacement input is a scalar field materialized on the evaluated pixel grid. Each
 *   pixel's scalar value `m` multiplies the Intensity to give the displacement magnitude in
 *   pixels. Non-finite values count as 0.
 * - The Intensity input is linkable and expressed in pixels of displacement per unit of
 *   displacement-map value. It is clamped to +/-kMaxIntensity and non-finite values count as 0.
 * - The Angle input is linkable and stored in Blender angle units (radians internally, shown as
 *   degrees by the UI via `PROP_ANGLE`); it is converted to a direction through `cos`/`sin`:
 *       direction = (cos(angle), sin(angle))
 *   measured counter-clockwise from +X in pixel space (image X to the right, Y up). Non-finite
 *   angles count as 0 (+X).
 * - The Color input is sampled at the displaced pixel position
 *       (x, y) + clamp(Intensity * m * direction, -kMaxDisplacementPixels, +kMaxDisplacementPixels)
 *   with bilinear filtering. Zero Intensity, a flat zero Displacement map or a zero map value
 *   at the pixel keeps the sample on the pixel center: an exact identity.
 * - Borders:
 *   - Tileable wraps the displaced sample with a period of one image width/height (Repeat).
 *   - Otherwise the displaced sample clamps bilinearly to the border pixel centers (Extend);
 *     nothing is zero-padded.
 *
 * Units: all pixel quantities refer to the evaluation resolution supplied by the consumer
 * (Image Output/Viewer), or to the shared 1024x1024 reference grid when no resolution is
 * provided, exactly like COM01-COM04 and WRP01.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "node_texture_blur_math.hh"

namespace blender::texture_directional_warp {

/** Fallback reference grid used by the classic CPU evaluator when the consumer provides no
 * resolution: the same 1024x1024 grid as COM01-COM04 and WRP01. */
constexpr int kReferenceResolution = texture_blur::kReferenceResolution;

/** Largest absolute Intensity accepted by CPU and GPU (pixels per unit map value). */
constexpr float kMaxIntensity = 1024.0f;

/** Largest absolute displacement per axis, in pixels, after multiplying Intensity by the
 * displacement map. Keeps sampling coordinates and integer pixel indices finite. */
constexpr float kMaxDisplacementPixels = 4096.0f;

/** Default Intensity socket value, in pixels per unit map value. */
constexpr float kDefaultIntensity = 8.0f;

/** Soft UI range of the Intensity socket. */
constexpr float kSoftIntensity = 64.0f;

/** Default Angle socket value, in radians (Blender angle units). */
constexpr float kDefaultAngle = 0.0f;

/** Sanitize a displacement map value: non-finite values count as 0 (identity). */
inline float sanitize_map(const float map_value)
{
  return std::isfinite(map_value) ? map_value : 0.0f;
}

/** Sanitize Intensity: non-finite values become 0 (identity), finite values are clamped. */
inline float clamp_intensity(const float intensity)
{
  if (!std::isfinite(intensity)) {
    return 0.0f;
  }
  return std::clamp(intensity, -kMaxIntensity, kMaxIntensity);
}

/** Sanitize an angle in Blender radians: non-finite values become 0 (+X). */
inline float sanitize_angle(const float angle)
{
  return std::isfinite(angle) ? angle : 0.0f;
}

/** Displacement in pixels for a scalar map value, Intensity (pixels per map unit) and Angle
 * (Blender radians). Positive Intensity moves the sample along `(cos(angle), sin(angle))`. */
inline void displacement_pixels(const float map_value,
                                const float intensity,
                                const float angle,
                                float &dx,
                                float &dy)
{
  const float scale = clamp_intensity(intensity);
  const float m = sanitize_map(map_value);
  const float theta = sanitize_angle(angle);
  float magnitude = scale * m;
  if (!std::isfinite(magnitude)) {
    magnitude = 0.0f;
  }
  magnitude = std::clamp(magnitude, -kMaxDisplacementPixels, kMaxDisplacementPixels);
  dx = std::clamp(magnitude * std::cos(theta), -kMaxDisplacementPixels, kMaxDisplacementPixels);
  dy = std::clamp(magnitude * std::sin(theta), -kMaxDisplacementPixels, kMaxDisplacementPixels);
  /* Guard against overflow from extreme finite map values. */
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

}  // namespace blender::texture_directional_warp
