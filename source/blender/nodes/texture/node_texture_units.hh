/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared relative units of the Texture Node Editor filter nodes (task REL01).
 *
 * The canonical unit of every size socket in a filter node is relative to the evaluated tile:
 * 1.0 spans the full width in X and the full height in Y (UV per axis). Positions and
 * displacements use #uv_to_pixels_x / #uv_to_pixels_y independently per axis; isotropic
 * grid kernels convert their UV radius with the same per-axis mapping and measure distance in
 * normalized coordinates, so a circle in UV stays circular on rectangular tiles.
 *
 * CPU consumers that do not provide a resolution (material/render evaluation, legacy callers)
 * keep the 1024x1024 reference grid, matching the historical Blender behavior at that size.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_units {

/** Fallback grid extent used when the consumer does not fill resolution_x / resolution_y. */
constexpr int kFallbackResolution = 1024;

/** Fallback grid extent along one axis. */
inline int extent_or_fallback(const int extent)
{
  return extent > 0 ? extent : kFallbackResolution;
}

/** Clamp a relative size socket to `[0, max_value]`; negative and non-finite values become
 * zero, matching the historical sanitization of the filter sockets. */
inline float relative_size(const float value, const float max_value)
{
  return value >= 0.0f ? std::min(value, max_value) : 0.0f;
}

/** Convert a relative length to pixels along an axis of `extent` cells. */
inline float uv_to_pixels(const float uv, const int extent)
{
  return uv * float(extent_or_fallback(extent));
}

inline float uv_to_pixels_x(const float uv, const int width)
{
  return uv_to_pixels(uv, width);
}

inline float uv_to_pixels_y(const float uv, const int height)
{
  return uv_to_pixels(uv, height);
}

/** Convert a pixel length along an axis of `extent` cells to relative units. */
inline float pixels_to_uv(const float pixels, const int extent)
{
  return pixels / float(extent_or_fallback(extent));
}

/** Nearest integer radius in pixels for a non-negative relative length. */
inline int uv_to_radius_pixels(const float uv, const int extent)
{
  return int(std::abs(uv) * float(extent_or_fallback(extent)) + 0.5f);
}

/** Smallest integer pixel bound that covers a non-negative relative length. */
inline int uv_to_covered_pixels(const float uv, const int extent)
{
  return int(std::ceil(std::abs(uv) * float(extent_or_fallback(extent))));
}

/** Squared Euclidean distance between pixel offsets `(i, j)` in UV space. */
inline float offset_distance_sq_uv(const int i, const int j, const int width, const int height)
{
  const float u = float(i) / float(extent_or_fallback(width));
  const float v = float(j) / float(extent_or_fallback(height));
  return u * u + v * v;
}

inline float offset_distance_uv(const int i, const int j, const int width, const int height)
{
  return std::sqrt(offset_distance_sq_uv(i, j, width, height));
}

/** Length of one pixel in UV in the direction of the shorter axis. Used as the one-cell
 * antialiasing ramp of grid kernels that work with normalized distances. */
inline float pixel_size_uv(const int width, const int height)
{
  return 1.0f / float(std::min(extent_or_fallback(width), extent_or_fallback(height)));
}

}  // namespace blender::texture_units
