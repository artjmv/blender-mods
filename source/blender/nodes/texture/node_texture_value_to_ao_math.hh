/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR03 · Value to AO shared constants and CPU kernel helpers.
 *
 * Horizon-based ambient occlusion of a scalar Value field following the HBAO formulation
 * (Bavoil, Saini & Dimitrov): per pixel a local surface tangent is reconstructed from the
 * central gradient of the height field, `N` directions evenly spaced around the pixel are
 * marched with `S` radial taps at distances `t_j = Radius * j / S` (`j = 1..S`), and each
 * direction integrates the horizon elevation above the local tangent plane:
 *
 *   gx, gy   = central difference of (Value * Depth) in domain units
 *   tangent  = gx * dir_x + gy * dir_y
 *   base     = max(tangent, tan(Bias))
 *   point    = center_pixel + direction * t_j * pixels_per_domain_unit
 *   v_tap    = bilinear Value sample at point (Repeat when Tileable, Extend otherwise)
 *   slope_j  = ((v_tap - v_center) * Depth) / t_j
 *   horizon, r = max over j of (slope_j, t_j), initialized to (base, 0)
 *   occlusion(direction) = max(sin(atan(horizon)) - sin(atan(base)), 0)
 *                          * clamp(1 - r / Radius, 0, 1)
 *   AO = clamp(1 - Strength * mean(occlusion), 0, 1)
 *
 * The horizon starts at the local tangent plane so a planar slope contributes zero
 * self-occlusion; Bias raises the minimum elevation angle that counts as an occluder and the
 * radial weight attenuates contributions from distant samples.
 *
 * Domain and units:
 * - The horizontal domain is always 1 domain unit wide. With Non Square off the domain is the
 *   UV square `[0, 1] x [0, 1]`, so Radius is a fraction of the image width in U and of the
 *   image height in V. With Non Square on the domain is `[0, 1] x [0, H/W]`, so one domain
 *   unit is W pixels on both axes and the sampling disc is isotropic in pixel space.
 * - Use World Units reinterprets Radius and Depth as meters on a physical domain of width
 *   `kWorldDomainWidth = 1 m` and height `1 m * H/W`. Because the domain width is defined as
 *   1 m the arithmetic is identical to the normalized mode; the switch only changes the unit
 *   interpretation and the UI hints.
 * - Depth is the vertical extent of a full Value unit (Value 0..1) in domain units.
 *
 * Quality:
 * - Quality selects the number of directions: 4, 8, 16, 32, 64 or 128 samples.
 * - The radial taps per direction are fixed at `kRaySteps = 8`.
 *
 * The GLSL emitter in node_texture_gpu.cc mirrors this kernel operation by operation.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"
#include "DNA_node_types.h"

namespace blender {
namespace texture_value_to_ao {

/** `custom1` bit layout: bits 0..2 Quality index (0..5). */
constexpr int QUALITY_SHIFT = 0;
constexpr int QUALITY_MASK = 0x7 << QUALITY_SHIFT;
/** `custom2` bit layout: bit 0 TEX_TILE_ON, bit 1 Non Square, bit 3 Use World Units. */
constexpr int NON_SQUARE_BIT = 1 << 1;
constexpr int WORLD_UNITS_BIT = 1 << 3;

constexpr int kQualityCount = 6;
constexpr int kQualityIndexDefault = 2;
constexpr int kQualityIndexMax = kQualityCount - 1;
constexpr int kQualitySamples[kQualityCount] = {4, 8, 16, 32, 64, 128};

constexpr float kDefaultValue = 0.5f;
constexpr float kDefaultRadius = 0.15f;
constexpr float kMaxRadius = 64.0f;
constexpr float kDefaultStrength = 1.0f;
constexpr float kMaxStrength = 100.0f;
constexpr float kDefaultBiasDeg = 0.0f;
constexpr float kMaxBiasDeg = 89.0f;
constexpr float kDefaultDepth = 0.3f;
constexpr float kMinDepth = 0.0001f;
constexpr float kMaxDepth = 10.0f;
/** Physical width of the horizontal domain in Use World Units mode. */
constexpr float kWorldDomainWidth = 1.0f;

/** Radial taps per direction. */
constexpr int kRaySteps = 8;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinDistance = 1.0e-6f;
/** Ignore horizon updates within this slope difference so equal taps keep the nearest distance. */
constexpr float kHorizonEpsilon = 1.0e-5f;

/** Number of directions for a Quality index (clamped to the valid range). */
inline int quality_samples(const int index)
{
  return kQualitySamples[std::clamp(index, 0, kQualityIndexMax)];
}

/** Quality index stored in `custom1` bits 0..2. */
inline int node_quality_index(const bNode *node)
{
  return (int(node->custom1) & QUALITY_MASK) >> QUALITY_SHIFT;
}

inline int node_samples(const bNode *node)
{
  return quality_samples(node_quality_index(node));
}

inline float sanitize_radius(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultRadius;
  }
  return std::clamp(value, 0.0f, kMaxRadius);
}

inline float sanitize_strength(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultStrength;
  }
  return std::clamp(value, 0.0f, kMaxStrength);
}

inline float sanitize_bias_deg(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultBiasDeg;
  }
  return std::clamp(value, 0.0f, kMaxBiasDeg);
}

inline float sanitize_depth(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultDepth;
  }
  return std::clamp(value, kMinDepth, kMaxDepth);
}

/** Sine of the elevation angle with tangent `slope`: `sin(atan(slope))`. */
inline float horizon_sin(const float slope)
{
  return slope / std::sqrt(1.0f + slope * slope);
}

/** Positive horizon elevation above the local support plane `base` (which already contains
 * the surface tangent and the angle Bias). Returns 0 when the horizon does not rise above the
 * support plane. */
inline float horizon_occlusion(const float horizon, const float base)
{
  if (!(horizon > base)) {
    return 0.0f;
  }
  return std::max(horizon_sin(horizon) - horizon_sin(base), 0.0f);
}

/** Linear radial falloff from 1 at the pixel to 0 at the sampling Radius. */
inline float distance_attenuation(const float distance, const float radius)
{
  if (!(radius > kMinDistance)) {
    return 0.0f;
  }
  return std::clamp(1.0f - distance / radius, 0.0f, 1.0f);
}

/** Pixel offset of a tap at domain distance `t` along a unit direction in the AO domain
 * metric. `pixels_x`/`pixels_y` are the pixel resolutions. In Non Square mode one domain unit
 * is `width` pixels on both axes; otherwise it is the UV square (`width` in U, `height` in V).
 */
inline void tap_pixel_offset(const float dir_x,
                             const float dir_y,
                             const float t,
                             const float pixels_x,
                             const float pixels_y,
                             const bool non_square,
                             float &off_x,
                             float &off_y)
{
  off_x = dir_x * t * pixels_x;
  off_y = dir_y * t * (non_square ? pixels_x : pixels_y);
}

}  // namespace texture_value_to_ao
}  // namespace blender
