/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR10 · Normal to AO shared constants and CPU kernel helpers.
 *
 * Occlusion is estimated from a tangent-space Normal map by integrating its surface height
 * along each horizon direction. Height 0 is the center pixel; the center gradient is the
 * initial slope of the integral, so the profile is the real elevation profile of the surface
 * around the pixel, not a deviation from the tangent plane. At each pixel `N` directions
 * evenly spaced around the pixel are marched with `S` radial taps at distances
 * `t_j = Radius * (j / S)^2` (`j = 1..S`):
 *
 *   point = center_pixel + direction * t_j * pixels_per_domain_unit
 *   gradient g = (-n.x / n.z, -n.y / n.z) decoded from the bilinear Normal sample
 *   slope(t) = g(t) . direction
 *   h(t_j) = trapezoid integral of slope(t) from 0 to t_j, starting at slope(0) = g_center . dir
 *   tan = h(t_j) / t_j
 *   horizon(direction) = max_j(tan, 0)
 *   occlusion(direction) = sin(max(0, atan(horizon) - Bias))
 *   AO = clamp(1 - Strength * mean(occlusion), 0, 1)
 *
 * A flat, untilted plane has zero slope in every direction and yields AO = 1. A uniformly
 * tilted plane occludes rays sent uphill: its horizon is the plane slope itself, and `Bias`
 * is the angle below which slopes are ignored.
 *
 * Domain and units:
 * - The horizontal domain is always 1 domain unit wide. With Non Square off the domain is the
 *   UV square `[0, 1] x [0, 1]`, so Radius is a fraction of the image width in U and of the
 *   image height in V. With Non Square on the domain is `[0, 1] x [0, H/W]`, so one domain
 *   unit is W pixels on both axes and the sampling disc is isotropic in pixel space.
 * - The slope is dimensionless (height per domain unit), so the integrated elevations and the
 *   horizon tangents are dimensionless; there is no Depth or World Units property.
 *
 * Quality:
 * - Quality selects the number of directions: 4, 8, 16, 32, 64 or 128 samples.
 * - The radial taps per direction are fixed at `kRaySteps = 8` at `t_j = Radius * (j/8)^2`.
 *   The quadratic spacing puts the first tap at `Radius / 64` and clusters the remaining taps
 *   near the center, so a cavity thinner than the radius still occludes its own center line
 *   instead of leaving a bright seam where the AO should be strongest.
 *
 * Defaults are tuned against a stone normal map and its reference horizon AO: Radius 0.03
 * (3% of the domain width), Strength 2, Bias 0 degrees, Quality 16 directions. A 30 degree
 * bias, a domain-wide radius or linear radial taps hide most creases and leave bright center
 * lines in narrow cavities.
 *
 * The GLSL emitter in node_texture_gpu.cc mirrors this kernel operation by operation.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"
#include "DNA_node_types.h"

namespace blender {
namespace texture_normal_to_ao {

/** Values stored in `bNode::custom1` bit 0 (Normal Format of the Normal input). */
enum eTexNormalToAoFormat : int {
  FORMAT_OPENGL = 0,
  FORMAT_DIRECTX = 1,
};

/** `custom1` bit layout: bit 0 Normal Format, bits 1..3 Quality index (0..5). */
constexpr int QUALITY_SHIFT = 1;
constexpr int QUALITY_MASK = 0x7 << QUALITY_SHIFT;
/** `custom2` bit layout: bit 0 TEX_TILE_ON, bit 1 Non Square. */
constexpr int NON_SQUARE_BIT = 1 << 1;

constexpr int kQualityCount = 6;
constexpr int kQualityIndexDefault = 2;
constexpr int kQualityIndexMax = kQualityCount - 1;
constexpr int kQualitySamples[kQualityCount] = {4, 8, 16, 32, 64, 128};

constexpr float kDefaultNormalChannel = 0.5f;
constexpr float kDefaultNormalZ = 1.0f;
constexpr float kDefaultRadius = 0.03f;
constexpr float kMaxRadius = 64.0f;
constexpr float kDefaultStrength = 2.0f;
constexpr float kMaxStrength = 100.0f;
constexpr float kDefaultBiasDeg = 0.0f;
constexpr float kMaxBiasDeg = 89.0f;

/** Radial taps per direction, quadratically spaced toward the center. */
constexpr int kRaySteps = 8;

/** Normalized radial distance of tap `step` (1..kRaySteps) in `[0, radius]`. */
inline float ray_distance(const float radius, const int step)
{
  const float u = float(step) / float(kRaySteps);
  return radius * u * u;
}

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinDistance = 1.0e-6f;
constexpr float kMinNormalZ = 1.0e-4f;

/** Number of directions for a Quality index (clamped to the valid range). */
inline int quality_samples(const int index)
{
  return kQualitySamples[std::clamp(index, 0, kQualityIndexMax)];
}

/** Quality index stored in `custom1` bits 1..3. */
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

/** Decode an encoded tangent normal (`rgb = n * 0.5 + 0.5`) into the surface gradient
 * `g = (dh/du, dh/dv) = (-n.x / n.z, -n.y / n.z)`. The green channel is inverted for DirectX.
 * Non-finite, zero-length or grazing (n.z <= kMinNormalZ) normals collapse to a zero
 * gradient (flat surface). */
inline void decode_normal_gradient(const float encoded[4],
                                   const bool directx,
                                   float &gx,
                                   float &gy)
{
  float x = encoded[0] * 2.0f - 1.0f;
  float y = encoded[1] * 2.0f - 1.0f;
  float z = encoded[2] * 2.0f - 1.0f;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    gx = 0.0f;
    gy = 0.0f;
    return;
  }
  if (directx) {
    y = -y;
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (len < kMinDistance) {
    gx = 0.0f;
    gy = 0.0f;
    return;
  }
  const float nz = z / len;
  if (!(nz > kMinNormalZ)) {
    gx = 0.0f;
    gy = 0.0f;
    return;
  }
  gx = -(x / len) / nz;
  gy = -(y / len) / nz;
}

/** Sine of the occlusion angle for one direction horizon tangent and the tangent of the angle
 * bias. Returns 0 when the horizon does not exceed the bias. */
inline float horizon_occlusion(const float horizon, const float tan_bias)
{
  if (!(horizon > tan_bias)) {
    return 0.0f;
  }
  const float t = (horizon - tan_bias) / (1.0f + horizon * tan_bias);
  if (!(t > 0.0f)) {
    return 0.0f;
  }
  return t / std::sqrt(1.0f + t * t);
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

}  // namespace texture_normal_to_ao
}  // namespace blender
