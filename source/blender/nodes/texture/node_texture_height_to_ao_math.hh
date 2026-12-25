/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR03 · Height to AO shared constants and CPU kernel helpers.
 *
 * Occlusion is estimated from the Height field with directional horizon sampling. At each
 * pixel `N` directions evenly spaced around the pixel are marched with `S` radial taps at
 * distances `t_j = Radius * j / S` (`j = 1..S`):
 *
 *   point = center_pixel + direction * t_j * pixels_per_domain_unit
 *   h_tap = bilinear Height sample at point (Repeat when Tileable, Extend otherwise)
 *   dz    = (h_tap - h_center) * HeightDepth - plane(center_pixel -> tap)
 *   tan   = dz / t_j
 *   horizon(direction) = max_j(tan, 0)
 *   occlusion(direction) = sin(max(0, atan(horizon) - Bias))
 *   AO = clamp(1 - Strength * mean(occlusion), 0, 1)
 *
 * Domain and units:
 * - The horizontal domain is always 1 domain unit wide. With Non Square off the domain is the
 *   UV square `[0, 1] x [0, 1]`, so Radius is a fraction of the image width in U and of the
 *   image height in V. With Non Square on the domain is `[0, 1] x [0, H/W]`, so one domain
 *   unit is W pixels on both axes and the sampling disc is isotropic in pixel space
 *   (0.5 Radius on a 1023x577 image covers the same pixel distance in X and Y).
 * - Use World Units reinterprets Radius and Height Depth as meters on a physical domain of
 *   width `kWorldDomainWidth = 1 m` and height `1 m * H/W`. Because the domain width is
 *   defined as 1 m the arithmetic is identical to the normalized mode; the switch only
 *   changes the unit interpretation and the UI hints.
 * - Height Depth is the vertical extent of a full height unit (Height 0..1) in domain units.
 *
 * Auxiliary normals:
 * - The optional Normal input holds an encoded tangent-space normal (`rgb = n * 0.5 + 0.5`)
 *   in OpenGL (+Y) or DirectX (-Y) convention. The decoded normal defines the local surface
 *   plane `z = -(n.x * du + n.y * dv) / n.z` subtracted from `dz`, so a sloped flat plane
 *   that already carries its matching normal map yields AO = 1. The plane offsets are in UV
 *   space, matching the tangent space of the PBR02 Height to Normal node.
 *
 * Quality:
 * - Quality selects the number of directions: 4, 8, 16, 32, 64 or 128 samples.
 * - GPU Optimization halves the radial taps per direction (2 instead of 4 evenly spaced taps)
 *   as a speed/quality trade-off.
 *
 * The GLSL emitter in node_texture_gpu.cc mirrors this kernel operation by operation.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"
#include "DNA_node_types.h"

namespace blender {
namespace texture_height_to_ao {

/** Values stored in `bNode::custom1` bit 0 (Normal Format of the auxiliary Normal input). */
enum eTexHeightToAoFormat : int {
  FORMAT_OPENGL = 0,
  FORMAT_DIRECTX = 1,
};

/** `custom1` bit layout: bit 0 Normal Format, bits 1..3 Quality index (0..5). */
constexpr int QUALITY_SHIFT = 1;
constexpr int QUALITY_MASK = 0x7 << QUALITY_SHIFT;
/** `custom2` bit layout: bit 0 TEX_TILE_ON, bit 1 Non Square, bit 2 GPU Optimization,
 * bit 3 Use World Units. */
constexpr int NON_SQUARE_BIT = 1 << 1;
constexpr int GPU_OPTIMIZATION_BIT = 1 << 2;
constexpr int WORLD_UNITS_BIT = 1 << 3;

constexpr int kQualityCount = 6;
constexpr int kQualityIndexDefault = 1;
constexpr int kQualityIndexMax = kQualityCount - 1;
constexpr int kQualitySamples[kQualityCount] = {4, 8, 16, 32, 64, 128};

constexpr float kDefaultHeight = 0.5f;
constexpr float kDefaultRadius = 1.0f;
constexpr float kMaxRadius = 64.0f;
constexpr float kDefaultStrength = 1.0f;
constexpr float kMaxStrength = 100.0f;
constexpr float kDefaultBiasDeg = 30.0f;
constexpr float kMaxBiasDeg = 89.0f;
constexpr float kDefaultHeightDepth = 0.1f;
constexpr float kMinHeightDepth = 0.0001f;
constexpr float kMaxHeightDepth = 10.0f;
/** Physical width of the horizontal domain in Use World Units mode. */
constexpr float kWorldDomainWidth = 1.0f;

/** Radial taps per direction, normal and GPU Optimization modes. */
constexpr int kRaySteps = 4;
constexpr int kOptimizedRaySteps = 2;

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

inline int node_ray_steps(const bNode *node)
{
  return (node->custom2 & GPU_OPTIMIZATION_BIT) != 0 ? kOptimizedRaySteps : kRaySteps;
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

inline float sanitize_height_depth(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultHeightDepth;
  }
  return std::clamp(value, kMinHeightDepth, kMaxHeightDepth);
}

/** Decode an encoded tangent normal into a unit vector in [-1, 1], z >= 0 kept as stored.
 * Non-finite or zero-length inputs collapse to the flat normal (0, 0, 1). */
inline void decode_normal(const float encoded[4],
                          const bool directx,
                          float &nx,
                          float &ny,
                          float &nz)
{
  float x = encoded[0] * 2.0f - 1.0f;
  float y = encoded[1] * 2.0f - 1.0f;
  float z = encoded[2] * 2.0f - 1.0f;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    nx = 0.0f;
    ny = 0.0f;
    nz = 1.0f;
    return;
  }
  if (directx) {
    y = -y;
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (len < kMinDistance) {
    nx = 0.0f;
    ny = 0.0f;
    nz = 1.0f;
    return;
  }
  nx = x / len;
  ny = y / len;
  nz = z / len;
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

}  // namespace texture_height_to_ao
}  // namespace blender
