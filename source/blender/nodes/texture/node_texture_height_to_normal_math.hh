/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR02 · Height to Normal shared constants and CPU kernel.
 *
 * A centered 3x3 Scharr operator samples the height field at a pixel spacing equal to the
 * Spatial Scale (bilinear taps, Repeat when Tileable / Extend otherwise). The gradient is
 * converted to UV slope by multiplying by the nominal pixel resolution, then scaled by
 * Intensity and encoded into a unit tangent normal:
 *
 *   n = normalize(-Intensity * dh/du, -Intensity * dh/dv, 1)
 *   out.rgb = n * 0.5 + 0.5
 *   DirectX (-Y) negates n.y before encoding (green' = 1 - green)
 *
 * The GLSL emitter in node_texture_gpu.cc mirrors this kernel operation by operation.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"

namespace blender {
namespace texture_height_to_normal {

/** Values stored in `bNode::custom1` (enum Normal Format). */
enum eTexHeightToNormalFormat : int {
  FORMAT_OPENGL = 0,
  FORMAT_DIRECTX = 1,
};

/** Bit stored in `bNode::custom2` (Alpha Channel Content). Bit 0 is TEX_TILE_ON. */
constexpr int ALPHA_FORCE_ONE = 1 << 1;

constexpr float kDefaultIntensity = 1.0f;
constexpr float kMaxIntensity = 100.0f;
constexpr float kDefaultSpatialScale = 1.0f;
constexpr float kMinSpatialScale = 0.01f;
constexpr float kMaxSpatialScale = 64.0f;
constexpr float kDefaultHeight = 0.5f;

constexpr float kInvScharrNormalization = 1.0f / 32.0f;

inline float sanitize_intensity(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultIntensity;
  }
  return std::clamp(value, 0.0f, kMaxIntensity);
}

inline float sanitize_spatial_scale(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultSpatialScale;
  }
  return std::clamp(value, kMinSpatialScale, kMaxSpatialScale);
}

/** Encode a unit tangent normal into linear RGBA data. `alpha` is used when not forced to 1. */
inline void encode_normal(const float slope_x,
                          const float slope_y,
                          const float alpha,
                          const bool directx,
                          const bool force_alpha,
                          float out[4])
{
  const float nx = slope_x;
  const float ny = directx ? -slope_y : slope_y;
  const float len = std::sqrt(nx * nx + ny * ny + 1.0f);
  const float inv_len = len > 0.0f ? 1.0f / len : 1.0f;
  const float nx_n = nx * inv_len;
  const float ny_n = ny * inv_len;
  const float nz_n = inv_len;
  out[0] = nx_n * 0.5f + 0.5f;
  out[1] = ny_n * 0.5f + 0.5f;
  out[2] = nz_n * 0.5f + 0.5f;
  out[3] = force_alpha ? 1.0f : alpha;
}

}  // namespace texture_height_to_normal
}  // namespace blender
