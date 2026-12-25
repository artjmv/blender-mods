/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR06 · Normal Intensity shared math (Texture Editor).
 *
 * Keep this arithmetic identical in node_texture_normal_intensity.cc, the GLSL emitted by
 * node_texture_gpu.cc and the Cycles lowering in intern/cycles/blender/shader.cpp.
 *
 * Sockets: Normal (RGBA), Intensity (float) -> Normal (RGBA).
 * `bNode.custom2` stores the Normal Format bits of the Normal input (bit 0) and Normal output
 * (bit 1); set means DirectX (-Y), clear means OpenGL (+Y). The encoded input is decoded once to
 * the common OpenGL signed convention, its XY slope is scaled by Intensity, the vector is
 * normalized safely and the result is encoded once with the output convention.
 */

#pragma once

#include <cmath>

namespace blender {
namespace texture_normal_intensity {

enum eNormalIntensityFormatBit {
  NORMAL_INTENSITY_FORMAT_INPUT_BIT = 1 << 0,
  NORMAL_INTENSITY_FORMAT_OUTPUT_BIT = 1 << 1,
};

constexpr float kNormalIntensityEpsilonSq = 1e-12f;

inline bool normal_format_is_directx(const int custom2, const int bit)
{
  return (custom2 & bit) != 0;
}

/* Normalize a signed vector; a degenerate vector falls back to (0, 0, 1). */
inline void normalize_safe(float r[3], const float v[3])
{
  const float len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (len_sq > kNormalIntensityEpsilonSq) {
    const float inv_len = 1.0f / std::sqrt(len_sq);
    r[0] = v[0] * inv_len;
    r[1] = v[1] * inv_len;
    r[2] = v[2] * inv_len;
    return;
  }
  r[0] = 0.0f;
  r[1] = 0.0f;
  r[2] = 1.0f;
}

/* Decode linear RGB data to a signed vector in the common OpenGL convention, scale its XY slope
 * by intensity, normalize safely and encode once in the requested output convention. Intensity
 * 0 produces the flat normal; 1 preserves a normalized input; >1 increases the slope. Alpha is
 * preserved unchanged. */
inline void intensity_normal(float out[4],
                             const float color[4],
                             const float intensity,
                             const bool directx_in,
                             const bool directx_out)
{
  const float raw[3] = {color[0] * 2.0f - 1.0f,
                        directx_in ? -(color[1] * 2.0f - 1.0f) : (color[1] * 2.0f - 1.0f),
                        color[2] * 2.0f - 1.0f};
  float n[3];
  if (intensity == 0.0f) {
    n[0] = 0.0f;
    n[1] = 0.0f;
    n[2] = 1.0f;
  }
  else {
    const float scaled[3] = {raw[0] * intensity, raw[1] * intensity, raw[2]};
    normalize_safe(n, scaled);
  }
  const float green = n[1] * 0.5f + 0.5f;
  out[0] = n[0] * 0.5f + 0.5f;
  out[1] = directx_out ? 1.0f - green : green;
  out[2] = n[2] * 0.5f + 0.5f;
  out[3] = color[3];
}

}  // namespace texture_normal_intensity
}  // namespace blender
