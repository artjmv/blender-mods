/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR05 · Normal Combine shared math (Texture Editor).
 *
 * Keep this arithmetic identical in node_texture_normal_combine.cc, the GLSL emitted by
 * node_texture_gpu.cc and the Cycles lowering in intern/cycles/blender/shader.cpp.
 *
 * Sockets: Normal A (RGBA), Normal B (RGBA), Strength (float) -> Normal (RGBA).
 * `bNode.custom2` stores the Normal Format bits of Normal A (bit 0), Normal B (bit 1) and
 * Normal output (bit 2); set means DirectX (-Y), clear means OpenGL (+Y). Inputs are decoded to
 * the common OpenGL signed convention, normalized, combined through their partial-derivative
 * slopes, renormalized and encoded once with the output convention.
 */

#pragma once

#include <cmath>

namespace blender {
namespace texture_normal_combine {

enum eNormalCombineFormatBit {
  NORMAL_COMBINE_FORMAT_A_BIT = 1 << 0,
  NORMAL_COMBINE_FORMAT_B_BIT = 1 << 1,
  NORMAL_COMBINE_FORMAT_OUTPUT_BIT = 1 << 2,
};

constexpr float kNormalCombineEpsilonSq = 1e-12f;
constexpr float kNormalCombineMinZ = 1e-4f;

inline bool normal_format_is_directx(const int custom2, const int bit)
{
  return (custom2 & bit) != 0;
}

/* Decode RGB (0..1, linear) to a signed tangent-space vector in the common OpenGL convention:
 * DirectX inputs have their Y component negated, then the vector is safely normalized. A
 * degenerate vector falls back to (0, 0, 1) without producing NaN. */
inline void decode_normal_safe(float r[3], const float rgb[3], const bool directx)
{
  const float sx = rgb[0] * 2.0f - 1.0f;
  const float raw_y = rgb[1] * 2.0f - 1.0f;
  const float sy = directx ? -raw_y : raw_y;
  const float sz = rgb[2] * 2.0f - 1.0f;
  const float len_sq = sx * sx + sy * sy + sz * sz;
  if (len_sq > kNormalCombineEpsilonSq) {
    const float inv_len = 1.0f / std::sqrt(len_sq);
    r[0] = sx * inv_len;
    r[1] = sy * inv_len;
    r[2] = sz * inv_len;
    return;
  }
  r[0] = 0.0f;
  r[1] = 0.0f;
  r[2] = 1.0f;
}

/* Combine two normals already decoded to the common OpenGL signed convention and encode the
 * result once in the requested output convention. DirectX output inverts green once
 * (green' = 1 - green). Alpha is the product of both input alphas. */
inline void combine_normals(float out[4],
                            const float ca[4],
                            const float cb[4],
                            const float strength,
                            const bool directx_a,
                            const bool directx_b,
                            const bool directx_out)
{
  float a[3], b[3];
  decode_normal_safe(a, ca, directx_a);
  decode_normal_safe(b, cb, directx_b);

  const float za = a[2] > kNormalCombineMinZ ? a[2] : kNormalCombineMinZ;
  const float zb = b[2] > kNormalCombineMinZ ? b[2] : kNormalCombineMinZ;
  const float sx = a[0] / za + strength * (b[0] / zb);
  const float sy = a[1] / za + strength * (b[1] / zb);
  const float inv_len = 1.0f / std::sqrt(sx * sx + sy * sy + 1.0f);

  out[0] = sx * inv_len * 0.5f + 0.5f;
  const float green = sy * inv_len * 0.5f + 0.5f;
  out[1] = directx_out ? 1.0f - green : green;
  out[2] = inv_len * 0.5f + 0.5f;
  out[3] = ca[3] * cb[3];
}

}  // namespace texture_normal_combine
}  // namespace blender
