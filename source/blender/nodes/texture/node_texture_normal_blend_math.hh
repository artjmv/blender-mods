/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR04 · Normal Blend shared math (Texture Editor).
 *
 * Keep this arithmetic identical in node_texture_normal_blend.cc, the GLSL emitted by
 * node_texture_gpu.cc and the Cycles lowering in intern/cycles/blender/shader.cpp.
 *
 * Sockets: Normal A (RGBA), Normal B (RGBA), Factor (float), Mask (float) -> Normal (RGBA).
 * `bNode.custom1` stores eNormalBlendMode. `bNode.custom2` stores the Normal Format bits of
 * Normal A (bit 0), Normal B (bit 1) and Normal output (bit 2); set means DirectX (-Y), clear
 * means OpenGL (+Y). Inputs are decoded to the common OpenGL signed convention, normalized,
 * blended, normalized again and encoded once with the output convention.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender {
namespace texture_normal_blend {

enum eNormalBlendMode {
  NORMAL_BLEND_WHITEOUT = 0,
  NORMAL_BLEND_REORIENTED = 1,
  NORMAL_BLEND_UDN = 2,
  NORMAL_BLEND_MIX = 3,
  NORMAL_BLEND_MODE_MAX = 4,
};

enum eNormalBlendFormatBit {
  NORMAL_FORMAT_A_BIT = 1 << 0,
  NORMAL_FORMAT_B_BIT = 1 << 1,
  NORMAL_FORMAT_OUTPUT_BIT = 1 << 2,
};

constexpr float kNormalBlendEpsilonSq = 1e-12f;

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
  if (len_sq > kNormalBlendEpsilonSq) {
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

/* Safe normalization for a signed vector in the common convention. */
inline void normalize_normal_safe(float r[3], const float v[3])
{
  const float len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (len_sq > kNormalBlendEpsilonSq) {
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

inline void blend_normals(float r[3], const float a[3], const float b[3], const int mode)
{
  switch (mode) {
    case NORMAL_BLEND_REORIENTED: {
      /* Reoriented Normal Mapping (Barré-Brisebois & Hill):
       *   t = a + (0, 0, 1); u = b * (-1, -1, 1);
       *   r = normalize(t * dot(t, u) - u * t.z) */
      const float t[3] = {a[0], a[1], a[2] + 1.0f};
      const float u[3] = {-b[0], -b[1], b[2]};
      const float d = t[0] * u[0] + t[1] * u[1] + t[2] * u[2];
      const float blended[3] = {
          t[0] * d - u[0] * t[2], t[1] * d - u[1] * t[2], t[2] * d - u[2] * t[2]};
      normalize_normal_safe(r, blended);
      break;
    }
    case NORMAL_BLEND_UDN: {
      /* Unified Normal Distribution: add XY and keep the base Z. */
      const float blended[3] = {a[0] + b[0], a[1] + b[1], a[2]};
      normalize_normal_safe(r, blended);
      break;
    }
    case NORMAL_BLEND_WHITEOUT:
    default: {
      /* Whiteout: sum XY and multiply Z. */
      const float blended[3] = {a[0] + b[0], a[1] + b[1], a[2] * b[2]};
      normalize_normal_safe(r, blended);
      break;
    }
  }
}

/* Encode a signed normal in the common OpenGL convention to linear RGB using the requested
 * output convention. DirectX inverts the green channel once (green' = 1 - green). */
inline void encode_normal(float out[4],
                          const float n[3],
                          const bool directx,
                          const float alpha)
{
  out[0] = n[0] * 0.5f + 0.5f;
  const float green = n[1] * 0.5f + 0.5f;
  out[1] = directx ? 1.0f - green : green;
  out[2] = n[2] * 0.5f + 0.5f;
  out[3] = alpha;
}

}  // namespace texture_normal_blend
}  // namespace blender
