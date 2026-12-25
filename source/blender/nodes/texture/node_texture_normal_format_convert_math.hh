/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR08 · Normal Format Convert shared math (Texture Editor).
 *
 * Keep this arithmetic identical in node_texture_normal_format_convert.cc, the GLSL emitted by
 * node_texture_gpu.cc and the Cycles lowering in intern/cycles/blender/shader.cpp.
 *
 * Sockets: Normal (RGBA linear data) -> Normal (RGBA linear data).
 * `bNode.custom2` stores the Source Normal Format in bit 0 and the Target Normal Format in bit 1;
 * set means DirectX (-Y), clear means OpenGL (+Y).
 *
 * OpenGL (+Y) and DirectX (-Y) differ only in the sign of the signed green (Y) component:
 *   G' = 1 - G   (equivalently Y' = -Y when decoding to signed vectors).
 * Red, blue and alpha are stored data and are never touched, so no color-space conversion is
 * applied. When Source and Target match the input is copied unchanged (exact identity, including
 * alpha and transparent pixels).
 */

#pragma once

namespace blender {
namespace texture_normal_format_convert {

enum eNormalFormatConvertBit {
  NORMAL_FORMAT_CONVERT_SOURCE_BIT = 1 << 0,
  NORMAL_FORMAT_CONVERT_TARGET_BIT = 1 << 1,
};

inline bool normal_format_is_directx(const int custom2, const int bit)
{
  return (custom2 & bit) != 0;
}

/* Convert encoded linear RGBA normal data from the source convention to the target convention.
 * Matching conventions return the input unchanged; otherwise only the green channel is
 * inverted (G' = 1 - G), preserving R, B and alpha. */
inline void convert_normal_format(float out[4],
                                  const float color[4],
                                  const bool directx_source,
                                  const bool directx_target)
{
  out[0] = color[0];
  out[1] = (directx_source != directx_target) ? (1.0f - color[1]) : color[1];
  out[2] = color[2];
  out[3] = color[3];
}

}  // namespace texture_normal_format_convert
}  // namespace blender
