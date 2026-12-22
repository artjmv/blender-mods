/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Multi Directional Warp image deformation used by the Texture Node
 * Editor (task WRP03). The node reuses the exact Directional Warp (WRP02) math
 * (`node_texture_directional_warp_math.hh`) once per direction and combines the resulting
 * samples.
 *
 * Semantics (identical for CPU, GPU compute and the independent numpy reference):
 *
 * - The node evaluates `N` directions (integer property `directions`, clamped to
 *   [kMinDirections, kMaxDirections], default kDefaultDirections). For direction index
 *   `k = 0 .. N-1` the angle is
 *       theta_k = sanitize(Angle) + 2*pi*k / N
 *   in Blender angle units (radians), measured counter-clockwise from +X in pixel space.
 * - For each direction `k` the sample is computed with the Directional Warp math:
 *       mag_k  = clamp(clamp(Intensity, -1024, 1024) * sanitize(Displacement), -4096, 4096)
 *       disp_k = clamp(mag_k * (cos(theta_k), sin(theta_k)), -4096, 4096)
 *       tap_k  = bilinear_sample(Color, (x, y) + disp_k)
 *   with the same border rule per direction: Tileable wraps the taps with a period of one image
 *   width/height (Repeat); otherwise taps clamp to the border pixel centers (Extend).
 * - The N RGBA samples are combined channel-wise with the combination mode stored in
 *   #bNode::custom1 (`eTex_MultiDirectionalWarpCombine`):
 *       Average: arithmetic mean `(sum_k tap_k) / N`
 *       Maximum: per-channel maximum over k
 *       Minimum: per-channel minimum over k
 * - Identity: when Intensity is 0, Displacement is 0 (or non-finite -> 0) or the map value at
 *   the pixel is 0, every displacement is exactly zero and the Color input passes through
 *   unchanged for any N and any combination mode.
 * - Equivalence with WRP02: with `N == 1` the single angle is `sanitize(Angle)` (adding
 *   `2*pi*0/1 = 0`), and Average/Maximum/Minimum of one sample all return that sample, so the
 *   output is exactly the WRP02 Directional Warp output for the same inputs, Angle and
 *   `tileable` flag.
 *
 * Storage layout:
 * - `custom1`: combination enum (#eTex_MultiDirectionalWarpCombine, low integer value).
 * - `custom2`: bit 0 #TEX_TILE_ON; bits [4..11] hold the direction count (0 means default).
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "node_texture_directional_warp_math.hh"

namespace blender::texture_multi_directional_warp {

using namespace texture_directional_warp;

/** Smallest accepted number of directions. */
constexpr int kMinDirections = 1;

/** Largest accepted number of directions. */
constexpr int kMaxDirections = 16;

/** Default number of directions (identity to WRP02 only at 1; 4 gives a symmetric 4-way blur
 * around the base Angle). */
constexpr int kDefaultDirections = 4;

/** Default combination mode. */
constexpr int kDefaultCombine = TEX_MDW_COMBINE_AVERAGE;

/** Bit offset of the packed direction count inside #bNode::custom2 (bits 0..2 are tile flags). */
constexpr int kDirectionsShift = 4;
constexpr int kDirectionsMask = 0xFF;

/** Clamp a raw direction count to the supported range. */
inline int clamp_directions(const int directions)
{
  return std::clamp(directions, kMinDirections, kMaxDirections);
}

/** Read the direction count from `bNode::custom2`. A packed zero (freshly zeroed custom2 or an
 * old file) resolves to kDefaultDirections. */
inline int directions_from_custom2(const int custom2)
{
  const int packed = (custom2 >> kDirectionsShift) & kDirectionsMask;
  return clamp_directions(packed == 0 ? kDefaultDirections : packed);
}

/** Write the direction count into `custom2`, preserving all other bits. */
inline int pack_directions(const int custom2, const int directions)
{
  const int clamped = clamp_directions(directions);
  return (custom2 & ~(kDirectionsMask << kDirectionsShift)) | (clamped << kDirectionsShift);
}

/** Read the combination mode from `bNode::custom1`, clamping unknown values to Average. */
inline int combine_from_custom1(const int custom1)
{
  if (custom1 == TEX_MDW_COMBINE_MAXIMUM || custom1 == TEX_MDW_COMBINE_MINIMUM) {
    return custom1;
  }
  return TEX_MDW_COMBINE_AVERAGE;
}

/** Read the direction count stored in a node; accepts null for defensive codegen paths. */
inline int directions_from_node(const bNode *node)
{
  return node == nullptr ? kDefaultDirections : directions_from_custom2(int(node->custom2));
}

/** Read the combination mode stored in a node. */
inline int combine_from_node(const bNode *node)
{
  return node == nullptr ? kDefaultCombine : combine_from_custom1(int(node->custom1));
}

/** Angle of direction `index` out of `count`, in Blender radians. The base angle is sanitized
 * (non-finite -> 0) and direction 0 keeps the exact base angle when index == 0. */
inline float direction_angle(const float base_angle, const int index, const int count)
{
  const float base = sanitize_angle(base_angle);
  if (index == 0) {
    return base;
  }
  const float step = 6.283185307179586476925286766559f * float(index) / float(count);
  return base + step;
}

/** Combine a single directional sample into an accumulator. The caller initializes the
 * accumulator with zeros and, after the loop, divides Average by `count`. This exact operation
 * order (k = 0 .. count-1, initialize zero, divide Average at the end) is mirrored by the GPU
 * GLSL code generator and the numpy reference. */
inline void combine_accumulate(float accum[4],
                               const float sample[4],
                               const int index,
                               const int combine)
{
  if (combine == TEX_MDW_COMBINE_MAXIMUM) {
    for (int c = 0; c < 4; c++) {
      accum[c] = (index == 0) ? sample[c] : std::max(accum[c], sample[c]);
    }
  }
  else if (combine == TEX_MDW_COMBINE_MINIMUM) {
    for (int c = 0; c < 4; c++) {
      accum[c] = (index == 0) ? sample[c] : std::min(accum[c], sample[c]);
    }
  }
  else {
    for (int c = 0; c < 4; c++) {
      accum[c] += sample[c];
    }
  }
}

/** Finalize an accumulator produced by `combine_accumulate` for `count` directions. */
inline void combine_finalize(float accum[4], const int count, const int combine)
{
  if (combine == TEX_MDW_COMBINE_AVERAGE) {
    const float n = float(count);
    for (int c = 0; c < 4; c++) {
      accum[c] /= n;
    }
  }
}

}  // namespace blender::texture_multi_directional_warp
