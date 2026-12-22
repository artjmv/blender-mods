/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Slope Blur image deformation used by the Texture Node Editor
 * (task WRP04).
 *
 * Semantics (identical for CPU, GPU compute and the independent numpy reference):
 *
 * - The Slope input is a scalar field materialized on the evaluated pixel grid. Its gradient is
 *   the central difference in pixel units (same convention as Warp, WRP01):
 *       gx = (S(x + 1, y) - S(x - 1, y)) / 2
 *       gy = (S(x, y + 1) - S(x, y - 1)) / 2
 *   so the gradient unit is "slope units per pixel". Non-finite slope taps count as 0.
 * - The Intensity input is linkable and expressed in pixels of total displacement per unit of
 *   slope gradient. It is clamped to +/-kMaxIntensity and non-finite values count as 0.
 * - The total displacement vector is
 *       d = clamp(Intensity * (gx, gy), -kMaxDisplacementPixels, +kMaxDisplacementPixels)
 *   per axis (non-finite components -> 0).
 * - The node takes `samples` (integer property `samples`, clamped to [kMinSamples,
 *   kMaxSamples], default kDefaultSamples) iterative bilinear samples of the Color input along
 *   `d`. For sample index `k = 0 .. samples-1` the sample position is
 *       p_k = (x, y) + d * (k / max(samples - 1, 1))
 *   so the samples sweep progressively from the pixel center (k = 0, unchanged input) to the
 *   full displacement `d` (k = samples - 1). With samples == 1 the only sample is the center,
 *   making the node an exact identity. A constant Slope has zero gradient, which also makes the
 *   node an exact identity for any Samples, Intensity and combination mode.
 * - The `samples` RGBA samples are combined channel-wise using the mode stored in
 *   #bNode::custom1 (#eTex_SlopeBlurCombine):
 *       Average: arithmetic mean `(sum_k tap_k) / samples`
 *       Maximum: per-channel maximum over k
 *       Minimum: per-channel minimum over k
 * - Borders:
 *   - Tileable wraps both the slope gradient taps and every displaced Color sample with a
 *     period of one image width/height (Repeat).
 *   - Otherwise gradient taps clamp to the first/last pixel (Extend) and every displaced sample
 *     clamps bilinearly to the border pixel centers; nothing is zero-padded.
 *
 * Storage layout:
 * - `custom1`: combination enum (#eTex_SlopeBlurCombine, low integer value).
 * - `custom2`: bit 0 #TEX_TILE_ON; bits [4..11] hold the sample count (0 means default).
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "node_texture_warp_math.hh"

namespace blender::texture_slope_blur {

using namespace texture_warp;

/** Smallest accepted number of iterative samples (one sample sits at the pixel center). */
constexpr int kMinSamples = 1;

/** Largest accepted number of iterative samples. */
constexpr int kMaxSamples = 64;

/** Default number of iterative samples. */
constexpr int kDefaultSamples = 8;

/** Default combination mode. */
constexpr int kDefaultCombine = TEX_SB_COMBINE_AVERAGE;

/** Bit offset of the packed sample count inside #bNode::custom2 (bits 0..2 are tile flags). */
constexpr int kSamplesShift = 4;
constexpr int kSamplesMask = 0xFF;

/** Clamp a raw sample count to the supported range. */
inline int clamp_samples(const int samples)
{
  return std::clamp(samples, kMinSamples, kMaxSamples);
}

/** Read the sample count from `bNode::custom2`. A packed zero (freshly zeroed custom2 or an old
 * file) resolves to kDefaultSamples. */
inline int samples_from_custom2(const int custom2)
{
  const int packed = (custom2 >> kSamplesShift) & kSamplesMask;
  return clamp_samples(packed == 0 ? kDefaultSamples : packed);
}

/** Write the sample count into `custom2`, preserving all other bits. */
inline int pack_samples(const int custom2, const int samples)
{
  const int clamped = clamp_samples(samples);
  return (custom2 & ~(kSamplesMask << kSamplesShift)) | (clamped << kSamplesShift);
}

/** Read the combination mode from `bNode::custom1`, clamping unknown values to Average. */
inline int combine_from_custom1(const int custom1)
{
  if (custom1 == TEX_SB_COMBINE_MAXIMUM || custom1 == TEX_SB_COMBINE_MINIMUM) {
    return custom1;
  }
  return TEX_SB_COMBINE_AVERAGE;
}

/** Read the sample count stored in a node; accepts null for defensive codegen paths. */
inline int samples_from_node(const bNode *node)
{
  return node == nullptr ? kDefaultSamples : samples_from_custom2(int(node->custom2));
}

/** Read the combination mode stored in a node. */
inline int combine_from_node(const bNode *node)
{
  return node == nullptr ? kDefaultCombine : combine_from_custom1(int(node->custom1));
}

/** Fraction of the total displacement used by sample `index` out of `samples`. */
inline float sample_fraction(const int index, const int samples)
{
  if (samples <= 1) {
    return 0.0f;
  }
  return float(index) / float(samples - 1);
}

/** Combine a single sample into an accumulator. The caller initializes the accumulator with
 * zeros and, after the loop, divides Average by `samples`. This exact operation order
 * (k = 0 .. samples-1, initialize zero, divide Average at the end) is mirrored by the GPU GLSL
 * code generator and the numpy reference. */
inline void combine_accumulate(float accum[4],
                               const float sample[4],
                               const int index,
                               const int combine)
{
  if (combine == TEX_SB_COMBINE_MAXIMUM) {
    for (int c = 0; c < 4; c++) {
      accum[c] = (index == 0) ? sample[c] : std::max(accum[c], sample[c]);
    }
  }
  else if (combine == TEX_SB_COMBINE_MINIMUM) {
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

/** Finalize an accumulator produced by `combine_accumulate` for `count` samples. */
inline void combine_finalize(float accum[4], const int count, const int combine)
{
  if (combine == TEX_SB_COMBINE_AVERAGE) {
    const float n = float(count);
    for (int c = 0; c < 4; c++) {
      accum[c] /= n;
    }
  }
}

}  // namespace blender::texture_slope_blur
