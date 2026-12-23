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
 * - The Slope input is a scalar field materialized on the evaluated `W x H` pixel grid. The
 *   node works in normalized texture coordinates `t = (u, v) in [0, 1]^2` (the [-1, 1] texture
 *   domain mapped to [0, 1], one tile wide) so its result is resolution independent. The
 *   gradient is the central difference in normalized UV units:
 *       gx = (S(x + 1, y) - S(x - 1, y)) * 0.5 * W
 *       gy = (S(x, y + 1) - S(x, y - 1)) * 0.5 * H
 *   so the gradient unit is "slope units per tile width/height". Non-finite slope taps count
 *   as 0.
 * - The Intensity input is linkable and dimensionless: it is the fraction of one image tile
 *   of total displacement per unit of normalized slope gradient. It is clamped to
 *   +/-kMaxIntensity and non-finite values count as 0.
 * - The total displacement in UV fraction is
 *       d_uv = clamp(Intensity * (gx, gy), -kMaxDisplacementUV, +kMaxDisplacementUV)
 *   per axis (non-finite components -> 0), which corresponds to `d_uv * (W, H)` pixels.
 * - The node takes `samples` (integer property `samples`, clamped to [kMinSamples,
 *   kMaxSamples], default kDefaultSamples) iterative bilinear samples of the Color input along
 *   `d_uv`. For sample index `k = 0 .. samples-1` the sample position in pixels is
 *       p_k = (x, y) + d_uv * (W, H) * (k / max(samples - 1, 1))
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

/** Largest absolute Intensity accepted by CPU and GPU (dimensionless UV displacement scale). */
constexpr float kMaxIntensity = 16.0f;

/** Largest absolute displacement per axis, as a fraction of one image tile (UV units). */
constexpr float kMaxDisplacementUV = 1.0f;

/** Default Intensity socket value (UV displacement per unit normalized slope gradient). */
constexpr float kDefaultIntensity = 0.05f;

/** Soft UI range of the Intensity socket. */
constexpr float kSoftIntensity = 1.0f;

/** Sanitize a slope value: non-finite values count as 0 (flat). */
inline float sanitize_slope(const float slope)
{
  return std::isfinite(slope) ? slope : 0.0f;
}

/** Sanitize Intensity: non-finite values become 0 (identity), finite values are clamped. */
inline float clamp_intensity(const float intensity)
{
  if (!std::isfinite(intensity)) {
    return 0.0f;
  }
  return std::clamp(intensity, -kMaxIntensity, kMaxIntensity);
}

/** Central-difference slope gradient in normalized UV units for an evaluation grid of
 * `width x height` pixels. Non-finite taps count as 0. */
inline void slope_gradient_uv(const float s_left,
                              const float s_right,
                              const float s_down,
                              const float s_up,
                              const int width,
                              const int height,
                              float &gx,
                              float &gy)
{
  gx = (sanitize_slope(s_right) - sanitize_slope(s_left)) * 0.5f * float(width);
  gy = (sanitize_slope(s_up) - sanitize_slope(s_down)) * 0.5f * float(height);
}

/** Displacement as a fraction of the image tile (UV units) for a normalized gradient and
 * dimensionless Intensity. Components clamp to +/-kMaxDisplacementUV and non-finite values
 * become 0. */
inline void displacement_uv(const float gx,
                            const float gy,
                            const float intensity,
                            float &dx_uv,
                            float &dy_uv)
{
  const float scale = clamp_intensity(intensity);
  dx_uv = std::clamp(scale * gx, -kMaxDisplacementUV, kMaxDisplacementUV);
  dy_uv = std::clamp(scale * gy, -kMaxDisplacementUV, kMaxDisplacementUV);
  if (!std::isfinite(dx_uv)) {
    dx_uv = 0.0f;
  }
  if (!std::isfinite(dy_uv)) {
    dy_uv = 0.0f;
  }
}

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
