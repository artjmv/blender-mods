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
 *   gradient is the central difference of the slope field after a separable 5x5 binomial
 *   low-pass, computed in normalized UV units:
 *       Ss(x, y) = sum_{i=-2..2} sum_{j=-2..2} k_i * k_j * S(x + i, y + j),
 *                  k = (1, 4, 6, 4, 1) / 16
 *       gx = (Ss(x + 1, y) - Ss(x - 1, y)) * 0.5 * W
 *       gy = (Ss(x, y + 1) - Ss(x, y - 1)) * 0.5 * H
 *   which is evaluated directly as the separable 7-tap derivative x 5-tap smooth stencil
 *   (`kSlopeDerivative` and `kSlopeSmooth`) over the extended slope field (clamped or wrapped
 *   according to Tileable). The low-pass removes the staircase of quantized
 *   (for example 8-bit) slope maps so the displacement field is continuous; it has no bias on
 *   linear slopes and keeps the gradient unit "slope units per tile width/height". Non-finite
 *   slope taps count as 0.
 * - The gradient magnitude drives the displacement, not only its direction:
 *       d_uv = clamp(Intensity * kIntensityScale * (gx, gy), -kMaxDisplacementUV, +kMaxDisplacementUV)
 *   per axis (non-finite components -> 0), which corresponds to `d_uv * (W, H)` pixels.
 *   Flat regions of the Slope field therefore stay untouched (zero gradient -> exact
 *   identity), while steep regions deform proportionally to their slope. The Intensity input
 *   is linkable, dimensionless and non-negative; it is measured in milli-tile units of
 *   displacement per unit UV slope (`effective = Intensity * kIntensityScale`, with
 *   kIntensityScale = 0.001) and is clamped to [0, kMaxIntensity]; non-finite or negative
 *   values count as 0.
 * - The node takes `samples` (integer property `samples`, clamped to [kMinSamples,
 *   kMaxSamples], default kDefaultSamples) bilinear samples of the Color input on a one-sided
 *   window starting at the pixel and extending along `d_uv`. For sample index
 *   `k = 0 .. samples-1` the sample position in pixels is
 *       t_k = k / (samples - 1)                    (in [0, 1], t_0 = 0)
 *       p_k = (x, y) + d_uv * (W, H) * t_k
 *   Samples are weighted by a Gaussian falloff
 *       w_k = exp(-0.5 * (t_k / kKernelSigma)^2)
 *   so the current pixel dominates and distant samples contribute progressively less. With
 *   samples == 1 the only sample is the center, making the node an exact identity. A constant
 *   Slope has zero gradient, which also makes the node an exact identity for any Samples,
 *   Intensity and combination mode.
 * - The RGBA samples are combined channel-wise using the mode stored in
 *   #bNode::custom1 (#eTex_SlopeBlurCombine):
 *       Average: Gaussian-weighted mean `(sum_k w_k * tap_k) / (sum_k w_k)`
 *       Maximum: mean over k of `max(center, tap_k)` (unweighted)
 *       Minimum: mean over k of `min(center, tap_k)` (unweighted)
 *   The Maximum/Minimum modes are therefore directional dilation/erosion filters averaged
 *   along the one-sided window instead of hard extrema: they keep the dark/bright side of the
 *   slope without producing single-sample streak artifacts. With samples == 1 all three modes
 *   return the center pixel.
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

/** Scale from the displayed Intensity socket value to UV displacement per unit UV slope.
 * One Intensity unit equals 0.001 of one tile width/height per unit slope. */
constexpr float kIntensityScale = 0.001f;

/** Largest Intensity accepted by CPU and GPU (in displayed milli-tile units). */
constexpr float kMaxIntensity = 1000.0f;

/** Largest displacement per axis, as a fraction of one image tile (UV units). */
constexpr float kMaxDisplacementUV = 1.0f;

/** Default Intensity socket value (20 -> 0.02 tile displacement per unit UV slope). */
constexpr float kDefaultIntensity = 20.0f;

/** Soft UI range of the Intensity socket. */
constexpr float kSoftIntensity = 1000.0f;

/** Standard deviation of the Gaussian sample weights on the one-sided window t in [0, 1]. */
constexpr float kKernelSigma = 0.5f;

/** Sanitize a slope value: non-finite values count as 0 (flat). */
inline float sanitize_slope(const float slope)
{
  return std::isfinite(slope) ? slope : 0.0f;
}

/** Sanitize Intensity: non-finite or negative values become 0 (identity), finite values clamp
 * to [0, kMaxIntensity]. */
inline float clamp_intensity(const float intensity)
{
  if (!std::isfinite(intensity) || !(intensity > 0.0f)) {
    return 0.0f;
  }
  return std::min(intensity, kMaxIntensity);
}

/** Separable 5-tap binomial low-pass applied to the Slope field before differentiation. */
inline constexpr float kSlopeSmooth[5] = {1.0f / 16.0f,
                                          4.0f / 16.0f,
                                          6.0f / 16.0f,
                                          4.0f / 16.0f,
                                          1.0f / 16.0f};

/** 7-tap central-difference derivative of the 5-tap smoothed slope field. Indices map to
 * offsets -3..+3 pixels; the odd kernel has zero bias on linear ramps. */
inline constexpr float kSlopeDerivative[7] = {-1.0f / 32.0f,
                                              -4.0f / 32.0f,
                                              -5.0f / 32.0f,
                                              0.0f,
                                              5.0f / 32.0f,
                                              4.0f / 32.0f,
                                              1.0f / 32.0f};

/** Displacement as a fraction of the image tile (UV units), proportional to the gradient
 * magnitude. Components clamp to +/-kMaxDisplacementUV and non-finite values become 0. */
inline void displacement_uv(const float gx,
                            const float gy,
                            const float intensity,
                            float &dx_uv,
                            float &dy_uv)
{
  const float scale = clamp_intensity(intensity) * kIntensityScale;
  if (!std::isfinite(gx) || !std::isfinite(gy)) {
    dx_uv = 0.0f;
    dy_uv = 0.0f;
    return;
  }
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

/** Position on the one-sided kernel window in [0, 1] (0 = current pixel, 1 = full displacement). */
inline float sample_fraction(const int index, const int samples)
{
  if (samples <= 1) {
    return 0.0f;
  }
  return float(index) / float(samples - 1);
}

/** Gaussian weight of a sample at normalized window position `t`. */
inline float kernel_weight(const float t)
{
  const float x = t / kKernelSigma;
  return std::exp(-0.5f * x * x);
}

/** Combine a sample into an accumulator. Average scales every sample by its Gaussian `weight`;
 * Maximum/Minimum accumulate `max(center, sample)` / `min(center, sample)` with unit weight so
 * the final mean averages the directional extrema along the window. `index` is kept for
 * operation-order parity with the GPU loop. Callers mirror this exact operation in GPU GLSL and
 * the numpy reference. */
inline void combine_accumulate(float accum[4],
                               const float center[4],
                               const float sample[4],
                               const int index,
                               const int combine,
                               const float weight,
                               float &weight_sum)
{
  if (combine == TEX_SB_COMBINE_MAXIMUM) {
    for (int c = 0; c < 4; c++) {
      accum[c] += std::max(center[c], sample[c]);
    }
    weight_sum += 1.0f;
  }
  else if (combine == TEX_SB_COMBINE_MINIMUM) {
    for (int c = 0; c < 4; c++) {
      accum[c] += std::min(center[c], sample[c]);
    }
    weight_sum += 1.0f;
  }
  else {
    for (int c = 0; c < 4; c++) {
      accum[c] += sample[c] * weight;
    }
    weight_sum += weight;
  }
  (void)index;
}

/** Finalize an accumulator produced by `combine_accumulate`; all modes produce an unnormalized
 * mean and divide by `weight_sum`. */
inline void combine_finalize(float accum[4], const float weight_sum, const int /*combine*/)
{
  if (weight_sum > 0.0f) {
    for (int c = 0; c < 4; c++) {
      accum[c] /= weight_sum;
    }
  }
}

}  // namespace blender::texture_slope_blur
