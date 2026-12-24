/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Dirt operation for the Texture Node Editor (task AGE02).
 *
 * Semantics (identical for CPU, GPU compute and the independent numpy reference):
 *
 * - Height input is a scalar height field (red channel for Color/Vector links). Non-finite
 *   values count as 0. Neighbor taps wrap (Repeat) when Tileable and clamp to the border
 *   (Extend) otherwise.
 * - Ambient occlusion (AO): for each pixel the kAoRadius (= 4) pixel disc around it (integer
 *   offsets `dx*dx + dy*dy <= kAoRadius*kAoRadius`, 49 taps including the center) accumulates
 *   `clamp(h_neighbor - h_center, 0, 1)`. AO is that sum divided by 49, in [0, 1]: pixels that
 *   sit below taller neighbors are occluded; a flat or convex height gives AO = 0.
 * - Cavity: COM04 3x3 Soften kernel (binomial [1 2 1] x [1 2 1] / 16) minus the center height,
 *   clamped to [0, 1]: pits and creases darker than their 3x3 surround give a positive cavity.
 * - Noise: deterministic value noise in [0, 1) on an integer `cells x cells` lattice, evaluated
 *   at `u = (x + 0.5) * cells / width`, `v = (y + 0.5) * cells / height`, with smoothstep fade
 *   and lattice indices wrapping modulo `cells`. `cells = clamp(floor(clamp(Scale, -1000, 1000)
 *   + 0.5), 0, kMaxNoiseCells)`; `cells == 0` (Scale <= 0 or non-finite) gives noise 0. The
 *   lattice wraps every `cells` samples in both axes, so the noise is exactly toroidal at any
 *   resolution (Tileable parity).
 * - Occlusion factor: `occ = clamp(0.5 * AO + 0.5 * Cavity, 0, 1)`.
 * - Noise modulation: `raw = occ * (kNoiseBase + kNoiseAmp * Noise)` with kNoiseBase = 0.6 and
 *   kNoiseAmp = 0.8, so noise multiplies the accumulated occlusion by [0.6, 1.4) and never
 *   creates dirt on a flat field (occ = 0 -> raw = 0).
 * - Contrast (clamped to [0, kContrastMax], non-finite -> 1): `v = clamp((raw - 0.5) *
 *   Contrast + 0.5, 0, 1)`. Contrast 1 is the identity; 0 collapses to flat 0.5 (so a non-zero
 *   Amount with Contrast 0 yields the constant `0.5 * Amount` inside the mask).
 * - Amount (clamped to [0, kAmountMax], non-finite -> 0): scales the contrasted result.
 * - Mask input (external mask, clamped to [0, 1], non-finite -> 0): multiplies the result, so
 *   Mask = 0 excludes the pixel; default Mask = 1 keeps everything.
 * - Dirt = `clamp(v * Amount * Mask, 0, 1)`. Amount 0 or Mask 0 yields exactly 0.
 *
 * A pixel in a cavity therefore accumulates strictly more dirt than a flat pixel of the same
 * height, and AO extends the accumulation to the wider 4-pixel neighbourhood.
 *
 * Units: all pixel quantities refer to the evaluation resolution supplied by the consumer
 * (Image Output/Viewer), or to the shared 1024x1024 reference grid when no resolution is
 * provided, exactly like COM01-COM04.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "node_texture_blur_math.hh"

namespace blender::texture_dirt {

/** AO disc radius in pixels (integer offsets within dx^2 + dy^2 <= kAoRadius^2). */
constexpr int kAoRadius = 4;

/** Number of AO taps including the center (center contributes 0 to the occlusion sum). */
constexpr int kAoTaps = 49;

/** Normalized AO divisor. */
constexpr float kAoNorm = 1.0f / float(kAoTaps);

/** Weights of the occluder sum. */
constexpr float kAoWeight = 0.5f;
constexpr float kCavityWeight = 0.5f;

/** Noise multiplier applied to the occlusion factor: kNoiseBase + kNoiseAmp * noise. */
constexpr float kNoiseBase = 0.6f;
constexpr float kNoiseAmp = 0.8f;

/** Socket defaults and bounds. */
constexpr float kDefaultAmount = 1.0f;
constexpr float kDefaultContrast = 1.0f;
constexpr float kDefaultScale = 4.0f;
constexpr float kMaxAmount = 1000.0f;
constexpr float kMaxContrast = 100.0f;
constexpr int kMaxNoiseCells = 256;

/** Finite-value guard shared with the GLSL emission (`abs(v) < 1e38`). */
inline bool is_finite_value(const float v)
{
  return std::isfinite(v) && std::abs(v) < 1.0e38f;
}

inline float sanitize_height(const float v)
{
  return is_finite_value(v) ? v : 0.0f;
}

inline float sanitize_mask(const float v)
{
  return is_finite_value(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
}

inline float sanitize_amount(const float v)
{
  return is_finite_value(v) ? std::clamp(v, 0.0f, kMaxAmount) : 0.0f;
}

inline float sanitize_contrast(const float v)
{
  return is_finite_value(v) ? std::clamp(v, 0.0f, kMaxContrast) : 1.0f;
}

/** Number of noise lattice cells after sanitizing Scale (0 disables the noise). */
inline int noise_cells(const float scale)
{
  if (!is_finite_value(scale)) {
    return 0;
  }
  const float s = std::clamp(scale, -1000.0f, 1000.0f);
  return std::clamp(int(std::floor(s + 0.5f)), 0, kMaxNoiseCells);
}

/** Resolve a tap index on the grid: wrap (Tileable) or clamp to the border. */
inline int resolve_index(const int index, const int extent, const bool tileable)
{
  if (tileable) {
    int m = index % extent;
    if (m < 0) {
      m += extent;
    }
    return m;
  }
  return std::clamp(index, 0, extent - 1);
}

inline int positive_mod(const int index, const int modulus)
{
  const int m = index % modulus;
  return m < 0 ? m + modulus : m;
}

inline uint32_t hash_cell(const int ix, const int iy, const int cells)
{
  uint32_t h = uint32_t(ix) * 374761393u + uint32_t(iy) * 668265263u +
               uint32_t(cells) * 1274126177u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return h;
}

/** Deterministic lattice value in [0, 1). */
inline float hash_value(const int ix, const int iy, const int cells)
{
  return float(hash_cell(ix, iy, cells) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

inline float bl_dirt_fade(const float t)
{
  return t * t * (3.0f - 2.0f * t);
}

inline float mixf(const float a, const float b, const float t)
{
  return a + (b - a) * t;
}

/** Toroidal value noise in [0, 1) at pixel `(px, py)` of a `width x height` grid. */
inline float noise_value(const int width,
                         const int height,
                         const int px,
                         const int py,
                         const int cells)
{
  if (cells <= 0 || width <= 0 || height <= 0) {
    return 0.0f;
  }
  const float u = (float(px) + 0.5f) * float(cells) / float(width);
  const float v = (float(py) + 0.5f) * float(cells) / float(height);
  const float fu = std::floor(u);
  const float fv = std::floor(v);
  const int ix0 = positive_mod(int(fu), cells);
  const int iy0 = positive_mod(int(fv), cells);
  const int ix1 = (ix0 + 1) % cells;
  const int iy1 = (iy0 + 1) % cells;
  const float tx = bl_dirt_fade(u - fu);
  const float ty = bl_dirt_fade(v - fv);
  const float n00 = hash_value(ix0, iy0, cells);
  const float n10 = hash_value(ix1, iy0, cells);
  const float n01 = hash_value(ix0, iy1, cells);
  const float n11 = hash_value(ix1, iy1, cells);
  return mixf(mixf(n00, n10, tx), mixf(n01, n11, tx), ty);
}

/** AO and cavity at pixel `(px, py)`. `sample_at(px, py)` is called with in-domain pixel
 * coordinates (out-of-domain taps are resolved here according to `tileable`). */
template<typename Sample>
inline void occlusion_at(const int width,
                         const int height,
                         const int px,
                         const int py,
                         const bool tileable,
                         Sample sample_at,
                         float &r_ao,
                         float &r_cavity)
{
  auto h_at = [&](const int x, const int y) -> float {
    return sanitize_height(
        sample_at(resolve_index(x, width, tileable), resolve_index(y, height, tileable)));
  };
  const float hc = h_at(px, py);

  float occ = 0.0f;
  for (int dy = -kAoRadius; dy <= kAoRadius; dy++) {
    for (int dx = -kAoRadius; dx <= kAoRadius; dx++) {
      if (dx * dx + dy * dy > kAoRadius * kAoRadius || (dx == 0 && dy == 0)) {
        continue;
      }
      occ += std::clamp(h_at(px + dx, py + dy) - hc, 0.0f, 1.0f);
    }
  }
  r_ao = std::clamp(occ * kAoNorm, 0.0f, 1.0f);

  /* COM04 Soften kernel: weights (1 + |dx|)*(1 + |dy|) / 16. */
  float soften = 0.0f;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      const float w = float((dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1));
      soften += w * h_at(px + dx, py + dy);
    }
  }
  soften *= 1.0f / 16.0f;
  r_cavity = std::clamp(soften - hc, 0.0f, 1.0f);
}

/** Final Dirt combination from the AO/cavity/noise components and the socket values. */
inline float combine_dirt(const float ao,
                          const float cavity,
                          const float noise,
                          const float amount,
                          const float contrast,
                          const float mask)
{
  const float occ = std::clamp(kAoWeight * ao + kCavityWeight * cavity, 0.0f, 1.0f);
  const float raw = occ * (kNoiseBase + kNoiseAmp * noise);
  float v = (raw - 0.5f) * sanitize_contrast(contrast) + 0.5f;
  v = std::clamp(v, 0.0f, 1.0f);
  v *= sanitize_amount(amount);
  v *= sanitize_mask(mask);
  return std::clamp(v, 0.0f, 1.0f);
}

/** Evaluate Dirt at pixel `(px, py)`. `sample_at(px, py)` returns the raw Height at an
 * in-domain pixel coordinate. */
template<typename Sample>
inline float dirt_value(const int width,
                        const int height,
                        const int px,
                        const int py,
                        const bool tileable,
                        const float amount,
                        const float contrast,
                        const float scale,
                        const float mask,
                        Sample sample_at)
{
  float ao = 0.0f;
  float cavity = 0.0f;
  occlusion_at(width, height, px, py, tileable, sample_at, ao, cavity);
  const float noise = noise_value(width, height, px, py, noise_cells(scale));
  return combine_dirt(ao, cavity, noise, amount, contrast, mask);
}

}  // namespace blender::texture_dirt
