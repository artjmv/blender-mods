/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared Flood Fill to Random Color definitions for the Texture Node Editor (task REG02).
 *
 * Semantics:
 * - Connected regions come from the REG01 Flood Fill labelling (`Mask > Threshold`, connectivity
 *   4/8, optional toroidal Tileable; label `root + 1`, 0 for background).
 * - Foreground pixels receive a deterministic RGB color derived only from the region label and
 *   the Seed; background pixels keep the Background input value.
 * - The label-to-color hash reuses the exact float32 integer arithmetic of
 *   `node_texture_random_transform_math.hh` (modulus 2048, all intermediates < 2^24), so the CPU
 *   evaluator, the GPU GLSL emitter and the NumPy reference agree bit for bit.
 * - Seed is quantized with `floor(seed)`; non-finite seeds and seeds with `|seed| > 1e6` map to
 *   0 so that the hash arithmetic stays in the exact integer range.
 */

#pragma once

#include <cmath>

#include "node_texture_flood_fill_math.hh"
#include "node_texture_random_transform_math.hh"

namespace blender::texture_flood_fill_random_color {

using texture_flood_fill::Connectivity;

/** Seeds outside this bound (or non-finite) are treated as 0. */
constexpr float SEED_LIMIT = 1000000.0f;

/** Integer seed used by the hash: floor(seed) inside the supported range, otherwise 0. */
inline float sanitized_seed(const float seed)
{
  if (!(seed == seed) || std::fabs(seed) > SEED_LIMIT) {
    return 0.0f;
  }
  return std::floor(seed);
}

/** One color channel in [0, 1) for a region label split into low/high 11-bit halves.
 * Channel-specific odd/even coefficients make the (lo, hi) -> (R, G) map a bijection modulo
 * 2048 for a fixed seed, so labels below 2^22 receive pairwise distinct RGB colors; the odd
 * LCG rounds keep the value sequence well mixed. Every intermediate stays below 2^24 so the
 * CPU evaluator, GLSL emitter and Python reference agree bit-exactly. */
inline float color_channel(const float lo, const float hi, const float hs, const float offset,
                           const float coeff_a, const float coeff_b)
{
  using texture_random_transform::hash_mod;
  float h = hash_mod(lo * coeff_a + offset);
  h = hash_mod(h + hi * coeff_b);
  h = hash_mod(h + hs * 2137.0f + 17.0f);
  h = hash_mod(h * 2053.0f + 101.0f);
  h = hash_mod(h * 1031.0f + 389.0f);
  h = hash_mod(h * 2069.0f + 733.0f);
  return h / texture_random_transform::HASH_MOD;
}

/** Deterministic RGB color (alpha 1) for a foreground region label (`label > 0`). */
inline void color_for_label(const float label, const float seed, float rgba[4])
{
  using texture_random_transform::hash_mod;
  const float lo = hash_mod(label);
  const float hi = hash_mod(std::floor(label / 2048.0f));
  const float hs = hash_mod(sanitized_seed(seed));
  rgba[0] = color_channel(lo, hi, hs, 101.0f, 1733.0f, 4051.0f);
  rgba[1] = color_channel(lo, hi, hs, 2029.0f, 1734.0f, 4053.0f);
  rgba[2] = color_channel(lo, hi, hs, 3001.0f, 1735.0f, 4055.0f);
  rgba[3] = 1.0f;
}

}  // namespace blender::texture_flood_fill_random_color
