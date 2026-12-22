/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared helpers for the Random Transform texture node.
 *
 * The cell hash deliberately uses only small exact integer arithmetic in `float` so the CPU
 * evaluator, the GLSL emitter (`node_texture_gpu.cc`, compute and EEVEE material) and the Cycles
 * math-node lowering (`intern/cycles/blender/shader.cpp`) produce bit-identical cell
 * parameters:
 * - modulus 2048 = 2^11, so `v / 2048` and `2048 * floor(v / 2048)` are exact binary scaling;
 * - every intermediate integer stays below 2^24 (the float32 exact-integer limit).
 *
 * Keep the constants in sync with the GLSL and Cycles emitters.
 */

#pragma once

#include <cmath>

namespace blender {
namespace texture_random_transform {

/** Random state modulus (power of two, exact in float32). */
constexpr float HASH_MOD = 2048.0f;

/** Wrap a coordinate into [-1, 1) using a period of two coordinate units. */
inline float wrap_axis(const float value)
{
  return value - 2.0f * std::floor((value + 1.0f) * 0.5f);
}

/** Exact integer modulo by 2048 for integer-valued (or arbitrary) floats. */
inline float hash_mod(const float value)
{
  return value - HASH_MOD * std::floor(value / HASH_MOD);
}

/** Quadratic mixing step, always kept inside the exact integer range. */
inline float hash_mix(const float value)
{
  return hash_mod(value * value + 3.0f * value + 7.0f);
}

/** Deterministic per-cell hash state in [0, 2048). Inputs may be any integer-valued floats. */
inline float cell_hash(const float cell_x, const float cell_y, const float seed)
{
  const float hx = hash_mod(cell_x);
  const float hy = hash_mod(cell_y);
  const float hs = hash_mod(seed);
  float h = hash_mod(hx * 1733.0f + 17.0f);
  h = hash_mod(h + hy * 4051.0f);
  h = hash_mod(h + hs * 2137.0f);
  h = hash_mix(hash_mix(hash_mix(h)));
  return h;
}

/** Number of independent random channels derived from one cell hash state. */
constexpr int CHANNEL_COUNT = 8;

/** Channel indices (independent seed per property). */
constexpr int CH_OFFSET_X = 0;
constexpr int CH_OFFSET_Y = 1;
constexpr int CH_ROTATION = 2;
constexpr int CH_SCALE = 3;     /* Uniform scale, or X scale when Per-Axis Scale is on. */
constexpr int CH_SCALE_Y = 4;   /* Y scale when Per-Axis Scale is on. */
constexpr int CH_MIRROR_X = 5;  /* Horizontal mirror sign. */
constexpr int CH_MIRROR_Y = 6;  /* Vertical mirror sign. */

/** Derive one of eight independent uniform values in [0, 1) from a cell hash state. */
inline float cell_channel(const float hash_state, const int index)
{
  constexpr float offsets[CHANNEL_COUNT] = {101.0f, 2029.0f, 3001.0f, 717.0f,
                                            1237.0f, 1601.0f, 1907.0f, 83.0f};
  const float c = offsets[index & (CHANNEL_COUNT - 1)];
  return hash_mix(hash_mod(hash_state + c)) / HASH_MOD;
}

/** Quantize an angle to the nearest multiple of `step` radians. `step <= 0` keeps the angle. */
inline float quantize_rotation(const float rotation, const float step)
{
  if (!(step > 0.0f)) {
    return rotation;
  }
  return std::floor(rotation / step + 0.5f) * step;
}

/** Deterministic mirror sign (-1 or +1) from a uniform channel; split at 0.5. */
inline float mirror_sign(const float channel)
{
  return 1.0f - 2.0f * std::floor(channel * 2.0f);
}

}  // namespace texture_random_transform
}  // namespace blender
