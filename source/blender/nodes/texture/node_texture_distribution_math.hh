/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */


#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "BLI_listbase_iterator.hh"


namespace blender {
namespace texture_distribution {

/** Each slot accepts a color, a separate opacity or both. Empty slots never stamp. */
constexpr int pattern_start = 26;
constexpr int pattern_stride = 5;
constexpr int normal_flag = 1;
constexpr int height_flag = 2;

inline bool pattern_linked(const bNode &node, int color)
{
  int index = 0;
  for (const bNodeSocket &socket : node.inputs) {
    if (index == color || index == color + 1 ||
        (index == color + 2 && (node.custom1 & normal_flag)) ||
        (index == color + 3 && (node.custom1 & height_flag))) {
      const bNodeLink *link = socket.link;
      if (link && (link->flag & NODE_LINK_VALID) && !(link->flag & NODE_LINK_MUTED)) {
        return true;
      }
    }
    if (index++ == color + 3) {
      break;
    }
  }
  return false;
}

/** \name Deterministic per-cell random stream
 * \{ */

/** Prime modulus of the intermediate stages. Stays well below 2^24. */
constexpr float kHashMod = 1021.0f;
/** Prime modulus of the output range (> kHashMod, so it needs two mixed stages). */
constexpr float kOutMod = 8191.0f;
/** Output stage weights; a * kRandA + b * kRandB stays below 2^24 (13.45M max). */
constexpr float kRandA = 8237.0f;
constexpr float kRandB = 4919.0f;
constexpr float kRandBias = 4099.0f;

/** Grid limits. They keep every hash operand inside the exactly representable range. */
constexpr float kMaxAmount = 1024.0f;
constexpr float kMaxCellIndex = 4096.0f;
constexpr float kMaxSeed = 4096.0f;


/** Full turn in radians. Emitted with %.9g so the GLSL literal rounds to the same float32. */
constexpr float kTwoPi = 6.28318530717958647692f;

inline float tg_wrap_int(const float v, const float m)
{
  return v - m * std::floor(v / m);
}

/** Pseudo random value in [0, 1) for a cell of the grid and one random channel.
 *
 * Two independent linear forms over (cell, seed, channel) are folded modulo kHashMod, permuted
 * with a quadratic polynomial and combined modulo kOutMod. Measured over 512x512 cells the output
 * is uniform (mean 0.500, std 0.2884 vs 0.2887) and its neighbour correlation is below 0.003. */
inline float tg_rand(const float cx, const float cy, const float seed, const float channel)
{
  float a = tg_wrap_int(
      cx * 131.0f + cy * 271.0f + seed * 337.0f + channel * 419.0f + 17.0f, kHashMod);
  a = tg_wrap_int(a * a + 13.0f * a + 7.0f, kHashMod);
  float b = tg_wrap_int(
      cx * 97.0f + cy * 173.0f + seed * 211.0f + channel * 331.0f + 5.0f, kHashMod);
  b = tg_wrap_int(b * b + 29.0f * b + 11.0f, kHashMod);
  return tg_wrap_int(a * kRandA + b * kRandB + kRandBias, kOutMod) / kOutMod;
}

/** \} */
/** Parameters of one point evaluation, already in evaluator units. */
struct TileParams {
  float amount_x = 4.0f;
  float amount_y = 4.0f;
  float size = 0.5f;
  float position_random = 0.0f;
  float rotation = 0.0f;
  float rotation_random = 0.0f;
  float scale_random = 0.0f;
  float value_random = 0.0f;
  float seed = 0.0f;
};

}  // namespace texture_distribution
}  // namespace blender
