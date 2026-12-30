/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "BLI_math_vector_types.hh"

namespace blender::texture_non_uniform_blur {

constexpr int max_samples = 16;
constexpr int max_blades = 9;
constexpr float intensity_scale = 0.0065f;
constexpr float max_radius = 0.5f;
/* Feather only where the local map changes, retaining full coverage in the interiors. */
constexpr float feather_extent = 0.20f;
constexpr int feather_half_taps = 8;
constexpr int feather_weight_axis = (feather_half_taps + 1) * (feather_half_taps + 1);
constexpr float feather_weight = float(feather_weight_axis * feather_weight_axis);
constexpr float feather_gain = 0.72f;
constexpr float feather_low = 0.01f;
constexpr float feather_high = 0.18f;
constexpr int radial_samples = 24;
constexpr int directions_per_sample = 2;
constexpr float max_intensity = 1000.0f;

using Aperture = std::array<float2, max_samples * directions_per_sample>;

inline const Aperture &aperture(const int samples, const int blades)
{
  /* Place opposing rays at uniform angles around the aperture. Project the unit circle
   * onto a regular polygon with one edge normal along +X. */
  static const auto apertures = [] {
    std::array<std::array<Aperture, max_blades - 2>, max_samples> result{};
    for (int count = 2; count <= max_samples; count++) {
      for (int sides = 3; sides <= max_blades; sides++) {
        const float sector = 6.28318530718f / float(sides);
        Aperture &offsets = result[count - 1][sides - 3];
        const int directions = count * directions_per_sample;
        for (int i = 0; i < directions; i++) {
          const float angle = 6.28318530718f * (float(i) + 0.5f) / float(directions);
          const float relative_angle = std::remainder(angle, sector);
          const float radius = std::cos(0.5f * sector) / std::cos(relative_angle);
          offsets[i] = {radius * std::cos(angle), radius * std::sin(angle)};
        }
      }
    }
    return result;
  }();
  return apertures[samples - 1][blades - 3];
}

inline float clamped_field(const float value, const float maximum)
{
  return std::isfinite(value) ? std::clamp(value, 0.0f, maximum) : 0.0f;
}

}  // namespace blender::texture_non_uniform_blur
