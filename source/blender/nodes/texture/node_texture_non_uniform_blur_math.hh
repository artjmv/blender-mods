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
/* With nine blades the footprint at Intensity 10 spans about 64 pixels from its
 * center on a 2048 tile, calibrated against the tapered-mask reference. */
constexpr float intensity_scale = 0.003125f;
constexpr float max_radius = 0.5f;
constexpr float max_intensity = 1000.0f;

using Aperture = std::array<float2, max_blades>;

inline const Aperture &aperture(const int blades)
{
  static const auto apertures = [] {
    std::array<Aperture, max_blades> result{};
    for (int count = 1; count <= max_blades; count++) {
      for (int blade = 0; blade < count; blade++) {
        const float angle = 6.28318530718f * float(blade) / float(count);
        result[count - 1][blade] = {std::cos(angle), std::sin(angle)};
      }
    }
    return result;
  }();
  return apertures[blades - 1];
}

inline float clamped_field(const float value, const float maximum)
{
  return std::isfinite(value) ? std::clamp(value, 0.0f, maximum) : 0.0f;
}

}  // namespace blender::texture_non_uniform_blur
