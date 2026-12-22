/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_edge_detect {

/* Mirror the two compute stages. Visit the center first so flat interiors
 * only require a single erosion test. */
template<typename Sample>
float edge_detect_value(int w, int h, int x, int y, bool tile, float threshold,
                        float gap, float roundness, Sample sample)
{
  const float scale = float(std::min(w, h)) / 512.0f;
  const int r = int(std::clamp(roundness, 0.0f, 32.0f) * scale + 0.5f);
  const float half_gap = std::clamp(gap, 0.0f, 32.0f) * scale * 0.5f;
  if (half_gap <= 0.0f) {
    return 0.0f;
  }
  const float reach = float(r) + half_gap;
  const int radius = int(std::ceil(reach));
  const auto bound = [tile](int a, int n) {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  };
  const float center = sample(x, y);
  /* A partially covered outer ring gives continuous widths on the pixel grid. */
  const auto edge = [&](int u, int v) {
    const float ref = sample(u, v);
    if (std::abs(ref - center) > threshold) {
      return 1.0f;
    }
    float coverage = 0.0f;
    for (int j = -radius; j <= radius; ++j) {
      const int span = int(std::sqrt(float(radius * radius - j * j)));
      for (int i = -span; i <= span; ++i) {
        if (std::abs(sample(bound(u + i, w), bound(v + j, h)) - ref) > threshold) {
          const float dist = std::sqrt(float(i * i + j * j));
          coverage = std::max(coverage, reach + 1.0f - dist);
          if (coverage >= 1.0f) {
            return 1.0f;
          }
        }
      }
    }
    return coverage;
  };
  float result = edge(x, y);
  for (int j = -r; j <= r && result > 0.0f; ++j) {
    const int span = int(std::sqrt(float(r * r - j * j)));
    for (int i = -span; i <= span && result > 0.0f; ++i) {
      result = std::min(result, edge(bound(x + i, w), bound(y + j, h)));
    }
  }
  return std::min(result, half_gap);

}

}  // namespace blender::texture_edge_detect
