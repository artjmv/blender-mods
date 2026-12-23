/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_edge_detect {

/* Optional adaptive min/max tiles over the discrete input grid used to prove that no sample
 * inside the radius differs from a reference value without scanning every probe. */
struct EdgeDetectCoverageTiles {
  int tile;
  int tiles_x;
  int tiles_y;
  const float *min_values;
  const float *max_values;
};

/* Kernel of the edge operator on the discrete output grid. Every value is derived from the
 * node inputs once, so per-cell coverage and per-pixel shrink share identical arithmetic. */
template<typename Sample>
struct EdgeDetectKernel {
  int w;
  int h;
  int radius;
  bool tile;
  float threshold;
  float reach;
  float half_gap;
  Sample sample;

  int bound(const int a, const int n) const
  {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  }

  /* Coverage of the boundary of the cell at (u, v) against its own reference sample.
   * Inspect samples nearest-first: as soon as a differing sample lies within `reach` the
   * coverage is >= 1 and can be returned immediately; otherwise keep the maximum from the
   * outer annulus. Equivalent to the exhaustive max over the disk. */
  float coverage(const int u, const int v) const
  {
    return coverage(u, v, nullptr);
  }

  float coverage(const int u, const int v, const EdgeDetectCoverageTiles *tiles) const
  {
    const float ref = sample(u, v);
    if (tiles != nullptr && radius >= 2) {
      /* Clamp the search square to the real grid; clamped border samples live inside it. */
      const int x0 = std::clamp(u - radius, 0, w - 1);
      const int x1 = std::clamp(u + radius, 0, w - 1);
      const int y0 = std::clamp(v - radius, 0, h - 1);
      const int y1 = std::clamp(v + radius, 0, h - 1);
      const int tx0 = x0 / tiles->tile;
      const int tx1 = x1 / tiles->tile;
      const int ty0 = y0 / tiles->tile;
      const int ty1 = y1 / tiles->tile;
      bool has_nonuniform_partial = false;
      const float reach2 = reach * reach;
      for (int ty = ty0; ty <= ty1; ++ty) {
        const int cell_y0 = ty * tiles->tile;
        const int cell_y1 = std::min(cell_y0 + tiles->tile - 1, h - 1);
        for (int tx = tx0; tx <= tx1; ++tx) {
          const int ti = ty * tiles->tiles_x + tx;
          const float mn = tiles->min_values[ti];
          const float mx = tiles->max_values[ti];
          if (mx - ref <= threshold && ref - mn <= threshold) {
            continue;
          }
          /* A tile with a differing sample contributes coverage 1 as soon as every cell of
           * the tile lies within `reach` of the reference cell. */
          const int cell_x0 = tx * tiles->tile;
          const int cell_x1 = std::min(cell_x0 + tiles->tile - 1, w - 1);
          const int dx = std::max(std::abs(cell_x0 - u), std::abs(cell_x1 - u));
          const int dy = std::max(std::abs(cell_y0 - v), std::abs(cell_y1 - v));
          if (float(dx * dx + dy * dy) <= reach2) {
            return 1.0f;
          }
          has_nonuniform_partial = true;
        }
      }
      if (!has_nonuniform_partial) {
        return 0.0f;
      }
    }
    const int radius2 = radius * radius;
    float coverage = 0.0f;
    for (int jj = 0; jj <= radius; ++jj) {
      for (int sy = 0; sy <= (jj == 0 ? 0 : 1); ++sy) {
        const int j = (sy == 0) ? -jj : jj;
        /* If jj == 0, j = 0 once. For jj > 0 visit both -jj and +jj. */
        if (jj == 0 && sy == 1) {
          continue;
        }
        for (int ii = 0; ii <= radius; ++ii) {
          const int remaining = radius2 - j * j;
          if (ii * ii > remaining) {
            break;
          }
          for (int sx = 0; sx <= (ii == 0 ? 0 : 1); ++sx) {
            const int i = (sx == 0) ? -ii : ii;
            const int x = bound(u + i, w);
            const int y = bound(v + j, h);
            if (std::abs(sample(x, y) - ref) > threshold) {
              const float dist = std::sqrt(float(i * i + j * j));
              const float c = reach + 1.0f - dist;
              if (c >= 1.0f) {
                return 1.0f;
              }
              coverage = std::max(coverage, c);
            }
          }
        }
      }
    }
    return coverage;
  }

  /* Edge of cell (u, v) relative to an output-pixel center value. */
  float edge(const int u, const int v, const float center) const
  {
    const float ref = sample(u, v);
    if (std::abs(ref - center) > threshold) {
      return 1.0f;
    }
    return coverage(u, v);
  }
};

template<typename Sample>
EdgeDetectKernel<Sample> edge_detect_kernel(const int w,
                                            const int h,
                                            const bool tile,
                                            const float threshold,
                                            const float gap,
                                            const float roundness,
                                            Sample sample)
{
  const float scale = float(std::min(w, h)) / 512.0f;
  const int radius = int(std::clamp(roundness, 0.0f, 32.0f) * scale + 0.5f);
  const float half_gap = std::clamp(gap, 0.0f, 32.0f) * scale * 0.5f;
  const float reach = float(radius) + half_gap;
  const int probe_radius = int(std::ceil(reach));
  return EdgeDetectKernel<Sample>{w, h, probe_radius, tile, threshold, reach, half_gap, sample};
}

/* Coverage field of a single cell, independent of the output pixel center. Materialized once
 * per grid in the evaluation cache. */
template<typename Sample>
float edge_detect_coverage_value(const int w,
                                 const int h,
                                 const int u,
                                 const int v,
                                 const bool tile,
                                 const float threshold,
                                 const float gap,
                                 const float roundness,
                                 Sample sample)
{
  const auto kernel = edge_detect_kernel(w, h, tile, threshold, gap, roundness, sample);
  if (kernel.half_gap <= 0.0f || kernel.radius <= 0) {
    return 0.0f;
  }
  return std::min(kernel.coverage(u, v), kernel.half_gap);
}

/* Shrink (erosion) stage around one output pixel using a precomputed edge evaluator
 * edge_at(u, v) -> edge. Mirrors the second stage of edge_detect_value. */
template<typename EdgeFn>
float edge_detect_shrink_value(const int w,
                               const int h,
                               const int x,
                               const int y,
                               const bool tile,
                               const float threshold,
                               const float gap,
                               const float roundness,
                               EdgeFn edge_at)
{
  const float scale = float(std::min(w, h)) / 512.0f;
  const int r = int(std::clamp(roundness, 0.0f, 32.0f) * scale + 0.5f);
  const float half_gap = std::clamp(gap, 0.0f, 32.0f) * scale * 0.5f;
  if (half_gap <= 0.0f) {
    return 0.0f;
  }
  (void)threshold;
  const auto bound = [tile](const int a, const int n) {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  };
  float result = edge_at(x, y);
  for (int j = -r; j <= r && result > 0.0f; ++j) {
    const int span = int(std::sqrt(float(r * r - j * j)));
    for (int i = -span; i <= span && result > 0.0f; ++i) {
      result = std::min(result, edge_at(bound(x + i, w), bound(y + j, h)));
    }
  }
  return std::min(result, half_gap);
}

/* Mirror the two compute stages. Visit the center first so flat interiors
 * only require a single erosion test. */
template<typename Sample>
float edge_detect_value(const int w,
                        const int h,
                        const int x,
                        const int y,
                        const bool tile,
                        const float threshold,
                        const float gap,
                        const float roundness,
                        Sample sample)
{
  const auto kernel = edge_detect_kernel(w, h, tile, threshold, gap, roundness, sample);
  if (kernel.half_gap <= 0.0f) {
    return 0.0f;
  }
  const float center = sample(x, y);
  const auto bound = [tile](const int a, const int n) {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  };
  float result = kernel.edge(x, y, center);
  const int r = int(std::clamp(roundness, 0.0f, 32.0f) *
                    (float(std::min(w, h)) / 512.0f) + 0.5f);
  for (int j = -r; j <= r && result > 0.0f; ++j) {
    const int span = int(std::sqrt(float(r * r - j * j)));
    for (int i = -span; i <= span && result > 0.0f; ++i) {
      result = std::min(result,
                        kernel.edge(bound(x + i, w), bound(y + j, h), center));
    }
  }
  return std::min(result, kernel.half_gap);
}

}  // namespace blender::texture_edge_detect
