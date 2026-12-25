/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>

#include "node_texture_units.hh"

namespace blender::texture_edge_detect {

/* Width and Roundness are relative to the tile (UV per axis). The defaults reproduce the
 * historical 2/512 width at a 512-unit reference grid. */
constexpr float kDefaultWidthUV = 2.0f / 512.0f;
constexpr float kMaxWidthUV = 32.0f / 512.0f;
constexpr float kMaxRoundnessUV = 32.0f / 512.0f;

/* Threshold, Width and Roundness sockets are multiplied by 0.01 before reaching the kernel,
 * so UI values in the unit range map to the small internal differences and UV sizes. */
constexpr float kInputScale = 0.01f;
constexpr float kDefaultWidthUI = kDefaultWidthUV / kInputScale;
constexpr float kMaxWidthUI = kMaxWidthUV / kInputScale;
constexpr float kMaxRoundnessUI = kMaxRoundnessUV / kInputScale;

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
 * node inputs once, so per-cell coverage and per-pixel shrink share identical arithmetic.
 * Distances are measured in normalized UV coordinates `(i / w, j / h)`. */
template<typename Sample>
struct EdgeDetectKernel {
  int w;
  int h;
  int probe_radius_x;
  int probe_radius_y;
  bool tile;
  float threshold;
  float reach;
  float half_gap;
  float pixel_uv;
  Sample sample;

  int bound(const int a, const int n) const
  {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  }

  /* Coverage values are dimensionless antialiasing fractions in 0..1; the output thickness
   * cap converts the UV half gap back to the shorter-axis pixel size. */
  float coverage_cap() const
  {
    return std::min(1.0f, half_gap / pixel_uv);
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
    if (tiles != nullptr && probe_radius_x >= 2 && probe_radius_y >= 2) {
      /* Clamp the search square to the real grid; clamped border samples live inside it. */
      const int x0 = std::clamp(u - probe_radius_x, 0, w - 1);
      const int x1 = std::clamp(u + probe_radius_x, 0, w - 1);
      const int y0 = std::clamp(v - probe_radius_y, 0, h - 1);
      const int y1 = std::clamp(v + probe_radius_y, 0, h - 1);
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
          const float dx = std::max(std::abs(cell_x0 - u), std::abs(cell_x1 - u)) /
                           float(w);
          const float dy = std::max(std::abs(cell_y0 - v), std::abs(cell_y1 - v)) /
                           float(h);
          if (dx * dx + dy * dy <= reach2) {
            return 1.0f;
          }
          has_nonuniform_partial = true;
        }
      }
      if (!has_nonuniform_partial) {
        return 0.0f;
      }
    }
    const float search = reach + pixel_uv;
    const float search2 = search * search;
    float coverage = 0.0f;
    for (int jj = 0; jj <= probe_radius_y; ++jj) {
      const float dy = float(jj) / float(h);
      if (dy * dy > search2) {
        break;
      }
      const int max_i = std::min(probe_radius_x, int(std::floor(std::sqrt(search2 - dy * dy) * w)));
      for (int sy = 0; sy <= (jj == 0 ? 0 : 1); ++sy) {
        const int j = (sy == 0) ? -jj : jj;
        if (jj == 0 && sy == 1) {
          continue;
        }
        for (int ii = 0; ii <= max_i; ++ii) {
          for (int sx = 0; sx <= (ii == 0 ? 0 : 1); ++sx) {
            const int i = (sx == 0) ? -ii : ii;
            const int x = bound(u + i, w);
            const int y = bound(v + j, h);
            if (std::abs(sample(x, y) - ref) > threshold) {
              const float dist = texture_units::offset_distance_uv(i, j, w, h);
              const float c = (reach + pixel_uv - dist) / pixel_uv;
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
  const float pixel_uv = texture_units::pixel_size_uv(w, h);
  const float half_gap = texture_units::relative_size(gap, kMaxWidthUV) * 0.5f;
  const float radius = texture_units::relative_size(roundness, kMaxRoundnessUV);
  const float reach = radius + half_gap;
  const float search = reach + pixel_uv;
  const int probe_radius_x = int(std::ceil(search * float(w)));
  const int probe_radius_y = int(std::ceil(search * float(h)));
  return EdgeDetectKernel<Sample>{
      w, h, probe_radius_x, probe_radius_y, tile, threshold, reach, half_gap, pixel_uv, sample};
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
  if (kernel.half_gap <= 0.0f) {
    return 0.0f;
  }
  return std::min(kernel.coverage(u, v), kernel.coverage_cap());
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
  const float pixel_uv = texture_units::pixel_size_uv(w, h);
  const float half_gap = texture_units::relative_size(gap, kMaxWidthUV) * 0.5f;
  if (half_gap <= 0.0f) {
    return 0.0f;
  }
  (void)threshold;
  const float radius = texture_units::relative_size(roundness, kMaxRoundnessUV);
  const float radius2 = radius * radius;
  const int rx = int(std::ceil(radius * float(w)));
  const int ry = int(std::ceil(radius * float(h)));
  const auto bound = [tile](const int a, const int n) {
    return tile ? (a + n) % n : std::clamp(a, 0, n - 1);
  };
  float result = edge_at(x, y);
  for (int j = -ry; j <= ry && result > 0.0f; ++j) {
    const float v = float(j) / float(h);
    if (v * v > radius2) {
      continue;
    }
    const int span = std::min(rx, int(std::floor(std::sqrt(radius2 - v * v) * w)));
    for (int i = -span; i <= span && result > 0.0f; ++i) {
      result = std::min(result, edge_at(bound(x + i, w), bound(y + j, h)));
    }
  }
  return std::min(result, std::min(1.0f, half_gap / pixel_uv));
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
  const float radius = texture_units::relative_size(roundness, kMaxRoundnessUV);
  const float radius2 = radius * radius;
  const int rx = int(std::ceil(radius * float(w)));
  const int ry = int(std::ceil(radius * float(h)));
  for (int j = -ry; j <= ry && result > 0.0f; ++j) {
    const float v = float(j) / float(h);
    if (v * v > radius2) {
      continue;
    }
    const int span = std::min(rx, int(std::floor(std::sqrt(radius2 - v * v) * w)));
    for (int i = -span; i <= span && result > 0.0f; ++i) {
      result = std::min(result, kernel.edge(bound(x + i, w), bound(y + j, h), center));
    }
  }
  return std::min(result, kernel.coverage_cap());
}

}  // namespace blender::texture_edge_detect
