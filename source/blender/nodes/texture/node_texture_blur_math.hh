/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Blur filter kernel used by the Texture Node Editor (task COM01).
 *
 * The Blur node convolves its input with a symmetric 2D kernel evaluated on the normalized
 * distance to the center. `Size X` and `Size Y` are relative lengths per axis (task REL02):
 * 1.0 spans the full tile width/height, like Bevel and Slope Blur. The 1D weight function is
 * `math::filter_kernel_value` of BLI, the
 * same kernel set used by the compositor Blur node (`CompositorNodeBlur`) and its
 * `SymmetricBlurWeights` cache. The GPU code generator in `node_texture_gpu.cc` emits a GLSL
 * copy of the very same formulas, so CPU, compute and reference tests agree. The Box kernel is
 * the separable square window (weights 1 inside `|x| <= rx` and `|y| <= ry`); every other
 * kernel is evaluated on the isotropic normalized distance `length(x / rx, y / ry)`.
 *
 * Two kinds of sampling exist for one node:
 *
 * - GPU (compute pass, `OpClass::Global`): the relative radius is converted to pixels of the
 *   image being evaluated (per axis) and the tap count is rounded once on that grid. Every
 *   output pixel reads its neighbors from the materialized input image
 *   through the GPU04 sampling library (`bl_ts_sample_pixel_center`), wrapping with the nominal
 *   image size when the tree is Tileable and clamping to the border otherwise (the same
 *   behavior as the compositor Blur with "Extend Bounds" disabled).
 * - CPU (`exec_fn`): the classic texture evaluator evaluates one coordinate at a time. When
 *   the consumer fills #TexParams::resolution_x / resolution_y (Image Output and Viewer do),
 *   the relative radii convert to pixels of that real grid and the tap count is rounded with
 *   the same `ceil` rule as the GPU, so the CPU fallback matches the GPU pass at any
 *   resolution (including rectangular and odd sizes). Consumers that do not provide a resolution (material/render evaluation, legacy
 *   callers) keep the 1024x1024 reference grid of #kReferenceResolution, which is the
 *   historical behavior and still matches the GPU at 1024x1024.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_filter.hh"

#include "node_texture_units.hh"

namespace blender::texture_blur {

/** Canonical UV radius of Bilateral Blur `Radius`: 1.0 spans the full tile along that axis.
 * The default preserves the historical appearance at the 1024 fallback grid (4 px). */
constexpr float kDefaultSizeUV = 4.0f / float(texture_units::kFallbackResolution);
/** Blur `Size X` / `Size Y` default: 0 makes a freshly added Blur node an exact identity,
 * like the compositor Blur node whose Size vector defaults to zero. */
constexpr float kDefaultBlurSizeUV = 0.0f;
constexpr float kBlurSliderMaxUV = 1.0f;
constexpr float kMaxBlurSizeUV = 2.0f;

/** Bilateral Blur (COM02) still uses the historical 32/1024 cap for its non-separable
 * O(taps^2) range loop; Blur (COM01) no longer has that upper limit. */
constexpr float kMaxSizeUV = 32.0f / float(texture_units::kFallbackResolution);

/** Bilateral Blur (COM02) keeps its historical 32-pixel sample budget. Blur (COM01) uses
 * the exact compositor tap window (`ceil(radius) + 1` per side, no upper cap). */
constexpr int kMaxSamplesPerSide = 32;

/** Fallback resolution of the CPU evaluator when the consumer does not provide one: one pixel
 * of the reference grid spans `2 / kReferenceResolution` in the [-1, 1] texture domain. */
constexpr int kReferenceResolution = texture_units::kFallbackResolution;

/** `custom1` filter type values, identical to `eTex_BlurFilter` in DNA_texture_types.h. */
enum class BlurFilter : int {
  Box = 0,
  Tent = 1,
  Quad = 2,
  Cubic = 3,
  Catrom = 4,
  Gauss = 5,
  Mitch = 6,
  /** Compositor "Fast Gaussian". The texture node evaluates it as the exact full-resolution
   * Gaussian because the per-pixel evaluator has no intermediate pyramid buffer. */
  FastGauss = 7,
};

inline bool filter_is_valid(const int filter)
{
  return filter >= int(BlurFilter::Box) && filter <= int(BlurFilter::FastGauss);
}

/** Filter set of Bilateral Blur (COM02): the historical seven kernels, no Fast Gaussian. */
inline bool bilateral_filter_is_valid(const int filter)
{
  return filter >= int(BlurFilter::Box) && filter <= int(BlurFilter::Mitch);
}

inline math::FilterKernel to_blend_kernel(const int filter)
{
  switch (filter) {
    case int(BlurFilter::Box):
      return math::FilterKernel::Box;
    case int(BlurFilter::Tent):
      return math::FilterKernel::Tent;
    case int(BlurFilter::Quad):
      return math::FilterKernel::Quad;
    case int(BlurFilter::Cubic):
      return math::FilterKernel::Cubic;
    case int(BlurFilter::Catrom):
      return math::FilterKernel::Catrom;
    case int(BlurFilter::Mitch):
      return math::FilterKernel::Mitch;
    case int(BlurFilter::Gauss):
    case int(BlurFilter::FastGauss):
    default:
      return math::FilterKernel::Gauss;
  }
}

/** Weight of the kernel for the normalized distance `x` (0 at the center, 1 at the radius). */
inline float filter_weight(const int filter, const float x)
{
  return math::filter_kernel_value(to_blend_kernel(filter), x);
}

/** Clamp a relative Blur `Size X` / `Size Y` socket to [0, 2.0]. */
inline float clamp_blur_size_uv(const float size)
{
  return texture_units::relative_size(size, kMaxBlurSizeUV);
}

/** Convert a Blur relative size to a pixel radius on a grid axis of `extent` cells. */
inline float blur_size_uv_to_pixels(const float size_uv, const int extent)
{
  return clamp_blur_size_uv(size_uv) * float(texture_units::extent_or_fallback(extent));
}

/** Number of positive taps per side for a pixel radius: `ceil(radius)` while the radius is
 * within #kMaxSamplesPerSide, otherwise the fixed budget. 0 for a non-positive radius. */
inline int blur_sample_count(const float radius_px)
{
  if (!(radius_px > 0.0f)) {
    return 0;
  }
  if (radius_px <= float(kMaxSamplesPerSide)) {
    return int(std::ceil(radius_px));
  }
  return kMaxSamplesPerSide;
}

/** Pixel offset of tap `index` (1..count) on one side of the center. Inside the exact
 * budget this is `index`; beyond it the taps are spread evenly over the radius and rounded
 * to the nearest pixel, matching `bl_ts_blur_sample_offset` in the GPU emitter. */
inline int blur_sample_offset(const int index, const int count, const float radius_px)
{
  if (radius_px <= float(kMaxSamplesPerSide)) {
    return index;
  }
  return int(std::floor(float(index) * radius_px / float(count) + 0.5f));
}

/** Clamp a relative Bilateral Blur `Radius` socket to [0, kMaxSizeUV]. */
inline float clamp_size_uv(const float size)
{
  return texture_units::relative_size(size, kMaxSizeUV);
}

/** Convert a clamped Bilateral Blur radius to pixels on a grid axis of `extent` cells. */
inline float size_uv_to_pixels(const float size_uv, const int extent)
{
  return clamp_size_uv(size_uv) * float(texture_units::extent_or_fallback(extent));
}

/** Half-width of the Bilateral Blur tap window for a clamped radius. */
inline int tap_count(const float clamped_radius)
{
  return clamped_radius > 0.0f ? int(std::ceil(clamped_radius)) : 0;
}

/* -------------------------------------------------------------------- */
/** \name Shared CPU pixel grid (Blur COM01, Bilateral Blur COM02, Dilate/Erode COM03,
 * Filter COM04)
 *
 * Every pixel-sized operator uses the same helpers so CPU and GPU agree on pixel centres,
 * border clamping and Tileable wrapping at any resolution. `extent` is the number of pixels
 * along the axis being sampled; `0` (consumer provided no resolution) resolves to
 * #kReferenceResolution.
 * \{ */

/** Effective grid extent for an axis, falling back to the reference resolution. */
inline int grid_extent(const int resolution)
{
  return resolution > 0 ? resolution : kReferenceResolution;
}

/** Pixel index containing a coordinate in the [-1, 1] domain. Pixel `i` is centered at
 * `-1 + (i + 0.5) * 2 / extent`, so `floor((coord + 1) * 0.5 * extent)` maps the center of
 * pixel `i` back to `i`. */
inline int grid_index(const float coordinate, const int extent)
{
  return int(std::floor((coordinate + 1.0f) * 0.5f * float(extent)));
}

/** Resolve a tap index on the grid, wrapping (Tileable) or clamping to the border. */
inline int grid_resolve(const int index, const int extent, const bool tileable)
{
  if (tileable) {
    int wrapped = index % extent;
    if (wrapped < 0) {
      wrapped += extent;
    }
    return wrapped;
  }
  return index < 0 ? 0 : (index >= extent ? extent - 1 : index);
}

/** Coordinate in [-1, 1] of the center of pixel `index` along an axis of `extent` pixels. */
inline float grid_coordinate(const int index, const int extent)
{
  return -1.0f + (float(index) + 0.5f) * (2.0f / float(extent));
}

/** Reference-grid helpers kept for callers/tests that work on the explicit 1024 fallback grid. */
inline int reference_index(const float coordinate, const float step)
{
  return int(std::floor((coordinate + 1.0f) / step));
}

inline int reference_resolve(const int index, const bool tileable)
{
  return grid_resolve(index, kReferenceResolution, tileable);
}

inline float reference_coordinate(const int index)
{
  return grid_coordinate(index, kReferenceResolution);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Shared spatial kernel helper (Blur COM01, Bilateral Blur COM02)
 * \{ */

/** Normalized spatial weight of an offset `(dx, dy)` for a clamped radius `(rx, ry)`. Box uses
 * the separable square window (Chebyshev distance); every other kernel uses the isotropic
 * normalized distance, matching `math::filter_kernel_value` and the compositor Blur. */
inline float spatial_weight(const int filter,
                            const int dx,
                            const int dy,
                            const float rx,
                            const float ry)
{
  const float gx = rx > 0.0f ? std::abs(float(dx)) / rx : 0.0f;
  const float gy = ry > 0.0f ? std::abs(float(dy)) / ry : 0.0f;
  const float dist = (filter == int(BlurFilter::Box)) ? std::max(gx, gy) :
                                                       std::sqrt(gx * gx + gy * gy);
  return filter_weight(filter, dist);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Compositor-compatible Blur weights (COM01)
 * \{ */

/** Positive tap count of one axis, identical to the compositor weights caches:
 * `ceil(radius)` with no upper cap; 0 for a non-positive radius. */
inline int blur_axis_tap_count(const float radius_px)
{
  return (radius_px > 0.0f) ? int(std::ceil(radius_px)) : 0;
}

/** Sum of the symmetric 1D weights over [-n, n]. */
inline float blur_axis_sum(const int filter, const int n, const float radius_px)
{
  float sum = filter_weight(filter, 0.0f);
  if (n > 0) {
    for (int i = 1; i <= n; i++) {
      sum += 2.0f * filter_weight(filter, float(i) / radius_px);
    }
  }
  return sum;
}

/** Whether Blur (COM01) evaluates the separable product of two 1D kernels. Matches the
 * compositor: Gaussian and Fast Gaussian are always separable; other kernels follow the
 * `Separable` toggle. */
inline bool blur_uses_separable(const int filter, const bool separable)
{
  return separable || filter == int(BlurFilter::Gauss) ||
         filter == int(BlurFilter::FastGauss);
}

/** Normalized 1D weight along the positive axis for a precomputed sum. */
inline float blur_axis_weight(const int filter,
                              const int i,
                              const float radius_px,
                              const float sum)
{
  if (i == 0) {
    return filter_weight(filter, 0.0f) / sum;
  }
  return filter_weight(filter, float(i) / radius_px) / sum;
}

/** Sum of the symmetric 2D radial weights (nonseparable route), identical to the compositor
 * `SymmetricBlurWeights`: center, positive axes and one quadrant, all on isotropic distance. */
inline float blur_radial_sum(const int filter,
                             const int nx,
                             const int ny,
                             const float rx,
                             const float ry)
{
  float sum = filter_weight(filter, 0.0f);
  for (int x = 1; x <= nx; x++) {
    sum += 2.0f * filter_weight(filter, float(x) / rx);
  }
  for (int y = 1; y <= ny; y++) {
    sum += 2.0f * filter_weight(filter, float(y) / ry);
  }
  for (int y = 1; y <= ny; y++) {
    const float gy = float(y) / ry;
    for (int x = 1; x <= nx; x++) {
      const float gx = float(x) / rx;
      sum += 4.0f * filter_weight(filter, std::sqrt(gx * gx + gy * gy));
    }
  }
  return sum;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Bilateral range kernel (COM02)
 * \{ */

/** Difference metric of the compositor Bilateral Blur (`CompositorNodeBilateralblur`): mean of
 * the absolute RGB differences of the guide color. Alpha is intentionally ignored, as in the
 * compositor determinator. */
inline float guide_difference(const float guide_center[3], const float guide_sample[3])
{
  return (std::abs(guide_center[0] - guide_sample[0]) +
          std::abs(guide_center[1] - guide_sample[1]) +
          std::abs(guide_center[2] - guide_sample[2])) /
         3.0f;
}

/** Gaussian range weight `exp(-0.5 * (diff / sensitivity)^2)`. A non-positive sensitivity is
 * handled by the caller as a passthrough (identity), like Threshold = 0 in the compositor. */
inline float bilateral_range_weight(const float diff, const float sensitivity)
{
  if (!(sensitivity > 0.0f)) {
    return 0.0f;
  }
  const float t = diff / sensitivity;
  return std::exp(-0.5f * t * t);
}

/** \} */

}  // namespace blender::texture_blur
