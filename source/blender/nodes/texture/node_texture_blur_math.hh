/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Blur filter kernel used by the Texture Node Editor (task COM01).
 *
 * The Blur node convolves its input with a symmetric 2D kernel evaluated on the normalized
 * distance to the center. The 1D weight function is `math::filter_kernel_value` of BLI, the
 * same kernel set used by the compositor Blur node (`CompositorNodeBlur`) and its
 * `SymmetricBlurWeights` cache. The GPU code generator in `node_texture_gpu.cc` emits a GLSL
 * copy of the very same formulas, so CPU, compute and reference tests agree. The Box kernel is
 * the separable square window (weights 1 inside `|x| <= rx` and `|y| <= ry`); every other
 * kernel is evaluated on the isotropic normalized distance `length(x / rx, y / ry)`.
 *
 * Two kinds of sampling exist for one node:
 *
 * - GPU (compute pass, `OpClass::Global`): the radius is expressed in pixels of the image
 *   being evaluated. Every output pixel reads its neighbors from the materialized input image
 *   through the GPU04 sampling library (`bl_ts_sample_pixel_center`), wrapping with the nominal
 *   image size when the tree is Tileable and clamping to the border otherwise (the same
 *   behavior as the compositor Blur with "Extend Bounds" disabled).
 * - CPU (`exec_fn`): the classic texture evaluator evaluates one coordinate at a time. When
 *   the consumer fills #TexParams::resolution_x / resolution_y (Image Output and Viewer do),
 *   the node maps pixels to the real evaluation grid, snapping every tap to pixel centers, so
 *   the CPU fallback matches the GPU pass at any resolution (including rectangular and odd
 *   sizes). Consumers that do not provide a resolution (material/render evaluation, legacy
 *   callers) keep the 1024x1024 reference grid of #kReferenceResolution, which is the
 *   historical behavior and still matches the GPU at 1024x1024.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_filter.hh"

namespace blender::texture_blur {

/** Largest radius, in pixels, accepted by CPU and GPU. Larger socket values are clamped. The
 * direct 2D convolution costs O((2r + 1)^2) taps per pixel, so the bound keeps a single pass
 * affordable. */
constexpr int kMaxRadiusPixels = 32;

/** Fallback resolution of the CPU evaluator when the consumer does not provide one: one pixel
 * of the reference grid spans `2 / kReferenceResolution` in the [-1, 1] texture domain. */
constexpr int kReferenceResolution = 1024;

/** `custom1` filter type values, identical to `eTex_BlurFilter` in DNA_texture_types.h. */
enum class BlurFilter : int {
  Box = 0,
  Tent = 1,
  Quad = 2,
  Cubic = 3,
  Catrom = 4,
  Gauss = 5,
  Mitch = 6,
};

inline bool filter_is_valid(const int filter)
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
    default:
      return math::FilterKernel::Gauss;
  }
}

/** Weight of the kernel for the normalized distance `x` (0 at the center, 1 at the radius). */
inline float filter_weight(const int filter, const float x)
{
  return math::filter_kernel_value(to_blend_kernel(filter), x);
}

/** Radius in pixels after clamping negative and oversized values. */
inline float clamp_radius(const float radius)
{
  if (!(radius > 0.0f)) {
    return 0.0f;
  }
  return radius > float(kMaxRadiusPixels) ? float(kMaxRadiusPixels) : radius;
}

/** Half-width of the tap window for a clamped radius: `ceil(radius)` taps per side. */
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
