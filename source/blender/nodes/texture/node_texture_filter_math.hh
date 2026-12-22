/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the fixed 3x3 convolution filters used by the Texture Node Editor
 * (task COM04 · Filter). The eight kernels and their post-processing match the Filter node of
 * the compositor (`CompositorNodeFilter`, `node_composite_filter.cc`,
 * `compositor_filter.glsl`, `compositor_edge_filter.glsl`):
 *
 * - Non-edge filters (Soften, Box Sharpen, Shadow, Diamond Sharpen): RGB and alpha are
 *   convolved with the 3x3 kernel, mixed with the center color through the Factor input and
 *   clamped to non-negative values after the mix.
 * - Edge filters (Laplace, Sobel, Prewitt, Kirsch): only RGB is convolved; the X response uses
 *   the kernel and the Y response uses the transposed kernel. The per-channel magnitude is
 *   `sqrt(x*x + y*y)`, mixed with the center RGB through the Factor input, and the alpha is
 *   copied from the center pixel. No negative clamp is needed because the magnitude is >= 0.
 * - The Factor mix is the compositor `math::interpolate` / GLSL `mix` linear interpolation
 *   `center + (filtered - center) * factor`, without clamping the factor, so values outside
 *   [0, 1] extrapolate. A non-finite factor is treated as 0 (identity) to keep the result
 *   finite.
 *
 * Border convention: the CPU evaluator and the GPU pass sample neighbors with box extension
 * (#Extension::Extend / clamped border) when the node/tree is not Tileable and wrap with the
 * nominal image size (#Extension::Repeat) when it is, matching the compositor `texture_load`
 * clamp and the COM01-COM03 texture filters. The kernel is fixed 3x3, so sampling only needs a
 * radius of one pixel around the center.
 *
 * Reuse: this header exposes the raw compositor kernels plus generic templates
 * (#convolve3x3, #edge_magnitude3x3) that only depend on a callable sampler, so other
 * convolution-based nodes of the Texture Editor (DST03 Edge Detect, PBR02 Height to Normal,
 * AGE01 Curvature) can share the same kernel semantics without depending on the node class or
 * on `CompositorContext`.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender::texture_filter {

/** Reference grid used by the classic CPU evaluator: the same 1024x1024 grid as COM01-COM03. */
constexpr int kReferenceResolution = 1024;

/** Filter ids, identical to #eTex_FilterType in DNA_texture_types.h and to
 * `CMPNodeFilterMethod` (`CMP_NODE_FILTER_*`) of the compositor. */
enum class FilterType : int {
  Soften = 0,
  Sharpen = 1,
  Laplace = 2,
  Sobel = 3,
  Prewitt = 4,
  Kirsch = 5,
  Shadow = 6,
  SharpenDiamond = 7,
};

constexpr int kFilterCount = 8;

inline bool filter_is_valid(const int type)
{
  return type >= int(FilterType::Soften) && type < kFilterCount;
}

/** Edge filters output the RGB magnitude of the X and Y responses and keep the alpha. */
inline bool is_edge_filter(const int type)
{
  return type == int(FilterType::Laplace) || type == int(FilterType::Sobel) ||
         type == int(FilterType::Prewitt) || type == int(FilterType::Kirsch);
}

/**
 * Fill \a k with the 3x3 kernel of \a type, rows ordered from the top row (y - 1) to the
 * bottom row (y + 1) and columns from left (x - 1) to right (x + 1), exactly like
 * `FilterOperation::get_filter_kernel()` of the compositor. Edge filters store the X direction
 * kernel; the Y direction response is computed with its transpose.
 */
inline void filter_kernel(const int type, float k[3][3])
{
  const float identity[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
  const float soften[3][3] = {{1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f},
                              {2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f},
                              {1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f}};
  const float sharpen[3][3] = {
      {-1.0f, -1.0f, -1.0f}, {-1.0f, 9.0f, -1.0f}, {-1.0f, -1.0f, -1.0f}};
  const float laplace[3][3] = {{-1.0f / 8.0f, -1.0f / 8.0f, -1.0f / 8.0f},
                               {-1.0f / 8.0f, 1.0f, -1.0f / 8.0f},
                               {-1.0f / 8.0f, -1.0f / 8.0f, -1.0f / 8.0f}};
  const float sobel[3][3] = {{1.0f, 0.0f, -1.0f}, {2.0f, 0.0f, -2.0f}, {1.0f, 0.0f, -1.0f}};
  const float prewitt[3][3] = {{1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}};
  const float kirsch[3][3] = {
      {5.0f, -3.0f, -2.0f}, {5.0f, -3.0f, -2.0f}, {5.0f, -3.0f, -2.0f}};
  const float shadow[3][3] = {{1.0f, 2.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {-1.0f, -2.0f, -1.0f}};
  const float diamond[3][3] = {
      {0.0f, -1.0f, 0.0f}, {-1.0f, 5.0f, -1.0f}, {0.0f, -1.0f, 0.0f}};

  const float(*source)[3] = identity;
  switch (type) {
    case int(FilterType::Soften):
      source = soften;
      break;
    case int(FilterType::Sharpen):
      source = sharpen;
      break;
    case int(FilterType::Laplace):
      source = laplace;
      break;
    case int(FilterType::Sobel):
      source = sobel;
      break;
    case int(FilterType::Prewitt):
      source = prewitt;
      break;
    case int(FilterType::Kirsch):
      source = kirsch;
      break;
    case int(FilterType::Shadow):
      source = shadow;
      break;
    case int(FilterType::SharpenDiamond):
      source = diamond;
      break;
    default:
      break;
  }
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      k[j][i] = source[j][i];
    }
  }
}

/** Sum of all kernel coefficients (1 for Soften, Sharpen, Shadow and Diamond Sharpen; 0 for
 * the edge filters). Useful to evaluate a constant image without sampling. */
inline float kernel_sum(const int type)
{
  float k[3][3];
  filter_kernel(type, k);
  float sum = 0.0f;
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      sum += k[j][i];
    }
  }
  return sum;
}

/** Non-finite factors collapse to 0 (identity) so the convolution stays finite. */
inline float sanitize_factor(const float factor)
{
  return std::isfinite(factor) ? factor : 0.0f;
}

/**
 * Generic 3x3 convolution reusable by any convolution node (DST03/PBR02/AGE01).
 * \a sample is called as `sample(dx, dy, float out[4])` for dx, dy in [-1, 1], with dx to the
 * right and dy upward (kernel row 0 = dy -1).
 */
template<typename SampleFn>
inline void convolve3x3(const float k[3][3], SampleFn &&sample, float out[4])
{
  for (int c = 0; c < 4; c++) {
    out[c] = 0.0f;
  }
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      float tap[4];
      sample(i - 1, j - 1, tap);
      const float w = k[j][i];
      for (int c = 0; c < 4; c++) {
        out[c] += tap[c] * w;
      }
    }
  }
}

/**
 * Generic edge magnitude of a 3x3 directional kernel (X response with \a k, Y response with its
 * transpose), matching the compositor edge filter shader. Reusable by DST03/PBR02/AGE01.
 */
template<typename SampleFn>
inline void edge_magnitude3x3(const float k[3][3], SampleFn &&sample, float out_rgb[3])
{
  for (int c = 0; c < 3; c++) {
    out_rgb[c] = 0.0f;
  }
  float cx[3] = {0.0f, 0.0f, 0.0f};
  float cy[3] = {0.0f, 0.0f, 0.0f};
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      float tap[4];
      sample(i - 1, j - 1, tap);
      const float wx = k[j][i];
      const float wy = k[i][j];
      for (int c = 0; c < 3; c++) {
        cx[c] += tap[c] * wx;
        cy[c] += tap[c] * wy;
      }
    }
  }
  for (int c = 0; c < 3; c++) {
    out_rgb[c] = std::sqrt(cx[c] * cx[c] + cy[c] * cy[c]);
  }
}

/**
 * Apply filter \a type to an image described by \a sample (center at (0, 0)) with the given
 * Factor and center pixel \a center. Writes the final RGBA to \a out. This is the CPU mirror of
 * the GLSL emitted by `node_texture_gpu.cc` and the shared reference of the tests.
 */
template<typename SampleFn>
inline void apply_filter(const int type,
                         const float raw_factor,
                         const float center[4],
                         SampleFn &&sample,
                         float out[4])
{
  const float factor = sanitize_factor(raw_factor);
  float k[3][3];
  filter_kernel(type, k);
  if (is_edge_filter(type)) {
    float magnitude[3];
    edge_magnitude3x3(k, sample, magnitude);
    for (int c = 0; c < 3; c++) {
      out[c] = center[c] + (magnitude[c] - center[c]) * factor;
    }
    out[3] = center[3];
  }
  else {
    float convolved[4];
    convolve3x3(k, sample, convolved);
    for (int c = 0; c < 4; c++) {
      out[c] = center[c] + (convolved[c] - center[c]) * factor;
    }
    for (int c = 0; c < 4; c++) {
      out[c] = std::max(out[c], 0.0f);
    }
  }
}

}  // namespace blender::texture_filter
