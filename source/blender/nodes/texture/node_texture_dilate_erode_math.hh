/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Dilate/Erode morphological filters used by the Texture Node Editor
 * (task COM03). The semantics follow the compositor Dilate/Erode node
 * (`CompositorNodeDilateErode`, `node_composite_dilate_erode.cc`) and its algorithms
 * (`COM_algorithm_morphological_distance.hh`, `COM_algorithm_morphological_distance_feather.hh`,
 * `COM_algorithm_jump_flooding.hh`), adapted to a single self-contained relative-UV radius filter:
 *
 * - Step: dilation/erosion with a square structuring element of radius `|distance|` (relative
 *   UV per axis, converted to whole pixels with the evaluated grid extent), equivalent to the
 *   two separable van Herk/Gil-Werman passes of the compositor.
 * - Distance: dilation/erosion with a circular structuring element of the same radius measured
 *   in normalized UV space (the compositor morphological distance operator).
 * - Threshold: signed distance (in UV units) to the closest pixel of the opposite mask class,
 *   remapped as `clamp((signed_distance + distance) / falloff_size, 0, 1)` like the compositor
 *   Distance Threshold operator, but computed with an exact bounded search instead of 1+JFA.
 *   The search radius is `|distance| + falloff_size`, which is exactly the distance after which
 *   the clamped result is saturated, so the bounded search gives the same result as a full
 *   distance transform. The same distance-transform helper is intended to be shared with DST01.
 * - Feather: the compositor morphological distance feather operator (separable Gaussian weights
 *   mixed with a narrow-band morphological inverse distance evaluated through a falloff curve).
 *   The compositor runs it as a horizontal pass followed by a vertical pass; here the exact same
 *   two 1D operators are composed per output pixel so the result is identical while remaining a
 *   single pass.
 *
 * Sign convention: positive distance dilates (expands the mask), negative distance erodes
 * (contracts it) and distance zero is the identity for every method.
 *
 * Border convention: the CPU fallback and the GPU pass wrap with the nominal image size when
 * the node is Tileable and clamp to the border (Extend) otherwise, matching COM01/COM02 and the
 * GPU04 sampling library. The compositor uses out-of-bounds fallback limits instead of clamping
 * when bounds extension is disabled; this is an intentional Texture Editor convention.
 *
 * Performance: every mode is evaluated in a single Global pass, so Step/Distance/Feather cost
 * O((2r + 1)^2) samples per pixel and Threshold costs O(R^2) with R the bounded search radius.
 * `kMaxDistanceUV` / `kMaxFalloffUV` keep the historical 32 px cap at the 1024 reference grid,
 * bounding the worst case to a few thousand samples per pixel on that grid; larger radii need
 * the multi-pass separable morphological or jump-flooding infrastructure of the compositor,
 * which is tracked with DST01/GPU05.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "node_texture_blur_math.hh"

namespace blender::texture_dilate_erode {

/** Fallback reference grid used by the classic CPU evaluator when the consumer provides no
 * resolution: the same 1024x1024 grid as COM01/COM02/COM04. */
constexpr int kReferenceResolution = texture_blur::kReferenceResolution;

/** Signed `Distance` socket and `Falloff Size` socket ranges, in relative UV units of the
 * evaluated tile: the historical 32 px cap of the 1024 reference grid. A value of 1.0 spans the
 * full tile along that axis; the evaluator converts to pixels with the current grid extent, so
 * the same node keeps its appearance at any resolution. */
constexpr float kMaxDistanceUV = 32.0f / float(texture_units::kFallbackResolution);
constexpr float kMaxFalloffUV = 32.0f / float(texture_units::kFallbackResolution);

/** Maximum Threshold distance search: |distance| + falloff_size after clamping, in UV units. */
constexpr float kMaxSearchUV = kMaxDistanceUV + kMaxFalloffUV;

/** Tolerance for the half-open boundary test when converting relative UV sizes to whole pixel
 * offsets, protecting exact integer ratios (for example 2/1024 on a 1024 grid) from floating
 * point truncation. Mirrored by the GLSL emitter and the numpy reference. */
constexpr float kBoundaryEpsilon = 1e-4f;

/** Tolerance of the squared normalized distance test of circular windows. */
constexpr float kDistanceEpsilonSq = 1e-7f;

/** Method ids, identical to #eTex_DilateErodeMethod in DNA_texture_types.h. */
enum class Method : int {
  Step = 0,
  Distance = 1,
  Threshold = 2,
  Feather = 3,
};

inline bool method_is_valid(const int method)
{
  return method >= int(Method::Step) && method <= int(Method::Feather);
}

/** Falloff curve ids for Feather, matching `eTool_ProportionalFalloff` (PROP_*) of the
 * compositor falloff menu. */
enum class FalloffType : int {
  Smooth = 0,
  Sphere = 1,
  Root = 2,
  Sharp = 3,
  Linear = 4,
  InverseSquare = 7,
};

inline bool falloff_is_valid(const int type)
{
  return type == int(FalloffType::Smooth) || type == int(FalloffType::Sphere) ||
         type == int(FalloffType::Root) || type == int(FalloffType::Sharp) ||
         type == int(FalloffType::Linear) || type == int(FalloffType::InverseSquare);
}

/* `bNode::custom1` packs the method in the low bits and the Feather falloff curve above them.
 * The layout is shared by the node CPU evaluator, the RNA enum getters/setters and the GPU
 * code generator. */
constexpr int kMethodMask = 0x7;
constexpr int kFalloffShift = 4;
constexpr int kFalloffMask = 0xF;

/** Decode the method from the packed `custom1`, falling back to Step when invalid. */
inline int unpack_method(const int custom1)
{
  const int method = custom1 & kMethodMask;
  return method_is_valid(method) ? method : int(Method::Step);
}

/** Decode the Feather falloff curve from the packed `custom1`, falling back to Smooth. */
inline int unpack_falloff(const int custom1)
{
  const int falloff = (custom1 >> kFalloffShift) & kFalloffMask;
  return falloff_is_valid(falloff) ? falloff : int(FalloffType::Smooth);
}

/** Pack a method and a falloff curve into `custom1` (invalid values become defaults). */
inline int pack_properties(const int method, const int falloff)
{
  const int m = method_is_valid(method) ? method : int(Method::Step);
  const int f = falloff_is_valid(falloff) ? falloff : int(FalloffType::Smooth);
  return m | (f << kFalloffShift);
}

/** Signed distance (relative UV) clamped to the supported range. Non-finite values become the
 * identity. */
inline float clamp_distance(const float distance)
{
  if (!std::isfinite(distance)) {
    return 0.0f;
  }
  return std::clamp(distance, -kMaxDistanceUV, kMaxDistanceUV);
}

/** Falloff size (relative UV) clamped to the supported range; non-positive values become zero. */
inline float clamp_falloff(const float falloff)
{
  if (!std::isfinite(falloff) || !(falloff > 0.0f)) {
    return 0.0f;
  }
  return std::min(falloff, kMaxFalloffUV);
}

/** Number of whole pixel offsets covered by a relative size on an axis of `extent` cells. */
inline int covered_pixels(const float abs_size_uv, const int extent)
{
  const float px = abs_size_uv * float(texture_units::extent_or_fallback(extent));
  return int(std::floor(px + kBoundaryEpsilon));
}

/** Pixel radius of a signed relative distance on an axis of `extent` cells. */
inline float radius_pixels(const float distance_uv, const int extent)
{
  return std::abs(clamp_distance(distance_uv)) *
         float(texture_units::extent_or_fallback(extent));
}

inline bool is_dilate(const float distance)
{
  return distance > 0.0f;
}

/** Distance falloff curve of the compositor (`compute_distance_falloff`). `t` runs from 0 at
 * the center to 1 at the radius; the returned value decreases from 1 to 0. */
inline float falloff_curve(const int type, const float t)
{
  const float x = 1.0f - std::clamp(t, 0.0f, 1.0f);
  switch (type) {
    case int(FalloffType::Smooth):
      return 3.0f * x * x - 2.0f * x * x * x;
    case int(FalloffType::Sphere):
      return std::sqrt(std::max(0.0f, 2.0f * x - x * x));
    case int(FalloffType::Root):
      return std::sqrt(std::max(0.0f, x));
    case int(FalloffType::Sharp):
      return x * x;
    case int(FalloffType::InverseSquare):
      return x * (2.0f - x);
    case int(FalloffType::Linear):
    default:
      return x;
  }
}

/** Unnormalized Gaussian weight of Feather tap `i` for a pixel radius `radius_px`. Reuses
 * the COM01 Gaussian kernel (`math::filter_kernel_value`). */
inline float feather_weight(const int i, const float radius_px)
{
  if (!(radius_px > 0.0f)) {
    return i == 0 ? 1.0f : 0.0f;
  }
  return texture_blur::filter_weight(int(texture_blur::BlurFilter::Gauss),
                                     float(i) / radius_px);
}

/** Remap a signed distance to the Threshold mask value. */
inline float threshold_value(const float signed_distance,
                             const float distance,
                             const float falloff_size)
{
  const float f = std::max(falloff_size, 1e-6f);
  return std::clamp((signed_distance + distance) / f, 0.0f, 1.0f);
}

/** Square structuring element (Step): maximum for dilation, minimum for erosion. `distance` is
 * a signed relative UV size converted per axis with the grid extents `width` and `height`. */
template<typename Sample>
float step_sample(const float distance, const int width, const int height, Sample sample)
{
  const float d = clamp_distance(distance);
  const float ad = std::abs(d);
  const int nx = covered_pixels(ad, width);
  const int ny = covered_pixels(ad, height);
  if (nx <= 0 && ny <= 0) {
    return sample(0, 0);
  }
  const bool dilate = is_dilate(d);
  float value = sample(0, 0);
  for (int dy = -ny; dy <= ny; dy++) {
    for (int dx = -nx; dx <= nx; dx++) {
      const float v = sample(dx, dy);
      value = dilate ? std::max(value, v) : std::min(value, v);
    }
  }
  return value;
}

/** Circular structuring element (Distance): maximum for dilation, minimum for erosion. The
 * circle is defined in normalized UV space, so rectangular grids produce an ellipse in pixels
 * matching the same relative window. */
template<typename Sample>
float distance_sample(const float distance, const int width, const int height, Sample sample)
{
  const float d = clamp_distance(distance);
  const float ad = std::abs(d);
  const int nx = covered_pixels(ad, width);
  const int ny = covered_pixels(ad, height);
  if (nx <= 0 && ny <= 0) {
    return sample(0, 0);
  }
  const bool dilate = is_dilate(d);
  const float ext_w = float(texture_units::extent_or_fallback(width));
  const float ext_h = float(texture_units::extent_or_fallback(height));
  const float limit_sq = ad * ad + kDistanceEpsilonSq;
  float value = sample(0, 0);
  for (int dy = -ny; dy <= ny; dy++) {
    const float oy = float(dy) / ext_h;
    /* BF-P7: per-row tap range, corrected with the original inclusion predicate so the
     * visited tap set and order match the square-loop reference exactly. */
    const float rem = limit_sq - oy * oy;
    int dxr = rem <= 0.0f ? 0 : int(std::floor(std::sqrt(rem) * ext_w + kBoundaryEpsilon));
    dxr = std::min(dxr, nx);
    const auto included = [&](const int dx) {
      const float ox = float(dx) / ext_w;
      return ox * ox + oy * oy <= limit_sq;
    };
    while (dxr < nx && included(dxr + 1)) {
      dxr++;
    }
    while (dxr >= 0 && !included(dxr)) {
      dxr--;
    }
    for (int dx = -dxr; dx <= dxr; dx++) {
      const float v = sample(dx, dy);
      value = dilate ? std::max(value, v) : std::min(value, v);
    }
  }
  return value;
}

/** Distance Threshold: exact signed distance (in UV units) to the closest opposite-class pixel
 * inside the bounded search radius, remapped through #threshold_value. Distance zero is the
 * identity. */
template<typename Sample>
float threshold_sample(const float distance,
                       const float falloff_size,
                       const int width,
                       const int height,
                       Sample sample)
{
  const float d = clamp_distance(distance);
  const float center = sample(0, 0);
  if (d == 0.0f) {
    return center;
  }
  const float f = std::max(clamp_falloff(falloff_size), 1e-6f);
  const float search = std::abs(d) + f;
  const int nx = covered_pixels(search, width);
  const int ny = covered_pixels(search, height);
  const float ext_w = float(texture_units::extent_or_fallback(width));
  const float ext_h = float(texture_units::extent_or_fallback(height));
  const float limit_sq = search * search + kDistanceEpsilonSq;
  const bool is_masked = center > 0.5f;
  float best_sq = std::numeric_limits<float>::infinity();
  for (int dy = -ny; dy <= ny; dy++) {
    for (int dx = -nx; dx <= nx; dx++) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      const float ox = float(dx) / ext_w;
      const float oy = float(dy) / ext_h;
      const float d2 = ox * ox + oy * oy;
      if (d2 > limit_sq || d2 >= best_sq) {
        continue;
      }
      if ((sample(dx, dy) > 0.5f) != is_masked) {
        best_sq = d2;
      }
    }
  }
  float signed_distance;
  if (std::isfinite(best_sq)) {
    const float dist = std::sqrt(best_sq);
    signed_distance = is_masked ? dist : -dist;
  }
  else {
    signed_distance = is_masked ? (search + f) : -(search + f);
  }
  return threshold_value(signed_distance, d, f);
}

/** Distance Feather: the compositor separable morphological inverse distance mixed with a
 * Gaussian blur, composed exactly as horizontal then vertical 1D passes in one evaluation.
 * The horizontal and vertical taps are bounded per axis by `|distance|` in UV units. */
template<typename Sample>
float feather_sample(const float distance,
                     const int falloff_type,
                     const int width,
                     const int height,
                     Sample sample)
{
  const float d = clamp_distance(distance);
  const float ad = std::abs(d);
  const int nx = covered_pixels(ad, width);
  const int ny = covered_pixels(ad, height);
  if (nx <= 0 && ny <= 0) {
    return sample(0, 0);
  }
  const bool dilate = is_dilate(d);
  const float rx = radius_pixels(d, width);
  const float ry = radius_pixels(d, height);

  auto axis_inv_sum = [](const int count, const float radius_px) {
    float sum = feather_weight(0, radius_px);
    for (int i = 1; i <= count; i++) {
      sum += 2.0f * feather_weight(i, radius_px);
    }
    return sum > 0.0f ? 1.0f / sum : 1.0f;
  };
  const float inv_sum_x = axis_inv_sum(nx, rx);
  const float inv_sum_y = axis_inv_sum(ny, ry);
  auto weight_x = [&](const int i) { return feather_weight(i, rx) * inv_sum_x; };
  auto weight_y = [&](const int i) { return feather_weight(i, ry) * inv_sum_y; };
  auto falloff_x = [&](const int i) {
    return i == 0 ? 1.0f : falloff_curve(falloff_type, float(i) / rx);
  };
  auto falloff_y = [&](const int i) {
    return i == 0 ? 1.0f : falloff_curve(falloff_type, float(i) / ry);
  };
  auto transform = [&](const float v) { return dilate ? v : (1.0f - v); };

  /* One 1D horizontal pass in the F-space (F is the identity for dilation and 1 - v for
   * erosion, exactly like FUNCTION in compositor_morphological_distance_feather.glsl). */
  auto horizontal = [&](const int row) {
    const float t0 = transform(sample(0, row));
    float accum = t0 * weight_x(0);
    float limit = t0;
    float limit_falloff = 1.0f;
    for (int i = 1; i <= nx; i++) {
      const float wi = weight_x(i);
      const float fi = falloff_x(i);
      const float vp = transform(sample(i, row));
      const float vm = transform(sample(-i, row));
      accum += (vp + vm) * wi;
      const float fdp = vp * fi;
      if (fdp > limit) {
        limit = fdp;
        limit_falloff = fi;
      }
      const float fdm = vm * fi;
      if (fdm > limit) {
        limit = fdm;
        limit_falloff = fi;
      }
    }
    return accum * (1.0f - limit_falloff) + limit * limit_falloff;
  };

  /* Vertical pass over the horizontal results, already in F-space. */
  const float h0 = horizontal(0);
  float accum = h0 * weight_y(0);
  float limit = h0;
  float limit_falloff = 1.0f;
  for (int j = 1; j <= ny; j++) {
    const float wj = weight_y(j);
    const float fj = falloff_y(j);
    const float hp = horizontal(j);
    const float hm = horizontal(-j);
    accum += (hp + hm) * wj;
    const float fdp = hp * fj;
    if (fdp > limit) {
      limit = fdp;
      limit_falloff = fj;
    }
    const float fdm = hm * fj;
    if (fdm > limit) {
      limit = fdm;
      limit_falloff = fj;
    }
  }
  const float out_f = accum * (1.0f - limit_falloff) + limit * limit_falloff;
  return dilate ? out_f : (1.0f - out_f);
}

}  // namespace blender::texture_dilate_erode
