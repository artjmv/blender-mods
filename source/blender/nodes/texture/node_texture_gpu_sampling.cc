/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * CPU reference and GLSL shared library for Texture GPU sampling (task GPU04).
 */

#include "node_texture_gpu_sampling.hh"

#include <algorithm>
#include <climits>
#include <cmath>

namespace blender::tex_gpu_graph {

/* -------------------------------------------------------------------- */
/** \name Small helpers
 * \{ */

namespace {

int storage_halo(const ImageContract &contract)
{
  return (contract.halo > 0) ? contract.halo : 0;
}

long long floor_to_ll(double value)
{
  return static_cast<long long>(std::floor(value));
}

int clamp_ll_to_int(long long value)
{
  if (value < static_cast<long long>(INT_MIN)) {
    return INT_MIN;
  }
  if (value > static_cast<long long>(INT_MAX)) {
    return INT_MAX;
  }
  return static_cast<int>(value);
}

SampleRGBA sample_bilinear(const CpuImageSampler &sampler,
                           PixelPoint pixel,
                           InputRead read,
                           Extension ext_x,
                           Extension ext_y,
                           const PixelBounds &bounds)
{
  const long long ix0 = floor_to_ll(pixel.x);
  const long long iy0 = floor_to_ll(pixel.y);
  const double fx = pixel.x - static_cast<double>(ix0);
  const double fy = pixel.y - static_cast<double>(iy0);
  const double wx[2] = {1.0 - fx, fx};
  const double wy[2] = {1.0 - fy, fy};

  double sum[4] = {0.0, 0.0, 0.0, 0.0};
  for (int j = 0; j < 2; j++) {
    for (int i = 0; i < 2; i++) {
      const long long ix = ix0 + i;
      const long long iy = iy0 + j;
      bool valid_x = true;
      bool valid_y = true;
      const int rx = resolve_tap_index(
          ix, sampler.contract().width, bounds.min_x, bounds.max_x, ext_x, &valid_x);
      const int ry = resolve_tap_index(
          iy, sampler.contract().height, bounds.min_y, bounds.max_y, ext_y, &valid_y);
      if (!valid_x || !valid_y) {
        continue;
      }
      const SampleRGBA tap = sampler.fetch(
          rx, ry, bounds, Extension::Clip, Extension::Clip);
      const double w = wx[i] * wy[j];
      for (int c = 0; c < 4; c++) {
        sum[c] += w * tap.v[c];
      }
    }
  }
  SampleRGBA result;
  for (int c = 0; c < 4; c++) {
    result.v[c] = sum[c];
  }
  return result;
}

}  // namespace

/** \} */

/* -------------------------------------------------------------------- */
/** \name Pixel / storage addressing
 * \{ */

int stored_width(const ImageContract &contract)
{
  return contract.width + 2 * storage_halo(contract);
}

int stored_height(const ImageContract &contract)
{
  return contract.height + 2 * storage_halo(contract);
}

int effective_halo(const ImageContract &contract, InputRead read)
{
  if (read != InputRead::Halo) {
    return 0;
  }
  return storage_halo(contract);
}

PixelBounds valid_pixel_bounds(const ImageContract &contract, InputRead read)
{
  const int halo = effective_halo(contract, read);
  PixelBounds bounds;
  bounds.min_x = -halo;
  bounds.min_y = -halo;
  bounds.max_x = contract.width + halo;
  bounds.max_y = contract.height + halo;
  return bounds;
}

int nominal_to_storage_index(int nominal_index, int halo)
{
  return nominal_index + std::max(halo, 0);
}

int storage_to_nominal_index(int storage_index, int halo)
{
  return storage_index - std::max(halo, 0);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Coordinate conventions
 * \{ */

Uv pixel_center_to_uv(PixelPoint pixel, int width, int height)
{
  Uv uv;
  if (width > 0) {
    uv.u = (pixel.x + 0.5) / static_cast<double>(width);
  }
  if (height > 0) {
    uv.v = (pixel.y + 0.5) / static_cast<double>(height);
  }
  return uv;
}

PixelPoint uv_to_pixel_center(Uv uv, int width, int height)
{
  PixelPoint pixel;
  pixel.x = uv.u * static_cast<double>(width) - 0.5;
  pixel.y = uv.v * static_cast<double>(height) - 0.5;
  return pixel;
}

Uv coordinate_to_uv(const Domain &domain, Coord2 coordinate)
{
  Uv uv;
  if (domain.kind == DomainKind::Image2D) {
    /* Image2D coordinates are already normalized UV supplied by sockets. */
    uv.u = coordinate.x;
    uv.v = coordinate.y;
    return uv;
  }
  const double span_x = static_cast<double>(domain.x_max) - static_cast<double>(domain.x_min);
  const double span_y = static_cast<double>(domain.y_max) - static_cast<double>(domain.y_min);
  uv.u = (span_x != 0.0) ?
             (coordinate.x - static_cast<double>(domain.x_min)) / span_x :
             0.0;
  uv.v = (span_y != 0.0) ?
             (coordinate.y - static_cast<double>(domain.y_min)) / span_y :
             0.0;
  return uv;
}

Coord2 uv_to_coordinate(const Domain &domain, Uv uv)
{
  Coord2 coordinate;
  if (domain.kind == DomainKind::Image2D) {
    coordinate.x = uv.u;
    coordinate.y = uv.v;
    return coordinate;
  }
  const double span_x = static_cast<double>(domain.x_max) - static_cast<double>(domain.x_min);
  const double span_y = static_cast<double>(domain.y_max) - static_cast<double>(domain.y_min);
  coordinate.x = static_cast<double>(domain.x_min) + uv.u * span_x;
  coordinate.y = static_cast<double>(domain.y_min) + uv.v * span_y;
  return coordinate;
}

PixelPoint coordinate_to_pixel_center(const Domain &domain,
                                      int width,
                                      int height,
                                      Coord2 coordinate)
{
  return uv_to_pixel_center(coordinate_to_uv(domain, coordinate), width, height);
}

Coord2 pixel_center_to_coordinate(const Domain &domain,
                                  int width,
                                  int height,
                                  PixelPoint pixel)
{
  return uv_to_coordinate(domain, pixel_center_to_uv(pixel, width, height));
}

PixelScale pixel_scale(const Domain &domain, int width, int height)
{
  PixelScale scale;
  if (domain.kind == DomainKind::Image2D) {
    if (width > 0) {
      scale.x = 1.0 / static_cast<double>(width);
    }
    if (height > 0) {
      scale.y = 1.0 / static_cast<double>(height);
    }
    return scale;
  }
  if (width > 0) {
    scale.x = (static_cast<double>(domain.x_max) - static_cast<double>(domain.x_min)) /
              static_cast<double>(width);
  }
  if (height > 0) {
    scale.y = (static_cast<double>(domain.y_max) - static_cast<double>(domain.y_min)) /
              static_cast<double>(height);
  }
  return scale;
}

Uv radius_pixels_to_uv(double radius_px, int width, int height)
{
  Uv uv;
  if (width > 0) {
    uv.u = radius_px / static_cast<double>(width);
  }
  if (height > 0) {
    uv.v = radius_px / static_cast<double>(height);
  }
  return uv;
}

Coord2 radius_pixels_to_domain(const Domain &domain,
                               int width,
                               int height,
                               double radius_px)
{
  const PixelScale scale = pixel_scale(domain, width, height);
  Coord2 result;
  result.x = radius_px * scale.x;
  result.y = radius_px * scale.y;
  return result;
}

DomainRect neighborhood_domain_rect(const Domain &domain,
                                    int width,
                                    int height,
                                    Coord2 center,
                                    double radius_px)
{
  const Coord2 radius = radius_pixels_to_domain(domain, width, height, radius_px);
  DomainRect rect;
  rect.x_min = center.x - radius.x;
  rect.x_max = center.x + radius.x;
  rect.y_min = center.y - radius.y;
  rect.y_max = center.y + radius.y;
  return rect;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Border extension
 * \{ */

int resolve_tap_index(long long index,
                      int nominal_size,
                      int lo,
                      int hi_exclusive,
                      Extension extension,
                      bool *r_valid)
{
  if (r_valid) {
    *r_valid = true;
  }
  switch (extension) {
    case Extension::Clip: {
      if (index < static_cast<long long>(lo) || index >= static_cast<long long>(hi_exclusive)) {
        if (r_valid) {
          *r_valid = false;
        }
        return 0;
      }
      return clamp_ll_to_int(index);
    }
    case Extension::Extend: {
      if (hi_exclusive <= lo) {
        if (r_valid) {
          *r_valid = false;
        }
        return 0;
      }
      const long long clamped = std::min(
          std::max(index, static_cast<long long>(lo)),
          static_cast<long long>(hi_exclusive - 1));
      return clamp_ll_to_int(clamped);
    }
    case Extension::Repeat: {
      if (nominal_size <= 0) {
        if (r_valid) {
          *r_valid = false;
        }
        return 0;
      }
      long long wrapped = index % static_cast<long long>(nominal_size);
      if (wrapped < 0) {
        wrapped += nominal_size;
      }
      return static_cast<int>(wrapped);
    }
  }
  if (r_valid) {
    *r_valid = false;
  }
  return 0;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name CPU reference sampler
 * \{ */

CpuImageSampler::CpuImageSampler(const ImageContract &contract, const float *storage_rgba)
    : contract_(contract), storage_(storage_rgba)
{
  valid_ = storage_rgba != nullptr && validate_contract(contract, nullptr);
  if (!valid_) {
    return;
  }
  const int halo = storage_halo(contract);
  const long long sw = static_cast<long long>(contract.width) + 2LL * halo;
  const long long sh = static_cast<long long>(contract.height) + 2LL * halo;
  if (sw > INT_MAX || sh > INT_MAX) {
    valid_ = false;
    return;
  }
  stored_width_ = static_cast<int>(sw);
  stored_height_ = static_cast<int>(sh);
  channels_ = channel_count(contract.channels);
}

SampleRGBA CpuImageSampler::fetch_tap(long long nominal_x,
                                      long long nominal_y,
                                      const PixelBounds &bounds,
                                      Extension ext_x,
                                      Extension ext_y) const
{
  SampleRGBA result;
  if (!valid_) {
    return result;
  }
  bool valid_x = true;
  bool valid_y = true;
  const int rx = resolve_tap_index(
      nominal_x, contract_.width, bounds.min_x, bounds.max_x, ext_x, &valid_x);
  const int ry = resolve_tap_index(
      nominal_y, contract_.height, bounds.min_y, bounds.max_y, ext_y, &valid_y);
  if (!valid_x || !valid_y) {
    return result;
  }
  const int halo = storage_halo(contract_);
  const int sx = rx + halo;
  const int sy = ry + halo;
  if (sx < 0 || sx >= stored_width_ || sy < 0 || sy >= stored_height_) {
    return result;
  }
  const size_t offset = (static_cast<size_t>(sy) * static_cast<size_t>(stored_width_) +
                         static_cast<size_t>(sx)) *
                        4;
  for (int c = 0; c < 4; c++) {
    result.v[c] = (c < channels_) ? static_cast<double>(storage_[offset + c]) : 0.0;
  }
  return result;
}

SampleRGBA CpuImageSampler::fetch(int nominal_x,
                                  int nominal_y,
                                  const PixelBounds &bounds,
                                  Extension ext_x,
                                  Extension ext_y) const
{
  return fetch_tap(nominal_x, nominal_y, bounds, ext_x, ext_y);
}

SampleRGBA CpuImageSampler::sample_pixel_center(PixelPoint pixel,
                                                InputRead read,
                                                Interpolation interpolation,
                                                Extension ext_x,
                                                Extension ext_y) const
{
  SampleRGBA result;
  if (!valid_) {
    return result;
  }
  const PixelBounds bounds = valid_pixel_bounds(contract_, read);

  if (interpolation == Interpolation::Nearest) {
    const long long ix = floor_to_ll(pixel.x + 0.5);
    const long long iy = floor_to_ll(pixel.y + 0.5);
    return fetch_tap(ix, iy, bounds, ext_x, ext_y);
  }

  if (interpolation == Interpolation::Bilinear) {
    return sample_bilinear(*this, pixel, read, ext_x, ext_y, bounds);
  }

  /* Uniform cubic B-spline bicubic, matching the existing compute sampler. */
  const long long ix0 = floor_to_ll(pixel.x);
  const long long iy0 = floor_to_ll(pixel.y);
  const double tx = pixel.x - static_cast<double>(ix0);
  const double ty = pixel.y - static_cast<double>(iy0);
  const double tx2 = tx * tx;
  const double tx3 = tx2 * tx;
  const double ty2 = ty * ty;
  const double ty3 = ty2 * ty;
  const double wx[4] = {(-tx3 + 3.0 * tx2 - 3.0 * tx + 1.0) / 6.0,
                        (3.0 * tx3 - 6.0 * tx2 + 4.0) / 6.0,
                        (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0) / 6.0,
                        tx3 / 6.0};
  const double wy[4] = {(-ty3 + 3.0 * ty2 - 3.0 * ty + 1.0) / 6.0,
                        (3.0 * ty3 - 6.0 * ty2 + 4.0) / 6.0,
                        (-3.0 * ty3 + 3.0 * ty2 + 3.0 * ty + 1.0) / 6.0,
                        ty3 / 6.0};

  double sum[4] = {0.0, 0.0, 0.0, 0.0};
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      const SampleRGBA tap = fetch_tap(ix0 - 1 + i, iy0 - 1 + j, bounds, ext_x, ext_y);
      const double w = wx[i] * wy[j];
      for (int c = 0; c < 4; c++) {
        sum[c] += w * tap.v[c];
      }
    }
  }
  for (int c = 0; c < 4; c++) {
    result.v[c] = sum[c];
  }
  return result;
}

SampleRGBA CpuImageSampler::sample_uv(Uv uv,
                                      InputRead read,
                                      Interpolation interpolation,
                                      Extension ext_x,
                                      Extension ext_y) const
{
  return sample_pixel_center(uv_to_pixel_center(uv, contract_.width, contract_.height),
                             read,
                             interpolation,
                             ext_x,
                             ext_y);
}

SampleRGBA CpuImageSampler::sample_coordinate(Coord2 coordinate,
                                              InputRead read,
                                              Interpolation interpolation,
                                              Extension ext_x,
                                              Extension ext_y) const
{
  return sample_pixel_center(
      coordinate_to_pixel_center(contract_.domain, contract_.width, contract_.height, coordinate),
      read,
      interpolation,
      ext_x,
      ext_y);
}

void fill_reference_grid(const CpuImageSampler &source,
                         float *out_rgba,
                         int out_width,
                         int out_height,
                         InputRead read,
                         Interpolation interpolation,
                         Extension ext_x,
                         Extension ext_y)
{
  if (!out_rgba || out_width <= 0 || out_height <= 0) {
    return;
  }
  for (int y = 0; y < out_height; y++) {
    for (int x = 0; x < out_width; x++) {
      const SampleRGBA sample = source.sample_pixel_center(
          PixelPoint{static_cast<double>(x), static_cast<double>(y)},
          read,
          interpolation,
          ext_x,
          ext_y);
      float *dst = out_rgba + (static_cast<size_t>(y) * static_cast<size_t>(out_width) +
                               static_cast<size_t>(x)) *
                                  4;
      for (int c = 0; c < 4; c++) {
        dst[c] = static_cast<float>(sample.v[c]);
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU shader library
 * \{ */

const char *glsl_library()
{
  /* Keep this source plain GLSL without a version header so compute kernels can append it
   * after their existing helpers. Enum values match node_texture_gpu_graph.hh:
   * InputRead: Aligned=0, Remapped=1, Halo=2, Whole=3
   * Interpolation: Nearest=0, Bilinear=1, Bicubic=2
   * Extension: Clip=0, Extend=1, Repeat=2
   */
  static const char *library = R"GLSL(
/* Enum mapping shared with node_texture_gpu_graph.hh:
 * InputRead: Aligned=0, Remapped=1, Halo=2, Whole=3
 * Interpolation: Nearest=0, Bilinear=1, Bicubic=2
 * Extension: Clip=0, Extend=1, Repeat=2
 */
int bl_ts_storage_halo(int halo)
{
  return max(halo, 0);
}

int bl_ts_read_halo(int halo, int read)
{
  /* Only InputRead::Halo exposes the stored halo ring. */
  return (read == 2) ? max(halo, 0) : 0;
}

ivec2 bl_ts_stored_size(ivec2 nominal_size, int halo)
{
  int h = bl_ts_storage_halo(halo);
  return nominal_size + ivec2(2 * h);
}

ivec2 bl_ts_nominal_to_storage(ivec2 nominal, int halo)
{
  return nominal + ivec2(bl_ts_storage_halo(halo));
}

ivec2 bl_ts_storage_to_nominal(ivec2 storage, int halo)
{
  return storage - ivec2(bl_ts_storage_halo(halo));
}

ivec4 bl_ts_valid_bounds(ivec2 nominal_size, int halo, int read)
{
  int h = bl_ts_read_halo(halo, read);
  return ivec4(-h, -h, nominal_size.x + h, nominal_size.y + h);
}

int bl_ts_wrap_index(int value, int period)
{
  if (period <= 0) {
    return 0;
  }
  int q = value / period;
  int r = value - q * period;
  if (r < 0) {
    r += period;
  }
  return r;
}

int bl_ts_resolve_index(int index, int nominal_size, int lo, int hi_exclusive, int extension, out bool valid)
{
  valid = true;
  if (extension == 0) {
    /* Clip: zero outside the valid rectangle. */
    if (index < lo || index >= hi_exclusive) {
      valid = false;
      return 0;
    }
    return index;
  }
  if (extension == 1) {
    /* Extend: clamp to the valid rectangle. */
    return clamp(index, lo, hi_exclusive - 1);
  }
  /* Repeat: wrap with the nominal image size as period so halos stay seamless. */
  return bl_ts_wrap_index(index, nominal_size);
}

vec2 bl_ts_pixel_center_to_uv(vec2 pixel, vec2 size)
{
  return (pixel + vec2(0.5)) / size;
}

vec2 bl_ts_uv_to_pixel_center(vec2 uv, vec2 size)
{
  return uv * size - vec2(0.5);
}

vec2 bl_ts_pixel_scale(vec2 domain_min, vec2 domain_max, vec2 size)
{
  return (domain_max - domain_min) / size;
}

vec2 bl_ts_coordinate_to_uv(vec2 co, vec2 domain_min, vec2 domain_max)
{
  return (co - domain_min) / (domain_max - domain_min);
}

vec2 bl_ts_uv_to_coordinate(vec2 uv, vec2 domain_min, vec2 domain_max)
{
  return domain_min + uv * (domain_max - domain_min);
}

vec2 bl_ts_coordinate_to_pixel_center(vec2 co, vec2 domain_min, vec2 domain_max, vec2 size)
{
  return bl_ts_uv_to_pixel_center(bl_ts_coordinate_to_uv(co, domain_min, domain_max), size);
}

vec2 bl_ts_pixel_center_to_coordinate(vec2 pixel, vec2 domain_min, vec2 domain_max, vec2 size)
{
  return bl_ts_uv_to_coordinate(bl_ts_pixel_center_to_uv(pixel, size), domain_min, domain_max);
}

vec2 bl_ts_radius_pixels_to_uv(float radius_px, vec2 size)
{
  return vec2(radius_px) / size;
}

vec2 bl_ts_radius_pixels_to_domain(float radius_px, vec2 domain_min, vec2 domain_max, vec2 size)
{
  return vec2(radius_px) * bl_ts_pixel_scale(domain_min, domain_max, size);
}

vec4 bl_ts_fetch(sampler2D tex, ivec2 nominal, ivec2 nominal_size, int halo, ivec4 bounds, int ext_x, int ext_y)
{
  bool valid_x;
  bool valid_y;
  int rx = bl_ts_resolve_index(nominal.x, nominal_size.x, bounds.x, bounds.z, ext_x, valid_x);
  int ry = bl_ts_resolve_index(nominal.y, nominal_size.y, bounds.y, bounds.w, ext_y, valid_y);
  if (!valid_x || !valid_y) {
    return vec4(0.0);
  }
  ivec2 storage = bl_ts_nominal_to_storage(ivec2(rx, ry), halo);
  return texelFetch(tex, storage, 0);
}

vec4 bl_ts_bspline_weights(float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  return vec4((-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0,
              (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
              (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
              t3 / 6.0);
}

vec4 bl_ts_sample_pixel_center(sampler2D tex, vec2 pixel, ivec2 nominal_size, int halo, int read, int interpolation, int ext_x, int ext_y)
{
  ivec4 bounds = bl_ts_valid_bounds(nominal_size, halo, read);
  if (interpolation == 0) {
    ivec2 index = ivec2(floor(pixel + vec2(0.5)));
    return bl_ts_fetch(tex, index, nominal_size, halo, bounds, ext_x, ext_y);
  }
  if (interpolation == 1) {
    float ix0 = floor(pixel.x);
    float iy0 = floor(pixel.y);
    float fx = pixel.x - ix0;
    float fy = pixel.y - iy0;
    ivec2 base = ivec2(int(ix0), int(iy0));
    vec4 sum = vec4(0.0);
    for (int j = 0; j < 2; j++) {
      float wy = (j == 0) ? (1.0 - fy) : fy;
      for (int i = 0; i < 2; i++) {
        float wx = (i == 0) ? (1.0 - fx) : fx;
        vec4 tap = bl_ts_fetch(tex, base + ivec2(i, j), nominal_size, halo, bounds, ext_x, ext_y);
        sum += (wx * wy) * tap;
      }
    }
    return sum;
  }
  float ix0 = floor(pixel.x);
  float iy0 = floor(pixel.y);
  float tx = pixel.x - ix0;
  float ty = pixel.y - iy0;
  ivec2 base = ivec2(int(ix0), int(iy0));
  vec4 wx = bl_ts_bspline_weights(tx);
  vec4 wy = bl_ts_bspline_weights(ty);
  vec4 sum = vec4(0.0);
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      vec4 tap = bl_ts_fetch(tex, base + ivec2(i - 1, j - 1), nominal_size, halo, bounds, ext_x, ext_y);
      sum += (wx[i] * wy[j]) * tap;
    }
  }
  return sum;
}

vec4 bl_ts_sample_coordinate(sampler2D tex, vec2 co, vec2 domain_min, vec2 domain_max, ivec2 nominal_size, int halo, int read, int interpolation, int ext_x, int ext_y)
{
  vec2 pixel = bl_ts_coordinate_to_pixel_center(co, domain_min, domain_max, vec2(nominal_size));
  return bl_ts_sample_pixel_center(tex, pixel, nominal_size, halo, read, interpolation, ext_x, ext_y);
}

vec4 bl_ts_sample_uv(sampler2D tex, vec2 uv, ivec2 nominal_size, int halo, int read, int interpolation, int ext_x, int ext_y)
{
  vec2 pixel = bl_ts_uv_to_pixel_center(uv, vec2(nominal_size));
  return bl_ts_sample_pixel_center(tex, pixel, nominal_size, halo, read, interpolation, ext_x, ext_y);
}
)GLSL";
  return library;
}

/** \} */

}  // namespace blender::tex_gpu_graph
