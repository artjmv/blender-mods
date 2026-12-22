/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Sampling contract for the native GPU Texture evaluator (task GPU04).
 *
 * This file defines the coordinate conventions, border extension rules and CPU reference
 * implementation shared by the GPU shaders and the tests of the Texture Node Editor:
 *
 * - Pixel centers are at integer coordinates: nominal pixel `(i, j)` has its center at
 *   `(i, j)` and normalized coordinates `((i + 0.5) / width, (j + 0.5) / height)`.
 * - Intermediate images with a halo store `width + 2 * halo` by `height + 2 * halo` pixels.
 *   Nominal index `i` maps to storage index `i + halo`. Reads with #InputRead::Halo see the
 *   halo ring as valid data; other read kinds are limited to the nominal rectangle.
 * - #Extension::Clip samples outside the valid rectangle as transparent black (zero),
 *   #Extension::Extend clamps to the nearest valid edge pixel and #Extension::Repeat wraps
 *   with the nominal image dimensions as period. Repeat wraps the *nominal* size even when
 *   the input stores a halo, so tileable neighbors stay continuous across the tile seam.
 * - #Interpolation::Bicubic uses the same uniform cubic B-spline weights as the existing
 *   Blender compute evaluator and compositor bicubic sampler.
 *
 * The CPU implementation is an exact (double precision) reference for tests and for future
 * GPU05 dispatch validation. Like `node_texture_gpu_graph.hh`, this file has no Blender
 * dependencies and is plain C++17. The matching GLSL library is returned as a string by
 * #glsl_library() and is tested for structural sanity only; GPU execution still needs the
 * integrator build.
 */

#pragma once

#include "node_texture_gpu_graph.hh"

#include <cstddef>
#include <string>
#include <vector>

namespace blender::tex_gpu_graph {

struct Uv {
  double u = 0.0;
  double v = 0.0;
};

struct PixelPoint {
  double x = 0.0;
  double y = 0.0;
};

struct Coord2 {
  double x = 0.0;
  double y = 0.0;
};

struct PixelScale {
  double x = 1.0;
  double y = 1.0;
};

/** Half-open nominal pixel rectangle `[min_x, max_x) x [min_y, max_y)`. */
struct PixelBounds {
  int min_x = 0;
  int min_y = 0;
  int max_x = 0;
  int max_y = 0;

  bool operator==(const PixelBounds &other) const
  {
    return min_x == other.min_x && min_y == other.min_y && max_x == other.max_x &&
           max_y == other.max_y;
  }
};

struct DomainRect {
  double x_min = 0.0;
  double x_max = 0.0;
  double y_min = 0.0;
  double y_max = 0.0;
};

/** Straight RGBA sample. Channels not stored by the contract are zero. */
struct SampleRGBA {
  double v[4] = {0.0, 0.0, 0.0, 0.0};
};

/** \name Pixel / storage addressing
 * \{ */

int stored_width(const ImageContract &contract);
int stored_height(const ImageContract &contract);

/**
 * Halo pixels visible to a read. Only #InputRead::Halo exposes the stored halo ring.
 * #RADIUS_UNBOUNDED is not a storage size; it is treated as zero here and callers must
 * resolve unbounded dependencies to #InputRead::Whole or to a concrete pixel radius.
 */
int effective_halo(const ImageContract &contract, InputRead read);

/** Valid nominal pixel rectangle for a read kind (half-open). */
PixelBounds valid_pixel_bounds(const ImageContract &contract, InputRead read);

/** Nominal pixel index to storage index (`+ halo`). */
int nominal_to_storage_index(int nominal_index, int halo);
/** Storage index to nominal pixel index (`- halo`). */
int storage_to_nominal_index(int storage_index, int halo);

/** \} */

/** \name Coordinate conventions
 * \{ */

/** Continuous pixel-center coordinates to normalized texture coordinates. */
Uv pixel_center_to_uv(PixelPoint pixel, int width, int height);
/** Normalized texture coordinates to continuous pixel-center coordinates. */
PixelPoint uv_to_pixel_center(Uv uv, int width, int height);

/** Domain coordinates to normalized texture coordinates. */
Uv coordinate_to_uv(const Domain &domain, Coord2 coordinate);
/** Normalized texture coordinates to domain coordinates. */
Coord2 uv_to_coordinate(const Domain &domain, Uv uv);

/** Domain coordinates to continuous pixel-center coordinates. */
PixelPoint coordinate_to_pixel_center(const Domain &domain, int width, int height, Coord2 coordinate);
/** Continuous pixel-center coordinates to domain coordinates. */
Coord2 pixel_center_to_coordinate(const Domain &domain,
                                  int width,
                                  int height,
                                  PixelPoint pixel);

/** Size of one nominal pixel in domain coordinates. */
PixelScale pixel_scale(const Domain &domain, int width, int height);

/** Pixel radius expressed as a normalized UV offset. */
Uv radius_pixels_to_uv(double radius_px, int width, int height);
/** Pixel radius expressed as a domain-space offset. */
Coord2 radius_pixels_to_domain(const Domain &domain,
                               int width,
                               int height,
                               double radius_px);

/** Domain-space square covered by a pixel radius around \a center. */
DomainRect neighborhood_domain_rect(const Domain &domain,
                                    int width,
                                    int height,
                                    Coord2 center,
                                    double radius_px);

/** \} */

/** \name Border extension
 * \{ */

/**
 * Resolve one integer tap index along one axis.
 *
 * \param index: nominal pixel index requested (may be far outside the valid rectangle).
 * \param nominal_size: nominal image dimension on this axis (period for #Extension::Repeat).
 * \param lo, hi_exclusive: valid nominal range for the read kind.
 * \param r_valid: set to false only when Clip samples outside `[lo, hi_exclusive)`.
 * \return resolved nominal index. For Repeat the result is in `[0, nominal_size)`, which is
 *         always inside the valid range for a halo or nominal rectangle.
 */
int resolve_tap_index(long long index,
                      int nominal_size,
                      int lo,
                      int hi_exclusive,
                      Extension extension,
                      bool *r_valid);

/** \} */

/** \name CPU reference sampler
 * \{ */

/**
 * Double-precision reference sampler over an RGBA32F storage buffer (4 floats per stored
 * texel). The buffer layout is row-major with `stored_width(contract)` x
 * `stored_height(contract)` texels starting at nominal pixel `-halo`.
 *
 * The sampler is read-only and does not allocate. It is intended for unit tests and as the
 * CPU oracle for GPU05 dispatch validation.
 */
class CpuImageSampler {
 public:
  CpuImageSampler(const ImageContract &contract, const float *storage_rgba);

  bool valid() const
  {
    return valid_;
  }
  const ImageContract &contract() const
  {
    return contract_;
  }

  /** Fetch one nominal pixel with border extension applied. */
  SampleRGBA fetch(int nominal_x,
                   int nominal_y,
                   const PixelBounds &bounds,
                   Extension ext_x,
                   Extension ext_y) const;

  /** Sample at a continuous pixel-center coordinate. */
  SampleRGBA sample_pixel_center(PixelPoint pixel,
                                 InputRead read,
                                 Interpolation interpolation,
                                 Extension ext_x,
                                 Extension ext_y) const;

  /** Sample at normalized texture coordinates. */
  SampleRGBA sample_uv(Uv uv,
                       InputRead read,
                       Interpolation interpolation,
                       Extension ext_x,
                       Extension ext_y) const;

  /** Sample at domain coordinates. */
  SampleRGBA sample_coordinate(Coord2 coordinate,
                               InputRead read,
                               Interpolation interpolation,
                               Extension ext_x,
                               Extension ext_y) const;

 private:
  SampleRGBA fetch_tap(long long nominal_x,
                       long long nominal_y,
                       const PixelBounds &bounds,
                       Extension ext_x,
                       Extension ext_y) const;

  ImageContract contract_;
  const float *storage_ = nullptr;
  int stored_width_ = 0;
  int stored_height_ = 0;
  int channels_ = 4;
  bool valid_ = false;
};

/**
 * Fill a nominal grid with reference samples at each pixel center, RGBA float per pixel.
 * `out_rgba` must hold `out_width * out_height * 4` floats. Used by tests and as expected
 * data for downstream neighborhood passes.
 */
void fill_reference_grid(const CpuImageSampler &source,
                         float *out_rgba,
                         int out_width,
                         int out_height,
                         InputRead read,
                         Interpolation interpolation,
                         Extension ext_x,
                         Extension ext_y);

/** \} */

/** \name GPU shader library
 * \{ */

/**
 * GLSL source of the sampling helpers, all prefixed `bl_ts_`. The string is plain text with
 * no preprocessor directives or version header so it can be appended to a compute kernel
 * after its existing sampling helpers. Functions take enum values as `int`.
 */
const char *glsl_library();

/** \} */

}  // namespace blender::tex_gpu_graph
