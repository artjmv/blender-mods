/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared procedural Shape library (GEN01 extension).
 *
 * This header is the single C++ reference implementation of the 33 procedural 2D shapes
 * (plus the legacy `Pentagon` enum id 4). The same formulas are mirrored by the shared GLSL
 * library in `node_texture_shape_glsl.hh` and by the Cycles device code in
 * `intern/cycles/kernel/svm/shape.h`. Keeping the three in sync guarantees CPU/GPU/Cycles
 * parity.
 *
 * Coordinate conventions
 * ----------------------
 * - `Vector` samples the continuous texture coordinate space (period 2 in Tileable mode).
 * - Local displacement = coord - Position, folded to [-1, 1) per enabled Tileable axis.
 * - Rotation is applied as an inverse 2D rotation of the displacement (counter-clockwise
 *   shape rotation).
 * - `Size` holds the X/Y semiaxes in coordinate units. `u = rotated_displacement / Size` is
 *   the normalized local space in which all shape formulas are evaluated. Unless stated
 *   otherwise, a shape fills `[-1, 1]` in `u`.
 * - `Softness` is expressed in coordinate units and widens the signed distance transition.
 *
 * Output contract
 * ---------------
 * - Mask: normalized coverage in [0, 1]. For boundary/SDF shapes it is derived from the
 *   signed distance with `Softness`. For height-profile shapes it is `clamp(Height, 0, 1)`.
 *   For gradients it is the normalized gradient value.
 * - Distance: signed distance field (negative inside, zero contour, positive outside) in
 *   normalized `u` units for SDF shapes. It is NOT clamped to [0, 1]. Approximate SDFs are
 *   documented per shape below. For profile shapes without a natural boundary (Gaussian) it
 *   is the unsigned radial field `r` (0 at the center). For gradients it is the documented
 *   scalar field coordinate (can be negative and unbounded). For Wave it is the approximate
 *   signed distance to the wave band.
 * - Height: profile height. Boundary shapes output their mask; profile shapes output the
 *   raw profile (scaled by `Profile Height`, not clamped to 1); gradients output their mask.
 * - Local Vector: `(u.x, u.y, 0)` in normalized local space after Position/Scale/Rotation.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>

#include "DNA_texture_types.h"

/* GEN02 Polygon shared constants/wrapping (single source of truth for polygon angular constants). */
#include "node_texture_polygon_math.hh"

namespace blender {
namespace texture_shape {

constexpr double PI_D = 3.14159265358979323846;

/** Socket indices of the fixed Shape node socket template. */
enum ShapeSocket : int {
  SH_SOCK_VECTOR = 0,
  SH_SOCK_POSITION = 1,
  SH_SOCK_SIZE = 2,
  SH_SOCK_ROTATION = 3,
  SH_SOCK_SOFTNESS = 4,
  SH_SOCK_SIDES = 5,
  SH_SOCK_POINTS = 6,
  SH_SOCK_INNER_RADIUS = 7,
  SH_SOCK_OUTER_RADIUS = 8,
  SH_SOCK_ROUNDNESS = 9,
  SH_SOCK_CORNER_RADIUS = 10,
  SH_SOCK_THICKNESS = 11,
  SH_SOCK_START_ANGLE = 12,
  SH_SOCK_SWEEP_ANGLE = 13,
  SH_SOCK_OFFSET = 14,
  SH_SOCK_FALLOFF = 15,
  SH_SOCK_PROFILE_HEIGHT = 16,
  SH_SOCK_SHARPNESS = 17,
  SH_SOCK_SIGMA = 18,
  SH_SOCK_INTENSITY = 19,
  SH_SOCK_PHASE = 20,
  SH_SOCK_REPETITIONS = 21,
  SH_SOCK_FREQUENCY = 22,
  SH_SOCK_AMPLITUDE = 23,
  SH_SOCK_CONTRAST = 24,
  SH_SOCK_DISTRIBUTION = 25,
  SH_SOCK_EXPONENT = 26,
  SH_SOCK_BEVEL_WIDTH = 27,
  SH_SOCK_BEVEL_PROFILE = 28,
  SH_SOCK_HEAD_WIDTH = 29,
  SH_SOCK_HEAD_LENGTH = 30,
  SH_SOCK_SHAFT_WIDTH = 31,
  SH_SOCK_COUNT = 32,
};

/** Wrap a coordinate into [-1, 1) using a period of two coordinate units. */
inline float wrap_axis(const float value)
{
  return texture_polygon::wrap_axis(value);
}

inline float safe_eps(const float v, const float eps = 1.0e-6f)
{
  return v > eps ? v : eps;
}

inline float smooth_step01(const float t)
{
  const float c = std::clamp(t, 0.0f, 1.0f);
  return c * c * (3.0f - 2.0f * c);
}

/** All procedural parameters of a Shape evaluation (socket values). */
struct ShapeParams {
  int shape = TEX_SHAPE_CIRCLE;
  int tile_flags = 0;
  float position_x = 0.0f;
  float position_y = 0.0f;
  float size_x = 0.5f;
  float size_y = 0.5f;
  float rotation = 0.0f;
  float softness = 0.02f;
  float sides = 6.0f;
  float points = 5.0f;
  float inner_radius = 0.5f;
  float outer_radius = 1.0f;
  float roundness = 0.0f;
  float corner_radius = 0.25f;
  float thickness = 0.25f;
  float start_angle = 0.0f;
  float sweep_angle = float(PI_D);
  float offset = 0.0f;
  float falloff = 1.0f;
  float profile_height = 1.0f;
  float sharpness = 2.0f;
  float sigma = 0.25f;
  float intensity = 1.0f;
  float phase = 0.0f;
  float repetitions = 4.0f;
  float frequency = 2.0f;
  float amplitude = 0.25f;
  float contrast = 0.5f;
  float distribution = 0.5f;
  float exponent = 2.0f;
  float bevel_width = 0.15f;
  float bevel_profile = 0.5f;
  float head_width = 0.6f;
  float head_length = 0.4f;
  float shaft_width = 0.3f;
};

struct ShapeSample {
  float mask = 0.0f;
  float distance = 0.0f;
  float height = 0.0f;
  float local_x = 0.0f;
  float local_y = 0.0f;
};

/** Fill the ShapeParams fields from an indexed socket value array (indices 0..31). */
inline void shape_params_from_sockets(ShapeParams &P, const float *values)
{
  P.position_x = values[SH_SOCK_POSITION + 0];
  P.position_y = values[SH_SOCK_POSITION + 1];
  P.size_x = values[SH_SOCK_SIZE + 0];
  P.size_y = values[SH_SOCK_SIZE + 1];
  P.rotation = values[SH_SOCK_ROTATION];
  P.softness = values[SH_SOCK_SOFTNESS];
  P.sides = values[SH_SOCK_SIDES];
  P.points = values[SH_SOCK_POINTS];
  P.inner_radius = values[SH_SOCK_INNER_RADIUS];
  P.outer_radius = values[SH_SOCK_OUTER_RADIUS];
  P.roundness = values[SH_SOCK_ROUNDNESS];
  P.corner_radius = values[SH_SOCK_CORNER_RADIUS];
  P.thickness = values[SH_SOCK_THICKNESS];
  P.start_angle = values[SH_SOCK_START_ANGLE];
  P.sweep_angle = values[SH_SOCK_SWEEP_ANGLE];
  P.offset = values[SH_SOCK_OFFSET];
  P.falloff = values[SH_SOCK_FALLOFF];
  P.profile_height = values[SH_SOCK_PROFILE_HEIGHT];
  P.sharpness = values[SH_SOCK_SHARPNESS];
  P.sigma = values[SH_SOCK_SIGMA];
  P.intensity = values[SH_SOCK_INTENSITY];
  P.phase = values[SH_SOCK_PHASE];
  P.repetitions = values[SH_SOCK_REPETITIONS];
  P.frequency = values[SH_SOCK_FREQUENCY];
  P.amplitude = values[SH_SOCK_AMPLITUDE];
  P.contrast = values[SH_SOCK_CONTRAST];
  P.distribution = values[SH_SOCK_DISTRIBUTION];
  P.exponent = values[SH_SOCK_EXPONENT];
  P.bevel_width = values[SH_SOCK_BEVEL_WIDTH];
  P.bevel_profile = values[SH_SOCK_BEVEL_PROFILE];
  P.head_width = values[SH_SOCK_HEAD_WIDTH];
  P.head_length = values[SH_SOCK_HEAD_LENGTH];
  P.shaft_width = values[SH_SOCK_SHAFT_WIDTH];
}

inline bool shape_in(const int v, const std::initializer_list<int> &list)
{
  for (const int x : list) {
    if (x == v) {
      return true;
    }
  }
  return false;
}

/** Whether a socket is relevant (shown / enabled) for the given shape id. */
inline bool shape_socket_visible(const int shape, const int sock)
{
  if (sock <= SH_SOCK_SOFTNESS) {
    return true;
  }
  switch (sock) {
    case SH_SOCK_SIDES:
      return shape == TEX_SHAPE_POLYGON;
    case SH_SOCK_POINTS:
      return shape == TEX_SHAPE_STAR;
    case SH_SOCK_INNER_RADIUS:
      return shape_in(shape, {TEX_SHAPE_STAR, TEX_SHAPE_CAPSULE, TEX_SHAPE_CRESCENT});
    case SH_SOCK_OUTER_RADIUS:
      return shape_in(shape,
                      {TEX_SHAPE_STAR,
                       TEX_SHAPE_CRESCENT,
                       TEX_SHAPE_RING,
                       TEX_SHAPE_ARC,
                       TEX_SHAPE_SECTOR});
    case SH_SOCK_ROUNDNESS:
      return shape_in(shape,
                      {TEX_SHAPE_TRIANGLE,
                       TEX_SHAPE_PENTAGON,
                       TEX_SHAPE_HEXAGON,
                       TEX_SHAPE_POLYGON,
                       TEX_SHAPE_RECTANGLE,
                       TEX_SHAPE_STAR,
                       TEX_SHAPE_CROSS});
    case SH_SOCK_CORNER_RADIUS:
      return shape_in(shape,
                      {TEX_SHAPE_ROUNDED_SQUARE,
                       TEX_SHAPE_ROUNDED_RECTANGLE,
                       TEX_SHAPE_BRICK});
    case SH_SOCK_THICKNESS:
      return shape_in(
          shape, {TEX_SHAPE_CROSS, TEX_SHAPE_RING, TEX_SHAPE_ARC, TEX_SHAPE_WAVE});
    case SH_SOCK_START_ANGLE:
    case SH_SOCK_SWEEP_ANGLE:
      return shape_in(shape, {TEX_SHAPE_ARC, TEX_SHAPE_SECTOR});
    case SH_SOCK_OFFSET:
      return shape_in(shape, {TEX_SHAPE_CRESCENT, TEX_SHAPE_LINEAR_GRADIENT, TEX_SHAPE_GRADATION});
    case SH_SOCK_FALLOFF:
      return shape_in(shape,
                      {TEX_SHAPE_CONE,
                       TEX_SHAPE_PYRAMID,
                       TEX_SHAPE_HEMISPHERE,
                       TEX_SHAPE_PARABOLOID,
                       TEX_SHAPE_BELL,
                       TEX_SHAPE_RIDGED_BELL,
                       TEX_SHAPE_THORN,
                       TEX_SHAPE_LINEAR_GRADIENT,
                       TEX_SHAPE_RADIAL_GRADIENT});
    case SH_SOCK_PROFILE_HEIGHT:
      return shape_in(shape,
                      {TEX_SHAPE_CONE,
                       TEX_SHAPE_PYRAMID,
                       TEX_SHAPE_HEMISPHERE,
                       TEX_SHAPE_PARABOLOID,
                       TEX_SHAPE_BELL,
                       TEX_SHAPE_RIDGED_BELL,
                       TEX_SHAPE_GAUSSIAN,
                       TEX_SHAPE_THORN,
                       TEX_SHAPE_BRICK});
    case SH_SOCK_SHARPNESS:
      return shape_in(shape, {TEX_SHAPE_RIDGED_BELL, TEX_SHAPE_THORN});
    case SH_SOCK_SIGMA:
    case SH_SOCK_INTENSITY:
      return shape == TEX_SHAPE_GAUSSIAN;
    case SH_SOCK_PHASE:
      return shape_in(shape, {TEX_SHAPE_ANGULAR_GRADIENT, TEX_SHAPE_WAVE});
    case SH_SOCK_REPETITIONS:
      return shape == TEX_SHAPE_ANGULAR_GRADIENT;
    case SH_SOCK_FREQUENCY:
      return shape == TEX_SHAPE_WAVE;
    case SH_SOCK_AMPLITUDE:
      return shape == TEX_SHAPE_WAVE;
    case SH_SOCK_CONTRAST:
    case SH_SOCK_DISTRIBUTION:
      return shape == TEX_SHAPE_GRADATION;
    case SH_SOCK_EXPONENT:
      return shape == TEX_SHAPE_SUPERELLIPSE;
    case SH_SOCK_BEVEL_WIDTH:
    case SH_SOCK_BEVEL_PROFILE:
      return shape == TEX_SHAPE_BRICK;
    case SH_SOCK_HEAD_WIDTH:
    case SH_SOCK_HEAD_LENGTH:
    case SH_SOCK_SHAFT_WIDTH:
      return shape == TEX_SHAPE_ARROW;
    default:
      return false;
  }
}

/* -------------------------------------------------------------------- */
/** \name Signed distance helpers (normalized u space)
 * \{ */

inline float sd_box(const float px, const float py, const float bx, const float by)
{
  const float qx = std::fabs(px) - bx;
  const float qy = std::fabs(py) - by;
  const float ox = std::max(qx, 0.0f);
  const float oy = std::max(qy, 0.0f);
  return std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0f);
}

inline float sd_rounded_box(const float px, const float py,
                            const float bx, const float by, const float radius)
{
  const float r = std::clamp(radius, 0.0f, std::min(bx, by));
  const float qx = std::fabs(px) - bx + r;
  const float qy = std::fabs(py) - by + r;
  const float ox = std::max(qx, 0.0f);
  const float oy = std::max(qy, 0.0f);
  return std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0f) - r;
}

inline float sd_segment(const float px, const float py,
                        const float ax, const float ay, const float bx, const float by)
{
  const float pax = px - ax;
  const float pay = py - ay;
  const float bax = bx - ax;
  const float bay = by - ay;
  const float len2 = safe_eps(bax * bax + bay * bay);
  const float h = std::clamp((pax * bax + pay * bay) / len2, 0.0f, 1.0f);
  const float dx = pax - bax * h;
  const float dy = pay - bay * h;
  return std::sqrt(dx * dx + dy * dy);
}

/** Exact signed distance to a triangle (Inigo Quilez formulation, positive outside). */
inline float sd_triangle(const float px, const float py,
                         const float ax, const float ay,
                         const float bx, const float by,
                         const float cx, const float cy)
{
  const float e0x = bx - ax, e0y = by - ay;
  const float e1x = cx - bx, e1y = cy - by;
  const float e2x = ax - cx, e2y = ay - cy;
  const float v0x = px - ax, v0y = py - ay;
  const float v1x = px - bx, v1y = py - by;
  const float v2x = px - cx, v2y = py - cy;

  const float t0 = std::clamp((v0x * e0x + v0y * e0y) /
                                  safe_eps(e0x * e0x + e0y * e0y), 0.0f, 1.0f);
  const float t1 = std::clamp((v1x * e1x + v1y * e1y) /
                                  safe_eps(e1x * e1x + e1y * e1y), 0.0f, 1.0f);
  const float t2 = std::clamp((v2x * e2x + v2y * e2y) /
                                  safe_eps(e2x * e2x + e2y * e2y), 0.0f, 1.0f);

  const float p0x = v0x - e0x * t0, p0y = v0y - e0y * t0;
  const float p1x = v1x - e1x * t1, p1y = v1y - e1y * t1;
  const float p2x = v2x - e2x * t2, p2y = v2y - e2y * t2;
  const float d0 = p0x * p0x + p0y * p0y;
  const float d1 = p1x * p1x + p1y * p1y;
  const float d2 = p2x * p2x + p2y * p2y;
  float dist = std::min(d0, std::min(d1, d2));

  const float s0 = (e0x * e2y - e0y * e2x) >= 0.0f ? 1.0f : -1.0f;
  const float s1 = (e1x * e0y - e1y * e0x) >= 0.0f ? 1.0f : -1.0f;
  const float s2 = (e2x * e1y - e2y * e1x) >= 0.0f ? 1.0f : -1.0f;

  const float c0 = (v0x * e0y - v0y * e0x) * s0;
  const float c1 = (v1x * e1y - v1y * e1x) * s1;
  const float c2 = (v2x * e2y - v2y * e2x) * s2;
  const float inside = std::min(c0, std::min(c1, c2));
  if (inside > 0.0f) {
    dist = -dist;
  }
  return dist < 0.0f ? -std::sqrt(-dist) : std::sqrt(dist);
}

/** Fold an angle into [-sector/2, sector/2]. */
inline float fold_sector(const float angle, const float sector)
{
  return angle - sector * std::floor(angle / sector + 0.5f);
}

/** Legacy polygon field (r*cos(delta) - apothem); exact zero set, approximate distance. */
inline float polygon_field_legacy(const float ux, const float uy, const int sides)
{
  const texture_polygon::PolygonConstants pc = texture_polygon::polygon_constants(sides);
  const float normal = float(PI_D * 0.5) + pc.half_angle;
  const float apothem = pc.cos_half;
  const float r = std::sqrt(ux * ux + uy * uy);
  const float delta = fold_sector(std::atan2(uy, ux) - normal, pc.sector);
  return r * std::cos(delta) - apothem;
}

/** Distance to a regular convex polygon with circumradius `radius` (vertex towards +Y). */
inline float polygon_sdf_exact(const float ux, const float uy, const int sides,
                               const float radius)
{
  const texture_polygon::PolygonConstants pc = texture_polygon::polygon_constants(sides);
  const float sin_half = pc.sin_half;
  const float cos_half = pc.cos_half;
  float angle = std::atan2(uy, ux) - pc.rotation_offset;
  float m = angle - pc.sector * std::floor(angle / pc.sector);
  m = std::min(m, pc.sector - m);
  const float rho = std::sqrt(ux * ux + uy * uy);
  const float qx = rho * std::cos(m);
  const float qy = rho * std::sin(m);
  const float dline = qx * cos_half + qy * sin_half - radius * cos_half;
  const float proj = -qx * sin_half + qy * cos_half;
  const float u = std::clamp(proj, -radius * sin_half, 0.0f);
  const float dx = dline * cos_half - (proj - u) * sin_half;
  const float dy = dline * sin_half + (proj - u) * cos_half;
  const float inner = std::sqrt(dx * dx + dy * dy);
  return dline < 0.0f ? -inner : inner;
}

/** Legacy star field with outer radius `outer` and inner ratio `inner_ratio` (legacy 0.5). */
inline float star_field(const float ux, const float uy, const int points,
                        const float inner_ratio, const float outer)
{
  const float fn = float(points);
  const float sector = float(2.0 * PI_D / double(fn));
  const float half = float(PI_D / double(fn));
  const float outer_r = std::max(outer, 1.0e-4f);
  const float r = std::sqrt(ux * ux + uy * uy);
  const float inner_r = outer_r * std::clamp(inner_ratio, 0.01f, 1.0f);
  const float ix = inner_r * std::cos(half) - outer_r;
  const float iy = inner_r * std::sin(half);
  const float edge2 = safe_eps(ix * ix + iy * iy);
  float angle = std::atan2(uy, ux) - float(PI_D * 0.5);
  angle = fold_sector(angle, sector);
  const float lx = r * std::cos(angle);
  const float ly = r * std::sin(angle);
  const float px = lx - outer_r;
  const float py = std::fabs(ly);
  const float ts = std::clamp((px * ix + py * iy) / edge2, 0.0f, 1.0f);
  const float cx = px - ts * ix;
  const float cy = py - ts * iy;
  const float dist = std::sqrt(cx * cx + cy * cy);
  const float cross = ix * py - iy * px;
  return cross >= 0.0f ? -dist : dist;
}

/** ¶ */
/** \} */

/** Distance to mask conversion (legacy Shape convention). */
inline float distance_to_mask(const float distance, const float min_size, const float softness)
{
  const float world_d = distance * min_size;
  if (softness <= 1.0e-6f) {
    return world_d <= 0.0f ? 1.0f : 0.0f;
  }
  const float t = std::clamp(0.5f - world_d / softness, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/** Evaluate all Shape outputs for one sample. */
inline ShapeSample evaluate_shape(const float coord_x, const float coord_y, const ShapeParams &P)
{
  ShapeSample out;
  const float sx = std::fabs(P.size_x);
  const float sy = std::fabs(P.size_y);
  if (!(sx > 0.0f) || !(sy > 0.0f)) {
    return out;
  }

  float dx = coord_x - P.position_x;
  float dy = coord_y - P.position_y;
  if (P.tile_flags & TEX_TILE_ON) {
    if ((P.tile_flags & TEX_TILE_X_OFF) == 0) {
      dx = wrap_axis(dx);
    }
    if ((P.tile_flags & TEX_TILE_Y_OFF) == 0) {
      dy = wrap_axis(dy);
    }
  }
  const float c = std::cos(P.rotation);
  const float s = std::sin(P.rotation);
  const float qx = c * dx + s * dy;
  const float qy = -s * dx + c * dy;

  const int shape = std::clamp(P.shape, int(TEX_SHAPE_CIRCLE), int(TEX_SHAPE_SUPERELLIPSE));
  const float min_size = std::min(sx, sy);

  /* Rounded Square uses a uniform scale (min axis); legacy Square/Circle and Rounded
   * Rectangle/Ellipse respect both Size axes. */
  float scale_x = sx;
  float scale_y = sy;
  if (shape == TEX_SHAPE_ROUNDED_SQUARE) {
    scale_x = min_size;
    scale_y = min_size;
  }
  const float ux = qx / scale_x;
  const float uy = qy / scale_y;

  out.local_x = ux;
  out.local_y = uy;

  const float r = std::sqrt(ux * ux + uy * uy);

  auto finish_sdf = [&](const float distance) {
    out.distance = distance;
    out.mask = distance_to_mask(distance, min_size, P.softness);
    out.height = out.mask;
  };
  auto finish_profile = [&](const float distance, const float height) {
    out.distance = distance;
    out.height = height;
    out.mask = std::clamp(height, 0.0f, 1.0f);
  };
  auto finish_gradient = [&](const float distance, const float value) {
    out.distance = distance;
    out.mask = std::clamp(value, 0.0f, 1.0f);
    out.height = out.mask;
  };

  switch (shape) {
    case TEX_SHAPE_SQUARE:
      finish_sdf(sd_box(ux, uy, 1.0f, 1.0f));
      break;
    case TEX_SHAPE_RECTANGLE:
      finish_sdf(sd_rounded_box(
          ux, uy, 1.0f, 1.0f, std::clamp(P.roundness, 0.0f, 1.0f) * 0.99f));
      break;
    case TEX_SHAPE_DIAMOND:
      finish_sdf(std::fabs(ux) + std::fabs(uy) - 1.0f);
      break;
    case TEX_SHAPE_TRIANGLE:
    case TEX_SHAPE_PENTAGON:
    case TEX_SHAPE_HEXAGON:
    case TEX_SHAPE_POLYGON: {
      const int sides = shape == TEX_SHAPE_TRIANGLE ? 3 :
                        (shape == TEX_SHAPE_PENTAGON ? 5 :
                         (shape == TEX_SHAPE_HEXAGON ? 6 :
                          texture_polygon::round_sides(P.sides)));
      const float rr = (shape == TEX_SHAPE_POLYGON || shape == TEX_SHAPE_TRIANGLE ||
                        shape == TEX_SHAPE_PENTAGON || shape == TEX_SHAPE_HEXAGON) ?
                           std::clamp(P.roundness, 0.0f, 1.0f) : 0.0f;
      if (rr <= 1.0e-6f) {
        finish_sdf(polygon_field_legacy(ux, uy, sides));
      }
      else {
        const float apothem = float(std::cos(PI_D / double(sides)));
        const float radius = std::max(1.0f - rr * apothem * 0.9f /
                                                float(std::cos(PI_D / double(sides))),
                                      0.0f);
        const float rr_norm = rr * apothem * 0.9f;
        finish_sdf(polygon_sdf_exact(ux, uy, sides, radius) - rr_norm);
      }
      break;
    }
    case TEX_SHAPE_STAR: {
      const int points = std::clamp(int(std::floor(P.points + 0.5f)), 3, 64);
      const float d = star_field(ux, uy, points, P.inner_radius, P.outer_radius);
      const float rr = std::clamp(P.roundness, 0.0f, 1.0f) * 0.2f * std::max(P.outer_radius, 1.0e-3f);
      finish_sdf(rr > 1.0e-6f ? d - rr : d);
      break;
    }
    case TEX_SHAPE_CROSS: {
      const float t = std::clamp(P.thickness, 0.01f, 1.0f);
      const float rr = std::clamp(P.roundness, 0.0f, 1.0f) * t * 0.5f;
      const float d1 = sd_rounded_box(ux, uy, 1.0f, t, rr);
      const float d2 = sd_rounded_box(ux, uy, t, 1.0f, rr);
      finish_sdf(std::min(d1, d2));
      break;
    }
    case TEX_SHAPE_ROUNDED_SQUARE:
    case TEX_SHAPE_ROUNDED_RECTANGLE:
      finish_sdf(sd_rounded_box(
          ux, uy, 1.0f, 1.0f, std::clamp(P.corner_radius, 0.0f, 1.0f)));
      break;
    case TEX_SHAPE_CAPSULE: {
      const float radius = std::clamp(P.inner_radius, 0.02f, 1.0f);
      const float h = std::max(0.0f, 1.0f - radius);
      finish_sdf(sd_segment(ux, uy, -h, 0.0f, h, 0.0f) - radius);
      break;
    }
    case TEX_SHAPE_RING: {
      const float outer = std::max(P.outer_radius, 1.0e-3f);
      const float t = std::clamp(P.thickness, 1.0e-3f, outer);
      const float inner = std::max(outer - t, 0.0f);
      const float mid = 0.5f * (outer + inner);
      const float half = 0.5f * (outer - inner);
      finish_sdf(std::fabs(r - mid) - half);
      break;
    }
    case TEX_SHAPE_CRESCENT: {
      const float outer = std::max(P.outer_radius, 1.0e-3f);
      const float inner = std::clamp(P.inner_radius, 1.0e-3f, 4.0f);
      const float ox = P.offset;
      const float ir = std::sqrt((ux - ox) * (ux - ox) + uy * uy);
      finish_sdf(std::max(r - outer, -(ir - inner)));
      break;
    }
    case TEX_SHAPE_ARC:
    case TEX_SHAPE_SECTOR: {
      const float outer = std::max(P.outer_radius, 1.0e-3f);
      const float sweep = std::clamp(P.sweep_angle, 1.0e-4f, float(2.0 * PI_D));
      float a = std::atan2(uy, ux) - P.start_angle;
      a -= float(2.0 * PI_D) * std::floor(a / float(2.0 * PI_D));
      float excess = 0.0f;
      if (sweep < float(2.0 * PI_D) - 1.0e-4f && a > sweep) {
        excess = std::min(a - sweep, float(2.0 * PI_D) - a);
      }
      float d_radial;
      if (shape == TEX_SHAPE_ARC) {
        const float t = std::clamp(P.thickness, 1.0e-3f, outer);
        const float inner = std::max(outer - t, 0.0f);
        const float mid = 0.5f * (outer + inner);
        const float half = 0.5f * (outer - inner);
        d_radial = std::fabs(r - mid) - half;
      }
      else {
        d_radial = r - outer;
      }
      finish_sdf(std::max(d_radial, r * excess));
      break;
    }
    case TEX_SHAPE_CONE:
    case TEX_SHAPE_PYRAMID:
    case TEX_SHAPE_HEMISPHERE:
    case TEX_SHAPE_PARABOLOID:
    case TEX_SHAPE_BELL:
    case TEX_SHAPE_RIDGED_BELL:
    case TEX_SHAPE_THORN: {
      const float falloff = std::max(P.falloff, 0.05f);
      const float ph = std::clamp(P.profile_height, 0.0f, 4.0f);
      float footprint = r - 1.0f;
      float t = 0.0f;
      if (shape == TEX_SHAPE_PYRAMID) {
        const float m = std::max(std::fabs(ux), std::fabs(uy));
        footprint = sd_box(ux, uy, 1.0f, 1.0f);
        t = std::max(0.0f, 1.0f - m);
        const float h = std::pow(std::max(t, 0.0f), falloff) * ph;
        finish_profile(footprint, h);
        break;
      }
      if (shape == TEX_SHAPE_CONE) {
        t = std::max(0.0f, 1.0f - r);
        finish_profile(footprint, std::pow(t, falloff) * ph);
      }
      else if (shape == TEX_SHAPE_HEMISPHERE) {
        const float dome = std::sqrt(std::max(0.0f, 1.0f - r * r));
        finish_profile(footprint, std::pow(dome, falloff) * ph);
      }
      else if (shape == TEX_SHAPE_PARABOLOID) {
        const float p = std::max(0.0f, 1.0f - r * r);
        finish_profile(footprint, std::pow(p, falloff) * ph);
      }
      else if (shape == TEX_SHAPE_BELL) {
        const float p = std::max(0.0f, 1.0f - r * r);
        finish_profile(footprint, std::pow(p, 2.0f * falloff) * ph);
      }
      else if (shape == TEX_SHAPE_RIDGED_BELL) {
        const float sharp = std::clamp(P.sharpness, 0.0f, 16.0f);
        const float ridge = 0.5f + 0.5f * std::cos(float(PI_D) * sharp * r);
        const float base = std::pow(std::max(0.0f, 1.0f - r), falloff);
        finish_profile(footprint, base * ridge * ph);
      }
      else { /* THORN */
        const float sharp = std::clamp(P.sharpness, 0.05f, 16.0f);
        const float re = r / falloff;
        const float base = std::pow(std::max(0.0f, 1.0f - re), sharp);
        finish_profile(footprint, base * ph);
      }
      break;
    }
    case TEX_SHAPE_GAUSSIAN: {
      const float sigma = std::max(P.sigma, 1.0e-3f);
      const float ph = std::clamp(P.profile_height, 0.0f, 4.0f);
      const float g = std::exp(-(r * r) / (2.0f * sigma * sigma));
      finish_profile(r, std::max(0.0f, P.intensity) * g * ph);
      break;
    }
    case TEX_SHAPE_LINEAR_GRADIENT: {
      const float t = ux + P.offset;
      const float falloff = std::max(P.falloff, 0.01f);
      finish_gradient(t, 0.5f - t * 0.5f * falloff);
      break;
    }
    case TEX_SHAPE_RADIAL_GRADIENT: {
      const float falloff = std::max(P.falloff, 0.05f);
      finish_gradient(r - 1.0f, std::pow(std::max(0.0f, 1.0f - r), falloff));
      break;
    }
    case TEX_SHAPE_ANGULAR_GRADIENT: {
      const float reps = std::clamp(std::floor(P.repetitions + 0.5f), 1.0f, 64.0f);
      const float ang = std::atan2(uy, ux) / float(2.0 * PI_D);
      float frac = ang * reps + P.phase;
      frac -= std::floor(frac);
      const float v = 0.5f - 0.5f * std::cos(float(2.0 * PI_D) * frac);
      finish_gradient(frac - 0.5f, v);
      break;
    }
    case TEX_SHAPE_GRADATION: {
      const float t0 = std::clamp(0.5f - (ux + P.offset) * 0.5f, 0.0f, 1.0f);
      const float exp_dist = std::exp2((std::clamp(P.distribution, 0.0f, 1.0f) - 0.5f) * 4.0f);
      float t = std::pow(t0, exp_dist);
      const float cf = std::exp2((std::clamp(P.contrast, 0.0f, 1.0f) - 0.5f) * 4.0f);
      t = std::clamp(0.5f + (t - 0.5f) * cf, 0.0f, 1.0f);
      finish_gradient(ux + P.offset, t);
      break;
    }
    case TEX_SHAPE_BRICK: {
      const float rr = std::clamp(P.corner_radius, 0.0f, 1.0f);
      const float d = sd_rounded_box(ux, uy, 1.0f, 1.0f, rr);
      const float bw = std::max(P.bevel_width, 1.0e-3f);
      const float depth = std::max(-d, 0.0f);
      const float hlin = std::clamp(depth / bw, 0.0f, 1.0f);
      const float bp = std::clamp(P.bevel_profile, 0.0f, 1.0f);
      const float hsmooth = smooth_step01(hlin);
      const float h = hlin + (hsmooth - hlin) * bp;
      const float ph = std::clamp(P.profile_height, 0.0f, 4.0f);
      out.distance = d;
      out.mask = distance_to_mask(d, min_size, P.softness);
      out.height = h * ph;
      break;
    }
    case TEX_SHAPE_ARROW: {
      const float hl = std::clamp(P.head_length, 0.05f, 1.0f);
      const float hw = std::clamp(P.head_width, 0.01f, 1.5f);
      const float sw = std::clamp(P.shaft_width, 0.01f, 1.0f);
      const float xh = 1.0f - 2.0f * hl;
      const float shaft_cx = 0.5f * (xh - 1.0f);
      const float shaft_hx = 0.5f * (xh + 1.0f);
      const float d_shaft = sd_box(ux - shaft_cx, uy, shaft_hx, sw);
      const float d_head = sd_triangle(ux, uy, xh, -hw, xh, hw, 1.0f, 0.0f);
      finish_sdf(std::min(d_shaft, d_head));
      break;
    }
    case TEX_SHAPE_WAVE: {
      const float freq = std::max(P.frequency, 0.01f);
      const float y0 = P.amplitude * std::sin(float(2.0 * PI_D) * freq * ux + P.phase);
      const float thick = std::max(P.thickness, 1.0e-3f);
      const float d = std::fabs(uy - y0) - thick;
      finish_sdf(d);
      break;
    }
    case TEX_SHAPE_SUPERELLIPSE: {
      const float n = std::clamp(P.exponent, 0.05f, 32.0f);
      const float ax = std::pow(std::fabs(ux), n);
      const float ay = std::pow(std::fabs(uy), n);
      const float f = std::pow(std::max(ax + ay, 0.0f), 1.0f / n) - 1.0f;
      finish_sdf(f);
      break;
    }
    case TEX_SHAPE_ELLIPSE: {
      /* Gradient-normalized approximation of the Euclidean distance to the ellipse: the zero
       * set matches the legacy Circle/ellipse, while the distance field differs for non
       * uniform Size (documented approximation). */
      if (r > 1.0e-8f) {
        const float gx = ux / sx;
        const float gy = uy / sy;
        const float g = std::sqrt(gx * gx + gy * gy) / r;
        const float world_d = (r - 1.0f) / std::max(g, 1.0e-6f);
        finish_sdf(world_d / min_size);
      }
      else {
        finish_sdf(-1.0f);
      }
      break;
    }
    case TEX_SHAPE_CIRCLE:
    default:
      finish_sdf(r - 1.0f);
      break;
  }
  return out;
}

}  // namespace texture_shape
}  // namespace blender
