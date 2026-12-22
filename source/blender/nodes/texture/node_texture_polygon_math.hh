/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared constants and helpers for the procedural Polygon texture node.
 *
 * The exact signed distance field of the regular polygon is built from these constants in the
 * CPU evaluator (`node_texture_polygon.cc`), in the GLSL emitted by `node_texture_gpu.cc` and in
 * the math-node graph assembled by Cycles (`intern/cycles/blender/shader.cpp`). Computing the
 * angular constants once here keeps CPU and GLSL parameters bit-identical.
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace blender {
namespace texture_polygon {

constexpr double PI_D = 3.14159265358979323846;

/** Wrap a coordinate into [-1, 1) using a period of two coordinate units. */
inline float wrap_axis(const float value)
{
  return value - 2.0f * std::floor((value + 1.0f) * 0.5f);
}

constexpr int MIN_TILING = 1;
constexpr int MAX_TILING = 64;

inline int clamp_tiling(const int tiling)
{
  return std::clamp(tiling, MIN_TILING, MAX_TILING);
}

/** Map a generator coordinate to the local [-1, 1) coordinate of its cell in a 1D slice of the
 * N x N tiling. The generator domain [-1, 1] is split into N equal cells and each cell repeats
 * the centered polygon. With N = 1 this reduces to #wrap_axis (period two). */
inline float tile_local_axis(const float value, const int tiling)
{
  const float n = float(clamp_tiling(tiling));
  const float cell = (value + 1.0f) * 0.5f * n;
  return 2.0f * (cell - std::floor(cell)) - 1.0f;
}

inline int clamp_sides(const int sides)
{
  return std::clamp(sides, 3, 64);
}

inline int round_sides(const float sides)
{
  return clamp_sides(int(std::floor(sides + 0.5f)));
}

inline float clamp_radius(const float radius)
{
  return std::clamp(std::fabs(radius), 0.0f, 1.0f);
}

struct PolygonConstants {
  float half_angle;      /* pi / n */
  float sector;          /* 2 * pi / n */
  float cos_half;        /* cos(pi / n): apothem for unit circumradius */
  float sin_half;        /* sin(pi / n): half edge length for unit circumradius */
  float rotation_offset; /* pi / 2: vertex pointing +Y when Rotation is zero */
};

inline PolygonConstants polygon_constants(const int sides)
{
  const double fn = double(clamp_sides(sides));
  const double half = PI_D / fn;
  return PolygonConstants{float(half),
                          float(2.0 * half),
                          float(std::cos(half)),
                          float(std::sin(half)),
                          float(PI_D * 0.5)};
}

}  // namespace texture_polygon
}  // namespace blender
