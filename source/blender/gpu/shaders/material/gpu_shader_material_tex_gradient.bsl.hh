/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"
#include "gpu_shader_math_constants.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"

float calc_gradient(float3 p, int gradient_type)
{
  float x, y, z;
  x = p.x;
  y = p.y;
  z = p.z;
  if (gradient_type == 0) { /* linear */
    return x;
  }
  if (gradient_type == 1) { /* quadratic */
    float r = max(x, 0.0f);
    return r * r;
  }
  if (gradient_type == 2) { /* easing */
    float r = min(max(x, 0.0f), 1.0f);
    float t = r * r;
    return (3.0f * t - 2.0f * t * r);
  }
  if (gradient_type == 3) { /* diagonal */
    return (x + y) * 0.5f;
  }
  if (gradient_type == 4) { /* radial */
    return atan(y, x) / (M_PI * 2) + 0.5f;
  }
  /* Bias a little bit for the case where p is a unit length vector,
   * to get exactly zero instead of a small random value depending
   * on float precision. */
  float r = max(0.999999f - sqrt(x * x + y * y + z * z), 0.0f);
  if (gradient_type == 5) { /* quadratic sphere */
    return r * r;
  }
  if (gradient_type == 6) { /* sphere */
    return r;
  }
  return 0.0f;
}

float calc_gradient_tileable(float3 co, int gradient_type, int axes)
{
  bool tx = (axes & 1) != 0;
  bool ty = (axes & 2) != 0;
  bool tz = (axes & 4) != 0;
  float wx = tx ? bl_tile_wrap_period(co.x) : co.x;
  float wy = ty ? bl_tile_wrap_period(co.y) : co.y;
  float wz = tz ? bl_tile_wrap_period(co.z) : co.z;

  if (gradient_type == 0) { /* linear */
    float x = tx ? abs(wx) : co.x;
    return clamp(x, 0.0f, 1.0f);
  }
  if (gradient_type == 1) { /* quadratic */
    float x = tx ? abs(wx) : co.x;
    float r = max(x, 0.0f);
    return clamp(r * r, 0.0f, 1.0f);
  }
  if (gradient_type == 2) { /* easing */
    float x = tx ? abs(wx) : co.x;
    float r = min(max(x, 0.0f), 1.0f);
    float t = r * r;
    return 3.0f * t - 2.0f * t * r;
  }
  if (gradient_type == 3) { /* diagonal */
    float x = tx ? abs(wx) : co.x;
    float y = ty ? abs(wy) : co.y;
    return clamp((x + y) * 0.5f, 0.0f, 1.0f);
  }
  if (gradient_type == 4) { /* radial */
    float x = tx ? abs(wx) : co.x;
    float y = ty ? abs(wy) : co.y;
    float ang = atan(y, x);
    if (tx && ty) {
      return clamp(ang / (M_PI * 0.5f), 0.0f, 1.0f);
    }
    return clamp(ang / (M_PI * 2.0f) + 0.5f, 0.0f, 1.0f);
  }
  float sx = tx ? bl_tile_ring_sq(wx, true) : co.x * co.x;
  float sy = ty ? bl_tile_ring_sq(wy, true) : co.y * co.y;
  float sz = tz ? bl_tile_ring_sq(wz, true) : co.z * co.z;
  float r = max(0.999999f - sqrt(sx + sy + sz), 0.0f);
  if (gradient_type == 5) {
    return r * r;
  }
  if (gradient_type == 6) {
    return r;
  }
  return 0.0f;
}

[[node]]
void node_tex_gradient(float3 co, float gradient_type, float tile_axes, float4 &color, float &fac)
{
  int axes = int(tile_axes);
  float f = (axes != 0) ? calc_gradient_tileable(co, int(gradient_type), axes) :
                          calc_gradient(co, int(gradient_type));
  f = clamp(f, 0.0f, 1.0f);

  color = float4(f, f, f, 1.0f);
  fac = f;
}
