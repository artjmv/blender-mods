/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"
#include "gpu_shader_material_tileable.bsl.hh"

[[node]]
void node_tex_checker(
    float3 co, float4 color1, float4 color2, float scale, float tile_axes, float4 &color, float &fac)
{
  float3 p;
  int axes = int(tile_axes);
  if (axes != 0 && scale != 0.0f) {
    float snapped = max(1.0f, floor(abs(scale) + 0.5f));
    if (scale < 0.0f) { snapped = -snapped; }
    p.x = ((axes & 1) != 0) ? snapped * bl_tile_wrap_period(co.x) + 0.000001f :
                             (co.x * scale + 0.000001f) * 0.999999f;
    p.y = ((axes & 2) != 0) ? snapped * bl_tile_wrap_period(co.y) + 0.000001f :
                             (co.y * scale + 0.000001f) * 0.999999f;
    p.z = ((axes & 4) != 0) ? snapped * bl_tile_wrap_period(co.z) + 0.000001f :
                             (co.z * scale + 0.000001f) * 0.999999f;
  }
  else {
    /* Prevent precision issues on unit coordinates. */
    p = (co * scale + 0.000001f) * 0.999999f;
  }

  int xi = int(abs(floor(p.x)));
  int yi = int(abs(floor(p.y)));
  int zi = int(abs(floor(p.z)));

  bool check = ((mod(xi, 2) == mod(yi, 2)) == bool(mod(zi, 2)));

  color = check ? color1 : color2;
  fac = check ? 1.0f : 0.0f;
}
