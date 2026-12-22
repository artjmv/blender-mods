/* SPDX-FileCopyrightText: 2019-2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"
#include "gpu_shader_math_constants.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"

[[node]]
void node_tex_magic(
    float3 co, float scale, float distortion, float depth, float tile_axes, float4 &color, float &fac)
{
  int axes = int(tile_axes);
  float x, y, z;
  if (axes != 0) {
    float3 w = co;
    if ((axes & 1) != 0) { w.x = bl_tile_wrap_period(w.x); }
    if ((axes & 2) != 0) { w.y = bl_tile_wrap_period(w.y); }
    if ((axes & 4) != 0) { w.z = bl_tile_wrap_period(w.z); }
    float cx = ((axes & 1) != 0) ? bl_tile_wave_coeff(5.0f * scale, true) : 5.0f * scale;
    float cy = ((axes & 2) != 0) ? bl_tile_wave_coeff(5.0f * scale, true) : 5.0f * scale;
    float cz = ((axes & 4) != 0) ? bl_tile_wave_coeff(5.0f * scale, true) : 5.0f * scale;
    float px = cx * w.x;
    float py = cy * w.y;
    float pz = cz * w.z;
    x = sin(px + py + pz);
    y = cos(-px + py - pz);
    z = -cos(-px - py + pz);
  }
  else {
    float3 p = mod(co * scale, 2.0f * M_PI);
    x = sin((p.x + p.y + p.z) * 5.0f);
    y = cos((-p.x + p.y - p.z) * 5.0f);
    z = -cos((-p.x - p.y + p.z) * 5.0f);
  }

  if (depth > 0) {
    x *= distortion;
    y *= distortion;
    z *= distortion;
    y = -cos(x - y + z);
    y *= distortion;
    if (depth > 1) {
      x = cos(x - y - z);
      x *= distortion;
      if (depth > 2) {
        z = sin(-x - y - z);
        z *= distortion;
        if (depth > 3) {
          x = -cos(-x + y - z);
          x *= distortion;
          if (depth > 4) {
            y = -sin(-x + y + z);
            y *= distortion;
            if (depth > 5) {
              y = -cos(-x + y + z);
              y *= distortion;
              if (depth > 6) {
                x = cos(x + y + z);
                x *= distortion;
                if (depth > 7) {
                  z = sin(x + y - z);
                  z *= distortion;
                  if (depth > 8) {
                    x = -cos(-x - y + z);
                    x *= distortion;
                    if (depth > 9) {
                      y = -sin(x - y + z);
                      y *= distortion;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  if (distortion != 0.0f) {
    distortion *= 2.0f;
    x /= distortion;
    y /= distortion;
    z /= distortion;
  }

  color = float4(0.5f - x, 0.5f - y, 0.5f - z, 1.0f);
  fac = (color.x + color.y + color.z) / 3.0f;
}
