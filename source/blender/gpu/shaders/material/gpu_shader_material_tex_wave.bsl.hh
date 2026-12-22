/* SPDX-FileCopyrightText: 2019-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_fractal_noise.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"
#include "gpu_shader_material_tex_noise.bsl.hh"

float calc_wave(float3 co,
                float scale,
                float distortion,
                float detail,
                float detail_scale,
                float detail_roughness,
                float phase,
                int wave_type,
                int bands_dir,
                int rings_dir,
                int wave_profile,
                int tile_axes)
{
  bool tx = (tile_axes & 1) != 0;
  bool ty = (tile_axes & 2) != 0;
  bool tz = (tile_axes & 4) != 0;
  float3 w = co;
  if (tx) { w.x = bl_tile_wrap_period(w.x); }
  if (ty) { w.y = bl_tile_wrap_period(w.y); }
  if (tz) { w.z = bl_tile_wrap_period(w.z); }

  float n;

  if (tile_axes == 0) {
    float3 p = co * scale;
    /* Prevent precision issues on unit coordinates. */
    p = (p + 0.000001f) * 0.999999f;

    if (wave_type == 0) {   /* type bands */
      if (bands_dir == 0) {          /* X axis */
        n = p.x * 20.0f;
      }
      else if (bands_dir == 1) {     /* Y axis */
        n = p.y * 20.0f;
      }
      else if (bands_dir == 2) {     /* Z axis */
        n = p.z * 20.0f;
      }
      else {                         /* Diagonal axis */
        n = (p.x + p.y + p.z) * 10.0f;
      }
    }
    else { /* type rings */
      float3 rp = p;
      if (rings_dir == 0) {          /* X axis */
        rp *= float3(0.0f, 1.0f, 1.0f);
      }
      else if (rings_dir == 1) {     /* Y axis */
        rp *= float3(1.0f, 0.0f, 1.0f);
      }
      else if (rings_dir == 2) {     /* Z axis */
        rp *= float3(1.0f, 1.0f, 0.0f);
      }
      /* else: Spherical */
      n = length(rp) * 20.0f;
    }

    n += phase;

    if (distortion != 0.0f) {
      n += distortion *
           (noise_fbm(p * detail_scale, detail, detail_roughness, 2.0f, 0.0f, 0.0f, true) * 2.0f -
            1.0f);
    }
  }
  else {
    if (wave_type == 0) {
      if (bands_dir == 0) {
        n = bl_tile_wave_coeff(20.0f * scale, tx) * w.x;
      }
      else if (bands_dir == 1) {
        n = bl_tile_wave_coeff(20.0f * scale, ty) * w.y;
      }
      else if (bands_dir == 2) {
        n = bl_tile_wave_coeff(20.0f * scale, tz) * w.z;
      }
      else {
        n = bl_tile_wave_coeff(10.0f * scale, tx) * w.x +
            bl_tile_wave_coeff(10.0f * scale, ty) * w.y +
            bl_tile_wave_coeff(10.0f * scale, tz) * w.z;
      }
    }
    else {
      bool use_x = rings_dir != 0;
      bool use_y = rings_dir != 1;
      bool use_z = rings_dir != 2;
      if (rings_dir == 3) {
        use_x = true;
        use_y = true;
        use_z = true;
      }
      float s2 = scale * scale;
      float sq = 0.0f;
      if (use_x) { sq += tx ? s2 * bl_tile_ring_sq(w.x, true) : (scale * co.x) * (scale * co.x); }
      if (use_y) { sq += ty ? s2 * bl_tile_ring_sq(w.y, true) : (scale * co.y) * (scale * co.y); }
      if (use_z) { sq += tz ? s2 * bl_tile_ring_sq(w.z, true) : (scale * co.z) * (scale * co.z); }
      n = sqrt(sq) * 20.0f;
    }

    n += phase;

    if (distortion != 0.0f) {
      float ds = scale * detail_scale;
      float fbm = tile_noise(float4(w, 0.0f),
                             3,
                             tile_axes,
                             ds,
                             1,
                             clamp(detail, 0.0f, 15.0f),
                             detail_roughness,
                             2.0f,
                             0.0f,
                             1.0f,
                             0.0f,
                             true,
                             false).x;
      n += distortion * (fbm * 2.0f - 1.0f);
    }
  }

  if (wave_profile == 0) { /* profile sin */
    return 0.5f + 0.5f * sin(n - M_PI_2);
  }
  if (wave_profile == 1) { /* profile saw */
    n /= 2.0f * M_PI;
    return n - floor(n);
  }
  /* profile tri */
  n /= 2.0f * M_PI;
  return abs(n - floor(n + 0.5f)) * 2.0f;
}

[[node]]
void node_tex_wave(float3 co,
                   float scale,
                   float distortion,
                   float detail,
                   float detail_scale,
                   float detail_roughness,
                   float phase,
                   float wave_type,
                   float bands_dir,
                   float rings_dir,
                   float wave_profile,
                   float tile_axes,
                   float4 &color,
                   float &fac)
{
  float f;
  f = calc_wave(co,
                scale,
                distortion,
                detail,
                detail_scale,
                detail_roughness,
                phase,
                int(wave_type),
                int(bands_dir),
                int(rings_dir),
                int(wave_profile),
                int(tile_axes));

  color = float4(f, f, f, 1.0f);
  fac = f;
}
