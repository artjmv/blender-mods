/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_common_hash.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"

/* White Noise */

[[node]]
void node_white_noise_1d(float3 /*vector*/, float w, float /*tile_axes*/, float &value, float4 &color)
{
  value = hash_float_to_float(w);
  color = float4(hash_float_to_vec3(w), 1.0f);
}

[[node]]
void node_white_noise_2d(float3 vector, float /*w*/, float tile_axes, float &value, float4 &color)
{
  int axes = int(tile_axes);
  float2 p = vector.xy;
  if ((axes & 1) != 0) { p.x = bl_tile_wrap_period(p.x); }
  if ((axes & 2) != 0) { p.y = bl_tile_wrap_period(p.y); }
  value = hash_vec2_to_float(p);
  color = float4(hash_vec2_to_vec3(p), 1.0f);
}

[[node]]
void node_white_noise_3d(float3 vector, float /*w*/, float tile_axes, float &value, float4 &color)
{
  int axes = int(tile_axes);
  float3 p = vector;
  if ((axes & 1) != 0) { p.x = bl_tile_wrap_period(p.x); }
  if ((axes & 2) != 0) { p.y = bl_tile_wrap_period(p.y); }
  if ((axes & 4) != 0) { p.z = bl_tile_wrap_period(p.z); }
  value = hash_vec3_to_float(p);
  color = float4(hash_vec3_to_vec3(p), 1.0f);
}

[[node]]
void node_white_noise_4d(float3 vector, float w, float tile_axes, float &value, float4 &color)
{
  int axes = int(tile_axes);
  float3 p = vector;
  if ((axes & 1) != 0) { p.x = bl_tile_wrap_period(p.x); }
  if ((axes & 2) != 0) { p.y = bl_tile_wrap_period(p.y); }
  if ((axes & 4) != 0) { p.z = bl_tile_wrap_period(p.z); }
  value = hash_vec4_to_float(float4(p, w));
  color = float4(hash_vec4_to_vec3(float4(p, w)), 1.0f);
}
