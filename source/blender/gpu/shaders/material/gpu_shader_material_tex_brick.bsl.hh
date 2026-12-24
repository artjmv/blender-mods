/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_common_hash.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"

float2 calc_brick_texture(float3 co,
                          float scale,
                          int tile_axes,
                          float mortar_size,
                          float mortar_smooth,
                          float bias,
                          float brick_width,
                          float row_height,
                          float offset_amount,
                          int offset_frequency,
                          float squash_amount,
                          int squash_frequency)
{
  bool tx = (tile_axes & 1) != 0;
  bool ty = (tile_axes & 2) != 0;
  float3 p = co * scale;
  float3 q = co;

  float bw_base = brick_width;
  float bw_squash = brick_width * squash_amount;
  float rh = row_height;
  int nx_base = 0;
  int nx_squash = 0;
  int ny = 0;
  bool periodic = false;

  if ((tx || ty) && scale != 0.0f && brick_width > 0.0f && row_height > 0.0f) {
    periodic = true;
    float period_abs = 2.0f * abs(scale);
    if (tx) {
      q.x = bl_tile_wrap_period(q.x);
      p.x = q.x * scale;
      nx_base = max(1, int(floor(period_abs / brick_width + 0.5f)));
      bw_base = period_abs / float(nx_base);
      if (squash_amount > 0.0f) {
        nx_squash = max(1, int(floor(period_abs / (bw_base * squash_amount) + 0.5f)));
        bw_squash = period_abs / float(nx_squash);
      }
      else {
        nx_squash = nx_base;
        bw_squash = bw_base;
      }
    }
    if (ty) {
      q.y = bl_tile_wrap_period(q.y);
      p.y = q.y * scale;
      ny = max(1, int(floor(period_abs / row_height + 0.5f)));
      rh = period_abs / float(ny);
    }
  }

  int rownum = int(floor(p.y / rh));
  int rownum_key = rownum;
  if (periodic && ty && ny > 0) {
    rownum_key = bl_tile_wrap_index(rownum, ny);
  }

  float row_width = bw_base;
  float offset = 0.0f;
  bool squashed_row = false;
  if (offset_frequency != 0 && squash_frequency != 0) {
    squashed_row = bl_tile_wrap_index(rownum_key, squash_frequency) == 0;
    if (squashed_row) {
      row_width = (periodic && tx) ? bw_squash : bw_base * squash_amount;
    }
    if (bl_tile_wrap_index(rownum_key, offset_frequency) != 0) {
      offset = 0.0f;
    }
    else {
      offset = row_width * offset_amount;
    }
  }
  if (!(row_width > 1.0e-20f)) {
    row_width = 1.0e-20f;
  }

  int bricknum = int(floor((p.x + offset) / row_width));
  int bricknum_key = bricknum;
  if (periodic && tx) {
    int bricks = squashed_row ? nx_squash : nx_base;
    if (bricks > 0) {
      bricknum_key = bl_tile_wrap_index(bricknum, bricks);
    }
  }

  float x = (p.x + offset) - row_width * bricknum;
  float y = p.y - rh * rownum;

  uint hash_key = (uint(rownum_key) << 16u) + (uint(bricknum_key) & 0xFFFFu);
  float tint = clamp((integer_noise(int(hash_key)) + bias), 0.0f, 1.0f);

  float min_dist = min(min(x, y), min(row_width - x, rh - y));
  if (min_dist >= mortar_size) {
    return float2(tint, 0.0f);
  }
  if (mortar_smooth == 0.0f) {
    return float2(tint, 1.0f);
  }
  min_dist = 1.0f - min_dist / mortar_size;
  return float2(tint, smoothstep(0.0f, mortar_smooth, min_dist));
}

[[node]]
void node_tex_brick(float3 co,
                    float4 color1,
                    float4 color2,
                    float4 mortar,
                    float scale,
                    float mortar_size,
                    float mortar_smooth,
                    float bias,
                    float brick_width,
                    float row_height,
                    float offset_amount,
                    float offset_frequency,
                    float squash_amount,
                    float squash_frequency,
                    float tile_axes,
                    float4 &color,
                    float &fac)
{
  float2 f2 = calc_brick_texture(co,
                                 scale,
                                 int(tile_axes),
                                 mortar_size,
                                 mortar_smooth,
                                 bias,
                                 brick_width,
                                 row_height,
                                 offset_amount,
                                 int(offset_frequency),
                                 squash_amount,
                                 int(squash_frequency));
  float tint = f2.x;
  float f = f2.y;
  if (f != 1.0f) {
    float facm = 1.0f - tint;
    color1 = facm * color1 + tint * color2;
  }
  color = mix(color1, mortar, f);
  fac = f;
}
