/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"
#include "kernel/svm/modern_periodic.h"

CCL_NAMESPACE_BEGIN

/* Brick */

ccl_device_inline float brick_noise(uint n) /* fast integer noise */
{
  uint nn;
  n = (n + 1013) & 0x7fffffff;
  n = (n >> 13) ^ n;
  nn = (n * (n * n * 60493 + 19990303) + 1376312589) & 0x7fffffff;
  return 0.5f * ((float)nn / 1073741824.0f);
}

ccl_device_noinline_cpu float2 svm_brick(const float3 co,
                                         const float scale,
                                         const int tile_axes,
                                         const float mortar_size,
                                         const float mortar_smooth,
                                         const float bias,
                                         const float brick_width,
                                         const float row_height,
                                         const float offset_amount,
                                         const int offset_frequency,
                                         const float squash_amount,
                                         const int squash_frequency)
{
  const bool tx = (tile_axes & 1) != 0;
  const bool ty = (tile_axes & 2) != 0;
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
    const float period_abs = 2.0f * fabsf(scale);
    if (tx) {
      q.x = ccl_tile_wrap_period(q.x);
      p.x = q.x * scale;
      nx_base = max(1, int(floorf(period_abs / brick_width + 0.5f)));
      bw_base = period_abs / float(nx_base);
      if (squash_amount > 0.0f) {
        nx_squash = max(1, int(floorf(period_abs / (bw_base * squash_amount) + 0.5f)));
        bw_squash = period_abs / float(nx_squash);
      }
      else {
        nx_squash = nx_base;
        bw_squash = bw_base;
      }
    }
    if (ty) {
      q.y = ccl_tile_wrap_period(q.y);
      p.y = q.y * scale;
      ny = max(1, int(floorf(period_abs / row_height + 0.5f)));
      rh = period_abs / float(ny);
    }
  }

  int rownum = floor_to_int(p.y / rh);
  int rownum_key = rownum;
  if (periodic && ty && ny > 0) {
    rownum_key = ccl_tile_wrap_index(rownum, ny);
  }

  float row_width = bw_base;
  float offset = 0.0f;
  bool squashed_row = false;
  if (offset_frequency != 0 && squash_frequency != 0) {
    squashed_row = (rownum_key % squash_frequency) == 0;
    if (squashed_row) {
      row_width = (periodic && tx) ? bw_squash : bw_base * squash_amount;
    }
    offset = (rownum_key % offset_frequency != 0) ? 0.0f : (row_width * offset_amount);
  }
  if (!(row_width > 1.0e-20f)) {
    row_width = 1.0e-20f;
  }

  int bricknum = floor_to_int((p.x + offset) / row_width);
  int bricknum_key = bricknum;
  if (periodic && tx) {
    const int bricks = squashed_row ? nx_squash : nx_base;
    if (bricks > 0) {
      bricknum_key = ccl_tile_wrap_index(bricknum, bricks);
    }
  }

  const float x = (p.x + offset) - row_width * bricknum;
  const float y = p.y - rh * rownum;

  const uint hash_key = (uint(rownum_key) << 16u) + (uint(bricknum_key) & 0xFFFFu);
  const float tint = saturatef((brick_noise(hash_key) + bias));

  float min_dist = min(min(x, y), min(row_width - x, rh - y));
  float mortar;
  if (min_dist >= mortar_size) {
    mortar = 0.0f;
  }
  else if (mortar_smooth == 0.0f) {
    mortar = 1.0f;
  }
  else {
    min_dist = 1.0f - min_dist / mortar_size;
    mortar = smoothstepf(min_dist / mortar_smooth);
  }
  return make_float2(tint, mortar);
}

ccl_device_noinline void svm_node_tex_brick(ccl_private float *ccl_restrict stack,
                                            const ccl_global SVMNodeTexBrick &ccl_restrict node)
{
  const float3 co = stack_load_float3(stack, node.co);

  float3 color1 = stack_load(stack, node.color1);
  const float3 color2 = stack_load(stack, node.color2);
  const float3 mortar = stack_load(stack, node.mortar);

  const float scale = stack_load(stack, node.scale);
  const float mortar_size = stack_load(stack, node.mortar_size);
  const float mortar_smooth = stack_load(stack, node.mortar_smooth);
  const float bias = stack_load(stack, node.bias);
  const float brick_width = stack_load(stack, node.brick_width);
  const float row_height = stack_load(stack, node.row_height);

  const float2 f2 = svm_brick(co,
                              scale,
                              node.tile_axes & 3,
                              mortar_size,
                              mortar_smooth,
                              bias,
                              brick_width,
                              row_height,
                              node.offset_amount,
                              int(node.offset_frequency),
                              node.squash_amount,
                              int(node.squash_frequency));

  const float tint = f2.x;
  const float f = f2.y;

  if (f != 1.0f) {
    const float facm = 1.0f - tint;
    color1 = facm * color1 + tint * color2;
  }

  if (stack_valid(node.color_offset)) {
    stack_store_float3(stack, node.color_offset, color1 * (1.0f - f) + mortar * f);
  }
  if (stack_valid(node.fac_offset)) {
    stack_store_float(stack, node.fac_offset, f);
  }
}

CCL_NAMESPACE_END
