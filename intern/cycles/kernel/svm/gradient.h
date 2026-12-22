/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"
#include "kernel/svm/modern_periodic.h"

CCL_NAMESPACE_BEGIN

/* Gradient */

ccl_device float svm_gradient_tileable(const float3 p,
                                       const NodeGradientType type,
                                       const int axes)
{
  const bool tx = (axes & 1) != 0;
  const bool ty = (axes & 2) != 0;
  const bool tz = (axes & 4) != 0;
  const float wx = tx ? ccl_tile_wrap_period(p.x) : p.x;
  const float wy = ty ? ccl_tile_wrap_period(p.y) : p.y;
  const float wz = tz ? ccl_tile_wrap_period(p.z) : p.z;
  if (type == NODE_BLEND_LINEAR) {
    const float x = tx ? fabsf(wx) : p.x;
    return saturatef(x);
  }
  if (type == NODE_BLEND_QUADRATIC) {
    const float x = tx ? fabsf(wx) : p.x;
    const float r = fmaxf(x, 0.0f);
    return saturatef(r * r);
  }
  if (type == NODE_BLEND_EASING) {
    const float x = tx ? fabsf(wx) : p.x;
    const float r = fminf(fmaxf(x, 0.0f), 1.0f);
    const float t = r * r;
    return 3.0f * t - 2.0f * t * r;
  }
  if (type == NODE_BLEND_DIAGONAL) {
    const float x = tx ? fabsf(wx) : p.x;
    const float y = ty ? fabsf(wy) : p.y;
    return saturatef((x + y) * 0.5f);
  }
  if (type == NODE_BLEND_RADIAL) {
    const float x = tx ? fabsf(wx) : p.x;
    const float y = ty ? fabsf(wy) : p.y;
    const float ang = atan2f(y, x);
    if (tx && ty) {
      return saturatef(ang / (M_PI_F * 0.5f));
    }
    return saturatef(ang / M_2PI_F + 0.5f);
  }
  const float sx = tx ? ccl_tile_ring_sq(wx, true) : p.x * p.x;
  const float sy = ty ? ccl_tile_ring_sq(wy, true) : p.y * p.y;
  const float sz = tz ? ccl_tile_ring_sq(wz, true) : p.z * p.z;
  const float r = fmaxf(0.999999f - sqrtf(sx + sy + sz), 0.0f);
  if (type == NODE_BLEND_QUADRATIC_SPHERE) {
    return r * r;
  }
  if (type == NODE_BLEND_SPHERICAL) {
    return r;
  }
  return 0.0f;
}

ccl_device float svm_gradient(const float3 p, NodeGradientType type, int tile_axes)
{
  if (tile_axes != 0) {
    return svm_gradient_tileable(p, type, tile_axes);
  }
  float x;
  float y;
  float z;

  x = p.x;
  y = p.y;
  z = p.z;

  if (type == NODE_BLEND_LINEAR) {
    return x;
  }
  if (type == NODE_BLEND_QUADRATIC) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
  }
  if (type == NODE_BLEND_EASING) {
    const float r = fminf(fmaxf(x, 0.0f), 1.0f);
    const float t = r * r;

    return (3.0f * t - 2.0f * t * r);
  }
  if (type == NODE_BLEND_DIAGONAL) {
    return (x + y) * 0.5f;
  }
  if (type == NODE_BLEND_RADIAL) {
    return atan2f(y, x) / M_2PI_F + 0.5f;
  }

  /* Bias a little bit for the case where p is a unit length vector,
   * to get exactly zero instead of a small random value depending
   * on float precision. */
  const float r = fmaxf(0.999999f - sqrtf(x * x + y * y + z * z), 0.0f);

  if (type == NODE_BLEND_QUADRATIC_SPHERE) {
    return r * r;
  }
  if (type == NODE_BLEND_SPHERICAL) {
    return r;
  }

  return 0.0f;
}

ccl_device_noinline void svm_node_tex_gradient(
    ccl_private float *ccl_restrict stack, const ccl_global SVMNodeTexGradient &ccl_restrict node)
{
  const float3 co = stack_load_float3(stack, node.co);

  float f = svm_gradient(co, node.gradient_type, node.tile_axes);
  f = saturatef(f);

  if (stack_valid(node.fac_offset)) {
    stack_store_float(stack, node.fac_offset, f);
  }
  if (stack_valid(node.color_offset)) {
    stack_store_float3(stack, node.color_offset, make_float3(f, f, f));
  }
}

CCL_NAMESPACE_END
