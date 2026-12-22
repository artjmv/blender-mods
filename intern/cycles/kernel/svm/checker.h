/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"
#include "kernel/svm/modern_periodic.h"

CCL_NAMESPACE_BEGIN

/* Checker */

ccl_device float svm_checker(const float3 co, const float scale, const int tile_axes)
{
  float3 p;
  if (tile_axes != 0 && scale != 0.0f) {
    float snapped = fmaxf(1.0f, floorf(fabsf(scale) + 0.5f));
    if (scale < 0.0f) {
      snapped = -snapped;
    }
    p.x = ((tile_axes & 1) != 0) ? snapped * ccl_tile_wrap_period(co.x) + 0.000001f :
                                   (co.x * scale + 0.000001f) * 0.999999f;
    p.y = ((tile_axes & 2) != 0) ? snapped * ccl_tile_wrap_period(co.y) + 0.000001f :
                                   (co.y * scale + 0.000001f) * 0.999999f;
    p.z = ((tile_axes & 4) != 0) ? snapped * ccl_tile_wrap_period(co.z) + 0.000001f :
                                   (co.z * scale + 0.000001f) * 0.999999f;
  }
  else {
    /* avoid precision issues on unit coordinates */
    p.x = (co.x * scale + 0.000001f) * 0.999999f;
    p.y = (co.y * scale + 0.000001f) * 0.999999f;
    p.z = (co.z * scale + 0.000001f) * 0.999999f;
  }

  const int xi = abs(float_to_int(floorf(p.x)));
  const int yi = abs(float_to_int(floorf(p.y)));
  const int zi = abs(float_to_int(floorf(p.z)));

  return ((xi % 2 == yi % 2) == (zi % 2)) ? 1.0f : 0.0f;
}

ccl_device_noinline void svm_node_tex_checker(
    ccl_private float *ccl_restrict stack, const ccl_global SVMNodeTexChecker &ccl_restrict node)
{
  const float3 co = stack_load_float3(stack, node.co);
  const float3 color1 = stack_load(stack, node.color1);
  const float3 color2 = stack_load(stack, node.color2);
  const float scale = stack_load(stack, node.scale);

  const float f = svm_checker(co, scale, node.tile_axes & 7);

  if (stack_valid(node.color_offset)) {
    stack_store_float3(stack, node.color_offset, (f == 1.0f) ? color1 : color2);
  }
  if (stack_valid(node.fac_offset)) {
    stack_store_float(stack, node.fac_offset, f);
  }
}

CCL_NAMESPACE_END
