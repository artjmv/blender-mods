/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/util.h"

CCL_NAMESPACE_BEGIN

/* Native Tileable helpers for modern procedural textures (period T = 2 on [-1, 1]).
 * Mirrors the CPU reference in BLI_noise_periodic.hh. */

ccl_device_inline float ccl_tile_wrap_period(float v)
{
  return v - 2.0f * floorf((v + 1.0f) * 0.5f);
}

ccl_device_inline float ccl_tile_wave_coeff(float coeff, bool tiled)
{
  if (!tiled || coeff == 0.0f) {
    return coeff;
  }
  float cycles = coeff * 2.0f / 6.283185307179586476925f;
  float k = (cycles >= 0.0f) ? floorf(cycles + 0.5f) : ceilf(cycles - 0.5f);
  if (k == 0.0f) {
    k = (cycles >= 0.0f) ? 1.0f : -1.0f;
  }
  return k * 3.14159265358979323846f;
}

ccl_device_inline float ccl_tile_ring_sq(float v, bool tiled)
{
  if (!tiled) {
    return v * v;
  }
  float w = 3.14159265358979323846f * ccl_tile_wrap_period(v);
  float k = 1.0f / 3.14159265358979323846f;
  return 2.0f * k * k * (1.0f - cosf(w));
}

ccl_device_inline int ccl_tile_axis_cells(float frequency, bool tiled)
{
  if (!tiled || frequency == 0.0f) {
    return 0;
  }
  float count = floorf(fabsf(frequency) * 2.0f + 0.5f);
  if (count < 1.0f) {
    return 1;
  }
  return int(fminf(count, 2147483520.0f));
}

ccl_device_inline float ccl_tile_axis_frequency(float frequency, bool tiled)
{
  if (!tiled || frequency == 0.0f) {
    return frequency;
  }
  int cells = ccl_tile_axis_cells(frequency, tiled);
  float mag = float(cells) * 0.5f;
  return (frequency < 0.0f) ? -mag : mag;
}

ccl_device_inline float ccl_tile_wrap_cell_coord(float cell, int period)
{
  if (period <= 0) {
    return cell;
  }
  float m = cell - floorf(cell / float(period)) * float(period);
  return (m == 0.0f) ? 0.0f : m;
}

ccl_device_inline int ccl_tile_wrap_index(int key, int period)
{
  if (period <= 0) {
    return key;
  }
  int m = key - (key / period) * period;
  if (m < 0) {
    m += period;
  }
  return m;
}

CCL_NAMESPACE_END
