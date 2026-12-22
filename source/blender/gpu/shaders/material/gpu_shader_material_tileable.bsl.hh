/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_math_base.bsl.hh"

/* Shared Native periodicity helpers for procedural Texture Editor nodes (period T = 2 on the
 * [-1, 1] editor domain). Mirrors noise::periodic in BLI_noise_periodic.hh. */

float bl_tile_wrap_period(float v)
{
  return v - 2.0f * floor((v + 1.0f) * 0.5f);
}

float bl_tile_wave_coeff(float coeff, bool tiled)
{
  if (!tiled || coeff == 0.0f) {
    return coeff;
  }
  float cycles = coeff * 2.0f / 6.283185307179586476925f;
  float k = (cycles >= 0.0f) ? floor(cycles + 0.5f) : ceil(cycles - 0.5f);
  if (k == 0.0f) {
    k = (cycles >= 0.0f) ? 1.0f : -1.0f;
  }
  return k * 3.14159265358979323846f;
}

float bl_tile_ring_sq(float v, bool tiled)
{
  if (!tiled) {
    return v * v;
  }
  float w = 3.14159265358979323846f * bl_tile_wrap_period(v);
  float k = 1.0f / 3.14159265358979323846f;
  return 2.0f * k * k * (1.0f - cos(w));
}

int bl_tile_axis_cells(float frequency, bool tiled)
{
  if (!tiled || frequency == 0.0f) {
    return 0;
  }
  float count = floor(abs(frequency) * 2.0f + 0.5f);
  if (count < 1.0f) {
    return 1;
  }
  return int(min(count, 2147483520.0f));
}

float bl_tile_axis_frequency(float frequency, bool tiled)
{
  if (!tiled || frequency == 0.0f) {
    return frequency;
  }
  int cells = bl_tile_axis_cells(frequency, tiled);
  float mag = float(cells) * 0.5f;
  return (frequency < 0.0f) ? -mag : mag;
}

float bl_tile_wrap_cell_coord(float cell, int period)
{
  if (period <= 0) {
    return cell;
  }
  float m = cell - floor(cell / float(period)) * float(period);
  return (m == 0.0f) ? 0.0f : m;
}

int bl_tile_wrap_index(int key, int period)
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
