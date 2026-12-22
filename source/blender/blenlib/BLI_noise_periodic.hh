/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bli
 *
 * Periodically tileable counterparts of the legacy `noise_c.cc` noise functions.
 *
 * The legacy procedural texture generators sample lattice noise at arbitrarily scaled
 * coordinates. To make them periodic without post-processing, every lattice lookup is
 * wrapped modulo an integer cell period on the periodic axes and the frequency of each
 * octave is snapped so that a full texture period covers an integer number of cells.
 *
 * Period arguments are expressed in the same coordinate units as the evaluated point.
 * A period of zero (or a negative value) disables periodicity on that axis, in which case
 * the lattice lookup behaves like the original non-periodic function.
 */

#pragma once

#include <cmath>

namespace blender {

namespace noise::periodic {

/* Wrap the hash key only. Neighbor offsets stay in the unwrapped lattice. */
inline int wrap_cell(const int i, const int period)
{
  if (period <= 0) {
    return i;
  }
  const int m = i % period;
  return m < 0 ? m + period : m;
}

struct Axis {
  double frequency;
  int cells;
};

/* Recompute from the requested frequency at each octave, before applying distortion. */
inline Axis octave_axis(const double frequency, const double period)
{
  if (period <= 0.0 || frequency == 0.0) {
    return {frequency, 0};
  }
  const double count = std::round(std::abs(frequency) * period);
  /* Keep room for adjacent lattice points and avoid out-of-range conversions. */
  const int cells = !(count >= 1.0) ? 1 : (count > 2147483645.0 ? 2147483645 : int(count));
  return {std::copysign(double(cells) / period, frequency), cells};
}

/** Texture Editor coordinate period: the editor domain is [-1, 1] on every axis. */
inline constexpr double kTilePeriod = 2.0;
inline constexpr float kTilePeriodF = 2.0f;
inline constexpr double kTwoPiD = 6.283185307179586476925;
inline constexpr float kTwoPiF = 6.283185307179586476925f;

/** Reduce a coordinate into the centered fundamental period [-period/2, period/2). */
inline double wrap_period(const double v, const double period = kTilePeriod)
{
  if (period <= 0.0) {
    return v;
  }
  const double half = 0.5 * period;
  double u = v + half;
  u -= period * std::floor(u / period);
  return u - half;
}

inline float wrap_period(const float v, const float period = kTilePeriodF)
{
  return float(wrap_period(double(v), double(period)));
}

/** Snap a linear phase coefficient to an integer number of wave cycles per period. */
inline float wave_coeff(const float coeff,
                        const bool tiled,
                        const float period = kTilePeriodF)
{
  if (!tiled || coeff == 0.0f || period <= 0.0f) {
    return coeff;
  }
  const double cycles = double(coeff) * double(period) / kTwoPiD;
  double k = std::round(cycles);
  if (k == 0.0) {
    k = (cycles >= 0.0) ? 1.0 : -1.0;
  }
  return float(k * kTwoPiD / double(period));
}

/**
 * Smooth periodic counterpart of `v * v`, equal to `v * v` to second order at the origin and
 * with zero derivative at the tile seam. Mirrors `ring_sq` in texture_periodic.cc.
 */
inline float ring_sq(const float v, const bool tiled, const float period = kTilePeriodF)
{
  if (!tiled || period <= 0.0f) {
    return v * v;
  }
  const float w = kTwoPiF * wrap_period(v, period) / period;
  const float k = period / kTwoPiF;
  return 2.0f * k * k * (1.0f - std::cos(w));
}

/** Effective frequency on one axis: integer cells per texture period, preserving the sign. */
inline float axis_frequency(const float frequency,
                            const bool tiled,
                            const double period = kTilePeriod)
{
  if (!tiled || frequency == 0.0f) {
    return frequency;
  }
  return float(octave_axis(double(frequency), period).frequency);
}

/** Number of wrapped lattice cells on a periodic axis (0 disables wrapping). */
inline int axis_cells(const float frequency,
                      const bool tiled,
                      const double period = kTilePeriod)
{
  if (!tiled || frequency == 0.0f) {
    return 0;
  }
  return octave_axis(double(frequency), period).cells;
}

/** Wrap a cell coordinate (already carrying its fractional part) modulo an integer period. */
inline float wrap_cell_coord(const float cell, const int period)
{
  if (period <= 0) {
    return cell;
  }
  double m = std::fmod(double(cell), double(period));
  if (m < 0.0) {
    m += double(period);
  }
  /* Normalize negative zero so downstream hashes receive bit-identical keys. */
  return (m == 0.0) ? 0.0f : float(m);
}

/** Wrap an integer lattice index into [0, period). Returns the input when period <= 0. */
inline int wrap_index(const int key, const int period)
{
  if (period <= 0) {
    return key;
  }
  const int m = key % period;
  return m < 0 ? m + period : m;
}

}  // namespace noise::periodic

/** Periodic equivalent of `BLI_noise_generic_noise`. */
float BLI_noise_periodic_generic_noise(float noisesize,
                                       float x,
                                       float y,
                                       float z,
                                       bool hard,
                                       int noisebasis,
                                       float period_x,
                                       float period_y,
                                       float period_z);

/** Periodic equivalent of `BLI_noise_generic_turbulence` (all octaves wrap). */
float BLI_noise_periodic_generic_turbulence(float noisesize,
                                            float x,
                                            float y,
                                            float z,
                                            int octaves,
                                            bool hard,
                                            int noisebasis,
                                            float period_x,
                                            float period_y,
                                            float period_z);

float BLI_noise_periodic_mg_fbm(float x,
                                float y,
                                float z,
                                float H,
                                float lacunarity,
                                float octaves,
                                int noisebasis,
                                float period_x,
                                float period_y);

float BLI_noise_periodic_mg_multi_fractal(float x,
                                          float y,
                                          float z,
                                          float H,
                                          float lacunarity,
                                          float octaves,
                                          int noisebasis,
                                          float period_x,
                                          float period_y);

float BLI_noise_periodic_mg_hetero_terrain(float x,
                                           float y,
                                           float z,
                                           float H,
                                           float lacunarity,
                                           float octaves,
                                           float offset,
                                           int noisebasis,
                                           float period_x,
                                           float period_y);

float BLI_noise_periodic_mg_hybrid_multi_fractal(float x,
                                                 float y,
                                                 float z,
                                                 float H,
                                                 float lacunarity,
                                                 float octaves,
                                                 float offset,
                                                 float gain,
                                                 int noisebasis,
                                                 float period_x,
                                                 float period_y);

float BLI_noise_periodic_mg_ridged_multi_fractal(float x,
                                                 float y,
                                                 float z,
                                                 float H,
                                                 float lacunarity,
                                                 float octaves,
                                                 float offset,
                                                 float gain,
                                                 int noisebasis,
                                                 float period_x,
                                                 float period_y);

float BLI_noise_periodic_mg_variable_lacunarity(float x,
                                                float y,
                                                float z,
                                                float distortion,
                                                int nbas1,
                                                int nbas2,
                                                float period_x,
                                                float period_y);

/**
 * Periodic Worley/Voronoi feature points. `period_x`/`period_y` are integer cell periods in
 * lattice coordinates (zero disables wrapping on that axis).
 */
void BLI_noise_periodic_voronoi(float x,
                                float y,
                                float z,
                                int period_x,
                                int period_y,
                                int period_z,
                                float *da,
                                float *pa,
                                float me,
                                int dtype);

}  // namespace blender
