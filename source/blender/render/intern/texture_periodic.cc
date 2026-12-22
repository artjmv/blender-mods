/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup render
 *
 * Periodic (tileable) versions of the legacy procedural texture generators.
 *
 * The coordinate domain of the Texture Node Editor is `[-1, 1]` on X and Y (pixel centers
 * map through `(i + 0.5) / size * 2 - 1`), so a texture repeats seamlessly when its
 * procedural period equals two coordinate units on each enabled axis.
 *
 * Noise based generators call the periodic lattice noise primitives from
 * `noise_periodic.cc`. Wave based generators (Marble, Wood, Magic) keep the original
 * waveforms, but their linear phase coefficient is snapped to an integer number of wave
 * cycles per texture period so the phase itself is continuous across the tile boundary.
 */

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"
#include "BLI_noise_c.hh"
#include "BLI_noise_periodic.hh"
#include "BLI_utildefines.hh"

#include "RE_texture.h"

#include "texture_common.h"
#include "texture_periodic.hh"

namespace blender {

/** Period in procedural coordinate units that equals one full editor texture. */
static constexpr float TILE_PERIOD = 2.0f;
static constexpr float TWO_PI_F = 6.283185307179586476925f;

/* -------------------------------------------------------------------- */
/** \name Helpers
 * \{ */

/**
 * Reduce a coordinate into the centered fundamental period `[-P/2, P/2)`. Wave phases use it
 * so coordinates separated by a full period produce bit-identical wave arguments, which also
 * keeps deeply nested trigonometric generators (Magic) numerically periodic.
 */
static float wrap_periodic(float v, float period)
{
  if (period <= 0.0f) {
    return v;
  }
  const double half = 0.5 * double(period);
  double u = double(v) + half;
  u -= double(period) * std::floor(u / double(period));
  return float(u - half);
}

/** Snap a linear phase coefficient to an integer number of wave cycles per texture. */
static float wave_coeff(float coeff, bool tiled, float period)
{
  if (!tiled || coeff == 0.0f) {
    return coeff;
  }
  const float cycles = coeff * period / TWO_PI_F;
  float k = roundf(cycles);
  if (k == 0.0f) {
    k = (cycles >= 0.0f) ? 1.0f : -1.0f;
  }
  return k * TWO_PI_F / period;
}

/**
 * Periodic counterpart of `v * v`. Near the origin it approximates `v * v`, but it is
 * smooth and periodic with `period`, so a radial phase built from it stays continuous
 * across tiles.
 */
static float ring_sq(float v, bool tiled, float period)
{
  if (!tiled) {
    return v * v;
  }
  const float w = TWO_PI_F * wrap_periodic(v, period) / period;
  const float k = period / TWO_PI_F;
  return 2.0f * k * k * (1.0f - cosf(w));
}

static float tex_sin(float a)
{
  return 0.5f + 0.5f * sinf(a);
}

static float tex_saw(float a)
{
  const float b = 6.28318530717958647692f;
  int n = int(a / b);
  a -= n * b;
  if (a < 0.0f) {
    a += b;
  }
  return a / b;
}

static float tex_tri(float a)
{
  const float b = 6.28318530717958647692f;
  const float rmax = 1.0f;
  a = rmax - 2.0f * fabsf(floorf((a * (1.0f / b)) + 0.5f) - (a * (1.0f / b)));
  return a;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Clouds
 * \{ */

static int periodic_clouds(const Tex *tex,
                           const float v[3],
                           TexResult *texres,
                           bool tile_x,
                           bool tile_y)
{
  int rv = TEX_INT;
  const bool hard = (tex->noisetype != TEX_NOISESOFT);
  const float px = tile_x ? TILE_PERIOD : 0.0f;
  const float py = tile_y ? TILE_PERIOD : 0.0f;

  texres->tin = BLI_noise_periodic_generic_turbulence(
      tex->noisesize, v[0], v[1], v[2], tex->noisedepth, hard, tex->noisebasis, px, py, 0.0f);

  if (tex->stype == TEX_COLOR) {
    texres->trgba[0] = texres->tin;
    texres->trgba[1] = BLI_noise_periodic_generic_turbulence(
        tex->noisesize, v[1], v[0], v[2], tex->noisedepth, hard, tex->noisebasis, py, px, 0.0f);
    /* Third channel samples (y, z, x); original x is the lattice Z axis of this call. */
    texres->trgba[2] = BLI_noise_periodic_generic_turbulence(
        tex->noisesize, v[1], v[2], v[0], tex->noisedepth, hard, tex->noisebasis, py, 0.0f, px);
    BRICONTRGB;
    texres->trgba[3] = 1.0f;
    return (rv | TEX_RGB);
  }

  BRICONT;
  return rv;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Wood
 * \{ */

static float periodic_wood_int(const Tex *tex,
                               float x,
                               float y,
                               float z,
                               bool tile_x,
                               bool tile_y)
{
  float wi = 0.0f;
  const short wf = tex->noisebasis2;
  const short wt = tex->stype;
  const bool hard = (tex->noisetype != TEX_NOISESOFT);
  const float px = tile_x ? TILE_PERIOD : 0.0f;
  const float py = tile_y ? TILE_PERIOD : 0.0f;

  float (*waveform[3])(float);
  waveform[0] = tex_sin;
  waveform[1] = tex_saw;
  waveform[2] = tex_tri;
  const short wave_idx = (wf > TEX_TRI || wf < TEX_SIN) ? 0 : wf;

  const float wx = tile_x ? wrap_periodic(x, TILE_PERIOD) : x;
  const float wy = tile_y ? wrap_periodic(y, TILE_PERIOD) : y;
  const float cx = wave_coeff(10.0f, tile_x, TILE_PERIOD);
  const float cy = wave_coeff(10.0f, tile_y, TILE_PERIOD);

  if (wt == TEX_BAND) {
    wi = waveform[wave_idx](cx * wx + cy * wy + 10.0f * z);
  }
  else if (wt == TEX_RING) {
    const float sq = ring_sq(x, tile_x, TILE_PERIOD) + ring_sq(y, tile_y, TILE_PERIOD) + z * z;
    wi = waveform[wave_idx](sqrtf(sq) * 20.0f);
  }
  else if (wt == TEX_BANDNOISE) {
    wi = tex->turbul * BLI_noise_periodic_generic_noise(
                           tex->noisesize, x, y, z, hard, tex->noisebasis, px, py, 0.0f);
    wi = waveform[wave_idx](cx * wx + cy * wy + 10.0f * z + wi);
  }
  else if (wt == TEX_RINGNOISE) {
    const float sq = ring_sq(x, tile_x, TILE_PERIOD) + ring_sq(y, tile_y, TILE_PERIOD) + z * z;
    wi = tex->turbul * BLI_noise_periodic_generic_noise(
                           tex->noisesize, x, y, z, hard, tex->noisebasis, px, py, 0.0f);
    wi = waveform[wave_idx](sqrtf(sq) * 20.0f + wi);
  }
  return wi;
}

static int periodic_wood(const Tex *tex,
                         const float v[3],
                         TexResult *texres,
                         bool tile_x,
                         bool tile_y)
{
  texres->tin = periodic_wood_int(tex, v[0], v[1], v[2], tile_x, tile_y);
  BRICONT;
  return TEX_INT;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Marble
 * \{ */

static int periodic_marble(const Tex *tex,
                           const float v[3],
                           TexResult *texres,
                           bool tile_x,
                           bool tile_y)
{
  const short wf = tex->noisebasis2;
  const short mt = tex->stype;
  const bool hard = (tex->noisetype != TEX_NOISESOFT);
  const float px = tile_x ? TILE_PERIOD : 0.0f;
  const float py = tile_y ? TILE_PERIOD : 0.0f;

  float (*waveform[3])(float);
  waveform[0] = tex_sin;
  waveform[1] = tex_saw;
  waveform[2] = tex_tri;
  const short wave_idx = (wf > TEX_TRI || wf < TEX_SIN) ? 0 : wf;

  const float cx = wave_coeff(5.0f, tile_x, TILE_PERIOD);
  const float cy = wave_coeff(5.0f, tile_y, TILE_PERIOD);
  const float wx = tile_x ? wrap_periodic(v[0], TILE_PERIOD) : v[0];
  const float wy = tile_y ? wrap_periodic(v[1], TILE_PERIOD) : v[1];
  const float n = cx * wx + cy * wy + 5.0f * v[2];

  float mi = n + tex->turbul *
                     BLI_noise_periodic_generic_turbulence(tex->noisesize,
                                                           v[0],
                                                           v[1],
                                                           v[2],
                                                           tex->noisedepth,
                                                           hard,
                                                           tex->noisebasis,
                                                           px,
                                                           py,
                                                           0.0f);

  if (mt >= TEX_SOFT) {
    mi = waveform[wave_idx](mi);
    if (mt == TEX_SHARP) {
      mi = sqrtf(mi);
    }
    else if (mt == TEX_SHARPER) {
      mi = sqrtf(sqrtf(mi));
    }
  }

  texres->tin = mi;
  BRICONT;
  return TEX_INT;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Magic
 * \{ */

static int periodic_magic(const Tex *tex,
                          const float v[3],
                          TexResult *texres,
                          bool tile_x,
                          bool tile_y)
{
  float x, y, z;
  const float turb = tex->turbul / 5.0f;
  const int n = tex->noisedepth;

  /* The first sin/cos layer is the only one reading raw coordinates; snapping its per-axis
   * coefficient makes every later (nested) layer periodic as well. */
  const float cx = wave_coeff(5.0f, tile_x, TILE_PERIOD);
  const float cy = wave_coeff(5.0f, tile_y, TILE_PERIOD);
  const float cz = 5.0f;

  const float wx = tile_x ? wrap_periodic(v[0], TILE_PERIOD) : v[0];
  const float wy = tile_y ? wrap_periodic(v[1], TILE_PERIOD) : v[1];

  x = sinf(cx * wx + cy * wy + cz * v[2]);
  y = cosf(-cx * wx + cy * wy - cz * v[2]);
  z = -cosf(-cx * wx - cy * wy + cz * v[2]);
  if (n > 0) {
    x *= turb;
    y *= turb;
    z *= turb;
    y = -cosf(x - y + z);
    y *= turb;
    if (n > 1) {
      x = cosf(x - y - z);
      x *= turb;
      if (n > 2) {
        z = sinf(-x - y - z);
        z *= turb;
        if (n > 3) {
          x = -cosf(-x + y - z);
          x *= turb;
          if (n > 4) {
            y = -sinf(-x + y + z);
            y *= turb;
            if (n > 5) {
              y = -cosf(-x + y + z);
              y *= turb;
              if (n > 6) {
                x = cosf(x + y + z);
                x *= turb;
                if (n > 7) {
                  z = sinf(x + y - z);
                  z *= turb;
                  if (n > 8) {
                    x = -cosf(-x - y + z);
                    x *= turb;
                    if (n > 9) {
                      y = -sinf(x - y + z);
                      y *= turb;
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

  if (turb != 0.0f) {
    const float turb2 = turb * 2.0f;
    x /= turb2;
    y /= turb2;
    z /= turb2;
  }
  texres->trgba[0] = 0.5f - x;
  texres->trgba[1] = 0.5f - y;
  texres->trgba[2] = 0.5f - z;
  texres->tin = (1.0f / 3.0f) * (texres->trgba[0] + texres->trgba[1] + texres->trgba[2]);

  BRICONTRGB;
  texres->trgba[3] = 1.0f;
  return TEX_RGB;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stucci
 * \{ */

static int periodic_stucci(const Tex *tex,
                           const float v[3],
                           TexResult *texres,
                           bool tile_x,
                           bool tile_y)
{
  const bool hard = (tex->noisetype != TEX_NOISESOFT);
  const float px = tile_x ? TILE_PERIOD : 0.0f;
  const float py = tile_y ? TILE_PERIOD : 0.0f;

  const float b2 = BLI_noise_periodic_generic_noise(
      tex->noisesize, v[0], v[1], v[2], hard, tex->noisebasis, px, py, 0.0f);

  float ofs = tex->turbul / 200.0f;
  if (tex->stype) {
    ofs *= (b2 * b2);
  }

  texres->tin = BLI_noise_periodic_generic_noise(
      tex->noisesize, v[0], v[1], v[2] + ofs, hard, tex->noisebasis, px, py, 0.0f);

  if (tex->stype == TEX_WALLOUT) {
    texres->tin = 1.0f - texres->tin;
  }
  texres->tin = std::max(texres->tin, 0.0f);
  return TEX_INT;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Musgrave
 * \{ */

static int periodic_musgrave(const Tex *tex,
                             const float v[3],
                             TexResult *texres,
                             bool tile_x,
                             bool tile_y)
{
  const float ns = (tex->noisesize != 0.0f) ? tex->noisesize : 1.0f;
  const float u[3] = {v[0] / ns, v[1] / ns, v[2] / ns};
  const float px = tile_x ? (TILE_PERIOD / ns) : 0.0f;
  const float py = tile_y ? (TILE_PERIOD / ns) : 0.0f;

  float value;
  switch (tex->stype) {
    case TEX_MFRACTAL:
      value = BLI_noise_periodic_mg_multi_fractal(u[0],
                                                  u[1],
                                                  u[2],
                                                  tex->mg_H,
                                                  tex->mg_lacunarity,
                                                  tex->mg_octaves,
                                                  tex->noisebasis,
                                                  px,
                                                  py);
      break;
    case TEX_RIDGEDMF:
      value = BLI_noise_periodic_mg_ridged_multi_fractal(u[0],
                                                         u[1],
                                                         u[2],
                                                         tex->mg_H,
                                                         tex->mg_lacunarity,
                                                         tex->mg_octaves,
                                                         tex->mg_offset,
                                                         tex->mg_gain,
                                                         tex->noisebasis,
                                                         px,
                                                         py);
      break;
    case TEX_HYBRIDMF:
      value = BLI_noise_periodic_mg_hybrid_multi_fractal(u[0],
                                                         u[1],
                                                         u[2],
                                                         tex->mg_H,
                                                         tex->mg_lacunarity,
                                                         tex->mg_octaves,
                                                         tex->mg_offset,
                                                         tex->mg_gain,
                                                         tex->noisebasis,
                                                         px,
                                                         py);
      break;
    case TEX_FBM:
      value = BLI_noise_periodic_mg_fbm(u[0],
                                        u[1],
                                        u[2],
                                        tex->mg_H,
                                        tex->mg_lacunarity,
                                        tex->mg_octaves,
                                        tex->noisebasis,
                                        px,
                                        py);
      break;
    case TEX_HTERRAIN:
      value = BLI_noise_periodic_mg_hetero_terrain(u[0],
                                                   u[1],
                                                   u[2],
                                                   tex->mg_H,
                                                   tex->mg_lacunarity,
                                                   tex->mg_octaves,
                                                   tex->mg_offset,
                                                   tex->noisebasis,
                                                   px,
                                                   py);
      break;
    default:
      value = 0.0f;
      break;
  }

  texres->tin = tex->ns_outscale * value;
  BRICONT;
  return TEX_INT;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Voronoi
 * \{ */

static int periodic_voronoi(const Tex *tex,
                            const float v[3],
                            TexResult *texres,
                            bool tile_x,
                            bool tile_y)
{
  int rv = TEX_INT;
  float da[4], pa[12];
  const float aw1 = fabsf(tex->vn_w1);
  const float aw2 = fabsf(tex->vn_w2);
  const float aw3 = fabsf(tex->vn_w3);
  const float aw4 = fabsf(tex->vn_w4);
  float sc = (aw1 + aw2 + aw3 + aw4);
  if (sc != 0.0f) {
    sc = tex->ns_outscale / sc;
  }

  const float ns = (tex->noisesize != 0.0f) ? tex->noisesize : 1.0f;
  int nx = 0, ny = 0;
  float ux = v[0] / ns, uy = v[1] / ns;
  if (tile_x) {
    nx = std::max(1, int(std::lround(double(TILE_PERIOD) / double(ns))));
    ux = v[0] * (float(nx) / TILE_PERIOD);
  }
  if (tile_y) {
    ny = std::max(1, int(std::lround(double(TILE_PERIOD) / double(ns))));
    uy = v[1] * (float(ny) / TILE_PERIOD);
  }
  const float uz = v[2] / ns;

  BLI_noise_periodic_voronoi(ux, uy, uz, nx, ny, 0, da, pa, tex->vn_mexp, tex->vn_distm);
  texres->tin = sc * fabsf(dot_v4v4(&tex->vn_w1, da));

  const bool is_color = ELEM(tex->vn_coltype, TEX_COL1, TEX_COL2, TEX_COL3);
  if (is_color) {
    float ca[3];
    BLI_noise_cell_v3(pa[0], pa[1], pa[2], ca);
    texres->trgba[0] = aw1 * ca[0];
    texres->trgba[1] = aw1 * ca[1];
    texres->trgba[2] = aw1 * ca[2];
    BLI_noise_cell_v3(pa[3], pa[4], pa[5], ca);
    texres->trgba[0] += aw2 * ca[0];
    texres->trgba[1] += aw2 * ca[1];
    texres->trgba[2] += aw2 * ca[2];
    BLI_noise_cell_v3(pa[6], pa[7], pa[8], ca);
    texres->trgba[0] += aw3 * ca[0];
    texres->trgba[1] += aw3 * ca[1];
    texres->trgba[2] += aw3 * ca[2];
    BLI_noise_cell_v3(pa[9], pa[10], pa[11], ca);
    texres->trgba[0] += aw4 * ca[0];
    texres->trgba[1] += aw4 * ca[1];
    texres->trgba[2] += aw4 * ca[2];
    if (ELEM(tex->vn_coltype, TEX_COL2, TEX_COL3)) {
      float t1 = (da[1] - da[0]) * 10.0f;
      t1 = std::min(t1, 1.0f);
      if (tex->vn_coltype == TEX_COL3) {
        t1 *= texres->tin;
      }
      else {
        t1 *= sc;
      }
      texres->trgba[0] *= t1;
      texres->trgba[1] *= t1;
      texres->trgba[2] *= t1;
    }
    else {
      texres->trgba[0] *= sc;
      texres->trgba[1] *= sc;
      texres->trgba[2] *= sc;
    }
    BRICONTRGB;
    texres->trgba[3] = 1.0f;
    return (rv | TEX_RGB);
  }

  BRICONT;
  return rv;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Distorted Noise
 * \{ */

static int periodic_distnoise(const Tex *tex,
                              const float v[3],
                              TexResult *texres,
                              bool tile_x,
                              bool tile_y)
{
  const float ns = (tex->noisesize != 0.0f) ? tex->noisesize : 1.0f;
  const float px = tile_x ? (TILE_PERIOD / ns) : 0.0f;
  const float py = tile_y ? (TILE_PERIOD / ns) : 0.0f;

  texres->tin = BLI_noise_periodic_mg_variable_lacunarity(v[0] / ns,
                                                          v[1] / ns,
                                                          v[2] / ns,
                                                          tex->dist_amount,
                                                          tex->noisebasis,
                                                          tex->noisebasis2,
                                                          px,
                                                          py);
  BRICONT;
  return TEX_INT;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Entry points
 * \{ */

bool tex_periodic_supported(int tex_type)
{
  switch (tex_type) {
    case TEX_CLOUDS:
    case TEX_DISTNOISE:
    case TEX_VORONOI:
    case TEX_MUSGRAVE:
    case TEX_MARBLE:
    case TEX_WOOD:
    case TEX_STUCCI:
    case TEX_MAGIC:
      return true;
    default:
      return false;
  }
}

int tex_periodic_eval(const Tex *tex,
                      const float texvec[3],
                      TexResult *texres,
                      bool tile_x,
                      bool tile_y)
{
  if (tex == nullptr || (!tile_x && !tile_y)) {
    return 0;
  }
  switch (tex->type) {
    case TEX_CLOUDS:
      return periodic_clouds(tex, texvec, texres, tile_x, tile_y);
    case TEX_WOOD:
      return periodic_wood(tex, texvec, texres, tile_x, tile_y);
    case TEX_MARBLE:
      return periodic_marble(tex, texvec, texres, tile_x, tile_y);
    case TEX_MAGIC:
      return periodic_magic(tex, texvec, texres, tile_x, tile_y);
    case TEX_STUCCI:
      return periodic_stucci(tex, texvec, texres, tile_x, tile_y);
    case TEX_MUSGRAVE:
      return periodic_musgrave(tex, texvec, texres, tile_x, tile_y);
    case TEX_VORONOI:
      return periodic_voronoi(tex, texvec, texres, tile_x, tile_y);
    case TEX_DISTNOISE:
      return periodic_distnoise(tex, texvec, texres, tile_x, tile_y);
    default:
      return 0;
  }
}

/** \} */

}  // namespace blender
