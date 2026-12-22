/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bli
 *
 * Periodic (tileable) lattice noise primitives.
 *
 * Every basis function sampled by the legacy procedural textures (`Blender Original`,
 * `Original Perlin`, `Improved Perlin`, the Voronoi family and `Cell Noise`) is rebuilt on
 * top of a lattice hash that wraps integer cell indices modulo an integer period per axis.
 * Because the noise value only depends on the wrapped cell indices, the field is exactly
 * periodic and continuous across the wrap boundary (the corner hashes coincide there).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_utildefines.hh"
#include "BLI_noise_periodic.hh"

namespace blender {

/* -------------------------------------------------------------------- */
/** \name Lattice hash and helpers
 * \{ */

BLI_INLINE uint32_t phash(int x, int y, int z)
{
  uint32_t h = uint32_t(x) * 0x8da6b343u;
  h ^= uint32_t(y) * 0xd8163841u;
  h ^= uint32_t(z) * 0xcb1ab31fu;
  h ^= h >> 15;
  h *= 0x2c1b3c6du;
  h ^= h >> 12;
  h *= 0x297a2d39u;
  h ^= h >> 15;
  return h;
}

BLI_INLINE int pwrap(int i, int p)
{
  return noise::periodic::wrap_cell(i, p);
}

BLI_INLINE float fade5(float t)
{
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

BLI_INLINE float smooth3(float t)
{
  return t * t * (3.0f - 2.0f * t);
}

/** Split one 32 bit hash in three floats in [0, 1). */
BLI_INLINE void hash3_to_floats(uint32_t h, float r[3])
{
  r[0] = float(h & 0x3ffu) * (1.0f / 1024.0f);
  r[1] = float((h >> 10) & 0x3ffu) * (1.0f / 1024.0f);
  r[2] = float((h >> 20) & 0x3ffu) * (1.0f / 1024.0f);
}

/** Random unit vector in [-1, 1], used by the Blender Original value-gradient noise. */
BLI_INLINE void hash_to_gradient(uint32_t h, float g[3])
{
  float r[3];
  hash3_to_floats(h, r);
  g[0] = r[0] * 2.0f - 1.0f;
  g[1] = r[1] * 2.0f - 1.0f;
  g[2] = r[2] * 2.0f - 1.0f;
  const float len = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  if (len > 1e-4f) {
    const float inv = 1.0f / len;
    g[0] *= inv;
    g[1] *= inv;
    g[2] *= inv;
  }
  else {
    g[0] = 1.0f;
    g[1] = 0.0f;
    g[2] = 0.0f;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Perlin bases (Original Perlin / Improved Perlin)
 * \{ */

/** Gradient function used by the legacy `newPerlin`. */
BLI_INLINE float grad16(uint32_t h, float x, float y, float z)
{
  const int hv = int(h & 15u);
  const float u = hv < 8 ? x : y;
  const float v = hv < 4 ? y : (hv == 12 || hv == 14) ? x : z;
  return ((hv & 1) == 0 ? u : -u) + ((hv & 2) == 0 ? v : -v);
}

static float perlin_periodic(float x,
                             float y,
                             float z,
                             int period_x,
                             int period_y,
                             int period_z,
                             bool improved)
{
  const float fx = floorf(x);
  const float fy = floorf(y);
  const float fz = floorf(z);
  const int ix = int(fx), iy = int(fy), iz = int(fz);
  const float rx = x - fx, ry = y - fy, rz = z - fz;

  const int X0 = pwrap(ix, period_x), X1 = pwrap(ix + 1, period_x);
  const int Y0 = pwrap(iy, period_y), Y1 = pwrap(iy + 1, period_y);
  const int Z0 = pwrap(iz, period_z), Z1 = pwrap(iz + 1, period_z);

  const float n000 = grad16(phash(X0, Y0, Z0), rx, ry, rz);
  const float n100 = grad16(phash(X1, Y0, Z0), rx - 1.0f, ry, rz);
  const float n010 = grad16(phash(X0, Y1, Z0), rx, ry - 1.0f, rz);
  const float n110 = grad16(phash(X1, Y1, Z0), rx - 1.0f, ry - 1.0f, rz);
  const float n001 = grad16(phash(X0, Y0, Z1), rx, ry, rz - 1.0f);
  const float n101 = grad16(phash(X1, Y0, Z1), rx - 1.0f, ry, rz - 1.0f);
  const float n011 = grad16(phash(X0, Y1, Z1), rx, ry - 1.0f, rz - 1.0f);
  const float n111 = grad16(phash(X1, Y1, Z1), rx - 1.0f, ry - 1.0f, rz - 1.0f);

  const float u = improved ? fade5(rx) : smooth3(rx);
  const float v = improved ? fade5(ry) : smooth3(ry);
  const float w = improved ? fade5(rz) : smooth3(rz);

  const float nx00 = n000 + u * (n100 - n000);
  const float nx10 = n010 + u * (n110 - n010);
  const float nx01 = n001 + u * (n101 - n001);
  const float nx11 = n011 + u * (n111 - n011);
  const float nxy0 = nx00 + v * (nx10 - nx00);
  const float nxy1 = nx01 + v * (nx11 - nx01);
  const float val = nxy0 + w * (nxy1 - nxy0);
  /* Mirror the normalization of the legacy bases (classic Perlin is scaled by 1.5). */
  return improved ? val : val * 1.5f;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Blender Original noise
 * \{ */

static float blender_original_periodic(
    float x, float y, float z, int period_x, int period_y, int period_z)
{
  const float fx = floorf(x), fy = floorf(y), fz = floorf(z);
  const float ox = x - fx, oy = y - fy, oz = z - fz;
  const int ix = int(fx), iy = int(fy), iz = int(fz);
  const float jx = ox - 1.0f, jy = oy - 1.0f, jz = oz - 1.0f;

  const int X0 = pwrap(ix, period_x), X1 = pwrap(ix + 1, period_x);
  const int Y0 = pwrap(iy, period_y), Y1 = pwrap(iy + 1, period_y);
  const int Z0 = pwrap(iz, period_z), Z1 = pwrap(iz + 1, period_z);

  float cn1 = ox * ox;
  float cn2 = oy * oy;
  float cn3 = oz * oz;
  float cn4 = jx * jx;
  float cn5 = jy * jy;
  float cn6 = jz * jz;

  cn1 = 1.0f - 3.0f * cn1 + 2.0f * cn1 * ox;
  cn2 = 1.0f - 3.0f * cn2 + 2.0f * cn2 * oy;
  cn3 = 1.0f - 3.0f * cn3 + 2.0f * cn3 * oz;
  cn4 = 1.0f - 3.0f * cn4 - 2.0f * cn4 * jx;
  cn5 = 1.0f - 3.0f * cn5 - 2.0f * cn5 * jy;
  cn6 = 1.0f - 3.0f * cn6 - 2.0f * cn6 * jz;

  float g[3];
  float n = 0.5f;

  hash_to_gradient(phash(X0, Y0, Z0), g);
  n += (cn1 * cn2 * cn3) * (g[0] * ox + g[1] * oy + g[2] * oz);
  hash_to_gradient(phash(X0, Y0, Z1), g);
  n += (cn1 * cn2 * cn6) * (g[0] * ox + g[1] * oy + g[2] * jz);
  hash_to_gradient(phash(X0, Y1, Z0), g);
  n += (cn1 * cn5 * cn3) * (g[0] * ox + g[1] * jy + g[2] * oz);
  hash_to_gradient(phash(X0, Y1, Z1), g);
  n += (cn1 * cn5 * cn6) * (g[0] * ox + g[1] * jy + g[2] * jz);
  hash_to_gradient(phash(X1, Y0, Z0), g);
  n += (cn4 * cn2 * cn3) * (g[0] * jx + g[1] * oy + g[2] * oz);
  hash_to_gradient(phash(X1, Y0, Z1), g);
  n += (cn4 * cn2 * cn6) * (g[0] * jx + g[1] * oy + g[2] * jz);
  hash_to_gradient(phash(X1, Y1, Z0), g);
  n += (cn4 * cn5 * cn3) * (g[0] * jx + g[1] * jy + g[2] * oz);
  hash_to_gradient(phash(X1, Y1, Z1), g);
  n += (cn4 * cn5 * cn6) * (g[0] * jx + g[1] * jy + g[2] * jz);

  return std::clamp(n, 0.0f, 1.0f);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cell noise
 * \{ */

static float cell_noise_unsigned_periodic(
    float x, float y, float z, int period_x, int period_y, int period_z)
{
  /* Match the epsilon guard of the legacy cell noise on unit coordinates. */
  x = (x + 0.000001f) * 1.00001f;
  y = (y + 0.000001f) * 1.00001f;
  z = (z + 0.000001f) * 1.00001f;

  const int xi = pwrap(int(floorf(x)), period_x);
  const int yi = pwrap(int(floorf(y)), period_y);
  const int zi = pwrap(int(floorf(z)), period_z);
  uint32_t n = uint32_t(xi) + uint32_t(yi) * 1301u + uint32_t(zi) * 314159u;
  n ^= (n << 13);
  const uint32_t m = n * (n * n * 15731u + 789221u) + 1376312589u;
  /* The legacy function converts the wrapped 32 bit signed result to float. */
  return float(int32_t(m)) * (1.0f / 4294967296.0f);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Voronoi
 * \{ */

BLI_INLINE float voronoi_dist(float x, float y, float z, float e, int dtype)
{
  switch (dtype) {
    case 1:
      return x * x + y * y + z * z;
    case 2:
      return fabsf(x) + fabsf(y) + fabsf(z);
    case 3: {
      x = fabsf(x);
      y = fabsf(y);
      z = fabsf(z);
      const float t = x > y ? x : y;
      return z > t ? z : t;
    }
    case 4: {
      const float d = sqrtf(fabsf(x)) + sqrtf(fabsf(y)) + sqrtf(fabsf(z));
      return d * d;
    }
    case 5:
      x *= x;
      y *= y;
      z *= z;
      return sqrtf(sqrtf(x * x + y * y + z * z));
    case 6:
      return powf(powf(fabsf(x), e) + powf(fabsf(y), e) + powf(fabsf(z), e), 1.0f / e);
    case 0:
    default:
      return sqrtf(x * x + y * y + z * z);
  }
}

void BLI_noise_periodic_voronoi(float x,
                                float y,
                                float z,
                                int period_x,
                                int period_y,
                                int period_z,
                                float *da,
                                float *pa,
                                float me,
                                int dtype)
{
  const int xi = int(floorf(x));
  const int yi = int(floorf(y));
  const int zi = int(floorf(z));
  da[0] = da[1] = da[2] = da[3] = 1e10f;

  for (int xx = xi - 1; xx <= xi + 1; xx++) {
    const int kx = pwrap(xx, period_x);
    for (int yy = yi - 1; yy <= yi + 1; yy++) {
      const int ky = pwrap(yy, period_y);
      for (int zz = zi - 1; zz <= zi + 1; zz++) {
        const int kz = pwrap(zz, period_z);
        float q[3];
        hash3_to_floats(phash(kx, ky, kz), q);
        const float xd = x - (q[0] + float(xx));
        const float yd = y - (q[1] + float(yy));
        const float zd = z - (q[2] + float(zz));
        const float d = voronoi_dist(xd, yd, zd, me, dtype);
        /* Store wrapped cell coordinates so cell colors repeat with the lattice. */
        const float px = q[0] + float(kx);
        const float py = q[1] + float(ky);
        const float pz = q[2] + float(kz);
        if (d < da[0]) {
          da[3] = da[2];
          da[2] = da[1];
          da[1] = da[0];
          da[0] = d;
          pa[9] = pa[6];
          pa[10] = pa[7];
          pa[11] = pa[8];
          pa[6] = pa[3];
          pa[7] = pa[4];
          pa[8] = pa[5];
          pa[3] = pa[0];
          pa[4] = pa[1];
          pa[5] = pa[2];
          pa[0] = px;
          pa[1] = py;
          pa[2] = pz;
        }
        else if (d < da[1]) {
          da[3] = da[2];
          da[2] = da[1];
          da[1] = d;
          pa[9] = pa[6];
          pa[10] = pa[7];
          pa[11] = pa[8];
          pa[6] = pa[3];
          pa[7] = pa[4];
          pa[8] = pa[5];
          pa[3] = px;
          pa[4] = py;
          pa[5] = pz;
        }
        else if (d < da[2]) {
          da[3] = da[2];
          da[2] = d;
          pa[9] = pa[6];
          pa[10] = pa[7];
          pa[11] = pa[8];
          pa[6] = px;
          pa[7] = py;
          pa[8] = pz;
        }
        else if (d < da[3]) {
          da[3] = d;
          pa[9] = px;
          pa[10] = py;
          pa[11] = pz;
        }
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Basis dispatch
 * \{ */

/** Map unsupported basis ids to the default "Blender Original" basis, like the legacy code. */
BLI_INLINE int normalize_basis(int basis)
{
  if (basis == 1 || basis == 2 || (basis >= 3 && basis <= 8) || basis == 14) {
    return basis;
  }
  return 0;
}

static float basis_periodic(int basis,
                            float x,
                            float y,
                            float z,
                            int period_x,
                            int period_y,
                            int period_z,
                            bool signed_mg)
{
  switch (basis) {
    case 1: {
      const float s = perlin_periodic(x, y, z, period_x, period_y, period_z, false);
      return signed_mg ? s : 0.5f + 0.5f * s;
    }
    case 2: {
      const float s = perlin_periodic(x, y, z, period_x, period_y, period_z, true);
      return signed_mg ? s : 0.5f + 0.5f * s;
    }
    case 3:
    case 4:
    case 5:
    case 6:
    case 7:
    case 8: {
      float da[4], pa[12];
      BLI_noise_periodic_voronoi(x, y, z, period_x, period_y, period_z, da, pa, 1.0f, 0);
      float u = 0.0f;
      switch (basis) {
        case 3:
          u = da[0];
          break;
        case 4:
          u = da[1];
          break;
        case 5:
          u = da[2];
          break;
        case 6:
          u = da[3];
          break;
        case 7:
          u = da[1] - da[0];
          break;
        default: {
          const float t = 10.0f * (da[1] - da[0]);
          u = (t > 1.0f) ? 1.0f : t;
          break;
        }
      }
      return signed_mg ? (2.0f * u - 1.0f) : u;
    }
    case 14: {
      const float u = cell_noise_unsigned_periodic(x, y, z, period_x, period_y, period_z);
      return signed_mg ? (2.0f * u - 1.0f) : u;
    }
    case 0:
    default: {
      const float u = blender_original_periodic(x, y, z, period_x, period_y, period_z);
      return signed_mg ? (2.0f * u - 1.0f) : u;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Generic noise / turbulence
 * \{ */

float BLI_noise_periodic_generic_noise(float noisesize,
                                       float x,
                                       float y,
                                       float z,
                                       bool hard,
                                       int noisebasis,
                                       float period_x,
                                       float period_y,
                                       float period_z)
{
  noisebasis = normalize_basis(noisebasis);
  const float off = (noisebasis == 0) ? 1.0f : 0.0f;
  const double inv = (noisesize != 0.0f) ? 1.0 / double(noisesize) : 1.0;
  const double tx = (period_x > 0.0f) ? double(period_x) * inv : 0.0;
  const double ty = (period_y > 0.0f) ? double(period_y) * inv : 0.0;
  const double tz = (period_z > 0.0f) ? double(period_z) * inv : 0.0;

  int nx = 0, ny = 0, nz = 0;
  double sx = 1.0, sy = 1.0, sz = 1.0;
  if (tx > 0.0) {
    nx = std::max(1, int(std::lround(tx)));
    sx = double(nx) / tx;
  }
  if (ty > 0.0) {
    ny = std::max(1, int(std::lround(ty)));
    sy = double(ny) / ty;
  }
  if (tz > 0.0) {
    nz = std::max(1, int(std::lround(tz)));
    sz = double(nz) / tz;
  }
  const float ux = float((double(x) + double(off)) * inv * sx);
  const float uy = float((double(y) + double(off)) * inv * sy);
  const float uz = float((double(z) + double(off)) * inv * sz);

  float t = basis_periodic(noisebasis, ux, uy, uz, nx, ny, nz, false);
  if (hard) {
    t = fabsf(2.0f * t - 1.0f);
  }
  return t;
}

float BLI_noise_periodic_generic_turbulence(float noisesize,
                                            float x,
                                            float y,
                                            float z,
                                            int octaves,
                                            bool hard,
                                            int noisebasis,
                                            float period_x,
                                            float period_y,
                                            float period_z)
{
  noisebasis = normalize_basis(noisebasis);
  const float off = (noisebasis == 0) ? 1.0f : 0.0f;
  const double inv = (noisesize != 0.0f) ? 1.0 / double(noisesize) : 1.0;
  const double tx = (period_x > 0.0f) ? double(period_x) * inv : 0.0;
  const double ty = (period_y > 0.0f) ? double(period_y) * inv : 0.0;
  const double tz = (period_z > 0.0f) ? double(period_z) * inv : 0.0;
  const double bx = (double(x) + double(off)) * inv;
  const double by = (double(y) + double(off)) * inv;
  const double bz = (double(z) + double(off)) * inv;

  double sum = 0.0;
  float amp = 1.0f;
  double fscale = 1.0;
  for (int i = 0; i <= octaves; i++, amp *= 0.5f, fscale *= 2.0) {
    int nx = 0, ny = 0, nz = 0;
    double sx = fscale, sy = fscale, sz = fscale;
    if (tx > 0.0) {
      nx = std::max(1, int(std::lround(tx * fscale)));
      sx = double(nx) / tx;
    }
    if (ty > 0.0) {
      ny = std::max(1, int(std::lround(ty * fscale)));
      sy = double(ny) / ty;
    }
    if (tz > 0.0) {
      nz = std::max(1, int(std::lround(tz * fscale)));
      sz = double(nz) / tz;
    }
    float t = basis_periodic(noisebasis,
                             float(bx * sx),
                             float(by * sy),
                             float(bz * sz),
                             nx,
                             ny,
                             nz,
                             false);
    if (hard) {
      t = fabsf(2.0f * t - 1.0f);
    }
    sum += double(t) * double(amp);
  }

  const float norm = float(1 << octaves) / float((1 << (octaves + 1)) - 1);
  return float(sum) * norm;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Musgrave fractal functions
 * \{ */

BLI_INLINE void mg_octave_scale(
    double s, double period_x, double period_y, double &sx, double &sy, int &nx, int &ny)
{
  if (period_x > 0.0) {
    const auto axis = noise::periodic::octave_axis(s, period_x);
    nx = s > 0.0 ? axis.cells : 1;
    sx = s > 0.0 ? axis.frequency : 1.0 / period_x;
  }
  else {
    nx = 0;
    sx = s;
  }
  if (period_y > 0.0) {
    const auto axis = noise::periodic::octave_axis(s, period_y);
    ny = s > 0.0 ? axis.cells : 1;
    sy = s > 0.0 ? axis.frequency : 1.0 / period_y;
  }
  else {
    ny = 0;
    sy = s;
  }
}

BLI_INLINE float mg_sample(int basis,
                                  double x,
                                  double y,
                                  double z,
                                  double s,
                                  double period_x,
                                  double period_y)
{
  double sx, sy;
  int nx, ny;
  mg_octave_scale(s, period_x, period_y, sx, sy, nx, ny);
  return basis_periodic(basis,
                        float(x * sx),
                        float(y * sy),
                        float(z * s),
                        nx,
                        ny,
                        0,
                        true);
}

float BLI_noise_periodic_mg_fbm(float x,
                                float y,
                                float z,
                                float H,
                                float lacunarity,
                                float octaves,
                                int noisebasis,
                                float period_x,
                                float period_y)
{
  const double px = period_x, py = period_y;
  const double lac = lacunarity;
  const double pwHL = pow(double(lacunarity), -double(H));
  double value = 0.0, pwr = 1.0, s = 1.0;
  const int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value += double(mg_sample(noisebasis, x, y, z, s, px, py)) * pwr;
    pwr *= pwHL;
    s *= lac;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    value += double(rmd) * double(mg_sample(noisebasis, x, y, z, s, px, py)) * pwr;
  }
  return float(value);
}

float BLI_noise_periodic_mg_multi_fractal(float x,
                                          float y,
                                          float z,
                                          float H,
                                          float lacunarity,
                                          float octaves,
                                          int noisebasis,
                                          float period_x,
                                          float period_y)
{
  const double px = period_x, py = period_y;
  const double lac = lacunarity;
  const double pwHL = pow(double(lacunarity), -double(H));
  double value = 1.0, pwr = 1.0, s = 1.0;
  const int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value *= (pwr * double(mg_sample(noisebasis, x, y, z, s, px, py)) + 1.0);
    pwr *= pwHL;
    s *= lac;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    value *= (double(rmd) * double(mg_sample(noisebasis, x, y, z, s, px, py)) * pwr + 1.0);
  }
  return float(value);
}

float BLI_noise_periodic_mg_hetero_terrain(float x,
                                           float y,
                                           float z,
                                           float H,
                                           float lacunarity,
                                           float octaves,
                                           float offset,
                                           int noisebasis,
                                           float period_x,
                                           float period_y)
{
  const double px = period_x, py = period_y;
  const double lac = lacunarity;
  double value = double(offset) + double(mg_sample(noisebasis, x, y, z, 1.0, px, py));
  double pwHL = pow(double(lacunarity), -double(H));
  double pwr = pwHL;
  double s = lac;
  const int n = int(octaves);
  for (int i = 1; i < n; i++) {
    const double increment = (double(mg_sample(noisebasis, x, y, z, s, px, py)) + double(offset)) *
                             pwr * value;
    value += increment;
    pwr *= pwHL;
    s *= lac;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    const double increment = (double(mg_sample(noisebasis, x, y, z, s, px, py)) + double(offset)) *
                             pwr * value;
    value += double(rmd) * increment;
  }
  return float(value);
}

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
                                                 float period_y)
{
  const double px = period_x, py = period_y;
  const double lac = lacunarity;
  double result = double(mg_sample(noisebasis, x, y, z, 1.0, px, py)) + double(offset);
  double weight = double(gain) * result;
  const double pwHL = pow(double(lacunarity), -double(H));
  double pwr = pwHL;
  double s = lac;
  const int n = int(octaves);
  int i = 1;
  for (; (weight > 0.001) && (i < n); i++) {
    weight = std::min(weight, 1.0);
    const double signal = (double(mg_sample(noisebasis, x, y, z, s, px, py)) + double(offset)) *
                          pwr;
    pwr *= pwHL;
    result += weight * signal;
    weight *= double(gain) * signal;
    s *= lac;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    result += double(rmd) *
              ((double(mg_sample(noisebasis, x, y, z, s, px, py)) + double(offset)) * pwr);
  }
  return float(result);
}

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
                                                 float period_y)
{
  const double px = period_x, py = period_y;
  const double lac = lacunarity;
  double signal = double(offset) -
                  double(fabsf(mg_sample(noisebasis, x, y, z, 1.0, px, py)));
  signal *= signal;
  double result = signal;
  const double pwHL = pow(double(lacunarity), -double(H));
  double pwr = pwHL;
  double s = 1.0;
  const int n = int(octaves);
  for (int i = 1; i < n; i++) {
    s *= lac;
    double weight = signal * double(gain);
    if (weight > 1.0) {
      weight = 1.0;
    }
    else if (weight < 0.0) {
      weight = 0.0;
    }
    signal = double(offset) - double(fabsf(mg_sample(noisebasis, x, y, z, s, px, py)));
    signal *= signal;
    signal *= weight;
    result += signal * pwr;
    pwr *= pwHL;
  }
  return float(result);
}

float BLI_noise_periodic_mg_variable_lacunarity(float x,
                                                float y,
                                                float z,
                                                float distortion,
                                                int nbas1,
                                                int nbas2,
                                                float period_x,
                                                float period_y)
{
  const double px = period_x, py = period_y;
  double sx = 1.0, sy = 1.0;
  int nx = 0, ny = 0;
  if (px > 0.0) {
    nx = std::max(1, int(std::lround(px)));
    sx = double(nx) / px;
  }
  if (py > 0.0) {
    ny = std::max(1, int(std::lround(py)));
    sy = double(ny) / py;
  }
  const double xd = double(x), yd = double(y), zd = double(z);
  const double d = distortion;
  const double rv0 = double(basis_periodic(
                        nbas1, float((xd + 13.5) * sx), float((yd + 13.5) * sy), float(zd + 13.5),
                        nx, ny, 0, true)) * d;
  const double rv1 = double(basis_periodic(nbas1,
                                           float(xd * sx),
                                           float(yd * sy),
                                           float(zd),
                                           nx,
                                           ny,
                                           0,
                                           true)) * d;
  const double rv2 = double(basis_periodic(
                        nbas1, float((xd - 13.5) * sx), float((yd - 13.5) * sy), float(zd - 13.5),
                        nx, ny, 0, true)) * d;

  return basis_periodic(nbas2,
                        float((xd + rv0) * sx),
                        float((yd + rv1) * sy),
                        float(zd + rv2),
                        nx,
                        ny,
                        0,
                        true);
}

/** \} */

}  // namespace blender
