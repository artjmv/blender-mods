/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Periodic ("Tileable") evaluation math for the legacy procedural texture kernels.
 *
 * Mirrors `source/blender/blenlib/intern/noise_periodic.cc` and the GLSL shared library
 * `source/blender/nodes/texture/node_texture_periodic_glsl.hh` (`bl_ltp_*`) so Cycles CPU/GPU,
 * EEVEE and GPU Compute share the same periodic lattice, basis and fractal definitions.
 * Legacy domain is [-1, 1] on X/Y; the period in procedural coordinate units is 2.0. */

#define CCL_CLASSIC_TILE_PERIOD 2.0f
#define CCL_CLASSIC_TWO_PI 6.28318530717958647692f

ccl_device_inline int ccl_classic_pwrap(int i, int p)
{
  if (p <= 0) {
    return i;
  }
  const int m = i % p;
  return (m < 0) ? (m + p) : m;
}

ccl_device_inline float ccl_classic_lround_near(float v)
{
  return (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
}

ccl_device_inline float ccl_classic_wrap_periodic(float v, float period)
{
  if (period <= 0.0f) {
    return v;
  }
  float u = v + 0.5f * period;
  u -= period * floorf(u / period);
  return u - 0.5f * period;
}

ccl_device_inline float3 ccl_classic_tile_period_xy(bool tile_x, bool tile_y)
{
  return make_float3(tile_x ? CCL_CLASSIC_TILE_PERIOD : 0.0f,
                     tile_y ? CCL_CLASSIC_TILE_PERIOD : 0.0f,
                     0.0f);
}

ccl_device_inline float3 ccl_classic_wrap_periodic_xyz(float3 p, float3 period)
{
  return make_float3(ccl_classic_wrap_periodic(p.x, period.x),
                     ccl_classic_wrap_periodic(p.y, period.y),
                     ccl_classic_wrap_periodic(p.z, period.z));
}

ccl_device_inline float3 ccl_classic_tile_wrap_xy(float3 p, bool tile_x, bool tile_y)
{
  return ccl_classic_wrap_periodic_xyz(p, ccl_classic_tile_period_xy(tile_x, tile_y));
}

ccl_device_inline int ccl_classic_snap_cell_period(float period, float scale)
{
  if (period <= 0.0f) {
    return 0;
  }
  return max(1, int(ccl_classic_lround_near(period * scale)));
}

ccl_device_inline float ccl_classic_wave_coeff(float coeff, bool tiled, float period)
{
  if (!tiled || coeff == 0.0f || period <= 0.0f) {
    return coeff;
  }
  const float cycles = coeff * period / CCL_CLASSIC_TWO_PI;
  float k = ccl_classic_lround_near(cycles);
  if (k == 0.0f) {
    k = (cycles >= 0.0f) ? 1.0f : -1.0f;
  }
  return k * CCL_CLASSIC_TWO_PI / period;
}

ccl_device_inline float ccl_classic_ring_sq(float v, bool tiled, float period)
{
  if (!tiled || period <= 0.0f) {
    return v * v;
  }
  const float w = CCL_CLASSIC_TWO_PI * ccl_classic_wrap_periodic(v, period) / period;
  const float k = period / CCL_CLASSIC_TWO_PI;
  return 2.0f * k * k * (1.0f - cosf(w));
}

/* --- Periodic lattice hash and gradients --- */

ccl_device_inline uint ccl_classic_phash(int x, int y, int z)
{
  uint h = uint(x) * 0x8da6b343u;
  h ^= uint(y) * 0xd8163841u;
  h ^= uint(z) * 0xcb1ab31fu;
  h ^= h >> 15u;
  h *= 0x2c1b3c6du;
  h ^= h >> 12u;
  h *= 0x297a2d39u;
  h ^= h >> 15u;
  return h;
}

ccl_device_inline float3 ccl_classic_hash3(uint h)
{
  return make_float3(float(h & 0x3ffu),
                     float((h >> 10u) & 0x3ffu),
                     float((h >> 20u) & 0x3ffu)) *
         (1.0f / 1024.0f);
}

ccl_device_inline float3 ccl_classic_hash_gradient(uint h)
{
  float3 g = ccl_classic_hash3(h) * 2.0f - make_float3(1.0f, 1.0f, 1.0f);
  const float len = sqrtf(dot(g, g));
  if (len > 1e-4f) {
    return g * (1.0f / len);
  }
  return make_float3(1.0f, 0.0f, 0.0f);
}

ccl_device_inline float ccl_classic_fade5_p(float t)
{
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

ccl_device_inline float ccl_classic_smooth3_p(float t)
{
  return t * t * (3.0f - 2.0f * t);
}

ccl_device_inline float ccl_classic_grad16_p(uint h, float x, float y, float z)
{
  const int hv = int(h & 15u);
  const float u = hv < 8 ? x : y;
  const float v = hv < 4 ? y : ((hv == 12 || hv == 14) ? x : z);
  return ((hv & 1) == 0 ? u : -u) + ((hv & 2) == 0 ? v : -v);
}

/* --- Periodic noise bases --- */

ccl_device_inline float ccl_classic_perlin_periodic(float3 p, int3 cell_period, bool improved)
{
  const float fx = floorf(p.x);
  const float fy = floorf(p.y);
  const float fz = floorf(p.z);
  const int ix = int(fx), iy = int(fy), iz = int(fz);
  const float rx = p.x - fx, ry = p.y - fy, rz = p.z - fz;

  const int X0 = ccl_classic_pwrap(ix, cell_period.x);
  const int X1 = ccl_classic_pwrap(ix + 1, cell_period.x);
  const int Y0 = ccl_classic_pwrap(iy, cell_period.y);
  const int Y1 = ccl_classic_pwrap(iy + 1, cell_period.y);
  const int Z0 = ccl_classic_pwrap(iz, cell_period.z);
  const int Z1 = ccl_classic_pwrap(iz + 1, cell_period.z);

  const float n000 = ccl_classic_grad16_p(ccl_classic_phash(X0, Y0, Z0), rx, ry, rz);
  const float n100 = ccl_classic_grad16_p(ccl_classic_phash(X1, Y0, Z0), rx - 1.0f, ry, rz);
  const float n010 = ccl_classic_grad16_p(ccl_classic_phash(X0, Y1, Z0), rx, ry - 1.0f, rz);
  const float n110 = ccl_classic_grad16_p(
      ccl_classic_phash(X1, Y1, Z0), rx - 1.0f, ry - 1.0f, rz);
  const float n001 = ccl_classic_grad16_p(ccl_classic_phash(X0, Y0, Z1), rx, ry, rz - 1.0f);
  const float n101 = ccl_classic_grad16_p(
      ccl_classic_phash(X1, Y0, Z1), rx - 1.0f, ry, rz - 1.0f);
  const float n011 = ccl_classic_grad16_p(
      ccl_classic_phash(X0, Y1, Z1), rx, ry - 1.0f, rz - 1.0f);
  const float n111 = ccl_classic_grad16_p(
      ccl_classic_phash(X1, Y1, Z1), rx - 1.0f, ry - 1.0f, rz - 1.0f);

  const float u = improved ? ccl_classic_fade5_p(rx) : ccl_classic_smooth3_p(rx);
  const float v = improved ? ccl_classic_fade5_p(ry) : ccl_classic_smooth3_p(ry);
  const float w = improved ? ccl_classic_fade5_p(rz) : ccl_classic_smooth3_p(rz);

  const float nx00 = n000 + u * (n100 - n000);
  const float nx10 = n010 + u * (n110 - n010);
  const float nx01 = n001 + u * (n101 - n001);
  const float nx11 = n011 + u * (n111 - n011);
  const float nxy0 = nx00 + v * (nx10 - nx00);
  const float nxy1 = nx01 + v * (nx11 - nx01);
  const float val = nxy0 + w * (nxy1 - nxy0);
  return improved ? val : val * 1.5f;
}

ccl_device_inline float3 ccl_classic_hash_gradient_xyz(int x, int y, int z)
{
  return ccl_classic_hash_gradient(ccl_classic_phash(x, y, z));
}

ccl_device_inline float ccl_classic_blender_original_periodic(float3 p, int3 cell_period)
{
  const float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
  const float ox = p.x - fx, oy = p.y - fy, oz = p.z - fz;
  const int ix = int(fx), iy = int(fy), iz = int(fz);
  const float jx = ox - 1.0f, jy = oy - 1.0f, jz = oz - 1.0f;

  const int X0 = ccl_classic_pwrap(ix, cell_period.x);
  const int X1 = ccl_classic_pwrap(ix + 1, cell_period.x);
  const int Y0 = ccl_classic_pwrap(iy, cell_period.y);
  const int Y1 = ccl_classic_pwrap(iy + 1, cell_period.y);
  const int Z0 = ccl_classic_pwrap(iz, cell_period.z);
  const int Z1 = ccl_classic_pwrap(iz + 1, cell_period.z);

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

  float n = 0.5f;
  float3 g;
  g = ccl_classic_hash_gradient_xyz(X0, Y0, Z0);
  n += (cn1 * cn2 * cn3) * (g.x * ox + g.y * oy + g.z * oz);
  g = ccl_classic_hash_gradient_xyz(X0, Y0, Z1);
  n += (cn1 * cn2 * cn6) * (g.x * ox + g.y * oy + g.z * jz);
  g = ccl_classic_hash_gradient_xyz(X0, Y1, Z0);
  n += (cn1 * cn5 * cn3) * (g.x * ox + g.y * jy + g.z * oz);
  g = ccl_classic_hash_gradient_xyz(X0, Y1, Z1);
  n += (cn1 * cn5 * cn6) * (g.x * ox + g.y * jy + g.z * jz);
  g = ccl_classic_hash_gradient_xyz(X1, Y0, Z0);
  n += (cn4 * cn2 * cn3) * (g.x * jx + g.y * oy + g.z * oz);
  g = ccl_classic_hash_gradient_xyz(X1, Y0, Z1);
  n += (cn4 * cn2 * cn6) * (g.x * jx + g.y * oy + g.z * jz);
  g = ccl_classic_hash_gradient_xyz(X1, Y1, Z0);
  n += (cn4 * cn5 * cn3) * (g.x * jx + g.y * jy + g.z * oz);
  g = ccl_classic_hash_gradient_xyz(X1, Y1, Z1);
  n += (cn4 * cn5 * cn6) * (g.x * jx + g.y * jy + g.z * jz);
  return clamp(n, 0.0f, 1.0f);
}

ccl_device_inline float ccl_classic_cell_noise_unsigned_periodic(float3 p, int3 cell_period)
{
  const float x = (p.x + 0.000001f) * 1.00001f;
  const float y = (p.y + 0.000001f) * 1.00001f;
  const float z = (p.z + 0.000001f) * 1.00001f;
  const int xi = ccl_classic_pwrap(int(floorf(x)), cell_period.x);
  const int yi = ccl_classic_pwrap(int(floorf(y)), cell_period.y);
  const int zi = ccl_classic_pwrap(int(floorf(z)), cell_period.z);
  uint n = uint(xi) + uint(yi) * 1301u + uint(zi) * 314159u;
  n ^= (n << 13u);
  const uint m = n * (n * n * 15731u + 789221u) + 1376312589u;
  float f = float(m);
  if ((m & 0x80000000u) != 0u) {
    f -= 4294967296.0f;
  }
  return f * (1.0f / 4294967296.0f);
}

ccl_device_inline float ccl_classic_voronoi_dist_p(float3 d, float e, int dtype)
{
  if (dtype == 1) {
    return d.x * d.x + d.y * d.y + d.z * d.z;
  }
  if (dtype == 2) {
    return fabsf(d.x) + fabsf(d.y) + fabsf(d.z);
  }
  if (dtype == 3) {
    return max(fabsf(d.x), max(fabsf(d.y), fabsf(d.z)));
  }
  if (dtype == 4) {
    const float t = sqrtf(fabsf(d.x)) + sqrtf(fabsf(d.y)) + sqrtf(fabsf(d.z));
    return t * t;
  }
  if (dtype == 5) {
    const float x2 = d.x * d.x, y2 = d.y * d.y, z2 = d.z * d.z;
    return sqrtf(sqrtf(x2 * x2 + y2 * y2 + z2 * z2));
  }
  if (dtype == 6) {
    return powf(powf(fabsf(d.x), e) + powf(fabsf(d.y), e) + powf(fabsf(d.z), e), 1.0f / e);
  }
  return sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
}

struct CCLClassicPeriodicVoronoi {
  float4 da;
  float3 p0, p1, p2, p3;
};

ccl_device CCLClassicPeriodicVoronoi ccl_classic_voronoi_periodic(float3 p,
                                                                 int3 cell_period,
                                                                 float me,
                                                                 int dtype)
{
  CCLClassicPeriodicVoronoi res;
  float da0 = 1e10f, da1 = 1e10f, da2 = 1e10f, da3 = 1e10f;
  float3 p0 = make_float3(0.0f, 0.0f, 0.0f);
  float3 p1 = p0, p2 = p0, p3 = p0;
  const int xi = int(floorf(p.x));
  const int yi = int(floorf(p.y));
  const int zi = int(floorf(p.z));
  for (int xx = xi - 1; xx <= xi + 1; xx++) {
    const int kx = ccl_classic_pwrap(xx, cell_period.x);
    for (int yy = yi - 1; yy <= yi + 1; yy++) {
      const int ky = ccl_classic_pwrap(yy, cell_period.y);
      for (int zz = zi - 1; zz <= zi + 1; zz++) {
        const int kz = ccl_classic_pwrap(zz, cell_period.z);
        const float3 q = ccl_classic_hash3(ccl_classic_phash(kx, ky, kz));
        const float3 d = p - (q + make_float3(float(xx), float(yy), float(zz)));
        const float dist = ccl_classic_voronoi_dist_p(d, me, dtype);
        const float3 pp = q + make_float3(float(kx), float(ky), float(kz));
        if (dist < da0) {
          da3 = da2; da2 = da1; da1 = da0; da0 = dist;
          p3 = p2; p2 = p1; p1 = p0; p0 = pp;
        }
        else if (dist < da1) {
          da3 = da2; da2 = da1; da1 = dist;
          p3 = p2; p2 = p1; p1 = pp;
        }
        else if (dist < da2) {
          da3 = da2; da2 = dist; p3 = p2; p2 = pp;
        }
        else if (dist < da3) {
          da3 = dist; p3 = pp;
        }
      }
    }
  }
  res.da = make_float4(da0, da1, da2, da3);
  res.p0 = p0;
  res.p1 = p1;
  res.p2 = p2;
  res.p3 = p3;
  return res;
}

ccl_device_inline int ccl_classic_normalize_basis(int basis)
{
  if (basis == 1 || basis == 2 || (basis >= 3 && basis <= 8) || basis == 14) {
    return basis;
  }
  return 0;
}

ccl_device_inline float ccl_classic_basis_periodic(int basis,
                                                  float3 p,
                                                  int3 cell_period,
                                                  bool signed_mg)
{
  const int b = ccl_classic_normalize_basis(basis);
  if (b == 1) {
    const float s = ccl_classic_perlin_periodic(p, cell_period, false);
    return signed_mg ? s : (0.5f + 0.5f * s);
  }
  if (b == 2) {
    const float s = ccl_classic_perlin_periodic(p, cell_period, true);
    return signed_mg ? s : (0.5f + 0.5f * s);
  }
  if (b >= 3 && b <= 8) {
    const CCLClassicPeriodicVoronoi v = ccl_classic_voronoi_periodic(p, cell_period, 1.0f, 0);
    float u;
    if (b == 3) {
      u = v.da.x;
    }
    else if (b == 4) {
      u = v.da.y;
    }
    else if (b == 5) {
      u = v.da.z;
    }
    else if (b == 6) {
      u = v.da.w;
    }
    else if (b == 7) {
      u = v.da.y - v.da.x;
    }
    else {
      const float t = 10.0f * (v.da.y - v.da.x);
      u = (t > 1.0f) ? 1.0f : t;
    }
    return signed_mg ? (2.0f * u - 1.0f) : u;
  }
  if (b == 14) {
    const float u = ccl_classic_cell_noise_unsigned_periodic(p, cell_period);
    return signed_mg ? (2.0f * u - 1.0f) : u;
  }
  const float u = ccl_classic_blender_original_periodic(p, cell_period);
  return signed_mg ? (2.0f * u - 1.0f) : u;
}

/* --- Generic periodic noise and turbulence --- */

ccl_device_inline void ccl_classic_octave_axis(float period,
                                               float coord_freq,
                                               float factor,
                                               int &cells,
                                               float &scale)
{
  cells = 0;
  scale = factor;
  if (period > 0.0f && coord_freq > 0.0f) {
    const float tx = period * coord_freq;
    if (tx > 0.0f) {
      cells = max(1, int(ccl_classic_lround_near(tx * factor)));
      scale = float(cells) / tx;
    }
  }
}

ccl_device_inline float ccl_classic_generic_noise_p(float noisesize,
                                                    float3 p,
                                                    bool hard,
                                                    int basis,
                                                    float3 period)
{
  const int b = ccl_classic_normalize_basis(basis);
  const float off = (b == 0) ? 1.0f : 0.0f;
  const float inv = (noisesize != 0.0f) ? (1.0f / noisesize) : 1.0f;
  int cx, cy, cz;
  float sx, sy, sz;
  ccl_classic_octave_axis(period.x, inv, 1.0f, cx, sx);
  ccl_classic_octave_axis(period.y, inv, 1.0f, cy, sy);
  ccl_classic_octave_axis(period.z, inv, 1.0f, cz, sz);
  const float3 base = (p + make_float3(off, off, off)) * inv;
  float t = ccl_classic_basis_periodic(
      b, make_float3(base.x * sx, base.y * sy, base.z * sz), make_int3(cx, cy, cz), false);
  if (hard) {
    t = fabsf(2.0f * t - 1.0f);
  }
  return t;
}

ccl_device_inline float ccl_classic_generic_turbulence_p(float noisesize,
                                                         float3 p,
                                                         int octaves,
                                                         bool hard,
                                                         int basis,
                                                         float3 period)
{
  const int b = ccl_classic_normalize_basis(basis);
  const float off = (b == 0) ? 1.0f : 0.0f;
  const float inv = (noisesize != 0.0f) ? (1.0f / noisesize) : 1.0f;
  const float3 base = (p + make_float3(off, off, off)) * inv;
  float sum = 0.0f;
  float amp = 1.0f;
  float fscale = 1.0f;
  for (int i = 0; i <= octaves; i++) {
    int cx, cy, cz;
    float sx, sy, sz;
    ccl_classic_octave_axis(period.x, inv, fscale, cx, sx);
    ccl_classic_octave_axis(period.y, inv, fscale, cy, sy);
    ccl_classic_octave_axis(period.z, inv, fscale, cz, sz);
    float t = ccl_classic_basis_periodic(
        b, make_float3(base.x * sx, base.y * sy, base.z * sz), make_int3(cx, cy, cz), false);
    if (hard) {
      t = fabsf(2.0f * t - 1.0f);
    }
    sum += t * amp;
    amp *= 0.5f;
    fscale *= 2.0f;
  }
  const int oc = max(0, min(octaves, 29));
  const float norm = float(1 << oc) / float((1 << (oc + 1)) - 1);
  return sum * norm;
}

/* --- Periodic Musgrave fractals --- */

ccl_device_inline float ccl_classic_mg_sample_p(int basis, float3 p, float s, float2 period)
{
  int cx, cy, cz;
  float sx, sy, sz;
  ccl_classic_octave_axis(period.x, 1.0f, s, cx, sx);
  ccl_classic_octave_axis(period.y, 1.0f, s, cy, sy);
  ccl_classic_octave_axis(0.0f, 1.0f, s, cz, sz);
  return ccl_classic_basis_periodic(
      basis, make_float3(p.x * sx, p.y * sy, p.z * sz), make_int3(cx, cy, cz), true);
}

ccl_device_inline float ccl_classic_mg_fbm_p(
    float3 p, float H, float lacunarity, float octaves, int basis, float2 period)
{
  const float pwHL = powf(lacunarity, -H);
  float value = 0.0f;
  float pwr = 1.0f;
  float s = 1.0f;
  const int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value += ccl_classic_mg_sample_p(basis, p, s, period) * pwr;
    pwr *= pwHL;
    s *= lacunarity;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    value += rmd * ccl_classic_mg_sample_p(basis, p, s, period) * pwr;
  }
  return value;
}

ccl_device_inline float ccl_classic_mg_multi_fractal_p(
    float3 p, float H, float lacunarity, float octaves, int basis, float2 period)
{
  const float pwHL = powf(lacunarity, -H);
  float value = 1.0f;
  float pwr = 1.0f;
  float s = 1.0f;
  const int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value *= (pwr * ccl_classic_mg_sample_p(basis, p, s, period) + 1.0f);
    pwr *= pwHL;
    s *= lacunarity;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    value *= (rmd * ccl_classic_mg_sample_p(basis, p, s, period) * pwr + 1.0f);
  }
  return value;
}

ccl_device_inline float ccl_classic_mg_hetero_terrain_p(float3 p,
                                                       float H,
                                                       float lacunarity,
                                                       float octaves,
                                                       float offset,
                                                       int basis,
                                                       float2 period)
{
  float value = offset + ccl_classic_mg_sample_p(basis, p, 1.0f, period);
  const float pwHL = powf(lacunarity, -H);
  float pwr = pwHL;
  float s = lacunarity;
  const int n = int(octaves);
  for (int i = 1; i < n; i++) {
    const float increment = (ccl_classic_mg_sample_p(basis, p, s, period) + offset) * pwr * value;
    value += increment;
    pwr *= pwHL;
    s *= lacunarity;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    const float increment = (ccl_classic_mg_sample_p(basis, p, s, period) + offset) * pwr * value;
    value += rmd * increment;
  }
  return value;
}

ccl_device_inline float ccl_classic_mg_hybrid_p(float3 p,
                                                float H,
                                                float lacunarity,
                                                float octaves,
                                                float offset,
                                                float gain,
                                                int basis,
                                                float2 period)
{
  float result = ccl_classic_mg_sample_p(basis, p, 1.0f, period) + offset;
  float weight = gain * result;
  const float pwHL = powf(lacunarity, -H);
  float pwr = pwHL;
  float s = lacunarity;
  const int n = int(octaves);
  int i = 1;
  while ((weight > 0.001f) && (i < n)) {
    weight = min(weight, 1.0f);
    const float signal = (ccl_classic_mg_sample_p(basis, p, s, period) + offset) * pwr;
    pwr *= pwHL;
    result += weight * signal;
    weight *= gain * signal;
    s *= lacunarity;
    i++;
  }
  const float rmd = octaves - floorf(octaves);
  if (rmd != 0.0f) {
    result += rmd * ((ccl_classic_mg_sample_p(basis, p, s, period) + offset) * pwr);
  }
  return result;
}

ccl_device_inline float ccl_classic_mg_ridged_p(float3 p,
                                                float H,
                                                float lacunarity,
                                                float octaves,
                                                float offset,
                                                float gain,
                                                int basis,
                                                float2 period)
{
  float signal = offset - fabsf(ccl_classic_mg_sample_p(basis, p, 1.0f, period));
  signal *= signal;
  float result = signal;
  const float pwHL = powf(lacunarity, -H);
  float pwr = pwHL;
  float s = 1.0f;
  const int n = int(octaves);
  for (int i = 1; i < n; i++) {
    s *= lacunarity;
    float weight = signal * gain;
    if (weight > 1.0f) {
      weight = 1.0f;
    }
    else if (weight < 0.0f) {
      weight = 0.0f;
    }
    signal = offset - fabsf(ccl_classic_mg_sample_p(basis, p, s, period));
    signal *= signal;
    signal *= weight;
    result += signal * pwr;
    pwr *= pwHL;
  }
  return result;
}

ccl_device_inline float ccl_classic_mg_variable_lacunarity_p(float3 p,
                                                             float distortion,
                                                             int nbas1,
                                                             int nbas2,
                                                             float2 period)
{
  int cx, cy, cz;
  float sx, sy, sz;
  ccl_classic_octave_axis(period.x, 1.0f, 1.0f, cx, sx);
  ccl_classic_octave_axis(period.y, 1.0f, 1.0f, cy, sy);
  ccl_classic_octave_axis(0.0f, 1.0f, 1.0f, cz, sz);
  const int3 cells = make_int3(cx, cy, 0);
  const float3 pp = make_float3(p.x * sx, p.y * sy, p.z);
  const float3 d = make_float3(13.5f, 13.5f, 13.5f);
  const float rv0 =
      ccl_classic_basis_periodic(
          nbas1,
          make_float3((p.x + d.x) * sx, (p.y + d.y) * sy, p.z + d.z),
          cells,
          true) *
      distortion;
  const float rv1 = ccl_classic_basis_periodic(nbas1, pp, cells, true) * distortion;
  const float rv2 =
      ccl_classic_basis_periodic(
          nbas1,
          make_float3((p.x - d.x) * sx, (p.y - d.y) * sy, p.z - d.z),
          cells,
          true) *
      distortion;
  return ccl_classic_basis_periodic(
      nbas2, make_float3(pp.x + rv0 * sx, pp.y + rv1 * sy, pp.z + rv2), cells, true);
}

CCL_NAMESPACE_END
