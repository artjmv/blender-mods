/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared GLSL mathematics for periodic (Tileable) evaluation of the legacy procedural
 * texture nodes.
 *
 * This header is self-contained and has no node-specific code. The functions mirror the
 * CPU reference implementations in `blenlib/intern/noise_periodic.cc` and
 * `render/intern/texture_periodic.cc`. See Development/LEGACY_TILEABLE_GPU_API.md for the
 * full interface, conventions and usage examples.
 */

#pragma once

namespace blender {

/** Period in procedural coordinate units that equals a full Texture Editor domain. */
inline constexpr float TEX_LEGACY_TILE_PERIOD = 2.0f;

/** Host-side helper: coordinate period for one Legacy axis (0 disables wrapping). */
inline constexpr float tex_legacy_axis_period(bool tiled)
{
  return tiled ? TEX_LEGACY_TILE_PERIOD : 0.0f;
}

/**
 * GLSL library for periodic legacy procedural evaluation. Concatenate it after the
 * existing compute/helper library before emitting node functions.
 *
 * All symbols use the `bl_ltp_` prefix to avoid collisions with existing `bl_*` helpers.
 */
inline constexpr const char *TEX_LEGACY_PERIODIC_GLSL = R"GLSL(
/* --- Legacy tileable shared math (bl_ltp_*) --- */
const float BL_LTP_TILE_PERIOD = 2.0;
const float BL_LTP_TWO_PI = 6.28318530717958647692;

float bl_ltp_lround_near(float v)
{
  return (v >= 0.0) ? floor(v + 0.5) : ceil(v - 0.5);
}

int bl_ltp_pwrap(int i, int p)
{
  if (p <= 0) {
    return i;
  }
  if (i >= 0) {
    return i % p;
  }
  int r = (-i) % p;
  return (r == 0) ? 0 : (p - r);
}

float bl_ltp_wrap_periodic(float v, float period)
{
  if (period <= 0.0) {
    return v;
  }
  float u = v + 0.5 * period;
  u -= period * floor(u / period);
  return u - 0.5 * period;
}

vec3 bl_ltp_wrap_periodic_xyz(vec3 v, vec3 period)
{
  return vec3(bl_ltp_wrap_periodic(v.x, period.x),
              bl_ltp_wrap_periodic(v.y, period.y),
              bl_ltp_wrap_periodic(v.z, period.z));
}

vec3 bl_ltp_tile_period_xy(bool tile_x, bool tile_y)
{
  return vec3(tile_x ? BL_LTP_TILE_PERIOD : 0.0,
              tile_y ? BL_LTP_TILE_PERIOD : 0.0,
              0.0);
}

vec3 bl_ltp_tile_period_xyz(bvec3 tile)
{
  return vec3(tile.x ? BL_LTP_TILE_PERIOD : 0.0,
              tile.y ? BL_LTP_TILE_PERIOD : 0.0,
              tile.z ? BL_LTP_TILE_PERIOD : 0.0);
}

vec3 bl_ltp_tile_wrap_xyz(vec3 p, bvec3 tile)
{
  vec3 period = bl_ltp_tile_period_xyz(tile);
  return bl_ltp_wrap_periodic_xyz(p, period);
}

vec3 bl_ltp_tile_wrap_xy(vec3 p, bool tile_x, bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  return bl_ltp_wrap_periodic_xyz(p, period);
}

float bl_ltp_wave_coeff(float coeff, bool tiled, float period)
{
  if (!tiled || coeff == 0.0 || period <= 0.0) {
    return coeff;
  }
  float cycles = coeff * period / BL_LTP_TWO_PI;
  float k = bl_ltp_lround_near(cycles);
  if (k == 0.0) {
    k = (cycles >= 0.0) ? 1.0 : -1.0;
  }
  return k * BL_LTP_TWO_PI / period;
}

float bl_ltp_ring_sq(float v, bool tiled, float period)
{
  if (!tiled || period <= 0.0) {
    return v * v;
  }
  float w = BL_LTP_TWO_PI * bl_ltp_wrap_periodic(v, period) / period;
  float k = period / BL_LTP_TWO_PI;
  return 2.0 * k * k * (1.0 - cos(w));
}

float bl_ltp_tex_sin(float a)
{
  return 0.5 + 0.5 * sin(a);
}

float bl_ltp_tex_saw(float a)
{
  const float b = BL_LTP_TWO_PI;
  int n = int(a / b);
  a -= float(n) * b;
  if (a < 0.0) {
    a += b;
  }
  return a / b;
}

float bl_ltp_tex_tri(float a)
{
  const float b = BL_LTP_TWO_PI;
  const float rmax = 1.0;
  return rmax - 2.0 * abs(floor((a * (1.0 / b)) + 0.5) - (a * (1.0 / b)));
}

float bl_ltp_wave(int waveform, float a)
{
  if (waveform == 1) {
    return bl_ltp_tex_saw(a);
  }
  if (waveform == 2) {
    return bl_ltp_tex_tri(a);
  }
  return bl_ltp_tex_sin(a);
}

void bl_ltp_octave_axis(float period,
                        float coordinate_frequency,
                        float octave_factor,
                        out int cells,
                        out float coord_scale)
{
  cells = 0;
  coord_scale = octave_factor;
  if (period > 0.0 && coordinate_frequency > 0.0) {
    float tx = period * coordinate_frequency;
    if (tx > 0.0) {
      /* Match CPU: max(1, lround(...)) even for a non-positive octave factor. */
      cells = max(1, int(bl_ltp_lround_near(tx * octave_factor)));
      coord_scale = float(cells) / tx;
    }
  }
}

int bl_ltp_snap_cell_period(float period, float scale)
{
  if (period <= 0.0) {
    return 0;
  }
  return max(1, int(bl_ltp_lround_near(period * scale)));
}

/* --- Periodic lattice hash and gradients --- */
uint bl_ltp_phash(int x, int y, int z)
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

vec3 bl_ltp_hash3(uint h)
{
  return vec3(float(h & 0x3ffu),
              float((h >> 10u) & 0x3ffu),
              float((h >> 20u) & 0x3ffu)) * (1.0 / 1024.0);
}

vec3 bl_ltp_hash_gradient(uint h)
{
  vec3 g = bl_ltp_hash3(h) * 2.0 - 1.0;
  float len = sqrt(dot(g, g));
  if (len > 1e-4) {
    return g * (1.0 / len);
  }
  return vec3(1.0, 0.0, 0.0);
}

float bl_ltp_fade5(float t)
{
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float bl_ltp_smooth3(float t)
{
  return t * t * (3.0 - 2.0 * t);
}

float bl_ltp_grad16(uint h, float x, float y, float z)
{
  int hv = int(h & 15u);
  float u = hv < 8 ? x : y;
  float v = hv < 4 ? y : ((hv == 12 || hv == 14) ? x : z);
  return ((hv & 1) == 0 ? u : -u) + ((hv & 2) == 0 ? v : -v);
}

/* --- Periodic noise bases --- */
float bl_ltp_perlin_periodic(vec3 p, ivec3 cell_period, bool improved)
{
  float fx = floor(p.x);
  float fy = floor(p.y);
  float fz = floor(p.z);
  int ix = int(fx);
  int iy = int(fy);
  int iz = int(fz);
  float rx = p.x - fx;
  float ry = p.y - fy;
  float rz = p.z - fz;

  int X0 = bl_ltp_pwrap(ix, cell_period.x);
  int X1 = bl_ltp_pwrap(ix + 1, cell_period.x);
  int Y0 = bl_ltp_pwrap(iy, cell_period.y);
  int Y1 = bl_ltp_pwrap(iy + 1, cell_period.y);
  int Z0 = bl_ltp_pwrap(iz, cell_period.z);
  int Z1 = bl_ltp_pwrap(iz + 1, cell_period.z);

  float n000 = bl_ltp_grad16(bl_ltp_phash(X0, Y0, Z0), rx, ry, rz);
  float n100 = bl_ltp_grad16(bl_ltp_phash(X1, Y0, Z0), rx - 1.0, ry, rz);
  float n010 = bl_ltp_grad16(bl_ltp_phash(X0, Y1, Z0), rx, ry - 1.0, rz);
  float n110 = bl_ltp_grad16(bl_ltp_phash(X1, Y1, Z0), rx - 1.0, ry - 1.0, rz);
  float n001 = bl_ltp_grad16(bl_ltp_phash(X0, Y0, Z1), rx, ry, rz - 1.0);
  float n101 = bl_ltp_grad16(bl_ltp_phash(X1, Y0, Z1), rx - 1.0, ry, rz - 1.0);
  float n011 = bl_ltp_grad16(bl_ltp_phash(X0, Y1, Z1), rx, ry - 1.0, rz - 1.0);
  float n111 = bl_ltp_grad16(bl_ltp_phash(X1, Y1, Z1), rx - 1.0, ry - 1.0, rz - 1.0);

  float u = improved ? bl_ltp_fade5(rx) : bl_ltp_smooth3(rx);
  float v = improved ? bl_ltp_fade5(ry) : bl_ltp_smooth3(ry);
  float w = improved ? bl_ltp_fade5(rz) : bl_ltp_smooth3(rz);

  float nx00 = n000 + u * (n100 - n000);
  float nx10 = n010 + u * (n110 - n010);
  float nx01 = n001 + u * (n101 - n001);
  float nx11 = n011 + u * (n111 - n011);
  float nxy0 = nx00 + v * (nx10 - nx00);
  float nxy1 = nx01 + v * (nx11 - nx01);
  float val = nxy0 + w * (nxy1 - nxy0);
  return improved ? val : val * 1.5;
}

float bl_ltp_blender_original_periodic(vec3 p, ivec3 cell_period)
{
  float fx = floor(p.x);
  float fy = floor(p.y);
  float fz = floor(p.z);
  float ox = p.x - fx;
  float oy = p.y - fy;
  float oz = p.z - fz;
  int ix = int(fx);
  int iy = int(fy);
  int iz = int(fz);
  float jx = ox - 1.0;
  float jy = oy - 1.0;
  float jz = oz - 1.0;

  int X0 = bl_ltp_pwrap(ix, cell_period.x);
  int X1 = bl_ltp_pwrap(ix + 1, cell_period.x);
  int Y0 = bl_ltp_pwrap(iy, cell_period.y);
  int Y1 = bl_ltp_pwrap(iy + 1, cell_period.y);
  int Z0 = bl_ltp_pwrap(iz, cell_period.z);
  int Z1 = bl_ltp_pwrap(iz + 1, cell_period.z);

  float cn1 = ox * ox;
  float cn2 = oy * oy;
  float cn3 = oz * oz;
  float cn4 = jx * jx;
  float cn5 = jy * jy;
  float cn6 = jz * jz;
  cn1 = 1.0 - 3.0 * cn1 + 2.0 * cn1 * ox;
  cn2 = 1.0 - 3.0 * cn2 + 2.0 * cn2 * oy;
  cn3 = 1.0 - 3.0 * cn3 + 2.0 * cn3 * oz;
  cn4 = 1.0 - 3.0 * cn4 - 2.0 * cn4 * jx;
  cn5 = 1.0 - 3.0 * cn5 - 2.0 * cn5 * jy;
  cn6 = 1.0 - 3.0 * cn6 - 2.0 * cn6 * jz;

  float n = 0.5;
  vec3 g;
  g = bl_ltp_hash_gradient(bl_ltp_phash(X0, Y0, Z0));
  n += (cn1 * cn2 * cn3) * dot(g, vec3(ox, oy, oz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X0, Y0, Z1));
  n += (cn1 * cn2 * cn6) * dot(g, vec3(ox, oy, jz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X0, Y1, Z0));
  n += (cn1 * cn5 * cn3) * dot(g, vec3(ox, jy, oz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X0, Y1, Z1));
  n += (cn1 * cn5 * cn6) * dot(g, vec3(ox, jy, jz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X1, Y0, Z0));
  n += (cn4 * cn2 * cn3) * dot(g, vec3(jx, oy, oz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X1, Y0, Z1));
  n += (cn4 * cn2 * cn6) * dot(g, vec3(jx, oy, jz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X1, Y1, Z0));
  n += (cn4 * cn5 * cn3) * dot(g, vec3(jx, jy, oz));
  g = bl_ltp_hash_gradient(bl_ltp_phash(X1, Y1, Z1));
  n += (cn4 * cn5 * cn6) * dot(g, vec3(jx, jy, jz));
  return clamp(n, 0.0, 1.0);
}

float bl_ltp_cell_noise_unsigned_periodic(vec3 p, ivec3 cell_period)
{
  float x = (p.x + 0.000001) * 1.00001;
  float y = (p.y + 0.000001) * 1.00001;
  float z = (p.z + 0.000001) * 1.00001;
  int xi = bl_ltp_pwrap(int(floor(x)), cell_period.x);
  int yi = bl_ltp_pwrap(int(floor(y)), cell_period.y);
  int zi = bl_ltp_pwrap(int(floor(z)), cell_period.z);
  uint n = uint(xi) + uint(yi) * 1301u + uint(zi) * 314159u;
  n ^= (n << 13u);
  uint m = n * (n * n * 15731u + 789221u) + 1376312589u;
  float f = float(m);
  if ((m & 0x80000000u) != 0u) {
    f -= 4294967296.0;
  }
  return f * (1.0 / 4294967296.0);
}

float bl_ltp_voronoi_dist(vec3 d, float e, int dtype)
{
  if (dtype == 1) {
    return d.x * d.x + d.y * d.y + d.z * d.z;
  }
  if (dtype == 2) {
    return abs(d.x) + abs(d.y) + abs(d.z);
  }
  if (dtype == 3) {
    return max(abs(d.x), max(abs(d.y), abs(d.z)));
  }
  if (dtype == 4) {
    float t = sqrt(abs(d.x)) + sqrt(abs(d.y)) + sqrt(abs(d.z));
    return t * t;
  }
  if (dtype == 5) {
    float x2 = d.x * d.x;
    float y2 = d.y * d.y;
    float z2 = d.z * d.z;
    return sqrt(sqrt(x2 * x2 + y2 * y2 + z2 * z2));
  }
  if (dtype == 6) {
    return pow(pow(abs(d.x), e) + pow(abs(d.y), e) + pow(abs(d.z), e), 1.0 / e);
  }
  return sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
}

struct BlLtpVoronoi {
  vec4 da;
  vec3 p0;
  vec3 p1;
  vec3 p2;
  vec3 p3;
};

)GLSL"
R"GLSL(
BlLtpVoronoi bl_ltp_voronoi(vec3 p, ivec3 cell_period, float me, int dtype)
{
  BlLtpVoronoi res;
  float da0 = 1e10;
  float da1 = 1e10;
  float da2 = 1e10;
  float da3 = 1e10;
  vec3 p0 = vec3(0.0);
  vec3 p1 = vec3(0.0);
  vec3 p2 = vec3(0.0);
  vec3 p3 = vec3(0.0);
  int xi = int(floor(p.x));
  int yi = int(floor(p.y));
  int zi = int(floor(p.z));

  for (int xx = xi - 1; xx <= xi + 1; xx++) {
    int kx = bl_ltp_pwrap(xx, cell_period.x);
    for (int yy = yi - 1; yy <= yi + 1; yy++) {
      int ky = bl_ltp_pwrap(yy, cell_period.y);
      for (int zz = zi - 1; zz <= zi + 1; zz++) {
        int kz = bl_ltp_pwrap(zz, cell_period.z);
        vec3 q = bl_ltp_hash3(bl_ltp_phash(kx, ky, kz));
        vec3 d = p - (q + vec3(float(xx), float(yy), float(zz)));
        float dist = bl_ltp_voronoi_dist(d, me, dtype);
        vec3 pp = q + vec3(float(kx), float(ky), float(kz));
        if (dist < da0) {
          da3 = da2;
          da2 = da1;
          da1 = da0;
          da0 = dist;
          p3 = p2;
          p2 = p1;
          p1 = p0;
          p0 = pp;
        }
        else if (dist < da1) {
          da3 = da2;
          da2 = da1;
          da1 = dist;
          p3 = p2;
          p2 = p1;
          p1 = pp;
        }
        else if (dist < da2) {
          da3 = da2;
          da2 = dist;
          p3 = p2;
          p2 = pp;
        }
        else if (dist < da3) {
          da3 = dist;
          p3 = pp;
        }
      }
    }
  }
  res.da = vec4(da0, da1, da2, da3);
  res.p0 = p0;
  res.p1 = p1;
  res.p2 = p2;
  res.p3 = p3;
  return res;
}

int bl_ltp_normalize_basis(int basis)
{
  if (basis == 1 || basis == 2 || (basis >= 3 && basis <= 8) || basis == 14) {
    return basis;
  }
  return 0;
}

float bl_ltp_basis_periodic(int basis, vec3 p, ivec3 cell_period, bool signed_mg)
{
  int b = bl_ltp_normalize_basis(basis);
  if (b == 1) {
    float s = bl_ltp_perlin_periodic(p, cell_period, false);
    return signed_mg ? s : (0.5 + 0.5 * s);
  }
  if (b == 2) {
    float s = bl_ltp_perlin_periodic(p, cell_period, true);
    return signed_mg ? s : (0.5 + 0.5 * s);
  }
  if (b >= 3 && b <= 8) {
    BlLtpVoronoi v = bl_ltp_voronoi(p, cell_period, 1.0, 0);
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
      float t = 10.0 * (v.da.y - v.da.x);
      u = (t > 1.0) ? 1.0 : t;
    }
    return signed_mg ? (2.0 * u - 1.0) : u;
  }
  if (b == 14) {
    float u = bl_ltp_cell_noise_unsigned_periodic(p, cell_period);
    return signed_mg ? (2.0 * u - 1.0) : u;
  }
  {
    float u = bl_ltp_blender_original_periodic(p, cell_period);
    return signed_mg ? (2.0 * u - 1.0) : u;
  }
}

/* --- Generic periodic noise and turbulence --- */
float bl_ltp_generic_noise(float noisesize,
                           vec3 p,
                           bool hard,
                           int basis,
                           vec3 period)
{
  int b = bl_ltp_normalize_basis(basis);
  float off = (b == 0) ? 1.0 : 0.0;
  float inv = (noisesize != 0.0) ? (1.0 / noisesize) : 1.0;
  int cx;
  int cy;
  int cz;
  float sx;
  float sy;
  float sz;
  bl_ltp_octave_axis(period.x, inv, 1.0, cx, sx);
  bl_ltp_octave_axis(period.y, inv, 1.0, cy, sy);
  bl_ltp_octave_axis(period.z, inv, 1.0, cz, sz);
  vec3 base = (p + vec3(off)) * inv;
  float t = bl_ltp_basis_periodic(
      b, vec3(base.x * sx, base.y * sy, base.z * sz), ivec3(cx, cy, cz), false);
  if (hard) {
    t = abs(2.0 * t - 1.0);
  }
  return t;
}

float bl_ltp_generic_turbulence(float noisesize,
                                vec3 p,
                                int octaves,
                                bool hard,
                                int basis,
                                vec3 period)
{
  int b = bl_ltp_normalize_basis(basis);
  float off = (b == 0) ? 1.0 : 0.0;
  float inv = (noisesize != 0.0) ? (1.0 / noisesize) : 1.0;
  vec3 base = (p + vec3(off)) * inv;
  float sum = 0.0;
  float amp = 1.0;
  float fscale = 1.0;
  for (int i = 0; i <= octaves; i++) {
    int cx;
    int cy;
    int cz;
    float sx;
    float sy;
    float sz;
    bl_ltp_octave_axis(period.x, inv, fscale, cx, sx);
    bl_ltp_octave_axis(period.y, inv, fscale, cy, sy);
    bl_ltp_octave_axis(period.z, inv, fscale, cz, sz);
    float t = bl_ltp_basis_periodic(
        b, vec3(base.x * sx, base.y * sy, base.z * sz), ivec3(cx, cy, cz), false);
    if (hard) {
      t = abs(2.0 * t - 1.0);
    }
    sum += t * amp;
    amp *= 0.5;
    fscale *= 2.0;
  }
  int oc = max(0, min(octaves, 29));
  float norm = float(1 << oc) / float((1 << (oc + 1)) - 1);
  return sum * norm;
}

/* --- Periodic Musgrave fractals --- */
float bl_ltp_mg_sample(int basis, vec3 p, float s, vec2 period)
{
  int cx;
  int cy;
  int cz;
  float sx;
  float sy;
  float sz;
  bl_ltp_octave_axis(period.x, 1.0, s, cx, sx);
  bl_ltp_octave_axis(period.y, 1.0, s, cy, sy);
  bl_ltp_octave_axis(0.0, 1.0, s, cz, sz);
  return bl_ltp_basis_periodic(
      basis, vec3(p.x * sx, p.y * sy, p.z * sz), ivec3(cx, cy, cz), true);
}

float bl_ltp_mg_fbm(vec3 p,
                    float H,
                    float lacunarity,
                    float octaves,
                    int basis,
                    vec2 period)
{
  float pwHL = pow(lacunarity, -H);
  float value = 0.0;
  float pwr = 1.0;
  float s = 1.0;
  int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value += bl_ltp_mg_sample(basis, p, s, period) * pwr;
    pwr *= pwHL;
    s *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) {
    value += rmd * bl_ltp_mg_sample(basis, p, s, period) * pwr;
  }
  return value;
}

float bl_ltp_mg_multi_fractal(vec3 p,
                              float H,
                              float lacunarity,
                              float octaves,
                              int basis,
                              vec2 period)
{
  float pwHL = pow(lacunarity, -H);
  float value = 1.0;
  float pwr = 1.0;
  float s = 1.0;
  int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value *= (pwr * bl_ltp_mg_sample(basis, p, s, period) + 1.0);
    pwr *= pwHL;
    s *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) {
    value *= (rmd * bl_ltp_mg_sample(basis, p, s, period) * pwr + 1.0);
  }
  return value;
}

float bl_ltp_mg_hetero_terrain(vec3 p,
                               float H,
                               float lacunarity,
                               float octaves,
                               float offset,
                               int basis,
                               vec2 period)
{
  float value = offset + bl_ltp_mg_sample(basis, p, 1.0, period);
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  float s = lacunarity;
  int n = int(octaves);
  for (int i = 1; i < n; i++) {
    float increment = (bl_ltp_mg_sample(basis, p, s, period) + offset) * pwr * value;
    value += increment;
    pwr *= pwHL;
    s *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) {
    float increment = (bl_ltp_mg_sample(basis, p, s, period) + offset) * pwr * value;
    value += rmd * increment;
  }
  return value;
}

float bl_ltp_mg_hybrid_multi_fractal(vec3 p,
                                     float H,
                                     float lacunarity,
                                     float octaves,
                                     float offset,
                                     float gain,
                                     int basis,
                                     vec2 period)
{
  float result = bl_ltp_mg_sample(basis, p, 1.0, period) + offset;
  float weight = gain * result;
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  float s = lacunarity;
  int n = int(octaves);
  int i = 1;
  while ((weight > 0.001) && (i < n)) {
    weight = min(weight, 1.0);
    float signal = (bl_ltp_mg_sample(basis, p, s, period) + offset) * pwr;
    pwr *= pwHL;
    result += weight * signal;
    weight *= gain * signal;
    s *= lacunarity;
    i++;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) {
    result += rmd * ((bl_ltp_mg_sample(basis, p, s, period) + offset) * pwr);
  }
  return result;
}

float bl_ltp_mg_ridged_multi_fractal(vec3 p,
                                     float H,
                                     float lacunarity,
                                     float octaves,
                                     float offset,
                                     float gain,
                                     int basis,
                                     vec2 period)
{
  float signal = offset - abs(bl_ltp_mg_sample(basis, p, 1.0, period));
  signal *= signal;
  float result = signal;
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  float s = 1.0;
  int n = int(octaves);
  for (int i = 1; i < n; i++) {
    s *= lacunarity;
    float weight = signal * gain;
    if (weight > 1.0) {
      weight = 1.0;
    }
    else if (weight < 0.0) {
      weight = 0.0;
    }
    signal = offset - abs(bl_ltp_mg_sample(basis, p, s, period));
    signal *= signal;
    signal *= weight;
    result += signal * pwr;
    pwr *= pwHL;
  }
  return result;
}

float bl_ltp_mg_variable_lacunarity(vec3 p,
                                    float distortion,
                                    int nbas1,
                                    int nbas2,
                                    vec2 period)
{
  int cx;
  int cy;
  int cz;
  float sx;
  float sy;
  float sz;
  bl_ltp_octave_axis(period.x, 1.0, 1.0, cx, sx);
  bl_ltp_octave_axis(period.y, 1.0, 1.0, cy, sy);
  bl_ltp_octave_axis(0.0, 1.0, 1.0, cz, sz);
  ivec3 cells = ivec3(cx, cy, 0);
  vec3 pp = vec3(p.x * sx, p.y * sy, p.z);
  vec3 d = vec3(13.5);
  float rv0 = bl_ltp_basis_periodic(
                  nbas1, vec3((p.x + d.x) * sx, (p.y + d.y) * sy, p.z + d.z), cells, true) *
              distortion;
  float rv1 = bl_ltp_basis_periodic(nbas1, pp, cells, true) * distortion;
  float rv2 = bl_ltp_basis_periodic(
                  nbas1, vec3((p.x - d.x) * sx, (p.y - d.y) * sy, p.z - d.z), cells, true) *
              distortion;
  return bl_ltp_basis_periodic(nbas2,
                               vec3(pp.x + rv0 * sx, pp.y + rv1 * sy, pp.z + rv2),
                               cells,
                               true);
}
)GLSL";

}  // namespace blender
