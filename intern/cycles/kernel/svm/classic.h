/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

#include "kernel/svm/classic_tables.h"

#include "util/color.h"
#include "util/math.h"

#include "kernel/svm/classic_periodic.h"

CCL_NAMESPACE_BEGIN

/* Classic Blender texture node evaluator (mirrors the CPU / GPU Texture Editor
 * semantics). Used by Cycles for procedural Texture Node Trees. */

enum ClassicTexVariant {
  TEX_CLASSIC_CHECKER = 0,
  TEX_CLASSIC_CLOUDS = 1,
  TEX_CLASSIC_WOOD = 2,
  TEX_CLASSIC_MARBLE = 3,
  TEX_CLASSIC_MAGIC = 4,
  TEX_CLASSIC_BLEND = 5,
  TEX_CLASSIC_STUCCI = 6,
  TEX_CLASSIC_MUSGRAVE = 7,
  TEX_CLASSIC_VORONOI = 8,
  TEX_CLASSIC_DISTNOISE = 9,
  TEX_CLASSIC_NOISE = 10,
  TEX_CLASSIC_BRICKS = 11,
  TEX_CLASSIC_MIX_RGB = 12,
};

ccl_device_inline float ccl_classic_hash_get(int i)
{
  return ccl_classic_hash[i & 511];
}

ccl_device_inline float3 ccl_classic_hash_vect(int i)
{
  const int b = 3 * i;
  return make_float3(ccl_classic_hashvect[b],
                     ccl_classic_hashvect[b + 1],
                     ccl_classic_hashvect[b + 2]);
}

ccl_device_inline float3 ccl_classic_hash_pnt(int i)
{
  const int b = 3 * i;
  return make_float3(ccl_classic_hashpnt[b],
                     ccl_classic_hashpnt[b + 1],
                     ccl_classic_hashpnt[b + 2]);
}

ccl_device_inline float3 ccl_classic_hash_pnt_at(int x, int y, int z)
{
  const int h1 = int(ccl_classic_hash_get(z & 255));
  const int h2 = int(ccl_classic_hash_get((h1 + y) & 255));
  const int h3 = int(ccl_classic_hash_get((h2 + x) & 255));
  return ccl_classic_hash_pnt(h3);
}

ccl_device_inline float ccl_classic_lerp(float t, float a, float b)
{
  return a + t * (b - a);
}

ccl_device float ccl_classic_noise_blender(float3 p)
{
  const float3 fl = floor(p);
  const float3 o = p - fl;
  const int3 i = make_int3(int(fl.x), int(fl.y), int(fl.z));
  const float3 j = o - make_float3(1.0f, 1.0f, 1.0f);

  float cn1 = o.x * o.x;
  float cn2 = o.y * o.y;
  float cn3 = o.z * o.z;
  float cn4 = j.x * j.x;
  float cn5 = j.y * j.y;
  float cn6 = j.z * j.z;
  cn1 = 1.0f - 3.0f * cn1 + 2.0f * cn1 * o.x;
  cn2 = 1.0f - 3.0f * cn2 + 2.0f * cn2 * o.y;
  cn3 = 1.0f - 3.0f * cn3 + 2.0f * cn3 * o.z;
  cn4 = 1.0f - 3.0f * cn4 - 2.0f * cn4 * j.x;
  cn5 = 1.0f - 3.0f * cn5 - 2.0f * cn5 * j.y;
  cn6 = 1.0f - 3.0f * cn6 - 2.0f * cn6 * j.z;

  const int ix = i.x & 255;
  const int iy = i.y & 255;
  const int iz = i.z & 255;
  const int ix1 = (i.x + 1) & 255;
  const int iy1 = (i.y + 1) & 255;

  const int h_ix = int(ccl_classic_hash_get(ix));
  const int b00 = int(ccl_classic_hash_get(h_ix + iy));
  const int b10 = int(ccl_classic_hash_get(int(ccl_classic_hash_get(ix1)) + iy));
  const int b01 = int(ccl_classic_hash_get(h_ix + iy1));
  const int b11 = int(ccl_classic_hash_get(int(ccl_classic_hash_get(ix1)) + iy1));
  const int b20 = iz;
  const int b21 = (i.z + 1) & 255;

  float n = 0.5f;
  float3 h;
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b20 + b00)));
  n += (cn1 * cn2 * cn3) * (h.x * o.x + h.y * o.y + h.z * o.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b21 + b00)));
  n += (cn1 * cn2 * cn6) * (h.x * o.x + h.y * o.y + h.z * j.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b20 + b01)));
  n += (cn1 * cn5 * cn3) * (h.x * o.x + h.y * j.y + h.z * o.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b21 + b01)));
  n += (cn1 * cn5 * cn6) * (h.x * o.x + h.y * j.y + h.z * j.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b20 + b10)));
  n += (cn4 * cn2 * cn3) * (h.x * j.x + h.y * o.y + h.z * o.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b21 + b10)));
  n += (cn4 * cn2 * cn6) * (h.x * j.x + h.y * o.y + h.z * j.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b20 + b11)));
  n += (cn4 * cn5 * cn3) * (h.x * j.x + h.y * j.y + h.z * o.z);
  h = ccl_classic_hash_vect(int(ccl_classic_hash_get(b21 + b11)));
  n += (cn4 * cn5 * cn6) * (h.x * j.x + h.y * j.y + h.z * j.z);
  return clamp(n, 0.0f, 1.0f);
}

ccl_device_inline float ccl_classic_np_fade(float t)
{
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

ccl_device_inline float ccl_classic_np_grad(int hash_val, float x, float y, float z)
{
  const int h = hash_val & 15;
  const float u = (h < 8) ? x : y;
  const float v = (h < 4) ? y : ((h == 12 || h == 14) ? x : z);
  return (((h & 1) == 0) ? u : -u) + (((h & 2) == 0) ? v : -v);
}

ccl_device float ccl_classic_new_perlin(float3 p)
{
  const float3 q = floor(p);
  const float x = p.x - q.x;
  const float y = p.y - q.y;
  const float z = p.z - q.z;
  const float u = ccl_classic_np_fade(x);
  const float v = ccl_classic_np_fade(y);
  const float w = ccl_classic_np_fade(z);
  const int X = int(q.x) & 255;
  const int Y = int(q.y) & 255;
  const int Z = int(q.z) & 255;
  const int A = int(ccl_classic_hash_get(X)) + Y;
  const int AA = int(ccl_classic_hash_get(A)) + Z;
  const int AB = int(ccl_classic_hash_get(A + 1)) + Z;
  const int B = int(ccl_classic_hash_get(X + 1)) + Y;
  const int BA = int(ccl_classic_hash_get(B)) + Z;
  const int BB = int(ccl_classic_hash_get(B + 1)) + Z;
  return ccl_classic_lerp(
      w,
      ccl_classic_lerp(
          v,
          ccl_classic_lerp(u,
                           ccl_classic_np_grad(int(ccl_classic_hash_get(AA)), x, y, z),
                           ccl_classic_np_grad(int(ccl_classic_hash_get(BA)), x - 1.0f, y, z)),
          ccl_classic_lerp(u,
                           ccl_classic_np_grad(int(ccl_classic_hash_get(AB)), x, y - 1.0f, z),
                           ccl_classic_np_grad(int(ccl_classic_hash_get(BB)),
                                               x - 1.0f,
                                               y - 1.0f,
                                               z))),
      ccl_classic_lerp(
          v,
          ccl_classic_lerp(
              u,
              ccl_classic_np_grad(int(ccl_classic_hash_get(AA + 1)), x, y, z - 1.0f),
              ccl_classic_np_grad(int(ccl_classic_hash_get(BA + 1)), x - 1.0f, y, z - 1.0f)),
          ccl_classic_lerp(u,
                           ccl_classic_np_grad(int(ccl_classic_hash_get(AB + 1)),
                                               x,
                                               y - 1.0f,
                                               z - 1.0f),
                           ccl_classic_np_grad(int(ccl_classic_hash_get(BB + 1)),
                                               x - 1.0f,
                                               y - 1.0f,
                                               z - 1.0f))));
}

ccl_device float ccl_classic_org_perlin(float3 p)
{
  const float tx = p.x + 10000.0f;
  const float ty = p.y + 10000.0f;
  const float tz = p.z + 10000.0f;
  const int bx0 = int(tx) & 255;
  const int by0 = int(ty) & 255;
  const int bz0 = int(tz) & 255;
  const int bx1 = (bx0 + 1) & 255;
  const int by1 = (by0 + 1) & 255;
  const int bz1 = (bz0 + 1) & 255;
  const float rx0 = tx - floorf(tx);
  const float ry0 = ty - floorf(ty);
  const float rz0 = tz - floorf(tz);
  const float rx1 = rx0 - 1.0f;
  const float ry1 = ry0 - 1.0f;
  const float rz1 = rz0 - 1.0f;
  const int i = int(ccl_classic_perlin_ub[bx0]);
  const int j = int(ccl_classic_perlin_ub[bx1]);
  const int b00 = int(ccl_classic_perlin_ub[(i + by0) & 511]);
  const int b10 = int(ccl_classic_perlin_ub[(j + by0) & 511]);
  const int b01 = int(ccl_classic_perlin_ub[(i + by1) & 511]);
  const int b11 = int(ccl_classic_perlin_ub[(j + by1) & 511]);
  const float sx = rx0 * rx0 * (3.0f - 2.0f * rx0);
  const float sy = ry0 * ry0 * (3.0f - 2.0f * ry0);
  const float sz = rz0 * rz0 * (3.0f - 2.0f * rz0);
  auto gvec = [](int idx) {
    return make_float3(ccl_classic_perlin_v3[3 * idx],
                       ccl_classic_perlin_v3[3 * idx + 1],
                       ccl_classic_perlin_v3[3 * idx + 2]);
  };
  float u, v, a, b, c, d;
  const float3 q00 = gvec(b00);
  const float3 q10 = gvec(b10);
  const float3 q01 = gvec(b01);
  const float3 q11 = gvec(b11);
  u = dot(make_float3(rx0, ry0, rz0), q00);
  v = dot(make_float3(rx1, ry0, rz0), q10);
  a = ccl_classic_lerp(sx, u, v);
  u = dot(make_float3(rx0, ry1, rz0), q01);
  v = dot(make_float3(rx1, ry1, rz0), q11);
  b = ccl_classic_lerp(sx, u, v);
  c = ccl_classic_lerp(sy, a, b);
  u = dot(make_float3(rx0, ry0, rz1), q00);
  v = dot(make_float3(rx1, ry0, rz1), q10);
  a = ccl_classic_lerp(sx, u, v);
  u = dot(make_float3(rx0, ry1, rz1), q01);
  v = dot(make_float3(rx1, ry1, rz1), q11);
  b = ccl_classic_lerp(sx, u, v);
  d = ccl_classic_lerp(sy, a, b);
  return 1.5f * ccl_classic_lerp(sz, c, d);
}

ccl_device_inline float ccl_classic_cell_noise_u(float3 p)
{
  const float x = (p.x + 0.000001f) * 1.00001f;
  const float y = (p.y + 0.000001f) * 1.00001f;
  const float z = (p.z + 0.000001f) * 1.00001f;
  const int xi = int(floorf(x));
  const int yi = int(floorf(y));
  const int zi = int(floorf(z));
  uint n = uint(xi) + uint(yi) * 1301u + uint(zi) * 314159u;
  n ^= (n << 13u);
  n = n * (n * n * 15731u + 789221u) + 1376312589u;
  return float(n) / 4294967296.0f;
}

ccl_device_inline float3 ccl_classic_cell_v3(float3 p)
{
  const float x = (p.x + 0.000001f) * 1.00001f;
  const float y = (p.y + 0.000001f) * 1.00001f;
  const float z = (p.z + 0.000001f) * 1.00001f;
  return ccl_classic_hash_pnt_at(int(floorf(x)), int(floorf(y)), int(floorf(z)));
}

ccl_device float ccl_classic_vdist(float x, float y, float z, float e, int dtype)
{
  if (dtype == 1) {
    return x * x + y * y + z * z;
  }
  if (dtype == 2) {
    return fabsf(x) + fabsf(y) + fabsf(z);
  }
  if (dtype == 3) {
    return max(fabsf(x), max(fabsf(y), fabsf(z)));
  }
  if (dtype == 4) {
    const float d = sqrtf(fabsf(x)) + sqrtf(fabsf(y)) + sqrtf(fabsf(z));
    return d * d;
  }
  if (dtype == 5) {
    const float x2 = x * x, y2 = y * y, z2 = z * z;
    return sqrtf(sqrtf(x2 * x2 + y2 * y2 + z2 * z2));
  }
  if (dtype == 6) {
    return powf(powf(fabsf(x), e) + powf(fabsf(y), e) + powf(fabsf(z), e), 1.0f / e);
  }
  return sqrtf(x * x + y * y + z * z);
}

struct CCLClassicVoronoi {
  float4 da;
  float3 p0, p1, p2, p3;
};

ccl_device CCLClassicVoronoi ccl_classic_voronoi(float x,
                                                float y,
                                                float z,
                                                float me,
                                                int dtype)
{
  CCLClassicVoronoi res;
  float da0 = 1e10f, da1 = 1e10f, da2 = 1e10f, da3 = 1e10f;
  float3 p0 = make_float3(0.0f, 0.0f, 0.0f);
  float3 p1 = p0, p2 = p0, p3 = p0;
  const int xi = int(floorf(x));
  const int yi = int(floorf(y));
  const int zi = int(floorf(z));
  for (int xx = xi - 1; xx <= xi + 1; xx++) {
    for (int yy = yi - 1; yy <= yi + 1; yy++) {
      for (int zz = zi - 1; zz <= zi + 1; zz++) {
        const float3 p = ccl_classic_hash_pnt_at(xx, yy, zz);
        const float xd = x - (p.x + float(xx));
        const float yd = y - (p.y + float(yy));
        const float zd = z - (p.z + float(zz));
        const float d = ccl_classic_vdist(xd, yd, zd, me, dtype);
        const float3 pp = p + make_float3(float(xx), float(yy), float(zz));
        if (d < da0) {
          da3 = da2; da2 = da1; da1 = da0; da0 = d;
          p3 = p2; p2 = p1; p1 = p0; p0 = pp;
        }
        else if (d < da1) {
          da3 = da2; da2 = da1; da1 = d;
          p3 = p2; p2 = p1; p1 = pp;
        }
        else if (d < da2) {
          da3 = da2; da2 = d; p3 = p2; p2 = pp;
        }
        else if (d < da3) {
          da3 = d; p3 = pp;
        }
      }
    }
  }
  res.da = make_float4(da0, da1, da2, da3);
  res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3 = p3;
  return res;
}

ccl_device float ccl_classic_voronoi_unsigned(float3 p, int basis)
{
  const CCLClassicVoronoi v = ccl_classic_voronoi(p.x, p.y, p.z, 1.0f, 0);
  if (basis == 3) { return v.da.x; }
  if (basis == 4) { return v.da.y; }
  if (basis == 5) { return v.da.z; }
  if (basis == 6) { return v.da.w; }
  if (basis == 7) { return v.da.y - v.da.x; }
  const float t = 10.0f * (v.da.y - v.da.x);
  return min(t, 1.0f);
}

ccl_device float ccl_classic_noise_basis_unsigned(float3 p, int basis)
{
  if (basis == 0) { return ccl_classic_noise_blender(p); }
  if (basis == 1) { return 0.5f + 0.5f * ccl_classic_org_perlin(p); }
  if (basis == 2) { return 0.5f + 0.5f * ccl_classic_new_perlin(p); }
  if (basis >= 3 && basis <= 8) { return ccl_classic_voronoi_unsigned(p, basis); }
  return ccl_classic_cell_noise_u(p);
}

ccl_device float ccl_classic_noise_basis_signed(float3 p, int basis)
{
  if (basis == 0) { return 2.0f * ccl_classic_noise_blender(p) - 1.0f; }
  if (basis == 1) { return ccl_classic_org_perlin(p); }
  if (basis == 2) { return ccl_classic_new_perlin(p); }
  if (basis >= 3 && basis <= 8) {
    const CCLClassicVoronoi v = ccl_classic_voronoi(p.x, p.y, p.z, 1.0f, 0);
    if (basis == 3) { return 2.0f * v.da.x - 1.0f; }
    if (basis == 4) { return 2.0f * v.da.y - 1.0f; }
    if (basis == 5) { return 2.0f * v.da.z - 1.0f; }
    if (basis == 6) { return 2.0f * v.da.w - 1.0f; }
    if (basis == 7) { return 2.0f * (v.da.y - v.da.x) - 1.0f; }
    const float t = 10.0f * (v.da.y - v.da.x);
    if (t > 1.0f) { return 1.0f; }
    return 2.0f * t - 1.0f;
  }
  return 2.0f * ccl_classic_cell_noise_u(p) - 1.0f;
}

ccl_device float ccl_classic_generic_noise(float noisesize, float3 p, bool hard, int basis)
{
  if (basis == 0) { p += make_float3(1.0f, 1.0f, 1.0f); }
  if (noisesize != 0.0f) { p *= (1.0f / noisesize); }
  float n = ccl_classic_noise_basis_unsigned(p, basis);
  if (hard) { n = fabsf(2.0f * n - 1.0f); }
  return n;
}

ccl_device float ccl_classic_generic_turbulence(
    float noisesize, float3 p, int oct, bool hard, int basis)
{
  if (basis == 0) { p += make_float3(1.0f, 1.0f, 1.0f); }
  if (noisesize != 0.0f) { p *= (1.0f / noisesize); }
  float sum = 0.0f;
  float amp = 1.0f;
  float fscale = 1.0f;
  for (int i = 0; i <= oct; i++) {
    float t = ccl_classic_noise_basis_unsigned(p * fscale, basis);
    if (hard) { t = fabsf(2.0f * t - 1.0f); }
    sum += t * amp;
    amp *= 0.5f;
    fscale *= 2.0f;
  }
  const int oc = min(oct, 29);
  sum *= float(1 << oc) / float((1 << (oc + 1)) - 1);
  return sum;
}

ccl_device float ccl_classic_mg_fbm(float3 p, float H, float lac, float oct, int basis)
{
  float value = 0.0f, pwr = 1.0f;
  const float pwHL = powf(lac, -H);
  const int n = int(oct);
  for (int i = 0; i < n; i++) {
    value += ccl_classic_noise_basis_signed(p, basis) * pwr;
    pwr *= pwHL;
    p *= lac;
  }
  const float rmd = oct - floorf(oct);
  if (rmd != 0.0f) { value += rmd * ccl_classic_noise_basis_signed(p, basis) * pwr; }
  return value;
}

ccl_device float ccl_classic_mg_multi_fractal(float3 p, float H, float lac, float oct, int basis)
{
  float value = 1.0f, pwr = 1.0f;
  const float pwHL = powf(lac, -H);
  const int n = int(oct);
  for (int i = 0; i < n; i++) {
    value *= (pwr * ccl_classic_noise_basis_signed(p, basis) + 1.0f);
    pwr *= pwHL;
    p *= lac;
  }
  const float rmd = oct - floorf(oct);
  if (rmd != 0.0f) { value *= (rmd * ccl_classic_noise_basis_signed(p, basis) * pwr + 1.0f); }
  return value;
}

ccl_device float ccl_classic_mg_hetero_terrain(
    float3 p, float H, float lac, float oct, float offset, int basis)
{
  float value = offset + ccl_classic_noise_basis_signed(p, basis);
  p *= lac;
  const float pwHL = powf(lac, -H);
  float pwr = pwHL;
  const int n = int(oct);
  for (int i = 1; i < n; i++) {
    const float inc = (ccl_classic_noise_basis_signed(p, basis) + offset) * pwr * value;
    value += inc;
    pwr *= pwHL;
    p *= lac;
  }
  const float rmd = oct - floorf(oct);
  if (rmd != 0.0f) {
    const float inc = (ccl_classic_noise_basis_signed(p, basis) + offset) * pwr * value;
    value += rmd * inc;
  }
  return value;
}

ccl_device float ccl_classic_mg_hybrid(float3 p,
                                       float H,
                                       float lac,
                                       float oct,
                                       float offset,
                                       float gain,
                                       int basis)
{
  float result = ccl_classic_noise_basis_signed(p, basis) + offset;
  float weight = gain * result;
  p *= lac;
  const float pwHL = powf(lac, -H);
  float pwr = pwHL;
  const int n = int(oct);
  for (int i = 1; (weight > 0.001f) && (i < n); i++) {
    weight = min(weight, 1.0f);
    const float signal = (ccl_classic_noise_basis_signed(p, basis) + offset) * pwr;
    pwr *= pwHL;
    result += weight * signal;
    weight *= gain * signal;
    p *= lac;
  }
  const float rmd = oct - floorf(oct);
  if (rmd != 0.0f) {
    result += rmd * ((ccl_classic_noise_basis_signed(p, basis) + offset) * pwr);
  }
  return result;
}

ccl_device float ccl_classic_mg_ridged(float3 p,
                                       float H,
                                       float lac,
                                       float oct,
                                       float offset,
                                       float gain,
                                       int basis)
{
  float signal = powf(offset - fabsf(ccl_classic_noise_basis_signed(p, basis)), 2.0f);
  float result = signal;
  const float pwHL = powf(lac, -H);
  float pwr = pwHL;
  const int n = int(oct);
  for (int i = 1; i < n; i++) {
    p *= lac;
    float weight = signal * gain;
    if (weight > 1.0f) { weight = 1.0f; }
    else if (weight < 0.0f) { weight = 0.0f; }
    signal = offset - fabsf(ccl_classic_noise_basis_signed(p, basis));
    signal *= signal;
    signal *= weight;
    result += signal * pwr;
    pwr *= pwHL;
  }
  return result;
}

ccl_device float ccl_classic_mg_variable_lacunarity(float3 p, float distortion, int b1, int b2)
{
  const float3 rv = make_float3(
      ccl_classic_noise_basis_signed(p + make_float3(13.5f, 13.5f, 13.5f), b1) * distortion,
      ccl_classic_noise_basis_signed(p, b1) * distortion,
      ccl_classic_noise_basis_signed(p - make_float3(13.5f, 13.5f, 13.5f), b1) * distortion);
  return ccl_classic_noise_basis_signed(p + rv, b2);
}

ccl_device_inline float3 ccl_classic_hsv_to_rgb(float h, float s, float v)
{
  float nr = fabsf(h * 6.0f - 3.0f) - 1.0f;
  float ng = 2.0f - fabsf(h * 6.0f - 2.0f);
  float nb = 2.0f - fabsf(h * 6.0f - 4.0f);
  nr = clamp(nr, 0.0f, 1.0f);
  ng = clamp(ng, 0.0f, 1.0f);
  nb = clamp(nb, 0.0f, 1.0f);
  return make_float3(((nr - 1.0f) * s + 1.0f) * v,
                     ((ng - 1.0f) * s + 1.0f) * v,
                     ((nb - 1.0f) * s + 1.0f) * v);
}

ccl_device_inline float3 ccl_classic_rgb_to_hsv(float r, float g, float b)
{
  const float cmax = max(r, max(g, b));
  const float cmin = min(r, min(g, b));
  const float ch = cmax - cmin;
  float h = 0.0f, s = 0.0f;
  if (ch != 0.0f) {
    s = (cmax != 0.0f) ? ch / cmax : 0.0f;
    if (cmax == r) { h = (g - b) / ch + (g < b ? 6.0f : 0.0f); }
    else if (cmax == g) { h = (b - r) / ch + 2.0f; }
    else { h = (r - g) / ch + 4.0f; }
    h /= 6.0f;
  }
  return make_float3(h, s, cmax);
}

ccl_device float ccl_classic_bricont(float tin, float contrast, float bright, bool no_clamp)
{
  tin = (tin - 0.5f) * contrast + bright - 0.5f;
  if (!no_clamp) { tin = clamp(tin, 0.0f, 1.0f); }
  return tin;
}

ccl_device float3 ccl_classic_bricont_rgb(
    float3 c, float3 fac, float contrast, float bright, float saturation, bool no_clamp)
{
  c = fac * ((c - make_float3(0.5f, 0.5f, 0.5f)) * contrast + bright - 0.5f);
  if (!no_clamp) { c = max(c, make_float3(0.0f, 0.0f, 0.0f)); }
  if (saturation != 1.0f) {
    float3 hsv = ccl_classic_rgb_to_hsv(c.x, c.y, c.z);
    hsv.y *= saturation;
    c = ccl_classic_hsv_to_rgb(hsv.x, hsv.y, hsv.z);
    if (saturation > 1.0f && !no_clamp) { c = max(c, make_float3(0.0f, 0.0f, 0.0f)); }
  }
  return c;
}

ccl_device float ccl_classic_wave(int wf, float a)
{
  if (wf == 1) {
    const float b = 6.28318530717958647692f;
    int n = int(a / b);
    a -= float(n) * b;
    if (a < 0.0f) { a += b; }
    return a / b;
  }
  if (wf == 2) {
    const float b = 6.28318530717958647692f;
    return 1.0f - 2.0f * fabsf(floorf((a * (1.0f / b)) + 0.5f) - (a * (1.0f / b)));
  }
  return 0.5f + 0.5f * sinf(a);
}

ccl_device void ccl_classic_apply_mix(int type, float4 c, float fac, float4 col, float4 &r)
{
  r = c;
  const float facm = 1.0f - fac;
  if (type == 0) {
    r = facm * c + fac * col;
  }
  else if (type == 1) { r.x += fac * col.x; r.y += fac * col.y; r.z += fac * col.z; }
  else if (type == 2) {
    r.x *= (facm + fac * col.x); r.y *= (facm + fac * col.y); r.z *= (facm + fac * col.z);
  }
  else if (type == 3) { r.x -= fac * col.x; r.y -= fac * col.y; r.z -= fac * col.z; }
  else if (type == 4) {
    r.x = 1.0f - (facm + fac * (1.0f - col.x)) * (1.0f - c.x);
    r.y = 1.0f - (facm + fac * (1.0f - col.y)) * (1.0f - c.y);
    r.z = 1.0f - (facm + fac * (1.0f - col.z)) * (1.0f - c.z);
  }
  else if (type == 5) {
    if (col.x != 0.0f) { r.x = facm * c.x + fac * c.x / col.x; }
    if (col.y != 0.0f) { r.y = facm * c.y + fac * c.y / col.y; }
    if (col.z != 0.0f) { r.z = facm * c.z + fac * c.z / col.z; }
  }
  else if (type == 6) {
    r.x = facm * c.x + fac * fabsf(c.x - col.x);
    r.y = facm * c.y + fac * fabsf(c.y - col.y);
    r.z = facm * c.z + fac * fabsf(c.z - col.z);
  }
  else if (type == 7) {
    r.x = min(c.x, col.x) * fac + c.x * facm;
    r.y = min(c.y, col.y) * fac + c.y * facm;
    r.z = min(c.z, col.z) * fac + c.z * facm;
  }
  else if (type == 8) {
    r.x = max(c.x, col.x) * fac + c.x * facm;
    r.y = max(c.y, col.y) * fac + c.y * facm;
    r.z = max(c.z, col.z) * fac + c.z * facm;
  }
  else if (type == 9) {
    auto one = [&](float a, float b) {
      return (a < 0.5f) ? a * (facm + 2.0f * fac * b) :
                          1.0f - (facm + 2.0f * fac * (1.0f - b)) * (1.0f - a);
    };
    r.x = one(c.x, col.x); r.y = one(c.y, col.y); r.z = one(c.z, col.z);
  }
  else if (type == 10) {
    auto dodge = [&](float a, float b) {
      if (a == 0.0f) return a;
      float tmp = 1.0f - fac * b;
      if (tmp <= 0.0f) return 1.0f;
      tmp = a / tmp;
      return (tmp > 1.0f) ? 1.0f : tmp;
    };
    r.x = dodge(c.x, col.x); r.y = dodge(c.y, col.y); r.z = dodge(c.z, col.z);
  }
  else if (type == 11) {
    auto burn = [&](float a, float b) {
      float tmp = facm + fac * b;
      if (tmp <= 0.0f) return 0.0f;
      tmp = 1.0f - (1.0f - a) / tmp;
      if (tmp < 0.0f) return 0.0f;
      return (tmp > 1.0f) ? 1.0f : tmp;
    };
    r.x = burn(c.x, col.x); r.y = burn(c.y, col.y); r.z = burn(c.z, col.z);
  }
  else if (type == 12) {
    const float3 colhsv = ccl_classic_rgb_to_hsv(col.x, col.y, col.z);
    if (colhsv.y != 0.0f) {
      const float3 chsv = ccl_classic_rgb_to_hsv(c.x, c.y, c.z);
      const float3 tm = ccl_classic_hsv_to_rgb(colhsv.x, chsv.y, chsv.z);
      r.x = facm * c.x + fac * tm.x; r.y = facm * c.y + fac * tm.y; r.z = facm * c.z + fac * tm.z;
    }
  }
  else if (type == 13) {
    const float3 chsv = ccl_classic_rgb_to_hsv(c.x, c.y, c.z);
    if (chsv.y != 0.0f) {
      const float3 colhsv = ccl_classic_rgb_to_hsv(col.x, col.y, col.z);
      const float3 o = ccl_classic_hsv_to_rgb(chsv.x, facm * chsv.y + fac * colhsv.y, chsv.z);
      r.x = o.x; r.y = o.y; r.z = o.z;
    }
  }
  else if (type == 14) {
    const float3 chsv = ccl_classic_rgb_to_hsv(c.x, c.y, c.z);
    const float3 colhsv = ccl_classic_rgb_to_hsv(col.x, col.y, col.z);
    const float3 o = ccl_classic_hsv_to_rgb(chsv.x, chsv.y, facm * chsv.z + fac * colhsv.z);
    r.x = o.x; r.y = o.y; r.z = o.z;
  }
  else if (type == 15) {
    const float3 colhsv = ccl_classic_rgb_to_hsv(col.x, col.y, col.z);
    if (colhsv.y != 0.0f) {
      const float3 chsv = ccl_classic_rgb_to_hsv(c.x, c.y, c.z);
      const float3 tm = ccl_classic_hsv_to_rgb(colhsv.x, colhsv.y, chsv.z);
      r.x = facm * c.x + fac * tm.x; r.y = facm * c.y + fac * tm.y; r.z = facm * c.z + fac * tm.z;
    }
  }
  else if (type == 16) {
    r.x = facm * c.x + fac * ((1.0f - c.x) * col.x * c.x + c.x * (1.0f - (1.0f - col.x) * (1.0f - c.x)));
    r.y = facm * c.y + fac * ((1.0f - c.y) * col.y * c.y + c.y * (1.0f - (1.0f - col.y) * (1.0f - c.y)));
    r.z = facm * c.z + fac * ((1.0f - c.z) * col.z * c.z + c.z * (1.0f - (1.0f - col.z) * (1.0f - c.z)));
  }
  else if (type == 17) {
    r.x = c.x + fac * ((col.x > 0.5f) ? (2.0f * (col.x - 0.5f)) : (2.0f * col.x - 1.0f));
    r.y = c.y + fac * ((col.y > 0.5f) ? (2.0f * (col.y - 0.5f)) : (2.0f * col.y - 1.0f));
    r.z = c.z + fac * ((col.z > 0.5f) ? (2.0f * (col.z - 0.5f)) : (2.0f * col.z - 1.0f));
  }
  else if (type == 18) {
    r.x = max(facm * c.x + fac * (c.x + col.x - 2.0f * c.x * col.x), 0.0f);
    r.y = max(facm * c.y + fac * (c.y + col.y - 2.0f * c.y * col.y), 0.0f);
    r.z = max(facm * c.z + fac * (c.z + col.z - 2.0f * c.z * col.z), 0.0f);
  }
}

ccl_device_noinline void svm_node_tex_classic(ccl_private float *ccl_restrict stack,
                                              const ccl_global SVMNodeTexClassic &ccl_restrict node)
{
  const float3 co = stack_load_float3(stack, node.co);
  const float3 c1 = stack_load(stack, node.color1);
  const float3 c2 = stack_load(stack, node.color2);
  const float3 c3 = stack_load(stack, node.color3);
  const float f1 = stack_load(stack, node.f1);
  const float f2 = stack_load(stack, node.f2);
  const float f3 = stack_load(stack, node.f3);
  const float f4 = stack_load(stack, node.f4);
  const float f5 = stack_load(stack, node.f5);
  const float f6 = stack_load(stack, node.f6);
  const float f7 = stack_load(stack, node.f7);
  const float f8 = stack_load(stack, node.f8);
  const float f9 = stack_load(stack, node.f9);
  const float f10 = stack_load(stack, node.f10);
  (void)c3; (void)f9; (void)f10;

  const bool no_clamp = (node.flags & 1) != 0;
  const bool hard = node.noise_type != 0;
  const int basis = node.noise_basis;
  const int depth = node.noise_depth;
  const bool tile_x = node.tile_x != 0;
  const bool tile_y = node.tile_y != 0;
  const bool tiled = tile_x || tile_y;

  float3 out_col = make_float3(0.0f, 0.0f, 0.0f);
  float out_fac = 1.0f;
  float out_alpha = 1.0f;

  auto finish_int = [&](float tin) {
    tin = ccl_classic_bricont(tin, node.contrast, node.bright, no_clamp);
    float4 cc = make_float4(c1.x, c1.y, c1.z, 1.0f);
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    ccl_classic_apply_mix(0, cc, tin, make_float4(c2.x, c2.y, c2.z, 1.0f), o);
    out_col = make_float3(o.x, o.y, o.z);
    out_fac = tin;
    out_alpha = 1.0f;
  };
  auto finish_rgb = [&](float3 rgb) {
    out_col = ccl_classic_bricont_rgb(
        rgb, make_float3(node.rfac, node.gfac, node.bfac), node.contrast, node.bright,
        node.saturation, no_clamp);
    out_fac = (out_col.x + out_col.y + out_col.z) / 3.0f;
    out_alpha = 1.0f;
  };

  switch (node.variant) {
    case TEX_CLASSIC_CHECKER: {
      const float sz = f1;
      const int xi = int(fabsf(floorf(0.00001f + co.x / sz)));
      const int yi = int(fabsf(floorf(0.00001f + co.y / sz)));
      const int zi = int(fabsf(floorf(0.00001f + co.z / sz)));
      const bool check = ((xi % 2 == yi % 2) == (zi % 2));
      out_col = check ? c1 : c2;
      out_fac = check ? 1.0f : 0.0f;
      out_alpha = 1.0f;
      break;
    }
    case TEX_CLASSIC_CLOUDS: {
      const float ns = f1;
      if (tiled) {
        const float3 period = ccl_classic_tile_period_xy(tile_x, tile_y);
        if (node.stype == 1) {
          const float tr = ccl_classic_generic_turbulence_p(
              ns, co, depth, hard, basis, period);
          const float tg = ccl_classic_generic_turbulence_p(
              ns,
              make_float3(co.y, co.x, co.z),
              depth,
              hard,
              basis,
              make_float3(period.y, period.x, 0.0f));
          const float tb = ccl_classic_generic_turbulence_p(
              ns,
              make_float3(co.y, co.z, co.x),
              depth,
              hard,
              basis,
              make_float3(period.y, 0.0f, period.x));
          finish_rgb(make_float3(tr, tg, tb));
        }
        else {
          finish_int(ccl_classic_generic_turbulence_p(ns, co, depth, hard, basis, period));
        }
        break;
      }
      if (node.stype == 1) {
        float3 rgb = make_float3(
            ccl_classic_generic_turbulence(ns, co, depth, hard, basis),
            ccl_classic_generic_turbulence(ns, make_float3(co.y, co.x, co.z), depth, hard, basis),
            ccl_classic_generic_turbulence(ns, make_float3(co.y, co.z, co.x), depth, hard, basis));
        finish_rgb(rgb);
      }
      else {
        finish_int(ccl_classic_generic_turbulence(ns, co, depth, hard, basis));
      }
      break;
    }
    case TEX_CLASSIC_WOOD: {
      const float ns = f1, turb = f2;
      int wf = node.noise_basis2;
      if (wf < 0 || wf > 2) { wf = 0; }
      if (tiled) {
        const float3 period = ccl_classic_tile_period_xy(tile_x, tile_y);
        const float3 wc = ccl_classic_tile_wrap_xy(co, tile_x, tile_y);
        const float cx = ccl_classic_wave_coeff(10.0f, tile_x, CCL_CLASSIC_TILE_PERIOD);
        const float cy = ccl_classic_wave_coeff(10.0f, tile_y, CCL_CLASSIC_TILE_PERIOD);
        float wi = 0.0f;
        if (node.stype == 0) {
          wi = ccl_classic_wave(wf, cx * wc.x + cy * wc.y + 10.0f * co.z);
        }
        else if (node.stype == 1) {
          const float sq = ccl_classic_ring_sq(co.x, tile_x, CCL_CLASSIC_TILE_PERIOD) +
                           ccl_classic_ring_sq(co.y, tile_y, CCL_CLASSIC_TILE_PERIOD) +
                           co.z * co.z;
          wi = ccl_classic_wave(wf, sqrtf(sq) * 20.0f);
        }
        else if (node.stype == 2) {
          const float n = turb * ccl_classic_generic_noise_p(ns, co, hard, basis, period);
          wi = ccl_classic_wave(wf, cx * wc.x + cy * wc.y + 10.0f * co.z + n);
        }
        else if (node.stype == 3) {
          const float sq = ccl_classic_ring_sq(co.x, tile_x, CCL_CLASSIC_TILE_PERIOD) +
                           ccl_classic_ring_sq(co.y, tile_y, CCL_CLASSIC_TILE_PERIOD) +
                           co.z * co.z;
          const float n = turb * ccl_classic_generic_noise_p(ns, co, hard, basis, period);
          wi = ccl_classic_wave(wf, sqrtf(sq) * 20.0f + n);
        }
        finish_int(wi);
        break;
      }
      float wi = 0.0f;
      if (node.stype == 0) {
        wi = ccl_classic_wave(wf, (co.x + co.y + co.z) * 10.0f);
      }
      else if (node.stype == 1) {
        wi = ccl_classic_wave(wf, len(co) * 20.0f);
      }
      else if (node.stype == 2) {
        wi = ccl_classic_wave(wf, (co.x + co.y + co.z) * 10.0f +
                                     turb * ccl_classic_generic_noise(ns, co, hard, basis));
      }
      else {
        wi = ccl_classic_wave(wf, len(co) * 20.0f +
                                     turb * ccl_classic_generic_noise(ns, co, hard, basis));
      }
      finish_int(wi);
      break;
    }
    case TEX_CLASSIC_MARBLE: {
      const float ns = f1, turb = f2;
      int wf = node.noise_basis2;
      if (wf < 0 || wf > 2) { wf = 0; }
      if (tiled) {
        const float3 period = ccl_classic_tile_period_xy(tile_x, tile_y);
        const float3 wc = ccl_classic_tile_wrap_xy(co, tile_x, tile_y);
        const float cx = ccl_classic_wave_coeff(5.0f, tile_x, CCL_CLASSIC_TILE_PERIOD);
        const float cy = ccl_classic_wave_coeff(5.0f, tile_y, CCL_CLASSIC_TILE_PERIOD);
        const float n = cx * wc.x + cy * wc.y + 5.0f * co.z;
        float mi = n + turb *
                           ccl_classic_generic_turbulence_p(ns, co, depth, hard, basis, period);
        if (node.stype >= 0) {
          mi = ccl_classic_wave(wf, mi);
          if (node.stype == 1) { mi = sqrtf(mi); }
          else if (node.stype == 2) { mi = sqrtf(sqrtf(mi)); }
        }
        finish_int(mi);
        break;
      }
      float mi = 5.0f * (co.x + co.y + co.z) +
                 turb * ccl_classic_generic_turbulence(ns, co, depth, hard, basis);
      mi = ccl_classic_wave(wf, mi);
      if (node.stype == 1) { mi = sqrtf(mi); }
      else if (node.stype == 2) { mi = sqrtf(sqrtf(mi)); }
      finish_int(mi);
      break;
    }
    case TEX_CLASSIC_MAGIC: {
      const float turb = f1 / 5.0f;
      if (tiled) {
        const float3 wc = ccl_classic_tile_wrap_xy(co, tile_x, tile_y);
        const float cx = ccl_classic_wave_coeff(5.0f, tile_x, CCL_CLASSIC_TILE_PERIOD);
        const float cy = ccl_classic_wave_coeff(5.0f, tile_y, CCL_CLASSIC_TILE_PERIOD);
        float x = sinf(cx * wc.x + cy * wc.y + 5.0f * co.z);
        float y = cosf(-cx * wc.x + cy * wc.y - 5.0f * co.z);
        float z = -cosf(-cx * wc.x - cy * wc.y + 5.0f * co.z);
        const int n = depth;
        if (n > 0) {
          x *= turb; y *= turb; z *= turb;
          y = -cosf(x - y + z); y *= turb;
          if (n > 1) { x = cosf(x - y - z); x *= turb; }
          if (n > 2) { z = sinf(-x - y - z); z *= turb; }
          if (n > 3) { x = -cosf(-x + y - z); x *= turb; }
          if (n > 4) { y = -sinf(-x + y + z); y *= turb; }
          if (n > 5) { y = -cosf(-x + y + z); y *= turb; }
          if (n > 6) { x = cosf(x + y + z); x *= turb; }
          if (n > 7) { z = sinf(x + y - z); z *= turb; }
          if (n > 8) { x = -cosf(-x - y + z); x *= turb; }
          if (n > 9) { y = -sinf(x - y + z); y *= turb; }
        }
        if (turb != 0.0f) {
          const float t = turb * 2.0f;
          x /= t; y /= t; z /= t;
        }
        finish_rgb(make_float3(0.5f - x, 0.5f - y, 0.5f - z));
        break;
      }
      float x = sinf((co.x + co.y + co.z) * 5.0f);
      float y = cosf((-co.x + co.y - co.z) * 5.0f);
      float z = -cosf((-co.x - co.y + co.z) * 5.0f);
      const int n = depth;
      if (n > 0) {
        x *= turb; y *= turb; z *= turb;
        y = -cosf(x - y + z); y *= turb;
        if (n > 1) { x = cosf(x - y - z); x *= turb; }
        if (n > 2) { z = sinf(-x - y - z); z *= turb; }
        if (n > 3) { x = -cosf(-x + y - z); x *= turb; }
        if (n > 4) { y = -sinf(-x + y + z); y *= turb; }
        if (n > 5) { y = -cosf(-x + y + z); y *= turb; }
        if (n > 6) { x = cosf(x + y + z); x *= turb; }
        if (n > 7) { z = sinf(x + y - z); z *= turb; }
        if (n > 8) { x = -cosf(-x - y + z); x *= turb; }
        if (n > 9) { y = -sinf(x - y + z); y *= turb; }
      }
      if (turb != 0.0f) {
        const float t = turb * 2.0f;
        x /= t; y /= t; z /= t;
      }
      finish_rgb(make_float3(0.5f - x, 0.5f - y, 0.5f - z));
      break;
    }
    case TEX_CLASSIC_BLEND: {
      const bool flip = (node.flags & 2) != 0;
      const float x = flip ? co.y : co.x;
      const float y = flip ? co.x : co.y;
      float tin;
      if (node.stype == 0) { tin = (1.0f + x) / 2.0f; }
      else if (node.stype == 1) {
        tin = (1.0f + x) / 2.0f;
        tin = (tin < 0.0f) ? 0.0f : tin * tin;
      }
      else if (node.stype == 2) {
        tin = (1.0f + x) / 2.0f;
        if (tin <= 0.0f) tin = 0.0f;
        else if (tin >= 1.0f) tin = 1.0f;
        else { const float t = tin * tin; tin = 3.0f * t - 2.0f * t * tin; }
      }
      else if (node.stype == 3) { tin = (2.0f + x + y) / 4.0f; }
      else if (node.stype == 6) { tin = atan2f(y, x) / 6.28318530717958647692f + 0.5f; }
      else {
        tin = 1.0f - sqrtf(x * x + y * y + co.z * co.z);
        tin = max(tin, 0.0f);
        if (node.stype == 5) { tin *= tin; }
      }
      finish_int(tin);
      break;
    }
    case TEX_CLASSIC_STUCCI: {
      const float ns = f1, turb = f2;
      if (tiled) {
        const float3 period = ccl_classic_tile_period_xy(tile_x, tile_y);
        const float b2 = ccl_classic_generic_noise_p(ns, co, hard, basis, period);
        float ofs = turb / 200.0f;
        if (node.stype != 0) { ofs *= (b2 * b2); }
        float tin = ccl_classic_generic_noise_p(
            ns, co + make_float3(0.0f, 0.0f, ofs), hard, basis, period);
        if (node.stype == 2) { tin = 1.0f - tin; }
        finish_int(max(tin, 0.0f));
        break;
      }
      const float b2 = ccl_classic_generic_noise(ns, co, hard, basis);
      float ofs = turb / 200.0f;
      if (node.stype != 0) { ofs *= (b2 * b2); }
      float tin = ccl_classic_generic_noise(
          ns, co + make_float3(0.0f, 0.0f, ofs), hard, basis);
      if (node.stype == 2) { tin = 1.0f - tin; }
      finish_int(max(tin, 0.0f));
      break;
    }
    case TEX_CLASSIC_MUSGRAVE: {
      const float H = f1, lac = f2, oct = f3, oscale = f4, size = f5;
      if (tiled) {
        const float ns = (size != 0.0f) ? size : 1.0f;
        const float3 p = co / ns;
        const float3 tp = ccl_classic_tile_period_xy(tile_x, tile_y);
        const float2 period = make_float2(tp.x / ns, tp.y / ns);
        float v;
        if (node.stype == 0) {
          v = ccl_classic_mg_multi_fractal_p(p, H, lac, oct, basis, period);
        }
        else if (node.stype == 1) {
          v = ccl_classic_mg_ridged_p(p, H, lac, oct, node.mg_offset, node.mg_gain, basis, period);
        }
        else if (node.stype == 2) {
          v = ccl_classic_mg_hybrid_p(p, H, lac, oct, node.mg_offset, node.mg_gain, basis, period);
        }
        else if (node.stype == 3) {
          v = ccl_classic_mg_fbm_p(p, H, lac, oct, basis, period);
        }
        else if (node.stype == 4) {
          v = ccl_classic_mg_hetero_terrain_p(p, H, lac, oct, node.mg_offset, basis, period);
        }
        else {
          v = 0.0f;
        }
        finish_int(oscale * v);
        break;
      }
      const float3 p = co / size;
      float v;
      if (node.stype == 0) { v = ccl_classic_mg_multi_fractal(p, H, lac, oct, basis); }
      else if (node.stype == 1) {
        v = ccl_classic_mg_ridged(p, H, lac, oct, node.mg_offset, node.mg_gain, basis);
      }
      else if (node.stype == 2) {
        v = ccl_classic_mg_hybrid(p, H, lac, oct, node.mg_offset, node.mg_gain, basis);
      }
      else if (node.stype == 4) {
        v = ccl_classic_mg_hetero_terrain(p, H, lac, oct, node.mg_offset, basis);
      }
      else { v = ccl_classic_mg_fbm(p, H, lac, oct, basis); }
      finish_int(oscale * v);
      break;
    }
    case TEX_CLASSIC_VORONOI: {
      const float4 w = make_float4(f1, f2, f3, f4);
      const float oscale = f5, size = f6;
      const float4 aw = make_float4(fabsf(w.x), fabsf(w.y), fabsf(w.z), fabsf(w.w));
      float sc = aw.x + aw.y + aw.z + aw.w;
      if (sc != 0.0f) { sc = oscale / sc; }
      if (tiled) {
        const float ns = (size != 0.0f) ? size : 1.0f;
        const float3 tp = ccl_classic_tile_period_xy(tile_x, tile_y);
        const int nx = ccl_classic_snap_cell_period(tp.x, 1.0f / ns);
        const int ny = ccl_classic_snap_cell_period(tp.y, 1.0f / ns);
        const float ux = (tp.x > 0.0f) ? (co.x * (float(nx) / tp.x)) : (co.x / ns);
        const float uy = (tp.y > 0.0f) ? (co.y * (float(ny) / tp.y)) : (co.y / ns);
        const float uz = co.z / ns;
        const CCLClassicPeriodicVoronoi v = ccl_classic_voronoi_periodic(
            make_float3(ux, uy, uz), make_int3(nx, ny, 0), node.vn_mexp, node.vn_distm);
        const float tin = sc *
                          fabsf(w.x * v.da.x + w.y * v.da.y + w.z * v.da.z + w.w * v.da.w);
        if (node.vn_coltype >= 1 && node.vn_coltype <= 3) {
          float3 rgb = aw.x * ccl_classic_cell_v3(v.p0);
          rgb += aw.y * ccl_classic_cell_v3(v.p1);
          rgb += aw.z * ccl_classic_cell_v3(v.p2);
          rgb += aw.w * ccl_classic_cell_v3(v.p3);
          if (node.vn_coltype == 2 || node.vn_coltype == 3) {
            float t1 = (v.da.y - v.da.x) * 10.0f;
            t1 = min(t1, 1.0f);
            if (node.vn_coltype == 3) { t1 *= tin; }
            else { t1 *= sc; }
            rgb *= t1;
          }
          else {
            rgb *= sc;
          }
          finish_rgb(rgb);
        }
        else {
          finish_int(tin);
        }
        break;
      }
      const float3 p = co / size;
      const CCLClassicVoronoi v = ccl_classic_voronoi(p.x, p.y, p.z, node.vn_mexp, node.vn_distm);
      const float tin = sc * fabsf(w.x * v.da.x + w.y * v.da.y + w.z * v.da.z + w.w * v.da.w);
      if (node.vn_coltype >= 1 && node.vn_coltype <= 3) {
        float3 rgb = aw.x * ccl_classic_cell_v3(v.p0);
        rgb += aw.y * ccl_classic_cell_v3(v.p1);
        rgb += aw.z * ccl_classic_cell_v3(v.p2);
        rgb += aw.w * ccl_classic_cell_v3(v.p3);
        if (node.vn_coltype == 2 || node.vn_coltype == 3) {
          float t1 = (v.da.y - v.da.x) * 10.0f;
          t1 = min(t1, 1.0f);
          if (node.vn_coltype == 3) { t1 *= tin; }
          else { t1 *= sc; }
          rgb *= t1;
        }
        else {
          rgb *= sc;
        }
        finish_rgb(rgb);
      }
      else {
        finish_int(tin);
      }
      break;
    }
    case TEX_CLASSIC_DISTNOISE: {
      const float size = f1, dist = f2;
      if (tiled) {
        const float ns = (size != 0.0f) ? size : 1.0f;
        const float3 tp = ccl_classic_tile_period_xy(tile_x, tile_y);
        const float2 period = make_float2(
            (tp.x > 0.0f) ? (tp.x / ns) : 0.0f, (tp.y > 0.0f) ? (tp.y / ns) : 0.0f);
        finish_int(ccl_classic_mg_variable_lacunarity_p(
            co / ns, dist, basis, node.noise_basis2, period));
        break;
      }
      finish_int(ccl_classic_mg_variable_lacunarity(
          co / size, dist, basis, node.noise_basis2));
      break;
    }
    case TEX_CLASSIC_NOISE: {
      /* Stochastic texture node. Deterministic per-shader hash (matches none of the CPU RNG
       * sequence, but same range). */
      const uint seed = uint(node.flags >> 8);
      uint n = uint(int(floorf(co.x * 1024.0f))) * 73856093u ^
               uint(int(floorf(co.y * 1024.0f))) * 19349663u ^
               uint(int(floorf(co.z * 1024.0f))) * 83492791u ^ seed;
      n ^= n << 13u;
      n = n * (n * n * 15731u + 789221u) + 1376312589u;
      int val = int((n >> 29u) & 3u);
      int shift = 29;
      float div = 3.0f;
      int loop = depth;
      while (loop > 0) {
        loop--;
        shift -= 2;
        if (shift < 0) { shift = 0; }
        val *= int((n >> uint(shift)) & 3u);
        div *= 3.0f;
      }
      finish_int(float(val) / div);
      break;
    }
    case TEX_CLASSIC_BRICKS: {
      const float x = co.x, y = co.y;
      const float thickness = f1, bias = f2;
      float bw = f3;
      const float rh = f4;
      const int rownum = int(floorf(y / rh));
      float offset = 0.0f;
      if (node.brick_offset_freq && node.brick_squash_freq) {
        bw *= (rownum % node.brick_squash_freq) ? 1.0f : node.brick_squash;
        offset = (rownum % node.brick_offset_freq) ? 0.0f : (bw * node.brick_offset);
      }
      const int bricknum = int(floorf((x + offset) / bw));
      const float ins_x = (x + offset) - bw * float(bricknum);
      const float ins_y = y - rh * float(rownum);
      int n = (rownum << 16) + (bricknum & 0xFFFF);
      n = (n >> 13) ^ n;
      const int nn = (n * (n * n * 60493 + 19990303) + 1376312589) & 0x7fffffff;
      float tint = 0.5f * (float(nn) / 1073741824.0f) + bias;
      tint = clamp(tint, 0.0f, 1.0f);
      if (ins_x < thickness || ins_y < thickness || ins_x > (bw - thickness) ||
          ins_y > (rh - thickness))
      {
        out_col = c3;
      }
      else {
        float4 o;
        ccl_classic_apply_mix(0, make_float4(c1.x, c1.y, c1.z, 1.0f), tint,
                              make_float4(c2.x, c2.y, c2.z, 1.0f), o);
        out_col = make_float3(o.x, o.y, o.z);
      }
      out_fac = 1.0f;
      break;
    }
    case TEX_CLASSIC_MIX_RGB: {
      float fac = f1;
      if (node.flags & 4) { fac *= f2; }
      fac = clamp(fac, 0.0f, 1.0f);
      float4 o;
      ccl_classic_apply_mix(node.stype,
                            make_float4(c1.x, c1.y, c1.z, 1.0f),
                            fac,
                            make_float4(c2.x, c2.y, c2.z, 1.0f),
                            o);
      out_col = make_float3(o.x, o.y, o.z);
      out_fac = fac;
      break;
    }
    default:
      break;
  }

  if (stack_valid(node.out_color)) { stack_store_float3(stack, node.out_color, out_col); }
  if (stack_valid(node.out_fac)) { stack_store_float(stack, node.out_fac, out_fac); }
  if (stack_valid(node.out_alpha)) { stack_store_float(stack, node.out_alpha, out_alpha); }
}

CCL_NAMESPACE_END
