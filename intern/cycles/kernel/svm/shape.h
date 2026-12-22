/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* GEN01 Shape generator: device implementation mirroring `node_texture_shape_math.hh` and the
 * shared GLSL library (`node_texture_shape_glsl.hh`). */

struct CCLShapeParams {
  int shape;
  int tile_flags;
  float2 position;
  float2 size;
  float rotation;
  float softness;
  float sides;
  float points;
  float inner_radius;
  float outer_radius;
  float roundness;
  float corner_radius;
  float thickness;
  float start_angle;
  float sweep_angle;
  float offset;
  float falloff;
  float profile_height;
  float sharpness;
  float sigma;
  float intensity;
  float phase;
  float repetitions;
  float frequency;
  float amplitude;
  float contrast;
  float distribution;
  float exponent;
  float bevel_width;
  float bevel_profile;
  float head_width;
  float head_length;
  float shaft_width;
};

struct CCLShapeSample {
  float mask;
  float distance;
  float height;
  float local_x;
  float local_y;
};

ccl_device_inline float ccl_shape_clamp(const float v, const float lo, const float hi)
{
  return fminf(fmaxf(v, lo), hi);
}

ccl_device_inline float ccl_shape_wrap(float v)
{
  return v - 2.0f * floorf((v + 1.0f) * 0.5f);
}

ccl_device_inline float ccl_shape_sd_box(const float2 p, const float2 b)
{
  const float2 q = make_float2(fabsf(p.x) - b.x, fabsf(p.y) - b.y);
  const float2 o = make_float2(fmaxf(q.x, 0.0f), fmaxf(q.y, 0.0f));
  return sqrtf(o.x * o.x + o.y * o.y) + fminf(fmaxf(q.x, q.y), 0.0f);
}

ccl_device_inline float ccl_shape_sd_rbox(const float2 p,
                                          const float2 b,
                                          const float radius)
{
  const float r = ccl_shape_clamp(radius, 0.0f, fminf(b.x, b.y));
  const float2 q = make_float2(fabsf(p.x) - b.x + r, fabsf(p.y) - b.y + r);
  const float2 o = make_float2(fmaxf(q.x, 0.0f), fmaxf(q.y, 0.0f));
  return sqrtf(o.x * o.x + o.y * o.y) + fminf(fmaxf(q.x, q.y), 0.0f) - r;
}

ccl_device_inline float ccl_shape_sd_seg(const float2 p, const float2 a, const float2 b)
{
  const float pax = p.x - a.x, pay = p.y - a.y;
  const float bax = b.x - a.x, bay = b.y - a.y;
  const float len2 = fmaxf(bax * bax + bay * bay, 1.0e-6f);
  const float h = ccl_shape_clamp((pax * bax + pay * bay) / len2, 0.0f, 1.0f);
  const float dx = pax - bax * h;
  const float dy = pay - bay * h;
  return sqrtf(dx * dx + dy * dy);
}

ccl_device_inline float ccl_shape_sd_tri(const float2 p,
                                         const float2 a,
                                         const float2 b,
                                         const float2 c)
{
  const float e0x = b.x - a.x, e0y = b.y - a.y;
  const float e1x = c.x - b.x, e1y = c.y - b.y;
  const float e2x = a.x - c.x, e2y = a.y - c.y;
  const float v0x = p.x - a.x, v0y = p.y - a.y;
  const float v1x = p.x - b.x, v1y = p.y - b.y;
  const float v2x = p.x - c.x, v2y = p.y - c.y;
  const float t0 = ccl_shape_clamp(
      (v0x * e0x + v0y * e0y) / fmaxf(e0x * e0x + e0y * e0y, 1.0e-6f), 0.0f, 1.0f);
  const float t1 = ccl_shape_clamp(
      (v1x * e1x + v1y * e1y) / fmaxf(e1x * e1x + e1y * e1y, 1.0e-6f), 0.0f, 1.0f);
  const float t2 = ccl_shape_clamp(
      (v2x * e2x + v2y * e2y) / fmaxf(e2x * e2x + e2y * e2y, 1.0e-6f), 0.0f, 1.0f);
  const float p0x = v0x - e0x * t0, p0y = v0y - e0y * t0;
  const float p1x = v1x - e1x * t1, p1y = v1y - e1y * t1;
  const float p2x = v2x - e2x * t2, p2y = v2y - e2y * t2;
  const float d0 = p0x * p0x + p0y * p0y;
  const float d1 = p1x * p1x + p1y * p1y;
  const float d2 = p2x * p2x + p2y * p2y;
  float dist = fminf(d0, fminf(d1, d2));
  const float s0 = (e0x * e2y - e0y * e2x) >= 0.0f ? 1.0f : -1.0f;
  const float s1 = (e1x * e0y - e1y * e0x) >= 0.0f ? 1.0f : -1.0f;
  const float s2 = (e2x * e1y - e2y * e1x) >= 0.0f ? 1.0f : -1.0f;
  const float c0 = (v0x * e0y - v0y * e0x) * s0;
  const float c1 = (v1x * e1y - v1y * e1x) * s1;
  const float c2 = (v2x * e2y - v2y * e2x) * s2;
  const float inside = fminf(c0, fminf(c1, c2));
  if (inside > 0.0f) {
    dist = -dist;
  }
  return dist < 0.0f ? -sqrtf(-dist) : sqrtf(dist);
}

ccl_device_inline float ccl_shape_poly_legacy(const float2 u, const float sides_f)
{
  const float sector = 6.28318530717958647692f / sides_f;
  const float normal = 1.57079632679489661923f + 3.14159265358979323846f / sides_f;
  const float apothem = cosf(3.14159265358979323846f / sides_f);
  const float r = sqrtf(u.x * u.x + u.y * u.y);
  float delta = atan2f(u.y, u.x) - normal;
  delta -= sector * floorf(delta / sector + 0.5f);
  return r * cosf(delta) - apothem;
}

ccl_device_inline float ccl_shape_poly_exact(const float2 u,
                                             const float sides_f,
                                             const float radius)
{
  const float sector = 6.28318530717958647692f / sides_f;
  const float sin_half = sinf(3.14159265358979323846f / sides_f);
  const float cos_half = cosf(3.14159265358979323846f / sides_f);
  const float angle = atan2f(u.y, u.x) - 1.57079632679489661923f;
  float m = angle - sector * floorf(angle / sector);
  m = fminf(m, sector - m);
  const float rho = sqrtf(u.x * u.x + u.y * u.y);
  const float qx = rho * cosf(m);
  const float qy = rho * sinf(m);
  const float dline = qx * cos_half + qy * sin_half - radius * cos_half;
  const float proj = -qx * sin_half + qy * cos_half;
  const float uu = ccl_shape_clamp(proj, -radius * sin_half, 0.0f);
  const float dx = dline * cos_half - (proj - uu) * sin_half;
  const float dy = dline * sin_half + (proj - uu) * cos_half;
  const float inner = sqrtf(dx * dx + dy * dy);
  return dline < 0.0f ? -inner : inner;
}

ccl_device_inline float ccl_shape_star(const float2 u,
                                       const float points_f,
                                       const float inner_ratio,
                                       const float outer)
{
  const float sector = 6.28318530717958647692f / points_f;
  const float half = 3.14159265358979323846f / points_f;
  const float outer_r = fmaxf(outer, 1.0e-4f);
  const float r = sqrtf(u.x * u.x + u.y * u.y);
  const float inner_r = outer_r * ccl_shape_clamp(inner_ratio, 0.01f, 1.0f);
  const float ix = inner_r * cosf(half) - outer_r;
  const float iy = inner_r * sinf(half);
  const float edge2 = fmaxf(ix * ix + iy * iy, 1.0e-6f);
  float angle = atan2f(u.y, u.x) - 1.57079632679489661923f;
  angle -= sector * floorf(angle / sector + 0.5f);
  const float lx = r * cosf(angle);
  const float ly = r * sinf(angle);
  const float px = lx - outer_r;
  const float py = fabsf(ly);
  const float ts = ccl_shape_clamp((px * ix + py * iy) / edge2, 0.0f, 1.0f);
  const float cx = px - ts * ix;
  const float cy = py - ts * iy;
  const float dist = sqrtf(cx * cx + cy * cy);
  const float crs = ix * py - iy * px;
  return crs >= 0.0f ? -dist : dist;
}

ccl_device_inline float2 ccl_shape_local(const float2 coord, const CCLShapeParams &P)
{
  const float2 sz = make_float2(fabsf(P.size.x), fabsf(P.size.y));
  if (!(sz.x > 0.0f) || !(sz.y > 0.0f)) {
    return make_float2(0.0f, 0.0f);
  }
  float dx = coord.x - P.position.x;
  float dy = coord.y - P.position.y;
  if ((P.tile_flags & 1) != 0) {
    if ((P.tile_flags & 2) == 0) {
      dx = ccl_shape_wrap(dx);
    }
    if ((P.tile_flags & 4) == 0) {
      dy = ccl_shape_wrap(dy);
    }
  }
  const float cr = cosf(P.rotation);
  const float sr = sinf(P.rotation);
  const float qx = cr * dx + sr * dy;
  const float qy = -sr * dx + cr * dy;
  float sclx = sz.x;
  float scly = sz.y;
  if (P.shape == 11) {
    const float mn = fminf(sz.x, sz.y);
    sclx = mn;
    scly = mn;
  }
  return make_float2(qx / sclx, qy / scly);
}

ccl_device_inline CCLShapeSample ccl_shape_eval(const float2 coord, const CCLShapeParams &P)
{
  CCLShapeSample out;
  out.mask = 0.0f;
  out.distance = 0.0f;
  out.height = 0.0f;
  out.local_x = 0.0f;
  out.local_y = 0.0f;
  const float2 sz = make_float2(fabsf(P.size.x), fabsf(P.size.y));
  if (!(sz.x > 0.0f) || !(sz.y > 0.0f)) {
    return out;
  }
  const float min_size = fminf(sz.x, sz.y);
  const float2 u = ccl_shape_local(coord, P);
  out.local_x = u.x;
  out.local_y = u.y;
  const float ux = u.x, uy = u.y;
  const float r = sqrtf(ux * ux + uy * uy);
  const int shape = P.shape;
  const float soft = P.softness;
  float mask = 0.0f;
  float distance = 0.0f;
  float height = 0.0f;
  int profile_like = 0;

  if (shape == 1) {
    distance = ccl_shape_sd_box(u, make_float2(1.0f, 1.0f));
  }
  else if (shape == 7) {
    distance = ccl_shape_sd_rbox(
        u, make_float2(1.0f, 1.0f), ccl_shape_clamp(P.roundness, 0.0f, 1.0f) * 0.99f);
  }
  else if (shape == 2) {
    distance = fabsf(ux) + fabsf(uy) - 1.0f;
  }
  else if (shape == 3 || shape == 4 || shape == 5 || shape == 9) {
    const float sides = shape == 3 ? 3.0f :
                        (shape == 4 ? 5.0f :
                         (shape == 5 ? 6.0f :
                          ccl_shape_clamp(floorf(P.sides + 0.5f), 3.0f, 64.0f)));
    const float rr = ccl_shape_clamp(P.roundness, 0.0f, 1.0f);
    if (rr <= 1.0e-6f) {
      distance = ccl_shape_poly_legacy(u, sides);
    }
    else {
      const float apothem = cosf(3.14159265358979323846f / sides);
      const float rr_norm = rr * apothem * 0.9f;
      const float radius = fmaxf(1.0f - rr_norm / fmaxf(apothem, 1.0e-4f), 0.0f);
      distance = ccl_shape_poly_exact(u, sides, radius) - rr_norm;
    }
  }
  else if (shape == 6) {
    const float pts = ccl_shape_clamp(floorf(P.points + 0.5f), 3.0f, 64.0f);
    const float dd = ccl_shape_star(u, pts, P.inner_radius, P.outer_radius);
    const float rr = ccl_shape_clamp(P.roundness, 0.0f, 1.0f) * 0.2f *
                     fmaxf(P.outer_radius, 1.0e-3f);
    distance = rr > 1.0e-6f ? dd - rr : dd;
  }
  else if (shape == 10) {
    const float t = ccl_shape_clamp(P.thickness, 0.01f, 1.0f);
    const float rr = ccl_shape_clamp(P.roundness, 0.0f, 1.0f) * t * 0.5f;
    const float d1 = ccl_shape_sd_rbox(u, make_float2(1.0f, t), rr);
    const float d2 = ccl_shape_sd_rbox(u, make_float2(t, 1.0f), rr);
    distance = fminf(d1, d2);
  }
  else if (shape == 11 || shape == 12) {
    distance = ccl_shape_sd_rbox(
        u, make_float2(1.0f, 1.0f), ccl_shape_clamp(P.corner_radius, 0.0f, 1.0f));
  }
  else if (shape == 13) {
    const float radius = ccl_shape_clamp(P.inner_radius, 0.02f, 1.0f);
    const float h = fmaxf(0.0f, 1.0f - radius);
    distance = ccl_shape_sd_seg(u, make_float2(-h, 0.0f), make_float2(h, 0.0f)) - radius;
  }
  else if (shape == 14) {
    const float outer = fmaxf(P.outer_radius, 1.0e-3f);
    const float t = ccl_shape_clamp(P.thickness, 1.0e-3f, outer);
    const float inner = fmaxf(outer - t, 0.0f);
    const float mid = 0.5f * (outer + inner);
    const float half = 0.5f * (outer - inner);
    distance = fabsf(r - mid) - half;
  }
  else if (shape == 15) {
    const float outer = fmaxf(P.outer_radius, 1.0e-3f);
    const float inner = ccl_shape_clamp(P.inner_radius, 1.0e-3f, 4.0f);
    const float ir = sqrtf((ux - P.offset) * (ux - P.offset) + uy * uy);
    distance = fmaxf(r - outer, -(ir - inner));
  }
  else if (shape == 16 || shape == 17) {
    const float outer = fmaxf(P.outer_radius, 1.0e-3f);
    const float sweep = ccl_shape_clamp(P.sweep_angle, 1.0e-4f, 6.283185307179586f);
    float a = atan2f(uy, ux) - P.start_angle;
    a -= 6.283185307179586f * floorf(a / 6.283185307179586f);
    float excess = 0.0f;
    if (sweep < 6.283185307179586f - 1.0e-4f && a > sweep) {
      excess = fminf(a - sweep, 6.283185307179586f - a);
    }
    float d_radial;
    if (shape == 16) {
      const float t = ccl_shape_clamp(P.thickness, 1.0e-3f, outer);
      const float inner = fmaxf(outer - t, 0.0f);
      const float mid = 0.5f * (outer + inner);
      const float half = 0.5f * (outer - inner);
      d_radial = fabsf(r - mid) - half;
    }
    else {
      d_radial = r - outer;
    }
    distance = fmaxf(d_radial, r * excess);
  }
  else if (shape >= 18 && shape <= 25 && shape != 24) {
    profile_like = 1;
    const float falloff = fmaxf(P.falloff, 0.05f);
    const float ph = ccl_shape_clamp(P.profile_height, 0.0f, 4.0f);
    float footprint = r - 1.0f;
    float hh;
    if (shape == 19) {
      const float m = fmaxf(fabsf(ux), fabsf(uy));
      footprint = ccl_shape_sd_box(u, make_float2(1.0f, 1.0f));
      hh = powf(fmaxf(0.0f, 1.0f - m), falloff) * ph;
    }
    else if (shape == 18) {
      hh = powf(fmaxf(0.0f, 1.0f - r), falloff) * ph;
    }
    else if (shape == 20) {
      const float dome = sqrtf(fmaxf(0.0f, 1.0f - r * r));
      hh = powf(dome, falloff) * ph;
    }
    else if (shape == 21) {
      hh = powf(fmaxf(0.0f, 1.0f - r * r), falloff) * ph;
    }
    else if (shape == 22) {
      hh = powf(fmaxf(0.0f, 1.0f - r * r), 2.0f * falloff) * ph;
    }
    else if (shape == 23) {
      const float sharp = ccl_shape_clamp(P.sharpness, 0.0f, 16.0f);
      const float ridge = 0.5f + 0.5f * cosf(3.14159265358979323846f * sharp * r);
      hh = powf(fmaxf(0.0f, 1.0f - r), falloff) * ridge * ph;
    }
    else {
      const float sharp = ccl_shape_clamp(P.sharpness, 0.05f, 16.0f);
      const float re = r / falloff;
      hh = powf(fmaxf(0.0f, 1.0f - re), sharp) * ph;
    }
    out.distance = footprint;
    out.height = hh;
    out.mask = ccl_shape_clamp(hh, 0.0f, 1.0f);
    return out;
  }
  else if (shape == 24) {
    profile_like = 1;
    const float sigma = fmaxf(P.sigma, 1.0e-3f);
    const float ph = ccl_shape_clamp(P.profile_height, 0.0f, 4.0f);
    const float g = expf(-(r * r) / (2.0f * sigma * sigma));
    out.distance = r;
    out.height = fmaxf(0.0f, P.intensity) * g * ph;
    out.mask = ccl_shape_clamp(out.height, 0.0f, 1.0f);
    return out;
  }
  else if (shape >= 26 && shape <= 29) {
    profile_like = 1;
    if (shape == 26) {
      const float t = ux + P.offset;
      const float falloff = fmaxf(P.falloff, 0.01f);
      distance = t;
      mask = ccl_shape_clamp(0.5f - t * 0.5f * falloff, 0.0f, 1.0f);
    }
    else if (shape == 27) {
      const float falloff = fmaxf(P.falloff, 0.05f);
      distance = r - 1.0f;
      mask = ccl_shape_clamp(powf(fmaxf(0.0f, 1.0f - r), falloff), 0.0f, 1.0f);
    }
    else if (shape == 28) {
      const float reps = ccl_shape_clamp(floorf(P.repetitions + 0.5f), 1.0f, 64.0f);
      const float ang = atan2f(uy, ux) / 6.283185307179586f;
      float frac = ang * reps + P.phase;
      frac -= floorf(frac);
      distance = frac - 0.5f;
      mask = ccl_shape_clamp(0.5f - 0.5f * cosf(6.283185307179586f * frac), 0.0f, 1.0f);
    }
    else {
      const float t0 = ccl_shape_clamp(0.5f - (ux + P.offset) * 0.5f, 0.0f, 1.0f);
      const float expd = powf(2.0f, (ccl_shape_clamp(P.distribution, 0.0f, 1.0f) - 0.5f) * 4.0f);
      float t = powf(t0, expd);
      const float cf = powf(2.0f, (ccl_shape_clamp(P.contrast, 0.0f, 1.0f) - 0.5f) * 4.0f);
      t = ccl_shape_clamp(0.5f + (t - 0.5f) * cf, 0.0f, 1.0f);
      distance = ux + P.offset;
      mask = t;
    }
    out.distance = distance;
    out.mask = mask;
    out.height = mask;
    return out;
  }
  else if (shape == 30) {
    const float rr = ccl_shape_clamp(P.corner_radius, 0.0f, 1.0f);
    const float dd = ccl_shape_sd_rbox(u, make_float2(1.0f, 1.0f), rr);
    const float bw = fmaxf(P.bevel_width, 1.0e-3f);
    const float depth = fmaxf(-dd, 0.0f);
    const float hlin = ccl_shape_clamp(depth / bw, 0.0f, 1.0f);
    const float bp = ccl_shape_clamp(P.bevel_profile, 0.0f, 1.0f);
    const float hs = hlin * hlin * (3.0f - 2.0f * hlin);
    const float ph = ccl_shape_clamp(P.profile_height, 0.0f, 4.0f);
    out.distance = dd;
    out.height = (hlin + (hs - hlin) * bp) * ph;
    const float wd0 = dd * min_size;
    if (soft <= 1.0e-6f) {
      out.mask = wd0 <= 0.0f ? 1.0f : 0.0f;
    }
    else {
      const float t = ccl_shape_clamp(0.5f - wd0 / soft, 0.0f, 1.0f);
      out.mask = t * t * (3.0f - 2.0f * t);
    }
    return out;
  }
  else if (shape == 31) {
    const float hl = ccl_shape_clamp(P.head_length, 0.05f, 1.0f);
    const float hw = ccl_shape_clamp(P.head_width, 0.01f, 1.5f);
    const float sw = ccl_shape_clamp(P.shaft_width, 0.01f, 1.0f);
    const float xh = 1.0f - 2.0f * hl;
    const float shaft_cx = 0.5f * (xh - 1.0f);
    const float shaft_hx = 0.5f * (xh + 1.0f);
    const float d_shaft = ccl_shape_sd_box(
        make_float2(ux - shaft_cx, uy), make_float2(shaft_hx, sw));
    const float d_head = ccl_shape_sd_tri(
        u, make_float2(xh, -hw), make_float2(xh, hw), make_float2(1.0f, 0.0f));
    distance = fminf(d_shaft, d_head);
  }
  else if (shape == 32) {
    const float freq = fmaxf(P.frequency, 0.01f);
    const float y0 = P.amplitude * sinf(6.283185307179586f * freq * ux + P.phase);
    const float thick = fmaxf(P.thickness, 1.0e-3f);
    distance = fabsf(uy - y0) - thick;
  }
  else if (shape == 33) {
    const float n = ccl_shape_clamp(P.exponent, 0.05f, 32.0f);
    const float ax = powf(fabsf(ux), n);
    const float ay = powf(fabsf(uy), n);
    distance = powf(fmaxf(ax + ay, 0.0f), 1.0f / n) - 1.0f;
  }
  else if (shape == 8) {
    if (r > 1.0e-8f) {
      const float gx = ux / sz.x;
      const float gy = uy / sz.y;
      const float g = sqrtf(gx * gx + gy * gy) / r;
      const float world_d = (r - 1.0f) / fmaxf(g, 1.0e-6f);
      distance = world_d / min_size;
    }
    else {
      distance = -1.0f;
    }
  }
  else {
    distance = r - 1.0f;
  }

  if (!profile_like) {
    const float wd = distance * min_size;
    if (soft <= 1.0e-6f) {
      mask = wd <= 0.0f ? 1.0f : 0.0f;
    }
    else {
      const float t = ccl_shape_clamp(0.5f - wd / soft, 0.0f, 1.0f);
      mask = t * t * (3.0f - 2.0f * t);
    }
    height = mask;
  }
  out.mask = mask;
  out.distance = distance;
  out.height = height;
  return out;
}

ccl_device_inline void svm_node_tex_shape(ccl_private float *ccl_restrict stack,
                                          const ccl_global SVMNodeTexShape &ccl_restrict node)
{
  const float3 co = stack_load(stack, node.vector);
  const float3 pos = stack_load(stack, node.position);
  const float3 siz = stack_load(stack, node.size);
  CCLShapeParams P;
  P.shape = node.shape;
  P.tile_flags = node.tile_flags;
  P.position = make_float2(pos.x, pos.y);
  P.size = make_float2(siz.x, siz.y);
  P.rotation = stack_load(stack, node.rotation);
  P.softness = stack_load(stack, node.softness);
  P.sides = stack_load(stack, node.sides);
  P.points = stack_load(stack, node.points);
  P.inner_radius = stack_load(stack, node.inner_radius);
  P.outer_radius = stack_load(stack, node.outer_radius);
  P.roundness = stack_load(stack, node.roundness);
  P.corner_radius = stack_load(stack, node.corner_radius);
  P.thickness = stack_load(stack, node.thickness);
  P.start_angle = stack_load(stack, node.start_angle);
  P.sweep_angle = stack_load(stack, node.sweep_angle);
  P.offset = stack_load(stack, node.offset);
  P.falloff = stack_load(stack, node.falloff);
  P.profile_height = stack_load(stack, node.profile_height);
  P.sharpness = stack_load(stack, node.sharpness);
  P.sigma = stack_load(stack, node.sigma);
  P.intensity = stack_load(stack, node.intensity);
  P.phase = stack_load(stack, node.phase);
  P.repetitions = stack_load(stack, node.repetitions);
  P.frequency = stack_load(stack, node.frequency);
  P.amplitude = stack_load(stack, node.amplitude);
  P.contrast = stack_load(stack, node.contrast);
  P.distribution = stack_load(stack, node.distribution);
  P.exponent = stack_load(stack, node.exponent);
  P.bevel_width = stack_load(stack, node.bevel_width);
  P.bevel_profile = stack_load(stack, node.bevel_profile);
  P.head_width = stack_load(stack, node.head_width);
  P.head_length = stack_load(stack, node.head_length);
  P.shaft_width = stack_load(stack, node.shaft_width);
  const CCLShapeSample s = ccl_shape_eval(make_float2(co.x, co.y), P);
  stack_store(stack, node.out_mask, s.mask);
  stack_store(stack, node.out_distance, s.distance);
  stack_store(stack, node.out_height, s.height);
  stack_store_float3(stack, node.out_local, make_float3(s.local_x, s.local_y, 0.0f));
}

CCL_NAMESPACE_END
