/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared GLSL library for the procedural Shape texture node (GEN01 extension).
 * Mirrors `node_texture_shape_math.hh` and `intern/cycles/kernel/svm/shape.h`.
 */

#pragma once

namespace blender {
namespace texture_shape {

inline const char *glsl_library()
{
  return R"GLSL(
struct BlShapeParams {
  int shape;
  int tile_flags;
  vec2 position;
  vec2 size;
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

float bl_shape_sd_box(vec2 p, vec2 b)
{
  vec2 q = abs(p) - b;
  vec2 o = max(q, vec2(0.0));
  return length(o) + min(max(q.x, q.y), 0.0);
}

float bl_shape_sd_rbox(vec2 p, vec2 b, float r)
{
  float rr = clamp(r, 0.0, min(b.x, b.y));
  vec2 q = abs(p) - b + vec2(rr);
  vec2 o = max(q, vec2(0.0));
  return length(o) + min(max(q.x, q.y), 0.0) - rr;
}

float bl_shape_sd_seg(vec2 p, vec2 a, vec2 b)
{
  vec2 pa = p - a;
  vec2 ba = b - a;
  float len2 = max(dot(ba, ba), 1.0e-6);
  float h = clamp(dot(pa, ba) / len2, 0.0, 1.0);
  return length(pa - ba * h);
}

float bl_shape_sd_tri(vec2 p, vec2 a, vec2 b, vec2 c)
{
  vec2 e0 = b - a;
  vec2 e1 = c - b;
  vec2 e2 = a - c;
  vec2 v0 = p - a;
  vec2 v1 = p - b;
  vec2 v2 = p - c;
  float t0 = clamp(dot(v0, e0) / max(dot(e0, e0), 1.0e-6), 0.0, 1.0);
  float t1 = clamp(dot(v1, e1) / max(dot(e1, e1), 1.0e-6), 0.0, 1.0);
  float t2 = clamp(dot(v2, e2) / max(dot(e2, e2), 1.0e-6), 0.0, 1.0);
  vec2 p0 = v0 - e0 * t0;
  vec2 p1 = v1 - e1 * t1;
  vec2 p2 = v2 - e2 * t2;
  float d0 = dot(p0, p0);
  float d1 = dot(p1, p1);
  float d2 = dot(p2, p2);
  float dist = min(d0, min(d1, d2));
  float s0 = (e0.x * e2.y - e0.y * e2.x) >= 0.0 ? 1.0 : -1.0;
  float s1 = (e1.x * e0.y - e1.y * e0.x) >= 0.0 ? 1.0 : -1.0;
  float s2 = (e2.x * e1.y - e2.y * e1.x) >= 0.0 ? 1.0 : -1.0;
  float c0 = (v0.x * e0.y - v0.y * e0.x) * s0;
  float c1 = (v1.x * e1.y - v1.y * e1.x) * s1;
  float c2 = (v2.x * e2.y - v2.y * e2.x) * s2;
  float inside = min(c0, min(c1, c2));
  if (inside > 0.0) { dist = -dist; }
  return dist < 0.0 ? -sqrt(-dist) : sqrt(dist);
}

float bl_shape_poly_legacy(vec2 u, float sides_f)
{
  float fn = sides_f;
  float sector = 6.28318530717958647692 / fn;
  float normal = 1.57079632679489661923 + 3.14159265358979323846 / fn;
  float apothem = cos(3.14159265358979323846 / fn);
  float r = length(u);
  float delta = atan(u.y, u.x) - normal;
  delta -= sector * floor(delta / sector + 0.5);
  return r * cos(delta) - apothem;
}

float bl_shape_poly_exact(vec2 u, float sides_f, float radius)
{
  float fn = sides_f;
  float sector = 6.28318530717958647692 / fn;
  float sin_half = sin(3.14159265358979323846 / fn);
  float cos_half = cos(3.14159265358979323846 / fn);
  float angle = atan(u.y, u.x) - 1.57079632679489661923;
  float m = angle - sector * floor(angle / sector);
  m = min(m, sector - m);
  float rho = length(u);
  float qx = rho * cos(m);
  float qy = rho * sin(m);
  float dline = qx * cos_half + qy * sin_half - radius * cos_half;
  float proj = -qx * sin_half + qy * cos_half;
  float uu = clamp(proj, -radius * sin_half, 0.0);
  float dx = dline * cos_half - (proj - uu) * sin_half;
  float dy = dline * sin_half + (proj - uu) * cos_half;
  float inner = sqrt(dx * dx + dy * dy);
  return dline < 0.0 ? -inner : inner;
}

float bl_shape_star(vec2 u, float points_f, float inner_ratio, float outer)
{
  float fn = points_f;
  float sector = 6.28318530717958647692 / fn;
  float half_ang = 3.14159265358979323846 / fn;
  float outer_r = max(outer, 1.0e-4);
  float r = length(u);
  float inner_r = outer_r * clamp(inner_ratio, 0.01, 1.0);
  float ix = inner_r * cos(half_ang) - outer_r;
  float iy = inner_r * sin(half_ang);
  float edge2 = max(ix * ix + iy * iy, 1.0e-6);
  float angle = atan(u.y, u.x) - 1.57079632679489661923;
  angle -= sector * floor(angle / sector + 0.5);
  float lx = r * cos(angle);
  float ly = r * sin(angle);
  float px = lx - outer_r;
  float py = abs(ly);
  float ts = clamp((px * ix + py * iy) / edge2, 0.0, 1.0);
  float cx = px - ts * ix;
  float cy = py - ts * iy;
  float dist = sqrt(cx * cx + cy * cy);
  float crs = ix * py - iy * px;
  return crs >= 0.0 ? -dist : dist;
}

vec2 bl_shape_local(vec2 coord, BlShapeParams P)
{
  vec2 sz = abs(P.size);
  if (!(sz.x > 0.0) || !(sz.y > 0.0)) { return vec2(0.0); }
  vec2 d = coord - P.position;
  if ((P.tile_flags & 1) != 0) {
    if ((P.tile_flags & 2) == 0) { d.x -= 2.0 * floor((d.x + 1.0) * 0.5); }
    if ((P.tile_flags & 4) == 0) { d.y -= 2.0 * floor((d.y + 1.0) * 0.5); }
  }
  float cr = cos(P.rotation);
  float sr = sin(P.rotation);
  vec2 q = vec2(cr * d.x + sr * d.y, -sr * d.x + cr * d.y);
  vec2 scl = sz;
  if (P.shape == 11) {
    float mn = min(sz.x, sz.y);
    scl = vec2(mn);
  }
  return q / scl;
}

vec4 bl_shape_eval(vec2 coord, BlShapeParams P)
{
  vec2 sz = abs(P.size);
  if (!(sz.x > 0.0) || !(sz.y > 0.0)) { return vec4(0.0, 0.0, 0.0, 0.0); }
  float min_size = min(sz.x, sz.y);
  vec2 u = bl_shape_local(coord, P);
  float ux = u.x;
  float uy = u.y;
  float r = length(u);
  float mask = 0.0;
  float distance = 0.0;
  float height = 0.0;
  int shape = P.shape;
  float soft = P.softness;

  if (shape == 1) {
    distance = bl_shape_sd_box(u, vec2(1.0));
  } else if (shape == 7) {
    distance = bl_shape_sd_rbox(u, vec2(1.0), clamp(P.roundness, 0.0, 1.0) * 0.99);
  } else if (shape == 2) {
    distance = abs(ux) + abs(uy) - 1.0;
  } else if (shape == 3 || shape == 4 || shape == 5 || shape == 9) {
    float sides = shape == 3 ? 3.0 : (shape == 4 ? 5.0 : (shape == 5 ? 6.0 : clamp(floor(P.sides + 0.5), 3.0, 64.0)));
    float rr = clamp(P.roundness, 0.0, 1.0);
    if (rr <= 1.0e-6) {
      distance = bl_shape_poly_legacy(u, sides);
    } else {
      float apothem = cos(3.14159265358979323846 / sides);
      float rr_norm = rr * apothem * 0.9;
      float radius = max(1.0 - rr_norm / max(apothem, 1.0e-4), 0.0);
      distance = bl_shape_poly_exact(u, sides, radius) - rr_norm;
    }
  } else if (shape == 6) {
    float pts = clamp(floor(P.points + 0.5), 3.0, 64.0);
    float dd = bl_shape_star(u, pts, P.inner_radius, P.outer_radius);
    float rr = clamp(P.roundness, 0.0, 1.0) * 0.2 * max(P.outer_radius, 1.0e-3);
    distance = rr > 1.0e-6 ? dd - rr : dd;
  } else if (shape == 10) {
    float t = clamp(P.thickness, 0.01, 1.0);
    float rr = clamp(P.roundness, 0.0, 1.0) * t * 0.5;
    float d1 = bl_shape_sd_rbox(u, vec2(1.0, t), rr);
    float d2 = bl_shape_sd_rbox(u, vec2(t, 1.0), rr);
    distance = min(d1, d2);
  } else if (shape == 11 || shape == 12) {
    distance = bl_shape_sd_rbox(u, vec2(1.0), clamp(P.corner_radius, 0.0, 1.0));
  } else if (shape == 13) {
    float radius = clamp(P.inner_radius, 0.02, 1.0);
    float h = max(0.0, 1.0 - radius);
    distance = bl_shape_sd_seg(u, vec2(-h, 0.0), vec2(h, 0.0)) - radius;
  } else if (shape == 14) {
    float outer = max(P.outer_radius, 1.0e-3);
    float t = clamp(P.thickness, 1.0e-3, outer);
    float inner = max(outer - t, 0.0);
    float mid = 0.5 * (outer + inner);
    float half_w = 0.5 * (outer - inner);
    distance = abs(r - mid) - half_w;
  } else if (shape == 15) {
    float outer = max(P.outer_radius, 1.0e-3);
    float inner = clamp(P.inner_radius, 1.0e-3, 4.0);
    vec2 c = vec2(P.offset, 0.0);
    float ir = length(u - c);
    distance = max(r - outer, -(ir - inner));
  } else if (shape == 16 || shape == 17) {
    float outer = max(P.outer_radius, 1.0e-3);
    float sweep = clamp(P.sweep_angle, 1.0e-4, 6.283185307179586);
    float a = atan(uy, ux) - P.start_angle;
    a -= 6.283185307179586 * floor(a / 6.283185307179586);
    float excess = 0.0;
    if (sweep < 6.283185307179586 - 1.0e-4 && a > sweep) {
      excess = min(a - sweep, 6.283185307179586 - a);
    }
    float d_radial = 0.0;
    if (shape == 16) {
      float t = clamp(P.thickness, 1.0e-3, outer);
      float inner = max(outer - t, 0.0);
      float mid = 0.5 * (outer + inner);
      float half_w = 0.5 * (outer - inner);
      d_radial = abs(r - mid) - half_w;
    } else {
      d_radial = r - outer;
    }
    distance = max(d_radial, r * excess);
  } else if (shape == 18 || shape == 19 || shape == 20 || shape == 21 || shape == 22 || shape == 23 || shape == 25) {
    float falloff = max(P.falloff, 0.05);
    float ph = clamp(P.profile_height, 0.0, 4.0);
    float footprint = r - 1.0;
    float hh = 0.0;
    if (shape == 19) {
      float m = max(abs(ux), abs(uy));
      footprint = bl_shape_sd_box(u, vec2(1.0));
      hh = pow(max(0.0, 1.0 - m), falloff) * ph;
    } else if (shape == 18) {
      hh = pow(max(0.0, 1.0 - r), falloff) * ph;
    } else if (shape == 20) {
      float dome = sqrt(max(0.0, 1.0 - r * r));
      hh = pow(dome, falloff) * ph;
    } else if (shape == 21) {
      hh = pow(max(0.0, 1.0 - r * r), falloff) * ph;
    } else if (shape == 22) {
      hh = pow(max(0.0, 1.0 - r * r), 2.0 * falloff) * ph;
    } else if (shape == 23) {
      float sharp = clamp(P.sharpness, 0.0, 16.0);
      float ridge = 0.5 + 0.5 * cos(3.14159265358979323846 * sharp * r);
      hh = pow(max(0.0, 1.0 - r), falloff) * ridge * ph;
    } else {
      float sharp = clamp(P.sharpness, 0.05, 16.0);
      float re = r / falloff;
      hh = pow(max(0.0, 1.0 - re), sharp) * ph;
    }
    distance = footprint;
    height = hh;
    mask = clamp(hh, 0.0, 1.0);
  } else if (shape == 24) {
    float sigma = max(P.sigma, 1.0e-3);
    float ph = clamp(P.profile_height, 0.0, 4.0);
    float g = exp(-(r * r) / (2.0 * sigma * sigma));
    distance = r;
    height = max(0.0, P.intensity) * g * ph;
    mask = clamp(height, 0.0, 1.0);
  } else if (shape == 26 || shape == 27 || shape == 28 || shape == 29) {
    if (shape == 26) {
      float t = ux + P.offset;
      float falloff = max(P.falloff, 0.01);
      distance = t;
      mask = clamp(0.5 - t * 0.5 * falloff, 0.0, 1.0);
      height = mask;
    } else if (shape == 27) {
      float falloff = max(P.falloff, 0.05);
      distance = r - 1.0;
      mask = clamp(pow(max(0.0, 1.0 - r), falloff), 0.0, 1.0);
      height = mask;
    } else if (shape == 28) {
      float reps = clamp(floor(P.repetitions + 0.5), 1.0, 64.0);
      float ang = atan(uy, ux) / 6.283185307179586;
      float frac = ang * reps + P.phase;
      frac -= floor(frac);
      distance = frac - 0.5;
      mask = clamp(0.5 - 0.5 * cos(6.283185307179586 * frac), 0.0, 1.0);
      height = mask;
    } else {
      float t0 = clamp(0.5 - (ux + P.offset) * 0.5, 0.0, 1.0);
      float expd = pow(2.0, (clamp(P.distribution, 0.0, 1.0) - 0.5) * 4.0);
      float t = pow(t0, expd);
      float cf = pow(2.0, (clamp(P.contrast, 0.0, 1.0) - 0.5) * 4.0);
      t = clamp(0.5 + (t - 0.5) * cf, 0.0, 1.0);
      distance = ux + P.offset;
      mask = t;
      height = mask;
    }
  } else if (shape == 30) {
    float rr = clamp(P.corner_radius, 0.0, 1.0);
    float dd = bl_shape_sd_rbox(u, vec2(1.0), rr);
    float bw = max(P.bevel_width, 1.0e-3);
    float depth = max(-dd, 0.0);
    float hlin = clamp(depth / bw, 0.0, 1.0);
    float bp = clamp(P.bevel_profile, 0.0, 1.0);
    float hs = hlin * hlin * (3.0 - 2.0 * hlin);
    float ph = clamp(P.profile_height, 0.0, 4.0);
    distance = dd;
    height = (hlin + (hs - hlin) * bp) * ph;
    mask = soft <= 1.0e-6 ? (dd * min_size <= 0.0 ? 1.0 : 0.0) :
        (clamp(0.5 - dd * min_size / soft, 0.0, 1.0) * clamp(0.5 - dd * min_size / soft, 0.0, 1.0) * (3.0 - 2.0 * clamp(0.5 - dd * min_size / soft, 0.0, 1.0)));
  } else if (shape == 31) {
    float hl = clamp(P.head_length, 0.05, 1.0);
    float hw = clamp(P.head_width, 0.01, 1.5);
    float sw = clamp(P.shaft_width, 0.01, 1.0);
    float xh = 1.0 - 2.0 * hl;
    float shaft_cx = 0.5 * (xh - 1.0);
    float shaft_hx = 0.5 * (xh + 1.0);
    float d_shaft = bl_shape_sd_box(vec2(ux - shaft_cx, uy), vec2(shaft_hx, sw));
    float d_head = bl_shape_sd_tri(u, vec2(xh, -hw), vec2(xh, hw), vec2(1.0, 0.0));
    distance = min(d_shaft, d_head);
  } else if (shape == 32) {
    float freq = max(P.frequency, 0.01);
    float y0 = P.amplitude * sin(6.283185307179586 * freq * ux + P.phase);
    float thick = max(P.thickness, 1.0e-3);
    distance = abs(uy - y0) - thick;
  } else if (shape == 33) {
    float n = clamp(P.exponent, 0.05, 32.0);
    float ax = pow(abs(ux), n);
    float ay = pow(abs(uy), n);
    distance = pow(max(ax + ay, 0.0), 1.0 / n) - 1.0;
  } else if (shape == 8) {
    if (r > 1.0e-8) {
      float gx = ux / sz.x;
      float gy = uy / sz.y;
      float g = sqrt(gx * gx + gy * gy) / r;
      float world_d = (r - 1.0) / max(g, 1.0e-6);
      distance = world_d / min_size;
    } else {
      distance = -1.0;
    }
  } else {
    distance = r - 1.0;
  }

  if (shape != 18 && shape != 19 && shape != 20 && shape != 21 && shape != 22 &&
      shape != 23 && shape != 24 && shape != 25 && shape != 26 && shape != 27 &&
      shape != 28 && shape != 29 && shape != 30)
  {
    float wd = distance * min_size;
    if (soft <= 1.0e-6) {
      mask = wd <= 0.0 ? 1.0 : 0.0;
    } else {
      float t = clamp(0.5 - wd / soft, 0.0, 1.0);
      mask = t * t * (3.0 - 2.0 * t);
    }
    height = mask;
  }
  return vec4(mask, distance, height, 0.0);
}
)GLSL";
}

}  // namespace texture_shape
}  // namespace blender
