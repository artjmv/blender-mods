/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shared geometry probe helpers for the native EEVEE bake Curvature and Thickness passes.
 * Used by both the fixed fragment path and the progressive/adaptive compute kernels.
 */

#pragma once

#include "eevee_bake_bvh.bsl.hh"
#include "eevee_bake_shared.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"

namespace eevee::bake {

[[force_inline]] float bake_hash_to_unit(uint x)
{
  x ^= x >> uint(16);
  x *= uint(0x7feb352d);
  x ^= x >> uint(15);
  x *= uint(0x7a1c9e2d);
  x ^= x >> uint(16);
  return float(x & uint(0x00ffffff)) * (1.0f / 16777216.0f);
}

struct CurvatureTriResult {
  float dist2;
  float3 point;
  float3 normal;
  float3 face_normal;
};

[[force_inline]] CurvatureTriResult curvature_closest_on_tri(float3 a,
                                                             float3 e1,
                                                             float3 e2,
                                                             float3 p,
                                                             float3 n0,
                                                             float3 n1,
                                                             float3 n2)
{
  float3 b = a + e1;
  float3 c = a + e2;
  float3 ap = p - a;
  float d1 = dot(e1, ap);
  float d2 = dot(e2, ap);
  float3 bp = p - b;
  float d3 = dot(e1, bp);
  float d4 = dot(e2, bp);
  float3 cp = p - c;
  float d5 = dot(e1, cp);
  float d6 = dot(e2, cp);
  float vc = d1 * d4 - d3 * d2;
  float vb = d5 * d2 - d1 * d6;
  float va = d3 * d6 - d5 * d4;
  float w0 = 1.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  if (d1 <= 0.0f && d2 <= 0.0f) {
    w0 = 1.0f;
    w1 = 0.0f;
    w2 = 0.0f;
  }
  else if (d3 >= 0.0f && d4 <= d3) {
    w0 = 0.0f;
    w1 = 1.0f;
    w2 = 0.0f;
  }
  else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    float den = d1 - d3;
    float v = den != 0.0f ? d1 / den : 0.0f;
    w0 = 1.0f - v;
    w1 = v;
    w2 = 0.0f;
  }
  else if (d6 >= 0.0f && d5 <= d6) {
    w0 = 0.0f;
    w1 = 0.0f;
    w2 = 1.0f;
  }
  else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    float den = d2 - d6;
    float w = den != 0.0f ? d2 / den : 0.0f;
    w0 = 1.0f - w;
    w1 = 0.0f;
    w2 = w;
  }
  else if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    float den = (d4 - d3) + (d5 - d6);
    float w = den != 0.0f ? (d4 - d3) / den : 0.0f;
    w0 = 0.0f;
    w1 = 1.0f - w;
    w2 = w;
  }
  else {
    float den = va + vb + vc;
    float inv = den != 0.0f ? 1.0f / den : 0.0f;
    float v = vb * inv;
    float w = vc * inv;
    w0 = 1.0f - v - w;
    w1 = v;
    w2 = w;
  }
  float3 q = a * w0 + b * w1 + c * w2;
  float3 n = n0 * w0 + n1 * w1 + n2 * w2;
  float3 face_n = normalize(cross(e1, e2));
  if (dot(face_n, n) < 0.0f) {
    face_n = -face_n;
  }
  n = dot(n, n) > 1e-20f ? normalize(n) : face_n;
  CurvatureTriResult r;
  r.dist2 = dot(q - p, q - p);
  r.point = q;
  r.normal = n;
  r.face_normal = face_n;
  return r;
}

struct CurvatureClosest {
  bool hit;
  float dist2;
  float3 point;
  float3 normal;
  float3 face_normal;
};

[[force_inline]] CurvatureClosest curvature_bvh_closest(const float4 (&tree)[],
                                                        int tree_size,
                                                        float3 p,
                                                        float max_dist)
{
  float best_d2 = max_dist * max_dist;
  bool found = false;
  float3 best_point = p;
  float3 best_normal = float3(0.0f, 0.0f, 1.0f);
  float3 best_face_normal = float3(0.0f, 0.0f, 1.0f);
  int node = 0;
  while (node < tree_size) {
    float4 lower = tree[node];
    float4 upper = tree[node + 1];
    int next_node = int(floatBitsToUint(lower.w));
    float3 d = max(max(lower.xyz - p, p - upper.xyz), float3(0.0f));
    if (dot(d, d) > best_d2) {
      node = next_node;
      continue;
    }
    node += 2;
    int count = int(upper.w);
    for (int i = 0; i < count; i++) {
      float3 a = tree[node].xyz;
      float3 e1 = tree[node + 1].xyz;
      float3 e2 = tree[node + 2].xyz;
      float3 n0 = tree[node + 3].xyz;
      float3 n1 = tree[node + 4].xyz;
      float3 n2 = tree[node + 5].xyz;
      node += 6;
      CurvatureTriResult tri = curvature_closest_on_tri(a, e1, e2, p, n0, n1, n2);
      if (tri.dist2 < best_d2) {
        best_d2 = tri.dist2;
        best_point = tri.point;
        best_normal = tri.normal;
        best_face_normal = tri.face_normal;
        found = true;
      }
    }
  }
  CurvatureClosest r;
  r.hit = found;
  r.dist2 = best_d2;
  r.point = best_point;
  r.normal = best_normal;
  r.face_normal = best_face_normal;
  return r;
}

/* Unlike AO any-hit or the face-forwarded nearest hit, retain only outward crossings.
 * Moller-Trumbore det = -dot(direction, cross(e1, e2)). A miss contributes the cap. */
[[force_inline]] float thickness_exit(const float4 (&tree)[],
                                      int tree_size,
                                      float3 origin,
                                      float3 direction,
                                      float tmin,
                                      float tmax)
{
  float3 inv = bvh_inverse_direction(direction);
  float best = tmax;
  int node = 0;
  while (node < tree_size) {
    float4 lower = tree[node];
    float4 upper = tree[node + 1];
    float3 t0 = (lower.xyz - origin) * inv;
    float3 t1 = (upper.xyz - origin) * inv;
    int next_node = int(floatBitsToUint(lower.w));
    /* Round the far slab outward: a shared edge can belong to two different leaves. */
    float far_bound = reduce_min(max(t0, t1)) * 1.000001f;
    if (max(reduce_max(min(t0, t1)), 0.0f) > min(far_bound, best)) {
      node = next_node;
      continue;
    }
    node += 2;
    for (int i = 0; i < int(upper.w); i++) {
      float3 a = tree[node].xyz;
      float3 e1 = tree[node + 1].xyz;
      float3 e2 = tree[node + 2].xyz;
      node += 3;
      float3 delta = origin - a;
      float3 p = cross(direction, e2);
      float det = dot(e1, p);
      if (det >= 0.0f) {
        continue;
      }
      float3 q = cross(delta, e1);
      float u = dot(delta, p) / det;
      float v = dot(direction, q) / det;
      float t = dot(e2, q) / det;
      /* Opposite edge tests can both round outside, causing a full-range miss. Expand
       * only barycentrics, not the ray interval (thin shells must stay measurable). */
      const float edge_eps = 0.00001f;
      if (u >= -edge_eps && v >= -edge_eps && u + v <= 1.0f + edge_eps && t > tmin && t < best) {
        best = t;
      }
    }
  }
  return best;
}

}  // namespace eevee::bake
