/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_bake_shared.hh"
#include "gpu_shader_codegen_lib.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"

/**
 * Pre-order bounding volume hierarchy shared by the native bake kernels.
 *
 * `bake_visibility_pack()` stores every node as two float4: lower bounds plus the index of the
 * node that follows its whole subtree (`escape`), and upper bounds plus the triangle count of a
 * leaf (zero for an internal node). Leaf triangles store their origin and two edges in three
 * float4. A miss skips the entire subtree without a per-ray stack, which keeps the traversal
 * cheap enough for fragment shaders tracing one ray per sample.
 */
namespace eevee::bake {

float3 bvh_inverse_direction(float3 direction)
{
  return 1.0f / select(direction, float3(1e-30f), equal(direction, float3(0.0f)));
}

/* True when any triangle blocks the ray before `tmax`. Early-outs on the first hit. */
[[force_inline]] bool bvh_occluded(const float4 (&tree)[],
                  int tree_offset,
                  int tree_size,
                  float3 origin,
                  float3 direction,
                  float tmin,
                  float tmax)
{
  float3 inv = bvh_inverse_direction(direction);
  int node = 0;
  bool blocked = false;
  /* Keep one exit after the traversal: the shader lowering does not preserve an early
   * return from inside the nested leaf loop. */
  while (node < tree_size && !blocked) {
    float4 lower = tree[node + tree_offset];
    float4 upper = tree[node + 1 + tree_offset];
    float3 t0 = (lower.xyz - origin) * inv;
    float3 t1 = (upper.xyz - origin) * inv;
    int next_node = int(floatBitsToUint(lower.w));
    if (max(reduce_max(min(t0, t1)), 0.0f) > min(reduce_min(max(t0, t1)), tmax)) {
      node = next_node;
      continue;
    }
    node += 2;
    for (int i = 0; i < int(upper.w) && !blocked; i++) {
      float3 delta = origin - tree[node + tree_offset].xyz;
      float3 e1 = tree[node + 1 + tree_offset].xyz;
      float3 e2 = tree[node + 2 + tree_offset].xyz;
      node += 3;
      float3 p = cross(direction, e2);
      float det = dot(e1, p);
      if (det == 0.0f) {
        continue;
      }
      float3 q = cross(delta, e1);
      float u = dot(delta, p) / det;
      float v = dot(direction, q) / det;
      float t = dot(e2, q) / det;
      if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t > tmin && t < tmax) {
        blocked = true;
      }
    }
  }
  return blocked;
}

struct BvhHit {
  /* True when a triangle was found. */
  bool hit;
  /* Distance along the ray. */
  float distance;
  /* Face normal of the hit triangle, oriented against the ray. */
  float3 normal;
};

/* Nearest triangle along the ray within `tmax`. `hit.hit` is false when the ray escapes. */
[[force_inline]] BvhHit bvh_intersect(const float4 (&tree)[],
                     int tree_offset,
                     int tree_size,
                     float3 origin,
                     float3 direction,
                     float tmax)
{
  float3 inv = bvh_inverse_direction(direction);
  float best = tmax;
  bool found = false;
  float3 best_normal = float3(0.0f);
  int node = 0;
  while (node < tree_size) {
    float4 lower = tree[node + tree_offset];
    float4 upper = tree[node + 1 + tree_offset];
    float3 t0 = (lower.xyz - origin) * inv;
    float3 t1 = (upper.xyz - origin) * inv;
    int next_node = int(floatBitsToUint(lower.w));
    if (max(reduce_max(min(t0, t1)), 0.0f) > min(reduce_min(max(t0, t1)), best)) {
      node = next_node;
      continue;
    }
    node += 2;
    for (int i = 0; i < int(upper.w); i++) {
      float3 a = tree[node + tree_offset].xyz;
      float3 e1 = tree[node + 1 + tree_offset].xyz;
      float3 e2 = tree[node + 2 + tree_offset].xyz;
      node += 3;
      float3 delta = origin - a;
      float3 p = cross(direction, e2);
      float det = dot(e1, p);
      if (det == 0.0f) {
        continue;
      }
      float3 q = cross(delta, e1);
      float u = dot(delta, p) / det;
      float v = dot(direction, q) / det;
      float t = dot(e2, q) / det;
      if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t > 0.0f && t < best) {
        best = t;
        found = true;
        float3 n = cross(e1, e2);
        best_normal = (dot(n, direction) > 0.0f) ? -safe_normalize(n) : safe_normalize(n);
      }
    }
  }
  BvhHit result;
  result.hit = found;
  result.distance = best;
  result.normal = best_normal;
  return result;
}

}  // namespace eevee::bake
