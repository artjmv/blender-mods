/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Progressive and adaptive geometry sampling kernels for the native EEVEE bake.
 */

#pragma once

#include "eevee_bake_geometry_lib.bsl.hh"
#include "eevee_bake_shared.hh"

namespace eevee::bake {

/* -------------------------------------------------------------------- */
/** \name Adaptive geometry sampling
 * Compute paths used when adaptive sampling or the progressive sequence is enabled for Curvature
 * or Thickness. Receivers are generated on the host for each UV sub-pixel and processed in
 * chunks; each batch adds progressive samples and updates the per-receiver Welford moments.
 * A receiver (and each curvature scale independently) stops probing once the estimated standard
 * error of the mean falls below the configured threshold.
 * Thickness and Curvature use separate entry points to keep each shader's register and code size
 * small enough for the shader compiler. */

struct GeometryCurvatureResources {
  [[storage(0, read)]] const float4 (&curv_tree)[];
  [[storage(1, read)]] const float4 (&geo_receivers)[];
  [[storage(2, read_write)]] float4 (&geo_state)[];
  [[storage(3, write)]] float4 (&geo_values)[];
  [[push_constant]] const int geo_count;
  [[push_constant]] const int geo_batch_start;
  [[push_constant]] const int geo_batch_size;
  [[push_constant]] const int geo_tree_size;
  [[push_constant]] const int geo_min_samples;
  [[push_constant]] const float geo_threshold;
  [[push_constant]] const int geo_mode;
  [[push_constant]] const float geo_radius;
  [[push_constant]] const float geo_intensity;
  [[push_constant]] const float geo_contrast;
  [[push_constant]] const float geo_bias;
  [[push_constant]] const float geo_convex_intensity;
  [[push_constant]] const float geo_concave_intensity;
  [[push_constant]] const int geo_invert;
  [[push_constant]] const int geo_multiscale;
  [[push_constant]] const float geo_radius_fine;
  [[push_constant]] const float geo_radius_medium;
  [[push_constant]] const float geo_radius_large;
  [[push_constant]] const float geo_weight_fine;
  [[push_constant]] const float geo_weight_medium;
  [[push_constant]] const float geo_weight_large;
  [[push_constant]] const int geo_smooth;
};

struct GeometryThicknessResources {
  [[storage(0, read)]] const float4 (&curv_tree)[];
  [[storage(1, read)]] const float4 (&geo_receivers)[];
  [[storage(2, read_write)]] float4 (&geo_state)[];
  [[storage(3, write)]] float4 (&geo_values)[];
  [[push_constant]] const int geo_count;
  [[push_constant]] const int geo_batch_start;
  [[push_constant]] const int geo_batch_size;
  [[push_constant]] const int geo_tree_size;
  [[push_constant]] const int geo_min_samples;
  [[push_constant]] const float geo_threshold;
  [[push_constant]] const float geo_min_distance;
  [[push_constant]] const float geo_max_distance;
  [[push_constant]] const float geo_sine2;
  [[push_constant]] const int geo_smooth;
  [[push_constant]] const int geo_invert;
};

struct WelfordState {
  float mean;
  float m2;
  float count;
};

WelfordState geometry_welford_merge(WelfordState state,
                                    float batch_mean,
                                    float batch_m2,
                                    float batch_count)
{
  if (batch_count > 0.0f) {
    float n_new = state.count + batch_count;
    float delta = batch_mean - state.mean;
    state.mean += delta * (batch_count / n_new);
    state.m2 += batch_m2 + delta * delta * (state.count * batch_count / n_new);
    state.count = n_new;
  }
  return state;
}

bool geometry_converged(float m2,
                        float count,
                        float attempted,
                        float min_samples,
                        float threshold)
{
  if (attempted + 0.5f < min_samples) {
    return false;
  }
  if (count >= 2.0f) {
    float se = sqrt(max(m2, 0.0f) / (count * (count - 1.0f)));
    return se <= threshold;
  }
  return true;
}

[[force_inline]] float4 geometry_curvature_batch(const float4 (&tree)[],
                                                 int tree_size,
                                                 float3 p,
                                                 float3 n,
                                                 float3 tangent,
                                                 float3 bitangent,
                                                 float radius,
                                                 float ref_radius,
                                                 int j0,
                                                 int j1,
                                                 float2 shifts,
                                                 bool smooth_normals)
{
  if (tree_size <= 0 || radius <= 0.0f) {
    return float4(0.0f);
  }
  float sum = 0.0f;
  float sumsq = 0.0f;
  float count = 0.0f;
  for (int j = j0; j < j1; j++) {
    float fi = float(j);
    float u = fract(0.5f + fi * 0.7548776662f + shifts.x);
    float v = fract(0.5f + fi * 0.5698402910f + shifts.y);
    float r = sqrt(u);
    float dist = radius * (0.35f + 0.65f * r);
    float ang = 6.28318530718f * v;
    float3 t = tangent * cos(ang) + bitangent * sin(ang);
    float3 probe = p + t * dist;
    CurvatureClosest c = curvature_bvh_closest(tree, tree_size, probe, dist * 1.25f);
    if (c.hit) {
      float3 sample_normal = smooth_normals ? c.normal : c.face_normal;
      float val = (dot(sample_normal - n, t) / dist) * ref_radius;
      sum += val;
      sumsq += val * val;
      count += 1.0f;
    }
  }
  if (count <= 0.0f) {
    return float4(0.0f);
  }
  float mean = sum / count;
  float m2 = max(sumsq - count * mean * mean, 0.0f);
  return float4(mean, m2, count, 0.0f);
}

[[force_inline]] float4 geometry_thickness_batch(const float4 (&tree)[],
                                                 int tree_size,
                                                 float3 p,
                                                 float3 n,
                                                 float3 face,
                                                 float3 tangent,
                                                 float3 bitangent,
                                                 int j0,
                                                 int j1,
                                                 float2 shifts,
                                                 float cone_sine2,
                                                 float min_distance,
                                                 float max_distance)
{
  float sum = 0.0f;
  float sumsq = 0.0f;
  float count = 0.0f;
  for (int j = j0; j < j1; j++) {
    float fi = float(j);
    float u = fract(0.5f + fi * 0.7548776662f + shifts.x);
    float v = fract(0.5f + fi * 0.5698402910f + shifts.y);
    float r2 = cone_sine2 * u;
    float phi = 6.28318530718f * v;
    float3 dir = sqrt(r2) * (cos(phi) * tangent + sin(phi) * bitangent) - sqrt(1.0f - r2) * n;
    if (dot(dir, face) >= 0.0f) {
      continue;
    }
    float d = thickness_exit(tree, tree_size, p, dir, min_distance, max_distance);
    float val = d / max_distance;
    sum += val;
    sumsq += val * val;
    count += 1.0f;
  }
  if (count <= 0.0f) {
    return float4(0.0f);
  }
  float mean = sum / count;
  float m2 = max(sumsq - count * mean * mean, 0.0f);
  return float4(mean, m2, count, 0.0f);
}

[[compute, local_size(64)]]
void geometry_thickness_adaptive_trace([[resource_table]] GeometryThicknessResources &srt,
                                       [[global_invocation_id]] const uint3 id)
{
  int i = int(id.x);
  if (i >= srt.geo_count) {
    return;
  }
  const int tree_size = srt.geo_tree_size;
  const int j0 = srt.geo_batch_start;
  const int j1 = j0 + srt.geo_batch_size;
  float4 r0 = srt.geo_receivers[3 * i + 0];
  float4 r1 = srt.geo_receivers[3 * i + 1];
  float4 r2 = srt.geo_receivers[3 * i + 2];
  float4 s0 = srt.geo_state[3 * i + 0];
  float4 s1 = srt.geo_state[3 * i + 1];
  float4 s2 = srt.geo_state[3 * i + 2];
  if (j0 == 0) {
    s0 = float4(0.0f);
    s1 = float4(0.0f);
    s2 = float4(0.0f);
  }
  const float3 p = r0.xyz;
  const uint seed = floatBitsToUint(r0.w);
  float h0 = bake_hash_to_unit(seed);
  float h1 = bake_hash_to_unit(seed ^ uint(0x7f4a7c15));
  const float2 shifts = float2(h0, h1);
  float3 face = r2.xyz;
  float3 n = r1.xyz;
  if (dot(face, face) < 1e-12f) {
    face = n;
  }
  if (dot(face, face) < 1e-12f) {
    face = float3(0.0f, 0.0f, 1.0f);
  }
  face = normalize(face);
  n = normalize(n);
  if (srt.geo_smooth == 0 || dot(n, face) < 0.5f) {
    n = face;
  }
  float3 axis = abs(n.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 tangent = normalize(cross(n, axis));
  float3 bitangent = cross(n, tangent);
  int flags = int(s2.y);
  float probes = s2.z;
  if ((flags & BAKE_GEOMETRY_CONVERGED) == 0 && tree_size > 0) {
    float4 batch = geometry_thickness_batch(srt.curv_tree,
                                            tree_size,
                                            p,
                                            n,
                                            face,
                                            tangent,
                                            bitangent,
                                            j0,
                                            j1,
                                            shifts,
                                            srt.geo_sine2,
                                            srt.geo_min_distance,
                                            srt.geo_max_distance);
    WelfordState w;
    w.mean = s0.x;
    w.m2 = s1.x;
    w.count = s0.w;
    w = geometry_welford_merge(w, batch.x, batch.y, batch.z);
    s0.x = w.mean;
    s1.x = w.m2;
    s0.w = w.count;
    probes += float(j1 - j0);
    if (geometry_converged(s1.x, s0.w, float(j1), float(srt.geo_min_samples), srt.geo_threshold)) {
      flags |= BAKE_GEOMETRY_CONVERGED;
    }
  }
  float value = s0.w > 0.0f ? clamp(s0.x, 0.0f, 1.0f) : 1.0f;
  if (srt.geo_invert != 0) {
    value = 1.0f - value;
  }
  s2.y = float(flags);
  s2.z = probes;
  srt.geo_state[3 * i + 0] = s0;
  srt.geo_state[3 * i + 1] = s1;
  srt.geo_state[3 * i + 2] = s2;
  srt.geo_values[i] = float4(value, probes, (flags & BAKE_GEOMETRY_CONVERGED) != 0 ? 1.0f : 0.0f, s0.w);
}

[[compute, local_size(64)]]
void geometry_curvature_adaptive_trace([[resource_table]] GeometryCurvatureResources &srt,
                                       [[global_invocation_id]] const uint3 id)
{
  int i = int(id.x);
  if (i >= srt.geo_count) {
    return;
  }
  const int tree_size = srt.geo_tree_size;
  const int j0 = srt.geo_batch_start;
  const int j1 = j0 + srt.geo_batch_size;
  float4 r0 = srt.geo_receivers[3 * i + 0];
  float4 r1 = srt.geo_receivers[3 * i + 1];
  float4 r2 = srt.geo_receivers[3 * i + 2];
  float4 s0 = srt.geo_state[3 * i + 0];
  float4 s1 = srt.geo_state[3 * i + 1];
  float4 s2 = srt.geo_state[3 * i + 2];
  if (j0 == 0) {
    s0 = float4(0.0f);
    s1 = float4(0.0f);
    s2 = float4(0.0f);
  }
  const float3 p = r0.xyz;
  const uint seed = floatBitsToUint(r0.w);
  float h0 = bake_hash_to_unit(seed);
  float h1 = bake_hash_to_unit(seed ^ uint(0x7f4a7c15));
  const float2 shifts = float2(h0, h1);
  float3 ng = r2.xyz;
  float3 ns = r1.xyz;
  if (dot(ns, ns) < 1e-12f) {
    ns = r2.xyz;
  }
  if (dot(ng, ng) < 1e-12f) {
    ng = ns;
  }
  if (dot(ng, ng) < 1e-12f) {
    ng = float3(0.0f, 0.0f, 1.0f);
  }
  const bool use_smooth = srt.geo_smooth != 0 && dot(ns, ns) > 1e-12f;
  float3 n = use_smooth ? normalize(ns) : normalize(ng);
  float3 axis = abs(n.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 tangent = normalize(cross(n, axis));
  float3 bitangent = cross(n, tangent);
  const bool multiscale = srt.geo_multiscale != 0;
  const float rf = srt.geo_radius_fine;
  const float rm = srt.geo_radius_medium;
  const float rl = srt.geo_radius_large;
  const float wf = multiscale ? max(srt.geo_weight_fine, 0.0f) : 1.0f;
  const float wm = multiscale ? max(srt.geo_weight_medium, 0.0f) : 0.0f;
  const float wl = multiscale ? max(srt.geo_weight_large, 0.0f) : 0.0f;
  const float wsum = wf + wm + wl;
  const float ref_radius = multiscale ? rm : srt.geo_radius;
  const float threshold = srt.geo_threshold;
  const float min_samples = float(srt.geo_min_samples);
  const float attempted = float(j1);
  float probes = s2.z;
  int flags_int = int(s2.y);
  for (int sc = 0; sc < 3; sc++) {
    float weight = 0.0f;
    float radius = 0.0f;
    if (multiscale) {
      if (sc == 0) {
        weight = wf;
        radius = rf;
      }
      else if (sc == 1) {
        weight = wm;
        radius = rm;
      }
      else {
        weight = wl;
        radius = rl;
      }
    }
    else if (sc == 0) {
      weight = 1.0f;
      radius = srt.geo_radius;
    }
    const int bit = 1 << (1 + sc);
    if (weight > 0.0f && (flags_int & bit) == 0) {
      float mean = sc == 0 ? s0.x : (sc == 1 ? s0.y : s0.z);
      float m2 = sc == 0 ? s1.x : (sc == 1 ? s1.y : s1.z);
      float cnt = sc == 0 ? s0.w : (sc == 1 ? s1.w : s2.x);
      float4 batch = geometry_curvature_batch(srt.curv_tree,
                                              tree_size,
                                              p,
                                              n,
                                              tangent,
                                              bitangent,
                                              radius,
                                              ref_radius,
                                              j0,
                                              j1,
                                              shifts,
                                              use_smooth);
      WelfordState w;
      w.mean = mean;
      w.m2 = m2;
      w.count = cnt;
      w = geometry_welford_merge(w, batch.x, batch.y, batch.z);
      mean = w.mean;
      m2 = w.m2;
      cnt = w.count;
      probes += float(j1 - j0);
      if (geometry_converged(m2, cnt, attempted, min_samples, threshold)) {
        flags_int |= bit;
      }
      if (sc == 0) {
        s0.x = mean;
        s1.x = m2;
        s0.w = cnt;
      }
      else if (sc == 1) {
        s0.y = mean;
        s1.y = m2;
        s1.w = cnt;
      }
      else {
        s0.z = mean;
        s1.z = m2;
        s2.x = cnt;
      }
    }
  }
  bool all_converged = true;
  if (wf > 0.0f && (flags_int & (1 << 1)) == 0) {
    all_converged = false;
  }
  if (wm > 0.0f && (flags_int & (1 << 2)) == 0) {
    all_converged = false;
  }
  if (wl > 0.0f && (flags_int & (1 << 3)) == 0) {
    all_converged = false;
  }
  if (all_converged) {
    flags_int |= BAKE_GEOMETRY_CONVERGED;
  }
  float k = multiscale ? (wf * s0.x + wm * s0.y + wl * s0.z) / max(wsum, 1e-6f) : s0.x;
  if (!(k == k)) {
    k = 0.0f;
  }
  float s = sign(k) * sqrt(min(abs(k), 1.0f));
  if (s > 0.0f) {
    s *= srt.geo_convex_intensity;
  }
  else {
    s *= srt.geo_concave_intensity;
  }
  s *= srt.geo_intensity;
  s = clamp(s, -1.0f, 1.0f);
  float contrast = max(srt.geo_contrast, 0.05f);
  s = sign(s) * pow(abs(s), contrast);
  int mode = srt.geo_mode;
  float value = 0.5f + 0.5f * s;
  if (mode == BAKE_CURVATURE_CONVEX) {
    value = max(s, 0.0f);
  }
  else if (mode == BAKE_CURVATURE_CONCAVE) {
    value = max(-s, 0.0f);
  }
  value += srt.geo_bias;
  if (srt.geo_invert != 0) {
    value = 1.0f - value;
  }
  value = clamp(value, 0.0f, 1.0f);
  if (!(value == value)) {
    value = 0.5f;
  }
  s2.y = float(flags_int);
  s2.z = probes;
  srt.geo_state[3 * i + 0] = s0;
  srt.geo_state[3 * i + 1] = s1;
  srt.geo_state[3 * i + 2] = s2;
  srt.geo_values[i] = float4(
      value, probes, (flags_int & BAKE_GEOMETRY_CONVERGED) != 0 ? 1.0f : 0.0f, s0.w);
}

PipelineCompute geometry_thickness_adaptive(geometry_thickness_adaptive_trace);
PipelineCompute geometry_curvature_adaptive(geometry_curvature_adaptive_trace);

}  // namespace eevee::bake
