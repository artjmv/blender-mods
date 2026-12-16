/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Native EEVEE bake: rasterize the evaluated mesh in UV space.
 *
 * Each corner triangle of the mesh is emitted as a triangle whose clip space position is its UV
 * coordinate inside the current bake image, so that the rasterizer writes one value per texel of
 * the bake target. Doing it on the GPU gives free anti-aliasing by rendering at a higher
 * resolution and filtering down (see `SceneEEVEE::bake_aa_samples`).
 */

#pragma once

#include "eevee_bake_bvh.bsl.hh"
#include "eevee_bake_shared.hh"
#include "eevee_defines.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "gpu_shader_math_matrix_construct.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"
#include "gpu_shader_sampling.bsl.hh"

namespace eevee::bake {

struct VertIn {
  /** Object space position. */
  [[attribute(0)]] float3 pos;
  /** Absolute source render UV. */
  [[attribute(1)]] float2 uv;
  [[attribute(2)]] float3 nor;
  /** Absolute destination UV; only this coordinate receives the UDIM offset. */
  [[attribute(3)]] float2 clip;
  [[attribute(4)]] float3 geometric_normal;
};

struct VertOut {
  [[smooth]] float3 world_position;
  [[smooth]] float2 uv;
  [[smooth]] float3 world_normal;
  [[flat]] float3 geometric_normal;
};

struct Resources {
  /* Slot 0. Must stay in sync with `BAKE_UNIFORM_SLOT` in `eevee_bake_shared.hh`. */
  [[uniform(0)]] const BakeUniform &bake_uni;
};

struct FragOut {
  [[frag_color(0)]] float4 result;
};

[[vertex]]
void data_vert([[resource_table]] const Resources &srt,
               [[in]] const VertIn &vert_in,
               [[out]] VertOut &v_out,
               [[position]] float4 &out_position)
{
  float4 world_position = srt.bake_uni.model_matrix * float4(vert_in.pos, 1.0f);

  v_out.world_position = world_position.xyz;
  v_out.uv = vert_in.uv;
  v_out.world_normal = vert_in.nor;
  v_out.geometric_normal = vert_in.geometric_normal;

  /* UV space is the clip space of the bake target. */
  float2 uv_local = vert_in.clip - srt.bake_uni.uv_offset;
  out_position = float4(uv_local * 2.0f - 1.0f, 0.0f, 1.0f);
}

[[fragment]]
void data_frag([[resource_table]] const Resources &srt,
               [[in]] const VertOut &v_out,
               [[out]] FragOut &frag_out)
{
  if (srt.bake_uni.pass_type == BAKE_PASS_POSITION) {
    frag_out.result = float4(v_out.world_position, 1.0f);
  }
  else {
    /* Match primitive_uv: blue marks a valid source attribute, including UV (0, 0). */
    frag_out.result = float4(v_out.uv, float(srt.bake_uni.has_source_uv), 1.0f);
  }
}

PipelineGraphic data(data_vert, data_frag);

struct Capture {
  [[sampler(0)]] sampler2DDepth capture_depth_tx;
  [[sampler(1)]] usampler2DArray capture_header_tx;
  [[sampler(2)]] sampler2D capture_radiance_tx;
  [[sampler(3)]] sampler2DArray capture_colors_tx;
  [[sampler(4)]] sampler2D capture_diffuse_tx;
  [[sampler(5)]] sampler2D capture_specular_tx;
  [[sampler(6)]] sampler2D capture_transmission_tx;
  [[storage(2, read)]] const int (&capture_owners)[];
  [[storage(3, read)]] const float4 (&capture_taps)[];
  [[push_constant]] const int capture_tap_count;
  [[push_constant]] const int capture_lobes;
  [[storage(0, read)]] const float4 (&capture_hits)[];
  [[storage(1, write)]] float4 (&capture_results)[];
  [[push_constant]] const float4x4 capture_matrix;
  [[push_constant]] const int capture_count;
  [[push_constant]] const int capture_object;
  [[push_constant]] const bool capture_oblique_view;
};

[[compute, local_size(64)]]
void transfer_hits([[resource_table]] Capture &srt, [[global_invocation_id]] const uint3 id)
{
  int i = int(id.x);
  if (i >= srt.capture_count) {
    return;
  }
  srt.capture_results[i] = float4(0.0f);
  float4 hit = srt.capture_matrix * srt.capture_hits[5 * i];
  if (hit.w <= 0.0f || any(greaterThanEqual(abs(hit.xyz), float3(hit.w)))) {
    return;
  }
  int2 extent = textureSize(srt.capture_depth_tx, 0);
  int2 pixel = int2((hit.xy / hit.w * 0.5f + 0.5f) * float2(extent));
  if (any(greaterThanEqual(pixel, extent)) || any(lessThan(pixel, int2(0)))) {
    return;
  }
  /* Compare against the source triangle at the sample center, not the UV hit's depth.
   * The latter would reject sloping surfaces or require a footprint-sized depth bias. */
  float4 a = srt.capture_matrix * float4(srt.capture_hits[5 * i + 1].xyz, 1.0f);
  float4 b = srt.capture_matrix * float4(srt.capture_hits[5 * i + 2].xyz, 1.0f);
  float4 c = srt.capture_matrix * float4(srt.capture_hits[5 * i + 3].xyz, 1.0f);
  if (min(a.w, min(b.w, c.w)) <= 0.0f) {
    return;
  }
  float3 p = a.xyz / a.w;
  float3 e = b.xyz / b.w - p;
  float3 f = c.xyz / c.w - p;
  float det = e.x * f.y - e.y * f.x;
  if (det == 0.0f) {
    return;
  }
  /* Hardware rasterizes with snapped subpixel vertex positions. Allow at most one
   * subpixel (four fractional bits) of depth variation along the projected plane,
   * in addition to the float conversion error. A flat plane needs no slope term. */
  float depth_tolerance = 8.0f * 1.192092896e-7f;
  if (srt.capture_oblique_view) {
    float2 depth_gradient = float2(e.z * f.y - f.z * e.y, f.z * e.x - e.z * f.x) /
                            (det * float2(extent));
    depth_tolerance += dot(abs(depth_gradient), float2(1.0f / 16.0f));
  }
  /* One texel covers `size` squared capture pixels. Average the radiance over that area: the
   * texel is the integral of the surface it covers, so reading a single pixel aliases the high
   * frequency content of the render (reflections, edges) it has to match. */
  int size = max(int(srt.capture_hits[5 * i + 4].x + 0.5f), 1);
  int2 film_extent = textureSize(srt.capture_radiance_tx, 0);
  float2 center = srt.capture_hits[5 * i + 4].yz;
  int2 origin = int2(floor(center - 0.5f * float(size) + 0.5f));
  /* Film has already divided each light by its filtered color. Reapply the receiver's
   * UV color, not the color of the screen pixel. Screen rays and probe fallback remain
   * those resolved by EEVEE in this view. Emission is not modulated by a BSDF. */
  int width = textureSize(srt.capture_colors_tx, 0).x;
  int index = int(floatBitsToUint(srt.capture_hits[5 * i + 4].w));
  int2 uv = int2(index % width, index / width);
  float3 diffuse = float3(0.0f), glossy = float3(0.0f), transmission = float3(0.0f);
  float3 emission = float3(0.0f);
  if (srt.capture_lobes != 0) {
    float weight = 0.0f;
    int2 uv_extent = textureSize(srt.capture_colors_tx, 0).xy;
    for (int j = 0; j < srt.capture_tap_count; j++) {
      float4 tap = srt.capture_taps[j];
      int2 coord = uv + int2(tap.xy);
      if (any(lessThan(coord, int2(0))) || any(greaterThanEqual(coord, uv_extent))) {
        continue;
      }
      if (srt.capture_owners[coord.y * width + coord.x] != srt.capture_owners[index]) {
        continue;
      }
      if ((srt.capture_lobes & BAKE_DIRECT_DIFFUSE) != 0) {
        diffuse += tap.z * texelFetch(srt.capture_colors_tx, int3(coord, 0), 0).rgb;
      }
      if ((srt.capture_lobes & BAKE_DIRECT_GLOSSY) != 0) {
        glossy += tap.z * texelFetch(srt.capture_colors_tx, int3(coord, 1), 0).rgb;
      }
      if ((srt.capture_lobes & BAKE_DIRECT_TRANSMISSION) != 0) {
        transmission += tap.z * texelFetch(srt.capture_colors_tx, int3(coord, 2), 0).rgb;
      }
      if ((srt.capture_lobes & BAKE_COMBINED_EMISSION) != 0) {
        emission += tap.z * texelFetch(srt.capture_colors_tx, int3(coord, 3), 0).rgb;
      }
      weight += tap.z;
    }
    if (weight > 0.0f) {
      diffuse /= weight;
      glossy /= weight;
      transmission /= weight;
      emission /= weight;
    }
  }
  bool source_visible = false;
  float3 sum = float3(0.0f);
  int count = 0;
  for (int y = 0; y < size; y++) {
    for (int x = 0; x < size; x++) {
      int2 film_pixel = origin + int2(x, y);
      if (any(greaterThanEqual(film_pixel, film_extent)) || any(lessThan(film_pixel, int2(0)))) {
        continue;
      }
      int2 q = film_pixel + (extent - film_extent) / 2;
      if (any(greaterThanEqual(q, extent)) || any(lessThan(q, int2(0)))) {
        continue;
      }
      if (texelFetch(srt.capture_header_tx, int3(q, 0), 0).x == 0u ||
          texelFetch(srt.capture_header_tx, int3(q, 1), 0).x != uint(srt.capture_object))
      {
        continue;
      }
      float2 d = (float2(q) + 0.5f) * 2.0f / float2(extent) - 1.0f - p.xy;
      float u = (d.x * f.y - d.y * f.x) / det;
      float v = (e.x * d.y - e.y * d.x) / det;
      float depth = reverse_z::read(texelFetch(srt.capture_depth_tx, q, 0).x);
      float expected = (p.z + u * e.z + v * f.z) * 0.5f + 0.5f;
      if (!(depth < 1.0f && abs(depth - expected) <= depth_tolerance)) {
        continue;
      }
      /* Require a sample of the requested triangle, but integrate the whole coplanar
       * footprint. Clipping the filter at each internal diagonal biases screen hits. */
      uint corner = texelFetch(srt.capture_header_tx, int3(q, 2), 0).x;
      bool same_triangle = corner == floatBitsToUint(srt.capture_hits[5 * i + 1].w) ||
                           corner == floatBitsToUint(srt.capture_hits[5 * i + 2].w) ||
                           corner == floatBitsToUint(srt.capture_hits[5 * i + 3].w);
      /* Planar AO quads use the face corner range instead of a single triangle. */
      if (srt.capture_hits[5 * i + 3].w == -1.0f) {
        if (corner < floatBitsToUint(srt.capture_hits[5 * i + 1].w) ||
            corner > floatBitsToUint(srt.capture_hits[5 * i + 2].w))
        {
          continue;
        }
        source_visible = true;
      }
      else if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f) {
        if (!same_triangle) {
          continue;
        }
        source_visible = true;
      }
      if (srt.capture_lobes == 0) {
        sum += texelFetch(srt.capture_radiance_tx, film_pixel, 0).rgb;
      }
      else {
        if ((srt.capture_lobes & BAKE_DIRECT_DIFFUSE) != 0) {
          sum += diffuse * texelFetch(srt.capture_diffuse_tx, film_pixel, 0).rgb;
        }
        if ((srt.capture_lobes & BAKE_DIRECT_GLOSSY) != 0) {
          sum += glossy * texelFetch(srt.capture_specular_tx, film_pixel, 0).rgb;
        }
        if ((srt.capture_lobes & BAKE_DIRECT_TRANSMISSION) != 0) {
          sum += transmission * texelFetch(srt.capture_transmission_tx, film_pixel, 0).rgb;
        }
        sum += emission;
      }
      count++;
    }
  }
  if (source_visible && count > 0) {
    srt.capture_results[i] = float4(sum / float(count), 1.0f);
  }
}

PipelineCompute transfer(transfer_hits);

struct Visibility {
  [[storage(0, read)]] const float4 (&visibility_tree)[];
  [[storage(1, read)]] const float4 (&visibility_hits)[];
  [[storage(2, write)]] float4 (&visibility_output)[];
  [[push_constant]] const int visibility_count;
  [[push_constant]] const int visibility_samples;
  [[push_constant]] const int visibility_size;
  [[push_constant]] const float visibility_radius;
};

/* Shared with the specular bake tracer: same packed tree, same traversal order. */
bool visibility_blocked(const Visibility &srt, float3 origin, float3 direction)
{
  return bvh_occluded(srt.visibility_tree,
                      0,
                      srt.visibility_size,
                      origin,
                      direction,
                      srt.visibility_radius);
}

[[compute, local_size(64)]]
void visibility_trace([[resource_table]] Visibility &srt, [[global_invocation_id]] const uint3 id)
{
  int i = int(id.x);
  if (i >= srt.visibility_count) {
    return;
  }
  float4 hit = srt.visibility_hits[2 * i];
  float4 n = srt.visibility_hits[2 * i + 1];
  float3 axis = abs(n.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
  float3 tangent = normalize(cross(n.xyz, axis));
  float3 bitangent = cross(n.xyz, tangent);
  int visible = 0;
  for (int j = 0; j < srt.visibility_samples; j++) {
    float r2 = (float(j) + n.w) / float(srt.visibility_samples);
    float azimuth = float(j) * 2.39996323f + hit.w;
    float3 dir = tangent * (sqrt(r2) * cos(azimuth)) + bitangent * (sqrt(r2) * sin(azimuth)) +
                 n.xyz * sqrt(max(0.0f, 1.0f - r2));
    if (!visibility_blocked(srt, hit.xyz, dir)) {
      visible++;
    }
  }
  srt.visibility_output[i] = float4(float(visible) / float(srt.visibility_samples),
                                    visibility_blocked(srt, hit.xyz, n.xyz) ? 0.0f : 1.0f,
                                    0.0f,
                                    0.0f);
}

PipelineCompute visibility(visibility_trace);


/* -------------------------------------------------------------------- */
/** \name Curvature pass
 * Geometric curvature measured against the packed object BVH. For every shading point a set of
 * tangent-plane probes locates the closest surface point. The normal difference across the
 * tangential displacement gives the signed mean curvature: convex positive, concave negative.
 * The result is independent of UV layout, mesh tessellation, camera and lighting. */
struct CurvatureResources {
  [[uniform(0)]] const CurvatureUniform &curv_uni;
  [[storage(0, read)]] const float4 (&curv_tree)[];
};

struct CurvatureVertOut {
  [[smooth]] float3 world_position;
  [[smooth]] float3 world_normal;
  [[flat]] float3 geometric_normal;
};

[[vertex]]
void curvature_vert([[resource_table]] const CurvatureResources &srt,
                    [[in]] const VertIn &vert_in,
                    [[out]] CurvatureVertOut &v_out,
                    [[position]] float4 &out_position)
{
  float4 world_position = srt.curv_uni.model_matrix * float4(vert_in.pos, 1.0f);
  v_out.world_position = world_position.xyz;
  v_out.world_normal = vert_in.nor;
  v_out.geometric_normal = vert_in.geometric_normal;

  float2 uv_local = vert_in.clip - srt.curv_uni.params0.xy;
  out_position = float4(uv_local * 2.0f - 1.0f, 0.0f, 1.0f);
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

[[force_inline]] float curvature_scale(const float4 (&tree)[],
                                       int tree_size,
                                       float3 p,
                                       float3 n,
                                       float3 tangent,
                                       float3 bitangent,
                                       float radius,
                                       int samples,
                                       bool smooth_normals)
{
  if (tree_size <= 0 || radius <= 0.0f || samples <= 0) {
    return 0.0f;
  }
  float sum = 0.0f;
  int valid = 0;
  float inv_n = 1.0f / float(samples);
  for (int i = 0; i < samples; i++) {
    float fi = float(i);
    float r = sqrt((fi + 0.5f) * inv_n);
    float dist = radius * (0.35f + 0.65f * r);
    float ang = fi * 2.39996323f;
    float3 t = tangent * cos(ang) + bitangent * sin(ang);
    float3 probe = p + t * dist;
    CurvatureClosest c = curvature_bvh_closest(tree, tree_size, probe, dist * 1.25f);
    if (c.hit) {
      float3 sample_normal = smooth_normals ? c.normal : c.face_normal;
      float dn = dot(sample_normal - n, t);
      /* Directional derivative of the normal along the tangent probe direction. Averaged
       * uniformly over the tangent directions this is the signed mean curvature. */
      sum += dn / dist;
      valid += 1;
    }
  }
  return valid > 0 ? sum / float(valid) : 0.0f;
}

[[fragment]]
void curvature_frag([[resource_table]] const CurvatureResources &srt,
                    [[in]] const CurvatureVertOut &v_out,
                    [[out]] FragOut &frag_out)
{
  const CurvatureUniform &uni = srt.curv_uni;
  int tree_size = int(uni.params3.w);
  float3 n_geom = v_out.geometric_normal;
  float3 n_smooth = v_out.world_normal;
  if (dot(n_geom, n_geom) < 1e-12f) {
    n_geom = n_smooth;
  }
  if (dot(n_geom, n_geom) < 1e-12f) {
    n_geom = float3(0.0f, 0.0f, 1.0f);
  }
  n_geom = normalize(n_geom);
  const bool use_smooth = uni.params4.w > 0.5f && dot(n_smooth, n_smooth) > 1e-12f;
  float3 n = use_smooth ? normalize(n_smooth) : n_geom;
  float3 axis = abs(n.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 tangent = normalize(cross(n, axis));
  float3 bitangent = cross(n, tangent);

  int samples = int(uni.params0.w);
  float kappa = 0.0f;
  float ref_radius = uni.params1.x;
  if (uni.params2.w > 0.5f) {
    float rf = uni.params3.x;
    float rm = uni.params3.y;
    float rl = uni.params3.z;
    float wf = max(uni.params4.x, 0.0f);
    float wm = max(uni.params4.y, 0.0f);
    float wl = max(uni.params4.z, 0.0f);
    float wsum = wf + wm + wl;
    float kf = 0.0f;
    if (wf > 0.0f) {
      float vf = curvature_scale(
          srt.curv_tree, tree_size, v_out.world_position, n, tangent, bitangent, rf, samples, use_smooth);
      kf = vf;
    }
    float km = 0.0f;
    if (wm > 0.0f) {
      float vm = curvature_scale(
          srt.curv_tree, tree_size, v_out.world_position, n, tangent, bitangent, rm, samples, use_smooth);
      km = vm;
    }
    float kl = 0.0f;
    if (wl > 0.0f) {
      float vl = curvature_scale(
          srt.curv_tree, tree_size, v_out.world_position, n, tangent, bitangent, rl, samples, use_smooth);
      kl = vl;
    }
    kappa = (wf * kf + wm * km + wl * kl) / max(wsum, 1e-6f);
    ref_radius = rm;
  }
  else {
    float v = curvature_scale(srt.curv_tree,
                              tree_size,
                              v_out.world_position,
                              n,
                              tangent,
                              bitangent,
                              uni.params1.x,
                              samples,
                              use_smooth);
    kappa = v;
  }

  float k = kappa * ref_radius;
  if (!(k == k)) {
    k = 0.0f;
  }
  float s = sign(k) * sqrt(min(abs(k), 1.0f));
  if (s > 0.0f) {
    s *= uni.params2.x;
  }
  else {
    s *= uni.params2.y;
  }
  s *= uni.params1.y;
  s = clamp(s, -1.0f, 1.0f);
  float contrast = max(uni.params1.z, 0.05f);
  s = sign(s) * pow(abs(s), contrast);

  int mode = int(uni.params0.z);
  float value = 0.5f + 0.5f * s;
  if (mode == BAKE_CURVATURE_CONVEX) {
    value = max(s, 0.0f);
  }
  else if (mode == BAKE_CURVATURE_CONCAVE) {
    value = max(-s, 0.0f);
  }
  value += uni.params1.w;
  if (uni.params2.z > 0.5f) {
    value = 1.0f - value;
  }
  value = clamp(value, 0.0f, 1.0f);
  if (!(value == value)) {
    value = 0.5f;
  }
  frag_out.result = float4(value, value, value, 1.0f);
}

PipelineGraphic curvature(curvature_vert, curvature_frag);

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

[[fragment]]
void thickness_frag([[resource_table]] const CurvatureResources &srt,
                    [[in]] const CurvatureVertOut &v_out,
                    [[out]] FragOut &frag_out)
{
  const CurvatureUniform &uni = srt.curv_uni;
  int samples = int(uni.params0.w);
  float3 face = safe_normalize(v_out.geometric_normal);
  float3 n = safe_normalize(v_out.world_normal);
  if (uni.params1.w < 0.5f || dot(n, face) < 0.5f) {
    n = face;
  }
  float3 axis = abs(n.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 tangent = safe_normalize(cross(n, axis));
  float3 bitangent = cross(n, tangent);
  float total = 0.0f;
  float accepted = 0.0f;
  for (int i = 0; i < samples; i++) {
    /* Equal area spiral on the projected cone disk: cosine density in solid angle. */
    float r2 = uni.params1.z * (float(i) + 0.5f) / float(samples);
    float phi = float(i) * 2.39996323f;
    float3 dir = sqrt(r2) * (cos(phi) * tangent + sin(phi) * bitangent) - sqrt(1.0f - r2) * n;
    if (dot(dir, face) >= 0.0f) {
      continue;
    }
    /* The originating triangle is an entry, so no offset that can jump a thin wall. */
    float d = thickness_exit(srt.curv_tree,
                             int(uni.params0.z),
                             v_out.world_position,
                             dir,
                             uni.params1.x,
                             uni.params1.y);
    total += d / uni.params1.y;
    accepted += 1.0f;
  }
  float value = accepted > 0.0f ? clamp(total / accepted, 0.0f, 1.0f) : 1.0f;
  if (uni.params2.x > 0.5f) {
    value = 1.0f - value;
  }
  frag_out.result = float4(value, value, value, 1.0f);
}

PipelineGraphic thickness(curvature_vert, thickness_frag);

}  // namespace eevee::bake
