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

#include "eevee_bake_shared.hh"
#include "eevee_defines.hh"
#include "gpu_shader_math_matrix_construct.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"
#include "gpu_shader_sampling.bsl.hh"

namespace eevee::bake {

struct VertIn {
  /** Object space position. */
  [[attribute(0)]] float3 pos;
  /** Bake UV, in the [0..1] range of the whole UDIM grid. */
  [[attribute(1)]] float2 uv;
  [[attribute(2)]] float3 nor;
  /** Rasterized texel, in the [0..1] range of the whole UDIM grid. It is the shading UV unless
   * baking selected to active, where the shaded surface is the source mesh while the rasterized
   * layout is the one of the bake target. */
  [[attribute(3)]] float2 clip;
};

struct VertOut {
  [[smooth]] float3 world_position;
  [[smooth]] float2 uv;
  [[smooth]] float3 world_normal;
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
    /* BAKE_PASS_UV: absolute UV, as Cycles does. */
    frag_out.result = float4(v_out.uv, 0.0f, 1.0f);
  }
}

PipelineGraphic data(data_vert, data_frag);

struct AOResources {
  [[storage(0, read)]] const BakeAONode (&ao_nodes)[];
  [[storage(1, read)]] const float4 (&ao_noise)[];

  bool occluded(float3 P, float3 D, float max_distance, int count) const
  {
    float3 inv = 1.0f / mix(D, float3(1e-20f), lessThan(abs(D), float3(1e-20f)));
    int i = 0;
    while (i < count) {
      BakeAONode node = ao_nodes[i];
      if (node.escape != 0) {
        float3 a = (float3(node.origin) - P) * inv;
        float3 b = (node.edge_or_max.xyz - P) * inv;
        float near_t = max(0.0f, reduce_max(min(a, b)));
        float far_t = min(max_distance, reduce_min(max(a, b)));
        i = (near_t <= far_t) ? i + 1 : node.escape;
        continue;
      }
      i++;
      /* Two-sided ray-triangle intersection. Stop at the first blocker. */
      float3 p = cross(D, node.edge.xyz);
      float det = dot(node.edge_or_max.xyz, p);
      if (det == 0.0f) {
        continue;
      }
      float3 delta = P - float3(node.origin);
      float3 q = cross(delta, node.edge_or_max.xyz);
      float u = dot(delta, p) / det;
      float v = dot(D, q) / det;
      float t = dot(node.edge.xyz, q) / det;
      if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t > 0.0f && t < max_distance) {
        return true;
      }
    }
    return false;
  }
};

[[fragment]]
void ao_frag([[resource_table]] const Resources &srt,
             [[resource_table]] const AOResources &scene,
             [[in]] const VertOut &v_out,
             [[frag_coord]] const float4 frag_co,
             [[out]] FragOut &frag_out)
{
  float3 N = normalize(v_out.world_normal);
  float3 P = v_out.world_position;
  float3 Ng = normalize(cross(gpu_dfdx(P), gpu_dfdy(P)));
  Ng = dot(Ng, N) < 0.0f ? -Ng : Ng;
  P += Ng * max(1e-6f, reduce_max(abs(P)) * 1e-6f);
  float3x3 basis = from_up_axis(N);
  int samples = srt.bake_uni.ao_samples;
  /* Share one low-discrepancy sequence across the entire output texel, even when each
   * subpixel only receives one ray. Rotate it with EEVEE's blue noise at output resolution. */
  int axis = srt.bake_uni.ao_grid_size;
  int grid = axis * axis;
  int2 pixel = int2(frag_co.xy) / axis;
  int2 sub = int2(frag_co.xy) - pixel * axis;
  int2 coord = pixel % int2(UTIL_TEX_SIZE);
  float4 noise = scene.ao_noise[coord.y * UTIL_TEX_SIZE + coord.x];
  int offset = sub.y * axis + sub.x + int(noise.z * float(grid));
  int visible = 0;
  for (int i = 0; i < samples; i++) {
    /* Cycle the assignment to avoid locking each subpixel to one azimuth. */
    int index = i * grid + (offset + i) % grid;
    float2 xi = random::hammersley_2d(index, samples * grid);
    xi.x += (noise.x + 0.5f / 256.0f) / float(samples * grid);
    xi.y = fract(xi.y + noise.y);
    float3 D = basis * sample_cos_hemisphere(xi);
    if (dot(D, Ng) > 0.0f &&
        !scene.occluded(P, D, srt.bake_uni.ao_distance, srt.bake_uni.ao_node_count))
    {
      visible++;
    }
  }
  frag_out.result = float4(float3(float(visible) / float(samples)), 1.0f);
}

PipelineGraphic ao(data_vert, ao_frag);

}  // namespace eevee::bake
