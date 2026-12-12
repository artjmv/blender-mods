/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Native EEVEE bake: rasterize the evaluated mesh in UV space.
 *
 * Each corner triangle of the mesh is emitted as a triangle whose clip space position is its UV
 * coordinate inside the current bake image, so that the rasterizer writes one value per texel of
 * the bake target. Doing it on the GPU gives free anti-aliasing by rendering at a higher
 * resolution and filtering down (see `scene.r.bake.eevee_aa_samples`).
 */

#pragma once

#include "eevee_bake_shared.hh"

namespace eevee::bake {

struct VertIn {
  /** Object space position. */
  [[attribute(0)]] float3 pos;
  /** Object space normal. */
  [[attribute(1)]] float3 nor;
  /** Bake UV, in the [0..1] range of the whole UDIM grid. */
  [[attribute(2)]] float2 uv;
};

struct VertOut {
  [[smooth]] float3 world_normal;
  [[smooth]] float3 world_position;
  [[smooth]] float2 uv;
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
  v_out.world_normal = (srt.bake_uni.normal_matrix * float4(vert_in.nor, 0.0f)).xyz;
  v_out.uv = vert_in.uv;

  /* UV space is the clip space of the bake target. */
  float2 uv_local = vert_in.uv - srt.bake_uni.uv_offset;
  out_position = float4(uv_local * 2.0f - 1.0f, 0.0f, 1.0f);
}

[[fragment]]
void data_frag([[resource_table]] const Resources &srt,
               [[in]] const VertOut &v_out,
               [[out]] FragOut &frag_out)
{
  if (srt.bake_uni.pass_type == BAKE_PASS_NORMAL) {
    /* World space normal, without bias. The bake operator takes care of the space conversion and
     * of the [-1..1] to [0..1] remapping. */
    frag_out.result = float4(normalize(v_out.world_normal), 1.0f);
  }
  else if (srt.bake_uni.pass_type == BAKE_PASS_POSITION) {
    frag_out.result = float4(v_out.world_position, 1.0f);
  }
  else {
    /* BAKE_PASS_UV: absolute UV, as Cycles does. */
    frag_out.result = float4(v_out.uv, 0.0f, 1.0f);
  }
}

PipelineGraphic data(data_vert, data_frag);

}  // namespace eevee::bake
