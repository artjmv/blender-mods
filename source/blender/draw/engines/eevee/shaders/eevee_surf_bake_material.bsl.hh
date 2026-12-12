/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_bake_shared.hh"
#include "eevee_nodetree_frag_lib.bsl.hh"
#include "eevee_surf_common.bsl.hh"
#include "eevee_utility_tx.bsl.hh"

float4 closure_to_rgba_bake_material(KernelGlobals &kg, ShadingData &sd, Closure /*cl*/)
{
  /* There is no lighting evaluation during texture baking. */
  closure_weights_reset(kg, sd, 0.0f);
  return float4(0.0f);
}

namespace eevee {

struct BakeMaterial {
  [[push_constant]] int bake_channel;
};

struct SurfaceBakeMaterialFragOut {
  [[frag_color(0)]] float4 color;
};

[[fragment]]
void surf_bake_material([[resource_table]] KernelGlobals &kg,
                        [[resource_table]] const PipelineConstants &pipe,
                        [[resource_table]] const Uniform &uni,
                        [[resource_table]] const BakeMaterial &bake,
                        [[resource_table]] const UtilityTexture & /*util_tx*/,
                        [[resource_table]] const draw::View &views,
                        [[in]] const VertOutCommon &interp,
                        [[bary_coord]] [[condition(use_barycentric)]] const float3 bary_co,
                        [[frag_coord]] const float4 frag_co,
                        [[out]] SurfaceBakeMaterialFragOut &frag_out)
{
  /* UV winding can be mirrored independently of the mesh winding. */
  ShadingData sd = init_globals(pipe, uni, interp, views.get(0), true, frag_co);
  if (dot(sd.Ng, sd.N) < 0.0f) {
    sd.Ng = -sd.Ng;
  }
  float3 barycentric_co = float3(0.0f);
  if (pipe.use_barycentric) [[static_branch]] {
    barycentric_co = bary_co;
  }
  init_globals_mesh(interp, sd, barycentric_co);
  nodetree_surface(kg, sd, 0.0f);
  float3 value = float3(0.0f);
  switch (bake.bake_channel) {
    case BAKE_MATERIAL_NORMAL: {
      const float3 N = sd.bake_normal;
      /* The common bake pipeline converts world normals to the requested space. */
      value = dot(N, N) > 0.0f ? normalize(N) : float3(sd.N);
      break;
    }
    case BAKE_MATERIAL_ROUGHNESS:
      value = float3(sd.bake_roughness_weight > 0.0f ?
                         sd.bake_roughness / sd.bake_roughness_weight : 1.0f);
      break;
    case BAKE_MATERIAL_EMISSION:
      value = sd.emission;
      break;
    case BAKE_MATERIAL_DIFFUSE:
      value = sd.bake_diffuse;
      break;
    case BAKE_MATERIAL_GLOSSY:
      value = sd.bake_glossy;
      break;
    case BAKE_MATERIAL_TRANSMISSION:
      value = sd.bake_transmission;
      break;
  }
  frag_out.color = float4(value, 1.0f);
}

}  // namespace eevee
