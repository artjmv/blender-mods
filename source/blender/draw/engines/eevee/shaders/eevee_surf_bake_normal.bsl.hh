/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_nodetree_frag_lib.bsl.hh"
#include "eevee_surf_common.bsl.hh"
#include "eevee_utility_tx.bsl.hh"

float4 closure_to_rgba_bake_normal(KernelGlobals &kg, ShadingData &sd, Closure /*cl*/)
{
  /* There is no lighting evaluation during texture baking. */
  closure_weights_reset(kg, sd, 0.0f);
  return float4(0.0f);
}

namespace eevee {

struct SurfaceBakeNormalFragOut {
  [[frag_color(0)]] float4 normal;
};

[[fragment]]
void surf_bake_normal([[resource_table]] KernelGlobals &kg,
                      [[resource_table]] const PipelineConstants &pipe,
                      [[resource_table]] const Uniform &uni,
                      [[resource_table]] const UtilityTexture & /*util_tx*/,
                      [[resource_table]] const draw::View &views,
                      [[in]] const VertOutCommon &interp,
                      [[bary_coord]] [[condition(use_barycentric)]] const float3 bary_co,
                      [[frag_coord]] const float4 frag_co,
                      [[out]] SurfaceBakeNormalFragOut &frag_out)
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
  float3 N = sd.bake_normal;
  N = dot(N, N) > 0.0f ? normalize(N) : float3(sd.N);
  /* The common bake pipeline converts world normals to the requested space. */
  frag_out.normal = float4(N, 1.0f);
}

}  // namespace eevee
