/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_bake_shared.hh"
#include "eevee_forward_lib.bsl.hh"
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
  [[sampler(VOLUME_PROBE_TEX_SLOT)]] sampler2DArray bake_irradiance_tx;
  [[push_constant]] float4 bake_world_coord;
  [[push_constant]] int bake_sample_scale;
  [[push_constant]] int bake_shadow_samples;
  [[push_constant]] int bake_channel;
  [[push_constant]] int bake_contributions;
};

struct SurfaceBakeMaterialFragOut {
  [[frag_color(0)]] float4 color;
};

[[fragment]]
void surf_bake_material([[resource_table]] KernelGlobals &kg,
                        [[resource_table]] const PipelineConstants &pipe,
                        [[resource_table]] const Uniform &uni,
                        [[resource_table]] const BakeMaterial &bake,
                        [[resource_table]] const UtilityTexture &util_tx,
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
    case BAKE_MATERIAL_SHADOW:
      if (pipe.is_bake_direct) [[static_branch]] {
        const Thickness thickness = Thickness::from(
            nodetree_thickness(kg, sd), ThicknessMode(kg.nt.node_tree.thickness_mode));
        const uint resource_id = draw::ID{interp.resource_id_raw}.resource_id<1>();
        float visibility = 0.0f;
        for (int sample_id = 0; sample_id < bake.bake_shadow_samples; sample_id++) {
          /* Shift only the blue-noise lookup. The receiver stays at its exact UV position. */
          float2 noise_co = frag_co.xy + float2(17.0f, 29.0f) * float(sample_id);
          light::EvalCtx<false> ctx;
          forward_direct_light_eval(kg, sd, resource_id, thickness, noise_co, sd.N, 0.0f, ctx);
          /* Match the deferred Shadow pass: ratio of lighting before material color. */
          float3 shadowed = float3(0.0f);
          float3 unshadowed = float3(0.0f);
          for (uint i = 0u; i < 3; i++) [[unroll]] {
            if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
              if (sd.closure_get_resolved(pipe, uchar(i), 1.0f).weight() > CLOSURE_WEIGHT_CUTOFF) {
                shadowed += ctx.stack.cl[i].light_shadowed;
                unshadowed += ctx.stack.cl[i].light_unshadowed;
              }
            }
          }
          visibility += average(shadowed * safe_rcp(unshadowed));
        }
        value = float3(visibility / float(bake.bake_shadow_samples));
      }
      break;
    case BAKE_MATERIAL_COMBINED:
      if (pipe.is_bake_direct) [[static_branch]] {
        const int contributions = bake.bake_contributions;
        if ((contributions & BAKE_COMBINED_EMISSION) != 0) {
          value = sd.emission;
        }
        const Thickness thickness = Thickness::from(
            nodetree_thickness(kg, sd), ThicknessMode(kg.nt.node_tree.thickness_mode));
        light::EvalCtx<false> ctx;
        const uint resource_id = draw::ID{interp.resource_id_raw}.resource_id<1>();
        forward_direct_light_eval(kg, sd, resource_id, thickness, frag_co.xy, sd.N, 0.0f, ctx);
        for (uint i = 0u; i < 3; i++) [[unroll]] {
          if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
            ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
            int contribution = BAKE_DIRECT_GLOSSY;
            if (closure_has_transmission(cl.type)) {
              contribution = BAKE_DIRECT_TRANSMISSION;
            }
            else if (cl.type == CLOSURE_BSDF_DIFFUSE_ID ||
                     cl.type == CLOSURE_BSDF_OREN_NAYAR_ID || cl.type == CLOSURE_BSSRDF_BURLEY_ID) {
              contribution = BAKE_DIRECT_DIFFUSE;
            }
            if ((contributions & contribution) != 0 && cl.weight() > CLOSURE_WEIGHT_CUTOFF) {
              if ((contributions & BAKE_DIRECT_LIGHTING) != 0) {
                value += cl.color * ctx.stack.cl[i].light_shadowed;
              }
              if ((contributions & BAKE_INDIRECT_LIGHTING) != 0 &&
                  contribution != BAKE_DIRECT_DIFFUSE)
              {
                /* Match the forward shader's dominant reflection or refraction direction. */
                LightProbeRay ray = bxdf_lightprobe_ray(
                    util_tx, BsdfClosure::make(cl), sd.P, sd.N, thickness);
                float lod = lightprobe::sphere::roughness_to_lod(ray.perceptual_roughness);
                SphereProbeUvArea area;
                area.offset = bake.bake_world_coord.xy;
                area.scale = bake.bake_world_coord.z;
                area.layer = bake.bake_world_coord.w;
                int2 pixel = int2(frag_co.xy) / bake.bake_sample_scale;
                int side = (contribution == BAKE_DIRECT_TRANSMISSION) ? 1 : 0;
                float open = texelFetch(bake.bake_irradiance_tx, int3(pixel, side), 0).w;
                float total = texelFetch(bake.bake_irradiance_tx, int3(pixel, 2), 0).w;
                float visibility = (total > 0.0f) ? saturate(open / total) : 1.0f;
                float3 world = kg.bake_spheres.sample_probe(ray.dominant_direction, lod, area).rgb;
                value += cl.color * world * visibility;
              }
            }
          }
        }
      }
      else {
        if ((bake.bake_contributions & BAKE_COMBINED_EMISSION) != 0) {
          value = sd.emission;
        }
      }
      if ((bake.bake_contributions & BAKE_INDIRECT_LIGHTING) != 0 &&
          (bake.bake_contributions & BAKE_DIRECT_DIFFUSE) != 0)
      {
        int2 pixel = int2(frag_co.xy) / bake.bake_sample_scale;
        const float3 N = dot(sd.bake_normal, sd.bake_normal) > 0.0f ? normalize(sd.bake_normal) :
                                                                    float3(sd.N);
        float3 incoming;
        for (int c = 0; c < 3; c++) [[unroll]] {
          float3 moment = texelFetch(bake.bake_irradiance_tx, int3(pixel, c), 0).xyz;
          incoming[c] = max(0.0f, dot(moment, N));
        }
        value += sd.bake_diffuse * incoming;
      }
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
