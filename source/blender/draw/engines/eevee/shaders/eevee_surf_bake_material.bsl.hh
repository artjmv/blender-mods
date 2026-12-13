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

int bake_contribution(ClosureUndetermined cl)
{
  if (closure_has_transmission(cl.type)) {
    return BAKE_DIRECT_TRANSMISSION;
  }
  if (cl.type == CLOSURE_BSDF_DIFFUSE_ID || cl.type == CLOSURE_BSDF_OREN_NAYAR_ID ||
      cl.type == CLOSURE_BSSRDF_BURLEY_ID)
  {
    return BAKE_DIRECT_DIFFUSE;
  }
  return BAKE_DIRECT_GLOSSY;
}

struct SurfaceBakeMaterialFragOut {
  [[frag_color(0)]] float4 color;
};

/* Match Cycles init_from_bake: keep grazing rays above the smooth normal and blend
 * back-facing texels toward Above Surface, without crossing the geometric normal. */
float3 bake_view_direction(const ShadingData &sd, const ViewMatrices view)
{
  float3 V = view.is_perspective() ? safe_normalize(view.position() - sd.P) : view.forward();
  const float NV = dot(sd.N, V);
  if (NV <= 0.2f) {
    V = normalize(V + sd.N * (0.2f - NV));
  }
  if (NV <= 0.0f) {
    V = normalize(mix(V, float3(sd.N), saturate(-NV)));
  }
  const float NgV = dot(sd.Ng, V);
  if (NgV <= 1e-5f) {
    V = normalize(V + sd.Ng * (1e-5f - NgV));
  }
  return V;
}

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
  const float3 V = (bake.bake_contributions & BAKE_VIEW_CAMERA) != 0 ?
                       bake_view_direction(sd, views.get(0)) : float3(sd.N);
  sd.bake_view = V;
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
    case BAKE_MATERIAL_COMBINED: {
      const bool shadow = bake.bake_channel == BAKE_MATERIAL_SHADOW;
      const int colors = bake.bake_contributions >> BAKE_COLOR_SHIFT;
      const int indirect = bake.bake_contributions >> BAKE_INDIRECT_SHIFT;
      float3 reference = float3(0.0f);
      if (pipe.is_bake_direct) [[static_branch]] {
        const int contributions = bake.bake_contributions;
        if (!shadow && (contributions & BAKE_COMBINED_EMISSION) != 0) {
          value = sd.emission;
        }
        const Thickness thickness = Thickness::from(
            nodetree_thickness(kg, sd), ThicknessMode(kg.nt.node_tree.thickness_mode));
        const uint resource_id = draw::ID{interp.resource_id_raw}.resource_id<1>();
        if ((contributions & BAKE_DIRECT_LIGHTING) != 0) {
          const int samples = shadow ? bake.bake_shadow_samples : 1;
          for (int sample_id = 0; sample_id < samples; sample_id++) {
            /* Vary blue noise without moving the UV receiver. */
            float2 noise_co = frag_co.xy + float2(17.0f, 29.0f) * float(sample_id);
            light::EvalCtx<false> ctx;
            forward_direct_light_eval(kg, sd, resource_id, thickness, noise_co, V, 0.0f, ctx);
            for (uint i = 0u; i < 3; i++) [[unroll]] {
              if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
                ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
                int lobe = bake_contribution(cl);
                if ((contributions & lobe) != 0 && cl.weight() > CLOSURE_WEIGHT_CUTOFF) {
                  bool albedo = (colors & lobe) != 0;
                  float3 weight = (albedo ? cl.color : float3(1.0f)) / float(samples);
                  const bool unshadowed = (contributions & BAKE_UNSHADOWED) != 0;
                  value += weight * (unshadowed ? ctx.stack.cl[i].light_unshadowed :
                                                 ctx.stack.cl[i].light_shadowed);
                  if (shadow) {
                    reference += weight * ctx.stack.cl[i].light_unshadowed;
                  }
                }
              }
            }
          }
        }
        for (uint i = 0u; i < 3; i++) [[unroll]] {
          if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
            ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
            int contribution = bake_contribution(cl);
            if ((contributions & BAKE_SURFEL_LIGHTING) != 0 &&
                ((contributions | indirect) & contribution) != 0 &&
                contribution != BAKE_DIRECT_DIFFUSE && cl.weight() > CLOSURE_WEIGHT_CUTOFF)
            {
              int2 pixel = int2(frag_co.xy) / bake.bake_sample_scale;
              bool transmit = contribution == BAKE_DIRECT_TRANSMISSION;
              int layer = transmit ? BAKE_REFRACTION_LAYER : BAKE_REFLECTION_LAYER;
              /* Surfel hits and visibility still approximate a normal-axis lobe. The
               * World lookup itself follows the view-dependent EEVEE closure ray. */
              float total = texelFetch(bake.bake_irradiance_tx, int3(pixel, 2), 0).w;
              float3 light = float3(0.0f);
              if (total > 0.0f) {
                light = texelFetch(bake.bake_irradiance_tx, int3(pixel, layer), 0).rgb / total;
              }
              float3 weight = (colors & contribution) != 0 ? cl.color : float3(1.0f);
              if ((contributions & BAKE_WORLD_LIGHTING) != 0 && (contributions & contribution) != 0) {
                /* The first hit is the world, even though it is sampled from a probe. */
                LightProbeRay ray = bxdf_lightprobe_ray(
                    util_tx, BsdfClosure::make(cl), sd.P, V, thickness);
                float lod = lightprobe::sphere::roughness_to_lod(ray.perceptual_roughness);
                SphereProbeUvArea area;
                area.offset = bake.bake_world_coord.xy;
                area.scale = bake.bake_world_coord.z;
                area.layer = bake.bake_world_coord.w;
                float open = texelFetch(bake.bake_irradiance_tx, int3(pixel, transmit ? 1 : 0), 0).w;
                float visibility = (total > 0.0f) ? saturate(open / total) : 1.0f;
                float3 world = kg.bake_spheres.sample_probe(ray.dominant_direction, lod, area).rgb;
                light += world * visibility;
                if (shadow) {
                  reference += weight * world;
                }
              }
              value += weight * light;
            }
          }
        }
      }
      else {
        if (!shadow && (bake.bake_contributions & BAKE_COMBINED_EMISSION) != 0) {
          value = sd.emission;
        }
      }
      if ((bake.bake_contributions & BAKE_SURFEL_LIGHTING) != 0 &&
          ((bake.bake_contributions | indirect) & BAKE_DIRECT_DIFFUSE) != 0)
      {
        int2 pixel = int2(frag_co.xy) / bake.bake_sample_scale;
        const float3 N = dot(sd.bake_normal, sd.bake_normal) > 0.0f ? normalize(sd.bake_normal) :
                                                                    float3(sd.N);
        float3 incoming;
        float3 unobstructed = float3(0.0f);
        for (int c = 0; c < 3; c++) [[unroll]] {
          float3 moment = texelFetch(bake.bake_irradiance_tx, int3(pixel, c), 0).xyz;
          incoming[c] = max(0.0f, dot(moment, N));
          if (shadow) {
            float3 sky = texelFetch(bake.bake_irradiance_tx, int3(pixel, c + BAKE_SCENE_LAYERS), 0).xyz;
            unobstructed[c] = max(0.0f, dot(sky, N));
          }
        }
        if (reduce_max(sd.bake_diffuse) > 0.0f) {
          bool albedo = (colors & BAKE_DIRECT_DIFFUSE) != 0;
          float3 weight = albedo ? float3(sd.bake_diffuse) : float3(1.0f);
          value += weight * incoming;
          reference += weight * unobstructed;
        }
      }
      if (shadow) {
        /* Shadow catcher approximation: compare scene and unobstructed radiance per channel.
         * Preserve emission and bounce where no light reaches the reference surface. */
        for (int c = 0; c < 3; c++) [[unroll]] {
          if (reference[c] > 1e-6f) {
            value[c] /= reference[c];
          }
        }
      }
      break;
    }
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
