/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_shader_shared.hh"
#include "draw_view.bsl.hh"
#include "eevee_bake_shared.hh"
#include "eevee_lightprobe_sphere.bsl.hh"
#include "eevee_surfel.bsl.hh"

namespace eevee::surfel {

float avg_albedo(float3 albedo)
{
  return saturate(dot(albedo, float3(1.0f / 3.0f)));
}

float bake_lobe_weight(float facing)
{
  return square(square(square(square(square(clamp(facing, -1.0f, 1.0f))))));
}

struct SurfelRay {
  [[resource_table]] LightprobeSphereRenderData lp_spheres;
  [[resource_table]] SurfelData surfels;

  [[storage(BAKE_EMISSION_BUF_SLOT, read)]] const float4 (&bake_emission_buf)[];
  [[storage(0, read_write)]] float4 (&incident_buf)[];
  [[push_constant]] const int radiance_src;
  [[push_constant]] const int radiance_dst;

  int incident_offset(int index) const
  {
    return index * (surfels.capture_info_buf.capture_shadow_reference ? BAKE_SHADOW_LAYERS :
                                                                        BAKE_SCENE_LAYERS);
  }

  /* Match Cycles film_write_emission: an emitter or the world reached at the first
   * bounce is direct. Only light scattered by the sender belongs to indirect.
   * Propagation below always uses the full sum, independent of the output filters. */
  void bake_incident(
      int index, float3 L, float NL, float3 direct, float3 indirect, float ray_cosine)
  {
    int mask = surfels.capture_info_buf.bake_contributions;
    int bounced = mask >> BAKE_INDIRECT_SHIFT;
    int base = incident_offset(index);
    if (NL > 0.0f) {
      float3 light = ((mask & BAKE_DIRECT_DIFFUSE) != 0) ? direct : float3(0.0f);
      if ((bounced & BAKE_DIRECT_DIFFUSE) != 0) {
        light += indirect;
      }
      float3 energy = light * (2.0f / surfels.capture_info_buf.sample_count);
      incident_buf[base + 0] += float4(L * energy.r, 0.0f);
      incident_buf[base + 1] += float4(L * energy.g, 0.0f);
      incident_buf[base + 2] += float4(L * energy.b, 0.0f);
    }
    if (ray_cosine != 0.0f) {
      /* Approximate scene hits with the same narrow normal-axis lobe as world visibility.
       * EEVEE surfels contain diffuse outgoing radiance, not a full specular path. */
      int lobe = ray_cosine > 0.0f ? BAKE_DIRECT_GLOSSY : BAKE_DIRECT_TRANSMISSION;
      int layer = ray_cosine > 0.0f ? BAKE_REFLECTION_LAYER : BAKE_REFRACTION_LAYER;
      float3 light = ((mask & lobe) != 0) ? direct : float3(0.0f);
      if ((bounced & lobe) != 0) {
        light += indirect;
      }
      incident_buf[base + layer] += float4(light * bake_lobe_weight(ray_cosine), 0.0f);
    }
  }

  void radiance_transfer(Surfel &surfel, float3 in_radiance, float in_visibility, float3 L)
  {
    /* Clamped brightness. */
    float luma = max(1e-8f, reduce_max(in_radiance));
    in_radiance *= 1.0f - max(0.0f, luma - surfels.capture_info_buf.clamp_indirect) / luma;
    float NL = dot(surfel.normal, L);
    /* Lambertian BSDF. Albedo applied later depending on which side of the surfel was hit. */
    constexpr float bsdf = M_1_PI;
    /* From "Global Illumination using Parallel Global Ray-Bundles"
     * Eq. 3: Outgoing light */
    float transfert_fn = (M_TAU / surfels.capture_info_buf.sample_count) * bsdf * abs(NL);

    SurfelRadiance radiance = surfel.radiance_indirect[radiance_dst];

    float sample_weight = 1.0f / surfels.capture_info_buf.sample_count;
    bool front_facing = (NL > 0.0f);
    if (front_facing) {
      /* Store radiance normalized for spherical harmonic accumulation and for visualization. */
      radiance.front *= radiance.front_weight;
      radiance.front += float4(in_radiance, in_visibility) * transfert_fn *
                        float4(surfel.albedo_front, avg_albedo(surfel.albedo_front));
      radiance.front_weight += sample_weight;
      radiance.front /= radiance.front_weight;
    }
    else {
      /* Store radiance normalized for spherical harmonic accumulation and for visualization. */
      radiance.back *= radiance.back_weight;
      radiance.back += float4(in_radiance, in_visibility) * transfert_fn *
                       float4(surfel.albedo_back, avg_albedo(surfel.albedo_back));
      radiance.back_weight += sample_weight;
      radiance.back /= radiance.back_weight;
    }

    surfel.radiance_indirect[radiance_dst] = radiance;
  }

  void radiance_transfer_surfel(
      Surfel &receiver, Surfel sender, int index, int sender_index, float3 ray)
  {
    float3 L = safe_normalize(sender.position - receiver.position);
    bool front_facing = dot(-L, sender.normal) > 0.0f;

    float4 radiance_vis;
    SurfelRadiance sender_radiance_indirect = sender.radiance_indirect[radiance_src];
    if (front_facing) {
      radiance_vis = sender.radiance_direct.front;
      float weight = surfels.capture_info_buf.capture_texture ?
                         1.0f :
                         sender_radiance_indirect.front_weight;
      radiance_vis += sender_radiance_indirect.front * weight;
    }
    else {
      radiance_vis = sender.radiance_direct.back;
      float weight = surfels.capture_info_buf.capture_texture ?
                         1.0f :
                         sender_radiance_indirect.back_weight;
      radiance_vis += sender_radiance_indirect.back * weight;
    }

    if (!surfels.capture_info_buf.capture_indirect) {
      radiance_vis.rgb = float3(0.0f);
    }

    if (surfels.capture_info_buf.capture_texture) {
      float3 emission = (front_facing || sender.double_sided) ?
                            bake_emission_buf[sender_index].rgb :
                            float3(0.0f);
      /* Adjacent depths in a ray-list cell can belong to overlapping surfel footprints.
       * At contact the center-to-center vector is unreliable and can point across a fold.
       * Fade unresolved emitter links and use the same energy for propagation and Direct. */
      if (!surfels.capture_info_buf.capture_shadow_reference && reduce_max(emission) > 0.0f) {
        float separation = dot(sender.position - receiver.position, ray);
        float diameter = 2.0f * surfels.capture_info_buf.surfel_radius;
        float confidence = smoothstep(0.0f, 3.0f * diameter, separation);
        radiance_vis.rgb -= emission * (1.0f - confidence);
        emission *= confidence;
      }
      bake_incident(index,
                    L,
                    dot(receiver.normal, L),
                    emission,
                    radiance_vis.rgb - emission,
                    dot(receiver.normal, ray));
    }
    radiance_transfer(receiver, radiance_vis.rgb, radiance_vis.a, L);
  }

  void radiance_transfer_world(Surfel &receiver, float3 L, int index)
  {
    float3 radiance = float3(0.0f);
    float visibility = 0.0f;

    if (surfels.capture_info_buf.capture_world_indirect) {
      SphereProbeUvArea atlas_coord = surfels.capture_info_buf.world_atlas_coord;
      radiance = lp_spheres.sample_probe(L, 0.0f, atlas_coord).rgb;
    }

    if (surfels.capture_info_buf.capture_visibility_indirect) {
      visibility = 1.0f;
    }

    /* The projected material evaluates direct World light with EEVEE's probe. Keep
     * propagating the sky below so scattered energy remains available to Indirect. */
    if (surfels.capture_info_buf.capture_texture &&
        (surfels.capture_info_buf.bake_contributions & BAKE_WORLD_DIFFUSE_PROBE) == 0)
    {
      bake_incident(index, L, dot(receiver.normal, L), radiance, float3(0.0f), 0.0f);
    }
    radiance_transfer(receiver, radiance, visibility, L);
  }
};

/**
 * For every surfel, compute the incoming radiance from both side.
 * For that, walk the ray surfel linked-list and gather the light from the neighbor surfels.
 * This shader is dispatched for a random ray in a uniform hemisphere as we evaluate the
 * radiance in both directions.
 *
 * Dispatched as 1 thread per surfel.
 */
[[compute, local_size(SURFEL_GROUP_SIZE)]]
void ray_main([[resource_table]] SurfelRay &srt,
              [[resource_table]] const draw::View &views,
              [[global_invocation_id]] const uint3 global_id)
{
  [[resource_table]] SurfelData &surfels = srt.surfels;

  int surfel_index = int(global_id.x);
  if (surfel_index >= int(surfels.capture_info_buf.surfel_len)) {
    return;
  }

  const ViewMatrices view = views.get(0);
  Surfel surfel = surfels.surfel_buf[surfel_index];

  float3 sky_L = view.world_incident_vector(surfel.position);

  if (surfels.capture_info_buf.capture_texture) {
    /* The two ray-list ends sample opposite hemispheres. Store directional world visibility
     * in the unused fourth components, with a shared normalization for both lobes. */
    float facing = dot(surfel.normal, sky_L);
    /* Restrict occlusion to a narrow lobe about the above-surface bake axis. */
    float weight = bake_lobe_weight(facing);
    int base = srt.incident_offset(surfel_index);
    bool front_open = (facing > 0.0f) ? (surfel.prev < 0) : (surfel.next < 0);
    bool back_open = (facing > 0.0f) ? (surfel.next < 0) : (surfel.prev < 0);
    srt.incident_buf[base + 0].w += front_open ? weight : 0.0f;
    srt.incident_buf[base + 1].w += back_open ? weight : 0.0f;
    srt.incident_buf[base + 2].w += weight;
    /* Fast GI starts with a visible hemisphere and subtracts blocked directions.
     * The L1 Lambert kernel for a unit sample weighted by 4 pi is 1 + 2 dot(N,L).
     * Project onto the surfel axis before gathering to reuse the two free channels.
     * Unlike a screen horizon, surfel rays can see off-screen occluders. */
    float blocked = front_open ? 0.0f : (1.0f + 2.0f * abs(facing)) / 3.0f;
    srt.incident_buf[base + BAKE_REFLECTION_LAYER].w += 1.0f - blocked;
    srt.incident_buf[base + BAKE_REFRACTION_LAYER].w += 1.0f;

    if (surfels.capture_info_buf.capture_shadow_reference &&
        (surfels.capture_info_buf.bake_contributions & BAKE_DIRECT_DIFFUSE) != 0 &&
        surfels.capture_info_buf.capture_world_indirect)
    {
      /* Use the same directions for the unobstructed world and the scene to cancel noise. */
      float3 L = (facing > 0.0f) ? sky_L : -sky_L;
      SphereProbeUvArea area = surfels.capture_info_buf.world_atlas_coord;
      float3 world = srt.lp_spheres.sample_probe(L, 0.0f, area).rgb;
      float3 energy = world * (2.0f / surfels.capture_info_buf.sample_count);
      int offset = base + BAKE_SCENE_LAYERS;
      srt.incident_buf[offset + 0] += float4(L * energy.r, 0.0f);
      srt.incident_buf[offset + 1] += float4(L * energy.g, 0.0f);
      srt.incident_buf[offset + 2] += float4(L * energy.b, 0.0f);
    }

    /* Accumulate every sample, not just the odd or even half of the ping-pong history. */
    surfel.radiance_indirect[srt.radiance_dst] = surfel.radiance_indirect[srt.radiance_src];
  }
  if (surfel.next > -1) {
    Surfel surfel_next = surfels.surfel_buf[surfel.next];
    srt.radiance_transfer_surfel(surfel, surfel_next, surfel_index, surfel.next, -sky_L);
  }
  else {
    srt.radiance_transfer_world(surfel, -sky_L, surfel_index);
  }

  if (surfel.prev > -1) {
    Surfel surfel_prev = surfels.surfel_buf[surfel.prev];
    srt.radiance_transfer_surfel(surfel, surfel_prev, surfel_index, surfel.prev, sky_L);
  }
  else {
    srt.radiance_transfer_world(surfel, sky_L, surfel_index);
  }

  surfels.surfel_buf[surfel_index].radiance_indirect[srt.radiance_dst] =
      surfel.radiance_indirect[srt.radiance_dst];
}

}  // namespace eevee::surfel

PipelineCompute eevee_surfel_ray(eevee::surfel::ray_main);
