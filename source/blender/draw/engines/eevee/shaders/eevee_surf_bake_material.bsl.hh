/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_bake_bvh.bsl.hh"
#include "eevee_bake_shared.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_forward_lib.bsl.hh"
#include "eevee_nodetree_frag_lib.bsl.hh"
#include "eevee_surf_common.bsl.hh"
#include "eevee_utility_tx.bsl.hh"
#include "gpu_shader_math_matrix_construct.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"
#include "gpu_shader_sampling.bsl.hh"

float4 closure_to_rgba_bake_material(KernelGlobals &kg, ShadingData &sd, Closure /*cl*/)
{
  /* There is no lighting evaluation during texture baking. */
  closure_weights_reset(kg, sd, 0.0f);
  return float4(0.0f);
}

namespace eevee {

struct BakeWorld {
  [[storage(BAKE_WORLD_SH_BUF_SLOT, read)]] const SphereProbeHarmonic &harmonics;
};

float3 bake_world_irradiance(const BakeWorld &world_sh, float3 N)
{
  SphericalHarmonicL1<float4> sh;
  sh.L0.M0 = world_sh.harmonics.L0_M0;
  sh.L1.Mn1 = world_sh.harmonics.L1_Mn1;
  sh.L1.M0 = world_sh.harmonics.L1_M0;
  sh.L1.Mp1 = world_sh.harmonics.L1_Mp1;
  return spherical_harmonics::dering(sh).evaluate_lambert(N).rgb;
}

struct BakeMaterial {
  [[sampler(VOLUME_PROBE_TEX_SLOT)]] sampler2DArray bake_irradiance_tx;
  [[push_constant]] float4 bake_world_coord;
  [[push_constant]] int bake_sample_scale;
  [[push_constant]] int bake_shadow_samples;
  [[push_constant]] int bake_channel;
  [[push_constant]] int bake_contributions;
  /* Shared scene BVH, surface radiance cache and grid for the specular tracer. */
  [[storage(BAKE_TRACE_BUF_SLOT, read)]] const float4 (&bake_trace)[];
};

/* Screen-space Ambient Occlusion, Fast GI and the surfel gather all need a raster view of the
 * receiver. A texel hidden behind another object has none of them, so fall back to the geometric
 * hemisphere visibility integrated against the scene BVH (what a Cycles AO bake traces). */
float bake_ambient_visibility(const BakeMaterial &bake, int2 pixel)
{
  if ((bake.bake_contributions & BAKE_AMBIENT_VISIBILITY) == 0) {
    return 1.0f;
  }
  return saturate(texelFetch(bake.bake_irradiance_tx, int3(pixel, BAKE_VISIBILITY_LAYER), 0).x);
}

/* Geometric hemisphere openness against the scene BVH, independent of any raster view of the
 * receiver. The Shadow channel compares the environment with and without it. */
float bake_ambient_openness(const BakeMaterial &bake, int2 pixel)
{
  if ((bake.bake_contributions & BAKE_AMBIENT_VISIBILITY) == 0) {
    return 1.0f;
  }
  return saturate(texelFetch(bake.bake_irradiance_tx, int3(pixel, BAKE_VISIBILITY_LAYER), 0).x);
}

/* Apply the geometric visibility only where the receiver is hidden from the bake view: the
 * surfels and screen traces of an exposed texel already carry their own occlusion. */
float bake_ambient_occlusion(const BakeMaterial &bake, int2 pixel)
{
  if ((bake.bake_contributions & BAKE_AMBIENT_VISIBILITY) == 0) {
    return 1.0f;
  }
  float4 data = texelFetch(bake.bake_irradiance_tx, int3(pixel, BAKE_VISIBILITY_LAYER), 0);
  return mix(saturate(data.x), 1.0f, data.y);
}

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

/* EEVEE applies the color on entry and exit for a thick refractive surface.
 * Deferred rendering samples diffuse and refraction in a shared reservoir, whereas
 * baking separates them for the pass filters. Average the squared resolved color
 * analytically: p * square(color / p), not square(color). */
float3 bake_exit_color(ClosureUndetermined cl, const ShadingData &sd, Thickness thickness)
{
  if (cl.type != CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID || thickness.value() == 0.0f) {
    return cl.color;
  }
  float weight = cl.weight();
  float total = weight + reduce_add(abs(sd.bake_diffuse));
  return square(float3(cl.color)) * (total / weight);
}

/* -------------------------------------------------------------------- */
/** \name Shared specular transport
 *
 * The UV bake traces reflection rays against the same packed scene BVH used by the
 * visibility kernels and reads the radiance of the hit from the surfel surface cache. Each
 * pass only specializes the BSDF sampling and the path classification, which keeps the
 * Diffusion, Glossy, Transmission and Combined bakes on one tracer.
 * \{
 */

/* Importance sample a closure lobe with the tangent frame and cylinder bias used by EEVEE's
 * ray generation so the bake follows the renderer's distribution. */
BsdfSample bake_bsdf_sample(const UtilityTexture &util_tx,
                            float2 noise,
                            BsdfClosure cl,
                            float3 V,
                            Thickness thickness)
{
  float3 random_point_on_cylinder = sample_cylinder(noise);
  constexpr float rng_bias = 0.08f;
  random_point_on_cylinder.x = 1.0f - random_point_on_cylinder.x * (1.0f - rng_bias);
  cl.context_amend(V, thickness);
  float3x3 tangent_to_world = from_incident_vector(cl.N, V);
  float3 Vt = V * tangent_to_world;
  BsdfSample samp = cl.sample(util_tx, random_point_on_cylinder, Vt, thickness);
  samp.direction = tangent_to_world * float3(samp.direction);
  return samp;
}

/* First-hit environment radiance along a ray. Matches `LightProbeRenderData::eval_direction`
 * used by the renderer when a ray misses, including the roughness clamp of the probe LOD. */
float3 bake_world_reflection(const LightprobeSphereRenderData &spheres,
                             const BakeMaterial &bake,
                             float3 direction,
                             float roughness)
{
  SphereProbeUvArea area;
  area.offset = bake.bake_world_coord.xy;
  area.scale = bake.bake_world_coord.z;
  area.layer = bake.bake_world_coord.w;
  float lod = lightprobe::sphere::roughness_to_lod(min(roughness, 0.6f));
  return spheres.sample_probe(direction, lod, area).rgb;
}

struct BakeSurfaceRadiance {
  /* First-hit emitter contribution, classified as direct. */
  float3 emission;
  /* Light scattered by the hit surface, classified as indirect. */
  float3 reflected;
};

/* Average the surfel radiance cache around a ray hit. */
BakeSurfaceRadiance bake_radiance_cache_lookup(const BakeMaterial &bake,
                                               float3 P,
                                               float3 direction)
{
  BakeSurfaceRadiance result;
  result.emission = float3(0.0f);
  result.reflected = float3(0.0f);
  const int count = int(bake.bake_trace[0].w);
  if (count == 0) {
    return result;
  }
  const int3 dims = int3(bake.bake_trace[0].xyz);
  const float3 origin = bake.bake_trace[1].xyz;
  const float inv_cell = bake.bake_trace[1].w;
  const float radius = bake.bake_trace[2].x;
  const int grid_offset = int(bake.bake_trace[2].y);
  const int cells = dims.x * dims.y * dims.z;
  const int3 centre = clamp(int3(floor((P - origin) * inv_cell)), int3(0), dims - int3(1));
  float weight_sum = 0.0f;
  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        const int3 c = centre + int3(x, y, z);
        if (any(lessThan(c, int3(0))) || any(greaterThanEqual(c, dims))) {
          continue;
        }
        const int cell_index = (c.z * dims.y + c.y) * dims.x + c.x;
        const int begin = int(bake.bake_trace[grid_offset + cell_index].x);
        const int end = int(bake.bake_trace[grid_offset + cell_index + 1].x);
        for (int k = begin; k < end; k++) {
          const int i = int(bake.bake_trace[grid_offset + cells + 1 + k].x);
          const int base = BAKE_CACHE_HEADER + i * BAKE_CACHE_STRIDE;
          const float3 position = bake.bake_trace[base].xyz;
          const float dist = distance(position, P);
          if (dist >= radius) {
            continue;
          }
          const float w = square(1.0f - dist / radius);
          const float3 normal = bake.bake_trace[base + 1].xyz;
          const bool double_sided = bake.bake_trace[base + 1].w > 0.5f;
          const bool front = dot(normal, direction) < 0.0f;
          const float3 total = front ? bake.bake_trace[base + 2].xyz :
                                       bake.bake_trace[base + 3].xyz;
          const float3 emit = (front || double_sided) ? bake.bake_trace[base + 4].xyz :
                                                         float3(0.0f);
          result.emission += emit * w;
          result.reflected += max(total - emit, float3(0.0f)) * w;
          weight_sum += w;
        }
      }
    }
  }
  if (weight_sum > 0.0f) {
    result.emission /= weight_sum;
    result.reflected /= weight_sum;
  }
  return result;
}

struct BakeSpecularRay {
  float3 direct;
  float3 indirect;
};

/* Lift the ray origin along its direction of travel. A reflection leaves the surface, a
 * refraction enters it, so a fixed normal-side bias would start refracting rays outside the
 * geometry and the tracer would immediately hit the receiver itself. */
float3 bake_specular_origin(const float3 P, const float3 Ng, const float3 L)
{
  return P + Ng * (dot(Ng, L) < 0.0f ? -1e-4f : 1e-4f);
}

/* One importance sampled specular ray, shared by the reflector and the refractor lobes. A
 * missed ray reaches the World (first hit, direct); a hit returns the emitter contribution as
 * direct and the scattered light as indirect. */
BakeSpecularRay bake_specular_sample(const LightprobeSphereRenderData &spheres,
                                     const BakeMaterial &bake,
                                     const UtilityTexture &util_tx,
                                     BsdfClosure bsdf,
                                     const ShadingData &sd,
                                     float3 V,
                                     Thickness thickness,
                                     float2 noise,
                                     bool want_world)
{
  BakeSpecularRay result;
  result.direct = float3(0.0f);
  result.indirect = float3(0.0f);
  BsdfSample samp = bake_bsdf_sample(util_tx, noise, bsdf, V, thickness);
  if (!(samp.pdf > 0.0f)) {
    return result;
  }
  float3 L = safe_normalize(float3(samp.direction));
  float weight = bsdf.eval(util_tx, V, L, thickness).weight;
  if (!(weight > 0.0f)) {
    return result;
  }
  const float3 origin = bake_specular_origin(sd.P, sd.Ng, L);
  if (bsdf.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
    /* Kulla-Conty style energy compensation: the VNDF weight integrates the single-scatter
     * directional albedo for F0 = F90 = 1. Divide by it so the reflected radiance keeps the
     * multi-scatter energy already contained in the closure color. */
    const float cos_theta = max(dot(bsdf.N, V), 1e-4f);
    eevee::lut::GGXBrdfData lut = eevee::lut::GGXBrdfData::sample_utility_tx(
        util_tx, cos_theta, bsdf.perceived_roughness());
    weight /= max(lut.scale + lut.bias, 1e-3f);
  }
  bake::BvhHit hit = bake::bvh_intersect(bake.bake_trace,
                                         int(bake.bake_trace[2].z),
                                         int(bake.bake_trace[2].w),
                                         origin,
                                         L,
                                         1e30f);
  if (hit.hit) {
    BakeSurfaceRadiance radiance = bake_radiance_cache_lookup(
        bake, origin + L * hit.distance, L);
    result.direct = weight * radiance.emission;
    result.indirect = weight * radiance.reflected;
  }
  else if (want_world) {
    LightProbeRay ray = bxdf_lightprobe_ray(util_tx, bsdf, sd.P, V, thickness);
    result.direct = weight * bake_world_reflection(spheres, bake, L, ray.perceptual_roughness);
  }
  return result;
}

struct BakeSpecularTransport {
  float3 direct;
  float3 indirect;
};

/* Accumulate one specular lobe over the sample budget. The tracer reads the shared scene BVH
 * and the surfel radiance cache; without it EEVEE samples the World probe along the closure
 * direction. The environment is a light source of its own, so this path never depends on the
 * surfel gather: a receiver keeps refracting the World with Fast GI and Ray Tracing disabled. */
BakeSpecularTransport bake_specular_transport(const LightprobeSphereRenderData &spheres,
                                              const BakeMaterial &bake,
                                              const UtilityTexture &util_tx,
                                              BsdfClosure bsdf,
                                              const ShadingData &sd,
                                              float3 V,
                                              Thickness thickness,
                                              float2 frag_co,
                                              int samples,
                                              bool trace,
                                              bool want_world)
{
  BakeSpecularTransport result;
  result.direct = float3(0.0f);
  result.indirect = float3(0.0f);
  /* Match RayTraceModule's 0.2 roughness transition. UV receivers have no screen
   * horizon buffer, so use the World probe for the unresolved fraction. */
  const float probe_weight = trace ?
                                 saturate((bsdf.perceived_roughness() - bake.bake_trace[3].y) * 5.0f) :
                                 1.0f;
  if (probe_weight < 1.0f) {
    for (int sample_id = 0; sample_id < samples; sample_id++) {
      float2 noise_co = frag_co + float2(17.0f, 29.0f) * float(sample_id) +
                        float2(0.0f, float(sample_id / UTIL_TEX_SIZE));
      float2 noise = util_tx.fetch(noise_co, UTIL_BLUE_NOISE_LAYER).rg;
      /* Decorrelate the ray seed from the direct light jitter sharing the sequence. */
      noise = fract(noise + float2(0.31f, 0.57f));
      BakeSpecularRay ray_result = bake_specular_sample(
          spheres, bake, util_tx, bsdf, sd, V, thickness, noise, want_world);
      result.direct += ray_result.direct;
      result.indirect += ray_result.indirect;
    }
    const float inv_samples = (1.0f - probe_weight) / float(samples);
    result.direct *= inv_samples;
    result.indirect *= inv_samples;
  }
  if (probe_weight > 0.0f && want_world) {
    LightProbeRay ray = bxdf_lightprobe_ray(util_tx, bsdf, sd.P, V, thickness);
    result.direct += probe_weight * bake_world_reflection(
        spheres, bake, ray.dominant_direction, ray.perceptual_roughness);
  }
  return result;
}

struct BakeDirectLight {
  float3 value;
  float3 reference;
};

/* Direct light of the selected lobes over the blue noise jittered samples. Shared by the
 * Combined/Shadow evaluation and the UV specular path. */
BakeDirectLight bake_direct_lighting(KernelGlobals &kg,
                                     const PipelineConstants &pipe,
                                     const ShadingData &sd,
                                     uint resource_id,
                                     Thickness thickness,
                                     float3 V,
                                     float2 frag_co,
                                     int contributions,
                                     int samples,
                                     bool shadow)
{
  BakeDirectLight result;
  result.value = float3(0.0f);
  result.reference = float3(0.0f);
  const int colors = contributions >> BAKE_COLOR_SHIFT;
  for (int sample_id = 0; sample_id < samples; sample_id++) {
    /* Shift each traversal by one row so the sequence visits the entire blue noise texture
     * instead of repeating after just UTIL_TEX_SIZE samples. */
    float2 noise_co = frag_co + float2(17.0f, 29.0f) * float(sample_id) +
                      float2(0.0f, float(sample_id / UTIL_TEX_SIZE));
    light::EvalCtx<false> ctx;
    forward_direct_light_eval(kg, sd, resource_id, thickness, noise_co, V, 0.0f, ctx);
    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
        int lobe = bake_contribution(cl);
        if ((contributions & lobe) != 0 && cl.weight() > CLOSURE_WEIGHT_CUTOFF) {
          bool albedo = (colors & lobe) != 0;
          float3 weight = albedo ? bake_exit_color(cl, sd, thickness) : float3(1.0f);
          weight /= float(samples);
          const bool unshadowed = (contributions & BAKE_UNSHADOWED) != 0;
          result.value += weight * (unshadowed ? ctx.stack.cl[i].light_unshadowed :
                                                 ctx.stack.cl[i].light_shadowed);
          if (shadow) {
            result.reference += weight * ctx.stack.cl[i].light_unshadowed;
          }
        }
      }
    }
  }
  return result;
}

/** \} */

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

float3 bake_surface_normal(const PipelineConstants &pipe, const ShadingData &sd)
{
  /* Use the same resolved bins and color weights as deferred combine, before G-buffer
   * quantization. The common bake pipeline converts world normals to the requested space. */
  float3 N = float3(0.0f);
  for (int i = 0; i < 3; i++) [[unroll]] {
    if (pipe.closure_bin_count > i) [[static_branch]] {
      ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
      if (cl.type != CLOSURE_NONE_ID) {
        N += cl.N * reduce_add(cl.color);
      }
    }
  }
  const float normal_len = length(N);
  return normal_len < 1e-5f ? float3(sd.N) : N / normal_len;
}

[[fragment]]
void surf_bake_material([[resource_table]] KernelGlobals &kg,
                        [[resource_table]] const PipelineConstants &pipe,
                        [[resource_table]] const Uniform &uni,
                        [[resource_table]] const BakeMaterial &bake,
                        [[resource_table, condition(is_bake_direct)]] const BakeWorld &world_sh,
                        [[resource_table]] const UtilityTexture &util_tx,
                        [[resource_table]] const draw::View &views,
                        [[in]] const VertOutCommon &interp,
                        [[in]] const BakeHitOut &hit,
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
  /* Match the forward surface evaluation. Keep neighboring helper invocations alive for
   * bump and implicit texture derivatives until the whole material has been evaluated. */
  const float noise = util_tx.fetch(frag_co.xy, UTIL_BLUE_NOISE_LAYER).r;
  const float closure_rand = fract(noise + kg.sampling.rng_1D_get(SAMPLING_CLOSURE));
  fragment_displacement(kg, sd);
  sd.thickness = Thickness::from(nodetree_thickness(kg, sd),
                                 ThicknessMode(kg.nt.node_tree.thickness_mode));
  nodetree_surface(kg, sd, closure_rand);
  if (hit.pixel.x >= 0.0f && any(notEqual(int2(hit.pixel), int2(frag_co.xy)))) {
    gpu_discard_fragment();
    return;
  }
  float3 value = float3(0.0f);
  switch (bake.bake_channel) {
    case BAKE_MATERIAL_NORMAL: {
      value = bake_surface_normal(pipe, sd);
      break;
    }
    case BAKE_MATERIAL_ALPHA:
      /* Keep the attachment alpha reserved for raster coverage. */
      value = float3(saturate(1.0f - average(sd.transmittance)));
      break;
    case BAKE_MATERIAL_ROUGHNESS:
      /* Weighted average of the closure roughness, linear and without any LOD or
       * perceptual conversion. Cycles returns 1.0 when no closure contributed. */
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
        const Thickness thickness = sd.thickness;
        const uint resource_id = draw::ID{interp.resource_id_raw}.resource_id<1>();
        /* The channel sample budget is distributed over the AA subpixels in the host. */
        const int samples = max(bake.bake_shadow_samples, 1);
        if ((contributions & BAKE_DIRECT_LIGHTING) != 0) {
          BakeDirectLight light = bake_direct_lighting(kg,
                                                       pipe,
                                                       sd,
                                                       resource_id,
                                                       thickness,
                                                       V,
                                                       frag_co.xy,
                                                       contributions,
                                                       samples,
                                                       shadow);
          value += light.value;
          reference += light.reference;
        }
        /* Specular transport shared by the Glossy and Transmission passes: direct light from
         * the light objects above, plus one reflection or refraction ray per sample against the
         * shared scene BVH and radiance cache. A miss reads the World probe as direct light; a
         * hit splits the emitter from the scattered radiance. Without the tracer EEVEE samples
         * the probe along the closure direction. The World term never depends on the surfel
         * gather, so the environment survives with Fast GI and Ray Tracing disabled. */
        if (!shadow) {
          const int direct_lobes = contributions & 7;
          const int indirect_lobes = (contributions >> BAKE_INDIRECT_SHIFT) & 7;
          const int specular = (direct_lobes | indirect_lobes) &
                               (BAKE_DIRECT_GLOSSY | BAKE_DIRECT_TRANSMISSION);
          if (specular != 0) {
            const bool trace = (contributions & BAKE_SPECULAR_TRACE) != 0;
            const bool want_world = (contributions & BAKE_WORLD_LIGHTING) != 0;
            for (uint i = 0u; i < 3; i++) [[unroll]] {
              if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
                ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
                const int lobe = bake_contribution(cl);
                const bool direct_lobe = (direct_lobes & lobe) != 0;
                const bool indirect_lobe = (indirect_lobes & lobe) != 0;
                if ((direct_lobe || indirect_lobe) && (specular & lobe) != 0 &&
                    cl.weight() > CLOSURE_WEIGHT_CUTOFF)
                {
                  const float3 weight = (colors & lobe) != 0 ?
                                            bake_exit_color(cl, sd, thickness) :
                                            float3(1.0f);
                  BakeSpecularTransport transport = bake_specular_transport(
                      kg.bake_spheres,
                      bake,
                      util_tx,
                      BsdfClosure::make(cl),
                      sd,
                      V,
                      thickness,
                      frag_co.xy,
                      samples,
                      trace,
                      want_world);
                  value += weight * ((direct_lobe ? transport.direct : float3(0.0f)) +
                                     (indirect_lobe ? transport.indirect : float3(0.0f)));
                }
              }
            }
          }
        }
        /* Shadow ratio for the specular lobes. Cycles compares the catcher's own integral with
         * the same integral where the occluders are removed; the individual Glossy and
         * Transmission passes no longer read the surfel layers, so only the Shadow channel
         * keeps this gather. The diffuse moments are resolved by the block below. */
        for (uint i = 0u; i < 3; i++) [[unroll]] {
          if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
            ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
            int contribution = bake_contribution(cl);
            if ((contributions & BAKE_SURFEL_LIGHTING) != 0 &&
                ((contributions | indirect) & contribution) != 0 &&
                contribution != BAKE_DIRECT_DIFFUSE &&
                shadow &&
                cl.weight() > CLOSURE_WEIGHT_CUTOFF)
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
              const float3 scene_light = light;
              float3 weight = (colors & contribution) != 0 ? bake_exit_color(cl, sd, thickness) :
                                                             float3(1.0f);
              if ((contributions & BAKE_WORLD_LIGHTING) != 0 && (contributions & contribution) != 0) {
                /* The first hit is the world, even though it is sampled from a probe. */
                LightProbeRay ray = bxdf_lightprobe_ray(
                    util_tx, BsdfClosure::make(cl), sd.P, V, thickness);
                float lod = lightprobe::sphere::roughness_to_lod(ray.perceptual_roughness);
                SphereProbeUvArea area;
                area.offset = bake.bake_world_coord.xy;
                area.scale = bake.bake_world_coord.z;
                area.layer = bake.bake_world_coord.w;
                /* Surfel and screen visibility both miss occluders when the receiver has no
                 * raster footprint. The Shadow ratio needs one occlusion factor for every lobe:
                 * the surfel ray list is a narrow-lobe estimate, and mixing it with the
                 * hemisphere used by the diffuse term would let the same occluder darken the
                 * texel twice. */
                const float visibility = bake_ambient_openness(bake, pixel);
                float3 world = kg.bake_spheres.sample_probe(ray.dominant_direction, lod, area).rgb;
                light += world * visibility;
                /* Cycles compares the catcher's own integral with the same integral where the
                 * occluders are removed. The probe gather cannot be re-integrated without
                 * them, so its radiance is kept identical on both sides and cancels out of
                 * the ratio; only the World has an exact unshadowed counterpart. */
                reference += weight * (scene_light + world);
              }
              else {
                reference += weight * scene_light;
              }
              value += weight * light;
            }
          }
        }
      }
      else {
        if (!shadow) {
          if ((bake.bake_contributions & BAKE_COMBINED_EMISSION) != 0) {
            value += sd.emission;
          }
          /* Without any lighting influence the Combined pass returns the selected raw
           * closure colors, matching the Color variant of each individual lobe pass. */
          if ((colors & BAKE_DIRECT_DIFFUSE) != 0) {
            value += sd.bake_diffuse;
          }
          if ((colors & BAKE_DIRECT_GLOSSY) != 0) {
            value += sd.bake_glossy;
          }
          if ((colors & BAKE_DIRECT_TRANSMISSION) != 0) {
            value += sd.bake_transmission;
          }
        }
      }
      /* The World term of the ratio compares the environment irradiance with and without
       * the hemisphere openness. The World is a source of its own: leave the ratio
       * untouched when the environment influence is disabled. */
      const bool world_shadow = shadow && (bake.bake_contributions & BAKE_WORLD_LIGHTING) != 0;
      const bool has_surfels = (bake.bake_contributions & BAKE_SURFEL_LIGHTING) != 0;
      const bool surfel_diffuse = has_surfels &&
                                  ((bake.bake_contributions | indirect) & BAKE_DIRECT_DIFFUSE) != 0;
      const bool probe_diffuse =
          pipe.is_bake_direct &&
          (bake.bake_contributions & BAKE_WORLD_DIFFUSE_PROBE) != 0 &&
          (bake.bake_contributions & BAKE_DIRECT_DIFFUSE) != 0;
      if (surfel_diffuse || probe_diffuse || world_shadow)
      {
        int2 pixel = int2(frag_co.xy) / bake.bake_sample_scale;
        const float3 N = bake_surface_normal(pipe, sd);
        float3 incoming = float3(0.0f);
        float3 world_diffuse = float3(0.0f);
        if (has_surfels) {
          for (int c = 0; c < 3; c++) [[unroll]] {
            float3 moment = texelFetch(bake.bake_irradiance_tx, int3(pixel, c), 0).xyz;
            incoming[c] = max(0.0f, dot(moment, N));
          }
        }
        if (pipe.is_bake_direct) [[static_branch]] {
          world_diffuse = bake_world_irradiance(world_sh, N);
          /* Match the renderer's volume World brick, including deringing. This is a
           * Direct contribution; incident moments still contain emitters and bounces. */
          if ((bake.bake_contributions & BAKE_WORLD_DIFFUSE_PROBE) != 0) {
            const float geometric = bake_ambient_visibility(bake, pixel);
            float visibility = geometric;
            if ((bake.bake_contributions & BAKE_WORLD_GEOMETRIC_VISIBILITY) == 0 &&
                has_surfels)
            {
              /* Approximate Fast GI horizon visibility in surface space. Do not add
               * unobstructed sky on top of the scene radiance for the same directions.
               * A missing gather is not a fully occluded surface. */
              float sky = texelFetch(bake.bake_irradiance_tx, int3(pixel, BAKE_REFLECTION_LAYER), 0).w;
              float sum = texelFetch(bake.bake_irradiance_tx, int3(pixel, BAKE_REFRACTION_LAYER), 0).w;
              visibility = (sum > 0.0f) ? min(saturate(sky / sum), geometric) : geometric;
            }
            incoming += world_diffuse * visibility;
          }
        }
        if (reduce_max(sd.bake_diffuse) > 0.0f) {
          bool albedo = (colors & BAKE_DIRECT_DIFFUSE) != 0;
          float3 weight = albedo ? float3(sd.bake_diffuse) : float3(1.0f);
          if (shadow) {
            /* Cycles' catcher pass evaluates the light with the occluders removed, so the
             * denominator ignores the whole scene and the numerator carries its shadow. The
             * gathered moments are radiance which already lost part of that light, so they
             * cannot serve as the unoccluded side: compare the World irradiance from its SH
             * probe (unoccluded by construction) with and without the geometric hemisphere
             * visibility, which traces the scene BVH like the Cycles AO bake. Light that has
             * already bounced has no unoccluded counterpart in EEVEE and cancels out. */
            if (world_shadow) {
              value += weight * world_diffuse * bake_ambient_openness(bake, pixel);
              reference += weight * world_diffuse;
            }
          }
          else {
            value += weight * incoming * bake_ambient_occlusion(bake, pixel);
          }
        }
      }
      if (shadow) {
        /* Match Cycles film_calculate_shadow_catcher: divide by the unoccluded radiance per
         * channel, and report a channel without unoccluded radiance as fully lit. Each term of
         * the numerator is bounded by its own unoccluded counterpart, so the ratio cannot
         * exceed one; saturating only removes sampling noise. */
        for (int c = 0; c < 3; c++) [[unroll]] {
          value[c] = (reference[c] > 0.0f) ? saturate(value[c] / reference[c]) : 1.0f;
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
    case BAKE_MATERIAL_GLOSSY: {
      if (pipe.is_bake_direct) [[static_branch]] {
        const int contributions = bake.bake_contributions;
        const int indirect = contributions >> BAKE_INDIRECT_SHIFT;
        const bool trace = (contributions & BAKE_SPECULAR_TRACE) != 0;
        const bool want_world = (contributions & BAKE_WORLD_LIGHTING) != 0;
        const bool direct_lobe = (contributions & BAKE_DIRECT_GLOSSY) != 0;
        const bool indirect_lobe = (indirect & BAKE_DIRECT_GLOSSY) != 0;
        const int samples = max(int(bake.bake_trace[3].x), 1);
        const Thickness thickness = sd.thickness;
        const uint resource_id = draw::ID{interp.resource_id_raw}.resource_id<1>();
        if ((contributions & BAKE_DIRECT_LIGHTING) != 0) {
          BakeDirectLight light = bake_direct_lighting(kg,
                                                       pipe,
                                                       sd,
                                                       resource_id,
                                                       thickness,
                                                       V,
                                                       frag_co.xy,
                                                       contributions,
                                                       samples,
                                                       false);
          value += light.value;
        }
        /* Keep the footprint bias tiny relative to the scene; the BVH rejects the receiver.
         * The shared transport lifts the origin along the sampled direction, so the same code
         * serves reflectors and refractors. */
        for (uint i = 0u; i < 3; i++) [[unroll]] {
          if (kg.light_eval.inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
            ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
            if (bake_contribution(cl) == BAKE_DIRECT_GLOSSY &&
                cl.weight() > CLOSURE_WEIGHT_CUTOFF)
            {
              const float3 weight =
                  ((contributions >> BAKE_COLOR_SHIFT) & BAKE_DIRECT_GLOSSY) != 0 ?
                      bake_exit_color(cl, sd, thickness) :
                      float3(1.0f);
              BakeSpecularTransport transport = bake_specular_transport(kg.bake_spheres,
                                                                        bake,
                                                                        util_tx,
                                                                        BsdfClosure::make(cl),
                                                                        sd,
                                                                        V,
                                                                        thickness,
                                                                        frag_co.xy,
                                                                        samples,
                                                                        trace,
                                                                        want_world);
              value += weight * ((direct_lobe ? transport.direct : float3(0.0f)) +
                                 (indirect_lobe ? transport.indirect : float3(0.0f)));
            }
          }
        }
      }
      else {
        /* No lighting influence requested: the pass returns the raw closure color. */
        value = sd.bake_glossy;
      }
      break;
    }
    case BAKE_MATERIAL_TRANSMISSION:
      value = sd.bake_transmission;
      break;
  }
  frag_out.color = float4(value, 1.0f);
}

}  // namespace eevee
