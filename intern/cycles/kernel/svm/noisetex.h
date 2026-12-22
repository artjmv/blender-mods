/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/fractal_noise.h"
#include "kernel/svm/modern_periodic.h"
#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

CCL_NAMESPACE_BEGIN

/* The following offset functions generate random offsets to be added to texture
 * coordinates to act as a seed since the noise functions don't have seed values.
 * A seed value is needed for generating distortion textures and color outputs.
 * The offset's components are in the range [100, 200], not too high to cause
 * bad precision and not too small to be noticeable. We use float seed because
 * OSL only support float hashes.
 */

ccl_device_inline float random_float_offset(const float seed)
{
  return 100.0f + hash_float_to_float(seed) * 100.0f;
}

ccl_device_inline float2 random_float2_offset(const float seed)
{
  return make_float2(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f);
}

ccl_device_inline float3 random_float3_offset(const float seed)
{
  return make_float3(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f);
}

ccl_device_inline float4 random_float4_offset(const float seed)
{
  return make_float4(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 3.0f)) * 100.0f);
}

/* Texture Editor. Quantize each octave from its original frequency. Only the
 * lattice keys repeat; gradient displacements remain in the local cell. */

/* Component accessors that work on CPU and GPU (float4/int4/float3 do not expose
 * operator[] when compiled as native GPU vector types). */
ccl_device_inline float tile_v4_get(const float4 v, int i)
{
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}
ccl_device_inline void tile_v4_set(float4 &v, int i, float value)
{
  if (i == 0) {
    v.x = value;
  }
  else if (i == 1) {
    v.y = value;
  }
  else if (i == 2) {
    v.z = value;
  }
  else {
    v.w = value;
  }
}
ccl_device_inline int tile_i4_get(const int4 v, int i)
{
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}
ccl_device_inline void tile_i4_set(int4 &v, int i, int value)
{
  if (i == 0) {
    v.x = value;
  }
  else if (i == 1) {
    v.y = value;
  }
  else if (i == 2) {
    v.z = value;
  }
  else {
    v.w = value;
  }
}
ccl_device_inline void tile_v3_set(float3 &v, int i, float value)
{
  if (i == 0) {
    v.x = value;
  }
  else if (i == 1) {
    v.y = value;
  }
  else {
    v.z = value;
  }
}

/* Texture Editor. `local` is the node-local coordinate (period T = 2 on enabled axes),
 * `frequency` the requested lattice frequency for this octave. Mirrors CPU noise.cc: each octave
 * snaps to round(|frequency| * 2) cells per period, keys wrap modulo `cells`, gradient
 * displacements stay local. `seed_scaled` (distortion / Color channel offset, scaled-coordinate
 * units) is folded into a constant lattice offset to keep the fractional part bounded. */
ccl_device float tile_perlin(float4 local,
                             int dims,
                             int axes,
                             float frequency,
                             float scale,
                             float octave_scale,
                             float4 seed_scaled)
{
  int cells = ccl_tile_axis_cells(frequency, true);
  float eff_freq = ccl_tile_axis_frequency(frequency, true);
  float4 frac_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 weights = frac_part;
  int4 lower = make_int4(0, 0, 0, 0);
  int4 upper = lower;
  for (int a = 0; a < dims; ++a) {
    bool repeat_axis = (axes & (1 << a)) != 0 && cells > 0;
    float eff = repeat_axis ? eff_freq : frequency;
    float coord = tile_v4_get(local, a);
    if (repeat_axis) {
      coord = ccl_tile_wrap_period(coord);
    }
    float seed_factor = repeat_axis ? eff_freq / scale : octave_scale;
    float seed_term = tile_v4_get(seed_scaled, a) * seed_factor;
    if (repeat_axis) {
      seed_term = ccl_tile_wrap_cell_coord(seed_term, cells);
    }
    float seed_floor = floorf(seed_term);
    float seed_frac = seed_term - seed_floor;
    int seed_int = int(seed_floor);
    float v = coord * eff + seed_frac;
    if (!repeat_axis && fabsf(v) >= 2147483520.0f) {
      v -= floorf(v / 100000.0f) * 100000.0f;
    }
    float base = floorf(v);
    float t = v - base;
    tile_v4_set(frac_part, a, t);
    tile_v4_set(weights, a, t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f));
    int k = int(base);
    if (repeat_axis) {
      k = k + seed_int;
      k = k % cells;
      k = k < 0 ? k + cells : k;
      tile_i4_set(upper, a, k + 1 == cells ? 0 : k + 1);
    }
    else {
      k = k + seed_int;
      tile_i4_set(upper, a, k + 1);
    }
    tile_i4_set(lower, a, k);
  }
  float result = 0.0f;
  for (int corner = 0; corner < (1 << dims); ++corner) {
    int4 key = lower;
    float4 d = frac_part;
    float weight = 1.0f;
    for (int a = 0; a < dims; ++a) {
      if ((corner & (1 << a)) != 0) {
        tile_i4_set(key, a, tile_i4_get(upper, a));
        tile_v4_set(d, a, tile_v4_get(d, a) - 1.0f);
        weight *= tile_v4_get(weights, a);
      }
      else {
        weight *= 1.0f - tile_v4_get(weights, a);
      }
    }
    if (dims == 2) {
      uint h = hash_uint2(key.x, key.y);
      h &= 7u;
      float u = h < 4u ? d.x : d.y;
      float v = 2.0f * (h < 4u ? d.y : d.x);
      result += weight * (((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v)) * 0.6616f;
    }
    else if (dims == 3) {
      uint h = hash_uint3(key.x, key.y, key.z);
      h &= 15u;
      float u = h < 8u ? d.x : d.y;
      float v = h < 4u ? d.y : ((h & 13u) == 12u ? d.x : d.z);
      result += weight * (((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v)) * 0.9820f;
    }
    else {
      uint h = hash_uint4(key.x, key.y, key.z, key.w);
      h &= 31u;
      float u = h < 24u ? d.x : d.y;
      float v = h < 16u ? d.y : d.z;
      float w = h < 8u ? d.z : d.w;
      result += weight * (((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v) + ((h & 4u) != 0u ? -w : w)) * 0.8344f;
    }
  }
  return result;
}

ccl_device float tile_fractal(float4 local,
                              int dims,
                              int axes,
                              float scale,
                              int kind,
                              float detail,
                              float roughness,
                              float lacunarity,
                              float offset,
                              float gain,
                              bool normalize,
                              float4 seed_scaled)
{
  float sum = kind == 0 ? 1.0f : 0.0f;
  float amp = 1.0f;
  float total = 0.0f;
  float weight = 1.0f;
  float octave_scale = 1.0f;
  for (int i = 0; i <= int(detail) + 1; ++i) {
    float part = i <= int(detail) ? 1.0f : detail - floorf(detail);
    if (part == 0.0f || (kind == 3 && i > int(detail)) || (kind == 2 && weight <= 0.001f)) {
      break;
    }
    /* Full and partial (fractional Detail) octaves use round(|scale*lacunarity^i|*2)/2 cells
     * per unit, so every term repeats on T = 2. */
    float n = tile_perlin(local, dims, axes, scale * octave_scale, scale, octave_scale,
                          seed_scaled);
    if (kind == 0) {
      sum *= 1.0f + part * amp * n;
    }
    else if (kind == 1) {
      if (part != 1.0f && normalize) {
        float a = sum / total;
        float b = (sum + n * amp) / (total + amp);
        return 0.5f + 0.5f * (a + part * (b - a));
      }
      sum += part * amp * n;
      total += amp;
    }
    else if (kind == 2) {
      weight = fminf(weight, 1.0f);
      float signal = (n + offset) * amp;
      sum += part * weight * signal;
      weight *= gain * signal;
    }
    else if (kind == 3) {
      float signal = offset - fabsf(n);
      signal *= signal * weight;
      sum += signal * amp;
      weight = fminf(1.0f, fmaxf(0.0f, signal * gain));
    }
    else {
      sum += part * (n + offset) * amp * (i == 0 ? 1.0f : sum);
    }
    amp *= roughness;
    octave_scale *= lacunarity;
  }
  return kind == 1 && normalize ? 0.5f + 0.5f * sum / total : sum;
}

ccl_device float3 tile_noise(float4 p,
                             int dims,
                             int axes,
                             float scale,
                             int kind,
                             float detail,
                             float roughness,
                             float lacunarity,
                             float offset,
                             float gain,
                             float distortion,
                             bool normalize,
                             bool color)
{
  /* p is the local coordinate; fold enabled axes into one period before any other math. */
  for (int a = 0; a < dims; ++a) {
    if ((axes & (1 << a)) != 0) {
      tile_v4_set(p, a, ccl_tile_wrap_period(tile_v4_get(p, a)));
    }
  }
  if (distortion != 0.0f && scale != 0.0f) {
    /* Periodic distortion field, sampled before deforming the coordinate. */
    float4 original = p;
    for (int a = 0; a < dims; ++a) {
      float4 seed = random_float4_offset(float(a));
      float field = tile_perlin(original, dims, axes, scale, scale, 1.0f, seed);
      tile_v4_set(p, a, tile_v4_get(p, a) + distortion * field / scale);
    }
  }
  float3 result = make_float3(0.0f, 0.0f, 0.0f);
  for (int channel = 0; channel < (color ? 3 : 1); ++channel) {
    float4 seed = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (channel != 0) {
      seed = random_float4_offset(float(dims + channel - 1));
    }
    tile_v3_set(result,
                channel,
                tile_fractal(p, dims, axes, scale, kind, detail, roughness, lacunarity, offset,
                             gain, normalize, seed));
  }
  return result;
}

template<typename T>
ccl_device float noise_select(T p,
                              const float detail,
                              const float roughness,
                              const float lacunarity,
                              const float offset,
                              const float gain,
                              const int type,
                              bool normalize)
{
  switch ((NodeNoiseType)type) {
    case NODE_NOISE_MULTIFRACTAL: {
      return noise_multi_fractal(p, detail, roughness, lacunarity);
    }
    case NODE_NOISE_FBM: {
      return noise_fbm(p, detail, roughness, lacunarity, normalize);
    }
    case NODE_NOISE_HYBRID_MULTIFRACTAL: {
      return noise_hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
    }
    case NODE_NOISE_RIDGED_MULTIFRACTAL: {
      return noise_ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
    }
    case NODE_NOISE_HETERO_TERRAIN: {
      return noise_hetero_terrain(p, detail, roughness, lacunarity, offset);
    }
    default: {
      kernel_assert(0);
      return 0.0;
    }
  }
}

ccl_device void noise_texture_1d(const float co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 bool normalize,
                                 bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float p = co;
  if (distortion != 0.0f) {
    p += snoise_1d(p + random_float_offset(0.0f)) * distortion;
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float_offset(1.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float_offset(2.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_2d(const float2 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float2 p = co;
  if (distortion != 0.0f) {
    p += make_float2(snoise_2d(p + random_float2_offset(0.0f)) * distortion,
                     snoise_2d(p + random_float2_offset(1.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float2_offset(2.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float2_offset(3.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_3d(const float3 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float3 p = co;
  if (distortion != 0.0f) {
    p += make_float3(snoise_3d(p + random_float3_offset(0.0f)) * distortion,
                     snoise_3d(p + random_float3_offset(1.0f)) * distortion,
                     snoise_3d(p + random_float3_offset(2.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float3_offset(3.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float3_offset(4.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_4d(const float4 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float4 p = co;
  if (distortion != 0.0f) {
    p += make_float4(snoise_4d(p + random_float4_offset(0.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(1.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(2.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(3.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float4_offset(4.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float4_offset(5.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device_noinline void svm_node_tex_noise(ccl_private float *ccl_restrict stack,
                                            const ccl_global SVMNodeTexNoise &ccl_restrict node)
{
  float3 vector = stack_load_float3(stack, node.vector);
  float w = stack_load(stack, node.w);
  const float scale = stack_load(stack, node.scale);
  float detail = stack_load(stack, node.detail);
  float roughness = stack_load(stack, node.roughness);
  const float lacunarity = stack_load(stack, node.lacunarity);
  const float offset = stack_load(stack, node.offset);
  const float gain = stack_load(stack, node.gain);
  const float distortion = stack_load(stack, node.distortion);

  detail = clamp(detail, 0.0f, 15.0f);
  roughness = fmaxf(roughness, 0.0f);

  /* tile_noise takes the node-local coordinate (period 2); keep it unscaled for the tile path. */
  const float3 local_vector = vector;
  const float local_w = w;
  vector *= scale;
  w *= scale;

  float value;
  float3 color;
  int axes = int(node.dimensions >> 8);
  int dims = int(node.dimensions & 255u);
  if (axes != 0 && dims > 1) {
    color = tile_noise(make_float4(local_vector, local_w), dims, axes, scale, int(node.noise_type),
                       detail, roughness, lacunarity, offset, gain, distortion,
                       node.normalize != 0, stack_valid(node.color_offset));
    value = color.x;
  }
  else switch (dims) {
    case 1:
      noise_texture_1d(w,
                       detail,
                       roughness,
                       lacunarity,
                       offset,
                       gain,
                       distortion,
                       node.noise_type,
                       node.normalize,
                       stack_valid(node.color_offset),
                       &value,
                       &color);
      break;
    case 2:
      noise_texture_2d(make_float2(vector.x, vector.y),
                       detail,
                       roughness,
                       lacunarity,
                       offset,
                       gain,
                       distortion,
                       node.noise_type,
                       node.normalize,
                       stack_valid(node.color_offset),
                       &value,
                       &color);
      break;
    case 3:
      noise_texture_3d(vector,
                       detail,
                       roughness,
                       lacunarity,
                       offset,
                       gain,
                       distortion,
                       node.noise_type,
                       node.normalize,
                       stack_valid(node.color_offset),
                       &value,
                       &color);
      break;
    case 4:
      noise_texture_4d(make_float4(vector, w),
                       detail,
                       roughness,
                       lacunarity,
                       offset,
                       gain,
                       distortion,
                       node.noise_type,
                       node.normalize,
                       stack_valid(node.color_offset),
                       &value,
                       &color);
      break;
    default:
      kernel_assert(0);
  }

  if (stack_valid(node.value_offset)) {
    stack_store_float(stack, node.value_offset, value);
  }
  if (stack_valid(node.color_offset)) {
    stack_store_float3(stack, node.color_offset, color);
  }
}

CCL_NAMESPACE_END
