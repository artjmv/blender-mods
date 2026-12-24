/* SPDX-FileCopyrightText: 2019-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* The following offset functions generate random offsets to be added to texture
 * coordinates to act as a seed since the noise functions don't have seed values.
 * A seed value is needed for generating distortion textures and color outputs.
 * The offset's components are in the range [100, 200], not too high to cause
 * bad precision and not too small to be noticeable. We use float seed because
 * OSL only support float hashes.
 */

#pragma once

#include "gpu_shader_common_hash.bsl.hh"
#include "gpu_shader_material_fractal_noise.bsl.hh"
#include "gpu_shader_material_noise.bsl.hh"
#include "gpu_shader_material_tileable.bsl.hh"

float random_float_offset(float seed)
{
  return 100.0f + hash_float_to_float(seed) * 100.0f;
}

float2 random_vec2_offset(float seed)
{
  return float2(100.0f + hash_vec2_to_float(float2(seed, 0.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 1.0f)) * 100.0f);
}

float3 random_vec3_offset(float seed)
{
  return float3(100.0f + hash_vec2_to_float(float2(seed, 0.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 1.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 2.0f)) * 100.0f);
}

float4 random_vec4_offset(float seed)
{
  return float4(100.0f + hash_vec2_to_float(float2(seed, 0.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 1.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 2.0f)) * 100.0f,
                100.0f + hash_vec2_to_float(float2(seed, 3.0f)) * 100.0f);
}

/* Texture Editor. `local` is the node-local coordinate (period T = 2 on the enabled axes) and
 * `frequency` is the requested lattice frequency for this octave. Mirrors the CPU reference in
 * noise.cc: each octave snaps to round(|frequency| * 2) cells per period, keys wrap modulo
 * `cells` and gradient displacements stay in the local cell. `seed_scaled` is a distortion or
 * Color channel offset in scaled-coordinate units, folded into a constant lattice offset so the
 * fractional coordinate stays bounded. */
float tile_perlin(float4 local, int dims, int axes, float frequency, float scale,
                  float octave_scale, float4 seed_scaled)
{
  int cells = bl_tile_axis_cells(frequency, true);
  float eff_freq = bl_tile_axis_frequency(frequency, true);
  float4 frac_part = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 weights = frac_part;
  int4 lower = int4(0, 0, 0, 0);
  int4 upper = lower;
  for (int a = 0; a < dims; ++a) {
    bool repeat_axis = (axes & (1 << a)) != 0 && cells > 0;
    float eff = repeat_axis ? eff_freq : frequency;
    float coord = local[a];
    if (repeat_axis) {
      coord = bl_tile_wrap_period(coord);
    }
    float seed_factor = repeat_axis ? eff_freq / scale : octave_scale;
    float seed_term = seed_scaled[a] * seed_factor;
    if (repeat_axis) {
      seed_term = bl_tile_wrap_cell_coord(seed_term, cells);
    }
    float seed_floor = floor(seed_term);
    float seed_frac = seed_term - seed_floor;
    int seed_int = int(seed_floor);
    float v = coord * eff + seed_frac;
    if (!repeat_axis && abs(v) >= 2147483520.0f) {
      v -= floor(v / 100000.0f) * 100000.0f;
    }
    float base = floor(v);
    float t = v - base;
    frac_part[a] = t;
    weights[a] = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    int k = int(base);
    if (repeat_axis) {
      k = k + seed_int;
      k = k % cells;
      k = k < 0 ? k + cells : k;
      upper[a] = k + 1 == cells ? 0 : k + 1;
    }
    else {
      k = k + seed_int;
      upper[a] = k + 1;
    }
    lower[a] = k;
  }
  float result = 0.0f;
  for (int corner = 0; corner < (1 << dims); ++corner) {
    int4 key = lower;
    float4 d = frac_part;
    float weight = 1.0f;
    for (int a = 0; a < dims; ++a) {
      if ((corner & (1 << a)) != 0) {
        key[a] = upper[a];
        d[a] -= 1.0f;
        weight *= weights[a];
      }
      else {
        weight *= 1.0f - weights[a];
      }
    }
    if (dims == 2) {
      uint h = hash_int2(key.x, key.y);
      result += weight * noise_grad(h, d.x, d.y) * 0.6616f;
    }
    else if (dims == 3) {
      uint h = hash_int3(key.x, key.y, key.z);
      result += weight * noise_grad(h, d.x, d.y, d.z) * 0.9820f;
    }
    else {
      uint h = hash_int4(key.x, key.y, key.z, key.w);
      result += weight * noise_grad(h, d.x, d.y, d.z, d.w) * 0.8344f;
    }
  }
  return result;
}

float tile_fractal(float4 local, int dims, int axes, float scale, int kind, float detail,
                   float roughness, float lacunarity, float offset, float gain, bool normalize,
                   float4 seed_scaled)
{
  float sum = kind == 0 ? 1.0f : 0.0f;
  float amp = 1.0f;
  float total = 0.0f;
  float weight = 1.0f;
  float octave_scale = 1.0f;
  for (int i = 0; i <= int(detail) + 1; ++i) {
    float part = i <= int(detail) ? 1.0f : detail - floor(detail);
    if (part == 0.0f || (kind == 3 && i > int(detail)) || (kind == 2 && weight <= 0.001f)) {
      break;
    }
    /* Full and partial (fractional Detail) octaves all use round(|scale*lacunarity^i|*2) / 2
     * cells per unit, so every term repeats on T = 2. */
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
      weight = min(weight, 1.0f);
      float signal = (n + offset) * amp;
      sum += part * weight * signal;
      weight *= gain * signal;
    }
    else if (kind == 3) {
      float signal = offset - abs(n);
      signal *= signal * weight;
      sum += signal * amp;
      weight = min(1.0f, max(0.0f, signal * gain));
    }
    else {
      sum += part * (n + offset) * amp * (i == 0 ? 1.0f : sum);
    }
    amp *= roughness;
    octave_scale *= lacunarity;
  }
  return kind == 1 && normalize ? 0.5f + 0.5f * sum / total : sum;
}

float3 tile_noise(float4 p, int dims, int axes, float scale, int kind, float detail,
                  float roughness, float lacunarity, float offset, float gain,
                  float distortion, bool normalize, bool color)
{
  /* p is the local coordinate; fold enabled axes into one period before any other math. */
  for (int a = 0; a < dims; ++a) {
    if ((axes & (1 << a)) != 0) {
      p[a] = bl_tile_wrap_period(p[a]);
    }
  }
  if (distortion != 0.0f && scale != 0.0f) {
    /* Periodic distortion field, sampled before deforming the coordinate. */
    float4 original = p;
    for (int a = 0; a < dims; ++a) {
      float4 seed = random_vec4_offset(float(a));
      float field = tile_perlin(original, dims, axes, scale, scale, 1.0f, seed);
      p[a] += distortion * field / scale;
    }
  }
  float3 result = float3(0.0f, 0.0f, 0.0f);
  for (int channel = 0; channel < (color ? 3 : 1); ++channel) {
    float4 seed = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (channel != 0) {
      seed = random_vec4_offset(float(dims + channel - 1));
    }
    result[channel] = tile_fractal(p, dims, axes, scale, kind, detail, roughness,
                                   lacunarity, offset, gain, normalize, seed);
  }
  return result;
}

/* Templated random offset resolution based on coordinate type */

template<typename T> T random_offset(float /*seed*/)
{
  return T(0);
}

template<> float random_offset<float>(float seed)
{
  return random_float_offset(seed);
}
template<> float2 random_offset<float2>(float seed)
{
  return random_vec2_offset(seed);
}
template<> float3 random_offset<float3>(float seed)
{
  return random_vec3_offset(seed);
}
template<> float4 random_offset<float4>(float seed)
{
  return random_vec4_offset(seed);
}

float distort_point(float p, float distortion)
{
  if (distortion != 0.0f) {
    p += snoise(p + random_float_offset(0.0f)) * distortion;
  }
  return p;
}

float2 distort_point(float2 p, float distortion)
{
  if (distortion != 0.0f) {
    p += float2(snoise(p + random_vec2_offset(0.0f)) * distortion,
                snoise(p + random_vec2_offset(1.0f)) * distortion);
  }
  return p;
}

float3 distort_point(float3 p, float distortion)
{
  if (distortion != 0.0f) {
    p += float3(snoise(p + random_vec3_offset(0.0f)) * distortion,
                snoise(p + random_vec3_offset(1.0f)) * distortion,
                snoise(p + random_vec3_offset(2.0f)) * distortion);
  }
  return p;
}

float4 distort_point(float4 p, float distortion)
{
  if (distortion != 0.0f) {
    p += float4(snoise(p + random_vec4_offset(0.0f)) * distortion,
                snoise(p + random_vec4_offset(1.0f)) * distortion,
                snoise(p + random_vec4_offset(2.0f)) * distortion,
                snoise(p + random_vec4_offset(3.0f)) * distortion);
  }
  return p;
}

/* Used to offset the color seed to not overlap with the distort_point seeds. */

float color_seed_offset(float /*co*/)
{
  return 1.0f;
}
float color_seed_offset(float2 /*co*/)
{
  return 2.0f;
}
float color_seed_offset(float3 /*co*/)
{
  return 3.0f;
}
float color_seed_offset(float4 /*co*/)
{
  return 4.0f;
}

/* Noise functor wrappers. */

template<typename T> struct NoiseFBM {
  static float noise_fn(T co,
                        float detail,
                        float roughness,
                        float lacunarity,
                        float offset,
                        float gain,
                        bool normalize)
  {
    return noise_fbm(co, detail, roughness, lacunarity, offset, gain, normalize);
  }
};

template struct NoiseFBM<float>;
template struct NoiseFBM<float2>;
template struct NoiseFBM<float3>;
template struct NoiseFBM<float4>;

template<typename T> struct NoiseMultiFractal {
  static float noise_fn(T co,
                        float detail,
                        float roughness,
                        float lacunarity,
                        float offset,
                        float gain,
                        bool normalize)
  {
    return noise_multi_fractal(co, detail, roughness, lacunarity, offset, gain, normalize);
  }
};

template struct NoiseMultiFractal<float>;
template struct NoiseMultiFractal<float2>;
template struct NoiseMultiFractal<float3>;
template struct NoiseMultiFractal<float4>;

template<typename T> struct NoiseHeteroTerrain {
  static float noise_fn(T co,
                        float detail,
                        float roughness,
                        float lacunarity,
                        float offset,
                        float gain,
                        bool normalize)
  {
    return noise_hetero_terrain(co, detail, roughness, lacunarity, offset, gain, normalize);
  }
};

template struct NoiseHeteroTerrain<float>;
template struct NoiseHeteroTerrain<float2>;
template struct NoiseHeteroTerrain<float3>;
template struct NoiseHeteroTerrain<float4>;

template<typename T> struct NoiseHybridMultiFractal {
  static float noise_fn(T co,
                        float detail,
                        float roughness,
                        float lacunarity,
                        float offset,
                        float gain,
                        bool normalize)
  {
    return noise_hybrid_multi_fractal(co, detail, roughness, lacunarity, offset, gain, normalize);
  }
};

template struct NoiseHybridMultiFractal<float>;
template struct NoiseHybridMultiFractal<float2>;
template struct NoiseHybridMultiFractal<float3>;
template struct NoiseHybridMultiFractal<float4>;

template<typename T> struct NoiseRidgedMultiFractal {
  static float noise_fn(T co,
                        float detail,
                        float roughness,
                        float lacunarity,
                        float offset,
                        float gain,
                        bool normalize)
  {
    return noise_ridged_multi_fractal(co, detail, roughness, lacunarity, offset, gain, normalize);
  }
};

template struct NoiseRidgedMultiFractal<float>;
template struct NoiseRidgedMultiFractal<float2>;
template struct NoiseRidgedMultiFractal<float3>;
template struct NoiseRidgedMultiFractal<float4>;

/* Unified Distortion Function Template. */

template<typename T, typename NoiseT>
void noise_fractal_distorted(T p,
                             float detail,
                             float roughness,
                             float lacunarity,
                             float offset,
                             float gain,
                             float distortion,
                             float normalize,
                             float compute_color,
                             float &value,
                             float4 &color)
{
  detail = clamp(detail, 0.0f, 15.0f);
  roughness = max(roughness, 0.0f);

  p = distort_point(p, distortion);

  bool norm = (normalize != 0.0f);
  value = NoiseT::noise_fn(p, detail, roughness, lacunarity, offset, gain, norm);

  if (compute_color != 0.0f) {
    float seed_base = color_seed_offset(p);
    color = float4(value,
                   NoiseT::noise_fn(p + random_offset<T>(seed_base + 0.0f),
                                    detail,
                                    roughness,
                                    lacunarity,
                                    offset,
                                    gain,
                                    norm),
                   NoiseT::noise_fn(p + random_offset<T>(seed_base + 1.0f),
                                    detail,
                                    roughness,
                                    lacunarity,
                                    offset,
                                    gain,
                                    norm),
                   1.0f);
  }
}

template void noise_fractal_distorted<float, NoiseFBM<float>>(
    float, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float2, NoiseFBM<float2>>(
    float2, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float3, NoiseFBM<float3>>(
    float3, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float4, NoiseFBM<float4>>(
    float4, float, float, float, float, float, float, float, float, float &, float4 &);

template void noise_fractal_distorted<float, NoiseMultiFractal<float>>(
    float, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float2, NoiseMultiFractal<float2>>(
    float2, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float3, NoiseMultiFractal<float3>>(
    float3, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float4, NoiseMultiFractal<float4>>(
    float4, float, float, float, float, float, float, float, float, float &, float4 &);

template void noise_fractal_distorted<float, NoiseHeteroTerrain<float>>(
    float, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float2, NoiseHeteroTerrain<float2>>(
    float2, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float3, NoiseHeteroTerrain<float3>>(
    float3, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float4, NoiseHeteroTerrain<float4>>(
    float4, float, float, float, float, float, float, float, float, float &, float4 &);

template void noise_fractal_distorted<float, NoiseHybridMultiFractal<float>>(
    float, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float2, NoiseHybridMultiFractal<float2>>(
    float2, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float3, NoiseHybridMultiFractal<float3>>(
    float3, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float4, NoiseHybridMultiFractal<float4>>(
    float4, float, float, float, float, float, float, float, float, float &, float4 &);

template void noise_fractal_distorted<float, NoiseRidgedMultiFractal<float>>(
    float, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float2, NoiseRidgedMultiFractal<float2>>(
    float2, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float3, NoiseRidgedMultiFractal<float3>>(
    float3, float, float, float, float, float, float, float, float, float &, float4 &);
template void noise_fractal_distorted<float4, NoiseRidgedMultiFractal<float4>>(
    float4, float, float, float, float, float, float, float, float, float &, float4 &);

/* Noise fBM */

[[node]]
void node_noise_tex_fbm_1d(float3 /*co*/,
                           float w,
                           float scale,
                           float detail,
                           float roughness,
                           float lacunarity,
                           float offset,
                           float gain,
                           float distortion,
                           float normalize,
                           float compute_color,
                           float &value,
                           float4 &color)
{
  noise_fractal_distorted<float, NoiseFBM<float>>(w * scale,
                                                  detail,
                                                  roughness,
                                                  lacunarity,
                                                  offset,
                                                  gain,
                                                  distortion,
                                                  normalize,
                                                  compute_color,
                                                  value,
                                                  color);
}

[[node]]
void node_noise_tex_fbm_2d(float3 co,
                           float /*w*/,
                           float scale,
                           float detail,
                           float roughness,
                           float lacunarity,
                           float offset,
                           float gain,
                           float distortion,
                           float normalize,
                           float compute_color,
                           float &value,
                           float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 2, int(normalize) >> 1,
                            scale, 1, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float2, NoiseFBM<float2>>(co.xy * scale,
                                                    detail,
                                                    roughness,
                                                    lacunarity,
                                                    offset,
                                                    gain,
                                                    distortion,
                                                    normalize,
                                                    compute_color,
                                                    value,
                                                    color);
}

[[node]]
void node_noise_tex_fbm_3d(float3 co,
                           float /*w*/,
                           float scale,
                           float detail,
                           float roughness,
                           float lacunarity,
                           float offset,
                           float gain,
                           float distortion,
                           float normalize,
                           float compute_color,
                           float &value,
                           float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 3, int(normalize) >> 1,
                            scale, 1, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float3, NoiseFBM<float3>>(co * scale,
                                                    detail,
                                                    roughness,
                                                    lacunarity,
                                                    offset,
                                                    gain,
                                                    distortion,
                                                    normalize,
                                                    compute_color,
                                                    value,
                                                    color);
}

[[node]]
void node_noise_tex_fbm_4d(float3 co,
                           float w,
                           float scale,
                           float detail,
                           float roughness,
                           float lacunarity,
                           float offset,
                           float gain,
                           float distortion,
                           float normalize,
                           float compute_color,
                           float &value,
                           float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, w), 4, int(normalize) >> 1,
                            scale, 1, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float4, NoiseFBM<float4>>(float4(co, w) * scale,
                                                    detail,
                                                    roughness,
                                                    lacunarity,
                                                    offset,
                                                    gain,
                                                    distortion,
                                                    normalize,
                                                    compute_color,
                                                    value,
                                                    color);
}

/* Noise Multi-fractal. */

[[node]]
void node_noise_tex_multi_fractal_1d(float3 /*co*/,
                                     float w,
                                     float scale,
                                     float detail,
                                     float roughness,
                                     float lacunarity,
                                     float offset,
                                     float gain,
                                     float distortion,
                                     float normalize,
                                     float compute_color,
                                     float &value,
                                     float4 &color)
{
  noise_fractal_distorted<float, NoiseMultiFractal<float>>(w * scale,
                                                           detail,
                                                           roughness,
                                                           lacunarity,
                                                           offset,
                                                           gain,
                                                           distortion,
                                                           normalize,
                                                           compute_color,
                                                           value,
                                                           color);
}

[[node]]
void node_noise_tex_multi_fractal_2d(float3 co,
                                     float /*w*/,
                                     float scale,
                                     float detail,
                                     float roughness,
                                     float lacunarity,
                                     float offset,
                                     float gain,
                                     float distortion,
                                     float normalize,
                                     float compute_color,
                                     float &value,
                                     float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 2, int(normalize) >> 1,
                            scale, 0, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float2, NoiseMultiFractal<float2>>(co.xy * scale,
                                                             detail,
                                                             roughness,
                                                             lacunarity,
                                                             offset,
                                                             gain,
                                                             distortion,
                                                             normalize,
                                                             compute_color,
                                                             value,
                                                             color);
}

[[node]]
void node_noise_tex_multi_fractal_3d(float3 co,
                                     float /*w*/,
                                     float scale,
                                     float detail,
                                     float roughness,
                                     float lacunarity,
                                     float offset,
                                     float gain,
                                     float distortion,
                                     float normalize,
                                     float compute_color,
                                     float &value,
                                     float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 3, int(normalize) >> 1,
                            scale, 0, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float3, NoiseMultiFractal<float3>>(co * scale,
                                                             detail,
                                                             roughness,
                                                             lacunarity,
                                                             offset,
                                                             gain,
                                                             distortion,
                                                             normalize,
                                                             compute_color,
                                                             value,
                                                             color);
}

[[node]]
void node_noise_tex_multi_fractal_4d(float3 co,
                                     float w,
                                     float scale,
                                     float detail,
                                     float roughness,
                                     float lacunarity,
                                     float offset,
                                     float gain,
                                     float distortion,
                                     float normalize,
                                     float compute_color,
                                     float &value,
                                     float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, w), 4, int(normalize) >> 1,
                            scale, 0, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float4, NoiseMultiFractal<float4>>(float4(co, w) * scale,
                                                             detail,
                                                             roughness,
                                                             lacunarity,
                                                             offset,
                                                             gain,
                                                             distortion,
                                                             normalize,
                                                             compute_color,
                                                             value,
                                                             color);
}

/* Noise Hetero Terrain */

[[node]]
void node_noise_tex_hetero_terrain_1d(float3 /*co*/,
                                      float w,
                                      float scale,
                                      float detail,
                                      float roughness,
                                      float lacunarity,
                                      float offset,
                                      float gain,
                                      float distortion,
                                      float normalize,
                                      float compute_color,
                                      float &value,
                                      float4 &color)
{
  noise_fractal_distorted<float, NoiseHeteroTerrain<float>>(w * scale,
                                                            detail,
                                                            roughness,
                                                            lacunarity,
                                                            offset,
                                                            gain,
                                                            distortion,
                                                            normalize,
                                                            compute_color,
                                                            value,
                                                            color);
}

[[node]]
void node_noise_tex_hetero_terrain_2d(float3 co,
                                      float /*w*/,
                                      float scale,
                                      float detail,
                                      float roughness,
                                      float lacunarity,
                                      float offset,
                                      float gain,
                                      float distortion,
                                      float normalize,
                                      float compute_color,
                                      float &value,
                                      float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 2, int(normalize) >> 1,
                            scale, 4, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float2, NoiseHeteroTerrain<float2>>(co.xy * scale,
                                                              detail,
                                                              roughness,
                                                              lacunarity,
                                                              offset,
                                                              gain,
                                                              distortion,
                                                              normalize,
                                                              compute_color,
                                                              value,
                                                              color);
}

[[node]]
void node_noise_tex_hetero_terrain_3d(float3 co,
                                      float /*w*/,
                                      float scale,
                                      float detail,
                                      float roughness,
                                      float lacunarity,
                                      float offset,
                                      float gain,
                                      float distortion,
                                      float normalize,
                                      float compute_color,
                                      float &value,
                                      float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 3, int(normalize) >> 1,
                            scale, 4, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float3, NoiseHeteroTerrain<float3>>(co * scale,
                                                              detail,
                                                              roughness,
                                                              lacunarity,
                                                              offset,
                                                              gain,
                                                              distortion,
                                                              normalize,
                                                              compute_color,
                                                              value,
                                                              color);
}

[[node]]
void node_noise_tex_hetero_terrain_4d(float3 co,
                                      float w,
                                      float scale,
                                      float detail,
                                      float roughness,
                                      float lacunarity,
                                      float offset,
                                      float gain,
                                      float distortion,
                                      float normalize,
                                      float compute_color,
                                      float &value,
                                      float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, w), 4, int(normalize) >> 1,
                            scale, 4, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float4, NoiseHeteroTerrain<float4>>(float4(co, w) * scale,
                                                              detail,
                                                              roughness,
                                                              lacunarity,
                                                              offset,
                                                              gain,
                                                              distortion,
                                                              normalize,
                                                              compute_color,
                                                              value,
                                                              color);
}

/* Noise Hybrid Multi-fractal. */

[[node]]
void node_noise_tex_hybrid_multi_fractal_1d(float3 /*co*/,
                                            float w,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  noise_fractal_distorted<float, NoiseHybridMultiFractal<float>>(w * scale,
                                                                 detail,
                                                                 roughness,
                                                                 lacunarity,
                                                                 offset,
                                                                 gain,
                                                                 distortion,
                                                                 normalize,
                                                                 compute_color,
                                                                 value,
                                                                 color);
}

[[node]]
void node_noise_tex_hybrid_multi_fractal_2d(float3 co,
                                            float /*w*/,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 2, int(normalize) >> 1,
                            scale, 2, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float2, NoiseHybridMultiFractal<float2>>(co.xy * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}

[[node]]
void node_noise_tex_hybrid_multi_fractal_3d(float3 co,
                                            float /*w*/,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 3, int(normalize) >> 1,
                            scale, 2, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float3, NoiseHybridMultiFractal<float3>>(co * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}

[[node]]
void node_noise_tex_hybrid_multi_fractal_4d(float3 co,
                                            float w,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, w), 4, int(normalize) >> 1,
                            scale, 2, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float4, NoiseHybridMultiFractal<float4>>(float4(co, w) * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}

/* Noise Ridged Multi-fractal. */

[[node]]
void node_noise_tex_ridged_multi_fractal_1d(float3 /*co*/,
                                            float w,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  noise_fractal_distorted<float, NoiseRidgedMultiFractal<float>>(w * scale,
                                                                 detail,
                                                                 roughness,
                                                                 lacunarity,
                                                                 offset,
                                                                 gain,
                                                                 distortion,
                                                                 normalize,
                                                                 compute_color,
                                                                 value,
                                                                 color);
}

[[node]]
void node_noise_tex_ridged_multi_fractal_2d(float3 co,
                                            float /*w*/,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 2, int(normalize) >> 1,
                            scale, 3, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float2, NoiseRidgedMultiFractal<float2>>(co.xy * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}

[[node]]
void node_noise_tex_ridged_multi_fractal_3d(float3 co,
                                            float /*w*/,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, 0.0f), 3, int(normalize) >> 1,
                            scale, 3, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float3, NoiseRidgedMultiFractal<float3>>(co * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}

[[node]]
void node_noise_tex_ridged_multi_fractal_4d(float3 co,
                                            float w,
                                            float scale,
                                            float detail,
                                            float roughness,
                                            float lacunarity,
                                            float offset,
                                            float gain,
                                            float distortion,
                                            float normalize,
                                            float compute_color,
                                            float &value,
                                            float4 &color)
{
  if (normalize >= 2.0f) {
    float3 rgb = tile_noise(float4(co, w), 4, int(normalize) >> 1,
                            scale, 3, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f),
                            lacunarity, offset, gain, distortion, (int(normalize) & 1) != 0,
                            compute_color != 0.0f);
    value = rgb.x;
    color = float4(rgb, 1.0f);
    return;
  }
  noise_fractal_distorted<float4, NoiseRidgedMultiFractal<float4>>(float4(co, w) * scale,
                                                                   detail,
                                                                   roughness,
                                                                   lacunarity,
                                                                   offset,
                                                                   gain,
                                                                   distortion,
                                                                   normalize,
                                                                   compute_color,
                                                                   value,
                                                                   color);
}
