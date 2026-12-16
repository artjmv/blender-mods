/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "eevee_bake_geometry.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "BLI_path_utils.hh"

#include "BLI_array.hh"
#include "BLI_math_base.hh"
#include "BLI_math_bits.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_utils.hh"
#include "BLI_span.hh"
#include "BLI_utildefines.hh"
#include "BLI_time.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"

#include "DNA_scene_types.h"

#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_uniform_buffer.hh"

#include "IMB_imbuf.hh"

#include "RE_bake.h"
#include "RE_engine.h"

#include "eevee_bake_curvature.hh"
#include "eevee_bake_sampling.hh"

namespace blender::eevee {

namespace {

struct GeometryReceiverAttr {
  float4 r0;
  float4 r1;
  float4 r2;
  bool valid = false;
};

static bool geometry_pixel_is_hit(const BakePixel &pixel,
                                  const int object_id,
                                  const int triangles_num)
{
  return pixel.object_id == object_id && pixel.primitive_id >= 0 &&
         pixel.primitive_id < triangles_num && !pixel.is_margin && pixel.uv[0] >= -1e-3f &&
         pixel.uv[1] >= -1e-3f && (pixel.uv[0] + pixel.uv[1]) <= 1.0f + 1e-3f;
}

static uint32_t geometry_hash(uint32_t a, uint32_t b, uint32_t c)
{
  uint32_t h = a * 73856093u ^ b * 19349663u ^ c * 83492791u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

/* Attribute interpolation matching the vertex rasterizer of the fragment path. */
struct GeometrySurface {
  Span<int3> tris;
  Span<int> corner_verts;
  Span<float3> positions;
  Span<float3> corner_normals;
  float4x4 object_to_world;
  float3x3 normal_matrix;
  bool projected;
  bool thickness;
};

static GeometryReceiverAttr geometry_receiver_eval(const GeometrySurface &surf,
                                                   const BakePixel &pixel)
{
  GeometryReceiverAttr out;
  if (pixel.primitive_id < 0 || pixel.primitive_id >= int(surf.tris.size()) || pixel.is_margin) {
    return out;
  }
  const float2 uv = float2(pixel.uv[0], pixel.uv[1]);
  if (uv.x < -1e-5f || uv.y < -1e-5f || uv.x + uv.y > 1.0f + 1e-5f) {
    return out;
  }
  const float u = std::clamp(uv.x, 0.0f, 1.0f);
  const float v = std::clamp(uv.y, 0.0f, 1.0f - u);
  const float w = 1.0f - u - v;
  const int3 tri = surf.tris[pixel.primitive_id];
  const int c0 = tri[0], c1 = tri[1], c2 = tri[2];
  const float3 p0 = surf.positions[surf.corner_verts[c0]];
  const float3 p1 = surf.positions[surf.corner_verts[c1]];
  const float3 p2 = surf.positions[surf.corner_verts[c2]];
  const float3 p_local = p0 * u + p1 * v + p2 * w;
  const float3 p_world = math::transform_point(surf.object_to_world, p_local);

  const float3 n0 = math::normalize(surf.normal_matrix * surf.corner_normals[c0]);
  const float3 n1 = math::normalize(surf.normal_matrix * surf.corner_normals[c1]);
  const float3 n2 = math::normalize(surf.normal_matrix * surf.corner_normals[c2]);
  float3 smooth = n0 * u + n1 * v + n2 * w;
  float3 geom = math::cross(p1 - p0, p2 - p0);
  if (math::length_squared(geom) < 1e-20f) {
    return out;
  }
  geom = math::normalize(surf.normal_matrix * geom);
  if (math::length_squared(smooth) < 1e-20f) {
    smooth = geom;
  }
  else {
    smooth = math::normalize(smooth);
  }
  out.r0 = float4(p_world, 0.0f);
  out.r1 = float4(smooth, 0.0f);
  out.r2 = float4(geom, 0.0f);
  out.valid = true;
  return out;
}

}  // namespace

void bake_geometry_uniform_fill(CurvatureUniform &uni,
                                const Scene &scene,
                                const float4x4 &object_to_world,
                                const BakeCurvatureBvh &bvh,
                                const BakeImage &image,
                                const bool thickness,
                                const bool smooth_normals,
                                const float batch_start,
                                const float batch_size,
                                const float min_samples,
                                const float threshold,
                                const uint32_t seed,
                                const bool progressive,
                                const bool adaptive)
{
  const SceneEEVEE &eevee = scene.eevee;
  uni = {};
  uni.model_matrix = object_to_world;
  if (thickness) {
    /* Thickness stores its BVH in the linear (translation-free) source space. */
    uni.model_matrix.location() = float3(0.0f);
    const float diagonal = math::length(bvh.tree[1].xyz() - bvh.tree[0].xyz());
    const float scale = eevee.use_bake_thickness_relative ? diagonal : 1.0f;
    const float sine = sinf(0.5f * eevee.bake_thickness_spread);
    const int samples = sine == 0.0f ? 1 : std::max(eevee.bake_thickness_samples, 1);
    uni.params0 = float4(image.uv_offset[0],
                         image.uv_offset[1],
                         float(bvh.tree.size()),
                         float(samples));
    uni.params1 = float4(eevee.bake_thickness_min_distance * scale,
                         std::max(eevee.bake_thickness_max_distance * scale, 1e-30f),
                         sine * sine,
                         float(smooth_normals));
    uni.params2.x = float(eevee.use_bake_thickness_invert);
  }
  else {
    const bool relative = eevee.use_bake_curvature_relative != 0;
    const auto resolve_radius = [&](const float value) {
      const float radius = relative ? value * bvh.max_extent : value;
      return std::max(radius, std::max(bvh.max_extent * 1e-5f, 1e-6f));
    };
    const float radius = resolve_radius(eevee.bake_curvature_radius);
    const float radius_fine = resolve_radius(eevee.bake_curvature_fine_radius);
    const float radius_medium = resolve_radius(eevee.bake_curvature_medium_radius);
    const float radius_large = resolve_radius(eevee.bake_curvature_large_radius);
    const bool multiscale = eevee.use_bake_curvature_multiscale != 0;
    uni.params0 = float4(image.uv_offset[0],
                         image.uv_offset[1],
                         float(eevee.bake_curvature_mode),
                         float(clamp_i(eevee.bake_curvature_samples, 1, 1024)));
    uni.params1 = float4(radius,
                         eevee.bake_curvature_intensity,
                         eevee.bake_curvature_contrast,
                         eevee.bake_curvature_bias);
    uni.params2 = float4(eevee.bake_curvature_convex_intensity,
                         eevee.bake_curvature_concave_intensity,
                         eevee.use_bake_curvature_invert ? 1.0f : 0.0f,
                         multiscale ? 1.0f : 0.0f);
    uni.params3 = float4(radius_fine, radius_medium, radius_large, float(bvh.tree.size()));
    uni.params4 = float4(eevee.bake_curvature_fine_weight,
                         eevee.bake_curvature_medium_weight,
                         eevee.bake_curvature_large_weight,
                         smooth_normals ? 1.0f : 0.0f);
  }
  uni.params5 = float4(batch_start, batch_size, min_samples, progressive ? 1.0f : 0.0f);
  uni.params6 = float4(threshold, uint_as_float(seed), adaptive ? 1.0f : 0.0f, 0.0f);
}

bool bake_geometry_adaptive_trace(const BakeGeometryAdaptiveParams &params)
{
  const Object &object = *params.object;
  const Mesh &mesh = *params.mesh;
  const BakeCurvatureBvh &bvh = *params.bvh;
  const SceneEEVEE &eevee = params.scene->eevee;
  const BakeImage &image = *params.image;
  const BakeSamplingConfig &sampling = *params.sampling;
  if (params.targets == nullptr) {
    return false;
  }

  const Span<int3> tris = mesh.corner_tris();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  const Span<float3> corner_normals = bvh.corner_normals.is_empty() ?
                                          mesh.corner_normals() :
                                          Span<float3>(bvh.corner_normals);

  GeometrySurface surf;
  surf.tris = tris;
  surf.corner_verts = corner_verts;
  surf.positions = positions;
  surf.corner_normals = corner_normals;
  surf.object_to_world = float4x4(object.object_to_world());
  surf.normal_matrix = math::transpose(float3x3(object.world_to_object()));
  surf.projected = params.projected;
  surf.thickness = params.thickness;
  if (params.thickness) {
    surf.object_to_world.location() = float3(0.0f);
  }

  const Mesh *mesh_mut = params.mesh;
  const int aa = std::clamp(params.aa, 1, 8);
  const int grid = aa * aa;
  const int width = params.width;
  const int height = params.height;
  if (width <= 0 || height <= 0) {
    return true;
  }
  /* One strip holds at most BAKE_GEOMETRY_CHUNK receivers (sub-pixels). */
  if (int64_t(width) * grid > BAKE_GEOMETRY_CHUNK) {
    return false;
  }
  const int rows_per_strip = std::max(1, int(BAKE_GEOMETRY_CHUNK / (int64_t(width) * grid)));

  gpu::Shader *shader = GPU_shader_create_from_info_name(
      params.thickness ? "eevee_bake_geometry_thickness_adaptive" :
                         "eevee_bake_geometry_curvature_adaptive");
  if (shader == nullptr) {
    return false;
  }
  const int tree_binding = 0;
  const int receivers_binding = 1;
  const int state_binding = 2;
  const int values_binding = 3;

  const int batch = std::max(sampling.batch, 1);
  const int max_samples = std::max(sampling.max_samples, 2);
  const int min_samples = std::clamp(sampling.min_samples, 2, max_samples);
  const bool multiscale = !params.thickness && eevee.use_bake_curvature_multiscale != 0;
  const int scale_count = multiscale ?
                              ((eevee.bake_curvature_fine_weight > 0.0f ? 1 : 0) +
                               (eevee.bake_curvature_medium_weight > 0.0f ? 1 : 0) +
                               (eevee.bake_curvature_large_weight > 0.0f ? 1 : 0)) :
                              1;
  const int active_scales = std::max(scale_count, 1);
  const float normal_cos_tolerance = 0.99985f; /* ~1 degree. */

  gpu::StorageBuf *tree_buf = GPU_storagebuf_create_ex(bvh.tree.size() * sizeof(float4),
                                                       bvh.tree.data(),
                                                       GPU_USAGE_STATIC,
                                                       "Bake geometry tree");
  BLI_SCOPED_DEFER([&]() {
    GPU_storagebuf_free(tree_buf);
    GPU_shader_free(shader);
  });

  Array<GeometryReceiverAttr> attrs(grid);
  Array<BakePixel> strip_pixels;
  if (!params.projected) {
    strip_pixels.reinitialize(int64_t(width) * aa * std::min(rows_per_strip, height) * aa);
  }
  struct StripBuffers {
    Array<float4> receivers;
    Array<int> texel_first;
    Array<int> texel_count;
    Array<int> texel_valid;
    Array<int> texel_index;
    Array<float4> values;
    int receiver_count = 0;
  };

  if (params.stats) {
    params.stats->texels += int64_t(width) * int64_t(height);
  }

  const int strip_count = (height + rows_per_strip - 1) / rows_per_strip;
  int strip_number = 0;
  for (int sy0 = 0; sy0 < height; sy0 += rows_per_strip, strip_number++) {
    const int rows = std::min(rows_per_strip, height - sy0);
    int64_t receivers_num = 0;
    if (!params.projected) {
      /* Rasterize the UV triangles at the AA resolution for this row strip. This gives every
       * sub-pixel its own owning triangle and barycentrics, matching the coverage the fixed
       * GPU rasterizer produces across triangle boundaries within the UV island. */
      BakeTargets window = *params.targets;
      window.images.clear();
      BakeImage wimage = image;
      wimage.width = width * aa;
      wimage.height = rows * aa;
      wimage.offset = 0;
      window.images.append(wimage);
      window.raster_width = width * aa;
      window.raster_height = height * aa;
      window.raster_x = 0;
      window.raster_y = sy0 * aa;
      window.pixels_num = width * aa * rows * aa;
      window.result = nullptr;
      window.coverage = nullptr;
      const int64_t sub_count = int64_t(width) * aa * rows * aa;
      strip_pixels.reinitialize(sub_count);
      RE_bake_pixels_populate(const_cast<Mesh *>(mesh_mut),
                              strip_pixels.data(),
                              size_t(sub_count),
                              &window,
                              params.targets->uv_layer,
                              0);
    }
    const int chunk_size = width * rows;
    StripBuffers chunk;
    chunk.texel_first.reinitialize(chunk_size);
    chunk.texel_count.reinitialize(chunk_size);
    chunk.texel_valid.reinitialize(chunk_size);
    chunk.texel_index.reinitialize(chunk_size);
    Vector<float4> receivers;
    receivers.reserve(int64_t(chunk_size) * std::min(grid, 4));
    const double time_setup_start = BLI_time_now_seconds();
    const int sub_w = width * aa;
    for (int ty = 0; ty < rows; ty++) {
      const int y = sy0 + ty;
      for (int tx = 0; tx < width; tx++) {
        const int t = ty * width + tx;
        const int texel_index = y * width + tx;
        chunk.texel_index[t] = texel_index;
        int valid_count = 0;
        const bool projected_hit = params.projected ?
                                       geometry_pixel_is_hit(params.pixels[texel_index],
                                                             params.object_id,
                                                             int(tris.size())) :
                                       true;
        if (projected_hit) {
          for (int sub = 0; sub < grid; sub++) {
            if (params.projected) {
              attrs[sub] = geometry_receiver_eval(surf, params.pixels[texel_index]);
              if (attrs[sub].valid && grid > 1) {
                attrs[sub].valid = false;
              }
            }
            else {
              const int sx = sub % aa;
              const int sy = sub / aa;
              const BakePixel &sp = strip_pixels[(ty * aa + sy) * sub_w + (tx * aa + sx)];
              attrs[sub] = geometry_receiver_eval(surf, sp);
            }
            if (attrs[sub].valid) {
              valid_count++;
            }
          }
        }
        bool refine = !params.adaptive_aa;
        if (params.adaptive_aa && valid_count > 0) {
          if (valid_count < grid) {
            refine = true;
          }
          else {
            const GeometryReceiverAttr &ref = attrs[0];
            for (int sub = 1; sub < grid; sub++) {
              const float3 n0 = params.smooth_normals ?
                                    math::normalize(float3(ref.r1.x, ref.r1.y, ref.r1.z)) :
                                    math::normalize(float3(ref.r2.x, ref.r2.y, ref.r2.z));
              const float3 n1 = params.smooth_normals ?
                                    math::normalize(float3(attrs[sub].r1.x,
                                                           attrs[sub].r1.y,
                                                           attrs[sub].r1.z)) :
                                    math::normalize(float3(attrs[sub].r2.x,
                                                           attrs[sub].r2.y,
                                                           attrs[sub].r2.z));
              if (math::dot(n0, n1) < normal_cos_tolerance) {
                refine = true;
                break;
              }
            }
          }
        }
        chunk.texel_valid[t] = valid_count;
        chunk.texel_first[t] = int(receivers.size() / 3);
        int added = 0;
        if (valid_count > 0) {
          if (refine) {
            for (int sub = 0; sub < grid; sub++) {
              if (!attrs[sub].valid) {
                continue;
              }
              float4 r0 = attrs[sub].r0;
              r0.w = uint_as_float(geometry_hash(uint32_t(texel_index),
                                                 uint32_t(sub),
                                                 sampling.seed));
              receivers.append(r0);
              receivers.append(attrs[sub].r1);
              receivers.append(attrs[sub].r2);
              added++;
            }
          }
          else {
            const int cx = (aa - 1) / 2;
            int chosen = -1;
            for (int sub = 0; sub < grid; sub++) {
              const int sx = sub % aa;
              const int sy = sub / aa;
              if (attrs[sub].valid && sx == cx && sy == cx) {
                chosen = sub;
                break;
              }
            }
            if (chosen < 0) {
              chosen = 0;
            }
            float4 r0 = attrs[chosen].r0;
            r0.w = uint_as_float(geometry_hash(uint32_t(texel_index), 0u, sampling.seed));
            receivers.append(r0);
            receivers.append(attrs[chosen].r1);
            receivers.append(attrs[chosen].r2);
            added = 1;
          }
        }
        chunk.texel_count[t] = added;
      }
    }
    receivers_num = receivers.size() / 3;
    chunk.receiver_count = int(receivers_num);
    if (params.stats) {
      params.stats->time_setup += BLI_time_now_seconds() - time_setup_start;
    }
    if (chunk.receiver_count <= 0) {
      if (params.coverage) {
        for (int t = 0; t < chunk_size; t++) {
          params.coverage[params.coverage_offset + uint32_t(chunk.texel_index[t])] = 0;
        }
      }
      if (params.progress) {
        params.progress(params.progress_user,
                        float(strip_number + 1) / float(strip_count));
      }
      continue;
    }

    chunk.receivers.reinitialize(receivers.size());
    std::copy(receivers.begin(), receivers.end(), chunk.receivers.begin());
    chunk.values.reinitialize(chunk.receiver_count);

    gpu::StorageBuf *recv_buf = GPU_storagebuf_create_ex(
        chunk.receivers.size() * sizeof(float4),
        chunk.receivers.data(),
        GPU_USAGE_STATIC,
        "Bake geometry receivers");
    gpu::StorageBuf *state_buf = GPU_storagebuf_create_ex(
        size_t(chunk.receiver_count) * 3 * sizeof(float4),
        nullptr,
        GPU_USAGE_DYNAMIC,
        "Bake geometry state");
    gpu::StorageBuf *value_buf = GPU_storagebuf_create_ex(
        chunk.values.size() * sizeof(float4),
        nullptr,
        GPU_USAGE_DYNAMIC,
        "Bake geometry values");

    CurvatureUniform uni;
    bake_geometry_uniform_fill(uni,
                               *params.scene,
                               float4x4(object.object_to_world()),
                               bvh,
                               image,
                               params.thickness,
                               params.smooth_normals,
                               0.0f,
                               float(batch),
                               float(min_samples),
                               sampling.threshold,
                               sampling.seed,
                               params.progressive,
                               true);

    GPU_shader_bind(shader);
    GPU_storagebuf_bind(tree_buf, tree_binding);
    GPU_storagebuf_bind(recv_buf, receivers_binding);
    GPU_storagebuf_bind(state_buf, state_binding);
    GPU_storagebuf_bind(value_buf, values_binding);
    GPU_shader_uniform_1i(shader, "geo_count", chunk.receiver_count);
    GPU_shader_uniform_1i(shader, "geo_batch_size", batch);
    GPU_shader_uniform_1i(shader, "geo_tree_size", int(bvh.tree.size()));
    GPU_shader_uniform_1i(shader, "geo_min_samples", min_samples);
    GPU_shader_uniform_1f(shader, "geo_threshold", sampling.threshold);
    if (params.thickness) {
      GPU_shader_uniform_1f(shader, "geo_min_distance", uni.params1.x);
      GPU_shader_uniform_1f(shader, "geo_max_distance", uni.params1.y);
      GPU_shader_uniform_1f(shader, "geo_sine2", uni.params1.z);
      GPU_shader_uniform_1i(shader, "geo_smooth", uni.params1.w > 0.5f ? 1 : 0);
      GPU_shader_uniform_1i(shader, "geo_invert", uni.params2.x > 0.5f ? 1 : 0);
    }
    else {
      GPU_shader_uniform_1i(shader, "geo_mode", int(uni.params0.z));
      GPU_shader_uniform_1f(shader, "geo_radius", uni.params1.x);
      GPU_shader_uniform_1f(shader, "geo_intensity", uni.params1.y);
      GPU_shader_uniform_1f(shader, "geo_contrast", uni.params1.z);
      GPU_shader_uniform_1f(shader, "geo_bias", uni.params1.w);
      GPU_shader_uniform_1f(shader, "geo_convex_intensity", uni.params2.x);
      GPU_shader_uniform_1f(shader, "geo_concave_intensity", uni.params2.y);
      GPU_shader_uniform_1i(shader, "geo_invert", uni.params2.z > 0.5f ? 1 : 0);
      GPU_shader_uniform_1i(shader, "geo_multiscale", uni.params2.w > 0.5f ? 1 : 0);
      GPU_shader_uniform_1f(shader, "geo_radius_fine", uni.params3.x);
      GPU_shader_uniform_1f(shader, "geo_radius_medium", uni.params3.y);
      GPU_shader_uniform_1f(shader, "geo_radius_large", uni.params3.z);
      GPU_shader_uniform_1f(shader, "geo_weight_fine", uni.params4.x);
      GPU_shader_uniform_1f(shader, "geo_weight_medium", uni.params4.y);
      GPU_shader_uniform_1f(shader, "geo_weight_large", uni.params4.z);
      GPU_shader_uniform_1i(shader, "geo_smooth", uni.params4.w > 0.5f ? 1 : 0);
    }

    const double time_eval_start = BLI_time_now_seconds();
    bool canceled = false;
    for (int batch_start = 0; batch_start < max_samples; batch_start += batch) {
      if (params.engine && RE_engine_test_break(params.engine)) {
        canceled = true;
        break;
      }
      const int batch_size = std::min(batch, max_samples - batch_start);
      GPU_shader_uniform_1i(shader, "geo_batch_start", batch_start);
      GPU_shader_uniform_1i(shader, "geo_batch_size", batch_size);
      GPU_compute_dispatch(shader, (chunk.receiver_count + 63) / 64, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
      if (params.progress) {
        const double strip_fraction = (double(strip_number) +
                                       double(batch_start + batch_size) / double(max_samples)) /
                                      double(strip_count);
        params.progress(params.progress_user, float(strip_fraction));
      }
    }
    if (canceled) {
      GPU_storagebuf_unbind(recv_buf);
      GPU_storagebuf_unbind(state_buf);
      GPU_storagebuf_unbind(value_buf);
      GPU_storagebuf_free(recv_buf);
      GPU_storagebuf_free(state_buf);
      GPU_storagebuf_free(value_buf);
      return false;
    }
    GPU_storagebuf_read(value_buf, chunk.values.data());
    if (params.stats) {
      params.stats->time_eval += BLI_time_now_seconds() - time_eval_start;
    }

    const double time_resolve_start = BLI_time_now_seconds();
    for (int t = 0; t < chunk_size; t++) {
      const int texel_index = chunk.texel_index[t];
      const int count = chunk.texel_count[t];
      const int first = chunk.texel_first[t];
      const bool covered = chunk.texel_valid[t] > 0;
      if (params.coverage) {
        params.coverage[params.coverage_offset + uint32_t(texel_index)] =
            covered ? FILTER_MASK_USED : 0;
      }
      if (count <= 0) {
        continue;
      }
      float4 accumulated = float4(0.0f);
      for (int r = 0; r < count; r++) {
        accumulated += chunk.values[first + r];
      }
      accumulated /= float(count);
      float *dst = params.result + int64_t(texel_index) * params.channels_num;
      dst[0] = accumulated.x;
      dst[1] = accumulated.y;
      dst[2] = accumulated.z;
      if (params.channels_num > 3) {
        dst[3] = 1.0f;
      }
      if (params.stats) {
        for (int r = 0; r < count; r++) {
          const float4 value = chunk.values[first + r];
          params.stats->receivers++;
          params.stats->rays_executed += int64_t(value.y);
          params.stats->rays_requested += int64_t(max_samples) * active_scales;
          if (value.z > 0.5f) {
            params.stats->receivers_converged++;
          }
          else {
            params.stats->receivers_max++;
          }
        }
      }
    }
    if (params.stats) {
      params.stats->time_resolve += BLI_time_now_seconds() - time_resolve_start;
    }

    GPU_storagebuf_unbind(recv_buf);
    GPU_storagebuf_unbind(state_buf);
    GPU_storagebuf_unbind(value_buf);
    GPU_storagebuf_free(recv_buf);
    GPU_storagebuf_free(state_buf);
    GPU_storagebuf_free(value_buf);
    GPU_shader_unbind();
  }
  return true;
}

}  // namespace blender::eevee
