/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "eevee_bake_visibility.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_math_bits.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_path_utils.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_bvhutils.hh"
#include "BKE_global.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_context.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "BLI_threads.hh"
#include "BLI_time.hh"
#include "DNA_scene_types.h"

#include "DRW_engine.hh"
#include "RE_bake.h"
#include "RE_engine.h"

#include "eevee_bake_shared.hh"
#include "eevee_instance.hh"

namespace blender::eevee {

namespace {
struct BakeTriangle {
  float3 a, b, c;
};

static Vector<BakeTriangle> bake_scene_triangles(Depsgraph *depsgraph,
                                                 const int hide_flag,
                                                 const Bounds<float3> *region = nullptr,
                                                 const Object *only_object = nullptr)
{
  Vector<BakeTriangle> triangles;
  DEGObjectIterSettings settings = {};
  settings.depsgraph = depsgraph;
  settings.flags = DEG_OBJECT_ITER_FOR_RENDER_ENGINE_FLAGS;
  DEG_OBJECT_ITER_BEGIN (&settings, ob) {
    if (ob->type != OB_MESH || (ob->visibility_flag & hide_flag)) {
      continue;
    }
    if (only_object && ob != only_object) {
      continue;
    }
    const Mesh *mesh = BKE_object_get_evaluated_mesh(ob);
    if (!mesh) {
      continue;
    }
    const Span<float3> vertices = mesh->vert_positions();
    const Span<int> corners = mesh->corner_verts();
    const auto world = [&](const int corner) {
      return math::transform_point(ob->object_to_world(), vertices[corners[corner]]);
    };
    for (const int3 tri : mesh->corner_tris()) {
      const BakeTriangle t{world(tri.x), world(tri.y), world(tri.z)};
      if (region) {
        const Bounds<float3> box(math::min(t.a, math::min(t.b, t.c)),
                                 math::max(t.a, math::max(t.b, t.c)));
        /* Include zero-thickness bounds of axis-aligned faces. */
        if (math::reduce_min(box.max - region->min) < 0.0f ||
            math::reduce_min(region->max - box.min) < 0.0f)
        {
          continue;
        }
      }
      triangles.append(t);
    }
  }
  DEG_OBJECT_ITER_END;
  return triangles;
}

/* Pack the two child nodes immediately after their parent. Leaves store triangle origins
 * and edges instead. The escape offset lets divergent GPU rays skip a whole branch. */
static void bake_visibility_pack(MutableSpan<BakeTriangle> triangles, Vector<float4> &tree)
{
  float3 lo(FLT_MAX), hi(-FLT_MAX);
  for (const BakeTriangle &t : triangles) {
    lo = math::min(lo, math::min(t.a, math::min(t.b, t.c)));
    hi = math::max(hi, math::max(t.a, math::max(t.b, t.c)));
  }
  const int node = tree.size();
  const bool leaf = triangles.size() <= 4;
  tree.append(float4(lo, 0.0f));
  tree.append(float4(hi, leaf ? float(triangles.size()) : 0.0f));
  if (leaf) {
    for (const BakeTriangle &t : triangles) {
      tree.append(float4(t.a, 0.0f));
      tree.append(float4(t.b - t.a, 0.0f));
      tree.append(float4(t.c - t.a, 0.0f));
    }
  }
  else {
    const float3 size = hi - lo;
    const int axis = size.x > size.y ? (size.x > size.z ? 0 : 2) : (size.y > size.z ? 1 : 2);
    const int split = triangles.size() / 2;
    std::nth_element(triangles.begin(), triangles.begin() + split, triangles.end(),
                     [axis](const BakeTriangle &a, const BakeTriangle &b) {
                       return a.a[axis] + a.b[axis] + a.c[axis] <
                              b.a[axis] + b.b[axis] + b.c[axis];
                     });
    bake_visibility_pack(triangles.take_front(split), tree);
    bake_visibility_pack(triangles.drop_front(split), tree);
  }
  tree[node].w = uint_as_float(uint(tree.size()));
}

/** Pack the requested scene triangles into the shared GPU BVH layout. */
static bool bake_scene_bvh_pack(Depsgraph *depsgraph,
                                const int hide_flag,
                                const Bounds<float3> *region,
                                const Object *only_object,
                                Vector<float4> &tree)
{
  Vector<BakeTriangle> triangles = bake_scene_triangles(depsgraph, hide_flag, region, only_object);
  if (triangles.is_empty() ||
      size_t(triangles.size()) * 5 * sizeof(float4) > GPU_max_storage_buffer_size())
  {
    return false;
  }
  tree.clear();
  tree.reserve(5 * triangles.size());
  bake_visibility_pack(triangles.as_mutable_span(), tree);
  return true;
}

template<typename Prepare, typename Resolve>
static bool bake_visibility_trace(Depsgraph *depsgraph,
                                  const int hide_flag,
                                  const Bounds<float3> *region,
                                  const Object *only_object,
                                  const int64_t length,
                                  const int samples,
                                  const float radius,
                                  const float min_distance,
                                  const float spread_cos,
                                  const int mode,
                                  RenderEngine *render,
                                  Prepare prepare,
                                  Resolve resolve)
{
  Vector<float4> tree;
  if (!bake_scene_bvh_pack(depsgraph, hide_flag, region, only_object, tree)) {
    return false;
  }
  gpu::Shader *shader = GPU_shader_create_from_info_name("eevee_bake_visibility");
  if (!shader) {
    return false;
  }
  /* Modes with a directional moment write two float4 per request. */
  const int output_stride = mode == 0 ? 1 : 2;
  /* Bound both the working set and the time spent in any one compute dispatch. */
  const int capacity = std::min<int64_t>(length, std::clamp((1 << 23) / samples, 64, 1 << 18));
  Array<float4> hits(2 * capacity);
  Array<float4> output(int64_t(capacity) * output_stride);
  gpu::StorageBuf *nodes = GPU_storagebuf_create_ex(
      tree.size() * sizeof(float4), tree.data(), GPU_USAGE_STATIC, "Bake visibility tree");
  gpu::StorageBuf *input = GPU_storagebuf_create_ex(
      hits.size() * sizeof(float4), nullptr, GPU_USAGE_DYNAMIC, "Bake receivers");
  gpu::StorageBuf *values = GPU_storagebuf_create_ex(
      output.size() * sizeof(float4), nullptr, GPU_USAGE_DYNAMIC, "Bake visibility");
  GPU_shader_bind(shader);
  GPU_storagebuf_bind(nodes, 0);
  GPU_storagebuf_bind(input, 1);
  GPU_storagebuf_bind(values, 2);
  GPU_shader_uniform_1i(shader, "visibility_size", tree.size());
  GPU_shader_uniform_1i(shader, "visibility_samples", samples);
  GPU_shader_uniform_1f(shader, "visibility_radius", radius);
  GPU_shader_uniform_1f(shader, "visibility_min_distance", min_distance);
  GPU_shader_uniform_1f(shader, "visibility_spread_cos", spread_cos);
  GPU_shader_uniform_1i(shader, "visibility_mode", mode);
  const bool interactive = render && !BLI_thread_is_main();
  double last_yield = BLI_time_now_seconds();
  for (int64_t base = 0; base < length; base += capacity) {
    if (render && RE_engine_test_break(render)) {
      for (gpu::StorageBuf *buf : {nodes, input, values}) {
        GPU_storagebuf_unbind(buf);
        GPU_storagebuf_free(buf);
      }
      GPU_shader_unbind();
      GPU_shader_free(shader);
      return false;
    }
    const int count = std::min<int64_t>(capacity, length - base);
    threading::parallel_for(IndexRange(count), 2048, [&](IndexRange range) {
      for (const int i : range) {
        prepare(base + i, hits[2 * i], hits[2 * i + 1]);
      }
    });
    GPU_storagebuf_update(input, hits.data());
    GPU_shader_uniform_1i(shader, "visibility_count", count);
    GPU_compute_dispatch(shader, (count + 63) / 64, 1, 1);
    GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);
    GPU_storagebuf_read(values, output.data());
    for (const int i : IndexRange(count)) {
      const int64_t out = int64_t(i) * output_stride;
      resolve(base + i, output[out],
              output_stride > 1 ? output[out + 1] : float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
    if (render) {
      if (interactive && BLI_time_now_seconds() - last_yield >= 0.1) {
        GPU_finish();
        GPU_render_step();
        DRW_render_context_disable(render->re);
        DRW_render_context_enable(render->re);
        last_yield = BLI_time_now_seconds();
        GPU_render_step();
      }
    }
  }
  for (gpu::StorageBuf *buf : {nodes, input, values}) {
    GPU_storagebuf_unbind(buf);
    GPU_storagebuf_free(buf);
  }
  GPU_shader_unbind();
  GPU_shader_free(shader);
  return true;
}

static bool bake_shadow_visibility_gpu(Depsgraph *depsgraph,
                                       Span<float3> positions,
                                       Span<float3> normals,
                                       Span<int> indices,
                                       const int samples,
                                       const float radius,
                                       const float bias,
                                       RenderEngine *render,
                                       MutableSpan<float4> result)
{
  Bounds<float3> region = *bounds::min_max(positions);
  region.pad(radius);
  const auto prepare = [&](int i, float4 &origin, float4 &normal) {
    const float angle = noise::hash_to_float(indices[i], 0u) * float(2.0 * M_PI);
    origin = float4(positions[i] + normals[i] * bias, angle);
    normal = float4(normals[i], noise::hash_to_float(indices[i], 1u));
  };
  const auto resolve = [&](int i, float4 value, float4 /*extra*/) { result[indices[i]] = value; };
  return bake_visibility_trace(depsgraph,
                               OB_HIDE_PROBE_VOLUME,
                               &region,
                               nullptr,
                               positions.size(),
                               samples,
                               radius,
                               0.0f,
                               0.0f,
                               0,
                               render,
                               prepare,
                               resolve);
}

/** Only filter incident light between mutually visible receivers. Normal and plane tests alone
 * cannot distinguish two points on the same floor separated by an intersecting wall. */
class TextureBakeVisibility {
  Vector<BakeTriangle> triangles_;
  std::unique_ptr<BVHTree, BVHTreeDeleter> tree_;

  static void intersect(void *data, int index, const BVHTreeRay *ray, BVHTreeRayHit *hit)
  {
    const BakeTriangle &tri = static_cast<const BakeTriangle *>(data)[index];
    const float t = bke::bvhtree_ray_tri_intersection(ray, hit->dist, tri.a, tri.b, tri.c);
    if (t > 0.0f && t < hit->dist) {
      hit->index = index;
      hit->dist = t;
    }
  }

 public:
  void build(Depsgraph *depsgraph, const Span<float3> positions, const float radius)
  {
    Bounds<float3> region = *bounds::min_max(positions);
    region.pad(radius);
    triangles_ = bake_scene_triangles(depsgraph, OB_HIDE_PROBE_VOLUME, &region);
    if (triangles_.is_empty()) {
      return;
    }
    tree_.reset(BLI_bvhtree_new(triangles_.size(), 0.0f, 2, 6));
    for (const int i : triangles_.index_range()) {
      BLI_bvhtree_insert(tree_.get(), i, triangles_[i].a, 3);
    }
    BLI_bvhtree_balance(tree_.get());
  }

  bool blocked(const float3 start, const float3 end) const
  {
    if (!tree_) {
      return false;
    }
    float distance;
    const float3 direction = math::normalize_and_get_length(end - start, distance);
    if (distance == 0.0f) {
      return false;
    }
    BVHTreeRayHit hit{};
    hit.index = -1;
    hit.dist = distance;
    BLI_bvhtree_ray_cast(tree_.get(),
                         start,
                         direction,
                         0.0f,
                         &hit,
                         intersect,
                         const_cast<BakeTriangle *>(triangles_.data()));
    return hit.index != -1;
  }
};

/** Closed meshes only need one exit test. For meshes with boundary edges, check local
 * enclosure instead of discarding the entire caster because of a hole elsewhere. */
static bool bake_mesh_is_closed(const Mesh &mesh)
{
  Array<int> users(mesh.edges_num, 0);
  for (const int edge : mesh.corner_edges()) {
    users[edge]++;
  }
  for (const int count : users) {
    if (count != 0 && count != 2) {
      return false;
    }
  }
  return mesh.faces_num > 0;
}

}  // namespace

Vector<float4> bake_exit_tree(const Object &object, const Mesh &mesh)
{
  const double start = BLI_time_now_seconds();
  const float3x3 linear(object.object_to_world());
  const bool reverse = math::is_negative(linear);
  const Span<int> corners = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  Vector<BakeTriangle> triangles;
  triangles.reserve(mesh.corner_tris().size());
  for (const int3 tri : mesh.corner_tris()) {
    const float3 a = linear * positions[corners[tri.x]];
    const float3 b = linear * positions[corners[tri.y]];
    const float3 c = linear * positions[corners[tri.z]];
    triangles.append(BakeTriangle{a, reverse ? c : b, reverse ? b : c});
  }
  const double prepared = BLI_time_now_seconds();
  Vector<float4> tree;
  if (!triangles.is_empty()) {
    tree.reserve(5 * triangles.size());
    bake_visibility_pack(triangles.as_mutable_span(), tree);
  }
  if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
    printf("Thickness triangles=%d bytes=%lld prepare_ms=%.4f bvh_ms=%.4f\n",
           int(triangles.size()),
           static_cast<long long>(tree.size() * sizeof(float4)),
           (prepared - start) * 1000.0,
           (BLI_time_now_seconds() - prepared) * 1000.0);
  }
  return tree;
}

/** Normalize a moment, returning \a fallback when it carries no direction. */
static float3 safe_direction(const float3 &moment, const float3 &fallback)
{
  const float length = math::length(moment);
  if (!(length > 1e-20f)) {
    return fallback;
  }
  return moment / length;
}

bool bake_surface_ao(Depsgraph *depsgraph,
                     const Object &object,
                     const Mesh &mesh,
                     Span<BakePixel> pixels,
                     Span<int> indices,
                     const int aa,
                     const int samples,
                     const BakeAmbientVisibilitySettings &settings,
                     const int channels,
                     float *result)
{
  if (indices.is_empty()) {
    return true;
  }
  const Span<int3> tris = mesh.corner_tris();
  const Span<int> corners = mesh.corner_verts();
  const Span<float3> vertices = mesh.vert_positions();
  const Span<float3> normals = mesh.corner_normals();
  const float3x3 normal_matrix = math::transpose(float3x3(object.world_to_object()));
  const int grid = aa * aa;
  const int rays = std::max(1, (samples - 1) / grid + 1);

  /* Distances are expressed in world units or in fractions of the largest extent of the baked
   * object's bounding box, matching Curvature and Thickness. */
  float extent = 1.0f;
  if (settings.relative) {
    const std::optional<Bounds<float3>> bounds = mesh.bounds_min_max();
    if (bounds.has_value()) {
      extent = math::reduce_max(bounds->max - bounds->min);
    }
    if (!(extent > 0.0f)) {
      extent = 1.0f;
    }
  }
  const float max_distance = std::max(settings.max_distance, 0.0f) * extent;
  const float min_distance = std::clamp(settings.min_distance * extent, 0.0f, FLT_MAX);
  const float radius = max_distance > 0.0f ? max_distance : FLT_MAX;
  const float spread = std::clamp(settings.spread, 0.01f, float(M_PI));
  const float spread_cos = cosf(0.5f * spread);

  const int output = settings.output;
  const int kernel_mode = output == EEVEE_BAKE_AO_OUTPUT_AO ? 0 :
                          output == EEVEE_BAKE_AO_OUTPUT_AMBIENT_APERTURE ? 2 : 1;
  const int output_stride = kernel_mode == 0 ? 1 : 2;

  const auto prepare = [&](int64_t j, float4 &origin, float4 &normal) {
    const int index = indices[j / grid];
    const BakePixel &pixel = pixels[index];
    const int3 tri = tris[pixel.primitive_id];
    float2 uv = pixel.uv;
    const int sub = int(j % grid);
    if (grid > 1) {
      /* Derivatives belong to the actual bake UV layer. Keep boundary rays on the
       * original triangle rather than extrapolating across seams. */
      const float x = (float(sub % aa) + 0.5f) / aa - 0.5f;
      const float y = (float(sub / aa) + 0.5f) / aa - 0.5f;
      const float2 offset = float2(pixel.du_dx, pixel.dv_dx) * x +
                            float2(pixel.du_dy, pixel.dv_dy) * y;
      const float2 candidate = uv + offset;
      if (candidate.x >= 0 && candidate.y >= 0 && candidate.x + candidate.y <= 1) {
        uv = candidate;
      }
    }
    const int c0 = tri.x, c1 = tri.y, c2 = tri.z;
    const float3 a = vertices[corners[c0]];
    const float3 b = vertices[corners[c1]];
    const float3 c = vertices[corners[c2]];
    const float3 p = math::transform_point(
        object.object_to_world(), a * uv.x + b * uv.y + c * (1.0f - uv.x - uv.y));
    const float3 ng = math::normalize(normal_matrix * math::cross(b - a, c - a));
    float3 n = ng;
    if (settings.smooth_normals) {
      n = math::normalize(normal_matrix * (normals[c0] * uv.x + normals[c1] * uv.y +
                                           normals[c2] * (1.0f - uv.x - uv.y)));
      if (math::is_zero(n)) {
        n = ng;
      }
    }
    const float bias = std::max(1e-6f, math::reduce_max(math::abs(p)) * 4.0f * FLT_EPSILON);
    const uint seed = uint(index) * uint(grid) + uint(sub);
    origin = float4(p + ng * bias, noise::hash_to_float(seed, 0u) * float(2.0 * M_PI));
    normal = float4(n, noise::hash_to_float(seed, 1u));
  };

  /* Accumulate per texel; results arrive in UV order even when a sub-pixel grid crosses a
   * batch boundary. Only the moments required by the selected output are kept. */
  const int64_t texels = int64_t(indices.size());
  Vector<float4> moment_sum(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
  Vector<float4> reference_sum(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
  Vector<float> visibility_sum(texels, 0.0f);
  const auto resolve = [&](int64_t j, const float4 &value, const float4 &extra) {
    const int64_t t = j / grid;
    if (kernel_mode == 0) {
      visibility_sum[t] += value.x;
    }
    else if (kernel_mode == 2) {
      moment_sum[t] += float4(value.x, value.y, value.z, 0.0f);
      visibility_sum[t] += value.w;
    }
    else {
      moment_sum[t] += float4(value.x, value.y, value.z, 0.0f);
      visibility_sum[t] += value.w;
      reference_sum[t] += float4(extra.x, extra.y, extra.z, 0.0f);
    }
  };

  if (!bake_visibility_trace(depsgraph,
                             OB_HIDE_CAMERA,
                             nullptr,
                             settings.occlusion == EEVEE_BAKE_AO_OCCLUSION_OBJECT ? &object :
                                                                                    nullptr,
                             texels * grid,
                             rays,
                             radius,
                             min_distance,
                             spread_cos,
                             kernel_mode,
                             nullptr,
                             prepare,
                             resolve))
  {
    return false;
  }

  const eBakeNormalSwizzle swizzle[3] = {eBakeNormalSwizzle(settings.swizzle[0]),
                                         eBakeNormalSwizzle(settings.swizzle[1]),
                                         eBakeNormalSwizzle(settings.swizzle[2])};
  const float inv_grid = 1.0f / float(grid);

  const auto encode_direction = [&](const float3 &world_dir, float encoded[3]) {
    if (settings.space == EEVEE_BAKE_AO_SPACE_WORLD) {
      const float dir[3] = {world_dir.x, world_dir.y, world_dir.z};
      RE_bake_normal_world_compress(dir, encoded, swizzle);
    }
    else {
      const float3x3 world_to_object(object.world_to_object());
      const float3 local = math::normalize(math::transform_direction(world_to_object, world_dir));
      const float dir[3] = {local.x, local.y, local.z};
      RE_bake_normal_world_compress(dir, encoded, swizzle);
    }
  };

  if (settings.projected) {
    /* Selected to Active: the destination resolve owns anti-aliasing, projection coverage and
     * the low-poly tangent basis. Emit one raw world-space sample per window pixel. */
    for (const int64_t t : IndexRange(texels)) {
      float *dst = result + int64_t(indices[t]) * channels;
      if (output == EEVEE_BAKE_AO_OUTPUT_AO) {
        float v = visibility_sum[t] * inv_grid;
        v = settings.invert ? 1.0f - v : v;
        dst[0] = dst[1] = dst[2] = v;
        if (channels > 3) {
          dst[3] = 1.0f;
        }
      }
      else if (output == EEVEE_BAKE_AO_OUTPUT_AMBIENT_APERTURE) {
        /* Raw uniform visibility moments: the destination resolve combines the AA sub-pixels
         * before applying the non-linear angle conversion. */
        dst[0] = moment_sum[t].x;
        dst[1] = moment_sum[t].y;
        dst[2] = moment_sum[t].z;
        if (channels > 3) {
          dst[3] = visibility_sum[t];
        }
      }
      else {
        const float3 moment = float3(moment_sum[t].x, moment_sum[t].y, moment_sum[t].z);
        float3 dir = safe_direction(moment, float3(0.0f));
        if (math::is_zero(dir)) {
          dir = safe_direction(
              float3(reference_sum[t].x, reference_sum[t].y, reference_sum[t].z),
              float3(0.0f, 0.0f, 1.0f));
        }
        dst[0] = dir.x;
        dst[1] = dir.y;
        dst[2] = dir.z;
        if (channels > 3) {
          dst[3] = visibility_sum[t] * inv_grid;
        }
      }
    }
    return true;
  }

  /* Direct UV bake: resolve the AA sub-pixels in world space and encode once per texel. */
  Vector<float4> world_dirs(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
  if (output == EEVEE_BAKE_AO_OUTPUT_BENT_NORMALS ||
      output == EEVEE_BAKE_AO_OUTPUT_BENT_NORMALS_AO)
  {
    for (const int64_t t : IndexRange(texels)) {
      const float3 moment = float3(moment_sum[t].x, moment_sum[t].y, moment_sum[t].z);
      float3 dir = safe_direction(moment, float3(0.0f));
      if (math::is_zero(dir)) {
        dir = safe_direction(float3(reference_sum[t].x, reference_sum[t].y, reference_sum[t].z),
                             float3(0.0f, 0.0f, 1.0f));
      }
      world_dirs[t] = float4(dir, visibility_sum[t] * inv_grid);
    }
  }

  const bool tangent_space = (output == EEVEE_BAKE_AO_OUTPUT_BENT_NORMALS ||
                              output == EEVEE_BAKE_AO_OUTPUT_BENT_NORMALS_AO) &&
                             settings.space == EEVEE_BAKE_AO_SPACE_TANGENT;
  Vector<float> tangent_encoded(tangent_space ? texels * 3 : 0);
  if (tangent_space) {
    RE_bake_direction_to_tangent(pixels.data(),
                                 indices.data(),
                                 size_t(texels),
                                 reinterpret_cast<const float *>(world_dirs.data()),
                                 tangent_encoded.data(),
                                 const_cast<Mesh *>(&mesh),
                                 swizzle,
                                 reinterpret_cast<const float(*)[4]>(object.object_to_world().ptr()));
  }

  for (const int64_t t : IndexRange(texels)) {
    float *dst = result + int64_t(indices[t]) * channels;
    if (output == EEVEE_BAKE_AO_OUTPUT_AO) {
      float v = visibility_sum[t] * inv_grid;
      v = settings.invert ? 1.0f - v : v;
      dst[0] = dst[1] = dst[2] = v;
      if (channels > 3) {
        dst[3] = 1.0f;
      }
    }
    else if (output == EEVEE_BAKE_AO_OUTPUT_AMBIENT_APERTURE) {
      float v = RE_bake_ambient_aperture(&moment_sum[t].x, visibility_sum[t]);
      v = settings.invert ? 1.0f - v : v;
      dst[0] = dst[1] = dst[2] = v;
      if (channels > 3) {
        dst[3] = 1.0f;
      }
    }
    else {
      const float ao = settings.invert ? 1.0f - world_dirs[t].w : world_dirs[t].w;
      if (tangent_space) {
        dst[0] = tangent_encoded[3 * t];
        dst[1] = tangent_encoded[3 * t + 1];
        dst[2] = tangent_encoded[3 * t + 2];
      }
      else {
        float encoded[3];
        encode_direction(float3(world_dirs[t].x, world_dirs[t].y, world_dirs[t].z), encoded);
        dst[0] = encoded[0];
        dst[1] = encoded[1];
        dst[2] = encoded[2];
      }
      if (channels > 3) {
        dst[3] = output == EEVEE_BAKE_AO_OUTPUT_BENT_NORMALS_AO ? ao : 1.0f;
      }
    }
  }
  return true;
}

void bake_contact_coverage(Instance &inst,
                           const Object &receiver,
                           const Mesh &mesh,
                           const Span<BakePixel> pixels,
                           const Span<int> indices,
                           const int scale,
                           MutableSpan<float3> positions,
                           MutableSpan<uint64_t> coverage)
{
  static_assert(BAKE_AA_SAMPLES_MAX * BAKE_AA_SAMPLES_MAX <= 64);
  const uint64_t full = UINT64_MAX >> (64 - scale * scale);
  const Span<int3> triangles = mesh.corner_tris();
  const Span<int> corners = mesh.corner_verts();
  const Span<float3> vertices = mesh.vert_positions();
  const float3x3 transform(receiver.object_to_world());
  const Bounds<float3> region = *bounds::min_max(positions.as_span());
  DEGObjectIterSettings settings = {};
  settings.depsgraph = inst.depsgraph;
  settings.flags = DEG_OBJECT_ITER_FOR_RENDER_ENGINE_FLAGS;
  DEG_OBJECT_ITER_BEGIN (&settings, ob) {
    if (ob == &receiver || ob->type != OB_MESH || (ob->visibility_flag & OB_HIDE_SHADOW)) {
      continue;
    }
    const Mesh *caster = BKE_object_get_evaluated_mesh(ob);
    if (!caster || !caster->faces_num || !inst.materials.has_opaque_shadow_surface(*ob)) {
      continue;
    }
    const Bounds<float3> bounds = *caster->bounds_min_max();
    const Bounds<float3> world = bounds::transform_bounds(ob->object_to_world(), bounds);
    if (math::reduce_min(world.max - region.min) < 0.0f ||
        math::reduce_min(region.max - world.min) < 0.0f)
    {
      continue;
    }
    const bool closed = bake_mesh_is_closed(*caster);
    bke::BVHTreeFromMesh bvh = caster->bvh_corner_tris();
    const float4x4 inverse = ob->world_to_object();
    threading::parallel_for(indices.index_range(), 512, [&](IndexRange range) {
      for (const int i : range) {
        const int index = indices[i];
        const BakePixel &pixel = pixels[index];
        const int3 tri = triangles[pixel.primitive_id];
        const float3 du = transform * (vertices[corners[tri.x]] - vertices[corners[tri.z]]);
        const float3 dv = transform * (vertices[corners[tri.y]] - vertices[corners[tri.z]]);
        const float3 dx = du * pixel.du_dx + dv * pixel.dv_dx;
        const float3 dy = du * pixel.du_dy + dv * pixel.dv_dy;
        const float3 center = math::transform_point(inverse, positions[i]);
        const float3 local_dx = float3x3(inverse) * dx;
        const float3 local_dy = float3x3(inverse) * dy;
        const float3 half_size = (math::abs(local_dx) + math::abs(local_dy)) * 0.5f;
        if (math::reduce_min(bounds.max - center + half_size) < 0.0f ||
            math::reduce_min(center - bounds.min + half_size) < 0.0f)
        {
          continue;
        }
        /* An outward-facing first hit from inside a consistently wound solid is an exit. */
        const float3 direction = math::normalize(math::cross(local_dx, local_dy));
        if (math::is_zero(direction)) {
          continue;
        }
        const auto exits_surface = [&](const float3 sample, const float3 ray) {
          BVHTreeRayHit hit{};
          hit.index = -1;
          hit.dist = FLT_MAX;
          BLI_bvhtree_ray_cast(bvh.tree, sample, ray, 0.0f, &hit, bvh.raycast_callback, &bvh);
          return hit.index >= 0 && hit.dist > 0.0f && math::dot(float3(hit.no), ray) > 0.0f;
        };
        const auto inside = [&](const float3 sample) {
          if (!bounds.contains(sample)) {
            return false;
          }
          if (closed) {
            return exits_surface(sample, direction);
          }
          /* Require exits on both sides of the receiver and along a tangent. A single sheet
           * or a pair of parallel planes must not look like an opaque solid. Use a second
           * tangent when the first passes through an opening. */
          const auto enclosed = [&](const float3 axis) {
            return exits_surface(sample, axis) && exits_surface(sample, -axis);
          };
          if (!enclosed(direction)) {
            return false;
          }
          const float3 tangent = math::normalize(local_dx);
          return enclosed(tangent) || enclosed(math::cross(direction, tangent));
        };
        /* Away from intersections the entire pixel has the same coverage. */
        BVHTreeNearest nearest{};
        nearest.index = -1;
        nearest.dist_sq = math::length_squared(half_size);
        if (scale == 1 ||
            BLI_bvhtree_find_nearest(bvh.tree, center, &nearest, bvh.nearest_callback, &bvh) == -1)
        {
          if (inside(center)) {
            coverage[index] = full;
          }
          continue;
        }
        for (const int y : IndexRange(scale)) {
          for (const int x : IndexRange(scale)) {
            const float2 offset = (float2(x, y) + 0.5f) / float(scale) - 0.5f;
            if (inside(center + local_dx * offset.x + local_dy * offset.y)) {
              coverage[index] |= uint64_t(1) << (y * scale + x);
            }
          }
        }
      }
    });
  }
  DEG_OBJECT_ITER_END;

  /* Gather indirect light on the exposed side of partially covered texels. */
  threading::parallel_for(indices.index_range(), 512, [&](IndexRange range) {
    for (const int i : range) {
      const uint64_t mask = coverage[indices[i]];
      if (mask == 0 || mask == full) {
        continue;
      }
      const BakePixel &pixel = pixels[indices[i]];
      const int3 tri = triangles[pixel.primitive_id];
      const float3 du = transform * (vertices[corners[tri.x]] - vertices[corners[tri.z]]);
      const float3 dv = transform * (vertices[corners[tri.y]] - vertices[corners[tri.z]]);
      float2 offset(0.0f);
      int count = 0;
      for (const int j : IndexRange(scale * scale)) {
        if (!(mask & (uint64_t(1) << j))) {
          offset += (float2(j % scale, j / scale) + 0.5f) / float(scale) - 0.5f;
          count++;
        }
      }
      offset /= float(count);
      positions[i] += du * (pixel.du_dx * offset.x + pixel.du_dy * offset.y) +
                      dv * (pixel.dv_dx * offset.x + pixel.dv_dy * offset.y);
    }
  });
}

void bake_gather_irradiance(Depsgraph *depsgraph,
                            const BakeIndirectOptions &options,
                            const Span<float3> positions,
                            const Span<float3> normals,
                            const Span<int> indices,
                            const Span<Surfel> surfels,
                            const Span<float4> incident,
                            const float surfel_density,
                            MutableSpan<float4> irradiance,
                            const KDTree<float3> *cached_tree)
{
  const int layers = options.layer_count();
  BLI_assert(incident.size() == surfels.size() * layers);
  BLI_assert(positions.size() == normals.size() && positions.size() == indices.size());
  /* The CPU gather does not need the GPU context. Release it so the window can draw the
   * progress bar and process Escape while a high-resolution bake is gathered. */
  const bool interactive = options.render && !BLI_thread_is_main();
  if (interactive) {
    DRW_render_context_disable(options.render->re);
  }
  const double time_gather_start = BLI_time_now_seconds();
  /* The k-d tree only depends on the scene surfels. Reuse the tree cached by the bake
   * operation across UV windows; build a local one otherwise. */
  Array<float3> points(surfels.size());
  for (const int i : points.index_range()) {
    points[i] = surfels[i].position;
  }
  std::unique_ptr<KDTree<float3>> local_tree;
  const double time_kd_start = BLI_time_now_seconds();
  if (cached_tree == nullptr) {
    local_tree = std::make_unique<KDTree<float3>>(points.as_span());
  }
  const KDTree<float3> &tree = cached_tree ? *cached_tree : *local_tree;
  const double time_kd = BLI_time_now_seconds() - time_kd_start;
  const float radius = 1.8f / surfel_density;
  TextureBakeVisibility visibility;
  double time_filter = 0.0;
  Array<float> confidence;
  if (options.filter_contacts) {
    visibility.build(depsgraph, positions, radius);
    /* Ray lists cover a cell diagonal to prevent leaks. Samples closer than this to a wall
     * can share a list with the wall even for escaping rays. Prefer unambiguous neighbors,
     * keeping a non-zero weight for narrow gaps with no alternative samples. */
    const float footprint = M_SQRT2 / surfel_density;
    confidence.reinitialize(surfels.size());
    threading::parallel_for(points.index_range(), 512, [&](IndexRange range) {
      if (options.render && G.is_break) {
        return;
      }
      for (const int i : range) {
        float clearance = 1.0f;
        tree.foreach_in_radius(points[i], footprint, [&](const int j, const float distance_sq) {
          if (math::abs(math::dot(float3(surfels[i].normal), float3(surfels[j].normal))) < 0.8f) {
            clearance = math::min(clearance, distance_sq / math::square(footprint));
          }
        });
        confidence[i] = math::max(1e-3f, math::square(clearance));
      }
    });
  }
  time_filter = BLI_time_now_seconds() - time_gather_start - time_kd;
  const double time_loop_start = BLI_time_now_seconds();
  const int64_t stride = irradiance.size() / options.irradiance_layer_count();
  threading::parallel_for(positions.index_range(), 512, [&](IndexRange range) {
    if (options.render && G.is_break) {
      return;
    }
    for (const int i : range) {
      float4 moment[BAKE_SHADOW_LAYERS];
      std::fill_n(moment, layers, float4(0.0f));
      float weight_sum = 0.0f;
      tree.foreach_in_radius(positions[i], radius, [&](const int j, const float distance_sq) {
        /* Reject nearby walls and parallel surfaces on the other side of thin geometry. */
        if (math::dot(normals[i], float3(surfels[j].normal)) < 0.8f ||
            std::abs(math::dot(normals[i], points[j] - positions[i])) > 0.25f * radius)
        {
          return;
        }
        /* Lift both endpoints off the receiver to avoid self-intersections. */
        const float3 bias = normals[i] * (radius * 0.001f);
        if (options.filter_contacts && visibility.blocked(positions[i] + bias, points[j] + bias)) {
          return;
        }
        float weight = math::square(1.0f - distance_sq / math::square(radius));
        if (options.filter_contacts) {
          weight *= confidence[j];
        }
        for (int c = 0; c < layers; c++) {
          moment[c] += incident[int64_t(j) * layers + c] * weight;
        }
        weight_sum += weight;
      });
      if (weight_sum > 0.0f) {
        for (int c = 0; c < layers; c++) {
          irradiance[indices[i] + stride * c] = moment[c] / weight_sum;
        }
      }
    }
  });
  if (interactive) {
    DRW_render_context_enable(options.render->re);
  }
  if (options.render && RE_engine_test_break(options.render)) {
    return;
  }
  const double time_loop = BLI_time_now_seconds() - time_loop_start;
  if (!options.ambient_visibility) {
    if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
      printf("Bake gather surfels=%d receivers=%d kd_ms=%.2f filter_ms=%.2f loop_ms=%.2f "
             "ambient_ms=0.00\n",
             int(surfels.size()),
             int(positions.size()),
             time_kd * 1e3,
             time_filter * 1e3,
             time_loop * 1e3);
    }
    return;
  }
  const double time_ambient_start = BLI_time_now_seconds();
  /* A zero distance means no limit, matching the renderer's own World occlusion. */
  const float ambient_radius = (options.ambient_radius > 0.0f) ? options.ambient_radius : 1e4f;
  /* Screen-space Ambient Occlusion, Fast GI horizon and surfel visibility all depend on a
   * raster view of the receiver. A texel hidden behind another object has no such data, so the
   * World would be added unoccluded. Integrate the same cosine-weighted hemisphere against the
   * scene BVH instead, which is what Cycles' own AO bake does without a camera. */
  const float3 up = float3(0.0f, 0.0f, 1.0f);
  /* Lift the origin by a fraction of the receiver extent, not of the ray length: an
   * unbounded bake would otherwise start the rays outside the scene. */
  const Bounds<float3> extent = *bounds::min_max(positions);
  const float bias = math::max(math::length(extent.max - extent.min) * 1e-5f, 1e-5f);
  if (options.gpu_visibility) {
    if (bake_shadow_visibility_gpu(depsgraph,
                                   positions,
                                   normals,
                                   indices,
                                   options.ambient_samples,
                                   ambient_radius,
                                   bias,
                                   options.render,
                                   irradiance.slice(stride * BAKE_VISIBILITY_LAYER, stride)))
    {
      if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
        printf("Bake gather surfels=%d receivers=%d kd_ms=%.2f filter_ms=%.2f loop_ms=%.2f "
               "ambient_ms=%.2f gpu=1\n",
               int(surfels.size()),
               int(positions.size()),
               time_kd * 1e3,
               time_filter * 1e3,
               time_loop * 1e3,
               (BLI_time_now_seconds() - time_ambient_start) * 1e3);
      }
      return;
    }
    if (options.render && RE_engine_test_break(options.render)) {
      return;
    }
  }
  TextureBakeVisibility ambient;
  ambient.build(depsgraph, positions, ambient_radius);
  threading::parallel_for(normals.index_range(), 512, [&](IndexRange range) {
    if (options.render && RE_engine_test_break(options.render)) {
      return;
    }
    for (const int i : range) {
      const float3 normal = normals[i];
      const float3 tangent = math::normalize(
          math::cross(normal, math::abs(normal.z) < 0.9f ? up : float3(1.0f, 0.0f, 0.0f)));
      const float3 bitangent = math::cross(normal, tangent);
      const float3 origin = positions[i] + normal * bias;
      int open = 0;
      /* A fixed hemisphere casts a separate silhouette for each direction on flat
       * receivers. Scramble both coordinates per UV texel, independently of thread order. */
      const int samples = options.ambient_samples;
      const bool scramble = options.shadow_reference || options.gpu_visibility;
      const float rotation = scramble ?
                                 noise::hash_to_float(indices[i], 0u) * float(2.0 * M_PI) :
                                 0.0f;
      const float jitter = scramble ? noise::hash_to_float(indices[i], 1u) : 0.5f;
      for (const int sample : IndexRange(samples)) {
        /* Cosine-weighted stratified directions, golden-ratio azimuth. */
        const float cos2 = (float(sample) + jitter) / float(samples);
        const float radius = math::sqrt(cos2);
        const float azimuth = float(sample) * 2.39996323f + rotation;
        const float3 direction = tangent * (radius * math::cos(azimuth)) +
                                 bitangent * (radius * math::sin(azimuth)) +
                                 normal * math::sqrt(math::max(0.0f, 1.0f - cos2));
        if (!ambient.blocked(origin, origin + direction * ambient_radius)) {
          open++;
        }
      }
      /* Whether the receiver itself is what the bake sees along its normal. A texel hidden
       * behind another object has no screen or surfel footprint, so its gathered occlusion
       * cannot be trusted and the geometric hemisphere below replaces it. */
      const bool hidden = ambient.blocked(origin, origin + normal * ambient_radius);
      irradiance[indices[i] + stride * BAKE_VISIBILITY_LAYER] =
          float4(float(open) / float(samples), hidden ? 0.0f : 1.0f, 0.0f, 0.0f);
    }
  });

  if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
    printf("Bake gather surfels=%d receivers=%d kd_ms=%.2f filter_ms=%.2f loop_ms=%.2f "
           "ambient_ms=%.2f gpu=0\n",
           int(surfels.size()),
           int(positions.size()),
           time_kd * 1e3,
           time_filter * 1e3,
           time_loop * 1e3,
           (BLI_time_now_seconds() - time_ambient_start) * 1e3);
  }
}

bool bake_scene_bvh_build(Depsgraph *depsgraph, Vector<float4> &tree)
{
  return bake_scene_bvh_pack(depsgraph, OB_HIDE_PROBE_VOLUME, nullptr, nullptr, tree);
}

void bake_radiance_cache_build(const Span<Surfel> surfels,
                               const Span<float4> emission,
                               const int indirect_index,
                               const float surfel_density,
                               Array<float4> &cache,
                               Array<uint> &grid)
{
  /* Header only: an empty cache makes the tracer return no radiance. */
  cache.reinitialize(BAKE_CACHE_HEADER);
  grid.reinitialize(1);
  cache[0] = cache[1] = cache[2] = cache[3] = float4(0.0f);
  grid[0] = 0u;
  const int count = int(surfels.size());
  if (count == 0) {
    return;
  }
  /* The search radius and the grid cell share one scale so a nearby sample is always inside
   * the 3x3x3 neighbourhood of the hit texel. */
  const float cell = std::max(1e-5f, 1.8f / std::max(surfel_density, 1e-6f));
  /* Match the device header layout in `eevee_bake_shared.hh`. */
  static_assert(BAKE_CACHE_HEADER == 4 && BAKE_CACHE_STRIDE == 5);
  Bounds<float3> bounds;
  for (const Surfel &surfel : surfels) {
    const float3 position = float3(surfel.position);
    bounds.min = math::min(bounds.min, position);
    bounds.max = math::max(bounds.max, position);
  }
  /* Grow the cell instead of clamping the grid range: the samples must stay addressable by
   * the shader, which rejects anything farther than `radius`. */
  const float max_extent = math::reduce_max(bounds.max - bounds.min);
  const float grid_cell = std::max(cell, (max_extent + 2.0f * cell) / 48.0f);
  const float3 origin = bounds.min - float3(grid_cell);
  const float3 extent = (bounds.max - bounds.min) + float3(2.0f * grid_cell);
  const int3 dims = math::clamp(int3(math::ceil(extent / grid_cell)), int3(1), int3(48));
  const int64_t cells = int64_t(dims.x) * int64_t(dims.y) * int64_t(dims.z);
  const float inv_cell = 1.0f / grid_cell;
  const auto cell_index = [&](const float3 position) -> int64_t {
    const int3 c = math::clamp(int3(math::floor((position - origin) * inv_cell)),
                               int3(0),
                               dims - int3(1));
    return (int64_t(c.z) * dims.y + c.y) * dims.x + c.x;
  };
  Array<int64_t> offsets(cells + 1, 0);
  Array<int64_t> cell_of(count);
  for (const int i : IndexRange(count)) {
    const int64_t c = cell_index(float3(surfels[i].position));
    cell_of[i] = c;
    offsets[c + 1]++;
  }
  for (const int64_t c : IndexRange(cells)) {
    offsets[c + 1] += offsets[c];
  }
  Array<int64_t> cursor = offsets;
  grid.reinitialize(int64_t(cells) + 1 + int64_t(count));
  for (const int64_t c : IndexRange(cells + 1)) {
    grid[c] = uint(offsets[c]);
  }
  for (const int i : IndexRange(count)) {
    grid[int64_t(cells) + 1 + cursor[cell_of[i]]++] = uint(i);
  }
  cache.reinitialize(BAKE_CACHE_HEADER + count * BAKE_CACHE_STRIDE);
  cache[0] = float4(float(dims.x), float(dims.y), float(dims.z), float(count));
  cache[1] = float4(origin.x, origin.y, origin.z, inv_cell);
  cache[2] = float4(cell, 0.0f, 0.0f, 0.0f);
  cache[3] = float4(0.0f);
  const int64_t emitted = emission.size();
  for (const int i : IndexRange(count)) {
    const Surfel &surfel = surfels[i];
    const float3 position = float3(surfel.position);
    const float3 normal = float3(surfel.normal);
    const float4 &direct_front = surfel.radiance_direct.front;
    const float4 &direct_back = surfel.radiance_direct.back;
    const float4 &indirect_front = surfel.radiance_indirect[indirect_index].front;
    const float4 &indirect_back = surfel.radiance_indirect[indirect_index].back;
    const float3 front(direct_front.x + indirect_front.x,
                       direct_front.y + indirect_front.y,
                       direct_front.z + indirect_front.z);
    const float3 back(direct_back.x + indirect_back.x,
                      direct_back.y + indirect_back.y,
                      direct_back.z + indirect_back.z);
    const float3 emit = (i < emitted) ?
                            float3(emission[i].x, emission[i].y, emission[i].z) :
                            float3(0.0f);
    const int64_t base = BAKE_CACHE_HEADER + int64_t(i) * BAKE_CACHE_STRIDE;
    cache[base + 0] = float4(position, 0.0f);
    cache[base + 1] = float4(normal, surfel.double_sided ? 1.0f : 0.0f);
    cache[base + 2] = float4(front, 0.0f);
    cache[base + 3] = float4(back, 0.0f);
    cache[base + 4] = float4(emit, 0.0f);
  }
}

}  // namespace blender::eevee
