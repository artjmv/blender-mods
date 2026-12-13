/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "eevee_bake_visibility.hh"

#include <algorithm>
#include <memory>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_capabilities.hh"
#include "GPU_storage_buffer.hh"

#include "RE_bake.h"

#include "eevee_bake_shared.hh"
#include "eevee_instance.hh"

namespace blender::eevee {

namespace {
struct BakeTriangle {
  float3 a, b, c;
};

/** AO uses shadow visibility, while irradiance follows probe-volume visibility. */
static Vector<BakeTriangle> bake_scene_triangles(Depsgraph *depsgraph,
                                                 const int hide_flag,
                                                 const Bounds<float3> *region = nullptr)
{
  Vector<BakeTriangle> triangles;
  DEGObjectIterSettings settings = {};
  settings.depsgraph = depsgraph;
  settings.flags = DEG_OBJECT_ITER_FOR_RENDER_ENGINE_FLAGS;
  DEG_OBJECT_ITER_BEGIN (&settings, ob) {
    if (ob->type != OB_MESH || (ob->visibility_flag & hide_flag)) {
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

/** Emit nodes in traversal order so the GPU needs neither recursion nor a per-ray stack. */
static void bake_ao_build_nodes(MutableSpan<BakeTriangle> tris, Vector<BakeAONode> &nodes)
{
  const int index = nodes.size();
  nodes.append(BakeAONode{});
  if (tris.size() == 1) {
    const BakeTriangle &tri = tris.first();
    nodes[index].origin = tri.a;
    nodes[index].edge_or_max = float4(tri.b - tri.a, 0.0f);
    nodes[index].edge = float4(tri.c - tri.a, 0.0f);
    return;
  }
  float3 lower(FLT_MAX), upper(-FLT_MAX);
  for (const BakeTriangle &tri : tris) {
    lower = math::min(lower, math::min(tri.a, math::min(tri.b, tri.c)));
    upper = math::max(upper, math::max(tri.a, math::max(tri.b, tri.c)));
  }
  const float3 extent = upper - lower;
  const int axis = math::dominant_axis(extent);
  const int mid = tris.size() / 2;
  const auto compare = [axis](const BakeTriangle &a, const BakeTriangle &b) {
    return a.a[axis] + a.b[axis] + a.c[axis] < b.a[axis] + b.b[axis] + b.c[axis];
  };
  std::nth_element(tris.begin(), tris.begin() + mid, tris.end(), compare);
  bake_ao_build_nodes(tris.take_front(mid), nodes);
  bake_ao_build_nodes(tris.drop_front(mid), nodes);
  nodes[index].origin = lower;
  nodes[index].edge_or_max = float4(upper, 0.0f);
  nodes[index].escape = nodes.size();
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

gpu::StorageBuf *bake_ao_scene(Depsgraph *depsgraph, BakeUniform &uniform)
{
  Vector<BakeTriangle> triangles = bake_scene_triangles(depsgraph, OB_HIDE_SHADOW);
  const int64_t count = triangles.is_empty() ? 0 : triangles.size() * 2 - 1;
  if (count > INT_MAX || count * sizeof(BakeAONode) > GPU_max_storage_buffer_size()) {
    return nullptr;
  }
  Vector<BakeAONode> nodes;
  nodes.reserve(count);
  if (count != 0) {
    bake_ao_build_nodes(triangles, nodes);
  }
  else {
    /* Keep a valid binding even if no object casts shadows. */
    nodes.append(BakeAONode{});
  }
  uniform.ao_node_count = int(count);
  return GPU_storagebuf_create_ex(
      nodes.size() * sizeof(BakeAONode), nodes.data(), GPU_USAGE_STATIC, "Bake AO geometry");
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
                            MutableSpan<float4> irradiance)
{
  const int layers = options.layer_count();
  BLI_assert(incident.size() == surfels.size() * layers);
  BLI_assert(positions.size() == normals.size() && positions.size() == indices.size());
  Array<float3> points(surfels.size());
  for (const int i : points.index_range()) {
    points[i] = surfels[i].position;
  }
  const KDTree<float3> tree(points);
  const float radius = 1.8f / surfel_density;
  TextureBakeVisibility visibility;
  Array<float> confidence;
  if (options.filter_contacts) {
    visibility.build(depsgraph, positions, radius);
    /* Ray lists cover a cell diagonal to prevent leaks. Samples closer than this to a wall
     * can share a list with the wall even for escaping rays. Prefer unambiguous neighbors,
     * keeping a non-zero weight for narrow gaps with no alternative samples. */
    const float footprint = M_SQRT2 / surfel_density;
    confidence.reinitialize(points.size());
    threading::parallel_for(points.index_range(), 512, [&](IndexRange range) {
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
  const int64_t stride = irradiance.size() / layers;
  threading::parallel_for(positions.index_range(), 512, [&](IndexRange range) {
    for (const int i : range) {
      float4 moment[6];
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
          const int64_t offset = c < 3 ? 0 : surfels.size() * 3;
          moment[c] += incident[offset + j * 3 + c % 3] * weight;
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
}

}  // namespace blender::eevee
