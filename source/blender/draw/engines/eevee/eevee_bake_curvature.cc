/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "eevee_bake_curvature.hh"

#include <algorithm>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "DNA_object_types.h"

#include "BKE_mesh.hh"
#include "BKE_object.hh"

namespace blender::eevee {

namespace {

struct CurvatureTriangle {
  float3 a, b, c;
  float3 n0, n1, n2;
};

/* Every leaf stores 6 float4 per triangle: origin, two edges and three corner normals.
 * Internal and leaf headers use 2 float4, matching the existing bake BVH traversal. */
constexpr int64_t CURVATURE_LEAF_FLOATS = 6;

static void curvature_pack(MutableSpan<CurvatureTriangle> triangles, Vector<float4> &tree)
{
  float3 lo(FLT_MAX), hi(-FLT_MAX);
  for (const CurvatureTriangle &t : triangles) {
    lo = math::min(lo, math::min(t.a, math::min(t.b, t.c)));
    hi = math::max(hi, math::max(t.a, math::max(t.b, t.c)));
  }
  const int node = tree.size();
  const bool leaf = triangles.size() <= 4;
  tree.append(float4(lo, 0.0f));
  tree.append(float4(hi, leaf ? float(triangles.size()) : 0.0f));
  if (leaf) {
    for (const CurvatureTriangle &t : triangles) {
      tree.append(float4(t.a, 0.0f));
      tree.append(float4(t.b - t.a, 0.0f));
      tree.append(float4(t.c - t.a, 0.0f));
      tree.append(float4(t.n0, 0.0f));
      tree.append(float4(t.n1, 0.0f));
      tree.append(float4(t.n2, 0.0f));
    }
  }
  else {
    const float3 size = hi - lo;
    const int axis = size.x > size.y ? (size.x > size.z ? 0 : 2) : (size.y > size.z ? 1 : 2);
    const int split = triangles.size() / 2;
    std::nth_element(triangles.begin(),
                     triangles.begin() + split,
                     triangles.end(),
                     [axis](const CurvatureTriangle &a, const CurvatureTriangle &b) {
                       return a.a[axis] + a.b[axis] + a.c[axis] <
                              b.a[axis] + b.b[axis] + b.c[axis];
                     });
    curvature_pack(triangles.take_front(split), tree);
    curvature_pack(triangles.drop_front(split), tree);
  }
  tree[node].w = uint_as_float(uint(tree.size()));
}

/* Geometry-derived corner normals. Independent of shading flags, custom and weighted normals:
 * adjacent faces are averaged only when their normals stay within 60 degrees, which keeps flat
 * caps and sharp edges from contaminating the curvature field while smoothing tessellated
 * curved surfaces. */
static Array<float3> curvature_corner_normals_build(const Mesh &mesh, const bool smooth_normals)
{
  const int corners_num = mesh.corners_num;
  Array<float3> result(corners_num, float3(0.0f));
  if (corners_num == 0) {
    return result;
  }
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  const OffsetIndices<int> faces = mesh.faces();
  Array<float3> face_normals(mesh.faces_num, float3(0.0f, 0.0f, 1.0f));
  Array<float> face_areas(mesh.faces_num, 1e-12f);

  Array<int> corner_face(corners_num, 0);
  Array<float> corner_angle(corners_num, 1.0f);
  for (const int face : faces.index_range()) {
    const IndexRange corners = faces[face];
    const int count = int(corners.size());
    if (count < 3) {
      for (const int corner : corners) {
        corner_face[corner] = face;
      }
      continue;
    }
    const float3 origin = positions[corner_verts[corners[0]]];
    float3 area_normal(0.0f);
    for (int i = 1; i + 1 < count; i++) {
      const float3 a = positions[corner_verts[corners[i]]] - origin;
      const float3 b = positions[corner_verts[corners[i + 1]]] - origin;
      area_normal += math::cross(a, b);
    }
    const float area_len = math::length(area_normal);
    if (area_len > 1e-20f) {
      face_normals[face] = area_normal / area_len;
      face_areas[face] = std::max(area_len * 0.5f, 1e-12f);
    }
    for (int i = 0; i < count; i++) {
      const int corner = corners[i];
      corner_face[corner] = face;
      const float3 v = positions[corner_verts[corner]];
      const float3 prev = positions[corner_verts[corners[(i + count - 1) % count]]];
      const float3 next = positions[corner_verts[corners[(i + 1) % count]]];
      const float3 e0 = math::normalize(prev - v);
      const float3 e1 = math::normalize(next - v);
      corner_angle[corner] = std::acos(std::clamp(math::dot(e0, e1), -1.0f, 1.0f));
    }
  }
  if (!smooth_normals) {
    for (const int corner : IndexRange(corners_num)) {
      const float3 n = face_normals[corner_face[corner]];
      result[corner] = math::is_zero(n) ? float3(0.0f, 0.0f, 1.0f) : n;
    }
    return result;
  }

  Array<int> offsets(mesh.verts_num + 1, 0);
  for (const int corner : IndexRange(corners_num)) {
    offsets[corner_verts[corner] + 1]++;
  }
  for (const int v : IndexRange(mesh.verts_num)) {
    offsets[v + 1] += offsets[v];
  }
  Array<int> cursor = offsets;
  Array<int> vertex_corners(corners_num);
  for (const int corner : IndexRange(corners_num)) {
    vertex_corners[cursor[corner_verts[corner]]++] = corner;
  }

  for (const int corner : IndexRange(corners_num)) {
    const int vertex = corner_verts[corner];
    const int own_face = corner_face[corner];
    const float3 fn = face_normals[own_face];
    float3 sum(0.0f);
    for (int i = offsets[vertex]; i < offsets[vertex + 1]; i++) {
      const int other = vertex_corners[i];
      const float3 on = face_normals[corner_face[other]];
      const int other_face = corner_face[other];
      /* Do not let small adjacent bevel or detail faces tilt the normal field of a much larger
       * planar face: otherwise the interpolated normal gradient paints fake curvature across
       * the flat face. */
      if (math::dot(fn, on) > 0.98480775f &&
          (other == corner || face_areas[own_face] <= 30.0f * face_areas[other_face]))
      {
        sum += on * corner_angle[other];
      }
    }
    const float len = math::length(sum);
    result[corner] = len > 1e-20f ? sum / len : (math::is_zero(fn) ? float3(0.0f, 0.0f, 1.0f) : fn);
  }
  return result;
}

}  // namespace

bool bake_curvature_bvh_build(const Object &object,
                              const Mesh &mesh,
                              const bool smooth_normals,
                              BakeCurvatureBvh &out)
{
  out.valid = false;
  out.tree.clear();
  out.corner_normals.reinitialize(0);
  out.bounds_min = float3(0.0f);
  out.bounds_max = float3(0.0f);
  out.max_extent = 1.0f;

  const Span<int3> tri_indices = mesh.corner_tris();
  if (tri_indices.is_empty()) {
    return false;
  }
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  if (corner_verts.is_empty() || positions.is_empty()) {
    return false;
  }
  out.corner_normals = curvature_corner_normals_build(mesh, smooth_normals);
  const Span<float3> corner_normals = out.corner_normals;

  const float4x4 object_to_world = object.object_to_world();
  const float3x3 normal_matrix = math::transpose(float3x3(object.world_to_object()));
  const int tri_count = int(tri_indices.size());

  const float3 first_world = math::transform_point(object_to_world, positions[0]);
  Bounds<float3> bounds{first_world, first_world};
  for (const float3 &position : positions) {
    const float3 world = math::transform_point(object_to_world, position);
    bounds.min = math::min(bounds.min, world);
    bounds.max = math::max(bounds.max, world);
  }
  out.bounds_min = bounds.min;
  out.bounds_max = bounds.max;
  const float3 extent = bounds.max - bounds.min;
  out.max_extent = math::max(1e-6f, math::reduce_max(extent));

  Array<CurvatureTriangle> triangles(tri_count);
  for (const int i : tri_indices.index_range()) {
    const int3 tri = tri_indices[i];
    const int corner_a = corner_verts[tri[0]];
    const int corner_b = corner_verts[tri[1]];
    const int corner_c = corner_verts[tri[2]];
    const float3 a_local = positions[corner_a];
    const float3 b_local = positions[corner_b];
    const float3 c_local = positions[corner_c];
    const float3 a = math::transform_point(object_to_world, a_local);
    const float3 b = math::transform_point(object_to_world, b_local);
    const float3 c = math::transform_point(object_to_world, c_local);
    float3 face_normal = math::normalize(normal_matrix * math::cross(b_local - a_local,
                                                                     c_local - a_local));
    if (math::is_zero(face_normal)) {
      face_normal = math::normalize(math::cross(b - a, c - a));
    }
    CurvatureTriangle triangle;
    triangle.a = a;
    triangle.b = b;
    triangle.c = c;
    if (smooth_normals) {
      const float3 n0 = math::normalize(normal_matrix * corner_normals[tri[0]]);
      const float3 n1 = math::normalize(normal_matrix * corner_normals[tri[1]]);
      const float3 n2 = math::normalize(normal_matrix * corner_normals[tri[2]]);
      triangle.n0 = math::is_zero(n0) ? face_normal : n0;
      triangle.n1 = math::is_zero(n1) ? face_normal : n1;
      triangle.n2 = math::is_zero(n2) ? face_normal : n2;
    }
    else {
      triangle.n0 = face_normal;
      triangle.n1 = face_normal;
      triangle.n2 = face_normal;
    }
    triangles[i] = triangle;
  }

  out.tree.clear();
  out.tree.reserve(tri_count * (2 + CURVATURE_LEAF_FLOATS));
  curvature_pack(triangles.as_mutable_span(), out.tree);
  out.valid = !out.tree.is_empty();
  return out.valid;
}

}  // namespace blender::eevee
