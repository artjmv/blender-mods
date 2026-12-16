/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

namespace blender {
struct Mesh;
struct Object;
}  // namespace blender

namespace blender::eevee {

/** Packed world-space BVH of a single object, including corner normals for the curvature pass. */
struct BakeCurvatureBvh {
  bool valid = false;
  /** Nodes and leaves in the layout consumed by `eevee_bake_curvature`. */
  Vector<float4> tree;
  float3 bounds_min = float3(0.0f);
  float3 bounds_max = float3(0.0f);
  /** Largest bounding box extent, used by the Relative to Bounding Box radius option. */
  float max_extent = 1.0f;
  /** Geometry-derived corner normals used both by the BVH and the vertex rasterization. */
  Array<float3> corner_normals;
};

/** Build the curvature BVH for the evaluated mesh of \a object in world space. */
bool bake_curvature_bvh_build(const Object &object,
                              const Mesh &mesh,
                              bool smooth_normals,
                              BakeCurvatureBvh &out);

}  // namespace blender::eevee
