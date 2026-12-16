/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "eevee_bake_shared.hh"

namespace blender {

template<typename T> class KDTree;
struct BakePixel;
struct Depsgraph;
struct Mesh;
struct Object;
struct RenderEngine;
namespace gpu {
class StorageBuf;
}
namespace eevee {
class Instance;
struct BakeUniform;
struct Surfel;

/** Same layout as AO, but only the source object, with translation removed for precision. */
Vector<float4> bake_exit_tree(const Object &object, const Mesh &mesh);

/** Capture and resolve must agree on the number of directional moments per texel. */
struct BakeIndirectOptions {
  bool shadow_reference;
  bool filter_contacts;
  bool world;
  bool emission;
  int contributions;
  /** Integrate the geometric ambient visibility for texels without a raster footprint. */
  bool ambient_visibility;
  /** Ray length of that visibility; 0 means unbounded, like Cycles' own AO bake. */
  float ambient_radius;
  int ambient_samples;
  /** Integrate the geometric visibility with the GPU BVH trace. */
  bool gpu_visibility;
  /** Number of surfel propagation samples for the indirect capture. */
  int propagation_samples;
  /** Engine used to report progress and poll for cancellation. */
  RenderEngine *render;
  /** Export the surfel radiance cache used by the specular bake tracer. */
  bool surface_cache = false;

  int layer_count() const
  {
    return shadow_reference ? BAKE_SHADOW_LAYERS : BAKE_SCENE_LAYERS;
  }

  int irradiance_layer_count() const
  {
    return BAKE_VISIBILITY_LAYER + 1;
  }
};

/** Trace Above Surface AO from UV hits. Return false to use deferred capture instead. */
bool bake_surface_ao(Depsgraph *depsgraph,
                     const Object &object,
                     const Mesh &mesh,
                     Span<BakePixel> pixels,
                     Span<int> indices,
                     int aa,
                     int samples,
                     float distance,
                     int channels,
                     float *result);

/** Mark covered sub-samples and move partially exposed receivers to their visible centroid. */
void bake_contact_coverage(Instance &inst,
                           const Object &receiver,
                           const Mesh &mesh,
                           Span<BakePixel> pixels,
                           Span<int> indices,
                           int scale,
                           MutableSpan<float3> positions,
                           MutableSpan<uint64_t> coverage);

/** Resolve surfel-major incident moments into layer-major UV texels. */
void bake_gather_irradiance(Depsgraph *depsgraph,
                            const BakeIndirectOptions &options,
                            Span<float3> positions,
                            Span<float3> normals,
                            Span<int> indices,
                            Span<Surfel> surfels,
                            Span<float4> incident,
                            float surfel_density,
                            MutableSpan<float4> irradiance,
                            const KDTree<float3> *cached_tree = nullptr);

/** Pack the whole scene into the shared GPU BVH layout for the specular bake tracer. */
bool bake_scene_bvh_build(Depsgraph *depsgraph, Vector<float4> &tree);

/** Build the surfel radiance cache consumed by the specular bake tracer. `emission` is the
 * emission-only copy of the surfels; `indirect_index` selects the final propagation buffer. */
void bake_radiance_cache_build(Span<Surfel> surfels,
                               Span<float4> emission,
                               int indirect_index,
                               float surfel_density,
                               Array<float4> &cache,
                               Array<uint> &grid);

}  // namespace eevee
}  // namespace blender
