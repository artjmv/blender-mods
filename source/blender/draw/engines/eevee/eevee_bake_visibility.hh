/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender {
struct BakePixel;
struct Depsgraph;
struct Mesh;
struct Object;
namespace gpu {
class StorageBuf;
}
namespace eevee {
class Instance;
struct BakeUniform;
struct Surfel;

/** Capture and resolve must agree on the number of directional moments per texel. */
struct BakeIndirectOptions {
  bool shadow_reference;
  bool filter_contacts;
  bool world;
  bool emission;

  int layer_count() const
  {
    /* Three moments for incident light and optionally three for the unoccluded reference. */
    return shadow_reference ? 6 : 3;
  }
};

/** Build the stackless AO hierarchy. The caller owns the returned GPU buffer. */
gpu::StorageBuf *bake_ao_scene(Depsgraph *depsgraph, BakeUniform &uniform);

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
                            MutableSpan<float4> irradiance);

}  // namespace eevee
}  // namespace blender
