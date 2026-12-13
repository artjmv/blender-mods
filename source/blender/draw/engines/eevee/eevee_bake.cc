/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Native EEVEE bake.
 *
 * The bake works by rasterizing the evaluated mesh in UV space: every corner triangle is emitted
 * as a regular GPU primitive whose clip space position is its UV coordinate inside the current
 * bake image (UDIM tile). The fragment shader then writes the requested data for each texel.
 *
 * Rasterizing in UV space has two advantages over evaluating the data per pixel on the CPU:
 * - It is done by the GPU, so super-sampling for anti-aliasing is almost free: the target is
 *   rendered at `eevee_aa_samples` times the bake resolution and box filtered down on resolve.
 * - It reuses the regular EEVEE mesh material pipeline to evaluate surface normals while
 *   keeping shading coordinates in their original spaces.
 *
 * The result is written in the layout every other engine uses:
 * `result[(image.offset + y * width + x) * channels_num + c]`, with the bottom row of the image at
 * `y == 0` (uv `v == 0.0`).
 */

#include <algorithm>
#include <cstring>
#include <memory>

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_bounds.hh"
#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_system.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_batch.hh"
#include "GPU_capabilities.hh"
#include "GPU_framebuffer.hh"
#include "GPU_material.hh"
#include "GPU_matrix.hh"
#include "GPU_pass.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"
#include "GPU_uniform_buffer.hh"
#include "GPU_vertex_buffer.hh"

#include "DRW_engine.hh"
#include "DRW_render.hh"
#include "draw_cache.hh"
#include "draw_cache_impl.hh"
#include "draw_manager.hh"
#include "draw_pass.hh"

#include "RE_bake.h"
#include "RE_engine.h"
#include "RE_pipeline.h"

#include "eevee_bake.hh"
#include "eevee_bake_shared.hh"
#include "eevee_instance.hh"
#include "eevee_lut.hh"
#include "eevee_shader.hh"

namespace blender::eevee {

/** Vertex layout shared with `eevee_bake.bsl.hh`. */
struct BakeVert {
  float pos[3];
  float uv[2];
  float nor[3];
};

struct BakeAOTriangle {
  float3 a, b, c;
};

/** Emit nodes in traversal order so the GPU needs neither recursion nor a per-ray stack. */
static void bake_ao_build_nodes(MutableSpan<BakeAOTriangle> tris, Vector<BakeAONode> &nodes)
{
  const int index = nodes.size();
  nodes.append(BakeAONode{});
  if (tris.size() == 1) {
    const BakeAOTriangle &tri = tris.first();
    nodes[index].origin = tri.a;
    nodes[index].edge_or_max = float4(tri.b - tri.a, 0.0f);
    nodes[index].edge = float4(tri.c - tri.a, 0.0f);
    return;
  }
  float3 lower(FLT_MAX), upper(-FLT_MAX);
  for (const BakeAOTriangle &tri : tris) {
    lower = math::min(lower, math::min(tri.a, math::min(tri.b, tri.c)));
    upper = math::max(upper, math::max(tri.a, math::max(tri.b, tri.c)));
  }
  const float3 extent = upper - lower;
  const int axis = math::dominant_axis(extent);
  const int mid = tris.size() / 2;
  const auto compare = [axis](const BakeAOTriangle &a, const BakeAOTriangle &b) {
    return a.a[axis] + a.b[axis] + a.c[axis] < b.a[axis] + b.b[axis] + b.c[axis];
  };
  std::nth_element(tris.begin(), tris.begin() + mid, tris.end(), compare);
  bake_ao_build_nodes(tris.take_front(mid), nodes);
  bake_ao_build_nodes(tris.drop_front(mid), nodes);
  nodes[index].origin = lower;
  nodes[index].edge_or_max = float4(upper, 0.0f);
  nodes[index].escape = nodes.size();
}

static gpu::StorageBuf *bake_ao_scene(Depsgraph *depsgraph, BakeUniform &uniform)
{
  Vector<BakeAOTriangle> triangles;
  DEGObjectIterSettings settings = {};
  settings.depsgraph = depsgraph;
  settings.flags = DEG_OBJECT_ITER_FOR_RENDER_ENGINE_FLAGS;
  DEG_OBJECT_ITER_BEGIN (&settings, ob) {
    if (ob->type != OB_MESH || (ob->visibility_flag & OB_HIDE_SHADOW)) {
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
      triangles.append({world(tri.x), world(tri.y), world(tri.z)});
    }
  }
  DEG_OBJECT_ITER_END;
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
  return GPU_storagebuf_create_ex(nodes.size() * sizeof(BakeAONode),
                                  nodes.data(), GPU_USAGE_STATIC, "Bake AO geometry");
}

/**
 * Convert a bake pass type to the pass handled by the bake shader.
 *
 * \return -1 if the pass is not supported.
 */
static int bake_shader_pass_get(const eScenePassType pass_type)
{
  switch (pass_type) {
    case SCE_PASS_AO:
      return BAKE_PASS_AO;
    case SCE_PASS_POSITION:
      return BAKE_PASS_POSITION;
    case SCE_PASS_UV:
      return BAKE_PASS_UV;
    default:
      return -1;
  }
}

static const char *bake_pass_name_get(const eScenePassType pass_type)
{
  switch (pass_type) {
    case SCE_PASS_NORMAL:
      return "Normal";
    case SCE_PASS_POSITION:
      return "Position";
    case SCE_PASS_UV:
      return "UV";
    case SCE_PASS_AO:
      return "Ambient Occlusion";
    case SCE_PASS_DIFFUSE_COLOR:
      return "Diffuse Color";
    case SCE_PASS_COMBINED:
      return "Combined";
    default:
      return "Unknown";
  }
}

static bool bake_is_projected(const BakePixel pixel_array[], const size_t pixels_num)
{
  /* Selected to active baking resolves the shading point on another object, which needs ray
   * casting against the selected meshes. Detect it from the populated pixel array. */
  for (size_t i = 0; i < pixels_num; i++) {
    if (pixel_array[i].object_id != 0) {
      return true;
    }
  }
  return false;
}

/**
 * Fill `verts` with the triangles of one bake image: only the faces whose material is baked into
 * `image` and that overlap its UDIM tile are kept.
 *
 * \return false if the mesh has no UV map to bake to.
 */
static bool bake_verts_build(const Mesh &mesh,
                             const BakeTargets &targets,
                             const BakeImage &image,
                             const float3x3 *normal_matrix,
                             Vector<BakeVert> &verts)
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  const StringRefNull uv_map_name = mesh.active_uv_map_name();
  const VArraySpan<float2> uv_map = *attributes.lookup<float2>(uv_map_name,
                                                              bke::AttrDomain::Corner);
  if (uv_map.is_empty()) {
    return false;
  }

  const VArraySpan<int> material_indices = *attributes.lookup<int>("material_index",
                                                                   bke::AttrDomain::Face);

  const int tris_num = math::poly_to_tri_count(mesh.faces_num, mesh.corners_num);
  if (tris_num == 0) {
    return true;
  }

  Array<int3> corner_tris(tris_num);
  bke::mesh::corner_tris_calc(
      mesh.vert_positions(), mesh.faces(), mesh.corner_verts(), corner_tris);

  const Span<float3> normals = normal_matrix ? mesh.corner_normals() : Span<float3>();
  const Span<int> tri_faces = mesh.corner_tri_faces();
  const Span<float3> vert_positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();

  const float2 uv_min = float2(image.uv_offset[0], image.uv_offset[1]);
  const float2 uv_max = uv_min + float2(1.0f);

  const int materials_num = targets.materials_num;

  auto face_image_get = [&](const int face_index) -> const blender::Image * {
    if (materials_num == 0 || targets.material_to_image == nullptr) {
      return image.image;
    }
    const int material_index = (!material_indices.is_empty()) ?
                                   clamp_i(material_indices[face_index], 0, materials_num - 1) :
                                   0;
    return targets.material_to_image[material_index];
  };

  for (const int tri_index : IndexRange(tris_num)) {
    /* Only bake the faces that are linked to this image. */
    if (face_image_get(tri_faces[tri_index]) != image.image) {
      continue;
    }

    const int3 tri = corner_tris[tri_index];

    /* Cull the triangles that do not overlap this UDIM tile. Triangles that straddle the tile
     * border are clipped by the rasterizer. */
    float2 tri_min = uv_map[tri[0]];
    float2 tri_max = tri_min;
    for (int a = 1; a < 3; a++) {
      tri_min = math::min(tri_min, uv_map[tri[a]]);
      tri_max = math::max(tri_max, uv_map[tri[a]]);
    }
    if (tri_max.x < uv_min.x || tri_min.x > uv_max.x || tri_max.y < uv_min.y ||
        tri_min.y > uv_max.y)
    {
      continue;
    }

    for (int a = 0; a < 3; a++) {
      const int corner = tri[a];
      const float3 &pos = vert_positions[corner_verts[corner]];
      const float2 &uv = uv_map[corner];

      BakeVert vert = {};
      copy_v3_v3(vert.pos, pos);
      copy_v2_v2(vert.uv, uv);
      if (normal_matrix) {
        copy_v3_v3(vert.nor, math::normalize(*normal_matrix * normals[corner]));
      }
      verts.append(vert);
    }
  }

  return true;
}

static int bake_material_channel_get(const eScenePassType pass_type)
{
  switch (pass_type) {
    case SCE_PASS_NORMAL:
      return BAKE_MATERIAL_NORMAL;
    case SCE_PASS_ROUGHNESS:
      return BAKE_MATERIAL_ROUGHNESS;
    case SCE_PASS_SHADOW:
      return BAKE_MATERIAL_SHADOW;
    case SCE_PASS_COMBINED:
      return BAKE_MATERIAL_COMBINED;
    case SCE_PASS_EMIT:
      return BAKE_MATERIAL_EMISSION;
    case SCE_PASS_DIFFUSE_COLOR:
      return BAKE_MATERIAL_DIFFUSE;
    case SCE_PASS_GLOSSY_COLOR:
      return BAKE_MATERIAL_GLOSSY;
    case SCE_PASS_TRANSM_COLOR:
      return BAKE_MATERIAL_TRANSMISSION;
    default:
      return -1;
  }
}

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

static void bake_shadow_coverage(Instance &inst,
                                 const Object &receiver,
                                 const Mesh &mesh,
                                 const BakePixel *pixels,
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
        if (scale == 1 || BLI_bvhtree_find_nearest(
                              bvh.tree, center, &nearest, bvh.nearest_callback, &bvh) == -1)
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

/** Draw mesh surface materials in the active UV map instead of camera space. */
static bool bake_material_draw(RenderEngine &engine,
                              Object &object,
                              const BakeTargets &targets,
                              const BakeImage &image,
                              const int2 extent,
                              const int channel,
                              const int pass_filter,
                              MutableSpan<uint64_t> coverage)
{
  Mesh &mesh = DRW_object_get_data_for_drawing<Mesh>(object);
  if (mesh.active_uv_map_name().is_empty()) {
    BKE_report(engine.reports, RPT_ERROR, "EEVEE bake: the mesh has no active UV map");
    return false;
  }

  DRWContext draw_ctx(DRWContext::CUSTOM, engine.depsgraph, extent);
  draw_ctx.acquire_data();

  /* The pass selects the closure, independently of the Combined contribution switches.
   * With no lighting selected, keep the material-only shader for the raw color pass. */
  int lobes = 0;
  switch (channel) {
    case BAKE_MATERIAL_DIFFUSE:
      lobes = BAKE_DIRECT_DIFFUSE;
      break;
    case BAKE_MATERIAL_GLOSSY:
      lobes = BAKE_DIRECT_GLOSSY;
      break;
    case BAKE_MATERIAL_TRANSMISSION:
      lobes = BAKE_DIRECT_TRANSMISSION;
      break;
  }
  const bool surface_pass = lobes != 0;
  const bool shadow = channel == BAKE_MATERIAL_SHADOW;
  const bool combined = channel == BAKE_MATERIAL_COMBINED;
  const bool lit = shadow || combined || surface_pass;
  const int exclude = shadow ? RE_GetScene(engine.re)->eevee.bake_shadow_exclude : 0;
  const bool world = !(exclude & EEVEE_SHADOW_BAKE_ENVIRONMENT);
  const bool emission = !shadow || (pass_filter & R_BAKE_PASS_FILTER_EMIT);
  if (shadow || combined) {
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_DIFFUSE, BAKE_DIRECT_DIFFUSE);
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_GLOSSY, BAKE_DIRECT_GLOSSY);
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_TRANSM, BAKE_DIRECT_TRANSMISSION);
  }
  /* Each group follows the diffuse, glossy, transmission order of the shader closure mask. */
  const int direct_lobes = lobes & ~(exclude / EEVEE_SHADOW_BAKE_DIFFUSE_DIRECT);
  const int indirect_lobes = lobes & ~(exclude / EEVEE_SHADOW_BAKE_DIFFUSE_INDIRECT);
  const int color_lobes = (combined || (pass_filter & R_BAKE_PASS_FILTER_COLOR)) ?
                              lobes & ~(exclude / EEVEE_SHADOW_BAKE_DIFFUSE_COLOR) :
                              0;
  const bool direct = lit && (pass_filter & R_BAKE_PASS_FILTER_DIRECT) && (!shadow || direct_lobes);
  const bool indirect = lit && (pass_filter & R_BAKE_PASS_FILTER_INDIRECT) &&
                        (!shadow || indirect_lobes);
  if (shadow && !direct && !indirect) {
    BKE_report(engine.reports, RPT_ERROR, "Shadow requires an enabled lighting contribution");
    draw_ctx.release_data();
    return false;
  }
  draw::Texture irradiance_tx("Bake irradiance");
  std::unique_ptr<Instance> lighting;
  if (direct || indirect) {
    Vector<float3> positions, normals;
    Vector<int> indices;
    const Span<int3> triangles = mesh.corner_tris();
    const Span<int> corner_verts = mesh.corner_verts();
    const Span<float3> vertices = mesh.vert_positions();
    const BakePixel *pixels = engine.bake.pixels + image.offset;
    for (const int64_t i : IndexRange(int64_t(image.width) * image.height)) {
      const BakePixel &pixel = pixels[i];
      if (pixel.object_id != engine.bake.object_id ||
          !triangles.index_range().contains(pixel.primitive_id))
      {
        continue;
      }
      const int3 tri = triangles[pixel.primitive_id];
      const float u = pixel.uv[0], v = pixel.uv[1];
      const float3 position = vertices[corner_verts[tri[0]]] * u +
                              vertices[corner_verts[tri[1]]] * v +
                              vertices[corner_verts[tri[2]]] * (1.0f - u - v);
      positions.append(math::transform_point(object.object_to_world(), position));
      if (indirect) {
        const float3 e1 = vertices[corner_verts[tri[1]]] - vertices[corner_verts[tri[0]]];
        const float3 e2 = vertices[corner_verts[tri[2]]] - vertices[corner_verts[tri[0]]];
        const float3x3 transform(object.object_to_world());
        normals.append(math::normalize(math::cross(transform * e1, transform * e2)));
      }
      if (indirect || !coverage.is_empty()) {
        indices.append(int(i));
      }
    }
    if (!positions.is_empty()) {
      lighting = std::make_unique<Instance>();
      lighting->draw_ctx = &draw_ctx;
      lighting->init_light_bake(engine.depsgraph, DRW_manager_get());
      lighting->volume_probes.bake.texture_bake_receivers_sync(positions, indirect);
      lighting->render_sync();
      while (lighting->materials.queued_shaders_count > 0) {
        GPU_pass_cache_wait_for_all();
        lighting->render_sync();
      }
      if (!coverage.is_empty()) {
        bake_shadow_coverage(
            *lighting, object, mesh, pixels, indices, extent.x / image.width, positions, coverage);
      }
      lighting->sampling.step();
      if (indirect) {
        gpu::FrameBuffer *target = GPU_framebuffer_active_get();
        const int layers = shadow ? 6 : 3;
        Array<float4> irradiance(layers * int64_t(image.width) * image.height, float4(0.0f));
        lighting->uniform_data.push_update();
        const bool ok = lighting->volume_probes.bake.texture_bake_indirect(
            positions, normals, indices, channel, world, emission, irradiance);
        GPU_framebuffer_bind(target);
        GPU_framebuffer_viewport_set(target, 0, 0, extent.x, extent.y);
        if (!ok) {
          BKE_report(engine.reports, RPT_ERROR, "EEVEE bake: indirect surface capture failed");
          lighting.reset();
          draw_ctx.release_data();
          return false;
        }
        irradiance_tx.ensure_2d_array(gpu::TextureFormat::SFLOAT_32_32_32_32,
                                      int2(image.width, image.height),
                                      layers,
                                      GPU_TEXTURE_USAGE_SHADER_READ,
                                      reinterpret_cast<const float *>(irradiance.data()));
      }
      else {
        lighting->volume_probes.bake.texture_bake_render_shadows();
      }
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                         GPU_BARRIER_SHADER_STORAGE);
    }
  }
  const bool has_irradiance = irradiance_tx.is_valid();
  if (!has_irradiance) {
    irradiance_tx.ensure_2d_array(gpu::TextureFormat::SFLOAT_32_32_32_32, int2(1), 3);
    irradiance_tx.clear(float4(0.0f));
  }
  int contributions = direct_lobes | (indirect_lobes << BAKE_INDIRECT_SHIFT) |
                      (color_lobes << BAKE_COLOR_SHIFT);
  SET_FLAG_FROM_TEST(contributions, world, BAKE_WORLD_LIGHTING);
  SET_FLAG_FROM_TEST(contributions, has_irradiance, BAKE_INDIRECT_LIGHTING);
  SET_FLAG_FROM_TEST(contributions, direct, BAKE_DIRECT_LIGHTING);
  SET_FLAG_FROM_TEST(
      contributions, combined && (pass_filter & R_BAKE_PASS_FILTER_EMIT), BAKE_COMBINED_EMISSION);
  const int shader_channel = surface_pass && (direct || indirect) ? BAKE_MATERIAL_COMBINED :
                                                                  channel;

  const int material_count = BKE_id_material_used_with_fallback_eval(mesh.id);
  Array<const GPUMaterial *> materials(material_count, nullptr);
  blender::Material *default_material = BKE_material_default_surface();
  ShaderModule &shaders = *ShaderModule::module_get();
  for (const int slot : materials.index_range()) {
    if (targets.material_to_image && targets.materials_num > 0 &&
        targets.material_to_image[std::min(slot, targets.materials_num - 1)] != image.image)
    {
      continue;
    }
    blender::Material *material = BKE_object_material_get_eval(&object, slot + 1);
    if (material == nullptr || material->nodetree == nullptr) {
      material = default_material;
    }
    const eMaterialPipeline pipeline = lighting ? MAT_PIPE_BAKE_DIRECT : MAT_PIPE_BAKE_MATERIAL;
    GPUMaterial *gpumat = shaders.material_shader_get(
        material, material->nodetree, pipeline, MAT_GEOM_MESH, false, nullptr);
    if (GPU_material_status(gpumat) != GPU_MAT_SUCCESS) {
      BKE_reportf(engine.reports,
                  RPT_ERROR,
                  "EEVEE bake: could not compile material \"%s\"",
                  material->id.name + 2);
      lighting.reset();
      draw_ctx.release_data();
      return false;
    }
    materials[slot] = gpumat;
  }

  {
    draw::Manager manager;
    manager.begin_sync();
    const draw::ResourceHandleRange handle = manager.resource_handle(draw::ObjectRef(&object));
    draw::View view("Bake material");
    view.sync(float4x4::identity(), float4x4::identity());

    UniformDataModule uniforms;
    uniforms.pipeline.ray_type = RAY_TYPE_CAMERA;
    uniforms.push_update();
    SamplingDataBuf sampling("Bake sampling");
    static_cast<SamplingData &>(sampling) = {};
    sampling.push_update();
    UtilityTexture utility;

    DRW_mesh_batch_cache_validate(mesh);
    /* The texpaint request ensures the active UV layer is available even when the material
     * itself does not read that layer. */
    DRW_cache_mesh_surface_texpaint_get(&object);
    const Span<draw::Batch *> batches = DRW_cache_object_surface_material_get(&object, materials);
    TaskGraph *tasks = BLI_task_graph_create();
    DRW_mesh_batch_cache_create_requested(
        *tasks, object, mesh, *RE_GetScene(engine.re), false, false);
    BLI_task_graph_work_and_wait(tasks);
    BLI_task_graph_free(tasks);

    draw::PassSimple pass("Bake material");
    pass.init();
    pass.state_set(DRW_STATE_WRITE_COLOR);
    if (lighting) {
      pass.bind_resources(lighting->uniform_data);
      pass.bind_resources(lighting->sampling);
      pass.bind_resources(lighting->lights);
      pass.bind_resources(lighting->shadows);
      pass.bind_resources(lighting->sphere_probes);
    }
    else {
      pass.bind_resources(uniforms);
      pass.bind_ssbo(SAMPLING_BUF_SLOT, &sampling);
    }
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, utility);
    pass.bind_texture(VOLUME_PROBE_TEX_SLOT, irradiance_tx);
    for (const int slot : materials.index_range()) {
      if (materials[slot] == nullptr || batches[slot] == nullptr) {
        continue;
      }
      GPUMaterial *gpumat = const_cast<GPUMaterial *>(materials[slot]);
      manager.register_layer_attributes(gpumat);
      pass.material_set(manager, gpumat);
      const int sample_scale = extent.x / image.width;
      pass.push_constant("bake_sample_scale", sample_scale);
      /* Supersampling already provides independent blue noise samples. */
      const int render_samples = RE_GetScene(engine.re)->eevee.taa_render_samples;
      const int shadow_samples = std::clamp(render_samples / (sample_scale * sample_scale), 1, 64);
      pass.push_constant("bake_shadow_samples", shadow_samples);
      float4 world_coord(0.0f);
      if (has_irradiance) {
        const SphereProbeData &world = lighting->sphere_probes.world_sphere_probe();
        const SphereProbeUvArea &area = world.atlas_coord;
        world_coord = float4(area.offset.x, area.offset.y, area.scale, area.layer);
      }
      pass.push_constant("bake_world_coord", world_coord);
      pass.push_constant("bake_channel", shader_channel);
      pass.push_constant("bake_contributions", contributions);
      pass.push_constant("bake_uv_offset", float2(image.uv_offset[0], image.uv_offset[1]));
      pass.draw(batches[slot], handle);
    }
    manager.end_sync();
    manager.submit(pass, view);
  }
  lighting.reset();
  draw_ctx.release_data();
  return true;
}

void bake_from_object(RenderEngine *engine,
                      Object *object,
                      const int pass_type,
                      const int pass_filter,
                      const int width,
                      const int height)
{
  BakeTargets *targets = engine->bake.targets;
  float *result = engine->bake.result;
  BLI_assert(targets != nullptr);
  if (targets == nullptr || result == nullptr || engine->re == nullptr) {
    return;
  }

  const eScenePassType scene_pass = eScenePassType(pass_type);
  const int channel = bake_material_channel_get(scene_pass);
  const bool material_pass = channel >= 0;
  const int shader_pass = bake_shader_pass_get(scene_pass);
  if (!material_pass && shader_pass == -1) {
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: the \"%s\" pass is not supported yet",
                bake_pass_name_get(scene_pass));
    return;
  }

  if (channel == BAKE_MATERIAL_SHADOW &&
      (!(pass_filter & (R_BAKE_PASS_FILTER_DIRECT | R_BAKE_PASS_FILTER_INDIRECT)) ||
       !(pass_filter & (R_BAKE_PASS_FILTER_DIFFUSE | R_BAKE_PASS_FILTER_GLOSSY |
                        R_BAKE_PASS_FILTER_TRANSM))))
  {
    BKE_report(engine->reports, RPT_ERROR, "Shadow requires lighting and a surface contribution");
    return;
  }

  if (targets->images.is_empty() || engine->bake.image_id >= targets->images.size()) {
    BKE_report(engine->reports, RPT_ERROR, "EEVEE bake: no bake image to write to");
    return;
  }

  if (bake_is_projected(engine->bake.pixels, targets->pixels_num)) {
    BKE_report(engine->reports,
               RPT_ERROR,
               "EEVEE bake: baking selected to active needs ray casting between the high and low "
               "resolution meshes, which is not supported yet");
    return;
  }

  Mesh *mesh = BKE_object_get_evaluated_mesh(object);
  if (mesh == nullptr) {
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: object \"%s\" has no evaluated mesh",
                object->id.name + 2);
    return;
  }

  const BakeImage &image = targets->images[engine->bake.image_id];

  Vector<BakeVert> verts;
  const bool ao = shader_pass == BAKE_PASS_AO;
  const float3x3 normal_matrix = math::transpose(float3x3(object->world_to_object()));
  if (!material_pass &&
      !bake_verts_build(*mesh, *targets, image, ao ? &normal_matrix : nullptr, verts))
  {
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: object \"%s\" has no UV map to bake to",
                object->id.name + 2);
    return;
  }

  /* Nothing to bake into this image, it is already cleared. */
  if (!material_pass && verts.is_empty()) {
    return;
  }

  Scene *scene = RE_GetScene(engine->re);
  const int aa_samples = clamp_i(scene->eevee.bake_aa_samples, 1, BAKE_AA_SAMPLES_MAX);

  /* Rasterizing needs a GPU context. When the bake runs on a job thread, the render must own its
   * own context (see `bake_invoke()`), otherwise enabling a context here would try to share the
   * viewport context with the main thread and deadlock. */
  if (!BLI_thread_is_main() && RE_system_gpu_context_get(engine->re) == nullptr) {
    BKE_report(engine->reports,
               RPT_ERROR,
               "EEVEE bake: no GPU context available for this bake, start it from the Bake panel");
    return;
  }

  /* The GPU context is not guaranteed to be active on the thread running the bake. */
  DRW_render_context_enable(engine->re);

  if (width > GPU_max_texture_size() / aa_samples || height > GPU_max_texture_size() / aa_samples ||
      !GPU_is_safe_texture_size(width * aa_samples, height * aa_samples))
  {
    BKE_report(engine->reports,
               RPT_ERROR,
               "EEVEE bake: supersampled image exceeds GPU limits, reduce anti-aliasing or resolution");
    DRW_render_context_disable(engine->re);
    return;
  }

  gpu::Shader *shader = nullptr;
  gpu::UniformBuf *ubo = nullptr;
  gpu::Batch *batch = nullptr;
  int rays_per_fragment = 1;
  std::unique_ptr<gpu::StorageBuf, decltype(&GPU_storagebuf_free)> ao_buf(
      nullptr, GPU_storagebuf_free);
  if (!material_pass) {
    shader = GPU_shader_create_from_info_name(ao ? "eevee_bake_ao" : "eevee_bake_data");
    if (shader == nullptr) {
      BKE_report(engine->reports, RPT_ERROR, "EEVEE bake: failed to compile the bake shader");
      DRW_render_context_disable(engine->re);
      return;
    }

    BakeUniform bake_uni = {};
    bake_uni.model_matrix = float4x4(object->object_to_world());
    bake_uni.uv_offset = float2(image.uv_offset[0], image.uv_offset[1]);
    bake_uni.pass_type = shader_pass;
    if (ao) {
      /* Distribute the AO budget over the subpixels, at least one ray each. */
      const SceneEEVEE &eevee = scene->eevee;
      const int samples = eevee.bake_ao_samples > 0 ? eevee.bake_ao_samples :
                                                     eevee.taa_render_samples;
      const int grid = aa_samples * aa_samples;
      rays_per_fragment = 1 + (samples - 1) / grid;
      bake_uni.ao_samples = rays_per_fragment;
      bake_uni.ao_grid_size = aa_samples;
      const float distance = scene->eevee.fast_gi_distance;
      bake_uni.ao_distance = distance > 0.0f ? distance : FLT_MAX;
      ao_buf.reset(bake_ao_scene(engine->depsgraph, bake_uni));
      if (!ao_buf) {
        BKE_report(engine->reports, RPT_ERROR, "EEVEE bake: AO geometry exceeds GPU buffer limits");
        GPU_shader_free(shader);
        DRW_render_context_disable(engine->re);
        return;
      }
    }

    ubo = GPU_uniformbuf_create_ex(
        sizeof(BakeUniform), &bake_uni, "eevee_bake_uniform");

    GPUVertFormat format = {0};
    GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
    GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32);
    GPU_vertformat_attr_add(&format, "nor", gpu::VertAttrType::SFLOAT_32_32_32);
    gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
    GPU_vertbuf_data_alloc(*vbo, uint(verts.size()));
    for (const int i : verts.index_range()) {
      GPU_vertbuf_vert_set(vbo, i, &verts[i]);
    }
    GPU_vertbuf_use(vbo);
    batch = GPU_batch_create_ex(GPU_PRIM_TRIS, vbo, nullptr, GPU_BATCH_OWNS_VBO);

  }

  /* Render target, at the super-sampled resolution. */
  const int tex_width = width * aa_samples;
  const int tex_height = height * aa_samples;
  char err_out[256] = "";
  GPUOffScreen *offscreen = GPU_offscreen_create(tex_width,
                                                 tex_height,
                                                 false,
                                                 gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                 GPU_TEXTURE_USAGE_ATTACHMENT |
                                                     GPU_TEXTURE_USAGE_HOST_READ,
                                                 true,
                                                 err_out);
  if (offscreen == nullptr) {
    ao_buf.reset();
    BKE_reportf(engine->reports, RPT_ERROR, "EEVEE bake: %s", err_out);
    if (batch) {
      GPU_batch_discard(batch);
      GPU_uniformbuf_free(ubo);
      GPU_shader_free(shader);
    }
    DRW_render_context_disable(engine->re);
    return;
  }

  GPU_offscreen_bind(offscreen, false);
  /* The offscreen bind does not touch the viewport, which may be left over from the preview or
   * viewport rendering that shares this GPU context. */
  GPU_framebuffer_viewport_set(
      GPU_framebuffer_active_get(), 0, 0, tex_width, tex_height);

  /* Without depth test, primitives overwrite each other in submission order, which matches the
   * behavior of the generic bake rasterizer (the last triangle of an overlapping UV area wins). */
  GPU_depth_test(GPU_DEPTH_NONE);
  GPU_blend(GPU_BLEND_NONE);
  GPU_face_culling(GPU_CULL_NONE);
  GPU_scissor_test(false);
  GPU_color_mask(true, true, true, true);
  GPU_matrix_identity_set();

  GPU_framebuffer_clear_color(GPU_framebuffer_active_get(), double4(0.0));
  /* A receiver inside an opaque caster cannot see transmitted light. Keep raw material
   * color independent of the surrounding geometry. */
  const bool contact = channel == BAKE_MATERIAL_SHADOW ||
                       (channel == BAKE_MATERIAL_TRANSMISSION &&
                        (pass_filter & (R_BAKE_PASS_FILTER_DIRECT | R_BAKE_PASS_FILTER_INDIRECT)));
  Array<uint64_t> coverage(contact ? int64_t(width) * height : 0, 0);
  if (material_pass) {
    if (!bake_material_draw(*engine,
                            *object,
                            *targets,
                            image,
                            int2(tex_width, tex_height),
                            channel,
                            pass_filter,
                            coverage))
    {
      GPU_offscreen_unbind(offscreen, false);
      GPU_offscreen_free(offscreen);
      DRW_render_context_disable(engine->re);
      return;
    }
  }
  else {
    GPU_batch_set_shader(batch, shader);
    /* The uniform block location is resolved through the shader interface, as the slot number and
     * the actual binding location are not guaranteed to match on every backend. */
    const int ubo_binding = GPU_shader_get_ubo_binding(shader, "bake_uni");
    if (ubo_binding >= 0) {
      GPU_uniformbuf_bind(ubo, ubo_binding);
    }
    if (ao_buf) {
      gpu::StorageBuf *noise = GPU_storagebuf_create_ex(
          sizeof(lut::blue_noise), lut::blue_noise, GPU_USAGE_STATIC, "Bake AO blue noise");
      GPU_storagebuf_bind(noise, GPU_shader_get_ssbo_binding(shader, "ao_noise"));
      GPU_storagebuf_bind(ao_buf.get(), GPU_shader_get_ssbo_binding(shader, "ao_nodes"));

      /* Bound the duration of individual draws at high sample counts. Scissoring keeps UV
       * derivatives and the noise sequence continuous across strips. */
      constexpr int ray_budget = 16 * 1024 * 1024;
      const int rows = std::max(1, ray_budget / rays_per_fragment / tex_width);
      GPU_scissor_test(true);
      for (int y = 0; y < tex_height; y += rows) {
        GPU_scissor(0, y, tex_width, std::min(rows, tex_height - y));
        GPU_batch_draw(batch);
        if (y + rows < tex_height) {
          GPU_flush();
        }
      }
      GPU_scissor_test(false);
      GPU_storagebuf_unbind(noise);
      GPU_storagebuf_free(noise);
      GPU_storagebuf_unbind(ao_buf.get());
      ao_buf.reset();
    }
    else {
      GPU_batch_draw(batch);
    }
  }
  GPU_finish();
  GPU_offscreen_unbind(offscreen, false);

  /* Read complete sample rows in strips. A single 64x readback of a 2K bake would require
   * another 4 GiB of host memory in addition to the render target. */
  constexpr int64_t readback_budget = 64 * 1024 * 1024;
  const int64_t row_bytes = int64_t(tex_width) * aa_samples * sizeof(float4);
  const int rows = std::clamp(int(readback_budget / row_bytes), 1, height);
  Array<float> readback(int64_t(tex_width) * aa_samples * rows * 4);
  for (int start = 0; start < height; start += rows) {
    const int count = std::min(rows, height - start);
    GPU_offscreen_read_color_region(offscreen,
                                    GPU_DATA_FLOAT,
                                    0,
                                    start * aa_samples,
                                    tex_width,
                                    count * aa_samples,
                                    readback.data());
    const float *pixels = readback.data();
    const int channels_num = targets->channels_num;
    const float sample_scale = 1.0f / float(aa_samples * aa_samples);

    threading::parallel_for(IndexRange(start, count), 8, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        for (const int x : IndexRange(width)) {
          float4 accumulated = float4(0.0f);
          for (const int sy : IndexRange(aa_samples)) {
            const int py = (y - start) * aa_samples + sy;
            for (const int sx : IndexRange(aa_samples)) {
              if (!coverage.is_empty() &&
                  (coverage[y * width + x] & (uint64_t(1) << (sy * aa_samples + sx))))
              {
                continue;
              }
              const int px = x * aa_samples + sx;
              const size_t index = (size_t(py) * size_t(tex_width) + size_t(px)) * 4;
              accumulated += float4(
                  pixels[index], pixels[index + 1], pixels[index + 2], pixels[index + 3]);
            }
          }
          accumulated *= sample_scale;
          if (channel == BAKE_MATERIAL_NORMAL && accumulated.w > 0.0f) {
            const float3 normal = math::normalize(float3(accumulated.x, accumulated.y, accumulated.z));
            accumulated = float4(normal, 1.0f);
          }

          float *dst = result +
                       (image.offset + size_t(y) * size_t(width) + size_t(x)) * channels_num;
          dst[0] = accumulated.x;
          dst[1] = accumulated.y;
          dst[2] = accumulated.z;
          if (channels_num > 3) {
            /* Alpha is not part of any of the supported passes. */
            dst[3] = 1.0f;
          }
        }
      }
    });
  }

  GPU_offscreen_free(offscreen);
  if (batch) {
    GPU_batch_discard(batch);
    GPU_uniformbuf_free(ubo);
    GPU_shader_free(shader);
  }

  DRW_render_context_disable(engine->re);
}

}  // namespace blender::eevee
