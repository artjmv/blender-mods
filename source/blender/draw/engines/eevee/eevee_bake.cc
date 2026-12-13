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
 *   rendered at `bake_aa_samples` times the bake resolution and box filtered down on resolve.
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
#include "BKE_camera.h"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_batch.hh"
#include "GPU_capabilities.hh"
#include "GPU_framebuffer.hh"
#include "GPU_index_buffer.hh"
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
#include "eevee_bake_visibility.hh"
#include "eevee_instance.hh"
#include "eevee_lut.hh"
#include "eevee_shader.hh"

namespace blender::eevee {

/** Vertex layout shared with `eevee_bake.bsl.hh`. */
struct BakeVert {
  float pos[3];
  float uv[2];
  float nor[3];
  /** Rasterized texel in UV space. Equals `uv` unless baking selected to active. */
  float clip[2];
};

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

/** Is this pixel a projection hit on the source object currently being baked? */
static bool bake_pixel_is_hit(const BakePixel &pixel,
                              const int object_id,
                              const int triangles_num)
{
  /* Pixels that the projection never wrote keep uninitialized values (*#BakePixel arrays are not
   * zeroed), so all the fields have to be validated, not only the object id. */
  return pixel.object_id == object_id && pixel.primitive_id >= 0 &&
         pixel.primitive_id < triangles_num && !pixel.is_margin && pixel.uv[0] >= -1e-3f &&
         pixel.uv[1] >= -1e-3f && (pixel.uv[0] + pixel.uv[1]) <= 1.0f + 1e-3f;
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
      copy_v2_v2(vert.clip, uv);
      if (normal_matrix) {
        copy_v3_v3(vert.nor, math::normalize(*normal_matrix * normals[corner]));
      }
      verts.append(vert);
    }
  }

  return true;
}

static gpu::Batch *bake_batch_create(const Span<BakeVert> verts,
                                     const Span<uint> indices = {})
{
  GPUVertFormat format = {0};
  GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32);
  GPU_vertformat_attr_add(&format, "nor", gpu::VertAttrType::SFLOAT_32_32_32);
  GPU_vertformat_attr_add(&format, "clip", gpu::VertAttrType::SFLOAT_32_32);
  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo, uint(verts.size()));
  for (const int i : verts.index_range()) {
    GPU_vertbuf_vert_set(vbo, i, &verts[i]);
  }
  GPU_vertbuf_use(vbo);
  gpu::IndexBuf *ibo = nullptr;
  if (!indices.is_empty()) {
    const int tris_num = int(indices.size()) / 3;
    GPUIndexBufBuilder builder;
    GPU_indexbuf_init(&builder, GPU_PRIM_TRIS, uint(tris_num), uint(verts.size()));
    for (const int tri : IndexRange(tris_num)) {
      GPU_indexbuf_add_tri_verts(
          &builder, indices[tri * 3 + 0], indices[tri * 3 + 1], indices[tri * 3 + 2]);
    }
    ibo = GPU_indexbuf_build(&builder);
  }
  return GPU_batch_create_ex(GPU_PRIM_TRIS,
                             vbo,
                             ibo,
                             GPUBatchFlag(GPU_BATCH_OWNS_VBO |
                                          (ibo != nullptr ? GPU_BATCH_OWNS_INDEX : 0)));
}

/**
 * Selected to active: the shared projection (`RE_bake_pixels_populate_from_objects`) stores, for
 * every texel of the destination, the triangle and the barycentric coordinate of the *source* mesh
 * surface point that the projection ray hit. Only the target of the bake owns the texel, and the
 * shaded surface is the source.
 *
 * Rasterizing the source UV layout would shade other surface points and write other texels, and a
 * mesh triangle cannot carry the per texel shading coordinates since they are not affine over the
 * destination island (the ray does not follow the destination parametrization). Emit one quad per
 * hit texel instead: it covers exactly its texel of the destination layout and carries the shading
 * data of its projected point, which reproduces what Cycles evaluates in
 * `kernel/integrator/init_from_bake.h` at the interpolated `(primitive, u, v)` of the source.
 *
 * The quad is given a small extent inside the surface tangent plane so that screen space
 * derivatives stay valid (the AO pass derives the geometric normal from them), while the shading
 * position, normal and UV remain the ones of the projected point.
 */
struct BakeSurfels {
  Vector<BakeVert> verts;
  Vector<uint> indices;
};

static void bake_surfels_build(const Object &object,
                               const Mesh &mesh,
                               const BakeImage &image,
                               const BakePixel *pixels,
                               const int object_id,
                               BakeSurfels &surfels)
{
  const Span<int3> triangles = mesh.corner_tris();
  const int triangles_num = int(triangles.size());
  if (triangles_num == 0) {
    return;
  }
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  const Span<float3> corner_normals = mesh.corner_normals();
  const bke::AttributeAccessor attributes = mesh.attributes();
  const StringRefNull uv_map_name = mesh.active_uv_map_name();
  const VArraySpan<float2> uv_map = *attributes.lookup<float2>(uv_map_name,
                                                              bke::AttrDomain::Corner);

  const float3x3 normal_matrix = math::transpose(float3x3(object.world_to_object()));
  const float2 tile(image.uv_offset[0], image.uv_offset[1]);
  const float2 texel_size(1.0f / image.width, 1.0f / image.height);

  for (const int64_t i : IndexRange(int64_t(image.width) * image.height)) {
    const BakePixel &pixel = pixels[i];
    if (!bake_pixel_is_hit(pixel, object_id, triangles_num)) {
      continue;
    }

    const int3 tri = triangles[pixel.primitive_id];
    const float u = pixel.uv[0];
    const float v = pixel.uv[1];
    const float w = 1.0f - u - v;
    const float3 p0 = positions[corner_verts[tri[0]]];
    const float3 p1 = positions[corner_verts[tri[1]]];
    const float3 p2 = positions[corner_verts[tri[2]]];
    const float3 position = p0 * u + p1 * v + p2 * w;

    const float3 n0 = corner_normals[tri[0]];
    const float3 n1 = corner_normals[tri[1]];
    const float3 n2 = corner_normals[tri[2]];
    float3 normal = n0 * u + n1 * v + n2 * w;
    if (math::length_squared(normal) < 1e-20f) {
      normal = math::cross(p1 - p0, p2 - p0);
    }
    if (math::length_squared(normal) < 1e-20f) {
      continue;
    }
    normal = math::normalize(normal);

    /* Surface UV of the projected point, which is what the UV pass outputs. */
    const float2 uv = uv_map.is_empty() ? float2(0.0f) :
                                          uv_map[tri[0]] * u + uv_map[tri[1]] * v +
                                              uv_map[tri[2]] * w;

    /* Small quad in the tangent plane, used to keep the derivatives non-zero. */
    const float3x3 basis = math::from_up_axis<float3x3>(normal);
    const float edge = math::max(math::length(p1 - p0),
                                math::max(math::length(p2 - p0), math::length(p2 - p1)));
    const float size = math::max(edge * 1e-3f, 1e-6f);
    const float3 axis_x = basis * float3(size, 0.0f, 0.0f);
    const float3 axis_y = basis * float3(0.0f, size, 0.0f);

    const int x = int(i % image.width);
    const int y = int(i / image.width);
    const float2 uv_min = tile + float2(x, y) * texel_size;
    const float2 uv_max = uv_min + texel_size;

    const float3 corners[4] = {position - axis_x - axis_y,
                               position + axis_x - axis_y,
                               position + axis_x + axis_y,
                               position - axis_x + axis_y};
    const float2 clip[4] = {uv_min,
                             float2(uv_max.x, uv_min.y),
                             uv_max,
                             float2(uv_min.x, uv_max.y)};

    const uint base = uint(surfels.verts.size());
    for (int c = 0; c < 4; c++) {
      BakeVert vert = {};
      copy_v3_v3(vert.pos, corners[c]);
      copy_v2_v2(vert.uv, uv);
      copy_v3_v3(vert.nor, math::normalize(normal_matrix * normal));
      copy_v2_v2(vert.clip, clip[c]);
      surfels.verts.append(vert);
    }
    surfels.indices.append(base + 0);
    surfels.indices.append(base + 1);
    surfels.indices.append(base + 2);
    surfels.indices.append(base + 0);
    surfels.indices.append(base + 2);
    surfels.indices.append(base + 3);
  }
}

static bool bake_environment_draw(RenderEngine &engine,
                                  const Object &object,
                                  const BakeImage &image,
                                  const int2 extent,
                                  MutableSpan<BakeVert> verts)
{
  /* Reuse the data pass's tile clipping and material-to-image selection. */
  const float2 offset(image.uv_offset[0], image.uv_offset[1]);
  for (BakeVert &vert : verts) {
    copy_v3_v3(vert.pos, math::transform_point(object.object_to_world(), float3(vert.pos)));
    copy_v2_v2(vert.clip, float2(vert.clip) - offset);
  }
  DRWContext draw_ctx(DRWContext::CUSTOM, engine.depsgraph, extent);
  draw_ctx.acquire_data();
  bool ready;
  {
    draw::Batch batch(bake_batch_create(verts));
    auto inst = std::make_unique<Instance>();
    inst->draw_ctx = &draw_ctx;
    inst->init_light_bake(engine.depsgraph, DRW_manager_get());
    inst->manager->begin_sync();
    ready = inst->world.sync_bake(&batch);
    inst->manager->end_sync();
    if (ready) {
      inst->uniform_data.pipeline.ray_type = RAY_TYPE_CAMERA;
      inst->uniform_data.push_update();
      inst->sampling.step();
      draw::View view("Bake environment");
      view.sync(float4x4::identity(), float4x4::identity());
      inst->pipelines.world.render(view);
    }
  }
  draw_ctx.release_data();
  if (!ready) {
    BKE_report(engine.reports, RPT_ERROR, "EEVEE bake: failed to compile the world shader");
  }
  return ready;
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

/** Draw mesh surface materials in the active UV map instead of camera space. */
static bool bake_material_draw(RenderEngine &engine,
                              Object &object,
                              const BakeTargets &targets,
                              const BakeImage &image,
                              const int2 extent,
                              const int channel,
                              const int pass_filter,
                              Array<uint64_t> &coverage)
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
  const SceneEEVEE &eevee = RE_GetScene(engine.re)->eevee;
  const int exclude = shadow ? eevee.bake_shadow_exclude :
                      combined ? eevee.bake_combined_exclude : 0;
  const bool world = !(exclude & EEVEE_BAKE_EXCLUDE_ENVIRONMENT);
  /* The Combined EMIT pass controls the receiver, not illumination from other emitters. */
  const bool emission = shadow ? (pass_filter & R_BAKE_PASS_FILTER_EMIT) != 0 :
                                 !(exclude & R_BAKE_PASS_FILTER_EMIT);
  const bool lights = !(exclude & EEVEE_BAKE_EXCLUDE_LIGHTS);
  const bool contacts = !(exclude & EEVEE_BAKE_EXCLUDE_CONTACT_SHADOWS);
  if (shadow || combined) {
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_DIFFUSE, BAKE_DIRECT_DIFFUSE);
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_GLOSSY, BAKE_DIRECT_GLOSSY);
    SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_TRANSM, BAKE_DIRECT_TRANSMISSION);
  }
  /* Each group follows the diffuse, glossy, transmission order of the shader closure mask. */
  const int direct_lobes = lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_DIRECT);
  const int indirect_lobes = lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_INDIRECT);
  const bool albedo = combined ? !(exclude & R_BAKE_PASS_FILTER_COLOR) :
                                 (pass_filter & R_BAKE_PASS_FILTER_COLOR) != 0;
  const int color_lobes = albedo ? lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_COLOR) : 0;
  const bool direct = lit && (pass_filter & R_BAKE_PASS_FILTER_DIRECT) && direct_lobes;
  const bool indirect = lit && (pass_filter & R_BAKE_PASS_FILTER_INDIRECT) && indirect_lobes;
  if (shadow && !direct && !indirect) {
    BKE_report(engine.reports, RPT_ERROR, "Shadow requires an enabled lighting contribution");
    draw_ctx.release_data();
    return false;
  }
  /* Combined must use the same per-sample contact mask and visibility-filtered gather
   * as its individual lighting passes. Leave unlit material outputs untouched. */
  if (contacts && (direct || indirect)) {
    coverage.reinitialize(int64_t(image.width) * image.height);
    coverage.fill(0);
  }
  /* Mask each lobe before capture. A ray reaching the world or an emitter directly is
   * direct light even though EEVEE evaluates it with the probe pipeline. */
  int contributions = (direct ? direct_lobes : 0) |
                      ((indirect ? indirect_lobes : 0) << BAKE_INDIRECT_SHIFT) |
                      (color_lobes << BAKE_COLOR_SHIFT);
  SET_FLAG_FROM_TEST(contributions, !lights, BAKE_SKIP_LIGHTS);
  SET_FLAG_FROM_TEST(contributions, exclude & EEVEE_BAKE_EXCLUDE_LIGHT_SHADOWS, BAKE_UNSHADOWED);
  const bool capture = indirect || (direct && (world || emission));
  draw::Texture irradiance_tx("Bake irradiance");
  std::unique_ptr<Instance> lighting;
  if (direct || indirect) {
    Vector<float3> positions, normals;
    Vector<int> indices;
    const Span<int3> triangles = mesh.corner_tris();
    const Span<int> corner_verts = mesh.corner_verts();
    const Span<float3> vertices = mesh.vert_positions();
    const Span<BakePixel> pixels(engine.bake.pixels + image.offset,
                                 int64_t(image.width) * image.height);
    for (const int64_t i : pixels.index_range()) {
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
      if (capture) {
        const float3 e1 = vertices[corner_verts[tri[1]]] - vertices[corner_verts[tri[0]]];
        const float3 e2 = vertices[corner_verts[tri[2]]] - vertices[corner_verts[tri[0]]];
        const float3x3 transform(object.object_to_world());
        normals.append(math::normalize(math::cross(transform * e1, transform * e2)));
      }
      if (capture || !coverage.is_empty()) {
        indices.append(int(i));
      }
    }
    if (!positions.is_empty()) {
      lighting = std::make_unique<Instance>();
      lighting->draw_ctx = &draw_ctx;
      lighting->init_light_bake(engine.depsgraph, DRW_manager_get());
      lighting->volume_probes.bake.texture_bake_receivers_sync(positions, capture);
      lighting->render_sync();
      while (lighting->materials.queued_shaders_count > 0) {
        GPU_pass_cache_wait_for_all();
        lighting->render_sync();
      }
      if (!coverage.is_empty()) {
        bake_contact_coverage(
            *lighting, object, mesh, pixels, indices, extent.x / image.width, positions, coverage);
      }
      lighting->sampling.step();
      if (capture) {
        gpu::FrameBuffer *target = GPU_framebuffer_active_get();
        const BakeIndirectOptions options{
            shadow, !coverage.is_empty(), world, emission, contributions};
        const int layers = options.layer_count();
        Array<float4> irradiance(layers * int64_t(image.width) * image.height, float4(0.0f));
        lighting->uniform_data.push_update();
        const bool ok = lighting->volume_probes.bake.texture_bake_indirect(
            positions, normals, indices, options, irradiance);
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
  SET_FLAG_FROM_TEST(contributions, world, BAKE_WORLD_LIGHTING);
  SET_FLAG_FROM_TEST(contributions, has_irradiance, BAKE_SURFEL_LIGHTING);
  SET_FLAG_FROM_TEST(contributions, direct && lights, BAKE_DIRECT_LIGHTING);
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
    const Scene &scene = *DEG_get_evaluated_scene(engine.depsgraph);
    const Object *camera = scene.camera;
    if (camera && scene.r.bake.view_from == R_BAKE_VIEW_FROM_ACTIVE_CAMERA &&
        !ELEM(channel, BAKE_MATERIAL_NORMAL, BAKE_MATERIAL_ROUGHNESS))
    {
      /* Only shading uses this view. Rasterization stays in UV space, including texels
       * outside the camera frustum. */
      CameraParams params;
      BKE_camera_params_init(&params);
      BKE_camera_params_from_object(&params, camera);
      BKE_camera_params_compute_viewplane(
          &params, scene.r.xsch, scene.r.ysch, scene.r.xasp, scene.r.yasp);
      BKE_camera_params_compute_matrix(&params);
      float4x4 camera_to_world = camera->object_to_world();
      camera_to_world.view<3, 3>() = math::normalize(float3x3(camera_to_world));
      view.sync(math::invert(camera_to_world), float4x4(params.winmat));
      contributions |= BAKE_VIEW_CAMERA;
    }
    else {
      view.sync(float4x4::identity(), float4x4::identity());
    }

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
  const bool environment = scene_pass == SCE_PASS_ENVIRONMENT;
  if (!material_pass && !environment && shader_pass == -1) {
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

  Mesh *mesh = BKE_object_get_evaluated_mesh(object);
  if (mesh == nullptr) {
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: object \"%s\" has no evaluated mesh",
                object->id.name + 2);
    return;
  }

  const BakeImage &image = targets->images[engine->bake.image_id];

  const bool projected = engine->bake.is_projected;
  const bool ao = shader_pass == BAKE_PASS_AO;

  if (projected && material_pass) {
    /* The material pipelines evaluate the node tree at the rasterized surface point, so a
     * projected bake has to rasterize the *source* surface into the destination layout. Its
     * shading coordinates are per texel and not expressible by a mesh triangle (see
     * `bake_surfels_build`), so the material evaluation has to happen on a per texel proxy mesh
     * that this bake does not build yet. Report it instead of writing a wrong result. */
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: the \"%s\" pass does not support baking selected to active yet",
                bake_pass_name_get(scene_pass));
    return;
  }

  Vector<BakeVert> verts;
  Vector<uint> indices;
  if (projected) {
    BakeSurfels surfels;
    bake_surfels_build(*object,
                        *mesh,
                        image,
                        engine->bake.pixels + image.offset,
                        engine->bake.object_id,
                        surfels);
    verts = std::move(surfels.verts);
    indices = std::move(surfels.indices);
  }
  else {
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
  if (!material_pass && !environment) {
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

    batch = bake_batch_create(verts, indices);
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
  Array<uint64_t> coverage;
  if (material_pass || environment) {
    const int2 extent(tex_width, tex_height);
    const bool success =
        environment ?
            bake_environment_draw(*engine, *object, image, extent, verts) :
            bake_material_draw(
                *engine, *object, *targets, image, extent, channel, pass_filter, coverage);
    if (!success) {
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
  /* Selected to active writes only the texels whose projection ray reached the source object that
   * is being baked: the other texels of the same images belong to other sources, to misses, or
   * were never covered by the active object, and must keep the value another source wrote. */
  const Span<BakePixel> image_pixels(engine->bake.pixels + image.offset,
                                    int64_t(width) * int64_t(height));
  const int triangles_num = int(mesh->corner_tris().size());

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
          if (projected &&
              !bake_pixel_is_hit(image_pixels[y * width + x],
                                 engine->bake.object_id,
                                 triangles_num))
          {
            continue;
          }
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
