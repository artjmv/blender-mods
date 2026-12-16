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
#include <bit>
#include <cinttypes>
#include <cstring>
#include <memory>

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_bit_span_ops.hh"
#include "BLI_bit_vector.hh"
#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_utils.hh"
#include "BLI_path_utils.hh"
#include "BLI_rect.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_system.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"
#include "BLI_time.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_camera.h"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_batch.hh"
#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_context.hh"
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

#include "IMB_imbuf.hh"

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
#include "eevee_bake_curvature.hh"
#include "eevee_bake_geometry.hh"
#include "eevee_bake_sampling.hh"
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
  /** Destination UV, independent of the render UV even on the same mesh. */
  float clip[2];
  float geometric_normal[3];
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
    case SCE_PASS_THICKNESS:
      return "Thickness";
    case SCE_PASS_CURVATURE:
      return "Curvature";
    default:
      return "Unknown";
  }
}

/** Is this pixel a projection hit on the source object currently being baked? */
static bool bake_pixel_is_hit(const BakePixel &pixel, const int object_id, const int triangles_num)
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
                             Vector<BakeVert> &verts,
                             const Span<float3> normal_override = {})
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  const StringRef raster_name = targets.uv_layer.is_empty() ? StringRef(mesh.active_uv_map_name()) :
                                                            targets.uv_layer;
  const VArraySpan<float2> uv_map = *attributes.lookup<float2>(raster_name,
                                                               bke::AttrDomain::Corner);
  if (uv_map.is_empty()) {
    return false;
  }

  /* Cycles reads ATTR_STD_UV at the hit, not the layer used for coverage. Keep corner
   * indexing so a shared vertex can carry different coordinates on either side of a seam. */
  const VArraySpan<float2> source_uv = *attributes.lookup<float2>(mesh.default_uv_map_name(),
                                                                  bke::AttrDomain::Corner);
  const VArraySpan<int> material_indices = *attributes.lookup<int>("material_index",
                                                                   bke::AttrDomain::Face);

  const int tris_num = math::poly_to_tri_count(mesh.faces_num, mesh.corners_num);
  if (tris_num == 0) {
    return true;
  }

  Array<int3> corner_tris(tris_num);
  bke::mesh::corner_tris_calc(
      mesh.vert_positions(), mesh.faces(), mesh.corner_verts(), corner_tris);

  const Span<float3> normals = normal_matrix ?
                                    (normal_override.is_empty() ? mesh.corner_normals() :
                                                                  normal_override) :
                                    Span<float3>();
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

    float3 face_normal(0.0f);
    if (normal_matrix) {
      const float3 pa = vert_positions[corner_verts[tri[0]]];
      const float3 pb = vert_positions[corner_verts[tri[1]]];
      const float3 pc = vert_positions[corner_verts[tri[2]]];
      face_normal = math::normalize(*normal_matrix * math::cross(pb - pa, pc - pa));
    }
    for (int a = 0; a < 3; a++) {
      const int corner = tri[a];
      const float3 &pos = vert_positions[corner_verts[corner]];
      const float2 &uv = uv_map[corner];

      BakeVert vert = {};
      copy_v3_v3(vert.pos, pos);
      if (!source_uv.is_empty()) {
        copy_v2_v2(vert.uv, source_uv[corner]);
      }
      copy_v2_v2(vert.clip, uv);
      if (normal_matrix) {
        copy_v3_v3(vert.nor, math::normalize(*normal_matrix * normals[corner]));
        copy_v3_v3(vert.geometric_normal, face_normal);
      }
      verts.append(vert);
    }
  }

  return true;
}

static gpu::Batch *bake_batch_create(const Span<BakeVert> verts, const bool points = false)
{
  GPUVertFormat format = {0};
  GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32);
  GPU_vertformat_attr_add(&format, "nor", gpu::VertAttrType::SFLOAT_32_32_32);
  GPU_vertformat_attr_add(&format, "clip", gpu::VertAttrType::SFLOAT_32_32);
  GPU_vertformat_attr_add(&format, "geometric_normal", gpu::VertAttrType::SFLOAT_32_32_32);
  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo, uint(verts.size()));
  for (const int i : verts.index_range()) {
    GPU_vertbuf_vert_set(vbo, i, &verts[i]);
  }
  GPU_vertbuf_use(vbo);
  return GPU_batch_create_ex(
      points ? GPU_PRIM_POINTS : GPU_PRIM_TRIS, vbo, nullptr, GPU_BATCH_OWNS_VBO);
}

/* One point per covered sample. AO cannot derive the face normal from neighboring
 * fragments across projection discontinuities, so pass it explicitly. */
static void bake_points_build(const Object &object,
                              const Mesh &mesh,
                              const BakeImage &image,
                              const BakePixel *pixels,
                              const int object_id,
                              Vector<BakeVert> &verts,
                              const Span<float3> normal_override = {})
{
  const Span<int3> triangles = mesh.corner_tris();
  const int triangles_num = int(triangles.size());
  if (triangles_num == 0) {
    return;
  }
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> positions = mesh.vert_positions();
  const Span<float3> corner_normals = normal_override.is_empty() ? mesh.corner_normals() :
                                                                   normal_override;
  const bke::AttributeAccessor attributes = mesh.attributes();
  const StringRefNull uv_map_name = mesh.default_uv_map_name();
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
    const float2 uv = uv_map.is_empty() ?
                          float2(0.0f) :
                          uv_map[tri[0]] * u + uv_map[tri[1]] * v + uv_map[tri[2]] * w;

    const float2 center(float(i % image.width) + 0.5f, float(i / image.width) + 0.5f);
    BakeVert vert = {};
    copy_v3_v3(vert.pos, position);
    copy_v2_v2(vert.uv, uv);
    copy_v3_v3(vert.nor, math::normalize(normal_matrix * normal));
    copy_v3_v3(vert.geometric_normal,
               math::normalize(normal_matrix * math::cross(p1 - p0, p2 - p0)));
    copy_v2_v2(vert.clip, tile + center * texel_size);
    verts.append(vert);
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
    draw::Batch batch(bake_batch_create(verts, engine.bake.is_projected));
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
    case SCE_PASS_ALPHA:
      return BAKE_MATERIAL_ALPHA;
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

static int bake_lobes_from_filter(const int pass_filter)
{
  int lobes = 0;
  SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_DIFFUSE, BAKE_DIRECT_DIFFUSE);
  SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_GLOSSY, BAKE_DIRECT_GLOSSY);
  SET_FLAG_FROM_TEST(lobes, pass_filter & R_BAKE_PASS_FILTER_TRANSM, BAKE_DIRECT_TRANSMISSION);
  return lobes;
}

/* Packed scene BVH shared by every window and every source object of one bake operation.
 * Selected to Active calls the engine once per window, so rebuilding the tree there repeats
 * an O(triangles) pass over an unchanged scene. */
struct BakeSceneBvh {
  bool built = false;
  bool valid = false;
  Vector<float4> tree;
};

/* Return the packed scene BVH of the current bake operation, building it at most once. */
static const BakeSceneBvh &bake_scene_bvh_get(BakeTargets &targets, Depsgraph *depsgraph)
{
  if (targets.scene_cache) {
    return *static_cast<const BakeSceneBvh *>(targets.scene_cache.get());
  }
  auto cache = std::make_shared<BakeSceneBvh>();
  cache->built = true;
  cache->valid = bake_scene_bvh_build(depsgraph, cache->tree);
  targets.scene_cache = cache;
  return *cache;
}

/** Curvature BVH cached across the windows and images baked from the same object. */
struct BakeCurvatureCache {
  const Object *object = nullptr;
  bool smooth_normals = false;
  bool thickness = false;
  BakeCurvatureBvh bvh;
};

static const BakeCurvatureBvh &bake_curvature_bvh_get(BakeTargets &targets,
                                                     const Object &object,
                                                     const Mesh &mesh,
                                                     const bool thickness,
                                                     const bool smooth_normals)
{
  if (targets.curvature_cache) {
    const auto *existing = static_cast<const BakeCurvatureCache *>(targets.curvature_cache.get());
    if (existing->object == &object && existing->smooth_normals == smooth_normals &&
        existing->thickness == thickness) {
      return existing->bvh;
    }
  }
  auto cache = std::make_shared<BakeCurvatureCache>();
  cache->object = &object;
  cache->smooth_normals = smooth_normals;
  cache->thickness = thickness;
  if (thickness) {
    cache->bvh.tree = bake_exit_tree(object, mesh);
    cache->bvh.valid = !cache->bvh.tree.is_empty();
  }
  else {
    bake_curvature_bvh_build(object, mesh, smooth_normals, cache->bvh);
  }
  targets.curvature_cache = cache;
  return cache->bvh;
}

/** Draw mesh surface materials in the active UV map instead of camera space. */
static bool bake_material_draw(RenderEngine &engine,
                               Object &object,
                               BakeTargets &targets,
                               const BakeImage &image,
                               const int2 extent,
                               const int channel,
                               const int pass_filter,
                               Array<uint64_t> &coverage)
{
  Mesh &mesh = DRW_object_get_data_for_drawing<Mesh>(object);
  const bool projected = engine.bake.is_projected;
  if (!projected && mesh.active_uv_map_name().is_empty()) {
    BKE_report(engine.reports, RPT_ERROR, "EEVEE bake: the mesh has no active UV map");
    return false;
  }

  DRWContext draw_ctx(DRWContext::CUSTOM, engine.depsgraph, extent);
  draw_ctx.acquire_data();

  /* Profiling for `BLENDER_EEVEE_BAKE_STATS`: the per-window costs are what Selected to Active
   * repeats, so they are reported apart from the rasterization. */
  const double time_start = BLI_time_now_seconds();
  double time_bvh = 0.0;
  double time_capture = 0.0;
  double time_setup = 0.0;
  double time_trace = 0.0;
  double time_upload = 0.0;
  double time_draw = 0.0;
  bool bvh_reused = false;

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
  const bool shadow = channel == BAKE_MATERIAL_SHADOW;
  const bool combined = channel == BAKE_MATERIAL_COMBINED;
  const SceneEEVEE &eevee = RE_GetScene(engine.re)->eevee;
  const int shadow_samples = eevee.bake_shadow_samples;
  const int diffuse_samples = eevee.bake_diffuse_samples;
  const int glossy_samples = eevee.bake_glossy_samples;
  const int combined_samples = eevee.bake_combined_samples;
  const int transmission_samples = eevee.bake_transmission_samples;
  const int exclude = shadow   ? eevee.bake_shadow_exclude :
                      combined ? eevee.bake_combined_exclude :
                                 0;
  const bool world = !(exclude & EEVEE_BAKE_EXCLUDE_ENVIRONMENT);
  /* The Combined EMIT pass controls the receiver, not illumination from other emitters. */
  const bool emission = shadow ? (pass_filter & R_BAKE_PASS_FILTER_EMIT) != 0 :
                                 !(exclude & R_BAKE_PASS_FILTER_EMIT);
  const bool lights = !(exclude & EEVEE_BAKE_EXCLUDE_LIGHTS);
  const bool contacts = !(exclude & EEVEE_BAKE_EXCLUDE_CONTACT_SHADOWS);
  if (shadow || combined) {
    lobes = bake_lobes_from_filter(pass_filter);
  }
  /* Diffuse, Glossy, Transmission and Combined share one UV lighting path: without Fast GI
   * or ray tracing EEVEE has no bounced light, so Indirect must stay empty. The World still
   * lights the receiver through its probe. Shadow keeps its own capture ratio. */
  const bool diffuse_channel = channel == BAKE_MATERIAL_DIFFUSE;
  const bool glossy_channel = channel == BAKE_MATERIAL_GLOSSY;
  const bool transmission_channel = channel == BAKE_MATERIAL_TRANSMISSION;
  const bool surface_channel = diffuse_channel || glossy_channel || transmission_channel ||
                               combined;
  const bool surface_pass = surface_channel;
  const bool lit = shadow || combined || surface_pass;
  /* Each group follows the diffuse, glossy, transmission order of the shader closure mask. */
  const int direct_lobes = lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_DIRECT);
  const int indirect_lobes = lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_INDIRECT);
  const bool albedo = combined ? !(exclude & R_BAKE_PASS_FILTER_COLOR) :
                                 (pass_filter & R_BAKE_PASS_FILTER_COLOR) != 0;
  const int color_lobes = albedo ? lobes & ~(exclude / EEVEE_BAKE_EXCLUDE_DIFFUSE_COLOR) : 0;
  const bool direct = lit && (pass_filter & R_BAKE_PASS_FILTER_DIRECT) && direct_lobes;
  bool indirect = lit && (pass_filter & R_BAKE_PASS_FILTER_INDIRECT) && indirect_lobes;
  const int pass_samples = diffuse_channel ? diffuse_samples :
                           glossy_channel ? glossy_samples :
                           transmission_channel ? transmission_samples :
                           combined ? combined_samples :
                           RE_GetScene(engine.re)->eevee.taa_render_samples;
  /* Fast GI supplies the bounce and the surfel radiance cache; Ray Tracing supplies the
   * screen-space specular transport. Each is independent in the renderer, so keep both flags
   * apart: Indirect needs either bounce source, while only the specular tracer reads the
   * geometric BVH. The World is a light source of its own and never depends on the gather. */
  const bool fast_gi = (eevee.flag & SCE_EEVEE_FAST_GI_ENABLED) != 0;
  const bool ray_tracing = (eevee.flag & SCE_EEVEE_SSR_ENABLED) != 0;
  const bool gi_enabled = fast_gi || ray_tracing;
  if (surface_channel && !gi_enabled) {
    indirect = false;
  }
  const bool world_probe = projected || surface_channel;
  /* Reflection and refraction share the scene BVH and the radiance cache, so the same tracer
   * covers Glossy and Transmission. Only a channel with an enabled specular lobe builds it. */
  const bool specular_lobe = (((direct ? direct_lobes : 0) | (indirect ? indirect_lobes : 0)) &
                              (BAKE_DIRECT_GLOSSY | BAKE_DIRECT_TRANSMISSION)) != 0;
  const bool specular_channel = glossy_channel || transmission_channel || combined;
  /* The specular tracer mirrors the renderer's screen-space ray tracing: Fast GI never turns
   * the geometric tracer on, it only supplies the bounce and the surfel cache. Without Ray
   * Tracing the specular lobes sample the World probe, as EEVEE does when a trace misses. */
  const bool specular_trace = !shadow && specular_channel && ray_tracing && (direct || indirect) &&
                              specular_lobe;
  Span<float4> bvh_tree;
  bool has_bvh = false;
  if (specular_trace) {
    const double time_bvh_start = BLI_time_now_seconds();
    bvh_reused = targets.scene_cache != nullptr;
    const BakeSceneBvh &bvh = bake_scene_bvh_get(targets, engine.depsgraph);
    has_bvh = bvh.valid && !bvh.tree.is_empty();
    if (has_bvh) {
      /* Borrow the cached tree: packing it again per window is exactly the cost to avoid. */
      bvh_tree = bvh.tree;
    }
    time_bvh = BLI_time_now_seconds() - time_bvh_start;
  }
  /* The World is a source of its own: with only the environment influence enabled the
   * Shadow ratio is driven by the world irradiance alone, without any light objects. */
  const bool env_only = shadow && world && !direct && !indirect;
  if (shadow && !direct && !indirect && !world) {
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
  /* Projected receivers have no screen-space footprint for EEVEE Fast GI, and a disabled GI
   * setup has no bounce data. Evaluate first-hit environment light with the World probe.
   * The shadow catcher still needs both the occluded and unoccluded integrals. */
  SET_FLAG_FROM_TEST(contributions,
                     world_probe && !shadow && world && (contributions & BAKE_DIRECT_DIFFUSE),
                     BAKE_WORLD_DIFFUSE_PROBE);
  SET_FLAG_FROM_TEST(contributions,
                     surface_channel && world_probe && world &&
                         (contributions & BAKE_DIRECT_DIFFUSE),
                     BAKE_WORLD_GEOMETRIC_VISIBILITY);
  SET_FLAG_FROM_TEST(contributions, has_bvh, BAKE_SPECULAR_TRACE);
  const bool capture = (surface_channel && !gi_enabled) ?
                           false :
                           (indirect || (direct && (world || emission)) || env_only);
  /* Without a raster view of the receiver there is nothing to measure occlusion with except
   * the scene geometry, at the same distance EEVEE's World lighting uses. */
  const bool ambient_visibility = world && capture && !glossy_channel;
  const float ambient_radius = eevee.fast_gi_distance;
  draw::Texture irradiance_tx("Bake irradiance");
  /* Host mirrors of the surfel radiance cache exported for the specular tracer. */
  MutableSpan<float4> glossy_cache;
  MutableSpan<uint> glossy_grid;
  std::unique_ptr<Instance> lighting;
  const double time_setup_start = BLI_time_now_seconds();
  bool setup_timed = false;
  double time_setup_pre = 0.0;
  double time_positions = 0.0, time_init = 0.0, time_sync = 0.0, time_rsync = 0.0,
         time_cover = 0.0, time_upload_tx = 0.0;
  if (direct || indirect || env_only) {
    Vector<float3> positions, normals;
    Vector<int> indices;
    const Span<int3> triangles = mesh.corner_tris();
    const Span<int> corner_verts = mesh.corner_verts();
    const Span<float3> vertices = mesh.vert_positions();
    const Span<BakePixel> pixels(engine.bake.pixels + image.offset,
                                 int64_t(image.width) * image.height);
    Vector<int64_t> valid_pixels;
    for (const int64_t i : pixels.index_range()) {
      const BakePixel &pixel = pixels[i];
      if (pixel.object_id != engine.bake.object_id ||
          !triangles.index_range().contains(pixel.primitive_id))
      {
        continue;
      }
      valid_pixels.append(i);
    }
    const int64_t valid_count = valid_pixels.size();
    positions.resize(valid_count);
    if (capture) {
      normals.resize(valid_count);
    }
    if (capture || !coverage.is_empty()) {
      indices.resize(valid_count);
    }
    const float4x4 object_to_world = object.object_to_world();
    const float3x3 normal_transform(object_to_world);
    threading::parallel_for(IndexRange(valid_count), 512, [&](const IndexRange range) {
      for (const int64_t k : range) {
        const int64_t i = valid_pixels[k];
        const BakePixel &pixel = pixels[i];
        const int3 tri = triangles[pixel.primitive_id];
        const float u = pixel.uv[0], v = pixel.uv[1];
        const float3 position = vertices[corner_verts[tri[0]]] * u +
                                vertices[corner_verts[tri[1]]] * v +
                                vertices[corner_verts[tri[2]]] * (1.0f - u - v);
        positions[k] = math::transform_point(object_to_world, position);
        if (capture) {
          const float3 e1 = vertices[corner_verts[tri[1]]] - vertices[corner_verts[tri[0]]];
          const float3 e2 = vertices[corner_verts[tri[2]]] - vertices[corner_verts[tri[0]]];
          normals[k] = math::normalize(math::cross(normal_transform * e1,
                                                   normal_transform * e2));
        }
        if (capture || !coverage.is_empty()) {
          indices[k] = int(i);
        }
      }
    });
    time_positions = BLI_time_now_seconds() - time_setup_start;
    if (!positions.is_empty()) {
      const double ti0 = BLI_time_now_seconds();
      lighting = std::make_unique<Instance>();
      lighting->draw_ctx = &draw_ctx;
      lighting->init_light_bake(engine.depsgraph, DRW_manager_get());
      lighting->uniform_data.data.film.scaling_factor = 1;
      time_init = BLI_time_now_seconds() - ti0;
      const double ts0 = BLI_time_now_seconds();
      lighting->volume_probes.bake.texture_bake_receivers_sync(
          positions, capture && !targets.engine_cache, shadow && direct ? std::max(extent.x, extent.y) : 0);
      time_sync = BLI_time_now_seconds() - ts0;
      const double tr0 = BLI_time_now_seconds();
      lighting->render_sync();
      while (lighting->materials.queued_shaders_count > 0) {
        GPU_pass_cache_wait_for_all();
        lighting->render_sync();
      }
      time_rsync = BLI_time_now_seconds() - tr0;
      const double tc0 = BLI_time_now_seconds();
      if (!coverage.is_empty()) {
        bake_contact_coverage(
            *lighting, object, mesh, pixels, indices, extent.x / image.width, positions, coverage);
      }
      lighting->sampling.step();
      time_cover = BLI_time_now_seconds() - tc0;
      if (capture) {
        gpu::FrameBuffer *target = GPU_framebuffer_active_get();
        const BakeIndirectOptions options{
            shadow,
            !coverage.is_empty(),
            world,
            emission,
            contributions,
            ambient_visibility,
            ambient_radius,
            shadow ? shadow_samples : pass_samples,
            shadow || surface_channel,
            pass_samples,
            &engine,
            specular_channel && specular_lobe};
        const int layers = options.irradiance_layer_count();
        Array<float4> irradiance(layers * int64_t(image.width) * image.height, float4(0.0f));
        lighting->uniform_data.push_update();
        time_setup_pre = BLI_time_now_seconds() - time_setup_start;
        time_setup += time_setup_pre;
        setup_timed = true;
        const double time_capture_start = BLI_time_now_seconds();
        const bool ok = lighting->volume_probes.bake.texture_bake_indirect(
            positions,
            normals,
            indices,
            options,
            projected && targets.raster_width ? &targets.engine_cache : nullptr,
            irradiance);
        time_capture += BLI_time_now_seconds() - time_capture_start;
        GPU_framebuffer_bind(target);
        GPU_framebuffer_viewport_set(target, 0, 0, extent.x, extent.y);
        if (!ok) {
          if (!RE_engine_test_break(&engine)) {
            BKE_report(
                engine.reports, RPT_ERROR, "EEVEE bake: indirect surface capture failed");
          }
          lighting.reset();
          draw_ctx.release_data();
          return false;
        }
        if (specular_channel && specular_lobe) {
          glossy_cache = lighting->volume_probes.bake.bake_cache_data();
          glossy_grid = lighting->volume_probes.bake.bake_grid_data();
        }
        const double tt0 = BLI_time_now_seconds();
        irradiance_tx.ensure_2d_array(gpu::TextureFormat::SFLOAT_32_32_32_32,
                                      int2(image.width, image.height),
                                      layers,
                                      GPU_TEXTURE_USAGE_SHADER_READ,
                                      reinterpret_cast<const float *>(irradiance.data()));
        time_upload_tx = BLI_time_now_seconds() - tt0;
        if (RE_engine_test_break(&engine)) {
          lighting.reset();
          draw_ctx.release_data();
          return false;
        }
        if (surface_channel) {
          RE_engine_update_progress(&engine, 0.7f);
        }
      }
      else {
        gpu::FrameBuffer *target = GPU_framebuffer_active_get();
        if (surface_channel && !capture) {
          /* The direct World probe is evaluated in the material shader. */
          lighting->uniform_data.push_update();
          lighting->capture_view.render_world();
        }
        lighting->volume_probes.bake.texture_bake_render_shadows();
        GPU_framebuffer_bind(target);
        GPU_framebuffer_viewport_set(target, 0, 0, extent.x, extent.y);
      }
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                         GPU_BARRIER_SHADER_STORAGE);
    }
  }
  if (setup_timed) {
    time_setup += (BLI_time_now_seconds() - time_setup_start) - time_setup_pre - time_capture;
  }
  const bool has_irradiance = irradiance_tx.is_valid();
  if (!has_irradiance) {
    irradiance_tx.ensure_2d_array(gpu::TextureFormat::SFLOAT_32_32_32_32, int2(1), 3);
    irradiance_tx.clear(float4(0.0f));
  }
  /* Projected windows already contain one hit per AA subpixel. Keep their texture addressing
   * at scale 1, but distribute lighting samples over the original destination texel. */
  const int raster_scale = extent.x / image.width;
  const int aa_axis = (projected && targets.raster_width > 0) ?
                          RE_bake_aa_samples_get(RE_GetScene(engine.re)) :
                          raster_scale;
  const int aa_grid = aa_axis * aa_axis;
  const int fragment_samples = surface_channel ?
                                   max_ii(1, (pass_samples + aa_grid - 1) / aa_grid) :
                                   1;
  /* One buffer for the surfel radiance cache, its lookup grid and the scene BVH. A single
   * binding keeps the DRW object slots 8..11 untouched. Bind a header-only buffer otherwise
   * so the material shader resource table is always complete. The BVH is packed even without
   * a cache: a refracting tracer still needs the geometry, and a miss in the lookup grid only
   * returns no radiance. */
  const double time_trace_start = BLI_time_now_seconds();
  Array<float4> trace_data;
  {
    const bool has_cache = specular_channel && specular_lobe && !glossy_cache.is_empty() &&
                           glossy_cache.size() >= BAKE_CACHE_HEADER;
    const int cache_size = has_cache ? int(glossy_cache.size()) : 0;
    const int64_t grid_size = has_cache ? glossy_grid.size() : 0;
    const int64_t tree_size = has_bvh ? bvh_tree.size() : 0;
    trace_data.reinitialize(BAKE_CACHE_HEADER + cache_size + grid_size + tree_size);
    trace_data.as_mutable_span().fill(float4(0.0f));
    if (has_cache) {
      const Span<float4> cache = glossy_cache;
      for (const int i : cache.index_range()) {
        trace_data[i] = cache[i];
      }
    }
    if (has_bvh) {
      const int64_t grid_offset = cache_size;
      for (const int64_t k : IndexRange(grid_size)) {
        const uint value = glossy_grid[k];
        trace_data[grid_offset + k] = float4(float(value), 0.0f, 0.0f, 0.0f);
      }
      const int64_t tree_offset = grid_offset + grid_size;
      for (const int64_t k : bvh_tree.index_range()) {
        trace_data[tree_offset + k] = bvh_tree[k];
      }
      trace_data[2] = float4(has_cache ? trace_data[2].x : 0.0f,
                             float(grid_offset),
                             float(tree_offset),
                             float(tree_size));
    }
    /* The sample budget is independent of the radiance cache: Glossy reads it from here even
     * when a capture produced no surfels, so keep it populated in every case. */
    {
      const float max_roughness = (has_cache && fast_gi) ?
                                      eevee.ray_tracing_options.trace_max_roughness :
                                      (has_cache ? 1.0f : 0.0f);
      trace_data[3] = float4(float(fragment_samples), max_roughness, 0.0f, 0.0f);
    }
  }
  if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
    printf("Bake material channel=%d samples=%d subpixel=%d grid=%d direct=%d indirect=%d "
           "color=%d surfels=%d bvh=%d trace=%d fast_gi=%d ray_tracing=%d cache=%d tree=%d\n",
           channel,
           pass_samples,
           fragment_samples,
           aa_grid,
           direct ? direct_lobes : 0,
           indirect ? indirect_lobes : 0,
           color_lobes,
           int(trace_data[0].w),
           int(has_bvh),
           int(specular_trace),
           int(fast_gi),
           int(ray_tracing),
           int(trace_data[0].w > 0.0f),
           int(trace_data[2].w));
  }
  time_trace = BLI_time_now_seconds() - time_trace_start;
  const double time_upload_start = BLI_time_now_seconds();
  gpu::StorageBuf *trace_buf = GPU_storagebuf_create_ex(trace_data.size() * sizeof(float4),
                                                        trace_data.data(),
                                                        GPU_USAGE_STATIC,
                                                        "Bake specular trace");
  time_upload = BLI_time_now_seconds() - time_upload_start;
  BLI_SCOPED_DEFER([&]() { GPU_storagebuf_free(trace_buf); });
  SET_FLAG_FROM_TEST(contributions, world, BAKE_WORLD_LIGHTING);
  SET_FLAG_FROM_TEST(contributions, has_irradiance, BAKE_SURFEL_LIGHTING);
  /* The geometric visibility layer is only filled alongside the surfel capture. */
  SET_FLAG_FROM_TEST(contributions, has_irradiance && ambient_visibility,
                     BAKE_AMBIENT_VISIBILITY);
  SET_FLAG_FROM_TEST(contributions, direct && lights, BAKE_DIRECT_LIGHTING);
  SET_FLAG_FROM_TEST(
      contributions, combined && (pass_filter & R_BAKE_PASS_FILTER_EMIT), BAKE_COMBINED_EMISSION);
  /* A filtered surface pass without an active lighting contribution must stay empty.
   * Only the Color-only pass returns the raw material albedo. */
  const bool requests_light = (pass_filter &
                               (R_BAKE_PASS_FILTER_DIRECT | R_BAKE_PASS_FILTER_INDIRECT)) != 0;
  const bool lit_surface = surface_pass && (direct || indirect);
  const bool empty_surface = surface_pass && !lit_surface && (requests_light || color_lobes == 0);
  /* Keep the channel lighting on one shader path: Diffuse, Glossy, Transmission and
   * Combined share the closure classification, material evaluation and transport. */
  const int shader_channel = (lit_surface || empty_surface || combined) ? BAKE_MATERIAL_COMBINED :
                                                                           channel;

  const double time_draw_start = BLI_time_now_seconds();
  const int material_count = BKE_id_material_used_with_fallback_eval(mesh.id);
  Array<const GPUMaterial *> materials(material_count, nullptr);
  blender::Material *default_material = BKE_material_default_surface();
  ShaderModule &shaders = *ShaderModule::module_get();
  for (const int slot : materials.index_range()) {
    if (!projected && targets.material_to_image && targets.materials_num > 0 &&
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
    if (camera && scene.r.bake.view_from == R_BAKE_VIEW_FROM_ACTIVE_CAMERA) {
      /* Only shading uses this view. Rasterization stays in UV space, including texels
       * outside the camera frustum. */
      CameraParams params;
      BKE_camera_params_init(&params);
      BKE_camera_params_from_object(&params, camera);
      BKE_camera_params_compute_viewplane(
          &params, extent.x, extent.y, scene.r.xasp, scene.r.yasp);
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
    /* Bake bypasses Film::init(). Bump nodes divide hardware derivatives by the film
     * pixel scale; the bake raster already includes supersampling at full resolution. */
    uniforms.data.film.scaling_factor = 1;
    uniforms.pipeline.ray_type = RAY_TYPE_CAMERA;
    uniforms.push_update();
    SamplingDataBuf sampling("Bake sampling");
    static_cast<SamplingData &>(sampling) = {};
    sampling.push_update();
    UtilityTexture utility;

    DRW_mesh_batch_cache_validate(mesh);
    /* The texpaint request ensures the active UV layer is available even when the material
     * itself does not read that layer. */
    if (!projected) {
      DRW_cache_mesh_surface_texpaint_get(&object);
    }
    const Span<draw::Batch *> batches = DRW_cache_object_surface_material_get(&object, materials);
    TaskGraph *tasks = BLI_task_graph_create();
    DRW_mesh_batch_cache_create_requested(
        *tasks, object, mesh, *RE_GetScene(engine.re), false, false);
    BLI_task_graph_work_and_wait(tasks);
    BLI_task_graph_free(tasks);

    /* Group hits by source material and triangle. Borrow the mesh cache vertex buffers
     * unchanged (including generated attributes, tangents and all requested UVs).
     * Only the triangle index list and instance transforms are window-local. */
    const Span<int3> triangles = mesh.corner_tris();
    const Span<int> faces = mesh.corner_tri_faces();
    const VArray<int> slots = *mesh.attributes().lookup_or_default<int>(
        "material_index", bke::AttrDomain::Face, 0);
    const Span<BakePixel> pixels(engine.bake.pixels + image.offset,
                                 int64_t(image.width) * image.height);
    Array<Vector<int>> groups(material_count);
    Vector<float4> records;
    /* PassSimple reserves instance zero for the identity resource. */
    records.append(float4(0.0f));
    records.append(float4(0.0f));
    records.append(float4(0.0f));
    if (projected) {
      for (const int i : pixels.index_range()) {
        const BakePixel &hit = pixels[i];
        if (bake_pixel_is_hit(hit, engine.bake.object_id, int(triangles.size()))) {
          groups[std::clamp(slots[faces[hit.primitive_id]], 0, material_count - 1)].append(i);
        }
      }
    }
    Array<std::unique_ptr<draw::Batch>> projected_batches(material_count);
    gpu::StorageBuf *hit_buf = nullptr;
    draw::PassSimple pass("Bake material");
    pass.init();
    pass.state_set(DRW_STATE_WRITE_COLOR, projected ? 4 : 0);
    pass.bind_ssbo(BAKE_HIT_BUF_SLOT, &hit_buf);
    pass.bind_ssbo(BAKE_TRACE_BUF_SLOT, &trace_buf);
    if (lighting) {
      pass.bind_resources(lighting->uniform_data);
      pass.bind_resources(lighting->sampling);
      pass.bind_resources(lighting->lights);
      pass.bind_resources(lighting->shadows);
      pass.bind_resources(lighting->sphere_probes);
      pass.bind_ssbo(BAKE_WORLD_SH_BUF_SLOT, &lighting->sphere_probes.spherical_harmonics_buf());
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
      pass.push_constant("bake_sample_scale", raster_scale);
      int direct_samples = 1;
      if (shadow) {
        /* Supersampling already provides independent blue noise samples. */
        /* Further iterations would repeat the same noise texels at this UV sub-sample. */
        const int grid = raster_scale * raster_scale;
        direct_samples = std::clamp(shadow_samples / grid, 1, UTIL_TEX_SIZE * UTIL_TEX_SIZE);
      }
      else if (surface_channel) {
        /* The channel budget is shared by direct lighting and reflection rays. */
        direct_samples = fragment_samples;
      }
      pass.push_constant("bake_shadow_samples", direct_samples);
      float4 world_coord(0.0f);
      if (lighting) {
        /* The World probe is a light source of its own: the specular fallback and the shadow
         * ratio sample it even when no surfel layer was captured. */
        const SphereProbeData &world = lighting->sphere_probes.world_sphere_probe();
        const SphereProbeUvArea &area = world.atlas_coord;
        world_coord = float4(area.offset.x, area.offset.y, area.scale, area.layer);
      }
      pass.push_constant("bake_world_coord", world_coord);
      pass.push_constant("bake_channel", shader_channel);
      /* The refraction fallback lives in the shader transport: a refracting ray that the traced
       * BVH cannot resolve, or a bake without the tracer, samples the World probe along the
       * closure direction exactly as EEVEE does once a screen-space trace misses. */
      pass.push_constant("bake_contributions", contributions);
      pass.push_constant("bake_uv_offset", float2(image.uv_offset[0], image.uv_offset[1]));
      pass.push_constant("bake_projected", int(projected));
      if (!projected) {
        pass.draw(batches[slot], handle);
        continue;
      }
      Vector<int> &group = groups[slot];
      if (group.is_empty()) {
        continue;
      }
      std::sort(group.begin(), group.end(), [&](int a, int b) {
        return pixels[a].primitive_id < pixels[b].primitive_id;
      });
      gpu::Batch *batch = GPU_batch_calloc();
      GPU_batch_copy(batch, batches[slot]->gpu_batch());
      projected_batches[slot] = std::make_unique<draw::Batch>(batch);
      GPUIndexBufBuilder builder;
      GPU_indexbuf_init(&builder, GPU_PRIM_TRIS, uint(group.size()), mesh.corners_num);
      int first = 0;
      uint index = 0;
      for (const int j : group.index_range()) {
        const int i = group[j];
        const BakePixel &hit = pixels[i];
        const int3 tri = triangles[hit.primitive_id];
        /* barycentric_differentials_from_position() projects the position derivatives
         * onto the basis (P2 - P0, P2 - P1), but the hit weights multiply (P0 - P2,
         * P1 - P2). Negate the inverse below to preserve the direction of the finite
         * differences used by bump nodes, not just the size of the texture footprint. */
        const float det = hit.du_dx * hit.dv_dy - hit.du_dy * hit.dv_dx;
        const float2 center(float(i % image.width) + 0.5f, float(i / image.width) + 0.5f);
        /* The ray already picked the owning triangle. Avoid losing hits on shared edges to
         * the rasterizer's top-left rule. Keep the inset below a fraction of a sample. */
        const float2 du(hit.du_dx, hit.du_dy);
        const float2 dv(hit.dv_dx, hit.dv_dy);
        const float3 gradient(math::length(du), math::length(dv), math::length(du + dv));
        const float3 inset = math::clamp(gradient / 64.0f, float3(1e-6f), float3(0.025f));
        float3 weights(hit.uv[0], hit.uv[1], 1.0f - hit.uv[0] - hit.uv[1]);
        weights = math::max(weights, inset);
        weights /= math::reduce_add(weights);
        for (int k = 0; k < 3; k++) {
          const float u = weights.x - float(k == 0);
          const float v = weights.y - float(k == 1);
          const float2 delta = std::abs(det) > 1e-20f ? float2(u * hit.dv_dy - v * hit.du_dy,
                                                               v * hit.du_dx - u * hit.dv_dx) /
                                                            det :
                                                        float2(-u, -v);
          const float2 clip = (center + delta) * 2.0f / float2(extent) - 1.0f;
          /* The third vertex is implicit. Store the clip-to-pixel scale in its spare lanes. */
          records.append(k == 2 ? float4(clip.x, clip.y, extent.x * 0.5f, extent.y * 0.5f) :
                                  float4(clip.x, clip.y, std::bit_cast<float>(tri[k]), center[k]));
        }
        if (j + 1 == group.size() || pixels[group[j + 1]].primitive_id != hit.primitive_id) {
          GPU_indexbuf_add_tri_verts(&builder, tri.x, tri.y, tri.z);
          pass.draw(projected_batches[slot].get(), j + 1 - first, 3, index, handle);
          index += 3;
          first = j + 1;
        }
      }
      GPU_batch_elembuf_set(batch, GPU_indexbuf_build(&builder), true);
    }
    hit_buf = GPU_storagebuf_create_ex(
        records.size() * sizeof(float4), records.data(), GPU_USAGE_STATIC, "Bake hits");
    manager.end_sync();
    /* Bound each GPU submission so Escape and progress updates stay responsive at high
     * sample counts or resolutions. Scissoring keeps derivatives and noise continuous. */
    int strip_rows = extent.y;
    if (surface_channel && (direct || indirect)) {
      const int scale = max_ii(1, extent.x / image.width);
      const int grid = scale * scale;
      const int per_fragment = max_ii(1, (pass_samples + grid - 1) / grid);
      const int64_t row_cost = int64_t(extent.x) * per_fragment;
      constexpr int64_t budget = 8LL * 1024 * 1024;
      strip_rows = int(std::clamp<int64_t>(budget / std::max<int64_t>(1, row_cost),
                                           1,
                                           extent.y));
    }
    if (strip_rows < extent.y) {
      gpu::FrameBuffer *target = GPU_framebuffer_active_get();
      const bool interactive = !BLI_thread_is_main();
      double last_yield = BLI_time_now_seconds();
      GPU_scissor_test(true);
      for (int y = 0; y < extent.y; y += strip_rows) {
        if (RE_engine_test_break(&engine)) {
          break;
        }
        const int rows = std::min(strip_rows, extent.y - y);
        GPU_scissor(0, y, extent.x, rows);
        manager.submit(pass, view);
        GPU_flush();
        if (interactive) {
          GPU_finish();
          GPU_render_step();
        }
        if (interactive && BLI_time_now_seconds() - last_yield >= 0.1) {
          DRW_render_context_disable(engine.re);
          DRW_render_context_enable(engine.re);
          GPU_framebuffer_bind(target);
          GPU_framebuffer_viewport_set(target, 0, 0, extent.x, extent.y);
          GPU_scissor_test(true);
          GPU_scissor(0, y, extent.x, rows);
          last_yield = BLI_time_now_seconds();
        }
        if (surface_channel) {
          RE_engine_update_progress(
              &engine, 0.75f + 0.15f * float(y + rows) / float(extent.y));
        }
        if (interactive) {
          GPU_render_step();
        }
      }
      GPU_scissor_test(false);
      GPU_framebuffer_bind(target);
      GPU_framebuffer_viewport_set(target, 0, 0, extent.x, extent.y);
    }
    else {
      manager.submit(pass, view);
    }
    GPU_storagebuf_free(hit_buf);
  }
  time_draw = BLI_time_now_seconds() - time_draw_start;
  lighting.reset();
  draw_ctx.release_data();
  if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
    const double total = BLI_time_now_seconds() - time_start;
    printf("Bake profile channel=%d window=%dx%d projected=%d total_ms=%.2f bvh_ms=%.2f "
           "source_ms=%.2f capture_ms=%.2f trace_ms=%.2f upload_ms=%.2f draw_ms=%.2f "
           "pos_ms=%.2f init_ms=%.2f recv_ms=%.2f rsync_ms=%.2f cover_ms=%.2f tx_ms=%.2f "
           "bvh_reused=%d\n",
           channel,
           image.width,
           image.height,
           int(projected),
           total * 1e3,
           time_bvh * 1e3,
           time_setup * 1e3,
           time_capture * 1e3,
           time_trace * 1e3,
           time_upload * 1e3,
           time_draw * 1e3,
           time_positions * 1e3,
           time_init * 1e3,
           time_sync * 1e3,
           time_rsync * 1e3,
           time_cover * 1e3,
           time_upload_tx * 1e3,
           int(bvh_reused));
  }
  return !RE_engine_test_break(&engine);
}

/* Light passes the bake needs: the deferred render resolves each lobe separately so the
 * bake can keep EEVEE's lighting and replace only the per-texel color. */
static eViewLayerEEVEEPassType bake_light_passes(const int lobes)
{
  eViewLayerEEVEEPassType passes = eViewLayerEEVEEPassType(0);
  if (lobes < 0 || (lobes & BAKE_DIRECT_DIFFUSE)) {
    passes |= EEVEE_RENDER_PASS_DIFFUSE_LIGHT | EEVEE_RENDER_PASS_DIFFUSE_COLOR;
  }
  if (lobes < 0 || (lobes & BAKE_DIRECT_GLOSSY)) {
    passes |= EEVEE_RENDER_PASS_SPECULAR_LIGHT | EEVEE_RENDER_PASS_SPECULAR_COLOR;
  }
  if (lobes < 0 || (lobes & BAKE_DIRECT_TRANSMISSION)) {
    passes |= EEVEE_RENDER_PASS_TRANSMISSION_LIGHT | EEVEE_RENDER_PASS_TRANSMISSION_COLOR;
  }
  return passes;
}

/** Shared deferred transport. Keep the actual deferred view independent of the UV
 * atlas. Reuse UV colors and face ownership across views; transfer hits in fixed-size batches. */
static void bake_capture_pass(RenderEngine &engine,
                              const bool ao,
                              const int lobes,
                              const bool emit,
                              const int pass_filter,
                              const int closure,
                              Object &object,
                              const Mesh &mesh,
                              const BakeImage &image,
                              BakeTargets &targets)
{
  const int channels = targets.channels_num;
  constexpr int batch_size = 16384;
  const Scene &scene = *DEG_get_evaluated_scene(engine.depsgraph);
  const bool above = !scene.camera || scene.r.bake.view_from != R_BAKE_VIEW_FROM_ACTIVE_CAMERA;
  int2 display_extent;
  BKE_render_resolution(&scene.r, false, &display_extent.x, &display_extent.y);
  /* Keep the camera's native pixel grid. Square fallback views must also resolve the target
   * density, independent of the number of UV coverage samples. Only one view lives at a time. */
  const int resolution = std::max({display_extent.x, display_extent.y, image.width, image.height});
  if (above) {
    display_extent = int2(resolution);
  }
  const Span<BakePixel> pixels(engine.bake.pixels + image.offset,
                               int64_t(image.width) * image.height);
  const Span<int3> tris = mesh.corner_tris();
  const Span<int> corners = mesh.corner_verts();
  const Span<float3> verts = mesh.vert_positions();
  /* Sub-texel positions are expressed in UV space by the capture transfer, so the sample
   * offsets need the destination UV of each triangle. */
  const bke::AttributeAccessor attributes = mesh.attributes();
  const VArraySpan<float2> uv_map = *attributes.lookup<float2>(mesh.active_uv_map_name(),
                                                              bke::AttrDomain::Corner);
  const auto position = [&](const int corner) {
    return math::transform_point(object.object_to_world(), verts[corners[corner]]);
  };
  const Span<int> tri_faces = mesh.corner_tri_faces();
  const OffsetIndices<int> faces = mesh.faces();
  const auto hit_at = [&](const BakePixel &pixel, const float2 weights, float4 *out) {
    const int3 tri = tris[pixel.primitive_id];
    const float3 a = position(tri.x), b = position(tri.y), c = position(tri.z);
    out[0] = float4(c + (a - c) * weights.x + (b - c) * weights.y, 1.0f);
    /* Mesh batches index corners, not vertices. Preserve all three possible provoking
     * corners so the check is independent of the graphics backend and winding. */
    out[1] = float4(a, std::bit_cast<float>(tri.x));
    out[2] = float4(b, std::bit_cast<float>(tri.y));
    out[3] = float4(c, std::bit_cast<float>(tri.z));
    /* The last jittered depth sample can cross an internal diagonal even when the
     * resolved AO texel is on the requested triangle. For planar quads identify the
     * entire face by its contiguous mesh corners, never a neighboring polygon. */
    if (ao || (above && !engine.bake.is_projected && closure == BAKE_DIRECT_DIFFUSE)) {
      const IndexRange face = faces[tri_faces[pixel.primitive_id]];
      if (face.size() == 4) {
        const float3 p = verts[corners[face.start()]];
        const float3 n = math::cross(verts[corners[face.start() + 1]] - p,
                                     verts[corners[face.start() + 2]] - p);
        if (!math::is_zero(n) && math::dot(n, verts[corners[face.last()]] - p) == 0.0f) {
          out[1].w = std::bit_cast<float>(int(face.start()));
          out[2].w = std::bit_cast<float>(int(face.last()));
          out[3].w = -1.0f;
        }
      }
    }
    return math::normalize(math::cross(b - a, c - a));
  };
  const auto hit = [&](const BakePixel &pixel, float4 *out) {
    return hit_at(pixel, pixel.uv, out);
  };
  BitVector<> pending(pixels.size());
  int64_t valid = 0;
  for (const int64_t i : pixels.index_range()) {
    if (bake_pixel_is_hit(pixels[i], engine.bake.object_id, tris.size())) {
      pending[i].set();
      valid++;
    }
  }
  if (!valid) {
    return;
  }
  /* Above Surface has no film viewpoint. Trace the actual receiver hits in one
   * scene BVH, keeping Active Camera on the native EEVEE horizon pass. */
  if (ao && above) {
    Vector<int> indices;
    indices.reserve(valid);
    bits::foreach_1_index(BoundedBitSpan(pending), [&](int64_t i) { indices.append(int(i)); });
    const int scale = engine.bake.is_projected ? 1 : RE_bake_aa_samples_get(&scene);
    BakeAmbientVisibilitySettings ao_settings;
    ao_settings.output = scene.eevee.bake_ao_output;
    ao_settings.space = scene.eevee.bake_ao_normal_space;
    ao_settings.occlusion = scene.eevee.bake_ao_occlusion;
    ao_settings.swizzle[0] = scene.eevee.bake_ao_swizzle[0];
    ao_settings.swizzle[1] = scene.eevee.bake_ao_swizzle[1];
    ao_settings.swizzle[2] = scene.eevee.bake_ao_swizzle[2];
    ao_settings.invert = scene.eevee.use_bake_ao_invert != 0;
    ao_settings.relative = scene.eevee.use_bake_ao_relative != 0;
    ao_settings.smooth_normals = scene.eevee.use_bake_ao_smooth_normals != 0;
    ao_settings.projected = engine.bake.is_projected;
    ao_settings.min_distance = scene.eevee.bake_ao_min_distance;
    ao_settings.max_distance = scene.eevee.fast_gi_distance;
    ao_settings.spread = scene.eevee.bake_ao_spread;
    if (bake_surface_ao(engine.depsgraph,
                        object,
                        mesh,
                        pixels,
                        indices,
                        scale,
                        scene.eevee.bake_ao_samples,
                        ao_settings,
                        channels,
                        engine.bake.result + image.offset * channels))
    {
      return;
    }
  }
  /* Texels per primitive, so the transfer can convert the projected triangle area of a capture
   * view into the footprint one texel covers in that view. */
  Array<int> texel_count(tris.size(), 0);
  for (const int64_t i : pixels.index_range()) {
    if (pending[i].test()) {
      texel_count[pixels[i].primitive_id]++;
    }
  }
  /* The capture path resolves one value per texel, so `bake_aa_samples` has to act on the
   * samples it takes from the surface: split the texel into `aa` squared sub-positions,
   * transfer each one and average the hits. Sub-positions outside the triangle contribute
   * nothing, which is what gives partially covered texels their weighted coverage, and the
   * divisor is the number of hits so a texel never fades toward zero. */
  /* Selected to Active already samples the source per texel; the UV grid there is not
   * the surface parameterization, so sub-texel positions do not apply. */
  const bool projected = engine.bake.is_projected;
  const int aa = projected ? 1 : RE_bake_aa_samples_get(&scene);
  const bool supersample = aa > 1 && !uv_map.is_empty();
  const int aa_samples = supersample ? aa : 1;
  Array<float4> aa_sum(supersample ? pixels.size() : 0, float4(0.0f));
  Array<int> aa_count(supersample ? pixels.size() : 0, 0);
  Array<int> aa_remaining(supersample ? pixels.size() : 0, 0);
  /* Keep material detail independent of the screen footprint. Use the same UV material
   * pipeline as color-only baking, without a second lighting evaluation or CPU readback.
   * Projected hits use a different rasterization domain and retain their original path. */
  /* Ambient Occlusion is the only caller of this deferred capture (see bake_from_object). The
   * closure lobes, emission filters and lobe selection therefore never apply here: the two
   * paths that used them migrated to the UV material shader. Keep the constants explicit so
   * the Film capture below is the AO one, not a second dispatch. */
  const int uv_lobes = 0;
  const int2 uv_extent(image.width, image.height);
  draw::Texture uv_colors("Bake closure colors");
  uv_colors.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16,
                            uv_lobes ? uv_extent : int2(1),
                            uv_lobes ? (emit ? 4 : 3) : 1);
  if (uv_lobes) {
    gpu::FrameBuffer *saved = GPU_framebuffer_active_get();
    draw::Framebuffer target("Bake UV colors");
    Array<uint64_t> coverage;
    for (const int layer : IndexRange(4)) {
      if (!(uv_lobes & (1 << layer))) {
        continue;
      }
      target.ensure(GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_TEXTURE_LAYER(uv_colors, layer));
      target.bind();
      GPU_framebuffer_viewport_set(GPU_framebuffer_active_get(), 0, 0, image.width, image.height);
      GPU_scissor_test(false);
      GPU_framebuffer_clear_color(GPU_framebuffer_active_get(), double4(0.0));
      /* Receiver emission has no light factor. Evaluate it here too: near silhouettes the
       * screen emission pass includes coverage from other surfaces or the background. */
      const int channel = layer == 3 ? BAKE_MATERIAL_EMISSION : BAKE_MATERIAL_DIFFUSE + layer;
      if (!bake_material_draw(engine, object, targets, image, uv_extent, channel, 0, coverage))
      {
        GPU_framebuffer_bind(saved);
        return;
      }
    }
    GPU_framebuffer_bind(saved);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
  }
  DRWContext context(DRWContext::CUSTOM, engine.depsgraph, display_extent);
  context.acquire_data();
  gpu::Shader *shader = GPU_shader_create_from_info_name("eevee_bake_transfer");
  if (!shader) {
    BKE_report(engine.reports, RPT_ERROR, "EEVEE bake: could not compile hit transfer");
    context.release_data();
    return;
  }
  Array<float4> records(batch_size * 5, float4(0));
  Array<float4> colors(batch_size);
  Array<int64_t> indices(batch_size);
  gpu::StorageBuf *input = GPU_storagebuf_create_ex(
      records.size() * sizeof(float4), nullptr, GPU_USAGE_DYNAMIC, "Bake source hits");
  gpu::StorageBuf *output = GPU_storagebuf_create_ex(
      colors.size() * sizeof(float4), nullptr, GPU_USAGE_DYNAMIC, "Bake resolved hits");
  /* Never gather across unrelated UV islands. A face is a conservative chart boundary;
   * tessellation diagonals inside a polygon are not boundaries. */
  gpu::StorageBuf *owners;
  {
    Array<int> faces_by_texel(uv_lobes ? pixels.size() : 1, -1);
    if (uv_lobes) {
      bits::foreach_1_index(BoundedBitSpan(pending), [&](const int64_t i) {
        faces_by_texel[i] = tri_faces[pixels[i].primitive_id];
        return true;
      });
    }
    owners = GPU_storagebuf_create_ex(faces_by_texel.size() * sizeof(int),
                                      faces_by_texel.data(), GPU_USAGE_STATIC, "Bake UV owners");
  }
  const auto bounds = mesh.bounds_min_max().value();
  const float3 center = math::transform_point(object.object_to_world(), bounds.center());
  /* Bound the transformed box even under shear. */
  const float3x3 basis(object.object_to_world());
  const float3 size = bounds.size();
  const float radius = math::length(basis[0]) * size.x + math::length(basis[1]) * size.y +
                       math::length(basis[2]) * size.z;
  const float3 directions[] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
  const int paths = 0;
  const bool isolate_bounce = paths == R_BAKE_PASS_FILTER_INDIRECT;
  BitVector<> paired(isolate_bounce ? pixels.size() : 0);
  int64_t resolved = 0;
  int64_t seed = 0;
  int64_t views = 0;
  gpu::FrameBuffer *previous = GPU_framebuffer_active_get();
  /* One additional local sweep for projected hits and Combined surface texels clipped by
   * round-off. Each sweep consumes distinct seeds. The retry does not bypass visibility or
   * source identity, and does not replace the native lighting of a resolved texel. */
  const bool retry_local_capture = projected;
  bool retry_local_view = false;
  /* For a planar receiver, keep the primary view at the receiver and trace into the
   * native reflected planar view. Unlike a grazing capture, the latter sees the underside
   * of occluders even where no above-surface camera can see the receiver. This is still
   * screen tracing: misses (including off-frustum rays) keep EEVEE's normal fallback. */
  float3 planar_normal(0.0f);
  const bool diffuse_plane = false;
  if (diffuse_plane || ((uv_lobes & BAKE_DIRECT_GLOSSY) && above &&
                        (scene.eevee.flag & SCE_EEVEE_SSR_ENABLED) &&
                        scene.eevee.ray_tracing_method == RAYTRACE_EEVEE_METHOD_SCREEN))
  {
    const int3 tri = tris.first();
    const float3 origin = position(tri.x);
    planar_normal = math::normalize(
        math::cross(position(tri.y) - origin, position(tri.z) - origin));
    const float tolerance = 8.0f * FLT_EPSILON * (radius + math::length(origin));
    for (const int3 corners : tris) {
      const float3 a = position(corners.x);
      const float3 b = position(corners.y);
      const float3 c = position(corners.z);
      if (math::dot(math::cross(b - a, c - a), planar_normal) <= 0.0f ||
          std::abs(math::dot(a - origin, planar_normal)) > tolerance ||
          std::abs(math::dot(b - origin, planar_normal)) > tolerance ||
          std::abs(math::dot(c - origin, planar_normal)) > tolerance)
      {
        planar_normal = float3(0.0f);
        break;
      }
    }
  }
  const bool use_planar_view = !math::is_zero(planar_normal);
  const bool use_oblique_views = false;
  Vector<float3, 48> oblique_axes;
  /* Transfer rejects a triangle for the entire view when its geometric normal
   * faces away. Avoid rendering those views at all, including their GI history. */
  const bool diffuse = false;
  bool facing_axis[ARRAY_SIZE(directions)] = {};
  if (diffuse) {
    for (const int i : tris.index_range()) {
      if (!texel_count[i]) {
        continue;
      }
      const int3 tri = tris[i];
      const float3 a = position(tri.x);
      const float3 normal = math::normalize(
          math::cross(position(tri.y) - a, position(tri.z) - a));
      for (const int j : IndexRange(ARRAY_SIZE(directions))) {
        facing_axis[j] |= math::dot(directions[j], normal) > 0.0f;
      }
    }
  }
  const bool interactive = diffuse && !BLI_thread_is_main();
  double last_yield = BLI_time_now_seconds();
  bool tried_sparse_view = false;
  int64_t skipped_views = 0;
  float progress = 0.0f;
  int64_t clipped_texels = 0;
  while (resolved < valid && !RE_engine_test_break(&engine)) {
    draw::View view("Bake capture");
    const bool camera = views == 0 && !above;
    int2 extent = camera ? display_extent : int2(resolution);
    float3 axis(0.0f);
    bool oblique = false;
    const bool receiver_view = use_planar_view && views < 2;
    const bool planar = receiver_view && views == 1;
    float4x4 bake_plane;
    if (receiver_view) {
      axis = planar_normal;
      const int3 tri = tris.first();
      const float3 origin = position(tri.x);
      const float3 focus = center - axis * math::dot(center - origin, axis);
      const float3 up = std::abs(axis.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0);
      float4x4 transform = float4x4::identity();
      transform.x_axis() = math::normalize(math::cross(up, axis));
      transform.y_axis() = math::cross(axis, transform.x_axis());
      transform.z_axis() = axis;
      transform.location() = focus + axis * radius;
      const float offset = 16.0f * FLT_EPSILON * (radius + math::length(focus));
      float half_size = radius * 0.5f;
      /* Fit the clipped diffuse view to the actual receiver. The bounding sphere
       * wastes pixels and forces extra captures along shared edges. */
      if (planar && diffuse_plane) {
        half_size = 0.0f;
        for (const int corner : corners.index_range()) {
          const float3 delta = position(corner) - focus;
          half_size = std::max({half_size,
                                std::abs(math::dot(delta, transform.x_axis())),
                                std::abs(math::dot(delta, transform.y_axis()))});
        }
      }
      /* Give visible texels the ordinary render first. Only the remaining texels need
       * the near plane and the reflected view; keep the same orthographic pixel grid. */
      const float near_clip = planar ? radius - offset : radius * 0.25f;
      view.sync(math::invert(transform),
                math::projection::orthographic(
                    -half_size, half_size, -half_size, half_size, near_clip, 2.0f * radius));
      bake_plane = transform;
      bake_plane.location() = focus;
      bake_plane.x_axis() *= half_size + offset;
      bake_plane.y_axis() *= half_size + offset;
      bake_plane.z_axis() *= 2.0f * offset;
    }
    else if (camera) {
      CameraParams params;
      BKE_camera_params_init(&params);
      BKE_camera_params_from_object(&params, scene.camera);
      BKE_camera_params_compute_viewplane(
          &params, extent.x, extent.y, scene.r.xasp, scene.r.yasp);
      BKE_camera_params_compute_matrix(&params);
      float4x4 transform = scene.camera->object_to_world();
      transform.view<3, 3>() = math::normalize(float3x3(transform));
      view.sync(math::invert(transform), float4x4(params.winmat));
    }
    else {
      /* Cover the exterior first. For Above Surface Combined, try to see hidden texels
       * from the sides before clipping. An unclipped view keeps intervening geometry in
       * HiZ and in the radiance history, so native screen rays can still hit it. This is
       * not full scene tracing: rays leaving the view still use the render's probes. */
      const int64_t face = views - int(!above) - 2 * int(use_planar_view);
      float3 focus = center;
      float half_size = radius * 0.5f;
      float near_clip = radius * 0.25f;
      const int cardinal_count = ARRAY_SIZE(directions);
      if (use_oblique_views && face == cardinal_count) {
        bool facing[ARRAY_SIZE(directions)] = {};
        BitVector<> seen(tris.size());
        bits::foreach_1_index(BoundedBitSpan(pending), [&](const int64_t i) {
          const int tri = pixels[i].primitive_id;
          if (seen[tri]) {
            return;
          }
          seen[tri].set();
          float4 sample[4];
          const float3 normal = hit(pixels[i], sample);
          int best = 0;
          for (int j = 1; j < cardinal_count; j++) {
            if (math::dot(normal, directions[j]) > math::dot(normal, directions[best])) {
              best = j;
            }
          }
          facing[best] = true;
        });
        for (int i = 0; i < cardinal_count; i++) {
          if (!facing[i]) {
            continue;
          }
          const float3 normal = directions[i];
          const float3 tangent = directions[(i + 2) % cardinal_count];
          const float3 bitangent = math::cross(normal, tangent);
          for (const float3 side : {tangent, -tangent, bitangent, -bitangent}) {
            oblique_axes.append(math::normalize(normal + 3.0f * side));
          }
          /* A shallower diagonal can see under overhangs aligned with either axis. */
          for (const float x : {-1.0f, 1.0f}) {
            for (const float y : {-1.0f, 1.0f}) {
              oblique_axes.append(math::normalize(normal + 4.0f * (x * tangent + y * bitangent)));
            }
          }
        }
      }
      if (face < cardinal_count) {
        /* The unclipped planar view has already tested the axis of the receiver. */
        const bool repeated = diffuse_plane && use_planar_view &&
                              directions[face] == planar_normal;
        if (diffuse && (!facing_axis[face] || repeated)) {
          views++;
          skipped_views++;
          continue;
        }
        axis = directions[face];
      }
      else if (face - cardinal_count < oblique_axes.size()) {
        axis = oblique_axes[face - cardinal_count];
        oblique = true;
      }
      else {
        if (face == cardinal_count + oblique_axes.size()) {
          clipped_texels = valid - resolved;
        }
        while (seed < pixels.size() && !pending[seed]) {
          seed++;
        }
        if (seed == pixels.size()) {
          if (retry_local_capture && !retry_local_view) {
            retry_local_view = true;
            seed = 0;
            continue;
          }
          break;
        }
        float4 sample[4];
        /* A handful of remaining planar hits should not require another full atlas.
         * Keep the field of view and retry the same seed at full size if it misses. */
        const bool sparse = diffuse_plane && use_planar_view && !tried_sparse_view &&
                            resolution > 256 && valid - resolved <= 64;
        if (sparse) {
          tried_sparse_view = true;
          extent = int2(256);
        }
        axis = hit(pixels[seed], sample);
        if (!sparse) {
          seed++;
        }
        if (math::is_zero(axis)) {
          continue;
        }
        focus = float3(sample[0]);
        /* Limit the pixel footprint to the distance from the hit to each edge. This keeps
         * the seed on its own triangle even for slivers and grazing projections. */
        half_size = radius * 0.5f;
        for (const int j : IndexRange(3)) {
          const float3 a(sample[1 + j]);
          const float3 edge = float3(sample[1 + (j + 1) % 3]) - a;
          const float distance = math::length(math::cross(focus - a, math::normalize(edge)));
          if (distance > 0.0f) {
            half_size = std::min(half_size, distance * resolution * 0.5f);
          }
        }
        /* Clip just in front of the seed, not a full depth tolerance away. */
        near_clip = radius - 2.0f * FLT_EPSILON * radius;
        if (retry_local_view) {
          /* Account for cancellation in the world-to-view dot product at large offsets.
           * Recenter the orthographic grid by half a pixel for even resolutions below. */
          near_clip -= FLT_EPSILON * math::dot(math::abs(focus), math::abs(axis));
        }
      }
      float4x4 transform = float4x4::identity();
      const float3 up = std::abs(axis.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0);
      transform.x_axis() = math::normalize(math::cross(up, axis));
      transform.y_axis() = math::cross(axis, transform.x_axis());
      transform.z_axis() = axis;
      if (retry_local_view && resolution % 2 == 0) {
        focus -= (transform.x_axis() + transform.y_axis()) * (half_size / resolution);
      }
      transform.location() = focus + axis * radius;
      view.sync(math::invert(transform),
                math::projection::orthographic(
                    -half_size, half_size, -half_size, half_size, near_clip, 2.0f * radius));
    }
    const rcti rect{0, extent.x, 0, extent.y};
    views++;
    /* The number of local views depends on depth rejection. Estimate work between
     * transfers, then advance to actual coverage when it exceeds the estimate.
     * Projected windows report their own progress in the bake operator. */
    const float start_progress = progress;
    const float view_weight = (1.0f - progress) / 8.0f;
    /* Replay one view with independent histories. The UV destination holds the first-hit
     * baseline, so isolating reflected feedback needs no second film or float image. */
    const auto capture = [&](const bool baseline) {
      auto inst = std::make_unique<Instance>();
      inst->bake_ao = ao;
      if (ao) {
        inst->bake_view_samples = scene.eevee.bake_ao_samples;
      }
      else if (closure == BAKE_DIRECT_DIFFUSE) {
        inst->bake_view_samples = scene.eevee.bake_diffuse_samples;
      }
      inst->bake_first_hit = baseline || paths == R_BAKE_PASS_FILTER_DIRECT;
      /* Film unweights the accumulated light with safe_divide_even_color, including
       * saturated albedos. Do not divide individual samples before filtering. */
      /* The film pass follows the baked closure: EEVEE names the glossy closure specular. */
      const eViewLayerEEVEEPassType color_pass = (closure & BAKE_DIRECT_GLOSSY) ?
                                                     EEVEE_RENDER_PASS_SPECULAR_COLOR :
                                                     EEVEE_RENDER_PASS_DIFFUSE_COLOR;
      const eViewLayerEEVEEPassType light_pass = (closure & BAKE_DIRECT_GLOSSY) ?
                                                     EEVEE_RENDER_PASS_SPECULAR_LIGHT :
                                                     EEVEE_RENDER_PASS_DIFFUSE_LIGHT;
      /* The bake composes each lobe from its light pass, which EEVEE stores pre-divided by
       * the matching color pass. Request the light and color of every lobe it may need so the
       * same render, with its shadows, ray tracing and denoising, feeds all of them. */
      inst->bake_film_passes = bake_light_passes(uv_lobes);
      if (pass_filter && !paths) {
        inst->bake_film_pass = color_pass;
      }
      else if (paths && !(pass_filter & R_BAKE_PASS_FILTER_COLOR)) {
        inst->bake_film_pass = light_pass;
      }
      else {
        inst->bake_lobes = lobes;
      }
      inst->bake_emit = emit;
      if (planar && !diffuse_plane) {
        inst->planar_probes.set_bake_plane(bake_plane);
      }
      inst->init(extent, &rect, &rect, &engine, engine.depsgraph, nullptr, nullptr, &view);
      inst->bake_source = &object;
      /* Reuse the actual jittered Film filter in texel space. A UV sample represents the
       * material at its cell center, so this is a discrete approximation for subpixel
       * procedural detail. The light passes are already filtered; do not filter them twice. */
      Vector<float4> taps;
      inst->bake_capture = [&](const draw::View &render_view) {
        if (uv_lobes) {
          const FilmData &film = inst->film.get_data();
          for (const int j : IndexRange(film.samples_len)) {
            const FilmSample &sample = film.samples[j];
            if (sample.weight <= 0.0f) {
              continue;
            }
            const float2 offset(sample.texel);
            auto tap = std::find_if(taps.begin(), taps.end(), [&](const float4 &t) {
              return t.xy() == offset;
            });
            if (tap == taps.end()) {
              taps.append(float4(offset.x, offset.y, sample.weight, 0.0f));
            }
            else {
              tap->z += sample.weight;
            }
          }
        }
        if (inst->sampling.sample_index() != inst->sampling.sample_count()) {
          return;
        }
        /* Area of the capture pixels one texel covers: the projected area of its triangle divided
         * by the texels that triangle owns, clamped so grazing views cannot open the kernel. */
        const auto footprint = [&](const BakePixel &pixel, const float4 *record) -> float {
          const int texels = texel_count[pixel.primitive_id];
          if (texels <= 0) {
            return 1.0f;
          }
          float2 corner[3];
          for (const int j : IndexRange(3)) {
            float4 clip = view.persmat() * float4(float3(record[1 + j]), 1.0f);
            if (clip.w <= 0.0f) {
              return 1.0f;
            }
            corner[j] = (clip.xy() / clip.w * 0.5f + 0.5f) * float2(extent);
          }
          const float2 e1 = corner[1] - corner[0];
          const float2 e2 = corner[2] - corner[0];
          const float area = std::abs(e1.x * e2.y - e2.x * e1.y) * 0.5f;
          return std::min(std::max(std::sqrt(area / float(texels)), 1.0f), 8.0f);
        };
        const auto pass = ao ? EEVEE_RENDER_PASS_AO : inst->bake_film_pass;
        gpu::Texture *source = pass ? inst->film.get_pass_texture(pass, 0) : inst->film.accum_tx();
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
        GPU_shader_bind(shader);
        GPU_shader_uniform_mat4(shader, "capture_matrix", render_view.persmat().ptr());
        GPU_shader_uniform_1i(shader, "capture_object", inst->bake_resource_id);
        GPU_shader_uniform_1b(shader, "capture_oblique_view", oblique);
        GPU_texture_bind(inst->render_buffers.depth_tx, 0);
        GPU_texture_bind(inst->gbuffer.header_tx, 1);
        GPU_texture_bind(source, 2);
        GPU_shader_uniform_1i(shader, "capture_lobes", uv_lobes);
        GPU_texture_bind(uv_colors, 3);
        const auto bind_pass = [&](const int slot, const eViewLayerEEVEEPassType type, bool use) {
          GPU_texture_bind(use ? inst->film.get_pass_texture(type, 0) : source, slot);
        };
        bind_pass(4, EEVEE_RENDER_PASS_DIFFUSE_LIGHT, uv_lobes & BAKE_DIRECT_DIFFUSE);
        bind_pass(5, EEVEE_RENDER_PASS_SPECULAR_LIGHT, uv_lobes & BAKE_DIRECT_GLOSSY);
        bind_pass(6, EEVEE_RENDER_PASS_TRANSMISSION_LIGHT, uv_lobes & BAKE_DIRECT_TRANSMISSION);
        if (taps.is_empty()) {
          taps.append(float4(0.0f, 0.0f, 1.0f, 0.0f));
        }
        gpu::StorageBuf *filter = GPU_storagebuf_create_ex(
            taps.size() * sizeof(float4), taps.data(), GPU_USAGE_STATIC, "Bake film filter");
        GPU_shader_uniform_1i(shader, "capture_tap_count", int(taps.size()));
        GPU_storagebuf_bind(owners, 2);
        GPU_storagebuf_bind(filter, 3);
        GPU_storagebuf_bind(input, 0);
        GPU_storagebuf_bind(output, 1);
        int count = 0;
        /* One texel is resolved once all of its sub-positions were transferred. A texel whose
         * samples were all rejected stays pending and is retried by the next view. */
        const auto store = [&](const int64_t i, const float4 color) {
          float *dst = engine.bake.result + (image.offset + i) * channels;
          float4 value = color;
          /* Film stores standalone visibility as a scalar. Never modulate Combined. */
          if (ao) {
            value.y = value.z = value.x = math::clamp(value.x, 0.0f, 1.0f);
          }
          if (!baseline && isolate_bounce) {
            if (!paired[i].test()) {
              return;
            }
            for (int k = 0; k < std::min(channels, 3); k++) {
              value[k] -= dst[k];
            }
          }
          std::copy_n(&value.x, std::min(channels, 4), dst);
          if (targets.coverage) {
            targets.coverage[image.offset + i] = FILTER_MASK_USED;
          }
          if (baseline) {
            paired[i].set();
            return;
          }
          pending[i].reset();
          resolved++;
        };
        const auto resolve = [&](const int64_t i) {
          if (aa_count[i] == 0) {
            return;
          }
          store(i, aa_sum[i] / float(aa_count[i]));
        };
        const auto flush = [&]() {
          GPU_storagebuf_update(input, records.data());
          GPU_shader_uniform_1i(shader, "capture_count", count);
          GPU_compute_dispatch(shader, (count + 63) / 64, 1, 1);
          GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);
          GPU_storagebuf_read(output, colors.data());
          for (const int j : IndexRange(count)) {
            const int64_t i = indices[j];
            if (!supersample) {
              if (colors[j].w != 0.0f) {
                store(i, colors[j]);
              }
              continue;
            }
            if (colors[j].w != 0.0f) {
              aa_sum[i] += float4(colors[j].x, colors[j].y, colors[j].z, 0.0f);
              aa_count[i]++;
            }
            if (--aa_remaining[i] == 0) {
              resolve(i);
            }
          }
          count = 0;
        };
        /* A sub-position that misses the surface, projects behind the view or faces away
         * contributes no radiance but still counts toward the resolved texel. */
        const auto skip_sample = [&](const int64_t i) {
          if (supersample && --aa_remaining[i] == 0) {
            resolve(i);
          }
        };
        /* Skip cleared words in sparse tiles. A flush only clears already visited bits. */
        bits::foreach_1_index(BoundedBitSpan(pending), [&](const int64_t i) {
          const BakePixel &pixel = pixels[i];
          float2 uv_b(0.0f), uv_c(0.0f);
          float det = 0.0f;
          if (supersample) {
            /* Barycentric offset of each sub-position from the texel center, per axis. */
            const int3 tri = tris[pixel.primitive_id];
            /* hit_at weights P0 and P1 relative to P2, not P1 and P2 relative to P0. */
            uv_b = uv_map[tri.x] - uv_map[tri.z];
            uv_c = uv_map[tri.y] - uv_map[tri.z];
            det = uv_b.x * uv_c.y - uv_b.y * uv_c.x;
            aa_sum[i] = float4(0.0f);
            aa_count[i] = 0;
            aa_remaining[i] = aa_samples * aa_samples;
          }
          for (const int sy : IndexRange(aa_samples)) {
            for (const int sx : IndexRange(aa_samples)) {
              float2 weights = pixel.uv;
              bool inside = true;
              if (supersample) {
                /* Sub-texel offset in UV units, converted to barycentric weights so every
                 * sub-position is a real point of the source triangle. */
                const float2 offset(
                    ((float(sx) + 0.5f) / float(aa_samples) - 0.5f) / float(image.width),
                    ((float(sy) + 0.5f) / float(aa_samples) - 0.5f) / float(image.height));
                if (det != 0.0f) {
                  const float2 delta((offset.x * uv_c.y - offset.y * uv_c.x) / det,
                                     (uv_b.x * offset.y - uv_b.y * offset.x) / det);
                  weights += delta;
                }
                inside = weights.x >= 0.0f && weights.y >= 0.0f && weights.x + weights.y <= 1.0f;
              }
              if (!inside) {
                skip_sample(i);
                continue;
              }
              const float3 normal = hit_at(pixel, weights, &records[5 * count]);
              /* Film resolves jitter into a fixed grid. Only the depth test uses the last
               * sample's jittered matrix; using it for the footprint shifts even-sized
               * kernels by a pixel. */
              const float4 clip = view.persmat() * records[5 * count];
              if (clip.w <= 0.0f) {
                skip_sample(i);
                continue;
              }
              const float2 center_px = (clip.xy() / clip.w * 0.5f + 0.5f) * float2(extent);
              records[5 * count + 4] = float4(
                  footprint(pixel, &records[5 * count]) / float(aa_samples),
                  center_px.x, center_px.y, std::bit_cast<float>(uint(i)));
              if (!camera && math::dot(axis, normal) <= 0.0f) {
                skip_sample(i);
                continue;
              }
              indices[count++] = i;
              if (count == batch_size) {
                flush();
                if (RE_engine_test_break(&engine)) {
                  return false;
                }
              }
            }
          }
          return true;
        });
        if (count) {
          flush();
        }
        GPU_storagebuf_unbind(owners);
        GPU_storagebuf_unbind(filter);
        GPU_storagebuf_free(filter);
        GPU_storagebuf_unbind(input);
        GPU_storagebuf_unbind(output);
        GPU_texture_unbind(inst->render_buffers.depth_tx);
        GPU_texture_unbind(inst->gbuffer.header_tx);
        GPU_texture_unbind(uv_colors);
        for (const auto type : {EEVEE_RENDER_PASS_DIFFUSE_LIGHT,
                                EEVEE_RENDER_PASS_SPECULAR_LIGHT,
                                EEVEE_RENDER_PASS_TRANSMISSION_LIGHT})
        {
          if (uv_lobes && (inst->bake_film_passes & type)) {
            GPU_texture_unbind(inst->film.get_pass_texture(type, 0));
          }
        }
        GPU_texture_unbind(source);
        GPU_shader_unbind();
      };
      inst->render_sync();
      while (inst->materials.queued_shaders_count || inst->materials.queued_textures_count) {
        GPU_pass_cache_wait_for_all();
        inst->render_sync();
      }
      if (inst->bake_resource_id == 0) {
        return false;
      }
      inst->uniform_data.pipeline.bake_resource_id = inst->bake_resource_id;
      inst->uniform_data.pipeline.bake_above_surface = above;
      inst->uniform_data.pipeline.bake_oblique_view = oblique;
      /* Resolve this view exactly like its render does: screen rays start from an empty
       * history and converge over the sample sequence, so one sample leaves the remaining
       * rays on the probe fallback and disagrees with the render. The transfer then reads the
       * combination of every sample, which is what the render outputs, not one of them.
       * Lookups stay on this view: rays leaving it use EEVEE's probe fallback, never another
       * UV island or the history of a different capture. */
      while (inst->sampling.sample_index() < inst->sampling.sample_count() &&
             !RE_engine_test_break(&engine))
      {
        if (interactive) {
          inst->samples_in_flight->begin_work();
        }
        inst->render_view_sample();
        if (interactive) {
          inst->samples_in_flight->end_work();
          GPU_render_step();
        }
        if (diffuse && !projected) {
          const float fraction = float(inst->sampling.sample_index()) /
                                 float(inst->sampling.sample_count());
          const float step = isolate_bounce ? (float(!baseline) + fraction) * 0.5f : fraction;
          progress = start_progress + view_weight * step;
          RE_engine_update_progress(&engine, progress);
        }
        /* The job context holds the draw ticket. Give the window a turn between
         * samples so it can display progress and dispatch Escape during a long view.
         * No transfer or render pass may be active across the context switch. */
        if (interactive && BLI_time_now_seconds() - last_yield >= 0.1) {
          gpu::FrameBuffer *active = GPU_framebuffer_active_get();
          DRW_render_context_disable(engine.re);
          DRW_render_context_enable(engine.re);
          if (active) {
            GPU_framebuffer_bind(active);
          }
          last_yield = BLI_time_now_seconds();
        }
      }
      if (diffuse && BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
        printf("Diffuse view %" PRId64 " samples=%d actual=%" PRIu64 " aa=%d baseline=%d\n",
               views - skipped_views,
               inst->bake_view_samples,
               inst->sampling.sample_index(),
               aa_samples * aa_samples,
               int(baseline));
      }
      GPU_framebuffer_bind(previous);
      return true;
    };
    if (isolate_bounce) {
      paired.fill(false);
      if (!capture(true) || RE_engine_test_break(&engine)) {
        break;
      }
    }
    if (!capture(false)) {
      break;
    }
    if (diffuse && !projected) {
      progress = std::max(progress, float(resolved) / float(valid));
      RE_engine_update_progress(&engine, progress);
    }
  }
  GPU_storagebuf_free(owners);
  GPU_storagebuf_free(input);
  GPU_storagebuf_free(output);
  GPU_shader_free(shader);
  context.release_data();
  printf("EEVEE capture: %" PRId64 "/%" PRId64 " hits, %" PRId64 " views, %" PRId64
         " texels needed clipped views\n",
         resolved,
         valid,
         views - skipped_views,
         clipped_texels);
  if (resolved != valid && !RE_engine_test_break(&engine)) {
    BKE_report(engine.reports, RPT_WARNING, "EEVEE capture: unresolved source hits");
  }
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
  const bool thickness = scene_pass == SCE_PASS_THICKNESS;
  const bool geometry_pass = thickness || scene_pass == SCE_PASS_CURVATURE;
  if (!material_pass && !environment && shader_pass == -1 && !geometry_pass) {
    BKE_reportf(engine->reports,
                RPT_ERROR,
                "EEVEE bake: the \"%s\" pass is not supported yet",
                bake_pass_name_get(scene_pass));
    return;
  }

  if (channel == BAKE_MATERIAL_SHADOW) {
    /* The World alone can drive the Shadow ratio when only the environment influence is
     * enabled; otherwise a lighting source and a surface lobe are both required. */
    const SceneEEVEE &scene_eevee = RE_GetScene(engine->re)->eevee;
    const bool world = (scene_eevee.bake_shadow_exclude & EEVEE_BAKE_EXCLUDE_ENVIRONMENT) == 0;
    const bool lighting = (pass_filter &
                           (R_BAKE_PASS_FILTER_DIRECT | R_BAKE_PASS_FILTER_INDIRECT)) != 0;
    const bool lobe = (pass_filter & (R_BAKE_PASS_FILTER_DIFFUSE | R_BAKE_PASS_FILTER_GLOSSY |
                                      R_BAKE_PASS_FILTER_TRANSM)) != 0;
    if (!world && !(lighting && lobe)) {
      BKE_report(engine->reports, RPT_ERROR, "Shadow requires lighting and a surface contribution");
      return;
    }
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
  const Scene *ao_scene = RE_GetScene(engine->re);
  if (ao && ao_scene->eevee.bake_ao_output != EEVEE_BAKE_AO_OUTPUT_AO && ao_scene->camera &&
      ao_scene->r.bake.view_from == R_BAKE_VIEW_FROM_ACTIVE_CAMERA)
  {
    BKE_report(engine->reports,
               RPT_ERROR,
               "EEVEE bake: Bent Normals and Ambient Aperture require Above Surface view; the "
               "active camera capture only stores scalar visibility");
    return;
  }
  /* Diffuse and Glossy rasterize their lighting in UV space, which is the readback pass that
   * reports progress per row. */
  const bool surface_uv = channel == BAKE_MATERIAL_DIFFUSE || channel == BAKE_MATERIAL_GLOSSY;
  const bool report_rows = surface_uv || geometry_pass;

  const BakeCurvatureBvh *curv_bvh = nullptr;
  bool curvature_smooth = true;
  if (geometry_pass) {
    const SceneEEVEE &eevee_settings = RE_GetScene(engine->re)->eevee;
    curvature_smooth = thickness ? eevee_settings.use_bake_thickness_smooth_normals != 0 :
                                   eevee_settings.use_bake_curvature_smooth_normals != 0;
    if (thickness && eevee_settings.bake_thickness_min_distance >=
                         eevee_settings.bake_thickness_max_distance)
    {
      BKE_report(engine->reports, RPT_ERROR, "Thickness: Max Distance must exceed Min Distance");
      return;
    }
    curv_bvh = &bake_curvature_bvh_get(*targets, *object, *mesh, thickness, curvature_smooth);
    if (!curv_bvh->valid) {
      BKE_report(engine->reports,
                 RPT_ERROR,
                 "EEVEE bake: could not build the geometry BVH for this object");
      return;
    }
    if (curv_bvh->tree.size() >= (int64_t(1) << 24)) {
      BKE_report(engine->reports,
                 RPT_ERROR,
                 "EEVEE bake: the geometry BVH exceeds the addressable range");
      return;
    }
  }

  Vector<BakeVert> verts;
  if (projected && !material_pass && !ao) {
    bake_points_build(
        *object,
        *mesh,
        image,
        engine->bake.pixels + image.offset,
        engine->bake.object_id,
        verts,
        curv_bvh ? Span<float3>(curv_bvh->corner_normals) : Span<float3>());
  }
  else {
    const float3x3 normal_matrix = math::transpose(float3x3(object->world_to_object()));
    if (!material_pass && !ao &&
        !bake_verts_build(*mesh,
                          *targets,
                          image,
                          geometry_pass ? &normal_matrix : nullptr,
                          verts,
                          curv_bvh ? Span<float3>(curv_bvh->corner_normals) : Span<float3>()))
    {
      BKE_reportf(engine->reports,
                  RPT_ERROR,
                  "EEVEE bake: object \"%s\" has no UV map to bake to",
                  object->id.name + 2);
      return;
    }
  }

  /* Nothing to bake into this image, it is already cleared. */
  if (!material_pass && !ao && verts.is_empty()) {
    return;
  }

  Scene *scene = RE_GetScene(engine->re);
  const int aa_samples = projected ? 1 : RE_bake_aa_samples_get(scene);

  BakeSamplingConfig geometry_sampling;
  {
    const SceneEEVEE &settings = scene->eevee;
    const int geometry_fixed =
        thickness ?
            (settings.bake_thickness_spread == 0.0f ? 1 : settings.bake_thickness_samples) :
            settings.bake_curvature_samples;
    geometry_sampling = bake_sampling_config_get(
        settings,
        thickness ? EEVEE_BAKE_THICKNESS : EEVEE_BAKE_CURVATURE,
        geometry_fixed,
        aa_samples);
  }

  /* Rasterizing needs a GPU context. When the bake runs on a job thread, the render must own its
   * own context (see `bake_invoke()`), otherwise enabling a context here would try to share the
   * viewport context with the main thread and deadlock. */
  if (!BLI_thread_is_main() && RE_system_gpu_context_get(engine->re) == nullptr) {
    BKE_report(engine->reports,
               RPT_ERROR,
               "EEVEE bake: no GPU context available for this bake, start it from the Bake panel");
    return;
  }

  /* Synchronous panel execution must restore the window drawable. The preview context
   * used by DRW_render_context_disable leaves no active GPU context on the main thread. */
  const bool use_drawable = (material_pass || environment || ao ||
                             ELEM(shader_pass, BAKE_PASS_UV, BAKE_PASS_POSITION)) &&
                            BLI_thread_is_main();
  if (use_drawable) {
    DRW_gpu_context_enable();
  }
  else {
    DRW_render_context_enable(engine->re);
  }
  BLI_SCOPED_DEFER([&]() {
    if (use_drawable) {
      DRW_gpu_context_disable();
    }
    else {
      DRW_render_context_disable(engine->re);
    }
  });

  /* Progressive adaptive sampling of the geometry probes. The fixed fragment path below stays
   * available for comparison, for deterministic single-ray thickness and as a fallback. */
  if (geometry_pass && geometry_sampling.adaptive &&
      !(thickness && scene->eevee.bake_thickness_spread == 0.0f))
  {
    const bool measure = BLI_getenv("BLENDER_EEVEE_BAKE_STATS") != nullptr;
    BakeSamplingStats stats;
    BakeGeometryAdaptiveParams gp;
    gp.object = object;
    gp.mesh = mesh;
    gp.target_image = image.image;
    gp.targets = targets;
    gp.material_to_image = targets->material_to_image;
    gp.materials_num = targets->materials_num;
    gp.bvh = curv_bvh;
    gp.scene = scene;
    gp.image = &image;
    gp.pixels = engine->bake.pixels + image.offset;
    gp.width = image.width;
    gp.height = image.height;
    gp.object_id = engine->bake.object_id;
    gp.aa = aa_samples;
    gp.channels_num = targets->channels_num;
    gp.projected = projected;
    gp.thickness = thickness;
    gp.smooth_normals = curvature_smooth;
    gp.adaptive_aa = geometry_sampling.adaptive_aa;
    gp.progressive = geometry_sampling.progressive;
    gp.sampling = &geometry_sampling;
    gp.result = result + image.offset * targets->channels_num;
    gp.coverage = targets->coverage;
    gp.coverage_offset = uint32_t(image.offset);
    gp.engine = engine;
    gp.stats = measure ? &stats : nullptr;
    gp.progress = [](void *user, const float value) {
      RE_engine_update_progress(static_cast<RenderEngine *>(user), 0.25f + 0.5f * value);
    };
    gp.progress_user = engine;
    const bool success = bake_geometry_adaptive_trace(gp);
    if (success) {
      if (measure) {
        stats.print(thickness ? "thickness" : "curvature");
      }
      RE_engine_update_progress(engine, 1.0f);
      return;
    }
    if (RE_engine_test_break(engine)) {
      return;
    }
    /* Fall through to the fixed path when the compute pipeline is unavailable. */
  }

  /* Diffuse, Glossy, Transmission and Combined evaluate their lighting directly in UV
   * space on one shared material path: direct lights through the forward light evaluator,
   * the World, emission, the surfel radiance cache and the specular rays traced against the
   * shared BVH, with the receiver material evaluated per AA subpixel. That keeps AA as spatial
   * supersampling instead of multiplying complete Film captures.
   * Only Ambient Occlusion still needs the deferred Film capture: it is the pass that reads
   * EEVEE's own screen-space occlusion. Keep this dispatch to that single caller. */
  if (ao) {
    bake_capture_pass(*engine,
                      true,
                      -1,
                      false,
                      0,
                      0,
                      *object,
                      *mesh,
                      image,
                      *targets);
    return;
  }

  if (width > GPU_max_texture_size() / aa_samples ||
      height > GPU_max_texture_size() / aa_samples ||
      !GPU_is_safe_texture_size(width * aa_samples, height * aa_samples))
  {
    BKE_report(
        engine->reports,
        RPT_ERROR,
        "EEVEE bake: supersampled image exceeds GPU limits, reduce anti-aliasing or resolution");
    return;
  }

  gpu::Shader *shader = nullptr;
  gpu::UniformBuf *ubo = nullptr;
  gpu::Batch *batch = nullptr;
  gpu::StorageBuf *curv_tree_buf = nullptr;
  if (geometry_pass) {
    const SceneEEVEE &eevee = RE_GetScene(engine->re)->eevee;
    const bool smooth_normals = curvature_smooth;
    const BakeCurvatureBvh &bvh = *curv_bvh;
    if (bvh.tree.size() * sizeof(float4) > GPU_max_storage_buffer_size()) {
      BKE_report(engine->reports,
                 RPT_ERROR,
                 "EEVEE bake: the geometry BVH exceeds the GPU storage buffer limit");
      return;
    }
    shader = GPU_shader_create_from_info_name(thickness ? "eevee_bake_thickness" :
                                                          "eevee_bake_curvature");
    if (shader == nullptr) {
      BKE_report(engine->reports, RPT_ERROR, "EEVEE bake: failed to compile the geometry shader");
      return;
    }
    CurvatureUniform curv_uni;
    bake_geometry_uniform_fill(curv_uni,
                               *scene,
                               float4x4(object->object_to_world()),
                               bvh,
                               image,
                               thickness,
                               smooth_normals,
                               0.0f,
                               float(geometry_sampling.fixed_samples),
                               1.0f,
                               0.0f,
                               geometry_sampling.seed,
                               geometry_sampling.progressive,
                               false);
    if (BLI_getenv("BLENDER_EEVEE_BAKE_STATS")) {
      if (thickness) {
        printf("Bake thickness tris=%d tree=%zu smooth=%d samples=%.0f spread_sine2=%.5f "
               "progressive=%d\n",
               int(mesh->corner_tris().size()),
               bvh.tree.size(),
               int(smooth_normals),
               curv_uni.params0.w,
               curv_uni.params1.z,
               int(geometry_sampling.progressive));
      }
      else {
        printf("Bake curvature tris=%d tree=%zu tree_kb=%.1f smooth=%d mode=%d samples=%.0f "
               "radius=%.5f multiscale=%d keys=(%.1f,%.1f,%.1f) progressive=%d\n",
               int(mesh->corner_tris().size()),
               bvh.tree.size(),
               bvh.tree.size() * sizeof(float4) / 1024.0,
               int(smooth_normals),
               int(curv_uni.params0.z),
               curv_uni.params0.w,
               curv_uni.params1.x,
               int(curv_uni.params2.w > 0.5f),
               curv_uni.params4.x,
               curv_uni.params4.y,
               curv_uni.params4.z,
               int(geometry_sampling.progressive));
      }
    }
    ubo = GPU_uniformbuf_create_ex(
        sizeof(CurvatureUniform), &curv_uni, "eevee_bake_curvature_uniform");
    curv_tree_buf = GPU_storagebuf_create_ex(
        bvh.tree.size() * sizeof(float4), bvh.tree.data(), GPU_USAGE_STATIC, "Bake geometry tree");
    batch = bake_batch_create(verts, projected);
  }
  else if (!material_pass && !environment) {
    shader = GPU_shader_create_from_info_name("eevee_bake_data");
    if (shader == nullptr) {
      BKE_report(engine->reports, RPT_ERROR, "EEVEE bake: failed to compile the bake shader");
      return;
    }

    BakeUniform bake_uni = {};
    bake_uni.model_matrix = float4x4(object->object_to_world());
    bake_uni.uv_offset = float2(image.uv_offset[0], image.uv_offset[1]);
    bake_uni.pass_type = shader_pass;
    bake_uni.has_source_uv = !mesh->default_uv_map_name().is_empty();
    ubo = GPU_uniformbuf_create_ex(sizeof(BakeUniform), &bake_uni, "eevee_bake_uniform");

    batch = bake_batch_create(verts, projected);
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
    BKE_reportf(engine->reports, RPT_ERROR, "EEVEE bake: %s", err_out);
    if (curv_tree_buf) {
      GPU_storagebuf_unbind(curv_tree_buf);
      GPU_storagebuf_free(curv_tree_buf);
    }
    if (batch) {
      GPU_batch_discard(batch);
      GPU_uniformbuf_free(ubo);
      GPU_shader_free(shader);
    }
    return;
  }

  if (report_rows) {
    RE_engine_update_progress(engine, 0.75f);
  }
  GPU_offscreen_bind(offscreen, false);
  /* The offscreen bind does not touch the viewport, which may be left over from the preview or
   * viewport rendering that shares this GPU context. */
  GPU_framebuffer_viewport_set(GPU_framebuffer_active_get(), 0, 0, tex_width, tex_height);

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
  const bool measure_thickness = thickness && BLI_getenv("BLENDER_EEVEE_BAKE_STATS");
  const double trace_start = measure_thickness ? BLI_time_now_seconds() : 0.0;
  if (geometry_pass) {
    const int ubo_binding = GPU_shader_get_ubo_binding(shader, "curv_uni");
    int tree_binding = GPU_shader_get_ssbo_binding(shader, "curv_tree");
    if (tree_binding < 0) {
      tree_binding = 0;
    }
    const auto bind_curvature_resources = [&]() {
      GPU_batch_set_shader(batch, shader);
      if (ubo_binding >= 0) {
        GPU_uniformbuf_bind(ubo, ubo_binding);
      }
      GPU_storagebuf_bind(curv_tree_buf, tree_binding);
    };
    bind_curvature_resources();
    /* Bound each GPU submission so progress and Escape remain responsive at high sample
     * counts or resolutions. Scissoring keeps the result identical to a single draw. */
    const SceneEEVEE &settings = RE_GetScene(engine->re)->eevee;
    const int rays = thickness ? (settings.bake_thickness_spread == 0.0f ?
                                      1 : settings.bake_thickness_samples) :
                                 settings.bake_curvature_samples;
    const int64_t row_cost = int64_t(tex_width) * clamp_i(rays, 1, 1024);
    const int64_t budget = (thickness ? 4LL : 16LL) * 1024 * 1024;
    const int strip_rows = int(std::clamp<int64_t>(
        budget / std::max<int64_t>(1, row_cost), 1, tex_height));
    if (strip_rows < tex_height) {
      gpu::FrameBuffer *target = GPU_framebuffer_active_get();
      const bool interactive = !BLI_thread_is_main();
      double last_yield = BLI_time_now_seconds();
      GPU_scissor_test(true);
      for (int y = 0; y < tex_height; y += strip_rows) {
        if (RE_engine_test_break(engine)) {
          break;
        }
        const int rows = std::min(strip_rows, tex_height - y);
        GPU_scissor(0, y, tex_width, rows);
        GPU_batch_draw(batch);
        GPU_flush();
        if (interactive) {
          GPU_finish();
          GPU_render_step();
        }
        if (interactive && BLI_time_now_seconds() - last_yield >= 0.1) {
          DRW_render_context_disable(engine->re);
          DRW_render_context_enable(engine->re);
          GPU_framebuffer_bind(target);
          GPU_framebuffer_viewport_set(target, 0, 0, tex_width, tex_height);
          GPU_scissor_test(true);
          bind_curvature_resources();
          last_yield = BLI_time_now_seconds();
        }
        RE_engine_update_progress(
            engine, 0.25f + 0.5f * float(y + rows) / float(tex_height));
        if (interactive) {
          GPU_render_step();
        }
      }
      GPU_scissor_test(false);
      GPU_framebuffer_bind(target);
      GPU_framebuffer_viewport_set(target, 0, 0, tex_width, tex_height);
    }
    else {
      GPU_batch_draw(batch);
    }
  }
  else if (material_pass || environment) {
    const int2 extent(tex_width, tex_height);
    const bool success =
        environment ?
            bake_environment_draw(*engine, *object, image, extent, verts) :
            bake_material_draw(
                *engine, *object, *targets, image, extent, channel, pass_filter, coverage);
    if (!success) {
      GPU_offscreen_unbind(offscreen, false);
      GPU_offscreen_free(offscreen);
      if (curv_tree_buf) {
        GPU_storagebuf_unbind(curv_tree_buf);
        GPU_storagebuf_free(curv_tree_buf);
      }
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
    GPU_batch_draw(batch);
  }
  GPU_finish();
  if (measure_thickness) {
    printf("Thickness draw_sync_ms=%.4f\n", (BLI_time_now_seconds() - trace_start) * 1000.0);
  }
  if (curv_tree_buf) {
    GPU_storagebuf_unbind(curv_tree_buf);
  }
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

    if (report_rows) {
      RE_engine_update_progress(
          engine, 0.75f + 0.25f * float(start + count) / float(height));
    }
    threading::parallel_for(IndexRange(start, count), 8, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        for (const int x : IndexRange(width)) {
          if (projected && !bake_pixel_is_hit(
                               image_pixels[y * width + x], engine->bake.object_id, triangles_num))
          {
            continue;
          }
          /* Every covered fragment writes alpha 1 while the offscreen is cleared to 0, so
           * alpha is the per-subpixel UV coverage mask. Subpixels outside the UV island are
           * not samples: dividing by the full grid would darken every partially covered
           * texel on a seam. A covered sample contributes its value even when it is black,
           * and a sample excluded by contact occlusion still counts as a covered zero. */
          const uint64_t contact_mask = coverage.is_empty() ?
                                            0 :
                                            coverage[y * width + x];
          float4 accumulated = float4(0.0f);
          int valid_count = 0;
          for (const int sy : IndexRange(aa_samples)) {
            const int py = (y - start) * aa_samples + sy;
            for (const int sx : IndexRange(aa_samples)) {
              const int px = x * aa_samples + sx;
              const size_t index = (size_t(py) * size_t(tex_width) + size_t(px)) * 4;
              const float4 sample(
                  pixels[index], pixels[index + 1], pixels[index + 2], pixels[index + 3]);
              if (sample.w <= 0.0f) {
                continue;
              }
              valid_count++;
              if (contact_mask & (uint64_t(1) << (sy * aa_samples + sx))) {
                continue;
              }
              accumulated += sample;
            }
          }
          if (valid_count > 0) {
            if (channel == BAKE_MATERIAL_ALPHA &&
                scene->eevee.bake_alpha_source != EEVEE_ALPHA_MATERIAL)
            {
              if (scene->eevee.bake_alpha_source == EEVEE_ALPHA_GEOMETRY) {
                accumulated = float4(float(valid_count));
              }
              accumulated /= float(aa_samples * aa_samples);
            }
            else {
              accumulated /= float(valid_count);
            }
            if (channel == BAKE_MATERIAL_NORMAL) {
              const float3 normal = math::normalize(
                  float3(accumulated.x, accumulated.y, accumulated.z));
              accumulated = float4(normal, 1.0f);
            }
          }
          else {
            accumulated = float4(0.0f);
          }
          if (targets->coverage) {
            targets->coverage[image.offset + size_t(y) * size_t(width) + size_t(x)] =
                valid_count > 0 ? FILTER_MASK_USED : FILTER_MASK_NULL;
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
  if (curv_tree_buf) {
    GPU_storagebuf_free(curv_tree_buf);
  }
  if (batch) {
    GPU_batch_discard(batch);
    GPU_uniformbuf_free(ubo);
    GPU_shader_free(shader);
  }
}

}  // namespace blender::eevee
