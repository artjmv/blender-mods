/* SPDX-FileCopyrightText: 2010 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup render
 */

#pragma once

#include <memory>

#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "DNA_scene_types.h"

#include "RE_pipeline.h"

namespace blender {

struct Depsgraph;
struct ImBuf;
struct Mesh;
struct Render;

struct BakeImage {
  struct Image *image;
  int tile_number;
  float uv_offset[2];
  int width;
  int height;
  size_t offset;

  /* For associating render result layer with image. */
  char render_layer_name[RE_MAXNAME];
};

struct BakeTargets {
  /** Optional destination UV override, borrowed from the operator for this bake. */
  StringRef uv_layer;

  /** Engine-owned CPU data shared by consecutive raster windows of this target. */
  std::shared_ptr<void> engine_cache;

  /** Engine-owned scene data (packed bake BVH) shared by the windows of one bake operation. */
  std::shared_ptr<void> scene_cache;

  /** Engine-owned curvature geometry cached across windows and images of one bake operation. */
  std::shared_ptr<void> curvature_cache;

  /* Raster window within a supersampled tile. Zero extent uses the full image. */
  int raster_width = 0, raster_height = 0;
  int raster_x = 0, raster_y = 0;

  /* All images of the object. */
  Vector<BakeImage> images;

  /* Lookup table from Material number to BakeImage. */
  struct Image **material_to_image = nullptr;
  int materials_num = 0;

  /* Pixel buffer to bake to. */
  float *result = nullptr;
  int pixels_num = 0;
  int channels_num = 0;

  /* Optional per-texel coverage written by the engine: nonzero when at least one AA
   * subpixel was shaded. Margins extend from these texels instead of from the legacy
   * center raster mask, which can disagree with supersampled coverage. */
  char *coverage = nullptr;

  /* Baking to non-color data image. */
  bool is_noncolor = false;
};

struct BakePixel {
  int primitive_id, object_id;
  int seed;
  float uv[2];
  float du_dx, du_dy;
  float dv_dx, dv_dy;
  /* Is a margin pixel used to improve denoise quality and is not copied into final image. */
  bool is_margin;
};

struct BakeHighPolyData {
  struct Object *ob;
  struct Object *ob_eval;
  struct Mesh *mesh;
  bool is_flip_object;

  float obmat[4][4];
  float imat[4][4];
};

/* `external_engine.cc` */

bool RE_bake_has_engine(const struct Render *re);

/**
 * Bake one pass of \a object into \a targets.
 *
 * \param object_id: index of \a object in the array of source objects, used by the render engine
 *                   to select the pixels of \a pixel_array that belong to it.
 * \param is_projected: whether \a pixel_array holds projection hits on the selected source meshes
 *                      (selected to active) instead of shading points of \a object itself.
 */
bool RE_bake_engine(struct Render *re,
                    struct Depsgraph *depsgraph,
                    struct Object *object,
                    int object_id,
                    const BakePixel pixel_array[],
                    BakeTargets *targets,
                    eScenePassType pass_type,
                    int pass_filter,
                    bool is_projected,
                    float result[]);

/* `bake.cc` */

int RE_pass_depth(eScenePassType pass_type);

bool RE_bake_pixels_populate_from_objects(struct Mesh *me_low,
                                          BakePixel pixel_array_from[],
                                          BakePixel pixel_array_to[],
                                          BakeHighPolyData highpoly[],
                                          int highpoly_num,
                                          size_t pixels_num,
                                          bool is_custom_cage,
                                          float cage_extrusion,
                                          float max_ray_distance,
                                          const float mat_low[4][4],
                                          const float mat_cage[4][4],
                                          struct Mesh *me_cage,
                                          float *ray_offsets = nullptr);

void RE_bake_pixels_populate(struct Mesh *mesh,
                             struct BakePixel *pixel_array,
                             size_t pixels_num,
                             const struct BakeTargets *targets,
                             StringRef uv_layer,
                             int margin);

void RE_bake_mask_fill(const BakePixel pixel_array[], size_t pixels_num, char *mask);

void RE_bake_margin(struct ImBuf *ibuf,
                    char *mask,
                    int margin,
                    char margin_type,
                    const Mesh *mesh,
                    StringRef uv_layer,
                    const float uv_offset[2]);

void RE_bake_normal_world_to_object(const BakePixel pixel_array[],
                                    size_t pixels_num,
                                    int depth,
                                    float result[],
                                    struct Object *ob,
                                    const eBakeNormalSwizzle normal_swizzle[3]);
/**
 * This function converts an object space normal map
 * to a tangent space normal map for a given low poly mesh.
 */
void RE_bake_normal_world_to_tangent(const BakePixel pixel_array[],
                                     size_t pixels_num,
                                     int depth,
                                     float result[],
                                     struct Mesh *mesh,
                                     const eBakeNormalSwizzle normal_swizzle[3],
                                     const float mat[4][4]);
void RE_bake_normal_world_to_world(const BakePixel pixel_array[],
                                   size_t pixels_num,
                                   int depth,
                                   float result[],
                                   const eBakeNormalSwizzle normal_swizzle[3]);
/**
 * Normalize a world-space normal, apply the channel swizzle and encode it
 * as RGB = normal * 0.5 + 0.5 without color transforms.
 */
void RE_bake_normal_world_compress(const float normal[3],
                                   float result[3],
                                   const eBakeNormalSwizzle normal_swizzle[3]);

/** Normalized equivalent-cone angle (0..1) from uniform visibility moments. Returns 0 when
 * there is no visible weight. The result is `theta / (pi / 2)` for
 * `theta = acos(2 * R - 1)` with `R = |direction_sum| / visible_weight`. */
float RE_bake_ambient_aperture(const float direction_sum[3], float visible_weight);

/** Convert world-space direction vectors to tangent space and encode them in place into
 * `RGB = dir * 0.5 + 0.5` with the requested swizzle. `directions` holds four floats per
 * entry (XYZ used) and `encoded` writes three floats per entry. `pixel_indices` maps each
 * entry to its #BakePixel (nullptr means entry `i` uses pixel `i`). Tangent generation matches
 * the Normal pass; world directions use the inverse object transform, not the inverse
 * transpose used for normals. */
void RE_bake_direction_to_tangent(const BakePixel pixel_array[],
                                  const int pixel_indices[],
                                  size_t count,
                                  const float *directions,
                                  float *encoded,
                                  Mesh *mesh,
                                  const eBakeNormalSwizzle normal_swizzle[3],
                                  const float mat[4][4]);

void RE_bake_ibuf_clear(struct Image *image, bool is_tangent);

/**
 * Anti-aliasing factor per axis used by the baker for the active bake pass. The per-pass
 * sampling settings override `SceneEEVEE::bake_aa_samples` when set, otherwise the legacy
 * value applies so existing scenes reproduce their previous results.
 */
int RE_bake_aa_samples_get(const Scene *scene);

}  // namespace blender
