/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Progressive and adaptive GPU tracing for the geometric bake passes (Curvature, Thickness).
 */

#pragma once

#include "BLI_math_matrix_types.hh"
#include "BLI_span.hh"
#include "BLI_sys_types.hh"

#include "eevee_bake_shared.hh"

namespace blender {
struct BakeImage;
struct BakeTargets;
struct BakePixel;
struct Image;
struct Mesh;
struct Object;
struct RenderEngine;
struct Scene;
}  // namespace blender

namespace blender::eevee {

struct BakeCurvatureBvh;
struct BakeSamplingConfig;
struct BakeSamplingStats;

struct BakeGeometryAdaptiveParams {
  const Object *object = nullptr;
  const Mesh *mesh = nullptr;
  const Image *target_image = nullptr;
  const struct Image *const *material_to_image = nullptr;
  int materials_num = 0;
  const BakeCurvatureBvh *bvh = nullptr;
  const Scene *scene = nullptr;
  const BakeImage *image = nullptr;
  const BakePixel *pixels = nullptr;
  const BakeTargets *targets = nullptr;
  int width = 0;
  int height = 0;
  int object_id = 0;
  int aa = 1;
  int channels_num = 3;
  bool projected = false;
  bool thickness = false;
  bool smooth_normals = true;
  bool adaptive_aa = false;
  bool progressive = true;
  const BakeSamplingConfig *sampling = nullptr;
  float *result = nullptr;
  char *coverage = nullptr;
  uint32_t coverage_offset = 0;
  RenderEngine *engine = nullptr;
  BakeSamplingStats *stats = nullptr;
  void (*progress)(void *user, float value) = nullptr;
  void *progress_user = nullptr;
};

/** Fill the shared shader uniform block for a geometry pass. */
void bake_geometry_uniform_fill(CurvatureUniform &uni,
                                const Scene &scene,
                                const float4x4 &object_to_world,
                                const BakeCurvatureBvh &bvh,
                                const BakeImage &image,
                                bool thickness,
                                bool smooth_normals,
                                float batch_start,
                                float batch_size,
                                float min_samples,
                                float threshold,
                                uint32_t seed,
                                bool progressive,
                                bool adaptive);

/**
 * Trace a geometry pass with progressive or adaptive sampling on the GPU compute pipeline.
 * Receivers are generated per UV sub-pixel, processed in bounded chunks and accumulated with
 * Welford moments; each receiver (and each curvature scale) stops once its estimated standard
 * error is below the threshold.
 *
 * \return false when the pipeline cannot be used, so the caller falls back to the fixed path.
 */
bool bake_geometry_adaptive_trace(const BakeGeometryAdaptiveParams &params);

}  // namespace blender::eevee
