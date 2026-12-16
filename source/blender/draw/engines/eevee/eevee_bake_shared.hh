/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shared code between host and client code-bases for the native EEVEE bake.
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

/** Binding slot of the bake uniform buffer. Also used by the C++ side to bind the buffer. */
#define BAKE_UNIFORM_SLOT 0

/**
 * Passes supported by the UV space rasterizer. This is not the #eScenePassType enum, since a
 * single shader handles all the data passes.
 */
static constexpr int BAKE_PASS_POSITION = 1;
static constexpr int BAKE_PASS_UV = 2;
static constexpr int BAKE_PASS_AO = 3;

/* Material bake channel selectors shared by the draw pass and the fragment shader. */
static constexpr int BAKE_MATERIAL_NORMAL = 0;
static constexpr int BAKE_MATERIAL_ROUGHNESS = 1;
static constexpr int BAKE_MATERIAL_EMISSION = 2;
static constexpr int BAKE_MATERIAL_DIFFUSE = 3;
static constexpr int BAKE_MATERIAL_GLOSSY = 4;
static constexpr int BAKE_MATERIAL_TRANSMISSION = 5;

static constexpr int BAKE_MATERIAL_COMBINED = 6;
static constexpr int BAKE_MATERIAL_SHADOW = 7;
static constexpr int BAKE_MATERIAL_ALPHA = 8;
static constexpr int BAKE_DIRECT_DIFFUSE = 1 << 0;
static constexpr int BAKE_DIRECT_GLOSSY = 1 << 1;
static constexpr int BAKE_DIRECT_TRANSMISSION = 1 << 2;
static constexpr int BAKE_COMBINED_EMISSION = 1 << 3;
static constexpr int BAKE_SURFEL_LIGHTING = 1 << 4;
static constexpr int BAKE_DIRECT_LIGHTING = 1 << 5;
static constexpr int BAKE_WORLD_LIGHTING = 1 << 6;
/** Three-bit closure masks for direct light (bits 0-2), indirect light and material color. */
static constexpr int BAKE_INDIRECT_SHIFT = 7;
static constexpr int BAKE_COLOR_SHIFT = 10;
static constexpr int BAKE_VIEW_CAMERA = 1 << 13;
static constexpr int BAKE_SKIP_LIGHTS = 1 << 14;
static constexpr int BAKE_UNSHADOWED = 1 << 15;
static constexpr int BAKE_WORLD_DIFFUSE_PROBE = 1 << 16;
/** Geometric ambient visibility is available for texels that no screen or surfel ray covers. */
static constexpr int BAKE_AMBIENT_VISIBILITY = 1 << 18;
/** Diffuse direct World light uses the geometric hemisphere openness instead of surfel moments. */
static constexpr int BAKE_WORLD_GEOMETRIC_VISIBILITY = 1 << 19;/** Specular passes trace their reflection and refraction rays through the shared scene BVH and
 * radiance cache. Without it they sample the World probe along the closure direction. */
static constexpr int BAKE_SPECULAR_TRACE = 1 << 20;

/** Packed specular trace buffer built from the captured surfels and the scene BVH.
 * Header float4:
 * - 0: cell count xyz, sample count w
 * - 1: grid origin xyz, inverse cell size w
 * - 2: search radius, grid offset, tree offset, tree size
 * - 3: glossy samples per fragment
 * Each sample follows as BAKE_CACHE_STRIDE float4: position, normal + double sided flag,
 * front radiance, back radiance, emission. Radiance still contains the emission. The grid
 * offsets and indices follow as one float4 per value (x holds the integer), then the BVH
 * nodes. The integers stay exact as floats below 2^24. */
static constexpr int BAKE_CACHE_HEADER = 4;
static constexpr int BAKE_CACHE_STRIDE = 5;

/** Incident buffer layout per receiver. The optional reference follows the scene layers. */
static constexpr int BAKE_REFLECTION_LAYER = 3;
static constexpr int BAKE_REFRACTION_LAYER = 4;
static constexpr int BAKE_SCENE_LAYERS = 5;
static constexpr int BAKE_SHADOW_LAYERS = BAKE_SCENE_LAYERS + 3;
/** Cosine-weighted hemisphere visibility integrated against the scene BVH. Screen-space
 * Ambient Occlusion, Fast GI and the surfel visibility all need a raster view of the
 * receiver, so texels hidden behind another object would otherwise read as fully open. */
static constexpr int BAKE_VISIBILITY_LAYER = BAKE_SHADOW_LAYERS;

/** Receivers per adaptive geometry chunk, bounded so state stays in a small SSBO. */
static constexpr int BAKE_GEOMETRY_CHUNK = 1 << 18;

/** Cosine-weighted hemisphere samples for the geometric ambient visibility. */
static constexpr int BAKE_AMBIENT_SAMPLES = 16;

/** Maximum super-sampling factor per axis. */
static constexpr int BAKE_AA_SAMPLES_MAX = 8;

struct BakeUniform {
  /** Object to world matrix, used to output world-space positions. */
  float4x4 model_matrix;
  /** UDIM tile offset, subtracted from the UVs before rasterization. */
  float2 uv_offset;
  /** One of the `BAKE_PASS_*` constants. */
  int pass_type;
  int has_source_uv;
};

/* Curvature pass modes, shared by RNA, the host and the fragment shader. */
static constexpr int BAKE_CURVATURE_COMBINED = 0;
static constexpr int BAKE_CURVATURE_CONVEX = 1;
static constexpr int BAKE_CURVATURE_CONCAVE = 2;

/* Per-receiver convergence flags of the adaptive geometry sampling. */
#define BAKE_GEOMETRY_CONVERGED (1 << 0)
#define BAKE_GEOMETRY_SCALE_CONVERGED(s) (1 << (1 + (s)))

/* Curvature pass parameters. All fields are float4 so the layout is identical in C++ and BSL. */
struct CurvatureUniform {
  /** Object to world matrix, used to rasterize the mesh into the bake UVs. */
  float4x4 model_matrix;
  /** x, y: UDIM tile offset. z: mode. w: spatial sample count. */
  float4 params0;
  /** x: world probe radius. y: intensity. z: contrast. w: bias. */
  float4 params1;
  /** x: convex intensity. y: concave intensity. z: invert. w: multi-scale enabled. */
  float4 params2;
  /** x, y, z: fine, medium and large world radii. w: BVH tree size in float4. */
  float4 params3;
  /** x, y, z: fine, medium and large weights. w: reference world radius for normalization. */
  float4 params4;
  /** Adaptive geometry sampling. x: batch start sample, y: batch size,
   * z: minimum samples, w: progressive sequence flag. */
  float4 params5;
  /** x: noise threshold, y: bit-cast seed, z: adaptive enabled, w: unused. */
  float4 params6;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
