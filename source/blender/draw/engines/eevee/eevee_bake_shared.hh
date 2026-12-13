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

/** Depth-first traversal. Internal nodes store bounds and the first node after the subtree.
 * Leaves store a triangle origin and its two edges. */
struct BakeAONode {
  packed_float3 origin;
  int escape;
  float4 edge_or_max;
  float4 edge;
};

/* Material bake channel selectors shared by the draw pass and the fragment shader. */
static constexpr int BAKE_MATERIAL_NORMAL = 0;
static constexpr int BAKE_MATERIAL_ROUGHNESS = 1;
static constexpr int BAKE_MATERIAL_EMISSION = 2;
static constexpr int BAKE_MATERIAL_DIFFUSE = 3;
static constexpr int BAKE_MATERIAL_GLOSSY = 4;
static constexpr int BAKE_MATERIAL_TRANSMISSION = 5;

static constexpr int BAKE_MATERIAL_COMBINED = 6;
static constexpr int BAKE_MATERIAL_SHADOW = 7;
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

/** Incident buffer layout per receiver. The optional reference follows the scene layers. */
static constexpr int BAKE_REFLECTION_LAYER = 3;
static constexpr int BAKE_REFRACTION_LAYER = 4;
static constexpr int BAKE_SCENE_LAYERS = 5;
static constexpr int BAKE_SHADOW_LAYERS = BAKE_SCENE_LAYERS + 3;

/** Maximum super-sampling factor per axis. */
static constexpr int BAKE_AA_SAMPLES_MAX = 8;

struct BakeUniform {
  /** Object to world matrix, used to output world-space positions. */
  float4x4 model_matrix;
  /** UDIM tile offset, subtracted from the UVs before rasterization. */
  float2 uv_offset;
  /** One of the `BAKE_PASS_*` constants. */
  int pass_type;
  int ao_samples;
  float ao_distance;
  int ao_node_count;
  int ao_grid_size;
  int _pad;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
