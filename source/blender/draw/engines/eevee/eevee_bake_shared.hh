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
static constexpr int BAKE_PASS_NORMAL = 0;
static constexpr int BAKE_PASS_POSITION = 1;
static constexpr int BAKE_PASS_UV = 2;

/** Maximum super-sampling factor per axis. */
static constexpr int BAKE_AA_SAMPLES_MAX = 4;

struct BakeUniform {
  /** Object to world matrix, used to output world space normals and positions. */
  float4x4 model_matrix;
  /** Inverse transpose of #model_matrix, so non-uniform scaled objects bake correct normals. */
  float4x4 normal_matrix;
  /** UDIM tile offset, subtracted from the UVs before rasterization. */
  float2 uv_offset;
  /** One of the `BAKE_PASS_*` constants. */
  int pass_type;
  int _pad;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
