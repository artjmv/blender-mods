/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * nodes Marble and Wood.
 *
 * The GLSL wrappers in this module mirror `periodic_marble` and `periodic_wood_int` from
 * `source/blender/render/intern/texture_periodic.cc`. They do not reimplement the shared
 * periodic lattice mathematics: they call the `bl_ltp_*` primitives exposed by
 * `node_texture_periodic_glsl.hh` (see
 * `Development/LEGACY_TILEABLE_GPU_API.md`), in particular:
 *
 *   vec3  bl_ltp_tile_period_xy(bool tile_x, bool tile_y);
 *   vec3  bl_ltp_tile_wrap_xy(vec3 p, bool tile_x, bool tile_y);
 *   float bl_ltp_wave_coeff(float coeff, bool tiled, float period);
 *   float bl_ltp_ring_sq(float v, bool tiled, float period);
 *   float bl_ltp_wave(int waveform, float a);
 *   float bl_ltp_generic_noise(float noisesize, vec3 p, bool hard, int basis, vec3 period);
 *   float bl_ltp_generic_turbulence(
 *       float noisesize, vec3 p, int octaves, bool hard, int basis, vec3 period);
 *
 * This module is separate from `node_texture_gpu_periodic.cc` and does not modify
 * `node_texture_gpu.cc` or shared CMake files. The integrator connects it as documented in
 * `Development/LEGACY_TILEABLE_GPU_MARBLE_WOOD_MAGIC.md`.
 */

#pragma once

#include <string>

#include "DNA_texture_types.h"

namespace blender::tex_periodic_marble_wood {

/** Parameters required to emit a periodic Marble or Wood GLSL expression. */
struct EvalParams {
  /** GLSL `vec3` expression with the node-local coordinates. */
  std::string co;
  /** GLSL `float` expression for `Tex.noisesize` (Size). */
  std::string size;
  /** GLSL `float` expression for `Tex.turbul` (Turbulence). */
  std::string turbulence;
  /** `Tex.noisebasis2` waveform index: 0 = Sine, 1 = Saw, 2 = Triangle. */
  int waveform = 0;
  /** `Tex.stype`: Marble Soft/Sharp/Sharper or Wood Band/Ring/BandNoise/RingNoise. */
  int subtype = 0;
  /** `Tex.noisebasis` lattice noise basis index. */
  int basis = 0;
  /** `Tex.noisedepth` octave count (used by Marble turbulence only). */
  int depth = 0;
  /** Hard noise flag (`Tex.noisetype != TEX_NOISESOFT`). */
  bool hard = true;
  /** Per-axis Tileable flags already combined with `TEX_TILE_ON`. */
  bool tile_x = false;
  bool tile_y = false;
};

/** True for `TEX_MARBLE` and `TEX_WOOD`. */
bool node_supported(int tex_type);

/** True when the node type is supported, `TEX_TILE_ON` is set and at least one of X/Y is on. */
bool node_has_active_tile_axis(int tex_type, int tile_flags);

/** Combined predicate for a `Tex` data-block. */
bool tex_uses_periodic_node(const Tex &tex);

/**
 * Build `EvalParams` from the node `Tex` storage and optional GLSL socket expressions.
 * Empty `size_expr` / `turbulence_expr` fall back to the values stored in `Tex` (unlinked
 * sockets). The returned expression strings are parenthesized when emitted.
 */
EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr,
                           const std::string &size_expr = std::string(),
                           const std::string &turbulence_expr = std::string());

/** GLSL library defining `bl_ltmw_wood_int` and `bl_ltmw_marble_int`. */
const char *glsl_library();

/** GLSL `float` expression for periodic Marble (`periodic_marble`). */
std::string marble_scalar_expr(const EvalParams &params);

/** GLSL `float` expression for periodic Wood (`periodic_wood_int`). */
std::string wood_scalar_expr(const EvalParams &params);

}  // namespace blender::tex_periodic_marble_wood
