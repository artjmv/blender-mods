/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * node Magic (`TEX_MAGIC`).
 *
 * The GLSL wrappers in this module mirror `periodic_magic` from
 * `source/blender/render/intern/texture_periodic.cc`, which itself matches the non-periodic
 * `magic()` in `source/blender/render/intern/texture_procedural.cc`. They do not
 * reimplement the shared periodic phase mathematics: the first `sin`/`cos` layer's linear
 * coefficients are snapped with `bl_ltp_wave_coeff` and the coordinates wrapped with
 * `bl_ltp_tile_wrap_xy`, both exposed by `node_texture_periodic_glsl.hh` (see
 * `Development/LEGACY_TILEABLE_GPU_API.md`).
 *
 * This module is separate from `node_texture_gpu_periodic.cc` and does not modify
 * `node_texture_gpu.cc` or shared CMake files. The integrator connects it as documented in
 * `Development/LEGACY_TILEABLE_GPU_MARBLE_WOOD_MAGIC.md`.
 */

#pragma once

#include <string>

#include "DNA_texture_types.h"

namespace blender::tex_periodic_magic {

/** Parameters required to emit a periodic Magic GLSL expression. */
struct EvalParams {
  /** GLSL `vec3` expression with the node-local coordinates. */
  std::string co;
  /** GLSL `float` expression for `Tex.turbul` (Turbulence, 0..200). */
  std::string turbulence;
  /** `Tex.noisedepth`: nested trigonometric layers; 0..9 meaningful, > 9 stops at layer 9. */
  int depth = 0;
  /** Per-axis Tileable flags already combined with `TEX_TILE_ON`. */
  bool tile_x = false;
  bool tile_y = false;
};

/** True for `TEX_MAGIC`. */
bool node_supported(int tex_type);

/** True when the node type is supported, `TEX_TILE_ON` is set and at least one of X/Y is on. */
bool node_has_active_tile_axis(int tex_type, int tile_flags);

/** Combined predicate for a `Tex` data-block. */
bool tex_uses_periodic_node(const Tex &tex);

/**
 * Build `EvalParams` from the node `Tex` storage and optional GLSL socket expressions.
 * Empty `turbulence_expr` falls back to `Tex.turbul` (unlinked socket).
 */
EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr,
                           const std::string &turbulence_expr = std::string());

/** GLSL library defining `bl_ltmg_magic_rgb` and `bl_ltmg_magic_tin`. */
const char *glsl_library();

/** GLSL `vec3` expression for periodic Magic channels (`periodic_magic`). */
std::string magic_rgb_expr(const EvalParams &params);

/**
 * Wrap an RGB expression with `bl_ltmg_magic_tin(...)`, which computes `(r + g + b) / 3`
 * exactly like the CPU `periodic_magic` intensity before contrast/brightness.
 */
std::string magic_tin_expr(const std::string &rgb_expr);

}  // namespace blender::tex_periodic_magic
