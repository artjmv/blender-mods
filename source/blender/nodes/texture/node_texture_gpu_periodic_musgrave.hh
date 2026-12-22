/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * node Musgrave (`TextureNodeTexMusgrave`).
 *
 * Mathematical reference:
 * - `render/intern/texture_periodic.cc` (`periodic_musgrave`).
 * - `blenlib/intern/noise_periodic.cc` (`BLI_noise_periodic_mg_*`).
 * - `render/intern/texture_procedural.cc` (`mg_*Tex`, non-periodic dispatch).
 *
 * This module only owns the Musgrave-specific GLSL wrapper and its C++ call builder. The
 * shared periodic lattice and fractal math (`bl_ltp_mg_*`, `bl_ltp_tile_period_xy`) comes
 * from `node_texture_periodic_glsl.hh` (`Development/LEGACY_TILEABLE_GPU_API.md`).
 * No noise basis or hash is reimplemented here.
 *
 * Integration contract:
 * - Append `glsl_library()` after the shared periodic GLSL library in both the compute
 *   shader and the material library (`TEX_MATERIAL_MODE`).
 * - Use `scalar_expr(params)` only when `tex_uses_periodic_node(tex)` is true. Otherwise
 *   keep the original non-periodic `bl_mg_*` path: turning Tileable off preserves legacy
 *   aesthetics.
 * - Feed the returned `float` expression into `proc_common_int` as the Musgrave intensity.
 *   Tile flags are emitted as GLSL `bool` literals, so they enter the generated source and
 *   its shader cache key.
 */

#pragma once

#include <string>

struct Tex;

namespace blender::tex_periodic_musgrave {

/** True for the legacy Musgrave texture type. */
bool node_supported(int tex_type);

/** True when `tile_flags` enables at least one periodic X/Y axis on a supported node. */
bool node_has_active_tile_axis(int tex_type, int tile_flags);

/** True when this node is Musgrave and Tileable X and/or Y is active. */
bool tex_uses_periodic_node(const Tex &tex);

/**
 * Parameters required to emit a periodic Musgrave evaluation.
 *
 * All numeric fields are GLSL `float` expressions, so linked node sockets keep working.
 * `stype` and `basis` are compile-time node settings.
 */
struct EvalParams {
  /** vec3 GLSL expression with the node sampling coordinate (`co`). */
  std::string co = "co";
  /** float GLSL expression for `Tex::noisesize` (Size). */
  std::string noisesize;
  /** float GLSL expression for `Tex::mg_H` (Dimension). */
  std::string H;
  /** float GLSL expression for `Tex::mg_lacunarity` (Lacunarity). */
  std::string lacunarity;
  /** float GLSL expression for `Tex::mg_octaves` (Octaves, fractional allowed). */
  std::string octaves;
  /** float GLSL expression for `Tex::ns_outscale` (Intensity / outscale). */
  std::string outscale;
  /** float GLSL expression for `Tex::mg_offset` (Offset). */
  std::string offset;
  /** float GLSL expression for `Tex::mg_gain` (Gain). */
  std::string gain;
  /** `Tex::stype`: TEX_MFRACTAL(0), TEX_RIDGEDMF(1), TEX_HYBRIDMF(2),
   *  TEX_FBM(3), TEX_HTERRAIN(4). */
  int stype = 0;
  /** `Tex::noisebasis` (normalized by the shared periodic basis helper). */
  int basis = 0;
  /** Active periodic axes from `Tex::tile_flags`. */
  bool tile_x = false;
  bool tile_y = false;
};

/**
 * Build parameters from `Tex` storage.
 *
 * Empty expression arguments fall back to the stored texture values, matching the GPU
 * generator for unlinked sockets. `tile_x`/`tile_y` follow the CPU rule
 * (`TEX_TILE_ON` and not `TEX_TILE_X_OFF`/`TEX_TILE_Y_OFF`).
 */
EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr = "co",
                           const std::string &h_expr = "",
                           const std::string &lacunarity_expr = "",
                           const std::string &octaves_expr = "",
                           const std::string &outscale_expr = "",
                           const std::string &noisesize_expr = "",
                           const std::string &offset_expr = "",
                           const std::string &gain_expr = "");

/** GLSL `float` expression evaluating the periodic Musgrave fractal. */
std::string scalar_expr(const EvalParams &params);

/**
 * Musgrave-specific GLSL support function.
 *
 * Requires `bl_ltp_tile_period_xy` and `bl_ltp_mg_*` from
 * `node_texture_periodic_glsl.hh`. One call evaluates the selected fractal; `stype`
 * selects fBM(3), Multifractal(0), Hybrid Multifractal(2), Ridged Multifractal(1) or
 * Hetero Terrain(4).
 */
const char *glsl_library();

}  // namespace blender::tex_periodic_musgrave
