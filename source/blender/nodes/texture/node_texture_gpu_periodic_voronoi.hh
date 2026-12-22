/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * node Voronoi (`TextureNodeTexVoronoi`).
 *
 * Mathematical reference:
 * - `render/intern/texture_periodic.cc` (`periodic_voronoi`).
 * - `blenlib/intern/noise_periodic.cc` (`voronoi_dist`, `BLI_noise_periodic_voronoi`).
 * - `render/intern/texture_procedural.cc` (`voronoiTex`, non-periodic semantics).
 *
 * This module only owns the Voronoi-specific GLSL wrapper and its C++ call builder. The
 * shared periodic lattice math (`bl_ltp_*`) comes from `node_texture_periodic_glsl.hh`
 * (`Development/LEGACY_TILEABLE_GPU_API.md`); the legacy cell color helper
 * `bl_cell_v3` comes from the existing `kTexEvalGlslLib` in `node_texture_gpu.cc`.
 *
 * Integration contract:
 * - Append `glsl_library()` after `kTexEvalGlslLib` and the shared periodic GLSL library
 *   in both the compute shader and the material library (`TEX_MATERIAL_MODE`).
 * - Use `glsl_eval(params)` only when `tex_uses_periodic_node(tex)` is true. Otherwise keep
 *   the original non-periodic `bl_tex_voronoi_tin` path: turning Tileable off must preserve
 *   the legacy aesthetics.
 * - Append `code.statements` to the node function body, then feed `code.tin_expr` and
 *   (when `code.has_color`) `code.rgb_expr` into the existing `proc_common_int` /
 *   `proc_common_rgb` output post-processing. Do not evaluate the two expressions twice.
 * - Never connect Voronoi Legacy to the modern Voronoi implementation.
 */

#pragma once

#include <string>

struct Tex;

namespace blender::tex_periodic_voronoi {

/** True for the legacy Voronoi texture type. */
bool node_supported(int tex_type);

/** True when `tile_flags` enables at least one periodic X/Y axis on a supported node. */
bool node_has_active_tile_axis(int tex_type, int tile_flags);

/** True when this node is Voronoi and Tileable X and/or Y is active. */
bool tex_uses_periodic_node(const Tex &tex);

/**
 * Parameters required to emit a periodic Voronoi evaluation.
 *
 * All numeric fields except `mexp`, `distm` and `coltype` are GLSL `float` expressions, so
 * linked node sockets keep working. `mexp`, `distm` and `coltype` are compile-time node
 * settings (Voronoi distance metric, exponent, color mode).
 */
struct EvalParams {
  /** vec3 GLSL expression with the node sampling coordinate (`co`). */
  std::string co = "co";
  /** float GLSL expressions for the four Voronoi weights (W1..W4). */
  std::string w1;
  std::string w2;
  std::string w3;
  std::string w4;
  /** float GLSL expression for `Tex::ns_outscale` (Intensity / outscale). */
  std::string outscale;
  /** float GLSL expression for `Tex::noisesize` (Size). */
  std::string noisesize;
  /** `Tex::vn_mexp`, used by distance type 6. */
  float mexp = 1.0f;
  /** `Tex::vn_distm`: 0 Euclidean, 1 squared, 2 Manhattan, 3 Chebyshev,
   *  4 Minkowski 1/2, 5 Minkowski 1/4, 6 generalized Minkowski exponent `mexp`. */
  int distm = 0;
  /** `Tex::vn_coltype`: 0 intensity, 1 position color, 2 color intensity, 3 color*intensity. */
  int coltype = 0;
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
                           const std::string &w1_expr = "",
                           const std::string &w2_expr = "",
                           const std::string &w3_expr = "",
                           const std::string &w4_expr = "",
                           const std::string &outscale_expr = "",
                           const std::string &noisesize_expr = "");

/** Generated GLSL statements and the local variable names holding the results. */
struct EvalCode {
  /** Complete statements ending in `\n`; append directly to the node function body. */
  std::string statements;
  /** Name of the local `float` variable with the Voronoi intensity (`tin`). */
  std::string tin_expr = "bl3_vtin";
  /** Name of the local `vec3` variable with the Voronoi color (zero when no color mode). */
  std::string rgb_expr = "bl3_vrgb";
  /** True when `coltype` is one of the color modes (TEX_COL1..TEX_COL3). */
  bool has_color = false;
};

/** Emit one single-evaluation Voronoi call computing both intensity and color. */
EvalCode glsl_eval(const EvalParams &params);

/**
 * Voronoi-specific GLSL support function.
 *
 * Requires `bl_ltp_*` from `node_texture_periodic_glsl.hh` and `bl_cell_v3` from
 * `kTexEvalGlslLib`. Tile flags are embedded as GLSL `bool` literals by `glsl_eval()`, so
 * changing the active axes changes the generated source and its shader cache key.
 */
const char *glsl_library();

}  // namespace blender::tex_periodic_voronoi
