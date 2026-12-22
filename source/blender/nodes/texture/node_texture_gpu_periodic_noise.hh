/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * GPU periodic (tileable) evaluation helpers for the legacy procedural texture nodes
 * Clouds, Distorted Noise and Stucci.
 *
 * The CPU reference lives in `source/blender/render/intern/texture_periodic.cc` (node
 * dispatch and formulas) and `source/blender/blenlib/intern/noise_periodic.cc` (periodic
 * lattice noise primitives). This module owns the node-specific GLSL wrappers and the C++
 * helper that builds GLSL call expressions. It deliberately does not implement the shared
 * periodic lattice/math primitives: those come from `node_texture_periodic_glsl.hh`
 * (`bl_ltp_*`) documented in `Development/LEGACY_TILEABLE_GPU_API.md`. See
 * `Development/LEGACY_TILEABLE_GPU_NOISE.md` for the integration details.
 *
 * Integration contract:
 * - Append `glsl_library()` to the shader source after the shared `bl_ltp_*` periodic math
 *   library (`TEX_LEGACY_PERIODIC_GLSL`).
 * - Use the `*_expr()` builders only when `tex_uses_periodic_node(tex)` is true. When no
 *   Tileable X/Y axis is active the regular non-periodic path must be used, because the
 *   periodic lattice hash is intentionally different from the legacy hash tables.
 * - Feed the returned expression into the existing output post-processing:
 *   Clouds (TEX_COLOR) -> `proc_common_rgb`, scalar nodes -> `proc_common_int`.
 */

#pragma once

#include <string>

/** Global DNA texture storage (`DNA_texture_types.h`). Declared outside `blender` so the API
 * refers to the same type as `node_texture_gpu.cc` (which includes `DNA_texture_types.h`). */
struct Tex;

namespace blender {

namespace tex_periodic_noise {

/** Legacy node types handled by this module. */
enum class NodeKind : unsigned char {
  Clouds = 1,
  DistNoise = 2,
  Stucci = 3,
};

/**
 * Parameters required to emit a periodic node call.
 *
 * `co`, `size`, `turbulence` and `distortion` are GLSL expressions. The remaining fields are
 * compile-time node settings taken from `Tex` storage.
 */
struct EvalParams {
  /** vec3 GLSL expression with the node sampling coordinate. */
  std::string co = "co";
  /** float GLSL expression for `Tex::noisesize` (Size input). */
  std::string size;
  /** float GLSL expression for `Tex::turbul` (Stucci Turbulence input). */
  std::string turbulence;
  /** float GLSL expression for `Tex::dist_amount` (Distorted Noise Distortion input). */
  std::string distortion;
  /** `Tex::noisetype != TEX_NOISESOFT` (Hard/Soft noise). */
  bool hard = false;
  /** `Tex::noisebasis`. Supports 0, 1, 2, 3..8 and 14 as in the CPU periodic code. */
  int basis = 0;
  /** `Tex::noisebasis2` (second basis of Distorted Noise). */
  int basis2 = 0;
  /** `Tex::stype` (Clouds: grayscale/TEX_COLOR; Stucci: plastic/wall-in/wall-out). */
  int stype = 0;
  /** `Tex::noisedepth` (Clouds octave count). */
  int depth = 0;
  /** Tileable X axis enabled (`Tex::tile_flags`). */
  bool tile_x = false;
  /** Tileable Y axis enabled (`Tex::tile_flags`). */
  bool tile_y = false;
};

/** True for Clouds, Distorted Noise and Stucci. */
bool node_supported(int tex_type);

/** True when `tile_flags` enables at least one periodic X/Y axis. */
bool node_has_active_tile_axis(int tex_type, int tile_flags);

/** True when the node is one of ours and Tileable X/Y is active. */
bool tex_uses_periodic_node(const Tex &tex);

/**
 * Convenience builder from `Tex` storage.
 *
 * Empty `size_expr`/`turbulence_expr`/`distortion_expr` fall back to the values stored on the
 * texture, which is what unlinked sockets use in the GPU generator. `tile_x`/`tile_y` follow
 * the exact CPU rule: `TEX_TILE_ON` and not `TEX_TILE_X_OFF`/`TEX_TILE_Y_OFF`.
 */
EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr = "co",
                           const std::string &size_expr = "",
                           const std::string &turbulence_expr = "",
                           const std::string &distortion_expr = "");

/**
 * Node-specific GLSL support library.
 *
 * Requires the shared periodic primitives listed in the implementation and in
 * `Development/LEGACY_TILEABLE_GPU_NOISE.md`. Returns a `vec3`-based GLSL string; use the
 * same BSL type translation as the existing texture material library when compiling for
 * material mode.
 */
const char *glsl_library();

/** GLSL `float` expression for Clouds grayscale (`stype != TEX_COLOR`). */
std::string clouds_scalar_expr(const EvalParams &params);

/** GLSL `vec3` expression for Clouds color (`stype == TEX_COLOR`). */
std::string clouds_color_expr(const EvalParams &params);

/** GLSL `float` expression for Distorted Noise. */
std::string distnoise_expr(const EvalParams &params);

/** GLSL `float` expression for Stucci. */
std::string stucci_expr(const EvalParams &params);

}  // namespace tex_periodic_noise
}  // namespace blender
