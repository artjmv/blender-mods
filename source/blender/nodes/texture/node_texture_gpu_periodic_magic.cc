/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * node Magic. See `node_texture_gpu_periodic_magic.hh` for the API contract and
 * `Development/LEGACY_TILEABLE_GPU_MARBLE_WOOD_MAGIC.md` for integration details.
 *
 * The wrappers mirror `periodic_magic` in
 * `source/blender/render/intern/texture_periodic.cc`. All phase snapping, wrapping and
 * periodic primitives come from `node_texture_periodic_glsl.hh` through the
 * `bl_ltp_*` interface; no shared math is duplicated here.
 */

#include "node_texture_gpu_periodic_magic.hh"

#include <cstdio>
#include <string>

namespace blender::tex_periodic_magic {

namespace {

std::string glsl_float(float value)
{
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", double(value));
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos)
  {
    s += ".0";
  }
  return s;
}

std::string glsl_bool(bool value)
{
  return value ? "true" : "false";
}

std::string arg(const std::string &expr)
{
  return "(" + expr + ")";
}

/**
 * Node-specific wrapper only. Shared periodic math lives in
 * `node_texture_periodic_glsl.hh` and is emitted before this library.
 *
 * Only the first sin/cos layer reads raw coordinates. Snapping its X/Y linear coefficients
 * to an integer number of cycles per period (`bl_ltp_wave_coeff(5.0, ...)`) and wrapping
 * X/Y on the enabled axes (`bl_ltp_tile_wrap_xy`) makes that layer exactly periodic; every
 * later layer is a pure trigonometric function of the previous layer values, so the nested
 * chain 0..9 is periodic as well. Z is never wrapped and keeps coefficient 5, as in the CPU.
 *
 * Nested layers replicate the legacy update order and signs, including the historical
 * overwrite of `y` in both layer 5 and layer 6 (`-cos(-x + y + z)` vs `-cos(-x + y + z)`).
 * `turb == 0` skips every division (no division by zero) and yields the neutral color
 * `(0.5, 0.5, 0.5)`, identical to the CPU. `depth <= 0` skips all layers; values above 9
 * stop after the layer 9 update. Each channel is independent (`0.5 - x`, `0.5 - y`,
 * `0.5 - z`), with no cross-channel normalization.
 */
static const char *kPeriodicMagicGlslLib = R"GLSL(
/* --- Legacy Tileable Magic wrapper (mirror periodic_magic) ---
 * depth: Tex.noisedepth (0..9 meaningful nested layers).
 * turbul: Tex.turbul (Turbulence input 0..200), divided by 5 as in the CPU. */
vec3 bl_ltmg_magic_rgb(vec3 co, int depth, float turbul, bool tile_x, bool tile_y)
{
  float turb = turbul / 5.0;
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  vec3 wrapped = bl_ltp_tile_wrap_xy(co, tile_x, tile_y);
  float cx = bl_ltp_wave_coeff(5.0, tile_x, period.x);
  float cy = bl_ltp_wave_coeff(5.0, tile_y, period.y);
  float cz = 5.0;

  float x = sin(cx * wrapped.x + cy * wrapped.y + cz * co.z);
  float y = cos(-cx * wrapped.x + cy * wrapped.y - cz * co.z);
  float z = -cos(-cx * wrapped.x - cy * wrapped.y + cz * co.z);

  int n = depth;
  if (n > 0) {
    x *= turb;
    y *= turb;
    z *= turb;
    y = -cos(x - y + z);
    y *= turb;
    if (n > 1) {
      x = cos(x - y - z);
      x *= turb;
      if (n > 2) {
        z = sin(-x - y - z);
        z *= turb;
        if (n > 3) {
          x = -cos(-x + y - z);
          x *= turb;
          if (n > 4) {
            y = -sin(-x + y + z);
            y *= turb;
            if (n > 5) {
              y = -cos(-x + y + z);
              y *= turb;
              if (n > 6) {
                x = cos(x + y + z);
                x *= turb;
                if (n > 7) {
                  z = sin(x + y - z);
                  z *= turb;
                  if (n > 8) {
                    x = -cos(-x - y + z);
                    x *= turb;
                    if (n > 9) {
                      y = -sin(x - y + z);
                      y *= turb;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  if (turb != 0.0) {
    turb *= 2.0;
    x /= turb;
    y /= turb;
    z /= turb;
  }
  return vec3(0.5 - x, 0.5 - y, 0.5 - z);
}

/* CPU periodic_magic sets tin = (r + g + b) / 3 before BRICONTRGB. */
float bl_ltmg_magic_tin(vec3 rgb)
{
  return (rgb.r + rgb.g + rgb.b) / 3.0;
}
)GLSL";

}  // namespace

bool node_supported(int tex_type)
{
  return tex_type == TEX_MAGIC;
}

bool node_has_active_tile_axis(int tex_type, int tile_flags)
{
  if (!node_supported(tex_type)) {
    return false;
  }
  if ((tile_flags & TEX_TILE_ON) == 0) {
    return false;
  }
  return (tile_flags & TEX_TILE_X_OFF) == 0 || (tile_flags & TEX_TILE_Y_OFF) == 0;
}

bool tex_uses_periodic_node(const Tex &tex)
{
  return node_has_active_tile_axis(int(tex.type), int(tex.tile_flags));
}

EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr,
                           const std::string &turbulence_expr)
{
  EvalParams params;
  params.co = co_expr;
  params.turbulence = turbulence_expr.empty() ? glsl_float(tex.turbul) : turbulence_expr;
  params.depth = int(tex.noisedepth);
  const bool tile_on = (tex.tile_flags & TEX_TILE_ON) != 0;
  params.tile_x = tile_on && (tex.tile_flags & TEX_TILE_X_OFF) == 0;
  params.tile_y = tile_on && (tex.tile_flags & TEX_TILE_Y_OFF) == 0;
  return params;
}

const char *glsl_library()
{
  return kPeriodicMagicGlslLib;
}

std::string magic_rgb_expr(const EvalParams &params)
{
  return "bl_ltmg_magic_rgb(" + arg(params.co) + ", " + std::to_string(params.depth) + ", " +
         arg(params.turbulence) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

std::string magic_tin_expr(const std::string &rgb_expr)
{
  return "bl_ltmg_magic_tin(" + arg(rgb_expr) + ")";
}

}  // namespace blender::tex_periodic_magic
