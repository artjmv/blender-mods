/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Node-specific GPU periodic (tileable) evaluation for the legacy procedural texture nodes
 * Clouds, Distorted Noise and Stucci. See `node_texture_gpu_periodic_noise.hh` for the
 * integration contract and `Development/LEGACY_TILEABLE_GPU_NOISE.md` for dependency details.
 */

#include <string>

#include "DNA_texture_types.h"

#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "node_texture_gpu_periodic_noise.hh"

namespace blender::tex_periodic_noise {

namespace {

std::string glsl_float(float value)
{
  char buf[64];
  SNPRINTF(buf, "%.9g", double(value));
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
 * Node-specific GLSL wrappers. The formulas mirror `periodic_clouds`, `periodic_distnoise`
 * and `periodic_stucci` in `render/intern/texture_periodic.cc`.
 *
 * Shared periodic math dependency (`node_texture_periodic_glsl.hh`):
 *
 *   vec3  bl_ltp_tile_period_xy(bool tile_x, bool tile_y);
 *   float bl_ltp_generic_noise(float noisesize,
 *                              vec3 p,
 *                              bool hard,
 *                              int basis,
 *                              vec3 period);
 *   float bl_ltp_generic_turbulence(float noisesize,
 *                                   vec3 p,
 *                                   int octaves,
 *                                   bool hard,
 *                                   int basis,
 *                                   vec3 period);
 *   float bl_ltp_mg_variable_lacunarity(vec3 p,
 *                                       float distortion,
 *                                       int nbas1,
 *                                       int nbas2,
 *                                       vec2 period);
 *
 * Their semantics are specified in `Development/LEGACY_TILEABLE_GPU_API.md`: periods are in
 * coordinate units of the evaluated point, zero disables an axis, generic noise/turbulence
 * divide by `noisesize` internally, and Musgrave/Distorted Noise receive a normalized point
 * with periods in the same normalized units. `bl_ltp_tile_period_xy` returns the Legacy
 * period `(2 or 0, 2 or 0, 0)` in procedural coordinate units.
 */
static const char *kPeriodicNoiseGlslLib = R"GLSL(
float bl_tex_clouds_periodic(vec3 co,
                             float noisesize,
                             int depth,
                             bool hard,
                             int basis,
                             bool tile_x,
                             bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  return bl_ltp_generic_turbulence(noisesize, co, depth, hard, basis, period);
}

vec3 bl_tex_clouds_color_periodic(vec3 co,
                                  float noisesize,
                                  int depth,
                                  bool hard,
                                  int basis,
                                  bool tile_x,
                                  bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  float tr = bl_ltp_generic_turbulence(noisesize, co, depth, hard, basis, period);
  /* CPU periodic_clouds swaps the R/G coordinates and therefore their periods. */
  float tg = bl_ltp_generic_turbulence(
      noisesize, vec3(co.y, co.x, co.z), depth, hard, basis,
      vec3(period.y, period.x, 0.0));
  /* Third channel samples (y, z, x): original X becomes the lattice Z axis. */
  float tb = bl_ltp_generic_turbulence(
      noisesize, vec3(co.y, co.z, co.x), depth, hard, basis,
      vec3(period.y, 0.0, period.x));
  return vec3(tr, tg, tb);
}

float bl_tex_stucci_periodic(vec3 co,
                             float noisesize,
                             float turbul,
                             int stype,
                             bool hard,
                             int basis,
                             bool tile_x,
                             bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  float b2 = bl_ltp_generic_noise(noisesize, co, hard, basis, period);
  float ofs = turbul / 200.0;
  if (stype != 0) {
    ofs *= (b2 * b2);
  }
  float tin = bl_ltp_generic_noise(
      noisesize, co + vec3(0.0, 0.0, ofs), hard, basis, period);
  if (stype == 2) {
    tin = 1.0 - tin;
  }
  return max(tin, 0.0);
}

float bl_tex_distnoise_periodic(vec3 co,
                                float noisesize,
                                float distortion,
                                int nbas1,
                                int nbas2,
                                bool tile_x,
                                bool tile_y)
{
  /* CPU periodic_distnoise normalizes the point by Size and passes periods in the same
   * normalized coordinate space (`2.0 / ns`). */
  float ns = (noisesize != 0.0) ? noisesize : 1.0;
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  vec2 periods = vec2((period.x > 0.0) ? (period.x / ns) : 0.0,
                      (period.y > 0.0) ? (period.y / ns) : 0.0);
  return bl_ltp_mg_variable_lacunarity(
      co / ns, distortion, nbas1, nbas2, periods);
}
)GLSL";

}  // namespace

bool node_supported(int tex_type)
{
  return ELEM(tex_type, TEX_CLOUDS, TEX_DISTNOISE, TEX_STUCCI);
}

bool node_has_active_tile_axis(int tex_type, int tile_flags)
{
  if (!node_supported(tex_type)) {
    return false;
  }
  if (!(tile_flags & TEX_TILE_ON)) {
    return false;
  }
  return !(tile_flags & TEX_TILE_X_OFF) || !(tile_flags & TEX_TILE_Y_OFF);
}

bool tex_uses_periodic_node(const Tex &tex)
{
  return node_has_active_tile_axis(int(tex.type), int(tex.tile_flags));
}

EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr,
                           const std::string &size_expr,
                           const std::string &turbulence_expr,
                           const std::string &distortion_expr)
{
  EvalParams params;
  params.co = co_expr;
  params.size = size_expr.empty() ? glsl_float(tex.noisesize) : size_expr;
  params.turbulence = turbulence_expr.empty() ? glsl_float(tex.turbul) : turbulence_expr;
  params.distortion = distortion_expr.empty() ? glsl_float(tex.dist_amount) : distortion_expr;
  params.hard = tex.noisetype != TEX_NOISESOFT;
  params.basis = int(tex.noisebasis);
  params.basis2 = int(tex.noisebasis2);
  params.stype = int(tex.stype);
  params.depth = int(tex.noisedepth);
  const bool tile_on = (tex.tile_flags & TEX_TILE_ON) != 0;
  params.tile_x = tile_on && !(tex.tile_flags & TEX_TILE_X_OFF);
  params.tile_y = tile_on && !(tex.tile_flags & TEX_TILE_Y_OFF);
  return params;
}

const char *glsl_library()
{
  return kPeriodicNoiseGlslLib;
}

std::string clouds_scalar_expr(const EvalParams &params)
{
  return "bl_tex_clouds_periodic(" + arg(params.co) + ", " + arg(params.size) + ", " +
         std::to_string(params.depth) + ", " + glsl_bool(params.hard) + ", " +
         std::to_string(params.basis) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

std::string clouds_color_expr(const EvalParams &params)
{
  return "bl_tex_clouds_color_periodic(" + arg(params.co) + ", " + arg(params.size) + ", " +
         std::to_string(params.depth) + ", " + glsl_bool(params.hard) + ", " +
         std::to_string(params.basis) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

std::string distnoise_expr(const EvalParams &params)
{
  return "bl_tex_distnoise_periodic(" + arg(params.co) + ", " + arg(params.size) + ", " +
         arg(params.distortion) + ", " + std::to_string(params.basis) + ", " +
         std::to_string(params.basis2) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

std::string stucci_expr(const EvalParams &params)
{
  return "bl_tex_stucci_periodic(" + arg(params.co) + ", " + arg(params.size) + ", " +
         arg(params.turbulence) + ", " + std::to_string(params.stype) + ", " +
         glsl_bool(params.hard) + ", " + std::to_string(params.basis) + ", " +
         glsl_bool(params.tile_x) + ", " + glsl_bool(params.tile_y) + ")";
}

}  // namespace blender::tex_periodic_noise
