/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation for the legacy Musgrave texture node.
 * Mirrors `periodic_musgrave` in `render/intern/texture_periodic.cc`.
 */

#include <string>

#include "DNA_texture_types.h"

#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "node_texture_gpu_periodic_musgrave.hh"

namespace blender::tex_periodic_musgrave {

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

void parse_tile_axes(const Tex &tex, bool *r_tile_x, bool *r_tile_y)
{
  bool tile_x = false;
  bool tile_y = false;
  if ((tex.tile_flags & TEX_TILE_ON) != 0) {
    tile_x = (tex.tile_flags & TEX_TILE_X_OFF) == 0;
    tile_y = (tex.tile_flags & TEX_TILE_Y_OFF) == 0;
  }
  *r_tile_x = tile_x;
  *r_tile_y = tile_y;
}

/**
 * Musgrave-specific GLSL wrapper. Shared math dependencies
 * (`node_texture_periodic_glsl.hh`):
 *
 *   vec3  bl_ltp_tile_period_xy(bool tile_x, bool tile_y);
 *   float bl_ltp_mg_multi_fractal(vec3 p, float H, float lacunarity, float octaves,
 *                                 int basis, vec2 period);
 *   float bl_ltp_mg_ridged_multi_fractal(vec3 p, float H, float lacunarity, float octaves,
 *                                       float offset, float gain, int basis, vec2 period);
 *   float bl_ltp_mg_hybrid_multi_fractal(vec3 p, float H, float lacunarity, float octaves,
 *                                       float offset, float gain, int basis, vec2 period);
 *   float bl_ltp_mg_fbm(vec3 p, float H, float lacunarity, float octaves,
 *                       int basis, vec2 period);
 *   float bl_ltp_mg_hetero_terrain(vec3 p, float H, float lacunarity, float octaves,
 *                                  float offset, int basis, vec2 period);
 */
static const char *kPeriodicMusgraveGlslLib = R"GLSL(
/* --- Legacy tileable Musgrave wrapper (AG3) --- */
float bl_lt3_musgrave(vec3 co,
                      float noisesize,
                      float H,
                      float lacunarity,
                      float octaves,
                      float outscale,
                      int stype,
                      float offset,
                      float gain,
                      int basis,
                      bool tile_x,
                      bool tile_y)
{
  /* CPU periodic reference uses `ns = noisesize ? noisesize : 1` and divides the sampled
   * coordinate by `ns`; the X/Y periods are expressed in the same normalized units. */
  float ns = (noisesize != 0.0) ? noisesize : 1.0;
  vec3 u = co / ns;
  vec3 tp = bl_ltp_tile_period_xy(tile_x, tile_y);
  vec2 periods = vec2(tp.x / ns, tp.y / ns);
  float value = 0.0;
  if (stype == 0) {
    value = bl_ltp_mg_multi_fractal(u, H, lacunarity, octaves, basis, periods);
  }
  else if (stype == 1) {
    value = bl_ltp_mg_ridged_multi_fractal(
        u, H, lacunarity, octaves, offset, gain, basis, periods);
  }
  else if (stype == 2) {
    value = bl_ltp_mg_hybrid_multi_fractal(
        u, H, lacunarity, octaves, offset, gain, basis, periods);
  }
  else if (stype == 3) {
    value = bl_ltp_mg_fbm(u, H, lacunarity, octaves, basis, periods);
  }
  else if (stype == 4) {
    value = bl_ltp_mg_hetero_terrain(u, H, lacunarity, octaves, offset, basis, periods);
  }
  return outscale * value;
}
)GLSL";

}  // namespace

bool node_supported(int tex_type)
{
  return tex_type == TEX_MUSGRAVE;
}

bool node_has_active_tile_axis(int tex_type, int tile_flags)
{
  if (!node_supported(tex_type) || (tile_flags & TEX_TILE_ON) == 0) {
    return false;
  }
  const bool tile_x = (tile_flags & TEX_TILE_X_OFF) == 0;
  const bool tile_y = (tile_flags & TEX_TILE_Y_OFF) == 0;
  return tile_x || tile_y;
}

bool tex_uses_periodic_node(const Tex &tex)
{
  bool tile_x = false;
  bool tile_y = false;
  parse_tile_axes(tex, &tile_x, &tile_y);
  return node_supported(int(tex.type)) && (tile_x || tile_y);
}

EvalParams params_from_tex(const Tex &tex,
                           const std::string &co_expr,
                           const std::string &h_expr,
                           const std::string &lacunarity_expr,
                           const std::string &octaves_expr,
                           const std::string &outscale_expr,
                           const std::string &noisesize_expr,
                           const std::string &offset_expr,
                           const std::string &gain_expr)
{
  EvalParams p;
  p.co = co_expr;
  bool tile_x = false;
  bool tile_y = false;
  parse_tile_axes(tex, &tile_x, &tile_y);
  p.tile_x = tile_x;
  p.tile_y = tile_y;
  p.noisesize = noisesize_expr.empty() ? glsl_float(tex.noisesize) : noisesize_expr;
  p.H = h_expr.empty() ? glsl_float(tex.mg_H) : h_expr;
  p.lacunarity = lacunarity_expr.empty() ? glsl_float(tex.mg_lacunarity) : lacunarity_expr;
  p.octaves = octaves_expr.empty() ? glsl_float(tex.mg_octaves) : octaves_expr;
  p.outscale = outscale_expr.empty() ? glsl_float(tex.ns_outscale) : outscale_expr;
  p.offset = offset_expr.empty() ? glsl_float(tex.mg_offset) : offset_expr;
  p.gain = gain_expr.empty() ? glsl_float(tex.mg_gain) : gain_expr;
  p.stype = int(tex.stype);
  p.basis = int(tex.noisebasis);
  return p;
}

std::string scalar_expr(const EvalParams &params)
{
  return "bl_lt3_musgrave(" + arg(params.co) + ", " + arg(params.noisesize) + ", " +
         arg(params.H) + ", " + arg(params.lacunarity) + ", " + arg(params.octaves) + ", " +
         arg(params.outscale) + ", " + std::to_string(params.stype) + ", " +
         arg(params.offset) + ", " + arg(params.gain) + ", " +
         std::to_string(params.basis) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

const char *glsl_library()
{
  return kPeriodicMusgraveGlslLib;
}

}  // namespace blender::tex_periodic_musgrave
