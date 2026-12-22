/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation for the legacy Voronoi texture node.
 * Mirrors `periodic_voronoi` in `render/intern/texture_periodic.cc` and
 * `BLI_noise_periodic_voronoi` in `blenlib/intern/noise_periodic.cc`.
 */

#include <string>

#include "DNA_texture_types.h"

#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "node_texture_gpu_periodic_voronoi.hh"

namespace blender::tex_periodic_voronoi {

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
 * Voronoi-specific GLSL wrapper. Shared math dependencies
 * (`node_texture_periodic_glsl.hh`):
 *
 *   vec3 bl_ltp_tile_period_xy(bool tile_x, bool tile_y);
 *   int  bl_ltp_snap_cell_period(float period, float scale);
 *   BlLtpVoronoi bl_ltp_voronoi(vec3 p, ivec3 cell_period, float me, int dtype);
 *
 * `bl_cell_v3(vec3)` is the legacy cell color hash from `kTexEvalGlslLib`.
 */
static const char *kPeriodicVoronoiGlslLib = R"GLSL(
/* --- Legacy tileable Voronoi wrapper (AG3) --- */
float bl_lt3_voronoi_tin(vec3 co,
                         vec4 w,
                         float ns_outscale,
                         float me,
                         int distm,
                         int coltype,
                         float noisesize,
                         bool tile_x,
                         bool tile_y,
                         out vec3 out_rgb)
{
  vec4 aw = abs(w);
  float sc = aw.x + aw.y + aw.z + aw.w;
  if (sc != 0.0) {
    sc = ns_outscale / sc;
  }
  float ns = (noisesize != 0.0) ? noisesize : 1.0;
  vec3 tp = bl_ltp_tile_period_xy(tile_x, tile_y);
  int nx = bl_ltp_snap_cell_period(tp.x, 1.0 / ns);
  int ny = bl_ltp_snap_cell_period(tp.y, 1.0 / ns);
  /* Tiled axis: snap the coordinate so the period spans an integer cell count.
   * Non-tiled axis: keep the legacy coordinate scaling (period 0 = no wrapping). */
  float ux = (tp.x > 0.0) ? (co.x * (float(nx) / tp.x)) : (co.x / ns);
  float uy = (tp.y > 0.0) ? (co.y * (float(ny) / tp.y)) : (co.y / ns);
  float uz = co.z / ns;
  BlLtpVoronoi v = bl_ltp_voronoi(vec3(ux, uy, uz), ivec3(nx, ny, 0), me, distm);
  float tin = sc * abs(dot(w, v.da));
  out_rgb = vec3(0.0);
  if (coltype >= 1 && coltype <= 3) {
    vec3 rgb = aw.x * bl_cell_v3(v.p0);
    rgb += aw.y * bl_cell_v3(v.p1);
    rgb += aw.z * bl_cell_v3(v.p2);
    rgb += aw.w * bl_cell_v3(v.p3);
    if (coltype == 2 || coltype == 3) {
      float t1 = (v.da.y - v.da.x) * 10.0;
      t1 = min(t1, 1.0);
      if (coltype == 3) {
        t1 *= tin;
      }
      else {
        t1 *= sc;
      }
      rgb *= t1;
    }
    else {
      rgb *= sc;
    }
    out_rgb = rgb;
  }
  return tin;
}
)GLSL";

}  // namespace

bool node_supported(int tex_type)
{
  return tex_type == TEX_VORONOI;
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
                           const std::string &w1_expr,
                           const std::string &w2_expr,
                           const std::string &w3_expr,
                           const std::string &w4_expr,
                           const std::string &outscale_expr,
                           const std::string &noisesize_expr)
{
  EvalParams p;
  p.co = co_expr;
  bool tile_x = false;
  bool tile_y = false;
  parse_tile_axes(tex, &tile_x, &tile_y);
  p.tile_x = tile_x;
  p.tile_y = tile_y;
  p.w1 = w1_expr.empty() ? glsl_float(tex.vn_w1) : w1_expr;
  p.w2 = w2_expr.empty() ? glsl_float(tex.vn_w2) : w2_expr;
  p.w3 = w3_expr.empty() ? glsl_float(tex.vn_w3) : w3_expr;
  p.w4 = w4_expr.empty() ? glsl_float(tex.vn_w4) : w4_expr;
  p.outscale = outscale_expr.empty() ? glsl_float(tex.ns_outscale) : outscale_expr;
  p.noisesize = noisesize_expr.empty() ? glsl_float(tex.noisesize) : noisesize_expr;
  p.mexp = tex.vn_mexp;
  p.distm = int(tex.vn_distm);
  p.coltype = int(tex.vn_coltype);
  return p;
}

EvalCode glsl_eval(const EvalParams &params)
{
  EvalCode code;
  code.has_color = (params.coltype >= TEX_COL1 && params.coltype <= TEX_COL3);
  const std::string w = "vec4(" + arg(params.w1) + ", " + arg(params.w2) + ", " +
                        arg(params.w3) + ", " + arg(params.w4) + ")";
  const std::string call = "bl_lt3_voronoi_tin(" + arg(params.co) + ", " + w + ", " +
                           arg(params.outscale) + ", " + glsl_float(params.mexp) + ", " +
                           std::to_string(params.distm) + ", " +
                           std::to_string(params.coltype) + ", " + arg(params.noisesize) +
                           ", " + glsl_bool(params.tile_x) + ", " +
                           glsl_bool(params.tile_y) + ", bl3_vrgb)";

  code.statements = "  vec3 bl3_vrgb = vec3(0.0);\n";
  code.statements += "  float bl3_vtin = " + call + ";\n";
  code.tin_expr = "bl3_vtin";
  code.rgb_expr = "bl3_vrgb";
  return code;
}

const char *glsl_library()
{
  return kPeriodicVoronoiGlslLib;
}

}  // namespace blender::tex_periodic_voronoi
