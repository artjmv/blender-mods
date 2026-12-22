/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU periodic ("Tileable") evaluation helpers for the legacy procedural texture
 * nodes Marble and Wood. See `node_texture_gpu_periodic_marble_wood.hh` for the API
 * contract and `Development/LEGACY_TILEABLE_GPU_MARBLE_WOOD_MAGIC.md` for integration
 * details.
 *
 * The wrappers mirror `periodic_marble` and `periodic_wood_int` in
 * `source/blender/render/intern/texture_periodic.cc`. All lattice hashing, wrapping and
 * waveform primitives come from `node_texture_periodic_glsl.hh` through the
 * `bl_ltp_*` interface; no shared math is duplicated here.
 */

#include "node_texture_gpu_periodic_marble_wood.hh"

#include <cstdio>
#include <string>

namespace blender::tex_periodic_marble_wood {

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
 * Node-specific wrappers only. The shared periodic math (fase, winding, ruido y ondas)
 * lives in `node_texture_periodic_glsl.hh` and is emitted before this library.
 */
static const char *kMarbleWoodGlslLib = R"GLSL(
/* --- Legacy Tileable Wood wrapper (mirror periodic_wood_int) ---
 * wt: 0 = Band, 1 = Ring, 2 = BandNoise, 3 = RingNoise.
 * wf: 0 = Sine, 1 = Saw, 2 = Triangle (invalid indices fall back to Sine).
 * Tileable phase uses wave_coeff(10) on wrapped X/Y; Ring variants use the periodic
 * radius squared ring_sq() so sqrt(ring_sq(x) + ring_sq(y) + z^2) is continuous across
 * the tile boundary instead of being a plain non-periodic radial distance. */
float bl_ltmw_wood_int(vec3 co,
                       float noisesize,
                       float turbul,
                       int wf,
                       int wt,
                       bool hard,
                       int basis,
                       bool tile_x,
                       bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  vec3 wrapped = bl_ltp_tile_wrap_xy(co, tile_x, tile_y);
  float cx = bl_ltp_wave_coeff(10.0, tile_x, period.x);
  float cy = bl_ltp_wave_coeff(10.0, tile_y, period.y);

  if (wt == 0) {
    return bl_ltp_wave(wf, cx * wrapped.x + cy * wrapped.y + 10.0 * co.z);
  }
  if (wt == 1) {
    float sq = bl_ltp_ring_sq(co.x, tile_x, period.x) +
               bl_ltp_ring_sq(co.y, tile_y, period.y) + co.z * co.z;
    return bl_ltp_wave(wf, sqrt(sq) * 20.0);
  }
  if (wt == 2) {
    float wi = turbul * bl_ltp_generic_noise(noisesize, co, hard, basis, period);
    return bl_ltp_wave(wf, cx * wrapped.x + cy * wrapped.y + 10.0 * co.z + wi);
  }
  if (wt == 3) {
    float sq = bl_ltp_ring_sq(co.x, tile_x, period.x) +
               bl_ltp_ring_sq(co.y, tile_y, period.y) + co.z * co.z;
    float wi = turbul * bl_ltp_generic_noise(noisesize, co, hard, basis, period);
    return bl_ltp_wave(wf, sqrt(sq) * 20.0 + wi);
  }
  /* CPU periodic_wood_int() returns the zero-initialized value for unknown subtypes. */
  return 0.0;
}

/* --- Legacy Tileable Marble wrapper (mirror periodic_marble) ---
 * mt: 0 = Soft, 1 = Sharp, 2 = Sharper.
 * wf: 0 = Sine, 1 = Saw, 2 = Triangle.
 * Only coordinates in the linear phase are wrapped; the turbulence samples the original
 * node-local coordinate with periodic lattice noise (period 2 on enabled X/Y axes). */
float bl_ltmw_marble_int(vec3 co,
                         float noisesize,
                         float turbul,
                         int wf,
                         int mt,
                         bool hard,
                         int basis,
                         int depth,
                         bool tile_x,
                         bool tile_y)
{
  vec3 period = bl_ltp_tile_period_xy(tile_x, tile_y);
  vec3 wrapped = bl_ltp_tile_wrap_xy(co, tile_x, tile_y);
  float cx = bl_ltp_wave_coeff(5.0, tile_x, period.x);
  float cy = bl_ltp_wave_coeff(5.0, tile_y, period.y);
  float n = cx * wrapped.x + cy * wrapped.y + 5.0 * co.z;
  float mi = n + turbul * bl_ltp_generic_turbulence(
                          noisesize, co, depth, hard, basis, period);
  /* CPU checks `mt >= TEX_SOFT` (TEX_SOFT == 0). */
  if (mt >= 0) {
    mi = bl_ltp_wave(wf, mi);
    if (mt == 1) {
      mi = sqrt(mi);
    }
    else if (mt == 2) {
      mi = sqrt(sqrt(mi));
    }
  }
  return mi;
}
)GLSL";

}  // namespace

bool node_supported(int tex_type)
{
  return tex_type == TEX_MARBLE || tex_type == TEX_WOOD;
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
                           const std::string &size_expr,
                           const std::string &turbulence_expr)
{
  EvalParams params;
  params.co = co_expr;
  params.size = size_expr.empty() ? glsl_float(tex.noisesize) : size_expr;
  params.turbulence = turbulence_expr.empty() ? glsl_float(tex.turbul) : turbulence_expr;
  params.waveform = int(tex.noisebasis2);
  params.subtype = int(tex.stype);
  params.basis = int(tex.noisebasis);
  params.depth = int(tex.noisedepth);
  params.hard = tex.noisetype != TEX_NOISESOFT;
  const bool tile_on = (tex.tile_flags & TEX_TILE_ON) != 0;
  params.tile_x = tile_on && (tex.tile_flags & TEX_TILE_X_OFF) == 0;
  params.tile_y = tile_on && (tex.tile_flags & TEX_TILE_Y_OFF) == 0;
  return params;
}

const char *glsl_library()
{
  return kMarbleWoodGlslLib;
}

std::string marble_scalar_expr(const EvalParams &params)
{
  return "bl_ltmw_marble_int(" + arg(params.co) + ", " + arg(params.size) + ", " +
         arg(params.turbulence) + ", " + std::to_string(params.waveform) + ", " +
         std::to_string(params.subtype) + ", " + glsl_bool(params.hard) + ", " +
         std::to_string(params.basis) + ", " + std::to_string(params.depth) + ", " +
         glsl_bool(params.tile_x) + ", " + glsl_bool(params.tile_y) + ")";
}

std::string wood_scalar_expr(const EvalParams &params)
{
  return "bl_ltmw_wood_int(" + arg(params.co) + ", " + arg(params.size) + ", " +
         arg(params.turbulence) + ", " + std::to_string(params.waveform) + ", " +
         std::to_string(params.subtype) + ", " + glsl_bool(params.hard) + ", " +
         std::to_string(params.basis) + ", " + glsl_bool(params.tile_x) + ", " +
         glsl_bool(params.tile_y) + ")";
}

}  // namespace blender::tex_periodic_marble_wood
