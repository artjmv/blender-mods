/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Native GPU evaluator for procedural Texture Node Trees.
 *
 * The node tree is lowered to a GLSL compute shader (one function per node output socket,
 * taking the procedural coordinates as argument). Editable parameters (unlinked socket values)
 * live in a storage buffer so parameter changes never require a shader recompile. The shader
 * writes straight-alpha RGBA32F results to image outputs. One persistent secondary GPU context
 * owns all compiled shaders and is serialized by a mutex, so evaluation is safe from both the
 * main thread and background jobs.
 */

#include "node_texture_gpu.hh"
#include "node_texture_profiler.hh"
#include "node_texture_gpu_integration.hh"
#include "node_texture_util.hh"

#include "node_texture_gpu_periodic_magic.hh"
#include "node_texture_gpu_periodic_marble_wood.hh"
#include "node_texture_gpu_periodic_musgrave.hh"
#include "node_texture_gpu_periodic_noise.hh"
#include "node_texture_gpu_periodic_voronoi.hh"
#include "node_texture_periodic_glsl.hh"
#include "node_texture_blur_math.hh"
#include "node_texture_dilate_erode_math.hh"
#include "node_texture_filter_math.hh"
#include "node_texture_flood_fill_math.hh"
#include "node_texture_warp_math.hh"
#include "node_texture_directional_warp_math.hh"
#include "node_texture_multi_directional_warp_math.hh"
#include "node_texture_slope_blur_math.hh"
#include "node_texture_non_uniform_blur_math.hh"
#include "node_texture_polygon_math.hh"
#include "node_texture_shape_math.hh"
#include "node_texture_shape_glsl.hh"
#include "node_texture_tile_sampler_math.hh"
#include "node_texture_scatter_math.hh"
#include "node_texture_curvature_math.hh"
#include "node_texture_normal_to_curvature_math.hh"
#include "node_texture_dirt_math.hh"
#include "node_texture_value_to_ao_math.hh"
#include "node_texture_normal_to_ao_math.hh"
#include "node_texture_normal_blend_math.hh"
#include "node_texture_normal_combine_math.hh"
#include "node_texture_normal_intensity_math.hh"
#include "node_texture_normal_format_convert_math.hh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DNA_customdata_types.h"
#include "DNA_material_types.h"
#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_base.hh"
#include "BLI_noise_c.hh"
#include "BLI_string.hh"
#include "BLI_threads.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "BKE_global.hh"
#include "BKE_node.hh"
#include "BKE_texture.h"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_texture_transform.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"

#include "BKE_image.hh"
#include "BKE_colorband.hh"
#include "BKE_colortools.hh"
#include "DNA_color_types.h"

#include "MEM_guardedalloc.h"

#include "GPU_compute.hh"
#include "GPU_init_exit.hh"
#include "GPU_context.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"

#include "gpu_shader_create_info.hh"

#include "gpu_material_library.hh"
#include "gpu_shader_dependency_private.hh"

#include "WM_api.hh"

namespace blender {

static void prof_node_key(const bNode *node, char *key, size_t key_size)
{
  BLI_snprintf(key, key_size, "node:%d", node != nullptr ? node->identifier : 0);
}

/* -------------------------------------------------------------------- */
/** \name Granular periodic GPU capability check
 * \{ */

/** True when one of the periodic GPU node modules has a complete implementation for the
 * active Tileable axes of \a tex. Used to keep the CPU fallback only for genuinely
 * unsupported legacy variants instead of blocking all Tileable nodes. */
static bool legacy_periodic_gpu_available(const Tex &tex)
{
  return tex_periodic_noise::tex_uses_periodic_node(tex) ||
         tex_periodic_voronoi::tex_uses_periodic_node(tex) ||
         tex_periodic_musgrave::tex_uses_periodic_node(tex) ||
         tex_periodic_marble_wood::tex_uses_periodic_node(tex) ||
         tex_periodic_magic::tex_uses_periodic_node(tex);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Parameter buffer layout
 * \{ */

/* Absolute float slots in the storage buffer. */
constexpr int TEX_GPU_SLOT_WIDTH = 0;
constexpr int TEX_GPU_SLOT_HEIGHT = 1;
constexpr int TEX_GPU_SLOT_ORIGIN_X = 2;
constexpr int TEX_GPU_SLOT_ORIGIN_Y = 3;
constexpr int TEX_GPU_SLOT_FULL_W = 4;
constexpr int TEX_GPU_SLOT_FULL_H = 5;
constexpr int TEX_GPU_SLOT_FRAME = 6;
constexpr int TEX_GPU_SLOT_Z = 7;
constexpr int TEX_GPU_SLOT_XMIN = 8;
constexpr int TEX_GPU_SLOT_XMAX = 9;
constexpr int TEX_GPU_SLOT_YMIN = 10;
constexpr int TEX_GPU_SLOT_YMAX = 11;
constexpr int TEX_GPU_SLOT_LUM_R = 12;
constexpr int TEX_GPU_SLOT_LUM_G = 13;
constexpr int TEX_GPU_SLOT_LUM_B = 14;

/* Classic noise lookup tables stored inside the parameter buffer. */
constexpr int TEX_GPU_HASH_BASE = 16;
constexpr int TEX_GPU_HASH_COUNT = 512;
constexpr int TEX_GPU_VECT_BASE = TEX_GPU_HASH_BASE + TEX_GPU_HASH_COUNT; /* 528 */
constexpr int TEX_GPU_VECT_COUNT = 768;
constexpr int TEX_GPU_PNT_BASE = TEX_GPU_VECT_BASE + TEX_GPU_VECT_COUNT; /* 1296 */
constexpr int TEX_GPU_PNT_COUNT = 768;
constexpr int TEX_GPU_PERLIN_UB_BASE = TEX_GPU_PNT_BASE + TEX_GPU_PNT_COUNT; /* 2064 */
constexpr int TEX_GPU_PERLIN_UB_COUNT = 514;
constexpr int TEX_GPU_PERLIN_V3_BASE = TEX_GPU_PERLIN_UB_BASE + TEX_GPU_PERLIN_UB_COUNT; /* 2578 */
constexpr int TEX_GPU_PERLIN_V3_COUNT = 514 * 3;
/* First slot for compiled program parameters. */
constexpr int TEX_GPU_PARAM_BASE = TEX_GPU_PERLIN_V3_BASE + TEX_GPU_PERLIN_V3_COUNT; /* 4120 */

/* Maximum number of Image Texture nodes compiled into one GPU program. */
constexpr int TEX_GPU_MAX_IMAGES = 8;

/* PBR07 Normal to Height: metadata appended to the program parameter buffer after the
 * node input slots. Level and band dimensions are stored as floats for shader lookup. */
constexpr int TEX_N2H_LEVELS = 0;
constexpr int TEX_N2H_TILE = 1;
constexpr int TEX_N2H_OMEGA = 2;
constexpr int TEX_N2H_NORMALIZE = 3;
constexpr int TEX_N2H_DIRECTX = 4;
constexpr int TEX_N2H_LEVEL_DIM = 8;
constexpr int TEX_N2H_MAX_LEVELS = 28;
constexpr int TEX_N2H_BAND_DIM = 64;
constexpr int TEX_N2H_BAND_COUNT = 4;
constexpr int TEX_N2H_PARAM_COUNT = 80;

/** \} */

/* -------------------------------------------------------------------- */
/** \name Value types
 * \{ */

enum class VType : uint8_t { Float, Vector, Color };

static bool vtype_from_socket(const eNodeSocketDatatype type, VType &r_type)
{
  switch (type) {
    case SOCK_FLOAT:
    case SOCK_INT:
    case SOCK_BOOLEAN:
    case SOCK_MENU:
      r_type = VType::Float;
      return true;
    case SOCK_VECTOR:
      r_type = VType::Vector;
      return true;
    case SOCK_RGBA:
      r_type = VType::Color;
      return true;
    default:
      return false;
  }
}

static const char *glsl_type_name(VType t)
{
  switch (t) {
    case VType::Float:
      return "float";
    case VType::Vector:
      return "vec3";
    case VType::Color:
      return "vec4";
  }
  return "float";
}

static int vtype_components(VType t)
{
  switch (t) {
    case VType::Float:
      return 1;
    case VType::Vector:
      return 3;
    case VType::Color:
      return 4;
  }
  return 1;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GLSL helper library
 * \{ */

static const char *kTexEvalGlslLib =
    R"GLSL(
/* --- Math helpers (BLI semantics) --- */
float bl_lerp(float t, float a, float b) { return a + t * (b - a); }

float bl_compatible_sign(float f)
{
  if (f > 0.0) { return 1.0; }
  if (f < 0.0) { return -1.0; }
  return 0.0;
}

float bl_wrapf(float value, float max_v, float min_v)
{
  float range = max_v - min_v;
  return (range != 0.0) ? value - (range * floor((value - min_v) / range)) : min_v;
}

float bl_pingpongf(float value, float scale)
{
  if (scale == 0.0) { return 0.0; }
  return abs(fract((value - scale) / (scale * 2.0)) * scale * 2.0 - scale);
}

float bl_smoothminf(float a, float b, float c)
{
  if (c != 0.0) {
    float h = max(c - abs(a - b), 0.0) / c;
    return min(a, b) - h * h * h * c * (1.0 / 6.0);
  }
  return min(a, b);
}

/* --- Color conversions (BLI_math_color semantics) --- */
vec3 bl_hsv_to_rgb(float h, float s, float v)
{
  float nr = abs(h * 6.0 - 3.0) - 1.0;
  float ng = 2.0 - abs(h * 6.0 - 2.0);
  float nb = 2.0 - abs(h * 6.0 - 4.0);
  nr = clamp(nr, 0.0, 1.0);
  ng = clamp(ng, 0.0, 1.0);
  nb = clamp(nb, 0.0, 1.0);
  return vec3(((nr - 1.0) * s + 1.0) * v,
              ((ng - 1.0) * s + 1.0) * v,
              ((nb - 1.0) * s + 1.0) * v);
}

vec3 bl_hsl_to_rgb(float h, float s, float l)
{
  float nr = abs(h * 6.0 - 3.0) - 1.0;
  float ng = 2.0 - abs(h * 6.0 - 2.0);
  float nb = 2.0 - abs(h * 6.0 - 4.0);
  nr = clamp(nr, 0.0, 1.0);
  ng = clamp(ng, 0.0, 1.0);
  nb = clamp(nb, 0.0, 1.0);
  float chroma = (1.0 - abs(2.0 * l - 1.0)) * s;
  return vec3((nr - 0.5) * chroma + l, (ng - 0.5) * chroma + l, (nb - 0.5) * chroma + l);
}

vec3 bl_rgb_to_hsv(float r, float g, float b)
{
  float k = 0.0;
  if (g < b) {
    float t = g;
    g = b;
    b = t;
    k = -1.0;
  }
  float min_gb = b;
  if (r < g) {
    float t2 = r;
    r = g;
    g = t2;
    k = -2.0 / 6.0 - k;
    min_gb = min(g, b);
  }
  float chroma = r - min_gb;
  return vec3(abs(k + (g - b) / (6.0 * chroma + 1e-20)),
              chroma / (r + 1e-20),
              r);
}

vec3 bl_rgb_to_hsl(float r, float g, float b)
{
  float cmax = max(r, max(g, b));
  float cmin = min(r, min(g, b));
  float l = min(1.0, (cmax + cmin) / 2.0);
  float h = 0.0;
  float s = 0.0;
  if (cmax != cmin) {
    float d = cmax - cmin;
    s = (l > 0.5) ? d / (2.0 - cmax - cmin) : d / (cmax + cmin);
    if (cmax == r) {
      h = (g - b) / d + ((g < b) ? 6.0 : 0.0);
    }
    else if (cmax == g) {
      h = (b - r) / d + 2.0;
    }
    else {
      h = (r - g) / d + 4.0;
    }
  }
  h /= 6.0;
  return vec3(h, s, l);
}

float bl_dodge_ch(float cr, float colr, float fac)
{
  if (cr == 0.0) { return cr; }
  float tmp = 1.0 - fac * colr;
  if (tmp <= 0.0) { return 1.0; }
  tmp = cr / tmp;
  if (tmp > 1.0) { return 1.0; }
  return tmp;
}

float bl_burn_ch(float cr, float colr, float fac, float facm)
{
  float tmp = facm + fac * colr;
  if (tmp <= 0.0) { return 0.0; }
  tmp = 1.0 - (1.0 - cr) / tmp;
  if (tmp < 0.0) { return 0.0; }
  if (tmp > 1.0) { return 1.0; }
  return tmp;
}

float bl_vivid_ch(float cr, float cb)
{
  if (cb <= 0.5) {
    float b = 2.0 * cb;
    if (b >= 1.0) { return 0.0; }
    return clamp(1.0 - (1.0 - cr) / b, 0.0, 1.0);
  }
  float b = 2.0 * (cb - 0.5);
  if (b >= 1.0) { return 1.0; }
  return clamp(cr / (1.0 - b), 0.0, 1.0);
}

vec4 bl_ramp_blend(int type, vec4 c, float fac, vec4 col)
{
  float facm = 1.0 - fac;
  if (type == 0) {
    return facm * c + fac * col;
  }
  if (type == 1) {
    c.rgb += fac * col.rgb;
  }
  else if (type == 2) {
    c.rgb *= (facm + fac * col.rgb);
  }
  else if (type == 3) {
    c.rgb -= fac * col.rgb;
  }
  else if (type == 4) {
    c.rgb = 1.0 - (facm + fac * (1.0 - col.rgb)) * (1.0 - c.rgb);
  }
  else if (type == 5) {
    if (col.r != 0.0) { c.r = facm * c.r + fac * c.r / col.r; }
    if (col.g != 0.0) { c.g = facm * c.g + fac * c.g / col.g; }
    if (col.b != 0.0) { c.b = facm * c.b + fac * c.b / col.b; }
  }
  else if (type == 6) {
    c.rgb = facm * c.rgb + fac * abs(c.rgb - col.rgb);
  }
  else if (type == 7) {
    c.rgb = min(c.rgb, col.rgb) * fac + c.rgb * facm;
  }
  else if (type == 8) {
    c.rgb = max(c.rgb, col.rgb) * fac + c.rgb * facm;
  }
  else if (type == 9) {
    if (c.r < 0.5) { c.r *= (facm + 2.0 * fac * col.r); }
    else { c.r = 1.0 - (facm + 2.0 * fac * (1.0 - col.r)) * (1.0 - c.r); }
    if (c.g < 0.5) { c.g *= (facm + 2.0 * fac * col.g); }
    else { c.g = 1.0 - (facm + 2.0 * fac * (1.0 - col.g)) * (1.0 - c.g); }
    if (c.b < 0.5) { c.b *= (facm + 2.0 * fac * col.b); }
    else { c.b = 1.0 - (facm + 2.0 * fac * (1.0 - col.b)) * (1.0 - c.b); }
  }
  else if (type == 10) {
    c.r = bl_dodge_ch(c.r, col.r, fac);
    c.g = bl_dodge_ch(c.g, col.g, fac);
    c.b = bl_dodge_ch(c.b, col.b, fac);
  }
  else if (type == 11) {
    c.r = bl_burn_ch(c.r, col.r, fac, facm);
    c.g = bl_burn_ch(c.g, col.g, fac, facm);
    c.b = bl_burn_ch(c.b, col.b, fac, facm);
  }
  else if (type == 12) {
    vec3 colhsv = bl_rgb_to_hsv(col.r, col.g, col.b);
    if (colhsv.y != 0.0) {
      vec3 chsv = bl_rgb_to_hsv(c.r, c.g, c.b);
      vec3 tm = bl_hsv_to_rgb(colhsv.x, chsv.y, chsv.z);
      c.rgb = facm * c.rgb + fac * tm;
    }
  }
  else if (type == 13) {
    vec3 chsv = bl_rgb_to_hsv(c.r, c.g, c.b);
    if (chsv.y != 0.0) {
      vec3 colhsv = bl_rgb_to_hsv(col.r, col.g, col.b);
      c.rgb = bl_hsv_to_rgb(chsv.x, facm * chsv.y + fac * colhsv.y, chsv.z);
    }
  }
  else if (type == 14) {
    vec3 chsv = bl_rgb_to_hsv(c.r, c.g, c.b);
    vec3 colhsv = bl_rgb_to_hsv(col.r, col.g, col.b);
    c.rgb = bl_hsv_to_rgb(chsv.x, chsv.y, facm * chsv.z + fac * colhsv.z);
  }
  else if (type == 15) {
    vec3 colhsv = bl_rgb_to_hsv(col.r, col.g, col.b);
    if (colhsv.y != 0.0) {
      vec3 chsv = bl_rgb_to_hsv(c.r, c.g, c.b);
      vec3 tm = bl_hsv_to_rgb(colhsv.x, colhsv.y, chsv.z);
      c.rgb = facm * c.rgb + fac * tm;
    }
  }
  else if (type == 16) {
    vec3 scr = 1.0 - (1.0 - col.rgb) * (1.0 - c.rgb);
    c.rgb = facm * c.rgb + fac * (((1.0 - c.rgb) * col.rgb * c.rgb) + (c.rgb * scr));
  }
  else if (type == 17) {
    c.r = c.r + fac * ((col.r > 0.5) ? (2.0 * (col.r - 0.5)) : (2.0 * col.r - 1.0));
    c.g = c.g + fac * ((col.g > 0.5) ? (2.0 * (col.g - 0.5)) : (2.0 * col.g - 1.0));
    c.b = c.b + fac * ((col.b > 0.5) ? (2.0 * (col.b - 0.5)) : (2.0 * col.b - 1.0));
  }
  else if (type == 18) {
    c.rgb = max(facm * c.rgb + fac * (c.rgb + col.rgb - 2.0 * c.rgb * col.rgb), vec3(0.0));
  }
  else if (type == 19) {
    c.rgb = facm * c.rgb + fac * clamp(c.rgb + col.rgb - 1.0, 0.0, 1.0);
  }
  else if (type == 20) {
    vec3 vivid;
    vivid.r = bl_vivid_ch(c.r, col.r);
    vivid.g = bl_vivid_ch(c.g, col.g);
    vivid.b = bl_vivid_ch(c.b, col.b);
    c.rgb = facm * c.rgb + fac * vivid;
  }
  else if (type == 21) {
    vec3 blended = mix(max(c.rgb, 2.0 * (col.rgb - 0.5)),
                       min(c.rgb, 2.0 * col.rgb),
                       lessThanEqual(col.rgb, vec3(0.5)));
    c.rgb = facm * c.rgb + fac * blended;
  }
  else if (type == 22) {
    vec3 vivid;
    vivid.r = bl_vivid_ch(c.r, col.r);
    vivid.g = bl_vivid_ch(c.g, col.g);
    vivid.b = bl_vivid_ch(c.b, col.b);
    c.rgb = facm * c.rgb + fac * step(0.5, vivid);
  }
  else if (type == 23) {
    vec3 blended = mix(1.0 - (1.0 - c.rgb) * (1.0 - 2.0 * (col.rgb - 0.5)),
                       c.rgb * (2.0 * col.rgb),
                       lessThanEqual(col.rgb, vec3(0.5)));
    c.rgb = facm * c.rgb + fac * blended;
  }
  else if (type == 24) {
    c.rgb = facm * c.rgb + fac * clamp(c.rgb + col.rgb - 0.5, 0.0, 1.0);
  }
  return c;
}

/* --- Classic noise (BLI_noise_c semantics) --- */
#ifdef TEX_MATERIAL_MODE
float bl_table_hash(int i) { return bl_hash_tbl[i]; }
float bl_table_vect(int i) { return bl_vect_tbl[i % 768]; }
float bl_table_pnt(int i) { return bl_pnt_tbl[i % 768]; }
float bl_table_pub(int i) { return bl_pub_tbl[i]; }
float bl_table_pv3(int i) { return bl_pv3_tbl[i % 1542]; }
#else
float bl_table_hash(int i) { return params[16 + (i & 511)]; }
float bl_table_vect(int i) { return params[528 + (i % 768)]; }
float bl_table_pnt(int i) { return params[1296 + (i % 768)]; }
float bl_table_pub(int i) { return params[2064 + (i & 511)]; }
float bl_table_pv3(int i) { return params[2578 + (i % 1542)]; }
#endif

float bl_hash(int i) { return bl_table_hash(i & 511); }

vec3 bl_hash_vect(int i)
{
  int b = 3 * i;
  return vec3(bl_table_vect(b), bl_table_vect(b + 1), bl_table_vect(b + 2));
}

vec3 bl_hash_pnt(int i)
{
  int b = 3 * i;
  return vec3(bl_table_pnt(b), bl_table_pnt(b + 1), bl_table_pnt(b + 2));
}

vec3 bl_hash_pnt_at(int x, int y, int z)
{
  int h1 = int(bl_hash(z & 255));
  int h2 = int(bl_hash((h1 + y) & 255));
  int h3 = int(bl_hash((h2 + x) & 255));
  return bl_hash_pnt(h3);
}

vec3 bl_luminance()
{
#ifdef TEX_MATERIAL_MODE
  return vec3(BL_MAT_LUM_R, BL_MAT_LUM_G, BL_MAT_LUM_B);
#else
  return vec3(params[12], params[13], params[14]);
#endif
}

float bl_frame()
{
#ifdef TEX_MATERIAL_MODE
  return 1.0;
#else
  return params[6];
#endif
}

float bl_noise_blender(vec3 p)
{
  vec3 fl = floor(p);
  vec3 o = p - fl;
  ivec3 i = ivec3(int(fl.x), int(fl.y), int(fl.z));
  vec3 j = o - vec3(1.0);

  float cn1 = o.x * o.x;
  float cn2 = o.y * o.y;
  float cn3 = o.z * o.z;
  float cn4 = j.x * j.x;
  float cn5 = j.y * j.y;
  float cn6 = j.z * j.z;

  cn1 = 1.0 - 3.0 * cn1 + 2.0 * cn1 * o.x;
  cn2 = 1.0 - 3.0 * cn2 + 2.0 * cn2 * o.y;
  cn3 = 1.0 - 3.0 * cn3 + 2.0 * cn3 * o.z;
  cn4 = 1.0 - 3.0 * cn4 - 2.0 * cn4 * j.x;
  cn5 = 1.0 - 3.0 * cn5 - 2.0 * cn5 * j.y;
  cn6 = 1.0 - 3.0 * cn6 - 2.0 * cn6 * j.z;

  int ix = i.x & 255;
  int iy = i.y & 255;
  int iz = i.z & 255;
  int ix1 = (i.x + 1) & 255;
  int iy1 = (i.y + 1) & 255;

  int h_ix = int(bl_hash(ix));
  int b00 = int(bl_hash(h_ix + iy));
  int b10 = int(bl_hash(int(bl_hash(ix1)) + iy));
  int b01 = int(bl_hash(h_ix + iy1));
  int b11 = int(bl_hash(int(bl_hash(ix1)) + iy1));

  int b20 = iz;
  int b21 = (i.z + 1) & 255;

  float n = 0.5;
  vec3 h;
  h = bl_hash_vect(int(bl_hash(b20 + b00)));
  n += (cn1 * cn2 * cn3) * (h.x * o.x + h.y * o.y + h.z * o.z);
  h = bl_hash_vect(int(bl_hash(b21 + b00)));
  n += (cn1 * cn2 * cn6) * (h.x * o.x + h.y * o.y + h.z * j.z);
  h = bl_hash_vect(int(bl_hash(b20 + b01)));
  n += (cn1 * cn5 * cn3) * (h.x * o.x + h.y * j.y + h.z * o.z);
  h = bl_hash_vect(int(bl_hash(b21 + b01)));
  n += (cn1 * cn5 * cn6) * (h.x * o.x + h.y * j.y + h.z * j.z);
  h = bl_hash_vect(int(bl_hash(b20 + b10)));
  n += (cn4 * cn2 * cn3) * (h.x * j.x + h.y * o.y + h.z * o.z);
  h = bl_hash_vect(int(bl_hash(b21 + b10)));
  n += (cn4 * cn2 * cn6) * (h.x * j.x + h.y * o.y + h.z * j.z);
  h = bl_hash_vect(int(bl_hash(b20 + b11)));
  n += (cn4 * cn5 * cn3) * (h.x * j.x + h.y * j.y + h.z * o.z);
  h = bl_hash_vect(int(bl_hash(b21 + b11)));
  n += (cn4 * cn5 * cn6) * (h.x * j.x + h.y * j.y + h.z * j.z);

  if (n < 0.0) { n = 0.0; }
  else if (n > 1.0) { n = 1.0; }
  return n;
}

float bl_np_fade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

float bl_np_grad(int hash_val, float x, float y, float z)
{
  int h = hash_val & 15;
  float u = (h < 8) ? x : y;
  float v = (h < 4) ? y : ((h == 12 || h == 14) ? x : z);
  return (((h & 1) == 0) ? u : -u) + (((h & 2) == 0) ? v : -v);
}

float bl_new_perlin(vec3 p)
{
  vec3 q = floor(p);
  float x = p.x - q.x;
  float y = p.y - q.y;
  float z = p.z - q.z;
  float u = bl_np_fade(x);
  float v = bl_np_fade(y);
  float w = bl_np_fade(z);
  int X = int(q.x) & 255;
  int Y = int(q.y) & 255;
  int Z = int(q.z) & 255;

  int A = int(bl_hash(X)) + Y;
  int AA = int(bl_hash(A)) + Z;
  int AB = int(bl_hash(A + 1)) + Z;
  int B = int(bl_hash(X + 1)) + Y;
  int BA = int(bl_hash(B)) + Z;
  int BB = int(bl_hash(B + 1)) + Z;

  return bl_lerp(w, bl_lerp(v, bl_lerp(u, bl_np_grad(int(bl_hash(AA)), x, y, z),
                                          bl_np_grad(int(bl_hash(BA)), x - 1.0, y, z)),
                                  bl_lerp(u, bl_np_grad(int(bl_hash(AB)), x, y - 1.0, z),
                                          bl_np_grad(int(bl_hash(BB)), x - 1.0, y - 1.0, z))),
                       bl_lerp(v, bl_lerp(u, bl_np_grad(int(bl_hash(AA + 1)), x, y, z - 1.0),
                                          bl_np_grad(int(bl_hash(BA + 1)), x - 1.0, y, z - 1.0)),
                                  bl_lerp(u, bl_np_grad(int(bl_hash(AB + 1)), x, y - 1.0, z - 1.0),
                                          bl_np_grad(int(bl_hash(BB + 1)), x - 1.0, y - 1.0, z - 1.0))));
}

/* Original Perlin ("std perlin") using the classic permutation/vector tables. */
float bl_org_perlin(vec3 p)
{
  float tx = p.x + 10000.0;
  float ty = p.y + 10000.0;
  float tz = p.z + 10000.0;
  int bx0 = int(tx) & 255;
  int by0 = int(ty) & 255;
  int bz0 = int(tz) & 255;
  int bx1 = (bx0 + 1) & 255;
  int by1 = (by0 + 1) & 255;
  int bz1 = (bz0 + 1) & 255;
  float rx0 = tx - floor(tx);
  float ry0 = ty - floor(ty);
  float rz0 = tz - floor(tz);
  float rx1 = rx0 - 1.0;
  float ry1 = ry0 - 1.0;
  float rz1 = rz0 - 1.0;

  int i = int(bl_table_pub(bx0));
  int j = int(bl_table_pub(bx1));
  int b00 = int(bl_table_pub((i + by0) & 511));
  int b10 = int(bl_table_pub((j + by0) & 511));
  int b01 = int(bl_table_pub((i + by1) & 511));
  int b11 = int(bl_table_pub((j + by1) & 511));

  float sx = rx0 * rx0 * (3.0 - 2.0 * rx0);
  float sy = ry0 * ry0 * (3.0 - 2.0 * ry0);
  float sz = rz0 * rz0 * (3.0 - 2.0 * rz0);

  vec3 q;
)GLSL"
    R"GLSL(  float u, v, a, b, c, d;
  q = vec3(bl_table_pv3(3 * b00), bl_table_pv3(3 * b00 + 1), bl_table_pv3(3 * b00 + 2));
  u = dot(vec3(rx0, ry0, rz0), q);
  q = vec3(bl_table_pv3(3 * b10), bl_table_pv3(3 * b10 + 1), bl_table_pv3(3 * b10 + 2));
  v = dot(vec3(rx1, ry0, rz0), q);
  a = bl_lerp(sx, u, v);

  q = vec3(bl_table_pv3(3 * b01), bl_table_pv3(3 * b01 + 1), bl_table_pv3(3 * b01 + 2));
  u = dot(vec3(rx0, ry1, rz0), q);
  q = vec3(bl_table_pv3(3 * b11), bl_table_pv3(3 * b11 + 1), bl_table_pv3(3 * b11 + 2));
  v = dot(vec3(rx1, ry1, rz0), q);
  b = bl_lerp(sx, u, v);
  c = bl_lerp(sy, a, b);

  q = vec3(bl_table_pv3(3 * b00), bl_table_pv3(3 * b00 + 1), bl_table_pv3(3 * b00 + 2));
  u = dot(vec3(rx0, ry0, rz1), q);
  q = vec3(bl_table_pv3(3 * b10), bl_table_pv3(3 * b10 + 1), bl_table_pv3(3 * b10 + 2));
  v = dot(vec3(rx1, ry0, rz1), q);
  a = bl_lerp(sx, u, v);

  q = vec3(bl_table_pv3(3 * b01), bl_table_pv3(3 * b01 + 1), bl_table_pv3(3 * b01 + 2));
  u = dot(vec3(rx0, ry1, rz1), q);
  q = vec3(bl_table_pv3(3 * b11), bl_table_pv3(3 * b11 + 1), bl_table_pv3(3 * b11 + 2));
  v = dot(vec3(rx1, ry1, rz1), q);
  b = bl_lerp(sx, u, v);
  d = bl_lerp(sy, a, b);

  return 1.5 * bl_lerp(sz, c, d);
}

float bl_cell_noise_u(vec3 p)
{
  float x = (p.x + 0.000001) * 1.00001;
  float y = (p.y + 0.000001) * 1.00001;
  float z = (p.z + 0.000001) * 1.00001;
  int xi = int(floor(x));
  int yi = int(floor(y));
  int zi = int(floor(z));
  uint n = uint(xi) + uint(yi) * 1301u + uint(zi) * 314159u;
  n ^= (n << 13u);
  n = n * (n * n * 15731u + 789221u) + 1376312589u;
  return float(n) / 4294967296.0;
}

vec3 bl_cell_v3(vec3 p)
{
  float x = (p.x + 0.000001) * 1.00001;
  float y = (p.y + 0.000001) * 1.00001;
  float z = (p.z + 0.000001) * 1.00001;
  int xi = int(floor(x));
  int yi = int(floor(y));
  int zi = int(floor(z));
  return bl_hash_pnt_at(xi, yi, zi);
}

float bl_vdist(float x, float y, float z, float e, int dtype)
{
  if (dtype == 1) { return x * x + y * y + z * z; }
  if (dtype == 2) { return abs(x) + abs(y) + abs(z); }
  if (dtype == 3) { return max(abs(x), max(abs(y), abs(z))); }
  if (dtype == 4) { float d = sqrt(abs(x)) + sqrt(abs(y)) + sqrt(abs(z)); return d * d; }
  if (dtype == 5) { float x2 = x * x, y2 = y * y, z2 = z * z; return sqrt(sqrt(x2 * x2 + y2 * y2 + z2 * z2)); }
  if (dtype == 6) { return pow(pow(abs(x), e) + pow(abs(y), e) + pow(abs(z), e), 1.0 / e); }
  return sqrt(x * x + y * y + z * z);
}

struct BLVoronoi {
  vec4 da;
  vec3 p0;
  vec3 p1;
  vec3 p2;
  vec3 p3;
};

BLVoronoi bl_voronoi(float x, float y, float z, float me, int dtype)
{
  BLVoronoi res;
  float da0 = 1e10, da1 = 1e10, da2 = 1e10, da3 = 1e10;
  vec3 p0 = vec3(0.0), p1 = vec3(0.0), p2 = vec3(0.0), p3 = vec3(0.0);
  int xi = int(floor(x));
  int yi = int(floor(y));
  int zi = int(floor(z));
  for (int xx = xi - 1; xx <= xi + 1; xx++) {
    for (int yy = yi - 1; yy <= yi + 1; yy++) {
      for (int zz = zi - 1; zz <= zi + 1; zz++) {
        vec3 p = bl_hash_pnt_at(xx, yy, zz);
        float xd = x - (p.x + float(xx));
        float yd = y - (p.y + float(yy));
        float zd = z - (p.z + float(zz));
        float d = bl_vdist(xd, yd, zd, me, dtype);
        vec3 pp = p + vec3(float(xx), float(yy), float(zz));
        if (d < da0) { da3 = da2; da2 = da1; da1 = da0; da0 = d; p3 = p2; p2 = p1; p1 = p0; p0 = pp; }
        else if (d < da1) { da3 = da2; da2 = da1; da1 = d; p3 = p2; p2 = p1; p1 = pp; }
        else if (d < da2) { da3 = da2; da2 = d; p3 = p2; p2 = pp; }
        else if (d < da3) { da3 = d; p3 = pp; }
      }
    }
  }
  res.da = vec4(da0, da1, da2, da3);
  res.p0 = p0;
  res.p1 = p1;
  res.p2 = p2;
  res.p3 = p3;
  return res;
}

float bl_voronoi_unsigned(vec3 p, int basis)
{
  BLVoronoi v = bl_voronoi(p.x, p.y, p.z, 1.0, 0);
  if (basis == 3) { return v.da.x; }
  if (basis == 4) { return v.da.y; }
  if (basis == 5) { return v.da.z; }
  if (basis == 6) { return v.da.w; }
  if (basis == 7) { return v.da.y - v.da.x; }
  float t = 10.0 * (v.da.y - v.da.x);
  return min(t, 1.0);
}

float bl_noise_basis_unsigned(vec3 p, int basis)
{
  if (basis == 0) { return bl_noise_blender(p); }
  if (basis == 1) { return 0.5 + 0.5 * bl_org_perlin(p); }
  if (basis == 2) { return 0.5 + 0.5 * bl_new_perlin(p); }
  if (basis >= 3 && basis <= 8) { return bl_voronoi_unsigned(p, basis); }
  return bl_cell_noise_u(p);
}

float bl_noise_basis_signed(vec3 p, int basis)
{
  if (basis == 0) { return 2.0 * bl_noise_blender(p) - 1.0; }
  if (basis == 1) { return bl_org_perlin(p); }
  if (basis == 2) { return bl_new_perlin(p); }
  if (basis >= 3 && basis <= 8) {
    BLVoronoi v = bl_voronoi(p.x, p.y, p.z, 1.0, 0);
    if (basis == 3) { return 2.0 * v.da.x - 1.0; }
    if (basis == 4) { return 2.0 * v.da.y - 1.0; }
    if (basis == 5) { return 2.0 * v.da.z - 1.0; }
    if (basis == 6) { return 2.0 * v.da.w - 1.0; }
    if (basis == 7) { return 2.0 * (v.da.y - v.da.x) - 1.0; }
    float t = 10.0 * (v.da.y - v.da.x);
    if (t > 1.0) { return 1.0; }
    return 2.0 * t - 1.0;
  }
  return 2.0 * bl_cell_noise_u(p) - 1.0;
}

float bl_generic_noise(float noisesize, vec3 p, bool hard, int basis)
{
  if (basis == 0) { p += vec3(1.0); }
  if (noisesize != 0.0) { p *= (1.0 / noisesize); }
  float n = bl_noise_basis_unsigned(p, basis);
  if (hard) { return abs(2.0 * n - 1.0); }
  return n;
}

float bl_generic_turbulence(float noisesize, vec3 p, int oct, bool hard, int basis)
{
  if (basis == 0) { p += vec3(1.0); }
  if (noisesize != 0.0) { p *= (1.0 / noisesize); }
  float sum = 0.0;
  float amp = 1.0;
  float fscale = 1.0;
  for (int i = 0; i <= oct; i++) {
    float t = bl_noise_basis_unsigned(p * fscale, basis);
    if (hard) { t = abs(2.0 * t - 1.0); }
    sum += t * amp;
    amp *= 0.5;
    fscale *= 2.0;
  }
  int oc = min(oct, 29);
  sum *= float(1 << oc) / float((1 << (oc + 1)) - 1);
  return sum;
}

float bl_mg_fbm(vec3 p, float H, float lacunarity, float octaves, int basis)
{
  float value = 0.0;
  float pwr = 1.0;
  float pwHL = pow(lacunarity, -H);
  int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value += bl_noise_basis_signed(p, basis) * pwr;
    pwr *= pwHL;
    p *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) { value += rmd * bl_noise_basis_signed(p, basis) * pwr; }
  return value;
}

float bl_mg_multi_fractal(vec3 p, float H, float lacunarity, float octaves, int basis)
{
  float value = 1.0;
  float pwr = 1.0;
  float pwHL = pow(lacunarity, -H);
  int n = int(octaves);
  for (int i = 0; i < n; i++) {
    value *= (pwr * bl_noise_basis_signed(p, basis) + 1.0);
    pwr *= pwHL;
    p *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) { value *= (rmd * bl_noise_basis_signed(p, basis) * pwr + 1.0); }
  return value;
}

float bl_mg_hetero_terrain(vec3 p, float H, float lacunarity, float octaves, float offset, int basis)
{
  float value = offset + bl_noise_basis_signed(p, basis);
  p *= lacunarity;
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  int n = int(octaves);
  for (int i = 1; i < n; i++) {
    float increment = (bl_noise_basis_signed(p, basis) + offset) * pwr * value;
    value += increment;
    pwr *= pwHL;
    p *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) {
    float increment = (bl_noise_basis_signed(p, basis) + offset) * pwr * value;
    value += rmd * increment;
  }
  return value;
}

float bl_mg_hybrid_multi_fractal(vec3 p, float H, float lacunarity, float octaves, float offset, float gain, int basis)
{
  float result = bl_noise_basis_signed(p, basis) + offset;
  float weight = gain * result;
  p *= lacunarity;
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  int n = int(octaves);
  for (int i = 1; (weight > 0.001) && (i < n); i++) {
    weight = min(weight, 1.0);
    float signal = (bl_noise_basis_signed(p, basis) + offset) * pwr;
    pwr *= pwHL;
    result += weight * signal;
    weight *= gain * signal;
    p *= lacunarity;
  }
  float rmd = octaves - floor(octaves);
  if (rmd != 0.0) { result += rmd * ((bl_noise_basis_signed(p, basis) + offset) * pwr); }
  return result;
}

float bl_mg_ridged_multi_fractal(vec3 p, float H, float lacunarity, float octaves, float offset, float gain, int basis)
{
  float signal = pow(offset - abs(bl_noise_basis_signed(p, basis)), 2.0);
  float result = signal;
  float pwHL = pow(lacunarity, -H);
  float pwr = pwHL;
  int n = int(octaves);
  for (int i = 1; i < n; i++) {
    p *= lacunarity;
    float weight = signal * gain;
    if (weight > 1.0) { weight = 1.0; }
    else if (weight < 0.0) { weight = 0.0; }
    signal = offset - abs(bl_noise_basis_signed(p, basis));
    signal *= signal;
    signal *= weight;
    result += signal * pwr;
    pwr *= pwHL;
  }
  return result;
}

float bl_mg_variable_lacunarity(vec3 p, float distortion, int nbas1, int nbas2)
{
  vec3 rv = vec3(bl_noise_basis_signed(p + vec3(13.5), nbas1) * distortion,
                 bl_noise_basis_signed(p, nbas1) * distortion,
                 bl_noise_basis_signed(p - vec3(13.5), nbas1) * distortion);
  return bl_noise_basis_signed(p + rv, nbas2);
}

/* Classic texture node helpers. */
float bl_bricont(float tin, float contrast, float bright, bool no_clamp)
{
  tin = (tin - 0.5) * contrast + bright - 0.5;
  if (!no_clamp) { tin = clamp(tin, 0.0, 1.0); }
  return tin;
}

vec3 bl_bricont_rgb(vec3 c, vec3 fac, float contrast, float bright, float saturation, bool no_clamp)
{
  c = fac * ((c - vec3(0.5)) * contrast + bright - 0.5);
  if (!no_clamp) { c = max(c, vec3(0.0)); }
  if (saturation != 1.0) {
    vec3 hsv = bl_rgb_to_hsv(c.r, c.g, c.b);
    hsv.y *= saturation;
    c = bl_hsv_to_rgb(hsv.x, hsv.y, hsv.z);
    if (saturation > 1.0 && !no_clamp) { c = max(c, vec3(0.0)); }
  }
  return c;
}

float bl_wave_sin(float a) { return 0.5 + 0.5 * sin(a); }
float bl_wave_saw(float a)
{
  float b = 6.28318530717958647692;
  int n = int(a / b);
  a -= float(n) * b;
  if (a < 0.0) { a += b; }
  return a / b;
}
float bl_wave_tri(float a)
{
  float b = 6.28318530717958647692;
  return 1.0 - 2.0 * abs(floor((a * (1.0 / b)) + 0.5) - (a * (1.0 / b)));
}
float bl_wave(int wf, float a)
{
  if (wf == 1) { return bl_wave_saw(a); }
  if (wf == 2) { return bl_wave_tri(a); }
  return bl_wave_sin(a);
}

float bl_tex_wood_int(vec3 co, float noisesize, float turbul, float wf_f, float wt_f, bool hard, int basis, int depth)
{
  int wf = int(wf_f);
  int wt = int(wt_f);
  if (wf < 0 || wf > 2) { wf = 0; }
  if (wt == 0) { return bl_wave(wf, (co.x + co.y + co.z) * 10.0); }
  if (wt == 1) { return bl_wave(wf, length(co) * 20.0); }
  if (wt == 2) {
    float wi = turbul * bl_generic_noise(noisesize, co, hard, basis);
    return bl_wave(wf, (co.x + co.y + co.z) * 10.0 + wi);
  }
  float wi = turbul * bl_generic_noise(noisesize, co, hard, basis);
  return bl_wave(wf, length(co) * 20.0 + wi);
}

float bl_tex_marble_int(vec3 co, float noisesize, float turbul, float wf_f, float mt_f, bool hard, int basis, int depth)
{
  int wf = int(wf_f);
  int mt = int(mt_f);
  if (wf < 0 || wf > 2) { wf = 0; }
  float mi = 5.0 * (co.x + co.y + co.z) + turbul * bl_generic_turbulence(noisesize, co, depth, hard, basis);
  mi = bl_wave(wf, mi);
  if (mt == 1) { mi = sqrt(mi); }
  else if (mt == 2) { mi = sqrt(sqrt(mi)); }
  return mi;
}

vec3 bl_tex_magic_rgb(vec3 co, int depth, float turbul)
{
  float x, y, z;
  float turb = turbul / 5.0;
  x = sin((co.x + co.y + co.z) * 5.0);
  y = cos((-co.x + co.y - co.z) * 5.0);
  z = -cos((-co.x - co.y + co.z) * 5.0);
  int n = depth;
  if (n > 0) {
    x *= turb; y *= turb; z *= turb;
    y = -cos(x - y + z); y *= turb;
    if (n > 1) { x = cos(x - y - z); x *= turb; }
    if (n > 2) { z = sin(-x - y - z); z *= turb; }
    if (n > 3) { x = -cos(-x + y - z); x *= turb; }
    if (n > 4) { y = -sin(-x + y + z); y *= turb; }
    if (n > 5) { y = -cos(-x + y + z); y *= turb; }
    if (n > 6) { x = cos(x + y + z); x *= turb; }
    if (n > 7) { z = sin(x + y - z); z *= turb; }
)GLSL"
    R"GLSL(    if (n > 8) { x = -cos(-x - y + z); x *= turb; }
    if (n > 9) { y = -sin(x - y + z); y *= turb; }
  }
  if (turb != 0.0) {
    turb *= 2.0;
    x /= turb; y /= turb; z /= turb;
  }
  return vec3(0.5 - x, 0.5 - y, 0.5 - z);
}

float bl_tex_stucci(vec3 co, float noisesize, float turbul, int stype, bool hard, int basis)
{
  float b2 = bl_generic_noise(noisesize, co, hard, basis);
  float ofs = turbul / 200.0;
  if (stype != 0) { ofs *= (b2 * b2); }
  float tin = bl_generic_noise(noisesize, co + vec3(0.0, 0.0, ofs), hard, basis);
  if (stype == 2) { tin = 1.0 - tin; }
  return max(tin, 0.0);
}

float bl_tex_blend(vec3 co, int stype, bool flip)
{
  float x = flip ? co.y : co.x;
  float y = flip ? co.x : co.y;
  if (stype == 0) { return (1.0 + x) / 2.0; }
  if (stype == 1) {
    float tin = (1.0 + x) / 2.0;
    if (tin < 0.0) { return 0.0; }
    return tin * tin;
  }
  if (stype == 2) {
    float tin = (1.0 + x) / 2.0;
    if (tin <= 0.0) { return 0.0; }
    if (tin >= 1.0) { return 1.0; }
    float t = tin * tin;
    return 3.0 * t - 2.0 * t * tin;
  }
  if (stype == 3) { return (2.0 + x + y) / 4.0; }
  if (stype == 6) { return atan(y, x) / 6.28318530717958647692 + 0.5; }
  float tin = 1.0 - sqrt(x * x + y * y + co.z * co.z);
  tin = max(tin, 0.0);
  if (stype == 5) { tin *= tin; }
  return tin;
}

/* Voronoi texture node helper; returns tin and writes rgb/is_color. */
float bl_tex_voronoi_tin(vec3 co, vec4 w, float ns_outscale, float me, int distm, int coltype,
                         out vec3 out_rgb)
{
  vec4 aw = abs(w);
  float sc = aw.x + aw.y + aw.z + aw.w;
  if (sc != 0.0) { sc = ns_outscale / sc; }
  BLVoronoi v = bl_voronoi(co.x, co.y, co.z, me, distm);
  float tin = sc * abs(dot(w, v.da));
  out_rgb = vec3(0.0);
  if (coltype >= 1 && coltype <= 3) {
    vec3 rgb;
    rgb = aw.x * bl_cell_v3(v.p0);
    rgb += aw.y * bl_cell_v3(v.p1);
    rgb += aw.z * bl_cell_v3(v.p2);
    rgb += aw.w * bl_cell_v3(v.p3);
    if (coltype == 2 || coltype == 3) {
      float t1 = (v.da.y - v.da.x) * 10.0;
      t1 = min(t1, 1.0);
      if (coltype == 3) { t1 *= tin; }
      else { t1 *= sc; }
      rgb *= t1;
    }
    else {
      rgb *= sc;
    }
    out_rgb = rgb;
  }
  return tin;
}

float bl_tex_noise_stochastic(vec3 co, int depth, int seed)
{
  uint n = uint(int(floor(co.x * 1024.0))) * 73856093u ^
           uint(int(floor(co.y * 1024.0))) * 19349663u ^
           uint(int(floor(co.z * 1024.0))) * 83492791u ^ uint(seed);
  n ^= n << 13u;
  n = n * (n * n * 15731u + 789221u) + 1376312589u;
  int val = int((n >> 29u) & 3u);
  int shift = 29;
  float div = 3.0;
  int loop = depth;
  while (loop > 0) {
    loop--;
    shift -= 2;
    if (shift < 0) { shift = 0; }
    val *= int((n >> uint(shift)) & 3u);
    div *= 3.0;
  }
  return float(val) / div;
}

/* --- Image Texture sampling (mirrors node_texture_image.cc CPU sampler) --- */
vec4 bl_img_texel(sampler2D ima, ivec2 size, int x, int y, int ext)
{
  if (ext == 0) {
    /* GLSL integer `%` is undefined for negative operands (some backends implement an unsigned
     * remainder). Use float mod, which is periodic into [0, size). */
    x = int(mod(float(x), float(size.x)));
    y = int(mod(float(y), float(size.y)));
  }
  else if (ext == 1) {
    x = clamp(x, 0, size.x - 1);
    y = clamp(y, 0, size.y - 1);
  }
  else if (ext == 3) {
    int mx = abs(x + (x < 0 ? 1 : 0)) % (2 * size.x);
    int my = abs(y + (y < 0 ? 1 : 0)) % (2 * size.y);
    x = (mx >= size.x) ? (2 * size.x - mx - 1) : mx;
    y = (my >= size.y) ? (2 * size.y - my - 1) : my;
  }
  if (x < 0 || y < 0 || x >= size.x || y >= size.y) { return vec4(0.0); }
  return texelFetch(ima, ivec2(x, y), 0);
}

vec4 bl_img_sample(sampler2D ima, vec2 uv, int interp, int ext)
{
  ivec2 size = textureSize(ima, 0);
  int w = size.x;
  int h = size.y;
  if (w <= 0 || h <= 0) { return vec4(0.0); }
  if (interp == 1) {
    int ix = int(floor(uv.x * float(w)));
    int iy = int(floor(uv.y * float(h)));
    return bl_img_texel(ima, size, ix, iy, ext);
  }
  if (interp == 2 || interp == 3) {
    float sx = uv.x * float(w) - 0.5;
    float sy = uv.y * float(h) - 0.5;
    float fx = floor(sx);
    float fy = floor(sy);
    int ix = int(fx);
    int iy = int(fy);
    float tx = sx - fx;
    float ty = sy - fy;
    float wu[4];
    float wv[4];
    wu[0] = (((-1.0 / 6.0) * tx + 0.5) * tx - 0.5) * tx + (1.0 / 6.0);
    wu[1] = ((0.5 * tx - 1.0) * tx) * tx + (2.0 / 3.0);
    wu[2] = ((-0.5 * tx + 0.5) * tx + 0.5) * tx + (1.0 / 6.0);
    wu[3] = (1.0 / 6.0) * tx * tx * tx;
    wv[0] = (((-1.0 / 6.0) * ty + 0.5) * ty - 0.5) * ty + (1.0 / 6.0);
    wv[1] = ((0.5 * ty - 1.0) * ty) * ty + (2.0 / 3.0);
    wv[2] = ((-0.5 * ty + 0.5) * ty + 0.5) * ty + (1.0 / 6.0);
    wv[3] = (1.0 / 6.0) * ty * ty * ty;
    vec4 acc = vec4(0.0);
    for (int y = 0; y < 4; y++) {
      for (int x = 0; x < 4; x++) {
        acc += bl_img_texel(ima, size, ix - 1 + x, iy - 1 + y, ext) * (wu[x] * wv[y]);
      }
    }
    return acc;
  }
  float sx = uv.x * float(w) - 0.5;
  float sy = uv.y * float(h) - 0.5;
  float fx = floor(sx);
  float fy = floor(sy);
  int ix = int(fx);
  int iy = int(fy);
  float tx = sx - fx;
  float ty = sy - fy;
  vec4 c00 = bl_img_texel(ima, size, ix, iy, ext);
  vec4 c10 = bl_img_texel(ima, size, ix + 1, iy, ext);
  vec4 c01 = bl_img_texel(ima, size, ix, iy + 1, ext);
  vec4 c11 = bl_img_texel(ima, size, ix + 1, iy + 1, ext);
  return c00 * (1.0 - tx) * (1.0 - ty) + c10 * tx * (1.0 - ty) + c01 * (1.0 - tx) * ty +
         c11 * tx * ty;
}

/* --- Distribution helpers. Mirror node_texture_distribution_math.hh. --- */
float tg_wrap_int(float v, float m)
{
  return v - m * floor(v / m);
}

/* Exact float32 hash: every operand is integer valued and below 2^24. */
float tg_rand(float cx, float cy, float seed, float channel)
{
  float a = tg_wrap_int(cx * 131.0 + cy * 271.0 + seed * 337.0 + channel * 419.0 + 17.0, 1021.0);
  a = tg_wrap_int(a * a + 13.0 * a + 7.0, 1021.0);
  float b = tg_wrap_int(cx * 97.0 + cy * 173.0 + seed * 211.0 + channel * 331.0 + 5.0, 1021.0);
  b = tg_wrap_int(b * b + 29.0 * b + 11.0, 1021.0);
  return tg_wrap_int(a * 8237.0 + b * 4919.0 + 4099.0, 8191.0) / 8191.0;
}

)GLSL";

/** \} */

/* -------------------------------------------------------------------- */
/** \name Graph compiler
 * \{ */

struct CInput {
  bool is_const = true;
  bool is_param = false;
  VType type = VType::Float; /* Source value type (const type or linked socket type). */
  int slot = 0;              /* Local parameter slot for constants. */
  int src_node = -1;         /* Compiled node index for linked inputs. */
  int src_out = 0;           /* Output index for linked inputs. */
  int param_index = 0;       /* Material parameter index. */
  bool is_pass_input = false; /* Value sampled from a materialized intermediate image. */
  int pass_input_index = 0;   /* Index into ProgramBuilder::pass_inputs. */
};

/** One materialized intermediate read by the current pass shader. */
struct GPassInput {
  int plan_image = -1;
  int halo = 0;
  int read = 0;
  int interpolation = 0;
  int ext_x = 0;
  int ext_y = 0;
  VType source_type = VType::Color;
};

/** Request node containing a value produced by the current pass. */
struct PassOutputSpec {
  int plan_image = -1;
  int local_node = -1;
  int out_socket = 0;
  int halo = 0;
  VType source_type = VType::Color;
  bool is_target = false;
  VType target_channel = VType::Color;
};

static bool gpu_node_is_modern_procedural(const bNode *node)
{
  return node->type_legacy >= TEX_NODE_MODERN_FIRST && node->type_legacy < TEX_NODE_MODERN_MAX;
}

struct CNode {
  std::string profiler_key;
  std::vector<TexProfilerGroup> profiler_groups;
  const bNode *node = nullptr;
  Vector<CInput> inputs;
  Vector<VType> outputs;
  /* Index into ProgramBuilder::images for TEX_NODE_IMAGE nodes, else -1. */
  int image_index = -1;
  /* Nested Texture node target metadata. */
  CInput nested_input;
  int nested_channel = 0;
  bool nested_valid = false;
};

/** One Image Texture node lowered into the GPU program. */
struct GImageSource {
  struct Image *ima = nullptr;
  ImageUser iuser = {};
  ImageUser *source_iuser = nullptr;
  int interpolation = 0;
  int extension = 0;
};

struct GParamSource {
  int identifier = 0;
  int consumer_input = 0;
  short socket_type = 0;
  VType type = VType::Float;
};

struct CTarget {
  CInput color;
  CInput alpha;
  bool has_alpha = false;
  /* Channel type of the target input socket (Output channel / Color for Viewer & Image Output). */
  VType channel_type = VType::Color;
};

class ProgramBuilder {
 public:
  ProgramBuilder(bNodeTree &ntree,
                 const bool material_mode = false,
                 const bNode *consumer = nullptr,
                 const Tex *root_tex = nullptr)
      : ntree_(ntree),
        material_mode_(material_mode),
        consumer_(consumer),
        root_tex_(root_tex)
  {
  }

  bool is_node_supported(const bNode *node) { return node_supported(node); }

  bNodeTree &ntree_;
  bool material_mode_ = false;
  const bNode *consumer_ = nullptr;
  const Tex *root_tex_ = nullptr;
  Vector<CNode> nodes;
  Vector<CTarget> targets;
  Vector<GImageSource> images;
  Vector<GParamSource> param_sources;
  int param_count = 0;
  Vector<float> params;
  bool ok = true;
  int fallback = TEX_EVAL_FALLBACK_NONE;
  std::string error;
  int target_node_count = 0;

  /* Optional single-pass compilation context (GPU05 multipass dispatch). */
  const tex_gpu_graph::Plan *pass_plan_ = nullptr;
  int pass_index_ = -1;
  const std::vector<const bNode *> *pass_plan_nodes_ = nullptr;
  tex_gpu_integration::FlatGraph flat_;
  std::vector<int> plan_index_to_flat_;
  std::vector<int> flat_to_plan_index_;
  std::unordered_map<int, int> compiled_index_;
  std::unordered_set<int> pass_members_flat_;
  Vector<GPassInput> pass_inputs;
  int pass_contract_width_ = 1;
  int pass_contract_height_ = 1;

  bool prepare_flat_graph(const Span<TexEvalTarget> target_specs)
  {
    flat_ = tex_gpu_integration::FlatGraph{};
    if (!tex_gpu_integration::build_flat_graph(ntree_, target_specs, true, root_tex_, &flat_)) {
      fail(flat_.reason != 0 ? flat_.reason : int(TEX_EVAL_FALLBACK_INVALID_TARGET),
           flat_.error.empty() ? "Flat graph failed" : flat_.error);
      return false;
    }
    compiled_index_.clear();
    states_.assign(flat_.nodes.size() * 2, 0);
    return true;
  }

  bool setup_pass_compile(const tex_gpu_graph::Plan &plan,
                          const int pass_index,
                          const std::vector<const bNode *> &plan_nodes)
  {
    pass_plan_ = &plan;
    pass_index_ = pass_index;
    pass_plan_nodes_ = &plan_nodes;
    pass_members_flat_.clear();
    pass_inputs.clear();
    if (flat_.plan_nodes.size() != plan_nodes.size()) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Node tree changed during evaluation");
      return false;
    }
    plan_index_to_flat_.resize(plan_nodes.size());
    flat_to_plan_index_.assign(flat_.nodes.size(), -1);
    for (size_t i = 0; i < plan_nodes.size(); i++) {
      const int flat = flat_.plan_nodes[i];
      if (flat < 0 || flat >= int(flat_.nodes.size()) ||
          flat_.nodes[size_t(flat)].node != plan_nodes[i])
      {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Node tree changed during evaluation");
        return false;
      }
      plan_index_to_flat_[i] = flat;
      flat_to_plan_index_[size_t(flat)] = int(i);
    }
    for (const int node_i : plan.passes[pass_index].nodes) {
      if (node_i >= 0 && node_i < int(plan_nodes.size())) {
        pass_members_flat_.insert(plan_index_to_flat_[size_t(node_i)]);
      }
    }
    return true;
  }

  int local_node_index_for_plan_request(const int request_index) const
  {
    if (pass_plan_ == nullptr || request_index < 0 ||
        request_index >= int(plan_index_to_flat_.size()))
    {
      return -1;
    }
    const int flat = plan_index_to_flat_[size_t(request_index)];
    auto it = compiled_index_.find(flat * 2);
    return it == compiled_index_.end() ? -1 : it->second;
  }

  void set_pass_contract_size(const int width, const int height)
  {
    pass_contract_width_ = width;
    pass_contract_height_ = height;
  }

  bool build_pass(const tex_gpu_graph::Plan &plan,
                  const int pass_index,
                  const std::vector<const bNode *> &plan_nodes,
                  const Span<TexEvalTarget> targets)
  {
    if (pass_index < 0 || pass_index >= int(plan.passes.size())) {
      fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Invalid pass index");
      return false;
    }
    if (plan_nodes.empty()) {
      fail(TEX_EVAL_FALLBACK_EMPTY, "Empty node tree");
      return false;
    }
    BKE_ntree_update_after_single_tree_change(*G.main, ntree_);
    ntree_.ensure_topology_cache();
    if (!prepare_flat_graph(targets)) {
      return false;
    }
    if (!setup_pass_compile(plan, pass_index, plan_nodes)) {
      return false;
    }
    for (const int node_i : plan.passes[pass_index].nodes) {
      if (node_i < 0 || node_i >= int(plan_nodes.size())) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Pass references an unknown node");
        return false;
      }
      const bNode *node = plan_nodes[node_i];
      if (node == nullptr) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Pass node is missing");
        return false;
      }
      compile_node(plan_index_to_flat_[size_t(node_i)], 0, false);
      if (!ok) {
        return false;
      }
    }
    return ok;
  }

  bool build(Span<TexEvalTarget> target_specs)
  {
    if (target_specs.is_empty()) {
      fail(TEX_EVAL_FALLBACK_EMPTY, "No evaluation targets");
      return false;
    }
    if (target_specs.size() > TEX_GPU_MAX_TARGETS) {
      fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Too many evaluation targets for one dispatch");
      return false;
    }
    if (ntree_.nodes.is_empty()) {
      fail(TEX_EVAL_FALLBACK_EMPTY, "Empty node tree");
      return false;
    }
    BKE_ntree_update_after_single_tree_change(*G.main, ntree_);
    ntree_.ensure_topology_cache();
    if (!prepare_flat_graph(target_specs)) {
      return false;
    }

    for (int i = 0; i < int(target_specs.size()); i++) {
      if (!ok) {
        break;
      }
      const TexEvalTarget &spec = target_specs[i];
      if (spec.node == nullptr) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Missing target node");
        break;
      }
      const bNodeSocket *color_sock = input_socket_at(*spec.node, spec.color_input_index);
      if (color_sock == nullptr) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Missing target color socket");
        break;
      }
      CTarget ct;
      if (!vtype_from_socket(color_sock->type, ct.channel_type)) {
        ct.channel_type = VType::Color;
      }
      if (spec.color_input_index == 0 && spec.node->type_legacy == TEX_NODE_OUTPUT) {
        const TextureChannel channel = TextureChannel(spec.node->custom2);
        if (channel == TextureChannel::Float) {
          ct.channel_type = VType::Float;
        }
        else if (channel == TextureChannel::Vector) {
          ct.channel_type = VType::Vector;
        }
        else {
          ct.channel_type = VType::Color;
        }
      }
      ct.color = resolve_binding(flat_.targets[size_t(i)], 0, true, *spec.node);
      if (!ok) {
        break;
      }
      if (spec.alpha_input_index >= 0) {
        const bNodeSocket *alpha_sock = input_socket_at(*spec.node, spec.alpha_input_index);
        if (alpha_sock == nullptr) {
          fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Missing target alpha socket");
          break;
        }
        ct.alpha = resolve_binding(flat_.target_alpha[size_t(i)], 0, true, *spec.node);
        ct.has_alpha = true;
      }
      targets.append(ct);
    }
    target_node_count = int(nodes.size());
    return ok;
  }

 private:
  std::vector<int> states_; /* 1: compiling, 2: done, indexed by flat * 2 + allow_params. */

  void fail(int reason, const std::string &msg)
  {
    if (ok) {
      ok = false;
      fallback = reason;
      error = msg;
    }
  }



  static const bNodeSocket *input_socket_at(const bNode &node, const int index)
  {
    int i = 0;
    for (const bNodeSocket &sock : node.inputs) {
      if (i == index) {
        return &sock;
      }
      i++;
    }
    return nullptr;
  }

  static int output_index_of(const bNode &node, const bNodeSocket *sock)
  {
    int i = 0;
    for (const bNodeSocket &s : node.outputs) {
      if (&s == sock) {
        return i;
      }
      i++;
    }
    return -1;
  }

  int alloc_const(const bNodeSocket *sock, VType type)
  {
    const int base = param_count;
    const int n = vtype_components(type);
    param_count += n;
    params.resize(param_count);
    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (type == VType::Color) {
      vals[3] = 1.0f;
    }
    if (sock->default_value != nullptr) {
      if (type == VType::Float && sock->type == SOCK_FLOAT) {
        vals[0] = static_cast<const bNodeSocketValueFloat *>(sock->default_value)->value;
      }
      else if (type == VType::Float && sock->type == SOCK_INT) {
        vals[0] = float(
            static_cast<const bNodeSocketValueInt *>(sock->default_value)->value);
      }
      else if (type == VType::Float && sock->type == SOCK_BOOLEAN) {
        vals[0] = static_cast<const bNodeSocketValueBoolean *>(sock->default_value)->value ?
                      1.0f :
                      0.0f;
      }
      else if (type == VType::Float && sock->type == SOCK_MENU) {
        vals[0] = float(static_cast<const bNodeSocketValueMenu *>(sock->default_value)->value);
      }
      else if (type == VType::Vector && sock->type == SOCK_VECTOR) {
        const bNodeSocketValueVector *v = static_cast<const bNodeSocketValueVector *>(
            sock->default_value);
        vals[0] = v->value[0];
        vals[1] = v->value[1];
        vals[2] = v->value[2];
      }
      else if (type == VType::Color && sock->type == SOCK_RGBA) {
        const bNodeSocketValueRGBA *v = static_cast<const bNodeSocketValueRGBA *>(
            sock->default_value);
        vals[0] = v->value[0];
        vals[1] = v->value[1];
        vals[2] = v->value[2];
        vals[3] = v->value[3];
      }
      else if (sock->type == SOCK_FLOAT) {
        const float f = static_cast<const bNodeSocketValueFloat *>(sock->default_value)->value;
        vals[0] = vals[1] = vals[2] = f;
      }
      else if (sock->type == SOCK_INT) {
        const float f = float(static_cast<const bNodeSocketValueInt *>(sock->default_value)->value);
        vals[0] = vals[1] = vals[2] = f;
      }
      else if (sock->type == SOCK_BOOLEAN) {
        const float f =
            static_cast<const bNodeSocketValueBoolean *>(sock->default_value)->value ? 1.0f : 0.0f;
        vals[0] = vals[1] = vals[2] = f;
      }
      else if (sock->type == SOCK_VECTOR) {
        const float *v = static_cast<const bNodeSocketValueVector *>(sock->default_value)->value;
        vals[0] = v[0];
        vals[1] = v[1];
        vals[2] = v[2];
      }
      else if (sock->type == SOCK_RGBA) {
        const float *v = static_cast<const bNodeSocketValueRGBA *>(sock->default_value)->value;
        vals[0] = v[0];
        vals[1] = v[1];
        vals[2] = v[2];
        vals[3] = v[3];
      }
    }
    for (int i = 0; i < n; i++) {
      params[base + i] = vals[i];
    }
    return base;
  }

  CInput make_const(const bNodeSocket *sock, VType type)
  {
    CInput in;
    in.is_const = true;
    in.type = type;
    in.slot = alloc_const(sock, type);
    return in;
  }

  static const bNodeSocket *output_socket_at(const bNode &node, const int index)
  {
    int i = 0;
    for (const bNodeSocket &sock : node.outputs) {
      if (i == index) {
        return &sock;
      }
      i++;
    }
    return nullptr;
  }

  int register_pass_input(const bNode &consumer,
                          const int producer_flat,
                          const int out_socket)
  {
    const int req_idx = (producer_flat >= 0 && producer_flat < int(flat_to_plan_index_.size())) ?
                            flat_to_plan_index_[size_t(producer_flat)] :
                            -1;
    if (pass_plan_nodes_ == nullptr || req_idx < 0) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Pass input source is outside the planned graph");
      return -1;
    }
    const bNode *resolved_node = flat_.nodes[size_t(producer_flat)].node;
    const bNodeSocket *resolved_sock = (resolved_node != nullptr) ?
                                           output_socket_at(*resolved_node, out_socket) :
                                           nullptr;
    if (resolved_node == nullptr || resolved_sock == nullptr) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Pass input source socket not found");
      return -1;
    }
    int plan_image = -1;
    for (const tex_gpu_graph::ImageHandle &handle : pass_plan_->images) {
      if (handle.node == req_idx && handle.socket == out_socket &&
          handle.producer_pass != pass_index_)
      {
        plan_image = handle.id;
        break;
      }
    }
    if (plan_image < 0) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Pass input has no materialized image");
      return -1;
    }
    tex_gpu_graph::InputRead read = tex_gpu_graph::InputRead::Aligned;
    tex_gpu_graph::Interpolation interp = tex_gpu_graph::Interpolation::Nearest;
    const tex_gpu_graph::Pass &this_pass = pass_plan_->passes[pass_index_];
    const tex_gpu_graph::OpClass pass_kind = this_pass.kind;
    if (pass_kind == tex_gpu_graph::OpClass::Neighborhood) {
      read = tex_gpu_graph::InputRead::Halo;
      interp = tex_gpu_graph::Interpolation::Bilinear;
    }
    else if (pass_kind == tex_gpu_graph::OpClass::Global) {
      read = tex_gpu_graph::InputRead::Whole;
      interp = tex_gpu_graph::Interpolation::Nearest;
    }
    else {
      const tex_gpu_graph::OpClassInfo info = tex_gpu_graph::classify_node(consumer.type_legacy);
      int out_halo = 0;
      for (const int out_image : this_pass.outputs) {
        out_halo = std::max(out_halo, pass_plan_->images[out_image].contract.halo);
      }
      if (info.remaps_input_coords) {
        read = tex_gpu_graph::InputRead::Remapped;
        interp = tex_gpu_graph::Interpolation::Bilinear;
      }
      else if (out_halo > 0) {
        /* Pointwise pass writing a halo ring reads the same nominal grid offset by the halo;
         * expose the source halo ring so Clip reads see the extrapolated producer values. */
        read = tex_gpu_graph::InputRead::Halo;
        interp = tex_gpu_graph::Interpolation::Nearest;
      }
    }
    const tex_gpu_graph::Extension ext = pass_plan_->tileable ?
                                              tex_gpu_graph::Extension::Repeat :
                                              tex_gpu_graph::Extension::Clip;
    VType source_type = VType::Color;
    if (!vtype_from_socket(resolved_sock->type, source_type)) {
      source_type = VType::Color;
    }
    for (int i = 0; i < pass_inputs.size(); i++) {
      const GPassInput &pi = pass_inputs[i];
      if (pi.plan_image == plan_image && pi.read == int(read) &&
          pi.interpolation == int(interp) && pi.ext_x == int(ext) && pi.ext_y == int(ext))
      {
        return i;
      }
    }
    GPassInput pi;
    pi.plan_image = plan_image;
    const tex_gpu_graph::ImageContract &contract = pass_plan_->images[plan_image].contract;
    pi.halo = contract.halo > 0 ? contract.halo : 0;
    pi.read = int(read);
    pi.interpolation = int(interp);
    pi.ext_x = int(ext);
    pi.ext_y = int(ext);
    pi.source_type = source_type;
    pass_inputs.append(pi);
    return int(pass_inputs.size()) - 1;
  }

  bool find_consumer_parameter(const int identifier,
                               int &r_consumer_input,
                               short &r_socket_type) const
  {
    if (consumer_ == nullptr) {
      return false;
    }
    int i = 0;
    for (const bNodeSocket &sock : consumer_->inputs) {
      if (i > 0 && atoi(sock.identifier) == identifier) {
        r_consumer_input = i;
        r_socket_type = short(sock.type);
        return true;
      }
      i++;
    }
    return false;
  }

  CInput resolve_binding(const tex_gpu_integration::FlatBinding &binding,
                         const int recursion,
                         const bool allow_params,
                         const bNode &owner)
  {
    CInput in;
    if (recursion > 512) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
      return in;
    }
    switch (binding.kind) {
      case tex_gpu_integration::FlatBinding::Kind::Constant: {
        const bNodeSocket *sock = binding.const_socket;
        VType t;
        if (sock == nullptr || !vtype_from_socket(sock->type, t)) {
          fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Unsupported constant socket type");
          return in;
        }
        return make_const(sock, t);
      }
      case tex_gpu_integration::FlatBinding::Kind::Parameter: {
        const bNode &src = *binding.parameter;
        const bNodeSocket *outsock = output_socket_at(src, binding.socket);
        if (outsock == nullptr) {
          fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Output socket not found in node");
          return in;
        }
        if (material_mode_ && allow_params) {
          int consumer_index = 0;
          short socket_type = 0;
          if (!find_consumer_parameter(src.identifier, consumer_index, socket_type)) {
            char msg[256];
            SNPRINTF(msg,
                     "Parameter '%s' is not exposed on the shader node",
                     src.label[0] ? src.label : src.name);
            fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, msg);
            return in;
          }
          VType t;
          if (!vtype_from_socket(static_cast<eNodeSocketDatatype>(socket_type), t)) {
            fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Unsupported parameter socket type");
            return in;
          }
          int pindex = -1;
          for (int i = 0; i < param_sources.size(); i++) {
            if (param_sources[i].identifier == src.identifier &&
                param_sources[i].consumer_input == consumer_index)
            {
              pindex = i;
              break;
            }
          }
          if (pindex < 0) {
            GParamSource ps;
            ps.identifier = src.identifier;
            ps.consumer_input = consumer_index;
            ps.socket_type = socket_type;
            ps.type = t;
            pindex = int(param_sources.size());
            param_sources.append(ps);
          }
          in.is_const = false;
          in.is_param = true;
          in.type = t;
          in.param_index = pindex;
          return in;
        }
        VType t;
        if (!vtype_from_socket(outsock->type, t)) {
          fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Unsupported output socket type");
          return in;
        }
        return make_const(outsock, t);
      }
      case tex_gpu_integration::FlatBinding::Kind::Node: {
        const int producer_flat = binding.node;
        if (producer_flat < 0 || producer_flat >= int(flat_.nodes.size())) {
          fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Output socket not found in node");
          return in;
        }
        const tex_gpu_integration::FlatNode &flat_node = flat_.nodes[size_t(producer_flat)];
        const bNode &src = *flat_node.node;
        const bNodeSocket *outsock = output_socket_at(src, binding.socket);
        if (outsock == nullptr) {
          fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Output socket not found in node");
          return in;
        }
        VType t;
        if (!vtype_from_socket(outsock->type, t)) {
          fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Unsupported output socket type");
          return in;
        }
        if (pass_plan_ != nullptr && !flat_node.nested &&
            pass_members_flat_.count(producer_flat) == 0)
        {
          const int ext_index = register_pass_input(owner, producer_flat, binding.socket);
          if (!ok || ext_index < 0) {
            return in;
          }
          in.is_const = false;
          in.is_pass_input = true;
          in.pass_input_index = ext_index;
          in.type = t;
          return in;
        }
        const int idx = compile_node(producer_flat, recursion + 1, allow_params);
        if (!ok) {
          return in;
        }
        in.is_const = false;
        in.type = t;
        in.src_node = idx;
        in.src_out = binding.socket;
        return in;
      }
    }
    return in;
  }

  const char *node_ui_label(const bNode *node) const
  {
    if (node == nullptr) {
      return "Node";
    }
    if (node->type_legacy >= TEX_NODE_PROC && node->type_legacy < TEX_NODE_PROC_MAX) {
      const Tex *tex = static_cast<const Tex *>(node->storage);
      if (tex != nullptr) {
        switch (tex->type) {
          case TEX_CLOUDS:
            return "Clouds";
          case TEX_WOOD:
            return "Wood";
          case TEX_MARBLE:
            return "Marble";
          case TEX_MAGIC:
            return "Magic";
          case TEX_BLEND:
            return "Blend";
          case TEX_STUCCI:
            return "Stucci";
          case TEX_NOISE:
            return "Noise";
          case TEX_MUSGRAVE:
            return "Musgrave";
          case TEX_VORONOI:
            return "Voronoi";
          case TEX_DISTNOISE:
            return "Distorted Noise";
          default:
            break;
        }
      }
    }
    return node->idname ? node->idname : "Node";
  }

  bool node_supported(const bNode *node)
  {
    /* TextureNodeParameter is resolved directly by resolve_binding(): as a constant in
     * compute/preview graphs and as a shader input parameter in material mode. */
    if (node->idname != nullptr && STREQ(node->idname, "TextureNodeParameter")) {
      return true;
    }
    if (node->idname != nullptr && STREQ(node->idname, "NodeImplicitConversion")) {
      const bNodeSocket *out = node->outputs.first();
      return out != nullptr &&
             ELEM(eNodeSocketDatatype(out->type),
                  SOCK_FLOAT,
                  SOCK_INT,
                  SOCK_BOOLEAN,
                  SOCK_VECTOR,
                  SOCK_RGBA);
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeMenuSwitch")) {
      const NodeMenuSwitch *sw = static_cast<const NodeMenuSwitch *>(node->storage);
      const bNodeSocket *out = node->outputs.first();
      if (sw == nullptr || out == nullptr ||
          !ELEM(eNodeSocketDatatype(out->type), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA))
      {
        return false;
      }
      for (const bNodeSocket &sock : node->inputs) {
        if (sock.type == SOCK_CUSTOM) {
          /* The trailing __extend__ socket is only an editor placeholder. */
          continue;
        }
        if (sock.type != SOCK_MENU &&
            !ELEM(eNodeSocketDatatype(sock.type), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA))
        {
          return false;
        }
      }
      return true;
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeIndexSwitch")) {
      const NodeIndexSwitch *sw = static_cast<const NodeIndexSwitch *>(node->storage);
      const bNodeSocket *out = node->outputs.first();
      if (sw == nullptr || out == nullptr || sw->items_num <= 0 ||
          !ELEM(eNodeSocketDatatype(out->type), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA))
      {
        return false;
      }
      for (const bNodeSocket &sock : node->inputs) {
        if (sock.type == SOCK_CUSTOM) {
          /* The trailing __extend__ socket is only an editor placeholder. */
          continue;
        }
        if (sock.type != SOCK_INT &&
            !ELEM(eNodeSocketDatatype(sock.type), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA))
        {
          return false;
        }
      }
      return true;
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeSwitch")) {
      const NodeSwitch *sw = static_cast<const NodeSwitch *>(node->storage);
      const bNodeSocket *out = node->outputs.first();
      int input_count = 0;
      for (const bNodeSocket &sock : node->inputs) {
        (void)sock;
        input_count++;
      }
      if (sw == nullptr || out == nullptr || input_count < 3) {
        return false;
      }
      const bNodeSocket &cond = node->input_socket(0);
      const bNodeSocket &false_sock = node->input_socket(1);
      const bNodeSocket &true_sock = node->input_socket(2);
      if (cond.type != SOCK_BOOLEAN ||
          !ELEM(eNodeSocketDatatype(out->type), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA) ||
          false_sock.type != true_sock.type || true_sock.type != out->type)
      {
        return false;
      }
      return true;
    }
    if (node->is_group()) {
      return true;
    }
    /* Modern procedural nodes are lowered to the Shader Editor GPU functions. The compute and
     * preview backend share those GLSL libraries with the material backend, so a node is enabled
     * here as soon as its emit branch registers the matching material library. */
    if (gpu_node_is_modern_procedural(node)) {
      switch (node->type_legacy) {
        case TEX_NODE_MODERN_NOISE:
        case TEX_NODE_MODERN_VORONOI:
        case TEX_NODE_MODERN_GABOR:
          return true;
        case TEX_NODE_MODERN_WHITE_NOISE:
        case TEX_NODE_MODERN_WAVE:
        case TEX_NODE_MODERN_GRADIENT:
        case TEX_NODE_MODERN_MAGIC:
        case TEX_NODE_MODERN_CHECKER:
        case TEX_NODE_MODERN_BRICK:
        case TEX_NODE_MODERN_VECTORMATH:
        case TEX_NODE_MODERN_MIX:
          return true;
        case TEX_NODE_MODERN_SWITCH: {
          /* Only numeric Switch types have a GLSL representation. String, Menu, Shader,
           * Bundle and Closure sockets are structural and never feed a numeric target. */
          const NodeSwitch *sw = static_cast<const NodeSwitch *>(node->storage);
          return sw != nullptr &&
                 ELEM(sw->input_type,
                      SOCK_FLOAT,
                      SOCK_INT,
                      SOCK_BOOLEAN,
                      SOCK_VECTOR,
                      SOCK_RGBA);
        }
        default:
          return material_mode_;
      }
    }
    /* Bucket Fill core (REG01): every output is GPU-usable. Region/Root/Index derive from the
     * converged label; the statistical outputs read a per-root stats SSBO reduced on the host
     * from the converged labels (canonical tileable intervals, dense index; see dispatch). */
    if (node->type_legacy == TEX_NODE_FLOOD_FILL) {
      /* Connectivity (Menu input 2) / Tileable (Boolean input 3) may be linked (e.g. from
       * a node-group instance): the flattened graph resolves them to constants, and
       * compile_node rejects non-constant drivers with a CPU fallback. The generators
       * below read the effective constant values, never the raw node properties. */
    }
    if (node->type_legacy == TEX_NODE_BLUR || node->type_legacy == TEX_NODE_BILATERAL_BLUR ||
        node->type_legacy == TEX_NODE_DILATE_ERODE || node->type_legacy == TEX_NODE_FILTER ||
        node->type_legacy == TEX_NODE_WARP || node->type_legacy == TEX_NODE_DIRECTIONAL_WARP ||
        node->type_legacy == TEX_NODE_MULTI_DIRECTIONAL_WARP ||
        node->type_legacy == TEX_NODE_SLOPE_BLUR ||
        node->type_legacy == TEX_NODE_NON_UNIFORM_BLUR ||
        node->type_legacy == TEX_NODE_DISTANCE_TRANSFORM ||
        node->type_legacy == TEX_NODE_HEIGHT_TO_NORMAL ||
        node->type_legacy == TEX_NODE_VALUE_TO_NORMAL ||
        node->type_legacy == TEX_NODE_VALUE_TO_AO ||
        node->type_legacy == TEX_NODE_NORMAL_TO_AO ||
        node->type_legacy == TEX_NODE_NORMAL_TO_HEIGHT ||
        node->type_legacy == TEX_NODE_DIRT ||
        node->type_legacy == TEX_NODE_EDGE_WEAR ||
        node->type_legacy == TEX_NODE_CURVATURE ||
        node->type_legacy == TEX_NODE_NORMAL_TO_CURVATURE ||
        node->type_legacy == TEX_NODE_FLOOD_FILL ||
        node->type_legacy == TEX_NODE_AUTO_LEVELS ||
        node->type_legacy == TEX_NODE_SCATTER)
    {
      /* Blur (COM01), Bilateral Blur (COM02), Dilate/Erode (COM03), Filter (COM04), Warp
       * (WRP01), Directional Warp (WRP02), Multi Directional Warp (WRP03), Slope Blur (WRP04),
       * Scatter (GEN06) and Distance Transform (DST01) are pixel-grid image
       * operations.
       * Material code generation evaluates per shading point without a pixel grid, so they
       * are only supported by the compute pass backend. Materials get the explicit
       * magenta/diagnostic fallback of `node_shader_tex_procedural.cc` until GPU06 materializes
       * the texture. */
      return !material_mode_;
    }
    if (node->type_legacy == TEX_NODE_TEXTURE_RESOLUTION) {
      /* Compute/preview passes know the output contract size; material shading does not. */
      return !material_mode_;
    }
    switch (node->type_legacy) {
      case TEX_NODE_CONST_BOOLEAN:
      case TEX_NODE_CONST_COLOR:
      case TEX_NODE_CONST_INT:
      case TEX_NODE_CONST_VALUE:
      case TEX_NODE_CONST_VECTOR:
      case SH_NODE_VALUE:
      case TEX_NODE_COORD:
      case TEX_NODE_UVMAP:
      case TEX_NODE_CHECKER:
      case TEX_NODE_MATH:
      case TEX_NODE_COMBINE_COLOR:
      case TEX_NODE_SEPARATE_COLOR:
      case TEX_NODE_RGBTOBW:
      case TEX_NODE_HUE_SAT:
      case TEX_NODE_INVERT:
      case TEX_NODE_SCALE:
      case TEX_NODE_ROTATE:
      case TEX_NODE_TRANSLATE:
      case TEX_NODE_AT:
      case TEX_NODE_DISTANCE:
      case TEX_NODE_COMBINE_XYZ:
      case TEX_NODE_SEPARATE_XYZ:
      case TEX_NODE_GAMMA:
      case TEX_NODE_LEVELS:
      case TEX_NODE_VALUE_SCAN:
      case TEX_NODE_VALUE_SELECT:
      case TEX_NODE_VALUE_RANGE:
      case TEX_NODE_CLAMP:
      case TEX_NODE_MAP_RANGE:
      case TEX_NODE_MAPPING:
      case TEX_NODE_SHAPE:
      case TEX_NODE_RANDOM_TRANSFORM:
      case TEX_NODE_PATTERN:
      case TEX_NODE_PATTERN_MAKER:
      case TEX_NODE_POLYGON:
      case TEX_NODE_BRIGHTCONTRAST:
      case TEX_NODE_NORMAL_INTENSITY:
      case TEX_NODE_NORMAL_FORMAT_CONVERT:
      case TEX_NODE_NORMAL_COMBINE:
      case TEX_NODE_HEIGHT_BLEND:
      case TEX_NODE_VALTORGB:
      case TEX_NODE_CURVE_RGB:
      case TEX_NODE_CURVE_FLOAT:
      case TEX_NODE_CURVE_VECTOR:
      case TEX_NODE_VECTOR_ROTATE:
      case TEX_NODE_NORMAL_BLEND:
      case TEX_NODE_CURVE_TIME:
      case TEX_NODE_BRICKS:
      case TEX_NODE_IMAGE:
      case TEX_NODE_TEXTURE:
      case TEX_NODE_GPU_TEST:
        return true;
      default:
        break;
    }
    if (node->type_legacy >= TEX_NODE_PROC && node->type_legacy < TEX_NODE_PROC_MAX) {
      const Tex *tex = static_cast<const Tex *>(node->storage);
      if (tex == nullptr) {
        return false;
      }
      switch (tex->type) {
        case TEX_CLOUDS:
        case TEX_WOOD:
        case TEX_MARBLE:
        case TEX_MAGIC:
        case TEX_BLEND:
        case TEX_STUCCI:
        case TEX_NOISE:
        case TEX_MUSGRAVE:
        case TEX_VORONOI:
        case TEX_DISTNOISE:
          return true;
        default:
          return false;
      }
    }
    return false;
  }

  int compile_node(const int flat, const int recursion, const bool allow_params)
  {
    if (flat < 0 || flat >= int(flat_.nodes.size())) {
      fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Flat node index is out of range");
      return -1;
    }
    const int code = flat * 2 + (allow_params ? 1 : 0);
    auto it = compiled_index_.find(code);
    if (it != compiled_index_.end()) {
      const int idx = it->second;
      if (code < int(states_.size()) && states_[size_t(code)] == 1) {
        fail(TEX_EVAL_FALLBACK_CYCLES, "Dependency cycle detected in node tree");
      }
      return idx;
    }

    if (nodes.size() >= 2048) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too large");
      return 0;
    }
    const bNode *node = flat_.nodes[size_t(flat)].node;
    if (node == nullptr) {
      fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Flat node is missing");
      return -1;
    }
    const int idx = int(nodes.size());
    nodes.append(CNode{});
    nodes[idx].node = node;
    nodes[idx].profiler_key = flat_.nodes[size_t(flat)].profiler_key;
    nodes[idx].profiler_groups = flat_.nodes[size_t(flat)].profiler_groups;
    states_[size_t(code)] = 1;
    compiled_index_.emplace(code, idx);

    if (node->is_group()) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Group node was not flattened");
      return idx;
    }
    if (!node_supported(node)) {
      char msg[256];
      SNPRINTF(msg, "%s is not supported by this backend", node_ui_label(node));
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, msg);
      return idx;
    }
    /* Legacy Tileable textures are lowered to the periodic GPU node modules. The
     * CPU fallback is a granular safety net that only triggers when a legacy type/variant has
     * no periodic GPU implementation. */
    if (node->type_legacy >= TEX_NODE_PROC && node->type_legacy < TEX_NODE_PROC_MAX) {
      const Tex &tex = *static_cast<const Tex *>(node->storage);
      const int axes_off = TEX_TILE_X_OFF | TEX_TILE_Y_OFF;
      if ((tex.tile_flags & TEX_TILE_ON) && (tex.tile_flags & axes_off) != axes_off &&
          ELEM(tex.type, TEX_CLOUDS, TEX_DISTNOISE, TEX_VORONOI, TEX_MUSGRAVE,
               TEX_MARBLE, TEX_WOOD, TEX_STUCCI, TEX_MAGIC))
      {
        if (!legacy_periodic_gpu_available(tex)) {
          fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Legacy Tileable requires CPU evaluation");
          return idx;
        }
      }
    }
    if (recursion > 512) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
      return idx;
    }
    if (node->type_legacy == TEX_NODE_IMAGE) {
      if (images.size() >= TEX_GPU_MAX_IMAGES) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Too many Image Texture nodes for the GPU");
        return idx;
      }
      Image *ima = id_cast<Image *>(node->id);
      ImageUser *iuser = static_cast<ImageUser *>(node->storage);
      if (ima == nullptr || iuser == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing image");
        return idx;
      }
      GImageSource src;
      src.ima = ima;
      src.iuser = *iuser;
      src.source_iuser = iuser;
      const int interp = node->custom1;
      const int ext = node->custom2;
      src.interpolation = (interp >= SHD_INTERP_LINEAR && interp <= SHD_INTERP_SMART) ?
                              interp :
                              SHD_INTERP_LINEAR;
      src.extension = (ext >= SHD_IMAGE_EXTENSION_REPEAT && ext <= SHD_IMAGE_EXTENSION_MIRROR) ?
                          ext :
                          SHD_IMAGE_EXTENSION_REPEAT;
      nodes[idx].image_index = int(images.size());
      images.append(src);
    }
    if (node->type_legacy == TEX_NODE_MAP_RANGE && !node->storage) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Map Range: missing settings");
      return idx;
    }
    if (ELEM(node->type_legacy, TEX_NODE_CURVE_RGB, TEX_NODE_CURVE_TIME,
             TEX_NODE_CURVE_FLOAT, TEX_NODE_CURVE_VECTOR)) {
      if (node->storage == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing curve mapping");
        return idx;
      }
    }
    if (node->type_legacy == TEX_NODE_VALTORGB) {
      if (node->storage == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing color ramp");
        return idx;
      }
    }
    if (node->type_legacy >= TEX_NODE_PROC && node->type_legacy < TEX_NODE_PROC_MAX) {
      if (node->storage == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing texture parameters");
        return idx;
      }
    }
    if (node->type_legacy == TEX_NODE_TEXTURE) {
      const tex_gpu_integration::FlatNested &nested = flat_.nested[size_t(flat)];
      if (!nested.valid) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing texture");
        return idx;
      }
      nodes[idx].nested_channel = nested.channel;
      nodes[idx].nested_input = resolve_binding(nested.input, recursion + 1, false, *node);
      if (!ok) {
        return idx;
      }
      nodes[idx].nested_valid = true;
    }

    /* Resolve inputs first so children are emitted before parents. */
    const std::vector<tex_gpu_integration::FlatBinding> &bindings = flat_.inputs[size_t(flat)];
    int sock_index = 0;
    for (const bNodeSocket &sock : node->inputs) {
      if (sock.type == SOCK_CUSTOM) {
        /* Dynamic UI-only sockets such as the Index Switch __extend__ placeholder. */
        nodes[idx].inputs.append(CInput{});
        sock_index++;
        continue;
      }
      if (ELEM(node->type_legacy, TEX_NODE_MAP_RANGE, TEX_NODE_MAPPING, TEX_NODE_TRANSLATE,
               TEX_NODE_VECTOR_ROTATE, TEX_NODE_DILATE_ERODE, TEX_NODE_SCATTER) &&
          (sock.flag & SOCK_UNAVAIL))
      {
        /* Keep socket indices stable without traversing links from a previous mode. */
        nodes[idx].inputs.append(CInput{});
        sock_index++;
        continue;
      }
      if (sock_index >= int(bindings.size())) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Missing resolved input socket");
        return idx;
      }
      CInput in = resolve_binding(bindings[size_t(sock_index)], recursion + 1, allow_params, *node);
      if (!ok) {
        return idx;
      }
      nodes[idx].inputs.append(in);
      sock_index++;
    }

    if (node->type_legacy == TEX_NODE_FLOOD_FILL && nodes[idx].inputs.size() >= 4) {
      if (!nodes[idx].inputs[2].is_const || !nodes[idx].inputs[3].is_const) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE,
             "Bucket Fill Core: Connectivity/Tileable must be constant (socket or group input)");
        return idx;
      }
    }

    for (const bNodeSocket &sock : node->outputs) {
      VType t;
      if (!vtype_from_socket(sock.type, t)) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Unsupported output socket type");
        return idx;
      }
      nodes[idx].outputs.append(t);
    }

    states_[size_t(code)] = 2;
    return idx;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name GLSL code generation
 * \{ */

static std::string glsl_float(const float value)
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

static std::string glsl_bool(const bool value)
{
  return value ? "true" : "false";
}

class CodeGenerator {
 public:
  CodeGenerator(const ProgramBuilder &prog, std::string prefix = "")
      : prog_(prog), prefix_(std::move(prefix))
  {
  }

  bool material_mode() const
  {
    return prog_.material_mode_;
  }

  bool program_uses_shape() const
  {
    for (const CNode &cn : prog_.nodes) {
      if (cn.node != nullptr && cn.node->type_legacy == TEX_NODE_SHAPE) {
        return true;
      }
      if (cn.node != nullptr && cn.node->type_legacy == TEX_NODE_PATTERN &&
          std::clamp(int(cn.node->custom1), 0, int(TEX_PATTERN_MAX) - 1) ==
              int(TEX_PATTERN_MOTIF))
      {
        return true;
      }
    }
    return false;
  }

  std::string generate_compute()
  {
    reset_periodic_usage();
    /* Emit node functions first so the periodic GLSL modules are only appended when the
     * tree actually contains a Tileable node using them. */
    std::string node_src;
    emit_forward_decls(node_src);
    for (int i = 0; i < prog_.nodes.size(); i++) {
      emit_node(i, node_src);
    }

    std::string out;
    out += kTexEvalGlslLib;
    out += material_libraries_source();
    if (program_uses_shape()) {
      out += texture_shape::glsl_library();
    }
    if (used_periodic_math_) {
      out += TEX_LEGACY_PERIODIC_GLSL;
    }
    if (used_periodic_noise_) {
      out += tex_periodic_noise::glsl_library();
    }
    if (used_periodic_voronoi_) {
      out += tex_periodic_voronoi::glsl_library();
    }
    if (used_periodic_musgrave_) {
      out += tex_periodic_musgrave::glsl_library();
    }
    if (used_periodic_marble_wood_) {
      out += tex_periodic_marble_wood::glsl_library();
    }
    if (used_periodic_magic_) {
      out += tex_periodic_magic::glsl_library();
    }
    out += generate_lut_decls();
    out += "\n/* --- Node functions --- */\n";
    out += node_src;

    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x >= int(params[0] + 0.5) || gid.y >= int(params[1] + 0.5)) { return; }\n";
    out += "  float u = (float(gid.x + int(params[2] + 0.5)) + 0.5) / params[4];\n";
    out += "  float v = (float(gid.y + int(params[3] + 0.5)) + 0.5) / params[5];\n";
    out += "  vec3 co = vec3(params[8] + u * (params[9] - params[8]), params[10] + v * "
           "(params[11] - params[10]), params[7]);\n";
    for (int t = 0; t < prog_.targets.size(); t++) {
      const CTarget &tg = prog_.targets[t];
      std::string decls;
      std::string expr;
      emit_target_expr(tg, "co", decls, expr);
      const std::string color_var = "tcolor_t" + std::to_string(t) + "_" +
                                    std::to_string(tmp_counter_++);
      decls += "  vec4 " + color_var + " = " + convert_expr(expr, tg.channel_type, VType::Color) +
               ";\n";
      out += decls;
      if (tg.has_alpha) {
        std::string alpha_decls;
        const std::string alpha_var = read_input(
            tg.alpha, VType::Float, "co", "t" + std::to_string(t) + "_a", alpha_decls);
        out += alpha_decls;
        out += "  " + color_var + ".a = " + alpha_var + ";\n";
      }
      out += "  imageStore(img_output" + std::to_string(t) + ", gid, " + color_var + ");\n";
    }
    out += "}\n";
    return out;
  }

  std::string generate_pass_compute(const std::vector<PassOutputSpec> &outputs)
  {
    reset_periodic_usage();
    std::string node_src;
    emit_forward_decls(node_src);
    for (int i = 0; i < prog_.nodes.size(); i++) {
      emit_node(i, node_src);
    }
    std::string out;
    out += kTexEvalGlslLib;
    out += material_libraries_source();
    if (program_uses_shape()) {
      out += texture_shape::glsl_library();
    }
    if (used_periodic_math_) {
      out += TEX_LEGACY_PERIODIC_GLSL;
    }
    if (used_periodic_noise_) {
      out += tex_periodic_noise::glsl_library();
    }
    if (used_periodic_voronoi_) {
      out += tex_periodic_voronoi::glsl_library();
    }
    if (used_periodic_musgrave_) {
      out += tex_periodic_musgrave::glsl_library();
    }
    if (used_periodic_marble_wood_) {
      out += tex_periodic_marble_wood::glsl_library();
    }
    if (used_periodic_magic_) {
      out += tex_periodic_magic::glsl_library();
    }
    if (!prog_.pass_inputs.is_empty() || dirt_helper_emitted_ || sampling_helper_emitted_) {
      out += tex_gpu_graph::glsl_library();
    }
    out += generate_lut_decls();
    out += "\n/* --- Node functions --- */\n";
    out += node_src;

    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy) + ivec2(0, tex_row_offset);\n";
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      const int halo = std::max(spec.halo, 0);
      const int pad = halo * 2;
      out += "  if (gid.x < int(params[0] + 0.5) + " + std::to_string(pad) +
             " && gid.y < int(params[1] + 0.5) + " + std::to_string(pad) + ") {\n";
      out += "    ivec2 nominal = gid - ivec2(" + std::to_string(halo) + ");\n";
      out += "    float u = (float(nominal.x) + 0.5) / params[0];\n";
      out += "    float v = (float(nominal.y) + 0.5) / params[1];\n";
      out += "    vec3 co = vec3(params[8] + u * (params[9] - params[8]), params[10] + v * "
             "(params[11] - params[10]), params[7]);\n";
      const std::string call = fn_name(spec.local_node, spec.out_socket) + "(co" +
                               call_suffix() + ")";
      std::string decls;
      const std::string raw_var = "traw_p" + std::to_string(k) + "_" +
                                  std::to_string(tmp_counter_++);
      decls += "    " + std::string(glsl_type_name(spec.source_type)) + " " + raw_var + " = " +
               call + ";\n";
      std::string channel_expr = raw_var;
      std::string channel_var = raw_var;
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          channel_var = "tchan_p" + std::to_string(k) + "_" + std::to_string(tmp_counter_++);
          if (spec.source_type == VType::Color && spec.target_channel == VType::Float) {
            decls += "    float " + channel_var + " = dot((" + raw_var +
                     ").rgb, vec3(1.0 / 3.0));\n";
          }
          else {
            decls += "    " + std::string(glsl_type_name(spec.target_channel)) + " " +
                     channel_var + " = " +
                     convert_expr(raw_var, spec.source_type, spec.target_channel) + ";\n";
          }
          channel_expr = channel_var;
        }
        const VType chan_type = spec.target_channel;
        const std::string out_var = "tcolor_p" + std::to_string(k) + "_" +
                                    std::to_string(tmp_counter_++);
        decls += "    vec4 " + out_var + " = " + convert_expr(channel_expr, chan_type, VType::Color) +
                 ";\n";
        out += decls;
        out += "    imageStore(img_output" + std::to_string(k) + ", gid, " + out_var + ");\n";
      }
      else {
        const std::string out_var = "tcolor_p" + std::to_string(k) + "_" +
                                    std::to_string(tmp_counter_++);
        decls += "    vec4 " + out_var + " = " +
                 convert_expr(channel_expr, spec.source_type, VType::Color) + ";\n";
        out += decls;
        out += "    imageStore(img_output" + std::to_string(k) + ", gid, " + out_var + ");\n";
      }
      out += "  }\n";
    }
    out += "}\n";
    return out;
  }

  /** Helper sampling a scalar input at an arbitrary in-domain pixel coordinate, used by the
   * Distance Transform stage 1. Mirrors the pass-input border rules of read_input(). */
  std::string emit_distance_transform_scalar_helper(const CInput &in,
                                                    const std::string &name) const
  {
    std::string body = "float " + name + "(ivec2 px)\n{\n";
    if (in.is_pass_input) {
      const GPassInput &pi = prog_.pass_inputs[in.pass_input_index];
      const std::string sampler = "img_pass" + std::to_string(in.pass_input_index);
      const std::string sample = "bl_ts_sample_pixel_center(" + sampler +
                                 ", vec2(px), ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
                                 std::to_string(pi.halo) + ", " + std::to_string(pi.read) +
                                 ", 0, " + std::to_string(pi.ext_x) + ", " +
                                 std::to_string(pi.ext_y) + ")";
      std::string decoded;
      if (in.type == VType::Color) {
        decoded = "(" + sample + ")";
      }
      else if (in.type == VType::Float) {
        decoded = "(" + sample + ").x";
      }
      else {
        decoded = "(" + sample + ").xyz";
      }
      body += "  return " + convert_expr(decoded, in.type, VType::Float) + ";\n";
    }
    else if (in.is_const) {
      body += "  return " + convert_expr(const_expr(in), in.type, VType::Float) + ";\n";
    }
    else {
      body += "  return 0.0;\n";
    }
    body += "}\n\n";
    return body;
  }

  /** Auto Levels (MSK04): vec4 helper sampling the node Color input at pixel `px` using the
   * materialized pass input contract (whole image, nearest) or a constant value. */
  std::string emit_auto_levels_input_helper(const CInput &in, const std::string &name) const
  {
    std::string body = "vec4 " + name + "(ivec2 px)\n{\n";
    if (in.is_pass_input) {
      const GPassInput &pi = prog_.pass_inputs[in.pass_input_index];
      const std::string sampler = "img_pass" + std::to_string(in.pass_input_index);
      const std::string sample = "bl_ts_sample_pixel_center(" + sampler +
                                 ", vec2(px), ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
                                 std::to_string(pi.halo) + ", " + std::to_string(pi.read) + ", " +
                                 std::to_string(pi.interpolation) + ", " +
                                 std::to_string(pi.ext_x) + ", " + std::to_string(pi.ext_y) + ")";
      std::string decoded;
      if (in.type == VType::Color) {
        decoded = "(" + sample + ")";
      }
      else if (in.type == VType::Float) {
        decoded = "(" + sample + ").x";
      }
      else {
        decoded = "((" + sample + ").xyz - vec3(0.5)) * 2.0";
      }
      body += "  return " + convert_expr(decoded, in.type, VType::Color) + ";\n";
    }
    else if (in.is_const) {
      body += "  return " + convert_expr(const_expr(in), in.type, VType::Color) + ";\n";
    }
    else {
      body += "  return vec4(0.0, 0.0, 0.0, 1.0);\n";
    }
    body += "}\n\n";
    return body;
  }

  /** Auto Levels (MSK04) reduce stage 1: every invocation reduces one 8x8 pixel block and
   * writes its block minimum RGB to img_output0 and maximum RGB to img_output1. In Luminance
   * mode both store the scalar luminance range in all three channels. */
  std::string generate_auto_levels_reduce(const bool luminance)
  {
    const CNode &cn = prog_.nodes[0];
    const CInput in0 = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    out += emit_auto_levels_input_helper(in0, "al_input_at");
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  ivec2 blocks = ivec2((dims.x + 7) / 8, (dims.y + 7) / 8);\n";
    out += "  if (gid.x >= blocks.x || gid.y >= blocks.y) { return; }\n";
    out += "  vec3 mn = vec3(1e30);\n";
    out += "  vec3 mx = vec3(-1e30);\n";
    out += "  for (int ly = 0; ly < 8; ly++) {\n";
    out += "    int py = gid.y * 8 + ly;\n";
    out += "    if (py >= dims.y) { break; }\n";
    out += "    for (int lx = 0; lx < 8; lx++) {\n";
    out += "      int px = gid.x * 8 + lx;\n";
    out += "      if (px >= dims.x) { break; }\n";
    out += "      vec4 v = al_input_at(ivec2(px, py));\n";
    if (luminance) {
      out += "      float l = dot(v.rgb, vec3(params[12], "
             "params[13], params[14]));\n";
      out += "      mn = min(mn, vec3(l));\n";
      out += "      mx = max(mx, vec3(l));\n";
    }
    else {
      out += "      mn = min(mn, v.rgb);\n";
      out += "      mx = max(mx, v.rgb);\n";
    }
    out += "    }\n";
    out += "  }\n";
    out += "  imageStore(img_output0, gid, vec4(mn, 0.0));\n";
    out += "  imageStore(img_output1, gid, vec4(mx, 0.0));\n";
    out += "}\n";
    return out;
  }

  /** Auto Levels (MSK04) reduce stage 2: one thread combines all block extrema from the two
   * scratch textures (img_pass0 minimum, img_pass1 maximum) into 1x1 global textures. */
  std::string generate_auto_levels_finalize()
  {
    std::string out;
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x != 0 || gid.y != 0) { return; }\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  ivec2 blocks = ivec2((dims.x + 7) / 8, (dims.y + 7) / 8);\n";
    out += "  vec3 mn = vec3(1e30);\n";
    out += "  vec3 mx = vec3(-1e30);\n";
    out += "  for (int by = 0; by < blocks.y; by++) {\n";
    out += "    for (int bx = 0; bx < blocks.x; bx++) {\n";
    out += "      ivec2 bp = ivec2(bx, by);\n";
    out += "      mn = min(mn, texelFetch(img_pass0, bp, 0).rgb);\n";
    out += "      mx = max(mx, texelFetch(img_pass1, bp, 0).rgb);\n";
    out += "    }\n";
    out += "  }\n";
    out += "  imageStore(img_output0, ivec2(0), vec4(mn, 0.0));\n";
    out += "  imageStore(img_output1, ivec2(0), vec4(mx, 0.0));\n";
    out += "}\n";
    return out;
  }

  /** Auto Levels (MSK04) apply stage: samples the input pixel plus the two global extrema
   * textures (pass inputs after the original inputs) and writes every pass output. */
  std::string generate_auto_levels_apply(const std::vector<PassOutputSpec> &outputs,
                                         const bool luminance,
                                         const bool clamp_output)
  {
    const CNode &cn = prog_.nodes[0];
    const CInput in0 = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    const int min_slot = int(prog_.pass_inputs.size());
    const int max_slot = min_slot + 1;
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    out += emit_auto_levels_input_helper(in0, "al_input_at");
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  vec4 src = al_input_at(gid);\n";
    out += "  vec4 al_out = src;\n";
    out += "  vec3 mn = texelFetch(img_pass" + std::to_string(min_slot) +
           ", ivec2(0), 0).rgb;\n";
    out += "  vec3 mx = texelFetch(img_pass" + std::to_string(max_slot) +
           ", ivec2(0), 0).rgb;\n";
    if (luminance) {
      out += "  float span = mx.x - mn.x;\n";
      out += "  if (span > " + glsl_float(1e-6f) + " && span < " + glsl_float(1e30f) + ") {\n";
      out += "    al_out.rgb = (src.rgb - vec3(mn.x)) / span;\n";
      if (clamp_output) {
        out += "    al_out.rgb = clamp(al_out.rgb, 0.0, 1.0);\n";
      }
      out += "  }\n";
    }
    else {
      out += "  vec3 span = mx - mn;\n";
      out += "  for (int c = 0; c < 3; c++) {\n";
      out += "    if (span[c] > " + glsl_float(1e-6f) + " && span[c] < " + glsl_float(1e30f) +
             ") {\n";
      out += "      al_out[c] = (src[c] - mn[c]) / span[c];\n";
      if (clamp_output) {
        out += "      al_out[c] = clamp(al_out[c], 0.0, 1.0);\n";
      }
      out += "    }\n";
      out += "  }\n";
    }
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      std::string expr = "al_out";
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          expr = convert_expr(expr, spec.source_type, spec.target_channel);
        }
        expr = convert_expr(expr, spec.target_channel, VType::Color);
      }
      else {
        expr = convert_expr(expr, spec.source_type, VType::Color);
      }
      out += "  imageStore(img_output" + std::to_string(k) + ", gid, " + expr + ");\n";
    }
    out += "}\n";
    return out;
  }

  /** BF-P5 stage 1 fast path: one invocation per row computes the
   * exact horizontal squared distances in O(W) total instead of rescanning the row from every
   * pixel. Unsigned mode fills each gap between consecutive foreground seeds choosing the
   * nearer side (left on ties, matching the reference scan order); signed mode processes runs
   * of equal class, where the nearest opposite seed is an adjacent run border. The per-class
   * seed stored in signed mode is therefore the true nearest opposite seed (the reference
   * scan kept a single shared slot). Tileable mode treats the row as a circle. Dispatched
   * with one thread per row (gid.x == row); see the DT pass in exec(). */
  std::string generate_distance_transform_stage1_fast()
  {
    const CNode &cn = prog_.nodes[0];
    const int tileable = (cn.node->custom2 & TEX_TILE_ON) ? 1 : 0;
    const int signed_mode = (cn.node->custom2 & TEX_DT_SIGNED) ? 1 : 0;
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    const CInput mask_in = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    const CInput tvr_in = cn.inputs.size() > 1 ? cn.inputs[1] : CInput{};
    out += emit_distance_transform_scalar_helper(mask_in, "dt_mask_at");
    out += emit_distance_transform_scalar_helper(tvr_in, "dt_threshold_at");
    out += "bool dt_is_seed(ivec2 px) { return dt_mask_at(px) > dt_threshold_at(px); }\n";
    out += "void main()\n{\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  int y = int(gl_GlobalInvocationID.x);\n";
    out += "  if (y >= dims.y || dims.x <= 0) { return; }\n";
    out += "  int W = dims.x;\n";
    if (!signed_mode) {
      if (tileable) {
        out += "  int prev = -1; int first = -1;\n";
        out += "  for (int x = 0; x < W; x++) {\n";
        out += "    if (dt_is_seed(ivec2(x, y))) {\n";
        out += "      if (first < 0) { first = x; }\n";
        out += "      if (prev >= 0) {\n";
        out += "        for (int px = prev + 1; px < x; px++) { int dl = px - prev; "
               "int dr = x - px;\n";
        out += "          if (dl <= dr) { imageStore(img_output0, ivec2(px, y), "
               "vec4(float(dl * dl), float(prev), 0.0, 0.0)); }\n";
        out += "          else { imageStore(img_output0, ivec2(px, y), vec4(float(dr * dr), "
               "float(x), 0.0, 0.0)); } }\n";
        out += "      }\n";
        out += "      imageStore(img_output0, ivec2(x, y), vec4(0.0, float(x), 0.0, 0.0));\n";
        out += "      prev = x;\n";
        out += "    }\n";
        out += "  }\n";
        out += "  if (prev < 0) {\n";
        out += "    for (int px = 0; px < W; px++) { imageStore(img_output0, ivec2(px, y), "
               "vec4(-1.0, float(px), 0.0, 0.0)); }\n";
        out += "  } else {\n";
        out += "    for (int pu = prev + 1; pu < first + W; pu++) { int px = pu < W ? pu : pu - W; "
               "int dl = pu - prev; int dr = first + W - pu;\n";
        out += "      if (dl <= dr) { imageStore(img_output0, ivec2(px, y), "
               "vec4(float(dl * dl), float(prev), 0.0, 0.0)); }\n";
        out += "      else { imageStore(img_output0, ivec2(px, y), vec4(float(dr * dr), "
               "float(first), 0.0, 0.0)); } }\n";
        out += "  }\n";
      }
      else {
        out += "  int prev = -1;\n";
        out += "  for (int x = 0; x < W; x++) {\n";
        out += "    if (dt_is_seed(ivec2(x, y))) {\n";
        out += "      if (prev < 0) {\n";
        out += "        for (int px = 0; px < x; px++) { int d = x - px; "
               "imageStore(img_output0, ivec2(px, y), vec4(float(d * d), float(x), 0.0, 0.0)); }\n";
        out += "      } else {\n";
        out += "        for (int px = prev + 1; px < x; px++) { int dl = px - prev; "
               "int dr = x - px;\n";
        out += "          if (dl <= dr) { imageStore(img_output0, ivec2(px, y), "
               "vec4(float(dl * dl), float(prev), 0.0, 0.0)); }\n";
        out += "          else { imageStore(img_output0, ivec2(px, y), vec4(float(dr * dr), "
               "float(x), 0.0, 0.0)); } }\n";
        out += "      }\n";
        out += "      imageStore(img_output0, ivec2(x, y), vec4(0.0, float(x), 0.0, 0.0));\n";
        out += "      prev = x;\n";
        out += "    }\n";
        out += "  }\n";
        out += "  if (prev < 0) {\n";
        out += "    for (int px = 0; px < W; px++) { imageStore(img_output0, ivec2(px, y), "
               "vec4(-1.0, float(px), 0.0, 0.0)); }\n";
        out += "  } else {\n";
        out += "    for (int px = prev + 1; px < W; px++) { int d = px - prev; "
               "imageStore(img_output0, ivec2(px, y), vec4(float(d * d), float(prev), 0.0, 0.0)); }\n";
        out += "  }\n";
      }
    }
    else {
      /* Signed: runs of equal class. Tileable starts at a class boundary so runs never wrap;
       * coordinates run unwrapped in [start, start+W). */
      out += "  bool class0 = dt_is_seed(ivec2(0, y));\n";
      out += "  int start = 0; bool is_uniform = true;\n";
      if (tileable) {
        out += "  for (int x = 1; x < W; x++) { if (dt_is_seed(ivec2(x, y)) != class0) "
               "{ start = x; is_uniform = false; break; } }\n";
      }
      else {
        out += "  is_uniform = false;\n";
      }
      out += "  if (is_uniform) {\n";
      out += "    for (int px = 0; px < W; px++) { imageStore(img_output0, ivec2(px, y), "
             "class0 ? vec4(0.0, -1.0, 1.0, float(px)) : vec4(-1.0, 0.0, 0.0, float(px))); }\n";
      out += "  } else {\n";
      out += "    int end = start + W;\n";
      out += "    int a = start;\n";
      out += "    bool run_fg = dt_is_seed(ivec2(start % W, y));\n";
      out += "    for (int pu = start + 1; pu <= end; pu++) {\n";
      out += "      bool cur_fg = pu < end ? dt_is_seed(ivec2(pu % W, y)) : !run_fg;\n";
      out += "      if (pu == end || cur_fg != run_fg) {\n";
      out += "        int left_opp = a - 1; int right_opp = pu;\n";
      out += "        for (int q = a; q < pu; q++) { int px = q % W;\n";
      if (tileable) {
        out += "          int dl = q - left_opp; int dr = right_opp - q;\n";
        out += "          float gopp; int oppx;\n";
        out += "          if (dl <= dr) { gopp = float(dl * dl); oppx = left_opp % W; } else { gopp = "
               "float(dr * dr); oppx = right_opp % W; }\n";
      }
      else {
        out += "          bool has_l = left_opp >= 0; bool has_r = right_opp < W;\n";
        out += "          int dl = has_l ? q - left_opp : 0x7fffffff; int dr = has_r ? right_opp - q : "
               "0x7fffffff;\n";
        out += "          float gopp; int oppx;\n";
        out += "          if (!has_l && !has_r) { gopp = -1.0; oppx = px; }\n";
        out += "          else if (dl <= dr) { gopp = float(dl * dl); oppx = left_opp; } else { gopp = "
               "float(dr * dr); oppx = right_opp; }\n";
      }
      out += "          if (run_fg) { imageStore(img_output0, ivec2(px, y), vec4(0.0, gopp, 1.0, "
             "float(oppx))); }\n";
      out += "          else { imageStore(img_output0, ivec2(px, y), vec4(gopp, 0.0, 0.0, "
             "float(oppx))); }\n";
      out += "        }\n";
      out += "        a = pu; run_fg = cur_fg;\n";
      out += "      }\n";
      out += "    }\n";
      out += "  }\n";
    }
    out += "}\n";
    return out;
  }

  /** Distance Transform (DST01) stage 1: exact horizontal squared distance to the nearest
   * foreground seed per pixel, stored in img_output0. In signed mode it stores both squared
   * horizontal distances in img_output0 (x: nearest foreground, y: nearest background, negative
   * when absent) together with the pixel class in z, so stage 2 can pick the opposite class. */
  std::string generate_distance_transform_stage1()
  {
    const CNode &cn = prog_.nodes[0];
    const int tileable = (cn.node->custom2 & TEX_TILE_ON) ? 1 : 0;
    const int signed_mode = (cn.node->custom2 & TEX_DT_SIGNED) ? 1 : 0;
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    const CInput mask_in = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    const CInput tvr_in = cn.inputs.size() > 1 ? cn.inputs[1] : CInput{};
    out += emit_distance_transform_scalar_helper(mask_in, "dt_mask_at");
    out += emit_distance_transform_scalar_helper(tvr_in, "dt_threshold_at");
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  int W = dims.x;\n";
    out += "  float thr = dt_threshold_at(gid);\n";
    if (!signed_mode) {
      out += "  float g = -1.0; int seed_x = gid.x;\n";
      out += "  if (dt_mask_at(gid) > thr) { g = 0.0; }\n";
      if (tileable) {
        out += "  else {\n";
        out += "    int maxd = W / 2;\n";
        out += "    for (int d = 1; d <= maxd; d++) {\n";
        out += "      int xl = gid.x - d; if (xl < 0) { xl += W; }\n";
        out += "      int xr = gid.x + d; if (xr >= W) { xr -= W; }\n";
        out += "      bool left = dt_mask_at(ivec2(xl, gid.y)) > thr;\n";
        out += "      if (left || dt_mask_at(ivec2(xr, gid.y)) > thr) "
               "{ g = float(d * d); seed_x = left ? xl : xr; break; }\n";
        out += "    }\n";
        out += "  }\n";
      }
      else {
        out += "  else {\n";
        out += "    for (int d = 1; d < W; d++) {\n";
        out += "      bool found = false;\n";
        out += "      if (gid.x - d >= 0 && dt_mask_at(ivec2(gid.x - d, gid.y)) > thr) { found = "
               "true; seed_x = gid.x - d; }\n";
        out += "      if (!found && gid.x + d < W && dt_mask_at(ivec2(gid.x + d, gid.y)) > thr) { "
               "found = true; seed_x = gid.x + d; }\n";
        out += "      if (found) { g = float(d * d); break; }\n";
        out += "      if (gid.x - d < 0 && gid.x + d >= W) { break; }\n";
        out += "    }\n";
        out += "  }\n";
      }
      out += "  imageStore(img_output0, gid, vec4(g, float(seed_x), 0.0, 0.0));\n";
    }
    else {
      out += "  bool fg = dt_mask_at(gid) > thr;\n";
      out += "  int opposite_x = gid.x;\n";
      out += "  float g_fg = fg ? 0.0 : -1.0;\n";
      out += "  float g_bg = fg ? -1.0 : 0.0;\n";
      if (tileable) {
        out += "  int maxd = W / 2;\n";
        out += "  for (int d = 1; d <= maxd && (g_fg < 0.0 || g_bg < 0.0); d++) {\n";
        out += "    int xl = gid.x - d; if (xl < 0) { xl += W; }\n";
        out += "    int xr = gid.x + d; if (xr >= W) { xr -= W; }\n";
        out += "    bool sl = dt_mask_at(ivec2(xl, gid.y)) > thr;\n";
        out += "    if (sl && g_fg < 0.0) { g_fg = float(d * d); opposite_x = xl; }\n";
        out += "    if (!sl && g_bg < 0.0) { g_bg = float(d * d); opposite_x = xl; }\n";
        out += "    if (xr != xl) {\n";
        out += "      bool sr = dt_mask_at(ivec2(xr, gid.y)) > thr;\n";
        out += "      if (sr && g_fg < 0.0) { g_fg = float(d * d); opposite_x = xr; }\n";
        out += "      if (!sr && g_bg < 0.0) { g_bg = float(d * d); opposite_x = xr; }\n";
        out += "    }\n";
        out += "  }\n";
      }
      else {
        out += "  for (int d = 1; d < W && (g_fg < 0.0 || g_bg < 0.0); d++) {\n";
        out += "    bool inside_range = false;\n";
        out += "    if (gid.x - d >= 0) {\n";
        out += "      inside_range = true;\n";
        out += "      bool sl = dt_mask_at(ivec2(gid.x - d, gid.y)) > thr;\n";
        out += "      if (sl && g_fg < 0.0) { g_fg = float(d * d); opposite_x = gid.x - d; }\n";
        out += "      if (!sl && g_bg < 0.0) { g_bg = float(d * d); opposite_x = gid.x - d; }\n";
        out += "    }\n";
        out += "    if (gid.x + d < W) {\n";
        out += "      inside_range = true;\n";
        out += "      bool sr = dt_mask_at(ivec2(gid.x + d, gid.y)) > thr;\n";
        out += "      if (sr && g_fg < 0.0) { g_fg = float(d * d); opposite_x = gid.x + d; }\n";
        out += "      if (!sr && g_bg < 0.0) { g_bg = float(d * d); opposite_x = gid.x + d; }\n";
        out += "    }\n";
        out += "    if (!inside_range) { break; }\n";
        out += "  }\n";
      }
      out += "  imageStore(img_output0, gid, vec4(g_fg, g_bg, fg ? 1.0 : 0.0, float(opposite_x)));\n";
    }
    out += "}\n";
    return out;
  }

  /** Distance Transform (DST01) stage 2: combine the horizontal squared distances of all rows
   * (read from the scratch texture bound to img_pass0) into the exact Euclidean distance and
   * write every pass output. In signed mode the scratch holds both classes (x foreground,
   * y background) and the result takes the negative distance to the opposite class when the
   * pixel is inside the mask and the positive distance otherwise. */
  std::string generate_distance_transform_stage2(const std::vector<PassOutputSpec> &outputs)
  {
    const CNode &cn = prog_.nodes[0];
    const int tileable = (cn.node->custom2 & TEX_TILE_ON) ? 1 : 0;
    const int signed_mode = (cn.node->custom2 & TEX_DT_SIGNED) ? 1 : 0;
    const bool subpixel = signed_mode && (cn.node->custom2 & TEX_DT_SUBPIXEL) != 0;
    const int units = cn.node->custom1 & 0x3;
    const std::string seed_x = subpixel ? "int(s.w)" : "int(s.y)";
    const std::string comp = signed_mode ? "(fg ? s.y : s.x)" : "s.x";
    std::string out;
    const bool nearest = std::any_of(outputs.begin(), outputs.end(), [](const PassOutputSpec &spec) {
      return spec.out_socket == 1;
    });
    if (nearest || subpixel) {
      out += tex_gpu_graph::glsl_library();
    }
    if (nearest) {
      out += emit_flood_fill_color_helper(cn.inputs[3], "dt_source_at", 1);
    }

    if (subpixel) {
      out += emit_flood_fill_scalar_helper(cn.inputs[0], "dt_refine_mask_at", 1);
      out += emit_flood_fill_scalar_helper(cn.inputs[1], "dt_refine_threshold_at", 1);
      out += R"GLSL(
float dt_refine_contour(ivec2 pixel, ivec2 seed, ivec2 dims, bool wrap, float best)
{
  if (wrap) {
    ivec2 delta = seed - pixel + dims / 2;
    seed = pixel + (delta % dims + dims) % dims - dims / 2;
  }
  const ivec2 corner[4] = ivec2[4](ivec2(0, 0), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1));
  float threshold = dt_refine_threshold_at(pixel);
  for (int y = -1; y <= 0; y++) {
    for (int x = -1; x <= 0; x++) {
      ivec2 cell = seed + ivec2(x, y);
      float field[4];
      for (int i = 0; i < 4; i++) {
        ivec2 p = cell + corner[i];
        p = wrap ? (p % dims + dims) % dims : clamp(p, ivec2(0), dims - 1);
        field[i] = dt_refine_mask_at(p) - threshold;
      }
      vec2 crossings[4];
      int count = 0;
      for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        if ((field[i] > 0.0) != (field[j] > 0.0)) {
          float t = field[i] / (field[i] - field[j]);
          crossings[count++] = vec2(cell - pixel + corner[i]) +
                               t * vec2(corner[j] - corner[i]);
        }
      }
      bool alternate = count == 4 && ((field[0] > 0.0) ==
                       (field[0] + field[1] + field[2] + field[3] > 0.0));
      for (int i = 0; i < count; i += 2) {
        int a = (i + (alternate ? 1 : 0)) % 4;
        vec2 point = crossings[a];
        vec2 ray = crossings[(a + 1) % 4] - point;
        float length_sq = dot(ray, ray);
        if (length_sq > 0.0) {
          point += ray * clamp(-dot(point, ray) / length_sq, 0.0, 1.0);
        }
        best = min(best, dot(point, point));
      }
    }
  }
  return best;
}
)GLSL";
    }
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  int W = dims.x;\n";
    out += "  int H = dims.y;\n";
    out += "  int x = gid.x;\n";
    out += "  int y = gid.y;\n";
    if (signed_mode) {
      out += "  bool fg = texelFetch(img_pass0, ivec2(x, y), 0).z > 0.5;\n";
    }
    out += "  float best = 1e30; ivec2 seed = ivec2(0);\n";
    if (tileable) {
      out += "  int maxd = H / 2;\n";
      out += "  for (int d = 0; d <= maxd; d++) {\n";
      out += "    float dd = float(d * d);\n";
      out += "    if (dd >= best) { break; }\n";
      out += "    int r0 = y - d; if (r0 < 0) { r0 += H; }\n";
      out += "    vec4 s = texelFetch(img_pass0, ivec2(x, r0), 0);\n";
      out += "    float g0 = " + comp + ";\n";
      out += "    if (g0 >= 0.0 && g0 + dd < best) { best = g0 + dd; seed = ivec2(g0 == 0.0 ? x : " + seed_x + ", r0); }\n";
      out += "    if (d > 0) {\n";
      out += "      int r1 = y + d; if (r1 >= H) { r1 -= H; }\n";
      out += "      if (r1 != r0) {\n";
      out += "        vec4 s = texelFetch(img_pass0, ivec2(x, r1), 0);\n";
      out += "        float g1 = " + comp + ";\n";
      out += "        if (g1 >= 0.0 && g1 + dd < best) { best = g1 + dd; seed = ivec2(g1 == 0.0 ? x : " + seed_x + ", r1); }\n";
      out += "      }\n";
      out += "    }\n";
      out += "  }\n";
    }
    else {
      out += "  for (int d = 0; d < H; d++) {\n";
      out += "    float dd = float(d * d);\n";
      out += "    if (dd >= best) { break; }\n";
      out += "    if (y - d >= 0) {\n";
      out += "      vec4 s = texelFetch(img_pass0, ivec2(x, y - d), 0);\n";
      out += "      float g0 = " + comp + ";\n";
      out += "      if (g0 >= 0.0 && g0 + dd < best) { best = g0 + dd; seed = ivec2(g0 == 0.0 ? x : " + seed_x + ", y - d); }\n";
      out += "    }\n";
      out += "    if (d > 0 && y + d < H) {\n";
      out += "      vec4 s = texelFetch(img_pass0, ivec2(x, y + d), 0);\n";
      out += "      float g1 = " + comp + ";\n";
      out += "      if (g1 >= 0.0 && g1 + dd < best) { best = g1 + dd; seed = ivec2(g1 == 0.0 ? x : " + seed_x + ", y + d); }\n";
      out += "    }\n";
      out += "    if (y - d < 0 && y + d >= H) { break; }\n";
      out += "  }\n";
    }
    out += "  float fw = float(max(W, 1));\n";
    out += "  float fh = float(max(H, 1));\n";
    if (tileable) {
      out += "  float limit = 0.5 * sqrt(fw * fw + fh * fh);\n";
    }
    else {
      out += "  float dx = float(max(W - 1, 0));\n";
      out += "  float dy = float(max(H - 1, 0));\n";
      out += "  float limit = sqrt(dx * dx + dy * dy);\n";
    }
    if (subpixel) {
      out += "  if (best < 1e29) { best = dt_refine_contour(gid, seed, dims, " +
             std::string(tileable ? "true" : "false") + ", best); }\n";
    }
    out += "  float dist = (best < 1e29) ? sqrt(best) : limit;\n";
    if (units == 1) {
      out += "  dist = (limit > 1e-6) ? (dist / limit) : 0.0;\n";
    }
    if (signed_mode) {
      out += "  float dt_dist = fg ? -dist : dist;\n";
    }
    else {
      out += "  float dt_dist = dist;\n";
    }
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      std::string expr = spec.out_socket == 1 ?
                             "(best < 1e29 ? dt_source_at(seed) : vec4(0, 0, 0, 1))" :
                             "dt_dist";
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          expr = convert_expr(expr, spec.source_type, spec.target_channel);
        }
        expr = convert_expr(expr, spec.target_channel, VType::Color);
      }
      else {
        expr = convert_expr(expr, spec.source_type, VType::Color);
      }
      out += "  imageStore(img_output" + std::to_string(k) + ", gid, " + expr + ");\n";
    }
    out += "}\n";
    return out;
  }

  /** BF-P5 stage 2 fast path (Distance output only): one invocation per column computes the
   * exact vertical minimum of `g + dy^2` for every row with the divide-and-conquer optimisation
   * (the quadratic cost is Monge, so the smallest argmin is monotone in y). The candidate values
   * are the same float sums the per-pixel scan evaluates, so the minimum --- and therefore the
   * stored distance --- is identical. Tileable mode runs the same divide-and-conquer on the
   * tripled column (candidates [0, 3H), queries [H, 2H)): each row class has a representative
   * within H/2 of every query and the closest one carries the toroidal dy, so the unconstrained
   * tripled minimum equals the toroidal minimum. (Windowed monotonicity does NOT hold on the
   * torus --- verified with counterexamples --- hence the tripling; a doubled column misses
   * the wrap-around representative for rows near the far edge.) Dispatched with one thread
   * per column (gid.x == x). */
  std::string generate_distance_transform_stage2_fast_column(
      const std::vector<PassOutputSpec> &outputs)
  {
    const CNode &cn = prog_.nodes[0];
    const int signed_mode = (cn.node->custom2 & TEX_DT_SIGNED) ? 1 : 0;
    const int tileable = (cn.node->custom2 & TEX_TILE_ON) ? 1 : 0;
    const int units = cn.node->custom1 & 0x3;
    std::string out;
    out += "void main()\n{\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  int x = int(gl_GlobalInvocationID.x);\n";
    out += "  if (x >= dims.x) { return; }\n";
    out += "  int W = dims.x; int H = dims.y;\n";
    if (tileable) {
      out += "  float fw = float(max(W, 1)); float fh = float(max(H, 1));\n";
      out += "  float limit = 0.5 * sqrt(fw * fw + fh * fh);\n";
    }
    else {
      out += "  float dxl = float(max(W - 1, 0)); float dyl = float(max(H - 1, 0));\n";
      out += "  float limit = sqrt(dxl * dxl + dyl * dyl);\n";
    }
    /* Signed mode needs one sweep per class: the candidate array switches with the query
     * class (s.x for background queries, s.y for foreground), so argmin monotonicity only
     * holds within each sweep. Each sweep stores only pixels of its own class. */
    for (int sweep = 0; sweep < (signed_mode ? 2 : 1); sweep++) {
      const std::string comp = (signed_mode && sweep == 1) ? "s.y" : "s.x";
      const std::string store_cond = !signed_mode ? std::string() : (sweep == 1 ? "fg" : "!fg");
      out += "  {\n";
      out += "  int st_y0[64]; int st_y1[64]; int st_r0[64]; int st_r1[64]; int sp = 0;\n";
      if (tileable) {
        out += "  st_y0[0] = H; st_y1[0] = 2 * H - 1; st_r0[0] = 0; st_r1[0] = 3 * H - 1; sp = 1;\n";
      }
      else {
        out += "  st_y0[0] = 0; st_y1[0] = H - 1; st_r0[0] = 0; st_r1[0] = H - 1; sp = 1;\n";
      }
      /* Column minimum of the candidate array: lower bound gmin + dy^2 for every candidate,
       * used to prune the outward scan below. Float addition is monotone, so pruning with
       * `fl(gmin + dy^2) > best` never discards a candidate that could tie or beat best. */
      out += "  float gmin = 1e30;\n";
      out += tileable ? "  for (int r = 0; r < 3 * H; r++) {\n"
                      : "  for (int r = 0; r < H; r++) {\n";
      out += tileable
                 ? "    vec4 s = texelFetch(img_pass0, ivec2(x, r < H ? r : (r < 2 * H ? r - H : r - 2 * H)), 0);\n"
                 : "    vec4 s = texelFetch(img_pass0, ivec2(x, r), 0);\n";
      out += "    float g0 = " + comp + "; if (g0 >= 0.0 && g0 < gmin) { gmin = g0; }\n";
      out += "  }\n";
      out += "  while (sp > 0) {\n";
      out += "    sp--; int y0 = st_y0[sp]; int y1 = st_y1[sp]; int rlo = st_r0[sp]; "
             "int rhi = st_r1[sp];\n";
      out += "    if (y0 > y1) { continue; }\n";
      out += "    int mid = (y0 + y1) / 2;\n";
      if (signed_mode) {
        out += tileable ? "    bool fg = texelFetch(img_pass0, ivec2(x, mid - H), 0).z > 0.5;\n"
                        : "    bool fg = texelFetch(img_pass0, ivec2(x, mid), 0).z > 0.5;\n";
      }
      out += "    float best = 1e30; int br = rlo;\n";
      /* Outward scan from mid: near candidates are evaluated first so `best` drops fast and
       * the gmin lower-bound prune (per side, dy only grows) cuts the fetch count. Dense
       * columns (tiny distances) therefore cost ~O(best) like the reference early-break scan,
       * while sparse columns keep the divide-and-conquer bound. Ties still resolve to the
       * smallest argmin (explicit r < br check), which the recursion bounds rely on. */
      /* The D&C range may exclude mid itself (bounds from neighbours), so the outward scan
       * starts at clamp(mid, rlo, rhi); the lower-bound prune may only break a side once the
       * scan moves away from mid (dy then grows monotonically), otherwise it just skips. */
      out += "    int cen = clamp(mid, rlo, rhi);\n";
      out += "    int rmaxd = max(cen - rlo, rhi - cen);\n";
      out += "    bool side_lo = true; bool side_hi = true;\n";
      out += "    for (int d = 0; d <= rmaxd && (side_lo || side_hi); d++) {\n";
      out += "      for (int sd = 0; sd < 2; sd++) {\n";
      out += "        if (sd == 0 && !side_lo) { continue; }\n";
      out += "        if (sd == 1 && (d == 0 || !side_hi)) { continue; }\n";
      out += "        int r = (sd == 0) ? cen - d : cen + d;\n";
      out += "        if (r < rlo || r > rhi) { if (sd == 0) { side_lo = false; } else { side_hi = false; } continue; }\n";
      out += "        int dy = abs(mid - r); float lb = gmin + float(dy * dy);\n";
      out += "        if (lb > best) { if ((sd == 0 && r <= mid) || (sd == 1 && r >= mid)) { if (sd == 0) { side_lo = false; } else { side_hi = false; } } continue; }\n";
      out += tileable
                 ? "        vec4 s = texelFetch(img_pass0, ivec2(x, r < H ? r : (r < 2 * H ? r - H : r - 2 * H)), 0);\n"
                 : "        vec4 s = texelFetch(img_pass0, ivec2(x, r), 0);\n";
      out += "        float g = " + comp + ";\n";
      out += "        if (g >= 0.0) { float v = g + float(dy * dy); if (v < best || (v == best && r < br)) { best = v; br = r; } }\n";
      out += "      }\n";
      out += "    }\n";
      out += "    float dist = (best < 1e29) ? sqrt(best) : limit;\n";
      if (units == 1) {
        out += "    dist = (limit > 1e-6) ? (dist / limit) : 0.0;\n";
      }
      if (signed_mode) {
        out += "    float dt_dist = fg ? -dist : dist;\n";
      }
      else {
        out += "    float dt_dist = dist;\n";
      }
      for (size_t k = 0; k < outputs.size(); k++) {
        const PassOutputSpec &spec = outputs[k];
        std::string expr = "dt_dist";
        if (spec.is_target) {
          if (spec.source_type != spec.target_channel) {
            expr = convert_expr(expr, spec.source_type, spec.target_channel);
          }
          expr = convert_expr(expr, spec.target_channel, VType::Color);
        }
        else {
          expr = convert_expr(expr, spec.source_type, VType::Color);
        }
        const std::string store_line =
            "imageStore(img_output" + std::to_string(k) + ", ivec2(x, " +
            (tileable ? std::string("mid - H") : std::string("mid")) + "), " + expr + ");";
        if (store_cond.empty()) {
          out += "    " + store_line + "\n";
        }
        else {
          out += "    if (" + store_cond + ") { " + store_line + " }\n";
        }
      }
      out += "    st_y0[sp] = mid + 1; st_y1[sp] = y1; st_r0[sp] = br; st_r1[sp] = rhi; sp++;\n";
      out += "    st_y0[sp] = y0; st_y1[sp] = mid - 1; st_r0[sp] = rlo; st_r1[sp] = br; sp++;\n";
      out += "  }\n";
      out += "  }\n";
    }
    out += "}\n";
    return out;
  }

  /** Flood Fill (REG01): scalar helper for pass inputs / constants sampled at pixel `px`. */
  std::string emit_flood_fill_scalar_helper(const CInput &in,
                                            const std::string &name,
                                            const int sampler_offset = 0) const
  {
    std::string body = "float " + name + "(ivec2 px)\n{\n";
    if (in.is_pass_input) {
      const GPassInput &pi = prog_.pass_inputs[in.pass_input_index];
      const std::string sampler =
          "img_pass" + std::to_string(sampler_offset + in.pass_input_index);
      const std::string sample = "bl_ts_sample_pixel_center(" + sampler +
                                 ", vec2(px), ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
                                 std::to_string(pi.halo) + ", " + std::to_string(pi.read) +
                                 ", 0, " + std::to_string(pi.ext_x) + ", " +
                                 std::to_string(pi.ext_y) + ")";
      std::string decoded;
      if (in.type == VType::Color) {
        decoded = "(" + sample + ")";
      }
      else if (in.type == VType::Float) {
        decoded = "(" + sample + ").x";
      }
      else {
        decoded = "(" + sample + ").xyz";
      }
      body += "  return " + convert_expr(decoded, in.type, VType::Float) + ";\n";
    }
    else if (in.is_const) {
      body += "  return " + convert_expr(const_expr(in), in.type, VType::Float) + ";\n";
    }
    else {
      body += "  return 0.0;\n";
    }
    body += "}\n\n";
    return body;
  }

  static float ff_param_default(const bNode *node, const int index, const float fallback)
  {
    if (node == nullptr) {
      return fallback;
    }
    const bNodeSocket *sock = static_cast<const bNodeSocket *>(node->inputs.first());
    for (int i = 0; sock != nullptr && i < index; i++) {
      sock = static_cast<const bNodeSocket *>(sock->next);
    }
    if (sock != nullptr) {
      if (sock->default_value != nullptr) {
        return static_cast<const bNodeSocketValueFloat *>(sock->default_value)->value;
      }
    }
    return fallback;
  }

  /** Flood Fill (REG01) stage 0: foreground pixels get `linear index + 1`, background 0. */
  std::string generate_flood_fill_init()
  {
    const CNode &cn = prog_.nodes[0];
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    const CInput mask_in = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    const CInput tvr_in = cn.inputs.size() > 1 ? cn.inputs[1] : CInput{};
    out += emit_flood_fill_scalar_helper(mask_in, "ff_mask_at");
    out += emit_flood_fill_scalar_helper(tvr_in, "ff_threshold_at");
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  float thr = ff_threshold_at(gid);\n";
    out += "  float label = 0.0;\n";
    out += "  if (ff_mask_at(gid) > thr) { label = float(gid.y * dims.x + gid.x + 1); }\n";
    /* BF-P2: the r32f image (SFLOAT_32) keeps only component X of the vec4
     * store (desktop GLSL imageStore always takes vec4); the label is the
     * only channel ever used. Exactness: a float32 represents every integer
     * up to 2^24 exactly, and labels are root+1 <= width*height, so the
     * packing is exact for images up to 4096x4096 (2^24 px) -- the same
     * limit the former RGBA32F channel had. R32UI would not improve the
     * limit within float semantics and has no bandwidth advantage (4 B/px). */
    out += "  imageStore(img_output0, gid, vec4(label, 0.0, 0.0, 0.0));\n";
    out += "}\n";
    return out;
  }

  /* Effective constant of a Bucket Fill Core input after group flattening. */
  float ff_effective(const CNode &cn, const int input_index, const float fallback) const
  {
    if (input_index < int(cn.inputs.size()) && cn.inputs[input_index].is_const) {
      const int slot = cn.inputs[input_index].slot;
      if (slot >= 0 && slot < int(prog_.params.size())) {
        return prog_.params[slot];
      }
    }
    return fallback;
  }

  /** Flood Fill (REG01) final stage: copy the converged label texture into every pass output
   * (target channel conversion included). */
  std::string generate_flood_fill_output(const std::vector<PassOutputSpec> &outputs)
  {
    const CNode &cn = prog_.nodes[0];
    const bool ff_tileable = ff_effective(cn, 3, 0.0f) > 0.5f;
    bool ff_stats = false;
    for (const PassOutputSpec &sp : outputs) {
      if (sp.out_socket != 0 && sp.out_socket != 4 && sp.out_socket != 6) ff_stats = true;
    }
    std::string out;
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  float ff_label = texelFetch(img_pass0, gid, 0).x;\n";
    out += "  int ff_id = int(ff_label + 0.5) - 1;\n";
    out += "  int ff_rx = ff_id >= 0 ? ff_id % dims.x : 0;\n";
    out += "  int ff_ry = ff_id >= 0 ? ff_id / dims.x : 0;\n";
    out += "  vec2 ff_root_pos = ff_label > 0.0 ? vec2(-1.0 + (float(ff_rx) + 0.5) * (2.0 / float(dims.x)), -1.0 + (float(ff_ry) + 0.5) * (2.0 / float(dims.y))) : vec2(0.0);\n";
    out += "  float ff_index = ff_label > 0.0 ? float(ff_id) / float(dims.x * dims.y) : 0.0;\n";
    if (ff_stats) {
      out += "  vec4 ff_bb = vec4(0.0); vec4 ff_st = vec4(0.0); float ff_rcount = 0.0;\n";
      out += "  if (ff_label > 0.0 && ff_id >= 0 && ff_id < dims.x * dims.y) {\n";
      out += "    int sb = ff_id * 8;\n";
      out += "    ff_bb = vec4(ff_extents[sb], ff_extents[sb + 1], ff_extents[sb + 2], ff_extents[sb + 3]);\n";
      out += "    ff_st = vec4(ff_extents[sb + 4], ff_extents[sb + 5], ff_extents[sb + 6], ff_extents[sb + 7]);\n";
      out += "    ff_rcount = ff_extents[dims.x * dims.y * 8];\n";
      out += "  }\n";
    }
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      std::string expr = "ff_label";
      if (spec.out_socket == 4) {
        expr = "vec4(ff_root_pos, 0.0, 1.0)";
      }
      else if (spec.out_socket == 6) {
        expr = "ff_index";
      }
      else if (ff_stats && spec.out_socket == 1) {
        expr = "vec4(ff_bb.z / float(dims.x), ff_bb.w / float(dims.y), 0.0, 1.0)";
      }
      else if (ff_stats && spec.out_socket == 2) {
        expr = "ff_label > 0.0 ? vec4(-1.0 + (ff_bb.x + 0.5) * (2.0 / float(dims.x)), -1.0 + (ff_bb.y + 0.5) * (2.0 / float(dims.y)), 0.0, 1.0) : vec4(0.0)";
      }
      else if (ff_stats && spec.out_socket == 3) {
        expr = ff_tileable
            ? "ff_label > 0.0 ? vec4(-1.0 + (mod(ff_bb.x + ff_bb.z - 1.0, float(dims.x)) + 0.5) * (2.0 / float(dims.x)), -1.0 + (mod(ff_bb.y + ff_bb.w - 1.0, float(dims.y)) + 0.5) * (2.0 / float(dims.y)), 0.0, 1.0) : vec4(0.0)"
            : "ff_label > 0.0 ? vec4(-1.0 + (ff_bb.x + ff_bb.z - 1.0 + 0.5) * (2.0 / float(dims.x)), -1.0 + (ff_bb.y + ff_bb.w - 1.0 + 0.5) * (2.0 / float(dims.y)), 0.0, 1.0) : vec4(0.0)";
      }
      else if (ff_stats && spec.out_socket == 5) {
        expr = "ff_st.z";
      }
      else if (ff_stats && spec.out_socket == 7) {
        const std::string ox = ff_tileable
            ? ("mod(float(gid.x) - ff_bb.x, float(dims.x))")
            : ("(float(gid.x) - ff_bb.x)");
        const std::string oy = ff_tileable
            ? ("mod(float(gid.y) - ff_bb.y, float(dims.y))")
            : ("(float(gid.y) - ff_bb.y)");
        expr = "vec4((ff_bb.z > 0.0 ? (" + ox + " + 0.5) / ff_bb.z : 0.0), (ff_bb.w > 0.0 ? (" + oy + " + 0.5) / ff_bb.w : 0.0), 0.0, 1.0)";
      }
      else if (ff_stats && spec.out_socket == 8) {
        expr = "ff_label > 0.0 ? vec4(-1.0 + (mod(ff_bb.x + 0.5 * (ff_bb.z - 1.0), float(dims.x)) + 0.5) * (2.0 / float(dims.x)), -1.0 + (mod(ff_bb.y + 0.5 * (ff_bb.w - 1.0), float(dims.y)) + 0.5) * (2.0 / float(dims.y)), 0.0, 1.0) : vec4(0.0)";
      }
      else if (ff_stats && spec.out_socket == 9) {
        expr = "ff_st.z / float(dims.x * dims.y)";
      }
      else if (ff_stats && spec.out_socket == 10) {
        expr = "ff_bb.w > 0.0 ? ff_bb.z / ff_bb.w : 0.0";
      }
      else if (ff_stats && spec.out_socket == 11) {
        expr = "ff_rcount";
      }
      else if (ff_stats && spec.out_socket == 12) {
        expr = "ff_st.w";
      }
      else if (ff_stats && spec.out_socket == 13) {
        expr = "ff_label > 0.0 ? vec4(-1.0 + (ff_st.x + 0.5) * (2.0 / float(dims.x)), -1.0 + (ff_st.y + 0.5) * (2.0 / float(dims.y)), 0.0, 1.0) : vec4(0.0)";
      }
      else if (ff_stats && spec.out_socket == 14) {
        expr = "ff_bb.z * ff_bb.w > 0.0 ? ff_st.z / (ff_bb.z * ff_bb.w) : 0.0";
      }
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          expr = convert_expr(expr, spec.source_type, spec.target_channel);
        }
        expr = convert_expr(expr, spec.target_channel, VType::Color);
      }
      else {
        expr = convert_expr(expr, spec.source_type, VType::Color);
      }
      out += "  imageStore(img_output" + std::to_string(k) + ", gid, " + expr + ");\n";
    }
    out += "}\n";
    return out;
  }

  /** Flood Fill to Random Color (REG02): color helper for pass inputs / constants sampled at
   * pixel `px`. */
  std::string emit_flood_fill_color_helper(const CInput &in,
                                           const std::string &name,
                                           const int sampler_offset) const
  {
    std::string body = "vec4 " + name + "(ivec2 px)\n{\n";
    if (in.is_pass_input) {
      const GPassInput &pi = prog_.pass_inputs[in.pass_input_index];
      const std::string sampler =
          "img_pass" + std::to_string(sampler_offset + in.pass_input_index);
      const std::string sample = "bl_ts_sample_pixel_center(" + sampler +
                                 ", vec2(px), ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
                                 std::to_string(pi.halo) + ", " + std::to_string(pi.read) +
                                 ", 0, " + std::to_string(pi.ext_x) + ", " +
                                 std::to_string(pi.ext_y) + ")";
      std::string decoded = sample;
      if (in.type == VType::Float) {
        decoded += ".x";
      }
      else if (in.type == VType::Vector) {
        decoded += ".xyz";
      }
      body += "  return " + convert_expr(decoded, in.type, VType::Color) + ";\n";
    }
    else if (in.is_const) {
      body += "  return " + convert_expr(const_expr(in), in.type, VType::Color) + ";\n";
    }
    else {
      body += "  return vec4(0.0, 0.0, 0.0, 1.0);\n";
    }
    body += "}\n\n";
    return body;
  }

  std::string generate_material_body(const std::string &entry_name)
  {
    reset_periodic_usage();
    std::string out;
    out += generate_lut_decls();
    out += generate_param_struct();
    out += material_libraries_source();
    if (program_uses_shape()) {
      out += texture_shape::glsl_library();
    }
    out += "\n/* --- Node functions --- */\n";
    emit_forward_decls(out);
    for (int i = 0; i < prog_.nodes.size(); i++) {
      emit_node(i, out);
    }
    /* Entry function. */
    std::string sig = "void " + entry_name + "(vec3 co";
    for (int i = 0; i < prog_.param_sources.size(); i++) {
      sig += ", " + std::string(glsl_type_name(prog_.param_sources[i].type)) + " p" +
             std::to_string(i);
    }
    for (int i = 0; i < prog_.images.size(); i++) {
      sig += ", sampler2D tex_img" + std::to_string(i);
    }
    const VType out_type = prog_.targets.is_empty() ? VType::Color : prog_.targets[0].channel_type;
    sig += ", out " + std::string(glsl_type_name(out_type)) + " res)\n{\n";
    out += sig;
    out += "  " + struct_name() + " P;\n";
    if (prog_.param_sources.is_empty()) {
      out += "  P._unused = 0.0;\n";
    }
    else {
      for (int i = 0; i < prog_.param_sources.size(); i++) {
        out += "  P.p" + std::to_string(i) + " = p" + std::to_string(i) + ";\n";
      }
    }
    if (!prog_.targets.is_empty()) {
      const CTarget &tg = prog_.targets[0];
      std::string decls;
      std::string expr;
      emit_target_expr(tg, "co", decls, expr);
      out += decls;
      out += "  res = " + expr + ";\n";
    }
    else {
      out += "  res = " + convert_expr("0.0", VType::Float, out_type) + ";\n";
    }
    out += "}\n";
    return out;
  }

 private:
  const ProgramBuilder &prog_;
  std::string prefix_;
  mutable int tmp_counter_ = 0;
  /* Shader Editor material libraries resolved into the generated GLSL, sorted for stable
   * shader cache keys. */
  mutable Set<StringRefNull> used_material_libs_;
  mutable bool used_periodic_math_ = false;
  mutable bool used_periodic_noise_ = false;
  mutable bool used_periodic_voronoi_ = false;
  mutable bool used_periodic_musgrave_ = false;
  mutable bool used_periodic_marble_wood_ = false;
  mutable bool used_periodic_magic_ = false;
  mutable bool blur_helper_emitted_ = false;
  mutable bool dilate_erode_helper_emitted_ = false;
  mutable bool dirt_helper_emitted_ = false;
  mutable bool sampling_helper_emitted_ = false;

  std::string material_libraries_source() const
  {
    std::string out;
    if (used_material_libs_.is_empty()) {
      return out;
    }
    /* Stable order so equal trees always produce the same shader source. */
    Vector<StringRefNull> names;
    for (StringRefNull name : used_material_libs_) {
      names.append(name);
    }
    std::sort(names.begin(), names.end(), [](StringRefNull a, StringRefNull b) {
      return a < b;
    });
    out += "\n/* --- Shader Editor material libraries --- */\n";
    /* Resolve all libraries in one dependency pass so shared headers are emitted once. */
    for (StringRefNull chunk : gpu::shader::gpu_shader_dependency_get_resolved_sources(names, {})) {
      out += chunk;
      out += "\n";
    }
    return out;
  }

  void reset_periodic_usage()
  {
    used_material_libs_.clear();
    used_periodic_math_ = false;
    used_periodic_noise_ = false;
    used_periodic_voronoi_ = false;
    used_periodic_musgrave_ = false;
    used_periodic_marble_wood_ = false;
    used_periodic_magic_ = false;
    blur_helper_emitted_ = false;
    dilate_erode_helper_emitted_ = false;
    dirt_helper_emitted_ = false;
    sampling_helper_emitted_ = false;
  }

  std::string fn_name(int node_idx, int out_idx) const
  {
    return prefix_ + (prefix_.empty() ? "" : "_") + "n" + std::to_string(node_idx) + "_o" +
           std::to_string(out_idx);
  }

  std::string struct_name() const
  {
    return prefix_ + (prefix_.empty() ? "" : "_") + "Params";
  }

  std::string lut_prefix() const
  {
    return prefix_ + (prefix_.empty() ? "" : "_");
  }

  std::string sampler_param_name(int index) const
  {
    return "tex_img" + std::to_string(index);
  }

  std::string sampler_expr(int index) const
  {
    if (material_mode()) {
      return sampler_param_name(index);
    }
    return "img_src" + std::to_string(index);
  }

  std::string call_suffix() const
  {
    if (!material_mode()) {
      return "";
    }
    std::string s = ", P";
    for (int i = 0; i < prog_.images.size(); i++) {
      s += ", " + sampler_param_name(i);
    }
    return s;
  }

  std::string fn_signature_args() const
  {
    if (!material_mode()) {
      return "vec3 co";
    }
    std::string s = "vec3 co, " + struct_name() + " P";
    for (int i = 0; i < prog_.images.size(); i++) {
      s += ", sampler2D " + sampler_param_name(i);
    }
    return s;
  }

  std::string generate_param_struct() const
  {
    std::string out = "struct " + struct_name() + " {\n";
    if (prog_.param_sources.is_empty()) {
      out += "  float _unused;\n";
    }
    else {
      for (int i = 0; i < prog_.param_sources.size(); i++) {
        out += "  " + std::string(glsl_type_name(prog_.param_sources[i].type)) + " p" +
               std::to_string(i) + ";\n";
      }
    }
    out += "};\n";
    return out;
  }

  std::string generate_lut_decls() const
  {
    std::string out;
    const std::string lp = lut_prefix();
    for (int i = 0; i < prog_.nodes.size(); i++) {
      const CNode &cn = prog_.nodes[i];
      const bNode *node = cn.node;
      if (node->type_legacy == TEX_NODE_VALTORGB && node->storage != nullptr) {
        const ColorBand *coba = static_cast<const ColorBand *>(node->storage);
        out += "vec4 " + lp + "ramp_" + std::to_string(i) + "(float f)\n{\n";
        if (coba->tot <= 0) {
          out += "  return vec4(0.0, 0.0, 0.0, 1.0);\n}\n";
        }
        else {
          constexpr int N = 256;
          std::string arr = "  const vec4 t[" + std::to_string(N + 1) + "] = vec4[" +
                            std::to_string(N + 1) + "](";
          for (int k = 0; k <= N; k++) {
            float col[4] = {0, 0, 0, 0};
            BKE_colorband_evaluate(coba, float(k) / float(N), col);
            if (k) {
              arr += ", ";
            }
            arr += "vec4(" + glsl_float(col[0]) + ", " + glsl_float(col[1]) + ", " +
                   glsl_float(col[2]) + ", " + glsl_float(col[3]) + ")";
          }
          arr += ");\n";
          out += arr;
          out += "  if (f <= 0.0) { return t[0]; }\n";
          out += "  if (f >= 1.0) { return t[" + std::to_string(N) + "]; }\n";
          out += "  float x = f * " + glsl_float(float(N)) + ";\n";
          out += "  int i = int(floor(x));\n";
          out += "  if (i >= " + std::to_string(N) + ") { return t[" + std::to_string(N) + "]; }\n";
          out += "  return mix(t[i], t[i + 1], x - float(i));\n}\n";
        }
      }
      else if (ELEM(node->type_legacy, TEX_NODE_CURVE_RGB, TEX_NODE_CURVE_FLOAT,
                    TEX_NODE_CURVE_VECTOR) && node->storage != nullptr) {
        CurveMapping *mapping = static_cast<CurveMapping *>(node->storage);
        BKE_curvemapping_init(mapping);
        const int channels = node->type_legacy == TEX_NODE_CURVE_FLOAT ? 1 :
                             node->type_legacy == TEX_NODE_CURVE_VECTOR ? 3 : 4;
        for (int c = 0; c < channels; c++) {
          const CurveMap &cm = mapping->cm[c];
          const int N = CM_TABLE;
          std::string fname = lp + "curve_" + std::to_string(i) + "_" + std::to_string(c);
          out += "float " + fname + "(float v)\n{\n";
          if (cm.table == nullptr) {
            out += "  return v;\n}\n";
            continue;
          }
          std::string arr = "  const float t[" + std::to_string(N + 1) + "] = float[" +
                            std::to_string(N + 1) + "](";
          for (int k = 0; k <= N; k++) {
            if (k) {
              arr += ", ";
            }
            arr += glsl_float(cm.table[k].y);
          }
          arr += ");\n";
          out += arr;
          out += "  float fi = (v - " + glsl_float(cm.mintable) + ") * " + glsl_float(cm.range) +
                 ";\n";
          if (channels != 4 && (mapping->flag & CUMA_EXTEND_EXTRAPOLATE)) {
            /* Match the endpoint tangents used by curvemap_calc_extend. */
            auto tangent = [&](const int end, const float *dir, const float vertical) {
              const std::string slope = dir[0] == 0.0f ?
                  glsl_float(vertical * dir[1]) :
                  glsl_float(dir[1]) + " * (v - " + glsl_float(cm.table[end].x) +
                      ") / " + glsl_float(dir[0]);
              return "t[" + std::to_string(end) + "] + " + slope;
            };
            out += "  if (fi < 0.0) { return " + tangent(0, cm.ext_in, 10000.0f) + "; }\n";
            out += "  if (fi > " + glsl_float(float(N)) + ") { return " +
                   tangent(N, cm.ext_out, -10000.0f) + "; }\n";
          }
          out += "  if (fi <= 0.0) { return t[0]; }\n";
          out += "  if (fi >= " + glsl_float(float(N)) + ") { return t[" + std::to_string(N) +
                 "]; }\n";
          out += "  int i = int(floor(fi));\n";
          out += "  if (i >= " + std::to_string(N) + ") { return t[" + std::to_string(N) + "]; }\n";
          out += "  return mix(t[i], t[i + 1], fi - float(i));\n}\n";
        }
      }
      else if (node->type_legacy == TEX_NODE_CURVE_TIME && node->storage != nullptr) {
        CurveMapping *mapping = static_cast<CurveMapping *>(node->storage);
        BKE_curvemapping_init(mapping);
        const CurveMap &cm = mapping->cm[0];
        const int N = CM_TABLE;
        std::string fname = lp + "curve_" + std::to_string(i) + "_0";
        out += "float " + fname + "(float v)\n{\n";
        if (cm.table == nullptr) {
          out += "  return v;\n}\n";
          continue;
        }
        std::string arr = "  const float t[" + std::to_string(N + 1) + "] = float[" +
                          std::to_string(N + 1) + "](";
        for (int k = 0; k <= N; k++) {
          if (k) {
            arr += ", ";
          }
          arr += glsl_float(cm.table[k].y);
        }
        arr += ");\n";
        out += arr;
        out += "  float fi = (v - " + glsl_float(cm.mintable) + ") * " + glsl_float(cm.range) +
               ";\n";
        out += "  if (fi <= 0.0) { return t[0]; }\n";
        out += "  if (fi >= " + glsl_float(float(N)) + ") { return t[" + std::to_string(N) +
               "]; }\n";
        out += "  int i = int(floor(fi));\n";
        out += "  if (i >= " + std::to_string(N) + ") { return t[" + std::to_string(N) + "]; }\n";
        out += "  return mix(t[i], t[i + 1], fi - float(i));\n}\n";
      }
    }
    return out;
  }

  void emit_forward_decls(std::string &out) const
  {
    for (int i = 0; i < prog_.nodes.size(); i++) {
      const CNode &cn = prog_.nodes[i];
      if (cn.node != nullptr && cn.node->is_group()) {
        /* Group nodes are expanded inline by the builder; they emit no function. */
        continue;
      }
      for (int o = 0; o < cn.outputs.size(); o++) {
        out += std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(i, o) + "(" +
               fn_signature_args() + ");\n";
      }
    }
    out += "\n";
  }

  static std::string convert_expr(const std::string &e, VType from, VType to)
  {
    if (from == to) {
      return e;
    }
    if (from == VType::Float && to == VType::Vector) {
      return "vec3(" + e + ")";
    }
    if (from == VType::Float && to == VType::Color) {
      return "vec4(" + e + ", " + e + ", " + e + ", 1.0)";
    }
    if (from == VType::Vector && to == VType::Float) {
      return "(" + e + ").x";
    }
    if (from == VType::Color && to == VType::Float) {
      return "(" + e + ").x";
    }
    if (from == VType::Color && to == VType::Vector) {
      return "(" + e + ").xyz";
    }
    if (from == VType::Vector && to == VType::Color) {
      return "vec4((" + e + ").x * 0.5 + 0.5, (" + e + ").y * 0.5 + 0.5, (" + e + ").z * 0.5 + "
             "0.5, 1.0)";
    }
    return e;
  }

  std::string const_expr(const CInput &in) const
  {
    if (material_mode()) {
      const int b = in.slot;
      if (in.type == VType::Float) {
        return glsl_float(prog_.params[b]);
      }
      if (in.type == VType::Vector) {
        return "vec3(" + glsl_float(prog_.params[b]) + ", " + glsl_float(prog_.params[b + 1]) +
               ", " + glsl_float(prog_.params[b + 2]) + ")";
      }
      return "vec4(" + glsl_float(prog_.params[b]) + ", " + glsl_float(prog_.params[b + 1]) +
             ", " + glsl_float(prog_.params[b + 2]) + ", " + glsl_float(prog_.params[b + 3]) +
             ")";
    }
    const int b = TEX_GPU_PARAM_BASE + in.slot;
    const std::string bs = std::to_string(b);
    if (in.type == VType::Float) {
      return "params[" + bs + "]";
    }
    if (in.type == VType::Vector) {
      return "vec3(params[" + bs + "], params[" + std::to_string(b + 1) + "], params[" +
             std::to_string(b + 2) + "])";
    }
    return "vec4(params[" + bs + "], params[" + std::to_string(b + 1) + "], params[" +
           std::to_string(b + 2) + "], params[" + std::to_string(b + 3) + "])";
  }

  /* Declare a variable holding the input value converted to \a desired, evaluated at \a co. */
  std::string read_input(const CInput &in,
                         VType desired,
                         const std::string &co,
                         const std::string &name,
                         std::string &decls) const
  {
    const std::string var = "tval_" + name;
    if (in.is_pass_input) {
      const GPassInput &pi = prog_.pass_inputs[in.pass_input_index];
      const std::string sampler = "img_pass" + std::to_string(in.pass_input_index);
      const std::string sample =
          "bl_ts_sample_coordinate(" + sampler + ", " + co + ".xy, " +
          "vec2(params[8], params[10]), vec2(params[9], params[11]), " +
          "ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " + std::to_string(pi.halo) +
          ", " + std::to_string(pi.read) + ", " + std::to_string(pi.interpolation) + ", " +
          std::to_string(pi.ext_x) + ", " + std::to_string(pi.ext_y) + ")";
      std::string decoded;
      if (in.type == VType::Color) {
        decoded = "(" + sample + ")";
      }
      else if (in.type == VType::Float) {
        decoded = "(" + sample + ").x";
      }
      else {
        decoded = "((" + sample + ").xyz - vec3(0.5)) * 2.0";
      }
      const std::string converted = (in.type == desired) ? decoded :
                                                             convert_expr(decoded, in.type, desired);
      decls += "  " + std::string(glsl_type_name(desired)) + " " + var + " = " + converted +
               ";\n";
      return var;
    }
    if (in.is_const) {
      const std::string expr = convert_expr(const_expr(in), in.type, desired);
      decls += "  " + std::string(glsl_type_name(desired)) + " " + var + " = " + expr + ";\n";
      return var;
    }
    if (in.is_param) {
      const std::string raw = "P.p" + std::to_string(in.param_index);
      const std::string expr = convert_expr(raw, in.type, desired);
      decls += "  " + std::string(glsl_type_name(desired)) + " " + var + " = " + expr + ";\n";
      return var;
    }
    const std::string call = fn_name(in.src_node, in.src_out) + "(" + co + call_suffix() + ")";
    if (in.type == desired) {
      decls += "  " + std::string(glsl_type_name(desired)) + " " + var + " = " + call + ";\n";
      return var;
    }
    const std::string raw = "traw_" + name + "_" + std::to_string(tmp_counter_++);
    decls += "  " + std::string(glsl_type_name(in.type)) + " " + raw + " = " + call + ";\n";
    decls += "  " + std::string(glsl_type_name(desired)) + " " + var + " = " +
             convert_expr(raw, in.type, desired) + ";\n";
    return var;
  }

  void emit_inputs(const CNode &cn,
                   const std::string &co,
                   std::string &decls,
                   std::vector<std::string> &vars,
                   const int skip_index = -1) const
  {
    int k = 0;
    for (const bNodeSocket &sock : cn.node->inputs) {
      if (k == skip_index ||
          (ELEM(cn.node->type_legacy, TEX_NODE_MAP_RANGE, TEX_NODE_MAPPING, TEX_NODE_TRANSLATE,
                TEX_NODE_VECTOR_ROTATE, TEX_NODE_DILATE_ERODE, TEX_NODE_SCATTER) &&
           (sock.flag & SOCK_UNAVAIL)))
      {
        vars.push_back(std::string());
      }
      else {
        VType t;
        if (!vtype_from_socket(sock.type, t)) {
          t = VType::Float;
        }
        vars.push_back(read_input(cn.inputs[k], t, co, "i" + std::to_string(k), decls));
      }
      k++;
    }
  }

  void emit_target_expr(const CTarget &tg,
                        const std::string &co,
                        std::string &decls,
                        std::string &expr) const
  {
    const std::string name = "t";
    /* Read raw value of the source type, then apply output-channel semantics. */
    expr = read_input(tg.color, tg.color.type, co, name + "_c", decls);
    if (tg.color.type != tg.channel_type) {
      std::string converted;
      if (tg.color.type == VType::Color && tg.channel_type == VType::Float) {
        converted = "dot((" + expr + ").rgb, vec3(1.0 / 3.0))";
      }
      else {
        converted = convert_expr(expr, tg.color.type, tg.channel_type);
      }
      const std::string var = "tconv_" + name + "_" + std::to_string(tmp_counter_++);
      decls += "  " + std::string(glsl_type_name(tg.channel_type)) + " " + var + " = " +
               converted + ";\n";
      expr = var;
    }
  }

  static std::string json_str(const std::string &s)
  {
    return s;
  }

  std::string proc_common_int(const bNode *node,
                              const std::string &tin_expr,
                              const std::string &vars0,
                              const std::string &vars1) const
  {
    const Tex *tex = static_cast<const Tex *>(node->storage);
    const bool no_clamp = (tex->flag & TEX_NO_CLAMP) != 0;
    std::string body;
    body += "  float tin = " + tin_expr + ";\n";
    body += "  tin = bl_bricont(tin, " + glsl_float(tex->contrast) + ", " + glsl_float(tex->bright) +
            ", " + glsl_bool(no_clamp) + ");\n";
    body += "  return bl_ramp_blend(0, " + vars0 + ", tin, " + vars1 + ");\n";
    return body;
  }

  std::string proc_common_rgb(const bNode *node,
                              const std::string &rgb_expr,
                              const bool apply_fac = true) const
  {
    const Tex *tex = static_cast<const Tex *>(node->storage);
    const bool no_clamp = (tex->flag & TEX_NO_CLAMP) != 0;
    std::string body;
    body += "  vec3 rgb = " + rgb_expr + ";\n";
    if (apply_fac) {
      body += "  rgb = bl_bricont_rgb(rgb, vec3(" + glsl_float(tex->rfac) + ", " +
              glsl_float(tex->gfac) + ", " + glsl_float(tex->bfac) + "), " +
              glsl_float(tex->contrast) + ", " + glsl_float(tex->bright) + ", " +
              glsl_float(tex->saturation) + ", " + glsl_bool(no_clamp) + ");\n";
    }
    body += "  return vec4(rgb, 1.0);\n";
    return body;
  }

  void emit_gpu_test_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.size() == 0) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };
    std::string body;
    if (cn.inputs.is_empty() || !cn.inputs[0].is_pass_input) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "test", decls);
      body += decls;
      body += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
    }
    else {
      const CInput &cin = cn.inputs[0];
      const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
      const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
      body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
      body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
              "vec2(params[9], params[11]), dims);\n";
      body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
      body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
      body += "  vec4 sum = vec4(0.0);\n";
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          body += "  sum += bl_ts_sample_pixel_center(" + sampler + ", vec2(center + ivec2(" +
                  std::to_string(dx) + ", " + std::to_string(dy) + ")), nominal, " +
                  std::to_string(pi.halo) + ", " + std::to_string(pi.read) +
                  ", 0, " + std::to_string(pi.ext_x) + ", " +
                  std::to_string(pi.ext_y) + ");\n";
        }
      }
      body += "  vec4 avg = sum / 9.0;\n";
      body += "  return " + convert_expr("avg", VType::Color, cn.outputs[0]) + ";\n";
    }
    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* GLSL port of `math::filter_kernel_value` (BLI_math_filter.hh), the kernel set shared with
   * the compositor Blur. Type ids follow `eTex_BlurFilter`: 0 Box, 1 Tent, 2 Quad, 3 Cubic,
   * 4 Catrom, 5 Gauss, 6 Mitch, 7 Fast Gauss (evaluated as Gauss). Emitted once per shader. */
  static const char *blur_weight_glsl()
  {
    return R"GLSL(
float bl_ts_blur_quad(float x)
{
  x = abs(x);
  if (x < 0.5) { return 0.75 - (x * x); }
  if (x < 1.5) { return 0.5 * (x - 1.5) * (x - 1.5); }
  return 0.0;
}
float bl_ts_blur_cubic(float x)
{
  x = abs(x);
  float x2 = x * x;
  if (x < 1.0) { return 0.5 * x * x2 - x2 + 2.0 / 3.0; }
  if (x < 2.0) { float y = 2.0 - x; return y * y * y / 6.0; }
  return 0.0;
}
float bl_ts_blur_catrom(float x)
{
  x = abs(x);
  float x2 = x * x;
  if (x < 1.0) { return 1.5 * x2 * x - 2.5 * x2 + 1.0; }
  if (x < 2.0) { return -0.5 * x2 * x + 2.5 * x2 - 4.0 * x + 2.0; }
  return 0.0;
}
float bl_ts_blur_mitch(float x)
{
  x = abs(x);
  float b = 1.0 / 3.0;
  float c = 1.0 / 3.0;
  float p0 = (6.0 - 2.0 * b) / 6.0;
  float p2 = (-18.0 + 12.0 * b + 6.0 * c) / 6.0;
  float p3 = (12.0 - 9.0 * b - 6.0 * c) / 6.0;
  float q0 = (8.0 * b + 24.0 * c) / 6.0;
  float q1 = (-12.0 * b - 48.0 * c) / 6.0;
  float q2 = (6.0 * b + 30.0 * c) / 6.0;
  float q3 = (-b - 6.0 * c) / 6.0;
  if (x < 1.0) { return p0 + x * x * (p2 + x * p3); }
  if (x < 2.0) { return q0 + x * (q1 + x * (q2 + x * q3)); }
  return 0.0;
}
float bl_ts_blur_weight(int type, float x)
{
  if (type == 7) { type = 5; }
  const float scale = 1.6;
  x = abs(x);
  if (type == 0) { return x > 1.0 ? 0.0 : 1.0; }
  if (type == 1) { return x > 1.0 ? 0.0 : 1.0 - x; }
  if (type == 2) { return bl_ts_blur_quad(x * scale); }
  if (type == 3) { return bl_ts_blur_cubic(x * scale); }
  if (type == 4) { return bl_ts_blur_catrom(x * scale); }
  if (type == 6) { return bl_ts_blur_mitch(x * scale); }
  const float two_scale2 = 2.0 * scale * scale;
  float xg = x * 3.0 * scale;
  return 1.0 / sqrt(3.14159265358979323846 * two_scale2) * exp(-xg * xg / two_scale2);
}
)GLSL";
  }

public:
  /* Separable Blur (COM01) compute stages. The Global pass evaluates the horizontal and
   * vertical passes in two dispatches so the cost is O(rx + ry) per pixel instead of the
   * O(rx * ry) cross product of the single-pass emitter. Constant radii (the common case)
   * store the normalized 1D weights in the parameter buffer; linked radii evaluate the same
   * `bl_ts_blur_weight` kernel per pixel. Both stages match the CPU/separable reference. */
  std::string generate_blur_pass_stage1(const int filter,
                                        const bool const_radius,
                                        const int weights_off)
  {
    const CNode &cn = prog_.nodes[0];
    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    std::string out;
    out += tex_gpu_graph::glsl_library();
    if (!const_radius && !blur_helper_emitted_) {
      out += blur_weight_glsl();
      blur_helper_emitted_ = true;
    }
    auto sample = [&](const std::string &offset) {
      return "bl_ts_sample_pixel_center(" + sampler + ", vec2(center + " + offset +
             "), nominal, " + std::to_string(pi.halo) + ", " + std::to_string(int(pi.read)) +
             ", 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ")";
    };
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy) + ivec2(0, tex_row_offset);\n";
    out += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= nominal.x || gid.y >= nominal.y) { return; }\n";
    out += "  ivec2 center = gid;\n";
    if (const_radius) {
      out += "  const int header = " + std::to_string(TEX_GPU_PARAM_BASE + weights_off) + ";\n";
      out += "  int taps = int(params[header + 0]);\n";
      out += "  int base = header + 2;\n";
      out += "  vec4 acc = params[base] * " + sample("ivec2(0, 0)") + ";\n";
      out += "  for (int i = 1; i <= taps; i++) {\n";
      out += "    acc += params[base + i] * (" + sample("ivec2(i, 0)") +
             " + " + sample("ivec2(-i, 0)") + ");\n";
      out += "  }\n";
      out += "  imageStore(img_output0, gid, acc);\n";
    }
    else {
      std::string decls;
      const std::string radius_x = read_input(cn.inputs[1], VType::Float, "co", "blur_rx", decls);
      out += "  float u = (float(gid.x) + 0.5) / params[0];\n";
      out += "  float v = (float(gid.y) + 0.5) / params[1];\n";
      out += "  vec3 co = vec3(params[8] + u * (params[9] - params[8]), params[10] + v * "
             "(params[11] - params[10]), params[7]);\n";
      out += decls;
      out += "  float sux = " + radius_x + ";\n";
      out += "  sux = (sux >= 0.0) ? min(sux, " +
             glsl_float(texture_blur::kMaxBlurSizeUV) + ") : 0.0;\n";
      out += "  float rx = sux * max(params[0], 1.0);\n";
      out += "  int nx = (rx > 0.0) ? int(ceil(rx)) : 0;\n";
      out += "  vec4 acc;\n";
      out += "  if (nx == 0) { acc = " + sample("ivec2(0, 0)") + "; }\n";
      out += "  else {\n";
      out += "    float w0 = bl_ts_blur_weight(" + std::to_string(filter) + ", 0.0);\n";
      out += "    float sx = w0;\n";
      out += "    for (int i = 1; i <= nx; i++) { sx += 2.0 * bl_ts_blur_weight(" +
             std::to_string(filter) + ", float(i) / rx); }\n";
      out += "    acc = (w0 / sx) * " + sample("ivec2(0, 0)") + ";\n";
      out += "    for (int i = 1; i <= nx; i++) {\n";
      out += "      float w = bl_ts_blur_weight(" + std::to_string(filter) +
             ", float(i) / rx) / sx;\n";
      out += "      acc += w * (" + sample("ivec2(i, 0)") + " + " + sample("ivec2(-i, 0)") +
             ");\n";
      out += "    }\n";
      out += "  }\n";
      out += "  imageStore(img_output0, gid, acc);\n";
    }
    out += "}\n";
    return out;
  }

  std::string generate_blur_pass_stage2(const int filter,
                                        const bool const_radius,
                                        const int weights_off,
                                        const std::vector<PassOutputSpec> &outputs)
  {
    const CNode &cn = prog_.nodes[0];
    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(prog_.pass_inputs.size());
    std::string out;
    out += tex_gpu_graph::glsl_library();
    if (!const_radius && !blur_helper_emitted_) {
      out += blur_weight_glsl();
      blur_helper_emitted_ = true;
    }
    auto sample = [&](const std::string &offset) {
      return "bl_ts_sample_pixel_center(" + sampler + ", vec2(center + " + offset +
             "), nominal, 0, 0, 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) +
             ")";
    };
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy) + ivec2(0, tex_row_offset);\n";
    out += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= nominal.x || gid.y >= nominal.y) { return; }\n";
    out += "  ivec2 center = gid;\n";
    if (const_radius) {
      out += "  const int header = " + std::to_string(TEX_GPU_PARAM_BASE + weights_off) + ";\n";
      out += "  int taps = int(params[header + 1]);\n";
      out += "  int base = header + 3 + int(params[header]);\n";
      out += "  vec4 acc = params[base] * " + sample("ivec2(0, 0)") + ";\n";
      out += "  for (int i = 1; i <= taps; i++) {\n";
      out += "    acc += params[base + i] * (" + sample("ivec2(0, i)") +
             " + " + sample("ivec2(0, -i)") + ");\n";
      out += "  }\n";
    }
    else {
      std::string decls;
      const std::string radius_y = read_input(cn.inputs[2], VType::Float, "co", "blur_ry", decls);
      out += "  float u = (float(gid.x) + 0.5) / params[0];\n";
      out += "  float v = (float(gid.y) + 0.5) / params[1];\n";
      out += "  vec3 co = vec3(params[8] + u * (params[9] - params[8]), params[10] + v * "
             "(params[11] - params[10]), params[7]);\n";
      out += decls;
      out += "  float suy = " + radius_y + ";\n";
      out += "  suy = (suy >= 0.0) ? min(suy, " +
             glsl_float(texture_blur::kMaxBlurSizeUV) + ") : 0.0;\n";
      out += "  float ry = suy * max(params[1], 1.0);\n";
      out += "  int ny = (ry > 0.0) ? int(ceil(ry)) : 0;\n";
      out += "  vec4 acc;\n";
      out += "  if (ny == 0) { acc = " + sample("ivec2(0, 0)") + "; }\n";
      out += "  else {\n";
      out += "    float w0 = bl_ts_blur_weight(" + std::to_string(filter) + ", 0.0);\n";
      out += "    float sy = w0;\n";
      out += "    for (int j = 1; j <= ny; j++) { sy += 2.0 * bl_ts_blur_weight(" +
             std::to_string(filter) + ", float(j) / ry); }\n";
      out += "    acc = (w0 / sy) * " + sample("ivec2(0, 0)") + ";\n";
      out += "    for (int j = 1; j <= ny; j++) {\n";
      out += "      float w = bl_ts_blur_weight(" + std::to_string(filter) +
             ", float(j) / ry) / sy;\n";
      out += "      acc += w * (" + sample("ivec2(0, j)") + " + " + sample("ivec2(0, -j)") +
             ");\n";
      out += "    }\n";
      out += "  }\n";
    }
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      std::string expr = "acc";
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          expr = convert_expr(expr, spec.source_type, spec.target_channel);
        }
        expr = convert_expr(expr, spec.target_channel, VType::Color);
      }
      else {
        expr = convert_expr(expr, spec.source_type, VType::Color);
      }
      out += "  imageStore(img_output" + std::to_string(k) + ", gid, " + expr + ");\n";
    }
    out += "}\n";
    return out;
  }

  /* Blur filter (COM01, relative units REL02): Global pass node. `Size X` / `Size Y` are
   * relative to the evaluated tile per axis (0..1, 1 spans the full tile) and convert to the
   * pixel radius of the current output grid. The tap window is exact (`ceil(radius) + 1` per
   * side) and weights are normalized like the compositor weights caches; Gaussian and Fast
   * Gaussian always use the separable product, other kernels follow the Separable toggle. */
private:
  void emit_blur_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 3 || !cn.inputs[0].is_pass_input) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "blur_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    if (!blur_helper_emitted_) {
      out += blur_weight_glsl();
      blur_helper_emitted_ = true;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const int filter = texture_blur::filter_is_valid(cn.node->custom1) ?
                           cn.node->custom1 :
                           int(texture_blur::BlurFilter::FastGauss);
    const bool separable = texture_blur::blur_uses_separable(
        filter, (cn.node->custom2 & TEX_BLUR_SEPARABLE_ON) != 0);
    const std::string filter_s = std::to_string(filter);
    const std::string max_size_uv = glsl_float(texture_blur::kMaxBlurSizeUV);
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);

    std::string decls;
    const std::string radius_x = read_input(cn.inputs[1], VType::Float, "co", "blur_rx", decls);
    const std::string radius_y = read_input(cn.inputs[2], VType::Float, "co", "blur_ry", decls);

    auto sample = [&](const std::string &offset) {
      return "bl_ts_sample_pixel_center(" + sampler + ", vec2(center + " + offset +
             "), nominal, " + std::to_string(pi.halo) + ", " + std::to_string(int(pi.read)) +
             ", 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ")";
    };

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float sux = " + radius_x + ";\n";
    body += "  float suy = " + radius_y + ";\n";
    body += "  sux = (sux >= 0.0) ? min(sux, " + max_size_uv + ") : 0.0;\n";
    body += "  suy = (suy >= 0.0) ? min(suy, " + max_size_uv + ") : 0.0;\n";
    body += "  float rx = sux * dims.x;\n";
    body += "  float ry = suy * dims.y;\n";
    body += "  int nx = (rx > 0.0) ? int(ceil(rx)) : 0;\n";
    body += "  int ny = (ry > 0.0) ? int(ceil(ry)) : 0;\n";
    body += "  if (nx == 0 && ny == 0) { return " +
            convert_expr(sample("ivec2(0, 0)"), VType::Color, cn.outputs[0]) + "; }\n";
    body += "  float w0 = bl_ts_blur_weight(" + filter_s + ", 0.0);\n";
    if (separable) {
      body += "  float sx = w0;\n  float sy = w0;\n";
      body += "  for (int i = 1; i <= nx; i++) { sx += 2.0 * bl_ts_blur_weight(" +
              filter_s + ", float(i) / rx); }\n";
      body += "  for (int j = 1; j <= ny; j++) { sy += 2.0 * bl_ts_blur_weight(" +
              filter_s + ", float(j) / ry); }\n";
      body += "  float w0x = w0 / sx;\n  float w0y = w0 / sy;\n";
      body += "  vec4 acc = (w0x * w0y) * " + sample("ivec2(0, 0)") + ";\n";
      body += "  for (int i = 1; i <= nx; i++) {\n";
      body += "    float w = (bl_ts_blur_weight(" + filter_s + ", float(i) / rx) / sx) * w0y;\n";
      body += "    acc += w * (" + sample("ivec2(i, 0)") + " + " + sample("ivec2(-i, 0)") + ");\n";
      body += "  }\n";
      body += "  for (int j = 1; j <= ny; j++) {\n";
      body += "    float w = w0x * (bl_ts_blur_weight(" + filter_s + ", float(j) / ry) / sy);\n";
      body += "    acc += w * (" + sample("ivec2(0, j)") + " + " + sample("ivec2(0, -j)") + ");\n";
      body += "  }\n";
      body += "  for (int j = 1; j <= ny; j++) {\n";
      body += "    float wy = bl_ts_blur_weight(" + filter_s + ", float(j) / ry) / sy;\n";
      body += "    for (int i = 1; i <= nx; i++) {\n";
      body += "      float w = (bl_ts_blur_weight(" + filter_s +
              ", float(i) / rx) / sx) * wy;\n";
      body += "      acc += w * (" + sample("ivec2(i, j)") + " + " + sample("ivec2(-i, j)") +
              " + " + sample("ivec2(i, -j)") + " + " + sample("ivec2(-i, -j)") + ");\n";
      body += "    }\n";
      body += "  }\n";
      body += "  vec4 result = acc;\n";
    }
    else {
      body += "  float total = w0;\n";
      body += "  for (int i = 1; i <= nx; i++) { total += 2.0 * bl_ts_blur_weight(" +
              filter_s + ", float(i) / rx); }\n";
      body += "  for (int j = 1; j <= ny; j++) { total += 2.0 * bl_ts_blur_weight(" +
              filter_s + ", float(j) / ry); }\n";
      body += "  for (int j = 1; j <= ny; j++) {\n";
      body += "    float gy = float(j) / ry;\n";
      body += "    for (int i = 1; i <= nx; i++) {\n";
      body += "      float gx = float(i) / rx;\n";
      body += "      total += 4.0 * bl_ts_blur_weight(" + filter_s +
              ", length(vec2(gx, gy)));\n";
      body += "    }\n";
      body += "  }\n";
      body += "  vec4 acc = (w0 / total) * " + sample("ivec2(0, 0)") + ";\n";
      body += "  for (int i = 1; i <= nx; i++) {\n";
      body += "    float w = bl_ts_blur_weight(" + filter_s + ", float(i) / rx) / total;\n";
      body += "    acc += w * (" + sample("ivec2(i, 0)") + " + " + sample("ivec2(-i, 0)") + ");\n";
      body += "  }\n";
      body += "  for (int j = 1; j <= ny; j++) {\n";
      body += "    float w = bl_ts_blur_weight(" + filter_s + ", float(j) / ry) / total;\n";
      body += "    acc += w * (" + sample("ivec2(0, j)") + " + " + sample("ivec2(0, -j)") + ");\n";
      body += "  }\n";
      body += "  for (int j = 1; j <= ny; j++) {\n";
      body += "    float gy = float(j) / ry;\n";
      body += "    for (int i = 1; i <= nx; i++) {\n";
      body += "      float gx = float(i) / rx;\n";
      body += "      float w = bl_ts_blur_weight(" + filter_s +
              ", length(vec2(gx, gy))) / total;\n";
      body += "      acc += w * (" + sample("ivec2(i, j)") + " + " + sample("ivec2(-i, j)") +
              " + " + sample("ivec2(i, -j)") + " + " + sample("ivec2(-i, -j)") + ");\n";
      body += "    }\n";
      body += "  }\n";
      body += "  vec4 result = acc;\n";
    }
    body += "  return " + convert_expr("result", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Dirt (AGE02): Global pass node. Mirrors `node_texture_dirt_math.hh` in GLSL: the Height
   * input is materialized whole and tapped at pixel centers with the GPU04 border rules, the
   * AO disc covers all integer offsets with dx^2 + dy^2 <= 16, the cavity uses the COM04
   * 3x3 Soften kernel, and the noise is a toroidal value-noise lattice. Mask, Amount,
   * Contrast and Scale are read per pixel. In material mode the Height passes through as a
   * diagnostic fallback (no pixel grid). */
  /* Curvature (AGE01): Global pass node. Mirrors `node_texture_curvature_math.hh`. The Height
   * input is materialized whole and sampled bilinearly at pixel centers with the GPU04 border
   * rules (Repeat when Tileable, Extend otherwise); Intensity, Radius and Quality are read at the
   * current pixel center. Smooth integrates the height Laplacian over a disc, Sobel converts the
   * height to tangent normals with the PBR02 Scharr kernel and takes the Sobel divergence of the
   * normal XY components. In material mode the Height passes through as a diagnostic fallback. */
  void emit_curvature_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 1) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "curv_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    std::string decls;
    sampling_helper_emitted_ = true;
    const std::string intensity =
        (cn.inputs.size() > 1) ?
            read_input(cn.inputs[1], VType::Float, "co", "curv_int_in", decls) :
            glsl_float(texture_curvature::kDefaultIntensity);
    const std::string radius =
        (cn.inputs.size() > 2) ?
            read_input(cn.inputs[2], VType::Float, "co", "curv_rad_in", decls) :
            glsl_float(texture_curvature::kDefaultRadius);
    const std::string quality =
        (cn.inputs.size() > 3) ?
            read_input(cn.inputs[3], VType::Float, "co", "curv_q_in", decls) :
            glsl_float(float(texture_curvature::kDefaultQuality));

    std::string hdecls;
    std::string hconst_decl;
    if (!cn.inputs[0].is_pass_input) {
      const std::string hval = read_input(cn.inputs[0], VType::Float, "co", "curv_h", hdecls);
      hconst_decl = "  float curv_hconst = " + hval + ";\n";
    }

    std::string body;
    body += decls;
    body += hdecls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  vec2 center = floor(px + vec2(0.5));\n";
    body += "  float curv_gain = " + intensity + ";\n";
    body += "  curv_gain = (abs(curv_gain) < 1.0e38) ? clamp(curv_gain, 0.0, 100.0) : 1.0;\n";

    if (cn.inputs[0].is_pass_input) {
      const CInput &cin = cn.inputs[0];
      const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
      const int ext_x = (pi.ext_x == 2) ? 2 : 1;
      const int ext_y = (pi.ext_y == 2) ? 2 : 1;
      const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
      body += "  #define BL_CURV_H(dx, dy) (bl_ts_sample_pixel_center(" + sampler +
              ", center + vec2(dx, dy), nominal, " + std::to_string(pi.halo) + ", " +
              std::to_string(int(pi.read)) + ", 1, " + std::to_string(ext_x) + ", " +
              std::to_string(ext_y) + ").x)\n";
    }
    else {
      body += hconst_decl;
      body += "  #define BL_CURV_H(dx, dy) (curv_hconst)\n";
    }

    if (cn.node->custom1 == texture_curvature::kAlgorithmSobel) {
      body += R"GLSL(
  float curv_div = 0.0;
  for (int sy = -1; sy <= 1; sy++) {
    for (int sx = -1; sx <= 1; sx++) {
      float ngx = 0.0;
      float ngy = 0.0;
      for (int hy = -1; hy <= 1; hy++) {
        for (int hx = -1; hx <= 1; hx++) {
          float hh = BL_CURV_H(float(sx + hx), float(sy + hy));
          ngx += float(hx) * float(hy == 0 ? 10 : 3) * hh;
          ngy += float(hy) * float(hx == 0 ? 10 : 3) * hh;
        }
      }
      ngx *= (1.0 / 32.0);
      ngy *= (1.0 / 32.0);
      float nx = -ngx;
      float ny = -ngy;
      float inv_len = 1.0 / sqrt(nx * nx + ny * ny + 1.0);
      nx *= inv_len;
      ny *= inv_len;
      float sx_w = float(sx) * float(sy == 0 ? 2 : 1);
      float sy_w = float(sy) * float(sx == 0 ? 2 : 1);
      curv_div += sx_w * nx + sy_w * ny;
    }
  }
  curv_div *= (1.0 / 8.0);
  float curv_out = clamp(0.5 + curv_div * curv_gain, 0.0, 1.0);
)GLSL";
    }
    else {
      body += "  float curv_rad = " + radius + ";\n";
      body += "  curv_rad = (abs(curv_rad) < 1.0e38) ? clamp(curv_rad, 1.0, 64.0) : 4.0;\n";
      body += "  float curv_qf = " + quality + ";\n";
      body += "  curv_qf = (abs(curv_qf) < 1.0e38) ? curv_qf : 4.0;\n";
      body += "  int curv_q = clamp(int(floor(curv_qf + 0.5)), 2, 16);\n";
      body += "  float curv_step = curv_rad / float(curv_q);\n";
      body += "  float curv_h4 = 4.0 * BL_CURV_H(0.0, 0.0);\n";
      body += "  float curv_acc = 0.0;\n";
      body += "  for (int oy = 0; oy < curv_q; oy++) {\n";
      body += "    for (int ox = 0; ox < curv_q; ox++) {\n";
      body += "      float fx = float(ox) * curv_step;\n";
      body += "      float fy = float(oy) * curv_step;\n";
      body += "      float corners = BL_CURV_H(fx, fy) + BL_CURV_H(-fx, -fy) + "
              "BL_CURV_H(fx, -fy) + BL_CURV_H(-fx, fy);\n";
      body += "      float w = (curv_rad - sqrt(fx * fx + fy * fy)) / curv_rad;\n";
      body += "      curv_acc += (curv_h4 - corners) * w;\n";
      body += "    }\n";
      body += "  }\n";
      body += "  float curv_mean = curv_acc / float(curv_q * curv_q);\n";
      body += "  float curv_out = clamp(0.5 + (curv_mean * curv_gain) / curv_rad, 0.0, 1.0);\n";
    }
    body += "  #undef BL_CURV_H\n";
    body += "  return " + convert_expr("curv_out", VType::Float, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Normal to Curvature (AGE01): Global pass node. Mirrors
   * `node_texture_normal_to_curvature_math.hh` in GLSL: decode the tangent normal map per tap,
   * normalize XY and take the divergence (Smooth central difference at +/-1 pixel or Sobel 3x3
   * weighted divergence), encoded around 0.5 and clamped to [0, 1]. The Normal input is
   * materialized whole and sampled at pixel centers with the GPU04 border rules. */
  void emit_normal_to_curvature_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 1) {
      out += begin(0);
      out += "  return " + convert_expr("0.5", VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    if (!cn.inputs[0].is_pass_input) {
      /* Constant or unlinked Normal: no spatial variation, zero divergence. */
      out += begin(0);
      out += "  return " + convert_expr("0.5", VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    sampling_helper_emitted_ = true;
    std::string decls;
    const std::string intensity =
        (cn.inputs.size() > 1) ?
            read_input(cn.inputs[1], VType::Float, "co", "n2c_int_in", decls) :
            glsl_float(texture_normal_to_curvature::kDefaultIntensity);

    const bool directx = (cn.node->custom1 & 1) != 0;
    const int algorithm = ((cn.node->custom1 >> 1) & 0x3) ==
                                  texture_normal_to_curvature::kAlgorithmSobel ?
                              texture_normal_to_curvature::kAlgorithmSobel :
                              texture_normal_to_curvature::kAlgorithmSmooth;

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    const std::string decode = "bl_n2c_decode_" + std::to_string(idx);

    out += "vec2 " + decode + "(vec3 c)\n{\n";
    out += "  float nx = (abs(c.r) < 1.0e38) ? c.r * 2.0 - 1.0 : 0.0;\n";
    out += "  float ny = (abs(c.g) < 1.0e38) ? c.g * 2.0 - 1.0 : 0.0;\n";
    out += "  float nz = (abs(c.b) < 1.0e38) ? c.b * 2.0 - 1.0 : 1.0;\n";
    if (directx) {
      out += "  ny = -ny;\n";
    }
    out += "  float len2 = nx * nx + ny * ny + nz * nz;\n";
    out += "  float inv_len = len2 > 1.0e-12 ? inversesqrt(len2) : 0.0;\n";
    out += "  return vec2(nx * inv_len, ny * inv_len);\n";
    out += "}\n\n";

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float n2c_gain = " + intensity + ";\n";
    body += "  n2c_gain = (abs(n2c_gain) < 1.0e38) ? clamp(n2c_gain, 0.0, 100.0) : 1.0;\n";
    body += "  #define BL_N2C_TAP(DX, DY) bl_ts_sample_pixel_center(" + sampler +
            ", center + ivec2(DX, DY), nominal, " + std::to_string(pi.halo) + ", " +
            std::to_string(int(pi.read)) + ", 0, " + std::to_string(ext_x) + ", " +
            std::to_string(ext_y) + ").rgb\n";
    if (algorithm == texture_normal_to_curvature::kAlgorithmSobel) {
      body += R"GLSL(
  float n2c_div = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 n = )GLSL" + decode + R"GLSL((BL_N2C_TAP(dx, dy));
      float sx = float(dx) * float(dy == 0 ? 2 : 1);
      float sy = float(dy) * float(dx == 0 ? 2 : 1);
      n2c_div += sx * n.x + sy * n.y;
    }
  }
  n2c_div *= (1.0 / 8.0);
)GLSL";
    }
    else {
      body += "  vec2 n2c_l = " + decode + "(BL_N2C_TAP(-1, 0));\n";
      body += "  vec2 n2c_r = " + decode + "(BL_N2C_TAP(1, 0));\n";
      body += "  vec2 n2c_d = " + decode + "(BL_N2C_TAP(0, -1));\n";
      body += "  vec2 n2c_u = " + decode + "(BL_N2C_TAP(0, 1));\n";
      body += "  float n2c_div = 0.5 * (n2c_r.x - n2c_l.x) + 0.5 * (n2c_u.y - n2c_d.y);\n";
    }
    body += "  #undef BL_N2C_TAP\n";
    body += "  float n2c_out = clamp(0.5 + n2c_div * n2c_gain, 0.0, 1.0);\n";
    body += "  return " + convert_expr("n2c_out", VType::Float, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  std::string dirt_helper_glsl() const
  {
    return R"GLSL(
uint bl_ts_dirt_hash(int ix, int iy, int cells)
{
  uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(cells) * 1274126177u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return h;
}

float bl_ts_dirt_value(int ix, int iy, int cells)
{
  return float(bl_ts_dirt_hash(ix, iy, cells) & 0xFFFFFFu) * (1.0 / 16777216.0);
}

float bl_ts_dirt_finite(float v)
{
  return (abs(v) < 1.0e38) ? v : 0.0;
}

float bl_ts_dirt_noise(vec2 grid, vec2 dims, int cells)
{
  if (cells <= 0) {
    return 0.0;
  }
  float u = (grid.x + 0.5) * float(cells) / dims.x;
  float v = (grid.y + 0.5) * float(cells) / dims.y;
  float fu = floor(u);
  float fv = floor(v);
  int ix0 = int(fu) % cells;
  int iy0 = int(fv) % cells;
  ix0 = (ix0 < 0) ? ix0 + cells : ix0;
  iy0 = (iy0 < 0) ? iy0 + cells : iy0;
  int ix1 = (ix0 + 1) % cells;
  int iy1 = (iy0 + 1) % cells;
  float tx = u - fu;
  float ty = v - fv;
  tx = tx * tx * (3.0 - 2.0 * tx);
  ty = ty * ty * (3.0 - 2.0 * ty);
  float n00 = bl_ts_dirt_value(ix0, iy0, cells);
  float n10 = bl_ts_dirt_value(ix1, iy0, cells);
  float n01 = bl_ts_dirt_value(ix0, iy1, cells);
  float n11 = bl_ts_dirt_value(ix1, iy1, cells);
  return mix(mix(n00, n10, tx), mix(n01, n11, tx), ty);
}
)GLSL";
  }

  void emit_dirt_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 1) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "dirt_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    if (!dirt_helper_emitted_) {
      out += dirt_helper_glsl();
      dirt_helper_emitted_ = true;
    }

    std::string decls;
    const std::string amount = (cn.inputs.size() > 2) ?
                                   read_input(cn.inputs[2], VType::Float, "co", "dirt_amt", decls) :
                                   glsl_float(texture_dirt::kDefaultAmount);
    const std::string contrast =
        (cn.inputs.size() > 3) ?
            read_input(cn.inputs[3], VType::Float, "co", "dirt_con", decls) :
            glsl_float(texture_dirt::kDefaultContrast);
    const std::string scale = (cn.inputs.size() > 4) ?
                                  read_input(cn.inputs[4], VType::Float, "co", "dirt_scl", decls) :
                                  glsl_float(texture_dirt::kDefaultScale);
    const std::string mask = (cn.inputs.size() > 1) ?
                                 read_input(cn.inputs[1], VType::Float, "co", "dirt_msk", decls) :
                                 "1.0";

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";

    if (cn.inputs[0].is_pass_input) {
      const CInput &cin = cn.inputs[0];
      const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
      const int ext_x = (pi.ext_x == 2) ? 2 : 1;
      const int ext_y = (pi.ext_y == 2) ? 2 : 1;
      const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
      auto sample = [&](const std::string &offset) {
        return "vec4 bl_ts_sample_pixel_center(" + sampler + ", vec2(center + " + offset +
               "), nominal, " + std::to_string(pi.halo) + ", " + std::to_string(int(pi.read)) +
               ", 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ")";
      };
      body += "  #define BL_TS_DIRT_SAMPLE(dx, dy) (bl_ts_sample_pixel_center(" + sampler +
              ", vec2(center + ivec2(dx, dy)), nominal, " + std::to_string(pi.halo) + ", " +
              std::to_string(int(pi.read)) + ", 0, " + std::to_string(ext_x) + ", " +
              std::to_string(ext_y) + ").x)\n";
      if (cn.node->type_legacy == TEX_NODE_EDGE_WEAR) {
        body += "  int r = int(floor(clamp(" + contrast + ", 1.0, 64.0) + 0.5));\n";
        body += R"GLSL(
  float avg_h = (BL_TS_DIRT_SAMPLE(r, 0) + BL_TS_DIRT_SAMPLE(-r, 0) +
                 BL_TS_DIRT_SAMPLE(0, r) + BL_TS_DIRT_SAMPLE(0, -r)) * 0.25;
  float curvature = BL_TS_DIRT_SAMPLE(0, 0) - avg_h;
  #undef BL_TS_DIRT_SAMPLE
)GLSL";
        body += "  float wear = clamp(curvature * clamp(" + amount + ", 0.0, 1000.0), 0.0, 1.0);\n";
        body += "  wear *= 1.0 - clamp(" + scale + ", 0.0, 1.0) * bl_ts_dirt_noise(vec2(center), dims, 32);\n";
        body += "  wear *= clamp(" + mask + ", 0.0, 1.0);\n";
        out += begin(0) + body + "  return " + convert_expr("wear", VType::Float, cn.outputs[0]) + ";\n}\n\n";
        return;
      }
      body += "  float dirt_hc = bl_ts_dirt_finite(BL_TS_DIRT_SAMPLE(0, 0));\n";
      body += "  float dirt_occ = 0.0;\n";
      body += "  for (int dy = -4; dy <= 4; dy++) {\n";
      body += "    for (int dx = -4; dx <= 4; dx++) {\n";
      body += "      if (dx * dx + dy * dy > 16 || (dx == 0 && dy == 0)) { continue; }\n";
      body += "      float hn = bl_ts_dirt_finite(BL_TS_DIRT_SAMPLE(dx, dy));\n";
      body += "      dirt_occ += clamp(hn - dirt_hc, 0.0, 1.0);\n";
      body += "    }\n";
      body += "  }\n";
      body += "  float dirt_ao = clamp(dirt_occ * (1.0 / 49.0), 0.0, 1.0);\n";
      body += "  float dirt_sm = 0.0;\n";
      body += "  for (int dy = -1; dy <= 1; dy++) {\n";
      body += "    for (int dx = -1; dx <= 1; dx++) {\n";
      body += "      float w = float((dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1));\n";
      body += "      dirt_sm += w * bl_ts_dirt_finite(BL_TS_DIRT_SAMPLE(dx, dy));\n";
      body += "    }\n";
      body += "  }\n";
      body += "  dirt_sm *= (1.0 / 16.0);\n";
      body += "  float dirt_cavity = clamp(dirt_sm - dirt_hc, 0.0, 1.0);\n";
      body += "  #undef BL_TS_DIRT_SAMPLE\n";
    }
    else {
      /* Unlinked Height: the height field is the constant input value, so both the AO disc
       * and the cavity collapse to 0 (same as the CPU path on a flat grid). */
      std::string hdecls;
      const std::string hval = read_input(cn.inputs[0], VType::Float, "co", "dirt_h", hdecls);
      body += hdecls;
      body += "  float dirt_hc = bl_ts_dirt_finite(" + hval + ");\n";
      body += "  float dirt_ao = 0.0;\n";
      body += "  float dirt_cavity = 0.0;\n";
    }

    body += "  float dirt_scale = " + scale + ";\n";
    body += "  int dirt_cells = (abs(dirt_scale) < 1.0e38) ? "
            "clamp(int(floor(clamp(dirt_scale, -1000.0, 1000.0) + 0.5)), 0, " +
            std::to_string(texture_dirt::kMaxNoiseCells) + ") : 0;\n";
    body += "  float dirt_noise = bl_ts_dirt_noise(vec2(center), dims, dirt_cells);\n";
    body += "  float dirt_occ_f = clamp(0.5 * dirt_ao + 0.5 * dirt_cavity, 0.0, 1.0);\n";
    body += "  float dirt_raw = dirt_occ_f * (0.6 + 0.8 * dirt_noise);\n";
    body += "  float dirt_con = " + contrast + ";\n";
    body += "  dirt_con = (abs(dirt_con) < 1.0e38) ? clamp(dirt_con, 0.0, 100.0) : 1.0;\n";
    body += "  float dirt_v = clamp((dirt_raw - 0.5) * dirt_con + 0.5, 0.0, 1.0);\n";
    body += "  float dirt_amt = " + amount + ";\n";
    body += "  dirt_amt = (abs(dirt_amt) < 1.0e38) ? clamp(dirt_amt, 0.0, 1000.0) : 0.0;\n";
    body += "  float dirt_msk = " + mask + ";\n";
    body += "  dirt_msk = (abs(dirt_msk) < 1.0e38) ? clamp(dirt_msk, 0.0, 1.0) : 0.0;\n";
    body += "  float dirt_out = clamp(dirt_v * dirt_amt * dirt_msk, 0.0, 1.0);\n";
    body += "  return " + convert_expr("dirt_out", VType::Float, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Height to Normal (PBR02): Global pass node. Mirrors `node_texture_height_to_normal_math.hh`
   * and the CPU kernel in GLSL: centered 3x3 Scharr operator with bilinear taps at the Spatial
   * Scale spacing, UV slope from the nominal pixel resolution, unit tangent normal encoding and
   * OpenGL/DirectX green convention. */
  void emit_height_to_normal_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.is_empty()) {
      /* Material mode has no pixel grid: document the pass-through fallback (Cycles fails
       * explicitly in intern/cycles/blender/shader.cpp). */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.5" :
                                     read_input(cn.inputs[0], VType::Float, "co", "h2n_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    std::string decls;
    const std::string intensity =
        (cn.inputs.size() > 1) ?
            read_input(cn.inputs[1], VType::Float, "co", "h2n_int", decls) :
            glsl_float(1.0f);
    const std::string spatial =
        (cn.inputs.size() > 2) ?
            read_input(cn.inputs[2], VType::Float, "co", "h2n_scl", decls) :
            glsl_float(1.0f);

    std::string body;
    body += decls;
    body += "  float h2n_it = " + intensity + ";\n";
    body += "  h2n_it = (abs(h2n_it) < 1.0e38) ? clamp(h2n_it, 0.0, 100.0) : 1.0;\n";
    body += "  float h2n_sc = " + spatial + ";\n";
    body += "  h2n_sc = (abs(h2n_sc) < 1.0e38) ? clamp(h2n_sc, 0.01, 64.0) : 1.0;\n";

    if (!cn.inputs[0].is_pass_input) {
      /* Unlinked Height: flat field, zero slope, alpha 1. */
      body += "  vec4 h2n_out = vec4(0.5, 0.5, 1.0, 1.0);\n";
      body += "  return " + convert_expr("h2n_out", VType::Color, cn.outputs[0]) + ";\n";
      out += begin(0) + body + "}\n\n";
      return;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    const std::string sample_args = "nominal, " + std::to_string(pi.halo) + ", " +
                                    std::to_string(int(pi.read)) + ", 1, " +
                                    std::to_string(ext_x) + ", " + std::to_string(ext_y);
    const bool directx = (cn.node->custom1 & 1) != 0;
    const bool force_alpha = (cn.node->custom2 & 2) != 0;

    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), vec2(max(params[0], 1.0), max(params[1], 1.0)));\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  #define BL_H2N_TAP(X, Y) bl_ts_sample_pixel_center(" + sampler +
            ", vec2(X, Y), " + sample_args + ")\n";
    body += "  float h2n_gx = 0.0;\n";
    body += "  float h2n_gy = 0.0;\n";
    body += "  for (int dy = -1; dy <= 1; dy++) {\n";
    body += "    for (int dx = -1; dx <= 1; dx++) {\n";
    body += "      if (dx == 0 && dy == 0) { continue; }\n";
    body += "      float h2n_wx = float(dx) * float((dy == 0) ? 10 : 3);\n";
    body += "      float h2n_wy = float(dy) * float((dx == 0) ? 10 : 3);\n";
    body += "      float h2n_h = BL_H2N_TAP(float(center.x) + float(dx) * h2n_sc, "
            "float(center.y) + float(dy) * h2n_sc).x;\n";
    body += "      h2n_gx += h2n_wx * h2n_h;\n";
    body += "      h2n_gy += h2n_wy * h2n_h;\n";
    body += "    }\n";
    body += "  }\n";
    body += "  h2n_gx *= (1.0 / 32.0) * params[0] / h2n_sc;\n";
    body += "  h2n_gy *= (1.0 / 32.0) * params[1] / h2n_sc;\n";
    body += "  vec4 h2n_c = BL_H2N_TAP(float(center.x), float(center.y));\n";
    body += "  #undef BL_H2N_TAP\n";
    body += "  float h2n_nx = -h2n_it * h2n_gx;\n";
    body += std::string("  float h2n_ny = ") + (directx ? "h2n_it * h2n_gy;\n" : "-h2n_it * h2n_gy;\n");
    body += "  float h2n_len = sqrt(h2n_nx * h2n_nx + h2n_ny * h2n_ny + 1.0);\n";
    body += "  float h2n_inv = h2n_len > 0.0 ? 1.0 / h2n_len : 1.0;\n";
    body += "  vec3 h2n_rgb = vec3(h2n_nx * h2n_inv, h2n_ny * h2n_inv, h2n_inv) * 0.5 + 0.5;\n";
    body += std::string("  float h2n_a = ") + (force_alpha ? "1.0;\n" : "h2n_c.a;\n");
    body += "  vec4 h2n_out = vec4(h2n_rgb, h2n_a);\n";
    body += "  return " + convert_expr("h2n_out", VType::Color, cn.outputs[0]) + ";\n";
    out += begin(0) + body + "}\n\n";
  }

  /* Value to AO (PBR03): Global pass node. Mirrors `node_texture_value_to_ao_math.hh` in
   * GLSL. The Value input is materialized whole and tapped bilinearly at pixel centers with
   * the GPU04 border rules (Repeat when Tileable, Extend otherwise); Radius, Strength and
   * Bias are read at the pixel center. A local surface tangent is reconstructed from central
   * gradients, N directions march S radial taps, and each direction measures the horizon
   * elevation above the local tangent plane (raised to a minimum of Bias), weighted by linear
   * distance attenuation:
   *   occlusion = max(sin(atan(horizon)) - sin(atan(base)), 0) * (1 - r / Radius)
   *   AO = clamp(1 - Strength * mean(occlusion), 0, 1) */
  void emit_value_to_ao_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.is_empty()) {
      /* Material mode has no pixel grid: AO is 1 (unoccluded) as the diagnostic fallback
       * (Cycles fails explicitly in intern/cycles/blender/shader.cpp). */
      out += begin(0);
      out += "  return " + convert_expr("1.0", VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const bool non_square = (cn.node->custom2 & texture_value_to_ao::NON_SQUARE_BIT) != 0;
    const int samples = texture_value_to_ao::quality_samples(
        (int(cn.node->custom1) & texture_value_to_ao::QUALITY_MASK) >>
        texture_value_to_ao::QUALITY_SHIFT);
    const float depth = texture_value_to_ao::sanitize_depth(cn.node->custom3);

    std::string decls;
    const std::string radius =
        (cn.inputs.size() > 1) ?
            read_input(cn.inputs[1], VType::Float, "co", "vao_rad", decls) :
            glsl_float(texture_value_to_ao::kDefaultRadius);
    const std::string strength =
        (cn.inputs.size() > 2) ?
            read_input(cn.inputs[2], VType::Float, "co", "vao_str", decls) :
            glsl_float(texture_value_to_ao::kDefaultStrength);
    const std::string bias =
        (cn.inputs.size() > 3) ?
            read_input(cn.inputs[3], VType::Float, "co", "vao_bias", decls) :
            glsl_float(texture_value_to_ao::kDefaultBiasDeg);

    if (!cn.inputs[0].is_pass_input) {
      /* Unlinked Value: constant field, every tap matches the center, AO is 1. */
      std::string body = decls;
      body += "  return " + convert_expr("1.0", VType::Float, cn.outputs[0]) + ";\n";
      out += begin(0) + body + "}\n\n";
      return;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    const std::string sample_args = "nominal, " + std::to_string(pi.halo) + ", " +
                                    std::to_string(int(pi.read)) + ", 1, " +
                                    std::to_string(ext_x) + ", " + std::to_string(ext_y);

    std::string body;
    body += decls;
    body += "  float vao_rad = " + radius + ";\n";
    body += "  vao_rad = (abs(vao_rad) < 1.0e38) ? clamp(vao_rad, 0.0, 64.0) : " +
            glsl_float(texture_value_to_ao::kDefaultRadius) + ";\n";
    body += "  float vao_str = " + strength + ";\n";
    body += "  vao_str = (abs(vao_str) < 1.0e38) ? clamp(vao_str, 0.0, 100.0) : " +
            glsl_float(texture_value_to_ao::kDefaultStrength) + ";\n";
    body += "  float vao_bias = " + bias + ";\n";
    body += "  vao_bias = (abs(vao_bias) < 1.0e38) ? clamp(vao_bias, 0.0, 89.0) : " +
            glsl_float(texture_value_to_ao::kDefaultBiasDeg) + ";\n";
    body += "  vec2 vao_dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 vao_px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), vao_dims);\n";
    body += "  ivec2 vao_center = ivec2(floor(vao_px + vec2(0.5)));\n";
    body += "  #define BL_VAO_TAP(X, Y) bl_ts_sample_pixel_center(" + sampler +
            ", vec2(X, Y), " + sample_args + ")\n";
    body += "  float vao_h0 = BL_VAO_TAP(float(vao_center.x), float(vao_center.y)).x;\n";
    body += "  float vao_gx = (BL_VAO_TAP(float(vao_center.x + 1), float(vao_center.y)).x - "
            "BL_VAO_TAP(float(vao_center.x - 1), float(vao_center.y)).x) * " +
            glsl_float(depth) + " * vao_dims.x * 0.5;\n";
    body += "  float vao_gy = (BL_VAO_TAP(float(vao_center.x), float(vao_center.y + 1)).x - "
            "BL_VAO_TAP(float(vao_center.x), float(vao_center.y - 1)).x) * " +
            glsl_float(depth) + " * " +
            std::string(non_square ? "vao_dims.x" : "vao_dims.y") + " * 0.5;\n";
    body += "  float vao_tb = tan(radians(vao_bias));\n";
    body += "  float vao_occ = 0.0;\n";
    body += "  const int vao_n_dir = " + std::to_string(samples) + ";\n";
    body += "  const int vao_steps = " + std::to_string(texture_value_to_ao::kRaySteps) + ";\n";
    body += "  for (int k = 0; k < vao_n_dir; k++) {\n";
    body += "    float vao_ang = 6.28318530717958647692 * float(k) / float(vao_n_dir);\n";
    body += "    vec2 vao_dir = vec2(cos(vao_ang), sin(vao_ang));\n";
    body += "    float vao_dir_tan = vao_gx * vao_dir.x + vao_gy * vao_dir.y;\n";
    body += "    float vao_base = max(vao_dir_tan, vao_tb);\n";
    body += "    float vao_hor = vao_base;\n";
    body += "    float vao_hr = 0.0;\n";
    body += "    for (int j = 1; j <= vao_steps; j++) {\n";
    body += "      float vao_t = vao_rad * float(j) / float(vao_steps);\n";
    body += "      vec2 vao_off = vec2(vao_dir.x * vao_t * vao_dims.x, vao_dir.y * vao_t * " +
            std::string(non_square ? "vao_dims.x" : "vao_dims.y") + ");\n";
    body += "      float vao_ht = BL_VAO_TAP(float(vao_center.x) + vao_off.x, "
            "float(vao_center.y) + vao_off.y).x;\n";
    body += "      float vao_dz = (vao_ht - vao_h0) * " + glsl_float(depth) + ";\n";
    body += "      float vao_slope = vao_t > 1.0e-6 ? vao_dz / vao_t : vao_base;\n";
    body += "      if (vao_slope > vao_hor + " + glsl_float(texture_value_to_ao::kHorizonEpsilon) + ") {\n";
    body += "        vao_hor = vao_slope;\n";
    body += "        vao_hr = vao_t;\n";
    body += "      }\n";
    body += "    }\n";
    body += "    if (vao_hor > vao_base) {\n";
    body += "      float vao_sh = vao_hor / sqrt(1.0 + vao_hor * vao_hor);\n";
    body += "      float vao_sb = vao_base / sqrt(1.0 + vao_base * vao_base);\n";
    body += "      float vao_w = vao_rad > 1.0e-6 ? max(0.0, 1.0 - vao_hr / vao_rad) : 0.0;\n";
    body += "      vao_occ += max(vao_sh - vao_sb, 0.0) * vao_w;\n";
    body += "    }\n";
    body += "  }\n";
    body += "  #undef BL_VAO_TAP\n";
    body += "  float vao_ao = clamp(1.0 - vao_str * vao_occ / float(vao_n_dir), 0.0, 1.0);\n";
    body += "  return " + convert_expr("vao_ao", VType::Float, cn.outputs[0]) + ";\n";
    out += begin(0) + body + "}\n\n";
  }

  /* Normal to AO (PBR10): Global pass node. Mirrors `node_texture_normal_to_ao_math.hh` in
   * GLSL. The Normal input is materialized whole and tapped bilinearly at pixel centers with
   * the GPU04 border rules (Repeat when Tileable, Extend otherwise); Radius, Strength and
   * Bias are read at the pixel center. N directions march S radial taps; each tap decodes the
   * sampled normal into a surface gradient and integrates its slope along the direction
   * relative to the center tangent plane. The per-direction horizon is reduced through the
   * angle Bias into an occlusion sine:
   *   AO = clamp(1 - Strength * mean(sin(max(0, atan(horizon) - Bias))), 0, 1) */
  void emit_normal_to_ao_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.is_empty()) {
      /* Material mode has no pixel grid: AO is 1 (unoccluded) as the diagnostic fallback
       * (Cycles fails explicitly in intern/cycles/blender/shader.cpp). */
      out += begin(0);
      out += "  return " + convert_expr("1.0", VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const bool directx = (cn.node->custom1 & 1) != 0;
    const bool non_square = (cn.node->custom2 & texture_normal_to_ao::NON_SQUARE_BIT) != 0;
    const int samples = texture_normal_to_ao::quality_samples(
        (int(cn.node->custom1) & texture_normal_to_ao::QUALITY_MASK) >>
        texture_normal_to_ao::QUALITY_SHIFT);

    std::string decls;
    const std::string radius =
        (cn.inputs.size() > 1) ?
            read_input(cn.inputs[1], VType::Float, "co", "nao_rad", decls) :
            glsl_float(texture_normal_to_ao::kDefaultRadius);
    const std::string strength =
        (cn.inputs.size() > 2) ?
            read_input(cn.inputs[2], VType::Float, "co", "nao_str", decls) :
            glsl_float(texture_normal_to_ao::kDefaultStrength);
    const std::string bias =
        (cn.inputs.size() > 3) ?
            read_input(cn.inputs[3], VType::Float, "co", "nao_bias", decls) :
            glsl_float(texture_normal_to_ao::kDefaultBiasDeg);

    if (!cn.inputs[0].is_pass_input) {
      /* Unlinked Normal is the constant flat normal: AO is 1. */
      std::string body = decls;
      body += "  return " + convert_expr("1.0", VType::Float, cn.outputs[0]) + ";\n";
      out += begin(0) + body + "}\n\n";
      return;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    const std::string sample_args = "nominal, " + std::to_string(pi.halo) + ", " +
                                    std::to_string(int(pi.read)) + ", 1, " +
                                    std::to_string(ext_x) + ", " + std::to_string(ext_y);
    const std::string grad_fn = "bl_nao_grad_" + std::to_string(idx);

    std::string body;
    body += "vec2 " + grad_fn + "(vec4 c)\n{\n";
    body += "  vec3 n = c.rgb * 2.0 - 1.0;\n";
    body += std::string("  n.y = ") + (directx ? "-n.y" : "n.y") + ";\n";
    body += "  float len = length(n);\n";
    body += "  n = (len > 1.0e-6 && abs(len) < 1.0e38) ? (n / len) : vec3(0.0, 0.0, 1.0);\n";
    body += "  float ok = n.z > 1.0e-4 ? 1.0 : 0.0;\n";
    body += "  return ok * vec2(-n.x / max(n.z, 1.0e-4), -n.y / max(n.z, 1.0e-4));\n";
    body += "}\n\n";
    body += begin(0);
    body += decls;
    body += "  float nao_rad = " + radius + ";\n";
    body += "  nao_rad = (abs(nao_rad) < 1.0e38) ? clamp(nao_rad, 0.0, 64.0) : " +
            glsl_float(texture_normal_to_ao::kDefaultRadius) + ";\n";
    body += "  float nao_str = " + strength + ";\n";
    body += "  nao_str = (abs(nao_str) < 1.0e38) ? clamp(nao_str, 0.0, 100.0) : " +
            glsl_float(texture_normal_to_ao::kDefaultStrength) + ";\n";
    body += "  float nao_bias = " + bias + ";\n";
    body += "  nao_bias = (abs(nao_bias) < 1.0e38) ? clamp(nao_bias, 0.0, 89.0) : " +
            glsl_float(texture_normal_to_ao::kDefaultBiasDeg) + ";\n";
    body += "  vec2 nao_dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 nao_px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), nao_dims);\n";
    body += "  ivec2 nao_center = ivec2(floor(nao_px + vec2(0.5)));\n";
    body += "  #define BL_NAO_TAP(X, Y) bl_ts_sample_pixel_center(" + sampler +
            ", vec2(X, Y), " + sample_args + ")\n";
    body += "  vec2 nao_g0 = " + grad_fn +
            "(BL_NAO_TAP(float(nao_center.x), float(nao_center.y)));\n";
    body += "  float nao_tb = tan(radians(nao_bias));\n";
    body += "  float nao_occ = 0.0;\n";
    body += "  const int nao_n_dir = " + std::to_string(samples) + ";\n";
    body += "  const int nao_steps = " + std::to_string(texture_normal_to_ao::kRaySteps) + ";\n";
    body += "  for (int k = 0; k < nao_n_dir; k++) {\n";
    body += "    float nao_ang = 6.28318530717958647692 * float(k) / float(nao_n_dir);\n";
    body += "    vec2 nao_dir = vec2(cos(nao_ang), sin(nao_ang));\n";
    body += "    float nao_slope0 = dot(nao_g0, nao_dir);\n";
    body += "    float nao_hor = 0.0;\n";
    body += "    float nao_prev_t = 0.0;\n";
    body += "    float nao_prev_slope = nao_slope0;\n";
    body += "    float nao_height = 0.0;\n";
    body += "    for (int j = 1; j <= nao_steps; j++) {\n";
    body += "      float nao_u = float(j) / float(nao_steps);\n";
    body += "      float nao_t = nao_rad * nao_u * nao_u;\n";
    body += "      vec2 nao_off = vec2(nao_dir.x * nao_t * nao_dims.x, nao_dir.y * nao_t * " +
            std::string(non_square ? "nao_dims.x" : "nao_dims.y") + ");\n";
    body += "      vec4 nao_c = BL_NAO_TAP(float(nao_center.x) + nao_off.x, "
            "float(nao_center.y) + nao_off.y);\n";
    body += "      float nao_slope = dot(" + grad_fn + "(nao_c), nao_dir);\n";
    body += "      float nao_dt = nao_t - nao_prev_t;\n";
    body += "      nao_height += 0.5 * (nao_prev_slope + nao_slope) * nao_dt;\n";
    body += "      float nao_tan = nao_t > 1.0e-6 ? nao_height / nao_t : 0.0;\n";
    body += "      nao_hor = max(nao_hor, nao_tan);\n";
    body += "      nao_prev_t = nao_t;\n";
    body += "      nao_prev_slope = nao_slope;\n";
    body += "    }\n";
    body += "    if (nao_hor > nao_tb) {\n";
    body += "      float nao_te = (nao_hor - nao_tb) / (1.0 + nao_hor * nao_tb);\n";
    body += "      nao_occ += (nao_te > 0.0) ? (nao_te / sqrt(1.0 + nao_te * nao_te)) : 0.0;\n";
    body += "    }\n";
    body += "  }\n";
    body += "  #undef BL_NAO_TAP\n";
    body += "  float nao_ao = clamp(1.0 - nao_str * nao_occ / float(nao_n_dir), 0.0, 1.0);\n";
    body += "  return " + convert_expr("nao_ao", VType::Float, cn.outputs[0]) + ";\n";
    out += body + "}\n\n";
  }

  /* Bilateral Blur filter (COM02): Global pass node. Every output pixel accumulates the
   * neighborhood of the materialized Color input with the shared COM01 spatial kernel
   * (`bl_ts_blur_weight`) times a Gaussian range weight `exp(-0.5 * (diff / sensitivity)^2)`.
   * The guide is the optional Guide input image when linked; an unlinked Guide makes the node
   * self-guided (guide = Color at each tap), the classic bilateral filter. The guide difference
   * is the compositor metric: mean absolute RGB difference, alpha ignored. */
  void emit_bilateral_blur_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    /* Material code generation or an unlinked Color: pass the input through (same safety branch
     * as Blur; the material limitation is documented in COM02_IMPLEMENTATION.md). */
    if (material_mode() || cn.inputs.size() < 4 || !cn.inputs[0].is_pass_input) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "bb_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    if (!blur_helper_emitted_) {
      out += blur_weight_glsl();
      blur_helper_emitted_ = true;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler_color = "img_pass" + std::to_string(cin.pass_input_index);

    const bool has_guide_image = cn.inputs[1].is_pass_input;
    std::string sampler_guide;
    int guide_ext_x = 1;
    int guide_ext_y = 1;
    int guide_halo = 0;
    int guide_read = int(tex_gpu_graph::InputRead::Whole);
    if (has_guide_image) {
      const GPassInput &gpi = prog_.pass_inputs[cn.inputs[1].pass_input_index];
      sampler_guide = "img_pass" + std::to_string(cn.inputs[1].pass_input_index);
      guide_ext_x = (gpi.ext_x == 2) ? 2 : 1;
      guide_ext_y = (gpi.ext_y == 2) ? 2 : 1;
      guide_halo = gpi.halo;
      guide_read = int(gpi.read);
    }

    const int filter = texture_blur::filter_is_valid(cn.node->custom1) ?
                           cn.node->custom1 :
                           int(texture_blur::BlurFilter::Gauss);
    const std::string filter_s = std::to_string(filter);
    const std::string max_size_uv = glsl_float(texture_blur::kMaxSizeUV);

    std::string decls;
    const std::string radius_expr = read_input(cn.inputs[2], VType::Float, "co", "bb_radius", decls);
    const std::string sens_expr = read_input(
        cn.inputs[3], VType::Float, "co", "bb_sens", decls);

    auto sample_color = [&](const std::string &offset) {
      return "bl_ts_sample_pixel_center(" + sampler_color + ", vec2(center + " + offset +
             "), nominal, " + std::to_string(pi.halo) + ", " + std::to_string(int(pi.read)) +
             ", 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ")";
    };
    auto sample_guide = [&](const std::string &offset) {
      if (!has_guide_image) {
        return sample_color(offset);
      }
      return "bl_ts_sample_pixel_center(" + sampler_guide + ", vec2(center + " + offset +
             "), nominal, " + std::to_string(guide_halo) + ", " + std::to_string(guide_read) +
             ", 0, " + std::to_string(guide_ext_x) + ", " + std::to_string(guide_ext_y) + ")";
    };

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float sens = max(" + sens_expr + ", 0.0);\n";
    body += "  float suv = (" + radius_expr + " >= 0.0) ? min(" + radius_expr + ", " +
            max_size_uv + ") : 0.0;\n";
    body += "  float radius_x = suv * dims.x;\n";
    body += "  float radius_y = suv * dims.y;\n";
    body += "  int nx = (radius_x > 0.0) ? int(ceil(radius_x)) : 0;\n";
    body += "  int ny = (radius_y > 0.0) ? int(ceil(radius_y)) : 0;\n";
    body += "  vec4 center_color = " + sample_color("ivec2(0, 0)") + ";\n";
    /* Radius 0 or Sensitivity 0 are the identity, like COM01 radius 0 and the compositor
     * Bilateral Blur with Threshold 0. */
    body += "  if (nx == 0 || ny == 0 || !(sens > 0.0)) {\n";
    body += "    return " + convert_expr("center_color", VType::Color, cn.outputs[0]) + ";\n";
    body += "  }\n";
    body += "  vec4 center_guide = " + sample_guide("ivec2(0, 0)") + ";\n";
    body += "  vec4 acc = vec4(0.0);\n  float total = 0.0;\n";
    body += "  for (int y = -ny; y <= ny; y++) {\n";
    body += "    for (int x = -nx; x <= nx; x++) {\n";
    body += "      vec4 c = " + sample_color("ivec2(x, y)") + ";\n";
    body += "      vec4 g = " + sample_guide("ivec2(x, y)") + ";\n";
    body += "      float diff = (abs(center_guide.x - g.x) + abs(center_guide.y - g.y) + "
            "abs(center_guide.z - g.z)) / 3.0;\n";
    body += "      float t = diff / sens;\n";
    body += "      float rw = exp(-0.5 * t * t);\n";
    body += "      float gx = (radius_x > 0.0) ? abs(float(x)) / radius_x : 0.0;\n";
    body += "      float gy = (radius_y > 0.0) ? abs(float(y)) / radius_y : 0.0;\n";
    body += std::string("      float sw = bl_ts_blur_weight(") + filter_s + ", " +
            (filter == int(texture_blur::BlurFilter::Box) ? "max(gx, gy)" :
                                                             "length(vec2(gx, gy))") +
            ");\n";
    body += "      float w = sw * rw;\n";
    body += "      acc += w * c;\n";
    body += "      total += w;\n";
    body += "    }\n";
    body += "  }\n";
    body += "  vec4 result = (total > 0.0) ? acc / total : center_color;\n";
    body += "  return " + convert_expr("result", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  static const char *dilate_erode_falloff_glsl()
  {
    return R"GLSL(
float bl_ts_de_falloff(int type, float t)
{
  float x = 1.0 - clamp(t, 0.0, 1.0);
  if (type == 0) { return 3.0 * x * x - 2.0 * x * x * x; }
  if (type == 1) { return sqrt(max(0.0, 2.0 * x - x * x)); }
  if (type == 2) { return sqrt(max(x, 0.0)); }
  if (type == 3) { return x * x; }
  if (type == 7) { return x * (2.0 - x); }
  return x;
}
)GLSL";
  }

  static const char *dilate_erode_feather_glsl()
  {
    return R"GLSL(
float bl_ts_de_feather_h(sampler2D tex, ivec2 center, ivec2 nominal, int halo, int read, int ext_x, int ext_y, int row, bool dilate, float rx, int ft, float inv_sum)
{
  int nx = int(floor(rx + 1e-4));
  float v0 = bl_ts_sample_pixel_center(tex, vec2(center + ivec2(0, row)), nominal, halo, read, 0, ext_x, ext_y).x;
  float t0 = dilate ? v0 : 1.0 - v0;
  float acc = t0 * bl_ts_blur_weight(5, 0.0) * inv_sum;
  float lim = t0;
  float limf = 1.0;
  for (int i = 1; i <= nx; i++) {
    float u = float(i) / rx;
    float wi = bl_ts_blur_weight(5, u) * inv_sum;
    float fi = bl_ts_de_falloff(ft, u);
    float vp = bl_ts_sample_pixel_center(tex, vec2(center + ivec2(i, row)), nominal, halo, read, 0, ext_x, ext_y).x;
    float vm = bl_ts_sample_pixel_center(tex, vec2(center + ivec2(-i, row)), nominal, halo, read, 0, ext_x, ext_y).x;
    if (!dilate) { vp = 1.0 - vp; vm = 1.0 - vm; }
    acc += (vp + vm) * wi;
    float fdp = vp * fi;
    if (fdp > lim) { lim = fdp; limf = fi; }
    float fdm = vm * fi;
    if (fdm > lim) { lim = fdm; limf = fi; }
  }
  return mix(acc, lim, limf);
}
)GLSL";
  }

  /* Dilate/Erode morphological filter (COM03): Global pass node. Mirrors the CPU and numpy
   * reference algorithms of `node_texture_dilate_erode_math.hh`. The method and the Feather
   * falloff curve are RNA properties specialised at codegen time; Distance and Falloff Size are
   * sockets read at runtime. Every tap reads the materialized Mask image through GPU04
   * `bl_ts_sample_pixel_center`, with Repeat when the node is Tileable and Extend otherwise. */
  void emit_dilate_erode_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return "float " + fn_name(idx, o) + "(" + fn_signature_args() + ")\n{\n";
    };
    /* Material code generation or an unlinked Mask: pass the value through. The material
     * limitation is documented in COM03_IMPLEMENTATION.md (same policy as COM01/COM02). */
    /* Fused pointwise chain (planner 5b): the Mask input is a linked in-pass node, so
     * taps evaluate it through a helper at texel-center neighbor coordinates instead of
     * sampling a materialized image. */
    const bool fused_src = !material_mode() && cn.inputs.size() >= 2 &&
                           !cn.inputs[0].is_pass_input && !cn.inputs[0].is_const &&
                           !cn.inputs[0].is_param && cn.inputs[0].src_node >= 0;
    if (material_mode() || cn.inputs.size() < 2 ||
        (!cn.inputs[0].is_pass_input && !fused_src)) {
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "de_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput *pi_ptr = fused_src ? nullptr : &prog_.pass_inputs[cin.pass_input_index];
    const int extension = int((cn.node->custom2 & TEX_TILE_ON) ? tex_gpu_graph::Extension::Repeat :
                                                                  tex_gpu_graph::Extension::Extend);
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    if (fused_src) {
      std::string hdecls;
      const std::string hv = read_input(cin, VType::Float, "co", "de_src", hdecls);
      out += "float de_src_" + std::to_string(idx) + "(" + fn_signature_args() +
             ")\n{\n" + hdecls + "  return " + hv + ";\n}\n\n";
    }
    auto sample_at = [&](const std::string &dx, const std::string &dy) {
      if (fused_src) {
        return "de_src_" + std::to_string(idx) +
               "(vec3(bl_ts_pixel_center_to_coordinate(vec2(center + ivec2(" + dx + ", " + dy +
               ")), vec2(params[8], params[10]), vec2(params[9], params[11]), dims), 0.0))";
      }
      return "bl_ts_sample_pixel_center(" + sampler + ", vec2(center + ivec2(" + dx + ", " + dy +
             ")), nominal, " + std::to_string(pi_ptr->halo) + ", " +
             std::to_string(int(pi_ptr->read)) + ", 0, " + std::to_string(extension) + ", " +
             std::to_string(extension) + ").x";
    };

    /* Method and Feather falloff curve are packed in `custom1` by the RNA properties and the
     * CPU evaluator (see node_texture_dilate_erode_math.hh). */
    const int method = texture_dilate_erode::unpack_method(cn.node->custom1);
    const int falloff_type = texture_dilate_erode::unpack_falloff(cn.node->custom1);

    std::string decls;
    const std::string dist_expr = read_input(cn.inputs[1], VType::Float, "co", "de_dist", decls);
    std::string falloff_expr;
    if (method == int(texture_dilate_erode::Method::Threshold) && cn.inputs.size() >= 3) {
      falloff_expr = read_input(cn.inputs[2], VType::Float, "co", "de_falloff", decls);
    }

    const std::string max_dist = glsl_float(texture_dilate_erode::kMaxDistanceUV);
    const std::string max_falloff = glsl_float(texture_dilate_erode::kMaxFalloffUV);

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float de_dist = clamp(" + dist_expr + ", -" + max_dist + ", " + max_dist + ");\n";
    body += "  float de_ad = abs(de_dist);\n";
    body += "  float de_rx = de_ad * dims.x;\n";
    body += "  float de_ry = de_ad * dims.y;\n";
    body += "  int de_nx = int(floor(de_rx + 1e-4));\n";
    body += "  int de_ny = int(floor(de_ry + 1e-4));\n";
    body += "  float de_center = " + sample_at("0", "0") + ";\n";

    /* BF-P7 exact saturation bound: when the Mask taps come from a fused Clamp node with
     * constant Min/Max, every tap lies in [de_bound_lo, de_bound_hi], so a Step/Distance
     * reduction that reaches the bound cannot change (min/max is idempotent at the bound).
     * The bound is only used to stop early; the tap set and order are unchanged. */
    bool de_have_bound = false;
    float de_bound_lo = 0.0f;
    float de_bound_hi = 0.0f;
    if (fused_src && cin.src_node >= 0 && cin.src_node < int(prog_.nodes.size())) {
      const CNode &src_cn = prog_.nodes[size_t(cin.src_node)];
      if (src_cn.node != nullptr && src_cn.node->type_legacy == TEX_NODE_CLAMP &&
          src_cn.inputs.size() >= 3 && src_cn.inputs[1].is_const &&
          src_cn.inputs[2].is_const && src_cn.inputs[1].slot >= 0 &&
          src_cn.inputs[1].slot < int(prog_.params.size()) &&
          src_cn.inputs[2].slot >= 0 && src_cn.inputs[2].slot < int(prog_.params.size())) {
        float lo = prog_.params[size_t(src_cn.inputs[1].slot)];
        float hi = prog_.params[size_t(src_cn.inputs[2].slot)];
        if (src_cn.node->custom1 == NODE_CLAMP_RANGE) {
          const float bound_tmp = lo;
          lo = std::min(lo, hi);
          hi = std::max(bound_tmp, hi);
        }
        if (std::isfinite(lo) && std::isfinite(hi) && lo <= hi) {
          de_have_bound = true;
          de_bound_lo = lo;
          de_bound_hi = hi;
        }
      }
    }
    const std::string de_sat = de_have_bound ?
                                   "(de_dilate ? (de_value >= " + glsl_float(de_bound_hi) +
                                       ") : (de_value <= " + glsl_float(de_bound_lo) + "))" :
                                   "false";

    if (method == int(texture_dilate_erode::Method::Step)) {
      body += "  if (de_nx <= 0 && de_ny <= 0) { return " +
              convert_expr("de_center", VType::Float, cn.outputs[0]) + "; }\n";
      body += "  bool de_dilate = de_dist > 0.0;\n";
      body += "  float de_value = de_center;\n";
      body += "  if (!(" + de_sat + ")) {\n";
      body += "  for (int y = -de_ny; y <= de_ny; y++) {\n";
      body += "    for (int x = -de_nx; x <= de_nx; x++) {\n";
      body += "      float v = " + sample_at("x", "y") + ";\n";
      body += "      de_value = de_dilate ? max(de_value, v) : min(de_value, v);\n";
      body += "      if (" + de_sat + ") { break; }\n";
      body += "    }\n";
      body += "    if (" + de_sat + ") { break; }\n";
      body += "  }\n  }\n";
      body += "  return " + convert_expr("de_value", VType::Float, cn.outputs[0]) + ";\n";
    }
    else if (method == int(texture_dilate_erode::Method::Distance)) {
      body += "  if (de_dist == 0.0 || (de_nx <= 0 && de_ny <= 0)) { return " +
              convert_expr("de_center", VType::Float, cn.outputs[0]) + "; }\n";
      body += "  bool de_dilate = de_dist > 0.0;\n";
      body += "  float de_value = de_center;\n";
      body += "  float de_lim2 = de_ad * de_ad + 1e-7;\n";
      /* BF-P7: per-row tap range. The estimate from sqrt is corrected with the original
       * dot(o,o) > de_lim2 predicate, so the included tap set (and visit order) is exactly
       * the reference one; only the divisions/dots of excluded taps are skipped. */
      body += "  if (!(" + de_sat + ")) {\n";
      body += "  for (int y = -de_ny; y <= de_ny; y++) {\n";
      body += "    float de_oy = float(y) / dims.y;\n";
      body += "    float de_rem = de_lim2 - de_oy * de_oy;\n";
      body += "    int de_dxr = de_rem <= 0.0 ? 0 : int(floor(sqrt(de_rem) * dims.x + 1e-4));\n";
      body += "    if (de_dxr > de_nx) { de_dxr = de_nx; }\n";
      body += "    while (de_dxr < de_nx) { vec2 de_o = vec2(float(de_dxr + 1) / dims.x, de_oy);"
              " if (dot(de_o, de_o) <= de_lim2) { de_dxr++; } else { break; } }\n";
      body += "    while (de_dxr >= 0) { vec2 de_o = vec2(float(de_dxr) / dims.x, de_oy);"
              " if (dot(de_o, de_o) <= de_lim2) { break; } de_dxr--; }\n";
      body += "    for (int x = -de_dxr; x <= de_dxr; x++) {\n";
      body += "      float v = " + sample_at("x", "y") + ";\n";
      body += "      de_value = de_dilate ? max(de_value, v) : min(de_value, v);\n";
      body += "      if (" + de_sat + ") { break; }\n";
      body += "    }\n";
      body += "    if (" + de_sat + ") { break; }\n";
      body += "  }\n  }\n";
      body += "  return " + convert_expr("de_value", VType::Float, cn.outputs[0]) + ";\n";
    }
    else if (method == int(texture_dilate_erode::Method::Threshold)) {
      body += "  if (de_dist == 0.0) { return " +
              convert_expr("de_center", VType::Float, cn.outputs[0]) + "; }\n";
      body += "  float de_falloff = max(clamp(" +
              (falloff_expr.empty() ? std::string("0.0") : falloff_expr) + ", 0.0, " +
              max_falloff + "), 1e-6);\n";
      body += "  bool de_masked = de_center > 0.5;\n";
      body += "  float de_search = de_ad + de_falloff;\n";
      body += "  int de_snx = int(floor(de_search * dims.x + 1e-4));\n";
      body += "  int de_sny = int(floor(de_search * dims.y + 1e-4));\n";
      body += "  float de_lim2 = de_search * de_search + 1e-7;\n";
      body += "  float de_best = 1e30;\n";
      body += "  for (int y = -de_sny; y <= de_sny; y++) {\n";
      body += "    for (int x = -de_snx; x <= de_snx; x++) {\n";
      body += "      if (x == 0 && y == 0) { continue; }\n";
      body += "      vec2 de_o = vec2(float(x) / dims.x, float(y) / dims.y);\n";
      body += "      float de_d2 = dot(de_o, de_o);\n";
      body += "      if (de_d2 > de_lim2 || de_d2 >= de_best) { continue; }\n";
      body += "      float v = " + sample_at("x", "y") + ";\n";
      body += "      if ((v > 0.5) != de_masked) { de_best = de_d2; }\n";
      body += "    }\n  }\n";
      body += "  float de_sentinel = de_search + de_falloff;\n";
      body += "  float de_signed = de_masked ? de_sentinel : -de_sentinel;\n";
      body += "  if (de_best < 1e29) { de_signed = (de_masked ? 1.0 : -1.0) * sqrt(de_best); }\n";
      body += "  float de_value = clamp((de_signed + de_dist) / de_falloff, 0.0, 1.0);\n";
      body += "  return " + convert_expr("de_value", VType::Float, cn.outputs[0]) + ";\n";
    }
    else {
      /* Feather. */
      if (!blur_helper_emitted_) {
        out += blur_weight_glsl();
        blur_helper_emitted_ = true;
      }
      if (!dilate_erode_helper_emitted_) {
        out += dilate_erode_falloff_glsl();
        out += dilate_erode_feather_glsl();
        dilate_erode_helper_emitted_ = true;
      }
      const std::string ft = std::to_string(falloff_type);
      const std::string halo = fused_src ? "0" : std::to_string(pi_ptr->halo);
      const std::string read = fused_src ? "0" : std::to_string(int(pi_ptr->read));
      const std::string ex = std::to_string(extension);
      const std::string ey = std::to_string(extension);
      if (fused_src) {
        /* Feather variant tapping the fused source helper instead of a texture. */
        std::string glsl = dilate_erode_feather_glsl();
        const std::string srcfn = "de_src_" + std::to_string(idx);
        auto repl_all = [&](const std::string &from, const std::string &to) {
          size_t pos = 0;
          while ((pos = glsl.find(from, pos)) != std::string::npos) {
            glsl.replace(pos, from.size(), to);
            pos += to.size();
          }
        };
        auto tap = [&](const std::string &off) {
          return srcfn + "(vec3(bl_ts_pixel_center_to_coordinate(vec2(center + ivec2(" + off +
                         ")), vec2(params[8], params[10]), vec2(params[9], params[11]), "
                         "vec2(nominal)), 0.0))";
        };
        repl_all("float bl_ts_de_feather_h(sampler2D tex, ivec2 center, ivec2 nominal, int halo, "
                 "int read, int ext_x, int ext_y, int row, bool dilate, float rx, int ft, "
                 "float inv_sum)",
                 "float bl_ts_de_feather_hf_" + std::to_string(idx) +
                     "(ivec2 center, ivec2 nominal, int row, bool dilate, float rx, int ft, "
                     "float inv_sum)");
        repl_all("bl_ts_sample_pixel_center(tex, vec2(center + ivec2(0, row)), nominal, halo, "
                 "read, 0, ext_x, ext_y).x",
                 tap("0, row"));
        repl_all("bl_ts_sample_pixel_center(tex, vec2(center + ivec2(i, row)), nominal, halo, "
                 "read, 0, ext_x, ext_y).x",
                 tap("i, row"));
        repl_all("bl_ts_sample_pixel_center(tex, vec2(center + ivec2(-i, row)), nominal, halo, "
                 "read, 0, ext_x, ext_y).x",
                 tap("-i, row"));
        out += glsl;
      }
      auto feather_h = [&](const std::string &row) {
        if (fused_src) {
          return "bl_ts_de_feather_hf_" + std::to_string(idx) + "(center, nominal, " + row +
                 ", de_dilate, de_rx, " + ft + ", de_inv_x)";
        }
        return "bl_ts_de_feather_h(" + sampler + ", center, nominal, " + halo + ", " + read +
               ", " + ex + ", " + ey + ", " + row + ", de_dilate, de_rx, " + ft +
               ", de_inv_x)";
      };
      body += "  if (de_nx <= 0 && de_ny <= 0) { return " +
              convert_expr("de_center", VType::Float, cn.outputs[0]) + "; }\n";
      body += "  bool de_dilate = de_dist > 0.0;\n";
      body += "  float de_sum_x = bl_ts_blur_weight(5, 0.0);\n";
      body += "  for (int i = 1; i <= de_nx; i++) {\n";
      body += "    de_sum_x += 2.0 * bl_ts_blur_weight(5, float(i) / de_rx);\n";
      body += "  }\n";
      body += "  float de_inv_x = 1.0 / de_sum_x;\n";
      body += "  float de_sum_y = bl_ts_blur_weight(5, 0.0);\n";
      body += "  for (int j = 1; j <= de_ny; j++) {\n";
      body += "    de_sum_y += 2.0 * bl_ts_blur_weight(5, float(j) / de_ry);\n";
      body += "  }\n";
      body += "  float de_inv_y = 1.0 / de_sum_y;\n";
      body += "  float de_h0 = " + feather_h("0") + ";\n";
      body += "  float de_accv = de_h0 * bl_ts_blur_weight(5, 0.0) * de_inv_y;\n";
      body += "  float de_limv = de_h0;\n";
      body += "  float de_limfv = 1.0;\n";
      body += "  for (int j = 1; j <= de_ny; j++) {\n";
      body += "    float de_u = float(j) / de_ry;\n";
      body += "    float de_wj = bl_ts_blur_weight(5, de_u) * de_inv_y;\n";
      body += "    float de_fj = bl_ts_de_falloff(" + ft + ", de_u);\n";
      body += "    float de_hp = " + feather_h("j") + ";\n";
      body += "    float de_hm = " + feather_h("-j") + ";\n";
      body += "    de_accv += (de_hp + de_hm) * de_wj;\n";
      body += "    float de_fdp = de_hp * de_fj;\n";
      body += "    if (de_fdp > de_limv) { de_limv = de_fdp; de_limfv = de_fj; }\n";
      body += "    float de_fdm = de_hm * de_fj;\n";
      body += "    if (de_fdm > de_limv) { de_limv = de_fdm; de_limfv = de_fj; }\n";
      body += "  }\n";
      body += "  float de_outf = mix(de_accv, de_limv, de_limfv);\n";
      body += "  float de_value = de_dilate ? de_outf : (1.0 - de_outf);\n";
      body += "  return " + convert_expr("de_value", VType::Float, cn.outputs[0]) + ";\n";
    }

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Filter (COM04): fixed 3x3 convolution filters of the compositor Filter node. The node is
   * classified Neighborhood (radius 1). The filter type is an RNA property specialised at
   * codegen time; Factor is read at runtime from its socket. Every tap reads the nominal
   * rectangle of the materialized input through GPU04 `bl_ts_sample_pixel_center` with
   * read = Whole (3) so the bounds are the nominal image, applying Repeat when the tree is
   * Tileable and Extend (clamped border) otherwise, matching the compositor `texture_load`
   * clamp. The planner-provided halo ring is present in the storage (pi.halo offsets storage
   * indices) but is not sampled, because clamping at the nominal border is the documented
   * non-periodic behavior and keeps chained filters identical to sequential compositor
   * filters. */
  void emit_filter_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };
    const int type = texture_filter::filter_is_valid(cn.node->custom1) ?
                         cn.node->custom1 :
                         int(texture_filter::FilterType::Soften);
    const bool edge = texture_filter::is_edge_filter(type);
    float kernel[3][3];
    texture_filter::filter_kernel(type, kernel);

    if (material_mode() || cn.inputs.size() < 2 || !cn.inputs[0].is_pass_input) {
      /* Material codegen or an unlinked Color input: there is no materialized neighbor image,
       * so treat the input as a constant field. Convolving a constant equals multiplying by
       * the kernel sum, which keeps Shadow and the edge filters exact at Factor 1. */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "fi_in", decls);
      const std::string fac_val = cn.inputs.size() < 2 ?
                                      "1.0" :
                                      read_input(cn.inputs[1], VType::Float, "co", "fi_fac", decls);
      std::string body;
      body += decls;
      body += "  vec4 fi_center = " + in_val + ";\n";
      body += "  float fi_fac = " + fac_val + ";\n";
      body += "  fi_fac = (abs(fi_fac) <= 1.0e38) ? fi_fac : 0.0;\n";
      if (edge) {
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        for (int j = 0; j < 3; j++) {
          for (int i = 0; i < 3; i++) {
            sum_x += kernel[j][i];
            sum_y += kernel[i][j];
          }
        }
        body += "  vec3 fi_cx = fi_center.rgb * " + glsl_float(sum_x) + ";\n";
        body += "  vec3 fi_cy = fi_center.rgb * " + glsl_float(sum_y) + ";\n";
        body += "  vec3 fi_mag = sqrt(fi_cx * fi_cx + fi_cy * fi_cy);\n";
        body += "  vec3 fi_rgb = fi_center.rgb + (fi_mag - fi_center.rgb) * fi_fac;\n";
        body += "  vec4 fi_out = vec4(fi_rgb, fi_center.a);\n";
      }
      else {
        const float sum = texture_filter::kernel_sum(type);
        body += "  vec4 fi_conv = fi_center * " + glsl_float(sum) + ";\n";
        body += "  vec4 fi_out = fi_center + (fi_conv - fi_center) * fi_fac;\n";
        body += "  fi_out = max(fi_out, vec4(0.0));\n";
      }
      body += "  return " + convert_expr("fi_out", VType::Color, cn.outputs[0]) + ";\n";
      out += begin(0);
      out += body;
      out += "}\n\n";
      return;
    }

    const CInput &cin = cn.inputs[0];
    const GPassInput &pi = prog_.pass_inputs[cin.pass_input_index];
    /* Enum values of GPU04: Extension Clip = 0, Extend = 1, Repeat = 2. A Tileable tree wraps
     * with Repeat; any other case clamps to the image border. */
    const int ext_x = (pi.ext_x == 2) ? 2 : 1;
    const int ext_y = (pi.ext_y == 2) ? 2 : 1;
    const std::string sampler = "img_pass" + std::to_string(cin.pass_input_index);
    const std::string halo_s = std::to_string(std::max(pi.halo, 0));
    auto sample_at = [&](const int dx, const int dy) {
      return "bl_ts_sample_pixel_center(" + sampler + ", vec2(center + ivec2(" +
             std::to_string(dx) + ", " + std::to_string(dy) + ")), nominal, " + halo_s +
             ", 3, 0, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ")";
    };

    std::string decls;
    const std::string fac_expr = read_input(cn.inputs[1], VType::Float, "co", "fi_fac", decls);

    std::string body;
    body += decls;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float fi_fac = " + fac_expr + ";\n";
    body += "  fi_fac = (abs(fi_fac) <= 1.0e38) ? fi_fac : 0.0;\n";

    if (edge) {
      body += "  vec3 fi_cx = vec3(0.0);\n";
      body += "  vec3 fi_cy = vec3(0.0);\n";
      body += "  vec4 fi_center = vec4(0.0);\n";
      for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
          const std::string tap = "fi_t" + std::to_string(j * 3 + i);
          body += "  vec4 " + tap + " = " + sample_at(i - 1, j - 1) + ";\n";
          if (i == 1 && j == 1) {
            body += "  fi_center = " + tap + ";\n";
          }
          body += "  fi_cx += " + glsl_float(kernel[j][i]) + " * " + tap + ".rgb;\n";
          body += "  fi_cy += " + glsl_float(kernel[i][j]) + " * " + tap + ".rgb;\n";
        }
      }
      body += "  vec3 fi_mag = sqrt(fi_cx * fi_cx + fi_cy * fi_cy);\n";
      body += "  vec3 fi_rgb = fi_center.rgb + (fi_mag - fi_center.rgb) * fi_fac;\n";
      body += "  vec4 fi_out = vec4(fi_rgb, fi_center.a);\n";
    }
    else {
      body += "  vec4 fi_conv = vec4(0.0);\n";
      body += "  vec4 fi_center = vec4(0.0);\n";
      for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
          const std::string tap = "fi_t" + std::to_string(j * 3 + i);
          body += "  vec4 " + tap + " = " + sample_at(i - 1, j - 1) + ";\n";
          if (i == 1 && j == 1) {
            body += "  fi_center = " + tap + ";\n";
          }
          body += "  fi_conv += " + glsl_float(kernel[j][i]) + " * " + tap + ";\n";
        }
      }
      body += "  vec4 fi_out = fi_center + (fi_conv - fi_center) * fi_fac;\n";
      body += "  fi_out = max(fi_out, vec4(0.0));\n";
    }
    body += "  return " + convert_expr("fi_out", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Warp (WRP01): Global pass node. Every output pixel computes the central-difference height
   * gradient converted to height per normalized UV and samples the materialized Color image
   * bilinearly at `center + clamp(Intensity * gradient, -kMaxDisplacement, kMaxDisplacement)`
   * scaled by the grid dimensions (displacement computed in UV, pixels only at sampling).
   * Height may be a materialized pass input (whole, nearest taps) or a constant/pointwise
   * expression evaluated at the neighbor pixel centers. Borders are Repeat when the tree is
   * Tileable and Extend otherwise. The formulas mirror `node_texture_warp_math.hh`. */
  void emit_warp_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 3 || !cn.inputs[0].is_pass_input) {
      /* Material codegen or an unlinked/pointwise Color: without a materialized image the
       * deformation cannot resample a grid, so keep the input value. */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "wp_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const CInput &cin_color = cn.inputs[0];
    const GPassInput &pi_color = prog_.pass_inputs[cin_color.pass_input_index];
    /* Enum values of GPU04: Extension Clip = 0, Extend = 1, Repeat = 2. Warp uses its own
     * `tileable` property (node custom2, like the CPU evaluator) instead of the tree-wide
     * pass-input extension, so chaining a non-tileable Warp before a Tileable node keeps the
     * non-tileable border rule of the first node. */
    const bool tileable = (cn.node->custom2 & TEX_TILE_ON) != 0;
    const int ext_x = tileable ? 2 : 1;
    const int ext_y = tileable ? 2 : 1;
    const std::string color_sampler = "img_pass" + std::to_string(cin_color.pass_input_index);

    std::string decls;
    const std::string intensity_val =
        read_input(cn.inputs[2], VType::Float, "co", "wp_int", decls);

    auto neighbor_co = [&](const int dx, const int dy) -> std::string {
      std::string x = "co.x + " + glsl_float(float(dx)) + " * (params[9] - params[8]) / dims.x";
      std::string y = "co.y + " + glsl_float(float(dy)) + " * (params[11] - params[10]) / dims.y";
      if (tileable) {
        x = "params[8] + mod((" + x + ") - params[8], params[9] - params[8])";
        y = "params[10] + mod((" + y + ") - params[10], params[11] - params[10])";
      }
      else {
        const std::string xlo = "params[8] + 0.5 * (params[9] - params[8]) / dims.x";
        const std::string xhi = "params[9] - 0.5 * (params[9] - params[8]) / dims.x";
        const std::string ylo = "params[10] + 0.5 * (params[11] - params[10]) / dims.y";
        const std::string yhi = "params[11] - 0.5 * (params[11] - params[10]) / dims.y";
        x = "clamp(" + x + ", " + xlo + ", " + xhi + ")";
        y = "clamp(" + y + ", " + ylo + ", " + yhi + ")";
      }
      return "vec3(" + x + ", " + y + ", co.z)";
    };
    const std::string h_left =
        read_input(cn.inputs[1], VType::Float, neighbor_co(-1, 0), "wp_hl", decls);
    const std::string h_right =
        read_input(cn.inputs[1], VType::Float, neighbor_co(1, 0), "wp_hr", decls);
    const std::string h_down =
        read_input(cn.inputs[1], VType::Float, neighbor_co(0, -1), "wp_hd", decls);
    const std::string h_up =
        read_input(cn.inputs[1], VType::Float, neighbor_co(0, 1), "wp_hu", decls);

    const std::string max_int = glsl_float(texture_warp::kMaxIntensity);
    const std::string max_disp = glsl_float(texture_warp::kMaxDisplacement);

    std::string body;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += decls;
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float wp_int = " + intensity_val + ";\n";
    body += "  wp_int = (abs(wp_int) <= 1.0e38) ? clamp(wp_int, -" + max_int + ", " + max_int +
            ") : 0.0;\n";
    body += "  float wp_hl = " + h_left + ";\n";
    body += "  float wp_hr = " + h_right + ";\n";
    body += "  float wp_hd = " + h_down + ";\n";
    body += "  float wp_hu = " + h_up + ";\n";
    body += "  wp_hl = (abs(wp_hl) <= 1.0e38) ? wp_hl : 0.0;\n";
    body += "  wp_hr = (abs(wp_hr) <= 1.0e38) ? wp_hr : 0.0;\n";
    body += "  wp_hd = (abs(wp_hd) <= 1.0e38) ? wp_hd : 0.0;\n";
    body += "  wp_hu = (abs(wp_hu) <= 1.0e38) ? wp_hu : 0.0;\n";
    body += "  vec2 wp_grad = vec2((wp_hr - wp_hl) * 0.5 * dims.x, "
            "(wp_hu - wp_hd) * 0.5 * dims.y);\n";
    body += "  vec2 wp_disp = wp_int * wp_grad;\n";
    body += "  wp_disp = clamp(wp_disp, vec2(-" + max_disp + "), vec2(" + max_disp + "));\n";
    body += "  wp_disp = vec2((abs(wp_disp.x) <= 1.0e38) ? wp_disp.x : 0.0, "
            "(abs(wp_disp.y) <= 1.0e38) ? wp_disp.y : 0.0);\n";
    body += "  vec4 wp_out = bl_ts_sample_pixel_center(" + color_sampler +
            ", vec2(center) + wp_disp * dims, nominal, " + std::to_string(pi_color.halo) +
            ", 3, 1, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ");\n";
    body += "  return " + convert_expr("wp_out", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }


  /* Directional Warp (WRP02): Global pass node. Every output pixel reads the scalar Displacement
   * map, Intensity (pixels per map unit) and Angle (Blender radians) at its pixel center and
   * samples the materialized Color image bilinearly at
   * `center + clamp(Intensity * map * (cos(angle), sin(angle)), -kMaxDisplacementPixels,
   * kMaxDisplacementPixels)`. Displacement/Intensity/Angle may be materialized pass inputs
   * (whole, nearest taps) or constant/pointwise expressions. Borders are Repeat when the tree is
   * Tileable and Extend otherwise. The formulas mirror `node_texture_directional_warp_math.hh`. */
  void emit_directional_warp_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 4 || !cn.inputs[0].is_pass_input) {
      /* Material codegen or an unlinked/pointwise Color: without a materialized image the
       * deformation cannot resample a grid, so keep the input value. */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "dw_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const CInput &cin_color = cn.inputs[0];
    const GPassInput &pi_color = prog_.pass_inputs[cin_color.pass_input_index];
    /* Enum values of GPU04: Extension Clip = 0, Extend = 1, Repeat = 2. Directional Warp uses
     * its own `tileable` property (node custom2, like the CPU evaluator) instead of the
     * tree-wide pass-input extension, so chaining a non-tileable Directional Warp before a
     * Tileable node keeps the non-tileable border rule of the first node. */
    const bool tileable = (cn.node->custom2 & TEX_TILE_ON) != 0;
    const int ext_x = tileable ? 2 : 1;
    const int ext_y = tileable ? 2 : 1;
    const std::string color_sampler = "img_pass" + std::to_string(cin_color.pass_input_index);

    std::string decls;
    const std::string map_val =
        read_input(cn.inputs[1], VType::Float, "co", "dw_map_raw", decls);
    const std::string intensity_val =
        read_input(cn.inputs[2], VType::Float, "co", "dw_int_raw", decls);
    const std::string angle_val =
        read_input(cn.inputs[3], VType::Float, "co", "dw_ang_raw", decls);

    const std::string max_int = glsl_float(texture_directional_warp::kMaxIntensity);
    const std::string max_disp = glsl_float(texture_directional_warp::kMaxDisplacementPixels);

    std::string body;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += decls;
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float dw_map = " + map_val + ";\n";
    body += "  dw_map = (abs(dw_map) <= 1.0e38) ? dw_map : 0.0;\n";
    body += "  float dw_int = " + intensity_val + ";\n";
    body += "  dw_int = (abs(dw_int) <= 1.0e38) ? clamp(dw_int, -" + max_int + ", " + max_int +
            ") : 0.0;\n";
    body += "  float dw_ang = " + angle_val + ";\n";
    body += "  dw_ang = (abs(dw_ang) <= 1.0e38) ? dw_ang : 0.0;\n";
    body += "  float dw_mag = dw_int * dw_map;\n";
    body += "  dw_mag = (abs(dw_mag) <= 1.0e38) ? dw_mag : 0.0;\n";
    body += "  dw_mag = clamp(dw_mag, -" + max_disp + ", " + max_disp + ");\n";
    body += "  vec2 dw_disp = dw_mag * vec2(cos(dw_ang), sin(dw_ang));\n";
    body += "  dw_disp = clamp(dw_disp, vec2(-" + max_disp + "), vec2(" + max_disp + "));\n";
    body += "  dw_disp = vec2((abs(dw_disp.x) <= 1.0e38) ? dw_disp.x : 0.0, "
            "(abs(dw_disp.y) <= 1.0e38) ? dw_disp.y : 0.0);\n";
    body += "  vec4 dw_out = bl_ts_sample_pixel_center(" + color_sampler +
            ", vec2(center) + dw_disp, nominal, " + std::to_string(pi_color.halo) +
            ", 3, 1, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ");\n";
    body += "  return " + convert_expr("dw_out", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  /* Multi Directional Warp (WRP03): Global pass node reusing the Directional Warp (WRP02) math
   * once per direction. Every output pixel reads the scalar Displacement map, Intensity (pixels
   * per map unit) and base Angle (Blender radians) at its pixel center; for k = 0..N-1 the
   * direction angle is `base + 2*pi*k/N`, the displaced Color sample is
   * `bilinear(Color, center + clamp(clamp(Intensity * map, -max, max) * (cos, sin), -max, max))`,
   * and the N samples are combined channel-wise (Average, Maximum or Minimum, stored in
   * `custom1`). The direction count N is stored in `custom2` bits [4..11] (see
   * `node_texture_multi_directional_warp_math.hh`). Borders are Repeat when the Tileable flag in
   * `custom2` bit 0 is set and Extend otherwise. With N == 1 the emitted formula reduces to
   * `emit_directional_warp_node`. */
  void emit_multi_directional_warp_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 4 || !cn.inputs[0].is_pass_input) {
      /* Material codegen or an unlinked/pointwise Color: without a materialized image the
       * deformation cannot resample a grid, so keep the input value. */
      std::string decls;
      const std::string in_val =
          cn.inputs.is_empty() ?
              "vec4(0.5, 0.5, 0.5, 1.0)" :
              read_input(cn.inputs[0], VType::Color, "co", "md_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    using namespace texture_multi_directional_warp;
    const CInput &cin_color = cn.inputs[0];
    const GPassInput &pi_color = prog_.pass_inputs[cin_color.pass_input_index];
    const bool tileable = (cn.node->custom2 & TEX_TILE_ON) != 0;
    const int ext_x = tileable ? 2 : 1;
    const int ext_y = tileable ? 2 : 1;
    const std::string color_sampler = "img_pass" + std::to_string(cin_color.pass_input_index);
    const int directions = directions_from_custom2(int(cn.node->custom2));
    const int combine = combine_from_custom1(int(cn.node->custom1));

    std::string decls;
    const std::string map_val =
        read_input(cn.inputs[1], VType::Float, "co", "md_map_raw", decls);
    const std::string intensity_val =
        read_input(cn.inputs[2], VType::Float, "co", "md_int_raw", decls);
    const std::string angle_val =
        read_input(cn.inputs[3], VType::Float, "co", "md_ang_raw", decls);

    const std::string max_int = glsl_float(texture_directional_warp::kMaxIntensity);
    const std::string max_disp = glsl_float(texture_directional_warp::kMaxDisplacementPixels);
    const std::string direction_count = glsl_float(float(directions));

    std::string body;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += decls;
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float md_map = " + map_val + ";\n";
    body += "  md_map = (abs(md_map) <= 1.0e38) ? md_map : 0.0;\n";
    body += "  float md_int = " + intensity_val + ";\n";
    body += "  md_int = (abs(md_int) <= 1.0e38) ? clamp(md_int, -" + max_int + ", " + max_int +
            ") : 0.0;\n";
    body += "  float md_ang = " + angle_val + ";\n";
    body += "  md_ang = (abs(md_ang) <= 1.0e38) ? md_ang : 0.0;\n";
    body += "  float md_mag = md_int * md_map;\n";
    body += "  md_mag = (abs(md_mag) <= 1.0e38) ? md_mag : 0.0;\n";
    body += "  md_mag = clamp(md_mag, -" + max_disp + ", " + max_disp + ");\n";
    body += "  vec4 md_acc = vec4(0.0);\n";
    body += "  for (int md_k = 0; md_k < " + std::to_string(directions) + "; md_k++) {\n";
    body += "    float md_dir_ang = md_ang + (" + glsl_float(6.283185307179586476925286766559f) +
            " * float(md_k)) / " + direction_count + ";\n";
    body += "    vec2 md_disp = md_mag * vec2(cos(md_dir_ang), sin(md_dir_ang));\n";
    body += "    md_disp = clamp(md_disp, vec2(-" + max_disp + "), vec2(" + max_disp + "));\n";
    body += "    md_disp = vec2((abs(md_disp.x) <= 1.0e38) ? md_disp.x : 0.0, "
            "(abs(md_disp.y) <= 1.0e38) ? md_disp.y : 0.0);\n";
    body += "    vec4 md_sample = bl_ts_sample_pixel_center(" + color_sampler +
            ", vec2(center) + md_disp, nominal, " + std::to_string(pi_color.halo) +
            ", 3, 1, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ");\n";
    if (combine == TEX_MDW_COMBINE_MAXIMUM) {
      body += "    md_acc = (md_k == 0) ? md_sample : max(md_acc, md_sample);\n";
    }
    else if (combine == TEX_MDW_COMBINE_MINIMUM) {
      body += "    md_acc = (md_k == 0) ? md_sample : min(md_acc, md_sample);\n";
    }
    else {
      body += "    md_acc += md_sample;\n";
    }
    body += "  }\n";
    if (combine == TEX_MDW_COMBINE_AVERAGE) {
      body += "  md_acc /= " + direction_count + ";\n";
    }
    body += "  return " + convert_expr("md_acc", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  void emit_non_uniform_blur_node(const int idx, const CNode &cn, std::string &out)
  {
    using namespace texture_non_uniform_blur;
    const CInput &source = cn.inputs[0];
    const int samples = std::clamp(int(cn.node->custom1), 1, max_samples);
    const int blades = std::clamp(int(cn.node->custom2), 1, max_blades);
    out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";

    std::string decls;
    const std::string center = read_input(source, VType::Float, "co", "nub_center", decls);
    if (!source.is_pass_input) {
      out += decls + "  return " + center + ";\n}\n\n";
      return;
    }

    const std::string map = read_input(cn.inputs[1], VType::Float, "co", "nub_map", decls);
    const std::string strength = read_input(cn.inputs[2], VType::Float, "co", "nub_strength", decls);
    const std::string stretch = read_input(cn.inputs[3], VType::Float, "co", "nub_stretch", decls);
    const std::string shift = read_input(cn.inputs[4], VType::Float, "co", "nub_shift", decls);
    const std::string angle = read_input(cn.inputs[5], VType::Float, "co", "nub_angle", decls);
    const std::string no_tiling = read_input(
        cn.inputs[6], VType::Float, "co", "nub_no_tiling", decls);
    const auto bounded = [](const std::string &value, const float maximum) {
      return "((isnan(" + value + ") || isinf(" + value + ")) ? 0.0 : clamp(" + value +
             ", 0.0, " + glsl_float(maximum) + "))";
    };
    out += decls;
    out += "  float radius_scale = " + bounded(strength, max_intensity) + " * " +
           glsl_float(intensity_scale) + ";\n";
    out += "  float radius = min(" + glsl_float(max_radius) + ", " + bounded(map, 1.0f) +
           " * radius_scale);\n";
    out += "  if (radius == 0.0) { return " + center + "; }\n";
    out += "  float stretch = 1.0 - " + bounded(stretch, 1.0f) + ";\n";
    out += "  float shift = " + bounded(shift, 1.0f) + ";\n";
    out += "  float angle = (isnan(" + angle + ") || isinf(" + angle + ")) ? 0.0 : " + angle + ";\n";
    out += "  float c = cos(angle), s = sin(angle);\n";
    out += "  int extension = " + no_tiling + " != 0.0 ? 1 : 2;\n";
    out += "  vec2 dims = vec2(params[0], params[1]);\n";
    out += "  vec2 center = floor(bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
           "vec2(params[9], params[11]), dims) + vec2(0.5));\n";
    const auto sample = [&](const CInput &input, const std::string &position) {
      const GPassInput &pass = prog_.pass_inputs[input.pass_input_index];
      const std::string tap = "bl_ts_sample_pixel_center(img_pass" +
                              std::to_string(input.pass_input_index) + ", " + position +
                              ", ivec2(dims), " + std::to_string(pass.halo) +
                              ", 3, 1, extension, extension)";
      const std::string decoded = input.type == VType::Color ? tap :
                                  input.type == VType::Vector ?
                                      "((" + tap + ").xyz - vec3(0.5)) * 2.0" :
                                      tap + ".x";
      return convert_expr(decoded, input.type, VType::Float);
    };
    out += "  vec2 offsets[" + std::to_string(blades) + "] = vec2[](";
    const Aperture &offsets = aperture(blades);
    for (int i = 0; i < blades; i++) {
      if (i > 0) {
        out += ", ";
      }
      out += "vec2(" + glsl_float(offsets[i].x) + ", " + glsl_float(offsets[i].y) + ")";
    }
    out += ");\n  float sum = " + center + ";\n";
    out += "  for (int i = 0; i < " + std::to_string(blades) + "; i++) {\n";
    out += "    vec2 v = vec2(offsets[i].x + shift, offsets[i].y * stretch);\n";
    out += "    vec2 delta = vec2(c * v.x - s * v.y, s * v.x + c * v.y) * radius * dims;\n";
    out += "    float ray = " + center + ";\n";
    out += "    for (int j = 1; j <= " + std::to_string(samples) + "; j++) {\n";
    out += "      float t = sqrt(float(j) / " + glsl_float(float(samples)) + ");\n";
    out += "      vec2 pos = center + delta * t;\n";
    out += "      ray = min(ray, " + sample(source, "pos") + ");\n";
    out += "      sum += ray;\n    }\n  }\n";
    out += "  return sum / " + glsl_float(float(1 + blades * samples)) + ";\n}\n\n";
  }

  /* Slope Blur (WRP04): Global pass node. Every output pixel computes the gradient of the
   * Slope input (separable 5-tap binomial low-pass followed by a 7-tap central difference in
   * normalized UV units, slope change per tile width/height), scales it by the non-negative
   * dimensionless Intensity into a UV displacement fraction clamped to +/-kMaxDisplacementUV,
   * then takes `samples` one-sided bilinear samples of the materialized Color image over the
   * window [0, d]. Average is the Gaussian-weighted mean of the samples; Maximum/Minimum are the
   * unweighted mean of max(center, tap) / min(center, tap) per channel. The sample count is
   * stored in `custom2` bits [4..11]. Borders are Repeat when the Tileable flag in `custom2` bit
   * 0 is set and Extend otherwise. The formulas mirror `node_texture_slope_blur_math.hh`. */
  void emit_slope_blur_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    if (material_mode() || cn.inputs.size() < 3 || !cn.inputs[0].is_pass_input) {
      /* Material codegen or an unlinked/pointwise Color: without a materialized image the
       * deformation cannot resample a grid, so keep the input value. */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.5, 0.5, 0.5, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "sb_in", decls);
      out += begin(0);
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }

    const CInput &cin_color = cn.inputs[0];
    const GPassInput &pi_color = prog_.pass_inputs[cin_color.pass_input_index];
    const bool tileable = (cn.node->custom2 & TEX_TILE_ON) != 0;
    const int ext_x = tileable ? 2 : 1;
    const int ext_y = tileable ? 2 : 1;
    const std::string color_sampler = "img_pass" + std::to_string(cin_color.pass_input_index);
    const int samples = texture_slope_blur::samples_from_custom2(int(cn.node->custom2));
    const int combine = texture_slope_blur::combine_from_custom1(int(cn.node->custom1));

    std::string decls;
    const std::string intensity_val =
        read_input(cn.inputs[2], VType::Float, "co", "sb_int", decls);

    auto neighbor_co = [&](const int dx, const int dy) -> std::string {
      std::string x = "co.x + " + glsl_float(float(dx)) + " * (params[9] - params[8]) / dims.x";
      std::string y = "co.y + " + glsl_float(float(dy)) + " * (params[11] - params[10]) / dims.y";
      if (tileable) {
        x = "params[8] + mod((" + x + ") - params[8], params[9] - params[8])";
        y = "params[10] + mod((" + y + ") - params[10], params[11] - params[10])";
      }
      else {
        const std::string xlo = "params[8] + 0.5 * (params[9] - params[8]) / dims.x";
        const std::string xhi = "params[9] - 0.5 * (params[9] - params[8]) / dims.x";
        const std::string ylo = "params[10] + 0.5 * (params[11] - params[10]) / dims.y";
        const std::string yhi = "params[11] - 0.5 * (params[11] - params[10]) / dims.y";
        x = "clamp(" + x + ", " + xlo + ", " + xhi + ")";
        y = "clamp(" + y + ", " + ylo + ", " + yhi + ")";
      }
      return "vec3(" + x + ", " + y + ", co.z)";
    };
    /* Read the 7x7 neighborhood needed by the pair of separable smoothed-derivative stencils
     * (7-tap derivative x 5-tap binomial smooth). Corners contribute to neither gradient. */
    std::string grad_decls;
    for (int j = -3; j <= 3; j++) {
      for (int i = -3; i <= 3; i++) {
        const bool use_x = std::abs(j) <= 2 && i != 0;
        const bool use_y = std::abs(i) <= 2 && j != 0;
        if (!use_x && !use_y) {
          continue;
        }
        const std::string raw = read_input(
            cn.inputs[1],
            VType::Float,
            neighbor_co(i, j),
            "sb_s" + std::to_string(i + 3) + "_" + std::to_string(j + 3),
            decls);
        const std::string var = "sb_v" + std::to_string(i + 3) + "_" + std::to_string(j + 3);
        grad_decls += "  float " + var + " = " + raw + ";\n";
        grad_decls += "  " + var + " = (abs(" + var + ") <= 1.0e38) ? " + var + " : 0.0;\n";
        if (use_x) {
          const float coef_x = texture_slope_blur::kSlopeDerivative[i + 3] *
                               texture_slope_blur::kSlopeSmooth[j + 2];
          grad_decls += "  sb_gx += " + glsl_float(coef_x) + " * " + var + ";\n";
        }
        if (use_y) {
          const float coef_y = texture_slope_blur::kSlopeSmooth[i + 2] *
                               texture_slope_blur::kSlopeDerivative[j + 3];
          grad_decls += "  sb_gy += " + glsl_float(coef_y) + " * " + var + ";\n";
        }
      }
    }

    const std::string max_int = glsl_float(texture_slope_blur::kMaxIntensity);
    const std::string int_scale = glsl_float(texture_slope_blur::kIntensityScale);
    const std::string max_disp_uv = glsl_float(texture_slope_blur::kMaxDisplacementUV);

    std::string body;
    body += "  vec2 dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    body += "  ivec2 nominal = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    body += decls;
    body += "  vec2 px = bl_ts_coordinate_to_pixel_center(co.xy, vec2(params[8], params[10]), "
            "vec2(params[9], params[11]), dims);\n";
    body += "  ivec2 center = ivec2(floor(px + vec2(0.5)));\n";
    body += "  float sb_int = " + intensity_val + ";\n";
    body += "  sb_int = (abs(sb_int) <= 1.0e38) ? clamp(sb_int, 0.0, " + max_int +
            ") : 0.0;\n";
    body += "  sb_int *= " + int_scale + ";\n";
    body += "  float sb_gx = 0.0;\n";
    body += "  float sb_gy = 0.0;\n";
    body += grad_decls;
    /* kSlopeDerivative already carries the 0.5 factor of the central difference. */
    body += "  vec2 sb_grad = vec2(sb_gx * dims.x, sb_gy * dims.y);\n";
    body += "  vec2 sb_disp = sb_int * sb_grad;\n";
    body += "  sb_disp = clamp(sb_disp, vec2(-" + max_disp_uv + "), vec2(" + max_disp_uv +
            "));\n";
    body += "  sb_disp = vec2((abs(sb_disp.x) <= 1.0e38) ? sb_disp.x : 0.0, "
            "(abs(sb_disp.y) <= 1.0e38) ? sb_disp.y : 0.0);\n";
    body += "  vec4 sb_center = bl_ts_sample_pixel_center(" + color_sampler +
            ", vec2(center), nominal, " + std::to_string(pi_color.halo) + ", 3, 1, " +
            std::to_string(ext_x) + ", " + std::to_string(ext_y) + ");\n";
    body += "  vec4 sb_acc = vec4(0.0);\n";
    body += "  float sb_wsum = 0.0;\n";
    body += "  for (int sb_k = 0; sb_k < " + std::to_string(samples) + "; sb_k++) {\n";
    if (samples > 1) {
      body += "    float sb_f = float(sb_k) / " +
              glsl_float(float(samples - 1)) + ";\n";
    }
    else {
      body += "    float sb_f = 0.0;\n";
    }
    body += "    vec2 sb_off = sb_disp * dims * sb_f;\n";
    body += "    vec4 sb_sample = bl_ts_sample_pixel_center(" + color_sampler +
            ", vec2(center) + sb_off, nominal, " + std::to_string(pi_color.halo) +
            ", 3, 1, " + std::to_string(ext_x) + ", " + std::to_string(ext_y) + ");\n";
    if (combine == TEX_SB_COMBINE_MAXIMUM) {
      body += "    sb_acc += max(sb_center, sb_sample);\n";
      body += "    sb_wsum += 1.0;\n";
    }
    else if (combine == TEX_SB_COMBINE_MINIMUM) {
      body += "    sb_acc += min(sb_center, sb_sample);\n";
      body += "    sb_wsum += 1.0;\n";
    }
    else {
      body += "    float sb_x = sb_f / " + glsl_float(texture_slope_blur::kKernelSigma) + ";\n";
      body += "    float sb_w = exp(-0.5 * sb_x * sb_x);\n";
      body += "    sb_acc += sb_sample * sb_w;\n";
      body += "    sb_wsum += sb_w;\n";
    }
    body += "  }\n";
    body += "  if (sb_wsum > 0.0) { sb_acc /= sb_wsum; }\n";
    body += "  return " + convert_expr("sb_acc", VType::Color, cn.outputs[0]) + ";\n";

    out += begin(0);
    out += body;
    out += "}\n\n";
  }

  std::string emit_stamp(const CNode &cn, const std::vector<std::string> &vars,
                          const int ext)
  {
    using namespace texture_distribution;
    const int count = std::clamp((cn.node->custom2 >> 4) & 63, 1, 16);
    auto linked = [&](int i) {
      const int color = pattern_start + pattern_stride * i;
      return texture_distribution::pattern_linked(*cn.node, color);
    };
    const std::string prefix = "ts_";
    const std::string sx = prefix + "vx", sy = prefix + "vy";
    const std::string pat = prefix + "pat";
    std::string code = "      vec4 " + pat + " = vec4(0.0);\n";
    if (count > 1) {
      code += "      float stamp_sum = 0.0;\n";
      for (int i = 0; i < count; i++) {
        if (!linked(i)) { continue; }
        code += "      stamp_sum += max(0.0, " + vars[pattern_start + pattern_stride * i + 4] + ");\n";
      }
      code += "      float stamp_pick = stamp_sum * tg_rand(ts_hx, ts_hy, ts_seed, 6.0);\n";
    }
    auto field_at = [&](const int index,
                        const std::string &sx,
                        const std::string &sy,
                        const std::string &fallback) -> std::string {
      if (index >= int(cn.inputs.size()) || index >= int(vars.size()) || vars[index].empty()) {
        return fallback;
      }
      const CInput &inp = cn.inputs[index];
      if (inp.is_pass_input) {
        const GPassInput &pi = prog_.pass_inputs[inp.pass_input_index];
        const std::string sampler = "img_pass" + std::to_string(inp.pass_input_index);
        std::string sample = "bl_ts_sample_coordinate(" + sampler + ", vec2(" + sx + ", " + sy +
                             "), vec2(params[8], params[10]), vec2(params[9], params[11]), "
                             "ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
                             std::to_string(pi.halo) + ", 3, 1, " + std::to_string(ext) + ", " +
                             std::to_string(ext) + ")";
        if (inp.type == VType::Float) {
          return "(" + sample + ").x";
        }
        if (inp.type == VType::Color) {
          return "(dot((" + sample + ").rgb, vec3(1.0 / 3.0)))";
        }
        return "(dot(((" + sample + ").xyz - vec3(0.5)) * 2.0, vec3(1.0 / 3.0)))";
      }
      if (inp.is_const || inp.is_param) {
        return vars[index];
      }
      const std::string call = fn_name(inp.src_node, inp.src_out) + "(vec3(" + sx + ", " + sy +
                               ", co.z)" + call_suffix() + ")";
      return convert_expr(call, inp.type, VType::Float);
    };

    auto color_at = [&](int color) {
      const CInput &pin = cn.inputs[color];
      std::string rgb = vars[color];
      if (pin.is_pass_input) {
        const GPassInput &pi = prog_.pass_inputs[pin.pass_input_index];
        rgb = "bl_ts_sample_coordinate(img_pass" + std::to_string(pin.pass_input_index) +
              ", vec2(" + sx + ", " + sy +
              "), vec2(params[8], params[10]), vec2(params[9], params[11]), "
              "ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
              std::to_string(pi.halo) + ", 3, 1, " + std::to_string(ext) + ", " +
              std::to_string(ext) + ")";
      }
      else if (!pin.is_const && !pin.is_param) {
        rgb = convert_expr(fn_name(pin.src_node, pin.src_out) + "(vec3(" + sx + ", " + sy +
                           ", co.z)" + call_suffix() + ")", pin.type, VType::Color);
      }
      return rgb;
    };
    bool first = true;
    for (int i = 0; i < count; i++) {
      if (!linked(i)) { continue; }
      const int color = pattern_start + pattern_stride * i;
      const int alpha = color + 1;
      if (count > 1) {
        code += std::string(first ? "      " : " else ") +
                "if ((stamp_pick -= max(0.0, " + vars[pattern_start + pattern_stride * i + 4] + ")) < 0.0) {\n";
      }
      first = false;
      code += "      " + pat + " = " + color_at(color) + ";\n";
      code += "      " + pat + ".a = clamp(" + pat + ".a * " + field_at(alpha, sx, sy, "1.0") + ", 0.0, 1.0);\n";
      if (cn.node->custom1 & normal_flag) {
        code += "      vec3 stamp_n = (" + color_at(color + 2) + ").rgb * 2.0 - 1.0;\n";
        code += "      stamp_n.xy = mat2(" + prefix + "ct, " + prefix + "st, -" +
                prefix + "st, " + prefix + "ct) * stamp_n.xy;\n";
        code += "      map_normal = mix(map_normal, stamp_n, " + pat + ".a);\n";
      }
      if (cn.node->custom1 & height_flag) {
        code += "      map_height = mix(map_height, " + field_at(color + 3, sx, sy, "0.0") +
                ", " + pat + ".a);\n";
      }
      if (count > 1) {
        code += "      }";
      }
    }
    return code + "\n";
  }

  void emit_grid_node(const int idx, const CNode &cn, std::string &out)
  {
    if (cn.outputs.is_empty()) {
      return;
    }
    auto begin = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };
    if (material_mode() || cn.inputs.size() < 106) {
      /* Grid placement needs a materialized pattern image; keep a neutral fallback otherwise. */
      for (int o = 0; o < int(cn.outputs.size()); o++) {
        out += begin(o);
        out += cn.outputs[o] == VType::Color ? "  return vec4(0.0);\n" :
                                               (cn.outputs[o] == VType::Vector ? "  return vec3(0.0);\n" :
                                                                                 "  return 0.0;\n");
        out += "}\n\n";
      }
      return;
    }

    const bool tileable = (cn.node->custom2 & TEX_TILE_ON) != 0;
    const int ext = tileable ? 2 : 1;

    std::string decls;
    std::vector<std::string> vars;
    emit_inputs(cn, "co", decls, vars);
    if (vars.size() < 106) {
      for (int o = 0; o < int(cn.outputs.size()); o++) {
        out += begin(o);
        out += "  return " + std::string(cn.outputs[o] == VType::Color ? "vec4(0.0)" :
                                         (cn.outputs[o] == VType::Vector ? "vec3(0.0)" : "0.0")) + ";\n";
        out += "}\n\n";
      }
      return;
    }

    using namespace texture_distribution;

    std::string pre = "  vec3 map_normal = vec3(0.0, 0.0, 1.0);\n  float map_height = 0.0;\n";
    pre += "  vec4 ts_bg = " + vars[23] + ";\n";
    pre += "  float ts_blend = clamp(" + vars[24] + ", 0.0, 1.0);\n";
    pre += "  vec2 ts_dims = vec2(max(params[0], 1.0), max(params[1], 1.0));\n";
    pre += "  float ts_ax = clamp(" + vars[0] + ", 1.0, " + glsl_float(kMaxAmount) + ");\n";
    pre += "  float ts_ay = clamp(" + vars[1] + ", 1.0, " + glsl_float(kMaxAmount) + ");\n";
    pre += "  float ts_size = max(" + vars[2] + ", 0.0);\n";
    pre += "  float ts_posr = clamp(" + vars[3] + ", 0.0, 1.0);\n";
    pre += "  float ts_rotr = clamp(" + vars[6] + ", 0.0, 1.0);\n";
    pre += "  float ts_sclr = clamp(" + vars[4] + ", 0.0, 1.0);\n";
    pre += "  float ts_valr = clamp(" + vars[7] + ", 0.0, 1.0);\n";
    pre += "  float ts_ovf = " + vars[8] + ";\n";
    pre += "  int ts_ov = !(ts_ovf > 0.0) ? 0 : int(clamp(floor(ts_ovf + 0.5), 0.0, " +
           glsl_float(float(texture_tile_sampler::kMaxOverlap)) + "));\n";
    pre += "  float ts_seed = floor(clamp(" + vars[25] + ", -" + glsl_float(kMaxSeed) + ", " +
           glsl_float(kMaxSeed) + "));\n";
    pre += "  float ts_fx = (co.x + 1.0) * 0.5 * ts_ax;\n";
    pre += "  float ts_fy = (co.y + 1.0) * 0.5 * ts_ay;\n";
    pre += "  float ts_bcx = floor(ts_fx);\n";
    pre += "  float ts_bcy = floor(ts_fy);\n";
    pre += "  float ts_ux = (ts_fx - ts_bcx) * 2.0 - 1.0;\n";
    pre += "  float ts_uy = (ts_fy - ts_bcy) * 2.0 - 1.0;\n";
    pre += "  float ts_cellw = 2.0 / ts_ax;\n";
    pre += "  float ts_cellh = 2.0 / ts_ay;\n";
    pre += "  float ts_acc_a = 0.0;\n";
    pre += "  vec3 ts_acc_rgb = vec3(0.0);\n";
    pre += "  float ts_acc_val = 0.0;\n";
    pre += "  vec2 ts_acc_pos = vec2(0.0);\n";
    pre += "  float ts_acc_rot = 0.0;\n";
    pre += "  float ts_acc_scl = 0.0;\n";
    pre += "  float ts_acc_w = 0.0;\n";
    /* Mirror ts_evaluate's integer order keys. Insertion sort is bounded by 13x13 cells. */
    constexpr int pitch = 2 * texture_tile_sampler::kMaxOverlap + 1;
    pre += "  int ts_order[" + std::to_string(pitch * pitch) + "];\n";
    /* Mirror Scatter's conservative ring bound. Only uniform maps are valid here,
     * before evaluating any displaced instance centers. */
    auto uniform_input = [&](int i) { return cn.inputs[i].is_const || cn.inputs[i].is_param; };
    if (uniform_input(13) && uniform_input(15) && uniform_input(16) && uniform_input(17)) {
      pre += "  if (all(equal((" + vars[17] + ").rg, vec2(0.5)))) {\n";
      pre += "    float reach = ts_posr + 2.0 * abs(" + vars[15] + " * " + vars[16] +
             ") + 1.415 * ts_size * max(0.0, " + vars[13] + ") + 1.0e-5;\n";
      pre += "    while (ts_ov > 0 && reach < float(2 * ts_ov - 1)) { --ts_ov; }\n";
      /* Mirror Scatter CPU: a large tile reaches in from cells beyond the requested
       * rings, so Overlap is a minimum raised to cover the reach (else it clips). */
      pre += "    ts_ov = max(ts_ov, int(clamp(floor((reach + 1.0) * 0.5), 0.0, " +
             glsl_float(float(texture_tile_sampler::kMaxOverlap)) + ")));\n";
      pre += "  }\n";
    }
    pre += "  int ts_side = 2 * ts_ov + 1;\n";
    pre += "  int ts_count = ts_side * ts_side;\n";
    if (uniform_input(9) && uniform_input(10)) {
      pre += "  if (" + vars[9] + " * " + vars[10] + " <= 0.0) { ts_count = 0; }\n";
    }
    pre += "  int ts_amount = int(clamp(" + vars[22] + ", 0.0, 1.0) * 1024.0 + 0.5);\n";
    pre += "  if (ts_amount > 0 && ts_count > 1) {\n";
    pre += "    for (int i = 0; i < ts_count; ++i) {\n";
    pre += "      int x = i % ts_side, y = i / ts_side;\n";
    pre += "      vec2 h = vec2(ts_bcx, ts_bcy) + vec2(x - ts_ov, y - ts_ov);\n";
    if (tileable) {
      pre += "      h = mod(h, vec2(ts_ax, ts_ay));\n";
    }
    else {
      pre += "      h = clamp(h, -" + glsl_float(kMaxCellIndex) + ", " + glsl_float(kMaxCellIndex) + ");\n";
    }
    pre += "      int rnd = int(tg_rand(h.x, h.y, ts_seed, 8.0) * " + glsl_float(kOutMod) + " + 0.5);\n";
    pre += "      int key = ((1024 - ts_amount) * (y * " + std::to_string(pitch) +
           " + x) * 100 + ts_amount * rnd) * " + std::to_string(pitch * pitch) + " + i;\n";
    pre += "      int j = i;\n";
    pre += "      while (j > 0 && ts_order[j - 1] > key) { ts_order[j] = ts_order[j - 1]; --j; }\n";
    pre += "      ts_order[j] = key;\n";
    pre += "    }\n";
    pre += "  }\n";
    pre += "  for (int ts_i = 0; ts_i < ts_count; ++ts_i) {\n";
    pre += "      int ts_idx = ts_amount > 0 && ts_count > 1 ? ts_order[ts_i] % " +
           std::to_string(pitch * pitch) + " : ts_i;\n";
    pre += "      int ts_ox = ts_idx % ts_side - ts_ov;\n";
    pre += "      int ts_oy = ts_idx / ts_side - ts_ov;\n";
    pre += "      float ts_cx = ts_bcx + float(ts_ox);\n";
    pre += "      float ts_cy = ts_bcy + float(ts_oy);\n";
    /* ts_cell() */
    if (tileable) {
      pre += "      float ts_hx = ts_cx - ts_ax * floor(ts_cx / ts_ax);\n";
      pre += "      float ts_hy = ts_cy - ts_ay * floor(ts_cy / ts_ay);\n";
    }
    else {
      pre += "      float ts_hx = clamp(ts_cx, -" + glsl_float(kMaxCellIndex) + ", " +
             glsl_float(kMaxCellIndex) + ");\n";
      pre += "      float ts_hy = clamp(ts_cy, -" + glsl_float(kMaxCellIndex) + ", " +
             glsl_float(kMaxCellIndex) + ");\n";
    }
    pre += "      float ts_rpx = tg_rand(ts_hx, ts_hy, ts_seed, 1.0);\n";
    pre += "      float ts_rpy = tg_rand(ts_hx, ts_hy, ts_seed, 2.0);\n";
    pre += "      float ts_rrot = tg_rand(ts_hx, ts_hy, ts_seed, 3.0);\n";
    pre += "      float ts_rscl = tg_rand(ts_hx, ts_hy, ts_seed, 4.0);\n";
    pre += "      float ts_rval = tg_rand(ts_hx, ts_hy, ts_seed, 5.0);\n";
    pre += "      float ts_outx = (ts_rpx - 0.5) * 2.0 * ts_posr;\n";
    pre += "      float ts_outy = (ts_rpy - 0.5) * 2.0 * ts_posr;\n";
    pre += "      float ts_theta = " + vars[5] + " + (ts_rrot - 0.5) * " + glsl_float(kTwoPi) + " * ts_rotr;\n";
    pre += "      float ts_scale = ts_size * (1.0 - ts_sclr * ts_rscl);\n";
    pre += "      vec2 ts_center = vec2(-1.0 + (ts_cx + 0.5) * ts_cellw + ts_outx * (ts_cellw * 0.5), "
           "-1.0 + (ts_cy + 0.5) * ts_cellh + ts_outy * (ts_cellh * 0.5));\n";
    /* Read each field at the instance center. The mask uses the displaced center. */
    auto field = [&](int slot) -> std::string {
      const CInput &input = cn.inputs[slot];
      if (input.is_const || input.is_param) {
        return vars[slot];
      }
      if (input.is_pass_input) {
        const auto &pass = prog_.pass_inputs[input.pass_input_index];
        std::string sample = "bl_ts_sample_coordinate(img_pass" +
            std::to_string(input.pass_input_index) +
            ", ts_probe, vec2(params[8], params[10]), vec2(params[9], params[11]), "
            "ivec2(int(params[0] + 0.5), int(params[1] + 0.5)), " +
            std::to_string(pass.halo) + ", 3, 1, " + std::to_string(ext) + ", " +
            std::to_string(ext) + ")";
        return slot == 17 ? sample : "(" + sample + ").x";
      }
      const std::string call = fn_name(input.src_node, input.src_out) +
                               "(vec3(ts_probe, co.z)" + call_suffix() + ")";
      return convert_expr(call, input.type, slot == 17 ? VType::Color : VType::Float);
    };
    const std::string probe = tileable ? "mod(ts_center + 1.0, 2.0) - 1.0" : "ts_center";
    pre += "      vec2 ts_probe = " + probe + ";\n";
    pre += "      vec2 ts_vector = (" + field(17) + ").rg * 2.0 - 1.0;\n";
    pre += "      float ts_dist_factor = clamp(" + field(21) + ", 0.0, 1.0);\n";
    if (cn.inputs[17].is_const || cn.inputs[17].is_param) {
      pre += "      if (all(equal(ts_vector, vec2(0.0)))) { ts_dist_factor = 0.0; }\n";
    }
    pre += "      float ts_density = clamp(" + field(9) + " * " + field(10) + ", 0.0, 1.0);\n";
    pre += "      ts_density *= mix(1.0, min(length(ts_vector), 1.0), ts_dist_factor);\n";
    pre += "      if (tg_rand(ts_hx, ts_hy, ts_seed, 7.0) >= ts_density) { continue; }\n";
    pre += "      ts_theta += " + field(14) + " * " + glsl_float(kTwoPi) + ";\n";
    pre += "      vec2 ts_stretch = max(vec2(0.0), vec2(1.0) + ts_vector * " + field(20) + ");\n";
    pre += "      vec2 ts_move = vec2(cos(ts_theta), sin(ts_theta)) * " + field(15) +
           " * " + field(16) + " + ts_vector * " + field(18) + ";\n";
    pre += "      if (dot(ts_vector,ts_vector) > 1e-10) { ts_theta += atan(ts_vector.y,ts_vector.x) * " +
           field(19) + "; }\n";
    pre += "      ts_scale *= max(0.0, " + field(13) + ");\n";
    pre += "      ts_outx += 2.0 * ts_move.x; ts_outy += 2.0 * ts_move.y;\n";
    pre += "      ts_center += ts_move * vec2(ts_cellw, ts_cellh);\n";
    pre += "      ts_probe = " + probe + ";\n";
    pre += "      float ts_mask = " + field(11) + ";\n";
    pre += "      if (ts_mask <= 0.0 || ts_mask < " + field(12) + ") { continue; }\n";
    pre += "      float ts_value = 1.0 - ts_valr * (1.0 - ts_rval);\n";
    pre += "      if (!(ts_scale * min(ts_stretch.x, ts_stretch.y) > 1.0e-6)) { continue; }\n";
    /* ts_cell_hit() */
    pre += "      float ts_uxc = ts_ux - 2.0 * float(ts_ox);\n";
    pre += "      float ts_uyc = ts_uy - 2.0 * float(ts_oy);\n";
    pre += "      float ts_ct = cos(ts_theta);\n";
    pre += "      float ts_st = sin(ts_theta);\n";
    pre += "      float ts_dx = ts_uxc - ts_outx;\n";
    pre += "      float ts_dy = ts_uyc - ts_outy;\n";
    pre += "      float ts_qx = ts_ct * ts_dx + ts_st * ts_dy;\n";
    pre += "      float ts_qy = -ts_st * ts_dx + ts_ct * ts_dy;\n";
    pre += "      float ts_vx = ts_qx / (ts_scale * ts_stretch.x);\n";
    pre += "      float ts_vy = ts_qy / (ts_scale * ts_stretch.y);\n";
    pre += "      float ts_hitmask = max(abs(ts_vx), abs(ts_vy)) <= 1.0 ? 1.0 : 0.0;\n";
    pre += "      if (!(ts_hitmask > 0.0)) { continue; }\n";
    pre += emit_stamp(cn, vars, ext);
    pre += "      float ts_a = ts_hitmask * ts_pat.a;\n";
    pre += "      if (!(ts_a > 0.0)) { continue; }\n";
    pre += "      float ts_ia = 1.0 - ts_a;\n";
    pre += "      ts_acc_rgb = ts_pat.rgb * ts_a + ts_acc_rgb * ts_ia;\n";
    pre += "      ts_acc_a = ts_a + ts_acc_a * ts_ia;\n";
    pre += "      ts_acc_val = ts_value * ts_a + ts_acc_val * ts_ia;\n";
    pre += "      ts_acc_pos = ts_center * ts_a + ts_acc_pos * ts_ia;\n";
    pre += "      ts_acc_rot = ts_theta * ts_a + ts_acc_rot * ts_ia;\n";
    pre += "      ts_acc_scl = ts_scale * sqrt(ts_stretch.x * ts_stretch.y) * ts_a + ts_acc_scl * ts_ia;\n";
    pre += "      ts_acc_w = ts_a + ts_acc_w * ts_ia;\n";
    pre += "  }\n";

    for (int o = 0; o < int(cn.outputs.size()); o++) {
      std::string body = pre;
      body += "  float ts_la = ts_acc_a * ts_blend;\n";
      body += "  float ts_alpha = ts_la + ts_bg.a * (1.0 - ts_la);\n";
      switch (o) {
        case 0:
          body += "  vec3 ts_rgb = ts_alpha > 0.0 ? (ts_acc_rgb * ts_blend + ts_bg.rgb * ts_bg.a * (1.0 - ts_la)) / ts_alpha : vec3(0.0);\n";
          body += "  return " + convert_expr("vec4(ts_rgb, ts_alpha)", VType::Color, cn.outputs[o]) + ";\n";
          break;
        case 1:
          body += "  return " + convert_expr("ts_alpha", VType::Float, cn.outputs[o]) + ";\n";
          break;
        case 5:
          body += "  float ts_val = ts_acc_a > 0.0 ? ts_acc_val / ts_acc_a : 0.0;\n";
          body += "  return " + convert_expr("ts_val", VType::Float, cn.outputs[o]) + ";\n";
          break;
        case 2:
          body += "  vec2 ts_pos = ts_acc_w > 0.0 ? ts_acc_pos / ts_acc_w : vec2(0.0);\n";
          body += "  return " + convert_expr("vec3(ts_pos, 0.0)", VType::Vector, cn.outputs[o]) + ";\n";
          break;
        case 3:
          body += "  float ts_rot = ts_acc_w > 0.0 ? ts_acc_rot / ts_acc_w : 0.0;\n";
          body += "  return " + convert_expr("ts_rot", VType::Float, cn.outputs[o]) + ";\n";
          break;
        case 6:
          body += "  vec3 n = mix(vec3(0.0, 0.0, 1.0), map_normal, ts_blend);\n";
          body += "  n = dot(n,n) > 0.0 ? normalize(n) : vec3(0.0, 0.0, 1.0);\n";
          body += "  return " + convert_expr("vec4(n * 0.5 + 0.5, 1.0)", VType::Color, cn.outputs[o]) + ";\n";
          break;
        case 7:
          body += "  return " + convert_expr("map_height * ts_blend", VType::Float, cn.outputs[o]) + ";\n";
          break;
        default:
          body += "  float ts_scl = ts_acc_w > 0.0 ? ts_acc_scl / ts_acc_w : 0.0;\n";
          body += "  return " + convert_expr("ts_scl", VType::Float, cn.outputs[o]) + ";\n";
          break;
      }
      out += begin(o);
      out += decls;
      out += body;
      out += "}\n\n";
    }
  }

  /* Unlike binary EDT, the seed set depends on the center value. Search successive
   * perimeters and stop once the next ring cannot improve the nearest distance. */
  void emit_different_value(const int idx, const CNode &cn, std::string &out)
  {
    out += emit_distance_transform_scalar_helper(cn.inputs[0], "dt_mask_at");
    out += emit_distance_transform_scalar_helper(cn.inputs[1], "dt_threshold_at");
    out += emit_distance_transform_scalar_helper(cn.inputs[2], "dt_limit_at");
    out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
    out += (cn.node->custom2 & TEX_TILE_ON) ? "  const bool wrap_dt = true;\n" :
                                             "  const bool wrap_dt = false;\n";
    out += R"GLSL(
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size_dt = ivec2(params[0], params[1]);
  ivec2 lo = wrap_dt ? -(size_dt / 2) : -pos;
  ivec2 hi = wrap_dt ? (size_dt - 1) / 2 : size_dt - 1 - pos;
  ivec2 span = max(-lo, hi);
  float domain = wrap_dt ? 0.5 * length(vec2(size_dt)) : length(vec2(size_dt - 1));
  float bound = dt_limit_at(pos);
  float best = bound > 0.0 ? bound * bound : 1e30;
  float center_dt = dt_mask_at(pos);
  float threshold_dt = dt_threshold_at(pos);
  for (int r = 1; r <= max(span.x, span.y) && float(r) * float(r) < best; ++r) {
    for (int edge = 0; edge < 4; ++edge) {
      int axis = edge / 2;
      int side = (edge % 2 == 0) ? -r : r;
      if (side < lo[1-axis] || side > hi[1-axis]) { continue; }
      int end_dt = min(r - axis, hi[axis]);
      for (int k = max(axis - r, lo[axis]); k <= end_dt; ++k) {
        ivec2 delta = axis == 0 ? ivec2(k, side) : ivec2(side, k);
        float d2 = dot(vec2(delta), vec2(delta));
        if (d2 >= best) { continue; }
        ivec2 q = pos + delta;
        if (wrap_dt) { q = (q + size_dt) % size_dt; }
        if (abs(dt_mask_at(q) - center_dt) > threshold_dt) { best = d2; }
      }
    }
  }
  float dist = best < 1e29 ? sqrt(best) : domain;
)GLSL";
    out += (cn.node->custom1 & 3) == 1 ? "  return domain > 1e-6 ? dist / domain : 0.0;\n" :
                                         "  return dist;\n";
    out += "}\n\n";
  }

  void emit_node(int idx, std::string &out)
  {
    const CNode &cn = prog_.nodes[idx];
    const bNode *node = cn.node;
    const int out_count = int(cn.outputs.size());
    if (out_count == 0) {
      return;
    }
    if (node->idname != nullptr && STREQ(node->idname, "TextureNodeParameter")) {
      /* Inlined by resolve_binding as a constant or parameter; no function is referenced. */
      return;
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeMenuSwitch")) {
      const NodeMenuSwitch *sw = static_cast<const NodeMenuSwitch *>(node->storage);
      if (sw == nullptr || cn.inputs.is_empty()) {
        return;
      }
      const VType out_type = cn.outputs[0];
      const std::string type_name = glsl_type_name(out_type);
      std::string decls;
      const std::string sel = read_input(cn.inputs[0], VType::Float, "co", "menu_sel", decls);
      const Span<NodeEnumItem> items = sw->enum_definition.items();
      const int item_count = std::min(int(items.size()), int(cn.inputs.size()) - 1);
      std::string expr = type_name + "(0)";
      for (int i = item_count - 1; i >= 0; i--) {
        const std::string val = read_input(
            cn.inputs[1 + i], out_type, "co", "menu_item_" + std::to_string(i), decls);
        expr = "(abs(" + sel + " - " + glsl_float(float(items[i].identifier)) + ") < 0.5 ? " +
               val + " : " + expr + ")";
      }
      out += type_name + " " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + expr + ";\n}\n\n";
      return;
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeIndexSwitch")) {
      const NodeIndexSwitch *sw = static_cast<const NodeIndexSwitch *>(node->storage);
      if (sw == nullptr || sw->items_num <= 0 || cn.inputs.is_empty()) {
        return;
      }
      const VType out_type = cn.outputs[0];
      const std::string type_name = glsl_type_name(out_type);
      std::string decls;
      const std::string index = read_input(cn.inputs[0], VType::Float, "co", "isw_idx", decls);
      const int item_count = std::min(int(sw->items_num), int(cn.inputs.size()) - 1);
      std::string expr = type_name + "(0)";
      for (int i = item_count - 1; i >= 0; i--) {
        const std::string val = read_input(
            cn.inputs[1 + i], out_type, "co", "isw_item_" + std::to_string(i), decls);
        expr = "(int(" + index + ") == " + std::to_string(i) + " ? " + val + " : " + expr + ")";
      }
      out += type_name + " " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + expr + ";\n}\n\n";
      return;
    }
    if (node->idname != nullptr && STREQ(node->idname, "GeometryNodeSwitch")) {
      if (cn.inputs.size() < 3) {
        return;
      }
      const VType out_type = cn.outputs[0];
      const std::string type_name = glsl_type_name(out_type);
      std::string decls;
      const std::string cond = read_input(cn.inputs[0], VType::Float, "co", "sw_cond", decls);
      const std::string false_value = read_input(
          cn.inputs[1], out_type, "co", "sw_false", decls);
      const std::string true_value = read_input(cn.inputs[2], out_type, "co", "sw_true", decls);
      out += type_name + " " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return (" + cond + " != 0.0 ? " + true_value + " : " + false_value + ");\n}\n\n";
      return;
    }
    if (node->is_group()) {
      /* Expanded inline through the group output node; no function is referenced. */
      return;
    }
    if (node->idname != nullptr && STREQ(node->idname, "NodeImplicitConversion")) {
      if (cn.inputs.is_empty()) {
        return;
      }
      const bNodeSocket *out_sock = node->outputs.first();
      if (out_sock == nullptr) {
        return;
      }
      const eNodeSocketDatatype target_type = eNodeSocketDatatype(out_sock->type);
      if (!ELEM(target_type, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA)) {
        return;
      }
      std::string decls;
      const CInput &in = cn.inputs[0];
      const std::string raw = read_input(in, in.type, "co", "ic_in", decls);
      std::string converted;
      if (target_type == SOCK_VECTOR) {
        if (in.type == VType::Float) {
          converted = "vec3(" + raw + ")";
        }
        else if (in.type == VType::Color) {
          converted = "(" + raw + ").xyz";
        }
        else {
          converted = raw;
        }
      }
      else if (target_type == SOCK_RGBA) {
        if (in.type == VType::Float) {
          converted = "vec4(" + raw + ", " + raw + ", " + raw + ", 1.0)";
        }
        else if (in.type == VType::Vector) {
          converted = "vec4((" + raw + ").x * 0.5 + 0.5, (" + raw + ").y * 0.5 + 0.5, (" +
                      raw + ").z * 0.5 + 0.5, 1.0)";
        }
        else {
          converted = raw;
        }
      }
      else {
        std::string scalar;
        if (in.type == VType::Color) {
          scalar = "dot((" + raw + ").rgb, vec3(1.0 / 3.0))";
        }
        else if (in.type == VType::Vector) {
          scalar = "(" + raw + ").x";
        }
        else {
          scalar = raw;
        }
        if (target_type == SOCK_INT) {
          converted = "float(int(" + scalar + "))";
        }
        else if (target_type == SOCK_BOOLEAN) {
          converted = "float((" + scalar + ") != 0.0)";
        }
        else {
          converted = scalar;
        }
      }
      out += std::string(glsl_type_name(cn.outputs[0])) + " " + fn_name(idx, 0) + "(" +
             fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + converted + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_GPU_TEST) {
      emit_gpu_test_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_HEIGHT_TO_NORMAL ||
        node->type_legacy == TEX_NODE_VALUE_TO_NORMAL)
    {
      emit_height_to_normal_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_VALUE_TO_AO) {
      emit_value_to_ao_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_NORMAL_TO_AO) {
      emit_normal_to_ao_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_NORMAL_TO_HEIGHT) {
      /* Material code generation has no pixel grid; pass the normal through as a diagnostic
       * fallback (Cycles fails explicitly in intern/cycles/blender/shader.cpp). */
      if (cn.outputs.is_empty()) {
        return;
      }
      std::string decls;
      const std::string in_val =
          cn.inputs.is_empty() ?
              "vec4(0.5, 0.5, 1.0, 1.0)" :
              read_input(cn.inputs[0], VType::Color, "co", "n2h_in", decls);
      out += std::string(glsl_type_name(cn.outputs[0])) + " " + fn_name(idx, 0) + "(" +
             fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_BLUR) {
      emit_blur_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_DIRT || node->type_legacy == TEX_NODE_EDGE_WEAR) {
      emit_dirt_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_CURVATURE) {
      emit_curvature_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_NORMAL_TO_CURVATURE) {
      emit_normal_to_curvature_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_BILATERAL_BLUR) {
      emit_bilateral_blur_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_DILATE_ERODE) {
      emit_dilate_erode_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_FILTER) {
      emit_filter_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_WARP) {
      emit_warp_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_DIRECTIONAL_WARP) {
      emit_directional_warp_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_MULTI_DIRECTIONAL_WARP) {
      emit_multi_directional_warp_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_NON_UNIFORM_BLUR) {
      emit_non_uniform_blur_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_SLOPE_BLUR) {
      emit_slope_blur_node(idx, cn, out);
      return;
    }
    if (node->type_legacy == TEX_NODE_DISTANCE_TRANSFORM) {
      if ((node->custom2 & TEX_DT_DIFFERENT) != 0 && !material_mode()) {
        emit_different_value(idx, cn, out);
        return;
      }
      /* Material code generation has no pixel grid; pass the mask through as a diagnostic
       * fallback (same policy as COM01/COM02/COM03). */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "dt_in", decls);
      out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_DIRT || node->type_legacy == TEX_NODE_EDGE_WEAR ||
        node->type_legacy == TEX_NODE_CURVATURE)
    {
      /* Material code generation has no pixel grid; pass the height through as a diagnostic
       * fallback (same policy as COM01-COM04/DST01-DST03). */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "dirt_in", decls);
      out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_FLOOD_FILL) {
      if ((node->custom2 & TEX_DT_DIFFERENT) != 0 && !material_mode()) {
        emit_different_value(idx, cn, out);
        return;
      }
      /* Material code generation has no pixel grid; pass the mask through as a diagnostic
       * fallback (same policy as COM01/COM02/COM03/DST01). */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "0.0" :
                                     read_input(cn.inputs[0], VType::Float, "co", "ff_in", decls);
      out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Float, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_AUTO_LEVELS) {
      /* Material code generation has no pixel grid; pass the color through as a diagnostic
       * fallback (same policy as DST01/REG01). */
      std::string decls;
      const std::string in_val = cn.inputs.is_empty() ?
                                     "vec4(0.0, 0.0, 0.0, 1.0)" :
                                     read_input(cn.inputs[0], VType::Color, "co", "al_in", decls);
      out += "float " + fn_name(idx, 0) + "(" + fn_signature_args() + ")\n{\n";
      out += decls;
      out += "  return " + convert_expr(in_val, VType::Color, cn.outputs[0]) + ";\n";
      out += "}\n\n";
      return;
    }
    if (node->type_legacy == TEX_NODE_SCATTER) {
      emit_grid_node(idx, cn, out);
      return;
    }

    auto begin_fn = [&](const int o) -> std::string {
      return std::string(glsl_type_name(cn.outputs[o])) + " " + fn_name(idx, o) + "(" +
             fn_signature_args() + ")\n{\n";
    };

    std::string decls;
    std::vector<std::string> vars;
    emit_inputs(cn, "co", decls, vars);

    auto fn = [&](const int o, const std::string &body) {
      out += begin_fn(o);
      out += decls;
      out += body;
      out += "}\n\n";
    };

    if (gpu_node_is_modern_procedural(node)) {
      auto input_var = [&](const char *ident, const int sock_type, const char *fallback) -> std::string {
        int k = 0, found = -1, fb = -1;
        const size_t ident_len = strlen(ident);
        for (const bNodeSocket &sock : node->inputs) {
          const bool exact = STREQ(sock.identifier, ident);
          const bool prefixed = !exact && strncmp(sock.identifier, ident, ident_len) == 0 &&
                                sock.identifier[ident_len] == ' ';
          if ((exact || prefixed) && int(sock.type) == sock_type) {
            if (!(sock.flag & SOCK_UNAVAIL)) {
              found = k;
              break;
            }
            if (fb < 0) {
              fb = k;
            }
          }
          k++;
        }
        const int idx = found >= 0 ? found : fb;
        if (idx < 0 || idx >= int(vars.size())) {
          return fallback;
        }
        return vars[idx];
      };
      auto output_index = [&](const char *ident, const int sock_type) -> int {
        int k = 0, fb = -1;
        for (const bNodeSocket &sock : node->outputs) {
          if (STREQ(sock.identifier, ident) && int(sock.type) == sock_type) {
            if (!(sock.flag & SOCK_UNAVAIL)) {
              return k;
            }
            if (fb < 0) {
              fb = k;
            }
          }
          k++;
        }
        return fb;
      };
      int tile_flags = 0;
      if (node->type_legacy >= TEX_NODE_MODERN_NOISE &&
          node->type_legacy <= TEX_NODE_MODERN_CHECKER)
      {
        if (node->storage != nullptr) {
          tile_flags = int(uint8_t(static_cast<const NodeTexBase *>(node->storage)->tile_flags));
        }
        else if (node->type_legacy == TEX_NODE_MODERN_WHITE_NOISE) {
          tile_flags = node->custom2;
        }
      }

      const int tile_axes_all = (tile_flags & TEX_TILE_ON) ? ((~tile_flags >> 1) & 7) : 0;

      /* Modern procedural nodes take the implicit texture coordinate through an unlinked
       * Vector socket (matching CPU `modern_uses_implicit_coords`); a linked Vector input
       * overrides it. */
      std::string vec_co = "co";
      for (const bNodeSocket &sock : node->inputs) {
        if (int(sock.type) == SOCK_VECTOR && STREQ(sock.identifier, "Vector")) {
          const bNodeLink *link = sock.link;
          if (link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
              (link->flag & NODE_LINK_VALID))
          {
            vec_co = input_var("Vector", SOCK_VECTOR, "co");
          }
          break;
        }
      }

      auto call_with_co = [](const std::string &call, const std::string &co_expr) {
        std::string c = call;
        const size_t pos = c.find("(co, ");
        if (pos != std::string::npos) {
          c.replace(pos, 5, "(" + co_expr + ", ");
        }
        return c;
      };

      auto emit_out = [&](const int o,
                          const std::string &decls_extra,
                          const std::string &call,
                          const std::string &ret) {
        if (o < 0) {
          return;
        }
        std::string body = decls_extra;
        std::string vector = vec_co;
        if (tile_flags & TEX_TILE_ON) {
          vector = "tile_co";
          body += "  vec3 tile_co = " + vec_co + ";\n";
          const int disabled[] = {TEX_TILE_X_OFF, TEX_TILE_Y_OFF, TEX_TILE_Z_OFF};
          for (int axis = 0; axis < 3; axis++) {
            if (!(tile_flags & disabled[axis])) {
              const std::string component = "tile_co[" + std::to_string(axis) + "]";
              body += "  " + component + " -= 2.0 * floor((" + component + " + 1.0) * 0.5);\n";
            }
          }
        }
        body += "  " + call_with_co(call, vector);
        body += "  return " + ret + ";\n";
        fn(o, body);
      };

      switch (node->type_legacy) {
        case TEX_NODE_MODERN_NOISE: {
          const NodeTexNoise *tex = static_cast<const NodeTexNoise *>(node->storage);
          const int dims = std::clamp(int(tex->dimensions), 1, 4);
          int ti = std::clamp(int(tex->type), 0, 4);
          static const char *names[5][4] = {
              {"node_noise_tex_multi_fractal_1d",
               "node_noise_tex_multi_fractal_2d",
               "node_noise_tex_multi_fractal_3d",
               "node_noise_tex_multi_fractal_4d"},
              {"node_noise_tex_fbm_1d",
               "node_noise_tex_fbm_2d",
               "node_noise_tex_fbm_3d",
               "node_noise_tex_fbm_4d"},
              {"node_noise_tex_hybrid_multi_fractal_1d",
               "node_noise_tex_hybrid_multi_fractal_2d",
               "node_noise_tex_hybrid_multi_fractal_3d",
               "node_noise_tex_hybrid_multi_fractal_4d"},
              {"node_noise_tex_ridged_multi_fractal_1d",
               "node_noise_tex_ridged_multi_fractal_2d",
               "node_noise_tex_ridged_multi_fractal_3d",
               "node_noise_tex_ridged_multi_fractal_4d"},
              {"node_noise_tex_hetero_terrain_1d",
               "node_noise_tex_hetero_terrain_2d",
               "node_noise_tex_hetero_terrain_3d",
               "node_noise_tex_hetero_terrain_4d"},
          };
          /* Reuse the Shader Editor BSL noise library instead of duplicating the math. */
          gpu_material_library_use_function(used_material_libs_, names[ti][dims - 1]);
          const std::string call = std::string(names[ti][dims - 1]) + "(co, " +
              input_var("W", SOCK_FLOAT, "0.0") + ", " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Detail", SOCK_FLOAT, "2.0") + ", " +
              input_var("Roughness", SOCK_FLOAT, "0.5") + ", " +
              input_var("Lacunarity", SOCK_FLOAT, "2.0") + ", " +
              input_var("Offset", SOCK_FLOAT, "0.0") + ", " +
              input_var("Gain", SOCK_FLOAT, "1.0") + ", " +
              input_var("Distortion", SOCK_FLOAT, "0.0") + ", " +
              glsl_float(float((tex->normalize ? 1 : 0) +
                               2 * (tile_axes_all & (dims == 2 ? 3 : dims == 1 ? 0 : 7)))) +
              ", 1.0, nf_val, nf_col);\n";
          const std::string decls_extra = "  float nf_val = 0.0;\n  vec4 nf_col = vec4(0.0);\n";
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "nf_val");
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "nf_col");
          break;
        }
        case TEX_NODE_MODERN_VORONOI: {
          const NodeTexVoronoi *tex = static_cast<const NodeTexVoronoi *>(node->storage);
          const int dims = std::clamp(int(tex->dimensions), 1, 4);
          static const char *names[5][4] = {
              {"node_tex_voronoi_f1_1d",
               "node_tex_voronoi_f1_2d",
               "node_tex_voronoi_f1_3d",
               "node_tex_voronoi_f1_4d"},
              {"node_tex_voronoi_f2_1d",
               "node_tex_voronoi_f2_2d",
               "node_tex_voronoi_f2_3d",
               "node_tex_voronoi_f2_4d"},
              {"node_tex_voronoi_smooth_f1_1d",
               "node_tex_voronoi_smooth_f1_2d",
               "node_tex_voronoi_smooth_f1_3d",
               "node_tex_voronoi_smooth_f1_4d"},
              {"node_tex_voronoi_distance_to_edge_1d",
               "node_tex_voronoi_distance_to_edge_2d",
               "node_tex_voronoi_distance_to_edge_3d",
               "node_tex_voronoi_distance_to_edge_4d"},
              {"node_tex_voronoi_n_sphere_radius_1d",
               "node_tex_voronoi_n_sphere_radius_2d",
               "node_tex_voronoi_n_sphere_radius_3d",
               "node_tex_voronoi_n_sphere_radius_4d"},
          };
          const int fi = std::clamp(int(tex->feature), 0, 4);
          const char *fname = names[fi][dims - 1];
          /* Reuse the Shader Editor BSL voronoi library instead of duplicating the math. */
          gpu_material_library_use_function(used_material_libs_, fname);
          const std::string call = std::string(fname) + "(co, " +
              input_var("W", SOCK_FLOAT, "0.0") + ", " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Detail", SOCK_FLOAT, "0.0") + ", " +
              input_var("Roughness", SOCK_FLOAT, "0.5") + ", " +
              input_var("Lacunarity", SOCK_FLOAT, "2.0") + ", " +
              input_var("Smoothness", SOCK_FLOAT, "1.0") + ", " +
              input_var("Exponent", SOCK_FLOAT, "0.5") + ", " +
              input_var("Randomness", SOCK_FLOAT, "1.0") + ", " +
              glsl_float(float(tex->distance +
                               4 * (tile_axes_all & (dims == 1 ? 0 : dims == 2 ? 3 : 7)))) + ", " +
              glsl_float(tex->normalize ? 1.0f : 0.0f) +
              ", vo_dist, vo_col, vo_pos, vo_w, vo_rad);\n";
          const std::string decls_extra =
              "  float vo_dist = 0.0;\n  vec4 vo_col = vec4(0.0);\n  vec3 vo_pos = vec3(0.0);\n"
              "  float vo_w = 0.0;\n  float vo_rad = 0.0;\n";
          emit_out(output_index("Distance", SOCK_FLOAT), decls_extra, "  " + call, "vo_dist");
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "vo_col");
          emit_out(output_index("Position", SOCK_VECTOR), decls_extra, "  " + call, "vo_pos");
          emit_out(output_index("W", SOCK_FLOAT), decls_extra, "  " + call, "vo_w");
          emit_out(output_index("Radius", SOCK_FLOAT), decls_extra, "  " + call, "vo_rad");
          break;
        }
        case TEX_NODE_MODERN_GABOR: {
          const NodeTexGabor *tex = static_cast<const NodeTexGabor *>(node->storage);
          std::string orient2d = input_var("Orientation", SOCK_FLOAT, "0.785398163");
          std::string orient3d = input_var("Orientation", SOCK_VECTOR, "vec3(1.41421356, 1.41421356, 0.0)");
          gpu_material_library_use_function(used_material_libs_, "node_tex_gabor");
          const std::string call = "node_tex_gabor(co, " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Frequency", SOCK_FLOAT, "2.0") + ", " +
              input_var("Anisotropy", SOCK_FLOAT, "1.0") + ", " +
              orient2d + ", " + orient3d + ", " +
              glsl_float(float(tex->type)) + ", " +
              glsl_float(float(tile_axes_all & 7)) + ", gb_val, gb_phase, gb_int);\n";
          const std::string decls_extra =
              "  float gb_val = 0.0;\n  float gb_phase = 0.0;\n  float gb_int = 0.0;\n";
          emit_out(output_index("Value", SOCK_FLOAT), decls_extra, "  " + call, "gb_val");
          emit_out(output_index("Phase", SOCK_FLOAT), decls_extra, "  " + call, "gb_phase");
          emit_out(output_index("Intensity", SOCK_FLOAT), decls_extra, "  " + call, "gb_int");
          break;
        }
        case TEX_NODE_MODERN_WHITE_NOISE: {
          const int dims = std::clamp(int(node->custom1), 1, 4);
          gpu_material_library_use_function(used_material_libs_, ("node_white_noise_" + std::to_string(dims) + "d").c_str());
          const std::string call = "node_white_noise_" + std::to_string(dims) + "d(co, " +
              input_var("W", SOCK_FLOAT, "0.0") + ", " +
              glsl_float(float(dims == 1 ? 0 : tile_axes_all)) + ", wn_val, wn_col);\n";
          const std::string decls_extra = "  float wn_val = 0.0;\n  vec4 wn_col = vec4(0.0);\n";
          emit_out(output_index("Value", SOCK_FLOAT), decls_extra, "  " + call, "wn_val");
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "wn_col");
          break;
        }
        case TEX_NODE_MODERN_WAVE: {
          gpu_material_library_use_function(used_material_libs_, "node_tex_wave");
          const NodeTexWave *tex = static_cast<const NodeTexWave *>(node->storage);
          const std::string call = "node_tex_wave(co, " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Distortion", SOCK_FLOAT, "0.0") + ", " +
              input_var("Detail", SOCK_FLOAT, "2.0") + ", " +
              input_var("Detail Scale", SOCK_FLOAT, "1.0") + ", " +
              input_var("Detail Roughness", SOCK_FLOAT, "0.5") + ", " +
              input_var("Phase Offset", SOCK_FLOAT, "0.0") + ", " +
              glsl_float(float(tex->wave_type)) + ", " +
              glsl_float(float(tex->bands_direction)) + ", " +
              glsl_float(float(tex->rings_direction)) + ", " +
              glsl_float(float(tex->wave_profile)) + ", " +
              glsl_float(float(tile_axes_all)) + ", wv_col, wv_fac);\n";
          const std::string decls_extra = "  vec4 wv_col = vec4(0.0);\n  float wv_fac = 0.0;\n";
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "wv_col");
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "wv_fac");
          break;
        }
        case TEX_NODE_MODERN_GRADIENT: {
          gpu_material_library_use_function(used_material_libs_, "node_tex_gradient");
          const NodeTexGradient *tex = static_cast<const NodeTexGradient *>(node->storage);
          const std::string call = "node_tex_gradient(co, " +
              glsl_float(float(tex->gradient_type)) + ", " +
              glsl_float(float(tile_axes_all)) + ", gr_col, gr_fac);\n";
          const std::string decls_extra = "  vec4 gr_col = vec4(0.0);\n  float gr_fac = 0.0;\n";
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "gr_col");
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "gr_fac");
          break;
        }
        case TEX_NODE_MODERN_MAGIC: {
          gpu_material_library_use_function(used_material_libs_, "node_tex_magic");
          const NodeTexMagic *tex = static_cast<const NodeTexMagic *>(node->storage);
          const std::string call = "node_tex_magic(co, " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Distortion", SOCK_FLOAT, "1.0") + ", " +
              glsl_float(float(tex->depth)) + ", " +
              glsl_float(float(tile_axes_all)) + ", mg_col, mg_fac);\n";
          const std::string decls_extra = "  vec4 mg_col = vec4(0.0);\n  float mg_fac = 0.0;\n";
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "mg_col");
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "mg_fac");
          break;
        }
        case TEX_NODE_MODERN_BRICK: {
          gpu_material_library_use_function(used_material_libs_, "node_tex_brick");
          const NodeTexBrick *tex = static_cast<const NodeTexBrick *>(node->storage);
          const std::string call = "node_tex_brick(co, " +
              input_var("Color1", SOCK_RGBA, "vec4(0.8)") + ", " +
              input_var("Color2", SOCK_RGBA, "vec4(0.2)") + ", " +
              input_var("Mortar", SOCK_RGBA, "vec4(0.0, 0.0, 0.0, 1.0)") + ", " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              input_var("Mortar Size", SOCK_FLOAT, "0.02") + ", " +
              input_var("Mortar Smooth", SOCK_FLOAT, "0.1") + ", " +
              input_var("Bias", SOCK_FLOAT, "0.0") + ", " +
              input_var("Brick Width", SOCK_FLOAT, "0.5") + ", " +
              input_var("Row Height", SOCK_FLOAT, "0.25") + ", " +
              glsl_float(tex->offset) + ", " + glsl_float(float(tex->offset_freq)) + ", " +
              glsl_float(tex->squash) + ", " + glsl_float(float(tex->squash_freq)) + ", " +
              glsl_float(float(tile_axes_all)) + ", bk_col, bk_fac);\n";
          const std::string decls_extra = "  vec4 bk_col = vec4(0.0);\n  float bk_fac = 0.0;\n";
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "bk_col");
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "bk_fac");
          break;
        }
        case TEX_NODE_MODERN_VECTORMATH: {
          static const char *op_names[30] = {
              "vector_math_add", "vector_math_subtract", "vector_math_multiply",
              "vector_math_divide", "vector_math_cross", "vector_math_project",
              "vector_math_reflect", "vector_math_dot", "vector_math_distance",
              "vector_math_length", "vector_math_scale", "vector_math_normalize",
              "vector_math_snap", "vector_math_floor", "vector_math_ceil",
              "vector_math_modulo", "vector_math_fraction", "vector_math_absolute",
              "vector_math_minimum", "vector_math_maximum", "vector_math_wrap",
              "vector_math_sine", "vector_math_cosine", "vector_math_tangent",
              "vector_math_refract", "vector_math_faceforward", "vector_math_multiply_add",
              "vector_math_power", "vector_math_sign", "vector_math_round"};
          const int op = std::clamp(int(node->custom1), 0, 29);
          gpu_material_library_use_function(used_material_libs_, op_names[op]);
          const std::string call = std::string(op_names[op]) + "(" +
              input_var("Vector", SOCK_VECTOR, "vec3(0.0)") + ", " +
              input_var("Vector_001", SOCK_VECTOR, "vec3(0.0)") + ", " +
              input_var("Vector_002", SOCK_VECTOR, "vec3(0.0)") + ", " +
              input_var("Scale", SOCK_FLOAT, "1.0") + ", vm_vec, vm_val);\n";
          const std::string decls_extra = "  vec3 vm_vec = vec3(0.0);\n  float vm_val = 0.0;\n";
          emit_out(output_index("Vector", SOCK_VECTOR), decls_extra, "  " + call, "vm_vec");
          emit_out(output_index("Value", SOCK_FLOAT), decls_extra, "  " + call, "vm_val");
          break;
        }
        case TEX_NODE_MODERN_CHECKER: {
          gpu_material_library_use_function(used_material_libs_, "node_tex_checker");
          const std::string call = "node_tex_checker(co, " +
              input_var("Color1", SOCK_RGBA, "vec4(0.8)") + ", " +
              input_var("Color2", SOCK_RGBA, "vec4(0.2)") + ", " +
              input_var("Scale", SOCK_FLOAT, "5.0") + ", " +
              glsl_float(float(tile_axes_all)) + ", ck_col, ck_fac);\n";
          const std::string decls_extra = "  vec4 ck_col = vec4(0.0);\n  float ck_fac = 0.0;\n";
          emit_out(output_index("Color", SOCK_RGBA), decls_extra, "  " + call, "ck_col");
          emit_out(output_index("Fac", SOCK_FLOAT), decls_extra, "  " + call, "ck_fac");
          break;
        }
        case TEX_NODE_MODERN_MIX: {
          const NodeShaderMix *mix = static_cast<const NodeShaderMix *>(node->storage);
          int data_type = mix != nullptr ? int(mix->data_type) : int(SOCK_FLOAT);
          if (!ELEM(data_type, int(SOCK_FLOAT), int(SOCK_VECTOR), int(SOCK_RGBA))) {
            data_type = int(SOCK_FLOAT);
          }
          const bool clamp_factor = mix == nullptr || mix->clamp_factor != 0;
          if (data_type == int(SOCK_RGBA)) {
            const int blend_type = mix != nullptr ? int(mix->blend_type) : int(MA_RAMP_BLEND);
            const std::string factor = input_var("Factor_Float", SOCK_FLOAT, "1.0");
            const std::string col1 = input_var("A_Color", SOCK_RGBA, "vec4(0.5, 0.5, 0.5, 1.0)");
            const std::string col2 = input_var("B_Color", SOCK_RGBA, "vec4(0.5, 0.5, 0.5, 1.0)");
            const std::string fac = clamp_factor ? "clamp(" + factor + ", 0.0, 1.0)" : factor;
            std::string expr = "bl_ramp_blend(" + std::to_string(blend_type) + ", " + col1 +
                               ", " + fac + ", " + col2 + ")";
            if (mix != nullptr && mix->clamp_result != 0) {
              expr = "clamp(" + expr + ", vec4(0.0), vec4(1.0))";
            }
            const int out_index = output_index("Result_Color", SOCK_RGBA);
            if (out_index >= 0) {
              fn(out_index, "  return " + expr + ";\n");
            }
          }
          else if (data_type == int(SOCK_VECTOR)) {
            const bool non_uniform = mix != nullptr &&
                                     mix->factor_mode != NODE_MIX_MODE_UNIFORM;
            const std::string value1 = input_var("A_Vector", SOCK_VECTOR, "vec3(0.0)");
            const std::string value2 = input_var("B_Vector", SOCK_VECTOR, "vec3(0.0)");
            std::string fac;
            if (non_uniform) {
              const std::string raw = input_var("Factor_Vector", SOCK_VECTOR, "vec3(0.5)");
              fac = clamp_factor ? "clamp(" + raw + ", vec3(0.0), vec3(1.0))" : raw;
            }
            else {
              const std::string raw = input_var("Factor_Float", SOCK_FLOAT, "1.0");
              fac = clamp_factor ? "clamp(" + raw + ", 0.0, 1.0)" : raw;
            }
            const int out_index = output_index("Result_Vector", SOCK_VECTOR);
            if (out_index >= 0) {
              fn(out_index,
                 "  return " + value1 + " + (" + value2 + " - " + value1 + ") * " + fac +
                     ";\n");
            }
          }
          else {
            const std::string value1 = input_var("A_Float", SOCK_FLOAT, "0.0");
            const std::string value2 = input_var("B_Float", SOCK_FLOAT, "0.0");
            const std::string raw = input_var("Factor_Float", SOCK_FLOAT, "1.0");
            const std::string fac = clamp_factor ? "clamp(" + raw + ", 0.0, 1.0)" : raw;
            const int out_index = output_index("Result_Float", SOCK_FLOAT);
            if (out_index >= 0) {
              fn(out_index,
                 "  return " + value1 + " + (" + value2 + " - " + value1 + ") * " + fac +
                     ";\n");
            }
          }
          break;
        }
        case TEX_NODE_MODERN_SWITCH: {
          const NodeSwitch *sw = static_cast<const NodeSwitch *>(node->storage);
          const int data_type = sw != nullptr && ELEM(sw->input_type,
                                                      SOCK_FLOAT,
                                                      SOCK_INT,
                                                      SOCK_BOOLEAN,
                                                      SOCK_VECTOR,
                                                      SOCK_RGBA) ?
                                    int(sw->input_type) :
                                    int(SOCK_FLOAT);
          const char *fallback = data_type == SOCK_RGBA ? "vec4(0.0)" :
                                 data_type == SOCK_VECTOR ? "vec3(0.0)" :
                                                            "0.0";
          const std::string factor = input_var("Factor", SOCK_FLOAT, "0.0");
          const std::string false_value = input_var("False", data_type, fallback);
          const std::string true_value = input_var("True", data_type, fallback);
          if (data_type == SOCK_FLOAT || data_type == SOCK_VECTOR || data_type == SOCK_RGBA) {
            fn(0, "  return mix(" + false_value + ", " + true_value + ", " + factor + ");\n");
          }
          else {
            fn(0,
               "  return (" + factor + " != 0.0 ? " + true_value + " : " + false_value +
                   ");\n");
          }
          break;
        }
        default:
          break;
      }
      return;
    }

    switch (node->type_legacy) {
      case TEX_NODE_CONST_BOOLEAN: {
        const bNodeSocketValueBoolean *value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueBoolean *>(node->outputs.first()->default_value) :
                nullptr;
        const float result = value != nullptr && value->value ? 1.0f : 0.0f;
        fn(0, "  return " + convert_expr(glsl_float(result), VType::Float, cn.outputs[0]) + ";\n");
        break;
      }
      case TEX_NODE_CONST_INT: {
        const bNodeSocketValueInt *value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueInt *>(node->outputs.first()->default_value) :
                nullptr;
        const float result = value != nullptr ? float(value->value) : 0.0f;
        fn(0, "  return " + convert_expr(glsl_float(result), VType::Float, cn.outputs[0]) + ";\n");
        break;
      }
      case TEX_NODE_CONST_VALUE: {
        const bNodeSocketValueFloat *value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueFloat *>(node->outputs.first()->default_value) :
                nullptr;
        const float result = value != nullptr ? value->value : 0.0f;
        fn(0, "  return " + convert_expr(glsl_float(result), VType::Float, cn.outputs[0]) + ";\n");
        break;
      }
      case TEX_NODE_CONST_VECTOR: {
        const bNodeSocketValueVector *value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueVector *>(node->outputs.first()->default_value) :
                nullptr;
        const float x = value != nullptr ? value->value[0] : 0.0f;
        const float y = value != nullptr ? value->value[1] : 0.0f;
        const float z = value != nullptr ? value->value[2] : 0.0f;
        const std::string expr =
            "vec3(" + glsl_float(x) + ", " + glsl_float(y) + ", " + glsl_float(z) + ")";
        fn(0, "  return " + convert_expr(expr, VType::Vector, cn.outputs[0]) + ";\n");
        break;
      }
      case TEX_NODE_CONST_COLOR: {
        const bNodeSocketValueRGBA *value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueRGBA *>(node->outputs.first()->default_value) :
                nullptr;
        const float r = value != nullptr ? value->value[0] : 0.0f;
        const float g = value != nullptr ? value->value[1] : 0.0f;
        const float b = value != nullptr ? value->value[2] : 0.0f;
        const float a = value != nullptr ? value->value[3] : 1.0f;
        const std::string expr = "vec4(" + glsl_float(r) + ", " + glsl_float(g) + ", " +
                                 glsl_float(b) + ", " + glsl_float(a) + ")";
        fn(0, "  return " + convert_expr(expr, VType::Color, cn.outputs[0]) + ";\n");
        break;
      }
      case SH_NODE_VALUE: {
        const bNodeSocketValueFloat *socket_value =
            node->outputs.first() != nullptr ?
                static_cast<const bNodeSocketValueFloat *>(node->outputs.first()->default_value) :
                nullptr;
        const float value = socket_value != nullptr ? socket_value->value : 0.0f;
        fn(0, "  return " + convert_expr(glsl_float(value), VType::Float, cn.outputs[0]) + ";\n");
        break;
      }
      case TEX_NODE_RANDOM_TRANSFORM: {
        if (vars.size() < 9) {
          fn(0, "  return vec3(0.0);\n");
          break;
        }
        const bool rt_has_ext = vars.size() >= 12;
        const std::string rt_pivot = rt_has_ext ? vars[9] : std::string("vec3(0.0)");
        const std::string rt_trans = rt_has_ext ? vars[10] : std::string("vec3(0.0)");
        const std::string rt_rstep_in = rt_has_ext ? vars[11] : std::string("0.0");
        const int rt_custom1 = int(node->custom1);
        const bool rt_per_axis = (rt_custom1 & 1) != 0;
        const bool rt_mirror = (rt_custom1 & 2) != 0;
        const NodeTexBase *base = static_cast<const NodeTexBase *>(node->storage);
        const int tile_flags = base != nullptr ? int(base->tile_flags) : 0;
        /* An unlinked Vector socket samples the implicit procedural coordinate. */
        const std::string coord = cn.inputs[0].is_const ? std::string("co") : vars[0];

        std::string body;
        body += "  vec3 rcoord = " + coord + ";\n";
        if (tile_flags & TEX_TILE_ON) {
          if ((tile_flags & TEX_TILE_X_OFF) == 0) {
            body += "  rcoord.x -= 2.0 * floor((rcoord.x + 1.0) * 0.5);\n";
          }
          if ((tile_flags & TEX_TILE_Y_OFF) == 0) {
            body += "  rcoord.y -= 2.0 * floor((rcoord.y + 1.0) * 0.5);\n";
          }
        }
        body += "  float rtx = max(" + vars[1] + ".x, 1.0);\n";
        body += "  float rty = max(" + vars[1] + ".y, 1.0);\n";
        body += "  float rstepx = 2.0 / rtx;\n";
        body += "  float rstepy = 2.0 / rty;\n";
        body += "  float rcellx = floor((rcoord.x + 1.0) * 0.5 * rtx);\n";
        body += "  float rcelly = floor((rcoord.y + 1.0) * 0.5 * rty);\n";
        body += "  float rcenterx = -1.0 + (rcellx + 0.5) * rstepx;\n";
        body += "  float rcentery = -1.0 + (rcelly + 0.5) * rstepy;\n";
        /* Exact integer hash modulo 2048 = 2^11 (all intermediates below 2^24). Each temporary
         * gets a unique name so the emitted GLSL has no self-referencing declarations. */
        int rt_tmp = 0;
        auto rt_new = [&](const char *prefix) {
          return std::string(prefix) + std::to_string(rt_tmp++);
        };
        auto emit_mod = [&](const std::string &src) -> std::string {
          const std::string dst = rt_new("rm");
          body += "  float " + dst + " = " + src + " - 2048.0 * floor(" + src + " / 2048.0);\n";
          return dst;
        };
        auto emit_mix = [&](const std::string &src) -> std::string {
          const std::string tmp = rt_new("rq");
          const std::string dst = rt_new("rm");
          body += "  float " + tmp + " = " + src + " * " + src + " + 3.0 * " + src +
                  " + 7.0;\n";
          body += "  float " + dst + " = " + tmp + " - 2048.0 * floor(" + tmp + " / 2048.0);\n";
          return dst;
        };
        const std::string rhx = emit_mod("rcellx");
        const std::string rhy = emit_mod("rcelly");
        const std::string rseed_in = rt_new("rs");
        body += "  float " + rseed_in + " = floor(" + vars[2] + ");\n";
        const std::string rhs = emit_mod(rseed_in);
        const std::string rh_t0 = rt_new("rh");
        body += "  float " + rh_t0 + " = " + rhx + " * 1733.0 + 17.0;\n";
        const std::string rh0 = emit_mod(rh_t0);
        const std::string rh_t1 = rt_new("rh");
        body += "  float " + rh_t1 + " = " + rh0 + " + " + rhy + " * 4051.0;\n";
        const std::string rh1 = emit_mod(rh_t1);
        const std::string rh_t2 = rt_new("rh");
        body += "  float " + rh_t2 + " = " + rh1 + " + " + rhs + " * 2137.0;\n";
        const std::string rh2 = emit_mix(emit_mix(emit_mix(emit_mod(rh_t2))));
        auto emit_channel = [&](const float offset) -> std::string {
          const std::string shifted = rt_new("rc");
          body += "  float " + shifted + " = " + rh2 + " + " + glsl_float(offset) + ";\n";
          const std::string mixed = emit_mix(emit_mod(shifted));
          const std::string value = rt_new("rr");
          body += "  float " + value + " = " + mixed + " / 2048.0;\n";
          return value;
        };
        const std::string rr_offx = emit_channel(101.0f);
        const std::string rr_offy = emit_channel(2029.0f);
        const std::string rr_rot = emit_channel(3001.0f);
        const std::string rr_scl = emit_channel(717.0f);
        body += "  float roffx = " + vars[3] + ".x + (" + vars[4] + ".x - " + vars[3] +
                ".x) * " + rr_offx + ";\n";
        body += "  float roffy = " + vars[3] + ".y + (" + vars[4] + ".y - " + vars[3] +
                ".y) * " + rr_offy + ";\n";
        body += "  float rrot = " + vars[5] + " + (" + vars[6] + " - " + vars[5] + ") * " +
                rr_rot + ";\n";
        /* Quantized rotation: round to the nearest multiple of Rotation Step when positive. */
        body += "  float rstep = " + rt_rstep_in + ";\n";
        body += "  if (rstep > 0.0) { rrot = floor(rrot / rstep + 0.5) * rstep; }\n";
        body += "  float rscl = max(" + vars[7] + " + (" + vars[8] + " - " + vars[7] + ") * " +
                rr_scl + ", 1.0e-4);\n";
        body += "  float rsclx = rscl;\n";
        body += "  float rscly = rscl;\n";
        if (rt_per_axis) {
          /* Independent Y scale channel (same seed family, offset 1237, like cell_channel). */
          const std::string rr_scly = emit_channel(1237.0f);
          body += "  rscly = max(" + vars[7] + " + (" + vars[8] + " - " + vars[7] + ") * " +
                  rr_scly + ", 1.0e-4);\n";
        }
        body += "  float rdx = rcoord.x - rcenterx - roffx - " + rt_trans + ".x - " + rt_pivot +
                ".x;\n";
        body += "  float rdy = rcoord.y - rcentery - roffy - " + rt_trans + ".y - " + rt_pivot +
                ".y;\n";
        if (rt_mirror) {
          /* Mirror sign is 1 - 2 * floor(channel * 2): +1 below 0.5, -1 at or above 0.5. */
          const std::string rr_mirx = emit_channel(1601.0f);
          const std::string rr_miry = emit_channel(1907.0f);
          body += "  rdx *= 1.0 - 2.0 * floor(" + rr_mirx + " * 2.0);\n";
          body += "  rdy *= 1.0 - 2.0 * floor(" + rr_miry + " * 2.0);\n";
        }
        body += "  float rcos = cos(rrot);\n";
        body += "  float rsin = sin(rrot);\n";
        body += "  float rlx = rcos * rdx + rsin * rdy;\n";
        body += "  float rly = -rsin * rdx + rcos * rdy;\n";
        body += "  return vec3(rlx / rsclx + " + rt_pivot + ".x, rly / rscly + " + rt_pivot +
                ".y, rcoord.z);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_PATTERN: {
        if (vars.size() < 6) {
          fn(0, "  return 0.0;\n");
          break;
        }
        const int kind = std::clamp(int(node->custom1), 0, int(TEX_PATTERN_MAX) - 1);
        /* An unlinked Vector socket samples the implicit procedural coordinate. */
        const std::string coord = cn.inputs[0].is_const ? std::string("co") : vars[0];

        std::string body;
        body += "  float ptx = " + coord + ".x;\n";
        body += "  float pty = " + coord + ".y;\n";
        if (kind == TEX_PATTERN_CHECKER) {
          body += "  float ptnx = 2.0 * clamp(floor(" + vars[1] +
                  " * 0.5 + 0.5), 1.0, 32.0);\n";
          body += "  float ptny = 2.0 * clamp(floor(" + vars[2] +
                  " * 0.5 + 0.5), 1.0, 32.0);\n";
        }
        else if (kind == TEX_PATTERN_BRICKS) {
          body += "  float ptnx = clamp(floor(" + vars[1] + " + 0.5), 1.0, 64.0);\n";
          body += "  float ptny = 2.0 * clamp(floor(" + vars[2] +
                  " * 0.5 + 0.5), 1.0, 32.0);\n";
        }
        else {
          body += "  float ptnx = clamp(floor(" + vars[1] + " + 0.5), 1.0, 64.0);\n";
          body += "  float ptny = clamp(floor(" + vars[2] + " + 0.5), 1.0, 64.0);\n";
        }
        body += "  float ptqx = ptx * 0.5 * ptnx;\n";
        body += "  float ptqy = pty * 0.5 * ptny;\n";
        body += "  float ptsoft = " + vars[5] + ";\n";

        if (kind >= TEX_PATTERN_STRIPES) {
          auto pv = [&](const int k, const char *fallback) -> std::string {
            return (k >= 0 && k < int(vars.size()) && !vars[k].empty()) ? vars[k] :
                                                                          std::string(fallback);
          };
          const std::string phase = pv(6, "0.0");
          const std::string orientation = pv(7, "0.0");
          const std::string contrast = pv(8, "0.5");
          const std::string width_expr = "clamp(" + vars[4] + ", 0.0, 1.0)";
          const std::string soft_expr = "ptsoft";
          body += "  float ptph = " + phase + ";\n";
          body += "  float ptturn = floor(" + orientation + " * (1.0 / 90.0) + 0.5);\n";
          body += "  float ptq = ptturn - 4.0 * floor(ptturn * 0.25);\n";
          body += "  float ptax;\n  float ptay;\n";
          body += "  if (ptq < 0.5) { ptax = ptqx; ptay = ptqy; }\n";
          body += "  else if (ptq < 1.5) { ptax = ptqy; ptay = -ptqx; }\n";
          body += "  else if (ptq < 2.5) { ptax = -ptqx; ptay = -ptqy; }\n";
          body += "  else { ptax = -ptqy; ptay = ptqx; }\n";
          body += "  ptax += ptph;\n";
          body += "  float pthalf = 0.5 * " + width_expr + ";\n";
          body += "  float ptfx = ptax - floor(ptax);\n";
          body += "  float ptfy = ptay - floor(ptay);\n";
          body += "  float ptux = ptfx - 0.5;\n";
          body += "  float ptuy = ptfy - 0.5;\n";
          body += "  float ptv = 0.0;\n";
          if (kind == TEX_PATTERN_MOTIF) {
            const int raw_motif = int(node->custom2);
            const int motif = (raw_motif == int(TEX_SHAPE_CIRCLE) ||
                               raw_motif == int(TEX_SHAPE_DIAMOND) ||
                               raw_motif == int(TEX_SHAPE_HEXAGON) ||
                               raw_motif == int(TEX_SHAPE_STAR) ||
                               raw_motif == int(TEX_SHAPE_CROSS) ||
                               raw_motif == int(TEX_SHAPE_RING) ||
                               raw_motif == int(TEX_SHAPE_CRESCENT) ||
                               raw_motif == int(TEX_SHAPE_ARROW)) ?
                                  raw_motif :
                                  int(TEX_SHAPE_STAR);
            body += "  BlShapeParams ptsp;\n";
            body += "  ptsp.shape = " + std::to_string(motif) + ";\n";
            body += "  ptsp.tile_flags = 0;\n";
            body += "  ptsp.position = vec2(0.0, 0.0);\n";
            body += "  float ptsz = max(pthalf, 0.05);\n";
            body += "  ptsp.size = vec2(ptsz, ptsz);\n";
            body += "  ptsp.rotation = 0.0;\n";
            body += "  ptsp.softness = " + soft_expr + ";\n";
            body += "  ptsp.sides = 6.0;\n";
            body += "  ptsp.points = 5.0;\n";
            body += "  ptsp.inner_radius = 0.5;\n";
            body += "  ptsp.outer_radius = 1.0;\n";
            body += "  ptsp.roundness = 0.0;\n";
            body += "  ptsp.corner_radius = 0.25;\n";
            body += "  ptsp.thickness = 0.25;\n";
            body += "  ptsp.start_angle = 0.0;\n";
            body += "  ptsp.sweep_angle = 3.141592653589793;\n";
            body += "  ptsp.offset = 0.0;\n";
            body += "  ptsp.falloff = 1.0;\n";
            body += "  ptsp.profile_height = 1.0;\n";
            body += "  ptsp.sharpness = 2.0;\n";
            body += "  ptsp.sigma = 0.25;\n";
            body += "  ptsp.intensity = 1.0;\n";
            body += "  ptsp.phase = 0.0;\n";
            body += "  ptsp.repetitions = 4.0;\n";
            body += "  ptsp.frequency = 2.0;\n";
            body += "  ptsp.amplitude = 0.25;\n";
            body += "  ptsp.contrast = 0.5;\n";
            body += "  ptsp.distribution = 0.5;\n";
            body += "  ptsp.exponent = 2.0;\n";
            body += "  ptsp.bevel_width = 0.15;\n";
            body += "  ptsp.bevel_profile = 0.5;\n";
            body += "  ptsp.head_width = 0.6;\n";
            body += "  ptsp.head_length = 0.4;\n";
            body += "  ptsp.shaft_width = 0.3;\n";
            body += "  ptv = bl_shape_eval(vec2(ptux, ptuy), ptsp).x;\n";
          }
          else {
            body += "  float ptd = 0.0;\n";
            switch (kind) {
              case TEX_PATTERN_STRIPES:
                body += "  ptd = max(pthalf - abs(ptux), 0.35 * pthalf - (0.5 - abs(ptux)));\n";
                break;
              case TEX_PATTERN_WAVES:
                body += "  float pty0 = 0.25 * sin(6.28318530717958647692 * ptfx);\n";
                body += "  ptd = pthalf - abs(ptuy - pty0);\n";
                break;
              case TEX_PATTERN_ZIGZAG:
                body += "  float ptz0 = 0.25 * (2.0 * abs(2.0 * ptfx - 1.0) - 1.0);\n";
                body += "  ptd = pthalf - abs(ptuy - ptz0);\n";
                break;
              case TEX_PATTERN_RETICLE:
                body += "  float ptfw = 0.25 * pthalf;\n";
                body += "  float ptfx2 = ptfw - (0.5 - abs(ptux));\n";
                body += "  float ptfy2 = ptfw - (0.5 - abs(ptuy));\n";
                body += "  float ptarm = 0.35 * pthalf;\n";
                body += "  float ptch = min(ptarm - abs(ptux), 0.25 - abs(ptuy));\n";
                body += "  float ptcv = min(0.25 - abs(ptux), ptarm - abs(ptuy));\n";
                body += "  ptd = max(max(ptfx2, ptfy2), max(ptch, ptcv));\n";
                break;
              case TEX_PATTERN_TRI_GRID:
                body += "  float ptdg2 = max(pthalf - abs(ptux), pthalf - abs(ptuy));\n";
                body += "  float ptdsum = ptax + ptay;\n";
                body += "  float ptdfs = ptdsum - floor(ptdsum);\n";
                body += "  float ptdd = pthalf - min(ptdfs, 1.0 - ptdfs);\n";
                body += "  ptd = max(ptdg2, ptdd);\n";
                break;
              default:
                break;
            }
            body += "  if (ptsoft <= " + glsl_float(1.0e-6f) +
                    ") { ptv = ptd > 0.0 ? 1.0 : 0.0; }\n";
            body += "  else {\n";
            body += "    float ptt = clamp(0.5 + ptd / ptsoft, 0.0, 1.0);\n";
            body += "    ptv = ptt * ptt * (3.0 - 2.0 * ptt);\n";
            body += "  }\n";
          }
          body += "  float ptcontrast = exp2((clamp(" + contrast +
                  ", 0.0, 1.0) - 0.5) * 4.0);\n";
          body += "  return clamp(0.5 + (ptv - 0.5) * ptcontrast, 0.0, 1.0);\n";
          fn(0, body);
          break;
        }

        if (kind == TEX_PATTERN_CHECKER) {
          body += "  float ptcx = floor(ptqx);\n";
          body += "  float ptcy = floor(ptqy);\n";
          body += "  float ptpx = ptcx - 2.0 * floor(ptcx * 0.5);\n";
          body += "  float ptpy = ptcy - 2.0 * floor(ptcy * 0.5);\n";
          body += "  float ptux = (ptqx - ptcx) - 0.5;\n";
          body += "  float ptuy = (ptqy - ptcy) - 0.5;\n";
          body += "  float ptedge = 0.5 - max(abs(ptux), abs(ptuy));\n";
          body += "  float ptodd = abs(ptpx - ptpy) > 0.5 ? 1.0 : 0.0;\n";
          body += "  if (ptsoft <= " + glsl_float(1.0e-6f) + ") { return ptodd; }\n";
          body += "  float ptt = clamp(ptedge / ptsoft, 0.0, 1.0);\n";
          body += "  float pts = ptt * ptt * (3.0 - 2.0 * ptt);\n";
          body += "  return 0.5 + (ptodd - 0.5) * pts;\n";
          fn(0, body);
          break;
        }

        if (kind == TEX_PATTERN_BRICKS) {
          body += "  float ptrow = floor(ptqy);\n";
          body += "  float ptpar = ptrow - 2.0 * floor(ptrow * 0.5);\n";
          body += "  float ptsx = ptqx - ptpar * (" + vars[3] + ");\n";
          body += "  float ptfx = ptsx - floor(ptsx);\n";
        }
        else {
          body += "  float ptfx = ptqx - floor(ptqx);\n";
        }
        body += "  float ptfy = ptqy - floor(ptqy);\n";
        body += "  float ptux = ptfx - 0.5;\n";
        body += "  float ptuy = ptfy - 0.5;\n";
        body += "  float pthalf = 0.5 * clamp(" + vars[4] + ", 0.0, 1.0);\n";
        body += "  float ptd = 0.0;\n";
        switch (kind) {
          case TEX_PATTERN_BRICKS:
            body += "  ptd = min(pthalf - abs(ptux), pthalf - abs(ptuy));\n";
            break;
          case TEX_PATTERN_DIAMOND:
            body += "  ptd = pthalf - (abs(ptux) + abs(ptuy));\n";
            break;
          case TEX_PATTERN_LINES_H:
            body += "  ptd = pthalf - abs(ptuy);\n";
            break;
          case TEX_PATTERN_LINES_V:
            body += "  ptd = pthalf - abs(ptux);\n";
            break;
          case TEX_PATTERN_GRID:
            body += "  ptd = max(pthalf - abs(ptux), pthalf - abs(ptuy));\n";
            break;
          case TEX_PATTERN_DOTS:
            body += "  ptd = pthalf - sqrt(ptux * ptux + ptuy * ptuy);\n";
            break;
          case TEX_PATTERN_DIAGONAL:
            body += "  float ptsdiag = ptqx + ptqy;\n";
            body += "  float ptdf = ptsdiag - floor(ptsdiag);\n";
            body += "  ptd = pthalf - abs(ptdf - 0.5);\n";
            break;
          default:
            break;
        }
        body += "  if (ptsoft <= " + glsl_float(1.0e-6f) +
                ") { return ptd > 0.0 ? 1.0 : 0.0; }\n";
        body += "  float ptt = clamp(0.5 + ptd / ptsoft, 0.0, 1.0);\n";
        body += "  return ptt * ptt * (3.0 - 2.0 * ptt);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_SHAPE: {
        if (out_count <= 0) {
          break;
        }
        const NodeTexBase *shape_base = static_cast<const NodeTexBase *>(node->storage);
        const int shape_tile = shape_base != nullptr ? int(shape_base->tile_flags) : 0;
        const bool shape_invert = shape_base != nullptr && shape_base->invert != 0;
        const int shape_id = std::clamp(int(node->custom1), int(TEX_SHAPE_CIRCLE), int(TEX_SHAPE_MAX) - 1);
        const std::string shape_coord = cn.inputs[0].is_const ? std::string("co") : vars[0];
        auto shape_v = [&](const int k) -> std::string {
          return (k >= 0 && k < int(vars.size()) && !vars[k].empty()) ? vars[k] : std::string("0.0");
        };
        auto shape_vec = [&](const int k) -> std::string {
          if (k >= 0 && k < int(vars.size()) && !vars[k].empty()) {
            return vars[k];
          }
          return std::string("vec3(0.0)");
        };
        std::string shape_pre;
        shape_pre += "  BlShapeParams sp;\n";
        shape_pre += "  sp.shape = " + std::to_string(shape_id) + ";\n";
        shape_pre += "  sp.tile_flags = " + std::to_string(shape_tile) + ";\n";
        shape_pre += "  sp.position = vec2((" + shape_vec(1) + ").x, (" + shape_vec(1) + ").y);\n";
        shape_pre += "  sp.size = vec2((" + shape_vec(2) + ").x, (" + shape_vec(2) + ").y);\n";
        shape_pre += "  sp.rotation = " + shape_v(3) + ";\n";
        shape_pre += "  sp.softness = " + shape_v(4) + ";\n";
        shape_pre += "  sp.sides = " + shape_v(5) + ";\n";
        shape_pre += "  sp.points = " + shape_v(6) + ";\n";
        shape_pre += "  sp.inner_radius = " + shape_v(7) + ";\n";
        shape_pre += "  sp.outer_radius = " + shape_v(8) + ";\n";
        shape_pre += "  sp.roundness = " + shape_v(9) + ";\n";
        shape_pre += "  sp.corner_radius = " + shape_v(10) + ";\n";
        shape_pre += "  sp.thickness = " + shape_v(11) + ";\n";
        shape_pre += "  sp.start_angle = " + shape_v(12) + ";\n";
        shape_pre += "  sp.sweep_angle = " + shape_v(13) + ";\n";
        shape_pre += "  sp.offset = " + shape_v(14) + ";\n";
        shape_pre += "  sp.falloff = " + shape_v(15) + ";\n";
        shape_pre += "  sp.profile_height = " + shape_v(16) + ";\n";
        shape_pre += "  sp.sharpness = " + shape_v(17) + ";\n";
        shape_pre += "  sp.sigma = " + shape_v(18) + ";\n";
        shape_pre += "  sp.intensity = " + shape_v(19) + ";\n";
        shape_pre += "  sp.phase = " + shape_v(20) + ";\n";
        shape_pre += "  sp.repetitions = " + shape_v(21) + ";\n";
        shape_pre += "  sp.frequency = " + shape_v(22) + ";\n";
        shape_pre += "  sp.amplitude = " + shape_v(23) + ";\n";
        shape_pre += "  sp.contrast = " + shape_v(24) + ";\n";
        shape_pre += "  sp.distribution = " + shape_v(25) + ";\n";
        shape_pre += "  sp.exponent = " + shape_v(26) + ";\n";
        shape_pre += "  sp.bevel_width = " + shape_v(27) + ";\n";
        shape_pre += "  sp.bevel_profile = " + shape_v(28) + ";\n";
        shape_pre += "  sp.head_width = " + shape_v(29) + ";\n";
        shape_pre += "  sp.head_length = " + shape_v(30) + ";\n";
        shape_pre += "  sp.shaft_width = " + shape_v(31) + ";\n";
        shape_pre += "  vec2 scol = vec2((" + shape_coord + ").x, (" + shape_coord + ").y);\n";
        for (int o = 0; o < out_count && o < 4; o++) {
          std::string body = shape_pre;
          if (o == 0) {
            body += shape_invert ? "  return 1.0 - bl_shape_eval(scol, sp).x;\n" :
                                   "  return bl_shape_eval(scol, sp).x;\n";
          }
          else if (o == 1) {
            body += shape_invert ? "  return -bl_shape_eval(scol, sp).y;\n" :
                                   "  return bl_shape_eval(scol, sp).y;\n";
          }
          else if (o == 2) {
            body += "  return bl_shape_eval(scol, sp).z;\n";
          }
          else {
            body += "  vec2 slu = bl_shape_local(scol, sp);\n  return vec3(slu.x, slu.y, 0.0);\n";
          }
          fn(o, body);
        }
        break;
      }
      case TEX_NODE_POLYGON: {
        if (vars.size() < 4 || out_count < 2) {
          if (out_count > 0) {
            fn(0, "  return 0.0;\n");
          }
          if (out_count > 1) {
            fn(1, "  return 0.0;\n");
          }
          break;
        }
        const texture_polygon::PolygonConstants pc =
            texture_polygon::polygon_constants(int(node->custom2));
        const int tiling = texture_polygon::clamp_tiling(int(node->custom1));
        const NodeTexBase *polygon_base = static_cast<const NodeTexBase *>(node->storage);
        const bool polygon_invert = polygon_base != nullptr && polygon_base->invert != 0;
        const std::string tiling_text = glsl_float(float(tiling));

        std::string setup;
        setup += "  float ptx = (co.x + 1.0) * 0.5 * " + tiling_text + ";\n";
        setup += "  ptx = 2.0 * (ptx - floor(ptx)) - 1.0;\n";
        setup += "  float pty = (co.y + 1.0) * 0.5 * " + tiling_text + ";\n";
        setup += "  pty = 2.0 * (pty - floor(pty)) - 1.0;\n";
        setup += "  vec2 pp = vec2(ptx, pty);\n";
        const std::string cos_half = glsl_float(pc.cos_half);
        const std::string sin_half = glsl_float(pc.sin_half);
        setup += "  float pr = clamp(abs(" + vars[0] + "), 0.0, 1.0);\n";
        setup += "  float pcorner = clamp(" + vars[2] + ", 0.0, pr * " + cos_half + ");\n";
        setup += "  float pinner = max(pr - pcorner / " + cos_half + ", 0.0);\n";
        setup += "  float pangle = atan(pp.y, pp.x) - (" + vars[1] + " + " +
                 glsl_float(pc.rotation_offset) + ");\n";
        setup += "  float pm = pangle - " + glsl_float(pc.sector) + " * floor(pangle / " +
                 glsl_float(pc.sector) + ");\n";
        setup += "  pm = min(pm, " + glsl_float(pc.sector) + " - pm);\n";
        setup += "  float prho = length(pp);\n";
        setup += "  vec2 pq = vec2(cos(pm), sin(pm)) * prho;\n";
        setup += "  float pdline = dot(pq, vec2(" + cos_half + ", " + sin_half + ")) - pinner * " +
                 cos_half + ";\n";
        setup += "  float pproj = dot(pq, vec2(" + glsl_float(-pc.sin_half) + ", " + cos_half +
                 "));\n";
        setup += "  float pu = clamp(pproj, -pinner * " + sin_half + ", 0.0);\n";
        setup += "  vec2 pdv = pdline * vec2(" + cos_half + ", " + sin_half + ") + (pproj - pu) * vec2(" +
                 glsl_float(-pc.sin_half) + ", " + cos_half + ");\n";
        setup += "  float pinner_d = length(pdv);\n";
        setup += "  float sdf = (pdline < 0.0 ? -pinner_d : pinner_d) - pcorner;\n";
        if (polygon_invert) {
          /* Invert swaps inside and outside: complement the mask through the negated field. */
          setup += "  sdf = -sdf;\n";
        }

        std::string mask_body = setup;
        mask_body += "  float soft = " + vars[3] + ";\n";
        mask_body += "  if (soft <= " + glsl_float(1.0e-6f) +
                     ") { return sdf <= 0.0 ? 1.0 : 0.0; }\n";
        mask_body += "  float t = clamp(0.5 - sdf / soft, 0.0, 1.0);\n";
        mask_body += "  return t * t * (3.0 - 2.0 * t);\n";
        fn(0, mask_body);
        fn(1, setup + "  return sdf;\n");
        break;
      }
      case TEX_NODE_TEXTURE_RESOLUTION: {
        const int res_w = std::max(prog_.pass_contract_width_, 1);
        const int res_h = std::max(prog_.pass_contract_height_, 1);
        const float pixel_size = 1.0f / float(std::min(res_w, res_h));
        fn(0, "  return " + convert_expr(glsl_float(float(res_w)), VType::Float, cn.outputs[0]) + ";\n");
        fn(1, "  return " + convert_expr(glsl_float(float(res_h)), VType::Float, cn.outputs[1]) + ";\n");
        fn(2, "  return " +
                  convert_expr(glsl_float(pixel_size), VType::Float, cn.outputs[2]) + ";\n");
        break;
      }
      case TEX_NODE_COORD: {
        fn(0, "  return co;\n");
        break;
      }
      case TEX_NODE_UVMAP: {
        fn(0, "  return vec3((co.x + 1.0) * 0.5, (co.y + 1.0) * 0.5, 0.0);\n");
        break;
      }
      case TEX_NODE_CHECKER: {
        fn(0,
           "  float sz = " + vars[2] + ";\n"
           "  int xi = int(abs(floor(0.00001 + co.x / sz)));\n"
           "  int yi = int(abs(floor(0.00001 + co.y / sz)));\n"
           "  int zi = int(abs(floor(0.00001 + co.z / sz)));\n"
           "  if ((xi % 2 == yi % 2 ? 1 : 0) == (zi % 2)) { return " + vars[0] + "; }\n"
           "  return " + vars[1] + ";\n");
        break;
      }
      case TEX_NODE_MATH: {
        fn(0, math_body(node, vars));
        break;
      }
      case TEX_NODE_COMBINE_COLOR: {
        std::string body;
        body += "  float r = " + vars[0] + ";\n";
        body += "  float g = " + vars[1] + ";\n";
        body += "  float b = " + vars[2] + ";\n";
        body += "  float a = " + vars[3] + ";\n";
        if (node->custom1 == NODE_COMBSEP_COLOR_HSV) {
          body += "  vec3 rgb = bl_hsv_to_rgb(r, g, b);\n";
          body += "  return vec4(rgb, a);\n";
        }
        else if (node->custom1 == NODE_COMBSEP_COLOR_HSL) {
          body += "  vec3 rgb = bl_hsl_to_rgb(r, g, b);\n";
          body += "  return vec4(rgb, a);\n";
        }
        else {
          body += "  return vec4(r, g, b, a);\n";
        }
        fn(0, body);
        break;
      }
      case TEX_NODE_SEPARATE_COLOR: {
        for (int o = 0; o < out_count && o < 4; o++) {
          std::string body;
          body += "  vec4 c = " + vars[0] + ";\n";
          if (node->custom1 == NODE_COMBSEP_COLOR_HSV) {
            body += "  c.rgb = bl_rgb_to_hsv(c.r, c.g, c.b);\n";
          }
          else if (node->custom1 == NODE_COMBSEP_COLOR_HSL) {
            body += "  c.rgb = bl_rgb_to_hsl(c.r, c.g, c.b);\n";
          }
          const char *comp = o == 0 ? "r" : o == 1 ? "g" : o == 2 ? "b" : "a";
          body += std::string("  return c.") + comp + ";\n";
          fn(o, body);
        }
        break;
      }
      case TEX_NODE_RGBTOBW: {
        fn(0, "  return dot(" + vars[0] + ".rgb, bl_luminance());\n");
        break;
      }
      case TEX_NODE_HUE_SAT: {
        std::string body;
        body += "  float hue = " + vars[0] + ";\n";
        body += "  float sat = " + vars[1] + ";\n";
        body += "  float val = " + vars[2] + ";\n";
        body += "  float fac = " + vars[3] + ";\n";
        body += "  vec4 col = " + vars[4] + ";\n";
        body += "  hue += 0.5;\n";
        body += "  vec4 outcol = col;\n";
        body += "  if (fac != 0.0 && (hue != 0.5 || sat != 1.0 || val != 1.0)) {\n";
        body += "    vec3 hsv = bl_rgb_to_hsv(col.r, col.g, col.b);\n";
        body += "    hsv.x += (hue - 0.5);\n";
        body += "    if (hsv.x > 1.0) { hsv.x -= 1.0; } else if (hsv.x < 0.0) { hsv.x += 1.0; }\n";
        body += "    hsv.y *= sat;\n";
        body += "    if (hsv.y > 1.0) { hsv.y = 1.0; } else if (hsv.y < 0.0) { hsv.y = 0.0; }\n";
        body += "    hsv.z *= val;\n";
        body += "    if (hsv.z > 1.0) { hsv.z = 1.0; } else if (hsv.z < 0.0) { hsv.z = 0.0; }\n";
        body += "    vec3 rgb = bl_hsv_to_rgb(hsv.x, hsv.y, hsv.z);\n";
        body += "    float mfac = 1.0 - fac;\n";
        body += "    outcol = vec4(mfac * col.r + fac * rgb.r, mfac * col.g + fac * rgb.g, mfac * "
                "col.b + fac * rgb.b, col.a);\n";
        body += "  }\n";
        body += "  outcol.a = col.a;\n";
        body += "  return outcol;\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_INVERT: {
        fn(0,
           "  vec4 c = " + vars[0] + ";\n"
           "  c.r = 1.0 - c.r;\n"
           "  c.g = 1.0 - c.g;\n"
           "  c.b = 1.0 - c.b;\n"
           "  return c;\n");
        break;
      }
      case TEX_NODE_SCALE: {
        std::string d;
        std::vector<std::string> v;
        emit_inputs(cn, "co", d, v, 0);
        d += "  vec3 nco = (co - " + v[2] + ") * " + v[1] + " + " + v[2] + ";\n";
        if (node->custom2 == 1) {
          /* Repeat X/Y: wrap into the base tile of this route (compute/Viewer [-1,1),
           * material [0,1)); GLSL mod() is floor-based, so negatives wrap correctly. */
          const float lo = material_mode() ? 0.0f : -1.0f;
          const float period = material_mode() ? 1.0f : 2.0f;
          d += "  nco.xy = vec2(" + glsl_float(lo) + ") + mod(nco.xy - vec2(" +
               glsl_float(lo) + "), vec2(" + glsl_float(period) + "));\n";
        }
        std::string col;
        if ((node->custom2 & 2) != 0) {
          const float lo = material_mode() ? 0.0f : -1.0f;
          d += "  bool nt_inside = nco.x >= " + glsl_float(lo) + " && nco.x < " + glsl_float(1.0f) + " && nco.y >= " + glsl_float(lo) + " && nco.y < " + glsl_float(1.0f) + ";\n";
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
          d += "  if (!nt_inside) { " + col + " = vec4(0.0); }\n";
        }
        else {
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
        }
        out += begin_fn(0);
        out += d;
        out += "  return " + col + ";\n";
        out += "}\n\n";
        break;
      }
      case TEX_NODE_TRANSLATE: {
        std::string d;
        std::vector<std::string> v;
        emit_inputs(cn, "co", d, v, 0);
        const auto factor = texture_translate_factor(*node);
        d += "  vec3 delta = " + v[1] + " * vec3(" + glsl_float(factor[0]) + ", " +
             glsl_float(factor[1]) + ", 1.0);\n";
        if (node->custom2 & 1) {
          d += "  delta = " + v[2] + " - delta;\n";
        }
        d += "  vec3 nco = co + delta;\n";
        std::string col;
        if ((node->custom2 & 2) != 0) {
          /* No Tiling: outside the base tile (material [0, 1), compute/Viewer
           * [-1, 1)) return transparent black instead of a repeated copy. */
          const float lo = material_mode() ? 0.0f : -1.0f;
          const float hi = material_mode() ? 1.0f : 1.0f;
          d += "  bool nt_inside = nco.x >= " + glsl_float(lo) + " && nco.x < " +
               glsl_float(hi) + " && nco.y >= " + glsl_float(lo) + " && nco.y < " +
               glsl_float(hi) + ";\n";
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
          d += "  if (!nt_inside) { " + col + " = vec4(0.0); }\n";
        }
        else {
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
        }
        out += begin_fn(0);
        out += d;
        out += "  return " + col + ";\n";
        out += "}\n\n";
        break;
      }
      case TEX_NODE_ROTATE: {
        std::string d;
        std::vector<std::string> v;
        emit_inputs(cn, "co", d, v, 0);
        d += "  float a = " + v[1] + ";\n";
        d += "  vec3 ax = " + v[2] + ";\n";
        d += "  float c_a = cos(a * 6.28318530717958647692);\n";
        d += "  float s_a = sin(a * 6.28318530717958647692);\n";
        d += "  vec3 centered = co - " + v[3] + ";\n";
        d += "  vec3 perp = centered * c_a;\n";
        d += "  vec3 para = ax * (dot(centered, ax) * (1.0 - c_a));\n";
        d += "  vec3 cp = cross(ax, centered) * s_a;\n";
        d += "  vec3 nco = para + perp + cp + " + v[3] + ";\n";
        std::string col;
        if ((node->custom2 & 1) != 0) {
          const float lo = material_mode() ? 0.0f : -1.0f;
          d += "  bool nt_inside = nco.x >= " + glsl_float(lo) + " && nco.x < " + glsl_float(1.0f) + " && nco.y >= " + glsl_float(lo) + " && nco.y < " + glsl_float(1.0f) + ";\n";
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
          d += "  if (!nt_inside) { " + col + " = vec4(0.0); }\n";
        }
        else {
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
        }
        out += begin_fn(0);
        out += d;
        out += "  return " + col + ";\n";
        out += "}\n\n";
        break;
      }
      case TEX_NODE_AT: {
        std::string d;
        std::vector<std::string> v;
        emit_inputs(cn, "co", d, v, 0);
        d += "  vec3 nco = " + v[1] + ";\n";
        std::string col;
        if ((node->custom2 & 1) != 0) {
          const float lo = material_mode() ? 0.0f : -1.0f;
          d += "  bool nt_inside = nco.x >= " + glsl_float(lo) + " && nco.x < " + glsl_float(1.0f) + " && nco.y >= " + glsl_float(lo) + " && nco.y < " + glsl_float(1.0f) + ";\n";
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
          d += "  if (!nt_inside) { " + col + " = vec4(0.0); }\n";
        }
        else {
          col = read_input(cn.inputs[0], VType::Color, "nco", "i0", d);
        }
        out += begin_fn(0);
        out += d;
        out += "  return " + col + ";\n";
        out += "}\n\n";
        break;
      }
      case TEX_NODE_PATTERN_MAKER: {
        std::string d;
        std::vector<std::string> v;
        emit_inputs(cn, "co", d, v, 0);
        const int mode = std::clamp(int(node->custom1), 0, int(TEX_PATTERN_MAKER_MAX) - 1);
        const std::string coord = cn.inputs[1].is_const ? std::string("co") : v[1];
        const bool even_x = mode == TEX_PATTERN_MAKER_MIRROR_X ||
                            mode == TEX_PATTERN_MAKER_CHECKER_MIRROR ||
                            mode == TEX_PATTERN_MAKER_CHECKER_SWAP;
        const bool even_y = mode == TEX_PATTERN_MAKER_MIRROR_Y ||
                            mode == TEX_PATTERN_MAKER_CHECKER_MIRROR ||
                            mode == TEX_PATTERN_MAKER_CHECKER_SWAP;
        d += "  float pm_rx = clamp(" + v[2] + ", 1.0, 64.0);\n";
        d += "  float pm_ry = clamp(" + v[3] + ", 1.0, 64.0);\n";
        d += std::string("  float pm_nx = ") +
             (even_x ? "2.0 * clamp(floor(pm_rx * 0.5 + 0.5), 1.0, 32.0)" :
                       "clamp(floor(pm_rx + 0.5), 1.0, 64.0)") +
             ";\n";
        d += std::string("  float pm_ny = ") +
             (even_y ? "2.0 * clamp(floor(pm_ry * 0.5 + 0.5), 1.0, 32.0)" :
                       "clamp(floor(pm_ry + 0.5), 1.0, 64.0)") +
             ";\n";
        d += "  vec3 pm_co = " + coord + ";\n";
        d += "  float pm_qy = pm_co.y * 0.5 * pm_ny;\n";
        d += "  float pm_row = floor(pm_qy);\n";
        d += "  float pm_rowp = pm_row - 2.0 * floor(pm_row * 0.5);\n";
        d += "  float pm_qx = pm_co.x * 0.5 * pm_nx - pm_rowp * clamp(" + v[4] +
             ", -1.0, 1.0);\n";
        d += "  float pm_cx = floor(pm_qx);\n";
        d += "  float pm_cy = pm_row;\n";
        d += "  float pm_fx = pm_qx - pm_cx;\n";
        d += "  float pm_fy = pm_qy - pm_cy;\n";
        d += "  float pm_px = pm_cx - 2.0 * floor(pm_cx * 0.5);\n";
        d += "  float pm_chk = (pm_cx + pm_cy) - 2.0 * floor((pm_cx + pm_cy) * 0.5);\n";
        d += "  float pm_sx = pm_fx;\n";
        d += "  float pm_sy = pm_fy;\n";
        if (mode == TEX_PATTERN_MAKER_MIRROR_X) {
          d += "  if (pm_px > 0.5) { pm_sx = 1.0 - pm_fx; }\n";
        }
        else if (mode == TEX_PATTERN_MAKER_MIRROR_Y) {
          d += "  if (pm_rowp > 0.5) { pm_sy = 1.0 - pm_fy; }\n";
        }
        else if (mode == TEX_PATTERN_MAKER_CHECKER_MIRROR) {
          d += "  if (pm_chk > 0.5) { pm_sx = 1.0 - pm_fx; pm_sy = 1.0 - pm_fy; }\n";
        }
        d += "  float pm_margin = clamp(" + v[10] + ", 0.0, 0.49);\n";
        d += "  float pm_cov = (pm_fx >= pm_margin && pm_fx <= 1.0 - pm_margin && "
             "pm_fy >= pm_margin && pm_fy <= 1.0 - pm_margin) ? 1.0 : 0.0;\n";
        const std::string swapped =
            mode == TEX_PATTERN_MAKER_CHECKER_SWAP ? "pm_chk > 0.5" : "false";
        d += "  float pm_swap = (" + swapped + ") ? 1.0 : 0.0;\n";
        d += "  float pm_bgflag = (pm_cov < 0.5 || pm_swap > 0.5) ? 1.0 : 0.0;\n";
        d += "  vec4 pm_bg = " + v[11] + ";\n";
        d += "  float pm_scale = 1.0 - 2.0 * pm_margin;\n";
        d += "  float pm_base_x = (pm_sx - 0.5) * 2.0 * pm_scale;\n";
        d += "  float pm_base_y = (pm_sy - 0.5) * 2.0 * pm_scale;\n";
        d += "  float pm_wx = pm_cx - pm_nx * floor(pm_cx / pm_nx);\n";
        d += "  float pm_wy = pm_cy - pm_ny * floor(pm_cy / pm_ny);\n";
        d += "  float pm_seed = " + v[17] + ";\n";
        auto sr = [&](const int ch) {
          return "(tg_rand(pm_wx, pm_wy, pm_seed, " + std::to_string(ch) +
                 ".0) * 2.0 - 1.0)";
        };
        d += "  float pm_off_x = clamp(" + v[5] + ", -2.0, 2.0) + clamp(" + v[12] +
             ", 0.0, 2.0) * " + sr(2) + ";\n";
        d += "  float pm_off_y = clamp(" + v[6] + ", -2.0, 2.0) + clamp(" + v[13] +
             ", 0.0, 2.0) * " + sr(3) + ";\n";
        d += "  float pm_scl_x = clamp(" + v[8] + ", -64.0, 64.0) * (1.0 + clamp(" + v[15] +
             ", 0.0, 0.95) * " + sr(5) + ");\n";
        d += "  float pm_scl_y = clamp(" + v[9] + ", -64.0, 64.0) * (1.0 + clamp(" + v[16] +
             ", 0.0, 0.95) * " + sr(6) + ");\n";
        d += "  float pm_angle = (clamp(" + v[7] + ", -360.0, 360.0) + clamp(" + v[14] +
             ", 0.0, 360.0) * " + sr(4) + ") * 0.017453292519943295;\n";
        d += "  float pm_px2 = pm_base_x - pm_off_x;\n";
        d += "  float pm_py2 = pm_base_y - pm_off_y;\n";
        d += "  float pm_ca = cos(pm_angle);\n";
        d += "  float pm_sa = sin(pm_angle);\n";
        d += "  float pm_zero = (abs(pm_scl_x) <= 1e-6 || abs(pm_scl_y) <= 1e-6) ? 1.0 : 0.0;\n";
        d += "  float pm_inv_x = 1.0 / (pm_zero > 0.5 ? 1.0 : pm_scl_x);\n";
        d += "  float pm_inv_y = 1.0 / (pm_zero > 0.5 ? 1.0 : pm_scl_y);\n";
        d += "  vec3 pm_local = vec3((pm_ca * pm_px2 + pm_sa * pm_py2) * pm_inv_x, "
             "(-pm_sa * pm_px2 + pm_ca * pm_py2) * pm_inv_y, pm_co.z);\n";
        d += "  pm_bgflag = max(pm_bgflag, max(pm_zero, (abs(pm_local.x) > 1.0 || "
             "abs(pm_local.y) > 1.0) ? 1.0 : 0.0));\n";
        d += "  float pm_rand = tg_rand(pm_wx, pm_wy, pm_seed, 1.0);\n";
        d += "  float pm_val = 1.0 - clamp(" + v[18] + ", 0.0, 1.0) * (1.0 - pm_rand);\n";

        std::string dc = d;
        const std::string col = read_input(cn.inputs[0], VType::Color, "pm_local", "i0", dc);
        out += begin_fn(0);
        out += dc;
        out += "  if (pm_bgflag > 0.5) { return pm_bg; }\n";
        out += "  return " + col + ";\n";
        out += "}\n\n";

        std::string da = d;
        const std::string acol = read_input(cn.inputs[0], VType::Color, "pm_local", "i0", da);
        out += begin_fn(1);
        out += da;
        out += "  if (pm_bgflag > 0.5) { return pm_bg.a; }\n";
        out += "  return (" + acol + ").a;\n";
        out += "}\n\n";

        out += begin_fn(2);
        out += d;
        out += "  return pm_rand;\n";
        out += "}\n\n";

        std::string dv = d;
        const std::string vcol = read_input(cn.inputs[0], VType::Color, "pm_local", "i0", dv);
        out += begin_fn(3);
        out += dv;
        out += "  if (pm_bgflag > 0.5 || (" + vcol + ").a <= 0.0) { return 0.0; }\n";
        out += "  return pm_val;\n";
        out += "}\n\n";
        break;
      }
      case TEX_NODE_CLAMP: {
        const bool ordered = node->custom1 == NODE_CLAMP_RANGE;
        const std::string low = ordered ? "min(bound_low, bound_high)" : "bound_low";
        const std::string high = ordered ? "max(bound_low, bound_high)" : "bound_high";
        fn(0, "  float bound_low = " + vars[1] + ";\n  float bound_high = " + vars[2] +
                  ";\n  return min(max(" + vars[0] + ", " + low + "), " + high + ");\n");
        break;
      }
      case TEX_NODE_MAP_RANGE: {
        const auto &settings = *static_cast<const NodeMapRange *>(node->storage);
        const bool vector = settings.data_type == CD_PROP_FLOAT3;
        const int offset = vector ? 6 : 0;
        std::string body = vector ? "  vec3 mapped;\n" : "  float mapped;\n";
        for (int axis = 0; axis < (vector ? 3 : 1); axis++) {
          const std::string component = vector ? std::string(".") + "xyz"[axis] : "";
          auto arg = [&](int i) { return "(" + vars[offset + i] + ")" + component; };
          body += "  {\n    float span = " + arg(2) + " - " + arg(1) + ";\n";
          body += "    float t = span == 0.0 ? 0.0 : (" + arg(0) + " - " + arg(1) + ") / span;\n";
          switch (settings.interpolation_type) {
            case NODE_MAP_RANGE_STEPPED:
              body += "    float steps = " + arg(5) + ";\n";
              body += "    t = steps == 0.0 ? 0.0 : floor(t * (steps + 1.0)) / steps;\n";
              break;
            case NODE_MAP_RANGE_SMOOTHSTEP:
              body += "    t = smoothstep(0.0, 1.0, t);\n";
              break;
            case NODE_MAP_RANGE_SMOOTHERSTEP:
              body += "    t = clamp(t, 0.0, 1.0);\n";
              body += "    t = t*t*t*(t*(t*6.0-15.0)+10.0);\n";
              break;
          }
          body += "    float a = " + arg(3) + ", b = " + arg(4) + ";\n";
          body += "    float result = a + t * (b - a);\n";
          if (settings.clamp) {
            body += "    result = clamp(result, min(a, b), max(a, b));\n";
          }
          body += "    mapped" + component + " = result;\n  }\n";
        }
        body += "  return mapped;\n";
        fn(vector ? 1 : 0, body);
        break;
      }
      case TEX_NODE_VECTOR_ROTATE:
      case TEX_NODE_MAPPING: {
        const bool rotate = node->type_legacy == TEX_NODE_VECTOR_ROTATE;
        std::string body = "  vec3 v = " + vars[0] + ";\n";
        if (rotate && node->custom1 != NODE_VECTOR_ROTATE_TYPE_EULER_XYZ) {
          std::string axis = vars[2];
          switch (node->custom1) {
            case NODE_VECTOR_ROTATE_TYPE_AXIS_X: axis = "vec3(1.,0.,0.)"; break;
            case NODE_VECTOR_ROTATE_TYPE_AXIS_Y: axis = "vec3(0.,1.,0.)"; break;
            case NODE_VECTOR_ROTATE_TYPE_AXIS_Z: axis = "vec3(0.,0.,1.)"; break;
          }
          body += "  vec3 ax = " + axis + ";\n";
          body += "  if (dot(ax, ax) == 0.0) { return v; }\n  ax = normalize(ax);\n";
          body += "  vec3 p = v - " + vars[1] + ";\n";
          body += "  float angle = " + std::string(node->custom2 ? "-" : "") + vars[3] + ";\n";
          body += "  float c = cos(angle);\n  return " + vars[1] +
                  " + c*p + sin(angle)*cross(ax,p) + (1.0-c)*ax*dot(ax,p);\n";
          fn(0, body);
          break;
        }
        const std::string &angles = vars[rotate ? 4 : 2];
        body += "  vec3 c = cos(" + angles + "), s = sin(" + angles + ");\n";
        /* XYZ Euler rotation, column-major. */
        body += "  mat3 rx = mat3(1.,0.,0., 0.,c.x,s.x, 0.,-s.x,c.x);\n"
                "  mat3 ry = mat3(c.y,0.,-s.y, 0.,1.,0., s.y,0.,c.y);\n"
                "  mat3 rz = mat3(c.z,s.z,0., -s.z,c.z,0., 0.,0.,1.);\n"
                "  mat3 rot = rz * ry * rx;\n";
        if (rotate) {
          if (node->custom2) {
            body += "  rot = transpose(rot);\n";
          }
          fn(0, body + "  return " + vars[1] + " + rot * (v - " + vars[1] + ");\n");
          break;
        }
        body += "  vec3 sc = " + vars[3] + ";\n";
        if (node->custom1 == NODE_MAPPING_TYPE_TEXTURE) {
          body += "  v = transpose(rot) * (v - " + vars[1] + ");\n";
        }
        if (ELEM(node->custom1, NODE_MAPPING_TYPE_TEXTURE, NODE_MAPPING_TYPE_NORMAL)) {
          body += "  v = vec3(sc.x == 0.0 ? 0.0 : v.x/sc.x, sc.y == 0.0 ? 0.0 : v.y/sc.y,"
                  " sc.z == 0.0 ? 0.0 : v.z/sc.z);\n";
          if (node->custom1 == NODE_MAPPING_TYPE_NORMAL) {
            body += "  v = rot * v;\n  v = dot(v,v) > 0.0 ? normalize(v) : vec3(0.0);\n";
          }
        }
        else {
          body += "  v = rot * (v * sc);\n";
          if (node->custom1 == NODE_MAPPING_TYPE_POINT) {
            body += "  v += " + vars[1] + ";\n";
          }
        }
        fn(0, body + "  return v;\n");
        break;
      }
      case TEX_NODE_GAMMA: {
        fn(0, "  vec4 c = " + vars[0] + ";\n"
              "  float exponent = " + vars[1] + ";\n"
              "  if (c.r > 0.0) { c.r = pow(c.r, exponent); }\n"
              "  if (c.g > 0.0) { c.g = pow(c.g, exponent); }\n"
              "  if (c.b > 0.0) { c.b = pow(c.b, exponent); }\n"
              "  return c;\n");
        break;
      }
      case TEX_NODE_BRIGHTCONTRAST: {
        fn(0, "  vec4 c = " + vars[0] + ";\n"
              "  float contrast = " + vars[2] + ";\n"
              "  c.rgb = max((1.0 + contrast) * c.rgb + vec3(" + vars[1] +
              " - 0.5 * contrast), vec3(0.0));\n  return c;\n");
        break;
      }
      case TEX_NODE_NORMAL_INTENSITY: {
        using namespace texture_normal_intensity;
        const bool directx_in = normal_format_is_directx(
            node->custom2, NORMAL_INTENSITY_FORMAT_INPUT_BIT);
        const bool directx_out = normal_format_is_directx(
            node->custom2, NORMAL_INTENSITY_FORMAT_OUTPUT_BIT);
        std::string body;
        body += "  vec4 c = " + vars[0] + ";\n";
        body += "  float intensity = " + vars[1] + ";\n";
        body += "  vec3 n = c.rgb * 2.0 - 1.0;\n";
        if (directx_in) {
          body += "  n.y = -n.y;\n";
        }
        body += "  n.xy *= intensity;\n";
        body += "  float l2 = dot(n, n);\n";
        body += "  n = l2 > 1.0e-12 ? n * (1.0 / sqrt(l2)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  n = intensity == 0.0 ? vec3(0.0, 0.0, 1.0) : n;\n";
        body += "  vec3 encoded = n * 0.5 + 0.5;\n";
        if (directx_out) {
          body += "  encoded.g = 1.0 - encoded.g;\n";
        }
        body += "  return vec4(encoded, c.a);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_NORMAL_FORMAT_CONVERT: {
        using namespace texture_normal_format_convert;
        const bool directx_source = normal_format_is_directx(
            node->custom2, NORMAL_FORMAT_CONVERT_SOURCE_BIT);
        const bool directx_target = normal_format_is_directx(
            node->custom2, NORMAL_FORMAT_CONVERT_TARGET_BIT);
        std::string body;
        if (directx_source == directx_target) {
          body += "  return " + vars[0] + ";\n";
        }
        else {
          body += "  vec4 c = " + vars[0] + ";\n";
          body += "  return vec4(c.r, 1.0 - c.g, c.b, c.a);\n";
        }
        fn(0, body);
        break;
      }
      case TEX_NODE_NORMAL_COMBINE: {
        using namespace texture_normal_combine;
        const bool directx_a = normal_format_is_directx(node->custom2,
                                                         NORMAL_COMBINE_FORMAT_A_BIT);
        const bool directx_b = normal_format_is_directx(node->custom2,
                                                         NORMAL_COMBINE_FORMAT_B_BIT);
        const bool directx_out = normal_format_is_directx(node->custom2,
                                                           NORMAL_COMBINE_FORMAT_OUTPUT_BIT);
        std::string body;
        body += "  vec4 ca = " + vars[0] + ";\n";
        body += "  vec4 cb = " + vars[1] + ";\n";
        body += "  float strength = " + vars[2] + ";\n";
        body += "  vec3 a = ca.rgb * 2.0 - 1.0;\n";
        if (directx_a) {
          body += "  a.y = -a.y;\n";
        }
        body += "  float la = dot(a, a);\n";
        body += "  a = la > 1e-12 ? a * (1.0 / sqrt(la)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  vec3 b = cb.rgb * 2.0 - 1.0;\n";
        if (directx_b) {
          body += "  b.y = -b.y;\n";
        }
        body += "  float lb = dot(b, b);\n";
        body += "  b = lb > 1e-12 ? b * (1.0 / sqrt(lb)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  vec2 slope = a.xy / max(a.z, 1.0e-4) + strength * (b.xy / max(b.z, 1.0e-4));\n";
        body += "  float inv_len = 1.0 / sqrt(dot(slope, slope) + 1.0);\n";
        body += "  vec3 encoded = vec3(slope.x * inv_len, slope.y * inv_len, inv_len) * 0.5 + 0.5;\n";
        if (directx_out) {
          body += "  encoded.g = 1.0 - encoded.g;\n";
        }
        body += "  return vec4(encoded, ca.a * cb.a);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_LEVELS: {
        const bool clamp_output = (node->custom1 & 1) != 0;
        std::string body;
        body += "  vec4 c = " + vars[0] + ";\n";
        body += "  float in_min = " + vars[1] + ";\n";
        body += "  float in_max = " + vars[2] + ";\n";
        body += "  float gamma = " + vars[3] + ";\n";
        body += "  float out_min = " + vars[4] + ";\n";
        body += "  float out_max = " + vars[5] + ";\n";
        body += "  float span = in_max - in_min;\n";
        body += "  vec3 t = span == 0.0 ? vec3(0.0) : (c.rgb - vec3(in_min)) / span;\n";
        if (clamp_output) {
          body += "  t = clamp(t, 0.0, 1.0);\n";
        }
        body += "  float safe_gamma = gamma > 0.0 ? gamma : 1.0;\n";
        body += "  float exponent = 1.0 / safe_gamma;\n";
        body += "  if (t.r > 0.0) { t.r = pow(t.r, exponent); }\n";
        body += "  if (t.g > 0.0) { t.g = pow(t.g, exponent); }\n";
        body += "  if (t.b > 0.0) { t.b = pow(t.b, exponent); }\n";
        body += "  vec3 mapped = vec3(out_min) + t * (out_max - out_min);\n";
        body += "  return vec4(mapped, c.a);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_VALUE_SCAN: {
        if (vars.size() < 3 || out_count < 1) {
          fn(0, "  return 0.0;\n");
          break;
        }
        const bool invert_position = (node->custom1 & 1) != 0;
        std::string body;
        body += "  float vs_v = " + vars[0] + ";\n";
        body += "  float vs_pos = " + vars[1] + ";\n";
        body += "  float vs_con = " + vars[2] + ";\n";
        body += invert_position ? "  float vs_p = vs_pos;\n" :
                                  "  float vs_p = 1.0 - vs_pos;\n";
        body += "  float vs_a = min(vs_p * 2.0, 1.0);\n";
        body += "  float vs_b = max(vs_p * 2.0 - 1.0, 0.0);\n";
        body += "  float vs_c = clamp(vs_con * 0.5, 0.0, 1.0);\n";
        body += "  float vs_lo = vs_b + vs_c * (vs_a - vs_b);\n";
        body += "  float vs_hi = vs_a - vs_c * (vs_a - vs_b);\n";
        body += "  float vs_span = vs_hi - vs_lo;\n";
        body += "  if (vs_span == 0.0) { return vs_v < vs_lo ? 0.0 : 1.0; }\n";
        body += "  return clamp((vs_v - vs_lo) / vs_span, 0.0, 1.0);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_VALUE_SELECT: {
        if (vars.size() < 4 || out_count < 1) {
          fn(0, "  return 0.0;\n");
          break;
        }
        std::string body;
        body += "  float distance_to_center = abs(" + vars[0] + " - clamp(" + vars[1] +
                ", 0.0, 1.0));\n";
        body += "  float width = clamp(" + vars[2] + ", 0.0, 1.0);\n";
        body += "  float feather = width * (1.0 - clamp(" + vars[3] + ", 0.0, 1.0));\n";
        body += "  float margin = 0.5 * (width + feather) - distance_to_center;\n";
        body += "  return feather > 0.0 ? clamp(margin / feather, 0.0, 1.0) : step(0.0, margin);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_VALUE_RANGE: {
        if (vars.size() < 3 || out_count < 1) {
          fn(0, "  return 0.0;\n");
          break;
        }
        std::string body;
        body += "  float vr_v = " + vars[0] + ";\n";
        body += "  float vr_range = " + vars[1] + ";\n";
        body += "  float vr_pos = " + vars[2] + ";\n";
        body += "  float vr_high = min(vr_pos + vr_range * 0.5, vr_pos * 2.0);\n";
        body += "  float vr_low = max(vr_pos - vr_range * 0.5, vr_pos * 2.0 - 1.0);\n";
        body += "  float vr_t = clamp(vr_v, 0.0, 1.0);\n";
        body += "  return vr_low + vr_t * (vr_high - vr_low);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_COMBINE_XYZ: {
        fn(0, "  return vec3(" + vars[0] + ", " + vars[1] + ", " + vars[2] + ");\n");
        break;
      }
      case TEX_NODE_SEPARATE_XYZ: {
        for (int i = 0; i < out_count && i < 3; i++) {
          fn(i, "  return " + vars[0] + "." + "xyz"[i] + ";\n");
        }
        break;
      }
      case TEX_NODE_DISTANCE: {
        fn(0, "  return length(" + vars[1] + " - " + vars[0] + ");\n");
        break;
      }
      case TEX_NODE_NORMAL_BLEND: {
        using namespace texture_normal_blend;
        const int mode = std::clamp(int(node->custom1), 0, NORMAL_BLEND_MODE_MAX - 1);
        const bool directx_a = normal_format_is_directx(node->custom2, NORMAL_FORMAT_A_BIT);
        const bool directx_b = normal_format_is_directx(node->custom2, NORMAL_FORMAT_B_BIT);
        const bool directx_out = normal_format_is_directx(node->custom2, NORMAL_FORMAT_OUTPUT_BIT);
        std::string body;
        body += "  vec4 ca = " + vars[0] + ";\n";
        body += "  vec4 cb = " + vars[1] + ";\n";
        body += "  float factor = " + vars[2] + ";\n";
        body += "  float mask = " + vars[3] + ";\n";
        body += "  vec3 a = ca.rgb * 2.0 - 1.0;\n";
        if (directx_a) {
          body += "  a.y = -a.y;\n";
        }
        body += "  float la = dot(a, a);\n";
        body += "  a = la > 1e-12 ? a * (1.0 / sqrt(la)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  vec3 b = cb.rgb * 2.0 - 1.0;\n";
        if (directx_b) {
          body += "  b.y = -b.y;\n";
        }
        body += "  float lb = dot(b, b);\n";
        body += "  b = lb > 1e-12 ? b * (1.0 / sqrt(lb)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  float w = clamp(factor * mask, 0.0, 1.0);\n";
        if (mode == NORMAL_BLEND_MIX) {
          body += "  vec3 r = mix(a, b, w);\n";
        }
        else {
          body += "  vec3 blended;\n";
          if (mode == NORMAL_BLEND_REORIENTED) {
            body += "  vec3 t = a + vec3(0.0, 0.0, 1.0);\n";
            body += "  vec3 u = vec3(-b.x, -b.y, b.z);\n";
            body += "  float d = dot(t, u);\n";
            body += "  blended = t * d - u * t.z;\n";
          }
          else if (mode == NORMAL_BLEND_UDN) {
            body += "  blended = vec3(a.x + b.x, a.y + b.y, a.z);\n";
          }
          else {
            body += "  blended = vec3(a.x + b.x, a.y + b.y, a.z * b.z);\n";
          }
          body += "  float lbn = dot(blended, blended);\n";
          body += "  blended = lbn > 1e-12 ? blended * (1.0 / sqrt(lbn)) : vec3(0.0, 0.0, 1.0);\n";
          body += "  vec3 r = mix(a, blended, w);\n";
        }
        body += "  float lr = dot(r, r);\n";
        body += "  r = lr > 1e-12 ? r * (1.0 / sqrt(lr)) : vec3(0.0, 0.0, 1.0);\n";
        body += "  vec3 encoded = r * 0.5 + 0.5;\n";
        if (directx_out) {
          body += "  encoded.g = 1.0 - encoded.g;\n";
        }
        body += "  return vec4(encoded, ca.a);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_HEIGHT_BLEND: {
        if (vars.size() < 7 || out_count < 1) {
          break;
        }
        std::string body;
        body += "  vec4 hb_fg = " + vars[0] + ";\n";
        body += "  vec4 hb_bg = " + vars[1] + ";\n";
        body += "  float hb_hf = " + vars[2] + ";\n";
        body += "  float hb_hbg = " + vars[3] + ";\n";
        body += "  float hb_off = " + vars[4] + ";\n";
        body += "  float hb_con = max(" + vars[5] + ", 0.0);\n";
        body += "  float hb_opa = clamp(" + vars[6] + ", 0.0, 1.0);\n";
        body += "  float hb_d = hb_hf - hb_hbg;\n";
        body += "  float hb_w = clamp(hb_d * hb_con + hb_off + 0.5, 0.0, 1.0) * hb_opa;\n";
        fn(0, body + "  return bl_ramp_blend(0, hb_bg, hb_w, hb_fg);\n");
        if (out_count > 1) {
          fn(1, body + "  return hb_hbg + hb_d * hb_w;\n");
        }
        break;
      }
      case TEX_NODE_VALTORGB: {
        const std::string lp = lut_prefix();
        fn(0, "  return " + lp + "ramp_" + std::to_string(idx) + "(" + vars[0] + ");\n");
        break;
      }
      case TEX_NODE_CURVE_FLOAT:
      case TEX_NODE_CURVE_VECTOR: {
        const std::string base = lut_prefix() + "curve_" + std::to_string(idx) + "_";
        const std::string &v = vars[1];
        std::string mapped = base + "0(" + v + ")";
        if (node->type_legacy == TEX_NODE_CURVE_VECTOR) {
          mapped = "vec3(" + base + "0(" + v + ".x), " + base + "1(" + v + ".y), " +
                   base + "2(" + v + ".z))";
        }
        fn(0, "  return mix(" + v + ", " + mapped + ", " + vars[0] + ");\n");
        break;
      }
      case TEX_NODE_CURVE_RGB: {
        const std::string lp = lut_prefix();
        const std::string base = lp + "curve_" + std::to_string(idx) + "_";
        std::string body;
        body += "  vec4 c = " + vars[0] + ";\n";
        body += "  float m = " + base + "3(c.r);\n";
        body += "  float mr = " + base + "3(c.g);\n";
        body += "  float mb = " + base + "3(c.b);\n";
        body += "  vec3 outcol;\n";
        body += "  outcol.r = " + base + "0(m);\n";
        body += "  outcol.g = " + base + "1(mr);\n";
        body += "  outcol.b = " + base + "2(mb);\n";
        body += "  return vec4(outcol, c.a);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_CURVE_TIME: {
        const std::string lp = lut_prefix();
        const std::string base = lp + "curve_" + std::to_string(idx) + "_0";
        std::string body;
        body += "  float fac = 0.0;\n";
        if (node->custom1 < node->custom2) {
          body += "  fac = (bl_frame() - " + glsl_float(float(node->custom1)) + ") / " +
                  glsl_float(float(node->custom2 - node->custom1)) + ";\n";
        }
        body += "  float v = " + base + "(clamp(fac, 0.0, 1.0));\n";
        body += "  return clamp(v, 0.0, 1.0);\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_BRICKS: {
        std::string body;
        body += "  float x = co.x;\n  float y = co.y;\n";
        body += "  float thickness = " + vars[3] + ";\n";
        body += "  float bias = " + vars[4] + ";\n";
        body += "  float bw = " + vars[5] + ";\n";
        body += "  float rh = " + vars[6] + ";\n";
        body += "  int rownum = int(floor(y / rh));\n";
        body += "  float offset = 0.0;\n";
        body += "  if ((" + std::to_string(node->custom1) + " != 0) && (" +
                std::to_string(node->custom2) + " != 0)) {\n";
        body += "    if ((" + std::to_string(node->custom2) + " != 0) && ((rownum % " +
                std::to_string(node->custom2) + ") != 0)) { bw *= 1.0; }\n";
        body += "    else if (" + std::to_string(node->custom2) + " != 0) { bw *= " +
                glsl_float(node->custom4) + "; }\n";
        body += "    offset = ((rownum % " + std::to_string(node->custom1) + ") != 0) ? 0.0 : (bw * " +
                glsl_float(node->custom3) + ");\n";
        body += "  }\n";
        body += "  int bricknum = int(floor((x + offset) / bw));\n";
        body += "  float ins_x = (x + offset) - bw * float(bricknum);\n";
        body += "  float ins_y = y - rh * float(rownum);\n";
        body += "  int n = (rownum << 16) + (bricknum & 0xFFFF);\n";
        body += "  n = (n >> 13) ^ n;\n";
        body += "  int nn = (n * (n * n * 60493 + 19990303) + 1376312589) & 0x7fffffff;\n";
        body += "  float tint = 0.5 * (float(nn) / 1073741824.0) + bias;\n";
        body += "  tint = clamp(tint, 0.0, 1.0);\n";
        body += "  if (ins_x < thickness || ins_y < thickness || ins_x > (bw - thickness) || "
                "ins_y > (rh - thickness)) { return " + vars[2] + "; }\n";
        body += "  return bl_ramp_blend(0, " + vars[0] + ", tint, " + vars[1] + ");\n";
        fn(0, body);
        break;
      }
      case TEX_NODE_IMAGE: {
        if (cn.image_index < 0 || cn.image_index >= prog_.images.size()) {
          fn(0, "  return vec4(0.0);\n");
          if (out_count > 1) {
            fn(1, "  return 0.0;\n");
          }
          break;
        }
        const GImageSource &src = prog_.images[cn.image_index];
        const std::string sampler = sampler_expr(cn.image_index);
        const std::string params = std::to_string(src.interpolation) + ", " +
                                   std::to_string(src.extension);
        const bNodeSocket *vec_sock = node->inputs.first();
        const bool linked = vec_sock != nullptr && vec_sock->link != nullptr &&
                            !(vec_sock->link->flag & NODE_LINK_MUTED) &&
                            vec_sock->link->fromnode != nullptr;
        std::string uv_expr;
        if (linked && !vars.empty()) {
          uv_expr = "(" + vars[0] + ").xy";
        }
        else {
          uv_expr = "(co.xy * 0.5 + 0.5)";
        }
        if (out_count > 0) {
          fn(0, "  return bl_img_sample(" + sampler + ", " + uv_expr + ", " + params + ");\n");
        }
        if (out_count > 1) {
          fn(1, "  return bl_img_sample(" + sampler + ", " + uv_expr + ", " + params +
                 ").a;\n");
        }
        break;
      }
      case TEX_NODE_TEXTURE: {
        if (!cn.nested_valid) {
          fn(0, "  return vec4(0.0, 0.0, 0.0, 1.0);\n");
          if (out_count > 1) {
            fn(1, "  return 0.0;\n");
          }
          if (out_count > 2) {
            fn(2, "  return 1.0;\n");
          }
          break;
        }
        const bNodeSocket *vec_sock = nullptr;
        {
          int sock_i = 0;
          for (const bNodeSocket &sock : node->inputs) {
            if (sock_i == 2) {
              vec_sock = &sock;
              break;
            }
            sock_i++;
          }
        }
        const bool linked = vec_sock != nullptr && vec_sock->link != nullptr &&
                            !(vec_sock->link->flag & NODE_LINK_MUTED) &&
                            vec_sock->link->fromnode != nullptr;
        std::string d;
        std::string nco_expr = "co";
        if (linked && vars.size() >= 3) {
          nco_expr = vars[2];
        }
        d += "  vec3 nco = " + nco_expr + ";\n";
        const int channel = cn.nested_channel;
        const VType channel_type = channel == int(TextureChannel::Float) ? VType::Float :
                                   channel == int(TextureChannel::Vector) ? VType::Vector :
                                                                            VType::Color;
        if (channel_type == VType::Float) {
          const std::string raw = read_input(
              cn.nested_input, cn.nested_input.type, "nco", "nest", d);
          std::string val_expr;
          if (cn.nested_input.type == VType::Color) {
            val_expr = "dot((" + raw + ").rgb, vec3(1.0 / 3.0))";
          }
          else if (cn.nested_input.type == VType::Vector) {
            val_expr = "(" + raw + ").x";
          }
          else {
            val_expr = raw;
          }
          d += "  float chan_v = " + val_expr + ";\n";
          d += "  vec4 nested_rgba = vec4(chan_v, chan_v, chan_v, 1.0);\n";
          d += "  float nested_tin = chan_v;\n";
          d += "  float nested_alpha = 1.0;\n";
        }
        else if (channel_type == VType::Vector) {
          const std::string raw = read_input(
              cn.nested_input, cn.nested_input.type, "nco", "nest", d);
          std::string val_expr;
          if (cn.nested_input.type == VType::Float) {
            val_expr = "vec3(" + raw + ")";
          }
          else if (cn.nested_input.type == VType::Color) {
            val_expr = "(" + raw + ").xyz";
          }
          else {
            val_expr = raw;
          }
          d += "  vec3 chan_v = " + val_expr + ";\n";
          d += "  vec4 nested_rgba = vec4(chan_v, 1.0);\n";
          d += "  float nested_tin = chan_v.x;\n";
          d += "  float nested_alpha = 1.0;\n";
        }
        else {
          const std::string nested_val = read_input(
              cn.nested_input, VType::Color, "nco", "nest", d);
          d += "  vec4 nested_rgba = " + nested_val + ";\n";
          d += "  float nested_tin = dot((nested_rgba).rgb, vec3(1.0 / 3.0));\n";
          d += "  float nested_alpha = nested_rgba.a;\n";
        }
        if (out_count > 0) {
          out += begin_fn(0);
          out += d;
          out += "  return nested_rgba;\n}\n\n";
        }
        if (out_count > 1) {
          out += begin_fn(1);
          out += d;
          out += "  return nested_tin;\n}\n\n";
        }
        if (out_count > 2) {
          out += begin_fn(2);
          out += d;
          out += "  return nested_alpha;\n}\n\n";
        }
        break;
      }
      default: {
        if (node->type_legacy >= TEX_NODE_PROC && node->type_legacy < TEX_NODE_PROC_MAX) {
          const Tex *tex = static_cast<const Tex *>(node->storage);
          const bool hard = tex->noisetype != TEX_NOISESOFT;
          const std::string basis = std::to_string(int(tex->noisebasis));
          const std::string basis2 = std::to_string(int(tex->noisebasis2));
          const std::string depth = std::to_string(int(tex->noisedepth));
          const std::string hard_s = glsl_bool(hard);
          const std::string turb = glsl_float(tex->turbul);
          const std::string ns = glsl_float(tex->noisesize);
          const std::string col0 = vars.size() > 0 ? vars[0] : "vec4(0.0)";
          const std::string col1 = vars.size() > 1 ? vars[1] : "vec4(1.0)";
          bool tile_x = false;
          bool tile_y = false;
          {
            const bool tile_on = (tex->tile_flags & TEX_TILE_ON) != 0;
            tile_x = tile_on && (tex->tile_flags & TEX_TILE_X_OFF) == 0;
            tile_y = tile_on && (tex->tile_flags & TEX_TILE_Y_OFF) == 0;
          }
          const bool periodic_noise = tex_periodic_noise::tex_uses_periodic_node(*tex);
          const bool periodic_voronoi = tex_periodic_voronoi::tex_uses_periodic_node(*tex);
          const bool periodic_musgrave = tex_periodic_musgrave::tex_uses_periodic_node(*tex);
          const bool periodic_marble_wood =
              tex_periodic_marble_wood::tex_uses_periodic_node(*tex);
          const bool periodic_magic = tex_periodic_magic::tex_uses_periodic_node(*tex);
          (void)tile_x;
          (void)tile_y;
          switch (tex->type) {
            case TEX_BLEND: {
              std::string body = proc_common_int(
                  node,
                  "bl_tex_blend(co, " + std::to_string(int(tex->stype)) + ", " +
                      glsl_bool((tex->flag & TEX_FLIPBLEND) != 0) + ")",
                  col0,
                  col1);
              fn(0, body);
              break;
            }
            case TEX_CLOUDS: {
              const std::string size = vars.size() > 2 ? vars[2] : ns;
              std::string body;
              if (tex->stype == TEX_COLOR) {
                if (periodic_noise) {
                  used_periodic_noise_ = true;
                  used_periodic_math_ = true;
                  const tex_periodic_noise::EvalParams p =
                      tex_periodic_noise::params_from_tex(*tex, "co", size);
                  body += "  vec3 rgb = " + tex_periodic_noise::clouds_color_expr(p) + ";\n";
                  body += proc_common_rgb(node, "rgb");
                }
                else {
                  body += "  float tr = bl_generic_turbulence(" + size + ", co, " + depth +
                          ", " + hard_s + ", " + basis + ");\n";
                  body += "  float tg = bl_generic_turbulence(" + size +
                          ", vec3(co.y, co.x, co.z), " + depth + ", " + hard_s + ", " +
                          basis + ");\n";
                  body += "  float tb = bl_generic_turbulence(" + size +
                          ", vec3(co.y, co.z, co.x), " + depth + ", " + hard_s + ", " +
                          basis + ");\n";
                  body += proc_common_rgb(node, "vec3(tr, tg, tb)");
                }
              }
              else if (periodic_noise) {
                used_periodic_noise_ = true;
                used_periodic_math_ = true;
                const tex_periodic_noise::EvalParams p =
                    tex_periodic_noise::params_from_tex(*tex, "co", size);
                body += proc_common_int(node, tex_periodic_noise::clouds_scalar_expr(p), col0, col1);
              }
              else {
                body += proc_common_int(
                    node,
                    "bl_generic_turbulence(" + size + ", co, " + depth + ", " + hard_s +
                        ", " + basis + ")",
                    col0,
                    col1);
              }
              fn(0, body);
              break;
            }
            case TEX_WOOD: {
              const std::string size = vars.size() > 2 ? vars[2] : ns;
              const std::string tur = vars.size() > 3 ? vars[3] : turb;
              std::string tin;
              if (periodic_marble_wood) {
                used_periodic_marble_wood_ = true;
                used_periodic_math_ = true;
                const tex_periodic_marble_wood::EvalParams p =
                    tex_periodic_marble_wood::params_from_tex(*tex, "co", size, tur);
                tin = tex_periodic_marble_wood::wood_scalar_expr(p);
              }
              else {
                tin = "bl_tex_wood_int(co, " + size + ", " + tur + ", " +
                      std::to_string(int(tex->noisebasis2)) + ", " +
                      std::to_string(int(tex->stype)) + ", " + hard_s + ", " + basis + ", " +
                      depth + ")";
              }
              fn(0, proc_common_int(node, tin, col0, col1));
              break;
            }
            case TEX_MARBLE: {
              const std::string size = vars.size() > 2 ? vars[2] : ns;
              const std::string tur = vars.size() > 3 ? vars[3] : turb;
              std::string tin;
              if (periodic_marble_wood) {
                used_periodic_marble_wood_ = true;
                used_periodic_math_ = true;
                const tex_periodic_marble_wood::EvalParams p =
                    tex_periodic_marble_wood::params_from_tex(*tex, "co", size, tur);
                tin = tex_periodic_marble_wood::marble_scalar_expr(p);
              }
              else {
                tin = "bl_tex_marble_int(co, " + size + ", " + tur + ", " +
                      std::to_string(int(tex->noisebasis2)) + ", " +
                      std::to_string(int(tex->stype)) + ", " + hard_s + ", " + basis + ", " +
                      depth + ")";
              }
              fn(0, proc_common_int(node, tin, col0, col1));
              break;
            }
            case TEX_MAGIC: {
              const std::string magic_turb = vars.size() > 2 ? vars[2] : turb;
              std::string rgb = "bl_tex_magic_rgb(co, " + depth + ", " + magic_turb + ")";
              if (periodic_magic) {
                used_periodic_magic_ = true;
                used_periodic_math_ = true;
                const tex_periodic_magic::EvalParams p =
                    tex_periodic_magic::params_from_tex(*tex, "co", magic_turb);
                rgb = tex_periodic_magic::magic_rgb_expr(p);
              }
              fn(0, proc_common_rgb(node, rgb));
              break;
            }
            case TEX_STUCCI: {
              const std::string size = vars.size() > 2 ? vars[2] : ns;
              const std::string stucci_turb = vars.size() > 3 ? vars[3] : turb;
              std::string tin;
              if (periodic_noise) {
                used_periodic_noise_ = true;
                used_periodic_math_ = true;
                const tex_periodic_noise::EvalParams p = tex_periodic_noise::params_from_tex(
                    *tex, "co", size, vars.size() > 3 ? vars[3] : "");
                tin = tex_periodic_noise::stucci_expr(p);
              }
              else {
                tin = "bl_tex_stucci(co, " + size + ", " + stucci_turb + ", " +
                      std::to_string(int(tex->stype)) + ", " + hard_s + ", " + basis + ")";
              }
              fn(0, proc_common_int(node, tin, col0, col1));
              break;
            }
            case TEX_NOISE: {
              const std::string tin = "bl_tex_noise_stochastic(co, " + depth + ", " +
                                      std::to_string(int(node->identifier) & 0xffff) + ")";
              fn(0, proc_common_int(node, tin, col0, col1));
              break;
            }
            case TEX_MUSGRAVE: {
              const std::string H = vars.size() > 2 ? vars[2] : glsl_float(tex->mg_H);
              const std::string lac = vars.size() > 3 ? vars[3] :
                                                          glsl_float(tex->mg_lacunarity);
              const std::string oct = vars.size() > 4 ? vars[4] :
                                                          glsl_float(tex->mg_octaves);
              const std::string oscale = vars.size() > 5 ? vars[5] :
                                                             glsl_float(tex->ns_outscale);
              const std::string size = vars.size() > 6 ? vars[6] : glsl_float(tex->noisesize);
              if (periodic_musgrave) {
                used_periodic_musgrave_ = true;
                used_periodic_math_ = true;
                const tex_periodic_musgrave::EvalParams p =
                    tex_periodic_musgrave::params_from_tex(
                        *tex, "co", H, lac, oct, oscale, size);
                fn(0, proc_common_int(node, tex_periodic_musgrave::scalar_expr(p), col0, col1));
                break;
              }
              std::string call;
              switch (tex->stype) {
                case TEX_MFRACTAL:
                  call = "bl_mg_multi_fractal(co / " + size + ", " + H + ", " + lac + ", " + oct +
                         ", " + basis + ")";
                  break;
                case TEX_RIDGEDMF:
                  call = "bl_mg_ridged_multi_fractal(co / " + size + ", " + H + ", " + lac + ", " +
                         oct + ", " + glsl_float(tex->mg_offset) + ", " +
                         glsl_float(tex->mg_gain) + ", " + basis + ")";
                  break;
                case TEX_HYBRIDMF:
                  call = "bl_mg_hybrid_multi_fractal(co / " + size + ", " + H + ", " + lac +
                         ", " + oct + ", " + glsl_float(tex->mg_offset) + ", " +
                         glsl_float(tex->mg_gain) + ", " + basis + ")";
                  break;
                case TEX_HTERRAIN:
                  call = "bl_mg_hetero_terrain(co / " + size + ", " + H + ", " + lac + ", " + oct +
                         ", " + glsl_float(tex->mg_offset) + ", " + basis + ")";
                  break;
                case TEX_FBM:
                default:
                  call = "bl_mg_fbm(co / " + size + ", " + H + ", " + lac + ", " + oct + ", " +
                         basis + ")";
                  break;
              }
              fn(0, proc_common_int(node, oscale + " * " + call, col0, col1));
              break;
            }
            case TEX_VORONOI: {
              const std::string w = "vec4(" +
                                    (vars.size() > 2 ? vars[2] : glsl_float(tex->vn_w1)) + ", " +
                                    (vars.size() > 3 ? vars[3] : glsl_float(tex->vn_w2)) + ", " +
                                    (vars.size() > 4 ? vars[4] : glsl_float(tex->vn_w3)) + ", " +
                                    (vars.size() > 5 ? vars[5] : glsl_float(tex->vn_w4)) + ")";
              const std::string oscale = vars.size() > 6 ? vars[6] :
                                                             glsl_float(tex->ns_outscale);
              const std::string size = vars.size() > 7 ? vars[7] : glsl_float(tex->noisesize);
              std::string body;
              std::string tin_expr;
              std::string rgb_expr;
              if (periodic_voronoi) {
                used_periodic_voronoi_ = true;
                used_periodic_math_ = true;
                const tex_periodic_voronoi::EvalParams p = tex_periodic_voronoi::params_from_tex(
                    *tex,
                    "co",
                    vars.size() > 2 ? vars[2] : "",
                    vars.size() > 3 ? vars[3] : "",
                    vars.size() > 4 ? vars[4] : "",
                    vars.size() > 5 ? vars[5] : "",
                    oscale,
                    size);
                const tex_periodic_voronoi::EvalCode code =
                    tex_periodic_voronoi::glsl_eval(p);
                body += code.statements;
                tin_expr = code.tin_expr;
                rgb_expr = code.rgb_expr;
              }
              else {
                body += "  vec3 vrgb;\n";
                body += "  float tin = bl_tex_voronoi_tin(co / " + size + ", " + w + ", " +
                        oscale + ", " + glsl_float(tex->vn_mexp) + ", " +
                        std::to_string(int(tex->vn_distm)) + ", " +
                        std::to_string(int(tex->vn_coltype)) + ", vrgb);\n";
                tin_expr = "tin";
                rgb_expr = "vrgb";
              }
              if (ELEM(tex->vn_coltype, TEX_COL1, TEX_COL2, TEX_COL3)) {
                body += proc_common_rgb(node, rgb_expr);
              }
              else {
                body += "  " + tin_expr + " = bl_bricont(" + tin_expr + ", " +
                        glsl_float(tex->contrast) + ", " + glsl_float(tex->bright) + ", " +
                        glsl_bool((tex->flag & TEX_NO_CLAMP) != 0) + ");\n";
                body += "  return bl_ramp_blend(0, " + col0 + ", " + tin_expr + ", " + col1 +
                        ");\n";
              }
              fn(0, body);
              break;
            }
            case TEX_DISTNOISE: {
              const std::string size = vars.size() > 2 ? vars[2] : glsl_float(tex->noisesize);
              const std::string dist = vars.size() > 3 ? vars[3] :
                                                          glsl_float(tex->dist_amount);
              std::string tin;
              if (periodic_noise) {
                used_periodic_noise_ = true;
                used_periodic_math_ = true;
                const tex_periodic_noise::EvalParams p = tex_periodic_noise::params_from_tex(
                    *tex, "co", size, "", vars.size() > 3 ? vars[3] : "");
                tin = tex_periodic_noise::distnoise_expr(p);
              }
              else {
                tin = "bl_mg_variable_lacunarity(co / " + size + ", " + dist + ", " + basis +
                      ", " + basis2 + ")";
              }
              fn(0, proc_common_int(node, tin, col0, col1));
              break;
            }
            default: {
              fn(0, "  return vec4(0.0, 0.0, 0.0, 1.0);\n");
              break;
            }
          }
        }
        else {
          fn(0, "  return vec4(0.0, 0.0, 0.0, 1.0);\n");
        }
        break;
      }
    }
  }

  std::string math_body(const bNode *node, const std::vector<std::string> &v)
  {
    const std::string &a = v[0];
    const std::string &b = v[1];
    std::string c = v.size() > 2 ? v[2] : std::string("0.0");
    std::string body = "  float in0 = " + a + ";\n  float in1 = " + b + ";\n";
    if (use_third_input(node->custom1)) {
      body += "  float in2 = " + c + ";\n";
    }
    body += "  float r = 0.0;\n";
    switch (node->custom1) {
      case NODE_MATH_ADD:
        body += "  r = in0 + in1;\n";
        break;
      case NODE_MATH_SUBTRACT:
        body += "  r = in0 - in1;\n";
        break;
      case NODE_MATH_MULTIPLY:
        body += "  r = in0 * in1;\n";
        break;
      case NODE_MATH_DIVIDE:
        body += "  r = (in1 == 0.0) ? 0.0 : (in0 / in1);\n";
        break;
      case NODE_MATH_SINE:
        body += "  r = sin(in0);\n";
        break;
      case NODE_MATH_COSINE:
        body += "  r = cos(in0);\n";
        break;
      case NODE_MATH_TANGENT:
        body += "  r = tan(in0);\n";
        break;
      case NODE_MATH_SINH:
        body += "  r = sinh(in0);\n";
        break;
      case NODE_MATH_COSH:
        body += "  r = cosh(in0);\n";
        break;
      case NODE_MATH_TANH:
        body += "  r = tanh(in0);\n";
        break;
      case NODE_MATH_ARCSINE:
        body += "  r = (in0 <= 1.0 && in0 >= -1.0) ? asin(in0) : 0.0;\n";
        break;
      case NODE_MATH_ARCCOSINE:
        body += "  r = (in0 <= 1.0 && in0 >= -1.0) ? acos(in0) : 0.0;\n";
        break;
      case NODE_MATH_ARCTANGENT:
        body += "  r = atan(in0);\n";
        break;
      case NODE_MATH_POWER:
        body += "  if (in0 >= 0.0) { r = pow(in0, in1); }\n";
        body += "  else {\n";
        body += "    float y_mod_1 = in1 - trunc(in1);\n";
        body += "    if (y_mod_1 > 0.999 || y_mod_1 < 0.001) {\n";
        body += "      float e = floor(in1 + 0.5);\n";
        body += "      float pr = pow(abs(in0), e);\n";
        body += "      if (mod(abs(e), 2.0) > 0.5) { pr = -pr; }\n";
        body += "      r = pr;\n";
        body += "    } else { r = 0.0; }\n";
        body += "  }\n";
        break;
      case NODE_MATH_LOGARITHM:
        body += "  r = (in0 > 0.0 && in1 > 0.0) ? (log(in0) / log(in1)) : 0.0;\n";
        break;
      case NODE_MATH_MINIMUM:
        body += "  r = min(in0, in1);\n";
        break;
      case NODE_MATH_MAXIMUM:
        body += "  r = max(in0, in1);\n";
        break;
      case NODE_MATH_ROUND:
        body += "  r = (in0 < 0.0) ? float(int(in0 - 0.5)) : float(int(in0 + 0.5));\n";
        break;
      case NODE_MATH_LESS_THAN:
        body += "  r = (in0 < in1) ? 1.0 : 0.0;\n";
        break;
      case NODE_MATH_GREATER_THAN:
        body += "  r = (in0 > in1) ? 1.0 : 0.0;\n";
        break;
      case NODE_MATH_STEP:
        body += "  r = (in0 >= in1) ? 1.0 : 0.0;\n";
        break;
      case NODE_MATH_MODULO:
        body += "  r = (in1 == 0.0) ? 0.0 : (in0 - trunc(in0 / in1) * in1);\n";
        break;
      case NODE_MATH_FLOORED_MODULO:
        body += "  r = (in1 == 0.0) ? 0.0 : (in0 - floor(in0 / in1) * in1);\n";
        break;
      case NODE_MATH_ABSOLUTE:
        body += "  r = abs(in0);\n";
        break;
      case NODE_MATH_RADIANS:
        body += "  r = in0 * 0.017453292519943295;\n";
        break;
      case NODE_MATH_DEGREES:
        body += "  r = in0 * 57.29577951308232;\n";
        break;
      case NODE_MATH_ARCTAN2:
        body += "  r = atan(in0, in1);\n";
        break;
      case NODE_MATH_SIGN:
        body += "  r = bl_compatible_sign(in0);\n";
        break;
      case NODE_MATH_EXPONENT:
        body += "  r = exp(in0);\n";
        break;
      case NODE_MATH_FLOOR:
        body += "  r = floor(in0);\n";
        break;
      case NODE_MATH_CEIL:
        body += "  r = ceil(in0);\n";
        break;
      case NODE_MATH_FRACTION:
        body += "  r = in0 - floor(in0);\n";
        break;
      case NODE_MATH_SQRT:
        body += "  r = (in0 > 0.0) ? sqrt(in0) : 0.0;\n";
        break;
      case NODE_MATH_INV_SQRT:
        body += "  r = (in0 > 0.0) ? (1.0 / sqrt(in0)) : 0.0;\n";
        break;
      case NODE_MATH_TRUNC:
        body += "  r = (in0 > 0.0) ? floor(in0) : ceil(in0);\n";
        break;
      case NODE_MATH_SNAP:
        body += "  r = (in1 == 0.0) ? 0.0 : (floor(in0 / in1) * in1);\n";
        break;
      case NODE_MATH_WRAP:
        body += "  r = bl_wrapf(in0, in1, in2);\n";
        break;
      case NODE_MATH_PINGPONG:
        body += "  r = bl_pingpongf(in0, in1);\n";
        break;
      case NODE_MATH_COMPARE:
        body += "  r = (abs(in0 - in1) <= max(in2, 1e-5)) ? 1.0 : 0.0;\n";
        break;
      case NODE_MATH_MULTIPLY_ADD:
        body += "  r = in0 * in1 + in2;\n";
        break;
      case NODE_MATH_SMOOTH_MIN:
        body += "  r = bl_smoothminf(in0, in1, in2);\n";
        break;
      case NODE_MATH_SMOOTH_MAX:
        body += "  r = -bl_smoothminf(-in0, -in1, in2);\n";
        break;
      default:
        body += "  r = 0.0;\n";
        break;
    }
    if (node->custom2 & SHD_MATH_CLAMP) {
      body += "  r = clamp(r, 0.0, 1.0);\n";
    }
    body += "  return r;\n";
    return body;
  }

public:
  /* PBR07 Normal to Height. The solver runs as compute stages inside one Global pass:
   * slopes/divergence, multigrid restriction/prolongation and damped Jacobi sweeps,
   * band downsampling, block statistics and the final Relief Balance application.
   * The math mirrors node_texture_normal_to_height_math.hh operation by operation. */
  std::string n2h_param(const int pbase, const int offset) const
  {
    return "params[" + std::to_string(pbase + offset) + "]";
  }

  std::string emit_normal_to_height_sliders(const CNode &cn) const
  {
    std::string out;
    for (int i = 1; i <= 5; i++) {
      const CInput in = cn.inputs.size() > size_t(i) ? cn.inputs[i] : CInput{};
      out += emit_auto_levels_input_helper(in, "n2h_in" + std::to_string(i));
    }
    return out;
  }

  std::string generate_normal_to_height_slopes(const int pbase)
  {
    const CNode &cn = prog_.nodes[0];
    const CInput in0 = cn.inputs.size() > 0 ? cn.inputs[0] : CInput{};
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    out += emit_auto_levels_input_helper(in0, "n2h_in0");
    const std::string directx = n2h_param(pbase, TEX_N2H_DIRECTX);
    out += R"GLSL(
vec2 n2h_slopes_at(ivec2 px)
{
  vec4 v = n2h_in0(px);
  float nx = v.r * 2.0 - 1.0;
  float ny = v.g * 2.0 - 1.0;
  float nz = v.b * 2.0 - 1.0;
  if (!(abs(nx) < 1e30)) { nx = 0.0; }
  if (!(abs(ny) < 1e30)) { ny = 0.0; }
  if (!(abs(nz) < 1e30)) { nz = 1.0; }
)GLSL";
    out += "  if (" + directx + " > 0.5) { ny = -ny; }\n";
    out += R"GLSL(
  float len2 = nx * nx + ny * ny + nz * nz;
  if (len2 > 1e-12) {
    float inv_len = inversesqrt(len2);
    nx *= inv_len;
    ny *= inv_len;
    nz *= inv_len;
  }
  else {
    nx = 0.0;
    ny = 0.0;
    nz = 1.0;
  }
  float denom = max(nz, 1e-3);
  return clamp(vec2(-nx / denom, -ny / denom), vec2(-64.0), vec2(64.0));
}
void main()
{
  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  int w = dims.x;
  int h = dims.y;
  int x = gid.x;
  int y = gid.y;
)GLSL";
    out += "  bool tile = " + n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += R"GLSL(
  float dx = 0.0;
  if (w > 1) {
    if (tile) {
      int xl = (x - 1 + w) % w;
      int xr = (x + 1) % w;
      dx = 0.5 * (n2h_slopes_at(ivec2(xr, y)).x - n2h_slopes_at(ivec2(xl, y)).x);
    }
    else if (x == 0) {
      dx = 0.5 * (n2h_slopes_at(ivec2(x, y)).x + n2h_slopes_at(ivec2(1, y)).x);
    }
    else if (x == w - 1) {
      dx = -0.5 * (n2h_slopes_at(ivec2(x - 1, y)).x + n2h_slopes_at(ivec2(x, y)).x);
    }
    else {
      dx = 0.5 * (n2h_slopes_at(ivec2(x + 1, y)).x - n2h_slopes_at(ivec2(x - 1, y)).x);
    }
  }
  float dy = 0.0;
  if (h > 1) {
    if (tile) {
      int yl = (y - 1 + h) % h;
      int yr = (y + 1) % h;
      dy = 0.5 * (n2h_slopes_at(ivec2(x, yr)).y - n2h_slopes_at(ivec2(x, yl)).y);
    }
    else if (y == 0) {
      dy = 0.5 * (n2h_slopes_at(ivec2(x, y)).y + n2h_slopes_at(ivec2(x, 1)).y);
    }
    else if (y == h - 1) {
      dy = -0.5 * (n2h_slopes_at(ivec2(x, y - 1)).y + n2h_slopes_at(ivec2(x, y)).y);
    }
    else {
      dy = 0.5 * (n2h_slopes_at(ivec2(x, y + 1)).y - n2h_slopes_at(ivec2(x, y - 1)).y);
    }
  }
  imageStore(img_output0, gid, vec4(-(dx + dy), 0.0, 0.0, 0.0));
}
)GLSL";
    return out;
  }

  static std::string n2h_axis_helpers()
  {
    return R"GLSL(
int n2h_axis_idx(int n, int i, int off, bool wrap)
{
  if (n <= 1) { return 0; }
  int v = i + off;
  if (wrap) {
    if (v < 0) { v += n; }
    else if (v >= n) { v -= n; }
    return v;
  }
  return clamp(v, 0, n - 1);
}
int n2h_axis_deg(int n, int i, bool wrap)
{
  return 2;
}
)GLSL";
  }

  std::string generate_normal_to_height_relax(const int pbase)
  {
    std::string out = n2h_axis_helpers();
    out += "void main()\n{\n";
    out += "  int l = n2h_level;\n";
    out += "  int w = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM) +
           " + 2 * l] + 0.5);\n";
    out += "  int h = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM + 1) +
           " + 2 * l] + 0.5);\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x >= w || gid.y >= h) { return; }\n";
    out += "  int x = gid.x;\n";
    out += "  int y = gid.y;\n";
    out += "  bool tile = " + n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += "  float omega = " + n2h_param(pbase, TEX_N2H_OMEGA) + ";\n";
    out += "  int xl = n2h_axis_idx(w, x, -1, tile);\n";
    out += "  int xr = n2h_axis_idx(w, x, 1, tile);\n";
    out += "  int yl = n2h_axis_idx(h, y, -1, tile);\n";
    out += "  int yr = n2h_axis_idx(h, y, 1, tile);\n";
    out += "  float u = texelFetch(img_src0, ivec2(x, y), 0).x;\n";
    out += "  float sum = texelFetch(img_src0, ivec2(xl, y), 0).x + "
           "texelFetch(img_src0, ivec2(xr, y), 0).x + "
           "texelFetch(img_src0, ivec2(x, yl), 0).x + "
           "texelFetch(img_src0, ivec2(x, yr), 0).x;\n";
    out += "  float deg = float(n2h_axis_deg(w, x, tile) + n2h_axis_deg(h, y, tile));\n";
    out += "  float b = texelFetch(img_src1, ivec2(x, y), 0).x;\n";
    out += "  float v = u + omega * ((b + sum - deg * u) / deg);\n";
    out += "  imageStore(img_output0, gid, vec4(v, 0.0, 0.0, 0.0));\n";
    out += "}\n";
    return out;
  }

  std::string generate_normal_to_height_restrict(const int pbase)
  {
    std::string out = n2h_axis_helpers();
    out += R"GLSL(
float n2h_residual(int fw, int fh, int x, int y, bool wrap)
{
  int xl = n2h_axis_idx(fw, x, -1, wrap);
  int xr = n2h_axis_idx(fw, x, 1, wrap);
  int yl = n2h_axis_idx(fh, y, -1, wrap);
  int yr = n2h_axis_idx(fh, y, 1, wrap);
  float u = texelFetch(img_src0, ivec2(x, y), 0).x;
  float sum = texelFetch(img_src0, ivec2(xl, y), 0).x +
              texelFetch(img_src0, ivec2(xr, y), 0).x +
              texelFetch(img_src0, ivec2(x, yl), 0).x +
              texelFetch(img_src0, ivec2(x, yr), 0).x;
  float deg = float(n2h_axis_deg(fw, x, wrap) + n2h_axis_deg(fh, y, wrap));
  float b = texelFetch(img_src1, ivec2(x, y), 0).x;
  return b - (deg * u - sum);
}
)GLSL";
    out += "void main()\n{\n";
    out += "  int l = n2h_level;\n";
    out += "  int fw = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM) +
           " + 2 * l] + 0.5);\n";
    out += "  int fh = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM + 1) +
           " + 2 * l] + 0.5);\n";
    out += "  int cw = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM) +
           " + 2 * (l + 1)] + 0.5);\n";
    out += "  int ch = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM + 1) +
           " + 2 * (l + 1)] + 0.5);\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x >= cw || gid.y >= ch) { return; }\n";
    out += "  int cx = gid.x;\n";
    out += "  int cy = gid.y;\n";
    out += "  bool tile = " + n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += "  int y0 = tile ? ((2 * cy) % fh) : min(2 * cy, fh - 1);\n";
    out += "  int y1 = tile ? ((2 * cy + 1) % fh) : min(2 * cy + 1, fh - 1);\n";
    out += "  int x0 = tile ? ((2 * cx) % fw) : min(2 * cx, fw - 1);\n";
    out += "  int x1 = tile ? ((2 * cx + 1) % fw) : min(2 * cx + 1, fw - 1);\n";
    out += "  float r00 = n2h_residual(fw, fh, x0, y0, tile);\n";
    out += "  float r10 = n2h_residual(fw, fh, x1, y0, tile);\n";
    out += "  float r01 = n2h_residual(fw, fh, x0, y1, tile);\n";
    out += "  float r11 = n2h_residual(fw, fh, x1, y1, tile);\n";
    out += "  float factor = (float(fw) / float(cw)) * (float(fh) / float(ch));\n";
    out += "  float val = (r00 + r10 + r01 + r11) * 0.25 * factor;\n";
    out += "  imageStore(img_output0, gid, vec4(val, 0.0, 0.0, 0.0));\n";
    out += "  imageStore(img_output1, gid, vec4(0.0, 0.0, 0.0, 0.0));\n";
    out += "}\n";
    return out;
  }

  std::string generate_normal_to_height_prolong(const int pbase)
  {
    std::string out;
    out += "void main()\n{\n";
    out += "  int l = n2h_level;\n";
    out += "  int fw = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM) +
           " + 2 * l] + 0.5);\n";
    out += "  int fh = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM + 1) +
           " + 2 * l] + 0.5);\n";
    out += "  int cw = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM) +
           " + 2 * (l + 1)] + 0.5);\n";
    out += "  int ch = int(params[" + std::to_string(pbase + TEX_N2H_LEVEL_DIM + 1) +
           " + 2 * (l + 1)] + 0.5);\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x >= fw || gid.y >= fh) { return; }\n";
    out += "  int x = gid.x;\n";
    out += "  int y = gid.y;\n";
    out += "  bool tile = " + n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += "  float yy = (float(y) + 0.5) * float(ch) / float(fh) - 0.5;\n";
    out += "  float fy = yy - floor(yy);\n";
    out += "  int y0 = int(floor(yy));\n";
    out += "  if (tile) { y0 = ((y0 % ch) + ch) % ch; } else { y0 = clamp(y0, 0, ch - 1); }\n";
    out += "  int y1 = tile ? ((y0 + 1) % ch) : min(y0 + 1, ch - 1);\n";
    out += "  float xx = (float(x) + 0.5) * float(cw) / float(fw) - 0.5;\n";
    out += "  float fx = xx - floor(xx);\n";
    out += "  int x0 = int(floor(xx));\n";
    out += "  if (tile) { x0 = ((x0 % cw) + cw) % cw; } else { x0 = clamp(x0, 0, cw - 1); }\n";
    out += "  int x1 = tile ? ((x0 + 1) % cw) : min(x0 + 1, cw - 1);\n";
    out += "  float c00 = texelFetch(img_src1, ivec2(x0, y0), 0).x;\n";
    out += "  float c10 = texelFetch(img_src1, ivec2(x1, y0), 0).x;\n";
    out += "  float c01 = texelFetch(img_src1, ivec2(x0, y1), 0).x;\n";
    out += "  float c11 = texelFetch(img_src1, ivec2(x1, y1), 0).x;\n";
    out += "  float val = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + "
           "(c01 * (1.0 - fx) + c11 * fx) * fy;\n";
    out += "  float old = texelFetch(img_src0, ivec2(x, y), 0).x;\n";
    out += "  imageStore(img_output0, gid, vec4(old + val, 0.0, 0.0, 0.0));\n";
    out += "}\n";
    return out;
  }

  std::string generate_normal_to_height_downsample(const int pbase)
  {
    std::string out;
    out += "void main()\n{\n";
    out += "  int l = n2h_level;\n";
    out += "  int sw = int(params[" + std::to_string(pbase + TEX_N2H_BAND_DIM) +
           " + 2 * (l - 1)] + 0.5);\n";
    out += "  int sh = int(params[" + std::to_string(pbase + TEX_N2H_BAND_DIM + 1) +
           " + 2 * (l - 1)] + 0.5);\n";
    out += "  int dw = int(params[" + std::to_string(pbase + TEX_N2H_BAND_DIM) +
           " + 2 * l] + 0.5);\n";
    out += "  int dh = int(params[" + std::to_string(pbase + TEX_N2H_BAND_DIM + 1) +
           " + 2 * l] + 0.5);\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  if (gid.x >= dw || gid.y >= dh) { return; }\n";
    out += "  int cx = gid.x;\n";
    out += "  int cy = gid.y;\n";
    out += "  bool tile = " + n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += "  int y0 = tile ? ((2 * cy) % sh) : min(2 * cy, sh - 1);\n";
    out += "  int y1 = tile ? ((2 * cy + 1) % sh) : min(2 * cy + 1, sh - 1);\n";
    out += "  int x0 = tile ? ((2 * cx) % sw) : min(2 * cx, sw - 1);\n";
    out += "  int x1 = tile ? ((2 * cx + 1) % sw) : min(2 * cx + 1, sw - 1);\n";
    out += "  float sum = texelFetch(img_src0, ivec2(x0, y0), 0).x + "
           "texelFetch(img_src0, ivec2(x1, y0), 0).x + "
           "texelFetch(img_src0, ivec2(x0, y1), 0).x + "
           "texelFetch(img_src0, ivec2(x1, y1), 0).x;\n";
    out += "  imageStore(img_output0, gid, vec4(sum * 0.25, 0.0, 0.0, 0.0));\n";
    out += "}\n";
    return out;
  }

  std::string emit_normal_to_height_balanced_helpers(const int pbase) const
  {
    std::string out = R"GLSL(
float n2h_sanitize_weight(float w)
{
  if (!(abs(w) < 1e30)) { return 0.5; }
  return clamp(w, 0.0, 1.0);
}
float n2h_sanitize_opacity(float v)
{
  if (!(abs(v) < 1e30)) { return 1.0; }
  return clamp(v, 0.0, 1.0);
}
float n2h_sanitize_midlevel(float v)
{
  if (!(abs(v) < 1e30)) { return 0.5; }
  return clamp(v, -10.0, 10.0);
}
float n2h_sample_band(sampler2D src, int cw, int ch, int px, int py, bool tile)
{
  float W = max(params[0], 1.0);
  float H = max(params[1], 1.0);
  float xx = (float(px) + 0.5) * float(cw) / W - 0.5;
  float yy = (float(py) + 0.5) * float(ch) / H - 0.5;
  float fx = xx - floor(xx);
  float fy = yy - floor(yy);
  int x0 = int(floor(xx));
  int y0 = int(floor(yy));
  if (tile) {
    x0 = ((x0 % cw) + cw) % cw;
    y0 = ((y0 % ch) + ch) % ch;
  }
  else {
    x0 = clamp(x0, 0, cw - 1);
    y0 = clamp(y0, 0, ch - 1);
  }
  int x1 = tile ? ((x0 + 1) % cw) : min(x0 + 1, cw - 1);
  int y1 = tile ? ((y0 + 1) % ch) : min(y0 + 1, ch - 1);
  float c00 = texelFetch(src, ivec2(x0, y0), 0).x;
  float c10 = texelFetch(src, ivec2(x1, y0), 0).x;
  float c01 = texelFetch(src, ivec2(x0, y1), 0).x;
  float c11 = texelFetch(src, ivec2(x1, y1), 0).x;
  return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) +
         (c01 * (1.0 - fx) + c11 * fx) * fy;
}
float n2h_balanced_at(ivec2 px)
{
  bool tile = )GLSL";
    out += n2h_param(pbase, TEX_N2H_TILE) + " > 0.5;\n";
    out += "  int b2w = int(" + n2h_param(pbase, TEX_N2H_BAND_DIM + 4) + " + 0.5);\n";
    out += "  int b2h = int(" + n2h_param(pbase, TEX_N2H_BAND_DIM + 5) + " + 0.5);\n";
    out += "  int b4w = int(" + n2h_param(pbase, TEX_N2H_BAND_DIM + 8) + " + 0.5);\n";
    out += "  int b4h = int(" + n2h_param(pbase, TEX_N2H_BAND_DIM + 9) + " + 0.5);\n";
    out += "  float h = texelFetch(img_src0, px, 0).x;\n";
    out += "  float m = n2h_sample_band(img_src1, b2w, b2h, px.x, px.y, tile);\n";
    out += "  float lo = n2h_sample_band(img_src2, b4w, b4h, px.x, px.y, tile);\n";
    out += "  float wl = n2h_sanitize_weight(n2h_in1(px).x);\n";
    out += "  float wm = n2h_sanitize_weight(n2h_in2(px).x);\n";
    out += "  float wh = n2h_sanitize_weight(n2h_in3(px).x);\n";
    out += "  return 2.0 * wl * lo + 2.0 * wm * (m - lo) + 2.0 * wh * (h - m);\n";
    out += "}\n";
    return out;
  }

  std::string generate_normal_to_height_block_stats(const int pbase)
  {
    const CNode &cn = prog_.nodes[0];
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    out += emit_normal_to_height_sliders(cn);
    out += emit_normal_to_height_balanced_helpers(pbase);
    out += R"GLSL(
void main()
{
  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));
  ivec2 blocks = ivec2((dims.x + 7) / 8, (dims.y + 7) / 8);
  if (gid.x >= blocks.x || gid.y >= blocks.y) { return; }
  float sum = 0.0;
  float mn = 1e30;
  float mx = -1e30;
  for (int ly = 0; ly < 8; ly++) {
    int py = gid.y * 8 + ly;
    if (py >= dims.y) { break; }
    for (int lx = 0; lx < 8; lx++) {
      int px = gid.x * 8 + lx;
      if (px >= dims.x) { break; }
      float hb = n2h_balanced_at(ivec2(px, py));
      sum += hb;
      mn = min(mn, hb);
      mx = max(mx, hb);
    }
  }
  imageStore(img_output0, gid, vec4(sum, 0.0, 0.0, 0.0));
  imageStore(img_output1, gid, vec4(mn, 0.0, 0.0, 0.0));
  imageStore(img_output2, gid, vec4(mx, 0.0, 0.0, 0.0));
}
)GLSL";
    return out;
  }

  std::string generate_normal_to_height_finalize(const int pbase)
  {
    std::string out = R"GLSL(
void main()
{
  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
  if (gid.x != 0 || gid.y != 0) { return; }
  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));
  ivec2 blocks = ivec2((dims.x + 7) / 8, (dims.y + 7) / 8);
  float sum = 0.0;
  float mn = 1e30;
  float mx = -1e30;
  for (int by = 0; by < blocks.y; by++) {
    for (int bx = 0; bx < blocks.x; bx++) {
      ivec2 bp = ivec2(bx, by);
      sum += texelFetch(img_src0, bp, 0).x;
      mn = min(mn, texelFetch(img_src1, bp, 0).x);
      mx = max(mx, texelFetch(img_src2, bp, 0).x);
    }
  }
  float count = float(dims.x) * float(dims.y);
  float mean = (count > 0.0) ? (sum / count) : 0.0;
)GLSL";
    out += "  bool normalize = " + n2h_param(pbase, TEX_N2H_NORMALIZE) + " > 0.5;\n";
    out += R"GLSL(
  float scale = 1.0;
  if (normalize) {
    float radius = max(abs(mn - mean), abs(mx - mean));
    scale = (radius > 1e-6) ? (0.5 / radius) : 0.0;
  }
  imageStore(img_output0, ivec2(0), vec4(mean, scale, mn, mx));
}
)GLSL";
    return out;
  }

  std::string generate_normal_to_height_apply(const int pbase,
                                              const std::vector<PassOutputSpec> &outputs)
  {
    const CNode &cn = prog_.nodes[0];
    std::string out;
    if (!prog_.pass_inputs.is_empty()) {
      out += tex_gpu_graph::glsl_library();
    }
    out += emit_normal_to_height_sliders(cn);
    out += emit_normal_to_height_balanced_helpers(pbase);
    out += "void main()\n{\n";
    out += "  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n";
    out += "  ivec2 dims = ivec2(int(params[0] + 0.5), int(params[1] + 0.5));\n";
    out += "  if (gid.x >= dims.x || gid.y >= dims.y) { return; }\n";
    out += "  float hb = n2h_balanced_at(gid);\n";
    out += "  vec4 st = texelFetch(img_src3, ivec2(0, 0), 0);\n";
    out += "  float mean = st.x;\n";
    out += "  float scale = st.y;\n";
    out += "  float op = n2h_sanitize_opacity(n2h_in4(gid).x);\n";
    out += "  float mid = n2h_sanitize_midlevel(n2h_in5(gid).x);\n";
    out += "  float value = mid + op * scale * (hb - mean);\n";
    out += "  if (!(abs(value) < 1e30)) { value = mid; }\n";
    out += "  float n2h_val = value;\n";
    for (size_t k = 0; k < outputs.size(); k++) {
      const PassOutputSpec &spec = outputs[k];
      std::string expr = "n2h_val";
      if (spec.is_target) {
        if (spec.source_type != spec.target_channel) {
          expr = convert_expr(expr, spec.source_type, spec.target_channel);
        }
        expr = convert_expr(expr, spec.target_channel, VType::Color);
      }
      else {
        expr = convert_expr(expr, spec.source_type, VType::Color);
      }
      out += "  imageStore(img_output" + std::to_string(k) + ", gid, " + expr + ");\n";
    }
    out += "}\n";
    return out;
  }

  static bool use_third_input(const int op)
  {
    return ELEM(op,
                NODE_MATH_WRAP,
                NODE_MATH_COMPARE,
                NODE_MATH_MULTIPLY_ADD,
                NODE_MATH_SMOOTH_MIN,
                NODE_MATH_SMOOTH_MAX);
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU context and shader cache
 * \{ */

namespace {

struct ShaderCacheEntry {
  gpu::Shader *shader = nullptr;
  std::string glsl;
  int target_count = 0;
  int ssbo_binding = -1;
  int ext_ssbo_binding = -1;
  std::vector<int> image_bindings;
  int image_count = 0;
  int pass_input_count = 0;
  std::vector<int> sampler_bindings;
  std::vector<int> pass_sampler_bindings;
  int last_use = 0;
  bool failed = false;
  bool first_target_r32f = false; /* BF-P2: img_output0 declared r32f, not rgba32f. */
};

std::recursive_mutex g_eval_mutex;
std::atomic<bool> g_context_created{false};
gpu::GPUSecondaryContextData g_secondary_context{};
std::unordered_map<uint64_t, ShaderCacheEntry> g_shader_cache;
int g_cache_tick = 0;

constexpr size_t TEX_GPU_CACHE_MAX_ENTRIES = 96;

/* GPU05 runtime state: budgeted texture pool (GPU02), persistent output cache (GPU03) and
 * payload textures. All access is serialized by g_eval_mutex while a GPU context is active. */
struct GpuCachePayload {
  uint64_t id = 0;
  tex_gpu_pool::TextureId texture_id = 0;
  gpu::Texture *texture = nullptr;
  tex_gpu_graph::ImageContract contract;
  size_t bytes = 0;
  uint64_t last_used = 0;
};

tex_gpu_integration::BlenderTextureAllocator g_texture_allocator;
std::unique_ptr<tex_gpu_pool::TexturePool> g_texture_pool;
std::unique_ptr<tex_gpu_graph::OutputCache> g_output_cache;
std::unordered_map<uint64_t, GpuCachePayload> g_cache_payloads;
uint64_t g_next_payload_id = 1;
uint64_t g_payload_clock = 0;
size_t g_pool_budget_bytes = 0;
size_t g_cache_budget_bytes = 0;

/* Intermediate texture cache: costly inputs of Global passes (the pointwise chains feeding
 * e.g. NonUniformBlur / DistanceTransform), keyed by tree scope, producer node and socket.
 * An entry is reused only when its revision (upstream parameters, image content and
 * evaluation domain, see tex_gpu_graph::compute_revisions) and its full ImageContract match.
 * Total bytes are capped at half of g_cache_budget_bytes with LRU eviction, so the output
 * cache keeps the other half. A requested output is never substituted here. */
struct IntermediateCacheEntry {
  gpu::Texture *texture = nullptr;
  tex_gpu_graph::ImageContract contract;
  std::string revision;
  size_t bytes = 0;
  uint64_t last_used = 0;
};
std::unordered_map<std::string, IntermediateCacheEntry> g_intermediate_cache;
size_t g_intermediate_cache_bytes = 0;
uint64_t g_intermediate_clock = 0;

void intermediate_cache_clear()
{
  for (auto &item : g_intermediate_cache) {
    if (item.second.texture) {
      GPU_texture_free(item.second.texture);
    }
  }
  g_intermediate_cache.clear();
  g_intermediate_cache_bytes = 0;
}

void intermediate_cache_clear_entry(const std::string &key)
{
  auto it = g_intermediate_cache.find(key);
  if (it == g_intermediate_cache.end()) {
    return;
  }
  if (it->second.texture) {
    GPU_texture_free(it->second.texture);
  }
  g_intermediate_cache_bytes -= it->second.bytes;
  g_intermediate_cache.erase(it);
}

IntermediateCacheEntry *intermediate_cache_lookup(const std::string &key,
                                                  const std::string &revision,
                                                  const tex_gpu_graph::ImageContract &contract)
{
  auto it = g_intermediate_cache.find(key);
  if (it == g_intermediate_cache.end() || it->second.revision != revision ||
      it->second.contract != contract || it->second.texture == nullptr)
  {
    return nullptr;
  }
  it->second.last_used = ++g_intermediate_clock;
  return &it->second;
}

void intermediate_cache_store(const std::string &key,
                              const std::string &revision,
                              const tex_gpu_graph::ImageContract &contract,
                              gpu::Texture *source)
{
  if (source == nullptr || g_cache_budget_bytes == 0) {
    return;
  }
  const size_t bytes = size_t(contract.width) * size_t(contract.height) * 16;
  const size_t budget = g_cache_budget_bytes / 2;
  if (bytes == 0 || bytes > budget) {
    return;
  }
  intermediate_cache_clear_entry(key);
  auto *texture = GPU_texture_create_2d("tex_intermediate_cache",
                                        uint(contract.width),
                                        uint(contract.height),
                                        1,
                                        gpu::TextureFormat::SFLOAT_32_32_32_32,
                                        GPU_TEXTURE_USAGE_GENERAL,
                                        nullptr);
  if (texture == nullptr) {
    return;
  }
  GPU_texture_copy(texture, source);
  IntermediateCacheEntry entry;
  entry.texture = texture;
  entry.contract = contract;
  entry.revision = revision;
  entry.bytes = bytes;
  entry.last_used = ++g_intermediate_clock;
  g_intermediate_cache[key] = entry;
  g_intermediate_cache_bytes += bytes;
  while (g_intermediate_cache_bytes > budget && g_intermediate_cache.size() > 1) {
    auto victim = g_intermediate_cache.begin();
    for (auto it = g_intermediate_cache.begin(); it != g_intermediate_cache.end(); ++it) {
      if (it->first != key && it->second.last_used < victim->second.last_used) {
        victim = it;
      }
    }
    if (victim->first == key) {
      break;
    }
    if (victim->second.texture) {
      GPU_texture_free(victim->second.texture);
    }
    g_intermediate_cache_bytes -= victim->second.bytes;
    g_intermediate_cache.erase(victim);
  }
}

size_t texture_pool_budget_from_env()
{
  size_t mb = 2048;
  if (const char *env = std::getenv("TEXTURE_GPU_BUDGET_MB")) {
    const long parsed = std::atol(env);
    if (parsed >= 16) {
      mb = size_t(parsed);
    }
  }
  return mb * 1024ull * 1024ull;
}

uint64_t fnv1a_hash(const std::string &data)
{
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : data) {
    h ^= uint64_t(c);
    h *= 1099511628211ULL;
  }
  return h;
}

void free_entry_resources(ShaderCacheEntry &entry)
{
  if (entry.shader != nullptr) {
    GPU_shader_free(entry.shader);
    entry.shader = nullptr;
  }
}

}  // namespace

bool tex_gpu_is_available()
{
  if (g_context_created) {
    return true;
  }
  return tex_gpu_ensure_context();
}

bool tex_gpu_ensure_context()
{
  /* Scheduling a new preview from the UI must not wait for a previous dispatch.
   * Only creation needs the lock here. Actual use remains serialized. */
  if (g_context_created.load(std::memory_order_acquire)) {
    return true;
  }
  std::lock_guard<std::recursive_mutex> lock(g_eval_mutex);
  if (g_context_created) {
    return true;
  }
  if (!BLI_thread_is_main()) {
    return false;
  }
  if (!GPU_is_init()) {
    if (!G.background) {
      return false;
    }
    /* Lazily initialize the GPU backend in background mode (mirrors `gpu.init()`). */
    WM_init_gpu_backend();
    if (!GPU_backend_supported()) {
      return false;
    }
    WM_init_gpu_offscreen();
    if (!GPU_is_init()) {
      return false;
    }
  }
  if (!GPU_backend_supported()) {
    return false;
  }
  g_secondary_context = gpu::GPU_create_secondary_context();
  if (g_secondary_context.gpu_context == nullptr) {
    return false;
  }
  g_context_created = true;
  return true;
}

void tex_gpu_store_stats(Tex *tex, const TexEvalStats &stats, uint8_t backend_used)
{
  if (tex == nullptr) {
    return;
  }
  tex->runtime.eval_backend_requested = int(stats.backend_requested);
  tex->runtime.eval_backend_used = int(backend_used);
  tex->runtime.eval_fallback_reason = stats.fallback_reason;
  tex->runtime.eval_nodes = stats.nodes_evaluated;
  tex->runtime.eval_cache_hit = stats.cache_hit ? 1 : 0;
  tex->runtime.eval_compile_ms = float(stats.compile_ms);
  tex->runtime.eval_time_ms = float(stats.eval_ms);
  tex->runtime.eval_transfer_ms = float(stats.transfer_ms);
  tex->runtime.eval_vram_mb = stats.vram_mb;
  tex->runtime.eval_precision_used = 0;
}


/* -------------------------------------------------------------------- */
/** \name Material GLSL compilation
 * \{ */

static void append_glsl_array(std::string &out,
                              const char *name,
                              const float *values,
                              const int count)
{
  out += "const float ";
  out += name;
  out += "[";
  out += std::to_string(count);
  out += "] = {";
  for (int i = 0; i < count; i++) {
    if (i) {
      out += ", ";
    }
    out += glsl_float(values[i]);
  }
  out += "};\n";
}


/** \} */

namespace {
void clear_output_cache_runtime();
}

void tex_gpu_cache_clear()
{
  std::lock_guard<std::recursive_mutex> lock(g_eval_mutex);
  if (g_context_created) {
    gpu::GPUSecondaryContextSavedState prev{};
    gpu::GPU_secondary_context_activate_saved(g_secondary_context, &prev);
    for (auto &item : g_shader_cache) {
      free_entry_resources(item.second);
    }
    clear_output_cache_runtime();
    gpu::GPU_secondary_context_restore_saved(g_secondary_context, prev);
  }
  g_shader_cache.clear();
  tex_material_cache_clear();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Evaluation
 * \{ */

namespace {

class SecondaryContextScope {
 public:
  SecondaryContextScope()
  {
    if (GPU_context_active_get() == g_secondary_context.gpu_context) {
      return;
    }
    gpu::GPU_secondary_context_activate_saved(g_secondary_context, &prev_);
    switched_ = true;
  }
  ~SecondaryContextScope()
  {
    if (switched_) {
      gpu::GPU_secondary_context_restore_saved(g_secondary_context, prev_);
    }
  }

 private:
  gpu::GPUSecondaryContextSavedState prev_{};
  bool switched_ = false;
};

uint64_t filesystem_time_ms()
{
  using namespace std::chrono;
  return uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

double now_seconds()
{
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void ensure_gpu_runtime()
{
  if (g_pool_budget_bytes == 0) {
    g_pool_budget_bytes = texture_pool_budget_from_env();
    const size_t cache_cap = 512ull * 1024ull * 1024ull;
    g_cache_budget_bytes = std::min(g_pool_budget_bytes / 2, cache_cap);
    if (const char *env = std::getenv("TEXTURE_GPU_CACHE_MB")) {
      const long parsed = std::atol(env);
      if (parsed >= 4) {
        g_cache_budget_bytes = size_t(parsed) * 1024ull * 1024ull;
      }
    }
  }
  if (!g_output_cache) {
    g_output_cache = std::make_unique<tex_gpu_graph::OutputCache>();
  }
  if (!g_texture_pool) {
    tex_gpu_pool::PoolConfig config;
    config.budget_bytes = g_pool_budget_bytes;
    config.max_texture_extent = 16384;
    g_texture_pool = std::make_unique<tex_gpu_pool::TexturePool>(g_texture_allocator,
                                                                  config);
  }
}

size_t cache_payload_bytes()
{
  size_t total = 0;
  for (const auto &item : g_cache_payloads) {
    total += item.second.bytes;
  }
  return total;
}

bool payload_is_referenced(const uint64_t payload_id)
{
  if (!g_output_cache) {
    return false;
  }
  for (const auto &item : g_output_cache->entries()) {
    if (item.second.payload_id == payload_id) {
      return true;
    }
  }
  return false;
}

void release_payload_texture(const uint64_t payload_id, const bool force)
{
  if (payload_id == 0) {
    return;
  }
  if (!force && payload_is_referenced(payload_id)) {
    return;
  }
  auto it = g_cache_payloads.find(payload_id);
  if (it == g_cache_payloads.end()) {
    return;
  }
  if (g_texture_pool && it->second.texture_id != 0) {
    g_texture_pool->release(it->second.texture_id, nullptr);
  }
  g_cache_payloads.erase(it);
}

void release_invalidated_payloads(const std::vector<uint64_t> &payloads)
{
  for (const uint64_t id : payloads) {
    release_payload_texture(id, false);
  }
}

void release_payload_texture(const uint64_t payload_id)
{
  release_payload_texture(payload_id, true);
}

void evict_cache_payloads(size_t target_bytes, const uint64_t exclude_payload_id = 0)
{
  if (!g_output_cache || cache_payload_bytes() <= target_bytes) {
    return;
  }
  struct Victim {
    uint64_t last_used = 0;
    tex_gpu_graph::OutputIdentity identity;
  };
  std::vector<Victim> victims;
  for (const auto &item : g_output_cache->entries()) {
    const uint64_t pid = item.second.payload_id;
    if (pid == 0 || pid == exclude_payload_id) {
      continue;
    }
    auto pit = g_cache_payloads.find(pid);
    if (pit == g_cache_payloads.end()) {
      continue;
    }
    Victim v;
    v.last_used = pit->second.last_used;
    v.identity = item.first;
    victims.push_back(v);
  }
  std::sort(victims.begin(), victims.end(), [](const Victim &a, const Victim &b) {
    return a.last_used < b.last_used;
  });
  for (const Victim &v : victims) {
    if (cache_payload_bytes() <= target_bytes) {
      break;
    }
    if (!g_output_cache->find(v.identity)) {
      continue;
    }
    const tex_gpu_graph::InvalidationResult inv =
        g_output_cache->invalidate_output(v.identity);
    release_invalidated_payloads(inv.released_payloads);
  }
}

uint64_t store_cache_payload(const tex_gpu_graph::OutputIdentity &identity,
                             const tex_gpu_graph::RevisionTable &table,
                             const tex_gpu_graph::ImageContract &contract,
                             const tex_gpu_pool::AcquiredTexture &lease)
{
  if (!lease.valid() || !g_output_cache || !g_texture_pool) {
    return 0;
  }
  if (lease.bytes > g_cache_budget_bytes) {
    return 0;
  }
  const uint64_t payload_id = g_next_payload_id++;
  GpuCachePayload payload;
  payload.id = payload_id;
  payload.texture_id = lease.id;
  payload.texture = static_cast<gpu::Texture *>(lease.backend_handle);
  payload.contract = contract;
  payload.bytes = lease.bytes;
  payload.last_used = ++g_payload_clock;
  g_cache_payloads[payload_id] = payload;

  const tex_gpu_graph::StoreResult stored = g_output_cache->store_from_table(
      identity, table, contract, payload_id, lease.bytes);
  if (stored.has_released_payload && stored.released_payload_id != payload_id) {
    release_payload_texture(stored.released_payload_id, false);
  }
  if (cache_payload_bytes() > g_cache_budget_bytes) {
    /* Keep the just-stored entry resident. */
    evict_cache_payloads(g_cache_budget_bytes, payload_id);
  }
  return payload_id;
}

uint64_t store_cache_payload_alias(const tex_gpu_graph::OutputIdentity &identity,
                                   const tex_gpu_graph::RevisionTable &table,
                                   const tex_gpu_graph::ImageContract &contract,
                                   const uint64_t payload_id,
                                   const uint64_t payload_bytes)
{
  if (payload_id == 0 || !g_output_cache) {
    return 0;
  }
  const tex_gpu_graph::StoreResult stored = g_output_cache->store_from_table(
      identity, table, contract, payload_id, payload_bytes);
  if (stored.has_released_payload && stored.released_payload_id != payload_id) {
    release_payload_texture(stored.released_payload_id, false);
  }
  return payload_id;
}

void prune_tree_cache_entries(const bNodeTree &ntree,
                              const std::string &scope,
                              const tex_gpu_graph::RevisionTable &table)
{
  if (!g_output_cache) {
    return;
  }
  const std::string prefix = scope + ":";
  std::unordered_set<std::string> existing_nodes;
  for (const bNode &node : ntree.nodes) {
    if (node.identifier > 0) {
      existing_nodes.insert(prefix + std::to_string(node.identifier));
    }
    else {
      existing_nodes.insert(prefix + "node:" + node.name);
    }
  }
  std::vector<tex_gpu_graph::OutputIdentity> stale;
  for (const auto &item : g_output_cache->entries()) {
    const std::string &node_key = item.first.node;
    if (node_key.compare(0, prefix.size(), prefix) != 0) {
      continue;
    }
    /* A node deleted from the tree invalidates its entries. Entries of nodes that still exist
     * but are outside the current request (another branch or another output of the same tree)
     * are kept; they are validated against their revision when that branch is requested. */
    if (existing_nodes.find(node_key) == existing_nodes.end()) {
      stale.push_back(item.first);
      continue;
    }
    const tex_gpu_graph::Digest latest = table.revision(item.first.node, item.first.socket);
    if (!latest.empty() && latest != item.second.revision) {
      stale.push_back(item.first);
    }
  }
  for (const tex_gpu_graph::OutputIdentity &identity : stale) {
    if (!g_output_cache->find(identity)) {
      continue;
    }
    const tex_gpu_graph::InvalidationResult inv =
        g_output_cache->invalidate_output(identity);
    release_invalidated_payloads(inv.released_payloads);
  }
}

void clear_output_cache_runtime()
{
  intermediate_cache_clear();
  if (g_output_cache) {
    const tex_gpu_graph::InvalidationResult inv = g_output_cache->clear();
    release_invalidated_payloads(inv.released_payloads);
  }
  for (auto &item : g_cache_payloads) {
    if (g_texture_pool && item.second.texture_id != 0) {
      g_texture_pool->release(item.second.texture_id, nullptr);
    }
  }
  g_cache_payloads.clear();
  if (g_texture_pool) {
    g_texture_pool->trim_cache();
  }
}

}  // namespace

bool tex_gpu_node_supported(const bNode *node)
{
  if (node == nullptr) {
    return false;
  }
  ProgramBuilder builder(const_cast<bNodeTree &>(node->owner_tree()),
                         /*material_mode=*/false);
  return builder.is_node_supported(node);
}

bool tex_gpu_graph_supported(bNodeTree *ntree, Span<TexEvalTarget> targets, int *r_fallback_reason)
{
  if (ntree == nullptr) {
    return false;
  }
  ProgramBuilder builder(*ntree);
  const bool ok = builder.build(targets);
  if (!ok && r_fallback_reason != nullptr) {
    *r_fallback_reason = builder.fallback;
  }
  return ok;
}

namespace {

struct TargetCacheMeta {
  bool cacheable = false;
  tex_gpu_graph::OutputIdentity identity;
  tex_gpu_graph::Digest revision;
  tex_gpu_graph::ImageContract contract;
  VType target_channel = VType::Color;
};

void fill_param_buffer(const TexEvalOptions &options,
                       const Vector<float> &builder_params,
                       std::vector<float> &buffer)
{
  const int full_w = options.full_width > 0 ? options.full_width : options.width;
  const int full_h = options.full_height > 0 ? options.full_height : options.height;
  const size_t total_slots = size_t(TEX_GPU_PARAM_BASE) + size_t(builder_params.size());
  const size_t padded_slots = (total_slots + 3) & ~size_t(3);
  buffer.assign(padded_slots, 0.0f);
  buffer[TEX_GPU_SLOT_WIDTH] = float(options.width);
  buffer[TEX_GPU_SLOT_HEIGHT] = float(options.height);
  buffer[TEX_GPU_SLOT_ORIGIN_X] = float(options.origin_x);
  buffer[TEX_GPU_SLOT_ORIGIN_Y] = float(options.origin_y);
  buffer[TEX_GPU_SLOT_FULL_W] = float(full_w);
  buffer[TEX_GPU_SLOT_FULL_H] = float(full_h);
  buffer[TEX_GPU_SLOT_FRAME] = float(options.cfra);
  buffer[TEX_GPU_SLOT_Z] = options.z_offset;
  buffer[TEX_GPU_SLOT_XMIN] = options.x_min;
  buffer[TEX_GPU_SLOT_XMAX] = options.x_max;
  buffer[TEX_GPU_SLOT_YMIN] = options.y_min;
  buffer[TEX_GPU_SLOT_YMAX] = options.y_max;
  {
    float lum[3] = {0.2126f, 0.7152f, 0.0722f};
    IMB_colormanagement_get_luminance_coefficients(lum);
    buffer[TEX_GPU_SLOT_LUM_R] = lum[0];
    buffer[TEX_GPU_SLOT_LUM_G] = lum[1];
    buffer[TEX_GPU_SLOT_LUM_B] = lum[2];
  }
  const uchar *hash = BLI_noise_hash_uchar_512;
  for (int i = 0; i < TEX_GPU_HASH_COUNT; i++) {
    buffer[TEX_GPU_HASH_BASE + i] = float(hash[i]);
  }
  const float *vect = BLI_noise_classic_hash_vect();
  for (int i = 0; i < TEX_GPU_VECT_COUNT; i++) {
    buffer[TEX_GPU_VECT_BASE + i] = vect[i];
  }
  const float *pnt = BLI_noise_classic_hash_pnt();
  for (int i = 0; i < TEX_GPU_PNT_COUNT; i++) {
    buffer[TEX_GPU_PNT_BASE + i] = pnt[i];
  }
  uint pub_count = 0;
  const uchar *pub = BLI_noise_classic_perlin_ub(&pub_count);
  for (int i = 0; i < TEX_GPU_PERLIN_UB_COUNT; i++) {
    buffer[TEX_GPU_PERLIN_UB_BASE + i] = float(pub[i]);
  }
  const float *pv3 = BLI_noise_classic_perlin_v3();
  for (int i = 0; i < TEX_GPU_PERLIN_V3_COUNT; i++) {
    buffer[TEX_GPU_PERLIN_V3_BASE + i] = pv3[i];
  }
  for (int i = 0; i < builder_params.size(); i++) {
    buffer[TEX_GPU_PARAM_BASE + i] = builder_params[i];
  }
}

ShaderCacheEntry *acquire_shader(const std::string &glsl,
                                 const int target_count,
                                 const int image_count,
                                 const int pass_input_count,
                                 TexEvalStats &stats,
                                 bool &r_shader_hit,
                                 int &r_fallback,
                                 std::string &r_error,
                                 const bool rw_extents_ssbo = false,
                                 const bool float_stats_ssbo = false,
                                 const bool first_target_r32f = false)
{
  const uint64_t key = fnv1a_hash(glsl);
  auto it = g_shader_cache.find(key);
  if (it != g_shader_cache.end() && it->second.glsl == glsl && !it->second.failed &&
      it->second.shader != nullptr && it->second.target_count == target_count &&
      it->second.first_target_r32f == first_target_r32f &&
      it->second.image_count == image_count && it->second.pass_input_count == pass_input_count)
  {
    it->second.last_use = ++g_cache_tick;
    r_shader_hit = true;
    return &it->second;
  }
  if (it != g_shader_cache.end() && it->second.failed && it->second.glsl == glsl) {
    r_fallback = TEX_EVAL_FALLBACK_COMPILE_ERROR;
    r_error = "GPU shader compilation failed previously";
    return nullptr;
  }

  const double t_compile_start = now_seconds();
  static const std::vector<std::string> kOutputNames = [] {
    std::vector<std::string> names;
    for (int i = 0; i < 64; i++) {
      names.push_back("img_output" + std::to_string(i));
    }
    return names;
  }();
  static const std::vector<std::string> kSourceNames = [] {
    std::vector<std::string> names;
    for (int i = 0; i < 64; i++) {
      names.push_back("img_src" + std::to_string(i));
    }
    return names;
  }();
  static const std::vector<std::string> kPassNames = [] {
    std::vector<std::string> names;
    for (int i = 0; i < 64; i++) {
      names.push_back("img_pass" + std::to_string(i));
    }
    return names;
  }();
  gpu::shader::ShaderCreateInfo info("pyGPU_Shader");
  info.storage_buf(0, gpu::shader::Qualifier::read, "float", "params[]");
  if (rw_extents_ssbo) {
    info.storage_buf(1,
                     float_stats_ssbo ? gpu::shader::Qualifier::read
                                      : gpu::shader::Qualifier::read_write,
                     float_stats_ssbo ? "float" : "uint",
                     "ff_extents[]");
  }
  for (int t = 0; t < target_count && t < 64; t++) {
    info.image(t,
               (t == 0 && first_target_r32f) ? gpu::TextureFormat::SFLOAT_32
                                             : gpu::TextureFormat::SFLOAT_32_32_32_32,
               gpu::shader::Qualifier::write,
               gpu::shader::ImageReadWriteType::image2D,
               kOutputNames[t].c_str());
  }
  for (int i = 0; i < image_count && i < 64; i++) {
    info.sampler(i, gpu::shader::ImageType::Float2D, kSourceNames[i].c_str());
  }
  for (int i = 0; i < pass_input_count && i < 64; i++) {
    info.sampler(image_count + i, gpu::shader::ImageType::Float2D, kPassNames[i].c_str());
  }
  info.local_group_size(8, 8, 1);
  if (glsl.find("tex_row_offset") != std::string::npos) {
    info.push_constant(gpu::shader::Type::int_t, "tex_row_offset");
  }
  if (glsl.find("n2h_level") != std::string::npos) {
    info.push_constant(gpu::shader::Type::int_t, "n2h_level");
  }
  info.compute_source_generated = glsl;

  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  const double t_compile_end = now_seconds();
  stats.compile_ms += t_compile_end - t_compile_start;
  r_shader_hit = false;

  if (shader == nullptr) {
    ShaderCacheEntry failed_entry;
    failed_entry.glsl = glsl;
    failed_entry.failed = true;
    failed_entry.target_count = target_count;
    failed_entry.image_count = image_count;
    failed_entry.pass_input_count = pass_input_count;
    g_shader_cache[key] = std::move(failed_entry);
    fprintf(stderr, "[Texture GPU] Shader compilation failed (%s)\n", r_error.c_str());
    r_fallback = TEX_EVAL_FALLBACK_COMPILE_ERROR;
    r_error = "GPU shader compilation failed";
    return nullptr;
  }

  ShaderCacheEntry new_entry;
  new_entry.shader = shader;
  new_entry.glsl = glsl;
  new_entry.target_count = target_count;
  new_entry.image_count = image_count;
  new_entry.pass_input_count = pass_input_count;
  new_entry.ssbo_binding = GPU_shader_get_ssbo_binding(shader, "params");
  if (rw_extents_ssbo) {
    new_entry.ext_ssbo_binding = GPU_shader_get_ssbo_binding(shader, "ff_extents");
    if (new_entry.ext_ssbo_binding < 0) {
      GPU_shader_free(shader);
      r_fallback = TEX_EVAL_FALLBACK_COMPILE_ERROR;
      r_error = "Flood Fill Gradient extents SSBO binding missing";
      return nullptr;
    }
  }
  new_entry.image_bindings.resize(target_count);
  for (int t = 0; t < target_count && t < 64; t++) {
    new_entry.image_bindings[t] = GPU_shader_get_sampler_binding(shader, kOutputNames[t].c_str());
  }
  new_entry.sampler_bindings.resize(image_count);
  for (int i = 0; i < image_count && i < 64; i++) {
    new_entry.sampler_bindings[i] = GPU_shader_get_sampler_binding(shader, kSourceNames[i].c_str());
  }
  new_entry.pass_sampler_bindings.resize(pass_input_count);
  for (int i = 0; i < pass_input_count && i < 64; i++) {
    new_entry.pass_sampler_bindings[i] = GPU_shader_get_sampler_binding(shader, kPassNames[i].c_str());
  }
  new_entry.first_target_r32f = first_target_r32f;
  new_entry.last_use = ++g_cache_tick;

  if (g_shader_cache.size() >= TEX_GPU_CACHE_MAX_ENTRIES) {
    auto victim = g_shader_cache.begin();
    for (auto it2 = g_shader_cache.begin(); it2 != g_shader_cache.end(); ++it2) {
      if (it2->second.last_use < victim->second.last_use) {
        victim = it2;
      }
    }
    if (victim->second.shader != nullptr) {
      free_entry_resources(victim->second);
    }
    g_shader_cache.erase(victim);
  }
  auto res = g_shader_cache.emplace(key, std::move(new_entry));
  return &res.first->second;
}

gpu::Texture *create_source_image_texture(const GImageSource &src, bool &r_success)
{
  r_success = true;
  const float zero_pixel[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  ImBuf *ibuf = nullptr;
  if (src.ima != nullptr) {
    ibuf = BKE_image_acquire_ibuf(src.ima, const_cast<ImageUser *>(&src.iuser), nullptr);
    if (ibuf != nullptr && ibuf->float_data() == nullptr) {
      BLI_thread_lock(LOCK_IMAGE);
      if (ibuf->float_data() == nullptr) {
        IMB_float_from_byte(ibuf);
      }
      BLI_thread_unlock(LOCK_IMAGE);
    }
  }
  const float *data = (ibuf != nullptr) ? ibuf->float_data() : nullptr;
  gpu::Texture *texture = nullptr;
  if (data != nullptr && ibuf->x > 0 && ibuf->y > 0) {
    texture = GPU_texture_create_2d("tex_gpu_image",
                                    uint(ibuf->x),
                                    uint(ibuf->y),
                                    1,
                                    gpu::TextureFormat::SFLOAT_32_32_32_32,
                                    GPU_TEXTURE_USAGE_SHADER_READ,
                                    data);
  }
  if (ibuf != nullptr) {
    BKE_image_release_ibuf(src.ima, ibuf, nullptr);
  }
  if (texture == nullptr) {
    texture = GPU_texture_create_2d("tex_gpu_image_empty",
                                    1,
                                    1,
                                    1,
                                    gpu::TextureFormat::SFLOAT_32_32_32_32,
                                    GPU_TEXTURE_USAGE_SHADER_READ,
                                    zero_pixel);
  }
  if (texture == nullptr) {
    r_success = false;
  }
  return texture;
}

bool dispatch_fast_pointwise(bNodeTree &ntree,
                             Span<TexEvalTarget> targets,
                             const TexEvalOptions &options,
                             float *const *r_rects,
                             Span<TargetCacheMeta> metas,
                             const tex_gpu_graph::RevisionTable &table,
                             TexEvalStats &stats,
                             bool &r_shader_hits,
                             std::string &r_error,
                             int &r_fallback)
{
  ProgramBuilder builder(ntree);
  if (!builder.build(targets)) {
    r_fallback = builder.fallback;
    r_error = builder.error;
    return false;
  }
  builder.set_pass_contract_size(options.full_width > 0 ? options.full_width : options.width,
                                 options.full_height > 0 ? options.full_height : options.height);
  CodeGenerator gen(builder);
  const std::string glsl = gen.generate_compute();
  if (const char *dump_dir = std::getenv("TEXTURE_GPU_DUMP_GLSL")) {
    char path[512];
    SNPRINTF(path, "%spass_fast.glsl", dump_dir);
    if (FILE *dump_file = fopen(path, "wb")) {
      fwrite(glsl.data(), 1, glsl.size(), dump_file);
      fclose(dump_file);
    }
  }
  stats.nodes_evaluated = int(builder.nodes.size());

  bool shader_hit = false;
  ShaderCacheEntry *entry = acquire_shader(
      glsl, int(targets.size()), int(builder.images.size()), 0, stats, shader_hit, r_fallback, r_error);
  if (entry == nullptr) {
    return false;
  }
  r_shader_hits = shader_hit;

  std::vector<float> buffer;
  fill_param_buffer(options, builder.params, buffer);
  gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
      buffer.size() * sizeof(float), buffer.data(), GPU_USAGE_STATIC, "tex_gpu_params");
  if (ssbo == nullptr) {
    r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
    r_error = "Failed to create GPU parameter buffer";
    return false;
  }

  std::vector<tex_gpu_pool::AcquiredTexture> leases(size_t(targets.size()));
  std::vector<gpu::Texture *> source_textures(builder.images.size(), nullptr);
  bool success = true;
  double peak_bytes = 0.0;
  TexProfilerSession *prof = tex_profiler_get_thread_session();
  const int prof_node_count = int(builder.nodes.size());
  if (prof != nullptr && prof_node_count == 1 && builder.nodes[0].node != nullptr) {
    const char *key = builder.nodes[0].profiler_key.c_str();
    tex_profiler_node_begin(prof, key, builder.nodes[0].node->name, builder.nodes[0].node->idname);
  }
  const double t_eval_start = now_seconds();
  for (int t = 0; t < targets.size(); t++) {
    const tex_gpu_graph::ImageContract &contract = metas[t].contract;
    tex_gpu_pool::TextureExtent extent;
    std::string extent_err;
    if (!tex_gpu_pool::image_storage_extent(contract, &extent, &extent_err)) {
      success = false;
      break;
    }
    const tex_gpu_pool::GpuFormat format = tex_gpu_pool::gpu_format_from_contract(contract);
    tex_gpu_pool::PoolStatus status;
    const std::string dbg = "tex_gpu_target_" + std::to_string(t);
    if (!g_texture_pool->acquire(format,
                                 extent.width,
                                 extent.height,
                                 dbg.c_str(),
                                 &leases[size_t(t)],
                                 &status))
    {
      r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
      r_error = "GPU texture pool: " + status.message;
      success = false;
      break;
    }
    peak_bytes += double(leases[size_t(t)].bytes);
  }
  if (success) {
    for (int i = 0; i < builder.images.size(); i++) {
      source_textures[size_t(i)] = create_source_image_texture(builder.images[i], success);
      if (!success) {
        break;
      }
    }
  }

  if (success) {
    GPU_shader_bind(entry->shader);
    GPU_storagebuf_bind(ssbo, entry->ssbo_binding);
    for (int t = 0; t < targets.size(); t++) {
      GPU_texture_image_bind(static_cast<gpu::Texture *>(leases[size_t(t)].backend_handle),
                             entry->image_bindings[t]);
    }
    for (int i = 0; i < builder.images.size(); i++) {
      GPU_texture_bind(source_textures[size_t(i)], entry->sampler_bindings[i]);
    }
    const uint groups_x = (uint(options.width) + 7) / 8;
    const uint groups_y = (uint(options.height) + 7) / 8;
    GPU_compute_dispatch(entry->shader, groups_x, groups_y, 1);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                       GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
    GPU_finish();
    stats.eval_ms = now_seconds() - t_eval_start;

    const size_t pixel_count = size_t(options.width) * size_t(options.height);
    const double t_transfer_start = now_seconds();
    for (int t = 0; t < targets.size(); t++) {
      gpu::Texture *texture = static_cast<gpu::Texture *>(leases[size_t(t)].backend_handle);
      /* BF-P9: read directly into the consumer buffer. The allocating
       * overload added a full npix*16B host allocation plus a memcpy per
       * target (64 MiB temp + copy at 2048^2) on top of the transfer. */
      if (GPU_texture_read_size_get(texture, GPU_DATA_FLOAT, 0) !=
          pixel_count * 4 * sizeof(float)) {
        success = false;
        break;
      }
      GPU_texture_read(texture, GPU_DATA_FLOAT, 0, r_rects[t]);
    }
    stats.transfer_ms += now_seconds() - t_transfer_start;
  }

  GPU_storagebuf_unbind(ssbo);
  for (int i = 0; i < builder.images.size(); i++) {
    if (source_textures[size_t(i)] != nullptr) {
      GPU_texture_unbind(source_textures[size_t(i)]);
      GPU_texture_free(source_textures[size_t(i)]);
    }
  }
  GPU_storagebuf_free(ssbo);

  if (success) {
    bool r_ok = true;
    for (int t = 0; t < targets.size(); t++) {
      if (!leases[size_t(t)].valid()) {
        continue;
      }
      if (metas[t].cacheable && !metas[t].revision.empty()) {
        const uint64_t pid = store_cache_payload(
            metas[t].identity, table, metas[t].contract, leases[size_t(t)]);
        if (pid != 0) {
          leases[size_t(t)] = tex_gpu_pool::AcquiredTexture{};
        }
        else {
          g_texture_pool->release(leases[size_t(t)].id, nullptr);
          leases[size_t(t)] = tex_gpu_pool::AcquiredTexture{};
        }
      }
      else {
        g_texture_pool->release(leases[size_t(t)].id, nullptr);
        leases[size_t(t)] = tex_gpu_pool::AcquiredTexture{};
      }
    }
    (void)r_ok;
  }
  else {
    for (auto &lease : leases) {
      if (lease.valid()) {
        g_texture_pool->release(lease.id, nullptr);
      }
    }
    r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
    if (r_error.empty()) {
      r_error = "GPU evaluation failed";
    }
    if (prof != nullptr && prof_node_count == 1 && builder.nodes[0].node != nullptr) {
      const char *key = builder.nodes[0].profiler_key.c_str();
      tex_profiler_node_end(prof, key, 0.0, 0.0, false, true);
    }
    return false;
  }
  stats.vram_mb = float(peak_bytes / (1024.0 * 1024.0));
  if (prof != nullptr) {
    const double per_compile = prof_node_count > 0 ? stats.compile_ms / prof_node_count : 0.0;
    for (const auto &cn : builder.nodes) {
      if (cn.node == nullptr) {
        continue;
      }
      const char *key = cn.profiler_key.c_str();
      tex_profiler_node_set_info(prof, key, cn.node->name, cn.node->idname);
      tex_profiler_node_set_backend(prof, key, TEX_PROF_BACKEND_GPU, 0, nullptr);
      tex_profiler_node_add_shader(prof, key, shader_hit, per_compile);
      tex_profiler_node_set_resolution(prof, key, options.width, options.height);
    }
    if (prof_node_count == 1 && builder.nodes[0].node != nullptr) {
      const char *key = builder.nodes[0].profiler_key.c_str();
      const double ms = tex_profiler_node_end(prof, key, 0.0, 0.0, true, false);
      for (const auto &group : builder.nodes[0].profiler_groups) {
        tex_profiler_add_group_time(prof, group, ms, TEX_PROF_BACKEND_GPU, false);
      }
    }
    else if (prof_node_count > 1) {
      /* Fused pointwise graph: individual node cost is not separable, expose the shared
       * dispatch cost split evenly and flag the rows as shared. */
      const double share = stats.eval_ms / double(prof_node_count);
      for (const auto &cn : builder.nodes) {
        if (cn.node == nullptr) {
          continue;
        }
        const char *key = cn.profiler_key.c_str();
        tex_profiler_node_set_info(prof, key, cn.node->name, cn.node->idname);
        tex_profiler_node_end(prof, key, share, 0.0, false, true);
        for (const auto &group : cn.profiler_groups) {
          tex_profiler_add_group_time(prof, group, share, TEX_PROF_BACKEND_GPU, true);
        }
      }
    }
  }
  return true;
}

bool dispatch_multipass_plan(bNodeTree &ntree,
                             const tex_gpu_graph::Plan &plan,
                             const std::vector<const bNode *> &plan_nodes,
                             const std::vector<std::string> &profiler_keys,
                             const std::vector<std::string> &node_keys,
                             const Span<TexEvalTarget> targets,
                             const TexEvalOptions &options,
                             float *const *r_rects,
                             Span<TargetCacheMeta> metas,
                             const tex_gpu_graph::RevisionTable &table,
                             TexEvalStats &stats,
                             bool &r_shader_hits,
                             std::string &r_error,
                             int &r_fallback)
{
  if (std::getenv("TEXTURE_GPU_DEBUG_PLAN") != nullptr) {
    fprintf(stderr, "[Texture GPU] plan:\n%s", tex_gpu_graph::plan_to_string(plan).c_str());
  }
  bool any_allocation_failure = false;
  int attempts = 2;
  for (int attempt = 0; attempt < attempts; attempt++) {
    any_allocation_failure = false;
    stats.eval_ms = 0.0;
    stats.transfer_ms = 0.0;
    stats.vram_mb = 0.0f;
    r_shader_hits = true;
    bool compiled_any = false;

    if (attempt > 0) {
      evict_cache_payloads(0);
      if (g_texture_pool) {
        g_texture_pool->trim_cache();
      }
    }
    tex_gpu_pool::PlanTextureAllocator allocator;
    tex_gpu_pool::PoolStatus pool_status;
    if (!allocator.init(plan, *g_texture_pool, &pool_status)) {
      if (pool_status.code == tex_gpu_pool::PoolError::BudgetExceeded ||
          pool_status.code == tex_gpu_pool::PoolError::AllocationFailed)
      {
        any_allocation_failure = true;
        continue;
      }
      r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
      r_error = "Plan allocator init: " + pool_status.message;
      return false;
    }

    /* Intermediate cache planning (BF-P8). An image is eligible when at least one side
     * of the producer->consumer edge is a materialized (non-Pointwise) pass: either the
     * producer pass is Global/Neighborhood (its result is expensive and an edit
     * downstream, e.g. Levels or a final Mix, must not force its recomputation), or a
     * consumer is Global/Neighborhood (the pointwise chain feeding it is the costly
     * part to repeat). Pure Pointwise->Pointwise edges stay uncached. Keys use the
     * flat-graph node keys (with the group-instance suffix), never a bare identifier:
     * inner-node identifiers repeat across group instances and can collide with root
     * identifiers, which would alias a foreign revision. A pass is restored from cache
     * when every needed output has a hit; backward propagation then marks only the
     * passes actually required, so upstream chains of restored images are not
     * dispatched at all. Textures are still begun/ended for every pass, as the plan
     * allocator expects the full pass sequence. */
    const bool intermediate_cache_enabled =
        std::getenv("TEXTURE_GPU_NO_INTERMEDIATE_CACHE") == nullptr &&
        g_cache_budget_bytes > 0 && node_keys.size() == plan_nodes.size();
    std::unordered_map<int, std::string> eligible_revision;
    std::unordered_map<int, std::string> eligible_key;
    std::unordered_set<int> stored_this_eval;
    if (intermediate_cache_enabled) {
      std::unordered_set<int> consumed_images;
      std::unordered_map<int, tex_gpu_graph::OpClass> producer_pass_kind;
      std::unordered_map<int, bool> consumer_is_materialized;
      for (const tex_gpu_graph::Pass &candidate : plan.passes) {
        for (const int output : candidate.outputs) {
          producer_pass_kind[output] = candidate.kind;
        }
        for (const tex_gpu_graph::PassInput &input : candidate.inputs) {
          consumed_images.insert(input.image);
          if (candidate.kind != tex_gpu_graph::OpClass::Pointwise) {
            consumer_is_materialized[input.image] = true;
          }
        }
      }
      for (const int image_id : consumed_images) {
        if (image_id < 0 || image_id >= int(plan.images.size())) {
          continue;
        }
        const tex_gpu_graph::ImageHandle &image = plan.images[size_t(image_id)];
        if (image.is_target || image.node < 0 ||
            image.node >= int(plan_nodes.size()))
        {
          continue;
        }
        const auto prod_kind = producer_pass_kind.find(image_id);
        const bool producer_materialized = prod_kind != producer_pass_kind.end() &&
                                           prod_kind->second != tex_gpu_graph::OpClass::Pointwise;
        const bool consumer_materialized = consumer_is_materialized.contains(image_id);
        if (!producer_materialized && !consumer_materialized) {
          continue;
        }
        const tex_gpu_graph::ImageContract &contract = image.contract;
        const size_t bytes = size_t(contract.width) * contract.height * 16;
        if (contract.halo != 0 || contract.channels != tex_gpu_graph::Channels::RGBA ||
            contract.precision != tex_gpu_graph::Precision::Float32 ||
            bytes < 1024 * 1024 || bytes > g_cache_budget_bytes / 2)
        {
          continue;
        }
        const std::string &node_key = node_keys[size_t(image.node)];
        if (node_key.empty()) {
          continue;
        }
        const std::string revision = table.revision(node_key, image.socket);
        if (revision.empty()) {
          continue;
        }
        eligible_revision[image_id] = revision;
        eligible_key[image_id] = node_key + ":" + std::to_string(image.socket);
      }
    }
    std::vector<char> image_hit(plan.images.size(), 0);
    std::vector<char> image_needed(plan.images.size(), 0);
    std::vector<char> pass_needed(plan.passes.size(), 0);
    std::vector<char> pass_restore(plan.passes.size(), 0);
    for (const int target : plan.targets) {
      if (target >= 0 && target < int(image_needed.size())) {
        image_needed[size_t(target)] = 1;
      }
    }
    for (const auto &item : eligible_revision) {
      if (intermediate_cache_lookup(eligible_key[item.first],
                                    item.second,
                                    plan.images[size_t(item.first)].contract) != nullptr)
      {
        image_hit[size_t(item.first)] = 1;
      }
    }
    for (int pass_index = int(plan.passes.size()) - 1; pass_index >= 0; pass_index--) {
      const tex_gpu_graph::Pass &candidate = plan.passes[size_t(pass_index)];
      bool any_needed = false;
      bool all_needed_hit = true;
      for (const int image_id : candidate.outputs) {
        if (image_id >= 0 && image_id < int(image_needed.size()) &&
            image_needed[size_t(image_id)])
        {
          any_needed = true;
          if (!image_hit[size_t(image_id)]) {
            all_needed_hit = false;
          }
        }
      }
      if (!any_needed) {
        continue;
      }
      pass_needed[size_t(pass_index)] = 1;
      if (all_needed_hit) {
        pass_restore[size_t(pass_index)] = 1;
        continue;
      }
      for (const tex_gpu_graph::PassInput &input : candidate.inputs) {
        if (input.image >= 0 && input.image < int(image_needed.size())) {
          image_needed[size_t(input.image)] = 1;
        }
      }
    }
    const double t_eval_start = now_seconds();
    bool success = true;
    TexProfilerSession *prof = tex_profiler_get_thread_session();
    const bool *stop = tex_eval_get_cancel_source();
    /* BF-P4: Flood Fill analysis shared between equivalent instances within
     * this single evaluation only. Key = resolution + connectivity +
     * tileable + the exact binarized foreground bytes (full memcmp on the
     * stored mask, no hash-only shortcut), so different thresholds or
     * masks can never alias. Bounded FIFO (<=4, <=4096^2): labels/regions
     * live only for the duration of this evaluation. */
    struct FFSharedEntry {
      int w = 0, h = 0;
      bool eight = false, tile = false;
      std::vector<uint8_t> fg;
      texture_flood_fill::FloodFillData analysis;
    };
    std::vector<FFSharedEntry> ff_shared;
    for (int pass_index = 0; pass_index < int(plan.passes.size()) && success; pass_index++) {
      /* A newer Viewer request can supersede this graph while it owns the GPU context. */
      if (stop && *stop) {
        allocator.abort();
        r_error = "Texture evaluation cancelled";
        return false;
      }
      const double prof_pass_start = now_seconds();
      if (!allocator.begin_pass(pass_index, &pool_status)) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "Pass texture allocation: " + pool_status.message;
        if (pool_status.code == tex_gpu_pool::PoolError::BudgetExceeded ||
            pool_status.code == tex_gpu_pool::PoolError::AllocationFailed)
        {
          any_allocation_failure = true;
        }
        allocator.abort();
        success = false;
        break;
      }
      const tex_gpu_graph::Pass &pass = plan.passes[size_t(pass_index)];
      if (pass.outputs.empty() || !pass_needed[size_t(pass_index)]) {
        if (!allocator.end_pass(pass_index, &pool_status)) {
          allocator.abort();
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = pool_status.message;
          return false;
        }
        continue;
      }
      if (pass_restore[size_t(pass_index)]) {
        for (const int image_id : pass.outputs) {
          if (!image_needed[size_t(image_id)]) {
            continue;
          }
          const auto *lease = allocator.image_texture(image_id);
          IntermediateCacheEntry *entry = intermediate_cache_lookup(
              eligible_key[image_id],
              eligible_revision[image_id],
              plan.images[size_t(image_id)].contract);
          if (!lease || entry == nullptr) {
            allocator.abort();
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Missing cached intermediate texture";
            return false;
          }
          GPU_texture_copy(static_cast<gpu::Texture *>(lease->backend_handle),
                           entry->texture);
          if (prof && !profiler_keys.empty()) {
            const int producer_node = plan.images[size_t(image_id)].node;
            if (producer_node >= 0 && producer_node < int(profiler_keys.size())) {
              tex_profiler_node_add_cache(prof,
                                          profiler_keys[size_t(producer_node)].c_str(),
                                          1,
                                          0);
            }
          }
        }
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
        if (!allocator.end_pass(pass_index, &pool_status)) {
          allocator.abort();
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = pool_status.message;
          return false;
        }
        continue;
      }
      {
        /* Populate the intermediate cache with this pass inputs before dispatching,
         * while their leases are still live. Hits were restored at their producer
         * pass, so their leases already hold the cached pixels. Any consumer kind is
         * eligible here; eligibility was already filtered during planning. Each image
         * is stored once per evaluation. */
        bool stored_any = false;
        for (const tex_gpu_graph::PassInput &input : pass.inputs) {
          const auto found = eligible_revision.find(input.image);
          if (found == eligible_revision.end() || image_hit[size_t(input.image)] ||
              stored_this_eval.contains(input.image))
          {
            continue;
          }
          const auto *lease = allocator.image_texture(input.image);
          if (!lease) {
            allocator.abort();
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Missing pass input for intermediate cache";
            return false;
          }
          intermediate_cache_store(eligible_key[input.image],
                                   found->second,
                                   plan.images[size_t(input.image)].contract,
                                   static_cast<gpu::Texture *>(lease->backend_handle));
          stored_this_eval.insert(input.image);
          stored_any = true;
          if (prof && !profiler_keys.empty()) {
            const int producer_node = plan.images[size_t(input.image)].node;
            if (producer_node >= 0 && producer_node < int(profiler_keys.size())) {
              tex_profiler_node_add_cache(prof,
                                          profiler_keys[size_t(producer_node)].c_str(),
                                          0,
                                          1);
            }
          }
        }
        if (stored_any) {
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
        }
      }
      if (std::getenv("TEXTURE_GPU_DEBUG_PLAN") != nullptr) {
        for (const int image_id : pass.outputs) {
          const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
          fprintf(stderr,
                  "[Texture GPU] pass %d image %d extent %dx%d\n",
                  pass_index,
                  image_id,
                  tex ? tex->width : -1,
                  tex ? tex->height : -1);
        }
      }
      const tex_gpu_graph::ImageContract &first_contract =
          plan.images[size_t(pass.outputs[0])].contract;
      ProgramBuilder builder(ntree);
      builder.set_pass_contract_size(first_contract.width, first_contract.height);
      if (!builder.build_pass(plan, pass_index, plan_nodes, targets)) {
        r_fallback = builder.fallback;
        r_error = builder.error;
        allocator.abort();
        success = false;
        break;
      }

      auto profile_completed_pass = [&]() {
        if (prof != nullptr && !builder.nodes.is_empty()) {
          /* Pass window (allocation, host build/compile and dispatch up to the
           * dispatch branches' own GPU_finish before end_pass). */
          const double pass_ms = now_seconds() - prof_pass_start;
          /* Attribute a pass only to its producer node(s) (#Pass::nodes). Pointwise
           * nodes fused upstream into a Global/Neighborhood pass have no individual
           * timing: they count one evaluation for this dispatch but 0 ms (shared),
           * never a share of the producer's pass. A multi-node fusible Pointwise pass
           * likewise has no per-node measurement, so its cost is shared (0 self_ms)
           * instead of being split evenly. A single-node pass owns its full time. */
          const bool is_pointwise = pass.kind == tex_gpu_graph::OpClass::Pointwise;
          const bool single_attributable = builder.nodes.size() == 1 || !is_pointwise;
          std::vector<std::string> producers;
          if (!is_pointwise) {
            for (const int idx : pass.nodes) {
              if (idx >= 0 && idx < int(plan_nodes.size()) && plan_nodes[size_t(idx)] != nullptr) {
                producers.push_back(profiler_keys[size_t(idx)]);
              }
            }
          }
          const double producer_share = (producers.empty() && builder.nodes.size() == 1) ?
                                            pass_ms :
                                        (!producers.empty() && single_attributable) ?
                                            pass_ms / double(producers.size()) :
                                            0.0;
          std::vector<std::string> credited_group_keys;
          for (const auto &cn : builder.nodes) {
            if (cn.node == nullptr) {
              continue;
            }
            const char *key = cn.profiler_key.c_str();
            tex_profiler_node_set_info(prof, key, cn.node->name, cn.node->idname);
            tex_profiler_node_set_backend(prof, key, TEX_PROF_BACKEND_GPU, 0, nullptr);
            tex_profiler_node_set_resolution(prof, key, options.width, options.height);
            /* Single counting point: one evaluation (and one sample set) per node
             * per actually dispatched pass containing it. */
            tex_profiler_node_add_evaluation(prof, key, 1, false);
            tex_profiler_node_add_samples(
                prof, key, int64_t(options.width) * options.height, options.width, options.height);
            const bool is_producer =
                std::find(producers.begin(), producers.end(), cn.profiler_key) != producers.end();
            /* Only producers carry pass time, split between them. Previously every
             * fused non-producer also received the full pass_ms, counting the same
             * wall time once per fused node (inflating node rankings and session
             * totals). Non-producers are fused/shared: 0 ms, as for pointwise. */
            const double self_ms = (is_producer || builder.nodes.size() == 1) ? producer_share :
                                                                              0.0;
            const bool shared = self_ms == 0.0;
            tex_profiler_node_end(prof, key, self_ms, 0.0, false, shared);
            if (self_ms > 0.0) {
              for (const auto &group : cn.profiler_groups) {
                if (std::find(credited_group_keys.begin(), credited_group_keys.end(), group.key) ==
                    credited_group_keys.end())
                {
                  credited_group_keys.push_back(group.key);
                  tex_profiler_add_group_time(prof, group, pass_ms, TEX_PROF_BACKEND_GPU, false);
                }
              }
            }
          }
        }
      };

      std::vector<PassOutputSpec> outputs;
      outputs.reserve(pass.outputs.size());
      for (const int image_id : pass.outputs) {
        const tex_gpu_graph::ImageHandle &handle = plan.images[size_t(image_id)];
        const int local = builder.local_node_index_for_plan_request(handle.node);
        if (local < 0 || handle.node < 0 || handle.node >= int(plan_nodes.size())) {
          r_fallback = TEX_EVAL_FALLBACK_UNSUPPORTED_NODE;
          r_error = "Pass output node was not compiled";
          allocator.abort();
          success = false;
          break;
        }
        const bNode *producer = plan_nodes[size_t(handle.node)];
        VType source_type = VType::Color;
        int out_i = 0;
        for (const bNodeSocket &sock : producer->outputs) {
          if (out_i == handle.socket) {
            if (!vtype_from_socket(sock.type, source_type)) {
              source_type = VType::Color;
            }
            break;
          }
          out_i++;
        }
        PassOutputSpec spec;
        spec.plan_image = image_id;
        spec.local_node = local;
        spec.out_socket = handle.socket;
        spec.halo = handle.contract.halo;
        spec.source_type = source_type;
        spec.is_target = handle.is_target;
        if (handle.is_target) {
          for (int j = 0; j < int(plan.targets.size()); j++) {
            if (plan.targets[size_t(j)] == image_id && j < int(metas.size())) {
              spec.target_channel = metas[j].target_channel;
              break;
            }
          }
        }
        outputs.push_back(spec);
      }
      if (!success) {
        break;
      }

      if (std::getenv("TEXTURE_GPU_DEBUG_PLAN") != nullptr) {
        fprintf(stderr,
                "[Texture GPU] pass %d kind=%d outputs=%zu pass_inputs=%zu\n",
                pass_index,
                int(pass.kind),
                outputs.size(),
                builder.pass_inputs.size());
        for (const PassOutputSpec &spec : outputs) {
          fprintf(stderr,
                  "  out image=%d local=%d sock=%d halo=%d src_type=%d target=%d\n",
                  spec.plan_image,
                  spec.local_node,
                  spec.out_socket,
                  spec.halo,
                  int(spec.source_type),
                  int(spec.is_target));
        }
        for (int pi = 0; pi < builder.pass_inputs.size(); pi++) {
          const GPassInput &pin = builder.pass_inputs[pi];
          fprintf(stderr,
                  "  in %d image=%d halo=%d read=%d interp=%d ext=%d src_type=%d\n",
                  pi,
                  pin.plan_image,
                  pin.halo,
                  pin.read,
                  pin.interpolation,
                  pin.ext_x,
                  int(pin.source_type));
        }
      }
      const bool blur_pass = pass.kind == tex_gpu_graph::OpClass::Global &&
                             pass.nodes.size() == 1 && pass.nodes[0] >= 0 &&
                             pass.nodes[0] < int(plan_nodes.size()) &&
                             plan_nodes[size_t(pass.nodes[0])] != nullptr &&
                             plan_nodes[size_t(pass.nodes[0])]->type_legacy ==
                                 TEX_NODE_BLUR;
      bool blur_ok = false;
      if (blur_pass) {
        const bNode *blur_node = plan_nodes[size_t(pass.nodes[0])];
        const int filter = texture_blur::filter_is_valid(blur_node->custom1) ?
                               blur_node->custom1 :
                               int(texture_blur::BlurFilter::FastGauss);
        const bool separable = texture_blur::blur_uses_separable(
            filter, (blur_node->custom2 & TEX_BLUR_SEPARABLE_ON) != 0);
        bool halo_zero = true;
        for (size_t k = 0; k < pass.outputs.size(); k++) {
          if (plan.images[size_t(pass.outputs[k])].contract.halo != 0) {
            halo_zero = false;
            break;
          }
        }
        const CNode *bcn = nullptr;
        for (const CNode &cand : builder.nodes) {
          if (cand.node == blur_node) {
            bcn = &cand;
            break;
          }
        }
        if (separable && halo_zero && bcn != nullptr && bcn->outputs.size() == 1 &&
            bcn->inputs.size() >= 3 && bcn->inputs[0].is_pass_input)
        {
          const bool const_radius = bcn->inputs[1].is_const && bcn->inputs[2].is_const;
          /* Keep shader source stable while dragging Size. Store both tap counts before
           * the two packed weight tables so the Y offset can vary at runtime. */
          const int weights_off = int(builder.params.size());
          if (const_radius) {
            builder.params.append(0.0f);
            builder.params.append(0.0f);
            auto axis_weights = [&](const CInput &in, const int extent, const int axis) {
              const float su = texture_blur::clamp_blur_size_uv(builder.params[in.slot]);
              const float radius = su * float(std::max(extent, 1));
              const int n = texture_blur::blur_axis_tap_count(radius);
              builder.params[weights_off + axis] = float(n);
              std::vector<float> table;
              if (n == 0) {
                table.push_back(1.0f);
              }
              else {
                const float w0 = texture_blur::filter_weight(filter, 0.0f);
                float sum = w0;
                for (int i = 1; i <= n; i++) {
                  sum += 2.0f * texture_blur::filter_weight(filter, float(i) / radius);
                }
                table.push_back(w0 / sum);
                for (int i = 1; i <= n; i++) {
                  table.push_back(texture_blur::filter_weight(filter, float(i) / radius) / sum);
                }
              }
              for (const float w : table) {
                builder.params.append(w);
              }
            };
            axis_weights(bcn->inputs[1], int(options.width), 0);
            axis_weights(bcn->inputs[2], int(options.height), 1);
          }
          CodeGenerator gen1(builder);
          const std::string glsl1 = gen1.generate_blur_pass_stage1(
              filter, const_radius, weights_off);
          CodeGenerator gen2(builder);
          const std::string glsl2 = gen2.generate_blur_pass_stage2(
              filter, const_radius, weights_off, outputs);
          stats.nodes_evaluated += int(builder.nodes.size());
          bool hit1 = false;
          bool hit2 = false;
          ShaderCacheEntry *entry1 = acquire_shader(glsl1,
                                                    1,
                                                    0,
                                                    int(builder.pass_inputs.size()),
                                                    stats,
                                                    hit1,
                                                    r_fallback,
                                                    r_error);
          if (entry1 == nullptr) {
            allocator.abort();
            success = false;
            break;
          }
          ShaderCacheEntry *entry2 = acquire_shader(glsl2,
                                                    int(outputs.size()),
                                                    0,
                                                    int(builder.pass_inputs.size()) + 1,
                                                    stats,
                                                    hit2,
                                                    r_fallback,
                                                    r_error);
          if (entry2 == nullptr) {
            allocator.abort();
            success = false;
            break;
          }
          if (!hit1 || !hit2) {
            compiled_any = true;
          }
          std::vector<float> buffer;
          fill_param_buffer(options, builder.params, buffer);
          gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(buffer.size() * sizeof(float),
                                                            buffer.data(),
                                                            GPU_USAGE_STATIC,
                                                            "tex_blur_params");
          const int bw = std::max(options.width, 1);
          const int bh = std::max(options.height, 1);
          gpu::Texture *scratch = GPU_texture_create_2d("tex_blur_scratch",
                                                        uint(bw),
                                                        uint(bh),
                                                        1,
                                                        gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                        GPU_TEXTURE_USAGE_GENERAL,
                                                        nullptr);
          blur_ok = ssbo != nullptr && scratch != nullptr;
          if (!blur_ok) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Blur scratch allocation failed";
          }
          auto dispatch_rows = [](gpu::Shader *shader, uint x, uint y, uint batch) {
            for (uint row = 0; row < y; row += batch) {
              GPU_shader_uniform_1i(shader, "tex_row_offset", int(row * 8));
              GPU_compute_dispatch(shader, x, std::min(batch, y - row), 1);
              if (row + batch < y) {
                GPU_finish();
              }
            }
          };
          const uint groups_x = (uint(bw) + 7) / 8;
          const uint groups_y = (uint(bh) + 7) / 8;
          if (blur_ok) {
            GPU_shader_bind(entry1->shader);
            GPU_storagebuf_bind(ssbo, entry1->ssbo_binding);
            GPU_texture_image_bind(scratch, entry1->image_bindings[0]);
            for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
              const int image_id = builder.pass_inputs[int(i)].plan_image;
              const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
              if (tex == nullptr) {
                blur_ok = false;
                break;
              }
              GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                               entry1->pass_sampler_bindings[int(i)]);
            }
            if (blur_ok) {
              dispatch_rows(entry1->shader, groups_x, groups_y, 2);
            }
            GPU_shader_unbind();
            GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE |
                               GPU_BARRIER_SHADER_IMAGE_ACCESS |
                               GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
            GPU_finish();
          }
          if (blur_ok) {
            GPU_shader_bind(entry2->shader);
            GPU_storagebuf_bind(ssbo, entry2->ssbo_binding);
            for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
              const int image_id = builder.pass_inputs[int(i)].plan_image;
              const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
              if (tex == nullptr) {
                blur_ok = false;
                break;
              }
              GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                               entry2->pass_sampler_bindings[int(i)]);
            }
            if (blur_ok) {
              GPU_texture_bind(scratch,
                               entry2->pass_sampler_bindings[builder.pass_inputs.size()]);
            }
            for (size_t k = 0; k < pass.outputs.size() && blur_ok; k++) {
              const tex_gpu_pool::AcquiredTexture *tex =
                  allocator.image_texture(pass.outputs[k]);
              if (tex == nullptr) {
                blur_ok = false;
                break;
              }
              GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                     entry2->image_bindings[int(k)]);
            }
            if (blur_ok) {
              dispatch_rows(entry2->shader, groups_x, groups_y, 2);
            }
            GPU_shader_unbind();
            GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE |
                               GPU_BARRIER_SHADER_IMAGE_ACCESS |
                               GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
            GPU_finish();
          }
          if (scratch != nullptr) {
            GPU_texture_unbind(scratch);
            GPU_texture_free(scratch);
          }
          if (ssbo != nullptr) {
            GPU_storagebuf_unbind(ssbo);
            GPU_storagebuf_free(ssbo);
          }
          if (!blur_ok) {
            if (r_error.empty()) {
              r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
              r_error = "Blur GPU dispatch failed";
            }
            allocator.abort();
            success = false;
            break;
          }
          if (!allocator.end_pass(pass_index, &pool_status)) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Pass end: " + pool_status.message;
            allocator.abort();
            success = false;
            break;
          }
          profile_completed_pass();
          continue;
        }
      }
      const bool al_pass = pass.kind == tex_gpu_graph::OpClass::Global &&
                           pass.nodes.size() == 1 && pass.nodes[0] >= 0 &&
                           pass.nodes[0] < int(plan_nodes.size()) &&
                           plan_nodes[size_t(pass.nodes[0])] != nullptr &&
                           plan_nodes[size_t(pass.nodes[0])]->type_legacy ==
                               TEX_NODE_AUTO_LEVELS;
      if (al_pass) {
        /* Auto Levels (MSK04): three compute stages inside one Global pass.
         * Stage 1 reduces 8x8 blocks into two scratch textures (min/max RGB);
         * stage 2 reduces all blocks into two 1x1 global textures;
         * stage 3 normalizes every input pixel and writes every pass output. */
        const bNode *al_node = plan_nodes[size_t(pass.nodes[0])];
        const bool al_luminance = (al_node->custom1 & 1) == 0;
        const bool al_clamp = (al_node->custom2 & 1) != 0;
        CodeGenerator gen1(builder);
        const std::string glsl1 = gen1.generate_auto_levels_reduce(al_luminance);
        CodeGenerator gen2(builder);
        const std::string glsl2 = gen2.generate_auto_levels_finalize();
        CodeGenerator gen3(builder);
        const std::string glsl3 = gen3.generate_auto_levels_apply(outputs,
                                                                  al_luminance,
                                                                  al_clamp);
        stats.nodes_evaluated += int(builder.nodes.size());
        bool hit1 = false;
        bool hit2 = false;
        bool hit3 = false;
        ShaderCacheEntry *entry1 = acquire_shader(glsl1,
                                                  2,
                                                  0,
                                                  int(builder.pass_inputs.size()),
                                                  stats,
                                                  hit1,
                                                  r_fallback,
                                                  r_error);
        if (entry1 == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        ShaderCacheEntry *entry2 = acquire_shader(glsl2,
                                                  2,
                                                  0,
                                                  2,
                                                  stats,
                                                  hit2,
                                                  r_fallback,
                                                  r_error);
        if (entry2 == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        ShaderCacheEntry *entry3 = acquire_shader(glsl3,
                                                  int(outputs.size()),
                                                  0,
                                                  int(builder.pass_inputs.size()) + 2,
                                                  stats,
                                                  hit3,
                                                  r_fallback,
                                                  r_error);
        if (entry3 == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        if (!hit1 || !hit2 || !hit3) {
          compiled_any = true;
        }
        std::vector<float> buffer;
        fill_param_buffer(options, builder.params, buffer);
        gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(buffer.size() * sizeof(float),
                                                          buffer.data(),
                                                          GPU_USAGE_STATIC,
                                                          "tex_auto_levels_params");
        if (ssbo == nullptr) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Failed to create GPU parameter buffer";
          allocator.abort();
          success = false;
          break;
        }
        const int al_w = std::max(options.width, 1);
        const int al_h = std::max(options.height, 1);
        const int al_bw = (al_w + 7) / 8;
        const int al_bh = (al_h + 7) / 8;
        gpu::Texture *scratch_min = GPU_texture_create_2d("tex_auto_levels_min",
                                                          uint(al_bw),
                                                          uint(al_bh),
                                                          1,
                                                          gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                          GPU_TEXTURE_USAGE_GENERAL,
                                                          nullptr);
        gpu::Texture *scratch_max = GPU_texture_create_2d("tex_auto_levels_max",
                                                          uint(al_bw),
                                                          uint(al_bh),
                                                          1,
                                                          gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                          GPU_TEXTURE_USAGE_GENERAL,
                                                          nullptr);
        gpu::Texture *global_min = GPU_texture_create_2d("tex_auto_levels_gmin",
                                                         1,
                                                         1,
                                                         1,
                                                         gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                         GPU_TEXTURE_USAGE_GENERAL,
                                                         nullptr);
        gpu::Texture *global_max = GPU_texture_create_2d("tex_auto_levels_gmax",
                                                         1,
                                                         1,
                                                         1,
                                                         gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                         GPU_TEXTURE_USAGE_GENERAL,
                                                         nullptr);
        bool al_ok = scratch_min != nullptr && scratch_max != nullptr && global_min != nullptr &&
                     global_max != nullptr;
        if (!al_ok) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Auto Levels scratch texture allocation failed";
        }
        if (al_ok) {
          const uint groups_bx = (uint(al_bw) + 7) / 8;
          const uint groups_by = (uint(al_bh) + 7) / 8;
          GPU_shader_bind(entry1->shader);
          GPU_storagebuf_bind(ssbo, entry1->ssbo_binding);
          GPU_texture_image_bind(scratch_min, entry1->image_bindings[0]);
          GPU_texture_image_bind(scratch_max, entry1->image_bindings[1]);
          for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
            const int image_id = builder.pass_inputs[int(i)].plan_image;
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
            if (tex == nullptr) {
              al_ok = false;
              break;
            }
            GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                             entry1->pass_sampler_bindings[int(i)]);
          }
          if (al_ok) {
            GPU_compute_dispatch(entry1->shader, groups_bx, groups_by, 1);
          }
          GPU_shader_unbind();
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        }
        if (al_ok) {
          GPU_shader_bind(entry2->shader);
          GPU_storagebuf_bind(ssbo, entry2->ssbo_binding);
          GPU_texture_bind(scratch_min, entry2->pass_sampler_bindings[0]);
          GPU_texture_bind(scratch_max, entry2->pass_sampler_bindings[1]);
          GPU_texture_image_bind(global_min, entry2->image_bindings[0]);
          GPU_texture_image_bind(global_max, entry2->image_bindings[1]);
          GPU_compute_dispatch(entry2->shader, 1, 1, 1);
          GPU_shader_unbind();
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        }
        if (al_ok) {
          const uint groups_x = (uint(al_w) + 7) / 8;
          const uint groups_y = (uint(al_h) + 7) / 8;
          GPU_shader_bind(entry3->shader);
          GPU_storagebuf_bind(ssbo, entry3->ssbo_binding);
          for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
            const int image_id = builder.pass_inputs[int(i)].plan_image;
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
            if (tex == nullptr) {
              al_ok = false;
              break;
            }
            GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                             entry3->pass_sampler_bindings[int(i)]);
          }
          if (al_ok) {
            GPU_texture_bind(global_min,
                             entry3->pass_sampler_bindings[builder.pass_inputs.size()]);
            GPU_texture_bind(global_max,
                             entry3->pass_sampler_bindings[builder.pass_inputs.size() + 1]);
          }
          for (size_t k = 0; k < pass.outputs.size() && al_ok; k++) {
            const tex_gpu_pool::AcquiredTexture *tex =
                allocator.image_texture(pass.outputs[k]);
            if (tex == nullptr) {
              al_ok = false;
              break;
            }
            GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                   entry3->image_bindings[int(k)]);
          }
          if (al_ok) {
            GPU_compute_dispatch(entry3->shader, groups_x, groups_y, 1);
          }
          GPU_shader_unbind();
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        }
        for (gpu::Texture *tex : {scratch_min, scratch_max, global_min, global_max}) {
          if (tex != nullptr) {
            GPU_texture_unbind(tex);
            GPU_texture_free(tex);
          }
        }
        GPU_storagebuf_unbind(ssbo);
        GPU_storagebuf_free(ssbo);
        if (!al_ok) {
          if (r_error.empty()) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Auto Levels GPU dispatch failed";
          }
          allocator.abort();
          success = false;
          break;
        }
        if (!allocator.end_pass(pass_index, &pool_status)) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Pass end: " + pool_status.message;
          allocator.abort();
          success = false;
          break;
        }
        profile_completed_pass();
        continue;
      }
      const bool dt_pass = pass.kind == tex_gpu_graph::OpClass::Global &&
                           pass.nodes.size() == 1 && pass.nodes[0] >= 0 &&
                           pass.nodes[0] < int(plan_nodes.size()) &&
                           plan_nodes[size_t(pass.nodes[0])] != nullptr &&
                           plan_nodes[size_t(pass.nodes[0])]->type_legacy ==
                               TEX_NODE_DISTANCE_TRANSFORM &&
                           (plan_nodes[size_t(pass.nodes[0])]->custom2 & TEX_DT_DIFFERENT) == 0;
      if (dt_pass) {
        /* Distance Transform (DST01): two compute stages inside one Global pass.
         * Stage 1 writes the horizontal squared distance per pixel to a scratch texture;
         * stage 2 combines all rows into the exact Euclidean distance and writes every
         * pass output (normalization, target channel conversion included). */
        const bool nearest = std::any_of(
            outputs.begin(), outputs.end(), [](const PassOutputSpec &spec) {
              return spec.out_socket == 1;
            });
        const int dt_flags = builder.nodes[0].node->custom2;
        const bool refine = (dt_flags & (TEX_DT_SIGNED | TEX_DT_SUBPIXEL)) ==
                            (TEX_DT_SIGNED | TEX_DT_SUBPIXEL);
        const bool stage2_reads_inputs = nearest || refine;
        /* BF-P5 exact fast paths (same candidate values/tie-breaks as the reference scans):
         * stage 1 row-segmented when the threshold is constant; stage 2 divide-and-conquer
         * per column when non-tileable and only the Distance output is consumed. */
        const bool dt_fast1 = true;
        const bool dt_fast2 = !nearest && !refine;
        CodeGenerator gen1(builder);
        const std::string glsl1 = dt_fast1 ? gen1.generate_distance_transform_stage1_fast()
                                           : gen1.generate_distance_transform_stage1();
        CodeGenerator gen2(builder);
        const std::string glsl2 = dt_fast2
                                      ? gen2.generate_distance_transform_stage2_fast_column(outputs)
                                      : gen2.generate_distance_transform_stage2(outputs);
        stats.nodes_evaluated += int(builder.nodes.size());
        bool hit1 = false;
        bool hit2 = false;
        ShaderCacheEntry *entry1 = acquire_shader(glsl1,
                                                  1,
                                                  0,
                                                  int(builder.pass_inputs.size()),
                                                  stats,
                                                  hit1,
                                                  r_fallback,
                                                  r_error);
        if (entry1 == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        ShaderCacheEntry *entry2 = acquire_shader(glsl2,
                                                  int(outputs.size()),
                                                  0,
                                                  1 + (stage2_reads_inputs ? int(builder.pass_inputs.size()) : 0),
                                                  stats,
                                                  hit2,
                                                  r_fallback,
                                                  r_error);
        if (entry2 == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        if (!hit1 || !hit2) {
          compiled_any = true;
        }
        std::vector<float> buffer;
        fill_param_buffer(options, builder.params, buffer);
        gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
            buffer.size() * sizeof(float), buffer.data(), GPU_USAGE_STATIC, "tex_dst_params");
        if (ssbo == nullptr) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Failed to create GPU parameter buffer";
          allocator.abort();
          success = false;
          break;
        }
        const int dt_w = std::max(options.width, 1);
        const int dt_h = std::max(options.height, 1);
        gpu::Texture *scratch = GPU_texture_create_2d("tex_dst_scratch",
                                                       uint(dt_w),
                                                       uint(dt_h),
                                                       1,
                                                       gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                       GPU_TEXTURE_USAGE_GENERAL,
                                                       nullptr);
        bool dt_ok = scratch != nullptr;
        if (!dt_ok) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Distance Transform scratch texture allocation failed";
        }
        const uint groups_x = (uint(dt_w) + 7) / 8;
        const uint groups_y = (uint(dt_h) + 7) / 8;
        const uint groups1_x = dt_fast1 ? (uint(dt_h) + 7) / 8 : groups_x;
        const uint groups1_y = dt_fast1 ? 1 : groups_y;
        const uint groups2_x = dt_fast2 ? groups_x : groups_x;
        const uint groups2_y = dt_fast2 ? 1 : groups_y;
        if (dt_ok) {
          GPU_shader_bind(entry1->shader);
          GPU_storagebuf_bind(ssbo, entry1->ssbo_binding);
          GPU_texture_image_bind(scratch, entry1->image_bindings[0]);
          for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
            const int image_id = builder.pass_inputs[int(i)].plan_image;
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
            if (tex == nullptr) {
              dt_ok = false;
              break;
            }
            GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                             entry1->pass_sampler_bindings[int(i)]);
          }
          if (dt_ok) {
            GPU_compute_dispatch(entry1->shader, groups1_x, groups1_y, 1);
          }
          GPU_shader_unbind();
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        }
        if (dt_ok) {
          GPU_shader_bind(entry2->shader);
          GPU_storagebuf_bind(ssbo, entry2->ssbo_binding);
          GPU_texture_bind(scratch, entry2->pass_sampler_bindings[0]);
          if (stage2_reads_inputs) {
            for (int i = 0; i < builder.pass_inputs.size(); i++) {
              const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(
                  builder.pass_inputs[i].plan_image);
              if (tex == nullptr) {
                dt_ok = false;
                break;
              }
              GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                               entry2->pass_sampler_bindings[i + 1]);
            }
          }
          for (size_t k = 0; k < pass.outputs.size(); k++) {
            const tex_gpu_pool::AcquiredTexture *tex =
                allocator.image_texture(pass.outputs[k]);
            if (tex == nullptr) {
              dt_ok = false;
              break;
            }
            GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                   entry2->image_bindings[int(k)]);
          }
          if (dt_ok) {
            GPU_compute_dispatch(entry2->shader, groups2_x, groups2_y, 1);
          }
          GPU_shader_unbind();
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        }
        if (scratch != nullptr) {
          GPU_texture_unbind(scratch);
          GPU_texture_free(scratch);
        }
        GPU_storagebuf_unbind(ssbo);
        GPU_storagebuf_free(ssbo);
        if (!dt_ok) {
          if (r_error.empty()) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Distance Transform GPU dispatch failed";
          }
          allocator.abort();
          success = false;
          break;
        }
        if (!allocator.end_pass(pass_index, &pool_status)) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Pass end: " + pool_status.message;
          allocator.abort();
          success = false;
          break;
        }
        profile_completed_pass();
        continue;
      }
      const bool n2h_pass = pass.kind == tex_gpu_graph::OpClass::Global &&
                            pass.nodes.size() == 1 && pass.nodes[0] >= 0 &&
                            pass.nodes[0] < int(plan_nodes.size()) &&
                            plan_nodes[size_t(pass.nodes[0])] != nullptr &&
                            plan_nodes[size_t(pass.nodes[0])]->type_legacy ==
                                TEX_NODE_NORMAL_TO_HEIGHT;
      if (n2h_pass) {
        /* Normal to Height (PBR07): compute stages inside one Global pass.
         * Slopes/divergence, multigrid V-cycles, band downsampling, block statistics,
         * normalization and final Relief Balance application. */
        const bNode *n2h_node = plan_nodes[size_t(pass.nodes[0])];
        const int n2h_w = std::max(options.width, 1);
        const int n2h_h = std::max(options.height, 1);
        std::vector<int> n2h_lw;
        std::vector<int> n2h_lh;
        {
          int w = n2h_w;
          int h = n2h_h;
          while (true) {
            n2h_lw.push_back(w);
            n2h_lh.push_back(h);
            if (std::max(w, h) <= 2) {
              break;
            }
            w = std::max(1, (w + 1) / 2);
            h = std::max(1, (h + 1) / 2);
          }
        }
        const int n2h_levels = int(n2h_lw.size());
        if (n2h_levels > TEX_N2H_MAX_LEVELS) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Normal to Height domain exceeds supported multigrid depth";
          allocator.abort();
          success = false;
          break;
        }
        int n2h_bw[5];
        int n2h_bh[5];
        n2h_bw[0] = n2h_w;
        n2h_bh[0] = n2h_h;
        for (int k = 1; k < 5; k++) {
          n2h_bw[k] = std::max(1, (n2h_bw[k - 1] + 1) / 2);
          n2h_bh[k] = std::max(1, (n2h_bh[k - 1] + 1) / 2);
        }
        Vector<float> n2h_params = builder.params;
        const int n2h_rel_base = int(n2h_params.size());
        const int n2h_pbase = TEX_GPU_PARAM_BASE + n2h_rel_base;
        n2h_params.resize(size_t(n2h_rel_base + TEX_N2H_PARAM_COUNT), 0.0f);
        n2h_params[size_t(n2h_rel_base + TEX_N2H_LEVELS)] = float(n2h_levels);
        n2h_params[size_t(n2h_rel_base + TEX_N2H_TILE)] =
            (n2h_node->custom2 & TEX_TILE_ON) ? 1.0f : 0.0f;
        n2h_params[size_t(n2h_rel_base + TEX_N2H_OMEGA)] = 0.9f;
        /* custom2 bit 1 mirrors texture_normal_to_height::RELIEF_NORMALIZE. */
        n2h_params[size_t(n2h_rel_base + TEX_N2H_NORMALIZE)] =
            (n2h_node->custom2 & 0x2) ? 1.0f : 0.0f;
        n2h_params[size_t(n2h_rel_base + TEX_N2H_DIRECTX)] =
            (n2h_node->custom1 & 1) ? 1.0f : 0.0f;
        for (int l = 0; l < n2h_levels; l++) {
          n2h_params[size_t(n2h_rel_base + TEX_N2H_LEVEL_DIM + 2 * l)] =
              float(n2h_lw[size_t(l)]);
          n2h_params[size_t(n2h_rel_base + TEX_N2H_LEVEL_DIM + 2 * l + 1)] =
              float(n2h_lh[size_t(l)]);
        }
        for (int k = 0; k <= 4; k++) {
          n2h_params[size_t(n2h_rel_base + TEX_N2H_BAND_DIM + 2 * k)] = float(n2h_bw[k]);
          n2h_params[size_t(n2h_rel_base + TEX_N2H_BAND_DIM + 2 * k + 1)] = float(n2h_bh[k]);
        }
        std::vector<float> n2h_buffer;
        fill_param_buffer(options, n2h_params, n2h_buffer);

        CodeGenerator gen_slopes(builder);
        const std::string glsl_slopes = gen_slopes.generate_normal_to_height_slopes(n2h_pbase);
        CodeGenerator gen_relax(builder);
        const std::string glsl_relax = gen_relax.generate_normal_to_height_relax(n2h_pbase);
        CodeGenerator gen_restrict(builder);
        const std::string glsl_restrict = gen_restrict.generate_normal_to_height_restrict(
            n2h_pbase);
        CodeGenerator gen_prolong(builder);
        const std::string glsl_prolong = gen_prolong.generate_normal_to_height_prolong(
            n2h_pbase);
        CodeGenerator gen_downsample(builder);
        const std::string glsl_downsample = gen_downsample.generate_normal_to_height_downsample(
            n2h_pbase);
        CodeGenerator gen_block(builder);
        const std::string glsl_block = gen_block.generate_normal_to_height_block_stats(
            n2h_pbase);
        CodeGenerator gen_final(builder);
        const std::string glsl_final = gen_final.generate_normal_to_height_finalize(n2h_pbase);
        CodeGenerator gen_apply(builder);
        const std::string glsl_apply = gen_apply.generate_normal_to_height_apply(n2h_pbase,
                                                                                 outputs);
        stats.nodes_evaluated += int(builder.nodes.size());

        const int n2h_pass_count = int(builder.pass_inputs.size());
        auto get_shader = [&](const std::string &src,
                              const int targets,
                              const int images,
                              const int passes,
                              ShaderCacheEntry *&entry) -> bool {
          bool hit = false;
          entry = acquire_shader(
              src, targets, images, passes, stats, hit, r_fallback, r_error);
          if (entry == nullptr) {
            return false;
          }
          if (!hit) {
            compiled_any = true;
          }
          return true;
        };
        ShaderCacheEntry *e_slopes = nullptr;
        ShaderCacheEntry *e_relax = nullptr;
        ShaderCacheEntry *e_restrict = nullptr;
        ShaderCacheEntry *e_prolong = nullptr;
        ShaderCacheEntry *e_downsample = nullptr;
        ShaderCacheEntry *e_block = nullptr;
        ShaderCacheEntry *e_final = nullptr;
        ShaderCacheEntry *e_apply = nullptr;
        if (!get_shader(glsl_slopes, 1, 0, n2h_pass_count, e_slopes) ||
            !get_shader(glsl_relax, 1, 2, 0, e_relax) ||
            !get_shader(glsl_restrict, 2, 2, 0, e_restrict) ||
            !get_shader(glsl_prolong, 1, 2, 0, e_prolong) ||
            !get_shader(glsl_downsample, 1, 1, 0, e_downsample) ||
            !get_shader(glsl_block, 3, 3, n2h_pass_count, e_block) ||
            !get_shader(glsl_final, 1, 3, 0, e_final) ||
            !get_shader(glsl_apply, int(outputs.size()), 4, n2h_pass_count, e_apply))
        {
          allocator.abort();
          success = false;
          break;
        }

        gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(n2h_buffer.size() * sizeof(float),
                                                          n2h_buffer.data(),
                                                          GPU_USAGE_STATIC,
                                                          "tex_n2h_params");
        if (ssbo == nullptr) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Failed to create GPU parameter buffer";
          allocator.abort();
          success = false;
          break;
        }

        std::vector<gpu::Texture *> n2h_textures;
        auto make_tex = [&](const char *name, const int tw, const int th) -> gpu::Texture * {
          gpu::Texture *tex = GPU_texture_create_2d(name,
                                                    uint(tw),
                                                    uint(th),
                                                    1,
                                                    gpu::TextureFormat::SFLOAT_32_32_32_32,
                                                    GPU_TEXTURE_USAGE_GENERAL,
                                                    nullptr);
          if (tex != nullptr) {
            n2h_textures.push_back(tex);
          }
          return tex;
        };
        std::vector<gpu::Texture *> n2h_u0(size_t(n2h_levels), nullptr);
        std::vector<gpu::Texture *> n2h_u1(size_t(n2h_levels), nullptr);
        std::vector<gpu::Texture *> n2h_rhs(size_t(n2h_levels), nullptr);
        const float n2h_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool n2h_ok = true;
        for (int l = 0; l < n2h_levels && n2h_ok; l++) {
          const int lw = n2h_lw[size_t(l)];
          const int lh = n2h_lh[size_t(l)];
          n2h_u0[size_t(l)] = make_tex("tex_n2h_u", lw, lh);
          n2h_u1[size_t(l)] = make_tex("tex_n2h_tmp", lw, lh);
          n2h_rhs[size_t(l)] = make_tex("tex_n2h_rhs", lw, lh);
          if (n2h_u0[size_t(l)] == nullptr || n2h_u1[size_t(l)] == nullptr ||
              n2h_rhs[size_t(l)] == nullptr)
          {
            n2h_ok = false;
            break;
          }
          GPU_texture_clear(n2h_u0[size_t(l)], GPU_DATA_FLOAT, n2h_zero);
        }
        gpu::Texture *n2h_band[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        for (int k = 1; k < 5 && n2h_ok; k++) {
          n2h_band[k] = make_tex("tex_n2h_band", n2h_bw[k], n2h_bh[k]);
          if (n2h_band[k] == nullptr) {
            n2h_ok = false;
          }
        }
        const int n2h_block_w = (n2h_w + 7) / 8;
        const int n2h_block_h = (n2h_h + 7) / 8;
        gpu::Texture *n2h_block[3] = {nullptr, nullptr, nullptr};
        for (int k = 0; k < 3 && n2h_ok; k++) {
          n2h_block[k] = make_tex("tex_n2h_block", n2h_block_w, n2h_block_h);
          if (n2h_block[k] == nullptr) {
            n2h_ok = false;
          }
        }
        gpu::Texture *n2h_stats = nullptr;
        if (n2h_ok) {
          n2h_stats = make_tex("tex_n2h_stats", 1, 1);
          if (n2h_stats == nullptr) {
            n2h_ok = false;
          }
        }
        if (!n2h_ok) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Normal to Height scratch texture allocation failed";
        }

        auto n2h_barrier = []() {
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
        };
        auto bind_pass_inputs = [&](ShaderCacheEntry *entry) -> bool {
          for (int i = 0; i < n2h_pass_count; i++) {
            const int image_id = builder.pass_inputs[i].plan_image;
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
            if (tex == nullptr) {
              return false;
            }
            GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                             entry->pass_sampler_bindings[i]);
          }
          return true;
        };
        auto dispatch_relax = [&](const int l,
                                  gpu::Texture *src,
                                  gpu::Texture *rhs,
                                  gpu::Texture *dst) -> bool {
          GPU_shader_bind(e_relax->shader);
          GPU_storagebuf_bind(ssbo, e_relax->ssbo_binding);
          GPU_texture_bind(src, e_relax->sampler_bindings[0]);
          GPU_texture_bind(rhs, e_relax->sampler_bindings[1]);
          GPU_texture_image_bind(dst, e_relax->image_bindings[0]);
          GPU_shader_uniform_1i(e_relax->shader, "n2h_level", l);
          GPU_compute_dispatch(e_relax->shader,
                               (uint(n2h_lw[size_t(l)]) + 7) / 8,
                               (uint(n2h_lh[size_t(l)]) + 7) / 8,
                               1);
          GPU_shader_unbind();
          n2h_barrier();
          return true;
        };
        auto dispatch_restrict = [&](const int l) -> bool {
          GPU_shader_bind(e_restrict->shader);
          GPU_storagebuf_bind(ssbo, e_restrict->ssbo_binding);
          GPU_texture_bind(n2h_u0[size_t(l)], e_restrict->sampler_bindings[0]);
          GPU_texture_bind(n2h_rhs[size_t(l)], e_restrict->sampler_bindings[1]);
          GPU_texture_image_bind(n2h_rhs[size_t(l + 1)], e_restrict->image_bindings[0]);
          GPU_texture_image_bind(n2h_u0[size_t(l + 1)], e_restrict->image_bindings[1]);
          GPU_shader_uniform_1i(e_restrict->shader, "n2h_level", l);
          GPU_compute_dispatch(e_restrict->shader,
                               (uint(n2h_lw[size_t(l + 1)]) + 7) / 8,
                               (uint(n2h_lh[size_t(l + 1)]) + 7) / 8,
                               1);
          GPU_shader_unbind();
          n2h_barrier();
          return true;
        };
        auto dispatch_prolong = [&](const int l) -> bool {
          GPU_shader_bind(e_prolong->shader);
          GPU_storagebuf_bind(ssbo, e_prolong->ssbo_binding);
          GPU_texture_bind(n2h_u0[size_t(l)], e_prolong->sampler_bindings[0]);
          GPU_texture_bind(n2h_u0[size_t(l + 1)], e_prolong->sampler_bindings[1]);
          GPU_texture_image_bind(n2h_u1[size_t(l)], e_prolong->image_bindings[0]);
          GPU_shader_uniform_1i(e_prolong->shader, "n2h_level", l);
          GPU_compute_dispatch(e_prolong->shader,
                               (uint(n2h_lw[size_t(l)]) + 7) / 8,
                               (uint(n2h_lh[size_t(l)]) + 7) / 8,
                               1);
          GPU_shader_unbind();
          n2h_barrier();
          return true;
        };

        if (n2h_ok) {
          GPU_shader_bind(e_slopes->shader);
          GPU_storagebuf_bind(ssbo, e_slopes->ssbo_binding);
          n2h_ok = bind_pass_inputs(e_slopes);
          if (n2h_ok) {
            GPU_texture_image_bind(n2h_rhs[0], e_slopes->image_bindings[0]);
            GPU_compute_dispatch(e_slopes->shader,
                                 (uint(n2h_w) + 7) / 8,
                                 (uint(n2h_h) + 7) / 8,
                                 1);
          }
          GPU_shader_unbind();
          n2h_barrier();
        }

        std::function<void(int)> n2h_vcycle = [&](const int l) {
          if (!n2h_ok) {
            return;
          }
          if (std::max(n2h_lw[size_t(l)], n2h_lh[size_t(l)]) <= 2) {
            for (int s = 0; s < 160 && n2h_ok; s++) {
              n2h_ok = dispatch_relax(l,
                                      n2h_u0[size_t(l)],
                                      n2h_rhs[size_t(l)],
                                      n2h_u1[size_t(l)]);
              std::swap(n2h_u0[size_t(l)], n2h_u1[size_t(l)]);
            }
            return;
          }
          for (int s = 0; s < 4 && n2h_ok; s++) {
            n2h_ok = dispatch_relax(l,
                                    n2h_u0[size_t(l)],
                                    n2h_rhs[size_t(l)],
                                    n2h_u1[size_t(l)]);
            std::swap(n2h_u0[size_t(l)], n2h_u1[size_t(l)]);
          }
          if (n2h_ok) {
            n2h_ok = dispatch_restrict(l);
          }
          if (n2h_ok) {
            n2h_vcycle(l + 1);
          }
          if (n2h_ok) {
            n2h_ok = dispatch_prolong(l);
            std::swap(n2h_u0[size_t(l)], n2h_u1[size_t(l)]);
          }
          for (int s = 0; s < 4 && n2h_ok; s++) {
            n2h_ok = dispatch_relax(l,
                                    n2h_u0[size_t(l)],
                                    n2h_rhs[size_t(l)],
                                    n2h_u1[size_t(l)]);
            std::swap(n2h_u0[size_t(l)], n2h_u1[size_t(l)]);
          }
        };
        if (n2h_ok) {
          for (int cycle = 0; cycle < 4 && n2h_ok; cycle++) {
            n2h_vcycle(0);
          }
        }

        if (n2h_ok) {
          n2h_band[0] = n2h_u0[0];
          for (int k = 1; k < 5 && n2h_ok; k++) {
            GPU_shader_bind(e_downsample->shader);
            GPU_storagebuf_bind(ssbo, e_downsample->ssbo_binding);
            GPU_texture_bind(n2h_band[k - 1], e_downsample->sampler_bindings[0]);
            GPU_texture_image_bind(n2h_band[k], e_downsample->image_bindings[0]);
            GPU_shader_uniform_1i(e_downsample->shader, "n2h_level", k);
            GPU_compute_dispatch(e_downsample->shader,
                                 (uint(n2h_bw[k]) + 7) / 8,
                                 (uint(n2h_bh[k]) + 7) / 8,
                                 1);
            GPU_shader_unbind();
            n2h_barrier();
          }
        }
        if (n2h_ok) {
          GPU_shader_bind(e_block->shader);
          GPU_storagebuf_bind(ssbo, e_block->ssbo_binding);
          GPU_texture_bind(n2h_band[0], e_block->sampler_bindings[0]);
          GPU_texture_bind(n2h_band[2], e_block->sampler_bindings[1]);
          GPU_texture_bind(n2h_band[4], e_block->sampler_bindings[2]);
          n2h_ok = bind_pass_inputs(e_block);
          if (n2h_ok) {
            for (int k = 0; k < 3; k++) {
              GPU_texture_image_bind(n2h_block[k], e_block->image_bindings[k]);
            }
            GPU_compute_dispatch(e_block->shader,
                                 (uint(n2h_block_w) + 7) / 8,
                                 (uint(n2h_block_h) + 7) / 8,
                                 1);
          }
          GPU_shader_unbind();
          n2h_barrier();
        }
        if (n2h_ok) {
          GPU_shader_bind(e_final->shader);
          GPU_storagebuf_bind(ssbo, e_final->ssbo_binding);
          for (int k = 0; k < 3; k++) {
            GPU_texture_bind(n2h_block[k], e_final->sampler_bindings[k]);
          }
          GPU_texture_image_bind(n2h_stats, e_final->image_bindings[0]);
          GPU_compute_dispatch(e_final->shader, 1, 1, 1);
          GPU_shader_unbind();
          n2h_barrier();
        }
        if (n2h_ok) {
          GPU_shader_bind(e_apply->shader);
          GPU_storagebuf_bind(ssbo, e_apply->ssbo_binding);
          GPU_texture_bind(n2h_band[0], e_apply->sampler_bindings[0]);
          GPU_texture_bind(n2h_band[2], e_apply->sampler_bindings[1]);
          GPU_texture_bind(n2h_band[4], e_apply->sampler_bindings[2]);
          GPU_texture_bind(n2h_stats, e_apply->sampler_bindings[3]);
          n2h_ok = bind_pass_inputs(e_apply);
          for (size_t k = 0; k < pass.outputs.size() && n2h_ok; k++) {
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(
                pass.outputs[k]);
            if (tex == nullptr) {
              n2h_ok = false;
              break;
            }
            GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                   e_apply->image_bindings[int(k)]);
          }
          if (n2h_ok) {
            GPU_compute_dispatch(e_apply->shader,
                                 (uint(n2h_w) + 7) / 8,
                                 (uint(n2h_h) + 7) / 8,
                                 1);
          }
          GPU_shader_unbind();
          n2h_barrier();
          GPU_finish();
        }
        for (gpu::Texture *tex : n2h_textures) {
          GPU_texture_unbind(tex);
          GPU_texture_free(tex);
        }
        GPU_storagebuf_unbind(ssbo);
        GPU_storagebuf_free(ssbo);
        if (!n2h_ok) {
          if (r_error.empty()) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Normal to Height GPU dispatch failed";
          }
          allocator.abort();
          success = false;
          break;
        }
        if (!allocator.end_pass(pass_index, &pool_status)) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Pass end: " + pool_status.message;
          allocator.abort();
          success = false;
          break;
        }
        profile_completed_pass();
        continue;
      }
      /* Limit long compute dispatches on the display GPU. Each invocation writes
       * its own pixel and reads only the previous stage, including across strip edges. */
      auto dispatch_rows = [](gpu::Shader *shader, uint x, uint y, uint batch) {
        for (uint row = 0; row < y; row += batch) {
          GPU_shader_uniform_1i(shader, "tex_row_offset", int(row * 8));
          GPU_compute_dispatch(shader, x, std::min(batch, y - row), 1);
          if (row + batch < y) {
            GPU_finish();
          }
        }
      };
      const bool ff_any_pass = pass.kind == tex_gpu_graph::OpClass::Global &&
                               pass.nodes.size() == 1 && pass.nodes[0] >= 0 &&
                               pass.nodes[0] < int(plan_nodes.size()) &&
                               plan_nodes[size_t(pass.nodes[0])] != nullptr &&
                               plan_nodes[size_t(pass.nodes[0])]->type_legacy ==
                                    TEX_NODE_FLOOD_FILL;
      if (ff_any_pass) {
        /* Flood Fill (REG01) / Bucket Fill Core (BF-P0): GPU init writes the initial
         * per-pixel labels (foreground = linear index + 1); the shared CPU
         * texture_flood_fill::analyze() then computes the canonical connected
         * components, labels and per-region stats in O(N alpha) — identical
         * results to the former iterative GPU propagation, without its
         * O(diameter) rounds and per-round flag readbacks. The canonical
         * labels (and stats SSBO when needed) are uploaded back and the final
         * stage emits every pass output. BF-P1: the former iterative
         * hook/jump generators (and their per-round RGBA32F flags texture
         * readback) are deleted: no iterative GPU route remains, so there
         * is no per-round convergence download at any resolution. */
        CodeGenerator gen_init(builder);
        const std::string glsl_init = gen_init.generate_flood_fill_init();
        CodeGenerator gen_out(builder);
        const std::string glsl_out = gen_out.generate_flood_fill_output(outputs);
        if (const char *dump_dir = std::getenv("TEXTURE_GPU_DUMP_GLSL")) {
          char path[512];
          SNPRINTF(path, "%spass_%d_ff_init.glsl", dump_dir, pass_index);
          if (FILE *dump_file = fopen(path, "wb")) {
            fwrite(glsl_init.data(), 1, glsl_init.size(), dump_file);
            fclose(dump_file);
          }
          SNPRINTF(path, "%spass_%d_ff_out.glsl", dump_dir, pass_index);
          if (FILE *dump_file = fopen(path, "wb")) {
            fwrite(glsl_out.data(), 1, glsl_out.size(), dump_file);
            fclose(dump_file);
          }
        }
        stats.nodes_evaluated += int(builder.nodes.size());
        bool hit_init = false;
        bool hit_out = false;
        ShaderCacheEntry *entry_init = acquire_shader(glsl_init,
                                                      1,
                                                      0,
                                                      int(builder.pass_inputs.size()),
                                                      stats,
                                                      hit_init,
                                                      r_fallback,
                                                      r_error,
                                                      false,
                                                      false,
                                                      true);
        if (entry_init == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        const bool ff_core_stats = [&]() {
          for (const PassOutputSpec &sp : outputs) {
            if (sp.out_socket != 0 && sp.out_socket != 4 && sp.out_socket != 6) return true;
          }
          return false;
        }();
        ShaderCacheEntry *entry_out = acquire_shader(
            glsl_out,
            int(outputs.size()),
            0,
            1,
            stats,
            hit_out,
            r_fallback,
            r_error,
            ff_core_stats,
            ff_core_stats);
        if (entry_out == nullptr) {
          allocator.abort();
          success = false;
          break;
        }
        if (!hit_init || !hit_out) {
          compiled_any = true;
        }
        std::vector<float> buffer;
        fill_param_buffer(options, builder.params, buffer);
        gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
            buffer.size() * sizeof(float), buffer.data(), GPU_USAGE_STATIC, "tex_ff_params");
        bool ff_ok = ssbo != nullptr;
        if (!ff_ok) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Failed to create GPU parameter buffer";
        }
        const int ff_w = std::max(options.width, 1);
        const int ff_h = std::max(options.height, 1);
        const uint groups_x = (uint(ff_w) + 7) / 8;
        const uint groups_y = (uint(ff_h) + 7) / 8;
        gpu::Texture *labels[1] = {nullptr};
        gpu::StorageBuf *ext_ssbo = nullptr;
        gpu::StorageBuf *stats_ssbo = nullptr;
        if (ff_ok) {
          /* BF-P2: single-channel scratch (was RGBA32F, 4x bytes): only
           * channel X of the labels is ever written/read. Final pass
           * outputs keep the RGBA32F pool contract unchanged. */
          labels[0] = GPU_texture_create_2d("tex_ff_labels",
                                            uint(ff_w),
                                            uint(ff_h),
                                            1,
                                            gpu::TextureFormat::SFLOAT_32,
                                            GPU_TEXTURE_USAGE_GENERAL,
                                            nullptr);
          if (labels[0] == nullptr) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Flood Fill scratch texture allocation failed";
            ff_ok = false;
          }
        }
        auto ff_barrier = []() {
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                             GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
          GPU_finish();
        };
        if (ff_ok) {
          GPU_shader_bind(entry_init->shader);
          GPU_storagebuf_bind(ssbo, entry_init->ssbo_binding);
          GPU_texture_image_bind(labels[0], entry_init->image_bindings[0]);
          for (size_t i = 0; i < builder.pass_inputs.size(); i++) {
            const int image_id = builder.pass_inputs[int(i)].plan_image;
            const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
            if (tex == nullptr) {
              r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
              r_error = "Flood Fill pass input texture missing";
              ff_ok = false;
              break;
            }
            GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                             entry_init->pass_sampler_bindings[int(i)]);
          }
          if (ff_ok) {
            GPU_compute_dispatch(entry_init->shader, groups_x, groups_y, 1);
          }
          GPU_shader_unbind();
          if (ff_ok) {
            ff_barrier();
          }
        }
        gpu::Texture *final_tex = labels[0];
        if (ff_ok && stop && *stop) {
          r_error = "Texture evaluation cancelled";
          ff_ok = false;
        }
        if (ff_ok) {
          /* BF-P0: download the initial GPU labels, classify foreground
           * (> 0.5, exactly the init shader's foreground test), and run the
           * shared CPU analysis once. Its canonical labels (root + 1) and
           * RegionInfo stats are bit-identical to the converged GPU
           * propagation + host reduction this replaces, for every output:
           * sockets 0/4/6 read the labels directly, the rest read the
           * stats SSBO built below. Upload labels back into labels[0]. */
          float *label_data = static_cast<float *>(GPU_texture_read(
              labels[0], GPU_DATA_FLOAT, 0));
          if (label_data == nullptr) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Flood Fill initial labels readback failed";
            ff_ok = false;
          }
          else {
            const size_t npix = size_t(ff_w) * size_t(ff_h);
            std::vector<uint8_t> fg(npix, 0);
            for (size_t i = 0; i < npix; i++) {
              fg[i] = label_data[i] > 0.5f ? 1 : 0; /* BF-P2: R32F stride 1. */
            }
            MEM_delete(label_data);
            const bNode *ff_node = plan_nodes[size_t(pass.nodes[0])];
            /* Effective Connectivity/Tileable (group inputs resolved to
             * constants by the flattened graph). */
            bool ff_eight = false;
            bool ff_tile = false;
            for (const CNode &bcn : builder.nodes) {
              if (bcn.node == ff_node && bcn.inputs.size() >= 4) {
                if (bcn.inputs[2].is_const && bcn.inputs[2].slot >= 0 &&
                    bcn.inputs[2].slot < int(builder.params.size())) {
                  ff_eight = builder.params[bcn.inputs[2].slot] > 6.0f;
                }
                if (bcn.inputs[3].is_const && bcn.inputs[3].slot >= 0 &&
                    bcn.inputs[3].slot < int(builder.params.size())) {
                  ff_tile = builder.params[bcn.inputs[3].slot] > 0.5f;
                }
                break;
              }
            }
            texture_flood_fill::FloodFillData ff_owned;
            const texture_flood_fill::FloodFillData *analysis_ptr = nullptr;
            bool ff_hit = false;
            for (const FFSharedEntry &entry : ff_shared) {
              if (entry.w == ff_w && entry.h == ff_h && entry.eight == ff_eight &&
                  entry.tile == ff_tile && entry.fg.size() == fg.size() &&
                  (fg.empty() ||
                   std::memcmp(entry.fg.data(), fg.data(), fg.size()) == 0)) {
                analysis_ptr = &entry.analysis;
                ff_hit = true;
                break;
              }
            }
            if (prof != nullptr) {
              for (const CNode &bcn : builder.nodes) {
                if (bcn.node == ff_node && !bcn.profiler_key.empty()) {
                  tex_profiler_node_add_cache(prof, bcn.profiler_key.c_str(), ff_hit ? 1 : 0, ff_hit ? 0 : 1);
                  tex_profiler_session_add_cache(prof, 1, ff_hit ? 1 : 0, ff_hit ? 1 : 0, ff_hit ? double(npix * sizeof(float)) : 0.0);
                  break;
                }
              }
            }
            if (!ff_hit) {
              texture_flood_fill::FloodFillData computed = texture_flood_fill::analyze(
                  fg, ff_w, ff_h, ff_eight, ff_tile);
              if (npix <= size_t(4096) * size_t(4096)) {
                while (ff_shared.size() >= 4) {
                  ff_shared.erase(ff_shared.begin());
                }
                FFSharedEntry entry;
                entry.w = ff_w;
                entry.h = ff_h;
                entry.eight = ff_eight;
                entry.tile = ff_tile;
                entry.fg = fg;
                entry.analysis = std::move(computed);
                ff_shared.push_back(std::move(entry));
                analysis_ptr = &ff_shared.back().analysis;
              }
              else {
                ff_owned = std::move(computed);
                analysis_ptr = &ff_owned;
              }
            }
            const texture_flood_fill::FloodFillData &analysis = *analysis_ptr;
            fg.clear();
            fg.shrink_to_fit();
            if (stop && *stop) {
              r_error = "Texture evaluation cancelled";
              ff_ok = false;
            }
            else {
              std::vector<float> label_upload(npix, 0.0f); /* BF-P2: R32F stride 1. */
              for (size_t i = 0; i < npix; i++) {
                label_upload[i] = float(analysis.labels[i]);
              }
              GPU_texture_update(labels[0], GPU_DATA_FLOAT, label_upload.data());
              ff_barrier();
              if (ff_core_stats) {
                std::vector<float> stats_data((npix + 1) * 8, 0.0f);
                auto putf = [&stats_data](size_t slot, float v) { stats_data[slot] = v; };
                for (const texture_flood_fill::RegionInfo &info : analysis.regions) {
                  const size_t root = size_t(info.label - 1);
                  if (root >= npix) continue;
                  const size_t sb = root * 8;
                  putf(sb + 0, float(info.min_x));
                  putf(sb + 1, float(info.min_y));
                  putf(sb + 2, float(info.size_x));
                  putf(sb + 3, float(info.size_y));
                  putf(sb + 4, float(info.centroid_x));
                  putf(sb + 5, float(info.centroid_y));
                  putf(sb + 6, float(info.area));
                  putf(sb + 7, float(info.dense_index));
                }
                putf(npix * 8, float(analysis.region_count()));
                stats_ssbo = GPU_storagebuf_create_ex(stats_data.size() * sizeof(float),
                                                      stats_data.data(),
                                                      GPU_USAGE_STATIC,
                                                      "tex_ff_core_stats");
                if (stats_ssbo == nullptr) {
                  r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
                  r_error = "Flood Fill stats buffer allocation failed";
                  ff_ok = false;
                }
              }
            }
          }
        }
        if (ff_ok) {
          GPU_shader_bind(entry_out->shader);
          GPU_storagebuf_bind(ssbo, entry_out->ssbo_binding);
          if (ff_core_stats) {
            GPU_storagebuf_bind(stats_ssbo, entry_out->ext_ssbo_binding);
          }
          GPU_texture_bind(final_tex, entry_out->pass_sampler_bindings[0]);
          for (size_t k = 0; k < pass.outputs.size() && ff_ok; k++) {
            const tex_gpu_pool::AcquiredTexture *tex =
                allocator.image_texture(pass.outputs[k]);
            if (tex == nullptr) {
              ff_ok = false;
              break;
            }
            GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                   entry_out->image_bindings[int(k)]);
          }
          if (ff_ok) {
            GPU_compute_dispatch(entry_out->shader, groups_x, groups_y, 1);
          }
          GPU_shader_unbind();
          if (ff_ok) {
            ff_barrier();
          }
        }
        for (int i = 0; i < 1; i++) {
          if (labels[i] != nullptr) {
            GPU_texture_unbind(labels[i]);
            GPU_texture_free(labels[i]);
          }
        }
        if (stats_ssbo != nullptr) {
          GPU_storagebuf_unbind(stats_ssbo);
          GPU_storagebuf_free(stats_ssbo);
        }
        if (ext_ssbo != nullptr) {
          GPU_storagebuf_unbind(ext_ssbo);
          GPU_storagebuf_free(ext_ssbo);
        }
        if (ssbo != nullptr) {
          GPU_storagebuf_unbind(ssbo);
          GPU_storagebuf_free(ssbo);
        }
        if (!ff_ok) {
          if (r_error.empty()) {
            r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
            r_error = "Flood Fill GPU dispatch failed";
          }
          allocator.abort();
          success = false;
          break;
        }
        if (!allocator.end_pass(pass_index, &pool_status)) {
          r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
          r_error = "Pass end: " + pool_status.message;
          allocator.abort();
          success = false;
          break;
        }
        profile_completed_pass();
        continue;
      }
      CodeGenerator gen(builder);
      const std::string glsl = gen.generate_pass_compute(outputs);
      if (const char *dump_dir = std::getenv("TEXTURE_GPU_DUMP_GLSL")) {
        char path[512];
        SNPRINTF(path, "%spass_%d.glsl", dump_dir, pass_index);
        if (FILE *dump_file = fopen(path, "wb")) {
          fwrite(glsl.data(), 1, glsl.size(), dump_file);
          fclose(dump_file);
        }
      }
      stats.nodes_evaluated += int(builder.nodes.size());
      bool shader_hit = false;
      ShaderCacheEntry *entry = acquire_shader(glsl,
                                                int(outputs.size()),
                                                int(builder.images.size()),
                                                int(builder.pass_inputs.size()),
                                                stats,
                                                shader_hit,
                                                r_fallback,
                                                r_error);
      if (entry == nullptr) {
        allocator.abort();
        success = false;
        break;
      }
      if (!shader_hit) {
        compiled_any = true;
      }

      std::vector<float> buffer;
      fill_param_buffer(options, builder.params, buffer);
      gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
          buffer.size() * sizeof(float), buffer.data(), GPU_USAGE_STATIC, "tex_gpu_params");
      if (ssbo == nullptr) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "Failed to create GPU parameter buffer";
        allocator.abort();
        success = false;
        break;
      }

      std::vector<gpu::Texture *> source_textures(builder.images.size(), nullptr);
      bool pass_ok = true;
      for (int i = 0; i < builder.images.size(); i++) {
        source_textures[size_t(i)] = create_source_image_texture(builder.images[size_t(i)], pass_ok);
        if (!pass_ok) {
          break;
        }
      }

      if (pass_ok) {
        GPU_shader_bind(entry->shader);
        GPU_storagebuf_bind(ssbo, entry->ssbo_binding);
        int max_stored_w = 1;
        int max_stored_h = 1;
        for (size_t k = 0; k < pass.outputs.size(); k++) {
          const int image_id = pass.outputs[k];
          const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
          if (tex == nullptr) {
            pass_ok = false;
            break;
          }
          GPU_texture_image_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                                 entry->image_bindings[int(k)]);
          const int halo = std::max(plan.images[size_t(image_id)].contract.halo, 0);
          max_stored_w = std::max(max_stored_w, plan.images[size_t(image_id)].contract.width + 2 * halo);
          max_stored_h = std::max(max_stored_h, plan.images[size_t(image_id)].contract.height + 2 * halo);
        }
        for (size_t i = 0; i < builder.pass_inputs.size() && pass_ok; i++) {
          const int image_id = builder.pass_inputs[int(i)].plan_image;
          const tex_gpu_pool::AcquiredTexture *tex = allocator.image_texture(image_id);
          if (tex == nullptr) {
            pass_ok = false;
            break;
          }
          GPU_texture_bind(static_cast<gpu::Texture *>(tex->backend_handle),
                           entry->pass_sampler_bindings[int(i)]);
        }
        for (int i = 0; i < builder.images.size() && pass_ok; i++) {
          GPU_texture_bind(source_textures[size_t(i)], entry->sampler_bindings[i]);
        }
        if (pass_ok) {
          const uint groups_x = (uint(max_stored_w) + 7) / 8;
          const uint groups_y = (uint(max_stored_h) + 7) / 8;
          /* Bound queue occupancy for expensive scatter passes on the display GPU. */
          uint batch = groups_y;
          for (const auto &cn : builder.nodes) {
            if (cn.node && cn.node->type_legacy == TEX_NODE_SCATTER && !G.background) {
              batch = 3;
              break;
            }
          }
          dispatch_rows(entry->shader, groups_x, groups_y, batch);
        }
        GPU_shader_unbind();
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                           GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
        /* Keep per-pass SSBO and source textures alive until the GPU finished the pass.
         * Passes still share the same queue; the barrier orders image writes before the next
         * pass sampling reads. */
        GPU_finish();
      }

      for (int i = 0; i < builder.images.size(); i++) {
        if (source_textures[size_t(i)] != nullptr) {
          GPU_texture_unbind(source_textures[size_t(i)]);
          GPU_texture_free(source_textures[size_t(i)]);
        }
      }
      GPU_storagebuf_unbind(ssbo);
      GPU_storagebuf_free(ssbo);

      if (!pass_ok) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "GPU multipass dispatch failed";
        allocator.abort();
        success = false;
        break;
      }
      if (!allocator.end_pass(pass_index, &pool_status)) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "Pass end: " + pool_status.message;
        allocator.abort();
        success = false;
        break;
      }
      profile_completed_pass();
    }

    if (prof != nullptr && success) {
      const double per_compile = !plan_nodes.empty() ? stats.compile_ms / double(plan_nodes.size()) : 0.0;
      for (size_t i = 0; i < plan_nodes.size(); i++) {
        const bNode *node = plan_nodes[i];
        if (!node) {
          continue;
        }
        const char *key = profiler_keys[i].c_str();
        tex_profiler_node_set_info(prof, key, node->name, node->idname);
        tex_profiler_node_add_shader(prof, key, !compiled_any, per_compile);
        tex_profiler_node_set_backend(prof, key, TEX_PROF_BACKEND_GPU, 0, nullptr);
      }
    }

    if (!success) {
      if (any_allocation_failure && attempt + 1 < attempts) {
        continue;
      }
      return false;
    }

    GPU_finish();
    stats.eval_ms = now_seconds() - t_eval_start;
    if (compiled_any) {
      r_shader_hits = false;
    }

    const double t_transfer_start = now_seconds();
    float *target_data[16] = {nullptr};
    std::vector<float *> data_ptrs(plan.targets.size(), nullptr);
    for (int j = 0; j < int(plan.targets.size()); j++) {
      const tex_gpu_pool::AcquiredTexture *tex = allocator.target_texture(j);
      if (tex == nullptr) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "Missing target texture after plan execution";
        allocator.abort();
        return false;
      }
      const tex_gpu_graph::ImageContract &contract = plan.images[size_t(plan.targets[size_t(j)])].contract;
      const size_t pixel_count = size_t(contract.width) * size_t(contract.height);
      gpu::Texture *target_texture = static_cast<gpu::Texture *>(tex->backend_handle);
      /* BF-P9: direct readback into r_rects (see dispatch_fast_pointwise). */
      if (GPU_texture_read_size_get(target_texture, GPU_DATA_FLOAT, 0) !=
          pixel_count * 4 * sizeof(float)) {
        r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
        r_error = "GPU target readback failed";
        allocator.abort();
        return false;
      }
      GPU_texture_read(target_texture, GPU_DATA_FLOAT, 0, r_rects[j]);
      data_ptrs[size_t(j)] = r_rects[j];
      stats.vram_mb += float(double(contract.width) * double(contract.height) * 16.0 /
                            (1024.0 * 1024.0));
    }
    (void)target_data;
    stats.transfer_ms += now_seconds() - t_transfer_start;

    /* Transfer target leases into the persistent output cache. */
    std::map<int, uint64_t> image_payload;
    std::map<int, uint64_t> image_payload_bytes;
    std::vector<uint64_t> target_payload(plan.targets.size(), 0);
    for (int j = 0; j < int(plan.targets.size()); j++) {
      const bool cacheable = j < int(metas.size()) && metas[j].cacheable &&
                             !metas[j].revision.empty();
      if (!cacheable) {
        allocator.release_target(j, nullptr);
        continue;
      }
      tex_gpu_pool::AcquiredTexture lease;
      tex_gpu_pool::PoolStatus detach_status;
      if (!allocator.detach_target(j, &lease, &detach_status)) {
        allocator.release_target(j, nullptr);
        continue;
      }
      if (lease.valid()) {
        const uint64_t pid = store_cache_payload(
            metas[j].identity, table, metas[j].contract, lease);
        if (pid != 0) {
          image_payload[plan.targets[size_t(j)]] = pid;
          image_payload_bytes[plan.targets[size_t(j)]] = lease.bytes;
          target_payload[size_t(j)] = pid;
        }
        else {
          g_texture_pool->release(lease.id, nullptr);
        }
      }
    }
    for (int j = 0; j < int(plan.targets.size()); j++) {
      if (target_payload[size_t(j)] != 0) {
        continue;
      }
      const int image_id = plan.targets[size_t(j)];
      auto it = image_payload.find(image_id);
      if (it != image_payload.end() && j < int(metas.size()) && metas[j].cacheable &&
          !metas[j].revision.empty())
      {
        target_payload[size_t(j)] = store_cache_payload_alias(metas[j].identity,
                                                              table,
                                                              metas[j].contract,
                                                              it->second,
                                                              image_payload_bytes[image_id]);
      }
    }
    allocator.release_all_targets();
    return true;
  }
  r_fallback = TEX_EVAL_FALLBACK_EXEC_ERROR;
  r_error = "GPU multipass execution failed after retries";
  return false;
}

bool node_is_tileable(const bNode &node)
{
  if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX &&
      node.storage != nullptr)
  {
    const Tex &tex = *static_cast<const Tex *>(node.storage);
    return (tex.tile_flags & TEX_TILE_ON) != 0 &&
           ((tex.tile_flags & (TEX_TILE_X_OFF | TEX_TILE_Y_OFF)) !=
            (TEX_TILE_X_OFF | TEX_TILE_Y_OFF));
  }
  if (node.type_legacy >= TEX_NODE_MODERN_FIRST &&
      node.type_legacy < TEX_NODE_MODERN_MAX)
  {
    if (node.type_legacy == TEX_NODE_MODERN_WHITE_NOISE) {
      return (node.custom2 & TEX_TILE_ON) != 0;
    }
    if (ELEM(node.type_legacy, TEX_NODE_MODERN_SWITCH, TEX_NODE_MODERN_MIX)) {
      return false;
    }
    if (node.storage != nullptr) {
      const NodeTexBase &base = *static_cast<const NodeTexBase *>(node.storage);
      return (int(base.tile_flags) & TEX_TILE_ON) != 0;
    }
  }
  if (node.type_legacy == TEX_NODE_GPU_TEST) {
    return (node.custom1 & 1) != 0;
  }
  if (node.type_legacy == TEX_NODE_NON_UNIFORM_BLUR) {
    return true;
  }
  if (node.type_legacy == TEX_NODE_PATTERN_MAKER) {
    /* The cell grid wraps every cell-local coordinate, so the output is always periodic. */
    return true;
  }
  if (node.type_legacy == TEX_NODE_BLUR || node.type_legacy == TEX_NODE_BILATERAL_BLUR ||
      node.type_legacy == TEX_NODE_DILATE_ERODE || node.type_legacy == TEX_NODE_FILTER ||
      node.type_legacy == TEX_NODE_WARP || node.type_legacy == TEX_NODE_DIRECTIONAL_WARP ||
      node.type_legacy == TEX_NODE_MULTI_DIRECTIONAL_WARP ||
      node.type_legacy == TEX_NODE_SLOPE_BLUR ||
      node.type_legacy == TEX_NODE_DISTANCE_TRANSFORM ||
      node.type_legacy == TEX_NODE_HEIGHT_TO_NORMAL ||
      node.type_legacy == TEX_NODE_VALUE_TO_NORMAL ||
      node.type_legacy == TEX_NODE_VALUE_TO_AO ||
      node.type_legacy == TEX_NODE_NORMAL_TO_AO ||
      node.type_legacy == TEX_NODE_NORMAL_TO_HEIGHT ||
      node.type_legacy == TEX_NODE_DIRT ||
      node.type_legacy == TEX_NODE_EDGE_WEAR ||
      node.type_legacy == TEX_NODE_CURVATURE ||
      node.type_legacy == TEX_NODE_NORMAL_TO_CURVATURE ||
      node.type_legacy == TEX_NODE_FLOOD_FILL ||
      node.type_legacy == TEX_NODE_SCATTER)
  {
    /* Tileable flag stored in `custom2` with the same bit layout as the modern nodes. */
    return (node.custom2 & TEX_TILE_ON) != 0;
  }
}

struct TexProfilerGpuGuard {
  TexProfilerSession *session = nullptr;
  bool owns = false;
  double start_ms = 0.0;
  int status = TEX_PROF_STATUS_COMPLETED;
  const char *note = nullptr;
  TexProfilerSession *previous = nullptr;

  TexProfilerGpuGuard(bNodeTree *ntree)
  {
    if (!tex_profiler_is_enabled() || tex_profiler_is_paused()) {
      return;
    }
    /* Reuse the consumer session when GPU evaluation runs nested inside a materialization
     * or preview evaluation so every node cost is attributed to the same consumer job. */
    session = tex_profiler_get_thread_session();
    if (session != nullptr) {
      return;
    }
    session = tex_profiler_session_begin(tex_profiler_get_thread_consumer(),
                                         ntree != nullptr ? ntree->id.name : nullptr);
    if (session != nullptr) {
      owns = true;
      start_ms = now_seconds();
      previous = tex_profiler_get_thread_session();
      tex_profiler_set_thread_session(session);
    }
  }

  ~TexProfilerGpuGuard()
  {
    if (owns && session != nullptr) {
      tex_profiler_set_thread_session(previous);
      tex_profiler_session_end(session, status, now_seconds() - start_ms, 0.0, note);
    }
  }
};

int fallback_reason_from_plan(const tex_gpu_graph::Plan &plan)
{
  for (const tex_gpu_graph::Problem &problem : plan.problems) {
    if (problem.kind == tex_gpu_graph::ProblemKind::Cycle) {
      return TEX_EVAL_FALLBACK_CYCLES;
    }
    if (problem.kind == tex_gpu_graph::ProblemKind::InvalidContract ||
        problem.kind == tex_gpu_graph::ProblemKind::EmptyRequest)
    {
      return TEX_EVAL_FALLBACK_INVALID_TARGET;
    }
  }
  return TEX_EVAL_FALLBACK_UNSUPPORTED_NODE;
}

}  // namespace

bool tex_gpu_evaluate(bNodeTree *ntree,
                      Span<TexEvalTarget> targets,
                      const TexEvalOptions &options,
                      float *const *r_rects,
                      TexEvalStats *r_stats,
                      char *r_error,
                      size_t error_size)
{
  TexEvalStats stats;
  if (r_error && error_size > 0) {
    r_error[0] = '\0';
  }
  if (r_stats != nullptr) {
    *r_stats = stats;
  }
  TexProfilerGpuGuard prof_guard(ntree);
  std::vector<std::string> profiler_keys;
  std::vector<const bNode *> prof_plan_nodes;
  auto fail = [&](const int reason, const char *msg) {
    stats.fallback_reason = reason;
    stats.backend_used = TEX_EVAL_USED_NONE;
    prof_guard.status = TEX_PROF_STATUS_ERROR;
    prof_guard.note = msg;
    if (prof_guard.session != nullptr) {
      for (size_t i = 0; i < prof_plan_nodes.size(); i++) {
        const bNode *node = prof_plan_nodes[i];
        if (!node) {
          continue;
        }
        const char *key = profiler_keys[i].c_str();
        tex_profiler_node_set_info(prof_guard.session, key, node->name, node->idname);
        tex_profiler_node_set_backend(
            prof_guard.session, key, TEX_PROF_BACKEND_CPU_FALLBACK, reason, msg);
        tex_profiler_node_set_status(prof_guard.session, key, TEX_PROF_STATUS_ERROR);
      }
    }
    if (r_stats != nullptr) {
      *r_stats = stats;
    }
    if (r_error && error_size > 0) {
      BLI_strncpy(r_error, msg, error_size);
    }
    if (std::getenv("TEXTURE_GPU_DEBUG") != nullptr) {
      fprintf(stderr, "[Texture GPU] fallback reason=%d: %s\n", reason, msg ? msg : "");
    }
    return false;
  };

  if (ntree == nullptr || targets.is_empty() || targets.size() > TEX_GPU_MAX_TARGETS ||
      options.width <= 0 || options.height <= 0)
  {
    return fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Invalid GPU evaluation request");
  }
  for (int i = 0; i < targets.size(); i++) {
    if (r_rects == nullptr || r_rects[i] == nullptr) {
      return fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Missing output buffer");
    }
  }

  const bool tileable = tree_is_tileable(*ntree);

  tex_gpu_graph::PlanRequest request;
  std::vector<const bNode *> plan_nodes;
  std::vector<std::string> node_keys;
  std::string build_error;
  if (!tex_gpu_integration::build_plan_request(*ntree,
                                              targets,
                                              options,
                                              tileable,
                                              &request,
                                              &plan_nodes,
                                              &build_error,
                                              &node_keys,
                                              prof_guard.session ? &profiler_keys : nullptr))
  {
    return fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, build_error.c_str());
  }
  prof_plan_nodes = plan_nodes;
  if (prof_guard.session != nullptr) {
    for (size_t i = 0; i < prof_plan_nodes.size(); i++) {
      const bNode *node = prof_plan_nodes[i];
      if (!node) {
        continue;
      }
      const char *key = profiler_keys[i].c_str();
      tex_profiler_node_set_info(prof_guard.session, key, node->name, node->idname);
      tex_profiler_node_set_backend(prof_guard.session, key, TEX_PROF_BACKEND_GPU, 0, nullptr);
      tex_profiler_node_set_resolution(prof_guard.session, key, options.width, options.height);
      /* Evaluations/samples are counted once per dispatched pass in
       * dispatch_multipass_plan (profile_completed_pass), not per planned node. */
    }
  }
  const tex_gpu_graph::Plan full_plan = tex_gpu_graph::plan_passes(request);
  if (!full_plan.ok) {
    std::string messages;
    for (const tex_gpu_graph::Problem &problem : full_plan.problems) {
      if (!messages.empty()) {
        messages += "; ";
      }
      messages += problem.message;
    }
    return fail(fallback_reason_from_plan(full_plan), messages.c_str());
  }

  tex_gpu_graph::CacheRequest cache_request;
  if (!tex_gpu_integration::build_cache_request(*ntree, targets, &cache_request, &build_error)) {
    return fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, build_error.c_str());
  }
  const tex_gpu_graph::EvalContext eval_context = tex_gpu_integration::eval_context_from_options(
      options, tileable, tex_gpu_integration::current_gpu_context_key());
  const tex_gpu_graph::RevisionTable revision_table =
      tex_gpu_graph::compute_revisions(cache_request, eval_context);
  if (!revision_table.ok) {
    return fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, revision_table.error.c_str());
  }

  std::vector<TargetCacheMeta> metas(size_t(targets.size()));
  for (int i = 0; i < int(targets.size()); i++) {
    TargetCacheMeta &meta = metas[size_t(i)];
    const tex_gpu_graph::OutputRequest &out = request.outputs[size_t(i)];
    if (out.node < 0 || out.node >= int(node_keys.size())) {
      return fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Target producer is outside the planned graph");
    }
    const bNode &target_node = *targets[i].node;
    /* Match the cache request key format. */
    meta.identity.node = tex_gpu_integration::node_key(*ntree, target_node);
    meta.identity.socket = targets[i].color_input_index;
    meta.revision = revision_table.revision(meta.identity.node, meta.identity.socket);
    meta.contract = out.contract;
    meta.cacheable = !meta.revision.empty();

    VType channel = VType::Color;
    int color_i = 0;
    for (const bNodeSocket &sock : target_node.inputs) {
      if (color_i == targets[i].color_input_index) {
        if (!vtype_from_socket(sock.type, channel)) {
          channel = VType::Color;
        }
        break;
      }
      color_i++;
    }
    if (targets[i].color_input_index == 0 && target_node.type_legacy == TEX_NODE_OUTPUT) {
      const TextureChannel tchan = TextureChannel(target_node.custom2);
      if (tchan == TextureChannel::Float) {
        channel = VType::Float;
      }
      else if (tchan == TextureChannel::Vector) {
        channel = VType::Vector;
      }
      else {
        channel = VType::Color;
      }
    }
    meta.target_channel = channel;
  }

  const std::string scope = tex_gpu_integration::tree_scope_key(*ntree);

  std::lock_guard<std::recursive_mutex> lock(g_eval_mutex);
  if (!g_context_created) {
    if (!tex_gpu_ensure_context()) {
      return fail(TEX_EVAL_FALLBACK_NO_CONTEXT, "GPU context is not available");
    }
  }
  if (!g_context_created) {
    return fail(TEX_EVAL_FALLBACK_NO_CONTEXT, "GPU context is not available");
  }
  SecondaryContextScope scope_guard;
  ensure_gpu_runtime();
  prune_tree_cache_entries(*ntree, scope, revision_table);

  std::vector<int> misses;
  size_t hit_count = 0;
  double hit_transfer_ms = 0.0;
  for (int i = 0; i < int(targets.size()); i++) {
    TargetCacheMeta &meta = metas[size_t(i)];
    if (!meta.cacheable) {
      misses.push_back(i);
      continue;
    }
    const tex_gpu_graph::LookupResult lookup =
        g_output_cache->lookup(meta.identity, meta.revision);
    bool hit = false;
    if (lookup.status == tex_gpu_graph::LookupStatus::Hit && lookup.payload_id != 0) {
      auto pit = g_cache_payloads.find(lookup.payload_id);
      if (pit != g_cache_payloads.end() && g_texture_pool->has_live(pit->second.texture_id) &&
          pit->second.contract == meta.contract)
      {
        const double t_start = now_seconds();
        const size_t pixel_count = size_t(options.width) * size_t(options.height);
        /* BF-P9: direct readback into r_rects (no temp alloc + memcpy). */
        if (GPU_texture_read_size_get(pit->second.texture, GPU_DATA_FLOAT, 0) ==
            pixel_count * 4 * sizeof(float)) {
          GPU_texture_read(pit->second.texture, GPU_DATA_FLOAT, 0, r_rects[i]);
          pit->second.last_used = ++g_payload_clock;
          hit_transfer_ms += now_seconds() - t_start;
          hit = true;
          hit_count++;
        }
      }
      else if (pit != g_cache_payloads.end()) {
        const tex_gpu_graph::InvalidationResult inv =
            g_output_cache->invalidate_output(meta.identity);
        release_invalidated_payloads(inv.released_payloads);
      }
    }
    if (!hit) {
      misses.push_back(i);
    }
  }
  stats.transfer_ms += hit_transfer_ms;

  if (misses.empty()) {
    stats.backend_used = TEX_EVAL_USED_GPU;
    stats.fallback_reason = TEX_EVAL_FALLBACK_NONE;
    stats.cache_hit = true;
    stats.nodes_evaluated = int(request.nodes.size());
    if (std::getenv("TEXTURE_GPU_DEBUG") != nullptr) {
      const tex_gpu_graph::CacheStats cs = g_output_cache->stats();
      const tex_gpu_pool::PoolStats ps = g_texture_pool->stats();
      fprintf(stderr,
              "[Texture GPU] eval %dx%d targets=%d cache=1 hits=%zu misses=%zu result_hit=1 "
              "passes=0 eval=0.00ms transfer=%.2fms pool_live=%zuKB pool_peak=%zuKB\n",
              options.width,
              options.height,
              int(targets.size()),
              size_t(hit_count),
              size_t(cs.misses),
              stats.transfer_ms,
              ps.live_bytes / 1024,
              ps.peak_live_bytes / 1024);
    }
    if (r_stats != nullptr) {
      *r_stats = stats;
    }
    return true;
  }

  /* Plan only the missed targets; hits keep their cached textures. */
  std::vector<TexEvalTarget> sub_targets_specs;
  sub_targets_specs.reserve(misses.size());
  std::vector<float *> sub_rects(misses.size());
  std::vector<TargetCacheMeta> sub_metas;
  sub_metas.reserve(misses.size());
  for (size_t k = 0; k < misses.size(); k++) {
    sub_targets_specs.push_back(targets[misses[k]]);
    sub_rects[k] = r_rects[misses[k]];
    sub_metas.push_back(metas[size_t(misses[k])]);
  }

  tex_gpu_graph::PlanRequest sub_request;
  std::vector<const bNode *> sub_nodes;
  std::vector<std::string> sub_profiler_keys;
  std::vector<std::string> sub_keys;
  if (!tex_gpu_integration::build_plan_request(*ntree,
                                              Span<TexEvalTarget>(sub_targets_specs),
                                              options,
                                              tileable,
                                              &sub_request,
                                              &sub_nodes,
                                              &build_error,
                                              &sub_keys,
                                              prof_guard.session ? &sub_profiler_keys : nullptr))
  {
    return fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, build_error.c_str());
  }
  const tex_gpu_graph::Plan sub_plan = tex_gpu_graph::plan_passes(sub_request);
  if (!sub_plan.ok) {
    return fail(fallback_reason_from_plan(sub_plan), "Sub-plan for missed targets failed");
  }

  for (size_t k = 0; k < sub_targets_specs.size(); k++) {
    if (sub_targets_specs[k].alpha_input_index >= 0) {
      if (sub_plan.passes.size() != 1 ||
          sub_plan.passes[0].kind != tex_gpu_graph::OpClass::Pointwise)
      {
        return fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE,
                    "Explicit alpha input requires the single-pass pointwise path");
      }
    }
  }

  bool shader_hits = true;
  std::string dispatch_error;
  int dispatch_fallback = TEX_EVAL_FALLBACK_NONE;
  bool ok = false;
  const double t_dispatch_start = now_seconds();
  if (sub_plan.passes.size() == 1 &&
      sub_plan.passes[0].kind == tex_gpu_graph::OpClass::Pointwise)
  {
    ok = dispatch_fast_pointwise(*ntree,
                                 Span<TexEvalTarget>(sub_targets_specs),
                                 options,
                                 sub_rects.data(),
                                 Span<TargetCacheMeta>(sub_metas),
                                 revision_table,
                                 stats,
                                 shader_hits,
                                 dispatch_error,
                                 dispatch_fallback);
  }
  else {
    for (const tex_gpu_graph::Pass &pass : sub_plan.passes) {
      if (pass.kind == tex_gpu_graph::OpClass::Global) {
        /* Blur (COM01), Bilateral Blur (COM02) and Dilate/Erode (COM03) are the registered
         * Global pass operations. Their passes read their inputs whole through the GPU04 sampler
         * and write one output per pixel. */
        bool supported = true;
        int gn_count = 0;
        for (const int node_i : pass.nodes) {
          if (node_i < 0 || node_i >= int(sub_nodes.size()) || sub_nodes[size_t(node_i)] == nullptr) {
            supported = false;
            break;
          }
          if (tex_gpu_graph::classify_node(sub_nodes[size_t(node_i)]->type_legacy).cls ==
              tex_gpu_graph::OpClass::Pointwise) {
            continue; /* Pointwise chain fused into the Global pass (planner 5b). */
          }
          gn_count++;
          if ((sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_BLUR &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_BILATERAL_BLUR &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_DILATE_ERODE &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_WARP &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_DIRECTIONAL_WARP &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_MULTI_DIRECTIONAL_WARP &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_SLOPE_BLUR &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_NON_UNIFORM_BLUR &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_DISTANCE_TRANSFORM &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_HEIGHT_TO_NORMAL &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_VALUE_TO_NORMAL &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_VALUE_TO_AO &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_NORMAL_TO_AO &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_NORMAL_TO_HEIGHT &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_DIRT &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_EDGE_WEAR &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_CURVATURE &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_NORMAL_TO_CURVATURE &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_FLOOD_FILL &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_AUTO_LEVELS &&
               sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_SCATTER))
          {
            supported = false;
            break;
          }
        }
        if (!supported || gn_count != 1) {
          dispatch_fallback = TEX_EVAL_FALLBACK_UNSUPPORTED_NODE;
          dispatch_error = "Global image operations are not implemented yet";
          ok = false;
          break;
        }
      }
      if (pass.kind == tex_gpu_graph::OpClass::Neighborhood) {
        /* TextureNodeGPUTest (validation) and TextureNodeFilter (COM04, fixed 3x3) are the
         * registered Neighborhood pass operations. */
        bool supported = true;
        int gn_count = 0;
        for (const int node_i : pass.nodes) {
          if (node_i < 0 || node_i >= int(sub_nodes.size()) ||
              sub_nodes[size_t(node_i)] == nullptr)
          {
            supported = false;
            break;
          }
          if (tex_gpu_graph::classify_node(sub_nodes[size_t(node_i)]->type_legacy).cls ==
              tex_gpu_graph::OpClass::Pointwise) {
            continue; /* Pointwise chain fused into the Neighborhood pass (planner 5b). */
          }
          gn_count++;
          if (sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_GPU_TEST &&
              sub_nodes[size_t(node_i)]->type_legacy != TEX_NODE_FILTER)
          {
            supported = false;
            break;
          }
        }
        supported = supported && gn_count == 1;
        if (!supported) {
          dispatch_fallback = TEX_EVAL_FALLBACK_UNSUPPORTED_NODE;
          dispatch_error = "Neighborhood operation is not registered in the GPU dispatcher";
          ok = false;
          break;
        }
      }
    }
    if (dispatch_fallback == TEX_EVAL_FALLBACK_NONE) {
      ok = dispatch_multipass_plan(*ntree,
                                   sub_plan,
                                   sub_nodes,
                                   sub_profiler_keys,
                                   sub_keys,
                                   Span<TexEvalTarget>(sub_targets_specs),
                                   options,
                                   sub_rects.data(),
                                   Span<TargetCacheMeta>(sub_metas),
                                   revision_table,
                                   stats,
                                   shader_hits,
                                   dispatch_error,
                                   dispatch_fallback);
    }
  }
  const double dispatch_ms = now_seconds() - t_dispatch_start;
  if (!ok) {
    return fail(dispatch_fallback != TEX_EVAL_FALLBACK_NONE ? dispatch_fallback :
                                                                TEX_EVAL_FALLBACK_EXEC_ERROR,
                dispatch_error.empty() ? "GPU dispatch failed" : dispatch_error.c_str());
  }

  stats.backend_used = TEX_EVAL_USED_GPU;
  stats.fallback_reason = TEX_EVAL_FALLBACK_NONE;
  stats.cache_hit = (hit_count > 0) ? true : shader_hits;
  if (prof_guard.session != nullptr && !targets.is_empty()) {
    const double transfer_share = stats.transfer_ms / double(targets.size());
    const double buffer_mb = double(options.width) * double(options.height) * 16.0 /
                             (1024.0 * 1024.0);
    for (int i = 0; i < int(targets.size()); i++) {
      if (targets[i].node == nullptr) {
        continue;
      }
      char key[48];
      prof_node_key(targets[i].node, key, sizeof(key));
      if (transfer_share > 0.0) {
        tex_profiler_node_add_transfer(prof_guard.session, key, transfer_share);
      }
      /* One CPU result buffer is materialized per target output. */
      tex_profiler_node_add_materialization(prof_guard.session, key, 1, buffer_mb);
    }
  }
  if (hit_count == 0 && !shader_hits) {
    stats.cache_hit = false;
  }
  if (std::getenv("TEXTURE_GPU_DEBUG") != nullptr) {
    const tex_gpu_graph::CacheStats cs = g_output_cache->stats();
    const tex_gpu_pool::PoolStats ps = g_texture_pool->stats();
    fprintf(stderr,
            "[Texture GPU] eval %dx%d targets=%d cache=%d hits=%zu misses=%zu passes=%zu "
            "images=%zu pool_live=%zuKB pool_cached=%zuKB pool_peak=%zuKB allocs=%llu "
            "reuse=%llu compile=%.2fms eval=%.2fms dispatch=%.2fms transfer=%.2fms "
            "vram=%.2fMB\n",
            options.width,
            options.height,
            int(targets.size()),
            int(stats.cache_hit),
            size_t(hit_count),
            size_t(cs.misses),
            sub_plan.passes.size(),
            sub_plan.images.size(),
            ps.live_bytes / 1024,
            ps.cached_bytes / 1024,
            ps.peak_live_bytes / 1024,
            (unsigned long long)ps.allocation_calls,
            (unsigned long long)ps.cache_reuses,
            stats.compile_ms,
            stats.eval_ms,
            dispatch_ms,
            stats.transfer_ms,
            stats.vram_mb);
  }
  if (r_stats != nullptr) {
    *r_stats = stats;
  }
  return true;
}

void tex_gpu_shutdown()
{
  std::lock_guard<std::recursive_mutex> lock(g_eval_mutex);
  if (!g_context_created) {
    g_shader_cache.clear();
    tex_material_cache_clear();
    return;
  }
  if (GPU_is_init()) {
    gpu::GPUSecondaryContextSavedState prev{};
    gpu::GPU_secondary_context_activate_saved(g_secondary_context, &prev);
    for (auto &item : g_shader_cache) {
      free_entry_resources(item.second);
    }
    clear_output_cache_runtime();
    g_texture_pool.reset();
    g_output_cache.reset();
    gpu::GPU_secondary_context_restore_saved(g_secondary_context, prev);
  }
  g_shader_cache.clear();
  tex_material_cache_clear();
  g_cache_payloads.clear();
  if (GPU_is_init()) {
    gpu::GPU_destroy_secondary_context(g_secondary_context);
  }
  g_secondary_context = {};
  g_context_created = false;
}

}  // namespace blender
