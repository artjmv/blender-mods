/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup DNA
 */

#pragma once

#include "BLI_enum_flags.hh"
#include "BLI_math_constants.hh"

#include "DNA_ID.h"
#include "DNA_colorband_types.h"
#include "DNA_defs.h"
#include "DNA_image_types.h" /* ImageUser */
#include "DNA_material_types.h"

namespace blender {

struct AnimData;
struct ColorBand;
struct CurveMapping;
struct Image;
struct Object;
struct PreviewImage;
struct Tex;

/* -------------------------------------------------------------------- */
/** \name #TexMapping Types
 * \{ */

/** #TexMapping::flag bit-mask. */
enum eTexMapping_Flag : int {
  TEXMAP_CLIP_MIN = 1 << 0,
  TEXMAP_CLIP_MAX = 1 << 1,
  TEXMAP_UNIT_MATRIX = 1 << 2,
};
ENUM_OPERATORS(eTexMapping_Flag)

/** #TexMapping::type. */
enum eTexMapping_Type : int {
  TEXMAP_TYPE_POINT = 0,
  TEXMAP_TYPE_TEXTURE = 1,
  TEXMAP_TYPE_VECTOR = 2,
  TEXMAP_TYPE_NORMAL = 3,
};

/** #ColorMapping::flag bit-mask. */
enum eColorMapping_Flag : int {
  COLORMAP_USE_RAMP = 1,
};
ENUM_OPERATORS(eColorMapping_Flag)

/** \} */

/* -------------------------------------------------------------------- */
/** \name #Tex Types
 * \{ */

/** #Tex::type. */
enum eTex_Type : short {
  TEX_NONE = 0,
  TEX_CLOUDS = 1,
  TEX_WOOD = 2,
  TEX_MARBLE = 3,
  TEX_MAGIC = 4,
  TEX_BLEND = 5,
  TEX_STUCCI = 6,
  TEX_NOISE = 7,
  TEX_IMAGE = 8,
  // TEX_PLUGIN = 9,  /* Deprecated */
  // TEX_ENVMAP = 10, /* Deprecated */
  TEX_MUSGRAVE = 11,
  TEX_VORONOI = 12,
  TEX_DISTNOISE = 13,
  // TEX_POINTDENSITY = 14, /* Deprecated */
  // TEX_VOXELDATA = 15,    /* Deprecated */
  // TEX_OCEAN = 16,        /* Deprecated */
  /** Native texture defined by a Texture Node Editor tree. */
  TEX_NODES = 17,
};

/** #Tex::stype musgrave. */
enum eTex_MusgraveType : short {
  TEX_MFRACTAL = 0,
  TEX_RIDGEDMF = 1,
  TEX_HYBRIDMF = 2,
  TEX_FBM = 3,
  TEX_HTERRAIN = 4,
};

/** #Tex::noisebasis, #Tex::noisebasis2. */
enum eTex_NoiseBasis : short {
  TEX_BLENDER = 0,
  TEX_STDPERLIN = 1,
  TEX_NEWPERLIN = 2,
  TEX_VORONOI_F1 = 3,
  TEX_VORONOI_F2 = 4,
  TEX_VORONOI_F3 = 5,
  TEX_VORONOI_F4 = 6,
  TEX_VORONOI_F2F1 = 7,
  TEX_VORONOI_CRACKLE = 8,
  TEX_CELLNOISE = 14,
};

/** #Tex::vn_distm voronoi distance metrics. */
enum eTex_VoronoiDistMetric : short {
  TEX_DISTANCE = 0,
  TEX_DISTANCE_SQUARED = 1,
  TEX_MANHATTAN = 2,
  TEX_CHEBYCHEV = 3,
  TEX_MINKOVSKY_HALF = 4,
  TEX_MINKOVSKY_FOUR = 5,
  TEX_MINKOVSKY = 6,
};

/** #Tex::imaflag bit-mask. */
enum eTex_ImaFlag : short {
  TEX_INTERPOL = 1 << 0,
  TEX_USEALPHA = 1 << 1,
  TEX_IMAROT = 1 << 4,
  TEX_CALCALPHA = 1 << 5,
  TEX_NORMALMAP = 1 << 11,
  TEX_DERIVATIVEMAP = 1 << 14,
};
ENUM_OPERATORS(eTex_ImaFlag)

/** #Tex::flag bit-mask. */
enum eTex_Flag : short {
  TEX_COLORBAND = 1 << 0,
  TEX_FLIPBLEND = 1 << 1,
  TEX_NEGALPHA = 1 << 2,
  TEX_CHECKER_ODD = 1 << 3,
  TEX_CHECKER_EVEN = 1 << 4,
  TEX_PRV_ALPHA = 1 << 5,
  TEX_PRV_NOR = 1 << 6,
  TEX_REPEAT_XMIR = 1 << 7,
  TEX_REPEAT_YMIR = 1 << 8,
  TEX_DS_EXPAND = 1 << 9,
  TEX_NO_CLAMP = 1 << 10,
};
ENUM_OPERATORS(eTex_Flag)

/** #Tex::tile_flags bit-mask: periodic (tileable) procedural texture output. */
#define TEX_TILE_ON (1 << 0)
/** Axis disabled while #TEX_TILE_ON is set (both axes are enabled by default). */
#define TEX_TILE_X_OFF (1 << 1)
#define TEX_TILE_Y_OFF (1 << 2)
/** Axis disabled on Z (procedural 3D textures). */
#define TEX_TILE_Z_OFF (1 << 3)

/** #bNode::custom1 pattern for the procedural Shape texture node. */
enum eTex_ShapePattern : short {
  /* Legacy identifiers (0-6) are preserved for .blend compatibility. */
  TEX_SHAPE_CIRCLE = 0,
  TEX_SHAPE_SQUARE = 1,
  TEX_SHAPE_DIAMOND = 2,
  TEX_SHAPE_TRIANGLE = 3,
  TEX_SHAPE_PENTAGON = 4,
  TEX_SHAPE_HEXAGON = 5,
  TEX_SHAPE_STAR = 6,
  /* GEN01 catalog extension (27 shapes; total 34 enum entries including legacy Pentagon). */
  TEX_SHAPE_RECTANGLE = 7,
  TEX_SHAPE_ELLIPSE = 8,
  TEX_SHAPE_POLYGON = 9,
  TEX_SHAPE_CROSS = 10,
  TEX_SHAPE_ROUNDED_SQUARE = 11,
  TEX_SHAPE_ROUNDED_RECTANGLE = 12,
  TEX_SHAPE_CAPSULE = 13,
  TEX_SHAPE_RING = 14,
  TEX_SHAPE_CRESCENT = 15,
  TEX_SHAPE_ARC = 16,
  TEX_SHAPE_SECTOR = 17,
  TEX_SHAPE_CONE = 18,
  TEX_SHAPE_PYRAMID = 19,
  TEX_SHAPE_HEMISPHERE = 20,
  TEX_SHAPE_PARABOLOID = 21,
  TEX_SHAPE_BELL = 22,
  TEX_SHAPE_RIDGED_BELL = 23,
  TEX_SHAPE_GAUSSIAN = 24,
  TEX_SHAPE_THORN = 25,
  TEX_SHAPE_LINEAR_GRADIENT = 26,
  TEX_SHAPE_RADIAL_GRADIENT = 27,
  TEX_SHAPE_ANGULAR_GRADIENT = 28,
  TEX_SHAPE_GRADATION = 29,
  TEX_SHAPE_BRICK = 30,
  TEX_SHAPE_ARROW = 31,
  TEX_SHAPE_WAVE = 32,
  TEX_SHAPE_SUPERELLIPSE = 33,
  TEX_SHAPE_MAX = 34,
};

/** #bNode::custom1 pattern for the procedural Pattern texture node. */
enum eTex_PatternKind : short {
  TEX_PATTERN_CHECKER = 0,
  TEX_PATTERN_BRICKS = 1,
  TEX_PATTERN_DIAMOND = 2,
  TEX_PATTERN_LINES_H = 3,
  TEX_PATTERN_LINES_V = 4,
  TEX_PATTERN_GRID = 5,
  TEX_PATTERN_DOTS = 6,
  TEX_PATTERN_DIAGONAL = 7,
  /* GEN08 advanced periodic families. Existing ids 0..7 and their socket layout stay frozen. */
  TEX_PATTERN_STRIPES = 8,
  TEX_PATTERN_WAVES = 9,
  TEX_PATTERN_ZIGZAG = 10,
  TEX_PATTERN_RETICLE = 11,
  TEX_PATTERN_TRI_GRID = 12,
  TEX_PATTERN_MOTIF = 13,
  TEX_PATTERN_MAX = 14,
};

/** #bNode::custom1 layout mode for the procedural Pattern Maker texture node. */
enum eTex_PatternMakerLayout : short {
  TEX_PATTERN_MAKER_NONE = 0,
  TEX_PATTERN_MAKER_MIRROR_X = 1,
  TEX_PATTERN_MAKER_MIRROR_Y = 2,
  TEX_PATTERN_MAKER_CHECKER_MIRROR = 3,
  TEX_PATTERN_MAKER_CHECKER_SWAP = 4,
  TEX_PATTERN_MAKER_MAX = 5,
};

/** Curated Shape families exposed as the ornamental motif of the Pattern node (`custom2`).
 * The ids are `eTex_ShapeType` values so the Shape math library is reused without duplicating
 * the figures. */
enum eTex_PatternMotif : short {
  TEX_PATTERN_MOTIF_CIRCLE = TEX_SHAPE_CIRCLE,
  TEX_PATTERN_MOTIF_DIAMOND = TEX_SHAPE_DIAMOND,
  TEX_PATTERN_MOTIF_HEXAGON = TEX_SHAPE_HEXAGON,
  TEX_PATTERN_MOTIF_STAR = TEX_SHAPE_STAR,
  TEX_PATTERN_MOTIF_CROSS = TEX_SHAPE_CROSS,
  TEX_PATTERN_MOTIF_RING = TEX_SHAPE_RING,
  TEX_PATTERN_MOTIF_CRESCENT = TEX_SHAPE_CRESCENT,
  TEX_PATTERN_MOTIF_ARROW = TEX_SHAPE_ARROW,
};

/** #bNode::custom1 filter kernel for the procedural Blur texture node. The values match the
 * order of `blender::math::FilterKernel` (Box, Tent, Quad, Cubic, Catrom, Gauss, Mitch) so the
 * CPU evaluator can forward the stored value straight to `math::filter_kernel_value`. */
enum eTex_BlurFilter : short {
  TEX_BLUR_BOX = 0,
  TEX_BLUR_TENT = 1,
  TEX_BLUR_QUAD = 2,
  TEX_BLUR_CUBIC = 3,
  TEX_BLUR_CATROM = 4,
  TEX_BLUR_GAUSS = 5,
  TEX_BLUR_MITCH = 6,
  /** Compositor "Fast Gaussian"; evaluated as an exact Gaussian by the texture Blur node. */
  TEX_BLUR_FAST_GAUSS = 7,
  TEX_BLUR_MAX = 8,
};

/** #bNode::custom2 bit of the Blur texture node: evaluate the kernel as a separable product
 * of two 1D convolutions (compositor "Separable" toggle). */
#define TEX_BLUR_SEPARABLE_ON (1 << 1)

/** #bNode::custom1 method for the Dilate/Erode texture node. The values match the order of the
 * compositor Dilate/Erode method menu. */
enum eTex_DilateErodeMethod : short {
  TEX_DILATE_STEP = 0,
  TEX_DILATE_DISTANCE = 1,
  TEX_DILATE_THRESHOLD = 2,
  TEX_DILATE_FEATHER = 3,
  TEX_DILATE_METHOD_MAX = 4,
};

/** #bNode::custom1 connectivity for the Flood Fill texture node (REG01), low bits. */
enum eTex_FloodFillConnectivity : short {
  /** 4-connected regions: orthogonal neighbours only. */
  TEX_FF_CONNECTIVITY_4 = 0,
  /** 8-connected regions: orthogonal and diagonal neighbours. */
  TEX_FF_CONNECTIVITY_8 = 1,
  TEX_FF_CONNECTIVITY_MAX = 2,
};

/** #bNode::custom2 bit of the Distance Transform texture node: signed distance (negative inside
 * the mask, positive outside). Stored in custom2 bit 1, next to #TEX_TILE_ON in bit 0. */
#define TEX_DT_SIGNED (1 << 1)

/** #bNode::custom1 units for the Distance Transform texture node (DST01), low bits. */
enum eTex_DistanceTransformUnits : short {
  /** Distance in pixels. */
  TEX_DT_UNITS_PIXELS = 0,
  /** Distance divided by the domain maximum (half diagonal when tileable, full clipped
   * diagonal otherwise); an empty mask returns 1. */
  TEX_DT_UNITS_NORMALIZED = 1,
  TEX_DT_UNITS_MAX = 2,
};

/** #bNode::custom1 profile for the Bevel texture node (DST02), low 2 bits. */
enum eTex_BevelProfile : short {
  /** Linear ramp `t`. */
  TEX_BEVEL_PROFILE_LINEAR = 0,
  /** Smoothstep ramp `t * t * (3 - 2t)`. */
  TEX_BEVEL_PROFILE_SMOOTH = 1,
  /** Circular arc `sqrt(1 - (1 - t)^2)`. */
  TEX_BEVEL_PROFILE_ROUND = 2,
  TEX_BEVEL_PROFILE_MAX = 3,
};

/** #bNode::custom1 method for the Auto Levels texture node (MSK04), low bit. */
enum eTex_AutoLevelsMethod : short {
  /** Normalize all RGB channels with the global luminance range. */
  TEX_AUTO_LEVELS_LUMINANCE = 0,
  /** Normalize every RGB channel independently with its own global range. */
  TEX_AUTO_LEVELS_CHANNEL = 1,
  TEX_AUTO_LEVELS_METHOD_MAX = 2,
};

enum eTex_BevelFlags : short {
  TEX_BEVEL_ANGULAR = 2,
  TEX_BEVEL_NON_UNIFORM = 4,
  TEX_BEVEL_CURVE = 8,
};

/** #bNode::custom1 combination mode for the Multi Directional Warp texture node (WRP03). Each of
 * the `N` directions samples the Color input with the Directional Warp math (WRP02) at the same
 * pixel; the sampled RGBA results are then combined channel-wise. */
enum eTex_MultiDirectionalWarpCombine : short {
  /** Arithmetic mean of the N directional samples (identity when N == 1). */
  TEX_MDW_COMBINE_AVERAGE = 0,
  /** Per-channel maximum of the N directional samples (identity when N == 1). */
  TEX_MDW_COMBINE_MAXIMUM = 1,
  /** Per-channel minimum of the N directional samples (identity when N == 1). */
  TEX_MDW_COMBINE_MINIMUM = 2,
  TEX_MDW_COMBINE_MAX = 3,
};

/** #bNode::custom1 combination mode for the Slope Blur texture node (WRP04). Each of the
 * iterative gradient-aligned samples of the Color input is combined channel-wise. */
enum eTex_SlopeBlurCombine : short {
  /** Arithmetic mean of the iterative samples (identity when Samples == 1). */
  TEX_SB_COMBINE_AVERAGE = 0,
  /** Per-channel maximum of the iterative samples (identity when Samples == 1). */
  TEX_SB_COMBINE_MAXIMUM = 1,
  /** Per-channel minimum of the iterative samples (identity when Samples == 1). */
  TEX_SB_COMBINE_MINIMUM = 2,
  TEX_SB_COMBINE_MAX = 3,
};

/** #bNode::custom1 filter type for the Filter texture node (COM04). The values and kernels
 * match `CMPNodeFilterMethod` (`CMP_NODE_FILTER_*`) of the compositor Filter node. */
enum eTex_FilterType : short {
  TEX_FILTER_SOFT = 0,
  TEX_FILTER_SHARPEN = 1,
  TEX_FILTER_LAPLACE = 2,
  TEX_FILTER_SOBEL = 3,
  TEX_FILTER_PREWITT = 4,
  TEX_FILTER_KIRSCH = 5,
  TEX_FILTER_SHADOW = 6,
  TEX_FILTER_SHARPEN_DIAMOND = 7,
  TEX_FILTER_MAX = 8,
};

/** Falloff curve for the Dilate/Erode Feather method, packed into #bNode::custom1 bits 4..7
 * together with #eTex_DilateErodeMethod in bits 0..2. The values match
 * `eTool_ProportionalFalloff` (PROP_*) used by the compositor falloff menu. */
enum eTex_DilateFalloff : short {
  TEX_DILATE_FALLOFF_SMOOTH = 0,
  TEX_DILATE_FALLOFF_SPHERE = 1,
  TEX_DILATE_FALLOFF_ROOT = 2,
  TEX_DILATE_FALLOFF_SHARP = 3,
  TEX_DILATE_FALLOFF_LIN = 4,
  TEX_DILATE_FALLOFF_INVSQUARE = 7,
};

/** #Tex::extend (starts with 1 because of backward compatibility). */
enum eTex_Extend : short {
  TEX_EXTEND = 1,
  TEX_CLIP = 2,
  TEX_REPEAT = 3,
  TEX_CLIPCUBE = 4,
  TEX_CHECKER = 5,
};

/** #Tex::noisetype type. */
enum eTex_NoiseType : short {
  TEX_NOISESOFT = 0,
  TEX_NOISEPERL = 1,
};

/** #Tex::noisebasis2 wood waveforms. */
enum eTex_WoodWaveform : short {
  TEX_SIN = 0,
  TEX_SAW = 1,
  TEX_TRI = 2,
};

/** #Tex::stype wood types. */
enum eTex_WoodType : short {
  TEX_BAND = 0,
  TEX_RING = 1,
  TEX_BANDNOISE = 2,
  TEX_RINGNOISE = 3,
};

/** #Tex::stype cloud types. */
enum eTex_CloudType : short {
  TEX_DEFAULT = 0,
  TEX_COLOR = 1,
};

/** #Tex::stype marble types. */
enum eTex_MarbleType : short {
  TEX_SOFT = 0,
  TEX_SHARP = 1,
  TEX_SHARPER = 2,
};

/** #Tex::stype blend types. */
enum eTex_BlendType : short {
  TEX_LIN = 0,
  TEX_QUAD = 1,
  TEX_EASE = 2,
  TEX_DIAG = 3,
  TEX_SPHERE = 4,
  TEX_HALO = 5,
  TEX_RAD = 6,
};

/** #Tex::stype stucci types. */
enum eTex_StucciType : short {
  TEX_PLASTIC = 0,
  TEX_WALLIN = 1,
  TEX_WALLOUT = 2,
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name #TexMapping Types
 * \{ */

/** #Tex::vn_coltype voronoi color types. */
enum eTex_VoronoiColType : short {
  TEX_INTENSITY = 0,
  TEX_COL1 = 1,
  TEX_COL2 = 2,
  TEX_COL3 = 3,
};

/** Return value. */
enum eTex_ReturnValue : short {
  TEX_INT = 0,
  TEX_RGB = 1,
};

/**
 * - #Material::pr_texture
 * - #Light::pr_texture
 * - #World::pr_texture
 * - #FreestyleLineStyle::pr_texture
 */
enum eTex_PreviewType : short {
  TEX_PR_TEXTURE = 0,
  TEX_PR_OTHER = 1,
  TEX_PR_BOTH = 2,
};

/**
 * #TexMapping::projx
 * #TexMapping::projy
 * #TexMapping::projz
 */
enum eTex_Projection : char {
  PROJ_N = 0,
  PROJ_X = 1,
  PROJ_Y = 2,
  PROJ_Z = 3,
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name #MTex Types
 * \{ */

/** #MTex::mapping. */
enum eMTex_Mapping : char {
  MTEX_FLAT = 0,
  MTEX_CUBE = 1,
  MTEX_TUBE = 2,
  MTEX_SPHERE = 3,
};

/** #MTex::blendtype. */
enum eMTex_BlendType : short {
  MTEX_BLEND = 0,
  MTEX_MUL = 1,
  MTEX_ADD = 2,
  MTEX_SUB = 3,
  MTEX_DIV = 4,
  MTEX_DARK = 5,
  MTEX_DIFF = 6,
  MTEX_LIGHT = 7,
  MTEX_SCREEN = 8,
  MTEX_OVERLAY = 9,
  MTEX_BLEND_HUE = 10,
  MTEX_BLEND_SAT = 11,
  MTEX_BLEND_VAL = 12,
  MTEX_BLEND_COLOR = 13,
  MTEX_SOFT_LIGHT = 15,
  MTEX_LIN_LIGHT = 16,
};

/** #MTex::brush_map_mode. */
enum eMTex_BrushMapMode : char {
  MTEX_MAP_MODE_VIEW = 0,
  MTEX_MAP_MODE_TILED = 1,
  MTEX_MAP_MODE_3D = 2,
  MTEX_MAP_MODE_AREA = 3,
  MTEX_MAP_MODE_RANDOM = 4,
  MTEX_MAP_MODE_STENCIL = 5,
};

/**
 * #MTex::brush_angle_mode_legacy.
 *
 * Deprecated, use BrushTipSettings.flags instead.
 */
enum eMTex_BrushAngleMode : char {
  MTEX_ANGLE_RANDOM = 1,
  MTEX_ANGLE_RAKE = 2,
};
ENUM_OPERATORS(eMTex_BrushAngleMode)

/** \} */

/* -------------------------------------------------------------------- */
/** \name #MTex
 * \{ */

struct MTex {
  DNA_DEFINE_CXX_METHODS(MTex)

  short texco = TEXCO_UV, mapto = MAP_COL;
  eMTex_BlendType blendtype = MTEX_BLEND;
  char _pad2[2] = {};
  struct Object *object = nullptr;
  struct Tex *tex = nullptr;
  char uvname[/*MAX_CUSTOMDATA_LAYER_NAME*/ 68] = "";

  eTex_Projection projx = PROJ_X, projy = PROJ_Y, projz = PROJ_Z;
  eMTex_Mapping mapping = MTEX_FLAT;
  eMTex_BrushMapMode brush_map_mode = MTEX_MAP_MODE_VIEW;
  /* Deprecated, use BrushTipSettings.flags instead. */
  eMTex_BrushAngleMode brush_angle_mode_legacy = {};

  /**
   * Legacy per-consumer output index read only by the 504.23 file migration and then cleared.
   * New code uses #Tex::texture_output_id.
   */
  short which_output = 0;

  float ofs[3] = {0.0f, 0.0f, 0.0f};
  float size[3] = {1.0f, 1.0f, 1.0f};
  /* Deprecated, use BrushTipSettings.angle instead. */
  float rot_legacy = 0;
  /* Deprecated, use BrushTipSettings.random_angle instead. */
  float random_angle_legacy = 2.0f * float(M_PI);

  float r = 1.0, g = 0.0, b = 1.0, k = 1.0;
  float def_var = 1.0;

  /* common */
  float colfac = 1.0;
  float alphafac = 1.0f;

  /* particles */
  float timefac = 1.0f, lengthfac = 1.0f, clumpfac = 1.0f, dampfac = 1.0f;
  float kinkfac = 1.0f, kinkampfac = 1.0f, roughfac = 1.0f, padensfac = 1.0f, gravityfac = 1.0f;
  float lifefac = 1.0f, sizefac = 1.0f, ivelfac = 1.0f, fieldfac = 1.0f;
  float twistfac = 1.0f;

  /* Rotation of the stencil texture, in radians. */
  float stencil_angle = 0.0f;
  char _pad3[4] = {};
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name #Tex
 * \{ */

struct Tex_Runtime {
  /* The Depsgraph::update_count when this ID was last updated. Covers any IDRecalcFlag. */
  uint64_t last_update = 0;

  /* Runtime diagnostics of the last texture evaluation (not persisted across reloads). */
  /* Backend requested for the last evaluation: 0 AUTO, 1 CPU, 2 GPU. */
  int eval_backend_requested = 0;
  /* Backend that actually produced the last evaluation: 0 NONE, 1 CPU, 2 GPU. */
  int eval_backend_used = 0;
  int eval_fallback_reason = 0;
  int eval_nodes = 0;
  int eval_cache_hit = 0;
  int eval_precision_used = 0;
  float eval_compile_ms = 0.0f;
  float eval_time_ms = 0.0f;
  float eval_transfer_ms = 0.0f;
  float eval_vram_mb = 0.0f;
};

struct Tex {
#ifdef __cplusplus
  DNA_DEFINE_CXX_METHODS(Tex)
  /** See #ID_Type comment for why this is here. */
  static constexpr ID_Type id_type = ID_TE;
#endif

  ID id;
  /** Animation data (must be immediately after id for utilities to use it). */
  struct AnimData *adt = nullptr;

  float noisesize = 0.25, turbul = 5.0;
  float bright = 1.0, contrast = 1.0, saturation = 1.0, rfac = 1.0, gfac = 1.0, bfac = 1.0;
  float filtersize = 1.0;

  /* newnoise: musgrave parameters */
  float mg_H = 1.0, mg_lacunarity = 2.0, mg_octaves = 2.0, mg_offset = 1.0, mg_gain = 1.0;

  /* newnoise: distorted noise amount, musgrave & voronoi output scale */
  float dist_amount = 1.0, ns_outscale = 1.0;

  /* newnoise: voronoi nearest neighbor weights, minkovsky exponent,
   * distance metric & color type */
  float vn_w1 = 1.0;
  float vn_w2 = 0.0;
  float vn_w3 = 0.0;
  float vn_w4 = 0.0;
  float vn_mexp = 2.5;
  eTex_VoronoiDistMetric vn_distm = {};
  eTex_VoronoiColType vn_coltype = {};

  /* noisedepth MUST be <= 30 else we get floating point exceptions */
  short noisedepth = 2;
  eTex_NoiseType noisetype = {};

  /* newnoise: noisebasis type for clouds/marble/etc, noisebasis2 only used for distorted noise */
  eTex_NoiseBasis noisebasis = {}, noisebasis2 = {};

  eTex_ImaFlag imaflag = TEX_INTERPOL | TEX_USEALPHA;
  eTex_Flag flag = TEX_CHECKER_ODD | TEX_NO_CLAMP;
  eTex_Type type = TEX_IMAGE;
  short stype = 0;

  float cropxmin = 0.0, cropymin = 0.0, cropxmax = 1.0, cropymax = 1.0;
  short xrepeat = 1, yrepeat = 1;
  eTex_Extend extend = TEX_REPEAT;

  /* Variables only used for versioning, moved to struct member `iuser`. */
  short _pad0 = {};
  DNA_DEPRECATED int len = 0;
  DNA_DEPRECATED int frames = 0;
  DNA_DEPRECATED int offset = 0;
  DNA_DEPRECATED int sfra = 1;

  float checkerdist = 0, nabla = 0.025; /* also in do_versions. */

  struct ImageUser iuser;

  struct bNodeTree *nodetree = nullptr;
  struct Image *ima = nullptr;
  struct ColorBand *coba = nullptr;
  struct PreviewImage *preview = nullptr;

  char use_nodes = 0;
  /** #TEX_TILE_ON and axis-off bits; zero disables periodic generation (default). */
  char tile_flags = 0;
  /** Texture evaluation precision: 0 Float32. */
  char eval_precision = 0;
  char _pad_eval = 0;
  /** Persistent identifier of the selected classic Output node. Zero follows the default. */
  int texture_output_id = 0;

  Tex_Runtime runtime;
};

/** Used for mapping and texture nodes. */
struct TexMapping {
  float loc[3] = {};
  /** Rotation in radians. */
  float rot[3] = {};
  float size[3] = {};
  eTexMapping_Flag flag = {};
  eTex_Projection projx = {}, projy = {}, projz = {};
  char mapping = 0;
  eTexMapping_Type type = {};

  float mat[4][4] = {};
  float min[3] = {}, max[3] = {};
  struct Object *ob = nullptr;
};

struct ColorMapping {
  struct ColorBand coba;

  float bright = 0, contrast = 0, saturation = 0;
  eColorMapping_Flag flag = {};

  float blend_color[3] = {};
  float blend_factor = 0;
  int blend_type = 0;
  char _pad[4] = {};
};

/** \} */

}  // namespace blender
