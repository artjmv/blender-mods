/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Intermediate texture contract and pass planner for the native GPU Texture evaluator
 * (task GPU01). See node_texture_gpu_graph.hh for the overview.
 *
 * Build modes:
 * - Inside Blender the real `BKE_node_legacy_types.hh` defines the `TEX_NODE_*` ids and the
 *   static_asserts below check the standalone mirror.
 * - With `TEX_GPU_GRAPH_STANDALONE` defined the ids
 *   are mirrored locally so the planner can be compiled without Blender headers.
 */

#include "node_texture_gpu_graph.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <utility>

#ifdef TEX_GPU_GRAPH_STANDALONE
/* Mirror of the TEX_NODE_* ids used by #classify_node. Keep in sync with
 * `blender-mods/source/blender/blenkernel/BKE_node_legacy_types.hh`. */
namespace {
constexpr int SH_NODE_VALUE = 102;
constexpr int TEX_NODE_OUTPUT = 401;
constexpr int TEX_NODE_CHECKER = 402;
constexpr int TEX_NODE_TEXTURE = 403;
constexpr int TEX_NODE_BRICKS = 404;
constexpr int TEX_NODE_MATH = 405;
constexpr int TEX_NODE_RGBTOBW = 407;
constexpr int TEX_NODE_VALTORGB = 408;
constexpr int TEX_NODE_IMAGE = 409;
constexpr int TEX_NODE_CURVE_RGB = 410;
constexpr int TEX_NODE_INVERT = 411;
constexpr int TEX_NODE_HUE_SAT = 412;
constexpr int TEX_NODE_CURVE_TIME = 413;
constexpr int TEX_NODE_ROTATE = 414;
constexpr int TEX_NODE_VIEWER = 415;
constexpr int TEX_NODE_TRANSLATE = 416;
constexpr int TEX_NODE_COORD = 417;
constexpr int TEX_NODE_DISTANCE = 418;
constexpr int TEX_NODE_COMPOSE_LEGACY = 419;
constexpr int TEX_NODE_DECOMPOSE_LEGACY = 420;
constexpr int TEX_NODE_SCALE = 422;
constexpr int TEX_NODE_AT = 423;
constexpr int TEX_NODE_COMBINE_COLOR = 424;
constexpr int TEX_NODE_SEPARATE_COLOR = 425;
constexpr int TEX_NODE_COMBINE_XYZ = 426;
constexpr int TEX_NODE_SEPARATE_XYZ = 427;
constexpr int TEX_NODE_GAMMA = 428;
constexpr int TEX_NODE_BRIGHTCONTRAST = 429;
constexpr int TEX_NODE_CLAMP = 430;
constexpr int TEX_NODE_MAP_RANGE = 431;
constexpr int TEX_NODE_MAPPING = 432;
constexpr int TEX_NODE_CURVE_FLOAT = 433;
constexpr int TEX_NODE_CURVE_VECTOR = 434;
constexpr int TEX_NODE_VECTOR_ROTATE = 435;
constexpr int TEX_NODE_SHAPE = 436;
constexpr int TEX_NODE_NORMAL_BLEND = 437;
constexpr int TEX_NODE_NORMAL_INTENSITY = 439;
constexpr int TEX_NODE_LEVELS = 440;
constexpr int TEX_NODE_PATTERN = 442;
constexpr int TEX_NODE_NORMAL_COMBINE = 443;
constexpr int TEX_NODE_VALUE_SCAN = 444;
constexpr int TEX_NODE_RANDOM_TRANSFORM = 445;
constexpr int TEX_NODE_VALUE_RANGE = 446;
constexpr int TEX_NODE_VALUE_SELECT = 487;
constexpr int TEX_NODE_HEIGHT_BLEND = 447;
constexpr int TEX_NODE_GPU_TEST = 448;
constexpr int TEX_NODE_BLUR = 449;
constexpr int TEX_NODE_BILATERAL_BLUR = 450;
constexpr int TEX_NODE_DILATE_ERODE = 451;
constexpr int TEX_NODE_FILTER = 452;
constexpr int TEX_NODE_WARP = 453;
constexpr int TEX_NODE_DIRECTIONAL_WARP = 455;
constexpr int TEX_NODE_SCATTER = 457;
constexpr int TEX_NODE_MULTI_DIRECTIONAL_WARP = 458;
constexpr int TEX_NODE_SLOPE_BLUR = 459;
constexpr int TEX_NODE_NON_UNIFORM_BLUR = 488;
constexpr int TEX_NODE_DISTANCE_TRANSFORM = 460;
constexpr int TEX_NODE_FLOOD_FILL = 461;
constexpr int TEX_NODE_AUTO_LEVELS = 463;
constexpr int TEX_NODE_EDGE_WEAR = 468;
constexpr int TEX_NODE_CURVATURE = 475;
constexpr int TEX_NODE_NORMAL_TO_CURVATURE = 476;
constexpr int TEX_NODE_PATTERN_MAKER = 469;
constexpr int TEX_NODE_HEIGHT_TO_NORMAL = 470;
constexpr int TEX_NODE_VALUE_TO_AO = 471;
constexpr int TEX_NODE_NORMAL_TO_AO = 477;
constexpr int TEX_NODE_UVMAP = 478;
constexpr int TEX_NODE_NORMAL_TO_HEIGHT = 472;
constexpr int TEX_NODE_NORMAL_FORMAT_CONVERT = 473;
constexpr int TEX_NODE_VALUE_TO_NORMAL = 474;
constexpr int TEX_NODE_CONST_BOOLEAN = 479;
constexpr int TEX_NODE_CONST_COLOR = 480;
constexpr int TEX_NODE_CONST_INT = 481;
constexpr int TEX_NODE_CONST_MENU = 482;
constexpr int TEX_NODE_CONST_STRING = 483;
constexpr int TEX_NODE_CONST_VALUE = 484;
constexpr int TEX_NODE_CONST_VECTOR = 485;
constexpr int TEX_NODE_TEXTURE_RESOLUTION = 486;
constexpr int TEX_NODE_DIRT = 467;
constexpr int TEX_NODE_PROC = 500;
constexpr int TEX_NODE_PROC_MAX = 600;
constexpr int TEX_NODE_MODERN_FIRST = 601;
constexpr int TEX_NODE_MODERN_NOISE = 601;
constexpr int TEX_NODE_MODERN_VORONOI = 602;
constexpr int TEX_NODE_MODERN_GABOR = 603;
constexpr int TEX_NODE_MODERN_WHITE_NOISE = 604;
constexpr int TEX_NODE_MODERN_WAVE = 605;
constexpr int TEX_NODE_MODERN_GRADIENT = 606;
constexpr int TEX_NODE_MODERN_MAGIC = 607;
constexpr int TEX_NODE_MODERN_BRICK = 608;
constexpr int TEX_NODE_MODERN_CHECKER = 609;
constexpr int TEX_NODE_MODERN_VECTORMATH = 610;
constexpr int TEX_NODE_MODERN_SWITCH = 611;
constexpr int TEX_NODE_MODERN_MIX = 612;
constexpr int TEX_NODE_MODERN_MAX = 613;
constexpr int GEO_NODE_SWITCH = 1043;
constexpr int GEO_NODE_INDEX_SWITCH = 2118;
constexpr int GEO_NODE_MENU_SWITCH = 2124;
}  // namespace
#else
#  include "BKE_node_legacy_types.hh"

/* Guard the standalone mirror used by the GPU01 tests against drift. */
static_assert(SH_NODE_VALUE == 102);
static_assert(TEX_NODE_OUTPUT == 401);
static_assert(TEX_NODE_CHECKER == 402);
static_assert(TEX_NODE_TEXTURE == 403);
static_assert(TEX_NODE_BRICKS == 404);
static_assert(TEX_NODE_MATH == 405);
static_assert(TEX_NODE_RGBTOBW == 407);
static_assert(TEX_NODE_VALTORGB == 408);
static_assert(TEX_NODE_IMAGE == 409);
static_assert(TEX_NODE_CURVE_RGB == 410);
static_assert(TEX_NODE_INVERT == 411);
static_assert(TEX_NODE_HUE_SAT == 412);
static_assert(TEX_NODE_CURVE_TIME == 413);
static_assert(TEX_NODE_ROTATE == 414);
static_assert(TEX_NODE_VIEWER == 415);
static_assert(TEX_NODE_TRANSLATE == 416);
static_assert(TEX_NODE_COORD == 417);
static_assert(TEX_NODE_DISTANCE == 418);
static_assert(TEX_NODE_COMPOSE_LEGACY == 419);
static_assert(TEX_NODE_DECOMPOSE_LEGACY == 420);
static_assert(TEX_NODE_SCALE == 422);
static_assert(TEX_NODE_AT == 423);
static_assert(TEX_NODE_COMBINE_COLOR == 424);
static_assert(TEX_NODE_SEPARATE_COLOR == 425);
static_assert(TEX_NODE_COMBINE_XYZ == 426);
static_assert(TEX_NODE_SEPARATE_XYZ == 427);
static_assert(TEX_NODE_GAMMA == 428);
static_assert(TEX_NODE_BRIGHTCONTRAST == 429);
static_assert(TEX_NODE_CLAMP == 430);
static_assert(TEX_NODE_MAP_RANGE == 431);
static_assert(TEX_NODE_MAPPING == 432);
static_assert(TEX_NODE_CURVE_FLOAT == 433);
static_assert(TEX_NODE_CURVE_VECTOR == 434);
static_assert(TEX_NODE_VECTOR_ROTATE == 435);
static_assert(TEX_NODE_SHAPE == 436);
static_assert(TEX_NODE_NORMAL_BLEND == 437);
static_assert(TEX_NODE_NORMAL_INTENSITY == 439);
static_assert(TEX_NODE_LEVELS == 440);
static_assert(TEX_NODE_PATTERN == 442);
static_assert(TEX_NODE_NORMAL_COMBINE == 443);
static_assert(TEX_NODE_VALUE_SCAN == 444);
static_assert(TEX_NODE_RANDOM_TRANSFORM == 445);
static_assert(TEX_NODE_VALUE_RANGE == 446);
static_assert(TEX_NODE_VALUE_SELECT == 487);
static_assert(TEX_NODE_HEIGHT_BLEND == 447);
static_assert(TEX_NODE_GPU_TEST == 448);
static_assert(TEX_NODE_BLUR == 449);
static_assert(TEX_NODE_BILATERAL_BLUR == 450);
static_assert(TEX_NODE_DILATE_ERODE == 451);
static_assert(TEX_NODE_FILTER == 452);
static_assert(TEX_NODE_WARP == 453);
static_assert(TEX_NODE_DIRECTIONAL_WARP == 455);
static_assert(TEX_NODE_SCATTER == 457);
static_assert(TEX_NODE_MULTI_DIRECTIONAL_WARP == 458);
static_assert(TEX_NODE_SLOPE_BLUR == 459);
static_assert(TEX_NODE_DISTANCE_TRANSFORM == 460);
static_assert(TEX_NODE_FLOOD_FILL == 461);
static_assert(TEX_NODE_AUTO_LEVELS == 463);
static_assert(TEX_NODE_DIRT == 467);
static_assert(TEX_NODE_CURVATURE == 475);
static_assert(TEX_NODE_NORMAL_TO_CURVATURE == 476);
static_assert(TEX_NODE_PATTERN_MAKER == 469);
static_assert(TEX_NODE_HEIGHT_TO_NORMAL == 470);
static_assert(TEX_NODE_VALUE_TO_AO == 471);
static_assert(TEX_NODE_NORMAL_TO_AO == 477);
static_assert(TEX_NODE_UVMAP == 478);
static_assert(TEX_NODE_NORMAL_TO_HEIGHT == 472);
static_assert(TEX_NODE_NORMAL_FORMAT_CONVERT == 473);
static_assert(TEX_NODE_VALUE_TO_NORMAL == 474);
static_assert(TEX_NODE_CONST_BOOLEAN == 479);
static_assert(TEX_NODE_CONST_COLOR == 480);
static_assert(TEX_NODE_CONST_INT == 481);
static_assert(TEX_NODE_CONST_MENU == 482);
static_assert(TEX_NODE_CONST_STRING == 483);
static_assert(TEX_NODE_CONST_VALUE == 484);
static_assert(TEX_NODE_CONST_VECTOR == 485);
static_assert(TEX_NODE_PROC == 500);
static_assert(TEX_NODE_PROC_MAX == 600);
static_assert(TEX_NODE_MODERN_FIRST == 601);
static_assert(TEX_NODE_MODERN_NOISE == 601);
static_assert(TEX_NODE_MODERN_VORONOI == 602);
static_assert(TEX_NODE_MODERN_GABOR == 603);
static_assert(TEX_NODE_MODERN_WHITE_NOISE == 604);
static_assert(TEX_NODE_MODERN_WAVE == 605);
static_assert(TEX_NODE_MODERN_GRADIENT == 606);
static_assert(TEX_NODE_MODERN_MAGIC == 607);
static_assert(TEX_NODE_MODERN_BRICK == 608);
static_assert(TEX_NODE_MODERN_CHECKER == 609);
static_assert(TEX_NODE_MODERN_VECTORMATH == 610);
static_assert(TEX_NODE_MODERN_SWITCH == 611);
static_assert(TEX_NODE_MODERN_MIX == 612);
static_assert(TEX_NODE_MODERN_MAX == 613);
static_assert(GEO_NODE_SWITCH == 1043);
static_assert(GEO_NODE_INDEX_SWITCH == 2118);
static_assert(GEO_NODE_MENU_SWITCH == 2124);
#endif

namespace blender::tex_gpu_graph {

/* -------------------------------------------------------------------- */
/** \name Contract helpers
 * \{ */

bool Domain::operator==(const Domain &other) const
{
  return kind == other.kind && x_min == other.x_min && x_max == other.x_max &&
         y_min == other.y_min && y_max == other.y_max && z == other.z;
}

bool ImageContract::operator==(const ImageContract &other) const
{
  return domain == other.domain && width == other.width && height == other.height &&
         precision == other.precision && channels == other.channels && alpha == other.alpha &&
         color_space == other.color_space && halo == other.halo;
}

int channel_count(const Channels channels)
{
  return static_cast<int>(channels);
}

bool contract_has_alpha(const ImageContract &contract)
{
  return contract.channels == Channels::RGBA;
}

bool domain_is_finite(const Domain &domain)
{
  return std::isfinite(domain.x_min) && std::isfinite(domain.x_max) &&
         std::isfinite(domain.y_min) && std::isfinite(domain.y_max) && std::isfinite(domain.z);
}

std::string format_name(const ImageContract &contract)
{
  std::string channels;
  switch (contract.channels) {
    case Channels::R:
      channels = "R";
      break;
    case Channels::RG:
      channels = "RG";
      break;
    case Channels::RGB:
      channels = "RGB";
      break;
    case Channels::RGBA:
      channels = "RGBA";
      break;
  }
  return channels + (contract.precision == Precision::Float32 ? "32F" : "16F");
}

std::string contract_to_string(const ImageContract &contract)
{
  std::ostringstream out;
  out << format_name(contract) << ' ' << contract.width << 'x' << contract.height << ' '
      << (contract.domain.kind == DomainKind::Texture2D ? "Texture2D" : "Image2D") << " ["
      << contract.domain.x_min << ',' << contract.domain.x_max << "]x[" << contract.domain.y_min
      << ',' << contract.domain.y_max << "] z=" << contract.domain.z << ' '
      << (contract.color_space == ColorSpace::Linear ? "Linear" : "sRGB") << ' '
      << (contract.alpha == AlphaMode::Straight ? "Straight" : "Premultiplied")
      << " halo=" << contract.halo;
  return out.str();
}

bool validate_contract(const ImageContract &contract, std::string *r_error)
{
  auto fail = [&](const std::string &message) -> bool {
    if (r_error) {
      *r_error = message;
    }
    return false;
  };
  if (contract.width <= 0 || contract.height <= 0) {
    return fail("width and height must be positive");
  }
  if (!domain_is_finite(contract.domain)) {
    return fail("domain bounds must be finite");
  }
  if (!(contract.domain.x_min < contract.domain.x_max)) {
    return fail("domain x_min must be smaller than x_max");
  }
  if (!(contract.domain.y_min < contract.domain.y_max)) {
    return fail("domain y_min must be smaller than y_max");
  }
  if (contract.halo < RADIUS_UNBOUNDED) {
    return fail("halo must be >= 0 or RADIUS_UNBOUNDED");
  }
  const int channels = channel_count(contract.channels);
  if (channels < 1 || channels > 4) {
    return fail("channel count must be between 1 and 4");
  }
  if (contract.alpha == AlphaMode::Premultiplied && !contract_has_alpha(contract)) {
    return fail("premultiplied alpha requires an RGBA layout");
  }
  return true;
}

ImageContract derive_intermediate_contract(const ImageContract &target)
{
  ImageContract value = target;
  /* Values flowing between nodes are scene-linear with straight alpha and no halo. Target
   * encoding and padding belong to the image handle, not to the graph value. */
  value.color_space = ColorSpace::Linear;
  value.alpha = AlphaMode::Straight;
  value.halo = 0;
  return value;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Name helpers
 * \{ */

const char *op_class_name(const OpClass cls)
{
  switch (cls) {
    case OpClass::Auto:
      return "Auto";
    case OpClass::Pointwise:
      return "Pointwise";
    case OpClass::Neighborhood:
      return "Neighborhood";
    case OpClass::Global:
      return "Global";
    case OpClass::Unknown:
      return "Unknown";
  }
  return "Unknown";
}

const char *input_read_name(const InputRead read)
{
  switch (read) {
    case InputRead::Aligned:
      return "Aligned";
    case InputRead::Remapped:
      return "Remapped";
    case InputRead::Halo:
      return "Halo";
    case InputRead::Whole:
      return "Whole";
  }
  return "Aligned";
}

const char *interpolation_name(const Interpolation interpolation)
{
  switch (interpolation) {
    case Interpolation::Nearest:
      return "Nearest";
    case Interpolation::Bilinear:
      return "Bilinear";
    case Interpolation::Bicubic:
      return "Bicubic";
  }
  return "Bilinear";
}

const char *extension_name(const Extension extension)
{
  switch (extension) {
    case Extension::Clip:
      return "Clip";
    case Extension::Extend:
      return "Extend";
    case Extension::Repeat:
      return "Repeat";
  }
  return "Clip";
}

const char *problem_kind_name(const ProblemKind kind)
{
  switch (kind) {
    case ProblemKind::None:
      return "None";
    case ProblemKind::EmptyRequest:
      return "EmptyRequest";
    case ProblemKind::InvalidInput:
      return "InvalidInput";
    case ProblemKind::InvalidContract:
      return "InvalidContract";
    case ProblemKind::UnknownNodeClass:
      return "UnknownNodeClass";
    case ProblemKind::Cycle:
      return "Cycle";
    case ProblemKind::ContractConflict:
      return "ContractConflict";
  }
  return "None";
}

static OpClassInfo pointwise(const bool uses_implicit_coords = false)
{
  OpClassInfo info;
  info.cls = OpClass::Pointwise;
  info.uses_implicit_coords = uses_implicit_coords;
  return info;
}

static OpClassInfo remapper()
{
  OpClassInfo info;
  info.cls = OpClass::Pointwise;
  info.remaps_input_coords = true;
  /* Coordinate transformers read the coordinate they transform. */
  info.uses_implicit_coords = true;
  return info;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node classification
 * \{ */

OpClassInfo classify_node(const int type_id)
{
  switch (type_id) {
    /* Procedural and coordinate sources: pure functions of the implicit coordinate. */
    case TEX_NODE_COORD:
    case TEX_NODE_UVMAP:
    case TEX_NODE_CHECKER:
    case TEX_NODE_BRICKS:
    case TEX_NODE_TEXTURE:
    case TEX_NODE_IMAGE:
    case TEX_NODE_SHAPE:
    case 438: /* Legacy Polygon node removed. */
    case TEX_NODE_PATTERN:
    case TEX_NODE_RANDOM_TRANSFORM:
      return pointwise(true);

    /* Values computed pointwise from sockets only. */
    case SH_NODE_VALUE:
    case TEX_NODE_MATH:
    case TEX_NODE_RGBTOBW:
    case TEX_NODE_VALTORGB:
    case TEX_NODE_CURVE_RGB:
    case TEX_NODE_CURVE_TIME:
    case TEX_NODE_INVERT:
    case TEX_NODE_HUE_SAT:
    case TEX_NODE_DISTANCE:
    case TEX_NODE_COMPOSE_LEGACY:
    case TEX_NODE_DECOMPOSE_LEGACY:
    case TEX_NODE_COMBINE_COLOR:
    case TEX_NODE_SEPARATE_COLOR:
    case TEX_NODE_COMBINE_XYZ:
    case TEX_NODE_SEPARATE_XYZ:
    case TEX_NODE_GAMMA:
    case TEX_NODE_BRIGHTCONTRAST:
    case TEX_NODE_CLAMP:
    case TEX_NODE_MAP_RANGE:
    case TEX_NODE_CURVE_FLOAT:
    case TEX_NODE_CURVE_VECTOR:
    case TEX_NODE_NORMAL_BLEND:
    case TEX_NODE_NORMAL_INTENSITY:
    case TEX_NODE_NORMAL_FORMAT_CONVERT:
    case TEX_NODE_LEVELS:
    case TEX_NODE_NORMAL_COMBINE:
    case TEX_NODE_VALUE_SCAN:
    case TEX_NODE_VALUE_RANGE:
    case TEX_NODE_VALUE_SELECT:
    case TEX_NODE_HEIGHT_BLEND:
    case TEX_NODE_TEXTURE_RESOLUTION:
      return pointwise(false);

    /* Coordinate transformers: pointwise, but their input sockets are re-evaluated at a
     * transformed coordinate. */
    case TEX_NODE_ROTATE:
    case TEX_NODE_TRANSLATE:
    case TEX_NODE_SCALE:
    case TEX_NODE_AT:
    case TEX_NODE_MAPPING:
    case TEX_NODE_VECTOR_ROTATE:
    case TEX_NODE_PATTERN_MAKER:
      return remapper();

    /* Internal validation node: 3x3 box filter (radius 1 pixel). */
    case TEX_NODE_GPU_TEST: {
      OpClassInfo info;
      info.cls = OpClass::Neighborhood;
      info.radius = 1;
      return info;
    }

    /* Blur filter: data-dependent pixel radius over the whole input image. Classified Global
     * because the radius is a socket value, so the input is materialized once without a halo
     * ring and every output pixel samples it with the GPU04 border rules (Repeat when the
     * tree is Tileable, clamped to the border otherwise). */
    case TEX_NODE_BLUR: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Bilateral Blur (COM02): edge-preserving guided blur. Like Blur, its radius is a socket
     * value, so it is a Global pass that materializes each input whole (Color and the optional
     * Guide) and samples them with the GPU04 border rules. */
    case TEX_NODE_BILATERAL_BLUR: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Dilate/Erode (COM03): morphological distance filter with a socket-driven radius. Like
     * Blur and Bilateral Blur it is a Global pass that materializes the Mask input whole and
     * samples it with the GPU04 border rules. */
    case TEX_NODE_DILATE_ERODE: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Filter (COM04): fixed 3x3 convolution kernels. Unlike the socket-radius filters
     * (Blur, Bilateral Blur, Dilate/Erode) the dependency radius is a constant 1 pixel, so it
     * is classified as a Neighborhood operation: the planner materializes its inputs with a
     * one-pixel halo ring and fuses/lowers it through the neighborhood pass route. */
    case TEX_NODE_FILTER: {
      OpClassInfo info;
      info.cls = OpClass::Neighborhood;
      info.radius = 1;
      return info;
    }

    /* Warp (WRP01): height-gradient coordinate deformation. Intensity is a socket value and
     * Height/Color are read over the whole image, so it is a Global pass that materializes both
     * inputs without a halo. Bilinear sampling of Color happens inside the pass with the GPU04
     * border rules (Repeat when Tileable, Extend otherwise). */
    case TEX_NODE_WARP: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Directional Warp (WRP02): fixed-direction deformation. Displacement is a scalar socket and
     * Color/Displacement/Intensity/Angle are read over the whole image, so it is a Global pass that
     * materializes Color and Displacement whole. Bilinear sampling of Color happens inside the
     * pass with the GPU04 border rules (Repeat when Tileable, Extend otherwise). */
    case TEX_NODE_DIRECTIONAL_WARP: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Multi Directional Warp (WRP03): N Directional Warp samples around a base angle combined
     * channel-wise. Color is sampled bilinearly inside the pass; Displacement, Intensity and
     * Angle are scalar sockets, and the direction count/combine mode are node properties. It is a
     * Global pass without halo (same class as WRP02) using Repeat when Tileable, Extend otherwise. */
    case TEX_NODE_MULTI_DIRECTIONAL_WARP: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Slope Blur (WRP04): iterative bilinear Color samples along the Slope gradient direction,
     * combined channel-wise. Like Warp (WRP01) it is a Global pass without halo that reads
     * Slope neighbor taps and samples the materialized Color image whole. */
    case TEX_NODE_NON_UNIFORM_BLUR:
    case TEX_NODE_SLOPE_BLUR: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Distance Transform (DST01): exact Euclidean distance to the closest mask pixel. Mask is
     * read over the whole image (materialized without halo) and Threshold is a socket value, so
     * it is a Global pass like Blur/Dilate-Erode. The GPU evaluator runs it in two compute
     * stages inside the pass (horizontal distance scratch + vertical combine). */
    case TEX_NODE_DISTANCE_TRANSFORM: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Flood Fill (REG01): connected-component labels of the Mask. Mask is read over the whole
     * image (materialized without halo) and Threshold is a socket value, so it is a Global pass.
     * The GPU evaluator runs it in an init stage plus iterative label propagation stages. */
    case TEX_NODE_FLOOD_FILL: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Flood Fill to Random Color (REG02): connected-component labels of the Mask mapped to a
     * deterministic color per region ID and Seed, with Background for background pixels. Mask,
     * Seed and Background can be read over the whole image, so it is a Global pass. The GPU
     * evaluator reuses the REG01 label propagation and maps labels in its final stage. */
    /* Flood Fill to Gradient (REG03): reuses the REG01 connected-component labels and adds
     * local periodic per-region gradient mapping (Angle, Seed variation, Invert property). */
    /* Auto Levels (MSK04): global minimum/maximum reduction of the input image, either by
     * luminance or per RGB channel, followed by normalization. Color is read over the whole
     * image (materialized without halo), so it is a Global pass. The GPU evaluator runs three
     * compute stages inside the pass (block reduction, final extrema, apply). */
    case TEX_NODE_AUTO_LEVELS: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Edge Detect (DST03): COM04 Sobel contour gradient with threshold, optional pre-smoothing
     * and a pixel Width ramp from the DST01 exact Distance Transform. Mask/Threshold/Width/
     * Smoothing are read over the whole image, so it is a Global pass like Distance Transform
     * (two compute stages inside the pass). */
    /* Height to Normal (PBR02): Spatial Scale is a socket value, so the input image is
     * materialized whole and the centered 3x3 Scharr operator samples it bilinearly with the
     * GPU04 border rules (Repeat when Tileable, Extend otherwise). */
    case TEX_NODE_HEIGHT_TO_NORMAL:
    case TEX_NODE_VALUE_TO_NORMAL: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Normal to Height (PBR07): the Normal image is materialized whole (and the adjustment
     * inputs sampled over it); the Poisson solve, Relief Balance bands and normalization are
     * multi-stage compute work inside this single Global pass. */
    case TEX_NODE_NORMAL_TO_HEIGHT: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Value to AO (PBR03): Radius is a socket value, so the Value image is materialized
     * whole and the directional horizon sampler taps it bilinearly with the GPU04 border rules
     * (Repeat when Tileable, Extend otherwise). Radius/Strength/Bias are read at the
     * pixel center. */
    case TEX_NODE_VALUE_TO_AO:
    /* Normal to AO (PBR10): Radius is a socket value, so the Normal image is materialized
     * whole and the directional horizon integrator taps it bilinearly with the GPU04 border
     * rules (Repeat when Tileable, Extend otherwise). Radius/Strength/Bias are read at the
     * pixel center. */
    case TEX_NODE_NORMAL_TO_AO: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Dirt (AGE02): Global pass node. Height is materialized whole and tapped over the 4-pixel
     * AO disc and the 3x3 cavity kernel with the GPU04 border rules (Repeat when the node is
     * Tileable, Extend otherwise); Mask/Amount/Contrast/Scale are read at the pixel center.
     * Noise is evaluated analytically on a toroidal lattice inside the pass. */
    case TEX_NODE_EDGE_WEAR:
    case TEX_NODE_DIRT:
    case TEX_NODE_CURVATURE:
    case TEX_NODE_NORMAL_TO_CURVATURE:
    {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    case TEX_NODE_SCATTER: {
      OpClassInfo info;
      info.cls = OpClass::Global;
      info.radius = RADIUS_NONE;
      return info;
    }

    /* Switch only combines its explicit sockets, never the implicit coordinate. */
    case TEX_NODE_MODERN_SWITCH:
    case TEX_NODE_MODERN_MIX: {
      return pointwise(false);
    }

    /* Shared Geometry Nodes switch family used inside texture trees (TEX-SWITCH-02). */
    case GEO_NODE_SWITCH:
    case GEO_NODE_INDEX_SWITCH:
    case GEO_NODE_MENU_SWITCH: {
      return pointwise(false);
    }

    /* Constant inputs evaluate literal output values, independent of the implicit coordinate. */
    case TEX_NODE_CONST_BOOLEAN:
    case TEX_NODE_CONST_COLOR:
    case TEX_NODE_CONST_INT:
    case TEX_NODE_CONST_MENU:
    case TEX_NODE_CONST_STRING:
    case TEX_NODE_CONST_VALUE:
    case TEX_NODE_CONST_VECTOR: {
      return pointwise(false);
    }

    default:
      break;
  }

  if (type_id > TEX_NODE_PROC && type_id < TEX_NODE_PROC_MAX) {
    /* Legacy procedural textures (Clouds, Voronoi, Marble, ...): function of coordinate. */
    return pointwise(true);
  }
  if (type_id >= TEX_NODE_MODERN_FIRST && type_id < TEX_NODE_MODERN_MAX) {
    if (type_id == TEX_NODE_MODERN_VECTORMATH) {
      /* Vector Math only uses its explicit vector sockets, never the implicit coordinate. */
      return pointwise(false);
    }
    return pointwise(true);
  }
  /* Output / Viewer / Image Output are targets and must not be part of the planned node list;
   * every other type has no classification yet and blocks planning with a diagnostic. */
  return OpClassInfo{OpClass::Unknown, RADIUS_NONE, false, false};
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Planner
 * \{ */

bool PassInput::operator==(const PassInput &other) const
{
  /* Two edges consuming the same image with the same read mode are one input resource. The
   * producing edge (from_node/to_node/to_socket) is diagnostic only. */
  return image == other.image && read == other.read && interpolation == other.interpolation &&
         extension_x == other.extension_x && extension_y == other.extension_y;
}

namespace {

struct UnionFind {
  std::vector<int> parent;

  explicit UnionFind(const int size) : parent(size)
  {
    for (int i = 0; i < size; i++) {
      parent[i] = i;
    }
  }

  int find(const int v)
  {
    int root = v;
    while (parent[root] != root) {
      root = parent[root];
    }
    int cur = v;
    while (parent[cur] != cur) {
      const int next = parent[cur];
      parent[cur] = root;
      cur = next;
    }
    return root;
  }

  void unite(const int a, const int b)
  {
    const int ra = find(a);
    const int rb = find(b);
    if (ra == rb) {
      return;
    }
    /* Deterministic: the smallest node index stays root. */
    if (ra < rb) {
      parent[rb] = ra;
    }
    else {
      parent[ra] = rb;
    }
  }
};

/** Merge two halo requirements (pixels beyond the nominal domain). */
int merge_halo(const int current, const int required)
{
  if (current == RADIUS_UNBOUNDED || required == RADIUS_UNBOUNDED) {
    return RADIUS_UNBOUNDED;
  }
  return std::max(current, required);
}

bool same_target_key(const int node_a,
                     const int socket_a,
                     const ImageContract &contract_a,
                     const int node_b,
                     const int socket_b,
                     const ImageContract &contract_b)
{
  return node_a == node_b && socket_a == socket_b && contract_a == contract_b;
}

}  // namespace

Plan plan_passes(const PlanRequest &request)
{
  Plan plan;
  plan.tileable = request.tileable;
  const int node_count = static_cast<int>(request.nodes.size());
  const int link_count = static_cast<int>(request.links.size());
  plan.node_pass.assign(node_count, -1);

  auto add_problem = [&](const ProblemKind kind, std::string message, std::vector<int> nodes) {
    Problem problem;
    problem.kind = kind;
    problem.message = std::move(message);
    problem.nodes = std::move(nodes);
    plan.problems.push_back(std::move(problem));
  };

  /* ------------------------------------------------------------------ */
  /* 1. Structural validation.                                          */

  if (request.outputs.empty()) {
    add_problem(ProblemKind::EmptyRequest, "no output was requested", {});
    return plan;
  }

  bool structural_error = false;
  {
    std::set<std::string> keys;
    for (int i = 0; i < node_count; i++) {
      if (!keys.insert(request.nodes[i].key).second) {
        add_problem(ProblemKind::InvalidInput,
                    "duplicate node key '" + request.nodes[i].key + "'",
                    {i});
        structural_error = true;
      }
    }
  }
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (link.from_node < 0 || link.from_node >= node_count || link.to_node < 0 ||
        link.to_node >= node_count)
    {
      add_problem(ProblemKind::InvalidInput,
                  "link " + std::to_string(li) + " references a node out of range",
                  {link.from_node, link.to_node});
      structural_error = true;
    }
    if (link.from_socket < 0 || link.to_socket < 0) {
      add_problem(ProblemKind::InvalidInput,
                  "link " + std::to_string(li) + " references a negative socket",
                  {link.from_node, link.to_node});
      structural_error = true;
    }
  }
  for (size_t oi = 0; oi < request.outputs.size(); oi++) {
    const OutputRequest &output = request.outputs[oi];
    if (output.node < 0 || output.node >= node_count) {
      add_problem(ProblemKind::InvalidInput,
                  "output " + std::to_string(oi) + " references a node out of range",
                  {output.node});
      structural_error = true;
      continue;
    }
    if (output.socket < 0) {
      add_problem(ProblemKind::InvalidInput,
                  "output " + std::to_string(oi) + " references a negative socket",
                  {output.node});
      structural_error = true;
      continue;
    }
    std::string error;
    if (!validate_contract(output.contract, &error)) {
      add_problem(ProblemKind::InvalidContract,
                  "output " + std::to_string(oi) + " (node '" + request.nodes[output.node].key +
                      "'): " + error,
                  {output.node});
      structural_error = true;
    }
  }
  if (structural_error) {
    return plan;
  }

  /* ------------------------------------------------------------------ */
  /* 2. Adjacency, reachability from the targets and cycle detection.   */

  std::vector<std::vector<int>> in_links(node_count);
  std::vector<std::vector<int>> out_links(node_count);
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    in_links[link.to_node].push_back(li);
    out_links[link.from_node].push_back(li);
  }

  std::vector<char> reachable(node_count, 0);
  std::vector<char> color(node_count, 0); /* 0 unvisited, 1 on stack, 2 done. */
  bool cycle_found = false;

  for (const OutputRequest &output : request.outputs) {
    if (color[output.node] != 0) {
      reachable[output.node] = 1;
      continue;
    }
    /* Iterative DFS over producer edges (link direction: producer -> consumer). */
    std::vector<int> stack_nodes;
    std::vector<int> stack_cursor;
    color[output.node] = 1;
    reachable[output.node] = 1;
    stack_nodes.push_back(output.node);
    stack_cursor.push_back(0);

    while (!stack_nodes.empty()) {
      const int node = stack_nodes.back();
      int &cursor = stack_cursor.back();
      if (cursor < static_cast<int>(in_links[node].size())) {
        const Link &link = request.links[in_links[node][cursor]];
        cursor++;
        const int producer = link.from_node;
        reachable[producer] = 1;
        if (color[producer] == 1) {
          /* Back edge: the path from `producer` on the stack plus the back edge is a cycle. */
          auto it = std::find(stack_nodes.begin(), stack_nodes.end(), producer);
          std::vector<int> cycle(it, stack_nodes.end());
          std::string message = "cycle: ";
          for (size_t ci = 0; ci < cycle.size(); ci++) {
            message += request.nodes[cycle[ci]].key + " -> ";
          }
          message += request.nodes[producer].key;
          add_problem(ProblemKind::Cycle, message, cycle);
          cycle_found = true;
        }
        else if (color[producer] == 0) {
          color[producer] = 1;
          stack_nodes.push_back(producer);
          stack_cursor.push_back(0);
        }
      }
      else {
        color[node] = 2;
        stack_nodes.pop_back();
        stack_cursor.pop_back();
      }
    }
  }
  if (cycle_found) {
    return plan;
  }

  /* ------------------------------------------------------------------ */
  /* 3. Classification of the reachable nodes.                          */

  std::vector<OpClassInfo> info(node_count);
  bool class_error = false;
  for (int i = 0; i < node_count; i++) {
    if (!reachable[i]) {
      continue;
    }
    const NodeDesc &desc = request.nodes[i];
    info[i] = desc.class_override.cls != OpClass::Auto ? desc.class_override :
                                                         classify_node(desc.type_id);
    if (info[i].cls == OpClass::Auto || info[i].cls == OpClass::Unknown) {
      add_problem(ProblemKind::UnknownNodeClass,
                  "node '" + desc.key + "' (type " + std::to_string(desc.type_id) +
                      ") has no pass classification",
                  {i});
      class_error = true;
      continue;
    }
    if (info[i].cls == OpClass::Neighborhood) {
      if (info[i].radius < 0) {
        info[i].radius = RADIUS_UNBOUNDED;
      }
    }
    else {
      info[i].radius = RADIUS_NONE;
    }
  }
  if (class_error) {
    return plan;
  }

  /* ------------------------------------------------------------------ */
  /* 4. Demand per output socket: links and target requests.            */

  using SocketKey = std::pair<int, int>;
  std::map<SocketKey, int> edge_demand;
  std::map<SocketKey, int> target_demand;
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    edge_demand[{link.from_node, link.from_socket}]++;
  }
  for (const OutputRequest &output : request.outputs) {
    if (!reachable[output.node]) {
      continue;
    }
    target_demand[{output.node, output.socket}]++;
  }

  /* ------------------------------------------------------------------ */
  /* 5. Fusion: pointwise producer consumed exactly once by a         */
  /*    pointwise consumer that is not a target.                       */

  UnionFind uf(node_count);
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    const int producer = link.from_node;
    const int consumer = link.to_node;
    if (producer == consumer) {
      continue; /* Self loops are cycles and were already rejected. */
    }
    if (info[producer].cls != OpClass::Pointwise || info[consumer].cls != OpClass::Pointwise) {
      continue;
    }
    const SocketKey key{producer, link.from_socket};
    if (edge_demand[key] != 1) {
      continue; /* Shared value: materialize once and reuse. */
    }
    if (target_demand.count(key) != 0) {
      continue; /* Requested target: materialize. */
    }
    uf.unite(producer, consumer);
  }

  /* 5b. Fusion into a Global/Neighborhood consumer: a pointwise chain feeding a socket
   * that the consumer emitter evaluates through `read_input` (once per pixel at the
   * center coordinate, or at texel-center neighbor coordinates), or taps at texel
   * centers through a tap-through helper (Dilate/Erode), is compiled inside the
   * consumer pass, reading the already-materialized textures of its own inputs, instead
   * of materializing the chain image. Sockets sampled at fractional coordinates, and
   * consumers with specialized single-node passes (Auto Levels, Distance Transform,
   * Normal to Height, Flood Fill) keep the cut. Chains containing a coordinate remapper
   * also keep the cut. */
  auto fusible_gn_socket = [](const int type_id, const int socket) -> bool {
    switch (type_id) {
      case TEX_NODE_FILTER:
        return socket == 1;
      case TEX_NODE_WARP:
        return socket == 2; /* Socket 1 is read at 4 neighbor texels: keep the cut. */
      case TEX_NODE_DIRECTIONAL_WARP:
      case TEX_NODE_MULTI_DIRECTIONAL_WARP:
        return socket >= 1 && socket <= 3;
      case TEX_NODE_NON_UNIFORM_BLUR:
        return socket >= 1 && socket <= 5;
      case TEX_NODE_SLOPE_BLUR:
        return socket == 1; /* Read via read_input at neighbor texel centers. */
      /* Blur is excluded: its specialized two-stage pass rounds differently from the
       * generic single-pass emitter, so fusion would change the last bits. */
      case TEX_NODE_DILATE_ERODE:
        return socket == 0 || socket == 1 || socket == 2;
      case TEX_NODE_BILATERAL_BLUR:
        return socket == 2 || socket == 3;
      case TEX_NODE_DIRT:
      case TEX_NODE_EDGE_WEAR:
        return socket >= 1 && socket <= 4;
      case TEX_NODE_CURVATURE:
        return socket >= 1 && socket <= 3;
      case TEX_NODE_HEIGHT_TO_NORMAL:
      case TEX_NODE_VALUE_TO_NORMAL:
        return socket == 1 || socket == 2;
      case TEX_NODE_NORMAL_TO_CURVATURE:
        return socket == 1;
      case TEX_NODE_VALUE_TO_AO:
      case TEX_NODE_NORMAL_TO_AO:
        return socket >= 1 && socket <= 3;
      default:
        return false;
    }
  };
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    const int producer = link.from_node;
    const int consumer = link.to_node;
    if (producer == consumer || info[producer].cls != OpClass::Pointwise) {
      continue;
    }
    if (info[consumer].cls != OpClass::Global && info[consumer].cls != OpClass::Neighborhood) {
      continue;
    }
    const SocketKey key{producer, link.from_socket};
    if (edge_demand[key] != 1 || target_demand.count(key) != 0) {
      continue; /* Shared or targeted value: materialize once and reuse. */
    }
    if (!fusible_gn_socket(request.nodes[consumer].type_id, link.to_socket)) {
      continue;
    }
    /* The producer component must be a pure pointwise chain (no remapper, no
     * Global/Neighborhood member already fused in) and the consumer component must not
     * already contain a different Global/Neighborhood node. */
    const int producer_root = uf.find(producer);
    const int consumer_root = uf.find(consumer);
    if (producer_root == consumer_root) {
      continue;
    }
    /* Neighbor/tap sockets evaluate the chain at coordinates derived from the pixel
     * index, which can differ by ULPs from the materialized pass center coordinates;
     * chains reading the implicit procedural coordinate would change in the last bits.
     * Center-coordinate sockets reuse the exact pass coordinate and are unaffected. */
    const int consumer_type = request.nodes[consumer].type_id;
    const bool neighbor_socket = (consumer_type == TEX_NODE_SLOPE_BLUR && link.to_socket == 1) ||
                                 (consumer_type == TEX_NODE_DILATE_ERODE && link.to_socket == 0);
    bool fusible = true;
    for (int i = 0; i < node_count && fusible; i++) {
      if (!reachable[i]) {
        continue;
      }
      const int root = uf.find(i);
      if (root == producer_root &&
          (info[i].cls != OpClass::Pointwise || info[i].remaps_input_coords ||
           (neighbor_socket && info[i].uses_implicit_coords))) {
        fusible = false;
      }
      else if (root == consumer_root && i != consumer &&
               (info[i].cls == OpClass::Global || info[i].cls == OpClass::Neighborhood)) {
        fusible = false;
      }
    }
    if (fusible) {
      uf.unite(producer, consumer);
    }
  }

  /* Provisional passes: one per component. A component is a fused pointwise group, a
   * single Neighborhood/Global node, or a pointwise chain fused into one such consumer
   * (section 5b). */
  std::map<int, int> root_to_pass;
  std::vector<OpClass> pass_kind;
  for (int i = 0; i < node_count; i++) {
    if (!reachable[i]) {
      continue;
    }
    const int root = uf.find(i);
    if (!root_to_pass.count(root)) {
      const int index = static_cast<int>(root_to_pass.size());
      root_to_pass[root] = index;
      pass_kind.push_back(info[i].cls);
    }
    else if (info[i].cls == OpClass::Global || info[i].cls == OpClass::Neighborhood) {
      /* A chain fused into a Global/Neighborhood consumer (5b): the pass takes the
       * consumer's class regardless of member index order. */
      pass_kind[root_to_pass[root]] = info[i].cls;
    }
  }
  const int pass_count = static_cast<int>(root_to_pass.size());
  std::vector<int> prov_pass_of_node(node_count, -1);
  for (int i = 0; i < node_count; i++) {
    if (reachable[i]) {
      prov_pass_of_node[i] = root_to_pass[uf.find(i)];
    }
  }

  /* ------------------------------------------------------------------ */
  /* 6. Deterministic topological order of the reachable nodes (Kahn). */
  /*    Producers come before consumers; ties break on node index.     */

  std::vector<int> indegree(node_count, 0);
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (reachable[link.to_node]) {
      indegree[link.to_node]++;
    }
  }
  std::vector<int> ready;
  for (int i = 0; i < node_count; i++) {
    if (reachable[i] && indegree[i] == 0) {
      ready.push_back(i);
    }
  }
  std::sort(ready.begin(), ready.end());
  std::vector<int> topo;
  topo.reserve(node_count);
  while (!ready.empty()) {
    /* Smallest index first for a stable result. */
    const int node = ready.front();
    ready.erase(ready.begin());
    topo.push_back(node);
    for (const int li : out_links[node]) {
      const int consumer = request.links[li].to_node;
      if (!reachable[consumer]) {
        continue;
      }
      if (--indegree[consumer] == 0) {
        ready.push_back(consumer);
        std::sort(ready.begin(), ready.end());
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* 7. Value contract propagation from the targets upstream.          */

  std::vector<ImageContract> value_contract(node_count);
  std::vector<char> has_value_contract(node_count, 0);
  bool contract_error = false;
  for (size_t oi = 0; oi < request.outputs.size(); oi++) {
    const OutputRequest &output = request.outputs[oi];
    const ImageContract value = derive_intermediate_contract(output.contract);
    /* Reverse the topological order so producers are visited after their consumers. */
    std::vector<int> stack{output.node};
    while (!stack.empty()) {
      const int node = stack.back();
      stack.pop_back();
      if (!has_value_contract[node]) {
        has_value_contract[node] = 1;
        value_contract[node] = value;
        for (const int li : in_links[node]) {
          stack.push_back(request.links[li].from_node);
        }
      }
      else if (value_contract[node] != value) {
        add_problem(ProblemKind::ContractConflict,
                    "output " + std::to_string(oi) + " (node '" + request.nodes[output.node].key +
                        "') needs '" + contract_to_string(value) + "' upstream at node '" +
                        request.nodes[node].key + "' already planned as '" +
                        contract_to_string(value_contract[node]) + "'",
                    {output.node, node});
        contract_error = true;
      }
    }
  }
  if (contract_error) {
    return plan;
  }

  /* ------------------------------------------------------------------ */
  /* 8. Image handles.                                                  */

  std::vector<ImageHandle> images;
  std::map<SocketKey, int> value_image; /* Linear intermediates read by other passes. */

  /* 8a. Cross-pass edges need a materialized value handle. */
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    if (prov_pass_of_node[link.from_node] == prov_pass_of_node[link.to_node]) {
      continue;
    }
    const SocketKey key{link.from_node, link.from_socket};
    if (value_image.count(key)) {
      continue;
    }
    ImageHandle handle;
    handle.id = static_cast<int>(images.size());
    handle.contract = value_contract[link.from_node];
    handle.producer_pass = prov_pass_of_node[link.from_node];
    handle.node = link.from_node;
    handle.socket = link.from_socket;
    value_image[key] = handle.id;
    images.push_back(std::move(handle));
  }

  /* 8b. Halo requirement and consumer count of the value handles. */
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    if (prov_pass_of_node[link.from_node] == prov_pass_of_node[link.to_node]) {
      continue;
    }
    const SocketKey key{link.from_node, link.from_socket};
    ImageHandle &handle = images[value_image[key]];
    handle.consumer_count++;
    if (info[link.to_node].cls == OpClass::Neighborhood) {
      handle.contract.halo = merge_halo(handle.contract.halo, info[link.to_node].radius);
    }
  }

  /* 8c. Target handles. Identical requests reuse one handle; a request whose contract equals
   * the linear value handle reuses it (is_target = true), otherwise the target gets its own
   * handle (final encoding / premultiply) written by the same pass. */
  std::vector<int> request_image(request.outputs.size(), -1);
  for (size_t oi = 0; oi < request.outputs.size(); oi++) {
    const OutputRequest &output = request.outputs[oi];
    int reused = -1;
    for (size_t pi = 0; pi < oi; pi++) {
      const OutputRequest &previous = request.outputs[pi];
      if (same_target_key(previous.node,
                          previous.socket,
                          previous.contract,
                          output.node,
                          output.socket,
                          output.contract))
      {
        reused = request_image[pi];
        break;
      }
    }
    if (reused >= 0) {
      images[reused].consumer_count++;
      request_image[oi] = reused;
      continue;
    }
    const SocketKey key{output.node, output.socket};
    auto it = value_image.find(key);
    if (it != value_image.end() && images[it->second].contract == output.contract) {
      ImageHandle &handle = images[it->second];
      handle.is_target = true;
      handle.consumer_count++;
      request_image[oi] = it->second;
      continue;
    }
    ImageHandle handle;
    handle.id = static_cast<int>(images.size());
    handle.contract = output.contract;
    handle.producer_pass = prov_pass_of_node[output.node];
    handle.node = output.node;
    handle.socket = output.socket;
    handle.is_target = true;
    handle.consumer_count = 1;
    request_image[oi] = handle.id;
    images.push_back(std::move(handle));
  }

  /* 8d. Propagate halo requirements backwards through pointwise passes.  A pointwise pass
   * that writes a halo ring evaluates its fused nodes outside the nominal domain; when it
   * reads a materialized intermediate, that intermediate must also store a halo ring of at
   * least the same radius so Clip reads keep the extrapolated values available. */
  {
    bool halo_changed = true;
    int guard = 0;
    while (halo_changed && guard++ < 64) {
      halo_changed = false;
      for (int p = 0; p < pass_count; p++) {
        if (pass_kind[p] != OpClass::Pointwise) {
          continue;
        }
        int need_halo = 0;
        for (const auto &img_kv : value_image) {
          if (prov_pass_of_node[img_kv.first.first] == p) {
            need_halo = std::max(need_halo, images[img_kv.second].contract.halo);
          }
        }
        if (need_halo <= 0) {
          continue;
        }
        for (int li = 0; li < link_count; li++) {
          const Link &link = request.links[li];
          if (!reachable[link.to_node] || prov_pass_of_node[link.to_node] != p) {
            continue;
          }
          if (prov_pass_of_node[link.from_node] == p) {
            continue;
          }
          auto it = value_image.find({link.from_node, link.from_socket});
          if (it == value_image.end()) {
            continue;
          }
          ImageHandle &handle = images[it->second];
          if (handle.contract.halo >= 0 && handle.contract.halo < need_halo) {
            handle.contract.halo = need_halo;
            halo_changed = true;
          }
        }
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* 9. Provisional passes: node order, inputs and outputs.            */

  std::vector<Pass> prov_passes(pass_count);
  for (int p = 0; p < pass_count; p++) {
    prov_passes[p].kind = pass_kind[p];
  }
  for (const int node : topo) {
    Pass &pass = prov_passes[prov_pass_of_node[node]];
    pass.nodes.push_back(node);
    pass.uses_implicit_coords = pass.uses_implicit_coords || info[node].uses_implicit_coords;
    if (pass.kind == OpClass::Neighborhood) {
      pass.radius = info[node].radius;
    }
  }
  for (const ImageHandle &handle : images) {
    prov_passes[handle.producer_pass].outputs.push_back(handle.id);
  }
  for (int li = 0; li < link_count; li++) {
    const Link &link = request.links[li];
    if (!reachable[link.to_node]) {
      continue;
    }
    if (prov_pass_of_node[link.from_node] == prov_pass_of_node[link.to_node]) {
      continue;
    }
    const SocketKey key{link.from_node, link.from_socket};
    const OpClass consumer_class = info[link.to_node].cls;
    PassInput input;
    input.image = value_image[key];
    input.from_node = link.from_node;
    input.to_node = link.to_node;
    input.to_socket = link.to_socket;
    if (consumer_class == OpClass::Neighborhood) {
      input.read = InputRead::Halo;
      input.interpolation = Interpolation::Bilinear;
    }
    else if (consumer_class == OpClass::Global) {
      input.read = InputRead::Whole;
      input.interpolation = Interpolation::Nearest;
    }
    else if (info[link.to_node].remaps_input_coords) {
      input.read = InputRead::Remapped;
      input.interpolation = Interpolation::Bilinear;
    }
    else {
      input.read = InputRead::Aligned;
      input.interpolation = Interpolation::Nearest;
    }
    input.extension_x = request.tileable ? Extension::Repeat : Extension::Clip;
    input.extension_y = input.extension_x;
    Pass &pass = prov_passes[prov_pass_of_node[link.to_node]];
    bool duplicate = false;
    for (const PassInput &existing : pass.inputs) {
      if (existing == input) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      pass.inputs.push_back(input);
    }
  }

  /* ------------------------------------------------------------------ */
  /* 10. Execution order: post-order over the pass dependencies, from  */
  /*     the targets in request order.                                 */

  std::vector<int> pass_order;
  std::vector<char> visit_state(pass_count, 0);
  std::function<void(int)> visit = [&](const int p) {
    if (visit_state[p] != 0) {
      return;
    }
    visit_state[p] = 1;
    for (const PassInput &input : prov_passes[p].inputs) {
      const int producer = images[input.image].producer_pass;
      visit(producer);
    }
    visit_state[p] = 2;
    pass_order.push_back(p);
  };
  for (const OutputRequest &output : request.outputs) {
    visit(prov_pass_of_node[output.node]);
  }

  std::vector<int> pass_remap(pass_count, -1);
  for (size_t new_index = 0; new_index < pass_order.size(); new_index++) {
    pass_remap[pass_order[new_index]] = static_cast<int>(new_index);
  }
  std::vector<Pass> ordered_passes(pass_order.size());
  for (int p = 0; p < pass_count; p++) {
    if (pass_remap[p] >= 0) {
      ordered_passes[pass_remap[p]] = std::move(prov_passes[p]);
    }
  }
  for (ImageHandle &handle : images) {
    handle.producer_pass = pass_remap[handle.producer_pass];
  }
  for (int i = 0; i < node_count; i++) {
    if (reachable[i]) {
      plan.node_pass[i] = pass_remap[prov_pass_of_node[i]];
    }
  }

  plan.passes = std::move(ordered_passes);
  plan.images = std::move(images);
  plan.targets = std::move(request_image);
  plan.ok = plan.problems.empty();
  return plan;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Diagnostics
 * \{ */

std::string plan_to_string(const Plan &plan)
{
  std::ostringstream out;
  out << "Plan ok=" << (plan.ok ? 1 : 0) << " tileable=" << (plan.tileable ? 1 : 0)
      << " passes=" << plan.passes.size() << " images=" << plan.images.size()
      << " targets=" << plan.targets.size() << " problems=" << plan.problems.size() << '\n';
  for (const ImageHandle &handle : plan.images) {
    out << "  image " << handle.id << ": " << contract_to_string(handle.contract)
        << " producer_pass=" << handle.producer_pass << " node=" << handle.node
        << " socket=" << handle.socket << " consumers=" << handle.consumer_count
        << " target=" << (handle.is_target ? 1 : 0) << '\n';
  }
  for (size_t p = 0; p < plan.passes.size(); p++) {
    const Pass &pass = plan.passes[p];
    out << "  pass " << p << ": " << op_class_name(pass.kind) << " nodes=[";
    for (size_t ni = 0; ni < pass.nodes.size(); ni++) {
      out << (ni ? "," : "") << pass.nodes[ni];
    }
    out << "] radius=" << pass.radius << " coords=" << (pass.uses_implicit_coords ? 1 : 0)
        << " outputs=[";
    for (size_t oi = 0; oi < pass.outputs.size(); oi++) {
      out << (oi ? "," : "") << pass.outputs[oi];
    }
    out << "] inputs=[";
    for (size_t ii = 0; ii < pass.inputs.size(); ii++) {
      const PassInput &input = pass.inputs[ii];
      out << (ii ? "," : "") << input.image << ':' << input_read_name(input.read) << '/'
          << interpolation_name(input.interpolation) << '/'
          << extension_name(input.extension_x) << '/'
          << extension_name(input.extension_y);
    }
    out << "]\n";
  }
  out << "  targets=[";
  for (size_t ti = 0; ti < plan.targets.size(); ti++) {
    out << (ti ? "," : "") << plan.targets[ti];
  }
  out << "]\n";
  for (const Problem &problem : plan.problems) {
    out << "  problem " << problem_kind_name(problem.kind) << ": " << problem.message
        << " nodes=[";
    for (size_t ni = 0; ni < problem.nodes.size(); ni++) {
      out << (ni ? "," : "") << problem.nodes[ni];
    }
    out << "]\n";
  }
  return out.str();
}

/** \} */

}  // namespace blender::tex_gpu_graph
