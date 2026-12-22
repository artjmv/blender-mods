/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 */

#include "RNA_define.hh"
#include "RNA_enum_types.hh"

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BKE_context.hh"
#include "BKE_scene.hh"

#include "WM_types.hh"

#include "rna_internal.hh"
#include "rna_nodetree_common.hh"

#ifndef RNA_RUNTIME

namespace blender {

static void def_tex_transform_vector(StructRNA *srna, const bool scale)
{
  PropertyRNA *prop = RNA_def_property(
      srna, scale ? "proportional_scale" : "unit_offset", PROP_FLOAT, PROP_XYZ);
  RNA_def_property_array(prop, 3);
  const float limit = scale ? 10.0f : 10000.0f;
  RNA_def_property_ui_range(prop, -limit, limit, 1.0f, 3);
  RNA_def_property_float_funcs(prop,
                               "rna_TextureTransform_vector_get",
                               "rna_TextureTransform_vector_set",
                               nullptr);
  RNA_def_property_ui_text(prop, scale ? "Scale" : "Offset", "Edit the unlinked vector input");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_scale(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "lock_proportions", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_ui_text(prop, "Lock Proportions", "Scale all axes by the same ratio when editing");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  def_tex_transform_vector(srna, true);
}

static void def_tex_translate(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem units[] = {
      {0, "COORDINATES", 0, "Coordinates", "Use the original texture coordinate units"},
      {1, "RELATIVE", 0, "Relative", "One unit spans the full image width or height"},
      {2, "PIXELS", 0, "Pixels", "Use the reference width and height for X and Y"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "offset_units", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, units);
  RNA_def_property_ui_text(prop, "Units", "Interpret X and Y in these units, leaving Z unchanged");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  prop = RNA_def_property(srna, "use_pivot", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", 1);
  RNA_def_property_ui_text(prop, "Place Pivot", "Place the source pivot at Offset relative to the origin");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  for (int axis = 0; axis < 2; axis++) {
    prop = RNA_def_property(srna, axis ? "reference_height" : "reference_width", PROP_FLOAT, PROP_NONE);
    RNA_def_property_float_sdna(prop, nullptr, axis ? "custom4" : "custom3");
    RNA_def_property_float_default(prop, 1024.0f);
    RNA_def_property_range(prop, 1.0f, 65536.0f);
    RNA_def_property_ui_range(prop, 1.0f, 8192.0f, 100.0f, 0);
    RNA_def_property_ui_text(prop, axis ? "Height" : "Width", "Reference image size in pixels");
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  }
  def_tex_transform_vector(srna, false);
}

/** Shape generator: pattern and star points live on the node, Tileable flags in #NodeTexBase. */
static void def_tex_shape(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem shape_items[] = {
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_SQUARE,
       "SQUARE",
       0,
       "Square",
       "Axis-aligned square or rectangle inscribed in Size"},
      {TEX_SHAPE_RECTANGLE,
       "RECTANGLE",
       0,
       "Rectangle",
       "Rectangle inscribed in Size with optional rounded corners (Roundness)"},
      {TEX_SHAPE_CIRCLE, "CIRCLE", 0, "Circle", "Circle or ellipse inscribed in Size"},
      {TEX_SHAPE_ELLIPSE,
       "ELLIPSE",
       0,
       "Ellipse",
       "Ellipse inscribed in Size (gradient-normalized distance approximation)"},
      {TEX_SHAPE_DIAMOND, "DIAMOND", 0, "Diamond", "Rhombus inscribed in Size"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_TRIANGLE,
       "TRIANGLE",
       0,
       "Triangle",
       "Equilateral triangle with a vertex pointing up"},
      {TEX_SHAPE_POLYGON,
       "POLYGON",
       0,
       "Polygon",
       "Regular convex polygon with adjustable side count and roundness"},
      {TEX_SHAPE_STAR,
       "STAR",
       0,
       "Star",
       "Star polygon with adjustable points, inner/outer radius and roundness"},
      {TEX_SHAPE_CROSS,
       "CROSS",
       0,
       "Cross",
       "Cross with adjustable arm thickness and roundness"},
      {TEX_SHAPE_HEXAGON,
       "HEXAGON",
       0,
       "Hexagon",
       "Regular hexagon with a vertex pointing up"},
      {TEX_SHAPE_PENTAGON,
       "PENTAGON",
       0,
       "Pentagon (Legacy)",
       "Legacy pentagon with a vertex pointing up"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_ROUNDED_SQUARE,
       "ROUNDED_SQUARE",
       0,
       "Rounded Square",
       "Square with corner radius using uniform Size scale"},
      {TEX_SHAPE_ROUNDED_RECTANGLE,
       "ROUNDED_RECTANGLE",
       0,
       "Rounded Rectangle",
       "Rectangle with corner radius respecting both Size axes"},
      {TEX_SHAPE_CAPSULE,
       "CAPSULE",
       0,
       "Capsule",
       "Capsule (stadium) with radius from Inner Radius"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_RING,
       "RING",
       0,
       "Ring",
       "Annulus with adjustable outer radius and thickness"},
      {TEX_SHAPE_CRESCENT,
       "CRESCENT",
       0,
       "Crescent",
       "Outer disc minus an offset inner disc"},
      {TEX_SHAPE_ARC,
       "ARC",
       0,
       "Arc",
       "Thick circular arc with start and sweep angle"},
      {TEX_SHAPE_SECTOR,
       "SECTOR",
       0,
       "Sector",
       "Circular sector (pie slice) with start and sweep angle"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_CONE,
       "CONE",
       0,
       "Cone",
       "Linear radial height profile 1 - r"},
      {TEX_SHAPE_PYRAMID,
       "PYRAMID",
       0,
       "Pyramid",
       "Square footprint height profile 1 - max(|x|, |y|)"},
      {TEX_SHAPE_HEMISPHERE,
       "HEMISPHERE",
       0,
       "Hemisphere",
       "Spherical height profile sqrt(1 - r^2)"},
      {TEX_SHAPE_PARABOLOID,
       "PARABOLOID",
       0,
       "Paraboloid",
       "Parabolic height profile 1 - r^2"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_BELL,
       "BELL",
       0,
       "Bell",
       "Compact smooth bell profile (1 - r^2)^2"},
      {TEX_SHAPE_RIDGED_BELL,
       "RIDGED_BELL",
       0,
       "Ridged Bell",
       "Bell base multiplied by a cosine ridge"},
      {TEX_SHAPE_GAUSSIAN,
       "GAUSSIAN",
       0,
       "Gaussian",
       "Gaussian profile exp(-r^2 / (2 sigma^2)) with unbounded support"},
      {TEX_SHAPE_THORN,
       "THORN",
       0,
       "Thorn",
       "Sharp power profile (1 - r/faloff)^sharpness"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_LINEAR_GRADIENT,
       "LINEAR_GRADIENT",
       0,
       "Linear Gradient",
       "Linear gradient along the rotated X axis"},
      {TEX_SHAPE_RADIAL_GRADIENT,
       "RADIAL_GRADIENT",
       0,
       "Radial Gradient",
       "Radial falloff gradient centered on Position"},
      {TEX_SHAPE_ANGULAR_GRADIENT,
       "ANGULAR_GRADIENT",
       0,
       "Angular Gradient",
       "Angular gradient with repetitions and phase"},
      {TEX_SHAPE_GRADATION,
       "GRADATION",
       0,
       "Gradation",
       "Gradient with contrast and distribution shaping"},
      RNA_ENUM_ITEM_SEPR_COLUMN,
      {TEX_SHAPE_BRICK,
       "BRICK",
       0,
       "Brick",
       "Single reusable brick piece with rounded corners and bevel profile"},
      {TEX_SHAPE_ARROW,
       "ARROW",
       0,
       "Arrow",
       "Arrow pointing +X with head and shaft parameters"},
      {TEX_SHAPE_WAVE,
       "WAVE",
       0,
       "Wave",
       "Periodic sine wave band with frequency, amplitude and thickness"},
      {TEX_SHAPE_SUPERELLIPSE,
       "SUPERELLIPSE",
       0,
       "Superellipse",
       "Superellipse |x|^n + |y|^n = 1 with adjustable exponent"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "shape", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, shape_items);
  RNA_def_property_enum_default(prop, TEX_SHAPE_CIRCLE);
  RNA_def_property_ui_text(prop, "Shape", "Pattern generated by the node");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "star_points", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "custom2");
  RNA_def_property_int_default(prop, 5);
  RNA_def_property_range(prop, 3, 16);
  RNA_def_property_ui_text(prop, "Points", "Number of outer points for the Star shape");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  RNA_def_struct_sdna_from(srna, "NodeTexBase", "storage");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "tile_flags", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Repeat seamlessly with a period of two coordinate units");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_x", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_X_OFF);
  RNA_def_property_ui_text(prop, "Tile X", "Repeat seamlessly along the X axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_y", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_Y_OFF);
  RNA_def_property_ui_text(prop, "Tile Y", "Repeat seamlessly along the Y axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "invert", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "invert", 1);
  RNA_def_property_ui_text(prop, "Invert", "Swap inside and outside: complement Mask and negate SDF");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Random Transform: Tileable flags live in #NodeTexBase (no node-local enum). */
static void def_tex_random_transform(BlenderRNA * /*brna*/, StructRNA *srna)
{
  /* Node-local option flags live in bNode.custom1 (before switching sdna to storage). */
  PropertyRNA *prop = RNA_def_property(srna, "per_axis_scale", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1 << 0);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(prop,
                           "Per-Axis Scale",
                           "Use independent random scale values for the X and Y axes");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "mirror", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1 << 1);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Mirror", "Randomly flip each cell around the pivot on the X and Y axes");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  RNA_def_struct_sdna_from(srna, "NodeTexBase", "storage");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "tile_flags", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Repeat seamlessly with a period of two coordinate units");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_x", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_X_OFF);
  RNA_def_property_ui_text(prop, "Tile X", "Repeat seamlessly along the X axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_y", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_Y_OFF);
  RNA_def_property_ui_text(prop, "Tile Y", "Repeat seamlessly along the Y axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Polygon generator: side count in custom2, uniform Tiling count in custom1. */
static void def_tex_polygon(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "sides", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "custom2");
  RNA_def_property_int_default(prop, 6);
  RNA_def_property_range(prop, 3, 64);
  RNA_def_property_ui_text(prop, "Sides", "Number of sides of the regular polygon");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tiling", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "custom1");
  RNA_def_property_int_default(prop, 1);
  RNA_def_property_range(prop, 1, 64);
  RNA_def_property_ui_text(
      prop, "Tiling", "Number of uniform cells along each axis, each with one centered polygon");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  RNA_def_struct_sdna_from(srna, "NodeTexBase", "storage");

  prop = RNA_def_property(srna, "invert", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "invert", 1);
  RNA_def_property_ui_text(prop, "Invert", "Swap inside and outside: complement Mask and negate SDF");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_normal_blend(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem blend_modes[] = {
      {0, "WHITEOUT", 0, "Whiteout", "Sum XY detail and multiply Z"},
      {1, "REORIENTED", 0, "Reoriented", "Reoriented Normal Mapping blend"},
      {2, "UDN", 0, "UDN", "Unified Normal Distribution blend"},
      {3, "MIX", 0, "Mix", "Normalized linear interpolation"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "blend_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, blend_modes);
  RNA_def_property_ui_text(prop, "Blend Mode", "How the two normal maps are combined");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Internal hidden validation node for the GPU multipass neighbor pipeline. */
static void def_tex_gpu_test(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(prop, "Tileable", "Wrap neighbor reads periodically across the tile");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Blur filter: kernel type in custom1 (`eTex_BlurFilter`), Tileable flag in custom2 bit 0. */
static void def_tex_blur(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem filter_items[] = {
      {TEX_BLUR_BOX, "BOX", 0, "Box", "Uniform box filter"},
      {TEX_BLUR_TENT, "TENT", 0, "Tent", "Triangle (linear) filter"},
      {TEX_BLUR_QUAD, "QUAD", 0, "Quadratic", "Quadratic B-spline filter"},
      {TEX_BLUR_CUBIC, "CUBIC", 0, "Cubic", "Cubic B-spline filter"},
      {TEX_BLUR_CATROM, "CATROM", 0, "Catrom", "Catmull-Rom cubic filter"},
      {TEX_BLUR_GAUSS, "GAUSSIAN", 0, "Gaussian", "Gaussian filter"},
      {TEX_BLUR_MITCH, "MITCH", 0, "Mitchell", "Mitchell-Netravali cubic filter"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "filter_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, filter_items);
  RNA_def_property_enum_default(prop, TEX_BLUR_GAUSS);
  RNA_def_property_ui_text(prop, "Type", "Filter kernel used to weight the neighbor samples");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the blur across the tile boundaries instead of clamping to them");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Filter (COM04): 3x3 kernel type in custom1 (`eTex_FilterType`), Tileable flag in custom2
 * bit 0. The enum ids match `CMPNodeFilterMethod` (`CMP_NODE_FILTER_*`) of the compositor. */
static void def_tex_filter(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem filter_items[] = {
      {TEX_FILTER_SOFT, "SOFTEN", 0, "Soften", "3x3 smoothing kernel"},
      {TEX_FILTER_SHARPEN,
       "SHARPEN",
       0,
       "Box Sharpen",
       "An aggressive sharpening filter"},
      {TEX_FILTER_LAPLACE, "LAPLACE", 0, "Laplace", "Laplacian edge detection"},
      {TEX_FILTER_SOBEL, "SOBEL", 0, "Sobel", "Sobel edge detection"},
      {TEX_FILTER_PREWITT, "PREWITT", 0, "Prewitt", "Prewitt edge detection"},
      {TEX_FILTER_KIRSCH, "KIRSCH", 0, "Kirsch", "Kirsch edge detection"},
      {TEX_FILTER_SHADOW, "SHADOW", 0, "Shadow", "Directional shadow emboss"},
      {TEX_FILTER_SHARPEN_DIAMOND,
       "SHARPEN_DIAMOND",
       0,
       "Diamond Sharpen",
       "A moderate sharpening filter"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "filter_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, filter_items);
  RNA_def_property_enum_default(prop, TEX_FILTER_SOFT);
  RNA_def_property_ui_text(prop, "Type", "Filter kernel applied to the 3x3 neighborhood");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap neighbor reads across the tile boundaries instead of clamping");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Warp (WRP01): Color/Height/Intensity sockets and Tileable flag in custom2 bit 0. */
static void def_tex_warp(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop,
      "Tileable",
      "Wrap height taps and the displaced sample across the tile boundaries instead of clamping");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Directional Warp (WRP02): Color/Displacement/Intensity/Angle sockets and Tileable flag in
 * custom2 bit 0. */
static void def_tex_directional_warp(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop,
      "Tileable",
      "Wrap the displaced sample across the tile boundaries instead of clamping");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Multi Directional Warp (WRP03): Color/Displacement/Intensity/Angle sockets, combination mode
 * in `custom1` (#eTex_MultiDirectionalWarpCombine), direction count packed in `custom2` bits
 * [4..11] and Tileable flag in `custom2` bit 0. The bit layout must match
 * `node_texture_multi_directional_warp_math.hh` and the GPU code generator. */
static void def_tex_multi_directional_warp(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem combine_items[] = {
      {TEX_MDW_COMBINE_AVERAGE,
       "AVERAGE",
       0,
       "Average",
       "Arithmetic mean of the directional samples (identity to Directional Warp when Directions is 1)"},
      {TEX_MDW_COMBINE_MAXIMUM,
       "MAXIMUM",
       0,
       "Maximum",
       "Per-channel maximum of the directional samples (identity to Directional Warp when Directions is 1)"},
      {TEX_MDW_COMBINE_MINIMUM,
       "MINIMUM",
       0,
       "Minimum",
       "Per-channel minimum of the directional samples (identity to Directional Warp when Directions is 1)"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "combine", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, combine_items);
  RNA_def_property_enum_default(prop, TEX_MDW_COMBINE_AVERAGE);
  RNA_def_property_ui_text(prop, "Combine", "Channel-wise combination of the directional samples");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "directions", PROP_INT, PROP_NONE);
  RNA_def_property_int_funcs(prop,
                             "rna_TextureNodeMultiDirectionalWarp_directions_get",
                             "rna_TextureNodeMultiDirectionalWarp_directions_set",
                             nullptr);
  RNA_def_property_range(prop, 1, 16);
  RNA_def_property_int_default(prop, 4);
  RNA_def_property_ui_text(prop,
                           "Directions",
                           "Number of equally spaced directional samples around the base Angle");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop,
      "Tileable",
      "Wrap the displaced samples across the tile boundaries instead of clamping");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Distance Transform (DST01): Mask/Threshold sockets, units in `custom1` low bits
 * (#eTex_DistanceTransformUnits) and Tileable flag in `custom2` bit 0. The bit layout must
 * match `node_texture_distance_transform_math.hh` and the GPU code generator. */
static void def_tex_distance_transform(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem units_items[] = {
      {TEX_DT_UNITS_PIXELS,
       "PIXELS",
       0,
       "Pixels",
       "Exact Euclidean distance in pixels"},
      {TEX_DT_UNITS_NORMALIZED,
       "NORMALIZED",
       0,
       "Normalized",
       "Distance divided by the domain maximum (empty mask returns 1)"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "units", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, units_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeDistanceTransform_units_get",
                              "rna_TextureNodeDistanceTransform_units_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_DT_UNITS_PIXELS);
  RNA_def_property_ui_text(prop, "Units", "Output distance units");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the distance transform across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Auto Levels (MSK04): Color socket, method in `custom1` bit 0 (#eTex_AutoLevelsMethod) and
 * Clamp Output flag in `custom2` bit 0. The bit layout matches
 * `node_texture_auto_levels_math.hh` and the GPU code generator. */
static void def_tex_auto_levels(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem method_items[] = {
      {TEX_AUTO_LEVELS_LUMINANCE,
       "LUMINANCE",
       0,
       "Luminance",
       "Normalize RGB using the global luminance range"},
      {TEX_AUTO_LEVELS_CHANNEL,
       "CHANNEL",
       0,
       "Channel",
       "Normalize every RGB channel with its own global range"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "method", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, method_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeAutoLevels_method_get",
                              "rna_TextureNodeAutoLevels_method_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_AUTO_LEVELS_LUMINANCE);
  RNA_def_property_ui_text(prop, "Method", "How the global normalization range is computed");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "clamp_output", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", 1);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Clamp Output", "Clamp the normalized RGB values to the 0..1 range");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_bevel(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem profile_items[] = {
      {TEX_BEVEL_PROFILE_LINEAR,
       "LINEAR",
       0,
       "Linear",
       "Linear ramp from the edge to the interior"},
      {TEX_BEVEL_PROFILE_SMOOTH,
       "SMOOTH",
       0,
       "Smooth",
       "Smoothstep ramp from the edge to the interior"},
      {TEX_BEVEL_PROFILE_ROUND,
       "ROUND",
       0,
       "Round",
       "Circular bevel ramp from the edge to the interior"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "profile", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, profile_items);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_default(prop, TEX_BEVEL_PROFILE_LINEAR);
  RNA_def_property_ui_text(prop, "Profile", "Shape of the bevel ramp");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the bevel distance across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  /* Bits 4-5 of custom2, see texture_bevel::Direction. */
  static const EnumPropertyItem directions[] = {
      {0, "SIGNED", 0, "Signed", "Negative distance bevels inward and positive distance outward"},
      {16, "INSIDE", 0, "Inside", "Bevel inward from the mask edge"},
      {32, "OUTSIDE", 0, "Outside", "Bevel outward from the mask edge"},
      {48, "BOTH", 0, "Both", "Center the ramp on the mask edge"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  prop = RNA_def_property(srna, "direction", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_bitflag_sdna(prop, nullptr, "custom2");
  RNA_def_property_enum_items(prop, directions);
  RNA_def_property_enum_default(prop, 0);
  RNA_def_property_ui_text(prop, "Direction", "Which side of the mask receives the bevel");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "distance", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "custom3");
  RNA_def_property_float_default(prop, 0.2f);
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_ui_range(prop, -0.5f, 0.5f, 0.01f, 4);
  RNA_def_property_ui_text(prop, "Distance", "Width in UV units, only Signed uses the sign, zero keeps the mask");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "smoothing", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "custom4");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_ui_range(prop, 0.0f, 1.0f, 0.1f, 4);
  RNA_def_property_ui_text(prop, "Smoothing", "Blur radius as a fraction of the bevel width");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  static const EnumPropertyItem corners[] = {
      {0, "ROUND", 0, "Round", "Euclidean distance"},
      {2, "ANGULAR", 0, "Angular", "Square distance kernel"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  prop = RNA_def_property(srna, "corner_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_bitflag_sdna(prop, nullptr, "custom2");
  RNA_def_property_enum_items(prop, corners);
  RNA_def_property_ui_text(prop, "Corner Type", "Distance kernel for signed bevels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_non_uniform_blur", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", 4);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop, "Use Non-Uniform Blur", "Concentrate smoothing on the bevel slope");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_custom_curve", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", 8);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop, "Use Custom Curve", "Shape the ramp with two cubic Bezier control heights");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

}

/** Edge Detect uses custom1 for inversion and custom2 for periodic sampling. */
static void def_tex_edge_detect(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop, "Tileable", "Wrap samples across tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "invert", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_ui_text(prop, "Invert", "Swap black and white in the edge mask");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_dirt(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap AO, cavity and noise taps across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill (REG01): Mask/Threshold sockets, connectivity in `custom1` low bit
 * (#eTex_FloodFillConnectivity) and Tileable flag in `custom2` bit 0. The bit layout must match
 * `node_texture_flood_fill_math.hh` and the GPU code generator. */
static void def_tex_flood_fill(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem connectivity_items[] = {
      {TEX_FF_CONNECTIVITY_4,
       "FOUR",
       0,
       "4",
       "Connect orthogonal neighbours only"},
      {TEX_FF_CONNECTIVITY_8,
       "EIGHT",
       0,
       "8",
       "Connect orthogonal and diagonal neighbours"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "connectivity", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, connectivity_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeFloodFill_connectivity_get",
                              "rna_TextureNodeFloodFill_connectivity_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_FF_CONNECTIVITY_4);
  RNA_def_property_ui_text(prop, "Connectivity", "Neighbourhood used to connect region pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the flood fill across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill to Random Color (REG02): Mask/Threshold/Seed/Background sockets, connectivity in
 * `custom1` low bit (#eTex_FloodFillConnectivity) and Tileable flag in `custom2` bit 0. The bit
 * layout must match `node_texture_flood_fill_math.hh` and the GPU code generator. */
static void def_tex_flood_fill_random_color(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem connectivity_items[] = {
      {TEX_FF_CONNECTIVITY_4,
       "FOUR",
       0,
       "4",
       "Connect orthogonal neighbours only"},
      {TEX_FF_CONNECTIVITY_8,
       "EIGHT",
       0,
       "8",
       "Connect orthogonal and diagonal neighbours"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "connectivity", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, connectivity_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeFloodFill_connectivity_get",
                              "rna_TextureNodeFloodFill_connectivity_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_FF_CONNECTIVITY_4);
  RNA_def_property_ui_text(prop, "Connectivity", "Neighbourhood used to connect region pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the flood fill across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill to Gradient (REG03): reuses the REG01 connectivity enum (`custom1` bit 0),
 * Invert in `custom1` bit 1 and Tileable in `custom2` bit 0. */
static void def_tex_flood_fill_gradient(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem connectivity_items[] = {
      {TEX_FF_CONNECTIVITY_4,
       "FOUR",
       0,
       "4",
       "Connect orthogonal neighbours only"},
      {TEX_FF_CONNECTIVITY_8,
       "EIGHT",
       0,
       "8",
       "Connect orthogonal and diagonal neighbours"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "connectivity", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, connectivity_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeFloodFill_connectivity_get",
                              "rna_TextureNodeFloodFill_connectivity_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_FF_CONNECTIVITY_4);
  RNA_def_property_ui_text(prop, "Connectivity", "Neighbourhood used to connect region pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the flood fill across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "invert", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_funcs(prop,
                                 "rna_TextureNodeFloodFillGradient_invert_get",
                                 "rna_TextureNodeFloodFillGradient_invert_set");
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(prop, "Invert", "Invert the normalized gradient inside each region");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Slope Blur (WRP04): Color/Slope/Intensity sockets, combination mode in `custom1`
 * (#eTex_SlopeBlurCombine), sample count packed in `custom2` bits [4..11] and Tileable flag in
 * `custom2` bit 0. The bit layout must match `node_texture_slope_blur_math.hh` and the GPU code
 * generator. */
static void def_tex_slope_blur(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem combine_items[] = {
      {TEX_SB_COMBINE_AVERAGE,
       "AVERAGE",
       0,
       "Average",
       "Arithmetic mean of the iterative samples (identity when Samples is 1)"},
      {TEX_SB_COMBINE_MAXIMUM,
       "MAXIMUM",
       0,
       "Maximum",
       "Per-channel maximum of the iterative samples (identity when Samples is 1)"},
      {TEX_SB_COMBINE_MINIMUM,
       "MINIMUM",
       0,
       "Minimum",
       "Per-channel minimum of the iterative samples (identity when Samples is 1)"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "combine", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, combine_items);
  RNA_def_property_enum_default(prop, TEX_SB_COMBINE_AVERAGE);
  RNA_def_property_ui_text(prop, "Combine", "Channel-wise combination of the iterative samples");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "samples", PROP_INT, PROP_NONE);
  RNA_def_property_int_funcs(prop,
                             "rna_TextureNodeSlopeBlur_samples_get",
                             "rna_TextureNodeSlopeBlur_samples_set",
                             nullptr);
  RNA_def_property_range(prop, 1, 64);
  RNA_def_property_int_default(prop, 8);
  RNA_def_property_ui_text(prop,
                           "Samples",
                           "Number of iterative samples taken along the slope gradient direction");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop,
      "Tileable",
      "Wrap the slope taps and displaced samples across the tile boundaries instead of clamping");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Dilate/Erode filter: method (low 3 bits) and falloff curve (bits 4..7) packed in `custom1`
 * (`eTex_DilateErodeMethod`, `eTex_DilateFalloff`), and Tileable flag in custom2 bit 0. The bit
 * layout must match `node_texture_dilate_erode_math.hh` and the GPU code generator. */
static void def_tex_dilate_erode(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem method_items[] = {
      {TEX_DILATE_STEP,
       "STEP",
       0,
       "Step",
       "Dilate/erode with a square structuring element (van Herk/Gil-Werman equivalent)"},
      {TEX_DILATE_DISTANCE,
       "DISTANCE",
       0,
       "Distance",
       "Dilate/erode with a circular structuring element"},
      {TEX_DILATE_THRESHOLD,
       "THRESHOLD",
       0,
       "Threshold",
       "Signed distance to the opposite mask class remapped through the falloff size"},
      {TEX_DILATE_FEATHER,
       "FEATHER",
       0,
       "Feather",
       "Morphological distance feather mixed with a Gaussian blur"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  static const EnumPropertyItem falloff_items[] = {
      {TEX_DILATE_FALLOFF_SMOOTH, "SMOOTH", 0, "Smooth", "Smooth falloff curve"},
      {TEX_DILATE_FALLOFF_SPHERE, "SPHERE", 0, "Sphere", "Spherical falloff curve"},
      {TEX_DILATE_FALLOFF_ROOT, "ROOT", 0, "Root", "Square root falloff curve"},
      {TEX_DILATE_FALLOFF_SHARP, "SHARP", 0, "Sharp", "Quadratic falloff curve"},
      {TEX_DILATE_FALLOFF_LIN, "LIN", 0, "Linear", "Linear falloff curve"},
      {TEX_DILATE_FALLOFF_INVSQUARE,
       "INVSQUARE",
       0,
       "Inverse Square",
       "Inverse quadratic falloff curve"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "method", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, method_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeDilateErode_method_get",
                              "rna_TextureNodeDilateErode_method_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_DILATE_STEP);
  RNA_def_property_ui_text(prop, "Method", "Morphological operator used to dilate or erode");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "falloff", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, falloff_items);
  RNA_def_property_enum_funcs(prop,
                              "rna_TextureNodeDilateErode_falloff_get",
                              "rna_TextureNodeDilateErode_falloff_set",
                              nullptr);
  RNA_def_property_enum_default(prop, TEX_DILATE_FALLOFF_SMOOTH);
  RNA_def_property_ui_text(prop, "Falloff", "Falloff curve of the Feather method");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Wrap the morphological window across the tile boundaries");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_levels(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "clamp_output", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop,
                           "Clamp",
                           "Clamp the normalized input to the 0-1 range before gamma and "
                           "output remapping");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_scatter(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;
  prop = RNA_def_property(srna, "pattern_inputs", PROP_INT, PROP_NONE);
  RNA_def_property_int_funcs(prop,
                             "rna_TextureNodeDistributor_pattern_inputs_get",
                             "rna_TextureNodeDistributor_pattern_inputs_set",
                             nullptr);
  RNA_def_property_range(prop, 1, 16);
  RNA_def_property_int_default(prop, 1);
  RNA_def_property_ui_text(
      prop, "Patterns", "Number of connected Pattern inputs shared by the stamps (1..16)");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_normal", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_ui_text(prop, "Normal", "Enable per-pattern normal maps and output");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_height", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 2);
  RNA_def_property_ui_text(prop, "Height", "Enable per-pattern height maps and output");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom2", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop,
      "Tileable",
      "Repeat the candidate centers, the random stream and the pattern/mask sampling seamlessly "
      "with a period of two coordinate units");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Pattern generator: pattern selector stored in custom1, curated Shape motif in custom2, and all
 * other settings are sockets. */
static void def_tex_pattern(BlenderRNA * /*brna*/, StructRNA *srna)
{
  static const EnumPropertyItem pattern_items[] = {
      {TEX_PATTERN_CHECKER, "CHECKER", 0, "Checker", "Alternating square cells"},
      {TEX_PATTERN_BRICKS,
       "BRICKS",
       0,
       "Bricks",
       "Brick wall with staggered rows"},
      {TEX_PATTERN_DIAMOND, "DIAMOND", 0, "Diamond", "Diamond shapes in each cell"},
      {TEX_PATTERN_LINES_H, "LINES_H", 0, "Horizontal Lines", "Horizontal line bands"},
      {TEX_PATTERN_LINES_V, "LINES_V", 0, "Vertical Lines", "Vertical line bands"},
      {TEX_PATTERN_GRID, "GRID", 0, "Grid", "Crossing horizontal and vertical lines"},
      {TEX_PATTERN_DOTS, "DOTS", 0, "Dots", "Circular dots centered in each cell"},
      {TEX_PATTERN_DIAGONAL, "DIAGONAL", 0, "Diagonal", "Diagonal stripe bands"},
      {TEX_PATTERN_STRIPES,
       "STRIPES",
       0,
       "Stripes",
       "Alternating wide and narrow periodic stripe bands"},
      {TEX_PATTERN_WAVES, "WAVES", 0, "Waves", "Sine wave bands repeated per cell"},
      {TEX_PATTERN_ZIGZAG, "ZIGZAG", 0, "Zigzag", "Triangular wave bands repeated per cell"},
      {TEX_PATTERN_RETICLE,
       "RETICLE",
       0,
       "Reticle",
       "Reticle grid with centered crosshair arms"},
      {TEX_PATTERN_TRI_GRID,
       "TRI_GRID",
       0,
       "Triangular Grid",
       "Rectangular grid with diagonal lattice lines"},
      {TEX_PATTERN_MOTIF,
       "MOTIF",
       0,
       "Motif",
       "Ornamental Shape motif repeated once per cell"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  static const EnumPropertyItem motif_items[] = {
      {TEX_PATTERN_MOTIF_CIRCLE, "CIRCLE", 0, "Circle", "Circular medallion motif"},
      {TEX_PATTERN_MOTIF_DIAMOND, "DIAMOND", 0, "Diamond", "Diamond motif"},
      {TEX_PATTERN_MOTIF_HEXAGON, "HEXAGON", 0, "Hexagon", "Hexagonal motif"},
      {TEX_PATTERN_MOTIF_STAR, "STAR", 0, "Star", "Five-point star motif"},
      {TEX_PATTERN_MOTIF_CROSS, "CROSS", 0, "Cross", "Cross motif"},
      {TEX_PATTERN_MOTIF_RING, "RING", 0, "Ring", "Ring motif"},
      {TEX_PATTERN_MOTIF_CRESCENT, "CRESCENT", 0, "Crescent", "Crescent moon motif"},
      {TEX_PATTERN_MOTIF_ARROW, "ARROW", 0, "Arrow", "Arrow motif"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_property(srna, "pattern", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, pattern_items);
  RNA_def_property_enum_default(prop, TEX_PATTERN_CHECKER);
  RNA_def_property_ui_text(prop, "Pattern", "Tiling pattern generated by the node");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "motif", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom2");
  RNA_def_property_enum_items(prop, motif_items);
  RNA_def_property_enum_default(prop, TEX_PATTERN_MOTIF_STAR);
  RNA_def_property_ui_text(prop,
                           "Motif",
                           "Curated Shape figure reused by the Motif pattern family");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_histogram_scan(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "invert", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(prop, "Invert", "Invert the remapped output (1 - result)");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_histogram_range(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop = RNA_def_property(srna, "clamp", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "custom1", 1);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop,
                           "Clamp",
                           "Clamp the normalized position to 0-1 before mapping to the "
                           "destination range");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_texture(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;

  prop = RNA_def_property(srna, "texture", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "id");
  RNA_def_property_struct_type(prop, "Texture");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_ui_text(prop, "Texture", "");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update_relations");

}

static void def_tex_combsep_color(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;

  prop = RNA_def_property(srna, "mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, rna_enum_node_combsep_color_items);
  RNA_def_property_ui_text(prop, "Mode", "Mode of color processing");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_texture_channel(StructRNA *srna, const bool parameter)
{
  static const EnumPropertyItem channels[] = {
      {0, "COLOR", 0, "Color", "RGBA color"},
      {1, "FLOAT", 0, "Float", "Scalar value"},
      {2, "VECTOR", 0, "Vector", "Three components"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  PropertyRNA *prop = RNA_def_property(srna, "socket_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom2");
  RNA_def_property_enum_items(prop, channels);
  RNA_def_property_ui_text(prop, "Type", "Socket published in the Shader Editor");
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  if (parameter) {
    prop = RNA_def_property(srna, "min_value", PROP_FLOAT, PROP_NONE);
    RNA_def_property_float_sdna(prop, nullptr, "custom3");
    RNA_def_property_ui_text(prop, "Min", "Minimum when Min is less than Max");
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
    prop = RNA_def_property(srna, "max_value", PROP_FLOAT, PROP_NONE);
    RNA_def_property_float_sdna(prop, nullptr, "custom4");
    RNA_def_property_ui_text(prop, "Max", "Maximum when Min is less than Max");
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

    prop = RNA_def_property(srna, "parameter_name", PROP_STRING, PROP_NONE);
    RNA_def_property_string_sdna(prop, nullptr, "label");
    RNA_def_property_ui_text(prop, "Name", "Name of the shader input");
    RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  }
}

static void def_texture_parameter(BlenderRNA * /*brna*/, StructRNA *srna)
{
  def_texture_channel(srna, true);
}

static void def_tex_output(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;

  static const EnumPropertyItem sizes[] = {
      {128, "128", 0, "128 x 128", ""},
      {256, "256", 0, "256 x 256", ""},
      {0, "512", 0, "512 x 512", ""},
      {1024, "1024", 0, "1024 x 1024", ""},
      {2048, "2048", 0, "2048 x 2048", ""},
      {4096, "4096", 0, "4096 x 4096", ""},
      {-1, "CUSTOM", 0, "Custom", "Set independent width and height"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  def_texture_channel(srna, false);
  RNA_def_struct_sdna_from(srna, "TexNodeOutput", "storage");

  prop = RNA_def_property(srna, "resolution", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "resolution");
  RNA_def_property_enum_items(prop, sizes);
  RNA_def_property_enum_default(prop, 0);
  RNA_def_property_ui_text(
      prop, "Resolution", "Output resolution used for visualization and generation");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "resolution_x", PROP_INT, PROP_PIXEL);
  RNA_def_property_int_funcs(prop, "rna_TexOutput_x_get", "rna_TexOutput_x_set", nullptr);
  RNA_def_property_range(prop, 1, 4096);
  RNA_def_property_int_default(prop, 512);
  RNA_def_property_ui_text(prop, "Width", "Output width in pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "resolution_y", PROP_INT, PROP_PIXEL);
  RNA_def_property_int_funcs(prop, "rna_TexOutput_y_get", "rna_TexOutput_y_set", nullptr);
  RNA_def_property_range(prop, 1, 4096);
  RNA_def_property_int_default(prop, 512);
  RNA_def_property_ui_text(prop, "Height", "Output height in pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "resolution_lock", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "resolution_lock", 1);
  RNA_def_property_ui_text(
      prop, "Resolution Lock", "Keep the aspect ratio while editing the custom resolution");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "filepath", PROP_STRING, PROP_NONE);
  RNA_def_property_string_sdna(prop, nullptr, "name");
  RNA_def_property_ui_text(prop, "Output Name", "");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Tileable controls for the procedural texture generators (stored in the embedded #Tex). */
static void def_tex_proc_tile(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;
  RNA_def_struct_sdna_from(srna, "Tex", "storage");

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "tile_flags", TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Generate a periodic texture that repeats seamlessly");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_x", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_X_OFF);
  RNA_def_property_ui_text(prop, "Tile X", "Repeat seamlessly along the X axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_y", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "tile_flags", TEX_TILE_Y_OFF);
  RNA_def_property_ui_text(prop, "Tile Y", "Repeat seamlessly along the Y axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static const EnumPropertyItem tex_node_image_interpolation_items[] = {
    {SHD_INTERP_LINEAR, "Linear", 0, "Linear", "Linear interpolation"},
    {SHD_INTERP_CLOSEST, "Closest", 0, "Closest", "No interpolation (sample closest texel)"},
    {SHD_INTERP_CUBIC, "Cubic", 0, "Cubic", "Cubic interpolation"},
    {SHD_INTERP_SMART, "Smart", 0, "Smart", "Bicubic when magnifying, else bilinear"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void def_tex_image(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;

  prop = RNA_def_property(srna, "image", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "id");
  RNA_def_property_struct_type(prop, "Image");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_ui_text(prop, "Image", "");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  RNA_def_property_pointer_funcs(
      prop, nullptr, nullptr, nullptr, "rna_Image_no_renderresult_or_viewer_poll");

  prop = RNA_def_property(srna, "interpolation", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom1");
  RNA_def_property_enum_items(prop, tex_node_image_interpolation_items);
  RNA_def_property_ui_text(prop, "Interpolation", "Texture interpolation");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "extension", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "custom2");
  RNA_def_property_enum_items(prop, prop_image_extension);
  RNA_def_property_ui_text(
      prop, "Extension", "How the image is extrapolated past its original bounds");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "image_user", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "storage");
  RNA_def_property_struct_type(prop, "ImageUser");
  RNA_def_property_ui_text(
      prop, "Image User", "Parameters defining the image duration, offset and related settings");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_image_output(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;
  FunctionRNA *func;
  PropertyRNA *parm;

  static const EnumPropertyItem color_space_items[] = {
      {0, "SRGB", 0, "sRGB", "Store color data encoded in sRGB"},
      {1, "NON_COLOR", 0, "Non-Color", "Store linear data without color transform"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  static const EnumPropertyItem update_mode_items[] = {
      {0, "MANUAL", 0, "Manual", "Bake only when requested (automatic update is reserved)"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  prop = RNA_def_property(srna, "image", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "id");
  RNA_def_property_struct_type(prop, "Image");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_ui_text(prop, "Image", "Baked image data-block");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
  RNA_def_property_pointer_funcs(prop,
                                 "rna_TextureNodeImageOutput_image_get",
                                 "rna_TextureNodeImageOutput_image_set",
                                 nullptr,
                                 "rna_Image_no_renderresult_or_viewer_poll");

  RNA_def_struct_sdna_from(srna, "TexNodeImageOutput", "storage");

  prop = RNA_def_property(srna, "width", PROP_INT, PROP_UNSIGNED);
  RNA_def_property_int_sdna(prop, nullptr, "width");
  RNA_def_property_range(prop, 1, 65536);
  RNA_def_property_int_funcs(prop, nullptr, "rna_TextureNodeImageOutput_width_set", nullptr);
  RNA_def_property_ui_text(prop, "Width", "Image width in pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "height", PROP_INT, PROP_UNSIGNED);
  RNA_def_property_int_sdna(prop, nullptr, "height");
  RNA_def_property_range(prop, 1, 65536);
  RNA_def_property_int_funcs(prop, nullptr, "rna_TextureNodeImageOutput_height_set", nullptr);
  RNA_def_property_ui_text(prop, "Height", "Image height in pixels");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "resolution_lock", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "resolution_lock", 1);
  RNA_def_property_ui_text(prop, "Resolution Lock", "Keep the aspect ratio when changing resolution");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "color_space", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "color_space");
  RNA_def_property_enum_items(prop, color_space_items);
  RNA_def_property_enum_default(prop, 1);
  RNA_def_property_ui_text(prop, "Color Space", "Color space of the baked image");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_float", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "use_float", 1);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop, "Float Buffer", "Store the baked image in a float buffer");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "use_alpha", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "use_alpha", 1);
  RNA_def_property_boolean_default(prop, true);
  RNA_def_property_ui_text(prop, "Alpha", "Write the Alpha input into the image alpha channel");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "z_offset", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "z_offset");
  RNA_def_property_float_default(prop, 0.0f);
  RNA_def_property_ui_text(prop, "Z Offset", "Z coordinate used to sample 3D procedural textures");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "update_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "update_mode");
  RNA_def_property_enum_items(prop, update_mode_items);
  RNA_def_property_enum_default(prop, 0);
  RNA_def_property_ui_text(prop, "Update Mode", "When to update the baked image");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  func = RNA_def_function(srna, "bake", "rna_TextureNodeImageOutput_bake");
  RNA_def_function_ui_description(func, "Bake the connected procedural branch into the image");
  RNA_def_function_flag(func, FUNC_USE_MAIN | FUNC_USE_CONTEXT | FUNC_USE_REPORTS);
  parm = RNA_def_pointer(func, "image", "Image", "Image", "Baked image data-block");
  RNA_def_function_return(func, parm);
}

static void def_tex_bricks(BlenderRNA * /*brna*/, StructRNA *srna)
{
  PropertyRNA *prop;

  prop = RNA_def_property(srna, "offset", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "custom3");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_float_default(prop, 0.5f);
  RNA_def_property_ui_text(
      prop, "Offset Amount", "Determines the brick offset of the various rows");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "offset_frequency", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "custom1");
  RNA_def_property_range(prop, 2, 99);
  RNA_def_property_ui_text(prop, "Offset Frequency", "Offset every N rows");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "squash", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "custom4");
  RNA_def_property_range(prop, 0.0f, 99.0f);
  RNA_def_property_float_default(prop, 1.0f);
  RNA_def_property_ui_text(
      prop,
      "Squash Amount",
      "Factor to adjust the brick's width for particular rows determined by the Offset Frequency");

  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "squash_frequency", PROP_INT, PROP_NONE);
  RNA_def_property_int_sdna(prop, nullptr, "custom2");
  RNA_def_property_range(prop, 2, 99);
  RNA_def_property_ui_text(prop, "Squash Frequency", "Squash every N rows");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Add per-node periodic controls to a modern procedural Texture node. */
static void def_tex_modern_tileable(BlenderRNA * /*brna*/, StructRNA *srna, const bool use_base)
{
  const char *flags_path = use_base ? "base.tile_flags" : "custom2";
  PropertyRNA *prop;

  prop = RNA_def_property(srna, "tileable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, flags_path, TEX_TILE_ON);
  RNA_def_property_boolean_default(prop, false);
  RNA_def_property_ui_text(
      prop, "Tileable", "Generate a periodic texture that repeats seamlessly");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_x", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, flags_path, TEX_TILE_X_OFF);
  RNA_def_property_ui_text(prop, "Tile X", "Repeat seamlessly along the X axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_y", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, flags_path, TEX_TILE_Y_OFF);
  RNA_def_property_ui_text(prop, "Tile Y", "Repeat seamlessly along the Y axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");

  prop = RNA_def_property(srna, "tile_z", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, flags_path, TEX_TILE_Z_OFF);
  RNA_def_property_ui_text(prop, "Tile Z", "Repeat seamlessly along the Z axis");
  RNA_def_property_update(prop, NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_modern_brick(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_brick(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_checker(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_checker(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_gabor(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_gabor(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_gradient(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_gradient(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_magic(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_magic(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_noise(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_noise(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_voronoi(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_voronoi(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_wave(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_wave(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_white_noise(BlenderRNA *brna, StructRNA *srna)
{
  def_sh_tex_white_noise(brna, srna);
  def_tex_modern_tileable(brna, srna, false);
}

void RNA_def_nodes_texture(BlenderRNA *brna)
{
  const auto define = [&](const char *base_name,
                          const char *struct_name,
                          void (*func)(BlenderRNA *, StructRNA *) = nullptr) {
    StructRNA *srna = define_specific_node(brna, struct_name, base_name);
    if (func) {
      func(brna, srna);
    }
  };

  /* clang-format off */

  define("TextureNode", "TextureNodeAt");
  define("TextureNode", "TextureNodeBricks", def_tex_bricks);
  define("TextureNode", "TextureNodeChecker");
  define("TextureNode", "TextureNodeCombineColor", def_tex_combsep_color);
  define("TextureNode", "TextureNodeCompose");
  define("TextureNode", "TextureNodeCoordinates");
  define("TextureNode", "TextureNodeCurveRGB", def_rgb_curve);
  define("TextureNode", "TextureNodeFloatCurve", def_rgb_curve);
  define("TextureNode", "TextureNodeVectorCurve", def_rgb_curve);
  define("TextureNode", "TextureNodeVectorRotate", def_sh_vector_rotate);
  define("TextureNode", "TextureNodeCurveTime", def_time);
  define("TextureNode", "TextureNodeDecompose");
  define("TextureNode", "TextureNodeDistance");
  define("TextureNode", "TextureNodeCombineXYZ");
  define("TextureNode", "TextureNodeSeparateXYZ");
  define("TextureNode", "TextureNodeGamma");
  define("TextureNode", "TextureNodeLevels", def_tex_levels);
  define("TextureNode", "TextureNodeAutoLevels", def_tex_auto_levels);
  define("TextureNode", "TextureNodeGPUTest", def_tex_gpu_test);
  define("TextureNode", "TextureNodeBlur", def_tex_blur);
  /* Bilateral Blur shares the filter_type (custom1) and tileable (custom2) properties. */
  define("TextureNode", "TextureNodeBilateralBlur", def_tex_blur);
  define("TextureNode", "TextureNodeDilateErode", def_tex_dilate_erode);
  define("TextureNode", "TextureNodeDistanceTransform", def_tex_distance_transform);
  define("TextureNode", "TextureNodeBevel", def_tex_bevel);
  define("TextureNode", "TextureNodeEdgeDetect", def_tex_edge_detect);
  define("TextureNode", "TextureNodeDirt", def_tex_dirt);
  define("TextureNode", "TextureNodeEdgeWear", def_tex_dirt);
  define("TextureNode", "TextureNodeFloodFill", def_tex_flood_fill);
  define("TextureNode", "TextureNodeFloodFillRandomColor", def_tex_flood_fill_random_color);
  define("TextureNode", "TextureNodeFloodFillGradient", def_tex_flood_fill_gradient);
  define("TextureNode", "TextureNodeFilter", def_tex_filter);
  define("TextureNode", "TextureNodeWarp", def_tex_warp);
  define("TextureNode", "TextureNodeDirectionalWarp", def_tex_directional_warp);
  define("TextureNode", "TextureNodeMultiDirectionalWarp", def_tex_multi_directional_warp);
  define("TextureNode", "TextureNodeSlopeBlur", def_tex_slope_blur);
  define("TextureNode", "TextureNodeHistogramScan", def_tex_histogram_scan);
  define("TextureNode", "TextureNodeHistogramRange", def_tex_histogram_range);
  define("TextureNode", "TextureNodeBrightContrast");
  define("TextureNode", "TextureNodeHueSaturation");
  define("TextureNode", "TextureNodeImage", def_tex_image);
  define("TextureNode", "TextureNodeImageOutput", def_tex_image_output);
  define("TextureNode", "TextureNodeInvert");
  define("TextureNode", "TextureNodeMath", def_math);
  define("TextureNode", "TextureNodeMixRGB", def_mix_rgb);
  define("TextureNode", "TextureNodeParameter", def_texture_parameter);
  define("TextureNode", "TextureNodeOutput", def_tex_output);
  define("TextureNode", "TextureNodeRGBToBW");
  define("TextureNode", "TextureNodeRotate");
  define("TextureNode", "TextureNodeScale", def_tex_scale);
  define("TextureNode", "TextureNodeSeparateColor", def_tex_combsep_color);
  define("TextureNode", "TextureNodeTexBlend");
  define("TextureNode", "TextureNodeTexClouds", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexDistNoise", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexMagic", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexMarble", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexMusgrave", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexNoise");
  define("TextureNode", "TextureNodeTexStucci", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexture", def_texture);
  define("TextureNode", "TextureNodeTexVoronoi", def_tex_proc_tile);
  define("TextureNode", "TextureNodeTexWood", def_tex_proc_tile);

  /* Modern procedural nodes: share the Shader Editor storage and RNA definitions. */
  define("TextureNode", "TextureNodeBrick", def_tex_modern_brick);
  define("TextureNode", "TextureNodeCheckerModern", def_tex_modern_checker);
  define("TextureNode", "TextureNodeGabor", def_tex_modern_gabor);
  define("TextureNode", "TextureNodeGradient", def_tex_modern_gradient);
  define("TextureNode", "TextureNodeMagic", def_tex_modern_magic);
  define("TextureNode", "TextureNodeNoise", def_tex_modern_noise);
  define("TextureNode", "TextureNodeVoronoi", def_tex_modern_voronoi);
  define("TextureNode", "TextureNodeWave", def_tex_modern_wave);
  define("TextureNode", "TextureNodeWhiteNoise", def_tex_modern_white_noise);
  define("TextureNode", "TextureNodeTranslate", def_tex_translate);
  define("TextureNode", "TextureNodeValToNor");
  define("TextureNode", "TextureNodeValToRGB", def_colorramp);
  define("TextureNode", "TextureNodeViewer");
  define("TextureNode", "TextureNodeGroup", def_group);
  define("TextureNode", "TextureNodeVectorMath", def_vector_math);
  define("TextureNode", "TextureNodeClamp", def_clamp);
  define("TextureNode", "TextureNodeMapRange", def_map_range);
  define("TextureNode", "TextureNodeMapping", def_sh_mapping);
  define("TextureNode", "TextureNodeNormalBlend", def_tex_normal_blend);
  define("TextureNode", "TextureNodeShape", def_tex_shape);
  define("TextureNode", "TextureNodeRandomTransform", def_tex_random_transform);
  define("TextureNode", "TextureNodePolygon", def_tex_polygon);
  define("TextureNode", "TextureNodeNormalIntensity");
  define("TextureNode", "TextureNodeNormalCombine");
  define("TextureNode", "TextureNodeHeightBlend");
  define("TextureNode", "TextureNodeScatter", def_tex_scatter);
  define("TextureNode", "TextureNodePattern", def_tex_pattern);

  /* clang-format on */
}

}  // namespace blender

#endif

#ifdef RNA_RUNTIME

#  include <algorithm>



#  include "DNA_node_types.h"

#  include "BKE_main.hh"
#  include "BKE_node.hh"
#  include "BKE_node_legacy_types.hh"
#  include "BKE_node_tree_update.hh"
#  include "BKE_report.hh"

#  include "NOD_texture.h"

namespace blender {

static int rna_TextureNodeDistributor_pattern_inputs_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  const int packed = (node->custom2 >> 4) & 0x3F;
  return packed == 0 ? 1 : std::clamp(packed, 1, 16);
}

static void rna_TextureNodeDistributor_pattern_inputs_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  const int clamped = std::clamp(value, 1, 16);
  node->custom2 = int16_t((node->custom2 & ~(0x3F << 4)) | ((clamped & 0x3F) << 4));
}

static int rna_TextureNodeMultiDirectionalWarp_directions_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  const int packed = (node->custom2 >> 4) & 0xFF;
  return packed == 0 ? 4 : std::clamp(packed, 1, 16);
}

static void rna_TextureNodeMultiDirectionalWarp_directions_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  const int clamped = std::clamp(value, 1, 16);
  node->custom2 = int16_t((node->custom2 & ~(0xFF << 4)) | ((clamped & 0xFF) << 4));
}

static int rna_TextureNodeSlopeBlur_samples_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  const int packed = (node->custom2 >> 4) & 0xFF;
  return packed == 0 ? 8 : std::clamp(packed, 1, 64);
}

static void rna_TextureNodeSlopeBlur_samples_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  const int clamped = std::clamp(value, 1, 64);
  node->custom2 = int16_t((node->custom2 & ~(0xFF << 4)) | ((clamped & 0xFF) << 4));
}

static int rna_TextureNodeAutoLevels_method_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x1;
}

static void rna_TextureNodeAutoLevels_method_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x1) | (value & 0x1));
}

static bool rna_TextureNodeFloodFillGradient_invert_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return ((node->custom1 >> 1) & 0x1) != 0;
}

static void rna_TextureNodeFloodFillGradient_invert_set(PointerRNA *ptr, bool value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x2) | (value ? 0x2 : 0));
}

static int rna_TextureNodeFloodFill_connectivity_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x1;
}

static void rna_TextureNodeFloodFill_connectivity_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeDistanceTransform_units_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x3;
}

static void rna_TextureNodeDistanceTransform_units_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x3) | (value & 0x3));
}

static int rna_TextureNodeDilateErode_method_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x7;
}

static void rna_TextureNodeDilateErode_method_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x7) | (value & 0x7));
}

static int rna_TextureNodeDilateErode_falloff_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (node->custom1 >> 4) & 0xF;
}

static void rna_TextureNodeDilateErode_falloff_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~(0xF << 4)) | ((value & 0xF) << 4));
}

static bNodeSocketValueVector *rna_texture_transform_value(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeSocket *color = node->inputs.first();
  bNodeSocket *socket = color ? color->next : nullptr;
  if (!socket || socket->type != SOCK_VECTOR) {
    return nullptr;
  }
  return static_cast<bNodeSocketValueVector *>(socket->default_value);
}

static void rna_TextureTransform_vector_get(PointerRNA *ptr, float *values)
{
  const auto *vector = rna_texture_transform_value(ptr);
  for (int i = 0; i < 3; i++) {
    values[i] = vector ? vector->value[i] : 0.0f;
  }
}

static void rna_TextureTransform_vector_set(PointerRNA *ptr, const float *values)
{
  bNode *node = ptr->data_as<bNode>();
  auto *vector = rna_texture_transform_value(ptr);
  if (!vector || (node->inputs.first()->next->flag & SOCK_IS_LINKED)) {
    return;
  }
  BKE_ntree_update_tag_socket_property(reinterpret_cast<bNodeTree *>(ptr->owner_id),
                                      node->inputs.first()->next);
  if (node->type_legacy == TEX_NODE_SCALE && (node->custom1 & 1)) {
    if (vector->value[0] == 0.0f && vector->value[1] == 0.0f && vector->value[2] == 0.0f) {
      for (int i = 0; i < 3; i++) {
        if (values[i] != 0.0f) {
          std::fill_n(vector->value, 3, values[i]);
          return;
        }
      }
    }
    for (int i = 0; i < 3; i++) {
      if (vector->value[i] != values[i] && vector->value[i] != 0.0f) {
        const double ratio = double(values[i]) / vector->value[i];
        for (int j = 0; j < 3; j++) {
          vector->value[j] = float(vector->value[j] * ratio);
        }
        return;
      }
    }
  }
  /* A previously zero axis has no defined ratio. Let the user establish it. */
  std::copy_n(values, 3, vector->value);
}

static TexNodeOutput *rna_tex_output_storage(PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  if (node == nullptr || node->storage == nullptr) {
    return nullptr;
  }
  return static_cast<TexNodeOutput *>(node->storage);
}

static void rna_tex_output_effective_size(const TexNodeOutput *storage, int &width, int &height)
{
  width = height = 512;
  if (storage == nullptr) {
    return;
  }
  if (storage->resolution == -1) {
    const int custom_width = storage->custom_width > 0 ? storage->custom_width : 512;
    const int custom_height = storage->custom_height > 0 ? storage->custom_height : 512;
    width = std::clamp(custom_width, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
    height = std::clamp(custom_height, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
    return;
  }
  switch (storage->resolution) {
    case 128:
    case 256:
    case 1024:
    case 2048:
    case 4096:
      width = height = std::clamp(storage->resolution, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
      break;
    default:
      width = height = 512;
      break;
  }
}

static int rna_TexOutput_x_get(PointerRNA *ptr)
{
  int width, height;
  rna_tex_output_effective_size(rna_tex_output_storage(ptr), width, height);
  return width;
}

static void rna_TexOutput_x_set(PointerRNA *ptr, int value)
{
  TexNodeOutput *storage = rna_tex_output_storage(ptr);
  if (storage == nullptr) {
    return;
  }
  int old_width, old_height;
  rna_tex_output_effective_size(storage, old_width, old_height);
  const int new_width = std::clamp(value, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
  int new_height = old_height;
  if (storage->resolution_lock && old_width > 0 && old_height > 0) {
    const int64_t height = (int64_t(new_width) * int64_t(old_height)) / int64_t(old_width);
    new_height = int(std::clamp<int64_t>(height, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX));
  }
  storage->custom_width = new_width;
  storage->custom_height = new_height;
  storage->resolution = -1;
}

static int rna_TexOutput_y_get(PointerRNA *ptr)
{
  int width, height;
  rna_tex_output_effective_size(rna_tex_output_storage(ptr), width, height);
  return height;
}

static void rna_TexOutput_y_set(PointerRNA *ptr, int value)
{
  TexNodeOutput *storage = rna_tex_output_storage(ptr);
  if (storage == nullptr) {
    return;
  }
  int old_width, old_height;
  rna_tex_output_effective_size(storage, old_width, old_height);
  const int new_height = std::clamp(value, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
  int new_width = old_width;
  if (storage->resolution_lock && old_width > 0 && old_height > 0) {
    const int64_t width = (int64_t(new_height) * int64_t(old_width)) / int64_t(old_height);
    new_width = int(std::clamp<int64_t>(width, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX));
  }
  storage->custom_width = new_width;
  storage->custom_height = new_height;
  storage->resolution = -1;
}

static PointerRNA rna_TextureNodeImageOutput_image_get(PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  return RNA_id_pointer_create(node->id);
}

static void rna_TextureNodeImageOutput_image_set(PointerRNA *ptr,
                                                 PointerRNA value,
                                                 ReportList * /*reports*/)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  TexNodeImageOutput *storage = static_cast<TexNodeImageOutput *>(node->storage);
  ID *new_id = static_cast<ID *>(value.data);
  if (node->id == new_id) {
    return;
  }
  if (node->id) {
    id_us_min(node->id);
  }
  if (new_id) {
    id_us_plus(new_id);
  }
  node->id = new_id;
  storage->owns_image = 0;
}

static void rna_TextureNodeImageOutput_width_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  TexNodeImageOutput *storage = static_cast<TexNodeImageOutput *>(node->storage);
  const int new_width = std::clamp(value, 1, 65536);
  if (new_width == storage->width) {
    return;
  }
  if (storage->resolution_lock && storage->width > 0 && storage->height > 0) {
    const int64_t new_height = (int64_t(new_width) * int64_t(storage->height)) /
                               int64_t(storage->width);
    storage->height = int(std::clamp<int64_t>(new_height, 1, 65536));
  }
  storage->width = new_width;
}

static void rna_TextureNodeImageOutput_height_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  TexNodeImageOutput *storage = static_cast<TexNodeImageOutput *>(node->storage);
  const int new_height = std::clamp(value, 1, 65536);
  if (new_height == storage->height) {
    return;
  }
  if (storage->resolution_lock && storage->width > 0 && storage->height > 0) {
    const int64_t new_width = (int64_t(new_height) * int64_t(storage->width)) /
                              int64_t(storage->height);
    storage->width = int(std::clamp<int64_t>(new_width, 1, 65536));
  }
  storage->height = new_height;
}

static Image *rna_TextureNodeImageOutput_bake(
    bNode *node, Main *bmain, bContext *C, ReportList *reports)
{
  if (node == nullptr || node->runtime == nullptr || node->runtime->owner_tree == nullptr) {
    BKE_report(reports, RPT_ERROR, "Image Output node is not in a node tree");
    return nullptr;
  }
  bNodeTree *ntree = node->runtime->owner_tree;
  Scene *scene = CTX_data_scene(C);
  const int cfra = scene ? scene->r.cfra : 1;
  Image *image = nullptr;
  char error[256] = "";
  if (!ntreeTexBakeImageOutput(
          bmain, ntree, node, cfra, &image, error, sizeof(error)))
  {
    BKE_report(reports, RPT_ERROR, error[0] ? error : "Bake failed");
    return nullptr;
  }
  return image;
}

}  // namespace blender

#endif
