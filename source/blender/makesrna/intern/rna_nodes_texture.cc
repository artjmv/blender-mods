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
#include "BKE_node.hh"
#include "BKE_scene.hh"

#include "WM_types.hh"

#include "rna_internal.hh"
#include "rna_nodetree_common.hh"

#ifndef RNA_RUNTIME

namespace blender {

static void def_tex_transform_vector(rna::StructBuilder srna, const bool scale)
{
  auto p1 = srna.add_float_array(scale ? "proportional_scale" : "unit_offset", 3, PROP_XYZ);
  const float limit = scale ? 10.0f : 10000.0f;
  p1.soft_range(-limit, limit).step(1.0f).precision(3);
  p1.funcs("rna_TextureTransform_vector_get", "rna_TextureTransform_vector_set", nullptr);
  p1.label(scale ? "Scale" : "Offset").description("Edit the unlinked vector input");
  p1.animatable(false);
  p1.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_scale(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p2 = srna.add_bool("lock_proportions", PROP_NONE);;
  p2.sdna("custom1", 1);
  p2.label("Lock Proportions").description("Scale all axes by the same ratio when editing");
  p2.animatable(false);
  p2.update(NC_NODE | NA_EDITED, "rna_Node_update");
  def_tex_transform_vector(srna, true);
}

static void def_tex_translate(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem units[] = {
      {0, "COORDINATES", 0, "Coordinates", "Use the original texture coordinate units"},
      {1, "RELATIVE", 0, "Relative", "One unit spans the full image width or height"},
      {2, "PIXELS", 0, "Pixels", "Use the reference width and height for X and Y"},
  };
  auto p3 = srna.add_enum("offset_units", PROP_NONE);;
  p3.sdna("custom1");
  p3.items(units);
  p3.label("Units").description("Interpret X and Y in these units, leaving Z unchanged");
  p3.update(NC_NODE | NA_EDITED, "rna_Node_update");
  auto p4 = srna.add_bool("use_pivot", PROP_NONE);;
  p4.sdna("custom2", 1);
  p4.label("Place Pivot").description("Place the source pivot at Offset relative to the origin");
  p4.update(NC_NODE | NA_EDITED, "rna_Node_update");
  for (int axis = 0; axis < 2; axis++) {
    auto p5 = srna.add_float(axis ? "reference_height" : "reference_width", PROP_NONE);;
    p5.sdna(axis ? "custom4" : "custom3");
    p5.default_value(1024.0f);
    p5.range(1.0f, 65536.0f);
    p5.soft_range(1.0f, 8192.0f).step(100.0f).precision(0);
    p5.label(axis ? "Height" : "Width").description("Reference image size in pixels");
    p5.update(NC_NODE | NA_EDITED, "rna_Node_update");
  }
  def_tex_transform_vector(srna, false);
}

/** Shape generator: pattern and star points live on the node, Tileable flags in #NodeTexBase. */
static void def_tex_shape(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p6 = srna.add_enum("shape", PROP_NONE);;
  p6.sdna("custom1");
  p6.items(shape_items);
  p6.default_value(TEX_SHAPE_CIRCLE);
  p6.label("Shape").description("Pattern generated by the node");
  p6.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p7 = srna.add_int("star_points", PROP_NONE);;
  p7.sdna("custom2");
  p7.default_value(5);
  p7.range(3, 16);
  p7.label("Points").description("Number of outer points for the Star shape");
  p7.update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.sdna_from("NodeTexBase", "storage");

  auto p8 = srna.add_bool("tileable", PROP_NONE);;
  p8.sdna("tile_flags", TEX_TILE_ON);
  p8.default_value(false);
  p8.label("Tileable").description("Repeat seamlessly with a period of two coordinate units");
  p8.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p9 = srna.add_bool("tile_x", PROP_NONE);;
  p9.sdna_negative("tile_flags", TEX_TILE_X_OFF);
  p9.label("Tile X").description("Repeat seamlessly along the X axis");
  p9.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p10 = srna.add_bool("tile_y", PROP_NONE);;
  p10.sdna_negative("tile_flags", TEX_TILE_Y_OFF);
  p10.label("Tile Y").description("Repeat seamlessly along the Y axis");
  p10.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p11 = srna.add_bool("invert", PROP_NONE);;
  p11.sdna("invert", 1);
  p11.label("Invert").description("Swap inside and outside: complement Mask and negate SDF");
  p11.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Random Transform: Tileable flags live in #NodeTexBase (no node-local enum). */
static void def_tex_random_transform(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  /* Node-local option flags live in bNode.custom1 (before switching sdna to storage). */
  auto p12 = srna.add_bool("per_axis_scale", PROP_NONE);;
  p12.sdna("custom1", 1 << 0);
  p12.default_value(false);
  p12.label("Per-Axis Scale").description("Use independent random scale values for the X and Y axes");
  p12.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p13 = srna.add_bool("mirror", PROP_NONE);;
  p13.sdna("custom1", 1 << 1);
  p13.default_value(false);
  p13.label("Mirror").description("Randomly flip each cell around the pivot on the X and Y axes");
  p13.update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.sdna_from("NodeTexBase", "storage");

  auto p14 = srna.add_bool("tileable", PROP_NONE);;
  p14.sdna("tile_flags", TEX_TILE_ON);
  p14.default_value(false);
  p14.label("Tileable").description("Repeat seamlessly with a period of two coordinate units");
  p14.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p15 = srna.add_bool("tile_x", PROP_NONE);;
  p15.sdna_negative("tile_flags", TEX_TILE_X_OFF);
  p15.label("Tile X").description("Repeat seamlessly along the X axis");
  p15.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p16 = srna.add_bool("tile_y", PROP_NONE);;
  p16.sdna_negative("tile_flags", TEX_TILE_Y_OFF);
  p16.label("Tile Y").description("Repeat seamlessly along the Y axis");
  p16.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Polygon generator: side count in custom2, uniform Tiling count in custom1. */
static void def_tex_polygon(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p17 = srna.add_int("sides", PROP_NONE);;
  p17.sdna("custom2");
  p17.default_value(6);
  p17.range(3, 64);
  p17.label("Sides").description("Number of sides of the regular polygon");
  p17.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p18 = srna.add_int("tiling", PROP_NONE);;
  p18.sdna("custom1");
  p18.default_value(1);
  p18.range(1, 64);
  p18.label("Tiling").description("Number of uniform cells along each axis, each with one centered polygon");
  p18.update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.sdna_from("NodeTexBase", "storage");

  auto p19 = srna.add_bool("invert", PROP_NONE);;
  p19.sdna("invert", 1);
  p19.label("Invert").description("Swap inside and outside: complement Mask and negate SDF");
  p19.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal Blend (PBR04): blend_mode in `custom1`; per-input and per-output Normal Format
 * selectors in `custom2` bit 0 (Normal A), bit 1 (Normal B) and bit 2 (Output), 0 OpenGL +Y and
 * 1 DirectX -Y. The bit layout must match `node_texture_normal_blend_math.hh` and the GPU / Cycles
 * adapters. */
static void def_tex_normal_blend(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem blend_modes[] = {
      {0, "WHITEOUT", 0, "Whiteout", "Sum XY detail and multiply Z"},
      {1, "REORIENTED", 0, "Reoriented", "Reoriented Normal Mapping blend"},
      {2, "UDN", 0, "UDN", "Unified Normal Distribution blend"},
      {3, "MIX", 0, "Mix", "Normalized linear interpolation"},
  };
  auto blend_mode = srna.add_enum("blend_mode", PROP_NONE);
  blend_mode.sdna("custom1");
  blend_mode.items(blend_modes);
  blend_mode.label("Blend Mode").description("How the two normal maps are combined");
  blend_mode.update(NC_NODE | NA_EDITED, "rna_Node_update");

  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel points down (-Y) as in DirectX tangent space"},
  };
  auto normal_format_a = srna.add_enum("normal_format_a", PROP_NONE);
  normal_format_a.items(format_items);
  normal_format_a.funcs("rna_TextureNodeNormalBlend_format_a_get",
                        "rna_TextureNodeNormalBlend_format_a_set",
                        nullptr);
  normal_format_a.default_value(0);
  normal_format_a.label("Normal A Format");
  normal_format_a.description("Tangent space convention of the Normal A input");
  normal_format_a.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_b = srna.add_enum("normal_format_b", PROP_NONE);
  normal_format_b.items(format_items);
  normal_format_b.funcs("rna_TextureNodeNormalBlend_format_b_get",
                        "rna_TextureNodeNormalBlend_format_b_set",
                        nullptr);
  normal_format_b.default_value(0);
  normal_format_b.label("Normal B Format");
  normal_format_b.description("Tangent space convention of the Normal B input");
  normal_format_b.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_output = srna.add_enum("normal_format_output", PROP_NONE);
  normal_format_output.items(format_items);
  normal_format_output.funcs("rna_TextureNodeNormalBlend_format_output_get",
                             "rna_TextureNodeNormalBlend_format_output_set",
                             nullptr);
  normal_format_output.default_value(0);
  normal_format_output.label("Output Normal Format");
  normal_format_output.description("Tangent space convention of the Normal output");
  normal_format_output.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal Intensity (PBR06): independent Normal Format selectors for the Normal input and
 * output, stored in custom2 bits 0 and 1 (`0x1`, `0x2`). OpenGL (+Y) is the default. Keep the
 * bit layout in sync with
 * `node_texture_normal_intensity_math.hh` and the GPU / Cycles adapters. */
static void def_tex_normal_intensity(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel points down (-Y) as in DirectX tangent space"},
  };
  auto normal_format_input = srna.add_enum("normal_format_input", PROP_NONE);
  normal_format_input.items(format_items);
  normal_format_input.funcs("rna_TextureNodeNormalIntensity_format_input_get",
                            "rna_TextureNodeNormalIntensity_format_input_set",
                            nullptr);
  normal_format_input.default_value(0);
  normal_format_input.label("Input Normal Format");
  normal_format_input.description("Tangent space convention of the Normal input");
  normal_format_input.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_output = srna.add_enum("normal_format_output", PROP_NONE);
  normal_format_output.items(format_items);
  normal_format_output.funcs("rna_TextureNodeNormalIntensity_format_output_get",
                             "rna_TextureNodeNormalIntensity_format_output_set",
                             nullptr);
  normal_format_output.default_value(0);
  normal_format_output.label("Output Normal Format");
  normal_format_output.description("Tangent space convention of the Normal output");
  normal_format_output.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal Format Convert (PBR08): independent Source and Target Normal Format selectors stored
 * in `custom2` bits 0 and 1 (`0x1`, `0x2`). OpenGL (+Y) is the default. Keep the bit layout in
 * sync with `node_texture_normal_format_convert_math.hh` and the GPU / Cycles adapters. */
static void def_tex_normal_format_convert(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel points down (-Y) as in DirectX tangent space"},
  };
  auto normal_format_source = srna.add_enum("normal_format_source", PROP_NONE);
  normal_format_source.items(format_items);
  normal_format_source.funcs("rna_TextureNodeNormalFormatConvert_source_get",
                             "rna_TextureNodeNormalFormatConvert_source_set",
                             nullptr);
  normal_format_source.default_value(0);
  normal_format_source.label("Source");
  normal_format_source.description("Tangent space convention of the input normal map");
  normal_format_source.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_target = srna.add_enum("normal_format_target", PROP_NONE);
  normal_format_target.items(format_items);
  normal_format_target.funcs("rna_TextureNodeNormalFormatConvert_target_get",
                             "rna_TextureNodeNormalFormatConvert_target_set",
                             nullptr);
  normal_format_target.default_value(0);
  normal_format_target.label("Target");
  normal_format_target.description("Tangent space convention of the output normal map");
  normal_format_target.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal Combine (PBR05): Strength socket and per-input/per-output Normal Format selectors in
 * `custom2` bit 0 (Normal A), bit 1 (Normal B) and bit 2 (Output), 0 OpenGL +Y and 1 DirectX
 * -Y. The bit layout must match `node_texture_normal_combine_math.hh` and the GPU / Cycles
 * adapters. */
static void def_tex_normal_combine(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel points down (-Y) as in DirectX tangent space"},
  };
  auto normal_format_a = srna.add_enum("normal_format_a", PROP_NONE);
  normal_format_a.items(format_items);
  normal_format_a.funcs("rna_TextureNodeNormalCombine_format_a_get",
                        "rna_TextureNodeNormalCombine_format_a_set",
                        nullptr);
  normal_format_a.default_value(0);
  normal_format_a.label("Normal A Format");
  normal_format_a.description("Tangent space convention of the Normal A input");
  normal_format_a.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_b = srna.add_enum("normal_format_b", PROP_NONE);
  normal_format_b.items(format_items);
  normal_format_b.funcs("rna_TextureNodeNormalCombine_format_b_get",
                        "rna_TextureNodeNormalCombine_format_b_set",
                        nullptr);
  normal_format_b.default_value(0);
  normal_format_b.label("Normal B Format");
  normal_format_b.description("Tangent space convention of the Normal B input");
  normal_format_b.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normal_format_output = srna.add_enum("normal_format_output", PROP_NONE);
  normal_format_output.items(format_items);
  normal_format_output.funcs("rna_TextureNodeNormalCombine_format_output_get",
                             "rna_TextureNodeNormalCombine_format_output_set",
                             nullptr);
  normal_format_output.default_value(0);
  normal_format_output.label("Output Normal Format");
  normal_format_output.description("Tangent space convention of the Normal output");
  normal_format_output.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Internal hidden validation node for the GPU multipass neighbor pipeline. */
static void def_tex_gpu_test(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p21 = srna.add_bool("tileable", PROP_NONE);;
  p21.sdna("custom1", 1);
  p21.default_value(false);
  p21.label("Tileable").description("Wrap neighbor reads periodically across the tile");
  p21.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Blur filter: kernel type in custom1 (`eTex_BlurFilter`), Separable toggle in custom2
 * bit 1 and Tileable in custom2 bit 0. Labels and default match the compositor Blur node. */
static void def_tex_blur(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem filter_items[] = {
      {TEX_BLUR_BOX, "BOX", 0, "Flat", "Uniform box filter"},
      {TEX_BLUR_TENT, "TENT", 0, "Tent", "Triangle (linear) filter"},
      {TEX_BLUR_QUAD, "QUAD", 0, "Quadratic", "Quadratic B-spline filter"},
      {TEX_BLUR_CUBIC, "CUBIC", 0, "Cubic", "Cubic B-spline filter"},
      {TEX_BLUR_GAUSS, "GAUSSIAN", 0, "Gaussian", "Gaussian filter"},
      {TEX_BLUR_FAST_GAUSS,
       "FAST_GAUSSIAN",
       0,
       "Fast Gaussian",
       "Fast Gaussian filter (evaluated as an exact Gaussian in the texture node)"},
      {TEX_BLUR_CATROM, "CATROM", 0, "Catrom", "Catmull-Rom cubic filter"},
      {TEX_BLUR_MITCH, "MITCH", 0, "Mitch", "Mitchell-Netravali cubic filter"},
  };
  auto p22 = srna.add_enum("filter_type", PROP_NONE);;
  p22.sdna("custom1");
  p22.items(filter_items);
  p22.default_value(TEX_BLUR_FAST_GAUSS);
  p22.label("Type").description("Filter kernel used to weight the neighbor samples");
  p22.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p24 = srna.add_bool("separable", PROP_NONE);;
  p24.sdna("custom2", TEX_BLUR_SEPARABLE_ON);
  p24.default_value(true);
  p24.label("Separable").description("Evaluate the kernel as a separable product of two 1D convolutions");
  p24.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p23 = srna.add_bool("tileable", PROP_NONE);;
  p23.sdna("custom2", TEX_TILE_ON);
  p23.default_value(false);
  p23.label("Tileable").description("Wrap the blur across the tile boundaries instead of clamping to them");
  p23.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Bilateral Blur keeps the historical seven-kernel enum (no Fast Gaussian, no Separable). */
static void def_tex_bilateral_blur(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem filter_items[] = {
      {TEX_BLUR_BOX, "BOX", 0, "Box", "Uniform box filter"},
      {TEX_BLUR_TENT, "TENT", 0, "Tent", "Triangle (linear) filter"},
      {TEX_BLUR_QUAD, "QUAD", 0, "Quadratic", "Quadratic B-spline filter"},
      {TEX_BLUR_CUBIC, "CUBIC", 0, "Cubic", "Cubic B-spline filter"},
      {TEX_BLUR_CATROM, "CATROM", 0, "Catrom", "Catmull-Rom cubic filter"},
      {TEX_BLUR_GAUSS, "GAUSSIAN", 0, "Gaussian", "Gaussian filter"},
      {TEX_BLUR_MITCH, "MITCH", 0, "Mitchell", "Mitchell-Netravali cubic filter"},
  };
  auto p22 = srna.add_enum("filter_type", PROP_NONE);;
  p22.sdna("custom1");
  p22.items(filter_items);
  p22.default_value(TEX_BLUR_GAUSS);
  p22.label("Type").description("Filter kernel used to weight the neighbor samples");
  p22.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p23 = srna.add_bool("tileable", PROP_NONE);;
  p23.sdna("custom2", TEX_TILE_ON);
  p23.default_value(false);
  p23.label("Tileable").description("Wrap the blur across the tile boundaries instead of clamping to them");
  p23.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Filter (COM04): 3x3 kernel type in custom1 (`eTex_FilterType`), Tileable flag in custom2
 * bit 0. The enum ids match `CMPNodeFilterMethod` (`CMP_NODE_FILTER_*`) of the compositor. */
static void def_tex_filter(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };
  auto p24 = srna.add_enum("filter_type", PROP_NONE);;
  p24.sdna("custom1");
  p24.items(filter_items);
  p24.default_value(TEX_FILTER_SOFT);
  p24.label("Type").description("Filter kernel applied to the 3x3 neighborhood");
  p24.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p25 = srna.add_bool("tileable", PROP_NONE);;
  p25.sdna("custom2", TEX_TILE_ON);
  p25.default_value(false);
  p25.label("Tileable").description("Wrap neighbor reads across the tile boundaries instead of clamping");
  p25.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Warp (WRP01): Color/Height/Intensity sockets and Tileable flag in custom2 bit 0. */
static void def_tex_warp(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p26 = srna.add_bool("tileable", PROP_NONE);;
  p26.sdna("custom2", TEX_TILE_ON);
  p26.default_value(false);
  p26.label("Tileable").description("Wrap height taps and the displaced sample across the tile boundaries instead of clamping");
  p26.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Directional Warp (WRP02): Color/Displacement/Intensity/Angle sockets and Tileable flag in
 * custom2 bit 0. */
static void def_tex_directional_warp(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p27 = srna.add_bool("tileable", PROP_NONE);;
  p27.sdna("custom2", TEX_TILE_ON);
  p27.default_value(false);
  p27.label("Tileable").description("Wrap the displaced sample across the tile boundaries instead of clamping");
  p27.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Multi Directional Warp (WRP03): Color/Displacement/Intensity/Angle sockets, combination mode
 * in `custom1` (#eTex_MultiDirectionalWarpCombine), direction count packed in `custom2` bits
 * [4..11] and Tileable flag in `custom2` bit 0. The bit layout must match
 * `node_texture_multi_directional_warp_math.hh` and the GPU code generator. */
static void def_tex_multi_directional_warp(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p28 = srna.add_enum("combine", PROP_NONE);;
  p28.sdna("custom1");
  p28.items(combine_items);
  p28.default_value(TEX_MDW_COMBINE_AVERAGE);
  p28.label("Combine").description("Channel-wise combination of the directional samples");
  p28.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p29 = srna.add_int("directions", PROP_NONE);;
  p29.funcs("rna_TextureNodeMultiDirectionalWarp_directions_get", "rna_TextureNodeMultiDirectionalWarp_directions_set", nullptr);
  p29.range(1, 16);
  p29.default_value(4);
  p29.label("Directions").description("Number of equally spaced directional samples around the base Angle");
  p29.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p30 = srna.add_bool("tileable", PROP_NONE);;
  p30.sdna("custom2", TEX_TILE_ON);
  p30.default_value(false);
  p30.label("Tileable").description("Wrap the displaced samples across the tile boundaries instead of clamping");
  p30.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Distance Transform (DST01): Mask/Threshold sockets, units in `custom1` low bits
 * (#eTex_DistanceTransformUnits), Tileable flag in `custom2` bit 0 (#TEX_TILE_ON) and Signed
 * flag in `custom2` bit 1 (#TEX_DT_SIGNED). The bit layout must match
 * `node_texture_distance_transform_math.hh` and the GPU code generator. */
static void def_tex_texture_resolution(BlenderRNA * /*brna*/, rna::StructBuilder /*srna*/)
{
  /* No properties: outputs the evaluation grid resolution and UV pixel size. */
}

static void def_tex_distance_transform(BlenderRNA * /*brna*/, rna::StructBuilder srna)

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
  };

  auto p31 = srna.add_enum("units", PROP_NONE);;
  p31.items(units_items);
  p31.funcs("rna_TextureNodeDistanceTransform_units_get", "rna_TextureNodeDistanceTransform_units_set", nullptr);
  p31.default_value(TEX_DT_UNITS_PIXELS);
  p31.label("Units").description("Output distance units");
  p31.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p32 = srna.add_bool("tileable", PROP_NONE);;
  p32.sdna("custom2", TEX_TILE_ON);
  p32.default_value(false);
  p32.label("Tileable").description("Wrap the distance transform across the tile boundaries");
  p32.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p33 = srna.add_bool("signed", PROP_NONE);
  p33.sdna("custom2", TEX_DT_SIGNED);
  p33.default_value(false);
  p33.label("Signed").description(
      "Negative inside the mask and positive outside, using the distance to the nearest pixel "
      "of the opposite class");
  p33.update(NC_NODE | NA_EDITED, "rna_Node_update");
  auto p34 = srna.add_bool("different_value", PROP_NONE);
  p34.sdna("custom2", TEX_DT_DIFFERENT);
  p34.default_value(false);
  p34.label("Different Value");
  p34.description("Distance to the closest pixel whose value differs from the center pixel by more than Threshold");
  p34.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Auto Levels (MSK04): Color socket, method in `custom1` bit 0 (#eTex_AutoLevelsMethod) and
 * Clamp Output flag in `custom2` bit 0. The bit layout matches
 * `node_texture_auto_levels_math.hh` and the GPU code generator. */
static void def_tex_auto_levels(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p33 = srna.add_enum("method", PROP_NONE);;
  p33.items(method_items);
  p33.funcs("rna_TextureNodeAutoLevels_method_get", "rna_TextureNodeAutoLevels_method_set", nullptr);
  p33.default_value(TEX_AUTO_LEVELS_LUMINANCE);
  p33.label("Method").description("How the global normalization range is computed");
  p33.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p34 = srna.add_bool("clamp_output", PROP_NONE);;
  p34.sdna("custom2", 1);
  p34.default_value(false);
  p34.label("Clamp Output").description("Clamp the normalized RGB values to the 0..1 range");
  p34.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Edge Detect uses custom1 for inversion and custom2 for periodic sampling. */
static void def_tex_edge_detect(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p43 = srna.add_bool("tileable", PROP_NONE);;
  p43.sdna("custom2", TEX_TILE_ON);
  p43.default_value(true);
  p43.label("Tileable").description("Wrap samples across tile boundaries");
  p43.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p44 = srna.add_bool("invert", PROP_NONE);;
  p44.sdna("custom1", 1);
  p44.label("Invert").description("Swap black and white in the edge mask");
  p44.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_dirt(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p45 = srna.add_bool("tileable", PROP_NONE);;
  p45.sdna("custom2", TEX_TILE_ON);
  p45.default_value(false);
  p45.label("Tileable").description("Wrap AO, cavity and noise taps across the tile boundaries");
  p45.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Curvature (AGE01): algorithm in `custom1` (0 Smooth, 1 Sobel) and Tileable in `custom2`
 * bit 0 (TEX_TILE_ON). The bit layout must match `node_texture_curvature_math.hh` and the GPU
 * code generator. */
static void def_tex_curvature(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem algorithm_items[] = {
      {0,
       "SMOOTH",
       0,
       "Smooth",
       "Height Laplacian integrated over a disc of Radius with Quality samples per axis"},
      {1,
       "SOBEL",
       0,
       "Sobel",
       "Sobel divergence of tangent normals derived from the height with the Scharr operator"},
  };
  auto algorithm = srna.add_enum("algorithm", PROP_NONE);
  algorithm.sdna("custom1");
  algorithm.items(algorithm_items);
  algorithm.default_value(0);
  algorithm.label("Algorithm");
  algorithm.description("Curvature algorithm used to derive the output from the height field");
  algorithm.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p46 = srna.add_bool("tileable", PROP_NONE);;
  p46.sdna("custom2", TEX_TILE_ON);
  p46.default_value(false);
  p46.label("Tileable").description("Wrap curvature taps across the tile boundaries");
  p46.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal to Curvature (AGE01): Normal/Intensity sockets; Normal Format in `custom1` bit 0
 * (0 OpenGL +Y, 1 DirectX -Y), algorithm in `custom1` bits 1..2 (0 Smooth, 1 Sobel), Tileable
 * in `custom2` bit 0 (TEX_TILE_ON). The bit layout must match
 * `node_texture_normal_to_curvature_math.hh` and the GPU code generator. */
static void def_tex_normal_to_curvature(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem algorithm_items[] = {
      {0,
       "SMOOTH",
       0,
       "Smooth",
       "Central-difference divergence of the normalized tangent normal XY components"},
      {1,
       "SOBEL",
       0,
       "Sobel",
       "3x3 Sobel divergence of the normalized tangent normal XY components"},
  };
  auto algorithm = srna.add_enum("algorithm", PROP_NONE);
  algorithm.funcs("rna_TextureNodeNormalToCurvature_algorithm_get",
                  "rna_TextureNodeNormalToCurvature_algorithm_set",
                  nullptr);
  algorithm.items(algorithm_items);
  algorithm.default_value(0);
  algorithm.label("Algorithm");
  algorithm.description("Normal divergence operator used to derive the curvature");
  algorithm.update(NC_NODE | NA_EDITED, "rna_Node_update");

  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel points down (-Y) as in DirectX tangent space"},
  };
  auto normal_format = srna.add_enum("normal_format", PROP_NONE);
  normal_format.funcs("rna_TextureNodeNormalToCurvature_normal_format_get",
                      "rna_TextureNodeNormalToCurvature_normal_format_set",
                      nullptr);
  normal_format.items(format_items);
  normal_format.default_value(0);
  normal_format.label("Normal Format");
  normal_format.description("Tangent space convention of the encoded green channel");
  normal_format.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto tileable = srna.add_bool("tileable", PROP_NONE);
  tileable.sdna("custom2", TEX_TILE_ON);
  tileable.default_value(false);
  tileable.label("Tileable");
  tileable.description("Wrap normal taps across the tile boundaries");
  tileable.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill (REG01): Mask/Threshold sockets, connectivity in `custom1` low bit
 * (#eTex_FloodFillConnectivity) and Tileable flag in `custom2` bit 0. The bit layout must match
 * `node_texture_flood_fill_math.hh` and the GPU code generator. */
static void def_tex_flood_fill(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p46 = srna.add_enum("connectivity", PROP_NONE);;
  p46.items(connectivity_items);
  p46.funcs("rna_TextureNodeFloodFill_connectivity_get", "rna_TextureNodeFloodFill_connectivity_set", nullptr);
  p46.default_value(TEX_FF_CONNECTIVITY_4);
  p46.label("Connectivity").description("Neighbourhood used to connect region pixels");
  p46.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p47 = srna.add_bool("tileable", PROP_NONE);;
  p47.sdna("custom2", TEX_TILE_ON);
  p47.default_value(false);
  p47.label("Tileable").description("Wrap the flood fill across the tile boundaries");
  p47.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Height to Normal (PBR02): Height/Intensity/Spatial Scale sockets, Normal Format in
 * `custom1` bit 0 (0 OpenGL +Y, 1 DirectX -Y), Tileable in `custom2` bit 0 (TEX_TILE_ON) and
 * Alpha Channel Content in `custom2` bit 1 (0 Fill Alpha With Input, 1 Force Alpha to 1). The bit
 * layout must match `node_texture_height_to_normal_math.hh` and the GPU code generator. */
static void def_tex_height_to_normal(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel is inverted (-Y) as in DirectX tangent space"},
  };
  auto normal_format = srna.add_enum("normal_format", PROP_NONE);
  normal_format.sdna("custom1");
  normal_format.items(format_items);
  normal_format.default_value(0);
  normal_format.label("Normal Format");
  normal_format.description("Tangent space convention of the encoded green channel");
  normal_format.update(NC_NODE | NA_EDITED, "rna_Node_update");

  static const EnumPropertyItem alpha_items[] = {
      {0,
       "INPUT",
       0,
       "Fill Alpha With Input",
       "Copy the sampled height input alpha into the normal map alpha channel"},
      {2,
       "FORCE_ONE",
       0,
       "Force Alpha to 1",
       "Write 1 into the normal map alpha channel regardless of the input alpha"},
  };
  auto alpha_mode = srna.add_enum("alpha_mode", PROP_NONE);
  alpha_mode.items(alpha_items);
  alpha_mode.funcs("rna_TextureNodeHeightToNormal_alpha_get",
                   "rna_TextureNodeHeightToNormal_alpha_set",
                   nullptr);
  alpha_mode.default_value(0);
  alpha_mode.label("Alpha Channel Content");
  alpha_mode.description("Content written to the alpha channel of the normal map");
  alpha_mode.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto tileable = srna.add_bool("tileable", PROP_NONE);
  tileable.sdna("custom2", TEX_TILE_ON);
  tileable.default_value(false);
  tileable.label("Tileable");
  tileable.description("Wrap height samples across the tile boundaries");
  tileable.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal to Height (PBR07): Normal format in `custom1` bit 0 (0 OpenGL +Y, 1 DirectX -Y),
 * Tileable in `custom2` bit 0 (TEX_TILE_ON), Normalize in `custom2` bit 1. The bit layout must
 * match `node_texture_normal_to_height_math.hh` and the GPU code generator. */
static void def_tex_normal_to_height(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL (+Y)", "Green channel points up (+Y) as in OpenGL tangent space"},
      {1,
       "DIRECTX",
       0,
       "DirectX (-Y)",
       "Green channel is inverted (-Y) as in DirectX tangent space"},
  };
  auto normal_format = srna.add_enum("normal_format", PROP_NONE);
  normal_format.sdna("custom1");
  normal_format.items(format_items);
  normal_format.default_value(0);
  normal_format.label("Normal Format");
  normal_format.description("Tangent space convention of the input green channel");
  normal_format.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto tileable = srna.add_bool("tileable", PROP_NONE);
  tileable.sdna("custom2", TEX_TILE_ON);
  tileable.default_value(false);
  tileable.label("Tileable");
  tileable.description("Integrate the normal field periodically across the tile boundaries");
  tileable.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto normalize = srna.add_bool("normalize", PROP_NONE);
  normalize.funcs("rna_TextureNodeNormalToHeight_normalize_get",
                  "rna_TextureNodeNormalToHeight_normalize_set");
  normalize.default_value(true);
  normalize.label("Normalize");
  normalize.description("Rescale the balanced height field so its extrema fit [-0.5, 0.5]");
  normalize.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Value to AO (PBR03): Value/Radius/Strength/Bias sockets and quality, depth, sampling and
 * world-unit properties. The bit layout must match `node_texture_value_to_ao_math.hh` and the
 * GPU code generator: `custom1` bits 0..2 Quality index; `custom2` bit 0 Tileable, bit 1 Non
 * Square, bit 2 Use World Units; `custom3` Depth. */
static void def_tex_value_to_ao(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem quality_items[] = {
      {0, "SAMPLES_4", 0, "4 Samples", "Four horizon directions per pixel"},
      {1, "SAMPLES_8", 0, "8 Samples", "Eight horizon directions per pixel"},
      {2, "SAMPLES_16", 0, "16 Samples", "Sixteen horizon directions per pixel"},
      {3, "SAMPLES_32", 0, "32 Samples", "Thirty-two horizon directions per pixel"},
      {4, "SAMPLES_64", 0, "64 Samples", "Sixty-four horizon directions per pixel"},
      {5, "SAMPLES_128", 0, "128 Samples", "One hundred twenty-eight horizon directions per pixel"},
  };
  auto quality = srna.add_enum("quality", PROP_NONE);
  quality.items(quality_items);
  quality.funcs("rna_TextureNodeValueToAO_quality_get",
                "rna_TextureNodeValueToAO_quality_set",
                nullptr);
  quality.default_value(2);
  quality.label("Quality");
  quality.description("Number of horizon directions sampled around each pixel");
  quality.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto depth = srna.add_float("depth", PROP_NONE);
  depth.sdna("custom3");
  depth.default_value(0.3f);
  depth.range(0.0001f, 10.0f);
  depth.soft_range(0.001f, 2.0f).step(0.01f).precision(4);
  depth.label("Depth");
  depth.description(
      "Vertical extent of a full Value unit in domain units (meters with Use World Units)");
  depth.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto non_square = srna.add_bool("non_square", PROP_NONE);
  non_square.sdna("custom2", 2);
  non_square.default_value(true);
  non_square.label("Non Square");
  non_square.description(
      "Sample a pixel-isotropic disc on non-square images instead of a UV rectangle");
  non_square.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto use_world_units = srna.add_bool("use_world_units", PROP_NONE);
  use_world_units.sdna("custom2", 8);
  use_world_units.default_value(false);
  use_world_units.label("Use World Units");
  use_world_units.description(
      "Interpret Radius and Depth in meters on a 1 m wide physical domain");
  use_world_units.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto tileable = srna.add_bool("tileable", PROP_NONE);
  tileable.sdna("custom2", TEX_TILE_ON);
  tileable.default_value(false);
  tileable.label("Tileable");
  tileable.description("Wrap horizon taps across the tile boundaries");
  tileable.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Normal to AO (PBR10): Normal/Radius/Strength/Bias sockets and quality, normal format,
 * sampling and tileable properties. The bit layout must match
 * `node_texture_normal_to_ao_math.hh` and the GPU code generator:
 * `custom1` bit 0 Normal Format, bits 1..3 Quality index; `custom2` bit 0 Tileable, bit 1 Non
 * Square. */
static void def_tex_normal_to_ao(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem quality_items[] = {
      {0, "SAMPLES_4", 0, "4 Samples", "Four horizon directions per pixel"},
      {1, "SAMPLES_8", 0, "8 Samples", "Eight horizon directions per pixel"},
      {2, "SAMPLES_16", 0, "16 Samples", "Sixteen horizon directions per pixel"},
      {3, "SAMPLES_32", 0, "32 Samples", "Thirty-two horizon directions per pixel"},
      {4, "SAMPLES_64", 0, "64 Samples", "Sixty-four horizon directions per pixel"},
      {5, "SAMPLES_128", 0, "128 Samples", "One hundred twenty-eight horizon directions per pixel"},
  };
  auto quality = srna.add_enum("quality", PROP_NONE);
  quality.items(quality_items);
  quality.funcs("rna_TextureNodeNormalToAO_quality_get",
                "rna_TextureNodeNormalToAO_quality_set",
                nullptr);
  quality.default_value(2);
  quality.label("Quality");
  quality.description("Number of horizon directions sampled around each pixel");
  quality.update(NC_NODE | NA_EDITED, "rna_Node_update");

  static const EnumPropertyItem format_items[] = {
      {0, "OPENGL", 0, "OpenGL", "Tangent space with +Y up (OpenGL convention)"},
      {1, "DIRECTX", 0, "DirectX", "Tangent space with -Y up (DirectX convention)"},
  };
  auto normal_format = srna.add_enum("normal_format", PROP_NONE);
  normal_format.items(format_items);
  normal_format.funcs("rna_TextureNodeNormalToAO_normal_format_get",
                      "rna_TextureNodeNormalToAO_normal_format_set",
                      nullptr);
  normal_format.default_value(0);
  normal_format.label("Normal Format");
  normal_format.description("Tangent space convention of the Normal input");
  normal_format.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto non_square = srna.add_bool("non_square", PROP_NONE);
  non_square.sdna("custom2", 2);
  non_square.default_value(true);
  non_square.label("Non Square");
  non_square.description(
      "Sample a pixel-isotropic disc on non-square images instead of a UV rectangle");
  non_square.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto tileable = srna.add_bool("tileable", PROP_NONE);
  tileable.sdna("custom2", TEX_TILE_ON);
  tileable.default_value(false);
  tileable.label("Tileable");
  tileable.description("Wrap horizon taps across the tile boundaries");
  tileable.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill to Random Color (REG02): Mask/Threshold/Seed/Background sockets, connectivity in
 * `custom1` low bit (#eTex_FloodFillConnectivity) and Tileable flag in `custom2` bit 0. The bit
 * layout must match `node_texture_flood_fill_math.hh` and the GPU code generator. */
static void def_tex_flood_fill_random_color(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p48 = srna.add_enum("connectivity", PROP_NONE);;
  p48.items(connectivity_items);
  p48.funcs("rna_TextureNodeFloodFill_connectivity_get", "rna_TextureNodeFloodFill_connectivity_set", nullptr);
  p48.default_value(TEX_FF_CONNECTIVITY_4);
  p48.label("Connectivity").description("Neighbourhood used to connect region pixels");
  p48.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p49 = srna.add_bool("tileable", PROP_NONE);;
  p49.sdna("custom2", TEX_TILE_ON);
  p49.default_value(false);
  p49.label("Tileable").description("Wrap the flood fill across the tile boundaries");
  p49.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Flood Fill to Gradient (REG03): reuses the REG01 connectivity enum (`custom1` bit 0),
 * Invert in `custom1` bit 1 and Tileable in `custom2` bit 0. */
static void def_tex_flood_fill_gradient(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p50 = srna.add_enum("connectivity", PROP_NONE);;
  p50.items(connectivity_items);
  p50.funcs("rna_TextureNodeFloodFill_connectivity_get", "rna_TextureNodeFloodFill_connectivity_set", nullptr);
  p50.default_value(TEX_FF_CONNECTIVITY_4);
  p50.label("Connectivity").description("Neighbourhood used to connect region pixels");
  p50.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p51 = srna.add_bool("tileable", PROP_NONE);;
  p51.sdna("custom2", TEX_TILE_ON);
  p51.default_value(false);
  p51.label("Tileable").description("Wrap the flood fill across the tile boundaries");
  p51.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p52 = srna.add_bool("invert", PROP_NONE);;
  p52.funcs("rna_TextureNodeFloodFillGradient_invert_get", "rna_TextureNodeFloodFillGradient_invert_set");
  p52.default_value(false);
  p52.label("Invert").description("Invert the normalized gradient inside each region");
  p52.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Slope Blur (WRP04): Color/Slope/Intensity sockets, combination mode in `custom1`
 * (#eTex_SlopeBlurCombine), sample count packed in `custom2` bits [4..11] and Tileable flag in
 * `custom2` bit 0. The bit layout must match `node_texture_slope_blur_math.hh` and the GPU code
 * generator. */
static void def_tex_slope_blur(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem combine_items[] = {
      {TEX_SB_COMBINE_AVERAGE,
       "AVERAGE",
       0,
       "Average",
       "Gaussian-weighted mean of the one-sided samples (identity when Samples is 1)"},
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
  };

  auto p53 = srna.add_enum("combine", PROP_NONE);;
  p53.sdna("custom1");
  p53.items(combine_items);
  p53.default_value(TEX_SB_COMBINE_AVERAGE);
  p53.label("Combine").description("Channel-wise combination of the iterative samples");
  p53.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p54 = srna.add_int("samples", PROP_NONE);;
  p54.funcs("rna_TextureNodeSlopeBlur_samples_get", "rna_TextureNodeSlopeBlur_samples_set", nullptr);
  p54.range(1, 64);
  p54.default_value(8);
  p54.label("Samples").description(
      "Number of one-sided samples taken along the slope gradient, weighted by a Gaussian "
      "falloff");
  p54.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p55 = srna.add_bool("tileable", PROP_NONE);;
  p55.sdna("custom2", TEX_TILE_ON);
  p55.default_value(false);
  p55.label("Tileable").description("Wrap the slope taps and displaced samples across the tile boundaries instead of clamping");
  p55.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Dilate/Erode filter: method (low 3 bits) and falloff curve (bits 4..7) packed in `custom1`
 * (`eTex_DilateErodeMethod`, `eTex_DilateFalloff`), and Tileable flag in custom2 bit 0. The bit
 * layout must match `node_texture_dilate_erode_math.hh` and the GPU code generator. */
static void def_tex_dilate_erode(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };
  auto p56 = srna.add_enum("method", PROP_NONE);;
  p56.items(method_items);
  p56.funcs("rna_TextureNodeDilateErode_method_get", "rna_TextureNodeDilateErode_method_set", nullptr);
  p56.default_value(TEX_DILATE_STEP);
  p56.label("Method").description("Morphological operator used to dilate or erode");
  p56.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p57 = srna.add_enum("falloff", PROP_NONE);;
  p57.items(falloff_items);
  p57.funcs("rna_TextureNodeDilateErode_falloff_get", "rna_TextureNodeDilateErode_falloff_set", nullptr);
  p57.default_value(TEX_DILATE_FALLOFF_SMOOTH);
  p57.label("Falloff").description("Falloff curve of the Feather method");
  p57.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p58 = srna.add_bool("tileable", PROP_NONE);;
  p58.sdna("custom2", TEX_TILE_ON);
  p58.default_value(false);
  p58.label("Tileable").description("Wrap the morphological window across the tile boundaries");
  p58.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_levels(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p59 = srna.add_bool("clamp_output", PROP_NONE);;
  p59.sdna("custom1", 1);
  p59.default_value(true);
  p59.label("Clamp").description("Clamp the normalized input to the 0-1 range before gamma and "
                           "output remapping");
  p59.animatable(false);
  p59.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_scatter(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  auto p60 = srna.add_int("pattern_inputs", PROP_NONE);;
  p60.funcs("rna_TextureNodeDistributor_pattern_inputs_get", "rna_TextureNodeDistributor_pattern_inputs_set", nullptr);
  p60.range(1, 16);
  p60.default_value(1);
  p60.label("Patterns").description("Number of connected Pattern inputs shared by the stamps (1..16)");
  p60.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p61 = srna.add_bool("use_normal", PROP_NONE);;
  p61.sdna("custom1", 1);
  p61.label("Normal").description("Enable per-pattern normal maps and output");
  p61.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p62 = srna.add_bool("use_height", PROP_NONE);;
  p62.sdna("custom1", 2);
  p62.label("Height").description("Enable per-pattern height maps and output");
  p62.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p63 = srna.add_bool("tileable", PROP_NONE);;
  p63.sdna("custom2", TEX_TILE_ON);
  p63.default_value(false);
  p63.label("Tileable").description("Repeat the candidate centers, the random stream and the pattern/mask sampling seamlessly "
      "with a period of two coordinate units");
  p63.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Pattern generator: pattern selector stored in custom1, curated Shape motif in custom2, and all
 * other settings are sockets. */
static void def_tex_pattern(BlenderRNA * /*brna*/, rna::StructBuilder srna)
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
  };

  auto p64 = srna.add_enum("pattern", PROP_NONE);;
  p64.sdna("custom1");
  p64.items(pattern_items);
  p64.default_value(TEX_PATTERN_CHECKER);
  p64.label("Pattern").description("Tiling pattern generated by the node");
  p64.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p65 = srna.add_enum("motif", PROP_NONE);;
  p65.sdna("custom2");
  p65.items(motif_items);
  p65.default_value(TEX_PATTERN_MOTIF_STAR);
  p65.label("Motif").description("Curated Shape figure reused by the Motif pattern family");
  p65.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Pattern Maker generator: cell layout mode in custom1; the sampled texture, cell settings and
 * background color are sockets. */
static void def_tex_pattern_maker(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem mode_items[] = {
      {TEX_PATTERN_MAKER_NONE, "NONE", 0, "Grid", "Plain rectangular cell grid"},
      {TEX_PATTERN_MAKER_MIRROR_X,
       "MIRROR_X",
       0,
       "Mirror X",
       "Alternate the horizontal direction on every column"},
      {TEX_PATTERN_MAKER_MIRROR_Y,
       "MIRROR_Y",
       0,
       "Mirror Y",
       "Alternate the vertical direction on every row"},
      {TEX_PATTERN_MAKER_CHECKER_MIRROR,
       "CHECKER_MIRROR",
       0,
       "Checker Mirror",
       "Flip both axes on alternating checker cells"},
      {TEX_PATTERN_MAKER_CHECKER_SWAP,
       "CHECKER_SWAP",
       0,
       "Checker Swap",
       "Show the Background color on alternating checker cells"},
  };

  auto p66 = srna.add_enum("mode", PROP_NONE);
  p66.sdna("custom1");
  p66.items(mode_items);
  p66.default_value(TEX_PATTERN_MAKER_NONE);
  p66.label("Mode").description("Cell layout applied to the sampled texture");
  p66.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_value_scan(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_bool("invert_position", PROP_NONE)
      .sdna("custom1", 1)
      .default_value(false)
      .label("Invert Position")
      .description("Mirror the Position value (0.9 behaves like 0.1)")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}


static void def_texture(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("texture")
      .sdna("id")
      .struct_type("Texture")
      .editable()
      .overridable_library()
      .label("Texture")
      .update(NC_NODE | NA_EDITED, "rna_Node_update_relations");

  srna.add_int("node_output")
      .sdna("custom1")
      .label("Node Output")
      .description("For node-based textures, which output node to use")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_combsep_color(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{

  auto p69 = srna.add_enum("mode", PROP_NONE);;
  p69.sdna("custom1");
  p69.items(rna_enum_node_combsep_color_items);
  p69.label("Mode").description("Mode of color processing");
  p69.update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_texture_channel(rna::StructBuilder srna, const bool parameter)
{
  static const EnumPropertyItem channels[] = {
      {0, "COLOR", 0, "Color", "RGBA color"},
      {1, "FLOAT", 0, "Float", "Scalar value"},
      {2, "VECTOR", 0, "Vector", "Three components"},
  };
  auto p70 = srna.add_enum("socket_type", PROP_NONE);;
  p70.sdna("custom2");
  p70.items(channels);
  p70.label("Type").description("Socket published in the Shader Editor");
  p70.animatable(false);
  p70.update(NC_NODE | NA_EDITED, "rna_Node_update");

  if (parameter) {
    auto p71 = srna.add_float("min_value", PROP_NONE);;
    p71.sdna("custom3");
    p71.label("Min").description("Minimum when Min is less than Max");
    p71.update(NC_NODE | NA_EDITED, "rna_Node_update");
    auto p72 = srna.add_float("max_value", PROP_NONE);;
    p72.sdna("custom4");
    p72.label("Max").description("Maximum when Min is less than Max");
    p72.update(NC_NODE | NA_EDITED, "rna_Node_update");

    auto p73 = srna.add_string("parameter_name", PROP_NONE);;
    p73.sdna("label");
    p73.label("Name").description("Name of the shader input");
    p73.update(NC_NODE | NA_EDITED, "rna_Node_update");
  }
}

static void def_texture_parameter(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  def_texture_channel(srna, true);
}

static void def_tex_output(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{

  static const EnumPropertyItem sizes[] = {
      {128, "128", 0, "128 x 128", ""},
      {256, "256", 0, "256 x 256", ""},
      {0, "512", 0, "512 x 512", ""},
      {1024, "1024", 0, "1024 x 1024", ""},
      {2048, "2048", 0, "2048 x 2048", ""},
      {4096, "4096", 0, "4096 x 4096", ""},
      {-1, "CUSTOM", 0, "Custom", "Set independent width and height"},
  };

  def_texture_channel(srna, false);
  srna.sdna_from("TexNodeOutput", "storage");

  auto p74 = srna.add_enum("resolution", PROP_NONE);;
  p74.sdna("resolution");
  p74.items(sizes);
  p74.default_value(0);
  p74.label("Resolution").description("Output resolution used for visualization and generation");
  p74.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p75 = srna.add_int("resolution_x", PROP_PIXEL);;
  p75.funcs("rna_TexOutput_x_get", "rna_TexOutput_x_set", nullptr);
  p75.range(1, 4096);
  p75.default_value(512);
  p75.label("Width").description("Output width in pixels");
  p75.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p76 = srna.add_int("resolution_y", PROP_PIXEL);;
  p76.funcs("rna_TexOutput_y_get", "rna_TexOutput_y_set", nullptr);
  p76.range(1, 4096);
  p76.default_value(512);
  p76.label("Height").description("Output height in pixels");
  p76.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p77 = srna.add_bool("resolution_lock", PROP_NONE);;
  p77.sdna("resolution_lock", 1);
  p77.label("Resolution Lock").description("Keep the aspect ratio while editing the custom resolution");
  p77.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p78 = srna.add_string("filepath", PROP_NONE);;
  p78.sdna("name");
  p78.label("Output Name").description("");
  p78.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_viewer(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem sizes[] = {
      {0, "OUTPUT", 0, "From Output", "Follow the resolution of the reference Output node"},
      {128, "128", 0, "128 x 128", ""},
      {256, "256", 0, "256 x 256", ""},
      {512, "512", 0, "512 x 512", ""},
      {1024, "1024", 0, "1024 x 1024", ""},
      {2048, "2048", 0, "2048 x 2048", ""},
      {4096, "4096", 0, "4096 x 4096", ""},
      {-1, "CUSTOM", 0, "Custom", "Set independent width and height"},
  };

  srna.sdna_from("TexNodeViewer", "storage");

  auto p79 = srna.add_enum("resolution", PROP_NONE);;
  p79.sdna("resolution");
  p79.items(sizes);
  p79.default_value(0);
  p79.label("Resolution").description("Preview resolution of this Viewer node");
  p79.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p80 = srna.add_int("resolution_x", PROP_PIXEL);;
  p80.funcs("rna_TexViewer_x_get", "rna_TexViewer_x_set", nullptr);
  p80.range(1, 4096);
  p80.default_value(512);
  p80.label("Width").description("Preview width in pixels");
  p80.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p81 = srna.add_int("resolution_y", PROP_PIXEL);;
  p81.funcs("rna_TexViewer_y_get", "rna_TexViewer_y_set", nullptr);
  p81.range(1, 4096);
  p81.default_value(512);
  p81.label("Height").description("Preview height in pixels");
  p81.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p82 = srna.add_bool("resolution_lock", PROP_NONE);;
  p82.sdna("resolution_lock", 1);
  p82.label("Resolution Lock").description("Keep the aspect ratio while editing the custom resolution");
  p82.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Tileable controls for the procedural texture generators (stored in the embedded #Tex). */
static void def_tex_proc_tile(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("Tex", "storage");

  auto p79 = srna.add_bool("tileable", PROP_NONE);;
  p79.sdna("tile_flags", TEX_TILE_ON);
  p79.default_value(false);
  p79.label("Tileable").description("Generate a periodic texture that repeats seamlessly");
  p79.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p80 = srna.add_bool("tile_x", PROP_NONE);;
  p80.sdna_negative("tile_flags", TEX_TILE_X_OFF);
  p80.label("Tile X").description("Repeat seamlessly along the X axis");
  p80.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p81 = srna.add_bool("tile_y", PROP_NONE);;
  p81.sdna_negative("tile_flags", TEX_TILE_Y_OFF);
  p81.label("Tile Y").description("Repeat seamlessly along the Y axis");
  p81.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static const EnumPropertyItem tex_node_image_interpolation_items[] = {
    {SHD_INTERP_LINEAR, "Linear", 0, "Linear", "Linear interpolation"},
    {SHD_INTERP_CLOSEST, "Closest", 0, "Closest", "No interpolation (sample closest texel)"},
    {SHD_INTERP_CUBIC, "Cubic", 0, "Cubic", "Cubic interpolation"},
    {SHD_INTERP_SMART, "Smart", 0, "Smart", "Bicubic when magnifying, else bilinear"},
};

static void def_tex_image(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{

  auto p82 = srna.add_pointer("image", PROP_NONE);;
  p82.sdna("id");
  p82.struct_type("Image");
  p82.editable();
  p82.overridable_library();
  p82.label("Image").description("");
  p82.update(NC_NODE | NA_EDITED, "rna_TextureNodeImage_image_update");
  p82.funcs(nullptr, nullptr, nullptr, "rna_Image_no_renderresult_or_viewer_poll");

  auto p83 = srna.add_enum("interpolation", PROP_NONE);;
  p83.sdna("custom1");
  p83.items(tex_node_image_interpolation_items);
  p83.label("Interpolation").description("Texture interpolation");
  p83.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p84 = srna.add_enum("extension", PROP_NONE);;
  p84.sdna("custom2");
  p84.items(prop_image_extension);
  p84.label("Extension").description("How the image is extrapolated past its original bounds");
  p84.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p85 = srna.add_pointer("image_user", PROP_NONE);;
  p85.sdna("storage");
  p85.struct_type("ImageUser");
  p85.label("Image User").description("Parameters defining the image duration, offset and related settings");
  p85.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_image_output(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{

  static const EnumPropertyItem color_space_items[] = {
      {0, "SRGB", 0, "sRGB", "Store color data encoded in sRGB"},
      {1, "NON_COLOR", 0, "Non-Color", "Store linear data without color transform"},
  };
  static const EnumPropertyItem update_mode_items[] = {
      {0, "MANUAL", 0, "Manual", "Bake only when requested (automatic update is reserved)"},
  };

  auto p86 = srna.add_pointer("image", PROP_NONE);;
  p86.sdna("id");
  p86.struct_type("Image");
  p86.editable().id_refcount();
  p86.overridable_library();
  p86.label("Image").description("Baked image data-block");
  p86.update(NC_NODE | NA_EDITED, "rna_Node_update");
  p86.funcs("rna_TextureNodeImageOutput_image_get", "rna_TextureNodeImageOutput_image_set", nullptr, "rna_Image_no_renderresult_or_viewer_poll");

  srna.sdna_from("TexNodeImageOutput", "storage");

  auto p87 = srna.add_int("width", PROP_UNSIGNED);;
  p87.sdna("width");
  p87.range(1, 65536);
  p87.funcs(nullptr, "rna_TextureNodeImageOutput_width_set", nullptr);
  p87.label("Width").description("Image width in pixels");
  p87.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p88 = srna.add_int("height", PROP_UNSIGNED);;
  p88.sdna("height");
  p88.range(1, 65536);
  p88.funcs(nullptr, "rna_TextureNodeImageOutput_height_set", nullptr);
  p88.label("Height").description("Image height in pixels");
  p88.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p89 = srna.add_bool("resolution_lock", PROP_NONE);;
  p89.sdna("resolution_lock", 1);
  p89.label("Resolution Lock").description("Keep the aspect ratio when changing resolution");
  p89.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p90 = srna.add_enum("color_space", PROP_NONE);;
  p90.sdna("color_space");
  p90.items(color_space_items);
  p90.default_value(1);
  p90.label("Color Space").description("Color space of the baked image");
  p90.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p91 = srna.add_bool("use_float", PROP_NONE);;
  p91.sdna("use_float", 1);
  p91.default_value(true);
  p91.label("Float Buffer").description("Store the baked image in a float buffer");
  p91.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p92 = srna.add_bool("use_alpha", PROP_NONE);;
  p92.sdna("use_alpha", 1);
  p92.default_value(true);
  p92.label("Alpha").description("Write the Alpha input into the image alpha channel");
  p92.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p93 = srna.add_float("z_offset", PROP_NONE);;
  p93.sdna("z_offset");
  p93.default_value(0.0f);
  p93.label("Z Offset").description("Z coordinate used to sample 3D procedural textures");
  p93.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p94 = srna.add_enum("update_mode", PROP_NONE);;
  p94.sdna("update_mode");
  p94.items(update_mode_items);
  p94.default_value(0);
  p94.label("Update Mode").description("When to update the baked image");
  p94.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto f1 = srna.add_function("bake", "rna_TextureNodeImageOutput_bake");;
  f1.description("Bake the connected procedural branch into the image");
  f1.use_main().use_context().use_reports();
  auto arg1 = f1.add_pointer("image").struct_type("Image").label("Image").description("Baked image data-block");;
  arg1.output();
}

static void def_tex_bricks(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{

  auto p95 = srna.add_float("offset", PROP_NONE);;
  p95.sdna("custom3");
  p95.range(0.0f, 1.0f);
  p95.default_value(0.5f);
  p95.label("Offset Amount").description("Determines the brick offset of the various rows");
  p95.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p96 = srna.add_int("offset_frequency", PROP_NONE);;
  p96.sdna("custom1");
  p96.range(2, 99);
  p96.label("Offset Frequency").description("Offset every N rows");
  p96.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p97 = srna.add_float("squash", PROP_NONE);;
  p97.sdna("custom4");
  p97.range(0.0f, 99.0f);
  p97.default_value(1.0f);
  p97.label("Squash Amount").description("Factor to adjust the brick's width for particular rows determined by the Offset Frequency");

  p97.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p98 = srna.add_int("squash_frequency", PROP_NONE);;
  p98.sdna("custom2");
  p98.range(2, 99);
  p98.label("Squash Frequency").description("Squash every N rows");
  p98.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Add per-node periodic controls to a modern procedural Texture node. */
static void def_tex_modern_tileable(BlenderRNA * /*brna*/, rna::StructBuilder srna, const bool use_base)
{
  const char *flags_path = use_base ? "base.tile_flags" : "custom2";

  auto p99 = srna.add_bool("tileable", PROP_NONE);;
  p99.sdna(flags_path, TEX_TILE_ON);
  p99.default_value(false);
  p99.label("Tileable").description("Generate a periodic texture that repeats seamlessly");
  p99.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p100 = srna.add_bool("tile_x", PROP_NONE);;
  p100.sdna_negative(flags_path, TEX_TILE_X_OFF);
  p100.label("Tile X").description("Repeat seamlessly along the X axis");
  p100.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p101 = srna.add_bool("tile_y", PROP_NONE);;
  p101.sdna_negative(flags_path, TEX_TILE_Y_OFF);
  p101.label("Tile Y").description("Repeat seamlessly along the Y axis");
  p101.update(NC_NODE | NA_EDITED, "rna_Node_update");

  auto p102 = srna.add_bool("tile_z", PROP_NONE);;
  p102.sdna_negative(flags_path, TEX_TILE_Z_OFF);
  p102.label("Tile Z").description("Repeat seamlessly along the Z axis");
  p102.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_tex_modern_brick(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_brick(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_checker(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_checker(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_gabor(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_gabor(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_gradient(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_gradient(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_magic(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_magic(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_noise(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_noise(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_voronoi(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_voronoi(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_wave(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_wave(brna, srna);
  def_tex_modern_tileable(brna, srna, true);
}
static void def_tex_modern_white_noise(BlenderRNA *brna, rna::StructBuilder srna)
{
  def_sh_tex_white_noise(brna, srna);
  def_tex_modern_tileable(brna, srna, false);
}

/** Switch: switched socket type stored in NodeSwitch.input_type. */
static void def_tex_switch(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeSwitch", "storage");

  auto input_type = srna.add_enum("input_type", PROP_NONE);
  input_type.sdna("input_type");
  input_type.funcs(nullptr, nullptr, "rna_TextureNodeSwitch_input_type_itemf");
  input_type.items(rna_enum_node_socket_data_type_items);
  input_type.default_value(SOCK_FLOAT);
  input_type.label("Type");
  input_type.description("Data type of the switched inputs and output");
  input_type.update(NC_NODE | NA_EDITED, "rna_Node_update");
}

/** Mix: typed mix sharing NodeShaderMix storage with the Shader Editor Mix. */
static void def_tex_mix(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem factor_mode_items[] = {
      {NODE_MIX_MODE_UNIFORM, "UNIFORM", 0, "Uniform", "Use a single factor for all components"},
      {NODE_MIX_MODE_NON_UNIFORM, "NON_UNIFORM", 0, "Non-Uniform", "Per component factor"},
  };

  srna.sdna_from("NodeShaderMix", "storage");

  srna.add_enum("data_type")
      .sdna("data_type")
      .funcs("rna_TextureNodeMix_data_type_get", "rna_TextureNodeMix_data_type_set", "rna_TextureNodeMix_data_type_itemf")
      .items(rna_enum_node_socket_data_type_items)
      .default_value(SOCK_FLOAT)
      .label("Data Type")
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum("factor_mode")
      .items(factor_mode_items)
      .default_value(NODE_MIX_MODE_UNIFORM)
      .label("Factor Mode")
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum("blend_type")
      .sdna("blend_type")
      .items(rna_enum_ramp_blend_items)
      .label("Blending Mode")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_bool("clamp_factor")
      .sdna("clamp_factor", 1)
      .default_value(true)
      .label("Clamp Factor")
      .description("Clamp the factor to [0,1] range")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_bool("clamp_result")
      .sdna("clamp_result", 1)
      .label("Clamp Result")
      .description("Clamp the result to [0,1] range")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

void RNA_def_nodes_texture(BlenderRNA *brna)
{
  const auto define = [&](const char *base_name,
                          const char *struct_name,
                          void (*func)(BlenderRNA *, rna::StructBuilder) = nullptr) {
    rna::StructBuilder srna = define_specific_node(brna, struct_name, base_name);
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
  define("TextureNode", "TextureNodeUVMap");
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
  define("TextureNode", "TextureNodeBilateralBlur", def_tex_bilateral_blur);
  define("TextureNode", "TextureNodeDilateErode", def_tex_dilate_erode);
  define("TextureNode", "TextureNodeDistanceTransform", def_tex_distance_transform);
  define("TextureNode", "TextureNodeTextureResolution", def_tex_texture_resolution);
  define("TextureNode", "TextureNodeEdgeDetect", def_tex_edge_detect);
  define("TextureNode", "TextureNodeDirt", def_tex_dirt);
  define("TextureNode", "TextureNodeHeightToNormal", def_tex_height_to_normal);
  define("TextureNode", "TextureNodeValueToAO", def_tex_value_to_ao);
  define("TextureNode", "TextureNodeNormalToAO", def_tex_normal_to_ao);
  define("TextureNode", "TextureNodeNormalToHeight", def_tex_normal_to_height);
  define("TextureNode", "TextureNodeEdgeWear", def_tex_dirt);
  define("TextureNode", "TextureNodeCurvature", def_tex_curvature);
  define("TextureNode", "TextureNodeNormalToCurvature", def_tex_normal_to_curvature);
  define("TextureNode", "TextureNodeFloodFill", def_tex_flood_fill);
  define("TextureNode", "TextureNodeFloodFillRandomColor", def_tex_flood_fill_random_color);
  define("TextureNode", "TextureNodeFloodFillGradient", def_tex_flood_fill_gradient);
  define("TextureNode", "TextureNodeFilter", def_tex_filter);
  define("TextureNode", "TextureNodeWarp", def_tex_warp);
  define("TextureNode", "TextureNodeDirectionalWarp", def_tex_directional_warp);
  define("TextureNode", "TextureNodeMultiDirectionalWarp", def_tex_multi_directional_warp);
  define("TextureNode", "TextureNodeSlopeBlur", def_tex_slope_blur);
  define("TextureNode", "TextureNodeValueScan", def_tex_value_scan);
  define("TextureNode", "TextureNodeValueRange");
  define("TextureNode", "TextureNodeBrightContrast");
  define("TextureNode", "TextureNodeHueSaturation");
  define("TextureNode", "TextureNodeImage", def_tex_image);
  define("TextureNode", "TextureNodeImageOutput", def_tex_image_output);
  define("TextureNode", "TextureNodeInvert");
  define("TextureNode", "TextureNodeMath", def_math);
  define("TextureNode", "TextureNodeBoolean");
  define("TextureNode", "TextureNodeColor");
  define("TextureNode", "TextureNodeInteger");
  define("TextureNode", "TextureNodeMenu");
  define("TextureNode", "TextureNodeString");
  define("TextureNode", "TextureNodeValue");
  define("TextureNode", "TextureNodeVector");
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
  define("TextureNode", "TextureNodeSwitch", def_tex_switch);
  define("TextureNode", "TextureNodeMix", def_tex_mix);
  define("TextureNode", "TextureNodeTranslate", def_tex_translate);
  define("TextureNode", "TextureNodeValueToNormal", def_tex_height_to_normal);
  define("TextureNode", "TextureNodeValToRGB", def_colorramp);
  define("TextureNode", "TextureNodeViewer", def_tex_viewer);
  define("TextureNode", "TextureNodeGroup", def_group);
  define("TextureNode", "TextureNodeVectorMath", def_vector_math);
  define("TextureNode", "TextureNodeClamp", def_clamp);
  define("TextureNode", "TextureNodeMapRange", def_map_range);
  define("TextureNode", "TextureNodeMapping", def_sh_mapping);
  define("TextureNode", "TextureNodeNormalBlend", def_tex_normal_blend);
  define("TextureNode", "TextureNodeShape", def_tex_shape);
  define("TextureNode", "TextureNodeRandomTransform", def_tex_random_transform);
  define("TextureNode", "TextureNodePolygon", def_tex_polygon);
  define("TextureNode", "TextureNodeNormalIntensity", def_tex_normal_intensity);
  define("TextureNode", "TextureNodeNormalFormatConvert", def_tex_normal_format_convert);
  define("TextureNode", "TextureNodeNormalCombine", def_tex_normal_combine);
  define("TextureNode", "TextureNodeHeightBlend");
  define("TextureNode", "TextureNodeScatter", def_tex_scatter);
  define("TextureNode", "TextureNodePattern", def_tex_pattern);
  define("TextureNode", "TextureNodePatternMaker", def_tex_pattern_maker);

  /* clang-format on */
}

}  // namespace blender

#endif

#ifdef RNA_RUNTIME

#  include <algorithm>
#  include "BKE_image.hh"



#  include "DNA_node_types.h"

#  include "BKE_main.hh"
#  include "BKE_node.hh"
#  include "BKE_node_legacy_types.hh"
#  include "BKE_node_tree_update.hh"
#  include "BKE_report.hh"

#  include "NOD_texture.h"

namespace blender {

static int rna_TextureNodeMix_data_type_get(PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  const NodeShaderMix *data = static_cast<const NodeShaderMix *>(node->storage);
  return data ? int(data->data_type) : int(SOCK_FLOAT);
}

/* Changing the Mix data type must not drop the A/B input links or the Result output
 * link: the sockets of the other types stay declared but hidden, so without migrating
 * the links they would keep pointing at hidden sockets and be silently ignored.
 * Move the links (and convert the unlinked default values) to the sockets of the new
 * type: A_Float/A_Vector/A_Color, B_* and Result_*. */
static void rna_TextureNodeMix_data_type_set(PointerRNA *ptr, const int value)
{
  bNodeTree *ntree = id_cast<bNodeTree *>(ptr->owner_id);
  bNode *node = static_cast<bNode *>(ptr->data);
  NodeShaderMix *data = static_cast<NodeShaderMix *>(node->storage);
  if (data == nullptr || ntree == nullptr) {
    return;
  }
  const eNodeSocketDatatype old_type = data->data_type;
  const eNodeSocketDatatype new_type = eNodeSocketDatatype(value);
  data->data_type = new_type;
  if (!ELEM(old_type, SOCK_FLOAT, SOCK_VECTOR, SOCK_RGBA) ||
      !ELEM(new_type, SOCK_FLOAT, SOCK_VECTOR, SOCK_RGBA) || old_type == new_type) {
    return;
  }
  auto suffix = [](const eNodeSocketDatatype type) -> const char * {
    return type == SOCK_FLOAT ? "Float" : (type == SOCK_VECTOR ? "Vector" : "Color");
  };
  auto find_socket = [&](bNodeSocket *first, const char *identifier) -> bNodeSocket * {
    for (bNodeSocket *sock = first; sock != nullptr; sock = sock->next) {
      if (STREQ(sock->identifier, identifier)) {
        return sock;
      }
    }
    return nullptr;
  };
  const char *old_suf = suffix(old_type);
  const char *new_suf = suffix(new_type);
  for (const char *prefix : {"A", "B"}) {
    char old_id[64], new_id[64];
    SNPRINTF(old_id, "%s_%s", prefix, old_suf);
    SNPRINTF(new_id, "%s_%s", prefix, new_suf);
    bNodeSocket *old_sock = find_socket(node->inputs.first(), old_id);
    bNodeSocket *new_sock = find_socket(node->inputs.first(), new_id);
    if (old_sock == nullptr || new_sock == nullptr) {
      continue;
    }
    /* Move every link feeding the old socket to the new socket. */
    Vector<bNodeLink *> to_move;
    for (bNodeLink &link : ntree->links.items_mutable()) {
      if (link.tosock == old_sock) {
        to_move.append(&link);
      }
    }
    if (!to_move.is_empty()) {
      for (bNodeLink *link : to_move) {
        bNode *from_node = link->fromnode;
        bNodeSocket *from_sock = link->fromsock;
        bke::node_remove_link(ntree, *link);
        bke::node_add_link(*ntree, *from_node, *from_sock, *node, *new_sock);
      }
    }
    else if (old_sock->default_value != nullptr &&
             new_sock->default_value != nullptr)
    {
      const float *src = static_cast<const float *>(old_sock->default_value);
      float *dst = static_cast<float *>(new_sock->default_value);
      float rgba[4] = {0.5f, 0.5f, 0.5f, 1.0f};
      if (old_type == SOCK_FLOAT) {
        rgba[0] = rgba[1] = rgba[2] = src[0];
      }
      else if (old_type == SOCK_VECTOR) {
        rgba[0] = src[0];
        rgba[1] = src[1];
        rgba[2] = src[2];
      }
      else {
        rgba[0] = src[0];
        rgba[1] = src[1];
        rgba[2] = src[2];
        rgba[3] = src[3];
      }
      if (new_type == SOCK_FLOAT) {
        dst[0] = rgba[0];
      }
      else if (new_type == SOCK_VECTOR) {
        dst[0] = rgba[0];
        dst[1] = rgba[1];
        dst[2] = rgba[2];
      }
      else {
        dst[0] = rgba[0];
        dst[1] = rgba[1];
        dst[2] = rgba[2];
        dst[3] = rgba[3];
      }
    }
  }
  /* Result output: move downstream links to the new type's output socket. */
  {
    char old_id[64], new_id[64];
    SNPRINTF(old_id, "Result_%s", old_suf);
    SNPRINTF(new_id, "Result_%s", new_suf);
    bNodeSocket *old_sock = find_socket(node->outputs.first(), old_id);
    bNodeSocket *new_sock = find_socket(node->outputs.first(), new_id);
    if (old_sock != nullptr && new_sock != nullptr) {
      Vector<bNodeLink *> to_move;
      for (bNodeLink &link : ntree->links.items_mutable()) {
        if (link.fromsock == old_sock) {
          to_move.append(&link);
        }
      }
      for (bNodeLink *link : to_move) {
        bNode *to_node = link->tonode;
        bNodeSocket *to_sock = link->tosock;
        bke::node_remove_link(ntree, *link);
        bke::node_add_link(*ntree, *node, *new_sock, *to_node, *to_sock);
      }
    }
  }
}

static Span<EnumPropertyItem> rna_TextureNodeMix_data_type_itemf(
    bContext * /*C*/, PointerRNA * /*ptr*/, PropertyRNA * /*prop*/, Vector<EnumPropertyItem> &r_items)
{
  for (const EnumPropertyItem &item : rna_enum_node_socket_data_type_items) {
    const eNodeSocketDatatype type = eNodeSocketDatatype(item.value);
    if (ELEM(type, SOCK_FLOAT, SOCK_VECTOR, SOCK_RGBA)) {
      r_items.append(item);
    }
  }
  return r_items;
}

static Span<EnumPropertyItem> rna_TextureNodeSwitch_input_type_itemf(
    bContext * /*C*/, PointerRNA *ptr, PropertyRNA * /*prop*/, Vector<EnumPropertyItem> &r_items)
{
  const bNodeTree *ntree = ptr != nullptr ? id_cast<bNodeTree *>(ptr->owner_id) : nullptr;
  for (const EnumPropertyItem &item : rna_enum_node_socket_data_type_items) {
    const eNodeSocketDatatype type = eNodeSocketDatatype(item.value);
    if (ntree != nullptr && ntree->type == NTREE_TEXTURE) {
      if (!bke::node_tree_type_supports_socket_type_static(ntree->type, type)) {
        continue;
      }
    }
    else if (!ELEM(type,
                   SOCK_FLOAT,
                   SOCK_INT,
                   SOCK_BOOLEAN,
                   SOCK_VECTOR,
                   SOCK_RGBA,
                   SOCK_STRING,
                   SOCK_MENU,
                   SOCK_SHADER,
                   SOCK_BUNDLE,
                   SOCK_CLOSURE))
    {
      continue;
    }
    r_items.append(item);
  }
  return r_items;
}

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

static bool rna_TextureNodeNormalToHeight_normalize_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return ((node->custom2 >> 1) & 0x1) != 0;
}

static void rna_TextureNodeNormalToHeight_normalize_set(PointerRNA *ptr, bool value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x2) | (value ? 0x2 : 0));
}

static int rna_TextureNodeHeightToNormal_alpha_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return ((node->custom2 >> 1) & 0x1) != 0 ? 2 : 0;
}

static void rna_TextureNodeHeightToNormal_alpha_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x2) | ((value & 0x2) ? 0x2 : 0));
}

static int rna_TextureNodeNormalToCurvature_normal_format_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x1;
}

static void rna_TextureNodeNormalToCurvature_normal_format_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeNormalToCurvature_algorithm_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom1) >> 1) & 0x3;
}

static void rna_TextureNodeNormalToCurvature_algorithm_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x6) | ((value & 0x3) << 1));
}

static int rna_TextureNodeValueToAO_quality_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return int(node->custom1) & 0x7;
}

static void rna_TextureNodeValueToAO_quality_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((int(node->custom1) & ~0x7) | (value & 0x7));
}

static int rna_TextureNodeNormalToAO_quality_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom1) >> 1) & 0x7;
}

static void rna_TextureNodeNormalToAO_quality_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((int(node->custom1) & ~0xE) | ((value & 0x7) << 1));
}

static int rna_TextureNodeNormalBlend_format_a_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom2 & 0x1;
}

static void rna_TextureNodeNormalBlend_format_a_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeNormalBlend_format_b_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 1) & 0x1;
}

static void rna_TextureNodeNormalBlend_format_b_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((int(node->custom2) & ~0x2) | ((value & 0x1) << 1));
}

static int rna_TextureNodeNormalBlend_format_output_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 2) & 0x1;
}

static void rna_TextureNodeNormalBlend_format_output_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((int(node->custom2) & ~0x4) | ((value & 0x1) << 2));
}

static int rna_TextureNodeNormalIntensity_format_input_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom2 & 0x1;
}

static void rna_TextureNodeNormalIntensity_format_input_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeNormalIntensity_format_output_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 1) & 0x1;
}

static void rna_TextureNodeNormalIntensity_format_output_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x2) | ((value & 0x1) << 1));
}

static int rna_TextureNodeNormalFormatConvert_source_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom2 & 0x1;
}

static void rna_TextureNodeNormalFormatConvert_source_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeNormalFormatConvert_target_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 1) & 0x1;
}

static void rna_TextureNodeNormalFormatConvert_target_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x2) | ((value & 0x1) << 1));
}

static int rna_TextureNodeNormalCombine_format_a_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom2 & 0x1;
}

static void rna_TextureNodeNormalCombine_format_a_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x1) | (value & 0x1));
}

static int rna_TextureNodeNormalCombine_format_b_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 1) & 0x1;
}

static void rna_TextureNodeNormalCombine_format_b_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x2) | ((value & 0x1) << 1));
}

static int rna_TextureNodeNormalCombine_format_output_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return (int(node->custom2) >> 2) & 0x1;
}

static void rna_TextureNodeNormalCombine_format_output_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom2 = int16_t((node->custom2 & ~0x4) | ((value & 0x1) << 2));
}

static int rna_TextureNodeNormalToAO_normal_format_get(PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  return node->custom1 & 0x1;
}

static void rna_TextureNodeNormalToAO_normal_format_set(PointerRNA *ptr, int value)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  node->custom1 = int16_t((node->custom1 & ~0x1) | (value & 0x1));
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

template<typename StorageT> static StorageT *rna_tex_resolution_storage(PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  if (node == nullptr || node->storage == nullptr) {
    return nullptr;
  }
  return static_cast<StorageT *>(node->storage);
}

/* Effective pixel size of a resolution storage. Zero is the 512 preset (and, for the Viewer node,
 * inherits that same default when no reference Output exists). */
template<typename StorageT>
static void rna_tex_resolution_size(const StorageT *storage, int &width, int &height)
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

template<typename StorageT> static int rna_tex_resolution_x_get(PointerRNA *ptr)
{
  int width, height;
  rna_tex_resolution_size(rna_tex_resolution_storage<StorageT>(ptr), width, height);
  return width;
}

template<typename StorageT> static void rna_tex_resolution_x_set(PointerRNA *ptr, int value)
{
  StorageT *storage = rna_tex_resolution_storage<StorageT>(ptr);
  if (storage == nullptr) {
    return;
  }
  int old_width, old_height;
  rna_tex_resolution_size(storage, old_width, old_height);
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

template<typename StorageT> static int rna_tex_resolution_y_get(PointerRNA *ptr)
{
  int width, height;
  rna_tex_resolution_size(rna_tex_resolution_storage<StorageT>(ptr), width, height);
  return height;
}

template<typename StorageT> static void rna_tex_resolution_y_set(PointerRNA *ptr, int value)
{
  StorageT *storage = rna_tex_resolution_storage<StorageT>(ptr);
  if (storage == nullptr) {
    return;
  }
  int old_width, old_height;
  rna_tex_resolution_size(storage, old_width, old_height);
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

static int rna_TexOutput_x_get(PointerRNA *ptr)
{
  return rna_tex_resolution_x_get<TexNodeOutput>(ptr);
}

static void rna_TexOutput_x_set(PointerRNA *ptr, int value)
{
  rna_tex_resolution_x_set<TexNodeOutput>(ptr, value);
}

static int rna_TexOutput_y_get(PointerRNA *ptr)
{
  return rna_tex_resolution_y_get<TexNodeOutput>(ptr);
}

static void rna_TexOutput_y_set(PointerRNA *ptr, int value)
{
  rna_tex_resolution_y_set<TexNodeOutput>(ptr, value);
}

static int rna_TexViewer_x_get(PointerRNA *ptr)
{
  return rna_tex_resolution_x_get<TexNodeViewer>(ptr);
}

static void rna_TexViewer_x_set(PointerRNA *ptr, int value)
{
  rna_tex_resolution_x_set<TexNodeViewer>(ptr, value);
}

static int rna_TexViewer_y_get(PointerRNA *ptr)
{
  return rna_tex_resolution_y_get<TexNodeViewer>(ptr);
}

static void rna_TexViewer_y_set(PointerRNA *ptr, int value)
{
  rna_tex_resolution_y_set<TexNodeViewer>(ptr, value);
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

static void rna_TextureNodeImageOutput_bake(
    bNode *node, Main *bmain, bContext *C, ReportList *reports, Image **image)
{
  if (image != nullptr) {
    *image = nullptr;
  }
  if (node == nullptr || node->runtime == nullptr || node->runtime->owner_tree == nullptr) {
    BKE_report(reports, RPT_ERROR, "Image Output node is not in a node tree");
    return;
  }
  bNodeTree *ntree = node->runtime->owner_tree;
  Scene *scene = CTX_data_scene(C);
  const int cfra = scene ? scene->r.cfra : 1;
  Image *result = nullptr;
  char error[256] = "";
  if (!ntreeTexBakeImageOutput(bmain, ntree, node, cfra, &result, error, sizeof(error))) {
    BKE_report(reports, RPT_ERROR, error[0] ? error : "Bake failed");
    return;
  }
  if (image != nullptr) {
    *image = result;
  }
}

static void rna_TextureNodeImage_image_update(Main *bmain, Scene *scene, PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  BKE_image_signal(bmain,
                   id_cast<Image *>(node->id),
                   static_cast<ImageUser *>(node->storage),
                   IMA_SIGNAL_USER_NEW_IMAGE);
  rna_Node_update(bmain, scene, ptr);
}

}  // namespace blender

#endif
