# SPDX-FileCopyrightText: 2023 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

set(INC
  .
  ..
  ../intern
  ../../editors/include
  ../../functions
  ../../gpu
  ../../gpu/intern
  ../../makesrna
  # RNA_prototypes.hh
  ${CMAKE_BINARY_DIR}/source/blender/makesrna
)

set(INC_SYS
)

set(SRC
  nodes/node_texture_at.cc
  nodes/node_texture_bricks.cc
  nodes/node_texture_blur.cc
  nodes/node_texture_bilateral_blur.cc
  nodes/node_texture_dilate_erode.cc
  nodes/node_texture_distance_transform.cc
  nodes/node_texture_bevel.cc
  nodes/node_texture_edge_detect.cc
  nodes/node_texture_dirt.cc
  nodes/node_texture_curvature.cc
  nodes/node_texture_flood_fill.cc
  nodes/node_texture_flood_fill_random_color.cc
  nodes/node_texture_flood_fill_gradient.cc
  nodes/node_texture_filter.cc
  nodes/node_texture_warp.cc
  nodes/node_texture_directional_warp.cc
  nodes/node_texture_multi_directional_warp.cc
  nodes/node_texture_slope_blur.cc
  nodes/node_texture_scatter.cc
  nodes/node_texture_checker.cc
  nodes/node_texture_combine_color.cc
  nodes/node_texture_common.cc
  nodes/node_texture_coord.cc
  nodes/node_texture_uvmap.cc
  nodes/node_texture_curves.cc
  nodes/node_texture_distance.cc
  nodes/node_texture_color_adjust.cc
  nodes/node_texture_range_mapping.cc
  nodes/node_texture_levels.cc
  nodes/node_texture_auto_levels.cc
  nodes/node_texture_value_scan.cc
  nodes/node_texture_value_range.cc
  nodes/node_texture_height_blend.cc
  nodes/node_texture_height_to_normal.cc
  nodes/node_texture_value_to_ao.cc
  nodes/node_texture_normal_to_ao.cc
  nodes/node_texture_normal_to_height.cc
  nodes/node_texture_gpu_test.cc
  nodes/node_texture_curve_vector.cc
  nodes/node_texture_normal_blend.cc
  nodes/node_texture_xyz.cc
  nodes/node_texture_hueSatVal.cc
  nodes/node_texture_image.cc
  nodes/node_texture_image_output.cc
  nodes/node_texture_invert.cc
  nodes/node_texture_math.cc
  nodes/node_texture_mix.cc
  nodes/node_texture_constants.cc
  nodes/node_texture_mixRgb.cc
  nodes/node_texture_modern.cc
  nodes/node_texture_normal_intensity.cc
  nodes/node_texture_normal_to_curvature.cc
  nodes/node_texture_normal_format_convert.cc
  nodes/node_texture_normal_combine.cc
  nodes/node_texture_output.cc
  nodes/node_texture_pattern.cc
  nodes/node_texture_pattern_maker.cc
  nodes/node_texture_polygon.cc
  nodes/node_texture_proc.cc
  nodes/node_texture_rotate.cc
  nodes/node_texture_scale.cc
  nodes/node_texture_separate_color.cc
  nodes/node_texture_shape.cc
  nodes/node_texture_random_transform.cc
  nodes/node_texture_switch.cc
  nodes/node_texture_texture.cc
  nodes/node_texture_translate.cc
  nodes/node_texture_valToRgb.cc
  nodes/node_texture_viewer.cc
  nodes/node_texture_semantic.cc
  nodes/node_texture_viewer_display.cc

  node_texture_gpu.cc
  node_texture_gpu_cache.cc
  node_texture_gpu_graph.cc
  node_texture_gpu_integration.cc
  node_texture_gpu_pool.cc
  node_texture_gpu_sampling.cc
  node_texture_gpu_periodic_noise.cc
  node_texture_gpu_periodic_voronoi.cc
  node_texture_gpu_periodic_musgrave.cc
  node_texture_gpu_periodic_marble_wood.cc
  node_texture_gpu_periodic_magic.cc
  node_texture_materialize.cc
  node_texture_output_contract.cc
  node_texture_profiler.cc
  node_texture_register.cc
  node_texture_tree.cc
  node_texture_util.cc

  node_texture_gpu.hh
  node_texture_gpu_cache.hh
  node_texture_gpu_graph.hh
  node_texture_gpu_integration.hh
  node_texture_gpu_pool.hh
  node_texture_gpu_sampling.hh
  node_texture_gpu_periodic_noise.hh
  node_texture_gpu_periodic_voronoi.hh
  node_texture_gpu_periodic_musgrave.hh
  node_texture_gpu_periodic_marble_wood.hh
  node_texture_gpu_periodic_magic.hh
  node_texture_periodic_glsl.hh
  node_texture_shape_math.hh
  node_texture_pattern_maker_math.hh
  node_texture_units.hh
  node_texture_blur_math.hh
  node_texture_curvature_math.hh
  node_texture_normal_to_curvature_math.hh
  node_texture_dilate_erode_math.hh
  node_texture_distance_transform_math.hh
  node_texture_auto_levels_math.hh
  node_texture_bevel_math.hh
  node_texture_edge_detect_math.hh
  node_texture_flood_fill_math.hh
  node_texture_flood_fill_random_color_math.hh
  node_texture_flood_fill_gradient_math.hh
  node_texture_height_to_normal_math.hh
  node_texture_value_to_ao_math.hh
  node_texture_normal_to_ao_math.hh
  node_texture_normal_to_height_math.hh
  node_texture_normal_blend_math.hh
  node_texture_normal_combine_math.hh
  node_texture_normal_intensity_math.hh
  node_texture_filter_math.hh
  node_texture_warp_math.hh
  node_texture_directional_warp_math.hh
  node_texture_multi_directional_warp_math.hh
  node_texture_slope_blur_math.hh
  node_texture_tile_sampler_math.hh
  node_texture_scatter_math.hh
  node_texture_random_transform_math.hh
  node_texture_polygon_math.hh
  node_texture_distribution_math.hh
  node_texture_pattern.hh
  node_texture_register.hh
  node_texture_util.hh
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::blenlib
  PRIVATE bf::blentranslation
  PRIVATE bf::bmesh
  PRIVATE bf::depsgraph
  PRIVATE bf::dna
  PRIVATE bf::gpu
  PRIVATE bf::imbuf
  PRIVATE bf::intern::clog
  PRIVATE bf::intern::guardedalloc
  bf_nodes
  PRIVATE bf::render
  PRIVATE bf::windowmanager
)

blender_add_lib(bf_nodes_texture "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")

# RNA_prototypes.hh
add_dependencies(bf_nodes_texture bf_rna)
