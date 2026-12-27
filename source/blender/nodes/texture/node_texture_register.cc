/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_register.hh"

#include "node_texture_register.hh"

namespace blender {

void register_texture_nodes()
{
  register_node_tree_type_tex();

  register_node_type_tex_group();

  register_node_type_tex_at();
  register_node_type_tex_bricks();
  register_node_type_tex_checker();
  register_node_type_tex_combine_color();
  register_node_type_tex_coord();
  register_node_type_tex_uvmap();
  register_node_type_tex_curve_rgb();
  register_node_type_tex_curve_time();
  register_node_type_tex_distance();
  register_node_type_tex_combine_xyz();
  register_node_type_tex_gamma();
  register_node_type_tex_range_mapping();
  register_node_type_tex_levels();
  register_node_type_tex_auto_levels();
  register_node_type_tex_value_scan();
  register_node_type_tex_value_range();
  register_node_type_tex_height_blend();
  register_node_type_tex_height_to_normal();
  register_node_type_tex_value_to_normal();
  register_node_type_tex_value_to_ao();
  register_node_type_tex_normal_to_height();
  register_node_type_tex_pattern();
  register_node_type_tex_pattern_maker();
  register_node_type_tex_shape();
  register_node_type_tex_random_transform();
  register_node_type_tex_polygon();
  register_node_type_tex_curve_vector();
  register_node_type_tex_normal_blend();
  register_node_type_tex_brightcontrast();
  register_node_type_tex_separate_xyz();
  register_node_type_tex_hue_sat();
  register_node_type_tex_image();
  register_node_type_tex_image_output();
  register_node_type_tex_invert();
  register_node_type_tex_math();
  register_node_type_tex_mix_rgb();
  register_node_type_tex_modern_brick();
  register_node_type_tex_normal_intensity();
  register_node_type_tex_normal_format_convert();
  register_node_type_tex_normal_combine();
  register_node_type_tex_modern_checker();
  register_node_type_tex_modern_gabor();
  register_node_type_tex_modern_gradient();
  register_node_type_tex_modern_magic();
  register_node_type_tex_modern_noise();
  register_node_type_tex_modern_voronoi();
  register_node_type_tex_modern_vector_math();
  register_node_type_tex_modern_wave();
  register_node_type_tex_modern_white_noise();
  register_node_type_tex_switch();
  register_node_type_tex_mix();
  register_node_type_tex_const_boolean();
  register_node_type_tex_const_color();
  register_node_type_tex_const_int();
  register_node_type_tex_const_menu();
  register_node_type_tex_const_string();
  register_node_type_tex_const_value();
  register_node_type_tex_const_vector();
  register_node_type_tex_output();
  register_node_type_tex_proc_blend();
  register_node_type_tex_proc_clouds();
  register_node_type_tex_proc_distnoise();
  register_node_type_tex_proc_magic();
  register_node_type_tex_proc_marble();
  register_node_type_tex_proc_musgrave();
  register_node_type_tex_proc_noise();
  register_node_type_tex_proc_stucci();
  register_node_type_tex_proc_voronoi();
  register_node_type_tex_proc_wood();
  register_node_type_tex_rgbtobw();
  register_node_type_tex_rotate();
  register_node_type_tex_scale();
  register_node_type_tex_separate_color();
  register_node_type_tex_texture();
  register_node_type_tex_translate();
  register_node_type_tex_valtorgb();
  register_node_type_tex_viewer();
  register_node_type_tex_gpu_test();
  register_node_type_tex_blur();
  register_node_type_tex_bilateral_blur();
  register_node_type_tex_dilate_erode();
  register_node_type_tex_distance_transform();
  register_node_type_tex_bevel();
  register_node_type_tex_edge_detect();
  register_node_type_tex_dirt();
  register_node_type_tex_edge_wear();
  register_node_type_tex_curvature();
  register_node_type_tex_normal_to_curvature();
  register_node_type_tex_normal_to_ao();
  register_node_type_tex_flood_fill();
  register_node_type_tex_flood_fill_random_color();
  register_node_type_tex_flood_fill_gradient();
  register_node_type_tex_filter();
  register_node_type_tex_warp();
  register_node_type_tex_directional_warp();
  register_node_type_tex_multi_directional_warp();
  register_node_type_tex_slope_blur();
  register_node_type_tex_scatter();
}

}  // namespace blender
