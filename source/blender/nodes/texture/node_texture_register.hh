/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

namespace blender {

void register_node_tree_type_tex();

void register_node_type_tex_group();

void register_node_type_tex_at();
void register_node_type_tex_bricks();
void register_node_type_tex_checker();
void register_node_type_tex_combine_color();
void register_node_type_tex_coord();
void register_node_type_tex_uvmap();
void register_node_type_tex_curve_rgb();
void register_node_type_tex_curve_time();
void register_node_type_tex_distance();
void register_node_type_tex_combine_xyz();
void register_node_type_tex_gamma();
void register_node_type_tex_range_mapping();
void register_node_type_tex_levels();
void register_node_type_tex_auto_levels();
void register_node_type_tex_value_scan();
void register_node_type_tex_value_range();
void register_node_type_tex_height_blend();
void register_node_type_tex_height_to_normal();
void register_node_type_tex_value_to_normal();
void register_node_type_tex_value_to_ao();
void register_node_type_tex_normal_to_height();
void register_node_type_tex_pattern();
void register_node_type_tex_pattern_maker();
void register_node_type_tex_curve_vector();
void register_node_type_tex_normal_blend();
void register_node_type_tex_shape();
void register_node_type_tex_random_transform();
void register_node_type_tex_polygon();
void register_node_type_tex_brightcontrast();
void register_node_type_tex_separate_xyz();
void register_node_type_tex_hue_sat();
void register_node_type_tex_image();
void register_node_type_tex_image_output();
void register_node_type_tex_invert();
void register_node_type_tex_math();
void register_node_type_tex_modern_brick();
void register_node_type_tex_normal_intensity();
void register_node_type_tex_normal_format_convert();
void register_node_type_tex_normal_combine();
void register_node_type_tex_modern_checker();
void register_node_type_tex_modern_gabor();
void register_node_type_tex_modern_gradient();
void register_node_type_tex_modern_magic();
void register_node_type_tex_modern_noise();
void register_node_type_tex_modern_voronoi();
void register_node_type_tex_modern_vector_math();
void register_node_type_tex_modern_wave();
void register_node_type_tex_modern_white_noise();
void register_node_type_tex_switch();
void register_node_type_tex_mix();
void register_node_type_tex_mix_rgb();
void register_node_type_tex_const_boolean();
void register_node_type_tex_const_color();
void register_node_type_tex_const_int();
void register_node_type_tex_const_menu();
void register_node_type_tex_const_string();
void register_node_type_tex_const_value();
void register_node_type_tex_const_vector();
void register_node_type_tex_output();
void register_node_type_tex_proc_blend();
void register_node_type_tex_proc_clouds();
void register_node_type_tex_proc_distnoise();
void register_node_type_tex_proc_magic();
void register_node_type_tex_proc_marble();
void register_node_type_tex_proc_musgrave();
void register_node_type_tex_proc_noise();
void register_node_type_tex_proc_stucci();
void register_node_type_tex_proc_voronoi();
void register_node_type_tex_proc_wood();
void register_node_type_tex_rgbtobw();
void register_node_type_tex_rotate();
void register_node_type_tex_scale();
void register_node_type_tex_separate_color();
void register_node_type_tex_texture();
void register_node_type_tex_translate();
void register_node_type_tex_valtorgb();
void register_node_type_tex_viewer();
void register_node_type_tex_gpu_test();
void register_node_type_tex_blur();
void register_node_type_tex_bilateral_blur();
void register_node_type_tex_dilate_erode();
void register_node_type_tex_distance_transform();
void register_node_type_tex_bevel();
void register_node_type_tex_edge_detect();
void register_node_type_tex_dirt();
void register_node_type_tex_edge_wear();
void register_node_type_tex_curvature();
void register_node_type_tex_normal_to_curvature();
void register_node_type_tex_normal_to_ao();
void register_node_type_tex_flood_fill();
void register_node_type_tex_flood_fill_random_color();
void register_node_type_tex_flood_fill_gradient();
void register_node_type_tex_filter();
void register_node_type_tex_warp();
void register_node_type_tex_directional_warp();
void register_node_type_tex_multi_directional_warp();
void register_node_type_tex_slope_blur();
void register_node_type_tex_scatter();

}  // namespace blender
