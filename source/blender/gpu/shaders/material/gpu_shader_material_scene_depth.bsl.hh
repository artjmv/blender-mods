/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"

[[node]]
void node_scene_depth(KernelGlobals &kg, const ShadingData &sd, float &out_depth)
{
  out_depth = scene_depth_get(kg, sd);
}
