/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"

/* Type conversions for dynamic Texture Node Tree outputs consumed by materials. */

[[node]]
void tex_channel_float_to_vector(float value, float3 &result)
{
  result = float3(value);
}

[[node]]
void tex_channel_float_to_color(float value, float4 &result)
{
  result = float4(value, value, value, 1.0f);
}

[[node]]
void tex_channel_vector_to_float(float3 value, float &result)
{
  result = value.x;
}

[[node]]
void tex_channel_vector_to_color(float3 value, float4 &result)
{
  result = float4(value.x * 0.5f + 0.5f, value.y * 0.5f + 0.5f, value.z * 0.5f + 0.5f, 1.0f);
}

[[node]]
void tex_channel_color_to_float(float4 value, float &result)
{
  result = (value.r + value.g + value.b) / 3.0f;
}

[[node]]
void tex_channel_color_to_float_x(float4 value, float &result)
{
  result = value.r;
}

[[node]]
void tex_channel_color_to_vector(float4 value, float3 &result)
{
  result = value.rgb;
}

[[node]]
void tex_channel_clamp_vector(float3 value, float min_value, float max_value, float3 &result)
{
  result = clamp(value, float3(min_value), float3(max_value));
}
