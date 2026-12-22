/* SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include "DNA_customdata_types.h"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_range_mapping {

static float divide_or_zero(float value, float divisor)
{
  return divisor == 0.0f ? 0.0f : value / divisor;
}

static float map_component(const NodeMapRange &settings,
                           float value,
                           float from_min,
                           float from_max,
                           float to_min,
                           float to_max,
                           float steps)
{
  float t = divide_or_zero(value - from_min, from_max - from_min);
  switch (settings.interpolation_type) {
    case NODE_MAP_RANGE_STEPPED:
      t = divide_or_zero(std::floor(t * (steps + 1.0f)), steps);
      break;
    case NODE_MAP_RANGE_SMOOTHSTEP:
      t = std::clamp(t, 0.0f, 1.0f);
      t = t * t * (3.0f - 2.0f * t);
      break;
    case NODE_MAP_RANGE_SMOOTHERSTEP:
      t = std::clamp(t, 0.0f, 1.0f);
      t = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
      break;
  }
  const float result = to_min + t * (to_max - to_min);
  return settings.clamp ?
             std::clamp(result, std::min(to_min, to_max), std::max(to_min, to_max)) :
             result;
}

static void map_range(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const auto &settings = *static_cast<const NodeMapRange *>(node->storage);
  const bool vector = settings.data_type == CD_PROP_FLOAT3;
  const int count = settings.interpolation_type == NODE_MAP_RANGE_STEPPED ? 6 : 5;
  float v[6][3] = {};
  for (int i = 0; i < count; i++) {
    if (vector) {
      tex_input_vec(v[i], in[6 + i], p, thread);
    }
    else {
      v[i][0] = tex_input_value(in[i], p, thread);
    }
  }
  for (int i = 0; i < (vector ? 3 : 1); i++) {
    out[i] = map_component(settings, v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]);
  }
}

static void clamp_value(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const float value = tex_input_value(in[0], p, thread);
  float low = tex_input_value(in[1], p, thread);
  float high = tex_input_value(in[2], p, thread);
  if (node->custom1 == NODE_CLAMP_RANGE && low > high) {
    std::swap(low, high);
  }
  *out = std::min(std::max(value, low), high);
}

static void mapping(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float location[3], rotation[3], scale[3], matrix[3][3];
  tex_input_vec(out, in[0], p, thread);
  if (ELEM(node->custom1, NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE)) {
    tex_input_vec(location, in[1], p, thread);
  }
  tex_input_vec(rotation, in[2], p, thread);
  tex_input_vec(scale, in[3], p, thread);
  eul_to_mat3(matrix, rotation);
  if (node->custom1 == NODE_MAPPING_TYPE_TEXTURE) {
    sub_v3_v3(out, location);
    transpose_m3(matrix);
    mul_m3_v3(matrix, out);
  }
  if (ELEM(node->custom1, NODE_MAPPING_TYPE_TEXTURE, NODE_MAPPING_TYPE_NORMAL)) {
    for (int i = 0; i < 3; i++) {
      out[i] = divide_or_zero(out[i], scale[i]);
    }
    if (node->custom1 == NODE_MAPPING_TYPE_NORMAL) {
      mul_m3_v3(matrix, out);
      normalize_v3(out);
    }
    return;
  }
  mul_v3_v3(out, scale);
  mul_m3_v3(matrix, out);
  if (node->custom1 == NODE_MAPPING_TYPE_POINT) {
    add_v3_v3(out, location);
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *call = static_cast<TexCallData *>(data);
  if (node->type_legacy == TEX_NODE_MAP_RANGE) {
    const auto &settings = *static_cast<const NodeMapRange *>(node->storage);
    const int index = settings.data_type == CD_PROP_FLOAT3 ? 1 : 0;
    tex_output(node, execdata, in, out[index], map_range, call);
  }
  else {
    TexFn fn = node->type_legacy == TEX_NODE_CLAMP ? clamp_value : mapping;
    tex_output(node, execdata, in, out[0], fn, call);
  }
}

static void register_adapter(bke::bNodeType &type, UString shader_id)
{
  const bke::bNodeType &shader = *bke::node_type_find(shader_id);
  type.ui_name = shader.ui_name;
  type.ui_description = shader.ui_description;
  type.nclass = shader.nclass;
  type.default_width = shader.default_width;
  type.declare = shader.declare;
  type.draw_buttons = shader.draw_buttons;
  type.initfunc = shader.initfunc;
  type.updatefunc = shader.updatefunc;
  type.storagename = shader.storagename;
  type.freefunc = shader.freefunc;
  type.copyfunc = shader.copyfunc;
  type.exec_fn = exec;
  bke::node_register_type(type);
}

}  // namespace texture_range_mapping

void register_node_type_tex_range_mapping()
{
  static bke::bNodeType clamp, range, mapping;
  tex_node_type_base(&clamp, "TextureNodeClamp"_ustr, TEX_NODE_CLAMP);
  texture_range_mapping::register_adapter(clamp, "ShaderNodeClamp"_ustr);
  tex_node_type_base(&range, "TextureNodeMapRange"_ustr, TEX_NODE_MAP_RANGE);
  texture_range_mapping::register_adapter(range, "ShaderNodeMapRange"_ustr);
  tex_node_type_base(&mapping, "TextureNodeMapping"_ustr, TEX_NODE_MAPPING);
  texture_range_mapping::register_adapter(mapping, "ShaderNodeMapping"_ustr);
}

}  // namespace blender
