/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_colortools.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_curve_vector {

static void curve(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const float factor = tex_input_value(in[0], p, thread);
  const auto *mapping = static_cast<const CurveMapping *>(node->storage);
  if (node->type_legacy == TEX_NODE_CURVE_FLOAT) {
    const float value = tex_input_value(in[1], p, thread);
    *out = (1.0f - factor) * value + factor * BKE_curvemapping_evaluateF(mapping, 0, value);
    return;
  }
  float value[3], mapped[3];
  tex_input_vec(value, in[1], p, thread);
  BKE_curvemapping_evaluate3F(mapping, mapped, value);
  interp_v3_v3v3(out, value, mapped, factor);
}

static void rotate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float center[3], mat[3][3];
  tex_input_vec(out, in[0], p, thread);
  tex_input_vec(center, in[1], p, thread);
  if (node->custom1 == NODE_VECTOR_ROTATE_TYPE_EULER_XYZ) {
    float euler[3];
    tex_input_vec(euler, in[4], p, thread);
    eul_to_mat3(mat, euler);
  }
  else {
    float axis[3] = {};
    if (node->custom1 == NODE_VECTOR_ROTATE_TYPE_AXIS) {
      tex_input_vec(axis, in[2], p, thread);
    }
    else if (node->custom1 >= NODE_VECTOR_ROTATE_TYPE_AXIS_X &&
             node->custom1 <= NODE_VECTOR_ROTATE_TYPE_AXIS_Z)
    {
      axis[node->custom1 - NODE_VECTOR_ROTATE_TYPE_AXIS_X] = 1.0f;
    }
    axis_angle_to_mat3(mat, axis, tex_input_value(in[3], p, thread));
  }
  if (node->custom2) {
    transpose_m3(mat);
  }
  sub_v3_v3(out, center);
  mul_m3_v3(mat, out);
  add_v3_v3(out, center);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  const bool is_curve = node->type_legacy != TEX_NODE_VECTOR_ROTATE;
  if (is_curve) {
    BKE_curvemapping_init(static_cast<CurveMapping *>(node->storage));
  }
  tex_output(node, execdata, in, out[0], is_curve ? curve : rotate, static_cast<TexCallData *>(data));
}

static void register_adapter(bke::bNodeType &type, UString shader_id)
{
  const bke::bNodeType &shader = *bke::node_type_find(shader_id);
  type.ui_name = shader.ui_name;
  type.ui_description = shader.ui_description;
  type.nclass = shader.nclass;
  type.default_width = shader.default_width;
  type.declare = shader.declare;
  type.initfunc = shader.initfunc;
  type.updatefunc = shader.updatefunc;
  type.draw_buttons = shader.draw_buttons;
  type.storagename = shader.storagename;
  type.copyfunc = shader.copyfunc;
  type.freefunc = shader.freefunc;
  type.exec_fn = exec;
  bke::node_register_type(type);
}

}  // namespace texture_curve_vector

void register_node_type_tex_curve_vector()
{
  static bke::bNodeType scalar, vector, rotation;
  tex_node_type_base(&scalar, "TextureNodeFloatCurve"_ustr, TEX_NODE_CURVE_FLOAT);
  texture_curve_vector::register_adapter(scalar, "ShaderNodeFloatCurve"_ustr);
  tex_node_type_base(&vector, "TextureNodeVectorCurve"_ustr, TEX_NODE_CURVE_VECTOR);
  texture_curve_vector::register_adapter(vector, "ShaderNodeVectorCurve"_ustr);
  tex_node_type_base(&rotation, "TextureNodeVectorRotate"_ustr, TEX_NODE_VECTOR_ROTATE);
  texture_curve_vector::register_adapter(rotation, "ShaderNodeVectorRotate"_ustr);
}

}  // namespace blender
