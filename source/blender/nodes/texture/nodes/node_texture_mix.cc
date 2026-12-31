/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Mix (Texture Editor).
 *
 * Typed mix node sharing the Shader Editor Mix storage (#NodeShaderMix). The data type
 * (Float, Vector or Color) is configurable through the `data_type` RNA enum. Vector supports
 * a uniform float factor or a per-component vector factor. Color mixes with the full ramp
 * blend mode set and optional result clamping. The same rules are used by the CPU evaluator
 * and the GLSL emitter.
 */

#include <algorithm>
#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_math_vector_c.hh"
#include "BLI_string_utf8.hh"

#include "DNA_material_types.h"
#include "DNA_node_types.h"

#include "BKE_material.hh"
#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

namespace texture_mix {

NODE_STORAGE_FUNCS(NodeShaderMix)

static eNodeSocketDatatype effective_data_type(const NodeShaderMix &storage)
{
  return ELEM(storage.data_type, SOCK_FLOAT, SOCK_VECTOR, SOCK_RGBA) ? storage.data_type :
                                                                       SOCK_FLOAT;
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();

  b.add_input<nodes::decl::Float>("Factor"_ustr, "Factor_Float"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .no_muted_links()
      .description("Amount of mixing between the A and B inputs");
  b.add_input<nodes::decl::Vector>("Factor"_ustr, "Factor_Vector"_ustr)
      .default_value(float3(0.5f))
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .no_muted_links()
      .description("Amount of mixing between the A and B vector inputs");

  b.add_input<nodes::decl::Float>("A"_ustr, "A_Float"_ustr)
      .min(-10000.0f)
      .max(10000.0f)
      .is_default_link_socket()
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the first floating number input");
  b.add_input<nodes::decl::Float>("B"_ustr, "B_Float"_ustr)
      .min(-10000.0f)
      .max(10000.0f)
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the second floating number input");

  b.add_input<nodes::decl::Vector>("A"_ustr, "A_Vector"_ustr)
      .is_default_link_socket()
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the first vector input");
  b.add_input<nodes::decl::Vector>("B"_ustr, "B_Vector"_ustr)
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the second vector input");

  b.add_input<nodes::decl::Color>("A"_ustr, "A_Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .is_default_link_socket()
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the first color input");
  b.add_input<nodes::decl::Color>("B"_ustr, "B_Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Value of the second color input");

  b.add_output<nodes::decl::Float>("Result"_ustr, "Result_Float"_ustr);
  b.add_output<nodes::decl::Vector>("Result"_ustr, "Result_Vector"_ustr);
  b.add_output<nodes::decl::Color>("Result"_ustr, "Result_Color"_ustr);
}

static void init(bNodeTree * /*tree*/, bNode *node)
{
  NodeShaderMix *data = MEM_new<NodeShaderMix>(__func__);
  data->data_type = SOCK_FLOAT;
  data->factor_mode = NODE_MIX_MODE_UNIFORM;
  data->clamp_factor = 1;
  data->clamp_result = 0;
  data->blend_type = MA_RAMP_BLEND;
  node->storage = data;
}

static void update(bNodeTree *ntree, bNode *node)
{
  const NodeShaderMix &storage = node_storage(*node);
  const eNodeSocketDatatype data_type = effective_data_type(storage);

  bNodeSocket *sock_factor = node->inputs.first();
  bNodeSocket *sock_factor_vec = static_cast<bNodeSocket *>(sock_factor->next);

  const bool use_vector_factor = data_type == SOCK_VECTOR &&
                                 storage.factor_mode != NODE_MIX_MODE_UNIFORM;

  bke::node_set_socket_availability(*ntree, *sock_factor, !use_vector_factor);
  bke::node_set_socket_availability(*ntree, *sock_factor_vec, use_vector_factor);

  for (bNodeSocket *socket = sock_factor_vec->next; socket != nullptr; socket = socket->next) {
    bke::node_set_socket_availability(*ntree, *socket, socket->type == data_type);
  }
  for (bNodeSocket *socket = node->outputs.first(); socket != nullptr; socket = socket->next) {
    bke::node_set_socket_availability(*ntree, *socket, socket->type == data_type);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const NodeShaderMix &data = node_storage(*static_cast<const bNode *>(ptr->data));
  layout.prop(ptr, "data_type", UI_ITEM_NONE, "", ICON_NONE);
  switch (effective_data_type(data)) {
    case SOCK_FLOAT:
      break;
    case SOCK_VECTOR:
      layout.prop(ptr, "factor_mode", UI_ITEM_NONE, "", ICON_NONE);
      break;
    case SOCK_RGBA:
      layout.prop(ptr, "blend_type", UI_ITEM_NONE, "", ICON_NONE);
      layout.prop(ptr, "clamp_result", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    default:
      break;
  }
  layout.prop(ptr, "clamp_factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
}

static void label(const bNodeTree * /*ntree*/, const bNode *node, MutableCStr out_label)
{
  const NodeShaderMix &storage = node_storage(*node);
  if (effective_data_type(storage) == SOCK_RGBA) {
    const char *name;
    const char *extra_name = nullptr;
    switch (storage.blend_type) {
      case MA_RAMP_LINEAR_BURN: extra_name = "Linear Burn"; break;
      case MA_RAMP_VIVID_LIGHT: extra_name = "Vivid Light"; break;
      case MA_RAMP_PIN_LIGHT: extra_name = "Pin Light"; break;
      case MA_RAMP_HARD_MIX: extra_name = "Hard Mix"; break;
      case MA_RAMP_HARD_LIGHT: extra_name = "Hard Light"; break;
      case MA_RAMP_ADD_SUB: extra_name = "Add Sub"; break;
      default: break;
    }
    bool enum_label = RNA_enum_name(rna_enum_ramp_blend_items, storage.blend_type, &name);
    if (extra_name != nullptr) {
      name = extra_name;
      enum_label = true;
    }
    if (!enum_label) {
      name = CTX_N_(BLT_I18NCONTEXT_COLOR, "Unknown");
    }
    STRNCPY_UTF8(out_label, CTX_IFACE_(BLT_I18NCONTEXT_COLOR, name));
    return;
  }
  STRNCPY_UTF8(out_label, IFACE_("Mix"));
}

static int ui_class(const bNode *node)
{
  const NodeShaderMix &storage = node_storage(*node);
  switch (effective_data_type(storage)) {
    case SOCK_VECTOR:
      return NODE_CLASS_OP_VECTOR;
    case SOCK_RGBA:
      return NODE_CLASS_OP_COLOR;
    default:
      return NODE_CLASS_CONVERTER;
  }
}

static float input_scalar(bNodeStack *stack, TexParams *p, short thread)
{
  return tex_input_value(stack, p, thread);
}

static void input_vec3(float r_value[3], bNodeStack *stack, TexParams *p, short thread)
{
  if (ELEM(eNodeSocketDatatype(stack->sockettype), SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN)) {
    const float value = tex_input_value(stack, p, thread);
    r_value[0] = r_value[1] = r_value[2] = value;
  }
  else {
    tex_input_vec(r_value, stack, p, thread);
  }
}

static void mix_value(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const NodeShaderMix &storage = node_storage(*node);
  const eNodeSocketDatatype data_type = effective_data_type(storage);
  const bool clamp_factor = storage.clamp_factor != 0;

  if (data_type == SOCK_RGBA) {
    float factor = input_scalar(in[0], p, thread);
    if (clamp_factor) {
      factor = std::clamp(factor, 0.0f, 1.0f);
    }
    float col1[4];
    float col2[4];
    tex_input_rgba(col1, in[6], p, thread);
    tex_input_rgba(col2, in[7], p, thread);
    copy_v4_v4(out, col1);
    ramp_blend(storage.blend_type, out, factor, col2);
    if (storage.clamp_result != 0) {
      clamp_v4(out, 0.0f, 1.0f);
    }
    return;
  }

  if (data_type == SOCK_VECTOR) {
    float factor[3];
    if (storage.factor_mode == NODE_MIX_MODE_UNIFORM) {
      float uniform_factor = input_scalar(in[0], p, thread);
      if (clamp_factor) {
        uniform_factor = std::clamp(uniform_factor, 0.0f, 1.0f);
      }
      factor[0] = factor[1] = factor[2] = uniform_factor;
    }
    else {
      input_vec3(factor, in[1], p, thread);
      if (clamp_factor) {
        for (int i = 0; i < 3; i++) {
          factor[i] = std::clamp(factor[i], 0.0f, 1.0f);
        }
      }
    }
    float value1[3];
    float value2[3];
    input_vec3(value1, in[4], p, thread);
    input_vec3(value2, in[5], p, thread);
    for (int i = 0; i < 3; i++) {
      out[i] = value1[i] + (value2[i] - value1[i]) * factor[i];
    }
    return;
  }

  float factor = input_scalar(in[0], p, thread);
  if (clamp_factor) {
    factor = std::clamp(factor, 0.0f, 1.0f);
  }
  const float value1 = input_scalar(in[2], p, thread);
  const float value2 = input_scalar(in[3], p, thread);
  out[0] = value1 + (value2 - value1) * factor;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  int i = 0;
  for (bNodeSocket *socket = node->outputs.first(); socket != nullptr;
       socket = socket->next, i++)
  {
    if (out[i] != nullptr) {
      tex_output(node, execdata, in, out[i], mix_value, static_cast<TexCallData *>(data));
    }
  }
}

}  // namespace texture_mix

void register_node_type_tex_mix()
{
  using namespace texture_mix;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeMix"_ustr, TEX_NODE_MODERN_MIX);
  ntype.ui_name = "Mix";
  ntype.ui_description = "Mix values by a factor";
  ntype.enum_name_legacy = "MIX";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_mix::declare;
  ntype.initfunc = texture_mix::init;
  ntype.updatefunc = texture_mix::update;
  ntype.exec_fn = texture_mix::exec;
  ntype.draw_buttons = texture_mix::draw_buttons;
  ntype.labelfunc = texture_mix::label;
  ntype.ui_class = texture_mix::ui_class;
  ntype.ignore_inferred_input_socket_visibility = true;
  bke::node_type_storage(ntype,
                         "NodeShaderMix",
                         node_free_standard_storage<NodeShaderMix>,
                         node_copy_standard_storage<NodeShaderMix>);

  bke::node_register_type(ntype);
}

}  // namespace blender
