/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Switch (Texture Editor).
 *
 * Blends between two typed inputs using a float Factor. The data type of the False, True and
 * Output sockets is configurable through the `input_type` RNA enum and stored in #NodeSwitch.
 * The accepted socket types match the Shader Editor Switch: numeric types, String, Menu, Shader,
 * Bundle and Closure. For Float, Vector and Color the output is the linear interpolation of
 * False and True; for Int and Boolean a non-zero Factor selects True. Non-numeric socket types
 * are structural pass-throughs and their value lives on the connected socket. The numeric
 * evaluation rule is shared by the CPU evaluator and the GLSL emitter.
 */

#include <cstring>

#include "MEM_guardedalloc.h"

#include "DNA_node_types.h"

#include "BKE_node.hh"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

namespace texture_switch {

NODE_STORAGE_FUNCS(NodeSwitch)

static bool input_type_is_valid(const eNodeSocketDatatype type)
{
  /* Matches the static socket types accepted by the Texture node tree. */
  return ELEM(type,
              SOCK_FLOAT,
              SOCK_INT,
              SOCK_BOOLEAN,
              SOCK_VECTOR,
              SOCK_RGBA,
              SOCK_STRING,
              SOCK_MENU,
              SOCK_SHADER,
              SOCK_BUNDLE,
              SOCK_CLOSURE);
}

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Factor"_ustr)
      .default_value(0.0f)
      .description(
          "Blend between False and True; continuous types interpolate and discrete types "
          "select True when non-zero");

  const bNodeTree *node_tree = b.tree_or_null();
  const bNode *node = b.node_or_null();
  if (!node_tree || !node) {
    return;
  }

  eNodeSocketDatatype socket_type = node_storage(*node).input_type;
  if (!input_type_is_valid(socket_type)) {
    socket_type = SOCK_FLOAT;
  }

  b.add_input(socket_type, "False"_ustr);
  b.add_input(socket_type, "True"_ustr);
  b.add_output(socket_type, "Output"_ustr).propagate_all();
}

static void init(bNodeTree * /*tree*/, bNode *node)
{
  NodeSwitch *data = MEM_new<NodeSwitch>(__func__);
  data->input_type = SOCK_FLOAT;
  node->storage = data;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "input_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Type"), ICON_NONE);
}

static const bNodeSocket *internally_linked_input(const bNodeTree & /*tree*/,
                                                  const bNode &node,
                                                  const bNodeSocket & /*output_socket*/)
{
  return &node.input_socket(1);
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

static void switch_value(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const eNodeSocketDatatype out_type = node->outputs.first() != nullptr ?
                                          eNodeSocketDatatype(node->outputs.first()->type) :
                                          SOCK_FLOAT;
  const float factor = tex_input_value(in[0], p, thread);

  if (out_type == SOCK_RGBA) {
    float false_value[4];
    float true_value[4];
    tex_input_rgba(false_value, in[1], p, thread);
    tex_input_rgba(true_value, in[2], p, thread);
    for (int i = 0; i < 4; i++) {
      out[i] = false_value[i] + (true_value[i] - false_value[i]) * factor;
    }
    return;
  }
  if (out_type == SOCK_VECTOR) {
    float false_value[3];
    float true_value[3];
    input_vec3(false_value, in[1], p, thread);
    input_vec3(true_value, in[2], p, thread);
    for (int i = 0; i < 3; i++) {
      out[i] = false_value[i] + (true_value[i] - false_value[i]) * factor;
    }
    return;
  }
  if (out_type == SOCK_FLOAT) {
    const float false_value = input_scalar(in[1], p, thread);
    const float true_value = input_scalar(in[2], p, thread);
    out[0] = false_value + (true_value - false_value) * factor;
    return;
  }
  /* Discrete data types (Int, Boolean) select True for a non-zero factor. */
  out[0] = input_scalar(in[factor != 0.0f ? 2 : 1], p, thread);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], switch_value, static_cast<TexCallData *>(data));
}

}  // namespace texture_switch

void register_node_type_tex_switch()
{
  using namespace texture_switch;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeSwitch"_ustr, TEX_NODE_MODERN_SWITCH);
  ntype.ui_name = "Switch";
  ntype.ui_description = "Switch between two inputs";
  ntype.enum_name_legacy = "SWITCH";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = texture_switch::declare;
  ntype.initfunc = texture_switch::init;
  ntype.exec_fn = texture_switch::exec;
  ntype.draw_buttons = texture_switch::draw_buttons;
  ntype.ignore_inferred_input_socket_visibility = true;
  ntype.internally_linked_input = texture_switch::internally_linked_input;
  bke::node_type_storage(ntype,
                         "NodeSwitch",
                         node_free_standard_storage<NodeSwitch>,
                         node_copy_standard_storage<NodeSwitch>);

  bke::node_register_type(ntype);
}

}  // namespace blender
