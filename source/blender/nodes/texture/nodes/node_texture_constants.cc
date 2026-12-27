/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Constant input nodes (Texture Editor).
 *
 * Each node exposes a single editable literal output socket matching the Constant menu of the
 * Shader and Geometry node editors. Numeric constants are evaluated by the CPU delegate and the
 * GPU emitter; string and menu constants store and edit their values on the output socket.
 */

#include "MEM_guardedalloc.h"

#include "DNA_node_types.h"

#include "BKE_node.hh"

#include "BLT_translation.hh"

#include "NOD_node_declaration.hh"
#include "NOD_socket_declarations.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

namespace texture_constants {

static void draw_socket_value(ui::Layout &layout, PointerRNA *socket_ptr)
{
  layout.alignment_set(ui::LayoutAlign::Expand);
  layout.prop(socket_ptr, "default_value", UI_ITEM_NONE, "", ICON_NONE);
}

static void declare_boolean(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Bool>("Boolean"_ustr)
      .default_value(false)
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        draw_socket_value(params.layout, &params.socket_ptr);
      });
}

static void declare_color(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Color>("Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &col = params.layout.column(false);
        template_color_picker(&col, &params.socket_ptr, "default_value", true, false, false, false);
        col.prop(&params.socket_ptr, "default_value", ui::ITEM_R_SLIDER, "", ICON_NONE);
      });
}

static void declare_int(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Int>("Integer"_ustr)
      .default_value(0)
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        draw_socket_value(params.layout, &params.socket_ptr);
      });
}

static void declare_menu(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Menu>("Menu"_ustr)
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        const bNodeSocketValueMenu *default_value =
            params.node.output_socket(0).default_value_typed<bNodeSocketValueMenu>();
        BLI_assert(default_value);
        if (default_value->enum_items) {
          if (default_value->enum_items->items.is_empty()) {
            row.label(IFACE_("No Items"), ICON_NONE);
          }
          else {
            row.prop(&params.socket_ptr, "default_value", UI_ITEM_NONE, "", ICON_NONE);
          }
          return;
        }
        if (default_value->has_conflict()) {
          row.label(IFACE_("Menu Error"), ICON_STATUS_ERROR);
        }
        else {
          row.label(IFACE_("Menu Undefined"), ICON_QUESTION);
        }
      });
}

static void declare_string(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::String>("String"_ustr)
      .default_value("")
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        draw_socket_value(params.layout, &params.socket_ptr);
      });
}

static void declare_value(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Float>("Value"_ustr)
      .default_value(0.0f)
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        draw_socket_value(params.layout, &params.socket_ptr);
      });
}

static void declare_vector(nodes::NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_output<nodes::decl::Vector>("Vector"_ustr)
      .default_value(float3(0.0f))
      .custom_draw([](nodes::CustomSocketDrawParams &params) {
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        params.layout.column(true).prop(
            &params.socket_ptr, "default_value", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
      });
}

static void const_value(float *out,
                        TexParams * /*params*/,
                        bNode *node,
                        bNodeStack ** /*in*/,
                        short /*thread*/)
{
  out[0] = out[1] = out[2] = out[3] = 0.0f;
  const bNodeSocket *socket = node->outputs.first();
  if (socket == nullptr || socket->default_value == nullptr) {
    return;
  }
  switch (node->type_legacy) {
    case TEX_NODE_CONST_BOOLEAN:
      out[0] = static_cast<const bNodeSocketValueBoolean *>(socket->default_value)->value ? 1.0f :
                                                                                           0.0f;
      break;
    case TEX_NODE_CONST_INT:
      out[0] = float(static_cast<const bNodeSocketValueInt *>(socket->default_value)->value);
      break;
    case TEX_NODE_CONST_VALUE:
      if (socket->type == SOCK_MENU) {
        out[0] = float(static_cast<const bNodeSocketValueMenu *>(socket->default_value)->value);
      }
      else {
        out[0] = static_cast<const bNodeSocketValueFloat *>(socket->default_value)->value;
      }
      break;
    case TEX_NODE_CONST_VECTOR: {
      const bNodeSocketValueVector *value = static_cast<const bNodeSocketValueVector *>(
          socket->default_value);
      out[0] = value->value[0];
      out[1] = value->value[1];
      out[2] = value->value[2];
      break;
    }
    case TEX_NODE_CONST_COLOR: {
      const bNodeSocketValueRGBA *value = static_cast<const bNodeSocketValueRGBA *>(
          socket->default_value);
      out[0] = value->value[0];
      out[1] = value->value[1];
      out[2] = value->value[2];
      out[3] = value->value[3];
      break;
    }
    default:
      break;
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], &const_value, static_cast<TexCallData *>(data));
}

template<typename DeclareFn>
static void register_constant(bke::bNodeType &ntype,
                              UString idname,
                              const int legacy_type,
                              const char *ui_name,
                              const char *description,
                              DeclareFn declare)
{
  tex_node_type_base(&ntype, idname, legacy_type);
  ntype.ui_name = ui_name;
  ntype.ui_description = description;
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = declare;
  ntype.exec_fn = exec;
  bke::node_register_type(ntype);
}

}  // namespace texture_constants

void register_node_type_tex_const_boolean()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeBoolean"_ustr,
                                       TEX_NODE_CONST_BOOLEAN,
                                       "Boolean",
                                       "Constant true/false value",
                                       texture_constants::declare_boolean);
}

void register_node_type_tex_const_color()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeColor"_ustr,
                                       TEX_NODE_CONST_COLOR,
                                       "Color",
                                       "Constant RGBA color",
                                       texture_constants::declare_color);
}

void register_node_type_tex_const_int()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeInteger"_ustr,
                                       TEX_NODE_CONST_INT,
                                       "Integer",
                                       "Constant integer value",
                                       texture_constants::declare_int);
}

void register_node_type_tex_const_menu()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeMenu"_ustr,
                                       TEX_NODE_CONST_MENU,
                                       "Menu",
                                       "Constant menu value",
                                       texture_constants::declare_menu);
}

void register_node_type_tex_const_string()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeString"_ustr,
                                       TEX_NODE_CONST_STRING,
                                       "String",
                                       "Constant string value",
                                       texture_constants::declare_string);
}

void register_node_type_tex_const_value()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeValue"_ustr,
                                       TEX_NODE_CONST_VALUE,
                                       "Value",
                                       "Constant floating-point value",
                                       texture_constants::declare_value);
}

void register_node_type_tex_const_vector()
{
  static bke::bNodeType ntype;
  texture_constants::register_constant(ntype,
                                       "TextureNodeVector"_ustr,
                                       TEX_NODE_CONST_VECTOR,
                                       "Vector",
                                       "Constant vector value",
                                       texture_constants::declare_vector);
}

}  // namespace blender
