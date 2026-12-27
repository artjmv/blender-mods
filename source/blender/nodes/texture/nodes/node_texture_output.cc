/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include <algorithm>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"
#include "BLI_listbase.hh"
#include "BLI_string.hh"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"

#include "NOD_socket_declarations.hh"
#include "BKE_texture.h"
#include "NOD_texture.h"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

/* **************** COMPOSITE ******************** */
static void output_declare(nodes::NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  if (!node) {
    return;
  }
  switch (TextureChannel(node->custom2)) {
    case TextureChannel::Float:
      b.add_input<nodes::decl::Float>("Value"_ustr, "Color"_ustr).default_value(0.0f);
      break;
    case TextureChannel::Vector:
      b.add_input<nodes::decl::Vector>("Vector"_ustr, "Color"_ustr)
          .default_value({0.0f, 0.0f, 0.0f});
      break;
    default:
      /* A Color output publishes two independent inputs: Color carries RGB (and the alpha that
       * is kept while Alpha is left open), Alpha replaces channel A only while it is connected.
       * The first socket keeps its legacy identifier "Color" so saved links stay valid. */
      b.add_input<nodes::decl::Color>("Color"_ustr, "Color"_ustr)
          .default_value({0.0f, 0.0f, 0.0f, 1.0f});
      b.add_input<nodes::decl::Float>("Alpha"_ustr, "Alpha"_ustr)
          .min(0.0f)
          .max(1.0f)
          .default_value(1.0f);
      break;
  }
}

/* applies to render pipeline */
static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData * /*execdata*/,
                 bNodeStack **in,
                 bNodeStack ** /*out*/)
{
  TexCallData *cdata = static_cast<TexCallData *>(data);
  TexResult *target = cdata->target;

  if (cdata->output == nullptr) {
    /* Materialization and targeted previews read their own socket stacks. */
    if (cdata->do_preview) {
      return;
    }
  }
  else if (cdata->output != node) {
    return;
  }

  const TextureChannel channel = TextureChannel(node->custom2);
  const eNodeSocketDatatype target_type = channel == TextureChannel::Float ? SOCK_FLOAT :
                                         channel == TextureChannel::Vector ? SOCK_VECTOR :
                                                                             SOCK_RGBA;
  TexParams params;
  params_from_cdata(&params, cdata);
  float value[4];
  tex_input_channel(value, in[0], target_type, &params, cdata->thread);

  if (channel == TextureChannel::Float) {
    target->trgba[0] = target->trgba[1] = target->trgba[2] = value[0];
    target->trgba[3] = 1.0f;
    target->tin = value[0];
  }
  else if (channel == TextureChannel::Vector) {
    copy_v3_v3(target->trgba, value);
    target->trgba[3] = 1.0f;
    target->tin = value[0];
  }
  else {
    copy_v4_v4(target->trgba, value);
    /* Alpha is an independent input of a Color output. A connected Alpha replaces channel A
     * without touching RGB; an open Alpha keeps the alpha carried by the Color input. */
    const bNodeSocket *alpha_socket = node->inputs.last();
    if (alpha_socket != nullptr && alpha_socket != node->inputs.first() &&
        tex_socket_is_connected(alpha_socket))
    {
      const float alpha = tex_input_value(in[1], &params, cdata->thread);
      target->trgba[3] = std::clamp(alpha, 0.0f, 1.0f);
    }
    target->tin = (value[0] + value[1] + value[2]) / 3.0f;
  }
  target->talpha = true;
}

static void unique_name(bNode *node)
{
  TexNodeOutput *tno = static_cast<TexNodeOutput *>(node->storage);
  char new_name[sizeof(tno->name)];
  int new_len = 0;
  int suffix;
  bNode *i;
  const char *name = tno->name;

  new_name[0] = '\0';
  i = node;
  while (i->prev) {
    i = i->prev;
  }
  for (; i; i = i->next) {
    if (i == node || i->type_legacy != TEX_NODE_OUTPUT ||
        !STREQ(name, ((TexNodeOutput *)(i->storage))->name))
    {
      continue;
    }

    if (new_name[0] == '\0') {
      int len = strlen(name);
      if (len >= 4 && sscanf(name + len - 4, ".%03d", &suffix) == 1) {
        new_len = len;
      }
      else {
        suffix = 0;
        new_len = len + 4;
        new_len = std::min<ulong>(new_len, sizeof(tno->name) - 1);
      }

      STRNCPY(new_name, name);
      name = new_name;
    }
    int name_ofs = new_len - 4;
    SNPRINTF(MutableCStr(new_name).drop_front(name_ofs), ".%03d", ++suffix);
  }

  if (new_name[0] != '\0') {
    STRNCPY(tno->name, new_name);
  }
}

static void assign_index(bNode *node)
{
  bNode *tnode;
  int index = 1;

  tnode = node;
  while (tnode->prev) {
    tnode = tnode->prev;
  }

check_index:
  for (; tnode; tnode = tnode->next) {
    if (tnode->type_legacy == TEX_NODE_OUTPUT && tnode != node) {
      if (tnode->custom1 == index) {
        index++;
        tnode = node;
        while (tnode->prev) {
          tnode = tnode->prev;
        }
        goto check_index;
      }
    }
  }

  node->custom1 = index;
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  TexNodeOutput *tno = MEM_new<TexNodeOutput>("TEX_output");
  tno->resolution = 0;
  tno->custom_width = 512;
  tno->custom_height = 512;
  tno->resolution_lock = 1;
  node->storage = tno;

  STRNCPY(tno->name, "Default");
  unique_name(node);
  assign_index(node);
}

const bNode *ntreeTexDefaultOutput(const bNodeTree *ntree)
{
  if (ntree == nullptr) {
    return nullptr;
  }
  const bNode *first = nullptr;
  for (const bNode &node : ntree->nodes) {
    if (node.type_legacy != TEX_NODE_OUTPUT) {
      continue;
    }
    if (first == nullptr) {
      first = &node;
    }
    if (node.custom1 == 1) {
      return &node;
    }
  }
  return first;
}

void ntreeTexResolveResolution(const int resolution,
                               const int custom_width,
                               const int custom_height,
                               int &width,
                               int &height)
{
  if (resolution == -1) {
    const int width_clamped = custom_width > 0 ? custom_width : 512;
    const int height_clamped = custom_height > 0 ? custom_height : 512;
    width = std::clamp(width_clamped, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
    height = std::clamp(height_clamped, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
    return;
  }
  switch (resolution) {
    case 128:
    case 256:
    case 512:
    case 1024:
    case 2048:
    case 4096:
      width = height = resolution;
      return;
    default:
      /* Zero is the legacy/default 512 preset. */
      width = height = 512;
      return;
  }
}

void ntreeTexOutputResolution(const bNode *output, int &width, int &height)
{
  width = height = 512;
  if (output == nullptr || output->type_legacy != TEX_NODE_OUTPUT ||
      output->storage == nullptr)
  {
    return;
  }
  const TexNodeOutput *storage = static_cast<const TexNodeOutput *>(output->storage);
  ntreeTexResolveResolution(
      storage->resolution, storage->custom_width, storage->custom_height, width, height);
}

void ntreeTexTreeResolution(const bNodeTree *ntree,
                            const bNode *preferred_output,
                            int &width,
                            int &height)
{
  const bNode *output = preferred_output;
  if (output == nullptr || output->type_legacy != TEX_NODE_OUTPUT) {
    output = ntreeTexDefaultOutput(ntree);
  }
  ntreeTexOutputResolution(output, width, height);
}

void ntreeTexPreviewSize(const Tex *tex, int &width, int &height)
{
  width = height = 512;
  const bNode *output = BKE_texture_selected_output_node(tex);
  if (output == nullptr) {
    return;
  }
  ntreeTexOutputResolution(output, width, height);
}

static void copy(bNodeTree *dest_ntree, bNode *dest_node, const bNode *src_node)
{
  node_copy_standard_storage<TexNodeOutput>(dest_ntree, dest_node, src_node);
  /* Whole-tree copies (including evaluated IDs) keep the original output mapping. */
  if (dest_node->identifier != src_node->identifier) {
    unique_name(dest_node);
    assign_index(dest_node);
  }
}

static void parameter_declare(nodes::NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  if (!node) {
    return;
  }
  const bool bounded = node->custom3 < node->custom4;
  const float min = bounded ? node->custom3 : -1.0e6f;
  const float max = bounded ? node->custom4 : 1.0e6f;
  switch (TextureChannel(node->custom2)) {
    case TextureChannel::Float:
      b.add_output<nodes::decl::Float>("Value"_ustr, "Parameter"_ustr).min(min).max(max);
      break;
    case TextureChannel::Vector:
      b.add_output<nodes::decl::Vector>("Vector"_ustr, "Parameter"_ustr).min(min).max(max);
      break;
    case TextureChannel::Color:
      b.add_output<nodes::decl::Color>("Color"_ustr, "Parameter"_ustr);
      break;
  }
}

static void parameter_value(float *out, TexParams *, bNode *node, bNodeStack **, short)
{
  const bNodeSocket *socket = node->outputs.first();
  if (!socket || !socket->default_value) {
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    return;
  }
  if (socket->type == SOCK_FLOAT) {
    *out = static_cast<const bNodeSocketValueFloat *>(socket->default_value)->value;
  }
  else if (socket->type == SOCK_VECTOR) {
    copy_v3_v3(out, static_cast<const bNodeSocketValueVector *>(socket->default_value)->value);
  }
  else {
    copy_v4_v4(out, static_cast<const bNodeSocketValueRGBA *>(socket->default_value)->value);
  }
}

static void register_parameter()
{
  static bke::bNodeType type;
  tex_node_type_base(&type, "TextureNodeParameter"_ustr);
  type.ui_name = "Parameter";
  type.ui_description = "Expose an input on each shader instance of this texture";
  type.enum_name_legacy = "PARAMETER";
  type.nclass = NODE_CLASS_INPUT;
  type.declare = parameter_declare;
  type.initfunc = [](bNodeTree *, bNode *node) {
    node->custom2 = short(TextureChannel::Float);
    node->custom4 = 1.0f;
    STRNCPY(node->label, "Parameter");
  };
  type.exec_fn = [](void *data, int, bNode *node, bNodeExecData *execdata, bNodeStack **in,
                    bNodeStack **out) {
    tex_output(node, execdata, in, out[0], parameter_value, static_cast<TexCallData *>(data));
  };
  bke::node_register_type(type);
}

void register_node_type_tex_output()
{
  register_parameter();
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeOutput"_ustr, TEX_NODE_OUTPUT);
  ntype.ui_name = "Output";
  ntype.enum_name_legacy = "OUTPUT";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.default_width = bke::NodeWidth::_160;
  ntype.declare = output_declare;
  ntype.initfunc = init;
  bke::node_type_storage(ntype, "TexNodeOutput", node_free_standard_storage<TexNodeOutput>, copy);
  ntype.exec_fn = exec;

  ntype.flag |= NODE_PREVIEW;
  ntype.no_muting = true;

  bke::node_register_type(ntype);
}

}  // namespace blender
