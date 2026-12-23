/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <vector>

#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_base_c.hh"
#include "BLI_math_color_c.hh"
#include "BLI_string.hh"

#include "BKE_image.hh"
#include "BKE_image_pack.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_partial_update.hh"

#include "MEM_guardedalloc.h"

#include "NOD_texture.h"

#include "node_texture_util.hh"
#include "node_util.hh"


namespace blender {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.0f, 0.0f, 0.0f, 1.0f},
    {SOCK_FLOAT, N_("Alpha"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_UNSIGNED},
    {-1, ""},
};

/* The node itself has no effect on the classic procedural Output evaluation.
 * Its branch is evaluated explicitly by the bake entry point below. */
static void exec(void * /*data*/,
                 int /*thread*/,
                 bNode * /*node*/,
                 bNodeExecData * /*execdata*/,
                 bNodeStack ** /*in*/,
                 bNodeStack ** /*out*/)
{
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  TexNodeImageOutput *tno = MEM_new<TexNodeImageOutput>("TEX_image_output");
  tno->width = 1024;
  tno->height = 1024;
  tno->z_offset = 0.0f;
  tno->color_space = 1;
  tno->resolution_lock = 1;
  tno->use_float = 1;
  tno->use_alpha = 1;
  tno->update_mode = 0;
  tno->owns_image = 0;
  node->storage = tno;
}

static void copy(bNodeTree *dest_ntree, bNode *dest_node, const bNode *src_node)
{
  node_copy_standard_storage<TexNodeImageOutput>(dest_ntree, dest_node, src_node);
  /* A duplicate node must never overwrite the source node's baked image. */
  static_cast<TexNodeImageOutput *>(dest_node->storage)->owns_image = 0;
}

void register_node_type_tex_image_output()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeImageOutput"_ustr);
  ntype.ui_name = "Image Output";
  ntype.enum_name_legacy = "IMAGE_OUTPUT";
  ntype.nclass = NODE_CLASS_OUTPUT;
  bke::node_type_socket_templates(&ntype, inputs, nullptr);
  ntype.default_width = bke::NodeWidth::_200;
  ntype.initfunc = init;
  bke::node_type_storage(ntype,
                         "TexNodeImageOutput",
                         node_free_standard_storage<TexNodeImageOutput>,
                         copy);
  ntype.exec_fn = exec;
  ntype.no_muting = true;

  bke::node_register_type(ntype);
}

static bool image_is_internal_owned(const Image *image, const TexNodeImageOutput &storage)
{
  return image != nullptr && storage.owns_image != 0 && image->id.lib == nullptr &&
         image->filepath[0] == '\0' &&
         (image->source == IMA_SRC_GENERATED || BKE_image_has_packedfile(image));
}

static bool image_used_by_tree_recursive(const bNodeTree *ntree,
                                         const Image *image,
                                         std::unordered_set<const bNodeTree *> &visited)
{
  if (ntree == nullptr || !visited.insert(ntree).second) {
    return false;
  }
  for (const bNode &node : ntree->nodes) {
    if (node.type_legacy == TEX_NODE_IMAGE && node.id == &image->id) {
      return true;
    }
    if (node.id != nullptr && GS(node.id->name) == ID_NT) {
      if (image_used_by_tree_recursive(
              reinterpret_cast<const bNodeTree *>(node.id), image, visited)) {
        return true;
      }
    }
  }
  return false;
}

static bool image_used_by_tree(const bNodeTree *ntree, const Image *image)
{
  std::unordered_set<const bNodeTree *> visited;
  return image_used_by_tree_recursive(ntree, image, visited);
}

/* -------------------------------------------------------------------- */
/** \name Bake
 * \{ */

bool ntreeTexBakeImageOutput(Main *bmain,
                             bNodeTree *ntree,
                             bNode *node,
                             const int cfra,
                             Image **r_image,
                             char *r_error,
                             const size_t r_error_size)
{
  if (r_image) {
    *r_image = nullptr;
  }
  if (r_error && r_error_size > 0) {
    r_error[0] = '\0';
  }
  if (bmain == nullptr || ntree == nullptr || node == nullptr) {
    if (r_error && r_error_size > 48) {
      BLI_strncpy(r_error, "Invalid bake context", r_error_size);
    }
    return false;
  }
  if (!STREQ(node->idname, "TextureNodeImageOutput") || node->storage == nullptr) {
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Node is not a Texture Node Editor Image Output", r_error_size);
    }
    return false;
  }

  TexNodeImageOutput &storage = *static_cast<TexNodeImageOutput *>(node->storage);
  storage.width = std::clamp(storage.width, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
  storage.height = std::clamp(storage.height, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);

  bNodeSocket *color_socket = static_cast<bNodeSocket *>(node->inputs.first());
  bNodeSocket *alpha_socket = color_socket ? color_socket->next : nullptr;
  if (color_socket == nullptr || alpha_socket == nullptr) {
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Image Output node has invalid sockets", r_error_size);
    }
    return false;
  }

  Image *existing_image = id_cast<Image *>(node->id);
  bool can_update = existing_image && image_is_internal_owned(existing_image, storage);
  const bool node_changed = !can_update;
  if (existing_image && !can_update && image_used_by_tree(ntree, existing_image)) {
    /* The externally assigned image is sampled in this tree: do not bake into it. */
    can_update = false;
  }

  if (can_update && image_used_by_tree(ntree, existing_image)) {
    if (r_error && r_error_size > 128) {
      BLI_strncpy(r_error, "Cannot bake: the output image is sampled by an Image Texture node in this tree", r_error_size);
    }
    return false;
  }

  const int width = storage.width;
  const int height = storage.height;
  const bool use_float = storage.use_float != 0;
  const bool use_alpha = storage.use_alpha != 0;
  const bool non_color = storage.color_space == 1;
  /* Float buffers and packed EXR store scene-linear values. Encode only byte colors. */
  const char *colorspace_name = IMB_colormanagement_srgb_colorspace_name_get();
  if (non_color || use_float) {
    colorspace_name = IMB_colormanagement_role_colorspace_name_get(
        non_color ? COLOR_ROLE_DATA : COLOR_ROLE_SCENE_LINEAR);
  }

  ImBuf *ibuf = IMB_allocImBuf(
      uint(width), uint(height), use_float ? ImBufFlags::FloatData : ImBufFlags::ByteData);
  if (ibuf == nullptr) {
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Failed to allocate image buffer", r_error_size);
    }
    return false;
  }
  ibuf->color_mode = use_alpha ? ImColorMode::RGBA : ImColorMode::RGB;
  if (use_float) {
    IMB_colormanagement_assign_float_colorspace(ibuf, colorspace_name);
    if (use_alpha) {
      /* Keep RGB and alpha independent when reloading packed EXR float data. */
      ibuf->flags |= ImBufFlags::AlphaChannelPacked;
    }
  }
  else {
    IMB_colormanagement_assign_byte_colorspace(ibuf, colorspace_name);
  }

  Tex *owner_tex = (ntree->owner_id != nullptr && GS(ntree->owner_id->name) == ID_TE) ?
                       id_cast<Tex *>(ntree->owner_id) :
                       nullptr;
  if (owner_tex == nullptr) {
    IMB_freeImBuf(ibuf);
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Image Output has no owner texture to materialize", r_error_size);
    }
    return false;
  }

  float *rect_float = use_float ? ibuf->float_data_for_write() : nullptr;
  unsigned char *rect_byte = use_float ? nullptr : ibuf->byte_data_for_write();
  if ((use_float && rect_float == nullptr) || (!use_float && rect_byte == nullptr)) {
    IMB_freeImBuf(ibuf);
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Failed to allocate image pixel storage", r_error_size);
    }
    return false;
  }

  std::vector<float> temp;
  float *pixels = rect_float;
  if (!use_float) {
    temp.resize(size_t(width) * size_t(height) * 4);
    pixels = temp.data();
  }
  if (!tex_texture_result_copy(*owner_tex, *node, cfra, width, height, pixels)) {
    IMB_freeImBuf(ibuf);
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Failed to materialize Image Output texture result", r_error_size);
    }
    return false;
  }

  const bool linear_output = non_color || use_float;
  const bool encode_srgb = !linear_output;
  const size_t count = size_t(width) * size_t(height);
  for (size_t i = 0; i < count; i++) {
    const float *pixel = pixels + i * 4;
    const float alpha = use_alpha ? std::clamp(pixel[3], 0.0f, 1.0f) : 1.0f;
    if (use_float) {
      rect_float[i * 4 + 0] = pixel[0];
      rect_float[i * 4 + 1] = pixel[1];
      rect_float[i * 4 + 2] = pixel[2];
      rect_float[i * 4 + 3] = alpha;
    }
    else {
      rect_byte[i * 4 + 0] = unit_float_to_uchar_clamp(
          encode_srgb ? linearrgb_to_srgb(pixel[0]) : pixel[0]);
      rect_byte[i * 4 + 1] = unit_float_to_uchar_clamp(
          encode_srgb ? linearrgb_to_srgb(pixel[1]) : pixel[1]);
      rect_byte[i * 4 + 2] = unit_float_to_uchar_clamp(
          encode_srgb ? linearrgb_to_srgb(pixel[2]) : pixel[2]);
      rect_byte[i * 4 + 3] = unit_float_to_uchar_clamp(alpha);
    }
  }

  IMB_mark_dirty(ibuf);
  IMB_partial_update_mark_full(ibuf);

  /* Keep pixel data self-contained in the .blend and preserve the image ID when updating. */
  Image *ima = nullptr;
  if (can_update) {
    ima = existing_image;
    BKE_image_replace_imbuf(ima, ibuf);
    IMB_freeImBuf(ibuf);
  }
  else {
    char base_name[MAX_ID_NAME - 2];
    const char *tex_name = "Texture";
    if (ntree->owner_id && ntree->owner_id->name[0] != '\0') {
      tex_name = ntree->owner_id->name + 2;
    }
    SNPRINTF(base_name, "%s_%s", tex_name, node->name);
    ima = BKE_image_add_from_imbuf(bmain, ibuf, base_name);
    IMB_freeImBuf(ibuf);
    if (ima == nullptr) {
      if (r_error && r_error_size > 64) {
        BLI_strncpy(r_error, "Failed to create image data-block", r_error_size);
      }
      return false;
    }
    ID *old_id = node->id;
    node->id = &ima->id;
    if (old_id && old_id != &ima->id) {
      id_us_min(old_id);
    }
  }

  if (ima == nullptr) {
    if (r_error && r_error_size > 64) {
      BLI_strncpy(r_error, "Failed to create or update image", r_error_size);
    }
    return false;
  }

  IMB_colormanagement_colorspace_settings_set(&ima->colorspace_settings, colorspace_name);
  ima->alpha_mode = (use_alpha && (use_float || non_color)) ? IMA_ALPHA_CHANNEL_PACKED :
                                                            IMA_ALPHA_STRAIGHT;
  storage.owns_image = 1;

  if (!BKE_image_pack_buffers(ima, nullptr)) {
    if (r_error && r_error_size > 96) {
      BLI_strncpy(r_error, "Failed to pack generated image into the blend file", r_error_size);
    }
    /* Keep the image data usable even if packing failed. */
  }

  if (node_changed) {
    BKE_ntree_update_tag_node_property(ntree, node);
  }
  BKE_image_signal(bmain, ima, nullptr, IMA_SIGNAL_USER_NEW_IMAGE);
  BKE_main_ensure_invariants(*bmain, ntree->id);

  if (r_image) {
    *r_image = ima;
  }
  return true;
}

/** \} */

}  // namespace blender
