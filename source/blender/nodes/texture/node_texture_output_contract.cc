/* SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 * Published output contract and single cached texture evaluation result.
 *
 * Consumers (Viewer, Image Output, material materialization, CPU/GPU backends) must obtain the
 * output description and the evaluated pixels through these entry points so they never need to
 * know how the output nodes store their settings or how the graph is executed.
 */

#include <cstdint>
#include <cstring>

#include <algorithm>
#include <cstdio>
#include <string>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_listbase_wrapper.hh"
#include "BLI_math_base.hh"
#include "BLI_string.hh"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_texture.h"
#include "NOD_texture.h"

#include "node_texture_profiler.hh"
#include "node_texture_util.hh"

namespace blender {

namespace {

bool output_node_is_supported(const bNode *node)
{
  if (node == nullptr || node->idname == nullptr) {
    return false;
  }
  return STREQ(node->idname, "TextureNodeOutput") ||
         STREQ(node->idname, "TextureNodeImageOutput") ||
         STREQ(node->idname, "TextureNodeViewer");
}

bool output_node_is_image_output(const bNode *node)
{
  return node != nullptr && node->idname != nullptr && STREQ(node->idname, "TextureNodeImageOutput");
}

bool output_node_is_viewer(const bNode *node)
{
  return node != nullptr && node->idname != nullptr && STREQ(node->idname, "TextureNodeViewer");
}

bool output_node_is_classic(const bNode *node)
{
  return node != nullptr && node->idname != nullptr && STREQ(node->idname, "TextureNodeOutput");
}

uint64_t hash_bytes(uint64_t hash, const void *data, size_t size)
{
  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < size; i++) {
    hash ^= uint64_t(bytes[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

uint64_t hash_u32(uint64_t hash, uint32_t value)
{
  return hash_bytes(hash, &value, sizeof(value));
}

bool node_is_tileable(const bNode &node)
{
  if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX &&
      node.storage != nullptr)
  {
    const Tex &tex = *static_cast<const Tex *>(node.storage);
    return (tex.tile_flags & TEX_TILE_ON) != 0 &&
           ((tex.tile_flags & (TEX_TILE_X_OFF | TEX_TILE_Y_OFF)) !=
            (TEX_TILE_X_OFF | TEX_TILE_Y_OFF));
  }
  if (node.type_legacy >= TEX_NODE_MODERN_FIRST &&
      node.type_legacy < TEX_NODE_MODERN_MAX)
  {
    if (node.type_legacy == TEX_NODE_MODERN_WHITE_NOISE) {
      return (node.custom2 & TEX_TILE_ON) != 0;
    }
    if (ELEM(node.type_legacy, TEX_NODE_MODERN_SWITCH, TEX_NODE_MODERN_MIX)) {
      return false;
    }
    if (node.storage != nullptr) {
      const NodeTexBase &base = *static_cast<const NodeTexBase *>(node.storage);
      return (int(base.tile_flags) & TEX_TILE_ON) != 0;
    }
  }
  if (node.type_legacy == TEX_NODE_GPU_TEST) {
    return (node.custom1 & 1) != 0;
  }
  if (node.type_legacy == TEX_NODE_PATTERN_MAKER) {
    /* The cell grid wraps every cell-local coordinate, so the output is always periodic. */
    return true;
  }
  if (node.type_legacy == TEX_NODE_BLUR || node.type_legacy == TEX_NODE_BILATERAL_BLUR ||
      node.type_legacy == TEX_NODE_DILATE_ERODE || node.type_legacy == TEX_NODE_FILTER ||
      node.type_legacy == TEX_NODE_WARP || node.type_legacy == TEX_NODE_DIRECTIONAL_WARP ||
      node.type_legacy == TEX_NODE_MULTI_DIRECTIONAL_WARP ||
      node.type_legacy == TEX_NODE_SLOPE_BLUR ||
      node.type_legacy == TEX_NODE_DISTANCE_TRANSFORM ||
      node.type_legacy == TEX_NODE_BEVEL ||
      node.type_legacy == TEX_NODE_EDGE_DETECT ||
      node.type_legacy == TEX_NODE_HEIGHT_TO_NORMAL ||
      node.type_legacy == TEX_NODE_VALUE_TO_NORMAL ||
      node.type_legacy == TEX_NODE_VALUE_TO_AO ||
      node.type_legacy == TEX_NODE_NORMAL_TO_AO ||
      node.type_legacy == TEX_NODE_NORMAL_TO_HEIGHT ||
      node.type_legacy == TEX_NODE_DIRT ||
      node.type_legacy == TEX_NODE_EDGE_WEAR ||
      node.type_legacy == TEX_NODE_CURVATURE ||
      node.type_legacy == TEX_NODE_NORMAL_TO_CURVATURE ||
      node.type_legacy == TEX_NODE_FLOOD_FILL ||
      node.type_legacy == TEX_NODE_FLOOD_FILL_RANDOM_COLOR ||
      node.type_legacy == TEX_NODE_FLOOD_FILL_GRADIENT ||
      node.type_legacy == TEX_NODE_SCATTER)
  {
    /* Tileable flag stored in `custom2` with the same bit layout as the modern nodes. */
    return (node.custom2 & TEX_TILE_ON) != 0;
  }
  return false;
}

const bNodeSocket *output_input_socket(const bNode &output_node, const char *identifier)
{
  for (const bNodeSocket &socket : output_node.inputs) {
    if (socket.identifier != nullptr && STREQ(socket.identifier, identifier)) {
      return &socket;
    }
  }
  return nullptr;
}

bool output_channel_is_connected(const bNode &output_node, const char *identifier)
{
  return tex_socket_is_connected(output_input_socket(output_node, identifier));
}

}  // namespace

bool tree_is_tileable(const bNodeTree &ntree)
{
  for (const bNode &node : ntree.nodes) {
    if (node_is_tileable(node)) {
      return true;
    }
  }
  return false;
}

const bNode *tex_output_resolve_target(const bNodeTree *ntree, const bNode *preferred)
{
  if (ntree == nullptr) {
    return nullptr;
  }
  if (output_node_is_supported(preferred)) {
    return preferred;
  }
  /* The selected output belongs to the shared texture resource. */
  if (ntree->owner_id != nullptr && GS(ntree->owner_id->name) == ID_TE) {
    const Tex *texture = reinterpret_cast<const Tex *>(ntree->owner_id);
    if (texture->nodetree == ntree) {
      const bNode *selected = BKE_texture_selected_output_node(texture);
      if (output_node_is_supported(selected)) {
        return selected;
      }
    }
  }
  /* Active node first: it is what the Image Editor displays. */
  const bNode *active = bke::node_get_active(const_cast<bNodeTree &>(*ntree));
  if (output_node_is_supported(active)) {
    return active;
  }
  const bNode *fallback = ntreeTexDefaultOutput(ntree);
  if (output_node_is_supported(fallback)) {
    return fallback;
  }
  return nullptr;
}

bool tex_output_contract_get(const bNodeTree *ntree,
                             const bNode *output_node,
                             TexOutputContract &r_contract,
                             char *r_error,
                             size_t r_error_size)
{
  r_contract = TexOutputContract();
  if (ntree == nullptr) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, "Texture has no node tree", r_error_size);
    }
    return false;
  }
  const bNode *node = tex_output_resolve_target(ntree, output_node);
  if (!output_node_is_supported(node)) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, output_node == nullptr ? "No supported output node in texture" :
                                                    "Node is not an output of this texture",
                  r_error_size);
    }
    return false;
  }
  /* The resolved node must belong to this tree. */
  bool owned = false;
  for (const bNode &iter : ntree->nodes) {
    if (&iter == node) {
      owned = true;
      break;
    }
  }
  if (!owned) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, "Output node does not belong to this texture", r_error_size);
    }
    return false;
  }

  r_contract.node = const_cast<bNode *>(node);
  r_contract.identifier = node->identifier;
  r_contract.output_index = node->custom1;
  BLI_strncpy(r_contract.name, node->name, sizeof(r_contract.name));
  r_contract.x_min = -1.0f;
  r_contract.x_max = 1.0f;
  r_contract.y_min = -1.0f;
  r_contract.y_max = 1.0f;
  r_contract.edge_x = TEX_OUTPUT_EDGE_CLIP;
  r_contract.edge_y = TEX_OUTPUT_EDGE_CLIP;
  r_contract.tileable = tree_is_tileable(*ntree);

  if (output_node_is_image_output(node)) {
    r_contract.kind = TEX_OUTPUT_KIND_IMAGE_OUTPUT;
    r_contract.interpolation = TEX_OUTPUT_INTERP_BILINEAR;
    r_contract.target_type = SOCK_RGBA;
    r_contract.channel = int(TextureChannel::Color);
    const TexNodeImageOutput *storage = static_cast<const TexNodeImageOutput *>(node->storage);
    if (storage != nullptr) {
      r_contract.width = std::clamp(storage->width, 1, 4096);
      r_contract.height = std::clamp(storage->height, 1, 4096);
      r_contract.resolution_locked = storage->resolution_lock != 0;
      r_contract.has_custom_resolution = true;
      r_contract.z_offset = storage->z_offset;
      r_contract.has_alpha = storage->use_alpha != 0;
      r_contract.alpha_mode = r_contract.has_alpha ? TEX_OUTPUT_ALPHA_STRAIGHT :
                                                     TEX_OUTPUT_ALPHA_NONE;
      r_contract.pixel_format = storage->use_float ? TEX_OUTPUT_PIXEL_FLOAT :
                                                    TEX_OUTPUT_PIXEL_BYTE;
      /* Byte images tagged sRGB receive an sRGB-encoded buffer. Float images stay scene-linear
       * (their colorspace metadata is what tells the image pipeline how to interpret them), and
       * Non-Color byte outputs carry linear data without an sRGB encode. */
      const bool byte_output = !storage->use_float;
      const bool srgb_requested = storage->color_space == 0;
      r_contract.encode_srgb = byte_output && srgb_requested;
      r_contract.scene_linear = !r_contract.encode_srgb;
      r_contract.owns_image = storage->owns_image != 0;
    }
    else {
      r_contract.width = 1024;
      r_contract.height = 1024;
      r_contract.z_offset = 0.0f;
    }
  }
  else if (output_node_is_viewer(node)) {
    r_contract.kind = TEX_OUTPUT_KIND_VIEWER;
    r_contract.width = 512;
    r_contract.height = 512;
    r_contract.resolution_locked = false;
    r_contract.has_custom_resolution = false;
    r_contract.z_offset = 0.0f;
    r_contract.channel = int(TextureChannel::Color);
    r_contract.target_type = SOCK_RGBA;
    r_contract.has_alpha = true;
    r_contract.alpha_mode = TEX_OUTPUT_ALPHA_STRAIGHT;
    r_contract.pixel_format = TEX_OUTPUT_PIXEL_FLOAT;
    r_contract.scene_linear = true;
    r_contract.encode_srgb = false;
    r_contract.interpolation = TEX_OUTPUT_INTERP_BILINEAR;
  }
  else {
    r_contract.kind = TEX_OUTPUT_KIND_OUTPUT;
    int width = 0;
    int height = 0;
    ntreeTexTreeResolution(ntree, node, width, height);
    r_contract.width = std::clamp(width > 0 ? width : 512, 1, 4096);
    r_contract.height = std::clamp(height > 0 ? height : 512, 1, 4096);
    const TexNodeOutput *storage = static_cast<const TexNodeOutput *>(node->storage);
    r_contract.resolution_locked = storage != nullptr && storage->resolution_lock != 0;
    r_contract.has_custom_resolution = true;
    TextureChannel channel = TextureChannel(node->custom2);
    if (channel != TextureChannel::Color && channel != TextureChannel::Float &&
        channel != TextureChannel::Vector)
    {
      channel = TextureChannel::Color;
    }
    r_contract.channel = int(channel);
    r_contract.target_type = channel == TextureChannel::Float ? SOCK_FLOAT :
                             channel == TextureChannel::Vector ? SOCK_VECTOR :
                                                                 SOCK_RGBA;
    r_contract.z_offset = 0.0f;
    r_contract.has_alpha = channel == TextureChannel::Color;
    r_contract.alpha_mode = r_contract.has_alpha ? TEX_OUTPUT_ALPHA_STRAIGHT :
                                                   TEX_OUTPUT_ALPHA_NONE;
    r_contract.pixel_format = TEX_OUTPUT_PIXEL_FLOAT;
    r_contract.scene_linear = true;
    r_contract.encode_srgb = false;
    r_contract.interpolation = TEX_OUTPUT_INTERP_BILINEAR;
  }

  if (r_contract.tileable && r_contract.kind != TEX_OUTPUT_KIND_IMAGE_OUTPUT) {
    r_contract.edge_x = TEX_OUTPUT_EDGE_REPEAT;
    r_contract.edge_y = TEX_OUTPUT_EDGE_REPEAT;
  }
  return true;
}

uint64_t tex_output_contract_digest(const TexOutputContract &contract)
{
  uint64_t hash = 1469598103934665603ULL;
  hash = hash_u32(hash, uint32_t(contract.kind));
  hash = hash_u32(hash, uint32_t(contract.identifier));
  hash = hash_u32(hash, uint32_t(contract.output_index));
  hash = hash_bytes(hash, contract.name, std::strlen(contract.name));
  hash = hash_u32(hash, uint32_t(contract.width));
  hash = hash_u32(hash, uint32_t(contract.height));
  hash = hash_u32(hash, contract.resolution_locked ? 1u : 0u);
  hash = hash_u32(hash, contract.has_custom_resolution ? 1u : 0u);
  hash = hash_bytes(hash, &contract.x_min, sizeof(float));
  hash = hash_bytes(hash, &contract.x_max, sizeof(float));
  hash = hash_bytes(hash, &contract.y_min, sizeof(float));
  hash = hash_bytes(hash, &contract.y_max, sizeof(float));
  hash = hash_bytes(hash, &contract.z_offset, sizeof(float));
  hash = hash_u32(hash, uint32_t(contract.channel));
  hash = hash_u32(hash, uint32_t(contract.target_type));
  hash = hash_u32(hash, uint32_t(contract.edge_x));
  hash = hash_u32(hash, uint32_t(contract.edge_y));
  hash = hash_u32(hash, uint32_t(contract.interpolation));
  hash = hash_u32(hash, contract.tileable ? 1u : 0u);
  hash = hash_u32(hash, contract.has_alpha ? 1u : 0u);
  hash = hash_u32(hash, uint32_t(contract.alpha_mode));
  hash = hash_u32(hash, uint32_t(contract.pixel_format));
  hash = hash_u32(hash, contract.scene_linear ? 1u : 0u);
  hash = hash_u32(hash, contract.encode_srgb ? 1u : 0u);
  /* owns_image describes how an Image Output stores its baked image, not the evaluated
   * result; it changes as a side effect of baking and must not invalidate cached pixels. */
  return hash;
}

Vector<TexPublishedSocket> tex_published_sockets_get(const Tex *texture, const int output_id)
{
  Vector<TexPublishedSocket> sockets;

  auto append = [&](const bNode *output_node,
                    const short type,
                    const bool alpha,
                    const std::string &name,
                    const char *identifier) {
    sockets.append(TexPublishedSocket{});
    TexPublishedSocket &socket = sockets.last();
    socket.output_node = output_node;
    socket.type = type;
    socket.alpha = alpha;
    BLI_strncpy(socket.name, name.c_str(), sizeof(socket.name));
    BLI_strncpy(socket.identifier, identifier, sizeof(socket.identifier));
  };

  auto append_legacy = [&]() {
    append(nullptr, SOCK_RGBA, false, "Color", "Color");
    append(nullptr, SOCK_FLOAT, false, "Value", "Value");
    append(nullptr, SOCK_FLOAT, true, "Alpha", "Alpha");
  };

  if (texture == nullptr || texture->type != TEX_NODES || texture->nodetree == nullptr) {
    append_legacy();
    return sockets;
  }

  const bNode *selected = nullptr;
  if (output_id != 0) {
    for (const bNode &node : texture->nodetree->nodes) {
      if (node.identifier == output_id && node.type_legacy == TEX_NODE_OUTPUT) {
        selected = &node;
        break;
      }
    }
  }


  /* Default: publish every connected channel of every classic Output of the tree
   * simultaneously. A channel is published only while its source input carries a link, so an
   * unused output input never shows up as a socket on the consumer node. Names are made unique
   * across the published set; identifiers stay tied to the Output node identifier. */
  Vector<std::string> used_names;
  auto unique_name = [&](const std::string &base) {
    std::string candidate = base.empty() ? "Output" : base;
    if (std::find(used_names.begin(), used_names.end(), candidate) == used_names.end()) {
      used_names.append(candidate);
      return candidate;
    }
    for (int suffix = 1; suffix < 10000; suffix++) {
      char tail[16];
      std::snprintf(tail, sizeof(tail), ".%03d", suffix);
      candidate = base + tail;
      if (std::find(used_names.begin(), used_names.end(), candidate) == used_names.end()) {
        used_names.append(candidate);
        return candidate;
      }
    }
    used_names.append(candidate);
    return candidate;
  };

  for (const bNode &node : texture->nodetree->nodes) {
    if (node.type_legacy != TEX_NODE_OUTPUT) {
      continue;
    }
    if (selected && selected != &node) {
      continue;
    }
    char main_id[64];
    std::snprintf(main_id, sizeof(main_id), "tex_output_%d", node.identifier);
    switch (TextureChannel(node.custom2)) {
      case TextureChannel::Float:
        if (output_channel_is_connected(node, "Color")) {
          const std::string main_name = unique_name(node.name);
          append(&node, SOCK_FLOAT, false, selected ? "Value" : main_name, main_id);
        }
        break;
      case TextureChannel::Vector:
        if (output_channel_is_connected(node, "Color")) {
          const std::string main_name = unique_name(node.name);
          append(&node, SOCK_VECTOR, false, selected ? "Vector" : main_name, main_id);
        }
        break;
      case TextureChannel::Color:
      default: {
        const bool main_connected = output_channel_is_connected(node, "Color");
        const bool alpha_connected = output_channel_is_connected(node, "Alpha");
        if (!main_connected && !alpha_connected) {
          break;
        }
        const std::string main_name = unique_name(node.name);
        if (main_connected) {
          append(&node, SOCK_RGBA, false, selected ? "Color" : main_name, main_id);
        }
        if (alpha_connected) {
          char alpha_id[64];
          std::snprintf(alpha_id, sizeof(alpha_id), "tex_output_%d_alpha", node.identifier);
          append(&node,
                 SOCK_FLOAT,
                 true,
                 selected ? "Alpha" : unique_name(main_name + "_Alpha"),
                 alpha_id);
        }
        break;
      }
    }
  }
  return sockets;
}

bool tex_texture_result_get(const Tex &texture,
                            const bNode *output,
                            int cfra,
                            int width,
                            int height,
                            float z_offset,
                            TexTextureResult &r_result)
{
  r_result = TexTextureResult();
  if (texture.nodetree == nullptr) {
    BLI_strncpy(r_result.error, "Texture has no node tree", sizeof(r_result.error));
    return false;
  }
  const bNodeTree &ntree = *texture.nodetree;
  TexProfilerEvalSession prof_eval("Texture Result Evaluation",
                                    ntree.id.name,
                                    "Texture Output (materialization)");
  TexOutputContract contract;
  if (!tex_output_contract_get(&ntree, output, contract, r_result.error,
                               sizeof(r_result.error)))
  {
    prof_eval.mark_error();
    return false;
  }
  const bNode *target = contract.node;
  r_result.contract = contract;
  r_result.output_node = target;
  r_result.tree_state = ntreeTexBranchState(&ntree, target->identifier, false);
  r_result.width = width > 0 ? std::clamp(width, 1, 4096) : contract.width;
  r_result.height = height > 0 ? std::clamp(height, 1, 4096) : contract.height;
  r_result.cfra = cfra;
  r_result.z_offset = z_offset != 0.0f ? z_offset : contract.z_offset;
  r_result.revision = tex_output_contract_digest(contract) ^
                      (uint64_t(r_result.tree_state) << 1) ^ (uint64_t(cfra) << 33) ^
                      (uint64_t(uint32_t(r_result.width)) << 17) ^
                      uint64_t(uint32_t(r_result.height)) ^
                      tex_material_tree_dependency_state(ntree);

  r_result.revision = hash_bytes(r_result.revision, &r_result.z_offset, sizeof(float));
  r_result.revision = hash_u32(r_result.revision, uint32_t(tex_eval_backend_setting()));

  TexMaterializedOutput materialized;
  char error[256] = "";
  if (!tex_material_materialize_output(texture, *target, cfra, r_result.width,
                                       r_result.height, r_result.z_offset, materialized,
                                       error, sizeof(error)))
  {
    BLI_strncpy(r_result.error, error[0] != '\0' ? error :
                                               "Failed to materialize texture output result",
                sizeof(r_result.error));
    prof_eval.mark_error();
    return false;
  }
  r_result.image = materialized.image;
  r_result.image_user = materialized.image_user;
  r_result.backend_used = materialized.backend_used;
  r_result.fallback_reason = materialized.fallback_reason;
  r_result.valid = r_result.image != nullptr;
  return r_result.valid;
}

void tex_texture_result_clear()
{
  tex_material_cache_clear();
}

}  // namespace blender
