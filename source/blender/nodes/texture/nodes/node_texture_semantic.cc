/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Display policy of the Texture Viewer (Image Editor) and of the inline Texture Viewer node
 * thumbnails (Texture Node Editor).
 *
 * The policy answers one question: given the value displayed by a texture node tree, which
 * display transform must be used so that data maps are shown technically and color maps are shown
 * with display encoding, independently of the scene color management.
 *
 * The answer is derived from the *semantics* of the value, not from its socket type alone, because
 * texture trees carry data maps in RGBA sockets (channel packing, normal maps, random color IDs)
 * as well as in Float and Vector sockets. The rules are:
 *
 * - Scalar sockets (Float/Int/Boolean) are data.
 * - Vector sockets are coordinates/vectors and are shown as stored values.
 * - Normal outputs are shown in their stored encoding, like a Non-Color normal map.
 * - Image nodes follow the color space of their image: a data image (Non-Color) is data, any
 *   other image is color.
 * - Value sources that are inherently color (procedural patterns, random color IDs are data,
 *   color adjustments with an unlinked input, ...) are color.
 * - Every other node inherits the semantic of its first linked input, so filters, blends and
 *   channel packing keep the semantic of what they process (a blurred height map is still data,
 *   a mixed albedo is still color).
 * - Documented fallback: an RGBA value whose node has no linked input and no explicit semantic is
 *   treated as color, which matches the historical behavior of Blender for node outputs named
 *   "Color". The user can always override the result with the editor's display preference
 *   (#eTexViewerDisplay: Auto, Raw, sRGB, Scene).
 *
 * The policy only decides a draw-time transform. It never touches stored pixels, published
 * values, baking or materialization.
 */

#include <cstring>

#include "BLI_listbase_iterator.hh"

#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "IMB_colormanagement.hh"

#include "BKE_image.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "NOD_texture.h"

namespace blender {

namespace {

/** Maximum depth of the semantic propagation through a node graph. */
constexpr int TEX_SEMANTIC_MAX_DEPTH = 64;

/** First input of \a node that is linked to an enabled link, in socket order. */
const bNodeLink *first_linked_input(const bNode &node)
{
  for (const bNodeSocket &socket : node.inputs) {
    if (!socket.is_available()) {
      continue;
    }
    for (const bNodeLink *link : socket.directly_linked_links()) {
      if (link->fromsock != nullptr && !(link->flag & NODE_LINK_MUTED)) {
        return link;
      }
    }
  }
  return nullptr;
}

/** Semantic of the image color space: data images are data, everything else is color. */
TexOutputSemantic image_semantic(const Image *image)
{
  if (image == nullptr) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }
  if (IMB_colormanagement_space_name_is_data(image->colorspace_settings.name)) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }
  return TEX_OUTPUT_SEMANTIC_COLOR;
}

/** True when the node produces a color value from its own parameters (a color source). */
bool node_is_color_source(const bNode &node)
{
  switch (node.type_legacy) {
    case TEX_NODE_CHECKER:
    case TEX_NODE_BRICKS:
    case TEX_NODE_MIX_RGB:
    case TEX_NODE_VALTORGB:
    case TEX_NODE_CURVE_RGB:
    case TEX_NODE_INVERT:
    case TEX_NODE_HUE_SAT:
    case TEX_NODE_ROTATE:
    case TEX_NODE_TRANSLATE:
    case TEX_NODE_SCALE:
    case TEX_NODE_AT:
    case TEX_NODE_GAMMA:
    case TEX_NODE_BRIGHTCONTRAST:
    case TEX_NODE_LEVELS:
    case TEX_NODE_PROC:
    case TEX_NODE_GPU_TEST:
    case TEX_NODE_MODERN_NOISE:
    case TEX_NODE_MODERN_VORONOI:
    case TEX_NODE_MODERN_GABOR:
    case TEX_NODE_MODERN_WHITE_NOISE:
    case TEX_NODE_MODERN_WAVE:
    case TEX_NODE_MODERN_GRADIENT:
    case TEX_NODE_MODERN_MAGIC:
    case TEX_NODE_MODERN_BRICK:
    case TEX_NODE_MODERN_CHECKER:
      return true;
    default:
      return false;
  }
}

/** True when the node produces a value that is data regardless of its inputs. */
bool node_is_data_source(const bNode &node)
{
  switch (node.type_legacy) {
    /* Random color IDs per region: a data map stored in RGBA. */
    case TEX_NODE_FLOOD_FILL_RANDOM_COLOR:
      return true;
    /* Constant literals are standalone values, not color maps. */
    case TEX_NODE_CONST_BOOLEAN:
    case TEX_NODE_CONST_COLOR:
    case TEX_NODE_CONST_INT:
    case TEX_NODE_CONST_MENU:
    case TEX_NODE_CONST_STRING:
    case TEX_NODE_CONST_VALUE:
    case TEX_NODE_CONST_VECTOR:
      return true;
    default:
      return false;
  }
}

TexOutputSemantic socket_semantic(const bNodeTree *ntree,
                                  const bNodeSocket *socket,
                                  const int depth,
                                  Vector<const bNode *> &instances);

/** Semantic inherited from the first linked input of \a node, or the documented fallback. */
TexOutputSemantic inherited_semantic(const bNodeTree *ntree,
                                     const bNode &node,
                                     const int depth,
                                     Vector<const bNode *> &instances)
{
  if (depth >= TEX_SEMANTIC_MAX_DEPTH) {
    return TEX_OUTPUT_SEMANTIC_COLOR;
  }
  const bNodeLink *link = first_linked_input(node);
  if (link == nullptr) {
    return TEX_OUTPUT_SEMANTIC_COLOR;
  }
  return socket_semantic(ntree, link->fromsock, depth + 1, instances);
}

TexOutputSemantic socket_semantic(const bNodeTree *ntree,
                                  const bNodeSocket *socket,
                                  const int depth,
                                  Vector<const bNode *> &instances)
{
  if (socket == nullptr) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }

  /* Scalar and vector values are data: show stored values. */
  switch (socket->type) {
    case SOCK_FLOAT:
    case SOCK_INT:
    case SOCK_BOOLEAN:
      return TEX_OUTPUT_SEMANTIC_DATA;
    case SOCK_VECTOR:
    case SOCK_ROTATION:
      return TEX_OUTPUT_SEMANTIC_VECTOR;
    case SOCK_RGBA:
      break;
    default:
      return TEX_OUTPUT_SEMANTIC_DATA;
  }

  if (depth >= TEX_SEMANTIC_MAX_DEPTH) {
    return TEX_OUTPUT_SEMANTIC_COLOR;
  }
  const bNode *node = &socket->owner_node();
  /* Follow only the requested output, returning through this particular instance when a
   * group input is reached. The traversal is a single path, never a scan of sibling branches. */
  if (node->is_group() || node->is_group_input()) {
    const bNode *boundary = nullptr;
    if (node->is_group()) {
      const bNodeTree *child = id_cast<bNodeTree *>(node->id);
      if (child != nullptr) {
        child->ensure_topology_cache();
        boundary = child->group_output_node();
        instances.append(node);
      }
    }
    else if (!instances.is_empty()) {
      boundary = instances.pop_last();
    }
    const bNodeSocket *input = boundary ?
                                   boundary->input_by_identifier(socket->identifier_ustr()) :
                                   nullptr;
    if (input && input->is_available()) {
      for (const bNodeLink *link : input->directly_linked_links()) {
        if (link->fromsock && !(link->flag & NODE_LINK_MUTED)) {
          return socket_semantic(&boundary->owner_tree(), link->fromsock, depth + 1, instances);
        }
      }
    }
    return TEX_OUTPUT_SEMANTIC_COLOR;
  }

  switch (node->type_legacy) {
    /* Normal maps and normal math are stored in RGBA, in their own encoding. */
    case TEX_NODE_NORMAL_COMBINE:
    case TEX_NODE_NORMAL_BLEND:
    case TEX_NODE_HEIGHT_TO_NORMAL:
    case TEX_NODE_VALUE_TO_NORMAL:
    case TEX_NODE_NORMAL_INTENSITY:
    case TEX_NODE_NORMAL_FORMAT_CONVERT:
      return TEX_OUTPUT_SEMANTIC_NORMAL;

    /* Output and Viewer nodes publish whatever is linked into them. */
    case TEX_NODE_OUTPUT:
    case TEX_NODE_VIEWER:
      return inherited_semantic(ntree, *node, depth, instances);

    /* A Mix factor or Switch condition controls selection, not the value's encoding. */
    case TEX_NODE_MODERN_MIX:
    case TEX_NODE_MODERN_SWITCH: {
      int index = 0;
      for (const bNodeSocket &input : node->inputs) {
        const int control_count = node->type_legacy == TEX_NODE_MODERN_MIX ? 2 : 1;
        if (index++ < control_count || !input.is_available()) {
          continue;
        }
        for (const bNodeLink *link : input.directly_linked_links()) {
          if (link->fromsock != nullptr && !(link->flag & NODE_LINK_MUTED)) {
            return socket_semantic(ntree, link->fromsock, depth + 1, instances);
          }
        }
      }
      return TEX_OUTPUT_SEMANTIC_COLOR;
    }

    /* Image data follows the color space of the image. */
    case TEX_NODE_IMAGE:
      return image_semantic(id_cast<Image *>(node->id));

    /* Legacy texture data-block node. */
    case TEX_NODE_TEXTURE:
      return tex_texture_semantic_get(id_cast<Tex *>(node->id));

    default:
      break;
  }

  if (node_is_data_source(*node)) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }

  /* A node with a linked input keeps the semantic of what it processes (filters, blends, channel
   * packing, adjustments). This is checked before the color-source table so that a gamma or mix
   * node fed by a data map stays data. */
  if (first_linked_input(*node) != nullptr) {
    return inherited_semantic(ntree, *node, depth, instances);
  }

  if (node_is_color_source(*node)) {
    return TEX_OUTPUT_SEMANTIC_COLOR;
  }

  /* Documented fallback: an unlinked RGBA output without explicit semantic is color. */
  return TEX_OUTPUT_SEMANTIC_COLOR;
}

}  // namespace

TexOutputSemantic tex_socket_semantic_get(const bNodeTree *ntree, const bNodeSocket *socket)
{
  Vector<const bNode *> instances;
  return socket_semantic(ntree, socket, 0, instances);
}

static TexOutputSemantic output_semantic(const bNodeTree *ntree,
                                         const bNode *output,
                                         Vector<const bNode *> &instances)
{
  if (ntree == nullptr || output == nullptr) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }

  ntree->ensure_topology_cache();
  TexOutputContract contract;
  char error[256] = "";
  if (!tex_output_contract_get(ntree, output, contract, error, sizeof(error))) {
    return inherited_semantic(ntree, *output, 0, instances);
  }

  if (contract.kind == TEX_OUTPUT_KIND_IMAGE_OUTPUT) {
    const auto *storage = static_cast<const TexNodeImageOutput *>(output->storage);
    if (storage && storage->color_space != 0) {
      return TEX_OUTPUT_SEMANTIC_DATA;
    }
  }
  if (contract.target_type == SOCK_FLOAT) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }
  if (contract.target_type == SOCK_VECTOR) {
    return TEX_OUTPUT_SEMANTIC_VECTOR;
  }
  /* A separate Alpha input never determines the encoding of the RGB channels. */
  const bNodeSocket *color = output->inputs.first();
  if (color) {
    for (const bNodeLink *link : color->directly_linked_links()) {
      if (link->fromsock && !(link->flag & NODE_LINK_MUTED)) {
        return socket_semantic(ntree, link->fromsock, 0, instances);
      }
    }
  }
  return TEX_OUTPUT_SEMANTIC_COLOR;
}

TexOutputSemantic tex_output_semantic_get(const bNodeTree *ntree, const bNode *output)
{
  Vector<const bNode *> instances;
  return output_semantic(ntree, output, instances);
}

TexOutputSemantic tex_texture_semantic_get(const Tex *texture)
{
  if (texture == nullptr) {
    return TEX_OUTPUT_SEMANTIC_DATA;
  }

  if (texture->nodetree != nullptr) {
    const bNode *output = tex_output_resolve_target(texture->nodetree, nullptr);
    if (output != nullptr) {
      return tex_output_semantic_get(texture->nodetree, output);
    }
  }

  switch (texture->type) {
    case TEX_IMAGE:
      return image_semantic(texture->ima);
    default:
      /* Procedural legacy textures (blend, clouds, marble, ...) generate color. */
      return TEX_OUTPUT_SEMANTIC_COLOR;
  }
}

TexViewerTransform tex_preview_transform(const bNodeTree *tree,
                                         const bNode *target,
                                         const eTexViewerDisplay display,
                                         const Span<const bNode *> instances)
{
  switch (display) {
    case TEX_VIEWER_DISPLAY_RAW:
      return TEX_VIEWER_TRANSFORM_RAW;
    case TEX_VIEWER_DISPLAY_SRGB:
      return TEX_VIEWER_TRANSFORM_SRGB;
    case TEX_VIEWER_DISPLAY_SCENE:
      return TEX_VIEWER_TRANSFORM_SCENE;
    case TEX_VIEWER_DISPLAY_AUTO:
    default:
      break;
  }

  Vector<const bNode *> path(instances);
  switch (output_semantic(tree, target, path)) {
    case TEX_OUTPUT_SEMANTIC_DATA:
    case TEX_OUTPUT_SEMANTIC_NORMAL:
    case TEX_OUTPUT_SEMANTIC_VECTOR:
      return TEX_VIEWER_TRANSFORM_RAW;
    case TEX_OUTPUT_SEMANTIC_COLOR:
    default:
      return TEX_VIEWER_TRANSFORM_SRGB;
  }
}

const char *tex_viewer_transform_name(const TexViewerTransform transform)
{
  switch (transform) {
    case TEX_VIEWER_TRANSFORM_RAW:
      return "RAW";
    case TEX_VIEWER_TRANSFORM_SRGB:
      return "SRGB";
    case TEX_VIEWER_TRANSFORM_SCENE:
    default:
      return "SCENE";
  }
}

}  // namespace blender
