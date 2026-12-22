/* SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <array>
#include "DNA_node_types.h"

namespace blender {

/* Image Output samples [-1, 1]. Use a fixed reference size for consistent material,
 * preview and bake sampling, even when several consumers use different resolutions. */
inline std::array<float, 2> texture_translate_factor(const bNode &node)
{
  if (node.custom1 == 2) {
    const float width = node.custom3 >= 1.0f ? node.custom3 : 1024.0f;
    const float height = node.custom4 >= 1.0f ? node.custom4 : 1024.0f;
    return {2.0f / width, 2.0f / height};
  }
  return node.custom1 == 1 ? std::array<float, 2>{2.0f, 2.0f} :
                             std::array<float, 2>{1.0f, 1.0f};
}

}  // namespace blender
