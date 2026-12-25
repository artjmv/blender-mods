/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Normal to Curvature for the Texture Node Editor.
 *
 * Sockets:
 * - Normal (Color): tangent-space normal map, linear RGBA with Z in the blue channel and the
 *   green channel interpreted according to the Normal Format property. Default (0.5, 0.5, 1).
 * - Intensity (Float): contrast of the curvature around 0.5. Clamped to [0, 100], non-finite
 *   values count as 1.
 * - Curvature (Float): divergence of the tangent normal XY components encoded around 0.5,
 *   clamped to [0, 1]. 1 for convex features, 0 for concave features and 0.5 for flat areas.
 *
 * Properties:
 * - algorithm: Smooth (central-difference normal divergence) or Sobel (3x3 Sobel divergence of
 *   the normalized tangent normals).
 * - normal_format: OpenGL (+Y, green channel up) or DirectX (-Y, green channel down).
 * - tileable: wraps the neighbourhood taps across the tile boundaries (Repeat) or clamps them
 *   (Extend).
 *
 * Backends:
 * - CPU (`evaluate`): shared reference in `node_texture_normal_to_curvature_math.hh`. Uses the
 *   real pixel grid when the consumer provides a resolution (Image Output/Viewer), otherwise the
 *   shared 1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Normal input is materialized whole and
 *   sampled at pixel centers with the GPU04 border rules. Intensity is read at the current pixel
 *   center. The emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is not supported there yet and the
 *   existing diagnostic pass-through fallback applies.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_normal_to_curvature_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_to_curvature_node {

using namespace texture_normal_to_curvature;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Normal"), 0.5f, 0.5f, 1.0f, 1.0f},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     kMaxIntensity,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Curvature")},
    {-1, ""},
};

/* `custom1` bit 0: Normal Format (0 OpenGL, 1 DirectX); bits 1..2: algorithm (0 Smooth, 1
 * Sobel). `custom2` bit 0: TEX_TILE_ON. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  if (in[0]->data == nullptr) {
    /* Unlinked Normal is the flat tangent normal: zero curvature. */
    out[0] = 0.5f;
    return;
  }

  const bool directx = (node->custom1 & 1) != 0;
  const int algorithm = ((node->custom1 >> 1) & 0x3) == kAlgorithmSobel ? kAlgorithmSobel :
                                                                           kAlgorithmSmooth;
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float intensity = tex_input_value(in[1], p, thread);

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = std::clamp(texture_blur::grid_index(p->co[0], width), 0, width - 1);
  const int center_y = std::clamp(texture_blur::grid_index(p->co[1], height), 0, height - 1);

  const float grid_z = p->co[2];
  std::shared_ptr<const TexEvalGridBuffer> input_grid;
  if (p->eval_cache != nullptr) {
    auto fill_input = [&](std::vector<float> &values) -> bool {
      for (int py = 0; py < height; ++py) {
        if (tex_eval_is_cancelled()) {
          return false;
        }
        for (int px = 0; px < width; ++px) {
          float co[3] = {texture_blur::grid_coordinate(px, width),
                         texture_blur::grid_coordinate(py, height),
                         grid_z};
          TexParams np = *p;
          np.co = co;
          np.previewco = co;
          float rgba[4];
          tex_input_rgba(rgba, in[0], &np, thread);
          const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
          values[base + 0] = rgba[0];
          values[base + 1] = rgba[1];
          values[base + 2] = rgba[2];
          values[base + 3] = rgba[3];
        }
      }
      return true;
    };
    input_grid = tex_eval_grid_get(p->eval_cache,
                                   node,
                                   TEX_EVAL_GRID_RGBA,
                                   width,
                                   height,
                                   p->resolution_x,
                                   p->resolution_y,
                                   p->cfra,
                                   grid_z,
                                   fill_input,
                                   4);
    if (input_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = 0.5f;
      return;
    }
  }

  auto fetch = [&](const int px, const int py, float rgba[4]) {
    if (input_grid != nullptr) {
      const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
      rgba[0] = input_grid->values[base + 0];
      rgba[1] = input_grid->values[base + 1];
      rgba[2] = input_grid->values[base + 2];
      rgba[3] = input_grid->values[base + 3];
      return;
    }
    float co[3] = {texture_blur::grid_coordinate(px, width),
                   texture_blur::grid_coordinate(py, height),
                   grid_z};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    tex_input_rgba(rgba, in[0], &np, thread);
  };

  if (algorithm == kAlgorithmSobel) {
    out[0] = curvature_sobel(
        fetch, width, height, tileable, center_x, center_y, directx, intensity);
  }
  else {
    out[0] = curvature_smooth(
        fetch, width, height, tileable, center_x, center_y, directx, intensity);
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], evaluate, static_cast<TexCallData *>(data));
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = kAlgorithmSmooth << 1;
  node->custom2 = 0;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "algorithm", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Algorithm"), ICON_NONE);
  layout.prop(ptr, "normal_format", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Normal Format"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_normal_to_curvature_node

void register_node_type_tex_normal_to_curvature()
{
  using namespace texture_normal_to_curvature_node;
  static bke::bNodeType ntype;

  tex_node_type_base(
      &ntype, "TextureNodeNormalToCurvature"_ustr, TEX_NODE_NORMAL_TO_CURVATURE);
  ntype.ui_name = "Normal to Curvature";
  ntype.ui_description =
      "Compute normal map curvature as the divergence of the tangent normal XY components";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
