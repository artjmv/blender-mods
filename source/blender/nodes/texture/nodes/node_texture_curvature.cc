/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Height to Curvature for the Texture Node Editor (task AGE01).
 *
 * Sockets:
 * - Height (Float): scalar height field (red channel for Color/Vector links). Default 0.5.
 * - Intensity (Float): contrast of the curvature around 0.5. Clamped to [0, 100], non-finite
 *   values count as 1.
 * - Radius (Float): smoothing radius in pixels for the Smooth algorithm, clamped to [1, 64].
 *   Non-finite values count as 4. Sobel is a fixed 3x3 operator and ignores Radius.
 * - Quality (Int): Smooth algorithm only. Number of samples per axis across the disc, rounded to
 *   an integer in [2, 16]; non-finite values count as 4.
 * - Curvature (Float): output in [0, 1], 1 for convex height features, 0 for concave features
 *   and 0.5 for flat areas.
 *
 * Properties:
 * - algorithm: Smooth (height Laplacian over the disc, Material Maker Smooth Curvature 2
 *   formulation) or Sobel (height to tangent normals with the PBR02 Scharr kernel, then Sobel
 *   divergence of the normal XY components, Substance Designer Curvature Sobel idea).
 * - tileable: wraps the neighbourhood taps across the tile boundaries (Repeat) or clamps them
 *   (Extend).
 *
 * Backends:
 * - CPU (`evaluate`): shared reference in `node_texture_curvature_math.hh`. Uses the real pixel
 *   grid when the consumer provides a resolution (Image Output/Viewer), otherwise the shared
 *   1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Height input is materialized whole and
 *   sampled bilinearly at pixel centers with the GPU04 border rules. Intensity, Radius and
 *   Quality are read at the current pixel center. The emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is not supported there yet and the
 *   existing diagnostic pass-through fallback applies (Height passes through, same policy as
 *   COM01-COM04 and DST01-DST03).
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
#include "node_texture_curvature_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_curvature_node {

using namespace texture_curvature;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Height"), kDefaultHeight, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     kMaxIntensity,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Radius"),
     kDefaultRadius,
     0.0f,
     0.0f,
     0.0f,
     kMinRadius,
     kMaxRadius,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Quality"),
     float(kDefaultQuality),
     0.0f,
     0.0f,
     0.0f,
     float(kMinQuality),
     float(kMaxQuality),
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Curvature")},
    {-1, ""},
};

/* `custom1`: algorithm (0 Smooth, 1 Sobel). `custom2` bit 0: TEX_TILE_ON. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const int algorithm = (node->custom1 == kAlgorithmSobel) ? kAlgorithmSobel :
                                                             kAlgorithmSmooth;
  const float intensity = tex_input_value(in[1], p, thread);
  const float radius = tex_input_value(in[2], p, thread);
  const float quality = tex_input_value(in[3], p, thread);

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
      out[0] = 0.0f;
      return;
    }
  }

  auto fetch = [&](const int px, const int py) -> float {
    if (input_grid != nullptr) {
      const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
      return input_grid->values[base];
    }
    float co[3];
    co[0] = texture_blur::grid_coordinate(px, width);
    co[1] = texture_blur::grid_coordinate(py, height);
    co[2] = grid_z;
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  if (algorithm == kAlgorithmSobel) {
    out[0] = curvature_sobel(fetch, width, height, tileable, center_x, center_y, intensity);
  }
  else {
    out[0] = curvature_smooth(
        fetch, width, height, tileable, center_x, center_y, radius, quality, intensity);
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
  node->custom1 = kAlgorithmSmooth;
  node->custom2 = 0;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "algorithm", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Algorithm"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_curvature_node

void register_node_type_tex_curvature()
{
  using namespace texture_curvature_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeCurvature"_ustr, TEX_NODE_CURVATURE);
  ntype.ui_name = "Height to Curvature";
  ntype.ui_description =
      "Compute height curvature with the Smooth disc Laplacian or the Sobel normal divergence";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
