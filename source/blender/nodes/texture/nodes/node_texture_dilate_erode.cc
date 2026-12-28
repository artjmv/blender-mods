/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Dilate/Erode morphological filter for the Texture Node Editor (task COM03), inspired by the
 * Dilate/Erode node of the compositor (`CompositorNodeDilateErode`) and by Substance Designer.
 *
 * Sockets:
 * - Mask (Float): grayscale mask, continuous or binary.
 * - Distance (Float, relative UV): positive dilates, negative erodes, zero is the identity.
 *   A value of 1.0 spans the full tile along the axis; the evaluator converts it per axis.
 * - Falloff Size (Float, relative UV, visible for Threshold): width of the anti-aliased
 *   threshold band. Hidden (SOCK_UNAVAIL) for the other methods.
 *
 * Properties:
 * - method: Step, Distance, Threshold or Feather (compositor Dilate/Erode methods).
 * - falloff: proportional falloff curve used by Feather (named like the compositor falloff).
 * - tileable: wraps sampling across the tile boundaries instead of clamping to the border.
 *
 * Backends:
 * - CPU (`evaluate` below): classic per-coordinate evaluator on the same 1024x1024 reference
 *   grid as COM01/COM02, using the shared algorithms in `node_texture_dilate_erode_math.hh`.
 * - GPU compute: classified `OpClass::Global`; the pass samples the materialized Mask image
 *   through the GPU04 sampling library and emits a GLSL mirror of the same algorithms.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is rejected there until GPU06
 *   materialization, exactly like COM01/COM02.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_dilate_erode_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_dilate_erode_node {

using texture_dilate_erode::FalloffType;
using texture_dilate_erode::Method;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Distance"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -texture_dilate_erode::kMaxDistanceUV,
     texture_dilate_erode::kMaxDistanceUV,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Falloff Size"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_dilate_erode::kMaxFalloffUV,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Mask")},
    {-1, ""},
};

/* `custom1` packs the method in its low bits and the Feather falloff curve above them via the
 * shared helpers of `node_texture_dilate_erode_math.hh` (also used by the GPU code generator). */

static int method_of(const bNode *node)
{
  return texture_dilate_erode::unpack_method(node->custom1);
}

static int falloff_of(const bNode *node)
{
  return texture_dilate_erode::unpack_falloff(node->custom1);
}

/** Falloff Size is only meaningful for the Threshold method. */
static bool falloff_size_visible(const bNode *node)
{
  return method_of(node) == int(Method::Threshold);
}

static void apply_socket_visibility(bNode *node)
{
  int index = 0;
  for (bNodeSocket *sock = node->inputs.first(); sock != nullptr;
       sock = sock->next, index++)
  {
    if (index == 2) {
      if (falloff_size_visible(node)) {
        sock->flag &= ~SOCK_UNAVAIL;
      }
      else {
        sock->flag |= SOCK_UNAVAIL;
      }
    }
  }
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_dilate_erode;

  const int method = method_of(node);
  const int falloff_type = falloff_of(node);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float distance = clamp_distance(tex_input_value(in[1], p, thread));
  const float falloff_size = clamp_falloff(tex_input_value(in[2], p, thread));

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01/COM02/COM04. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  std::shared_ptr<const TexEvalGridBuffer> input_grid;
  if (method == int(Method::Distance) && distance != 0.0f && p->eval_cache != nullptr) {
    auto fill_input = [&](std::vector<float> &values) -> bool {
      for (int py = 0; py < height; ++py) {
        if (tex_eval_is_cancelled()) {
          return false;
        }
        float co[3] = {p->co[0], texture_blur::grid_coordinate(py, height), p->co[2]};
        for (int px = 0; px < width; ++px) {
          co[0] = texture_blur::grid_coordinate(px, width);
          TexParams np = *p;
          np.co = co;
          np.previewco = co;
          float rgba[4];
          tex_input_rgba(rgba, in[0], &np, thread);
          values[size_t(py) * size_t(width) + size_t(px)] = rgba[0];
        }
      }
      return true;
    };
    input_grid = tex_eval_grid_get(p->eval_cache,
                                   node,
                                   TEX_EVAL_GRID_COLOR,
                                   width,
                                   height,
                                   p->resolution_x,
                                   p->resolution_y,
                                   p->cfra,
                                   p->co[2],
                                   fill_input);
    if (input_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = 0.0f;
      return;
    }
  }
  auto sample = [&](const int dx, const int dy) -> float {
    if (input_grid) {
      const int px = texture_blur::grid_resolve(center_x + dx, width, tileable);
      const int py = texture_blur::grid_resolve(center_y + dy, height, tileable);
      return input_grid->values[size_t(py) * size_t(width) + size_t(px)];
    }
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  float result;
  switch (method) {
    case int(Method::Step): {
      result = step_sample(distance, width, height, sample);
      break;
    }
    case int(Method::Distance): {
      result = distance_sample(distance, width, height, sample);
      break;
    }
    case int(Method::Threshold): {
      result = threshold_sample(distance, falloff_size, width, height, sample);
      break;
    }
    case int(Method::Feather):
    default: {
      result = feather_sample(distance, falloff_type, width, height, sample);
      break;
    }
  }
  out[0] = result;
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
  node->custom1 = int16_t(texture_dilate_erode::pack_properties(int(Method::Step),
                                                               int(FalloffType::Smooth)));
  node->custom2 = 0;
  apply_socket_visibility(node);
}

static void update(bNodeTree *ntree, bNode *node)
{
  node->custom1 = int16_t(texture_dilate_erode::pack_properties(
      texture_dilate_erode::unpack_method(node->custom1),
      texture_dilate_erode::unpack_falloff(node->custom1)));
  int index = 0;
  for (bNodeSocket *sock = node->inputs.first(); sock != nullptr;
       sock = sock->next, index++)
  {
    if (index == 2) {
      bke::node_set_socket_availability(*ntree, *sock, falloff_size_visible(node));
    }
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  layout.prop(ptr, "method", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Method"), ICON_NONE);
  if (node != nullptr && method_of(node) == int(Method::Feather)) {
    layout.prop(ptr, "falloff", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Falloff"), ICON_NONE);
  }
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_dilate_erode_node

void register_node_type_tex_dilate_erode()
{
  using namespace texture_dilate_erode_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeDilateErode"_ustr, TEX_NODE_DILATE_ERODE);
  ntype.ui_name = "Dilate/Erode";
  ntype.ui_description = "Expand and shrink masks with morphological distance filters";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
