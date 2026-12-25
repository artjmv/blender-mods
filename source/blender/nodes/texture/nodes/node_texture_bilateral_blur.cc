/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Bilateral Blur filter for the Texture Node Editor (task COM02), inspired by the Bilateral
 * Blur of Substance Designer and by the Bilateral Blur node of the compositor
 * (`CompositorNodeBilateralblur`). It blurs the input with a spatial kernel (the shared kernel
 * set of COM01, `math::filter_kernel_value`) multiplied by a Gaussian range weight that
 * compares the RGB of a guide image against the guide at the center pixel. Edges of the guide
 * are therefore preserved while flat regions are smoothed.
 *
 * Shared infrastructure with COM01 (Blur):
 * - `node_texture_blur_math.hh`: spatial kernel weights, radius clamp, tap count, reference
 *   grid helpers and the range weight / guide difference metric.
 * - GPU04 sampling (`bl_ts_sample_pixel_center`) and the COM01 GLSL weight helper
 *   (`bl_ts_blur_weight`) emitted once per shader.
 * - GPU05 global pass dispatch, GPU03 cache (sockets + custom1/custom2 + links) and the
 *   Viewer / Image Output routes.
 *
 * Backends: CPU (`evaluate`, consumer resolution with the 1024x1024 reference fallback like
 * COM01), GPU compute (Global pass), and explicit rejection in EEVEE material code generation
 * and Cycles (no pixel grid there).
 */

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_bilateral_blur_node {

using texture_blur::BlurFilter;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_RGBA, N_("Guide"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT,
     N_("Radius"),
     texture_blur::kDefaultSizeUV,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_blur::kMaxSizeUV,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Sensitivity"),
     0.1f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     10.0f,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static int blur_filter(const bNode *node)
{
  return texture_blur::bilateral_filter_is_valid(node->custom1) ? node->custom1 : int(BlurFilter::Gauss);
}

static bool guide_is_linked(const bNode *node)
{
  int index = 0;
  for (const bNodeSocket *sock = node->inputs.first(); sock != nullptr;
       sock = sock->next, index++)
  {
    if (index == 1) {
      if (sock->flag & SOCK_UNAVAIL) {
        return false;
      }
      const bNodeLink *link = sock->link;
      return link != nullptr && !(link->flag & NODE_LINK_MUTED) && link->fromnode != nullptr;
    }
  }
  return false;
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int filter = blur_filter(node);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool use_guide = guide_is_linked(node);
  const float size_uv = tex_input_value(in[2], p, thread);
  const float sensitivity = std::max(0.0f, tex_input_value(in[3], p, thread));

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid (same convention as Blur COM01). */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float radius_x = texture_blur::size_uv_to_pixels(size_uv, width);
  const float radius_y = texture_blur::size_uv_to_pixels(size_uv, height);
  const int nx = texture_blur::tap_count(radius_x);
  const int ny = texture_blur::tap_count(radius_y);

  /* Radius 0 or Sensitivity 0 are the identity, like the compositor Bilateral Blur with
   * Size = 0 or Threshold = 0. */
  if (nx == 0 || ny == 0 || !(sensitivity > 0.0f)) {
    tex_input_rgba(out, in[0], p, thread);
    return;
  }

  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample = [&](const int dx, const int dy, float color[4], float guide[4]) {
    float co[3];
    co[0] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_x + dx, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(
        texture_blur::grid_resolve(center_y + dy, height, tileable), height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    tex_input_rgba(color, in[0], &np, thread);
    if (use_guide) {
      tex_input_rgba(guide, in[1], &np, thread);
    }
    else {
      for (int c = 0; c < 4; c++) {
        guide[c] = color[c];
      }
    }
  };

  float center_color[4];
  float center_guide[4];
  sample(0, 0, center_color, center_guide);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float total = 0.0f;
  for (int dy = -ny; dy <= ny; dy++) {
    for (int dx = -nx; dx <= nx; dx++) {
      float color[4];
      float guide[4];
      sample(dx, dy, color, guide);
      const float diff = texture_blur::guide_difference(center_guide, guide);
      const float range_weight = texture_blur::bilateral_range_weight(diff, sensitivity);
      const float weight =
          texture_blur::spatial_weight(filter, dx, dy, radius_x, radius_y) * range_weight;
      total += weight;
      for (int c = 0; c < 4; c++) {
        acc[c] += weight * color[c];
      }
    }
  }

  if (total > 0.0f) {
    const float inv = 1.0f / total;
    for (int c = 0; c < 4; c++) {
      out[c] = acc[c] * inv;
    }
  }
  else {
    for (int c = 0; c < 4; c++) {
      out[c] = center_color[c];
    }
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
  node->custom1 = int16_t(BlurFilter::Gauss);
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  if (!texture_blur::bilateral_filter_is_valid(node->custom1)) {
    node->custom1 = int16_t(BlurFilter::Gauss);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "filter_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Type"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_bilateral_blur_node

void register_node_type_tex_bilateral_blur()
{
  using namespace texture_bilateral_blur_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeBilateralBlur"_ustr, TEX_NODE_BILATERAL_BLUR);
  ntype.ui_name = "Bilateral Blur";
  ntype.ui_description = "Edge-preserving blur driven by a guide image";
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
