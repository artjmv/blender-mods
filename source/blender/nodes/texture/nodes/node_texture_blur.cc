/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Blur filter for the Texture Node Editor, inspired by the Blur filter of Substance Designer
 * and following the Blur node of the compositor. The input is convolved with a symmetric
 * kernel evaluated on the normalized distance to the center, with a per-axis relative radius:
 * 1.0 spans the full tile width in X and the full tile height in Y (task REL02).
 *
 * Backends:
 * - CPU (`evaluate` below): relative sizes convert to pixels of the evaluation grid supplied
 *   by the consumer, or of the 1024x1024 fallback grid when none is provided (see
 *   `node_texture_blur_math.hh`). Every tap is snapped to a pixel center, so CPU and GPU
 *   agree at any resolution.
 * - GPU compute: classified `OpClass::Global`; the emitted pass reads its input image through
 *   the GPU04 sampling library, wrapping when the tree is Tileable and clamping at the border
 *   otherwise.
 * - Material code generation (EEVEE) and Cycles: a per-shading-point evaluation has no pixel
 *   grid, so the node is rejected there (`node_supported` false in material mode, explicit
 *   failure in the Cycles lowering) and the material gets its diagnostic/magenta fallback.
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
namespace texture_blur_node {

using texture_blur::BlurFilter;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT,
     N_("Size X"),
     texture_blur::kDefaultBlurSizeUV,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_blur::kBlurSliderMaxUV,
     0},
    {SOCK_FLOAT,
     N_("Size Y"),
     texture_blur::kDefaultBlurSizeUV,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_blur::kBlurSliderMaxUV,
     0},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static int blur_filter(const bNode *node)
{
  return texture_blur::filter_is_valid(node->custom1) ? node->custom1 : int(BlurFilter::FastGauss);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int filter = blur_filter(node);
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool separable = texture_blur::blur_uses_separable(
      filter, (node->custom2 & TEX_BLUR_SEPARABLE_ON) != 0);
  /* Real evaluation resolution when the consumer provides one (Image Output / Viewer),
   * otherwise the 1024x1024 fallback grid. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float radius_x = texture_blur::blur_size_uv_to_pixels(
      tex_input_value(in[1], p, thread), width);
  const float radius_y = texture_blur::blur_size_uv_to_pixels(
      tex_input_value(in[2], p, thread), height);
  const int nx = texture_blur::blur_axis_tap_count(radius_x);
  const int ny = texture_blur::blur_axis_tap_count(radius_y);

  if (nx == 0 && ny == 0) {
    tex_input_rgba(out, in[0], p, thread);
    return;
  }
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  /* The kernel probes the same discrete input cells from many output pixels. Materialize the
   * input grid once per evaluation so the upstream graph runs once per grid cell instead of
   * once per tap. */
  const std::shared_ptr<const TexEvalGridBuffer> input_grid =
      tex_eval_grid_materialize_rgba(p, node, in[0], thread, width, height);
  if (!input_grid) {
    for (int c = 0; c < 4; c++) {
      out[c] = 0.0f;
    }
    return;
  }

  auto tap = [&](const int dx,
                 const int dy,
                 const float weight,
                 float acc[4]) {
    const int px = texture_blur::grid_resolve(center_x + dx, width, tileable);
    const int py = texture_blur::grid_resolve(center_y + dy, height, tileable);
    const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
    for (int c = 0; c < 4; c++) {
      acc[c] += weight * input_grid->values[base + c];
    }
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (separable) {
    /* Two 1D normalized weights multiplied together, exactly like the two passes of the
     * compositor separable Blur. Gaussian and Fast Gaussian always take this route. */
    const float sum_x = texture_blur::blur_axis_sum(filter, nx, radius_x);
    const float sum_y = texture_blur::blur_axis_sum(filter, ny, radius_y);
    const float w0x = texture_blur::blur_axis_weight(filter, 0, radius_x, sum_x);
    const float w0y = texture_blur::blur_axis_weight(filter, 0, radius_y, sum_y);
    tap(0, 0, w0x * w0y, acc);
    for (int i = 1; i <= nx; i++) {
      const float w = texture_blur::blur_axis_weight(filter, i, radius_x, sum_x) * w0y;
      tap(i, 0, w, acc);
      tap(-i, 0, w, acc);
    }
    for (int j = 1; j <= ny; j++) {
      const float w = w0x * texture_blur::blur_axis_weight(filter, j, radius_y, sum_y);
      tap(0, j, w, acc);
      tap(0, -j, w, acc);
    }
    for (int j = 1; j <= ny; j++) {
      const float wy = texture_blur::blur_axis_weight(filter, j, radius_y, sum_y);
      for (int i = 1; i <= nx; i++) {
        const float w = texture_blur::blur_axis_weight(filter, i, radius_x, sum_x) * wy;
        tap(i, j, w, acc);
        tap(-i, j, w, acc);
        tap(i, -j, w, acc);
        tap(-i, -j, w, acc);
      }
    }
  }
  else {
    /* Nonseparable radial kernel: center, axes and quadrant normalized by the total sum,
     * matching the compositor SymmetricBlurWeights cache. */
    const float total = texture_blur::blur_radial_sum(filter, nx, ny, radius_x, radius_y);
    auto weight = [&](const float x, const float y) {
      return texture_blur::filter_weight(filter, x * x + y * y > 0.0f ?
                                                      std::sqrt(x * x + y * y) :
                                                      0.0f) /
             total;
    };
    const float w0 = weight(0.0f, 0.0f);
    tap(0, 0, w0, acc);
    for (int i = 1; i <= nx; i++) {
      const float w = weight(float(i) / radius_x, 0.0f);
      tap(i, 0, w, acc);
      tap(-i, 0, w, acc);
    }
    for (int j = 1; j <= ny; j++) {
      const float w = weight(0.0f, float(j) / radius_y);
      tap(0, j, w, acc);
      tap(0, -j, w, acc);
    }
    for (int j = 1; j <= ny; j++) {
      const float gy = float(j) / radius_y;
      for (int i = 1; i <= nx; i++) {
        const float w = weight(float(i) / radius_x, gy);
        tap(i, j, w, acc);
        tap(-i, j, w, acc);
        tap(i, -j, w, acc);
        tap(-i, -j, w, acc);
      }
    }
  }

  for (int c = 0; c < 4; c++) {
    out[c] = acc[c];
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
  node->custom1 = int16_t(BlurFilter::FastGauss);
  node->custom2 = TEX_BLUR_SEPARABLE_ON;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  /* Saved sockets retain their own slider range. Keep the typed radius unchanged. */
  for (bNodeSocket *socket = node->inputs.first(); socket; socket = socket->next) {
    if (socket->type == SOCK_FLOAT && socket->default_value) {
      auto *value = static_cast<bNodeSocketValueFloat *>(socket->default_value);
      value->max = texture_blur::kBlurSliderMaxUV;
    }
  }
  if (!texture_blur::filter_is_valid(node->custom1)) {
    node->custom1 = int16_t(BlurFilter::FastGauss);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "filter_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Type"), ICON_NONE);
  layout.prop(ptr, "separable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Separable"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_blur_node

void register_node_type_tex_blur()
{
  using namespace texture_blur_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeBlur"_ustr, TEX_NODE_BLUR);
  ntype.ui_name = "Blur";
  ntype.ui_description = "Blur an image with a symmetric tile-relative radius kernel";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 160;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
