/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Slope Blur image deformation for the Texture Node Editor (task WRP04): the Slope input drives
 * a smoothed central-difference gradient in normalized UV units and the Color input is sampled
 * over a one-sided Gaussian-weighted window starting at the current pixel and extending along
 * the gradient, combining the samples channel-wise.
 *
 * Sockets:
 * - Color (Color): image to blur.
 * - Slope (Float): slope field; its gradient magnitude and direction drive the sample window.
 *   Flat (default 0) is the identity.
 * - Intensity (Float, dimensionless, non-negative): displacement per unit UV slope, displayed
 *   in milli-tile units (`effective displacement fraction = Intensity * 0.001`). Clamped to
 *   [0, 1000], non-finite/negative values act as 0. Default 20 (0.02 of a tile per unit slope).
 *
 * Properties:
 * - samples: number of one-sided samples over the window, clamped to [1, 64], default 8. The
 *   samples are weighted by a Gaussian falloff; samples == 1 is the identity.
 * - combine: channel-wise combination of the iterative samples: Average (Gaussian-weighted
 *   mean, default), Maximum (mean of max(center, sample)) or Minimum (mean of
 *   min(center, sample)).
 * - tileable: wraps the slope taps and every displaced Color sample across the tile boundaries
 *   (period of one image width/height) instead of clamping to the border.
 *
 * All semantics, storage bits and unit conventions are documented in
 * `node_texture_slope_blur_math.hh`.
 *
 * Backends:
 * - CPU (`evaluate` below): materializes the Slope and Color inputs once per evaluation pass as
 *   float grids (through #TexEvalCache), so the upstream graph runs once per grid cell instead
 *   of once per iterative sample, then samples the cached Color grid bilinearly. When the
 *   consumer fills #TexParams::resolution_x / resolution_y (Image Output and Viewer) it uses the
 *   real pixel grid, otherwise the shared 1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Color input is materialized whole and sampled
 *   through the GPU04 sampling library with bilinear filtering once per iterative sample, while
 *   Slope neighbor taps and Intensity are read at pixel centers (nearest pass tap or pointwise
 *   expression). The emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node follows the WRP01-WRP03 policy: the
 *   existing procedural material fallback applies and Cycles explicitly reports it unsupported
 *   until GPU06 materializes the texture image.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_slope_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_slope_blur_node {

using namespace texture_slope_blur;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.5f, 0.5f, 0.5f, 1.0f},
    {SOCK_FLOAT, N_("Slope"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Intensity"),
     kDefaultIntensity,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     kSoftIntensity,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

/** Materialize the whole evaluation grid once per pass, or privately when no shared cache is
 * present. Returns null only when the pass was cancelled. */
static std::shared_ptr<const TexEvalGridBuffer> grid_get_or_local(
    const TexParams *p,
    bNode *node,
    const TexEvalGridKind kind,
    const int width,
    const int height,
    const int channels,
    const TexEvalGridFill &fill)
{
  if (auto cached = tex_eval_grid_get(p->eval_cache,
                                     node,
                                     kind,
                                     width,
                                     height,
                                     p->resolution_x,
                                     p->resolution_y,
                                     p->cfra,
                                     p->co[2],
                                     fill,
                                     channels))
  {
    return cached;
  }
  if (tex_eval_is_cancelled()) {
    return nullptr;
  }
  auto buffer = std::make_shared<TexEvalGridBuffer>();
  buffer->width = width;
  buffer->height = height;
  buffer->channels = channels;
  buffer->values.assign(size_t(width) * size_t(height) * size_t(channels), 0.0f);
  if (!fill(buffer->values)) {
    return nullptr;
  }
  return buffer;
}

/** Materialize the Slope input as a scalar grid (one `tex_input_value` per grid cell). */
static std::shared_ptr<const TexEvalGridBuffer> materialize_slope(const TexParams *p,
                                                                  bNode *node,
                                                                  bNodeStack **in,
                                                                  const short thread,
                                                                  const int width,
                                                                  const int height)
{
  const TexEvalGridFill fill = [&](std::vector<float> &values) -> bool {
    for (int py = 0; py < height; py++) {
      if (tex_eval_is_cancelled()) {
        return false;
      }
      for (int px = 0; px < width; px++) {
        float co[3];
        co[0] = texture_blur::grid_coordinate(px, width);
        co[1] = texture_blur::grid_coordinate(py, height);
        co[2] = p->co[2];
        TexParams np = *p;
        np.co = co;
        np.previewco = co;
        values[size_t(py) * size_t(width) + size_t(px)] = tex_input_value(in[1], &np, thread);
      }
    }
    return true;
  };
  return grid_get_or_local(
      p, node, TEX_EVAL_GRID_VALUE, width, height, 1, fill);
}

/** Materialize the Color input as an interleaved RGBA grid (one `tex_input_rgba` per grid cell). */
static std::shared_ptr<const TexEvalGridBuffer> materialize_color(const TexParams *p,
                                                                  bNode *node,
                                                                  bNodeStack **in,
                                                                  const short thread,
                                                                  const int width,
                                                                  const int height)
{
  const TexEvalGridFill fill = [&](std::vector<float> &values) -> bool {
    for (int py = 0; py < height; py++) {
      if (tex_eval_is_cancelled()) {
        return false;
      }
      for (int px = 0; px < width; px++) {
        float co[3];
        co[0] = texture_blur::grid_coordinate(px, width);
        co[1] = texture_blur::grid_coordinate(py, height);
        co[2] = p->co[2];
        TexParams np = *p;
        np.co = co;
        np.previewco = co;
        float rgba[4];
        tex_input_rgba(rgba, in[0], &np, thread);
        const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
        for (int c = 0; c < 4; c++) {
          values[base + c] = rgba[c];
        }
      }
    }
    return true;
  };
  return grid_get_or_local(
      p, node, TEX_EVAL_GRID_RGBA, width, height, 4, fill);
}

/** Read one materialized scalar grid value with Tileable wrapping or border clamping. */
static float grid_scalar(const TexEvalGridBuffer &grid,
                         const int index_x,
                         const int index_y,
                         const bool tileable)
{
  const int x = texture_blur::grid_resolve(index_x, grid.width, tileable);
  const int y = texture_blur::grid_resolve(index_y, grid.height, tileable);
  return grid.values[size_t(y) * size_t(grid.width) + size_t(x)];
}

/** Bilinear sample of the materialized Color grid at `(center + (dx, dy))` pixel units.
 * Mirrors the Warp border semantics: taps wrap when Tileable, clamp to the border pixel
 * otherwise. Reading from the materialized grid avoids re-evaluating the upstream graph for
 * every iterative sample. */
static void sample_color_grid(float out[4],
                              const TexEvalGridBuffer &grid,
                              const int width,
                              const int height,
                              const int center_x,
                              const int center_y,
                              const float dx,
                              const float dy,
                              const bool tileable)
{
  const float sample_x = float(center_x) + dx;
  const float sample_y = float(center_y) + dy;
  const int x0 = int(std::floor(sample_x));
  const int y0 = int(std::floor(sample_y));
  const float fx = sample_x - float(x0);
  const float fy = sample_y - float(y0);
  for (int c = 0; c < 4; c++) {
    out[c] = 0.0f;
  }
  for (int j = 0; j < 2; j++) {
    const float wy = (j == 0) ? (1.0f - fy) : fy;
    if (wy == 0.0f) {
      continue;
    }
    const int ty = texture_blur::grid_resolve(y0 + j, height, tileable);
    for (int i = 0; i < 2; i++) {
      const float wx = (i == 0) ? (1.0f - fx) : fx;
      const float weight = wx * wy;
      if (weight == 0.0f) {
        continue;
      }
      const int tx = texture_blur::grid_resolve(x0 + i, width, tileable);
      const size_t base = (size_t(ty) * size_t(width) + size_t(tx)) * 4;
      for (int c = 0; c < 4; c++) {
        out[c] += grid.values[base + c] * weight;
      }
    }
  }
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const int samples = samples_from_custom2(int(node->custom2));
  const int combine = combine_from_custom1(int(node->custom1));

  /* Real evaluation resolution when the consumer provides one, otherwise the 1024 reference
   * grid shared with COM01-COM04. */
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  if (tex_eval_is_cancelled()) {
    for (int c = 0; c < 4; c++) {
      out[c] = 0.0f;
    }
    return;
  }

  const std::shared_ptr<const TexEvalGridBuffer> slope_grid = materialize_slope(
      p, node, in, thread, width, height);
  if (!slope_grid) {
    for (int c = 0; c < 4; c++) {
      out[c] = 0.0f;
    }
    return;
  }
  /* Smoothed 7x5 / 5x7 derivative stencil in normalized UV units. */
  float gx = 0.0f, gy = 0.0f;
  for (int j = -3; j <= 3; j++) {
    for (int i = -3; i <= 3; i++) {
      const float smooth_x = (std::abs(i) <= 2) ? kSlopeSmooth[i + 2] : 0.0f;
      const float smooth_y = (std::abs(j) <= 2) ? kSlopeSmooth[j + 2] : 0.0f;
      const float deriv_x = kSlopeDerivative[i + 3];
      const float deriv_y = kSlopeDerivative[j + 3];
      if ((smooth_y == 0.0f || deriv_x == 0.0f) && (smooth_x == 0.0f || deriv_y == 0.0f)) {
        continue;
      }
      const float value = grid_scalar(*slope_grid, center_x + i, center_y + j, tileable);
      gx += deriv_x * smooth_y * value;
      gy += smooth_x * deriv_y * value;
    }
  }
  /* kSlopeDerivative already carries the 0.5 factor of the central difference. */
  gx *= float(width);
  gy *= float(height);
  const float intensity = tex_input_value(in[2], p, thread);
  float dx_uv, dy_uv;
  displacement_uv(gx, gy, intensity, dx_uv, dy_uv);
  const float dx = dx_uv * float(width);
  const float dy = dy_uv * float(height);

  const std::shared_ptr<const TexEvalGridBuffer> color_grid = materialize_color(
      p, node, in, thread, width, height);
  if (!color_grid) {
    for (int c = 0; c < 4; c++) {
      out[c] = 0.0f;
    }
    return;
  }

  const size_t center_base = (size_t(center_y) * size_t(width) + size_t(center_x)) * 4;
  float center[4];
  for (int c = 0; c < 4; c++) {
    center[c] = color_grid->values[center_base + c];
  }

  if (dx == 0.0f && dy == 0.0f) {
    /* Exact identity for a flat Slope or zero Intensity, for any Samples/Combine. */
    for (int c = 0; c < 4; c++) {
      out[c] = center[c];
    }
    return;
  }

  float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float weight_sum = 0.0f;
  for (int k = 0; k < samples; k++) {
    const float fraction = sample_fraction(k, samples);
    float sample[4];
    sample_color_grid(sample,
                      *color_grid,
                      width,
                      height,
                      center_x,
                      center_y,
                      dx * fraction,
                      dy * fraction,
                      tileable);
    combine_accumulate(
        accum, center, sample, k, combine, kernel_weight(fraction), weight_sum);
  }
  combine_finalize(accum, weight_sum, combine);
  for (int c = 0; c < 4; c++) {
    out[c] = accum[c];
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
  node->custom1 = short(kDefaultCombine);
  node->custom2 = short(pack_samples(0, kDefaultSamples));
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "combine", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Combine"), ICON_NONE);
  layout.prop(ptr, "samples", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Samples"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_slope_blur_node

void register_node_type_tex_slope_blur()
{
  using namespace texture_slope_blur_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeSlopeBlur"_ustr, TEX_NODE_SLOPE_BLUR);
  ntype.ui_name = "Slope Blur";
  ntype.ui_description =
      "Blur an image over a one-sided Gaussian-weighted window along the gradient of a slope "
      "field, combining the samples";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
