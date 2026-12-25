/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Edge Detect for the Texture Node Editor (task DST03).
 *
 * Width and Roundness are relative to the evaluated tile (UV per axis). The first pass
 * shrinks constant regions by half the gap plus the rounding radius. The second restores
 * the radius with a disk, rounding corners without widening straight gaps.
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_edge_detect_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_edge_detect_node {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Width"),
     texture_edge_detect::kDefaultWidthUI,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_edge_detect::kMaxWidthUI,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Roundness"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     texture_edge_detect::kMaxRoundnessUI,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Edge")},
    {-1, ""},
};

/* `custom1` bit 0: Invert. `custom2` bit 0: TEX_TILE_ON. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_edge_detect;

  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread) * kInputScale;
  const float gap = tex_input_value(in[2], p, thread) * kInputScale;
  const float roundness = tex_input_value(in[3], p, thread) * kInputScale;

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = std::clamp(texture_blur::grid_index(p->co[0], width), 0, width - 1);
  const int center_y = std::clamp(texture_blur::grid_index(p->co[1], height), 0, height - 1);

  if (tex_eval_is_cancelled()) {
    out[0] = 0.0f;
    return;
  }

  /* The edge kernel probes the same discrete input grid cell from many output pixels and from
   * both materialized passes. Materialize the input grid once per evaluation so the upstream
   * graph runs exactly once per grid cell instead of once per probe. */
  std::shared_ptr<const TexEvalGridBuffer> input_grid;
  if (p->eval_cache != nullptr) {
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

  const float grid_z = p->co[2];
  auto sample_at = [&](const int px, const int py) -> float {
    if (input_grid != nullptr) {
      return input_grid->values[size_t(py) * size_t(width) + size_t(px)];
    }
    const float co[3] = {texture_blur::grid_coordinate(px, width),
                         texture_blur::grid_coordinate(py, height),
                         grid_z};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  /* Threshold, width and roundness are normally constant node inputs. When none of them is
   * linked the boundary coverage of each grid cell is context-independent, so materialize the
   * coverage grid as well: every output pixel then only performs the small shrink lookup instead
   * of recomputing disk neighborhoods. Linked parameters may vary per coordinate and keep the
   * direct path. */
  const bool cache_coverage = p->eval_cache != nullptr && input_grid != nullptr &&
                              in[1]->data == nullptr && in[2]->data == nullptr &&
                              in[3]->data == nullptr;
  if (cache_coverage) {
    auto fill_coverage = [&](std::vector<float> &values) -> bool {
      const auto kernel = edge_detect_kernel(
          width, height, tileable, threshold, gap, roundness, sample_at);
      const int probe_radius = std::min(kernel.probe_radius_x, kernel.probe_radius_y);
      std::vector<float> tile_min;
      std::vector<float> tile_max;
      EdgeDetectCoverageTiles tiles{};
      const EdgeDetectCoverageTiles *tiles_ptr = nullptr;
      /* Adaptive power-of-two tiles keep the query at a handful of tiles per radius. */
      /* Small radii visit fewer samples than the tile bookkeeping, so tiles only activate once
       * the probe disk is large enough to amortize the min/max summary. */
      if (!tileable && probe_radius >= 12 && (width % 4) == 0 && (height % 4) == 0) {
        int tile = 1;
        while (tile * 2 <= probe_radius / 2) {
          tile *= 2;
        }
        /* Only use tiles when they actually cover a useful neighborhood. */
        if (tile >= 2) {
          const int tx_count = (width + tile - 1) / tile;
          const int ty_count = (height + tile - 1) / tile;
          tile_min.assign(size_t(tx_count) * size_t(ty_count), 0.0f);
          tile_max.assign(size_t(tx_count) * size_t(ty_count), 0.0f);
          for (int ty = 0; ty < ty_count; ++ty) {
            if (tex_eval_is_cancelled()) {
              return false;
            }
            const int y0 = ty * tile;
            const int y1 = std::min(y0 + tile, height);
            for (int tx = 0; tx < tx_count; ++tx) {
              const int x0 = tx * tile;
              const int x1 = std::min(x0 + tile, width);
              float mn = sample_at(x0, y0);
              float mx = mn;
              for (int py = y0; py < y1; ++py) {
                for (int px = x0; px < x1; ++px) {
                  const float v = sample_at(px, py);
                  mn = std::min(mn, v);
                  mx = std::max(mx, v);
                }
              }
              tile_min[size_t(ty) * size_t(tx_count) + size_t(tx)] = mn;
              tile_max[size_t(ty) * size_t(tx_count) + size_t(tx)] = mx;
            }
          }
          tiles = EdgeDetectCoverageTiles{tile, tx_count, ty_count, tile_min.data(), tile_max.data()};
          tiles_ptr = &tiles;
        }
      }
      if (kernel.half_gap <= 0.0f || (kernel.probe_radius_x <= 0 && kernel.probe_radius_y <= 0)) {
        return true;
      }
      for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
          if (tex_eval_is_cancelled()) {
            return false;
          }
          values[size_t(py) * size_t(width) + size_t(px)] =
              std::min(kernel.coverage(px, py, tiles_ptr), kernel.coverage_cap());
        }
      }
      return true;
    };
    auto coverage_grid = tex_eval_grid_get(p->eval_cache,
                                           node,
                                           TEX_EVAL_GRID_EDGE,
                                           width,
                                           height,
                                           p->resolution_x,
                                           p->resolution_y,
                                           p->cfra,
                                           grid_z,
                                           fill_coverage);
    if (coverage_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = 0.0f;
      return;
    }
    const float center = sample_at(center_x, center_y);
    auto edge_at = [&](const int px, const int py) -> float {
      if (std::abs(sample_at(px, py) - center) > threshold) {
        return 1.0f;
      }
      return coverage_grid->values[size_t(py) * size_t(width) + size_t(px)];
    };
    out[0] = edge_detect_shrink_value(width,
                                      height,
                                      center_x,
                                      center_y,
                                      tileable,
                                      threshold,
                                      gap,
                                      roundness,
                                      edge_at);
  }
  else {
    out[0] = edge_detect_value(width,
                               height,
                               center_x,
                               center_y,
                               tileable,
                               threshold,
                               gap,
                               roundness,
                               sample_at);
  }
  if (node->custom1 & 1) {
    out[0] = 1.0f - out[0];
  }
  if (tex_eval_is_cancelled()) {
    out[0] = 0.0f;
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
  node->custom1 = 0;
  node->custom2 = TEX_TILE_ON;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Invert"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_edge_detect_node

void register_node_type_tex_edge_detect()
{
  using namespace texture_edge_detect_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeEdgeDetect"_ustr, TEX_NODE_EDGE_DETECT);
  ntype.ui_name = "Edge Detect";
  ntype.ui_description =
      "Detect mask differences and round region corners. Width and Roundness are relative "
      "to the tile (1.0 spans the full width and height)";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
