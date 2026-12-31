/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** Distribution of external RGBA patterns.
 */

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"

#include "BKE_texture.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_scatter_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"
#include "node_texture_pattern.hh"

namespace blender {
namespace texture_scatter_node {

using namespace texture_scatter;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("X Amount"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, kMaxAmount, PROP_NONE},
    {SOCK_FLOAT, N_("Y Amount"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, kMaxAmount, PROP_NONE},
    {SOCK_FLOAT, N_("Size"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Position Random"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Scale Random"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Rotation"), 0.0f, 0.0f, 0.0f, 0.0f, -1000.0f, 1000.0f, PROP_ANGLE},
    {SOCK_FLOAT, N_("Rotation Random"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Value Random"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT,
     N_("Overlap"),
     1.0f,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     float(texture_tile_sampler::kMaxOverlap),
     PROP_NONE},
    {SOCK_FLOAT, N_("Density"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Density Map"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Mask Map"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Mask Threshold"), 0.5f, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Scale Map"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Rotation Map"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Displacement Map"), 0, 0, 0, 0, -1, 1, PROP_NONE},
    {SOCK_FLOAT, N_("Displacement Intensity"), 0, 0, 0, 0, -4, 4, PROP_NONE},
    {SOCK_RGBA, N_("Vector Map"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Vector Position"), 0, 0, 0, 0, -4, 4, PROP_NONE},
    {SOCK_FLOAT, N_("Vector Rotation"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Vector Scale"), 0, 0, 0, 0, -1, 1, PROP_NONE},
    {SOCK_FLOAT, N_("Vector Distribution"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Distribution Random"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Background"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Blend"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Seed"), 0.0f, 0.0f, 0.0f, 0.0f, -kMaxSeed, kMaxSeed, PROP_NONE},
    {SOCK_RGBA, N_("Color"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 1"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 2"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 2"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 2"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 2"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 2"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 3"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 3"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 3"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 3"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 3"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 4"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 4"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 4"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 4"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 4"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 5"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 5"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 5"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 5"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 5"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 6"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 6"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 6"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 6"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 6"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 7"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 7"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 7"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 7"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 7"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 8"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 8"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 8"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 8"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 8"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 9"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 9"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 9"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 9"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 9"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 10"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 10"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 10"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 10"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 10"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 11"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 11"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 11"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 11"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 11"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 12"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 12"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 12"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 12"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 12"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 13"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 13"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 13"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 13"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 13"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 14"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 14"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 14"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 14"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 14"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 15"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 15"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 15"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 15"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 15"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Color 16"), 1, 1, 1, 1},
    {SOCK_FLOAT, N_("Alpha 16"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_RGBA, N_("Normal 16"), 0.5f, 0.5f, 1, 1},
    {SOCK_FLOAT, N_("Height 16"), 0, 0, 0, 0, 0, 1, PROP_FACTOR},
    {SOCK_FLOAT, N_("Weight 16"), 1, 0, 0, 0, 0, 1, PROP_FACTOR},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {SOCK_FLOAT, N_("Alpha")},
    {SOCK_VECTOR, N_("Position")},
    {SOCK_FLOAT, N_("Rotation")},
    {SOCK_FLOAT, N_("Scale")},
    {SOCK_FLOAT, N_("Value")},
    {SOCK_RGBA, N_("Normal")},
    {SOCK_FLOAT, N_("Height")},
    {-1, ""},
};

static const bNodeSocket *input_socket(const bNode *node, const int index)
{
  const bNodeSocket *sock = static_cast<const bNodeSocket *>(node->inputs.first());
  for (int i = 0; sock != nullptr && i < index; i++) {
    sock = static_cast<const bNodeSocket *>(sock->next);
  }
  return sock;
}

static bool socket_is_linked(const bNodeSocket *sock)
{
  const bNodeLink *link = sock != nullptr ? sock->link : nullptr;
  return link != nullptr && !(link->flag & NODE_LINK_MUTED) && (link->flag & NODE_LINK_VALID);
}

/** Evaluate the scatter layer plus the composited Color and final Mask outputs. */
static ScatterResult evaluate(TexParams *p,
                              bNode *node,
                              bNodeStack **in,
                              short thread,
                              float out_color[4],
                              float &out_mask,
                              texture_distribution::PatternChannels *channels = nullptr,
                              float *value = nullptr)
{
  texture_distribution::PatternChannels unused{0};
  auto &maps = channels ? *channels : unused;
  if (tex_eval_is_cancelled()) {
    out_color[0] = out_color[1] = out_color[2] = out_color[3] = 0.0f;
    out_mask = 0.0f;
    return {};
  }
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  auto sample = [&](float sx, float sy, float choice, float angle, float *rgba) {
    if (tex_eval_is_cancelled()) {
      rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0.0f;
      return;
    }
    texture_distribution::sample_pattern(maps, angle, rgba, node, in, p, thread, choice, sx, sy, tileable);
  };
  texture_tile_sampler::TileSamplerParams grid;
  grid.tile.amount_x = tex_input_value(in[0], p, thread);
  grid.tile.amount_y = tex_input_value(in[1], p, thread);
  grid.tile.size = tex_input_value(in[2], p, thread);
  grid.tile.position_random = tex_input_value(in[3], p, thread);
  grid.tile.value_random = tex_input_value(in[7], p, thread);
  grid.overlap = texture_tile_sampler::ts_overlap_rings(tex_input_value(in[8], p, thread));
  grid.tile.seed = tex_input_value(in[25], p, thread);
  grid.tile.rotation = tex_input_value(in[5], p, thread);
  grid.tile.rotation_random = tex_input_value(in[6], p, thread);
  grid.tile.scale_random = tex_input_value(in[4], p, thread);
  grid.tileable = tileable;
  grid.order_random = tex_input_value(in[22], p, thread);
  const bool vector_active = socket_is_linked(input_socket(node, 17)) ||
                             in[17]->vec[0] != 0.5f || in[17]->vec[1] != 0.5f;
  /* A rotated square reaches at most sqrt(2) times its half-size. Allow slack for
   * rounding. Ring r starts at 2*r-1 local units. Removing full outer rings shifts
   * all order priorities equally and preserves row-major tie breaking. */
  if (!vector_active && !in[13]->data && !in[15]->data && !in[16]->data) {
    const auto tile = texture_tile_sampler::ts_tile_params(grid);
    const float reach = tile.position_random + 2.0f * std::abs(in[15]->vec[0] * in[16]->vec[0]) +
                        1.415f * tile.size * std::max(0.0f, in[13]->vec[0]) + 1.0e-5f;
    while (grid.overlap > 0 && reach < 2 * grid.overlap - 1) {
      grid.overlap--;
    }
    /* A large tile also reaches points from cells beyond the requested rings: with
     * Size 6 the tile covers cells up to 5 rings away, so visiting only the requested
     * Overlap (1) clipped it with straight rectangular edges. Ring r can contribute
     * while 2*r-1 <= reach, so raise Overlap to cover the reach (the socket acts as a
     * minimum). Only valid under the same uniform conditions as the prune above. */
    const int needed = int(std::clamp(
        std::floor((reach + 1.0f) * 0.5f), 0.0f, float(texture_tile_sampler::kMaxOverlap)));
    grid.overlap = std::max(grid.overlap, needed);
    /* Under these uniform conditions placement is geometrically bounded: the
     * vector is inactive (stretch 1, no strength shift), Scale Map is the
     * constant multiplier below, and the displacement constants bound the
     * center shift length. Rotation Map may still rotate the tile, which the
     * bounding circle in ts_evaluate covers. Cells outside the circle cannot
     * hit and skip placement (density/mask fields) entirely. */
    grid.geo_precheck = true;
    grid.geo_scale_mult = std::max(0.0f, in[13]->vec[0]);
    grid.geo_move = std::abs(in[15]->vec[0] * in[16]->vec[0]);
  }
  auto place = [&](auto &cell, const auto &params, float cx, float cy) {
    float co[3] = {0, 0, p->co[2]};
    TexParams local = *p;
    local.co = local.previewco = co;
    auto field = [&](int index, float x, float y) {
      if (tex_eval_is_cancelled()) {
        return 0.0f;
      }
      co[0] = x;
      co[1] = y;
      return tex_input_value(in[index], &local, thread);
    };
    auto vector_at = [&](float x, float y, float *v) {
      co[0] = x;
      co[1] = y;
      if (tex_eval_is_cancelled()) {
        v[0] = v[1] = 0.0f;
        return;
      }
      float rgba[4];
      tex_input_rgba(rgba, in[17], &local, thread);
      v[0] = rgba[0] * 2 - 1;
      v[1] = rgba[1] * 2 - 1;
    };
    return map_cell(cell, params, cx, cy, tileable, vector_active, field, vector_at);
  };
  /* An empty layer still needs normal background compositing below. */
  ScatterResult layer{};
  if (in[9]->data || in[10]->data || !(in[9]->vec[0] * in[10]->vec[0] <= 0.0f)) {
    layer = texture_tile_sampler::ts_evaluate(p->co[0], p->co[1], grid, sample, place);
  }
  if (tex_eval_is_cancelled()) {
    out_color[0] = out_color[1] = out_color[2] = out_color[3] = 0.0f;
    out_mask = 0.0f;
    return {};
  }
  if (value) {
    *value = layer.value;
  }
  float bg[4];
  tex_input_rgba(bg, in[23], p, thread);
  const float blend = std::clamp(tex_input_value(in[24], p, thread), 0.0f, 1.0f);
  if (channels) {
    maps.height *= blend;
    for (float &v : maps.normal) {
      v *= blend;
    }
    maps.normal[2] += 1.0f - blend;
  }
  sc_composite(layer, bg, blend, out_color, out_mask);
  return layer;
}

static void scatter_color(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float mask;
  evaluate(p, node, in, thread, out, mask);
}

static void scatter_mask(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  float mask;
  evaluate(p, node, in, thread, color, mask);
  *out = mask;
}

static void scatter_position(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  float mask;
  const ScatterResult res = evaluate(p, node, in, thread, color, mask);
  out[0] = res.position[0];
  out[1] = res.position[1];
  out[2] = 0.0f;
}

static void scatter_rotation(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  float mask;
  *out = evaluate(p, node, in, thread, color, mask).rotation;
}

static void scatter_scale(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float color[4];
  float mask;
  *out = evaluate(p, node, in, thread, color, mask).scale;
}

template<int Channel>
static void material_output(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  texture_distribution::PatternChannels maps{Channel};
  float color[4], alpha, value = 0;
  evaluate(p, node, in, thread, color, alpha, &maps, &value);
  if constexpr (Channel == texture_distribution::normal_flag) {
    if (normalize_v3(maps.normal) == 0.0f) {
      maps.normal[2] = 1.0f;
    }
    for (int c = 0; c < 3; c++) {
      out[c] = 0.5f + 0.5f * maps.normal[c];
    }
    out[3] = 1.0f;
  }
  else {
    *out = Channel == texture_distribution::height_flag ? maps.height : value;
  }
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *call = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], scatter_color, call);
  tex_output(node, execdata, in, out[1], scatter_mask, call);
  tex_output(node, execdata, in, out[2], scatter_position, call);
  tex_output(node, execdata, in, out[3], scatter_rotation, call);
  tex_output(node, execdata, in, out[4], scatter_scale, call);
  tex_output(node, execdata, in, out[5], material_output<0>, call);
  tex_output(node, execdata, in, out[6], material_output<texture_distribution::normal_flag>, call);
  tex_output(node, execdata, in, out[7], material_output<texture_distribution::height_flag>, call);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = 0;
  node->custom2 = 0;
}

static void update(bNodeTree *tree, bNode *node)
{
  const int count = std::clamp((node->custom2 >> 4) & 63, 1, 16);
  using namespace texture_distribution;
  const bool normal = node->custom1 & normal_flag;
  const bool height = node->custom1 & height_flag;
  int index = 0;
  for (bNodeSocket &sock : node->inputs) {
    bool visible = true;
    if (index >= pattern_start) {
      const int offset = index - pattern_start;
      const int channel = offset % pattern_stride;
      visible = offset / pattern_stride < count && (channel != 2 || normal) &&
                (channel != 3 || height) && (channel != 4 || count > 1);
    }
    bke::node_set_socket_availability(*tree, sock, visible);
    index++;
  }
  index = 0;
  for (bNodeSocket &sock : node->outputs) {
    bke::node_set_socket_availability(*tree, sock,
        (index != 6 || normal) && (index != 7 || height));
    index++;
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "use_normal", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Normal"), ICON_NONE);
  layout.prop(ptr, "use_height", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Height"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_scatter_node

void register_node_type_tex_scatter()
{
  using namespace texture_scatter_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeScatter"_ustr, TEX_NODE_SCATTER);
  ntype.ui_name = "Scatter";
  ntype.ui_description =
      "Distribute a connected pattern according to a density and mask field with reproducible "
      "random transforms";
  ntype.nclass = NODE_CLASS_PATTERN;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_register_type(ntype);
}

}  // namespace blender
