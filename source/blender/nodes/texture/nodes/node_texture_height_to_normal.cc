/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR02 · Height to Normal (Texture Editor).
 *
 * Converts a Height input into a unit tangent-space normal map stored as linear RGBA data.
 * PBR09 · Value to Normal reuses the same kernel with a Value input and CONVERTER class.
 * * A centered 3x3 Scharr operator samples the height grid at the Spatial Scale (bilinear taps,
 * Repeat when Tileable / Extend otherwise), converts the pixel gradient to UV slope using the
 * nominal resolution (so rectangular and 1023/1024 outputs behave consistently), scales it by
 * Intensity and encodes the normalized tangent normal. Normal Format selects OpenGL (+Y) or
 * DirectX (-Y, green' = 1 - green). Alpha Channel Content copies the sampled input alpha
 * ("Fill Alpha With Input") or writes 1 ("Force Alpha to 1").
 *
 * The exact same arithmetic is emitted in GLSL by node_texture_gpu.cc.
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "DNA_texture_types.h"

#include "UI_interface_layout.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_height_to_normal_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_height_to_normal_node {

using namespace texture_height_to_normal;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT,
     N_("Height"),
     kDefaultHeight,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     1.0f,
     PROP_NONE},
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
     N_("Spatial Scale"),
     kDefaultSpatialScale,
     0.0f,
     0.0f,
     0.0f,
     kMinSpatialScale,
     kMaxSpatialScale,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate value_inputs[] = {
    {SOCK_FLOAT,
     N_("Value"),
     kDefaultHeight,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     1.0f,
     PROP_NONE},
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
     N_("Spatial Scale"),
     kDefaultSpatialScale,
     0.0f,
     0.0f,
     0.0f,
     kMinSpatialScale,
     kMaxSpatialScale,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Normal"), 0.5f, 0.5f, 1.0f, 1.0f},
    {-1, ""},
};

/* `custom1` bit 0: Normal Format (0 OpenGL, 1 DirectX). `custom2` bit 0: TEX_TILE_ON.
 * `custom2` bit 1: Force Alpha to 1. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  if (tex_eval_is_cancelled()) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }

  const bool directx = (node->custom1 & 1) != 0;
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool force_alpha = (node->custom2 & ALPHA_FORCE_ONE) != 0;
  const float intensity = sanitize_intensity(tex_input_value(in[1], p, thread));
  const float spatial_scale = sanitize_spatial_scale(tex_input_value(in[2], p, thread));

  /* Unlinked Height is a constant float field: no gradient and alpha 1. */
  if (in[0]->data == nullptr) {
    encode_normal(0.0f, 0.0f, 1.0f, directx, force_alpha, out);
    return;
  }

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float grid_z = p->co[2];

  std::shared_ptr<const TexEvalGridBuffer> input_grid;
  if (p->eval_cache != nullptr) {
    auto fill_input = [&](std::vector<float> &values) -> bool {
      for (int py = 0; py < height; ++py) {
        if (tex_eval_is_cancelled()) {
          return false;
        }
        float co[3] = {p->co[0], texture_blur::grid_coordinate(py, height), grid_z};
        for (int px = 0; px < width; ++px) {
          co[0] = texture_blur::grid_coordinate(px, width);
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
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }
  }

  auto fetch_cell = [&](const int ix, const int iy, float rgba[4]) {
    const int rx = texture_blur::grid_resolve(ix, width, tileable);
    const int ry = texture_blur::grid_resolve(iy, height, tileable);
    if (input_grid != nullptr) {
      const size_t base = (size_t(ry) * size_t(width) + size_t(rx)) * 4;
      rgba[0] = input_grid->values[base + 0];
      rgba[1] = input_grid->values[base + 1];
      rgba[2] = input_grid->values[base + 2];
      rgba[3] = input_grid->values[base + 3];
      return;
    }
    const float co[3] = {texture_blur::grid_coordinate(rx, width),
                         texture_blur::grid_coordinate(ry, height),
                         grid_z};
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    tex_input_rgba(rgba, in[0], &np, thread);
  };

  auto sample_bilinear = [&](const float pixel_x, const float pixel_y, float rgba[4]) {
    const float ix0 = std::floor(pixel_x);
    const float iy0 = std::floor(pixel_y);
    const float fx = pixel_x - ix0;
    const float fy = pixel_y - iy0;
    const int bx = int(ix0);
    const int by = int(iy0);
    rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0.0f;
    for (int j = 0; j < 2; ++j) {
      const float wy = (j == 0) ? (1.0f - fy) : fy;
      for (int i = 0; i < 2; ++i) {
        const float wx = (i == 0) ? (1.0f - fx) : fx;
        float tap[4];
        fetch_cell(bx + i, by + j, tap);
        const float w = wx * wy;
        rgba[0] += w * tap[0];
        rgba[1] += w * tap[1];
        rgba[2] += w * tap[2];
        rgba[3] += w * tap[3];
      }
    }
  };

  const float px = (p->co[0] * 0.5f + 0.5f) * float(width) - 0.5f;
  const float py = (p->co[1] * 0.5f + 0.5f) * float(height) - 0.5f;
  const int center_x = int(std::floor(px + 0.5f));
  const int center_y = int(std::floor(py + 0.5f));

  float gx = 0.0f;
  float gy = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      /* Separate Scharr axes: horizontal [-1, 0, 1], vertical [3, 10, 3]. */
      const float wx = float(dx) * float(dy == 0 ? 10 : 3);
      const float wy = float(dy) * float(dx == 0 ? 10 : 3);
      float tap[4];
      sample_bilinear(float(center_x) + float(dx) * spatial_scale,
                      float(center_y) + float(dy) * spatial_scale,
                      tap);
      gx += wx * tap[0];
      gy += wy * tap[0];
    }
  }
  gx *= kInvScharrNormalization * float(width) / spatial_scale;
  gy *= kInvScharrNormalization * float(height) / spatial_scale;

  float center_rgba[4];
  sample_bilinear(float(center_x), float(center_y), center_rgba);

  const float slope_x = -intensity * gx;
  const float slope_y = -intensity * gy;
  encode_normal(slope_x, slope_y, center_rgba[3], directx, force_alpha, out);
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
  node->custom1 = FORMAT_OPENGL;
  node->custom2 = 0;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "normal_format", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Normal Format"), 0);
  layout.prop(ptr,
              "alpha_mode",
              ui::ITEM_R_SPLIT_EMPTY_NAME,
              IFACE_("Alpha Channel Content"),
              0);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), 0);
}

}  // namespace texture_height_to_normal_node

void register_node_type_tex_height_to_normal()
{
  using namespace texture_height_to_normal_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeHeightToNormal"_ustr, TEX_NODE_HEIGHT_TO_NORMAL);
  ntype.ui_name = "Height to Normal";
  ntype.ui_description =
      "Convert a height field into unit tangent-space normals with Scharr derivatives";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

void register_node_type_tex_value_to_normal()
{
  using namespace texture_height_to_normal_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeValueToNormal"_ustr, TEX_NODE_VALUE_TO_NORMAL);
  ntype.ui_name = "Value to Normal";
  ntype.ui_description =
      "Convert a grayscale value into unit tangent-space normals with Scharr derivatives";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.default_width = 200;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, value_inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
