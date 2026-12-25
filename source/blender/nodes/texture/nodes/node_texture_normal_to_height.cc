/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Normal to Height (PBR07) for the Texture Node Editor.
 *
 * Sockets:
 * - Normal (Color, linear RGB data): tangent-space normal map encoded in [0,1] with Z in blue.
 *   Green follows Normal Format (OpenGL +Y default, DirectX -Y).
 * - Low/Mid/High Frequencies (Float, default 0.5): Relief Balance weights for the 1/4, 1/2 and
 *   full resolution bands.
 * - Global Opacity (Float, default 1): multiplies the balanced height before Midlevel.
 * - Midlevel (Float, default 0.5): constant offset added to the output height.
 * - Height (Float): reconstructed approximate height field.
 *
 * Properties:
 * - Normal Format: OpenGL (+Y) default or DirectX (-Y), stored in `custom1` bit 0.
 * - Tileable: periodic Poisson solve, stored in `custom2` bit 0 (TEX_TILE_ON).
 * - Normalize: rescale the balanced zero-mean field to [-0.5, 0.5], stored in `custom2` bit 1.
 *
 * The CPU solver lives in `node_texture_normal_to_height_math.hh` and caches the reconstructed
 * field per evaluation cache with `tex_eval_grid_get`. The GPU implementation is an
 * OpClass::Global multistage compute pass mirroring the same equations.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "BLI_math_vector_types.hh"
#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "NOD_socket_declarations.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_normal_to_height_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_normal_to_height_node {

using namespace texture_normal_to_height;

namespace {

void gather_sliders(bNodeStack **in,
                    TexParams *p,
                    const int width,
                    const int height,
                    const float grid_z,
                    const short thread,
                    std::vector<float> &low,
                    std::vector<float> &mid,
                    std::vector<float> &high,
                    std::vector<float> &opacity,
                    std::vector<float> &midlevel,
                    float &low_c,
                    float &mid_c,
                    float &high_c,
                    float &opacity_c,
                    float &midlevel_c)
{
  const size_t count = size_t(width) * size_t(height);
  bNodeStack **reads[5] = {&in[1], &in[2], &in[3], &in[4], &in[5]};
  std::vector<float> *targets[5] = {&low, &mid, &high, &opacity, &midlevel};
  float *constants[5] = {&low_c, &mid_c, &high_c, &opacity_c, &midlevel_c};
  for (int k = 0; k < 5; ++k) {
    bNodeStack *stack = *reads[k];
    if (stack->data == nullptr) {
      *constants[k] = tex_input_value(stack, p, thread);
      continue;
    }
    targets[k]->resize(count);
    std::vector<float> &values = *targets[k];
    for (int py = 0; py < height; ++py) {
      if (tex_eval_is_cancelled()) {
        return;
      }
      const float co_y = texture_blur::grid_coordinate(py, height);
      for (int px = 0; px < width; ++px) {
        float co[3] = {texture_blur::grid_coordinate(px, width), co_y, grid_z};
        TexParams np = *p;
        np.co = co;
        np.previewco = co;
        values[size_t(py) * size_t(width) + size_t(px)] = tex_input_value(stack, &np, thread);
      }
    }
  }
}

void build_field(const std::vector<float> &normal_grid,
                 const int width,
                 const int height,
                 const bool directx,
                 const bool tileable,
                 const bool normalize,
                 const std::vector<float> &low,
                 const std::vector<float> &mid,
                 const std::vector<float> &high,
                 const std::vector<float> &opacity,
                 const std::vector<float> &midlevel,
                 const float low_c,
                 const float mid_c,
                 const float high_c,
                 const float opacity_c,
                 const float midlevel_c,
                 std::vector<float> &field)
{
  HeightFieldInputs inputs;
  inputs.width = width;
  inputs.height = height;
  inputs.normal_rgba = normal_grid.data();
  inputs.low_values = low.empty() ? nullptr : low.data();
  inputs.mid_values = mid.empty() ? nullptr : mid.data();
  inputs.high_values = high.empty() ? nullptr : high.data();
  inputs.opacity_values = opacity.empty() ? nullptr : opacity.data();
  inputs.midlevel_values = midlevel.empty() ? nullptr : midlevel.data();
  inputs.low_const = low_c;
  inputs.mid_const = mid_c;
  inputs.high_const = high_c;
  inputs.opacity_const = opacity_c;
  inputs.midlevel_const = midlevel_c;
  inputs.directx = directx;
  inputs.tileable = tileable;
  inputs.normalize = normalize;
  compute_height_field(inputs, field, []() { return tex_eval_is_cancelled(); });
}

}  // namespace

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  if (tex_eval_is_cancelled()) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  const bool directx = (node->custom1 & 1) != 0;
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const bool normalize = (node->custom2 & RELIEF_NORMALIZE) != 0;

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float grid_z = p->co[2];
  const size_t count = size_t(width) * size_t(height);

  const float tile_w = float(width);
  const float tile_h = float(height);
  auto sample_field = [&](const std::vector<float> &field) -> float {
    const float px = (p->co[0] * 0.5f + 0.5f) * tile_w - 0.5f;
    const float py = (p->co[1] * 0.5f + 0.5f) * tile_h - 0.5f;
    const float ix = std::floor(px);
    const float iy = std::floor(py);
    const float fx = px - ix;
    const float fy = py - iy;
    const int x0 = texture_blur::grid_resolve(int(ix), width, tileable);
    const int x1 = texture_blur::grid_resolve(int(ix) + 1, width, tileable);
    const int y0 = texture_blur::grid_resolve(int(iy), height, tileable);
    const int y1 = texture_blur::grid_resolve(int(iy) + 1, height, tileable);
    const float v00 = field[size_t(y0) * size_t(width) + size_t(x0)];
    const float v10 = field[size_t(y0) * size_t(width) + size_t(x1)];
    const float v01 = field[size_t(y1) * size_t(width) + size_t(x0)];
    const float v11 = field[size_t(y1) * size_t(width) + size_t(x1)];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
           (v01 * (1.0f - fx) + v11 * fx) * fy;
  };

  if (p->eval_cache != nullptr) {
    auto fill_normal = [&](std::vector<float> &values) -> bool {
      for (int py = 0; py < height; ++py) {
        if (tex_eval_is_cancelled()) {
          return false;
        }
        const float co_y = texture_blur::grid_coordinate(py, height);
        for (int px = 0; px < width; ++px) {
          float co[3] = {texture_blur::grid_coordinate(px, width), co_y, grid_z};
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
    auto normal_grid = tex_eval_grid_get(p->eval_cache,
                                         node,
                                         TEX_EVAL_GRID_RGBA,
                                         width,
                                         height,
                                         p->resolution_x,
                                         p->resolution_y,
                                         p->cfra,
                                         grid_z,
                                         fill_normal,
                                         4);
    if (normal_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }

    auto fill_field = [&](std::vector<float> &values) -> bool {
      std::vector<float> low, mid, high, opacity, midlevel;
      float low_c = kDefaultLowFreq;
      float mid_c = kDefaultMidFreq;
      float high_c = kDefaultHighFreq;
      float opacity_c = kDefaultOpacity;
      float midlevel_c = kDefaultMidlevel;
      gather_sliders(in,
                     p,
                     width,
                     height,
                     grid_z,
                     thread,
                     low,
                     mid,
                     high,
                     opacity,
                     midlevel,
                     low_c,
                     mid_c,
                     high_c,
                     opacity_c,
                     midlevel_c);
      if (tex_eval_is_cancelled()) {
        return false;
      }
      std::vector<float> result;
      build_field(normal_grid->values,
                  width,
                  height,
                  directx,
                  tileable,
                  normalize,
                  low,
                  mid,
                  high,
                  opacity,
                  midlevel,
                  low_c,
                  mid_c,
                  high_c,
                  opacity_c,
                  midlevel_c,
                  result);
      if (result.size() != values.size() || tex_eval_is_cancelled()) {
        return false;
      }
      values = std::move(result);
      return true;
    };
    auto field_grid = tex_eval_grid_get(p->eval_cache,
                                        node,
                                        TEX_EVAL_GRID_VALUE,
                                        width,
                                        height,
                                        p->resolution_x,
                                        p->resolution_y,
                                        p->cfra,
                                        grid_z,
                                        fill_field,
                                        1);
    if (field_grid == nullptr || tex_eval_is_cancelled()) {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }
    const float height_value = sample_field(field_grid->values);
    out[0] = out[1] = out[2] = out[3] = height_value;
    return;
  }

  /* No evaluation cache available: rebuild the field locally for this sample. */
  std::vector<float> normal_grid(count * 4);
  for (int py = 0; py < height; ++py) {
    if (tex_eval_is_cancelled()) {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }
    const float co_y = texture_blur::grid_coordinate(py, height);
    for (int px = 0; px < width; ++px) {
      float co[3] = {texture_blur::grid_coordinate(px, width), co_y, grid_z};
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      float rgba[4];
      tex_input_rgba(rgba, in[0], &np, thread);
      const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
      normal_grid[base + 0] = rgba[0];
      normal_grid[base + 1] = rgba[1];
      normal_grid[base + 2] = rgba[2];
      normal_grid[base + 3] = rgba[3];
    }
  }
  std::vector<float> low, mid, high, opacity, midlevel;
  float low_c = kDefaultLowFreq;
  float mid_c = kDefaultMidFreq;
  float high_c = kDefaultHighFreq;
  float opacity_c = kDefaultOpacity;
  float midlevel_c = kDefaultMidlevel;
  gather_sliders(in,
                 p,
                 width,
                 height,
                 grid_z,
                 thread,
                 low,
                 mid,
                 high,
                 opacity,
                 midlevel,
                 low_c,
                 mid_c,
                 high_c,
                 opacity_c,
                 midlevel_c);
  std::vector<float> field;
  build_field(normal_grid,
              width,
              height,
              directx,
              tileable,
              normalize,
              low,
              mid,
              high,
              opacity,
              midlevel,
              low_c,
              mid_c,
              high_c,
              opacity_c,
              midlevel_c,
              field);
  if (tex_eval_is_cancelled() || field.size() != count) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  const float height_value = sample_field(field);
  out[0] = out[1] = out[2] = out[3] = height_value;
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

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Color>("Normal"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .description("Tangent-space normal map encoded as linear RGB data");
  b.add_input<nodes::decl::Float>("Low Frequencies"_ustr)
      .default_value(kDefaultLowFreq)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Relief Balance weight for the low frequency height band");
  b.add_input<nodes::decl::Float>("Mid Frequencies"_ustr)
      .default_value(kDefaultMidFreq)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Relief Balance weight for the mid frequency height band");
  b.add_input<nodes::decl::Float>("High Frequencies"_ustr)
      .default_value(kDefaultHighFreq)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Relief Balance weight for the high frequency height band");
  b.add_input<nodes::decl::Float>("Global Opacity"_ustr)
      .default_value(kDefaultOpacity)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Overall height amplitude multiplier");
  b.add_input<nodes::decl::Float>("Midlevel"_ustr)
      .default_value(kDefaultMidlevel)
      .min(-10.0f)
      .max(10.0f)
      .description("Constant height offset applied to the output");
  b.add_output<nodes::decl::Float>("Height"_ustr)
      .description("Approximate height field reconstructed from the normal map");
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "normal_format", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Normal Format"), 0);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), 0);
  layout.prop(ptr, "normalize", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Normalize"), 0);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = FORMAT_OPENGL;
  node->custom2 = RELIEF_NORMALIZE;
}

}  // namespace texture_normal_to_height_node

void register_node_type_tex_normal_to_height()
{
  using namespace texture_normal_to_height_node;
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNormalToHeight"_ustr, TEX_NODE_NORMAL_TO_HEIGHT);
  ntype.ui_name = "Normal to Height";
  ntype.ui_description =
      "Reconstruct an approximate height field from a tangent-space normal map";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.default_width = 220;
  ntype.declare = declare;
  ntype.initfunc = init;
  ntype.draw_buttons = draw_buttons;
  ntype.exec_fn = exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
