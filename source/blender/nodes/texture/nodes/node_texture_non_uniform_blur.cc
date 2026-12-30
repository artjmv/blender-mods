/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_node.hh"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_non_uniform_blur_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace {

using namespace texture_non_uniform_blur;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Grayscale"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Blur Map"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Intensity"), 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, max_intensity, PROP_NONE},
    {SOCK_FLOAT, N_("Anisotropy"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Asymmetry"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_FACTOR},
    {SOCK_FLOAT, N_("Angle"), 0.0f, 0.0f, 0.0f, 0.0f, -6.283185f, 6.283185f, PROP_ANGLE},
    {SOCK_BOOLEAN, N_("No Tiling"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Grayscale")},
    {-1, ""},
};

static float sample_grid(const TexEvalGridBuffer &grid,
                         const float x,
                         const float y,
                         const bool tileable)
{
  const int x0 = int(std::floor(x));
  const int y0 = int(std::floor(y));
  const float fx = x - float(x0);
  const float fy = y - float(y0);
  const auto read = [&](const int ix, const int iy) {
    const int tx = texture_blur::grid_resolve(ix, grid.width, tileable);
    const int ty = texture_blur::grid_resolve(iy, grid.height, tileable);
    return grid.values[size_t(ty) * grid.width + tx];
  };
  const float a = read(x0, y0) * (1.0f - fx) + read(x0 + 1, y0) * fx;
  const float b = read(x0, y0 + 1) * (1.0f - fx) + read(x0 + 1, y0 + 1) * fx;
  return a * (1.0f - fy) + b * fy;
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const int samples = std::clamp(int(node->custom1), 1, max_samples);
  const float strength = clamped_field(tex_input_value(in[2], p, thread), max_intensity);
  const float map = clamped_field(tex_input_value(in[1], p, thread), 1.0f);
  const float radius = std::min(max_radius, map * strength * intensity_scale);
  if (radius == 0.0f) {
    out[0] = tex_input_value(in[0], p, thread);
    return;
  }

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const TexEvalGridFill fill = [&](std::vector<float> &values) {
    for (int y = 0; y < height; y++) {
      if (tex_eval_is_cancelled()) {
        return false;
      }
      for (int x = 0; x < width; x++) {
        float co[3] = {texture_blur::grid_coordinate(x, width),
                       texture_blur::grid_coordinate(y, height),
                       p->co[2]};
        TexParams params = *p;
        params.co = params.previewco = co;
        values[size_t(y) * width + x] = tex_input_value(in[0], &params, thread);
      }
    }
    return true;
  };
  const auto grid = tex_eval_grid_get_or_local(p, node, TEX_EVAL_GRID_VALUE, width, height, 1, fill);
  if (!grid) {
    out[0] = 0.0f;
    return;
  }

  const int blades = std::clamp(int(node->custom2), 1, max_blades);
  const float stretch = 1.0f - clamped_field(tex_input_value(in[3], p, thread), 1.0f);
  const float shift = clamped_field(tex_input_value(in[4], p, thread), 1.0f);
  const float raw_angle = tex_input_value(in[5], p, thread);
  const bool tileable = tex_input_value(in[6], p, thread) == 0.0f;
  const float angle = std::isfinite(raw_angle) ? raw_angle : 0.0f;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float center_x = float(texture_blur::grid_index(p->co[0], width));
  const float center_y = float(texture_blur::grid_index(p->co[1], height));
  const Aperture &offsets = aperture(blades);
  const float center = grid->values[size_t(center_y) * width + int(center_x)];
  float sum = center;
  for (int blade = 0; blade < blades; blade++) {
    const float x = offsets[blade].x + shift;
    const float y = offsets[blade].y * stretch;
    const float dx = (c * x - s * y) * radius * float(width);
    const float dy = (s * x + c * y) * radius * float(height);
    float ray = center;
    /* Increasing the sample count adds radial taps to each blade. Retain the lowest
     * value along the ray so an intervening dark gap cannot light the near shape. */
    for (int sample = 1; sample <= samples; sample++) {
      const float t = std::sqrt(float(sample) / float(samples));
      ray = std::min(ray, sample_grid(*grid, center_x + dx * t, center_y + dy * t, tileable));
      sum += ray;
    }
  }
  out[0] = sum / float(1 + blades * samples);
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

static void init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = max_samples;
  node->custom2 = max_blades;
}

static void draw_buttons(ui::Layout &layout, bContext * /*context*/, PointerRNA *ptr)
{
  layout.prop(ptr, "samples", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Samples"), ICON_NONE);
  layout.prop(ptr, "blades", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Blades"), ICON_NONE);
}

}  // namespace

void register_node_type_tex_non_uniform_blur()
{
  static bke::bNodeType ntype;
  tex_node_type_base(&ntype, "TextureNodeNonUniformBlur"_ustr, TEX_NODE_NON_UNIFORM_BLUR);
  ntype.ui_name = "Non Uniform Blur Grayscale";
  ntype.ui_description = "Blur a grayscale texture with a radius controlled by a local map";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 205;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;
  bke::node_register_type(ntype);
}

}  // namespace blender
