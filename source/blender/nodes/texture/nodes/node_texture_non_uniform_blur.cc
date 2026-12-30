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
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Grayscale")},
    {-1, ""},
};

static float sample_grid(const TexEvalGridBuffer &grid, const float x, const float y, const int channel = 0)
{
  const int x0 = int(std::floor(x));
  const int y0 = int(std::floor(y));
  const float fx = x - float(x0);
  const float fy = y - float(y0);
  const auto read = [&](const int ix, const int iy) {
    const int tx = texture_blur::grid_resolve(ix, grid.width, true);
    const int ty = texture_blur::grid_resolve(iy, grid.height, true);
    return grid.values[(size_t(ty) * grid.width + tx) * 2 + channel];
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
  const bool linked_map = tex_socket_is_connected(node->input_sockets()[1]);
  if (samples == 1 || strength == 0.0f || (!linked_map && map == 0.0f)) {
    out[0] = tex_input_value(in[0], p, thread);
    return;
  }

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const bNodeSocket *image_socket = node->input_sockets()[0];
  const bNodeSocket *map_socket = node->input_sockets()[1];
  const bool shared_input = linked_map && tex_socket_is_connected(image_socket) &&
                            image_socket->link->fromsock == map_socket->link->fromsock;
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
        const size_t index = (size_t(y) * width + x) * 2;
        values[index] = tex_input_value(in[0], &params, thread);
        values[index + 1] = shared_input ? values[index] : tex_input_value(in[1], &params, thread);
      }
    }
    return true;
  };
  const auto grid = tex_eval_grid_get_or_local(p, node, TEX_EVAL_GRID_VALUE, width, height, 2, fill);
  if (!grid) {
    out[0] = 0.0f;
    return;
  }

  const int blades = std::clamp(int(node->custom2), 3, max_blades);
  const float stretch = 1.0f - clamped_field(tex_input_value(in[3], p, thread), 1.0f);
  const float shift = clamped_field(tex_input_value(in[4], p, thread), 1.0f);
  const float raw_angle = tex_input_value(in[5], p, thread);
  const float angle = std::isfinite(raw_angle) ? raw_angle : 0.0f;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float center_x = float(texture_blur::grid_index(p->co[0], width));
  const float center_y = float(texture_blur::grid_index(p->co[1], height));
  const Aperture &offsets = aperture(samples, blades);

  const float center = grid->values[(size_t(center_y) * width + int(center_x)) * 2];
  const float radius = std::min(max_radius, map * strength * intensity_scale);
  float feather = center;
  float blend = 0.0f;
  bool inside_edge = false;
  if (linked_map) {
    const float step = std::min(max_radius, strength * intensity_scale) *
                       (feather_extent / float(feather_half_taps));
    float map_sum = 0.0f;
    float gray_sum = 0.0f;
    float local_min = center;
    for (int y = -feather_half_taps; y <= feather_half_taps; y++) {
      for (int x = -feather_half_taps; x <= feather_half_taps; x++) {
        const float px = center_x + float(x) * step * float(width);
        const float py = center_y + float(y) * step * float(height);
        const float weight = float((feather_half_taps + 1 - std::abs(x)) *
                                   (feather_half_taps + 1 - std::abs(y)));
        const float gray = sample_grid(*grid, px, py);
        const float mask = shared_input ? gray : sample_grid(*grid, px, py, 1);
        map_sum += weight * clamped_field(mask, 1.0f);
        gray_sum += weight * gray;
        local_min = std::min(local_min, gray);
      }
    }
    feather = local_min + (gray_sum / feather_weight - local_min) * feather_gain;
    const float map_delta = map - map_sum / feather_weight;
    inside_edge = map_delta > 0.0f;
    const float t = std::clamp((std::abs(map_delta) - feather_low) /
                                   (feather_high - feather_low),
                               0.0f,
                               1.0f);
    blend = t * t * (3.0f - 2.0f * t);
  }
  if (radius == 0.0f) {
    out[0] = center + (feather - center) * blend;
    return;
  }
  const int directions = samples * directions_per_sample;
  float sum = 0.0f;
  for (int i = 0; i < directions; i++) {
    const float x = offsets[i].x + shift;
    const float y = offsets[i].y * stretch;
    const float dx = (c * x - s * y) * radius * float(width);
    const float dy = (s * x + c * y) * radius * float(height);
    float ray = center;
    /* Keep the darkest value crossed by the ray so a dark joint blocks light from a
     * neighboring shape. Annular weights integrate the area of the aperture. */
    for (int j = 0; j < radial_samples; j++) {
      const float t = (float(j) + 0.5f) / float(radial_samples);
      ray = std::min(ray, sample_grid(*grid, center_x + dx * t, center_y + dy * t));
      sum += float(2 * j + 1) * ray;
    }
  }
  const float blurred = sum / float(directions * radial_samples * radial_samples);
  /* Feather into the background without adding a bright rim inside the mask. */
  const float edge = inside_edge ? std::min(feather, blurred) : feather;
  out[0] = blurred + (edge - blurred) * blend;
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
