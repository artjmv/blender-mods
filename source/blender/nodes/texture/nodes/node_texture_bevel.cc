/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_bevel_math.hh"
#include "node_texture_blur_math.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_bevel_node {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Curve Start"), 0.0f, 0, 0, 0, 0, 1, PROP_NONE},
    {SOCK_FLOAT, N_("Curve End"), 0.27f, 0, 0, 0, 0, 1, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Bevel")},
    {-1, ""},
};

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_bevel;

  if (tex_eval_is_cancelled()) {
    out[0] = 0.0f;
    return;
  }
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);
  const bool curve = node->custom3 != 0 && (node->custom2 & TEX_BEVEL_CURVE);
  const float a = curve ? std::clamp(tex_input_value(in[2], p, thread), 0.f, 1.f) : 0;
  const float b = curve ? std::clamp(tex_input_value(in[3], p, thread), 0.f, 1.f) : 0;
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_phi_at = [&](const int px, const int py) -> float {
    if (tex_eval_is_cancelled()) {
      return 0.0f;
    }
    float co[3];
    co[0] = texture_blur::grid_coordinate(texture_blur::grid_resolve(px, width, tileable), width);
    co[1] = texture_blur::grid_coordinate(texture_blur::grid_resolve(py, height, tileable),
                                          height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0] - threshold;
  };

  /* A materialization owns a fixed frame and grid. A linked threshold can vary per
   * destination pixel, so retain the point sampler in that case and for arbitrary Z. */
  TexBevelField *field = nullptr;
  if (p->eval_cache && !in[1]->data && p->co[2] == 0 && !p->mtex && node->custom3 != 0 &&
      std::isfinite(threshold))
  {
    std::lock_guard lock(p->eval_cache->mutex);
    auto &fields = p->eval_cache->bevel_fields;
    for (const auto &candidate : fields) {
      if (candidate->node == node && candidate->width == width && candidate->height == height &&
          candidate->threshold == threshold)
      {
        field = candidate.get();
        break;
      }
    }
    if (!field) {
      fields.push_back(std::make_unique<TexBevelField>());
      field = fields.back().get();
      field->node = node;
      field->width = width;
      field->height = height;
      field->threshold = threshold;
      field->ready = std::make_unique<std::once_flag[]>(height);
      field->phi.resize(size_t(width) * height);
      field->row_dx.resize(size_t(width) * height);
    }
  }

  auto row_at = [&](int y) -> const float * {
    const float *phi_row = field->phi.data() + size_t(y) * width;
    std::call_once(field->ready[y], [&]() {
      float *phi = const_cast<float *>(phi_row);
      float *row_dx = field->row_dx.data() + size_t(y) * width;
      for (int x = 0; x < width; x++) {
        if ((x & 31) == 0 && tex_eval_is_cancelled()) {
          for (int rx = x; rx < width; rx++) {
            phi[rx] = 0.0f;
            row_dx[rx] = 0.0f;
          }
          return;
        }
        phi[x] = sample_phi_at(x, y);
      }
      if (tex_eval_is_cancelled()) {
        return;
      }
      auto boundary_cross = [&](int bx, float &coord) -> bool {
        int nx = bx + 1;
        if (nx >= width) {
          if (!tileable) {
            return false;
          }
          nx = 0;
        }
        const float pa = phi[bx];
        const float pb = phi[nx];
        if ((pa > 0.0f) == (pb > 0.0f)) {
          return false;
        }
        coord = float(bx) + cross_fraction(pa, pb);
        return true;
      };
      bool any = false;
      float cmin = 0.0f, cmax = 0.0f;
      const int last_bx = tileable ? width : width - 1;
      for (int bx = 0; bx < last_bx; bx++) {
        float c;
        if (boundary_cross(bx, c)) {
          if (!any) {
            cmin = cmax = c;
            any = true;
          }
          else {
            cmin = std::min(cmin, c);
            cmax = std::max(cmax, c);
          }
        }
      }
      if (!tileable) {
        float last = -1.0e30f;
        for (int x = 0; x < width; x++) {
          if (x > 0) {
            float c;
            if (boundary_cross(x - 1, c)) {
              last = c;
            }
          }
          row_dx[x] = last > -1.0e29f ? float(x) - last : float(width);
        }
        float next = 1.0e30f;
        for (int x = width - 1; x >= 0; x--) {
          if (x < width - 1) {
            float c;
            if (boundary_cross(x, c)) {
              next = c;
            }
          }
          const float left = row_dx[x];
          const float right = next < 1.0e29f ? next - float(x) : float(width);
          if (left >= float(width) && right >= float(width)) {
            row_dx[x] = float(width);
          }
          else {
            row_dx[x] = left <= right ? -left : right;
          }
        }
      }
      else if (!any) {
        for (int x = 0; x < width; x++) {
          row_dx[x] = float(width);
        }
      }
      else {
        float wrap_c = 0.0f;
        const bool has_wrap = boundary_cross(width - 1, wrap_c);
        float last = has_wrap ? wrap_c - float(width) : cmax - float(width);
        for (int x = 0; x < width; x++) {
          if (x > 0) {
            float c;
            if (boundary_cross(x - 1, c)) {
              last = c;
            }
          }
          row_dx[x] = float(x) - last;
        }
        float next = has_wrap ? wrap_c : cmin + float(width);
        for (int x = width - 1; x >= 0; x--) {
          if (x < width - 1) {
            float c;
            if (boundary_cross(x, c)) {
              next = c;
            }
          }
          const float left = row_dx[x];
          const float right = next - float(x);
          row_dx[x] = left <= right ? -left : right;
        }
      }
    });
    return phi_row;
  };

  auto cached_height = [&](int x, int y) {
    if (tex_eval_is_cancelled()) {
      return 0.0f;
    }
    const float phi0 = row_at(y)[x];
    if (tex_eval_is_cancelled()) {
      return 0.0f;
    }
    const bool fg = phi0 > 0.0f;
    const Direction direction = resolved_direction(node->custom2, node->custom3);
    if (direction != Direction::Both && fg == (direction == Direction::Outside)) {
      return float(fg);
    }
    const float radius = std::abs(node->custom3);
    auto phi_field = [&](int px, int py) -> float {
      if (tileable) {
        px = ((px % width) + width) % width;
        py = ((py % height) + height) % height;
      }
      else {
        px = std::clamp(px, 0, width - 1);
        py = std::clamp(py, 0, height - 1);
      }
      row_at(py);
      return field->phi[size_t(py) * width + px];
    };
    auto rowdx_field = [&](int xcol, int yy) -> float {
      if (tileable) {
        yy = ((yy % height) + height) % height;
      }
      else if (yy < 0 || yy >= height) {
        return float(width);
      }
      row_at(yy);
      return field->row_dx[size_t(yy) * width + xcol];
    };
    const bool angular = (node->custom2 & TEX_BEVEL_ANGULAR) != 0;
    const float best = contour_distance2(x,
                                         y,
                                         width,
                                         height,
                                         tileable,
                                         angular,
                                         radius,
                                         phi_field,
                                         rowdx_field,
                                         []() { return tex_eval_is_cancelled(); });
    if (tex_eval_is_cancelled()) {
      return 0.0f;
    }
    const float t = std::min(1.0f, std::sqrt(best) / radius);
    const float value = profile_at(direction == Direction::Outside ? 1 - t : t,
                                   node->custom2, node->custom1, a, b);
    return direction == Direction::Both ? 0.5f + (fg ? 0.5f : -0.5f) * value : value;
  };

  auto ramp = [&](int x, int y) {
    if (field) {
      return cached_height(texture_blur::grid_resolve(x, width, tileable),
                           texture_blur::grid_resolve(y, height, tileable));
    }
    return height_at(texture_blur::grid_resolve(x, width, tileable),
                     texture_blur::grid_resolve(y, height, tileable),
                     width,
                     height,
                     node->custom3,
                     node->custom2,
                     node->custom1,
                     a,
                     b,
                     tileable,
                     sample_phi_at,
                     []() { return tex_eval_is_cancelled(); });
  };
  const float center = ramp(center_x, center_y);
  if (tex_eval_is_cancelled()) {
    out[0] = 0.0f;
    return;
  }
  float blur = std::abs(node->custom3) * node->custom4;
  if (node->custom2 & TEX_BEVEL_NON_UNIFORM)
    blur *= 4 * center * (1 - center);
  const int dx = int(blur * width + 0.5f), dy = int(blur * height + 0.5f);
  out[0] = center;
  if (dx || dy) {
    float sum = 0;
    for (int j = -1; j <= 1; j++)
      for (int i = -1; i <= 1; i++) {
        const float val = (i || j) ? ramp(center_x + i * dx, center_y + j * dy) : center;
        sum += val * (i ? 1 : 2) * (j ? 1 : 2);
      }
    out[0] = sum / 16;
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
  node->custom1 = TEX_BEVEL_PROFILE_LINEAR;
  node->custom2 = TEX_TILE_ON | TEX_BEVEL_NON_UNIFORM | TEX_BEVEL_CURVE;
  node->custom3 = 0.2f;
  node->custom4 = 0;
}

static void update(bNodeTree *tree, bNode *node)
{
  int index = 0;
  for (bNodeSocket *sock = node->inputs.first(); sock; sock = sock->next, index++) {
    if (index >= 2)
      bke::node_set_socket_availability(*tree, *sock, node->custom2 & TEX_BEVEL_CURVE);
  }
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "direction", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Direction"), ICON_NONE);
  layout.prop(ptr, "distance", ui::ITEM_R_SLIDER, IFACE_("Distance"), ICON_NONE);
  layout.prop(ptr, "corner_type", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Corner Type"), ICON_NONE);
  layout.prop(ptr, "smoothing", ui::ITEM_R_SLIDER, IFACE_("Smoothing"), ICON_NONE);
  layout.prop(ptr, "use_non_uniform_blur", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Use Non-Uniform Blur"), ICON_NONE);
  layout.prop(ptr, "use_custom_curve", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Use Custom Curve"), ICON_NONE);
  if (!RNA_boolean_get(ptr, "use_custom_curve"))
    layout.prop(ptr, "profile", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Profile"), ICON_NONE);
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_bevel_node

void register_node_type_tex_bevel()
{
  using namespace texture_bevel_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeBevel"_ustr, TEX_NODE_BEVEL);
  ntype.ui_name = "Bevel";
  ntype.ui_description = "Bevel a mask inward or outward in UV space";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 220;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
