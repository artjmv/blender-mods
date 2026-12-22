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
    {SOCK_FLOAT, N_("Curve Start"), 0.25f, 0, 0, 0, 0, 1, PROP_NONE},
    {SOCK_FLOAT, N_("Curve End"), 0.75f, 0, 0, 0, 0, 1, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Bevel")},
    {-1, ""},
};

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  using namespace texture_bevel;

  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float threshold = tex_input_value(in[1], p, thread);
  const bool curve = node->custom2 & TEX_BEVEL_CURVE;
  const float a = curve ? std::clamp(tex_input_value(in[2], p, thread), 0.f, 1.f) : 0;
  const float b = curve ? std::clamp(tex_input_value(in[3], p, thread), 0.f, 1.f) : 0;
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = texture_blur::grid_index(p->co[0], width);
  const int center_y = texture_blur::grid_index(p->co[1], height);

  auto sample_at = [&](const int px, const int py) -> bool {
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
    return rgba[0] > threshold;
  };

  auto ramp = [&](int x, int y) {
    return height_at(texture_blur::grid_resolve(x, width, tileable),
                     texture_blur::grid_resolve(y, height, tileable),
                     width,
                     height,
                     node->custom3,
                     node->custom2,
                     node->custom1,
                     a,
                     b,
                     sample_at);
  };
  const float center = ramp(center_x, center_y);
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
  node->custom1 = TEX_BEVEL_PROFILE_SMOOTH;
  node->custom2 = TEX_TILE_ON;
  node->custom3 = -0.01f;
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
