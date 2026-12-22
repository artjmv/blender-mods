/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Dirt for the Texture Node Editor (task AGE02).
 *
 * Sockets:
 * - Height (Float): scalar height field (red channel for Color/Vector links). Pits and creases
 *   below their neighbourhood accumulate dirt through the AO disc and the 3x3 cavity.
 * - Mask (Float): external mask multiplied into the output (0 excludes the pixel). Default 1.
 * - Amount (Float): dirt amount applied after contrast. 0 yields exactly 0. Clamped to
 *   [0, 1000], non-finite values count as 0.
 * - Contrast (Float): contrast around 0.5 applied to the contrasted occlusion factor before
 *   Amount. 1 is the identity, 0 collapses to the flat value 0.5. Clamped to [0, 100],
 *   non-finite values count as 1.
 * - Scale (Float): number of value-noise lattice cells across each image axis. Rounds to an
 *   integer in [0, 256]; 0 (or non-finite) disables the noise contribution.
 * - Dirt (Float): output dirt mask in [0, 1].
 *
 * Properties:
 * - tileable: wraps the AO, cavity and noise neighbourhoods across the tile boundaries.
 *
 * Reuse:
 * - COM01/COM02 pixel-grid helpers and the COM04 Soften kernel convention
 *   (`node_texture_blur_math.hh`, `node_texture_filter_math.hh`).
 *
 * Backends:
 * - CPU (`evaluate`): shared reference in `node_texture_dirt_math.hh`. Uses the real pixel grid
 *   when the consumer provides a resolution (Image Output/Viewer), otherwise the shared
 *   1024x1024 reference grid of COM01-COM04.
 * - GPU compute: classified `OpClass::Global`; the Height input is materialized whole and
 *   tapped at pixel centers with the GPU04 border rules (Repeat when Tileable, Extend
 *   otherwise), while Mask/Amount/Contrast/Scale are read at the current pixel center. The
 *   emitted GLSL mirrors the CPU math.
 * - Materials EEVEE/Cycles: no pixel grid, so the node is not supported there yet and the
 *   existing diagnostic pass-through fallback applies (Height passes through, same policy as
 *   COM01-COM04 and DST01-DST03).
 */

#include <algorithm>
#include <cmath>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_dirt_math.hh"
#include "node_texture_util.hh"

namespace blender {
namespace texture_dirt_node {

using namespace texture_dirt;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Height"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Mask"), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT,
     N_("Amount"),
     kDefaultAmount,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     kMaxAmount,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Contrast"),
     kDefaultContrast,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     kMaxContrast,
     PROP_NONE},
    {SOCK_FLOAT,
     N_("Scale"),
     kDefaultScale,
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     64.0f,
     PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Dirt")},
    {-1, ""},
};

/* `custom1` unused (0). `custom2` bit 0: TEX_TILE_ON. */

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const bool tileable = (node->custom2 & TEX_TILE_ON) != 0;
  const float mask = tex_input_value(in[1], p, thread);
  const float amount = tex_input_value(in[2], p, thread);
  const float contrast = tex_input_value(in[3], p, thread);
  const float scale = tex_input_value(in[4], p, thread);

  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const int center_x = std::clamp(texture_blur::grid_index(p->co[0], width), 0, width - 1);
  const int center_y = std::clamp(texture_blur::grid_index(p->co[1], height), 0, height - 1);

  auto sample_at = [&](const int px, const int py) -> float {
    float co[3];
    co[0] = texture_blur::grid_coordinate(px, width);
    co[1] = texture_blur::grid_coordinate(py, height);
    co[2] = p->co[2];
    TexParams np = *p;
    np.co = co;
    np.previewco = co;
    float rgba[4];
    tex_input_rgba(rgba, in[0], &np, thread);
    return rgba[0];
  };

  if (node->type_legacy == TEX_NODE_EDGE_WEAR) {
    // Positive discrete curvature: center minus the four axial taps at Width pixels.
    const int r = int(std::floor(std::clamp(contrast, 1.0f, 64.0f) + 0.5f));
    auto tap = [&](int x, int y) {
      return sample_at(resolve_index(center_x + x, width, tileable),
                       resolve_index(center_y + y, height, tileable));
    };
    const float mean = (tap(r, 0) + tap(-r, 0) + tap(0, r) + tap(0, -r)) * 0.25f;
    const float noise = noise_value(width, height, center_x, center_y, 32);
    const float gain = 1.0f - std::clamp(scale, 0.0f, 1.0f) * noise;
    out[0] = std::clamp((tap(0, 0) - mean) * sanitize_amount(amount), 0.0f, 1.0f) *
             gain * sanitize_mask(mask);
    return;
  }
  out[0] = dirt_value(width,
                      height,
                      center_x,
                      center_y,
                      tileable,
                      amount,
                      contrast,
                      scale,
                      mask,
                      sample_at);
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
  node->custom2 = 0;
}

static void draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
}

}  // namespace texture_dirt_node

void register_node_type_tex_edge_wear()
{
  using namespace texture_dirt_node;
  static bke::bNodeSocketTemplate wear_inputs[] = {
      {SOCK_FLOAT, N_("Height"), 0, 0, 0, 0, 0, 1, PROP_NONE},
      {SOCK_FLOAT, N_("Mask"), 1, 0, 0, 0, 0, 1, PROP_NONE},
      {SOCK_FLOAT, N_("Intensity"), 4, 0, 0, 0, 0, 1000, PROP_NONE},
      {SOCK_FLOAT, N_("Width"), 2, 0, 0, 0, 1, 64, PROP_NONE},
      {SOCK_FLOAT, N_("Noise"), 0.5f, 0, 0, 0, 0, 1, PROP_NONE},
      {-1, ""},
  };
  static bke::bNodeSocketTemplate wear_outputs[] = {{SOCK_FLOAT, N_("Wear")}, {-1, ""}};
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeEdgeWear"_ustr, TEX_NODE_EDGE_WEAR);
  ntype.ui_name = "Edge Wear";
  ntype.ui_description =
      "Mask convex height curvature at a pixel width with periodic noise";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, wear_inputs, wear_outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

void register_node_type_tex_dirt()
{
  using namespace texture_dirt_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeDirt"_ustr, TEX_NODE_DIRT);
  ntype.ui_name = "Dirt";
  ntype.ui_description =
      "Accumulate dirt from ambient occlusion, cavities, noise and an external mask";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.default_width = 180;
  ntype.draw_buttons = draw_buttons;
  ntype.initfunc = init;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
