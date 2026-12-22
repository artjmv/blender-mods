/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Pattern generator node for the Texture Node Editor, inspired by the Pattern generator of
 * Substance Designer. It produces a single-channel tileable mask from a small set of classic
 * tiling patterns (Checker, Bricks, Diamond, Lines, Grid, Dots and Diagonal Stripes) evaluated
 * on the procedural coordinate space of the texture evaluator.
 *
 * All patterns are periodic in the coordinate space with a period of two coordinate units on
 * both axes, so they are inherently tileable. The repeat counts are rounded to integers (and to
 * even integers where the pattern depends on cell parity) so the field closes across the tile
 * border. A cell-local approximate distance field feeds a shared smoothstep control for edge
 * softness; CPU, GLSL and Cycles use the same construction.
 *
 * GEN08 extends the node with periodic mathematical families (Stripes, Waves, Zigzag, Reticle,
 * Triangular Grid and Motif) and three appended socket controls (Phase, Orientation, Contrast).
 * Existing family ids 0..7 and the first six sockets keep their exact layout and formulas. The
 * Motif family evaluates the shared Shape library (`node_texture_shape_math.hh`) inside each
 * cell, selected by the curated `custom2` motif enum.
 */

#include <algorithm>
#include <cmath>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_vector_c.hh"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_shape_math.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {
namespace texture_pattern {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_VECTOR,
     N_("Vector"),
     0.0f,
     0.0f,
     0.0f,
     0.0f,
     -10000.0f,
     10000.0f,
     PROP_NONE},
    {SOCK_FLOAT, N_("Repeat X"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Repeat Y"), 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 64.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Offset"), 0.5f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Width"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Softness"), 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Phase"), 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Orientation"), 0.0f, 0.0f, 0.0f, 0.0f, -360.0f, 360.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Contrast"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Mask")},
    {-1, ""},
};

static constexpr float PATTERN_EPSILON = 1.0e-6f;

/* Keep in sync with the RNA enum, the GLSL emitter in `node_texture_gpu.cc` and the Cycles
 * lowering in `intern/cycles/blender/shader.cpp`. */
enum ePatternCellParity {
  PARITY_NONE = 0,
  PARITY_EVEN_XY = 1,
  PARITY_EVEN_Y = 2,
};

/** Number of whole cells across the two-unit coordinate period. */
static float cell_count(const float repeat, const bool even_only)
{
  if (even_only) {
    const float half = std::floor(repeat * 0.5f + 0.5f);
    return 2.0f * std::clamp(half, 1.0f, 32.0f);
  }
  return std::clamp(std::floor(repeat + 0.5f), 1.0f, 64.0f);
}

static int parity_requirement(const int kind)
{
  switch (kind) {
    case TEX_PATTERN_CHECKER:
      return PARITY_EVEN_XY;
    case TEX_PATTERN_BRICKS:
      return PARITY_EVEN_Y;
    default:
      return PARITY_NONE;
  }
}

static float smooth_edge(const float d, const float softness)
{
  if (softness <= PATTERN_EPSILON) {
    return d > 0.0f ? 1.0f : 0.0f;
  }
  const float t = std::clamp(0.5f + d / softness, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

static int sanitize_motif(const int motif)
{
  switch (motif) {
    case TEX_PATTERN_MOTIF_CIRCLE:
    case TEX_PATTERN_MOTIF_DIAMOND:
    case TEX_PATTERN_MOTIF_HEXAGON:
    case TEX_PATTERN_MOTIF_STAR:
    case TEX_PATTERN_MOTIF_CROSS:
    case TEX_PATTERN_MOTIF_RING:
    case TEX_PATTERN_MOTIF_CRESCENT:
    case TEX_PATTERN_MOTIF_ARROW:
      return motif;
    default:
      return TEX_PATTERN_MOTIF_STAR;
  }
}

/** Contrast control: 0.5 is identity, 0/1 halve/double the slope around mid grey. */
static float apply_contrast(const float v, const float contrast)
{
  const float c = std::exp2((std::clamp(contrast, 0.0f, 1.0f) - 0.5f) * 4.0f);
  return std::clamp(0.5f + (v - 0.5f) * c, 0.0f, 1.0f);
}

/** GEN08 periodic mathematical families. Coordinates stay in cell units with period two units;
 * Orientation is quantised to quarter turns so the lattice remains closed across the tile. */
static float evaluate_advanced(const float coord[3],
                               const float repeat_x,
                               const float repeat_y,
                               const float width,
                               const float softness,
                               const float phase,
                               const float orientation,
                               const float contrast,
                               const int kind,
                               const int motif)
{
  const float nx = cell_count(repeat_x, false);
  const float ny = cell_count(repeat_y, false);
  const float qx0 = coord[0] * 0.5f * nx;
  const float qy0 = coord[1] * 0.5f * ny;
  const float turns = std::floor(orientation / 90.0f + 0.5f);
  const float quarter = turns - 4.0f * std::floor(turns / 4.0f);
  float qx;
  float qy;
  if (quarter < 0.5f) {
    qx = qx0;
    qy = qy0;
  }
  else if (quarter < 1.5f) {
    qx = qy0;
    qy = -qx0;
  }
  else if (quarter < 2.5f) {
    qx = -qx0;
    qy = -qy0;
  }
  else {
    qx = -qy0;
    qy = qx0;
  }
  qx += phase;

  const float half = 0.5f * std::clamp(width, 0.0f, 1.0f);

  if (kind == TEX_PATTERN_MOTIF) {
    const float ux = (qx - std::floor(qx)) - 0.5f;
    const float uy = (qy - std::floor(qy)) - 0.5f;
    texture_shape::ShapeParams params;
    params.shape = sanitize_motif(motif);
    params.tile_flags = 0;
    params.size_x = std::max(half, 0.05f);
    params.size_y = std::max(half, 0.05f);
    params.softness = softness;
    const texture_shape::ShapeSample sample = texture_shape::evaluate_shape(ux, uy, params);
    return apply_contrast(sample.mask, contrast);
  }

  const float fx = qx - std::floor(qx);
  const float fy = qy - std::floor(qy);
  const float ux = fx - 0.5f;
  const float uy = fy - 0.5f;

  float d = 0.0f;
  switch (kind) {
    case TEX_PATTERN_STRIPES: {
      const float d_main = half - std::fabs(ux);
      const float secondary = 0.35f * half;
      const float d_second = secondary - (0.5f - std::fabs(ux));
      d = std::max(d_main, d_second);
      break;
    }
    case TEX_PATTERN_WAVES: {
      const float y0 = 0.25f * std::sin(6.28318530717958647692f * fx);
      d = half - std::fabs(uy - y0);
      break;
    }
    case TEX_PATTERN_ZIGZAG: {
      const float y0 = 0.25f * (2.0f * std::fabs(2.0f * fx - 1.0f) - 1.0f);
      d = half - std::fabs(uy - y0);
      break;
    }
    case TEX_PATTERN_RETICLE: {
      /* Thin square frame on the cell boundaries plus an inner crosshair spanning half
       * the cell; the gap between frame and arms distinguishes it from GRID. */
      const float frame_w = 0.25f * half;
      const float frame_x = frame_w - (0.5f - std::fabs(ux));
      const float frame_y = frame_w - (0.5f - std::fabs(uy));
      const float arm = 0.35f * half;
      const float cross_h = std::min(arm - std::fabs(ux), 0.25f - std::fabs(uy));
      const float cross_v = std::min(0.25f - std::fabs(ux), arm - std::fabs(uy));
      d = std::max(std::max(frame_x, frame_y), std::max(cross_h, cross_v));
      break;
    }
    case TEX_PATTERN_TRI_GRID: {
      const float d_grid = std::max(half - std::fabs(ux), half - std::fabs(uy));
      const float fs = (qx + qy) - std::floor(qx + qy);
      const float d_diag = half - std::min(fs, 1.0f - fs);
      d = std::max(d_grid, d_diag);
      break;
    }
    default:
      d = 0.0f;
      break;
  }
  return apply_contrast(smooth_edge(d, softness), contrast);
}

static float evaluate_pattern(const float coord[3],
                              const float repeat_x,
                              const float repeat_y,
                              const float offset,
                              const float width,
                              const float softness,
                              const float phase,
                              const float orientation,
                              const float contrast,
                              const int kind,
                              const int motif)
{
  const int k = std::clamp(kind, 0, int(TEX_PATTERN_MAX) - 1);
  if (k >= TEX_PATTERN_STRIPES) {
    return evaluate_advanced(
        coord, repeat_x, repeat_y, width, softness, phase, orientation, contrast, k, motif);
  }
  const int parity = parity_requirement(k);
  const float nx = cell_count(repeat_x, parity == PARITY_EVEN_XY);
  const float ny = cell_count(repeat_y, parity == PARITY_EVEN_Y || parity == PARITY_EVEN_XY);

  /* Cell units: the coordinate interval [-1, 1] spans `nx` cells on X (period two units). */
  const float qx = coord[0] * 0.5f * nx;
  const float qy = coord[1] * 0.5f * ny;
  const float fy = qy - std::floor(qy);

  if (k == TEX_PATTERN_CHECKER) {
    const float cell_x = std::floor(qx);
    const float cell_y = std::floor(qy);
    const float px = cell_x - 2.0f * std::floor(cell_x * 0.5f);
    const float py = cell_y - 2.0f * std::floor(cell_y * 0.5f);
    const float fx = qx - cell_x;
    const float ux = fx - 0.5f;
    const float uy = fy - 0.5f;
    const float edge = 0.5f - std::max(std::fabs(ux), std::fabs(uy));
    const bool odd = std::fabs(px - py) > 0.5f;
    if (softness <= PATTERN_EPSILON) {
      return odd ? 1.0f : 0.0f;
    }
    const float t = std::clamp(edge / softness, 0.0f, 1.0f);
    const float s = t * t * (3.0f - 2.0f * t);
    return odd ? (0.5f + 0.5f * s) : (0.5f - 0.5f * s);
  }

  float fx;
  if (k == TEX_PATTERN_BRICKS) {
    const float row = std::floor(qy);
    const float row_parity = row - 2.0f * std::floor(row * 0.5f);
    const float shifted_x = qx - row_parity * offset;
    fx = shifted_x - std::floor(shifted_x);
  }
  else {
    fx = qx - std::floor(qx);
  }
  const float ux = fx - 0.5f;
  const float uy = fy - 0.5f;
  const float half = 0.5f * std::clamp(width, 0.0f, 1.0f);

  float d;
  switch (k) {
    case TEX_PATTERN_BRICKS:
      d = std::min(half - std::fabs(ux), half - std::fabs(uy));
      break;
    case TEX_PATTERN_DIAMOND:
      d = half - (std::fabs(ux) + std::fabs(uy));
      break;
    case TEX_PATTERN_LINES_H:
      d = half - std::fabs(uy);
      break;
    case TEX_PATTERN_LINES_V:
      d = half - std::fabs(ux);
      break;
    case TEX_PATTERN_GRID:
      d = std::max(half - std::fabs(ux), half - std::fabs(uy));
      break;
    case TEX_PATTERN_DOTS:
      d = half - std::sqrt(ux * ux + uy * uy);
      break;
    case TEX_PATTERN_DIAGONAL: {
      const float s = qx + qy;
      const float fs = s - std::floor(s);
      const float ud = fs - 0.5f;
      d = half - std::fabs(ud);
      break;
    }
    default:
      d = 0.0f;
      break;
  }
  return smooth_edge(d, softness);
}

static void colorfn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float coord[3];
  const bNodeSocket *coord_sock = static_cast<const bNodeSocket *>(node->inputs.first());
  const bNodeLink *link = coord_sock != nullptr ? coord_sock->link : nullptr;
  const bool linked = link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
                      (link->flag & NODE_LINK_VALID);
  if (linked) {
    tex_input_vec(coord, in[0], p, thread);
  }
  else {
    /* Unlinked Vector samples the implicit procedural coordinate like modern texture nodes. */
    copy_v3_v3(coord, p->co);
  }

  const float repeat_x = tex_input_value(in[1], p, thread);
  const float repeat_y = tex_input_value(in[2], p, thread);
  const float offset = tex_input_value(in[3], p, thread);
  const float width = tex_input_value(in[4], p, thread);
  const float softness = tex_input_value(in[5], p, thread);
  const float phase = tex_input_value(in[6], p, thread);
  const float orientation = tex_input_value(in[7], p, thread);
  const float contrast = tex_input_value(in[8], p, thread);

  *out = evaluate_pattern(coord,
                          repeat_x,
                          repeat_y,
                          offset,
                          width,
                          softness,
                          phase,
                          orientation,
                          contrast,
                          node->custom1,
                          node->custom2);
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], colorfn, static_cast<TexCallData *>(data));
}

static void pattern_init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = TEX_PATTERN_CHECKER;
  node->custom2 = TEX_PATTERN_MOTIF_STAR;
}

static void pattern_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "pattern", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
  if (RNA_enum_get(ptr, "pattern") == TEX_PATTERN_MOTIF) {
    layout.prop(ptr, "motif", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
  }
}

}  // namespace texture_pattern

void register_node_type_tex_pattern()
{
  using namespace texture_pattern;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodePattern"_ustr, TEX_NODE_PATTERN);
  ntype.ui_name = "Pattern";
  ntype.ui_description = "Generate a tileable procedural pattern mask";
  ntype.nclass = NODE_CLASS_PATTERN;
  ntype.default_width = 160;
  ntype.draw_buttons = pattern_draw_buttons;
  ntype.initfunc = pattern_init;
  ntype.exec_fn = exec;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  bke::node_register_type(ntype);
}

}  // namespace blender
