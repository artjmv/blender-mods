/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edinterface
 *
 * Levels histogram template for the Texture Node Levels node: a histogram box with the
 * transfer curve and five draggable triangular handles (input min / gamma / input max on
 * top, output min / output max at the bottom), bound directly to the node's sockets.
 * `but->poin` is the `bNode`; drawing/handling live in `interface_draw.cc` /
 * `interface_handlers.cc` (`draw_but_LEVELSHISTOGRAM` / `do_but_LEVELSHISTOGRAM`).
 */

#include <algorithm>

#include "BLI_rect.hh"
#include "BLI_string_utf8.hh"

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "UI_interface_layout.hh"
#include "interface_intern.hh"

namespace blender::ui {

void template_levels_histogram(Layout *layout, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);

  Block *block = layout->block();
  layout->use_property_split_set(false);

  const int width = std::min(std::max(layout->width(), int(UI_UNIT_X * 4)), int(UI_UNIT_X * 10));
  /* Value Scan/Range feedback ramp: same height as the Color Ramp preview
   * template (one UI_UNIT_Y row), not the tall Levels histogram. */
  const bool is_feedback_ramp = STREQ(node->idname, "TextureNodeValueScan") ||
                                STREQ(node->idname, "TextureNodeValueRange");
  /* Same scale as Color Ramp: bar = UI_UNIT_Y, each handle row adds
   * (UI_UNIT_Y/3.5)*1.4 + (UI_UNIT_Y/3.5)/2 ~= 0.54*UI_UNIT_Y. */
  const int height = is_feedback_ramp ? int(UI_UNIT_Y) : int(UI_UNIT_Y * 2.4f);
  layout->row(false);
  uiDefBut(block,
           ButtonType::LevelsHistogram,
           "",
           0,
           0,
           short(width),
           short(height),
           node,
           0.0f,
           1.0f,
           TIP_("Levels: drag the top triangles (Input Min / Gamma / Input Max) and the "
                "bottom triangles (Output Min / Output Max)"));
}

}  // namespace blender::ui
