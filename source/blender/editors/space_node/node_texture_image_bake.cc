/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 */

#include <cstring>

#include "DNA_node_types.h"
#include "DNA_space_types.h"

#include "BKE_context.hh"
#include "BKE_image.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"

#include "ED_node_c.hh"
#include "ED_screen.hh"

#include "NOD_texture.h"

#include "RNA_access.hh"
#include "RNA_builder.hh"
#include "RNA_define.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_intern.hh" /* own include */

namespace blender {

namespace ed::space_node {

static bool node_texture_image_bake_poll(bContext *C)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  return snode && snode->edittree && snode->edittree->type == NTREE_TEXTURE;
}

static bNode *find_bake_target_node(bNodeTree *ntree, wmOperator *op)
{
  char node_name[MAX_NAME] = "";
  RNA_string_get(op->ptr, "node_name", node_name);
  if (node_name[0] != '\0') {
    for (bNode *node : ntree->all_nodes()) {
      if (STREQ(node->name, node_name)) {
        return node;
      }
    }
    return nullptr;
  }
  return bke::node_get_active(*ntree);
}

static wmOperatorStatus node_texture_image_bake_exec(bContext *C, wmOperator *op)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  SpaceNode *snode = CTX_wm_space_node(C);
  bNodeTree *ntree = snode ? snode->edittree : nullptr;
  if (ntree == nullptr) {
    BKE_report(op->reports, RPT_ERROR, "No texture node tree is active");
    return OPERATOR_CANCELLED;
  }

  bNode *node = find_bake_target_node(ntree, op);
  if (node == nullptr) {
    BKE_report(op->reports, RPT_ERROR, "Image Output node not found");
    return OPERATOR_CANCELLED;
  }
  if (!STREQ(node->idname, "TextureNodeImageOutput")) {
    BKE_report(op->reports, RPT_ERROR, "Active node is not an Image Output node");
    return OPERATOR_CANCELLED;
  }

  Image *image = nullptr;
  char error[256] = "";
  const int cfra = scene ? scene->r.cfra : 1;
  if (!ntreeTexBakeImageOutput(bmain, ntree, node, cfra, &image, error, sizeof(error))) {
    BKE_report(op->reports, RPT_ERROR, error[0] ? error : "Image bake failed");
    return OPERATOR_CANCELLED;
  }

  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain, ntree->id);
  if (image) {
    WM_event_add_notifier(C, NC_IMAGE | NA_EDITED, image);
  }
  WM_event_add_notifier(C, NC_NODE | NA_EDITED, &ntree->id);
  if (ntree->owner_id) {
    WM_event_add_notifier(C, NC_TEXTURE | NA_EDITED, ntree->owner_id);
  }
  return OPERATOR_FINISHED;
}

void NODE_OT_texture_image_bake(wmOperatorType *ot)
{
  ot->name = "Bake Image Output";
  ot->description = "Bake the connected procedural branch into the output image";
  ot->idname = "NODE_OT_texture_image_bake";

  ot->exec = node_texture_image_bake_exec;
  ot->poll = node_texture_image_bake_poll;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  rna::StructBuilder srna = ot->srna;
  srna.add_string("node_name")
      .label("Node Name")
      .description("Image Output node name")
      .maxlength(MAX_NAME);
}

}  // namespace ed::space_node

}  // namespace blender
