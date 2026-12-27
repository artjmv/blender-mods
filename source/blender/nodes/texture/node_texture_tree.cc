/* SPDX-FileCopyrightText: 2007 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include <cstring>

#include "DNA_node_types.h"
#include "DNA_space_types.h"
#include "DNA_texture_types.h"

#include "BLI_listbase.hh"
#include "BLI_threads.hh"

#include <mutex>
#include "BLI_utildefines.hh"

#include "BKE_context.hh"
#include "BKE_image.hh"
#include "BKE_layer.hh"
#include "BKE_linestyle.h"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_paint.hh"
#include "BKE_texture.h"

#include "NOD_texture.h"
#include "node_common.h"
#include "node_exec.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

#include "RNA_prototypes.hh"

#include "UI_resources.hh"

namespace blender {

static void texture_get_from_context(const bContext *C,
                                     bke::bNodeTreeType * /*treetype*/,
                                     bNodeTree **r_ntree,
                                     ID **r_id,
                                     ID **r_from)
{
  const Main *bmain = CTX_data_main(C);
  SpaceNode *snode = CTX_wm_space_node(C);
  /* Reuse the historical World slot, which had no texture provider. */
  if (snode->texfrom == SNODE_TEX_WORLD) {
    if (Tex *texture = snode->selected_texture) {
      BKE_image_ensure_texture_viewer(const_cast<Main *>(bmain));
      *r_id = &texture->id;
      *r_ntree = texture->use_nodes ? texture->nodetree : nullptr;
    }
    return;
  }
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  Object *ob = BKE_view_layer_active_object_get(view_layer);
  Tex *tx = nullptr;

  if (snode->texfrom == SNODE_TEX_BRUSH) {
    Brush *brush = nullptr;

    if (ob && (ob->mode & OB_MODE_SCULPT)) {
      brush = BKE_paint_brush(&scene->toolsettings->sculpt->paint);
    }
    else {
      brush = BKE_paint_brush(&scene->toolsettings->imapaint.paint);
    }

    if (brush) {
      *r_from = reinterpret_cast<ID *>(brush);
      tx = give_current_brush_texture(brush);
      if (tx) {
        *r_id = &tx->id;
        *r_ntree = tx->nodetree;
      }
    }
  }
  else if (snode->texfrom == SNODE_TEX_LINESTYLE) {
    FreestyleLineStyle *linestyle = BKE_linestyle_active_from_view_layer(view_layer);
    if (linestyle) {
      *r_from = id_cast<ID *>(linestyle);
      tx = give_current_linestyle_texture(linestyle);
      if (tx) {
        *r_id = &tx->id;
        *r_ntree = tx->nodetree;
      }
    }
  }
}

static void foreach_nodeclass(void *calldata, bke::bNodeClassCallback func)
{
  func(calldata, NODE_CLASS_INPUT, N_("Input"));
  func(calldata, NODE_CLASS_OUTPUT, N_("Output"));
  func(calldata, NODE_CLASS_OP_COLOR, N_("Color"));
  func(calldata, NODE_CLASS_PATTERN, N_("Patterns"));
  func(calldata, NODE_CLASS_TEXTURE, N_("Textures"));
  func(calldata, NODE_CLASS_CONVERTER, N_("Converter"));
  func(calldata, NODE_CLASS_DISTORT, N_("Distort"));
  func(calldata, NODE_CLASS_GROUP, N_("Group"));
  func(calldata, NODE_CLASS_INTERFACE, N_("Interface"));
  func(calldata, NODE_CLASS_LAYOUT, N_("Layout"));
}

/* XXX muting disabled in previews because of threading issues with the main execution
 * it works here, but disabled for consistency
 */
#if 1
static void localize(bNodeTree *localtree, bNodeTree * /*ntree*/)
{
  bNode *node, *node_next;

  /* replace muted nodes and reroute nodes by internal links */
  for (node = localtree->nodes.first(); node; node = node_next) {
    node_next = node->next;

    if (node->is_muted() || node->is_reroute()) {
      bke::node_internal_relink(*localtree, *node);
      bke::node_tree_free_local_node(*localtree, *node);
    }
  }
}
#else
static void localize(bNodeTree * /*localtree*/, bNodeTree * /*ntree*/) {}
#endif

static void update(bNodeTree *ntree)
{
  ntree_update_reroute_nodes(ntree);
}

static bool texture_node_tree_socket_type_valid(bke::bNodeTreeType * /*ntreetype*/,
                                                const bke::bNodeSocketType *socket_type)
{
  return bke::node_is_static_socket_type(*socket_type) && ELEM(socket_type->type,
                                                               SOCK_FLOAT,
                                                               SOCK_INT,
                                                               SOCK_BOOLEAN,
                                                               SOCK_VECTOR,
                                                               SOCK_RGBA,
                                                               SOCK_SHADER,
                                                               SOCK_BUNDLE,
                                                               SOCK_CLOSURE,
                                                               SOCK_MENU,
                                                               SOCK_STRING);
}

static bool texture_validate_link(eNodeSocketDatatype from_type, eNodeSocketDatatype to_type)
{
  /* Shader sockets only connect to other shader sockets. */
  if (from_type == SOCK_SHADER) {
    return to_type == SOCK_SHADER;
  }
  /* Bundle, Closure, Menu and String sockets are statically typed and must match exactly. */
  if (ELEM(to_type, SOCK_BUNDLE, SOCK_CLOSURE, SOCK_MENU, SOCK_STRING) ||
      ELEM(from_type, SOCK_BUNDLE, SOCK_CLOSURE, SOCK_MENU, SOCK_STRING))
  {
    return from_type == to_type;
  }
  /* Numeric socket types convert implicitly to each other, matching texture node evaluation. */
  if (ELEM(from_type, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA) &&
      ELEM(to_type, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN, SOCK_VECTOR, SOCK_RGBA))
  {
    return true;
  }
  return from_type == to_type;
}

bke::bNodeTreeType *ntreeType_Texture;

void register_node_tree_type_tex()
{
  bke::bNodeTreeType *tt = ntreeType_Texture = MEM_new<bke::bNodeTreeType>(__func__);

  tt->type = NTREE_TEXTURE;
  tt->idname = "TextureNodeTree"_ustr;
  tt->group_idname = "TextureNodeGroup"_ustr;
  tt->ui_name = N_("Texture Node Editor");
  tt->ui_icon = ICON_NODE_TEXTURE; /* Defined in `drawnode.cc`. */
  tt->ui_description = N_("Edit textures using nodes");
  /* Don't define this yet since we don't know which exact catalog name to use yet. Otherwise this
   * has to be kept for compatibility. */
  // tt->asset_catalog_path_prefix = "Textures";

  tt->foreach_nodeclass = foreach_nodeclass;
  tt->update = update;
  tt->localize = localize;
  tt->get_from_context = texture_get_from_context;
  tt->validate_link = texture_validate_link;
  tt->valid_socket_type = texture_node_tree_socket_type_valid;

  tt->rna_ext.srna = RNA_TextureNodeTree;

  bke::node_tree_type_add(*tt);
}

/**** Material/Texture trees ****/

/* Callers such as modifiers can share a legacy thread index. Only lock stack
 * bookkeeping so different samples can execute in parallel. */
static std::mutex texture_stack_mutex;
static std::mutex texture_exec_init_mutex;

bNodeThreadStack *ntreeGetThreadStack(bNodeTreeExec *exec, int thread)
{
  std::lock_guard lock(texture_stack_mutex);
  ListBaseT<bNodeThreadStack> *lb = &exec->threadstack[thread];
  bNodeThreadStack *nts;

  for (nts = lb->first(); nts; nts = nts->next) {
    if (!nts->used) {
      nts->used = true;
      break;
    }
  }

  if (!nts) {
    nts = MEM_new_zeroed<bNodeThreadStack>("bNodeThreadStack");
    nts->stack = MEM_dupalloc(exec->stack);
    nts->used = true;
    BLI_addtail(lb, nts);
  }

  return nts;
}

void ntreeReleaseThreadStack(bNodeThreadStack *nts)
{
  std::lock_guard lock(texture_stack_mutex);
  nts->used = false;
}

bool ntreeExecThreadNodes(bNodeTreeExec *exec, bNodeThreadStack *nts, void *callerdata, int thread)
{
  bNodeStack *nsin[MAX_SOCKET] = {nullptr};  /* arbitrary... watch this */
  bNodeStack *nsout[MAX_SOCKET] = {nullptr}; /* arbitrary... watch this */
  bNodeExec *nodeexec;
  bNode *node;
  int n;

  /* nodes are presorted, so exec is in order of list */

  for (n = 0, nodeexec = exec->nodeexec; n < exec->totnodes; n++, nodeexec++) {
    node = nodeexec->node;
    if (node->runtime->need_exec) {
      node_get_stack(node, nts->stack, nsin, nsout);
      /* Handle muted nodes...
       * If the mute func is not set, assume the node should never be muted,
       * and hence execute it!
       */
      if (node->typeinfo->exec_fn && !node->is_muted()) {
        node->typeinfo->exec_fn(callerdata, thread, node, &nodeexec->data, nsin, nsout);
      }
    }
  }

  /* signal to that all went OK, for render */
  return true;
}

bNodeTreeExec *ntreeTexBeginExecTree_internal(bNodeExecContext *context,
                                              bNodeTree *ntree,
                                              bNodeInstanceKey parent_key)
{
  bNodeTreeExec *exec;

  /* common base initialization */
  exec = ntree_exec_begin(context, ntree, parent_key);

  /* allocate the thread stack listbase array */
  exec->threadstack = MEM_new_array_zeroed<ListBaseT<bNodeThreadStack>>(BLENDER_MAX_THREADS,
                                                                        "thread stack array");

  for (bNode &node : exec->nodetree->nodes) {
    node.runtime->need_exec = 1;
  }

  return exec;
}

bNodeTreeExec *ntreeTexBeginExecTree(bNodeTree *ntree)
{
  std::lock_guard lock(texture_exec_init_mutex);
  bNodeExecContext context;
  bNodeTreeExec *exec;

  /* XXX hack: prevent exec data from being generated twice.
   * this should be handled by the renderer!
   */
  if (ntree->runtime->execdata) {
    return ntree->runtime->execdata;
  }

  exec = ntreeTexBeginExecTree_internal(&context, ntree, bke::NODE_INSTANCE_KEY_BASE);

  /* XXX this should not be necessary, but is still used for compositor/shading/texture nodes,
   * which only store the ntree pointer. Should be fixed at some point!
   */
  ntree->runtime->execdata = exec;

  return exec;
}

/* free texture delegates */
static void tex_free_delegates(bNodeTreeExec *exec)
{
  bNodeStack *ns;
  int th, a;

  for (th = 0; th < BLENDER_MAX_THREADS; th++) {
    for (bNodeThreadStack &nts : exec->threadstack[th]) {
      for (ns = nts.stack, a = 0; a < exec->stacksize; a++, ns++) {
        if (ns->data && !ns->is_copy) {
          MEM_delete(static_cast<TexDelegate *>(ns->data));
        }
      }
    }
  }
}

void ntreeTexEndExecTree_internal(bNodeTreeExec *exec)
{
  int a;

  if (exec->threadstack) {
    tex_free_delegates(exec);

    for (a = 0; a < BLENDER_MAX_THREADS; a++) {
      for (bNodeThreadStack &nts : exec->threadstack[a]) {
        if (nts.stack) {
          MEM_delete(nts.stack);
        }
      }
      BLI_freelistN(&exec->threadstack[a]);
    }

    MEM_delete(exec->threadstack);
    exec->threadstack = nullptr;
  }

  ntree_exec_end(exec);
}

void ntreeTexEndExecTree(bNodeTreeExec *exec)
{
  if (exec) {
    /* exec may get freed, so assign ntree */
    bNodeTree *ntree = exec->nodetree;
    ntreeTexEndExecTree_internal(exec);

    /* XXX: clear node-tree back-pointer to exec data,
     * same problem as noted in #ntreeBeginExecTree. */
    ntree->runtime->execdata = nullptr;
  }
}

int ntreeTexExecTree(bNodeTree *ntree,
                     TexResult *target,
                     const float co[3],
                     const short thread,
                     const bNode *output,
                     int cfra,
                     int preview,
                     MTex *mtex,
                     const bNode *viewer)
{
  /* Evaluated copies and Python callers may bypass the editor cycle check. */
  struct Evaluation {
    const bNodeTree *tree;
    const Evaluation *parent;
  };
  static thread_local const Evaluation *active = nullptr;
  for (const Evaluation *entry = active; entry; entry = entry->parent) {
    if (entry->tree == ntree) {
      *target = TexResult{};
      return TEX_RGB;
    }
  }
  const Evaluation current{ntree, active};
  active = &current;

  TexCallData data;
  data.viewer = viewer;
  int retval = TEX_INT;
  bNodeThreadStack *nts = nullptr;
  bNodeTreeExec *exec = ntreeTexBeginExecTree(ntree);

  /* A tree may have no matching Output node. */
  *target = TexResult{};
  data.co = co;
  data.target = target;
  data.do_preview = preview;
  data.do_manage = true;
  data.thread = thread;
  data.output = output;
  data.cfra = cfra;
  data.mtex = mtex;

  nts = ntreeGetThreadStack(exec, thread);
  ntreeExecThreadNodes(exec, nts, &data, thread);
  ntreeReleaseThreadStack(nts);

  active = current.parent;
  retval |= TEX_RGB;

  return retval;
}

}  // namespace blender
