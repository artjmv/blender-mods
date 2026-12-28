/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 */

#include "DNA_space_types.h"

#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_string_utf8.hh"

#include "BKE_appdir.hh"
#include "BKE_blender_copybuffer.hh"
#include "BKE_blendfile.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_library.hh"
#include "BKE_main.hh"
#include "BKE_main_idmap.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "NOD_texture.h"
#include "BKE_node_runtime.hh"
#include "BKE_report.hh"

#include "BLO_readfile.hh"

#include "BLI_path_utils.hh"

#include "ED_node.hh"
#include "ED_render.hh"
#include "ED_screen.hh"

#include "RNA_access.hh"
#include "RNA_builder.hh"
#include "RNA_prototypes.hh"
#include "RNA_define.hh"

#include "DEG_depsgraph_build.hh"

#include "node_intern.hh"

namespace blender::ed::space_node {

/* -------------------------------------------------------------------- */
/** \name Local Utilities
 * \{ */

static void node_copybuffer_filepath_get(MutableCStr filepath)
{
  BLI_path_join(filepath, BKE_tempdir_base(), "copybuffer_nodes.blend");
}

/* -------------------------------------------------------------------- */
/** \name Cross-Tree Node Conversion (Shader <-> Texture)
 *
 * Pasting nodes from a Shader tree into a Texture tree (and vice versa) must not fail as a
 * whole: a node whose type is not valid in the target tree is recreated as its equivalent
 * type there (e.g. `ShaderNodeMath` -> `TextureNodeMath`) when one exists, and silently
 * dropped otherwise. The other nodes and the links between the surviving nodes still copy.
 * \{ */

static StringRefNull tree_node_prefix(const StringRefNull tree_idname)
{
  if (tree_idname == "TextureNodeTree") {
    return "TextureNode";
  }
  if (tree_idname == "ShaderNodeTree") {
    return "ShaderNode";
  }
  if (tree_idname == "CompositorNodeTree") {
    return "CompositorNode";
  }
  if (tree_idname == "GeometryNodeTree") {
    return "GeometryNode";
  }
  return "";
}

/** Equivalent node type idname for \a src_idname in the tree type \a dst_tree_idname. */
static std::optional<std::string> converted_node_idname(const StringRefNull src_idname,
                                                        const StringRefNull dst_tree_idname,
                                                        const StringRefNull src_tree_idname)
{
  /* Only convert between Shader and Texture trees, in either direction. */
  const bool cross = (src_tree_idname == "ShaderNodeTree" && dst_tree_idname == "TextureNodeTree") ||
                     (src_tree_idname == "TextureNodeTree" && dst_tree_idname == "ShaderNodeTree");
  if (!cross) {
    return std::nullopt;
  }
  const StringRefNull dst_prefix = tree_node_prefix(dst_tree_idname);
  /* Known renames that do not follow the prefix rule. */
  static const struct {
    StringRefNull from, to_suffix;
  } renames[] = {
      {"TexCoord", "Coord"},
      {"SeparateRGB", "SeparateColor"},
      {"CombineRGB", "CombineColor"},
      {"Coord", "TexCoord"},
      {"SeparateColor", "SeparateRGB"},
      {"CombineColor", "CombineRGB"},
  };
  for (const StringRefNull src_prefix :
       {StringRefNull("ShaderNode"), StringRefNull("TextureNode")})
  {
    if (src_idname.startswith(src_prefix)) {
      const StringRef suffix = StringRef(src_idname).drop_prefix(src_prefix.size());
      for (const auto &rename : renames) {
        if (suffix == rename.from) {
          return std::string(dst_prefix) + std::string(rename.to_suffix);
        }
      }
      return std::string(dst_prefix) + std::string(suffix);
    }
  }
  return std::nullopt;
}

static void copy_node_properties_by_name(bContext *C,
                                         Main *bmain,
                                         bNodeTree &dst_tree,
                                         bNode &node_dst,
                                         const bNode &node_src)
{
  PointerRNA ptr_dst = RNA_pointer_create_discrete(
      reinterpret_cast<ID *>(&dst_tree), RNA_Node, &node_dst);
  /* The source pointer's owner ID is only used for ID lookups of pointer properties,
   * which are skipped below; the destination tree ID is sufficient here. */
  PointerRNA ptr_src = RNA_pointer_create_discrete(
      reinterpret_cast<ID *>(&dst_tree.id), RNA_Node, const_cast<bNode *>(&node_src));
  RNA_STRUCT_BEGIN(&ptr_src, prop_src)
    const PropertyType type = RNA_property_type(prop_src);
    if (type == PROP_POINTER || type == PROP_COLLECTION) {
      continue;
    }
    PropertyRNA *prop_dst = RNA_struct_find_property(&ptr_dst, RNA_property_identifier(prop_src));
    if (!prop_dst || RNA_property_type(prop_dst) != type ||
        !RNA_property_editable(&ptr_dst, prop_dst))
    {
      continue;
    }
    if (type == PROP_ENUM) {
      /* Enum values are not portable between node types: transfer by item identifier. */
      const char *item_id = nullptr;
      if (RNA_property_enum_identifier(
              C, &ptr_src, prop_src, RNA_property_enum_get(&ptr_src, prop_src), &item_id) &&
          item_id)
      {
        int value = 0;
        if (RNA_property_enum_value(C, &ptr_dst, prop_dst, item_id, &value)) {
          RNA_property_enum_set(&ptr_dst, prop_dst, value);
        }
      }
    }
    else {
      RNA_property_copy(bmain, ptr_dst, ptr_src, prop_dst, prop_src);
    }
  RNA_STRUCT_END;
}

static int node_copy_local(bContext *C,
                           bNodeTree &from_tree,
                           bNodeTree &to_tree,
                           const bool allow_duplicate_names,
                           const bool do_user_count,
                           const float2 offset,
                           const bool snap_to_grid,
                           ReportList *reports,
                           Map<const bNodeTree *, bNodeTree *> *converted_groups);

/**
 * Create the equivalent of \a node_src in \a to_tree. Returns nullptr when the target tree has
 * no such node type (the node is then dropped by the caller).
 */
static bNode *node_copy_converted(bContext *C,
                                  bNodeTree &from_tree,
                                  bNodeTree &to_tree,
                                  bNode &node_src,
                                  const bool allow_duplicate_names,
                                  const bool do_user_count,
                                  ReportList *reports,
                                  Map<const bNodeTree *, bNodeTree *> *converted_groups)
{
  const auto expected = converted_node_idname(
      node_src.idname, to_tree.idname, from_tree.idname);
  if (!expected) {
    return nullptr;
  }
  bke::bNodeType *dst_type = bke::node_type_find(UString(*expected));
  if (!dst_type) {
    return nullptr;
  }
  const char *hint = nullptr;
  if (dst_type->poll && !dst_type->poll(dst_type, &to_tree, &hint)) {
    return nullptr;
  }

  bNode *node_dst = bke::node_add_node(C, to_tree, UString(*expected));
  if (!node_dst) {
    return nullptr;
  }

  STRNCPY_UTF8(node_dst->name, node_src.name);
  if (!allow_duplicate_names) {
    bke::node_unique_name(to_tree, *node_dst);
  }
  STRNCPY_UTF8(node_dst->label, node_src.label);
  node_dst->location[0] = node_src.location[0];
  node_dst->location[1] = node_src.location[1];
  node_dst->width = node_src.width;
  node_dst->height = node_src.height;
  node_dst->color[0] = node_src.color[0];
  node_dst->color[1] = node_src.color[1];
  node_dst->color[2] = node_src.color[2];
  node_dst->parent = node_src.parent;
  node_dst->flag = node_src.flag;

  /* Transfer the ID reference only when it is meaningful in the target tree. */
  if (node_src.id) {
    const bool matching_group = GS(node_src.id->name) == ID_NT &&
                                STREQ(reinterpret_cast<bNodeTree *>(node_src.id)->idname,
                                      to_tree.idname);
    if (matching_group || GS(node_src.id->name) == ID_IM) {
      node_dst->id = node_src.id;
      if (do_user_count) {
        id_us_plus(node_dst->id);
      }
    }
    else if (GS(node_src.id->name) == ID_NT && node_src.is_group() && converted_groups) {
      /* Group of the other tree type: create an equivalent group tree in the target type
       * (cached so repeated instances share it), copy its interface, and convert its
       * contents recursively. Without this the group node would have no tree/sockets. */
      bNodeTree *src_group = reinterpret_cast<bNodeTree *>(node_src.id);
      bNodeTree **cached = converted_groups->lookup_ptr(src_group);
      bNodeTree *dst_group = cached ? *cached : nullptr;
      if (!dst_group) {
        Main *bmain = CTX_data_main(C);
        dst_group = BKE_id_new<bNodeTree>(bmain, src_group->id.name + 2);
        STRNCPY_UTF8(dst_group->idname, to_tree.idname);
        bke::node_tree_set_type(*dst_group);
        dst_group->tree_interface.copy_data(src_group->tree_interface, LIB_ID_COPY_DEFAULT);
        converted_groups->add_new(src_group, dst_group);

        /* Convert all nodes of the source group (selection is saved/restored). */
        Vector<bool> saved_select;
        for (bNode *inner : src_group->all_nodes()) {
          saved_select.append(bool(inner->flag & NODE_SELECT));
          inner->flag |= NODE_SELECT;
        }
        node_copy_local(C,
                        *src_group,
                        *dst_group,
                        true,
                        false,
                        float2(0.0f, 0.0f),
                        false,
                        reports,
                        converted_groups);
        int index = 0;
        for (bNode *inner : src_group->all_nodes()) {
          inner->flag &= ~NODE_SELECT;
          if (saved_select[index++]) {
            inner->flag |= NODE_SELECT;
          }
        }
      }
      node_dst->id = reinterpret_cast<ID *>(dst_group);
      if (do_user_count) {
        id_us_plus(node_dst->id);
      }
      /* The node was created before the group tree existed: rebuild its sockets from
       * the interface so links and default values can be matched by name. */
      bke::node_socket_declarations_update(node_dst);
    }
  }

  copy_node_properties_by_name(C, CTX_data_main(C), to_tree, *node_dst, node_src);

  /* Socket default values, matched by identifier and datatype. */
  const bool do_id_user = do_user_count;
  for (bNodeSocket &dst_socket : node_dst->inputs) {
    for (bNodeSocket &src_socket : node_src.inputs) {
      if (dst_socket.type == src_socket.type && dst_socket.default_value &&
          src_socket.default_value &&
          dst_socket.identifier_ustr() == src_socket.identifier_ustr())
      {
        bke::socket_value_copy_content(eNodeSocketDatatype(dst_socket.type),
                                       dst_socket.default_value,
                                       src_socket.default_value,
                                       do_id_user);
        break;
      }
    }
  }
  for (bNodeSocket &dst_socket : node_dst->outputs) {
    for (bNodeSocket &src_socket : node_src.outputs) {
      if (dst_socket.type == src_socket.type && dst_socket.default_value &&
          src_socket.default_value &&
          dst_socket.identifier_ustr() == src_socket.identifier_ustr())
      {
        bke::socket_value_copy_content(eNodeSocketDatatype(dst_socket.type),
                                       dst_socket.default_value,
                                       src_socket.default_value,
                                       do_id_user);
        break;
      }
    }
  }
  return node_dst;
}

/** \} */

/** Returns the number of nodes copied. */
static int node_copy_local(bContext *C,
                           bNodeTree &from_tree,
                           bNodeTree &to_tree,
                           const bool allow_duplicate_names,
                           const bool do_user_count,
                           const float2 offset,
                           const bool snap_to_grid,
                           ReportList *reports,
                           Map<const bNodeTree *, bNodeTree *> *converted_groups = nullptr)
{
  Map<const bNodeTree *, bNodeTree *> local_converted_groups;
  if (!converted_groups) {
    converted_groups = &local_converted_groups;
  }
  node_select_paired(from_tree);

  Map<const bNode *, bNode *> node_map;
  Map<const bNodeSocket *, bNodeSocket *> socket_map;
  const char *disabled_hint = nullptr;
  Vector<std::string> dropped_names;

  for (bNode *node : get_selected_nodes(from_tree)) {
    if (node->type_legacy == TEX_NODE_VIEWER && ntreeTexFindViewer(&to_tree)) {
      continue;
    }
    bNode *new_node = nullptr;
    if (!node->typeinfo->poll_instance ||
        node->typeinfo->poll_instance(node, &to_tree, &disabled_hint))
    {
      int flags = LIB_ID_COPY_DEFAULT;
      if (!do_user_count) {
        flags |= LIB_ID_CREATE_NO_USER_REFCOUNT;
      }

      new_node = bke::node_copy_with_mapping(
          &to_tree, *node, flags, std::nullopt, std::nullopt, socket_map, allow_duplicate_names);
    }
    else {
      /* No such node in the target tree as-is: try its equivalent type there. */
      new_node = node_copy_converted(C,
                                     from_tree,
                                     to_tree,
                                     *node,
                                     allow_duplicate_names,
                                     do_user_count,
                                     reports,
                                     converted_groups);
      if (!new_node) {
        dropped_names.append(node->name);
        continue;
      }
    }
    node_map.add_new(node, new_node);
    new_node->location[0] += offset.x;
    new_node->location[1] += offset.y;
    if (snap_to_grid) {
      new_node->location[0] = nearest_node_grid_coord(new_node->location[0]);
      new_node->location[1] = nearest_node_grid_coord(new_node->location[1]);
    }
  }

  if (!dropped_names.is_empty()) {
    std::string dropped;
    for (const std::string &name : dropped_names) {
      if (!dropped.empty()) {
        dropped += ", ";
      }
      dropped += name;
    }
    BKE_reportf(reports,
                RPT_WARNING,
                "Skipped %d node(s) with no equivalent in %s: %s",
                int(dropped_names.size()),
                to_tree.id.name + 2,
                dropped.c_str());
  }

  if (node_map.is_empty()) {
    return 0;
  }

  for (bNode *new_node : node_map.values()) {
    /* Parent pointer must be redirected to new node or detached if parent is not copied. */
    if (new_node->parent) {
      if (node_map.contains(new_node->parent)) {
        new_node->parent = node_map.lookup(new_node->parent);
      }
      else {
        bke::node_detach_node(to_tree, *new_node);
      }
    }
  }

  remap_node_pairing(to_tree, node_map);

  /* Copy links between selected nodes. */
  for (bNodeLink &link : from_tree.links) {
    BLI_assert(link.tonode);
    BLI_assert(link.fromnode);
    if (link.tonode->is_selected() && link.fromnode->is_selected()) {
      if (!node_map.contains(link.tonode) || !node_map.contains(link.fromnode)) {
        /* If copying a node fails, skip copying their links. */
        continue;
      };
      bNode *from_node = node_map.lookup(link.fromnode);
      bNode *to_node = node_map.lookup(link.tonode);

      bNodeSocket *from = bke::node_find_socket(
          *from_node, SOCK_OUT, link.fromsock->identifier_ustr());
      bNodeSocket *to = bke::node_find_socket(*to_node, SOCK_IN, link.tosock->identifier_ustr());
      if (!from || !to) {
        continue;
      }

      bNodeLink &new_link = bke::node_add_link(to_tree, *from_node, *from, *to_node, *to);
      new_link.multi_input_sort_id = link.multi_input_sort_id;
    }
  }

  to_tree.ensure_topology_cache();
  for (bNode *new_node : node_map.values()) {
    /* Update multi input socket indices in case all connected nodes weren't copied. */
    update_multi_input_indices_for_removed_links(*new_node);
  }

  return node_map.size();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Copy
 * \{ */

static wmOperatorStatus node_clipboard_copy_exec(bContext *C, wmOperator *op)
{
  using namespace blender::bke::blendfile;

  Main *bmain = CTX_data_main(C);
  SpaceNode *snode = CTX_wm_space_node(C);
  bNodeTree *node_tree = snode->edittree;

  PartialWriteContext copy_buffer{*bmain};
  bNodeTree *copy_tree = reinterpret_cast<bNodeTree *>(
      copy_buffer.id_create(ID_NT,
                            "Copy Tree",
                            nullptr,
                            {(PartialWriteContext::IDAddOperations::SET_FAKE_USER |
                              PartialWriteContext::IDAddOperations::SET_CLIPBOARD_MARK)}));

  STRNCPY_UTF8(copy_tree->idname, node_tree->typeinfo->idname.c_str());
  bke::node_tree_set_type(*copy_tree);

  /* Copy node interface to avoid losing links to Group Input and Group Output nodes.
   * Note: this doesn't create new interface items if they don't exist. */
  /* #bNodeTreeInterface::copy_data() allocates runtime memory, so we need to free it to avoid
   * memory leak. */
  copy_tree->tree_interface.free_data();
  copy_tree->tree_interface.copy_data(node_tree->tree_interface, LIB_ID_COPY_DEFAULT);

  const int num_copied = node_copy_local(
      C, *node_tree, *copy_tree, true, false, float2(0), false, op->reports);
  if (num_copied == 0) {
    return OPERATOR_CANCELLED;
  }

  auto add_tree_ids_dependencies_cb = [&copy_buffer,
                                       copy_tree](LibraryIDLinkCallbackData *cb_data) -> int {
    /* Embedded or null IDs usages can be ignored here. */
    if (cb_data->cb_flag & (IDWALK_CB_EMBEDDED | IDWALK_CB_EMBEDDED_NOT_OWNING)) {
      return IDWALK_RET_NOP;
    }
    ID *id_src = *cb_data->id_pointer;
    if (!id_src) {
      return IDWALK_RET_NOP;
    }

    ID *id_dst = nullptr;

    if (id_src == &copy_tree->id) {
      /* #copy_tree is just a container for the copied nodes, so it can be safely ignored. */
      return IDWALK_RET_NOP;
    }

    auto partial_write_dependencies_filter_cb = [](LibraryIDLinkCallbackData *cb_deps_data,
                                                   PartialWriteContext::IDAddOptions /*options*/) {
      ID *id_deps_src = *cb_deps_data->id_pointer;
      const ID_Type id_type = id_deps_src->id_type();
      if (id_type == ID_SCE) {
        /* Note: Scenes referenced in the Render Layers node are cleared. At this stage, we
         * don't know if the target blender instance will have a scene with identical name, so
         * they are saved in the copy buffer as empty scenes. The pasting code deletes the
         * extra scenes, see #node_clipboard_paste_exec(). */
        return PartialWriteContext::IDAddOperations::CLEAR_DEPENDENCIES;
      }
      /* All ID datablocks exposed through nodes are added here. */
      return PartialWriteContext::IDAddOperations::ADD_DEPENDENCIES;
    };

    id_dst = copy_buffer.id_add(
        id_src, {PartialWriteContext::IDAddOperations::NOP}, partial_write_dependencies_filter_cb);

    *cb_data->id_pointer = id_dst;
    return IDWALK_RET_NOP;
  };

  BKE_library_foreach_ID_link(
      nullptr, &copy_tree->id, add_tree_ids_dependencies_cb, nullptr, IDWALK_NOP);

  char filepath[FILE_MAX];
  node_copybuffer_filepath_get(filepath);
  if (!copy_buffer.write_as_copypaste_buffer(filepath, *op->reports)) {
    BLI_assert_unreachable();
    BKE_report(op->reports, RPT_ERROR, "Unable to write to copy buffer on disk.");
    return OPERATOR_CANCELLED;
  };

  BKE_reportf(op->reports, RPT_INFO, "Copied %d selected node(s)", num_copied);
  return OPERATOR_FINISHED;
}

void NODE_OT_clipboard_copy(wmOperatorType *ot)
{
  ot->name = "Copy to Clipboard";
  ot->description = "Copy the selected nodes to the internal clipboard";
  ot->idname = "NODE_OT_clipboard_copy";

  ot->exec = node_clipboard_copy_exec;
  ot->poll = ED_operator_node_active;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Paste
 * \{ */

static StringRef scene_lib_filepath(const Scene &scene)
{
  if (scene.id.lib && scene.id.lib->runtime) {
    return scene.id.lib->runtime->filepath_abs;
  }
  return "";
}

static wmOperatorStatus node_clipboard_paste_exec(bContext *C, wmOperator *op)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  Main *bmain_dst = CTX_data_main(C);

  char filepath[FILE_MAX];
  node_copybuffer_filepath_get(filepath);
  Main *bmain_src = BKE_copybuffer_read(*bmain_dst, filepath, op->reports, FILTER_ID_NT);
  if (!bmain_src) {
    BKE_report(op->reports, RPT_ERROR, "No data to paste");
    return OPERATOR_CANCELLED;
  }

  ED_preview_kill_jobs(CTX_wm_manager(C), CTX_data_main(C));

  /* We don't want to paste scenes referenced by the Render Layers node if they don't exist in the
   * destination bmain. */
  Set<std::pair<StringRef, StringRef>> dst_scenes;
  for (Scene &scene : bmain_dst->scenes) {
    /* Packed scenes are currently not needed so they are skipped.
     * TODO: Support packed scenes. */
    if (ID_IS_PACKED(&scene.id)) {
      continue;
    }
    dst_scenes.add({scene.id.name, scene_lib_filepath(scene)});
  }

  for (Scene &scene : bmain_src->scenes.items_mutable()) {
    if (ID_IS_PACKED(&scene.id)) {
      continue;
    }
    /* All scenes that will be added through merging the two bmains are removed. */
    if (!dst_scenes.contains({scene.id.name, scene_lib_filepath(scene)})) {
      BKE_id_delete(bmain_src, &scene.id);
    }
  }

  bNodeTree *from_tree = nullptr;
  FOREACH_NODETREE_BEGIN (bmain_src, node_tree, id) {
    if (node_tree->id.flag & ID_FLAG_CLIPBOARD_MARK) {
      from_tree = node_tree;
      break;
    }
  }
  FOREACH_NODETREE_END;
  if (from_tree == nullptr) {
    BKE_report(op->reports, RPT_ERROR, "No data to paste");
    BKE_main_free(bmain_src);
    return OPERATOR_CANCELLED;
  }

  MainMergeReport merge_reports = {};
  /* We need to ensure that the source 'clipboard marked' main NodeTree is always merged into
   * destination Main, even in case there would be a name collision with an existing ID (see also
   * #158049). */
  Set<ID *> force_merge_ids = {id_cast<ID *>(from_tree)};
  /* Frees bmain_src. */
  BKE_main_merge(bmain_dst, &force_merge_ids, &bmain_src, merge_reports);

  bNodeTree *to_tree = snode->edittree;
  node_deselect_all(*to_tree);

  float2 offset(0);
  PropertyRNA *offset_prop = RNA_struct_find_property(op->ptr, "offset");
  if (RNA_property_is_set(op->ptr, offset_prop)) {
    rctf bbox;
    float2 center;
    BLI_rctf_init_minmax(&bbox);
    for (bNode *node : from_tree->all_nodes()) {
      bbox.xmin = math::min(node->location[0], bbox.xmin);
      bbox.ymin = math::min(node->location[1], bbox.ymin);

      bbox.xmax = math::max(node->location[0] + node->width, bbox.xmax);
      bbox.ymax = math::max(node->location[1] - node->height / 2, bbox.ymax);
    }
    center.x = BLI_rctf_cent_x(&bbox);
    center.y = BLI_rctf_cent_y(&bbox);

    float2 mouse_location;
    RNA_property_float_get_array(op->ptr, offset_prop, mouse_location);
    offset = mouse_location / UI_SCALE_FAC - center;
  }

  const bool snap_to_grid = CTX_data_scene(C)->toolsettings->snap_flag_node & SCE_SNAP;
  const int num_copied = node_copy_local(
      C, *from_tree, *snode->edittree, false, true, offset, snap_to_grid, op->reports);
  if (num_copied == 0) {
    /* Note: we don't return OPERATOR_CANCELLED here although the copy fails to avoid corrupting
     * the undo stack after merging two bmains. */
  };
  BKE_id_delete(bmain_dst, &from_tree->id);

  BKE_main_ensure_invariants(*bmain_dst);
  /* Pasting nodes can create arbitrary new relations because nodes can reference IDs. */
  DEG_relations_tag_update(bmain_dst);

  return OPERATOR_FINISHED;
}

static wmOperatorStatus node_clipboard_paste_invoke(bContext *C,
                                                    wmOperator *op,
                                                    const wmEvent *event)
{
  const ARegion *region = CTX_wm_region(C);
  float2 cursor;
  ui::view2d_region_to_view(&region->v2d, event->mval[0], event->mval[1], &cursor.x, &cursor.y);
  RNA_float_set_array(op->ptr, "offset", cursor);
  return node_clipboard_paste_exec(C, op);
}

void NODE_OT_clipboard_paste(wmOperatorType *ot)
{
  ot->name = "Paste from Clipboard";
  ot->description = "Paste nodes from the internal clipboard to the active node tree";
  ot->idname = "NODE_OT_clipboard_paste";

  ot->invoke = node_clipboard_paste_invoke;
  ot->exec = node_clipboard_paste_exec;
  ot->poll = ED_operator_node_editable;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  rna::StructBuilder srna = ot->srna;
  srna.add_float_array("offset", 2)
      .label("Location")
      .description("The 2D view location for the center of the new nodes, or unchanged if not set")
      .range(-FLT_MAX, FLT_MAX)
      .step(1)
      .skip_save()
      .hidden();
}

/** \} */

}  // namespace blender::ed::space_node
