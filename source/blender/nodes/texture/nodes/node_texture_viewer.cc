/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DNA_color_types.h"
#include "DNA_genfile.h"
#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_listbase.hh"
#include "BLI_string.hh"
#include "BLI_time.hh"

#include "MEM_guardedalloc.h"

#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_texture.h"

#include "NOD_texture.h"

#include "node_exec.hh"
#include "node_texture_profiler.hh"
#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 1.0f, 0.0f, 0.0f, 1.0f},
    {-1, ""},
};

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData * /*execdata*/,
                 bNodeStack **in,
                 bNodeStack ** /*out*/)
{
  TexCallData *cdata = static_cast<TexCallData *>(data);

  /* Kept for the legacy ntreeTexExecTree path. Preview evaluation resolves the target
   * input socket directly so each Viewer can be evaluated independently. */
  if (cdata->do_preview && node == cdata->viewer) {
    TexParams params;
    params_from_cdata(&params, cdata);

    tex_input_rgba(cdata->target->trgba, in[0], &params, cdata->thread);
    cdata->target->talpha = true;
  }
}

static uint64_t tex_state_mix(uint64_t hash, const uint64_t value)
{
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

static uint64_t tex_state_mix_float(uint64_t hash, const float value)
{
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  return tex_state_mix(hash, uint64_t(bits));
}

/** Mix the evaluation-relevant contents of one socket (default value and flags). */
static void tex_state_collect_socket(const bNodeSocket &sock, uint64_t &hash)
{
  hash = tex_state_mix(hash, uint64_t(sock.type));
  hash = tex_state_mix(hash, uint64_t(sock.flag & (SOCK_UNAVAIL | SOCK_MULTI_INPUT)));
  if (sock.default_value == nullptr) {
    return;
  }
  switch (sock.type) {
    case SOCK_FLOAT:
      hash = tex_state_mix_float(hash, static_cast<const bNodeSocketValueFloat *>(
                                           sock.default_value)->value);
      break;
    case SOCK_INT:
      hash = tex_state_mix(hash, uint64_t(static_cast<const bNodeSocketValueInt *>(
                                      sock.default_value)->value));
      break;
    case SOCK_BOOLEAN:
      hash = tex_state_mix(hash, uint64_t(static_cast<const bNodeSocketValueBoolean *>(
                                      sock.default_value)->value));
      break;
    case SOCK_VECTOR:
    case SOCK_ROTATION: {
      const float *values = static_cast<const bNodeSocketValueVector *>(sock.default_value)->value;
      for (int i = 0; i < 4; i++) {
        hash = tex_state_mix_float(hash, values[i]);
      }
      break;
    }
    case SOCK_RGBA: {
      const float *values = static_cast<const bNodeSocketValueRGBA *>(sock.default_value)->value;
      for (int i = 0; i < 4; i++) {
        hash = tex_state_mix_float(hash, values[i]);
      }
      break;
    }
    case SOCK_STRING: {
      const char *text = static_cast<const bNodeSocketValueString *>(sock.default_value)->value;
      const size_t len = BLI_strnlen(text, 1024);
      hash = tex_state_mix(hash, uint64_t(len));
      for (size_t i = 0; i < len; i++) {
        hash = tex_state_mix(hash, uint64_t(uint8_t(text[i])));
      }
      break;
    }
    case SOCK_MENU:
      hash = tex_state_mix(hash, uint64_t(static_cast<const bNodeSocketValueMenu *>(
                                      sock.default_value)->value));
      break;
    default:
      break;
  }
}

static void tex_state_mix_f32(uint64_t &hash, const float value)
{
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  hash = tex_state_mix(hash, uint64_t(bits));
}

/** Hash user-authored curve mapping settings. Runtime tables, caches, selection and derived
 * bounds are recomputed during evaluation and must not invalidate pixel caches. */
static void tex_state_collect_curve_mapping(const CurveMapping &mapping, uint64_t &hash)
{
  /* Omit runtime/UI-only flags (premultiplication, display and selection). */
  const int flag = mapping.flag & ~(CUMA_PREMULLED | CUMA_DRAW_CFRA | CUMA_DRAW_SAMPLE);
  hash = tex_state_mix(hash, uint64_t(flag));
  hash = tex_state_mix(hash, uint64_t(int(mapping.preset)));
  hash = tex_state_mix(hash, uint64_t(int(mapping.tone)));
  tex_state_mix_f32(hash, mapping.clipr.xmin);
  tex_state_mix_f32(hash, mapping.clipr.ymin);
  tex_state_mix_f32(hash, mapping.clipr.xmax);
  tex_state_mix_f32(hash, mapping.clipr.ymax);
  for (int i = 0; i < 3; i++) {
    tex_state_mix_f32(hash, mapping.black[i]);
    tex_state_mix_f32(hash, mapping.white[i]);
  }
  for (int c = 0; c < 4; c++) {
    const CurveMap &cm = mapping.cm[c];
    hash = tex_state_mix(hash, uint64_t(int16_t(cm.totpoint)));
    hash = tex_state_mix(hash, uint64_t(int(cm.default_handle_type)));
    if (cm.curve == nullptr || cm.totpoint <= 0) {
      continue;
    }
    for (int i = 0; i < cm.totpoint; i++) {
      const CurveMapPoint &point = cm.curve[i];
      tex_state_mix_f32(hash, point.x);
      tex_state_mix_f32(hash, point.y);
      const int point_flag = point.flag & ~(CUMA_SELECT | CUMA_ACTIVE | CUMA_REMOVE);
      hash = tex_state_mix(hash, uint64_t(int16_t(point_flag)));
    }
  }
}

static void tex_state_collect_storage(const bNode &node, uint64_t &hash)
{
  if (node.storage == nullptr || node.idname == nullptr) {
    return;
  }
  /* Output node storage holds editor/output metadata (owned image pointer flags, names). Its
   * evaluated contract is hashed separately, and baking updates these fields without changing
   * texture inputs. A Viewer's own resolution only changes the preview buffer size, which is part
   * of each consumer's cache key through its width and height. */
  if (STREQ(node.idname, "TextureNodeOutput") || STREQ(node.idname, "TextureNodeImageOutput") ||
      STREQ(node.idname, "TextureNodeViewer"))
  {
    return;
  }
  const bke::bNodeType *typeinfo = bke::node_type_find(UString(node.idname));
  if (typeinfo == nullptr || typeinfo->storagename.empty()) {
    return;
  }
  if (typeinfo->storagename == "CurveMapping") {
    tex_state_collect_curve_mapping(*static_cast<const CurveMapping *>(node.storage), hash);
    return;
  }
  const SDNA *sdna = DNA_sdna_current_get();
  const int struct_index = DNA_struct_find_with_alias(sdna, typeinfo->storagename);
  if (struct_index < 0) {
    return;
  }
  const int struct_size = DNA_struct_size(sdna, struct_index);
  const uchar *bytes = static_cast<const uchar *>(node.storage);
  for (int i = 0; i < struct_size; i++) {
    hash = tex_state_mix(hash, uint64_t(bytes[i]));
  }
}

static void tex_tree_state_collect(const bNodeTree &ntree,
                                   uint64_t &hash,
                                   std::unordered_set<const bNodeTree *> &visited,
                                   const bool include_refresh_state,
                                   const std::unordered_set<const bNode *> *branch = nullptr)
{
  if (!visited.insert(&ntree).second) {
    return;
  }
  if (include_refresh_state) {
    hash = tex_state_mix(hash, uint64_t(ntree.runtime->previews_refresh_state));
  }
  hash = tex_state_mix(hash, uint64_t(ntree.id.session_uid));
  /* Undo/redo restores node and socket values directly without going through RNA update
   * callbacks, so the refresh counter alone does not change. Mix the evaluation-relevant
   * values here so the Viewer preview still invalidates after undo/redo. */
  for (const bNodeLink &link : ntree.links) {
    if (branch && !branch->count(link.tonode)) {
      continue;
    }
    const bNode *from = link.fromnode;
    const bNode *to = link.tonode;
    hash = tex_state_mix(hash, uint64_t(uint32_t(from ? from->identifier : 0)));
    hash = tex_state_mix(hash, uint64_t(uint32_t(to ? to->identifier : 0)));
    for (const bNodeSocket *socket : {link.fromsock, link.tosock}) {
      if (socket) {
        for (const char *c = socket->identifier; *c; c++) {
          hash = tex_state_mix(hash, uint8_t(*c));
        }
      }
      hash = tex_state_mix(hash, 0);
    }
    hash = tex_state_mix(hash, uint64_t(link.flag & (NODE_LINK_MUTED | NODE_LINK_VALID)));
  }
  for (const bNode &node : ntree.nodes) {
    if (branch && !branch->count(&node)) {
      continue;
    }
    hash = tex_state_mix(hash, uint64_t(uint32_t(node.identifier)));
    hash = tex_state_mix(hash, uint64_t(uint16_t(node.type_legacy)));
    hash = tex_state_mix(hash, uint64_t(uint16_t(node.custom1)));
    hash = tex_state_mix(hash, uint64_t(uint16_t(node.custom2)));
    if (node.type_legacy != TEX_NODE_OUTPUT) {
      /* The classic Output node no longer stores range controls in these fields. */
      hash = tex_state_mix_float(hash, node.custom3);
      hash = tex_state_mix_float(hash, node.custom4);
    }
    hash = tex_state_mix(hash, uint64_t(node.is_muted() ? 1 : 0));
    for (const bNodeSocket *sock = node.inputs.first(); sock != nullptr; sock = sock->next) {
      tex_state_collect_socket(*sock, hash);
    }
    for (const bNodeSocket *sock = node.outputs.first(); sock != nullptr; sock = sock->next) {
      tex_state_collect_socket(*sock, hash);
    }
    tex_state_collect_storage(node, hash);
    if (node.id == nullptr) {
      continue;
    }
    if (node.type_legacy == TEX_NODE_TEXTURE && GS(node.id->name) == ID_TE) {
      const Tex *nested = id_cast<const Tex *>(node.id);
      if (nested->use_nodes && nested->nodetree != nullptr) {
        tex_tree_state_collect(*nested->nodetree, hash, visited, include_refresh_state);
      }
    }
    else if (GS(node.id->name) == ID_NT) {
      const bNodeTree *group = id_cast<const bNodeTree *>(node.id);
      if (group != nullptr) {
        tex_tree_state_collect(*group, hash, visited, include_refresh_state);
      }
    }
  }
}

static uint64_t ntreeTexStateImpl(const bNodeTree *ntree, const bool include_refresh_state)
{
  uint64_t hash = 0x6a09e667f3bcc909ULL;
  if (ntree == nullptr) {
    return hash;
  }
  std::unordered_set<const bNodeTree *> visited;
  tex_tree_state_collect(*ntree, hash, visited, include_refresh_state);
  return hash;
}

uint64_t ntreeTexBranchState(const bNodeTree *tree, int identifier, bool preview)
{
  std::unordered_multimap<const bNode *, const bNode *> sources;
  std::vector<const bNode *> pending;
  for (const bNode &node : tree->nodes) {
    if (node.identifier == identifier) {
      pending.push_back(&node);
    }
  }
  if (pending.empty()) {
    return ntreeTexStateImpl(tree, preview);
  }
  for (const bNodeLink &link : tree->links) {
    if (link.fromnode && link.tonode) {
      sources.emplace(link.tonode, link.fromnode);
    }
  }
  std::unordered_set<const bNode *> branch;
  while (!pending.empty()) {
    const bNode *node = pending.back();
    pending.pop_back();
    if (!branch.insert(node).second) {
      continue;
    }
    /* Keep refresh counters for external dependencies such as images and nested trees. */
    if (preview && node->id) {
      return ntreeTexStateImpl(tree, true);
    }
    auto range = sources.equal_range(node);
    for (auto it = range.first; it != range.second; ++it) {
      pending.push_back(it->second);
    }
  }
  uint64_t hash = 0x6a09e667f3bcc909ULL;
  std::unordered_set<const bNodeTree *> visited;
  tex_tree_state_collect(*tree, hash, visited, false, &branch);
  return hash;
}

uint64_t ntreeTexTreeState(const bNodeTree *ntree)
{
  return ntreeTexStateImpl(ntree, true);
}

uint64_t ntreeTexGraphState(const bNodeTree *ntree)
{
  return ntreeTexStateImpl(ntree, false);
}

static void preview_snapshot_collect_nodes(
    bNodeTree *ntree,
    std::unordered_map<const Tex *, Tex *> &copy_map,
    Vector<Tex *> &copies,
    std::unordered_set<const bNodeTree *> &visited_trees)
{
  if (ntree == nullptr || !visited_trees.insert(ntree).second) {
    return;
  }
  for (bNode &node : ntree->nodes) {
    if (node.id == nullptr) {
      continue;
    }
    if (node.type_legacy == TEX_NODE_TEXTURE && GS(node.id->name) == ID_TE) {
      const Tex *nested_original = id_cast<const Tex *>(node.id);
      Tex *nested_copy = nullptr;
      if (auto it = copy_map.find(nested_original); it != copy_map.end()) {
        nested_copy = it->second;
      }
      else {
        ID *id_copy = BKE_id_copy_ex(nullptr,
                                     &nested_original->id,
                                     nullptr,
                                     LIB_ID_CREATE_LOCAL | LIB_ID_COPY_LOCALIZE |
                                         LIB_ID_COPY_NO_ANIMDATA);
        nested_copy = id_cast<Tex *>(id_copy);
        if (nested_copy != nullptr) {
          copy_map.emplace(nested_original, nested_copy);
          copies.append(nested_copy);
          if (nested_copy->nodetree != nullptr) {
            preview_snapshot_collect_nodes(
                nested_copy->nodetree, copy_map, copies, visited_trees);
          }
        }
      }
      if (nested_copy != nullptr) {
        node.id = &nested_copy->id;
      }
    }
    else if (GS(node.id->name) == ID_NT) {
      bNodeTree *group = id_cast<bNodeTree *>(node.id);
      if (group != nullptr) {
        preview_snapshot_collect_nodes(group, copy_map, copies, visited_trees);
      }
    }
  }
}

Tex *ntreeTexPreviewSnapshot(const Tex *tex, Vector<Tex *> &r_copies)
{
  r_copies.clear();
  if (tex == nullptr) {
    return nullptr;
  }
  ID *id_copy = BKE_id_copy_ex(nullptr,
                               &tex->id,
                               nullptr,
                               LIB_ID_CREATE_LOCAL | LIB_ID_COPY_LOCALIZE |
                                   LIB_ID_COPY_NO_ANIMDATA);
  Tex *root_copy = id_cast<Tex *>(id_copy);
  if (root_copy == nullptr) {
    return nullptr;
  }
  r_copies.append(root_copy);
  std::unordered_map<const Tex *, Tex *> copy_map;
  copy_map.emplace(tex, root_copy);
  std::unordered_set<const bNodeTree *> visited_trees;
  if (root_copy->nodetree != nullptr) {
    preview_snapshot_collect_nodes(
        root_copy->nodetree, copy_map, r_copies, visited_trees);
  }
  return root_copy;
}

void ntreeTexPreviewSnapshotFree(Vector<Tex *> &copies)
{
  for (Tex *tex : copies) {
    if (tex == nullptr) {
      continue;
    }
    ID *id = &tex->id;
    BKE_libblock_free_datablock(id, 0);
    BKE_libblock_free_data(id, false);
    MEM_delete(id);
  }
  copies.clear();
}

const bNode *ntreeTexFindViewer(const bNodeTree *ntree, const bNode *preferred)
{
  if (ntree == nullptr) {
    return nullptr;
  }
  const bNode *first = nullptr;
  for (const bNode &node : ntree->nodes) {
    if (node.type_legacy != TEX_NODE_VIEWER) {
      continue;
    }
    if (first == nullptr) {
      first = &node;
    }
    if (preferred == &node) {
      return &node;
    }
  }
  return first;
}

static void preview_fill_flat(float *r_rect, const int width, const int height)
{
  const size_t count = size_t(width) * size_t(height);
  for (size_t i = 0; i < count; i++) {
    float *pixel = r_rect + i * 4;
    pixel[0] = pixel[1] = pixel[2] = 0.0f;
    pixel[3] = 1.0f;
  }
}

static bool preview_node_has_kind(const bNodeTree *ntree,
                                  const bNode *node,
                                  const int kind)
{
  if (ntree == nullptr || node == nullptr) {
    return false;
  }
  TexOutputContract contract;
  if (!tex_output_contract_get(ntree, node, contract, nullptr, 0)) {
    return false;
  }
  return contract.kind == kind && contract.node == node;
}

static const bNode *preview_resolve_target(Tex *tex,
                                           const bNode *viewer,
                                           const bNode *output)
{
  if (tex->nodetree == nullptr) {
    return nullptr;
  }
  /* The published output contract decides which nodes are outputs at all. */
  if (preview_node_has_kind(tex->nodetree, viewer, TEX_OUTPUT_KIND_VIEWER)) {
    return viewer;
  }
  if (preview_node_has_kind(tex->nodetree, output, TEX_OUTPUT_KIND_OUTPUT)) {
    return output;
  }
  /* Without an explicit request, follow the active output or Viewer node, matching the
   * active branch the Image Editor displays. */
  const bNode *active = bke::node_get_active(*tex->nodetree);
  if (preview_node_has_kind(tex->nodetree, active, TEX_OUTPUT_KIND_VIEWER) ||
      preview_node_has_kind(tex->nodetree, active, TEX_OUTPUT_KIND_OUTPUT) ||
      preview_node_has_kind(tex->nodetree, active, TEX_OUTPUT_KIND_IMAGE_OUTPUT))
  {
    return active;
  }
  if (const bNode *resolved = tex_output_resolve_target(tex->nodetree, nullptr)) {
    return resolved;
  }
  return ntreeTexFindViewer(tex->nodetree, nullptr);
}

static void preview_prepare_pixels(float *r_rect,
                                    const int width,
                                    const int height,
                                    const TexOutputContract &contract,
                                    const bool show_alpha)
{
  const size_t count = size_t(width) * size_t(height);
  const bool vector_display = contract.target_type == SOCK_VECTOR;
  for (size_t i = 0; i < count; i++) {
    float *pixel = r_rect + i * 4;
    if (vector_display) {
      /* Vectors are displayed remapped to color like the classic socket conversion. */
      pixel[0] = pixel[0] * 0.5f + 0.5f;
      pixel[1] = pixel[1] * 0.5f + 0.5f;
      pixel[2] = pixel[2] * 0.5f + 0.5f;
    }
    if (show_alpha) {
      const float alpha = pixel[3];
      pixel[0] *= alpha;
      pixel[1] *= alpha;
      pixel[2] *= alpha;
    }
    else {
      pixel[3] = 1.0f;
    }
  }
}

/* The selected Output drives the Image Editor. Viewer and other nodes use the
 * default Output's resolution. Old trees have zero in the unused custom fields. */
bool ntreeTexPreviewEval(Tex *tex,
                         const int width,
                         const int height,
                         const int cfra,
                         float *r_rect,
                         const bNode *viewer,
                         const bNode *output,
                         const bool *stop)
{
  if (tex == nullptr || r_rect == nullptr || width <= 0 || height <= 0) {
    return false;
  }
  if (stop != nullptr && *stop) {
    return false;
  }

  const bool use_tree = tex->use_nodes && tex->nodetree != nullptr;
  if (!use_tree) {
    ImagePool *img_pool = BKE_image_pool_new();
    BKE_texture_fetch_images_for_pool(tex, img_pool);
    float *pixel = r_rect;
    for (int y = 0; y < height; y++) {
      if (stop != nullptr && *stop) {
        BKE_image_pool_free(img_pool);
        return false;
      }
      const float tex_v = ((float(y) / float(height)) * 2.0f) - 1.0f;
      for (int x = 0; x < width; x++, pixel += 4) {
        const float tex_u = ((float(x) / float(height)) * 2.0f) - 1.0f;
        const float tex_coord[3] = {tex_u, tex_v, 0.0f};
        TexResult texres = {};
        BKE_texture_get_value_ex(tex, tex_coord, &texres, img_pool, true);
        pixel[0] = texres.trgba[0];
        pixel[1] = texres.trgba[1];
        pixel[2] = texres.trgba[2];
        pixel[3] = texres.talpha ? texres.trgba[3] : 1.0f;
      }
    }
    BKE_image_pool_free(img_pool);
    return true;
  }

  const bNode *target = preview_resolve_target(tex, viewer, output);
  if (target == nullptr) {
    preview_fill_flat(r_rect, width, height);
    return true;
  }
  TexOutputContract contract;
  if (!tex_output_contract_get(tex->nodetree, target, contract, nullptr, 0)) {
    preview_fill_flat(r_rect, width, height);
    return true;
  }
  TexProfilerSession *prof_session = nullptr;
  bool prof_owns = false;
  const TexProfilerSession *prof_prev = tex_profiler_get_thread_session();
  const double prof_start = BLI_time_now_seconds() * 1000.0;
  if (tex_profiler_is_enabled() && !tex_profiler_is_paused() && prof_prev == nullptr) {
    const char *consumer = tex_profiler_get_thread_consumer();
    prof_session = tex_profiler_session_begin(
        consumer, tex->nodetree != nullptr ? tex->nodetree->id.name : nullptr);
    prof_owns = prof_session != nullptr;
    if (prof_session != nullptr) {
      const uint64_t request_id = uint64_t(ntreeTexBranchState(tex->nodetree, target->identifier, false)) ^
                                  (uint64_t(uint32_t(cfra)) << 29) ^
                                  (uint64_t(uint32_t(width)) << 11) ^ uint64_t(uint32_t(height));
      tex_profiler_session_set_request(prof_session,
                                       target->name,
                                       width,
                                       height,
                                       int(tex_eval_backend_setting()),
                                       request_id);
    }
    tex_profiler_set_thread_session(prof_session);
  }
  struct ProfRestore {
    const TexProfilerSession *prev;
    ~ProfRestore() { tex_profiler_set_thread_session(const_cast<TexProfilerSession *>(prev)); }
  } prof_restore{prof_prev};
  const bool *prev_stop = tex_eval_get_cancel_source();
  tex_eval_set_cancel_source(stop);
  struct CancelRestore {
    const bool *prev;
    ~CancelRestore() { tex_eval_set_cancel_source(prev); }
  } cancel_restore{prev_stop};
  const bool copied = tex_texture_result_copy(*tex, *target, cfra, width, height, r_rect);
  const bool cancelled = stop != nullptr && *stop;
  if (prof_owns && prof_session != nullptr) {
    tex_profiler_session_end(prof_session,
                             cancelled ? TEX_PROF_STATUS_CANCELLED :
                             copied    ? TEX_PROF_STATUS_COMPLETED :
                                         TEX_PROF_STATUS_ERROR,
                             BLI_time_now_seconds() * 1000.0 - prof_start,
                             0.0,
                             cancelled ? "Cancelled by consumer job" : nullptr);
  }
  if (!copied || cancelled) {
    return false;
  }
  if (stop != nullptr && *stop) {
    return false;
  }
  preview_prepare_pixels(
      r_rect, width, height, contract, (tex->flag & TEX_PRV_ALPHA) != 0);
  return true;
}

bool ntreeTexViewerResolutionPinned(const bNode *viewer)
{
  if (viewer == nullptr || viewer->type_legacy != TEX_NODE_VIEWER || viewer->storage == nullptr) {
    return false;
  }
  return static_cast<const TexNodeViewer *>(viewer->storage)->resolution != 0;
}

void ntreeTexViewerResolution(const bNode *viewer,
                              const bNode *reference_output,
                              int &width,
                              int &height)
{
  if (viewer != nullptr && viewer->type_legacy == TEX_NODE_VIEWER && viewer->storage != nullptr) {
    const TexNodeViewer *storage = static_cast<const TexNodeViewer *>(viewer->storage);
    if (storage->resolution != 0) {
      ntreeTexResolveResolution(
          storage->resolution, storage->custom_width, storage->custom_height, width, height);
      return;
    }
  }
  ntreeTexOutputResolution(reference_output, width, height);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->storage = MEM_new<TexNodeViewer>("TEX_viewer");
}

static void copy(bNodeTree *dest_ntree, bNode *dest_node, const bNode *src_node)
{
  node_copy_standard_storage<TexNodeViewer>(dest_ntree, dest_node, src_node);
}

void register_node_type_tex_viewer()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeViewer"_ustr, TEX_NODE_VIEWER);
  ntype.ui_name = "Viewer";
  ntype.enum_name_legacy = "VIEWER";
  ntype.nclass = NODE_CLASS_OUTPUT;
  bke::node_type_socket_templates(&ntype, inputs, nullptr);
  ntype.initfunc = init;
  bke::node_type_storage(
      ntype, "TexNodeViewer", node_free_standard_storage<TexNodeViewer>, copy);
  ntype.exec_fn = exec;

  ntype.no_muting = true;
  ntype.flag |= NODE_PREVIEW;

  bke::node_register_type(ntype);
}

}  // namespace blender
