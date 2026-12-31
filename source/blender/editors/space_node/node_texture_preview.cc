/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 *
 * Visible texture nodes share a private localized tree for background previews.
 * Cache scene-linear thumbnails per node in the SpaceNode runtime.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_texture_types.h"

#include "MEM_guardedalloc.h"

#include "../../nodes/texture/node_texture_profiler.hh"

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_set.hh"
#include "BLI_string.hh"
#include "BLI_vector.hh"

#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_image.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_scene.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "NOD_texture.h"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_image.hh"
#include "ED_node.hh"

#include "node_intern.hh"

namespace blender::ed::space_node {

TextureViewerPreviews::~TextureViewerPreviews()
{
  for (const auto &item : this->entries.items()) {
    if (item.value.ibuf != nullptr) {
      IMB_freeImBuf(item.value.ibuf);
    }
  }
  this->entries.clear();
}

Tex *texture_from_space_node(const SpaceNode &snode, bNodeTree *ntree)
{
  /* The texture can be entered from a shader editor, whose ID remains the material. */
  const bNodeTreePath *root = snode.treepath.last();
  if (!root || !root->nodetree || root->nodetree->type != NTREE_TEXTURE ||
      (ntree && root->nodetree != ntree)) {
    return nullptr;
  }
  while (root->prev && root->prev->nodetree->type == NTREE_TEXTURE) {
    root = root->prev;
  }
  /* The embedded tree identifies its texture even when the shader path was entered
   * without a parent node name, or that node has since been renamed. */
  ID *owner = root->nodetree->owner_id;
  Tex *tex = owner && GS(owner->name) == ID_TE ? id_cast<Tex *>(owner) : nullptr;
  return tex && tex->nodetree == root->nodetree ? tex : nullptr;
}

static TextureViewerPreviews &previews_ensure(const SpaceNode &snode)
{
  if (!snode.runtime->texture_viewer_previews) {
    snode.runtime->texture_viewer_previews = std::make_unique<TextureViewerPreviews>();
  }
  return *snode.runtime->texture_viewer_previews;
}

static uint64_t preview_mix(uint64_t hash, const uint64_t value)
{
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

static bool node_is_valid_viewer(const bNode *node, const int identifier)
{
  return node != nullptr && node->identifier == identifier &&
         node->type_legacy == TEX_NODE_VIEWER;
}

static int active_selected_viewer_id(bNodeTree &ntree)
{
  const bNode *active = bke::node_get_active(ntree);
  if (active == nullptr || active->type_legacy != TEX_NODE_VIEWER ||
      !active->is_selected() || active->is_muted())
  {
    return 0;
  }
  return active->identifier;
}

static const bNodeSocket *thumbnail_output(const bNode &node)
{
  for (const bNodeSocket &socket : node.outputs) {
    if (!(socket.flag & (SOCK_UNAVAIL | SOCK_HIDDEN)) &&
        ELEM(socket.type, SOCK_RGBA, SOCK_FLOAT, SOCK_VECTOR, SOCK_INT, SOCK_BOOLEAN))
    {
      return &socket;
    }
  }
  return nullptr;
}

bool texture_node_has_thumbnail(const bNode &node)
{
  if (node.type_legacy == TEX_NODE_VIEWER || node.is_muted() || node.is_reroute() ||
      node.type_legacy == NODE_FRAME)
  {
    return false;
  }
  return thumbnail_output(node) || (node.outputs.is_empty() && node.inputs.first() &&
                                    node.inputs.first()->link);
}

void texture_viewer_previews_begin_draw(SpaceNode &snode, bNodeTree &ntree)
{
  if (ntree.type != NTREE_TEXTURE) {
    return;
  }
  TextureViewerPreviews &previews = previews_ensure(snode);
  Tex *tex = texture_from_space_node(snode, &ntree);
  const int source_uid = tex != nullptr ? int(tex->id.session_uid) : 0;
  if (previews.source_uid != source_uid) {
    for (const auto &item : previews.entries.items()) {
      if (item.value.ibuf != nullptr) {
        IMB_freeImBuf(item.value.ibuf);
      }
    }
    previews.entries.clear();
    previews.source_uid = source_uid;
    previews.reference_output_id = 0;
    previews.active_viewer_id = 0;
  }

  /* Drop previews of nodes that are gone or belong to another tree. */
  Vector<int> stale;
  const int tree_uid = int(ntree.id.session_uid);
  for (const auto &item : previews.entries.items()) {
    const bNode *node = ntree.node_by_id(item.key);
    if (item.value.tree_uid != tree_uid ||
        (!node_is_valid_viewer(node, item.key) && (!node || !texture_node_has_thumbnail(*node))))
    {
      stale.append(item.key);
    }
  }
  for (const int identifier : stale) {
    if (TextureViewerPreviewEntry *entry = previews.entries.lookup_ptr(identifier)) {
      if (entry->ibuf != nullptr) {
        IMB_freeImBuf(entry->ibuf);
      }
    }
    previews.entries.remove(identifier);
  }

  const int active_viewer = active_selected_viewer_id(ntree);
  if (previews.active_viewer_id != active_viewer) {
    if (auto *previous = previews.entries.lookup_ptr(previews.active_viewer_id)) {
      previous->pending_key = 0;
      previous->pending_token = 0;
    }
    previews.active_viewer_id = active_viewer;
  }
  previews.requested_viewers.clear();
}

static const bNode *reference_output_resolve(const SpaceNode &snode, bNodeTree &ntree)
{
  TextureViewerPreviews &previews = previews_ensure(snode);
  Tex *tex = texture_from_space_node(snode, &ntree);
  const int source_uid = tex != nullptr ? int(tex->id.session_uid) : 0;
  if (previews.source_uid != source_uid) {
    previews.source_uid = source_uid;
    previews.reference_output_id = 0;
  }

  const bNode *reference_output = nullptr;
  if (const bNode *active = bke::node_get_active(ntree)) {
    if (active->type_legacy == TEX_NODE_OUTPUT) {
      reference_output = active;
      previews.reference_output_id = active->identifier;
    }
  }
  if (reference_output == nullptr && previews.reference_output_id > 0) {
    const bNode *stored = ntree.node_by_id(previews.reference_output_id);
    if (stored != nullptr && stored->type_legacy == TEX_NODE_OUTPUT) {
      reference_output = stored;
    }
  }
  if (reference_output == nullptr) {
    reference_output = ntreeTexDefaultOutput(&ntree);
    previews.reference_output_id = reference_output != nullptr ? reference_output->identifier : 0;
  }
  return reference_output;
}

void texture_viewer_reference_resolution(const SpaceNode &snode,
                                         bNodeTree &ntree,
                                         int &width,
                                         int &height)
{
  TextureViewerPreviews &previews = previews_ensure(snode);
  ntreeTexOutputResolution(reference_output_resolve(snode, ntree), width, height);
  previews.reference_width = width;
  previews.reference_height = height;
}

void texture_viewer_node_resolution(const SpaceNode &snode,
                                    bNodeTree &ntree,
                                    const bNode &node,
                                    int &width,
                                    int &height)
{
  ntreeTexViewerResolution(&node, reference_output_resolve(snode, ntree), width, height);
}

static void preview_thumbnail_size(const int ref_width,
                                   const int ref_height,
                                   const float node_width,
                                   int &width,
                                   int &height)
{
  const int long_side = std::clamp(int(std::lround(std::max(node_width, 64.0f))), 64, 192);
  if (ref_width >= ref_height) {
    width = long_side;
    height = std::max(1, int(std::lround(float(long_side) * float(ref_height) / float(ref_width))));
  }
  else {
    height = long_side;
    width = std::max(1, int(std::lround(float(long_side) * float(ref_width) / float(ref_height))));
  }
}

void texture_viewer_preview_request(const bContext &C,
                                    const SpaceNode &snode,
                                    bNodeTree &ntree,
                                    const bNode &node)
{
  const bool viewer = node.type_legacy == TEX_NODE_VIEWER;
  if (ntree.type != NTREE_TEXTURE || node.is_muted() ||
      (viewer && (!node.is_selected() || bke::node_get_active(ntree) != &node)))
  {
    return;
  }
  if (!(snode.overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) ||
      !(snode.overlay.flag & SN_OVERLAY_SHOW_PREVIEWS))
  {
    return;
  }
  Tex *tex = texture_from_space_node(snode, &ntree);
  if (tex == nullptr || !tex->use_nodes || tex->nodetree == nullptr) {
    return;
  }
  TextureViewerPreviews &previews = previews_ensure(snode);
  int node_width, node_height;
  if (viewer) {
    texture_viewer_node_resolution(snode, ntree, node, node_width, node_height);
  }
  else {
    texture_viewer_reference_resolution(snode, ntree, node_width, node_height);
  }
  int width, height;
  preview_thumbnail_size(node_width, node_height, viewer ? node.width : 128.0f, width, height);

  const Scene *scene = CTX_data_scene(&C);
  const int cfra = scene != nullptr ? scene->r.cfra : 1;
  uint64_t key = 0;
  key = preview_mix(key, uint64_t(int(tex->id.session_uid)));
  key = preview_mix(key, ntreeTexBranchState(&ntree, node.identifier, true));
  if (tex->nodetree != &ntree) {
    /* Inside a group the branch state of the group tree alone does not see the values wired
     * into the group node instance in the parent tree, so include the root tree state. */
    key = preview_mix(key, snode.treepath.last()->parent_key.value);
    key = preview_mix(key, ntreeTexTreeState(tex->nodetree));
  }
  key = preview_mix(key, uint64_t(ntree.id.session_uid));
  key = preview_mix(key, uint64_t(node.identifier));
  key = preview_mix(key, uint64_t(cfra));
  key = preview_mix(key, uint64_t(width));
  key = preview_mix(key, uint64_t(height));
  key = preview_mix(key, uint64_t(tex->flag & TEX_PRV_ALPHA));

  TextureViewerPreviewEntry *entry = previews.entries.lookup_ptr(node.identifier);
  if (entry == nullptr) {
    entry = &previews.entries.lookup_or_add_default(node.identifier);
  }
  const int tree_uid = int(ntree.id.session_uid);
  if (entry->tree_uid != tree_uid) {
    if (entry->ibuf != nullptr) {
      IMB_freeImBuf(entry->ibuf);
    }
    entry->ibuf = nullptr;
    entry->key = 0;
    entry->failed_key = 0;
    entry->pending_key = 0;
    entry->pending_token = 0;
    entry->tree_uid = tree_uid;
  }
  if (viewer) {
    /* Use the Viewer image as the shared result, including before an Image Editor opens it. */
    Image *image = nullptr;
    SpaceImage *image_space = nullptr;
    if (CTX_wm_screen(&C)) {
      for (const ScrArea &area : CTX_wm_screen(&C)->areabase) {
        if (area.spacetype != SPACE_IMAGE) {
          continue;
        }
        SpaceImage *space = reinterpret_cast<SpaceImage *>(area.spacedata.first());
        if (space->image && space->image->type == IMA_TYPE_TEXTURE_VIEWER &&
            space->image->viewer_texture == tex) {
          image = space->image;
          image_space = space;
          break;
        }
      }
    }
    if (!image) {
      image = BKE_image_ensure_texture_viewer(CTX_data_main(&C), *tex);
    }
    const uint64_t request = ED_texture_viewer_request(&C, image, image_space, &node, &snode);
    if (request) {
      key = preview_mix(key, request);
      entry->pending_key = 0;
      entry->pending_token = 0;
      if (entry->key != key && image->runtime->texture_viewer_request_key == request) {
        void *lock = nullptr;
        ImBuf *source = BKE_image_acquire_ibuf(image, nullptr, &lock);
        ImBuf *scaled = nullptr;
        if (source) {
          preview_thumbnail_size(source->x, source->y, node.width, width, height);
          scaled = IMB_scale_into_new(source, width, height, IMBScaleFilter::Box);
        }
        BKE_image_release_ibuf(image, source, lock);
        if (scaled) {
          if (entry->ibuf) {
            IMB_freeImBuf(entry->ibuf);
          }
          entry->ibuf = scaled;
          entry->key = key;
        }
      }
      return;
    }
  }
  if (entry->key == key || entry->failed_key == key) {
    entry->pending_key = 0;
    entry->pending_token = 0;
  }
  else {
    if (entry->pending_key != key) {
      entry->failed_key = 0;
      entry->pending_key = key;
      entry->pending_token = previews.next_request_token++;
      entry->request_width = width;
      entry->request_height = height;
    }
  }

  bool already_requested = false;
  for (const int id : previews.requested_viewers) {
    if (id == node.identifier) {
      already_requested = true;
      break;
    }
  }
  if (!already_requested) {
    previews.requested_viewers.append(node.identifier);
  }
}

struct InlinePreviewRequest {
  int node_id = 0;
  /* Node to evaluate in the snapshot copy. Differs from `node_id` when the viewer lives inside
   * a group: the snapshot then carries a temporary root Viewer routed out of the group. */
  int eval_node_id = 0;
  int width = 0;
  int height = 0;
  uint64_t key = 0;
  uint64_t token = 0;
};

struct InlinePreviewResult {
  int node_id = 0;
  uint64_t key = 0;
  uint64_t token = 0;
  ImBuf *ibuf = nullptr;
};

struct InlinePreviewJob {
  TextureViewerPreviews *previews = nullptr;
  SpaceNode *snode = nullptr;
  int tree_uid = 0;
  Tex *tex_copy = nullptr;
  Vector<Tex *> snapshot_copies;
  /* Localized copies of group trees created for routing nested viewers; owned by the job. */
  int cfra = 1;
  Vector<InlinePreviewRequest> requests;
  Vector<InlinePreviewResult> results;
};

static void inline_preview_job_free(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  for (InlinePreviewResult &result : job->results) {
    if (result.ibuf != nullptr) {
      IMB_freeImBuf(result.ibuf);
    }
  }
  job->results.clear();
  ntreeTexPreviewSnapshotFree(job->snapshot_copies);
  job->tex_copy = nullptr;
  MEM_delete(job);
}

static bNode *find_viewer_node(bNodeTree *ntree, const int identifier)
{
  if (ntree == nullptr) {
    return nullptr;
  }
  for (bNode &node : ntree->nodes) {
    if (node.identifier == identifier && node.type_legacy == TEX_NODE_VIEWER) {
      return &node;
    }
  }
  return nullptr;
}

static void inline_preview_startjob(void *customdata, wmJobWorkerStatus *worker_status)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  if (job->tex_copy == nullptr || job->tex_copy->nodetree == nullptr) {
    return;
  }
  TexProfilerConsumerScope prof_consumer("Node Preview Thumbnail");
  TexProfilerSession *prof_session = nullptr;
  struct ProfJob {
    TexProfilerSession *session;
    double start_ms;
    TexProfilerStatus status = TEX_PROF_STATUS_COMPLETED;
    ~ProfJob()
    {
      if (session != nullptr) {
        tex_profiler_job_event(session,
                               "job:NodePreviewThumbnail",
                               "Node Preview Thumbnail",
                               "Viewer Thumbnail",
                               int(status),
                               tex_profiler_now_ms() - start_ms);
        tex_profiler_set_thread_session(nullptr);
        tex_profiler_session_end(session,
                                 status,
                                 tex_profiler_now_ms() - start_ms,
                                 0.0,
                                 nullptr);
      }
    }
  } prof_job{nullptr, tex_profiler_now_ms()};
  if (tex_profiler_is_enabled() && !tex_profiler_is_paused()) {
    prof_session = tex_profiler_session_begin(
        "Node Preview Thumbnail", job->tex_copy->nodetree->id.name);
    if (prof_session != nullptr) {
      prof_job.session = prof_session;
      tex_profiler_set_thread_session(prof_session);
      tex_profiler_job_event(
          prof_session, "job:NodePreviewThumbnail", "Node Preview Thumbnail", "Viewer Thumbnail", 0, 0.0);
      tex_profiler_job_event(
          prof_session, "job:NodePreviewThumbnail", "Node Preview Thumbnail", "Viewer Thumbnail", 1, 0.0);
    }
  }
  for (const InlinePreviewRequest &request : job->requests) {
    if (worker_status->stop || G.is_break) {
      prof_job.status = TEX_PROF_STATUS_CANCELLED;
      break;
    }
    bNode *viewer = find_viewer_node(
        job->tex_copy->nodetree, request.eval_node_id != 0 ? request.eval_node_id : request.node_id);
    if (viewer == nullptr) {
      prof_job.status = TEX_PROF_STATUS_ERROR;
      continue;
    }
    ImBuf *ibuf = IMB_allocImBuf(uint(request.width),
                                 uint(request.height),
                                 ImBufFlags::FloatData);
    if (ibuf == nullptr) {
      prof_job.status = TEX_PROF_STATUS_ERROR;
      continue;
    }
    ibuf->color_mode = ImColorMode::RGBA;
    IMB_colormanagement_assign_float_colorspace(
        ibuf,
        IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_SCENE_LINEAR));
    ibuf->flags |= ImBufFlags::AlphaPremul;

    const bool ok = ntreeTexPreviewEval(job->tex_copy,
                                         request.width,
                                         request.height,
                                         job->cfra,
                                         ibuf->float_data_for_write(),
                                         viewer,
                                         &worker_status->stop);
    if (!ok) {
      IMB_freeImBuf(ibuf);
      if (worker_status->stop || G.is_break) {
        prof_job.status = TEX_PROF_STATUS_CANCELLED;
        break;
      }
      prof_job.status = TEX_PROF_STATUS_ERROR;
      continue;
    }
    job->results.append(InlinePreviewResult{});
    InlinePreviewResult &result = job->results.last();
    result.node_id = request.node_id;
    result.key = request.key;
    result.token = request.token;
    result.ibuf = ibuf;
  }
}

static bool preview_target_is_active(const SpaceNode *snode,
                                     const int tree_uid,
                                     const int node_id)
{
  if (snode == nullptr || snode->runtime == nullptr) {
    return false;
  }
  bNodeTree *ntree = snode->edittree;
  if (ntree == nullptr || ntree->type != NTREE_TEXTURE ||
      int(ntree->id.session_uid) != tree_uid)
  {
    return false;
  }
  const bNode *node = ntree->node_by_id(node_id);
  if (node && texture_node_has_thumbnail(*node)) {
    return true;
  }
  const bNode *active = bke::node_get_active(*ntree);
  return node != nullptr && node->type_legacy == TEX_NODE_VIEWER && node->is_selected() &&
         !node->is_muted() && active == node && active->is_selected() &&
         active->type_legacy == TEX_NODE_VIEWER;
}

static void inline_preview_publish(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  for (InlinePreviewResult &result : job->results) {
    TextureViewerPreviewEntry *entry = job->previews->entries.lookup_ptr(result.node_id);
    const bool is_active = preview_target_is_active(job->snode, job->tree_uid, result.node_id);
    if (entry != nullptr && entry->pending_key == result.key &&
        entry->pending_token == result.token && !is_active)
    {
      entry->pending_key = 0;
      entry->pending_token = 0;
    }
    if (entry == nullptr || entry->tree_uid != job->tree_uid || !is_active ||
        entry->pending_key != result.key || entry->pending_token != result.token)
    {
      if (result.ibuf != nullptr) {
        IMB_freeImBuf(result.ibuf);
        result.ibuf = nullptr;
      }
      continue;
    }
    if (entry->ibuf != nullptr) {
      IMB_freeImBuf(entry->ibuf);
    }
    entry->ibuf = result.ibuf;
    entry->key = result.key;
    entry->failed_key = 0;
    entry->pending_key = 0;
    entry->pending_token = 0;
    result.ibuf = nullptr;
  }
}

static void inline_preview_completed(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  if (!job->previews) {
    return;
  }
  inline_preview_publish(customdata);
  /* A failed branch must not monopolize the next batch. Retry it after an edit. */
  for (const InlinePreviewRequest &request : job->requests) {
    auto *entry = job->previews->entries.lookup_ptr(request.node_id);
    if (entry && entry->pending_token == request.token && entry->pending_key == request.key) {
      entry->failed_key = request.key;
      entry->pending_key = 0;
      entry->pending_token = 0;
    }
  }
  WM_main_add_notifier(NC_NODE | ND_TEXTURE_VIEWER_PREVIEW, nullptr);
}

static void inline_preview_canceled(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  /* Preserve completed siblings even when the worker stopped partway through. */
  if (!job->previews) {
    return;
  }
  inline_preview_publish(customdata);
  for (const InlinePreviewRequest &request : job->requests) {
    TextureViewerPreviewEntry *entry = job->previews->entries.lookup_ptr(request.node_id);
    if (entry != nullptr && entry->pending_key == request.key &&
        entry->pending_token == request.token)
    {
      entry->pending_key = 0;
      entry->pending_token = 0;
    }
  }
  WM_main_add_notifier(NC_NODE | ND_TEXTURE_VIEWER_PREVIEW, nullptr);
}

Vector<const bNode *> texture_group_instances(const SpaceNode &snode)
{
  Vector<const bNode *> instances;
  for (const bNodeTreePath &item : snode.treepath) {
    if (item.prev && item.prev->nodetree->type == NTREE_TEXTURE) {
      bNodeTree &parent = *item.prev->nodetree;
      parent.ensure_topology_cache();
      instances.append(bke::node_find_node_by_name(parent, item.node_name));
    }
  }
  return instances;
}

/* node_tree_localize already owns a private copy of every group instance. Only route
 * through the texture part of the editor path, never through its shader ancestors. */
bool route_group_viewer_to_root(Main &bmain,
                                bNodeTree &root,
                                const SpaceNode &snode,
                                const int viewer_id,
                                int &r_eval_id)
{
  struct Level {
    bNodeTree *tree;
    bNodeTree *parent;
    bNode *group_node;
  };
  Vector<Level> levels;
  bNodeTree *current = &root;
  for (const bNodeTreePath &item : snode.treepath) {
    if (!item.prev || item.prev->nodetree->type != NTREE_TEXTURE) {
      continue;
    }
    bNode *group = bke::node_find_node_by_name(*current, item.node_name);
    if (!group || !group->is_group() || !group->id || group->id == &item.nodetree->id) {
      return false;
    }
    bNodeTree *child = id_cast<bNodeTree *>(group->id);
    levels.append({child, current, group});
    current = child;
  }
  current->ensure_topology_cache();
  bNode *target = current->node_by_id(viewer_id);
  if (!target) {
    return false;
  }
  bNode *source_node = target;
  bNodeSocket *source_socket = const_cast<bNodeSocket *>(thumbnail_output(*target));
  bNodeSocket *input = target->inputs.first();
  if (!source_socket && input && input->link) {
    source_node = input->link->fromnode;
    source_socket = input->link->fromsock;
  }
  if (!source_socket && (!input || target->type_legacy != TEX_NODE_VIEWER)) {
    return false;
  }
  bNode *temp_viewer = bke::node_add_static_node(nullptr, root, TEX_NODE_VIEWER);
  bNodeSocket *temp_input = temp_viewer->inputs.first();
  r_eval_id = temp_viewer->identifier;
  if (!source_socket) {
    *temp_input->default_value_typed<bNodeSocketValueRGBA>() =
        *input->default_value_typed<bNodeSocketValueRGBA>();
    return true;
  }

  const std::string route_name = "__tex_preview_" + std::to_string(viewer_id);
  for (int i = levels.size() - 1; i >= 0; --i) {
    const Level &level = levels[i];
    bNodeTree &tree = *level.tree;
    bNode *output_node = nullptr;
    for (bNode &node : tree.nodes) {
      if (node.is_group_output() && (node.flag & NODE_DO_OUTPUT)) {
        output_node = &node;
        break;
      }
    }
    if (output_node == nullptr) {
      output_node = bke::node_add_static_node(nullptr, tree, NODE_GROUP_OUTPUT);
      output_node->flag |= NODE_DO_OUTPUT;
    }
    tree.tree_interface.add_socket(
        route_name.c_str(), "", source_socket->idname, NODE_INTERFACE_SOCKET_OUTPUT, nullptr);
    BKE_ntree_update_after_single_tree_change(bmain, tree);
    bNodeSocket *out_socket = bke::node_find_enabled_input_socket(*output_node, route_name);
    if (out_socket == nullptr) {
      return false;
    }
    bke::node_add_link(tree, *source_node, *source_socket, *output_node, *out_socket);
    BKE_ntree_update_after_single_tree_change(bmain, tree);

    /* Refresh the instance declaration before looking up its new output, including
     * the outermost instance in the texture root. */
    source_node = level.group_node;
    BKE_ntree_update_tag_node_property(level.parent, source_node);
    BKE_ntree_update_after_single_tree_change(bmain, *level.parent);
    source_socket = bke::node_find_enabled_output_socket(*source_node, route_name);
    if (!source_socket) {
      return false;
    }
  }
  bke::node_add_link(root, *source_node, *source_socket, *temp_viewer, *temp_input);
  BKE_ntree_update_after_single_tree_change(bmain, root);
  return true;
}

/* Match the destination retained by the Image Editor when an upstream node is selected. */
static const bNode *thumbnail_destination(const bContext &C, bNodeTree &tree)
{
  const bNode *active = bke::node_get_active(tree);
  if (active && (active->is_group_output() || tex_output_resolve_target(&tree, active) == active)) {
    return active;
  }
  if (const bScreen *screen = CTX_wm_screen(&C)) {
    for (const ScrArea &area : screen->areabase) {
      if (area.spacetype != SPACE_IMAGE) {
        continue;
      }
      const auto *space = reinterpret_cast<const SpaceImage *>(area.spacedata.first());
      const Image *image = space->image;
      if (image && image->type == IMA_TYPE_TEXTURE_VIEWER && image->viewer_texture &&
          image->viewer_texture->nodetree == &tree && image->runtime)
      {
        const bNode *target = tree.node_by_id(image->runtime->texture_viewer_target_id);
        if (target && tex_output_resolve_target(&tree, target) == target) {
          return target;
        }
      }
    }
  }
  if (const bNode *viewer = ntreeTexFindViewer(&tree)) {
    return viewer;
  }
  if (const bNode *output = tree.group_output_node()) {
    return output;
  }
  return tex_output_resolve_target(&tree, nullptr);
}

static Set<int> thumbnail_branch(const bNode &destination)
{
  Set<int> branch;
  Vector<const bNode *> stack;
  stack.append(&destination);
  while (!stack.is_empty()) {
    const bNode *node = stack.pop_last();
    if (!branch.add(node->identifier)) {
      continue;
    }
    for (const bNodeSocket *input : node->input_sockets()) {
      for (const bNodeLink *link : input->directly_linked_links()) {
        if (link->is_used() && (link->flag & NODE_LINK_VALID)) {
          stack.append(link->fromnode);
        }
      }
    }
  }
  return branch;
}

void texture_viewer_previews_end_draw(const bContext &C,
                                      SpaceNode &snode,
                                      bNodeTree &ntree)
{
  if (ntree.type != NTREE_TEXTURE) {
    return;
  }
  TextureViewerPreviews *previews = snode.runtime->texture_viewer_previews.get();
  if (previews == nullptr) {
    return;
  }
  wmWindowManager *wm = CTX_wm_manager(&C);
  /* Replacing an active WM job cancels all its outstanding thumbnails. Coalesce edits
   * in the per-node tokens and drain them on the redraw after the current batch. */
  if (!wm || previews->requested_viewers.is_empty() ||
      WM_jobs_has_running(wm, &snode, WM_JOB_TYPE_TEXTURE_NODE_PREVIEW))
  {
    return;
  }
  if (WM_jobs_has_running(wm, nullptr, WM_JOB_TYPE_TEXTURE_VIEWER)) {
    if (Tex *owner = texture_from_space_node(snode, &ntree)) {
      Image *viewer = BKE_image_ensure_texture_viewer(CTX_data_main(&C), *owner);
      if (viewer && WM_jobs_has_running(wm, viewer, WM_JOB_TYPE_TEXTURE_VIEWER)) {
        return;
      }
    }
  }

  Vector<InlinePreviewRequest> requests;
  for (const int id : previews->requested_viewers) {
    const TextureViewerPreviewEntry *entry = previews->entries.lookup_ptr(id);
    if (entry == nullptr || entry->pending_key == 0 || entry->pending_key == entry->key) {
      continue;
    }
    requests.append(InlinePreviewRequest{});
    InlinePreviewRequest &request = requests.last();
    request.node_id = id;
    request.width = entry->request_width;
    request.height = entry->request_height;
    request.key = entry->pending_key;
    request.token = entry->pending_token;
  }
  if (requests.is_empty()) {
    return;
  }
  /* Do not let an expensive unrelated thumbnail delay publication of the last
   * partial batch on the active branch. Other visible nodes remain queued. */
  ntree.ensure_topology_cache();
  if (const bNode *target = thumbnail_destination(C, ntree)) {
    const Set<int> branch = thumbnail_branch(*target);
    const auto end = std::partition(requests.begin(), requests.end(), [&](const auto &request) {
      return branch.contains(request.node_id);
    });
    if (end != requests.begin()) {
      requests.resize(end - requests.begin());
    }
  }
  /* Bound publication latency even when a whole graph becomes visible at once. */
  std::sort(requests.begin(), requests.end(), [](const auto &a, const auto &b) {
    return a.token < b.token;
  });
  constexpr int batch_size = 6;
  if (requests.size() > batch_size) {
    requests.resize(batch_size);
  }
  Tex *tex = texture_from_space_node(snode, &ntree);
  if (tex == nullptr || !tex->use_nodes || tex->nodetree == nullptr) {
    for (const InlinePreviewRequest &request : requests) {
      if (TextureViewerPreviewEntry *entry = previews->entries.lookup_ptr(request.node_id)) {
        if (entry->pending_key == request.key && entry->pending_token == request.token) {
          entry->pending_key = 0;
          entry->pending_token = 0;
        }
      }
    }
    return;
  }
  Vector<Tex *> snapshot_copies;
  Tex *tex_copy = ntreeTexPreviewSnapshot(tex, snapshot_copies);
  if (tex_copy == nullptr) {
    for (const InlinePreviewRequest &request : requests) {
      if (TextureViewerPreviewEntry *entry = previews->entries.lookup_ptr(request.node_id)) {
        if (entry->pending_key == request.key && entry->pending_token == request.token) {
          entry->pending_key = 0;
          entry->pending_token = 0;
        }
      }
    }
    return;
  }
  const Scene *scene = CTX_data_scene(&C);
  tex_gpu_ensure_context();
  InlinePreviewJob *job = MEM_new<InlinePreviewJob>(__func__);
  job->previews = previews;
  job->snode = &snode;
  job->tree_uid = int(ntree.id.session_uid);
  job->tex_copy = tex_copy;
  job->snapshot_copies = std::move(snapshot_copies);
  job->cfra = scene != nullptr ? scene->r.cfra : 1;
  job->requests = std::move(requests);
  for (InlinePreviewRequest &request : job->requests) {
    const bNode *target = ntree.node_by_id(request.node_id);
    if (target && target->type_legacy == TEX_NODE_VIEWER && tex->nodetree == &ntree) {
      continue;
    }
    if (!route_group_viewer_to_root(*CTX_data_main(&C),
                                    *tex_copy->nodetree,
                                    snode,
                                    request.node_id,
                                    request.eval_node_id))
    {
      request.eval_node_id = -1;
    }
  }

  wmJob *wm_job = WM_jobs_get(wm,
                              CTX_wm_window(&C),
                              &snode,
                              "Evaluating texture viewer previews",
                              WM_JOB_BACKGROUND,
                              WM_JOB_TYPE_TEXTURE_NODE_PREVIEW);
  WM_jobs_customdata_set(wm_job, job, inline_preview_job_free);
  WM_jobs_timer(wm_job, 0.1, 0, NC_NODE | ND_TEXTURE_VIEWER_PREVIEW);
  WM_jobs_callbacks_ex(wm_job,
                       inline_preview_startjob,
                       nullptr,
                       nullptr,
                       nullptr,
                       inline_preview_completed,
                       inline_preview_canceled);
  WM_jobs_start(wm, wm_job);
}

void texture_viewer_previews_draw(const bContext &C,
                                  const rcti &rect,
                                  const int tree_uid,
                                  const int node_id)
{
  SpaceNode *snode = CTX_wm_space_node(&C);
  const ImBuf *preview = nullptr;
  if (snode != nullptr && snode->runtime && snode->runtime->texture_viewer_previews) {
    TextureViewerPreviews &previews = *snode->runtime->texture_viewer_previews;
    const TextureViewerPreviewEntry *entry = previews.entries.lookup_ptr(node_id);
    if (entry != nullptr && entry->tree_uid == tree_uid && entry->ibuf != nullptr) {
      preview = entry->ibuf;
    }
  }

  /* The thumbnail of a Viewer shows the value linked into it with the display transform derived
   * from that value's semantics and from the preference of this editor, exactly like the Texture
   * Viewer of the Image Editor. */
  TexViewerTransform transform = TEX_VIEWER_TRANSFORM_SRGB;
  if (snode != nullptr) {
    /* The viewer may live in a group tree; look it up in the displayed tree, not the root. */
    Tex *tex = texture_from_space_node(*snode, nullptr);
    bNodeTree *ntree = snode->edittree != nullptr ? snode->edittree :
                                                    (tex != nullptr ? tex->nodetree : nullptr);
    const bNode *viewer = ntree != nullptr ? ntree->node_by_id(node_id) : nullptr;
    const Vector<const bNode *> instances = texture_group_instances(*snode);
    transform = tex_preview_transform(ntree, viewer, snode->tex_viewer_display, instances);
  }

  node_draw_texture_viewer_preview(C, preview, rect, transform);
}

void texture_viewer_previews_free(wmWindowManager &wm, SpaceNode &snode)
{
  if (snode.runtime) {
    if (snode.runtime->texture_viewer_previews) {
      /* Stop callbacks from touching entries while the runtime is being torn down. */
      WM_jobs_kill_type(&wm, &snode, WM_JOB_TYPE_TEXTURE_NODE_PREVIEW);
      snode.runtime->texture_viewer_previews.reset();
    }
    else {
      WM_jobs_kill_type(&wm, &snode, WM_JOB_TYPE_TEXTURE_NODE_PREVIEW);
    }
  }
}

}  // namespace blender::ed::space_node
