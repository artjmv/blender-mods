/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 *
 * Inline Texture Viewer node previews. Each visible Viewer evaluates its own branch in a
 * background job using a private localized copy of the texture tree. Results are cached per
 * Viewer node in the SpaceNode runtime and rendered as small scene-linear float buffers.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

#include "DNA_node_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_texture_types.h"

#include "MEM_guardedalloc.h"

#include "../../nodes/texture/node_texture_profiler.hh"

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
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
#include "BKE_scene.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "NOD_texture.h"

#include "WM_api.hh"
#include "WM_types.hh"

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

static Tex *texture_from_space_node(const SpaceNode &snode, bNodeTree *ntree)
{
  if (snode.id != nullptr && GS(snode.id->name) == ID_TE) {
    Tex *tex = id_cast<Tex *>(snode.id);
    if (ntree == nullptr || tex->nodetree == ntree) {
      return tex;
    }
  }
  if (snode.selected_texture != nullptr) {
    Tex *tex = snode.selected_texture;
    if (ntree == nullptr || tex->nodetree == ntree) {
      return tex;
    }
  }
  return nullptr;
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
  }

  /* Drop previews of nodes that are gone or belong to another tree. */
  Vector<int> stale;
  const int tree_uid = int(ntree.id.session_uid);
  for (const auto &item : previews.entries.items()) {
    const bNode *node = ntree.node_by_id(item.key);
    if (item.value.tree_uid != tree_uid ||
        !node_is_valid_viewer(node, item.key))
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
  previews.requested_viewers.clear();
  previews.changed = false;
}

void texture_viewer_reference_resolution(const SpaceNode &snode,
                                         bNodeTree &ntree,
                                         int &width,
                                         int &height)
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
  ntreeTexOutputResolution(reference_output, width, height);
  previews.reference_width = width;
  previews.reference_height = height;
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
  if (ntree.type != NTREE_TEXTURE || node.type_legacy != TEX_NODE_VIEWER || node.is_muted()) {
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
  int ref_width, ref_height;
  texture_viewer_reference_resolution(snode, ntree, ref_width, ref_height);
  int width, height;
  preview_thumbnail_size(ref_width, ref_height, node.width, width, height);

  const Scene *scene = CTX_data_scene(&C);
  const int cfra = scene != nullptr ? scene->r.cfra : 1;
  uint64_t key = 0;
  key = preview_mix(key, uint64_t(int(tex->id.session_uid)));
  key = preview_mix(key, ntreeTexBranchState(&ntree, node.identifier, true));
  key = preview_mix(key, uint64_t(ntree.id.session_uid));
  key = preview_mix(key, uint64_t(node.identifier));
  key = preview_mix(key, uint64_t(cfra));
  key = preview_mix(key, uint64_t(width));
  key = preview_mix(key, uint64_t(height));
  key = preview_mix(key, uint64_t(ref_width));
  key = preview_mix(key, uint64_t(ref_height));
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
    entry->pending_key = 0;
    entry->tree_uid = tree_uid;
  }
  if (entry->key == key) {
    entry->pending_key = 0;
  }
  else {
    if (entry->pending_key != key) {
      entry->pending_key = key;
      entry->request_width = width;
      entry->request_height = height;
      previews.changed = true;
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
  int width = 0;
  int height = 0;
  uint64_t key = 0;
};

struct InlinePreviewResult {
  int node_id = 0;
  uint64_t key = 0;
  ImBuf *ibuf = nullptr;
};

struct InlinePreviewJob {
  TextureViewerPreviews *previews = nullptr;
  Tex *tex_copy = nullptr;
  Vector<Tex *> snapshot_copies;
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
    bool ok;
    ~ProfJob()
    {
      if (session != nullptr) {
        tex_profiler_job_event(session,
                               "job:NodePreviewThumbnail",
                               "Node Preview Thumbnail",
                               "Viewer Thumbnail",
                               ok ? 2 : 3,
                               tex_profiler_now_ms() - start_ms);
        tex_profiler_set_thread_session(nullptr);
        tex_profiler_session_end(session,
                                 ok ? TEX_PROF_STATUS_COMPLETED : TEX_PROF_STATUS_CANCELLED,
                                 tex_profiler_now_ms() - start_ms,
                                 0.0,
                                 nullptr);
      }
    }
  } prof_job{nullptr, tex_profiler_now_ms(), true};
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
      prof_job.ok = false;
      break;
    }
    bNode *viewer = find_viewer_node(job->tex_copy->nodetree, request.node_id);
    if (viewer == nullptr) {
      continue;
    }
    ImBuf *ibuf = IMB_allocImBuf(uint(request.width),
                                 uint(request.height),
                                 ImBufFlags::FloatData);
    if (ibuf == nullptr) {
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
                                         nullptr,
                                         &worker_status->stop);
    if (!ok) {
      IMB_freeImBuf(ibuf);
      prof_job.ok = false;
      break;
    }
    job->results.append(InlinePreviewResult{});
    InlinePreviewResult &result = job->results.last();
    result.node_id = request.node_id;
    result.key = request.key;
    result.ibuf = ibuf;
  }
}

static void inline_preview_completed(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  if (job->previews == nullptr) {
    return;
  }
  for (InlinePreviewResult &result : job->results) {
    TextureViewerPreviewEntry *entry = job->previews->entries.lookup_ptr(result.node_id);
    if (entry == nullptr || entry->pending_key != result.key) {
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
    result.ibuf = nullptr;
  }
}

static void inline_preview_canceled(void *customdata)
{
  InlinePreviewJob *job = static_cast<InlinePreviewJob *>(customdata);
  if (job->previews == nullptr) {
    return;
  }
  for (InlinePreviewResult &result : job->results) {
    if (result.ibuf != nullptr) {
      IMB_freeImBuf(result.ibuf);
      result.ibuf = nullptr;
    }
  }
  for (const InlinePreviewRequest &request : job->requests) {
    TextureViewerPreviewEntry *entry = job->previews->entries.lookup_ptr(request.node_id);
    if (entry != nullptr && entry->pending_key == request.key) {
      entry->pending_key = 0;
    }
  }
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
  if (previews->requested_viewers.is_empty()) {
    if (wm != nullptr && WM_jobs_has_running(wm, &snode, WM_JOB_TYPE_TEXTURE_NODE_PREVIEW)) {
      WM_jobs_stop_type(wm, &snode, WM_JOB_TYPE_TEXTURE_NODE_PREVIEW);
    }
    previews->changed = false;
    return;
  }
  if (!previews->changed) {
    return;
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
  }
  previews->changed = false;
  if (requests.is_empty()) {
    return;
  }
  Tex *tex = texture_from_space_node(snode, &ntree);
  if (tex == nullptr || !tex->use_nodes || tex->nodetree == nullptr || wm == nullptr) {
    for (const InlinePreviewRequest &request : requests) {
      if (TextureViewerPreviewEntry *entry = previews->entries.lookup_ptr(request.node_id)) {
        entry->pending_key = 0;
      }
    }
    return;
  }
  Vector<Tex *> snapshot_copies;
  Tex *tex_copy = ntreeTexPreviewSnapshot(tex, snapshot_copies);
  if (tex_copy == nullptr) {
    for (const InlinePreviewRequest &request : requests) {
      if (TextureViewerPreviewEntry *entry = previews->entries.lookup_ptr(request.node_id)) {
        entry->pending_key = 0;
      }
    }
    return;
  }
  const Scene *scene = CTX_data_scene(&C);
  tex_gpu_ensure_context();
  InlinePreviewJob *job = MEM_new<InlinePreviewJob>(__func__);
  job->previews = previews;
  job->tex_copy = tex_copy;
  job->snapshot_copies = std::move(snapshot_copies);
  job->cfra = scene != nullptr ? scene->r.cfra : 1;
  job->requests = std::move(requests);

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
    Tex *tex = texture_from_space_node(*snode, nullptr);
    bNodeTree *ntree = tex != nullptr ? tex->nodetree : nullptr;
    const bNode *viewer = ntree != nullptr ? ntree->node_by_id(node_id) : nullptr;
    const TexOutputSemantic semantic = (viewer != nullptr) ?
                                           tex_output_semantic_get(ntree, viewer) :
                                           TEX_OUTPUT_SEMANTIC_COLOR;
    transform = tex_viewer_transform_resolve(snode->tex_viewer_display, semantic);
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
