/* SPDX-FileCopyrightText: 2008 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spimage
 */

#include <algorithm>
#include <cstdint>

#include "DNA_brush_types.h"
#include "DNA_mask_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_texture_types.h"

#include "MEM_guardedalloc.h"

#include "BLI_listbase.hh"
#include "BLI_rect.hh"
#include "BLI_time.hh"

#include "BKE_attribute.hh"
#include "BKE_colortools.hh"
#include "BKE_context.hh"
#include "BKE_editmesh.hh"
#include "BKE_global.hh"
#include "BKE_image.hh"
#include "BKE_image_render.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_paint.hh"
#include "BKE_render_slots.hh"
#include "BKE_scene.hh"
#include "BKE_screen.hh"

#include "DEG_depsgraph.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "NOD_texture.h"

#include "../../nodes/texture/node_texture_profiler.hh"

#include "ED_image.hh" /* own include */
#include "ED_node.hh"
#include "ED_mesh.hh"
#include "ED_screen.hh"
#include "ED_uvedit.hh"

#include "UI_view2d.hh"

#include "WM_api.hh"
#include "WM_types.hh"

namespace blender {

Image *ED_space_image(const SpaceImage *sima)
{
  return BKE_image_space_image_get(sima);
}

void ED_space_image_set(Main *bmain, SpaceImage *sima, Image *ima, bool automatic)
{
  /* Automatically pin image when manually assigned, otherwise it follows object. */
  if (!automatic && sima->image != ima && sima->mode == SI_MODE_UV) {
    sima->pin = true;
  }

  Image *ima_prev = ED_space_image(sima);

  if (ima && ELEM(ima->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
    /* Assigning a render result or viewer image, switch to Render Viewer and owner scene. */
    if (Scene *scene = BKE_image_owner_scene(ima)) {
      sima->iuser_scene = scene;
    }
    ED_space_image_render_viewer_set(sima, true);
    if (ima->type == IMA_TYPE_COMPOSITE) {
      sima->iuser.render_stage = IMA_RENDER_STAGE_COMPOSITOR;
      sima->render_display_compositor = SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER;
    }
    else if (BKE_image_space_shows_viewer(sima)) {
      sima->render_display_compositor = SI_RENDER_DISPLAY_COMPOSITOR_OUTPUT;
    }
  }
  else {
    /* Assigning a regular image, switch back to Image Editor. */
    ED_space_image_render_viewer_set(sima, false);
    sima->image = ima;
  }

  ima = ED_space_image(sima);
  const bool image_changed = ima_prev != ima;

  if (ima == nullptr ||
      ELEM(ima->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE, IMA_TYPE_TEXTURE_VIEWER))
  {
    if (sima->mode == SI_MODE_PAINT) {
      sima->mode = SI_MODE_VIEW;
    }
  }

  if (ima) {
    BKE_image_signal(bmain, ima, &sima->iuser, IMA_SIGNAL_USER_NEW_IMAGE);

    /* The stored frame belongs to the previous image. */
    if (image_changed) {
      sima->iuser.flag |= IMA_NEED_FRAME_RECALC;
    }
  }

  id_us_ensure_real(id_cast<ID *>(sima->image));

  if (ima) {
    sima->xof = ima->runtime->view_offset[0];
    sima->yof = ima->runtime->view_offset[1];
    sima->zoom = ima->runtime->view_zoom;
  }

  WM_main_add_notifier(NC_SPACE | ND_SPACE_IMAGE, nullptr);
}

void ED_space_image_render_viewer_set(SpaceImage *sima, const bool render_viewer)
{
  if (bool(sima->flag & SI_RENDER_VIEWER) == render_viewer) {
    return;
  }

  if (render_viewer) {
    /* The UV Editor restores the Image Editor mode itself. */
    if (sima->mode != SI_MODE_UV) {
      sima->mode_prev = sima->mode;
    }
    /* Paint mode is not supported in the Render Viewer. */
    sima->flag |= SI_RENDER_VIEWER;
    if (sima->mode != SI_MODE_MASK) {
      sima->mode = SI_MODE_VIEW;
    }

    /* Run the compositor when the viewer becomes visible, it's not computed while hidden. */
    if (sima->iuser.render_stage == IMA_RENDER_STAGE_COMPOSITOR &&
        sima->render_display_compositor == SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER &&
        sima->iuser_scene)
    {
      DEG_id_tag_update(&sima->iuser_scene->id, ID_RECALC_COMPOSITOR);
    }
  }
  else {
    sima->flag &= ~SI_RENDER_VIEWER;
    sima->mode = sima->mode_prev;
  }
}

void ED_space_image_viewer_activate(Main *bmain, Scene &scene)
{
  wmWindowManager *wm = bmain->wm.first();
  if (wm == nullptr) {
    return;
  }

  for (wmWindow &win : wm->windows) {
    /* The compositor is only computed for the window scene. */
    if (WM_window_get_active_scene(&win) != &scene) {
      continue;
    }
    /* Keep the render window showing the render result. */
    if (WM_window_is_temp_screen(&win)) {
      continue;
    }

    /* Show the active viewer in one Render Viewer, if none shows it yet. */
    const bScreen *screen = WM_window_get_active_screen(&win);
    SpaceImage *sima_without_viewer = nullptr;
    bool found_sima_with_viewer = false;
    for (ScrArea &area : screen->areabase) {
      SpaceLink *sl = area.spacedata.first();
      if (sl == nullptr || sl->spacetype != SPACE_IMAGE) {
        continue;
      }
      SpaceImage *sima = reinterpret_cast<SpaceImage *>(sl);
      if ((sima->flag & SI_RENDER_VIEWER) == 0) {
        continue;
      }
      if (sima->iuser.render_stage == IMA_RENDER_STAGE_COMPOSITOR &&
          sima->render_display_compositor == SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER)
      {
        found_sima_with_viewer = true;
      }
      else {
        sima_without_viewer = sima;
      }
    }

    if (found_sima_with_viewer || sima_without_viewer == nullptr) {
      continue;
    }

    sima_without_viewer->iuser.render_stage = IMA_RENDER_STAGE_COMPOSITOR;
    sima_without_viewer->render_display_compositor = SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER;
    sima_without_viewer->iuser_scene = &scene;

    /* Run the compositor, the viewer is not computed while hidden. */
    DEG_id_tag_update(&scene.id, ID_RECALC_COMPOSITOR);
    WM_main_add_notifier(NC_SPACE | ND_SPACE_IMAGE, nullptr);
  }
}

void ED_space_image_sync(Main *bmain, Image *image, bool ignore_render_viewer)
{
  wmWindowManager *wm = bmain->wm.first();
  for (wmWindow &win : wm->windows) {
    const bScreen *screen = WM_window_get_active_screen(&win);
    for (ScrArea &area : screen->areabase) {
      for (SpaceLink &sl : area.spacedata) {
        if (sl.spacetype != SPACE_IMAGE) {
          continue;
        }
        SpaceImage *sima = reinterpret_cast<SpaceImage *>(&sl);
        if (sima->pin) {
          continue;
        }
        if (ignore_render_viewer &&
            ((sima->flag & SI_RENDER_VIEWER) ||
             (sima->image && ELEM(sima->image->type,
                                  IMA_TYPE_R_RESULT,
                                  IMA_TYPE_COMPOSITE,
                                  IMA_TYPE_TEXTURE_VIEWER))))
        {
          continue;
        }
        ED_space_image_set(bmain, sima, image, true);
      }
    }
  }
}

static std::optional<int> mesh_active_face_material_index_get(const Mesh &mesh)
{
  if (const BMesh *bm = BKE_editmesh_bmesh_get(&mesh)) {
    const BMFace *efa = BM_mesh_active_face_get(const_cast<BMesh *>(bm), true, false);
    if (efa == nullptr) {
      return std::nullopt;
    }
    return efa->mat_nr;
  }

  const std::optional<int> face = bke::mesh_active_face_get(mesh, true, false);
  if (!face) {
    return std::nullopt;
  }
  const VArray<int> material_indices = *mesh.attributes().lookup_or_default<int>(
      "material_index", bke::AttrDomain::Face, 0);
  return material_indices[*face];
}

void ED_space_image_auto_set(const bContext *C, SpaceImage *sima)
{
  if (sima->mode != SI_MODE_UV || sima->pin) {
    return;
  }

  /* Track image assigned to active face in edit mode. */
  Object *ob = CTX_data_active_object(C);
  if (!(ob && (ob->mode & OB_MODE_EDIT) && ED_space_image_show_uvedit(sima, ob))) {
    return;
  }

  const std::optional<int> mat_nr = mesh_active_face_material_index_get(
      *id_cast<Mesh *>(ob->data));
  if (!mat_nr) {
    return;
  }

  Image *ima = nullptr;
  ED_object_get_active_image(ob, *mat_nr + 1, &ima, nullptr, nullptr, nullptr);

  if (ima != sima->image) {
    sima->image = ima;

    if (sima->image) {
      Main *bmain = CTX_data_main(C);
      BKE_image_signal(bmain, sima->image, &sima->iuser, IMA_SIGNAL_USER_NEW_IMAGE);
      sima->iuser.flag |= IMA_NEED_FRAME_RECALC;
      WM_main_add_notifier(NC_SPACE | ND_SPACE_IMAGE, sima);
    }
  }
}

Mask *ED_space_image_get_mask(const SpaceImage *sima)
{
  return sima->mask_info.mask;
}

void ED_space_image_set_mask(bContext *C, SpaceImage *sima, Mask *mask)
{
  sima->mask_info.mask = mask;

  /* weak, but same as image/space */
  id_us_ensure_real(id_cast<ID *>(sima->mask_info.mask));

  if (C) {
    WM_event_add_notifier(C, NC_MASK | NA_SELECTED, mask);
  }
}

ImBuf *ED_space_image_acquire_buffer(SpaceImage *sima,
                                     void **r_lock,
                                     int tile,
                                     const bool ensure_host_buffer)
{
  ImBuf *ibuf;
  Image *image = (sima) ? ED_space_image(sima) : nullptr;

  if (image) {
#if 0
    if (image->type == IMA_TYPE_R_RESULT && BIF_show_render_spare()) {
      return BIF_render_spare_imbuf();
    }
    else
#endif
    {
      sima->iuser.tile = tile;
      if (ensure_host_buffer) {
        ibuf = BKE_image_acquire_ibuf(image, &sima->iuser, r_lock);
      }
      else {
        ibuf = BKE_image_acquire_ibuf_gpu(image, &sima->iuser, r_lock);
      }
      sima->iuser.tile = 0;
    }

    if (ibuf) {
      if (image->type == IMA_TYPE_R_RESULT && ibuf->x != 0 && ibuf->y != 0) {
        /* Render result might be lazily allocated. Return ibuf without buffers to indicate that
         * there is image buffer but it has no data yet. */
        return ibuf;
      }

      if (ibuf->byte_data() || ibuf->float_data() || ibuf->gpu.texture) {
        return ibuf;
      }
      BKE_image_release_ibuf(image, ibuf, *r_lock);
      *r_lock = nullptr;
    }
  }
  else {
    *r_lock = nullptr;
  }

  return nullptr;
}

void ED_space_image_release_buffer(SpaceImage *sima, ImBuf *ibuf, void *lock)
{
  Image *image = (sima) ? ED_space_image(sima) : nullptr;
  if (image) {
    BKE_image_release_ibuf(image, ibuf, lock);
  }
}

int ED_space_image_get_display_channel_mask(ImBuf *ibuf)
{
  int result = (SI_USE_ALPHA | SI_SHOW_ALPHA | SI_SHOW_ZBUF | SI_SHOW_R | SI_SHOW_G | SI_SHOW_B);
  if (!ibuf) {
    return result;
  }

  const bool color = ibuf->channels >= 3;
  const bool alpha = ibuf->channels == 4;
  const bool zbuf = ibuf->channels == 1;

  if (!alpha) {
    result &= ~(SI_USE_ALPHA | SI_SHOW_ALPHA);
  }
  if (!zbuf) {
    result &= ~SI_SHOW_ZBUF;
  }
  if (!color) {
    result &= ~(SI_SHOW_R | SI_SHOW_G | SI_SHOW_B);
  }
  return result;
}

bool ED_space_image_has_buffer(SpaceImage *sima)
{
  ImBuf *ibuf;
  void *lock;
  bool has_buffer;

  ibuf = ED_space_image_acquire_buffer(sima, &lock, 0, false);
  has_buffer = (ibuf != nullptr);
  ED_space_image_release_buffer(sima, ibuf, lock);

  return has_buffer;
}

static bNode *texture_viewer_find_node(bNodeTree &ntree,
                                       const int identifier,
                                       const int16_t type_legacy)
{
  if (identifier <= 0) {
    return nullptr;
  }
  for (bNode &node : ntree.nodes) {
    if (node.identifier == identifier && node.type_legacy == type_legacy) {
      return &node;
    }
  }
  return nullptr;
}

static Tex *texture_viewer_scan_screen(bScreen *screen, const int wanted_uid)
{
  if (screen == nullptr) {
    return nullptr;
  }
  Tex *first = nullptr;
  for (ScrArea &area : screen->areabase) {
    if (area.spacetype != SPACE_NODE) {
      continue;
    }
    SpaceNode *snode = area.spacedata.first_as<SpaceNode>();
    if (snode == nullptr) {
      continue;
    }
    Tex *tex = ed::space_node::texture_from_space_node(*snode, snode->edittree);
    if (!tex && ED_node_is_texture(snode) && snode->texfrom == SNODE_TEX_WORLD) {
      /* The editor path may not be initialized on the first draw. */
      tex = snode->selected_texture;
    }
    if (tex == nullptr) {
      continue;
    }
    if (wanted_uid != 0 && int(tex->id.session_uid) == wanted_uid) {
      return tex;
    }
    if (first == nullptr) {
      first = tex;
    }
  }
  return first;
}

static Tex *texture_viewer_source_get(const bContext *C, const Image *ima)
{
  Main *bmain = CTX_data_main(C);
  if (bmain == nullptr) {
    return nullptr;
  }
  const int wanted_uid = ima != nullptr ? ima->runtime->texture_viewer_source_uid : 0;
  if (Tex *tex = texture_viewer_scan_screen(CTX_wm_screen(C), wanted_uid)) {
    return tex;
  }
  if (wanted_uid != 0) {
    for (Tex &tex : bmain->textures) {
      if (int(tex.id.session_uid) == wanted_uid) {
        return &tex;
      }
    }
  }
  bScreen *current_screen = CTX_wm_screen(C);
  for (bScreen &screen : bmain->screens) {
    if (&screen == current_screen) {
      continue;
    }
    if (Tex *tex = texture_viewer_scan_screen(&screen, wanted_uid)) {
      return tex;
    }
  }
  Tex *fallback = nullptr;
  for (Tex &tex : bmain->textures) {
    if (!tex.use_nodes || tex.nodetree == nullptr) {
      continue;
    }
    if (fallback == nullptr) {
      fallback = &tex;
    }
    if (ntreeTexDefaultOutput(tex.nodetree) != nullptr ||
        ntreeTexFindViewer(tex.nodetree, nullptr) != nullptr)
    {
      return &tex;
    }
  }
  return fallback;
}

static uint64_t texture_viewer_mix(uint64_t hash, const uint64_t value)
{
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

struct ImageViewerJob {
  Main *bmain = nullptr;
  Image *ima = nullptr;
  int image_session_uid = 0;
  int source_uid = 0;
  int target_kind = 0;
  int target_id = 0;
  int width = 0;
  int height = 0;
  int cfra = 1;
  uint64_t key = 0;
  Tex *tex_copy = nullptr;
  Vector<Tex *> snapshot_copies;
  ImBuf *result = nullptr;
};

static Image *texture_viewer_image_lookup(Main *bmain,
                                          const Image *expected,
                                          const int session_uid)
{
  if (bmain == nullptr || expected == nullptr) {
    return nullptr;
  }
  for (Image &image : bmain->images) {
    if (&image == expected && int(image.id.session_uid) == session_uid &&
        image.type == IMA_TYPE_TEXTURE_VIEWER)
    {
      return &image;
    }
  }
  return nullptr;
}

static void image_viewer_job_free(void *customdata)
{
  ImageViewerJob *job = static_cast<ImageViewerJob *>(customdata);
  if (job->result != nullptr) {
    IMB_freeImBuf(job->result);
    job->result = nullptr;
  }
  ntreeTexPreviewSnapshotFree(job->snapshot_copies);
  job->tex_copy = nullptr;
  MEM_delete(job);
}

static void image_viewer_startjob(void *customdata, wmJobWorkerStatus *worker_status)
{
  ImageViewerJob *job = static_cast<ImageViewerJob *>(customdata);
  if (job->tex_copy == nullptr) {
    return;
  }
  /* Coalesce rapid edits before submitting a large, non-cancellable GPU dispatch.
   * Only the worker waits. Inline previews continue to update at interactive size. */
  if (int64_t(job->width) * job->height >= 2048 * 2048) {
    for (int i = 0; i < 8; i++) {
      BLI_time_sleep_ms(10);
      if (worker_status->stop) {
        return;
      }
    }
  }
  ImBuf *ibuf = IMB_allocImBuf(uint(job->width), uint(job->height), ImBufFlags::FloatData);
  if (ibuf == nullptr) {
    return;
  }
  ibuf->color_mode = ImColorMode::RGBA;
  IMB_colormanagement_assign_float_colorspace(
      ibuf, IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_SCENE_LINEAR));
  ibuf->flags |= ImBufFlags::AlphaPremul;

  TexProfilerConsumerScope prof_consumer("Image Editor Preview");
  TexProfilerSession *prof_session = nullptr;
  struct ProfJob {
    TexProfilerSession *session;
    double start_ms;
    bool ok;
    ~ProfJob()
    {
      if (session != nullptr) {
        tex_profiler_job_event(session,
                               "job:ImageEditorPreview",
                               "Image Editor Preview",
                               "Viewer Image",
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
        "Image Editor Preview", job->tex_copy->nodetree ? job->tex_copy->nodetree->id.name : nullptr);
    if (prof_session != nullptr) {
      prof_job.session = prof_session;
      tex_profiler_set_thread_session(prof_session);
      tex_profiler_job_event(
          prof_session, "job:ImageEditorPreview", "Image Editor Preview", "Viewer Image", 0, 0.0);
      tex_profiler_job_event(
          prof_session, "job:ImageEditorPreview", "Image Editor Preview", "Viewer Image", 1, 0.0);
    }
  }

  bNode *viewer = nullptr;
  bNode *output = nullptr;
  bNodeTree *ntree = job->tex_copy->use_nodes ? job->tex_copy->nodetree : nullptr;
  if (ntree != nullptr) {
    if (job->target_kind == 2) {
      viewer = texture_viewer_find_node(*ntree, job->target_id, TEX_NODE_VIEWER);
    }
    else if (job->target_kind == 1) {
      output = texture_viewer_find_node(*ntree, job->target_id, TEX_NODE_OUTPUT);
    }
  }
  const bool ok = ntreeTexPreviewEval(job->tex_copy,
                                      job->width,
                                      job->height,
                                      job->cfra,
                                      ibuf->float_data_for_write(),
                                      viewer,
                                      output,
                                      &worker_status->stop);
  if (!ok) {
    prof_job.ok = false;
    IMB_freeImBuf(ibuf);
    return;
  }
  job->result = ibuf;
}

static void image_viewer_completed(void *customdata)
{
  ImageViewerJob *job = static_cast<ImageViewerJob *>(customdata);
  if (job->result == nullptr) {
    return;
  }
  Image *ima = texture_viewer_image_lookup(job->bmain, job->ima, job->image_session_uid);
  if (ima == nullptr || ima->runtime->texture_viewer_pending_key != job->key) {
    return;
  }
  BKE_image_texture_viewer_set_ibuf(ima, job->result, job->source_uid, job->key);
  IMB_freeImBuf(job->result);
  job->result = nullptr;
}

static void image_viewer_canceled(void *customdata)
{
  ImageViewerJob *job = static_cast<ImageViewerJob *>(customdata);
  if (job->result != nullptr) {
    IMB_freeImBuf(job->result);
    job->result = nullptr;
  }
  Image *ima = texture_viewer_image_lookup(job->bmain, job->ima, job->image_session_uid);
  if (ima != nullptr && ima->runtime->texture_viewer_pending_key == job->key) {
    ima->runtime->texture_viewer_pending_key = 0;
  }
}

static void texture_viewer_schedule_job(const bContext *C,
                                        Image *ima,
                                        Tex *tex,
                                        const int source_uid,
                                        const int width,
                                        const int height,
                                        const int cfra,
                                        const int target_kind,
                                        const int target_id,
                                        const uint64_t key)
{
  Main *bmain = CTX_data_main(C);
  wmWindowManager *wm = CTX_wm_manager(C);
  if (bmain == nullptr || wm == nullptr || tex == nullptr || ima == nullptr) {
    ima->runtime->texture_viewer_pending_key = 0;
    return;
  }
  Vector<Tex *> snapshot_copies;
  Tex *tex_copy = ntreeTexPreviewSnapshot(tex, snapshot_copies);
  if (tex_copy == nullptr) {
    ima->runtime->texture_viewer_pending_key = 0;
    return;
  }
  tex_gpu_ensure_context();
  ImageViewerJob *job = MEM_new<ImageViewerJob>(__func__);
  job->bmain = bmain;
  job->ima = ima;
  job->image_session_uid = int(ima->id.session_uid);
  job->source_uid = source_uid;
  job->target_kind = target_kind;
  job->target_id = target_id;
  job->width = width;
  job->height = height;
  job->cfra = cfra;
  job->key = key;
  job->tex_copy = tex_copy;
  job->snapshot_copies = std::move(snapshot_copies);
  ima->runtime->texture_viewer_pending_key = key;
  wmJob *wm_job = WM_jobs_get(wm,
                              CTX_wm_window(C),
                              ima,
                              "Evaluating texture viewer",
                              WM_JOB_BACKGROUND,
                              WM_JOB_TYPE_TEXTURE_VIEWER);
  WM_jobs_customdata_set(wm_job, job, image_viewer_job_free);
  WM_jobs_timer(wm_job, 0.1, 0, NC_IMAGE | ND_TEXTURE_VIEWER_PREVIEW);
  WM_jobs_callbacks_ex(wm_job,
                       image_viewer_startjob,
                       nullptr,
                       nullptr,
                       nullptr,
                       image_viewer_completed,
                       image_viewer_canceled);
  WM_jobs_start(wm, wm_job);
}

void ED_space_image_texture_viewer_update(const bContext *C, SpaceImage *sima)
{
  Image *ima = sima ? sima->image : nullptr;
  if (ima == nullptr || ima->type != IMA_TYPE_TEXTURE_VIEWER) {
    return;
  }
  Tex *tex = texture_viewer_source_get(C, ima);
  if (tex == nullptr) {
    return;
  }
  bke::ImageRuntime &rt = *ima->runtime;
  const int source_uid = int(tex->id.session_uid);
  if (rt.texture_viewer_source_uid != source_uid) {
    rt.texture_viewer_source_uid = source_uid;
    rt.texture_viewer_target_kind = 0;
    rt.texture_viewer_target_id = 0;
    rt.texture_viewer_reference_output_id = 0;
    rt.texture_viewer_pending_key = 0;
    rt.texture_viewer_dirty = true;
  }

  bNodeTree *ntree = tex->use_nodes ? tex->nodetree : nullptr;
  const bNode *active = ntree != nullptr ? bke::node_get_active(*ntree) : nullptr;
  bNode *reference_output = nullptr;
  if (ntree != nullptr) {
    if (active != nullptr && active->type_legacy == TEX_NODE_OUTPUT) {
      reference_output = const_cast<bNode *>(active);
      rt.texture_viewer_reference_output_id = active->identifier;
    }
    else {
      if (rt.texture_viewer_reference_output_id > 0) {
        reference_output = texture_viewer_find_node(
            *ntree, rt.texture_viewer_reference_output_id, TEX_NODE_OUTPUT);
      }
      if (reference_output == nullptr) {
        reference_output = const_cast<bNode *>(ntreeTexDefaultOutput(ntree));
        rt.texture_viewer_reference_output_id = reference_output != nullptr ?
                                                    reference_output->identifier :
                                                    0;
      }
    }
  }

  bNode *target = nullptr;
  int target_kind = 0;
  if (ntree != nullptr) {
    if (active != nullptr && active->type_legacy == TEX_NODE_VIEWER) {
      target = const_cast<bNode *>(active);
      target_kind = 2;
    }
    else if (active != nullptr && active->type_legacy == TEX_NODE_OUTPUT) {
      target = const_cast<bNode *>(active);
      target_kind = 1;
    }
    else {
      if (rt.texture_viewer_target_kind == 1 || rt.texture_viewer_target_kind == 2) {
        target = texture_viewer_find_node(*ntree,
                                          rt.texture_viewer_target_id,
                                          rt.texture_viewer_target_kind == 1 ?
                                              TEX_NODE_OUTPUT :
                                              TEX_NODE_VIEWER);
        if (target != nullptr) {
          target_kind = rt.texture_viewer_target_kind;
        }
      }
      if (target == nullptr) {
        if (reference_output != nullptr) {
          target = reference_output;
          target_kind = 1;
        }
        else if (bNode *viewer = const_cast<bNode *>(ntreeTexFindViewer(ntree, nullptr))) {
          target = viewer;
          target_kind = 2;
        }
      }
    }
  }
  rt.texture_viewer_target_kind = target != nullptr ? target_kind : 0;
  rt.texture_viewer_target_id = target != nullptr ? target->identifier : 0;

  /* Resolve the display transform of the value being shown from its semantics and from the display
   * preference of this editor. This is the single place where the Texture Viewer decides how the
   * value is presented; the draw paths only apply the stored transform. */
  {
    const TexOutputSemantic semantic = (ntree != nullptr && target != nullptr) ?
                                           tex_output_semantic_get(ntree, target) :
                                           TEX_OUTPUT_SEMANTIC_DATA;
    const TexViewerTransform transform = tex_viewer_transform_resolve(sima->tex_viewer_display,
                                                                     semantic);
    if (rt.texture_viewer_transform != int(transform)) {
      rt.texture_viewer_transform = int(transform);
    }
  }

  int width = 512, height = 512;
  ntreeTexViewerResolution(target_kind == 2 ? target : nullptr, reference_output, width, height);
  const Scene *scene = CTX_data_scene(C);
  const int cfra = scene != nullptr ? scene->r.cfra : 1;

  uint64_t key = 0;
  key = texture_viewer_mix(key, uint64_t(source_uid));
  key = texture_viewer_mix(key, uint64_t(tex->use_nodes ? 1 : 0));
  if (ntree != nullptr) {
    key = texture_viewer_mix(key, ntreeTexBranchState(ntree, target ? target->identifier : 0, true));
  }
  key = texture_viewer_mix(key, uint64_t(cfra));
  key = texture_viewer_mix(key, uint64_t(width));
  key = texture_viewer_mix(key, uint64_t(height));
  key = texture_viewer_mix(key, uint64_t(rt.texture_viewer_target_kind));
  key = texture_viewer_mix(key, uint64_t(rt.texture_viewer_target_id));
  key = texture_viewer_mix(key, uint64_t(tex->flag & TEX_PRV_ALPHA));

  if (rt.texture_viewer_has_buffer && rt.texture_viewer_request_key == key &&
      rt.texture_viewer_width == width && rt.texture_viewer_height == height &&
      rt.texture_viewer_source_uid == source_uid)
  {
    /* Returning to the displayed value supersedes any outstanding different result and stops
     * its evaluation instead of letting obsolete work run to completion in the background. */
    if (rt.texture_viewer_pending_key != 0) {
      WM_jobs_stop_type(CTX_wm_manager(C), ima, WM_JOB_TYPE_TEXTURE_VIEWER);
    }
    rt.texture_viewer_pending_key = 0;
    rt.texture_viewer_dirty = false;
    return;
  }
  if (rt.texture_viewer_pending_key == key) {
    return;
  }

  if (!rt.texture_viewer_has_buffer) {
    /* Avoid drawing an uninitialized 0x0 viewer buffer while the first background job runs. */
    int placeholder_width = width;
    int placeholder_height = height;
    const int max_side = std::max(placeholder_width, placeholder_height);
    if (max_side > 512) {
      placeholder_width = std::max(1, (placeholder_width * 512) / max_side);
      placeholder_height = std::max(1, (placeholder_height * 512) / max_side);
    }
    if (ImBuf *placeholder = IMB_allocImBuf(
            uint(placeholder_width), uint(placeholder_height), ImBufFlags::FloatData))
    {
      placeholder->color_mode = ImColorMode::RGBA;
      IMB_colormanagement_assign_float_colorspace(
          placeholder,
          IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_SCENE_LINEAR));
      placeholder->flags |= ImBufFlags::AlphaPremul;
      float *pixels = placeholder->float_data_for_write();
      if (pixels != nullptr) {
        const size_t count = size_t(placeholder_width) * size_t(placeholder_height);
        for (size_t i = 0; i < count; i++) {
          pixels[i * 4 + 0] = 0.0f;
          pixels[i * 4 + 1] = 0.0f;
          pixels[i * 4 + 2] = 0.0f;
          pixels[i * 4 + 3] = 1.0f;
        }
      }
      BKE_image_texture_viewer_set_ibuf(ima, placeholder, source_uid, 0);
      IMB_freeImBuf(placeholder);
    }
  }

  texture_viewer_schedule_job(C,
                              ima,
                              tex,
                              source_uid,
                              width,
                              height,
                              cfra,
                              rt.texture_viewer_target_kind,
                              rt.texture_viewer_target_id,
                              key);
}

void ED_space_image_get_size(SpaceImage *sima, int *r_width, int *r_height)
{
  const Image *image = ED_space_image(sima);
  const Scene *scene = (image) ? BKE_image_owner_scene(image) : nullptr;
  ImBuf *ibuf;
  void *lock;

  /* TODO(lukas): Support tiled images with different sizes */
  ibuf = ED_space_image_acquire_buffer(sima, &lock, 0, false);

  if (ibuf && ibuf->x > 0 && ibuf->y > 0) {
    *r_width = ibuf->x;
    *r_height = ibuf->y;
  }
  else if (image && image->type == IMA_TYPE_R_RESULT && scene) {
    /* not very important, just nice */
    BKE_render_resolution(&scene->r, true, r_width, r_height);
  }
  /* I know a bit weak... but preview uses not actual image size */
  // XXX else if (image_preview_active(sima, r_width, r_height));
  else {
    *r_width = IMG_SIZE_FALLBACK;
    *r_height = IMG_SIZE_FALLBACK;
  }

  ED_space_image_release_buffer(sima, ibuf, lock);
}

void ED_space_image_get_size_fl(SpaceImage *sima, float r_size[2])
{
  int size_i[2];
  ED_space_image_get_size(sima, &size_i[0], &size_i[1]);
  r_size[0] = size_i[0];
  r_size[1] = size_i[1];
}

void ED_space_image_get_aspect(SpaceImage *sima, float *r_aspx, float *r_aspy)
{
  Image *ima = ED_space_image(sima);
  if ((ima == nullptr) || (ima->aspx == 0.0f || ima->aspy == 0.0f)) {
    *r_aspx = *r_aspy = 1.0;
  }
  else {
    BKE_image_get_aspect(ima, r_aspx, r_aspy);
  }
}

void ED_space_image_get_zoom(SpaceImage *sima,
                             const ARegion *region,
                             float *r_zoomx,
                             float *r_zoomy)
{
  int width, height;

  ED_space_image_get_size(sima, &width, &height);

  *r_zoomx = float(BLI_rcti_size_x(&region->winrct) + 1) /
             float(BLI_rctf_size_x(&region->v2d.cur) * width);
  *r_zoomy = float(BLI_rcti_size_y(&region->winrct) + 1) /
             float(BLI_rctf_size_y(&region->v2d.cur) * height);
}

void ED_space_image_get_uv_aspect(SpaceImage *sima, float *r_aspx, float *r_aspy)
{
  int w, h;

  ED_space_image_get_aspect(sima, r_aspx, r_aspy);
  ED_space_image_get_size(sima, &w, &h);

  *r_aspx *= float(w);
  *r_aspy *= float(h);

  if (*r_aspx < *r_aspy) {
    *r_aspy = *r_aspy / *r_aspx;
    *r_aspx = 1.0f;
  }
  else {
    *r_aspx = *r_aspx / *r_aspy;
    *r_aspy = 1.0f;
  }
}

void ED_image_get_uv_aspect(Image *ima, ImageUser *iuser, float *r_aspx, float *r_aspy)
{
  if (ima) {
    int w, h;

    BKE_image_get_aspect(ima, r_aspx, r_aspy);
    BKE_image_get_size(ima, iuser, &w, &h);

    *r_aspx *= float(w);
    *r_aspy *= float(h);
  }
  else {
    *r_aspx = 1.0f;
    *r_aspy = 1.0f;
  }
}

void ED_image_mouse_pos(SpaceImage *sima, const ARegion *region, const int mval[2], float co[2])
{
  int sx, sy, width, height;
  float zoomx, zoomy;

  ED_space_image_get_zoom(sima, region, &zoomx, &zoomy);
  ED_space_image_get_size(sima, &width, &height);

  ui::view2d_view_to_region(&region->v2d, 0.0f, 0.0f, &sx, &sy);

  co[0] = ((mval[0] - sx) / zoomx) / width;
  co[1] = ((mval[1] - sy) / zoomy) / height;
}

void ED_image_view_center_to_point(SpaceImage *sima, float x, float y)
{
  int width, height;
  float aspx, aspy;

  ED_space_image_get_size(sima, &width, &height);
  ED_space_image_get_aspect(sima, &aspx, &aspy);

  sima->xof = (x - 0.5f) * width * aspx;
  sima->yof = (y - 0.5f) * height * aspy;
}

void ED_image_point_pos(
    SpaceImage *sima, const ARegion *region, float x, float y, float *r_x, float *r_y)
{
  int sx, sy, width, height;
  float zoomx, zoomy;

  ED_space_image_get_zoom(sima, region, &zoomx, &zoomy);
  ED_space_image_get_size(sima, &width, &height);

  ui::view2d_view_to_region(&region->v2d, 0.0f, 0.0f, &sx, &sy);

  *r_x = ((x - sx) / zoomx) / width;
  *r_y = ((y - sy) / zoomy) / height;
}

void ED_image_point_pos__reverse(SpaceImage *sima,
                                 const ARegion *region,
                                 const float co[2],
                                 float r_co[2])
{
  float zoomx, zoomy;
  int width, height;
  int sx, sy;

  ui::view2d_view_to_region(&region->v2d, 0.0f, 0.0f, &sx, &sy);
  ED_space_image_get_size(sima, &width, &height);
  ED_space_image_get_zoom(sima, region, &zoomx, &zoomy);

  r_co[0] = (co[0] * width * zoomx) + float(sx);
  r_co[1] = (co[1] * height * zoomy) + float(sy);
}

bool ED_image_slot_cycle(Scene *scene, const int direction)
{
  BLI_assert(ELEM(direction, -1, 1));

  /* Cycle through render slots with a result. */
  const int cur = BKE_render_slot_active_index(scene);
  const int num_slots = BKE_render_slots_num(scene);
  for (int i = 1; i < num_slots; i++) {
    const int slot = (cur + direction * i + num_slots) % num_slots;
    if (BKE_render_slot_has_result(scene, slot)) {
      BKE_render_slot_set_active(scene, slot);
      return true;
    }
  }
  return false;
}

void ED_space_image_scopes_update(const bContext *C,
                                  SpaceImage *sima,
                                  ImBuf *ibuf,
                                  bool use_view_settings)
{
  Scene *scene = CTX_data_scene(C);
  Object *ob = CTX_data_active_object(C);

  /* scope update can be expensive, don't update during paint modes */
  if (sima->mode == SI_MODE_PAINT) {
    return;
  }
  if (ob && ((ob->mode & (OB_MODE_TEXTURE_PAINT | OB_MODE_EDIT)) != 0)) {
    return;
  }

  /* We also don't update scopes of render result during render. */
  if (G.is_rendering) {
    const Image *image = ED_space_image(sima);
    if (image != nullptr &&
        ELEM(image->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE, IMA_TYPE_TEXTURE_VIEWER))
    {
      return;
    }
  }

  BKE_scopes_update(&sima->scopes,
                    ibuf,
                    use_view_settings ? &scene->view_settings : nullptr,
                    &scene->display_settings);
}

bool ED_space_image_show_paint(const SpaceImage *sima)
{
  if (sima->flag & SI_RENDER_VIEWER) {
    return false;
  }

  return (sima->mode == SI_MODE_PAINT);
}

bool ED_space_image_show_mask(const SpaceImage *sima)
{
  return (sima->mode == SI_MODE_MASK);
}

bool ED_space_image_show_uvedit(const SpaceImage *sima, Object *obedit)
{
  if (sima) {
    if (sima->flag & SI_RENDER_VIEWER) {
      return false;
    }
    if (sima->mode != SI_MODE_UV) {
      return false;
    }
  }

  if (obedit && obedit->type == OB_MESH) {
    return EDBM_uv_check(id_cast<const Mesh *>(obedit->data));
  }

  return false;
}

bool ED_space_image_check_show_maskedit(SpaceImage *sima, Object *obedit)
{
  /* check editmode - this is reserved for UV editing */
  if (obedit && ED_space_image_show_uvedit(sima, obedit)) {
    return false;
  }

  return (sima->mode == SI_MODE_MASK);
}

bool ED_space_image_maskedit_poll(bContext *C)
{
  SpaceImage *sima = CTX_wm_space_image(C);

  if (sima) {
    const Main *bmain = CTX_data_main(C);
    Scene *scene = CTX_data_scene(C);
    ViewLayer *view_layer = CTX_data_view_layer(C);
    BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
    Object *obedit = BKE_view_layer_edit_object_get(view_layer);
    return ED_space_image_check_show_maskedit(sima, obedit);
  }

  return false;
}

bool ED_space_image_maskedit_visible_splines_poll(bContext *C)
{
  if (!ED_space_image_maskedit_poll(C)) {
    return false;
  }

  const SpaceImage *space_image = CTX_wm_space_image(C);
  return space_image->mask_info.draw_flag & MASK_DRAWFLAG_SPLINE;
}

bool ED_space_image_paint_curve(const bContext *C)
{
  SpaceImage *sima = CTX_wm_space_image(C);

  if (sima && sima->mode == SI_MODE_PAINT) {
    Brush *br = BKE_paint_brush(&CTX_data_tool_settings(C)->imapaint.paint);

    if (br && (br->stroke_method == BRUSH_STROKE_CURVE)) {
      return true;
    }
  }

  return false;
}

bool ED_space_image_maskedit_mask_poll(bContext *C)
{
  if (ED_space_image_maskedit_poll(C)) {
    SpaceImage *sima = CTX_wm_space_image(C);
    return sima->mask_info.mask != nullptr;
  }

  return false;
}

bool ED_space_image_maskedit_mask_visible_splines_poll(bContext *C)
{
  if (!ED_space_image_maskedit_mask_poll(C)) {
    return false;
  }

  const SpaceImage *space_image = CTX_wm_space_image(C);
  return space_image->mask_info.draw_flag & MASK_DRAWFLAG_SPLINE;
}

bool ED_space_image_cursor_poll(bContext *C)
{
  return ED_operator_uvedit_space_image(C) || ED_space_image_maskedit_poll(C) ||
         ED_space_image_paint_curve(C);
}

bool ED_space_image_region_cursor_poll(bContext *C)
{
  const ARegion *region = CTX_wm_region(C);
  if (!(region && region->regiontype == RGN_TYPE_WINDOW)) {
    return false;
  }
  return ED_space_image_cursor_poll(C);
}

}  // namespace blender
