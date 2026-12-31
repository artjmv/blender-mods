/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 *
 * Texture Node Editor performance profiler sidebar panel and operators.
 */

#include <cstring>

#include "BKE_context.hh"
#include "BKE_main.hh"
#include "BKE_report.hh"
#include "BKE_screen.hh"

#include "BLI_fileops.hh"
#include "BLI_listbase.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"

#include "BLT_translation.hh"

#include "DNA_screen_types.h"
#include "DNA_space_types.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_intern.hh" /* own include */

#include "../../nodes/texture/node_texture_profiler.hh"

#include <fmt/format.h>

namespace blender::ed::space_node {

static bool texture_profiler_panel_poll(const bContext *C, PanelType * /*pt*/)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  return snode != nullptr && snode->edittree != nullptr && snode->edittree->type == NTREE_TEXTURE;
}

static bool texture_profiler_operator_poll(bContext *C)
{
  return texture_profiler_panel_poll(C, nullptr);
}

static const char *profiler_backend_label(int backend)
{
  switch (backend) {
    case TEX_PROF_BACKEND_GPU:
      return "GPU";
    case TEX_PROF_BACKEND_CPU:
      return "CPU";
    case TEX_PROF_BACKEND_CPU_FALLBACK:
      return "CPU fallback";
    case TEX_PROF_BACKEND_MIXED:
      return "GPU+CPU";
    default:
      return "Unknown";
  }
}

static const char *profiler_node_backend_label(const TexProfilerNodeRow &node)
{
  /* Consumer job rows track session jobs, not shader evaluation; they have no backend. */
  if (STRPREFIX(node.key, "job:")) {
    return "Job";
  }
  return profiler_backend_label(node.backend);
}

static const char *profiler_status_label(int status)
{
  switch (status) {
    case TEX_PROF_STATUS_PENDING:
      return "Pending";
    case TEX_PROF_STATUS_RUNNING:
      return "Running";
    case TEX_PROF_STATUS_COMPLETED:
      return "Completed";
    case TEX_PROF_STATUS_CANCELLED:
      return "Cancelled";
    case TEX_PROF_STATUS_ERROR:
      return "Error";
    default:
      return "Unknown";
  }
}

static void texture_profiler_panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  const bool enabled = tex_profiler_is_enabled();
  const bool paused = tex_profiler_is_paused();
  const bool detailed = tex_profiler_is_detailed();

  {
    ui::Layout &row = layout.row(true);
    row.label(enabled ? (paused ? "Paused" : "Capturing") : "Off", ICON_PLAY);
  }
  {
    ui::Layout &row = layout.row(true);
    row.op("node.texture_profiler_capture", enabled ? "Stop" : "Capture", ICON_REC);
    row.op(paused ? "node.texture_profiler_pause" : "node.texture_profiler_pause",
           paused ? "Resume" : "Pause",
           ICON_PAUSE);
    row.op("node.texture_profiler_detailed", detailed ? "Detailed: On" : "Detailed: Off", ICON_PREFERENCES);
  }
  {
    ui::Layout &row = layout.row(true);
    row.op("node.texture_profiler_reset", "Reset", ICON_LOOP_BACK);
  }
  if (SpaceNode *snode = CTX_wm_space_node(C)) {
    PointerRNA snode_ptr = RNA_pointer_create_discrete(snode->id, RNA_SpaceNodeEditor, snode);
    layout.prop(&snode_ptr,
                "texture_profiler_prefix",
                UI_ITEM_NONE,
                IFACE_("Export Prefix"),
                ICON_NONE);
  }
  layout.separator();

  TexProfilerSnapshot snap = {};
  tex_profiler_snapshot(&snap);

  if (!snap.has_session) {
    layout.label("No evaluation captured yet.", ICON_INFO);
    layout.label("Enable Capture and evaluate a texture.", ICON_INFO);
    layout.separator();
    {
      ui::Layout &row = layout.row(true);
      row.op("node.texture_profiler_export_json", "Export JSON", ICON_EXPORT);
      row.op("node.texture_profiler_export_csv", "Export CSV", ICON_EXPORT);
    }
    tex_profiler_snapshot_free(&snap);
    return;
  }

  const TexProfilerSessionRow &sel = snap.selected;
  layout.label(fmt::format("Session {} · {}", sel.generation, sel.consumer), ICON_TIME);
  if (sel.tree[0] != '\0') {
    layout.label(fmt::format("Tree: {}", sel.tree), ICON_NONE);
  }
  layout.label(fmt::format("Total {:.2f} ms · GPU {:.2f} ms · CPU {:.2f} ms · Overhead {:.2f} ms",
                           sel.total_ms,
                           sel.gpu_ms,
                           sel.cpu_ms,
                           sel.overhead_ms),
               ICON_NONE);
  layout.label(fmt::format("Compile {:.2f} ms · Transfer {:.2f} ms",
                           sel.compile_ms,
                           sel.transfer_ms),
               ICON_NONE);
  layout.label(fmt::format("{} · {} · {} nodes · {} samples",
                           profiler_backend_label(sel.backend),
                           profiler_status_label(sel.status),
                           static_cast<long long>(sel.nodes),
                           static_cast<long long>(sel.samples)),
               ICON_NONE);
  if (snap.running) {
    layout.label(fmt::format("Running: {} active / {} pending jobs",
                             snap.active_jobs,
                             snap.pending_jobs),
                 ICON_NONE);
  }
  else {
    layout.label(fmt::format("Jobs: {} active / {} pending",
                             snap.active_jobs,
                             snap.pending_jobs),
                 ICON_NONE);
  }
  if (sel.note[0] != '\0') {
    layout.label(fmt::format("Note: {}", sel.note), ICON_INFO);
  }

  layout.separator();
  layout.label(fmt::format("Memory {:.2f} MB · Cache {:.0f}%",
                           snap.total_memory_mb,
                           snap.cache_hit_rate * 100.0),
               ICON_NONE);
  layout.label(fmt::format("Lookups {} · hits {} · reuses {} · {:.2f} MB",
                           static_cast<long long>(snap.cache_lookups),
                           static_cast<long long>(snap.cache_hits),
                           static_cast<long long>(snap.cache_reuses),
                           snap.cache_bytes / (1024.0 * 1024.0)),
               ICON_NONE);

  int max_res_x = 0;
  int max_res_y = 0;
  for (int i = 0; i < snap.node_count; i++) {
    if (snap.nodes[i].resolution_x * snap.nodes[i].resolution_y >
        max_res_x * max_res_y)
    {
      max_res_x = snap.nodes[i].resolution_x;
      max_res_y = snap.nodes[i].resolution_y;
    }
  }
  if (max_res_x > 0 && max_res_y > 0) {
    layout.label(fmt::format("Resolution {} x {}", max_res_x, max_res_y), ICON_NONE);
  }

  if (snap.node_count > 0) {
    layout.separator();
    layout.label("Most expensive nodes", ICON_SORT_DESC);
    ui::Layout &col = layout.column(true);
    const int shown = (snap.node_count < 10) ? snap.node_count : 10;
    for (int i = 0; i < shown; i++) {
      const TexProfilerNodeRow &node = snap.nodes[i];
      std::string line = fmt::format(
          "{}. {} — {:.2f} ms{} · self {:.2f} · {} evals · {}",
          i + 1,
          node.name[0] != '\0' ? node.name : node.key,
          node.inclusive_ms,
          node.shared_cost ? " (shared)" : "",
          node.self_ms,
          static_cast<long long>(node.evaluations),
          profiler_node_backend_label(node));
      if (node.cache_hits > 0 || node.cache_misses > 0) {
        line += fmt::format(" · cache {} / {}",
                            static_cast<long long>(node.cache_hits),
                            static_cast<long long>(node.cache_misses));
      }
      if (node.materializations > 0) {
        line += fmt::format(" · mat {}", static_cast<long long>(node.materializations));
      }
      col.label(line, ICON_NONE);
    }
  }

  if (snap.diagnostic_count > 0) {
    layout.separator();
    layout.label("Diagnostics", ICON_STATUS_WARNING);
    ui::Layout &col = layout.column(true);
    for (int i = 0; i < snap.diagnostic_count; i++) {
      col.label(snap.diagnostics[i], ICON_STATUS_WARNING);
    }
  }

  if (snap.history_count > 0) {
    layout.separator();
    layout.label("Recent evaluations", ICON_FILE_REFRESH);
    ui::Layout &col = layout.column(true);
    int shown = snap.history_count;
    if (shown > 8) {
      shown = 8;
    }
    for (int i = snap.history_count - 1; i >= snap.history_count - shown; i--) {
      const TexProfilerSessionRow &row = snap.history[i];
      col.label(fmt::format("#{} {} · {:.2f} ms · {} · {}",
                            row.generation,
                            row.consumer[0] != '\0' ? row.consumer : "unknown",
                            row.total_ms,
                            profiler_backend_label(row.backend),
                            profiler_status_label(row.status)),
                ICON_NONE);
    }
  }

  layout.separator();
  {
    ui::Layout &row = layout.row(true);
    row.op("node.texture_profiler_export_json", "Export JSON", ICON_EXPORT);
    row.op("node.texture_profiler_export_csv", "Export CSV", ICON_EXPORT);
  }

  tex_profiler_snapshot_free(&snap);
}

void node_texture_profiler_panel_register(ARegionType *art)
{
  PanelType *pt = MEM_new_zeroed<PanelType>("NODE_PT_texture_profiler");
  STRNCPY_UTF8(pt->idname, "NODE_PT_texture_profiler");
  STRNCPY_UTF8(pt->label, "Performance");
  STRNCPY_UTF8(pt->category, "Texture");
  STRNCPY_UTF8(pt->translation_context, BLT_I18NCONTEXT_DEFAULT_BPYRNA);
  pt->draw = texture_profiler_panel_draw;
  pt->poll = texture_profiler_panel_poll;
  pt->order = 20;
  BLI_addtail(&art->paneltypes, pt);
}

/* -------------------------------------------------------------------- */
/** \name Operators
 * \{ */

static wmOperatorStatus texture_profiler_capture_exec(bContext *C, wmOperator * /*op*/)
{
  tex_profiler_set_enabled(!tex_profiler_is_enabled());
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_NODE, nullptr);
  return OPERATOR_FINISHED;
}

void NODE_OT_texture_profiler_capture(wmOperatorType *ot)
{
  ot->name = "Capture Texture Performance";
  ot->description = "Enable or disable performance capture for the texture node tree";
  ot->idname = "NODE_OT_texture_profiler_capture";
  ot->exec = texture_profiler_capture_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
}

static wmOperatorStatus texture_profiler_pause_exec(bContext *C, wmOperator * /*op*/)
{
  tex_profiler_set_paused(!tex_profiler_is_paused());
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_NODE, nullptr);
  return OPERATOR_FINISHED;
}

void NODE_OT_texture_profiler_pause(wmOperatorType *ot)
{
  ot->name = "Pause Texture Performance Capture";
  ot->description = "Pause or resume profiling without clearing captured data";
  ot->idname = "NODE_OT_texture_profiler_pause";
  ot->exec = texture_profiler_pause_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
}

static wmOperatorStatus texture_profiler_detailed_exec(bContext *C, wmOperator * /*op*/)
{
  tex_profiler_set_detailed(!tex_profiler_is_detailed());
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_NODE, nullptr);
  return OPERATOR_FINISHED;
}

void NODE_OT_texture_profiler_detailed(wmOperatorType *ot)
{
  ot->name = "Toggle Detailed Texture Profiling";
  ot->description = "Enable or disable detailed per-node profiling";
  ot->idname = "NODE_OT_texture_profiler_detailed";
  ot->exec = texture_profiler_detailed_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
}

static wmOperatorStatus texture_profiler_reset_exec(bContext *C, wmOperator * /*op*/)
{
  tex_profiler_reset();
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_NODE, nullptr);
  return OPERATOR_FINISHED;
}

void NODE_OT_texture_profiler_reset(wmOperatorType *ot)
{
  ot->name = "Reset Texture Performance Data";
  ot->description = "Clear captured texture evaluation history and counters";
  ot->idname = "NODE_OT_texture_profiler_reset";
  ot->exec = texture_profiler_reset_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
}

static void texture_profiler_default_export_path(const bContext *C,
                                                 char (&filepath)[FILE_MAX],
                                                 const char *extension)
{
  Main *bmain = CTX_data_main(C);
  const char *blend_path = bmain ? BKE_main_blendfile_path(bmain) : "";

  char dir[FILE_MAX] = "";
  char blend_filename[FILE_MAX] = "";
  char stem[FILE_MAX] = "untitled";

  if (blend_path != nullptr && blend_path[0] != '\0') {
    BLI_path_split_dir_file(blend_path, dir, blend_filename);
    if (blend_filename[0] != '\0') {
      STRNCPY(stem, blend_filename);
      BLI_path_extension_strip(stem);
      if (stem[0] == '\0') {
        STRNCPY(stem, "untitled");
      }
    }
  }
  else {
    BLI_current_working_dir(dir);
  }

  char prefix[64] = "";
  if (const SpaceNode *snode = CTX_wm_space_node(C)) {
    const char *configured_prefix = snode->texture_profiler_prefix[0] != '\0' ?
                                        snode->texture_profiler_prefix :
                                        TEX_PROFILER_DEFAULT_EXPORT_PREFIX;
    STRNCPY(prefix, configured_prefix);
    BLI_path_make_safe_filename(prefix);
  }
  if (prefix[0] == '\0') {
    STRNCPY(prefix, TEX_PROFILER_DEFAULT_EXPORT_PREFIX);
  }

  char filename[FILE_MAX];
  for (int index = 1; index <= 9999; index++) {
    BLI_snprintf(filename, sizeof(filename), "%s%s.%04d%s", prefix, stem, index, extension);
    if (dir[0] == '\0') {
      STRNCPY(filepath, filename);
    }
    else {
      BLI_path_join(filepath, dir, filename);
    }
    if (!BLI_exists(filepath)) {
      return;
    }
  }

  BLI_snprintf(filename, sizeof(filename), "%s%s.%04d%s", prefix, stem, 10000, extension);
  if (dir[0] == '\0') {
    STRNCPY(filepath, filename);
  }
  else {
    BLI_path_join(filepath, dir, filename);
  }
}

static wmOperatorStatus texture_profiler_export_invoke(bContext *C,
                                                      wmOperator *op,
                                                      const wmEvent * /*event*/,
                                                      const char *extension)
{
  if (!RNA_struct_property_is_set(op->ptr, "filepath")) {
    char filepath[FILE_MAX];
    texture_profiler_default_export_path(C, filepath, extension);
    RNA_string_set(op->ptr, "filepath", filepath);
  }
  WM_event_add_fileselect(C, op);
  return OPERATOR_RUNNING_MODAL;
}

static wmOperatorStatus texture_profiler_export_exec(bContext *C,
                                                     wmOperator *op,
                                                     bool json)
{
  char filepath[FILE_MAX];
  RNA_string_get(op->ptr, "filepath", filepath);
  if (filepath[0] == '\0') {
    BKE_report(op->reports, RPT_ERROR, "No export path specified");
    return OPERATOR_CANCELLED;
  }
  BLI_path_abs(filepath, BKE_main_blendfile_path_from_global());
  BLI_path_extension_ensure(filepath, json ? ".json" : ".csv");
  char error[256] = "";
  const bool ok = json ? tex_profiler_export_json(filepath, error, sizeof(error)) :
                         tex_profiler_export_csv(filepath, error, sizeof(error));
  if (!ok) {
    BKE_reportf(op->reports, RPT_ERROR, "Failed to export texture profiler data: %s", error);
    return OPERATOR_CANCELLED;
  }
  BKE_reportf(op->reports, RPT_INFO, "Texture profiler data exported to %s", filepath);
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_NODE, nullptr);
  return OPERATOR_FINISHED;
}

static wmOperatorStatus texture_profiler_export_json_invoke(bContext *C,
                                                            wmOperator *op,
                                                            const wmEvent *event)
{
  return texture_profiler_export_invoke(C, op, event, ".json");
}

static wmOperatorStatus texture_profiler_export_json_exec(bContext *C, wmOperator *op)
{
  return texture_profiler_export_exec(C, op, true);
}

static void texture_profiler_export_props(wmOperatorType *ot, bool json)
{
  WM_operator_properties_filesel(ot,
                                 FILE_TYPE_FOLDER | FILE_TYPE_TEXT,
                                 FILE_SPECIAL,
                                 FILE_SAVE,
                                 WM_FILESEL_FILEPATH | WM_FILESEL_RELPATH,
                                 FILE_DEFAULTDISPLAY,
                                 FILE_SORT_DEFAULT);
  (void)json;
}

void NODE_OT_texture_profiler_export_json(wmOperatorType *ot)
{
  ot->name = "Export Texture Performance JSON";
  ot->description = "Export captured texture profiling data as JSON";
  ot->idname = "NODE_OT_texture_profiler_export_json";
  ot->invoke = texture_profiler_export_json_invoke;
  ot->exec = texture_profiler_export_json_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
  texture_profiler_export_props(ot, true);
}

static wmOperatorStatus texture_profiler_export_csv_invoke(bContext *C,
                                                           wmOperator *op,
                                                           const wmEvent *event)
{
  return texture_profiler_export_invoke(C, op, event, ".csv");
}

static wmOperatorStatus texture_profiler_export_csv_exec(bContext *C, wmOperator *op)
{
  return texture_profiler_export_exec(C, op, false);
}

void NODE_OT_texture_profiler_export_csv(wmOperatorType *ot)
{
  ot->name = "Export Texture Performance CSV";
  ot->description = "Export captured texture profiling data as CSV";
  ot->idname = "NODE_OT_texture_profiler_export_csv";
  ot->invoke = texture_profiler_export_csv_invoke;
  ot->exec = texture_profiler_export_csv_exec;
  ot->poll = texture_profiler_operator_poll;
  ot->flag = OPTYPE_REGISTER;
  texture_profiler_export_props(ot, false);
}

/** \} */

}  // namespace blender::ed::space_node
