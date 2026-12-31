/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spnode
 * Texture Node Editor inline Viewer previews (cached, evaluated in background jobs).
 */

#pragma once

#include <cstdint>

#include "BLI_map.hh"
#include "BLI_vector.hh"

struct ImBuf;
struct bContext;
struct bNode;
struct bNodeTree;
struct rcti;
struct SpaceNode;
struct wmWindowManager;

namespace blender::ed::space_node {

struct TextureViewerPreviewEntry {
  ImBuf *ibuf = nullptr;
  int tree_uid = 0;
  uint64_t key = 0;
  uint64_t failed_key = 0;
  uint64_t pending_key = 0;
  uint64_t pending_token = 0;
  int request_width = 0;
  int request_height = 0;
};

struct TextureViewerPreviews {
  Map<int, TextureViewerPreviewEntry> entries;
  Vector<int> requested_viewers;
  int source_uid = 0;
  int reference_output_id = 0;
  int reference_width = 512;
  int reference_height = 512;
  int active_viewer_id = 0;
  uint64_t next_request_token = 1;

  ~TextureViewerPreviews();
};

bool texture_node_has_thumbnail(const bNode &node);
void texture_viewer_previews_begin_draw(SpaceNode &snode, bNodeTree &ntree);
void texture_viewer_reference_resolution(const SpaceNode &snode,
                                         bNodeTree &ntree,
                                         int &width,
                                         int &height);
/* Resolution that drives the preview of one Viewer node: its own pinned resolution when set,
 * otherwise the reference Output resolution. */
void texture_viewer_node_resolution(const SpaceNode &snode,
                                    bNodeTree &ntree,
                                    const bNode &node,
                                    int &width,
                                    int &height);
void texture_viewer_preview_request(const bContext &C,
                                    const SpaceNode &snode,
                                    bNodeTree &ntree,
                                    const bNode &node);
void texture_viewer_previews_end_draw(const bContext &C,
                                      SpaceNode &snode,
                                      bNodeTree &ntree);
void texture_viewer_previews_draw(const bContext &C,
                                  const rcti &rect,
                                  int tree_uid,
                                  int node_id);
void texture_viewer_previews_free(wmWindowManager &wm, SpaceNode &snode);

}  // namespace blender::ed::space_node
