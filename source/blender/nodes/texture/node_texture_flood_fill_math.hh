/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared Flood Fill definitions for the Texture Node Editor (task REG01).
 *
 * Semantics:
 * - A pixel is foreground when `Mask > Threshold` (strict comparison, NaN is background).
 * - Connectivity is either 4 (orthogonal neighbours) or 8 (orthogonal + diagonal neighbours).
 * - Each connected foreground region gets the label `root + 1`, where `root` is the smallest
 *   row-major linear pixel index (`y * width + x`) of the region. Background pixels get 0.
 *   Labels are deterministic, unique per region and independent of evaluation order.
 * - When Tileable is enabled the grid is toroidal: neighbours wrap modulo width and height on
 *   both axes, so regions crossing a seam merge into one region.
 * - Labels are stored as float32; exact representation covers domains up to 2^24 pixels.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace blender::texture_flood_fill {

enum class Connectivity : short {
  Four = 0,
  Eight = 1,
};

/** Low bit of `bNode::custom1` holds the connectivity enum (#eTex_FloodFillConnectivity). */
inline int unpack_connectivity(const int custom1)
{
  return custom1 & 0x1;
}

inline int pack_properties(const int connectivity)
{
  return connectivity & 0x1;
}

inline bool is_eight_connected(const int connectivity)
{
  return connectivity == int(Connectivity::Eight);
}

/** Deterministic label of the connected foreground region containing pixel `(x, y)`.
 *
 * Independent reference implementation used by the CPU evaluator: breadth-first traversal of
 * the region from the seed, tracking the smallest row-major linear pixel index (`root`). Returns
 * `root + 1` for foreground pixels and 0 for background pixels. `sample_mask(px, py)` returns
 * the mask value at an already in-range pixel coordinate. */
template<typename SampleAt>
int region_label_at(const int width,
                    const int height,
                    const int x,
                    const int y,
                    const bool tileable,
                    const float threshold,
                    const bool eight_connected,
                    SampleAt &&sample_mask)
{
  if (width <= 0 || height <= 0 || x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  if (!(sample_mask(x, y) > threshold)) {
    return 0;
  }

  const int count = width * height;
  std::vector<uint8_t> visited(size_t(count), 0);
  std::vector<int> queue;
  queue.reserve(16);

  const int start = y * width + x;
  visited[size_t(start)] = 1;
  queue.push_back(start);
  int root = start;

  /* 4-connected offsets first, diagonal offsets appended for 8-connectivity. */
  static const int kOffsets[8][2] = {
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
  const int neighbor_count = eight_connected ? 8 : 4;

  for (size_t head = 0; head < queue.size(); head++) {
    const int idx = queue[head];
    if (idx < root) {
      root = idx;
    }
    const int cx = idx % width;
    const int cy = idx / width;
    for (int n = 0; n < neighbor_count; n++) {
      int nx = cx + kOffsets[n][0];
      int ny = cy + kOffsets[n][1];
      if (tileable) {
        nx %= width;
        if (nx < 0) {
          nx += width;
        }
        ny %= height;
        if (ny < 0) {
          ny += height;
        }
      }
      else if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
        continue;
      }
      const int nidx = ny * width + nx;
      if (visited[size_t(nidx)] != 0) {
        continue;
      }
      if (!(sample_mask(nx, ny) > threshold)) {
        continue;
      }
      visited[size_t(nidx)] = 1;
      queue.push_back(nidx);
    }
  }

  return root + 1;
}

}  // namespace blender::texture_flood_fill
