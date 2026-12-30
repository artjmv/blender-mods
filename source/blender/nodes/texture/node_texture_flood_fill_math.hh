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

#include <algorithm>
#include <cstdint>
#include <unordered_map>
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

struct RegionStats {
  int label = 0;
  int root_x = 0, root_y = 0;
  int min_x = 0, min_y = 0, max_x = 0, max_y = 0;
  int size_x = 0, size_y = 0;
  int area = 0;
};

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

/** Full per-region stats for the core node: label/root plus bounding box and area.
 * BBox offsets are relative to the seed pixel (shortest signed delta when tileable), then
 * converted back to in-range coordinates modulo the extent, so BBox Min/Max stay valid
 * across seams. Background returns label 0 and zeroed stats. */
template<typename SampleAt>
RegionStats region_stats_at(const int width,
                            const int height,
                            const int x,
                            const int y,
                            const bool tileable,
                            const float threshold,
                            const bool eight_connected,
                            SampleAt &&sample_mask)
{
  RegionStats s;
  if (width <= 0 || height <= 0 || x < 0 || x >= width || y < 0 || y >= height) {
    return s;
  }
  if (!(sample_mask(x, y) > threshold)) {
    return s;
  }
  const int count = width * height;
  std::vector<uint8_t> visited(size_t(count), 0);
  std::vector<int> queue;
  queue.reserve(16);
  const int start = y * width + x;
  visited[size_t(start)] = 1;
  queue.push_back(start);
  int root = start;
  int dmin_x = 0, dmin_y = 0, dmax_x = 0, dmax_y = 0;
  auto rel = [](const int v, const int origin, const int extent, const bool tile) {
    int d = v - origin;
    if (tile && extent > 1) {
      if (d < 0) d += extent;
      if (2 * d > extent) d -= extent;
    }
    return d;
  };
  static const int kOffsets[8][2] = {
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
  const int neighbor_count = eight_connected ? 8 : 4;
  for (size_t head = 0; head < queue.size(); head++) {
    const int idx = queue[head];
    if (idx < root) root = idx;
    const int cx = idx % width;
    const int cy = idx / width;
    const int dx = rel(cx, x, width, tileable);
    const int dy = rel(cy, y, height, tileable);
    dmin_x = std::min(dmin_x, dx); dmax_x = std::max(dmax_x, dx);
    dmin_y = std::min(dmin_y, dy); dmax_y = std::max(dmax_y, dy);
    for (int n = 0; n < neighbor_count; n++) {
      int nx = cx + kOffsets[n][0];
      int ny = cy + kOffsets[n][1];
      if (tileable) {
        nx %= width; if (nx < 0) nx += width;
        ny %= height; if (ny < 0) ny += height;
      }
      else if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const int nidx = ny * width + nx;
      if (visited[size_t(nidx)] != 0) continue;
      if (!(sample_mask(nx, ny) > threshold)) continue;
      visited[size_t(nidx)] = 1;
      queue.push_back(nidx);
    }
  }
  auto wrap = [](const int origin, const int d, const int extent) {
    int v = (origin + d) % extent;
    return v < 0 ? v + extent : v;
  };
  s.label = root + 1;
  s.root_x = root % width;
  s.root_y = root / width;
  s.min_x = wrap(x, dmin_x, width);
  s.max_x = wrap(x, dmax_x, width);
  s.min_y = wrap(y, dmin_y, height);
  s.max_y = wrap(y, dmax_y, height);
  s.size_x = dmax_x - dmin_x + 1;
  s.size_y = dmax_y - dmin_y + 1;
  s.area = int(queue.size());
  return s;
}

/* ---- Global analysis (REG01 consolidation) ---- */

struct RegionInfo {
  int64_t label = 0; /* root+1, sparse row-major root */
  int dense_index = 0; /* 1..region_count ordered by root */
  int root_x = 0, root_y = 0;
  int64_t area = 0;
  /* Canonical bbox in pixel indices. min_* is the canonical origin (in [0,extent)).
   * size_* in pixels; max_* = origin+size-1 unwrapped (may exceed extent-1 when tileable
   * wraps; callers wrap modulo extent for display coordinates). */
  int min_x = 0, min_y = 0, size_x = 0, size_y = 0;
  double centroid_x = 0.0, centroid_y = 0.0; /* pixel-center coords, wrapped to [0,extent) */
};

struct FloodFillData {
  int width = 0, height = 0;
  bool tileable = false;
  bool eight_connected = false;
  std::vector<int32_t> labels; /* root+1 per pixel, 0 background; int32 exact <2^31 px */
  std::vector<RegionInfo> regions; /* dense order by root; regions[d-1] <-> dense d */
  std::unordered_map<int64_t, int> dense_by_label;
  int region_count() const { return int(regions.size()); }
  const RegionInfo *find(const int64_t label) const
  {
    auto it = dense_by_label.find(label);
    return it == dense_by_label.end() ? nullptr : &regions[size_t(it->second - 1)];
  }
};

/** Canonical circular interval [origin, origin+size) covering the sorted unique occupied
 * coordinates on one axis: complement of the largest circular gap. Tie-break: the first
 * (smallest-coordinate) largest gap wins, so the result is deterministic. When every
 * coordinate is occupied (size == extent) the origin is the smallest occupied coordinate. */
inline void canonical_interval(const std::vector<int> &sorted_unique, const int extent, int &origin, int &size)
{
  origin = sorted_unique.front();
  if (extent <= 1 || int(sorted_unique.size()) >= extent) { size = extent; return; }
  int best_gap = -1, best_start = origin;
  const int n = int(sorted_unique.size());
  for (int i = 0; i < n; i++) {
    const int cur = sorted_unique[size_t(i)];
    const int nxt = sorted_unique[size_t((i + 1) % n)];
    int gap = (i + 1 < n) ? (nxt - cur) : (extent - cur + nxt);
    if (gap > best_gap) { best_gap = gap; best_start = nxt; }
  }
  origin = best_start;
  size = extent - best_gap + 1;
}

/** One global connected-component labelling over the whole grid (union-find, O(N alpha(N))).
 * `foreground[idx]` is the pre-classified mask (Mask > Threshold per pixel). Labels are the
 * deterministic row-major roots; statistics are canonical per region (see RegionInfo). */
inline FloodFillData analyze(const std::vector<uint8_t> &foreground,
                             const int width,
                             const int height,
                             const bool eight_connected,
                             const bool tileable)
{
  FloodFillData d;
  d.width = width; d.height = height; d.tileable = tileable; d.eight_connected = eight_connected;
  if (width <= 0 || height <= 0) return d;
  const int64_t count = int64_t(width) * height;
  std::vector<int32_t> parent(size_t(count), -1);
  auto find_root = [&](auto &&self, int32_t i) -> int32_t {
    int32_t r = i;
    while (parent[size_t(r)] != r) r = parent[size_t(r)];
    while (parent[size_t(i)] != r) { int32_t nxt = parent[size_t(i)]; parent[size_t(i)] = r; i = nxt; }
    return r;
  };
  for (int64_t i = 0; i < count; i++) if (foreground[size_t(i)]) parent[size_t(i)] = int32_t(i);
  static const int kOff[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{1,-1},{-1,1},{1,1}};
  const int nc = eight_connected ? 8 : 4;
  for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
    const int64_t idx = int64_t(y) * width + x;
    if (!foreground[size_t(idx)]) continue;
    for (int n = 0; n < nc; n++) {
      int nx = x + kOff[n][0], ny = y + kOff[n][1];
      if (tileable) {
        nx %= width; if (nx < 0) nx += width;
        ny %= height; if (ny < 0) ny += height;
      } else if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const int64_t nidx = int64_t(ny) * width + nx;
      if (!foreground[size_t(nidx)]) continue;
      int32_t ra = find_root(find_root, int32_t(idx)), rb = find_root(find_root, int32_t(nidx));
      if (ra != rb) { if (ra < rb) parent[size_t(rb)] = ra; else parent[size_t(ra)] = rb; }
    }
  }
  d.labels.assign(size_t(count), 0);
  std::unordered_map<int32_t, std::vector<int32_t>> pixels_by_root;
  for (int64_t i = 0; i < count; i++) {
    if (!foreground[size_t(i)]) continue;
    const int32_t root = find_root(find_root, int32_t(i));
    d.labels[size_t(i)] = root + 1;
    pixels_by_root[root].push_back(int32_t(i));
  }
  /* Roots in ascending order give the dense index. */
  std::vector<int32_t> roots;
  roots.reserve(pixels_by_root.size());
  for (auto &kv : pixels_by_root) roots.push_back(kv.first);
  std::sort(roots.begin(), roots.end());
  d.regions.reserve(roots.size());
  int dense = 0;
  for (int32_t root : roots) {
    dense++;
    const auto &px = pixels_by_root[root];
    RegionInfo info;
    info.label = int64_t(root) + 1;
    info.dense_index = dense;
    info.root_x = root % width; info.root_y = root / width;
    info.area = int64_t(px.size());
    if (!tileable) {
      int mnx = width, mxx = -1, mny = height, mxy = -1;
      double sx = 0, sy = 0;
      for (int32_t p : px) { int X = p % width, Y = p / width;
        mnx = std::min(mnx, X); mxx = std::max(mxx, X); mny = std::min(mny, Y); mxy = std::max(mxy, Y); sx += X; sy += Y; }
      info.min_x = mnx; info.min_y = mny; info.size_x = mxx - mnx + 1; info.size_y = mxy - mny + 1;
      info.centroid_x = sx / double(px.size()); info.centroid_y = sy / double(px.size());
    } else {
      std::vector<int> xs, ys; xs.reserve(px.size()); ys.reserve(px.size());
      for (int32_t p : px) { xs.push_back(p % width); ys.push_back(p / width); }
      auto uniq = [](std::vector<int> &v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); };
      std::vector<int> ux = xs, uy = ys; uniq(ux); uniq(uy);
      canonical_interval(ux, width, info.min_x, info.size_x);
      canonical_interval(uy, height, info.min_y, info.size_y);
      double sx = 0, sy = 0;
      for (size_t i2 = 0; i2 < px.size(); i2++) {
        int ox = xs[i2] - info.min_x; if (ox < 0) ox += width;
        int oy = ys[i2] - info.min_y; if (oy < 0) oy += height;
        sx += ox; sy += oy;
      }
      double cx = info.min_x + sx / double(px.size()); cx -= width * std::floor(cx / width);
      double cy = info.min_y + sy / double(px.size()); cy -= height * std::floor(cy / height);
      info.centroid_x = cx; info.centroid_y = cy;
    }
    d.dense_by_label[info.label] = dense;
    d.regions.push_back(info);
  }
  return d;
}

}  // namespace blender::texture_flood_fill
