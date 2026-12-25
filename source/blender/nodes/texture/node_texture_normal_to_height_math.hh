/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * PBR07 · Normal to Height shared constants and CPU solver.
 *
 * Reconstructs an approximate height field from a tangent-space normal map. Slopes are
 * extracted as g = (-nx / max(nz, eps), -ny / max(nz, eps)) after undoing the DirectX or
 * OpenGL green channel convention, then integrated through the Poisson equation
 *
 *   Lap(h) = div(g),  with the mean height fixed to zero.
 *
 * The discrete operator is a 5-point Laplacian (diagonal 4) with clamped Neumann borders
 * on non-tileable images and periodic wrap when Tileable. A geometric multigrid V-cycle
 * solves it:
 * 2x2 cell-centered averaging restriction (energy scaled by the fine/coarse size ratio),
 * bilinear prolongation, damped Jacobi (omega 0.9) pre/post smoothing of 4 sweeps, 160
 * sweeps at the coarsest level and 4 V-cycles.
 *
 * Relief Balance splits the height into low/mid/high frequency bands using 1/4 and 1/16
 * resolution averages:
 *
 *   low = H_4, mid = H_2 - H_4, high = H_0 - H_2
 *   H_bal = 2*LowFreq*low + 2*MidFreq*mid + 2*HighFreq*high
 *
 * (band sliders in [0,1], neutral 0.5). Optional Normalize rescales the zero-mean field so
 * its extrema fit [-0.5, 0.5], then Height = Midlevel + GlobalOpacity * H_final.
 *
 * The GLSL emitter in node_texture_gpu.cc mirrors this solver operation by operation.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "BLI_math_base.hh"

namespace blender {
namespace texture_normal_to_height {

/** Values stored in `bNode::custom1` (enum Normal Format). */
enum eTexNormalToHeightFormat : int {
  FORMAT_OPENGL = 0,
  FORMAT_DIRECTX = 1,
};

/** Bit stored in `bNode::custom2`. Bit 0 is TEX_TILE_ON. */
constexpr int RELIEF_NORMALIZE = 1 << 1;

constexpr float kDefaultLowFreq = 0.5f;
constexpr float kDefaultMidFreq = 0.5f;
constexpr float kDefaultHighFreq = 0.5f;
constexpr float kDefaultOpacity = 1.0f;
constexpr float kDefaultMidlevel = 0.5f;
constexpr float kDefaultNormal[4] = {0.5f, 0.5f, 1.0f, 1.0f};

constexpr float kMinNormalZ = 1e-3f;
constexpr float kMaxSlope = 64.0f;
constexpr float kNormalizeEpsilon = 1e-6f;
constexpr float kJacobiOmega = 0.9f;
constexpr int kPreSmooth = 4;
constexpr int kPostSmooth = 4;
constexpr int kVCycles = 4;
constexpr int kCoarseSweeps = 160;

inline float sanitize_weight(const float value)
{
  if (!std::isfinite(value)) {
    return 0.5f;
  }
  return std::clamp(value, 0.0f, 1.0f);
}

inline float sanitize_opacity(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultOpacity;
  }
  return std::clamp(value, 0.0f, 1.0f);
}

inline float sanitize_midlevel(const float value)
{
  if (!std::isfinite(value)) {
    return kDefaultMidlevel;
  }
  return std::clamp(value, -10.0f, 10.0f);
}

/** Extract tangent slopes from linear RGBA normal data. The green convention is undone once
 * before normalization and the slope is protected against a near-zero Z component. */
inline void decode_slopes(const float rgba[4],
                          const bool directx,
                          float &slope_x,
                          float &slope_y)
{
  float nx = rgba[0] * 2.0f - 1.0f;
  float ny = rgba[1] * 2.0f - 1.0f;
  float nz = rgba[2] * 2.0f - 1.0f;
  if (!std::isfinite(nx)) {
    nx = 0.0f;
  }
  if (!std::isfinite(ny)) {
    ny = 0.0f;
  }
  if (!std::isfinite(nz)) {
    nz = 1.0f;
  }
  if (directx) {
    ny = -ny;
  }
  const float len2 = nx * nx + ny * ny + nz * nz;
  if (len2 > 1e-12f) {
    const float inv_len = 1.0f / std::sqrt(len2);
    nx *= inv_len;
    ny *= inv_len;
    nz *= inv_len;
  }
  else {
    nx = ny = 0.0f;
    nz = 1.0f;
  }
  const float denom = std::max(nz, kMinNormalZ);
  slope_x = -nx / denom;
  slope_y = -ny / denom;
}

inline int coarse_dim(const int n)
{
  return std::max(1, (n + 1) / 2);
}

struct HeightFieldInputs {
  int width = 1;
  int height = 1;
  const float *normal_rgba = nullptr;
  const float *low_values = nullptr;
  const float *mid_values = nullptr;
  const float *high_values = nullptr;
  const float *opacity_values = nullptr;
  const float *midlevel_values = nullptr;
  float low_const = kDefaultLowFreq;
  float mid_const = kDefaultMidFreq;
  float high_const = kDefaultHighFreq;
  float opacity_const = kDefaultOpacity;
  float midlevel_const = kDefaultMidlevel;
  bool directx = false;
  bool tileable = false;
  bool normalize = true;
};

inline float slider_at(const float *values, const float constant, const size_t i)
{
  return values != nullptr ? values[i] : constant;
}

template<typename CancelFn>
bool compute_height_field(const HeightFieldInputs &in,
                          std::vector<float> &out,
                          CancelFn &&cancelled)
{
  const int W = in.width;
  const int H = in.height;
  if (W <= 0 || H <= 0 || in.normal_rgba == nullptr) {
    return false;
  }
  const size_t count = size_t(W) * size_t(H);
  const bool tile = in.tileable;

  /* Slopes and right-hand side b = -div(g). */
  std::vector<float> gx(count, 0.0f);
  std::vector<float> gy(count, 0.0f);
  for (int y = 0; y < H; ++y) {
    if (cancelled()) {
      return false;
    }
    for (int x = 0; x < W; ++x) {
      const size_t i = size_t(y) * size_t(W) + size_t(x);
      float sx = 0.0f;
      float sy = 0.0f;
      decode_slopes(in.normal_rgba + i * 4, in.directx, sx, sy);
      gx[i] = std::clamp(sx, -kMaxSlope, kMaxSlope);
      gy[i] = std::clamp(sy, -kMaxSlope, kMaxSlope);
    }
  }

  const int top_w = W;
  const int top_h = H;
  std::vector<std::vector<float>> rhs;
  std::vector<std::vector<float>> ua;
  std::vector<std::vector<float>> ub;
  std::vector<int> widths;
  std::vector<int> heights;
  {
    int w = W;
    int h = H;
    while (true) {
      widths.push_back(w);
      heights.push_back(h);
      if (std::max(w, h) <= 2) {
        break;
      }
      w = coarse_dim(w);
      h = coarse_dim(h);
    }
  }
  const int levels = int(widths.size());
  rhs.resize(levels);
  ua.resize(levels);
  ub.resize(levels);
  for (int l = 0; l < levels; ++l) {
    const size_t n = size_t(widths[l]) * size_t(heights[l]);
    rhs[l].assign(n, 0.0f);
    ua[l].assign(n, 0.0f);
    ub[l].assign(n, 0.0f);
  }

  auto idx = [&](const int l, const int x, const int y) -> size_t {
    return size_t(y) * size_t(widths[l]) + size_t(x);
  };

  /* Divergence adjoint to the clamped gradient, so its sum is exactly zero and the
   * Poisson right-hand side stays compatible with the Neumann nullspace. Interior cells
   * use central differences; non-tileable borders use the half-weighted boundary flux.
   * Tileable wraps with the nominal dimensions. */
  {
    const int w = top_w;
    const int h = top_h;
    for (int y = 0; y < h; ++y) {
      if (cancelled()) {
        return false;
      }
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * size_t(w) + size_t(x);
        float dx = 0.0f;
        if (w > 1) {
          if (tile) {
            const int xl = (x - 1 + w) % w;
            const int xr = (x + 1) % w;
            dx = 0.5f * (gx[size_t(y) * size_t(w) + size_t(xr)] -
                         gx[size_t(y) * size_t(w) + size_t(xl)]);
          }
          else if (x == 0) {
            dx = 0.5f * (gx[i] + gx[i + 1]);
          }
          else if (x == w - 1) {
            dx = -0.5f * (gx[i - 1] + gx[i]);
          }
          else {
            dx = 0.5f * (gx[i + 1] - gx[i - 1]);
          }
        }
        float dy = 0.0f;
        if (h > 1) {
          if (tile) {
            const int yl = (y - 1 + h) % h;
            const int yr = (y + 1) % h;
            dy = 0.5f * (gy[size_t(yr) * size_t(w) + size_t(x)] -
                         gy[size_t(yl) * size_t(w) + size_t(x)]);
          }
          else if (y == 0) {
            dy = 0.5f * (gy[i] + gy[i + size_t(w)]);
          }
          else if (y == h - 1) {
            dy = -0.5f * (gy[i - size_t(w)] + gy[i]);
          }
          else {
            dy = 0.5f * (gy[i + size_t(w)] - gy[i - size_t(w)]);
          }
        }
        rhs[0][i] = -(dx + dy);
      }
    }
  }
  gx.clear();
  gy.clear();
  gx.shrink_to_fit();
  gy.shrink_to_fit();

  /* Per-level neighbor helpers mirroring the GLSL integer arithmetic. */
  auto axis_idx = [&](const int n, const int i, const int off) -> int {
    if (n <= 1) {
      return 0;
    }
    int v = i + off;
    if (tile) {
      if (v < 0) {
        v += n;
      }
      else if (v >= n) {
        v -= n;
      }
      return v;
    }
    return std::clamp(v, 0, n - 1);
  };
  /* Each axis contributes 2 so the 5-point diagonal is 4 everywhere. Clamped borders
   * repeat the boundary sample while the diagonal stays 4. */
  auto axis_deg = [](int n, int i) -> int {
    (void)n;
    (void)i;
    return 2;
  };

  auto relax = [&](const int l, std::vector<float> &src, std::vector<float> &dst) {
    const int w = widths[l];
    const int h = heights[l];
    const float *b = rhs[l].data();
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * size_t(w) + size_t(x);
        const int xl = axis_idx(w, x, -1);
        const int xr = axis_idx(w, x, 1);
        const int yl = axis_idx(h, y, -1);
        const int yr = axis_idx(h, y, 1);
        const float sum = src[size_t(y) * size_t(w) + size_t(xl)] +
                          src[size_t(y) * size_t(w) + size_t(xr)] +
                          src[size_t(yl) * size_t(w) + size_t(x)] +
                          src[size_t(yr) * size_t(w) + size_t(x)];
        const float deg = float(axis_deg(w, x) + axis_deg(h, y));
        dst[i] = src[i] + kJacobiOmega * ((b[i] + sum - deg * src[i]) / deg);
      }
    }
  };

  auto residual_at = [&](const int l, const std::vector<float> &u, const int x, const int y) {
    const int w = widths[l];
    const int h = heights[l];
    const size_t i = size_t(y) * size_t(w) + size_t(x);
    const int xl = axis_idx(w, x, -1);
    const int xr = axis_idx(w, x, 1);
    const int yl = axis_idx(h, y, -1);
    const int yr = axis_idx(h, y, 1);
    const float sum = u[size_t(y) * size_t(w) + size_t(xl)] +
                      u[size_t(y) * size_t(w) + size_t(xr)] +
                      u[size_t(yl) * size_t(w) + size_t(x)] +
                      u[size_t(yr) * size_t(w) + size_t(x)];
    const float deg = float(axis_deg(w, x) + axis_deg(h, y));
    return rhs[l][i] - (deg * u[i] - sum);
  };

  auto restrict = [&](const int l) {
    const int fw = widths[l];
    const int fh = heights[l];
    const int cw = widths[l + 1];
    const int ch = heights[l + 1];
    const std::vector<float> &u = ua[l];
    const float factor = (float(fw) / float(cw)) * (float(fh) / float(ch));
    for (int cy = 0; cy < ch; ++cy) {
      if (cancelled()) {
        return false;
      }
      const int y0 = tile ? ((2 * cy) % fh) : std::min(2 * cy, fh - 1);
      const int y1 = tile ? ((2 * cy + 1) % fh) : std::min(2 * cy + 1, fh - 1);
      for (int cx = 0; cx < cw; ++cx) {
        const int x0 = tile ? ((2 * cx) % fw) : std::min(2 * cx, fw - 1);
        const int x1 = tile ? ((2 * cx + 1) % fw) : std::min(2 * cx + 1, fw - 1);
        const float r00 = residual_at(l, u, x0, y0);
        const float r10 = residual_at(l, u, x1, y0);
        const float r01 = residual_at(l, u, x0, y1);
        const float r11 = residual_at(l, u, x1, y1);
        rhs[l + 1][size_t(cy) * size_t(cw) + size_t(cx)] =
            (r00 + r10 + r01 + r11) * 0.25f * factor;
      }
    }
    std::fill(ua[l + 1].begin(), ua[l + 1].end(), 0.0f);
    return true;
  };

  auto prolong = [&](const int l) {
    const int fw = widths[l];
    const int fh = heights[l];
    const int cw = widths[l + 1];
    const int ch = heights[l + 1];
    const std::vector<float> &e = ua[l + 1];
    const std::vector<float> &old = ua[l];
    std::vector<float> &dst = ub[l];
    for (int y = 0; y < fh; ++y) {
      if (cancelled()) {
        return false;
      }
      const float yy = (float(y) + 0.5f) * float(ch) / float(fh) - 0.5f;
      const float fy = yy - std::floor(yy);
      int y0 = int(std::floor(yy));
      if (tile) {
        y0 = ((y0 % ch) + ch) % ch;
      }
      else {
        y0 = std::clamp(y0, 0, ch - 1);
      }
      const int y1 = tile ? ((y0 + 1) % ch) : std::min(y0 + 1, ch - 1);
      for (int x = 0; x < fw; ++x) {
        const float xx = (float(x) + 0.5f) * float(cw) / float(fw) - 0.5f;
        const float fx = xx - std::floor(xx);
        int x0 = int(std::floor(xx));
        if (tile) {
          x0 = ((x0 % cw) + cw) % cw;
        }
        else {
          x0 = std::clamp(x0, 0, cw - 1);
        }
        const int x1 = tile ? ((x0 + 1) % cw) : std::min(x0 + 1, cw - 1);
        const float c00 = e[size_t(y0) * size_t(cw) + size_t(x0)];
        const float c10 = e[size_t(y0) * size_t(cw) + size_t(x1)];
        const float c01 = e[size_t(y1) * size_t(cw) + size_t(x0)];
        const float c11 = e[size_t(y1) * size_t(cw) + size_t(x1)];
        const float val = (c00 * (1.0f - fx) + c10 * fx) * (1.0f - fy) +
                          (c01 * (1.0f - fx) + c11 * fx) * fy;
        const size_t i = size_t(y) * size_t(fw) + size_t(x);
        dst[i] = old[i] + val;
      }
    }
    ua[l].swap(ub[l]);
    return true;
  };

  auto vcycle = [&](auto &&self, const int l) -> bool {
    const int w = widths[l];
    const int h = heights[l];
    if (std::max(w, h) <= 2) {
      /* Coarsest level: ua was zeroed by restriction; relax in place via ping-pong. */
      for (int s = 0; s < kCoarseSweeps; ++s) {
        if (cancelled()) {
          return false;
        }
        relax(l, ua[l], ub[l]);
        ua[l].swap(ub[l]);
      }
      return true;
    }
    for (int s = 0; s < kPreSmooth; ++s) {
      relax(l, ua[l], ub[l]);
      ua[l].swap(ub[l]);
    }
    if (!restrict(l)) {
      return false;
    }
    if (!self(self, l + 1)) {
      return false;
    }
    if (!prolong(l)) {
      return false;
    }
    for (int s = 0; s < kPostSmooth; ++s) {
      relax(l, ua[l], ub[l]);
      ua[l].swap(ub[l]);
    }
    return true;
  };

  for (int cycle = 0; cycle < kVCycles; ++cycle) {
    if (!vcycle(vcycle, 0)) {
      return false;
    }
  }

  /* Height field from the top level. */
  const std::vector<float> &hfield = ua[0];
  if (std::max(W, H) <= 2) {
    /* Single-level domain: solve from zero directly (rhs already on level 0). */
  }

  /* Frequency bands from 1/2 (mid reference) and 1/4 resolution averages. */
  auto downsample = [&](const int pw, const int ph, const std::vector<float> &src,
                        const int cw, const int ch, std::vector<float> &dst) {
    dst.assign(size_t(cw) * size_t(ch), 0.0f);
    for (int cy = 0; cy < ch; ++cy) {
      const int y0 = tile ? ((2 * cy) % ph) : std::min(2 * cy, ph - 1);
      const int y1 = tile ? ((2 * cy + 1) % ph) : std::min(2 * cy + 1, ph - 1);
      for (int cx = 0; cx < cw; ++cx) {
        const int x0 = tile ? ((2 * cx) % pw) : std::min(2 * cx, pw - 1);
        const int x1 = tile ? ((2 * cx + 1) % pw) : std::min(2 * cx + 1, pw - 1);
        const float sum = src[size_t(y0) * size_t(pw) + size_t(x0)] +
                          src[size_t(y0) * size_t(pw) + size_t(x1)] +
                          src[size_t(y1) * size_t(pw) + size_t(x0)] +
                          src[size_t(y1) * size_t(pw) + size_t(x1)];
        dst[size_t(cy) * size_t(cw) + size_t(cx)] = sum * 0.25f;
      }
    }
  };
  const int w1 = coarse_dim(W);
  const int h1 = coarse_dim(H);
  const int w2 = coarse_dim(w1);
  const int h2 = coarse_dim(h1);
  const int w3 = coarse_dim(w2);
  const int h3 = coarse_dim(h2);
  const int w4 = coarse_dim(w3);
  const int h4 = coarse_dim(h3);
  (void)w1;
  (void)h1;
  (void)w3;
  (void)h3;
  std::vector<float> band1;
  std::vector<float> band2;
  std::vector<float> band3;
  std::vector<float> band4;
  downsample(W, H, hfield, w1, h1, band1);
  downsample(w1, h1, band1, w2, h2, band2);
  downsample(w2, h2, band2, w3, h3, band3);
  downsample(w3, h3, band3, w4, h4, band4);

  auto sample_level = [&](const std::vector<float> &src,
                          const int cw,
                          const int ch,
                          const int px,
                          const int py) -> float {
    const float xx = (float(px) + 0.5f) * float(cw) / float(W) - 0.5f;
    const float yy = (float(py) + 0.5f) * float(ch) / float(H) - 0.5f;
    const float fx = xx - std::floor(xx);
    const float fy = yy - std::floor(yy);
    int x0 = int(std::floor(xx));
    int y0 = int(std::floor(yy));
    int x1;
    int y1;
    if (tile) {
      x0 = ((x0 % cw) + cw) % cw;
      y0 = ((y0 % ch) + ch) % ch;
      x1 = (x0 + 1) % cw;
      y1 = (y0 + 1) % ch;
    }
    else {
      x0 = std::clamp(x0, 0, cw - 1);
      y0 = std::clamp(y0, 0, ch - 1);
      x1 = std::min(x0 + 1, cw - 1);
      y1 = std::min(y0 + 1, ch - 1);
    }
    const float c00 = src[size_t(y0) * size_t(cw) + size_t(x0)];
    const float c10 = src[size_t(y0) * size_t(cw) + size_t(x1)];
    const float c01 = src[size_t(y1) * size_t(cw) + size_t(x0)];
    const float c11 = src[size_t(y1) * size_t(cw) + size_t(x1)];
    return (c00 * (1.0f - fx) + c10 * fx) * (1.0f - fy) +
           (c01 * (1.0f - fx) + c11 * fx) * fy;
  };

  /* Balanced field and statistics. */
  std::vector<float> balanced(count, 0.0f);
  double sum = 0.0;
  float mn = 1e30f;
  float mx = -1e30f;
  for (int y = 0; y < H; ++y) {
    if (cancelled()) {
      return false;
    }
    for (int x = 0; x < W; ++x) {
      const size_t i = size_t(y) * size_t(W) + size_t(x);
      const float h = hfield[i];
      const float m = sample_level(band2, w2, h2, x, y);
      const float lo = sample_level(band4, w4, h4, x, y);
      const float wl = sanitize_weight(slider_at(in.low_values, in.low_const, i));
      const float wm = sanitize_weight(slider_at(in.mid_values, in.mid_const, i));
      const float wh = sanitize_weight(slider_at(in.high_values, in.high_const, i));
      const float hb = 2.0f * wl * lo + 2.0f * wm * (m - lo) + 2.0f * wh * (h - m);
      balanced[i] = hb;
      sum += double(hb);
      mn = std::min(mn, hb);
      mx = std::max(mx, hb);
    }
  }
  const float mean = float(sum / double(count));
  float scale = 1.0f;
  if (in.normalize) {
    const float radius = std::max(std::fabs(mn - mean), std::fabs(mx - mean));
    scale = radius > kNormalizeEpsilon ? 0.5f / radius : 0.0f;
  }

  out.assign(count, 0.0f);
  for (int y = 0; y < H; ++y) {
    if (cancelled()) {
      return false;
    }
    for (int x = 0; x < W; ++x) {
      const size_t i = size_t(y) * size_t(W) + size_t(x);
      const float op = sanitize_opacity(slider_at(in.opacity_values, in.opacity_const, i));
      const float mid = sanitize_midlevel(
          slider_at(in.midlevel_values, in.midlevel_const, i));
      float val = mid + op * scale * (balanced[i] - mean);
      if (!std::isfinite(val) || std::fabs(val) > 1e30f) {
        val = mid;
      }
      out[i] = val;
    }
  }
  return true;
}

}  // namespace texture_normal_to_height
}  // namespace blender
