/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>

#include "DNA_texture_types.h"

namespace blender::texture_bevel {

/* Bits 4-5 in custom2. */
enum class Direction : short { Signed = 0, Inside = 16, Outside = 32, Both = 48 };

inline Direction resolved_direction(int flags, float distance)
{
  const Direction direction = Direction(flags & 48);
  if (direction == Direction::Signed) {
    return distance < 0 ? Direction::Inside : Direction::Outside;
  }
  return direction;
}

/* Ramp profile evaluated on the normalized inside distance s in 0..1. */
inline float profile_at(float s, int flags, int profile, float a, float b)
{
  const float t = std::clamp(s, 0.0f, 1.0f);
  const float u = 1.0f - t;
  if (flags & TEX_BEVEL_CURVE) {
    return t * t * t + 3.0f * t * u * (u * a + t * b);
  }
  if (profile == TEX_BEVEL_PROFILE_ROUND) {
    return std::sqrt(std::max(0.0f, 1.0f - u * u));
  }
  if (profile == TEX_BEVEL_PROFILE_SMOOTH) {
    return t * t * (3.0f - 2.0f * t);
  }
  return t;
}

/* Fractional position of the threshold crossing between two adjacent samples `a` (closer) and
 * `b` (farther), measured from `a` toward `b`. */
inline float cross_fraction(float a, float b)
{
  const float denominator = a - b;
  if (std::abs(denominator) <= 1.0e-20f) {
    return 0.5f;
  }
  return std::clamp(a / denominator, 0.0f, 1.0f);
}

inline float seg_dist2_uv(float px,
                          float py,
                          float ax,
                          float ay,
                          float bx,
                          float by)
{
  const float abx = bx - ax;
  const float aby = by - ay;
  const float l2 = abx * abx + aby * aby;
  float t = 0.0f;
  if (l2 > 1.0e-20f) {
    t = std::clamp(((px - ax) * abx + (py - ay) * aby) / l2, 0.0f, 1.0f);
  }
  const float dx = px - (ax + t * abx);
  const float dy = py - (ay + t * aby);
  return dx * dx + dy * dy;
}

/* Squared Chebyshev (L-infinity) distance from a point to a segment. The minimum of
 * max(|ex|, |ey|) along a segment is reached at an endpoint or where |ex| == |ey|. */
inline float seg_dist2_uv_inf(float px,
                              float py,
                              float ax,
                              float ay,
                              float bx,
                              float by)
{
  const float abx = bx - ax;
  const float aby = by - ay;
  auto dist2 = [&](float t) {
    const float ex = px - (ax + t * abx);
    const float ey = py - (ay + t * aby);
    const float m = std::max(std::abs(ex), std::abs(ey));
    return m * m;
  };
  float best = std::min(dist2(0.0f), dist2(1.0f));
  if (abx * abx + aby * aby <= 1.0e-20f) {
    return best;
  }
  for (int sign = -1; sign <= 1; sign += 2) {
    const float den = abx - float(sign) * aby;
    if (std::abs(den) <= 1.0e-20f) {
      continue;
    }
    const float num = (px - ax) - float(sign) * (py - ay);
    const float ts = num / den;
    if (ts > 0.0f && ts < 1.0f) {
      best = std::min(best, dist2(ts));
    }
  }
  return best;
}

/* Reconstruct the subpixel distance field to the isovalue of `phi = mask - threshold`.
 *
 * The contour is the piecewise linear level set of the sampled field (Marching Squares). The
 * separable transform over subpixel row and column crossings yields the exact nearest crossing
 * point (a Marching Squares edge or vertex); the two cells incident to that point supply the
 * local contour segments used to project the query position for an exact segment distance.
 *
 * Distances are squared UV distances, matching the profile stage.
 *
 * `phi(px, py)` may be called with raw (possibly out of range) coordinates and must resolve them
 * according to the tiling mode. `rowdx(x, row)` returns the signed distance in pixels from column
 * `x` to the nearest row crossing on `row` (negative toward decreasing columns, positive toward
 * increasing columns, or `+w` when there is no crossing). */
template<typename Phi, typename RowDx, typename Cancel>
float contour_distance2(int x,
                        int y,
                        int w,
                        int h,
                        bool tile,
                        bool angular,
                        float radius,
                        Phi phi,
                        RowDx rowdx,
                        Cancel cancel)
{
  if (w <= 0 || h <= 0 || radius <= 0.0f) {
    return radius * radius;
  }
  const float invw = 1.0f / float(w);
  const float invh = 1.0f / float(h);
  const float phi0 = phi(x, y);
  const bool fg0 = phi0 > 0.0f;
  float best = radius * radius;

  bool cand_row[4];
  float cand_x[4];
  float cand_y[4];
  int ncand = 0;
  constexpr float kTieEps = 3.0e-5f;
  auto note_cand = [&](float d, float cx, float cy, bool row) {
    if (d > best + kTieEps) {
      return;
    }
    const bool improves = d < best;
    if (!improves && ncand == 0) {
      return;
    }
    if (d < best - kTieEps) {
      best = d;
      ncand = 0;
    }
    else if (improves) {
      best = d;
    }
    for (int k = 0; k < ncand; k++) {
      if (std::abs(cand_x[k] - cx) < 1.0e-4f && std::abs(cand_y[k] - cy) < 1.0e-4f) {
        return;
      }
    }
    if (ncand < 4) {
      cand_row[ncand] = row;
      cand_x[ncand] = cx;
      cand_y[ncand] = cy;
      ncand++;
    }
  };

  /* Row seeds (horizontal edge crossings) on the query row. */
  const float signed0 = rowdx(x, y);
  const float dx0 = std::min(float(w), std::abs(signed0)) * invw;
  const float u0 = std::min(radius, dx0);
  if (u0 < radius) {
    note_cand(u0 * u0, float(x) + signed0, float(y), true);
  }

  const int jmax = std::min(h - 1, int(std::ceil(radius * float(h))) + 1);
  float prev_plus = phi0;
  float prev_minus = phi0;
  bool hit_plus = false;
  bool hit_minus = false;
  for (int j = 1; j <= jmax; j++) {
    if ((j & 15) == 0 && cancel()) {
      return best;
    }
    const float vprev = float(j - 1) * invh;
    if (vprev * vprev >= best) {
      break;
    }
    bool any = false;
    const float v = float(j) * invh;
    const float v2 = v * v;
    for (int s = -1; s <= 1; s += 2) {
      const int yy = y + s * j;
      if (!tile && (yy < 0 || yy >= h)) {
        continue;
      }
      any = true;
      const float sp = rowdx(x, yy);
      const float dxp = std::min(float(w), std::abs(sp)) * invw;
      const float u = std::min(radius, dxp);
      const float d = angular ? std::max(u * u, v2) : u * u + v2;
      if (u < radius) {
        note_cand(d, float(x) + sp, float(yy), true);
      }

      if (s > 0) {
        if (!hit_plus) {
          const float cur = phi(x, yy);
          if ((cur > 0.0f) != fg0) {
            const float dv_px = float(j - 1) + cross_fraction(prev_plus, cur);
            const float dv = dv_px * invh;
            if (dv < radius) {
              note_cand(dv * dv, float(x), float(y) + dv_px, false);
            }
            hit_plus = true;
          }
          else {
            prev_plus = cur;
          }
        }
      }
      else {
        if (!hit_minus) {
          const float cur = phi(x, yy);
          if ((cur > 0.0f) != fg0) {
            const float dv_px = float(j - 1) + cross_fraction(prev_minus, cur);
            const float dv = dv_px * invh;
            if (dv < radius) {
              note_cand(dv * dv, float(x), float(y) - dv_px, false);
            }
            hit_minus = true;
          }
          else {
            prev_minus = cur;
          }
        }
      }
    }
    if (!any && !tile) {
      break;
    }
  }

  if (ncand == 0) {
    return best;
  }

  /* Project the query onto the local contour segments of the cells incident to the nearest
   * crossing point. This removes the row/column grid quantization of the separable transform,
   * including at concave corners and short segments, while evaluating only two Marching Squares
   * cells per pixel (independent of the bevel radius). */
  const float px = float(x) * invw;
  const float py = float(y) * invh;
  float refined = best;
  auto eval_cell = [&](int cx, int cy) {
    const float pa = phi(cx, cy);
    const float pb = phi(cx + 1, cy);
    const float pc = phi(cx, cy + 1);
    const float pd = phi(cx + 1, cy + 1);
    const bool A = pa > 0.0f;
    const bool B = pb > 0.0f;
    const bool C = pc > 0.0f;
    const bool D = pd > 0.0f;
    const int cross_count = int(A != B) + int(B != D) + int(C != D) + int(A != C);
    if (cross_count == 0) {
      return;
    }
    float xs[4];
    float ys[4];
    int count = 0;
    auto seg2 = [&](float ax_, float ay_, float bx_, float by_) {
      return angular ? seg_dist2_uv_inf(px, py, ax_, ay_, bx_, by_) :
                       seg_dist2_uv(px, py, ax_, ay_, bx_, by_);
    };
    if (A != B) {
      xs[count] = (float(cx) + cross_fraction(pa, pb)) * invw;
      ys[count] = float(cy) * invh;
      count++;
    }
    if (B != D) {
      xs[count] = float(cx + 1) * invw;
      ys[count] = (float(cy) + cross_fraction(pb, pd)) * invh;
      count++;
    }
    if (C != D) {
      xs[count] = (float(cx) + cross_fraction(pc, pd)) * invw;
      ys[count] = float(cy + 1) * invh;
      count++;
    }
    if (A != C) {
      xs[count] = float(cx) * invw;
      ys[count] = (float(cy) + cross_fraction(pa, pc)) * invh;
      count++;
    }
    if (count == 2) {
      refined = std::min(refined, seg2(xs[0], ys[0], xs[1], ys[1]));
    }
    else if (count == 4) {
      const bool center = (pa + pb + pc + pd) * 0.25f > 0.0f;
      if (A == center) {
        refined = std::min(refined, seg2(xs[0], ys[0], xs[1], ys[1]));
        refined = std::min(refined, seg2(xs[2], ys[2], xs[3], ys[3]));
      }
      else {
        refined = std::min(refined, seg2(xs[0], ys[0], xs[3], ys[3]));
        refined = std::min(refined, seg2(xs[1], ys[1], xs[2], ys[2]));
      }
    }
  };

  for (int k = 0; k < ncand; k++) {
    float cx_f = cand_x[k];
    float cy_f = cand_y[k];
    if (tile) {
      float dx = cx_f - float(x);
      float dy = cy_f - float(y);
      dx -= float(w) * std::round(dx / float(w));
      dy -= float(h) * std::round(dy / float(h));
      cx_f = float(x) + dx;
      cy_f = float(y) + dy;
    }
    const int cx = int(std::floor(cx_f));
    const int cy = int(std::floor(cy_f));
    const float fx = cx_f - float(cx);
    const float fy = cy_f - float(cy);
    if (cand_row[k]) {
      eval_cell(cx, cy - 1);
      eval_cell(cx, cy);
      if (fx < 1.0e-4f) {
        eval_cell(cx - 1, cy - 1);
        eval_cell(cx - 1, cy);
      }
      if (1.0f - fx < 1.0e-4f) {
        eval_cell(cx + 1, cy - 1);
        eval_cell(cx + 1, cy);
      }
    }
    else {
      eval_cell(cx - 1, cy);
      eval_cell(cx, cy);
      if (fy < 1.0e-4f) {
        eval_cell(cx - 1, cy - 1);
        eval_cell(cx, cy - 1);
      }
      if (1.0f - fy < 1.0e-4f) {
        eval_cell(cx - 1, cy + 1);
        eval_cell(cx, cy + 1);
      }
    }
  }
  best = refined;
  return best;
}

/* Row crossing distance helper for the pointwise fallback: scans left and right from column `x`
 * on row `yy` for the first sign change relative to the sample at `(x, yy)`. */
template<typename Phi>
float scan_row_crossing(int x,
                        int yy,
                        int w,
                        int h,
                        bool tile,
                        int limit_px,
                        Phi phi)
{
  const float c0 = phi(x, yy);
  const bool f0 = c0 > 0.0f;
  int max_steps = std::max(1, std::min(limit_px, tile ? w : w));
  float right = float(max_steps);
  float prev = c0;
  for (int i = 1; i <= max_steps; i++) {
    const int xx = x + i;
    if (!tile && (xx < 0 || xx >= w)) {
      break;
    }
    const float cur = phi(xx, yy);
    if ((cur > 0.0f) != f0) {
      right = float(i - 1) + cross_fraction(prev, cur);
      break;
    }
    prev = cur;
  }
  float left = float(max_steps);
  prev = c0;
  for (int i = 1; i <= max_steps; i++) {
    const int xx = x - i;
    if (!tile && (xx < 0 || xx >= w)) {
      break;
    }
    const float cur = phi(xx, yy);
    if ((cur > 0.0f) != f0) {
      left = float(i - 1) + cross_fraction(prev, cur);
      break;
    }
    prev = cur;
  }
  (void)h;
  if (left >= float(max_steps) && right >= float(max_steps)) {
    return float(max_steps);
  }
  return left <= right ? -left : right;
}

/* Fallback pointwise evaluator used when no materialization field cache is available. */
template<typename Phi, typename Cancel>
float height_at(int x,
                int y,
                int w,
                int h,
                float distance,
                int flags,
                int profile,
                float a,
                float b,
                bool tileable,
                Phi phi,
                Cancel cancel)
{
  const float phi0 = phi(x, y);
  const bool fg = phi0 > 0.0f;
  const Direction direction = resolved_direction(flags, distance);
  if (distance == 0 || (direction != Direction::Both && fg == (direction == Direction::Outside)))
    return float(fg);
  const float radius = std::abs(distance);
  const bool angular = (flags & TEX_BEVEL_ANGULAR) != 0;
  const int limit_px = std::min(int(std::max(w, h)),
                                int(std::ceil(radius * float(std::max(w, h)))) + 1);
  auto rowdx = [&](int xx, int yy) {
    return scan_row_crossing(xx, yy, w, h, tileable, limit_px, phi);
  };
  auto phi_wrap = [&](int px, int py) {
    if (tileable) {
      px = ((px % w) + w) % w;
      py = ((py % h) + h) % h;
    }
    else {
      px = std::clamp(px, 0, w - 1);
      py = std::clamp(py, 0, h - 1);
    }
    return phi(px, py);
  };
  const float best = contour_distance2(
      x, y, w, h, tileable, angular, radius, phi_wrap, rowdx, cancel);
  if (cancel()) {
    return 0.0f;
  }
  const float t = std::min(1.0f, std::sqrt(best) / radius);
  if (direction == Direction::Both) {
    const float ramp = profile_at(t, flags, profile, a, b);
    return fg ? 0.5f + 0.5f * ramp : 0.5f - 0.5f * ramp;
  }
  if (direction == Direction::Outside) {
    return profile_at(1.0f - t, flags, profile, a, b);
  }
  return profile_at(t, flags, profile, a, b);
}

}  // namespace blender::texture_bevel
