/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "node_texture_blur_math.hh"
#include "node_texture_distribution_math.hh"
#include "node_texture_util.hh"

namespace blender::texture_distribution {

/** Accumulate the requested material channel in the same order as the color layers. */
struct PatternChannels {
  int channel;
  float normal[3] = {0, 0, 1};
  float height = 0;
};

inline void sample_pattern(PatternChannels &maps, float angle, float *rgba,
                           const bNode *node,
                           bNodeStack **in,
                           TexParams *p,
                           short thread,
                           const float choice,
                           const float sx,
                           const float sy,
                           const bool tileable)
{
  const int count = std::clamp((node->custom2 >> 4) & 63, 1, 16);
  const int first_color = pattern_start;
  int slot = 0;
  if (count == 1 && !texture_distribution::pattern_linked(*node, first_color)) {
    zero_v4(rgba);
    return;
  }
  if (count > 1) {
    float cumulative[16];
    float total = 0;
    for (int i = 0; i < count; i++) {
      const int rgb = first_color + pattern_stride * i;
      if (texture_distribution::pattern_linked(*node, rgb)) {
        total += std::max(0.0f, tex_input_value(in[rgb + 4], p, thread));
      }
      cumulative[i] = total;
    }
    if (total <= 0) {
      zero_v4(rgba);
      return;
    }
    while (slot + 1 < count && choice * total >= cumulative[slot]) {
      slot++;
    }
  }
  const int color = first_color + pattern_stride * slot;
  const int alpha = color + 1;
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  const float px = (sx + 1.0f) * 0.5f * float(width) - 0.5f;
  const float py = (sy + 1.0f) * 0.5f * float(height) - 0.5f;
  const int x0 = int(std::floor(px));
  const int y0 = int(std::floor(py));
  const float fx = px - float(x0);
  const float fy = py - float(y0);
  float normal[3] = {}, sampled_height = 0;
  float opacity = 0.0f;
  float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int j = 0; j < 2; j++) {
    const float wy = (j == 0) ? (1.0f - fy) : fy;
    if (wy == 0.0f) {
      continue;
    }
    const int ty = texture_blur::grid_resolve(y0 + j, height, tileable);
    for (int i = 0; i < 2; i++) {
      const float wx = (i == 0) ? (1.0f - fx) : fx;
      const float weight = wx * wy;
      if (weight == 0.0f) {
        continue;
      }
      const int tx = texture_blur::grid_resolve(x0 + i, width, tileable);
      float co[3];
      co[0] = texture_blur::grid_coordinate(tx, width);
      co[1] = texture_blur::grid_coordinate(ty, height);
      co[2] = p->co[2];
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      float tap[4];
      tex_input_rgba(tap, in[color], &np, thread);
      if (maps.channel == normal_flag) {
        float encoded[4];
        tex_input_rgba(encoded, in[color + 2], &np, thread);
        for (int c = 0; c < 3; c++) {
          normal[c] += (encoded[c] * 2.0f - 1.0f) * weight;
        }
      }
      if (maps.channel == height_flag) {
        sampled_height += tex_input_value(in[color + 3], &np, thread) * weight;
      }
      opacity += tex_input_value(in[alpha], &np, thread) * weight;
      for (int c = 0; c < 4; c++) {
        accum[c] += tap[c] * weight;
      }
    }
  }
  for (int c = 0; c < 4; c++) {
    rgba[c] = accum[c];
  }
  rgba[3] = std::clamp(rgba[3] * opacity, 0.0f, 1.0f);
  const float a = rgba[3];
  if (maps.channel == normal_flag) {
    const float ct = std::cos(angle), st = std::sin(angle);
    const float rotated[3] = {ct * normal[0] - st * normal[1],
                              st * normal[0] + ct * normal[1], normal[2]};
    for (int c = 0; c < 3; c++) {
      maps.normal[c] += a * (rotated[c] - maps.normal[c]);
    }
  }
  if (maps.channel == height_flag) {
    maps.height += a * (sampled_height - maps.height);
  }
}

}  // namespace blender::texture_distribution
