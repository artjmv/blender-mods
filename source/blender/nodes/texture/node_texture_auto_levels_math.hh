/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Shared definition of the Auto Levels operation used by the Texture Node Editor (task MSK04).
 *
 * Auto Levels scans the whole input image once to obtain global minima and maxima, then
 * normalizes every pixel with `(value - min) / (max - min)`. Two methods are supported:
 *
 * - Luminance (`TEX_AUTO_LEVELS_LUMINANCE`): one scalar range is computed from the luminance
 *   of every pixel and applied to all three RGB channels. Saturated colors may therefore fall
 *   slightly outside `[0, 1]` after normalization; values are not clipped, which keeps HDR
 *   ramps and out-of-gamut inputs meaningful.
 * - Channel (`TEX_AUTO_LEVELS_CHANNEL`): independent minimum/maximum per RGB channel. Each
 *   channel maps its own minimum to 0 and maximum to 1.
 *
 * Alpha is never reduced and is copied unchanged from the input pixel.
 *
 * Degenerate ranges: when `max - min` is not greater than `kRangeEpsilon` (constant or nearly
 * constant image, including a zero range) or exceeds `kSpanLimit` (non-finite/infinite range),
 * the pixel RGB is returned unchanged instead of dividing by zero or overflowing.
 *
 * The GPU implementation mirrors these formulas in three compute stages sharing one Global
 * pass: an 8x8 block reduction into a scratch texture, a final reduction of those blocks into
 * one min/max pixel, and an apply stage reading the input plus the extrema. The CPU evaluator
 * computes the same extrema with a single scan cached per evaluation context.
 */

#pragma once

#include <cmath>

namespace blender::texture_auto_levels {

/** Method values stored in `custom1` low bit, matching `eTex_AutoLevelsMethod`. */
enum class Method : short {
  Luminance = 0,
  Channel = 1,
};

constexpr int kMethodBits = 0x1;

/** Ranges at or below this value are treated as constant and pass through unchanged. */
constexpr float kRangeEpsilon = 1e-6f;
/** Ranges at or above this value (including non-finite values) pass through unchanged. */
constexpr float kSpanLimit = 1e30f;

inline int unpack_method(const int custom1)
{
  return custom1 & kMethodBits;
}

inline int pack_properties(const int method)
{
  return method & kMethodBits;
}

/** True when a finite, usable normalization span exists. */
inline bool has_valid_span(const float span)
{
  return span > kRangeEpsilon && span < kSpanLimit;
}

}  // namespace blender::texture_auto_levels
