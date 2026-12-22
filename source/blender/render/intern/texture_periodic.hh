/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup render
 */

#pragma once

namespace blender {

struct Tex;
struct TexResult;

/** True when the procedural generator has a periodic implementation for `Tileable`. */
bool tex_periodic_supported(int tex_type);

/**
 * Evaluate the periodic (tileable) variant of a procedural texture.
 *
 * The period is exactly one full Texture Node Editor domain on each enabled axis
 * (`[-1, 1]`, i.e. period 2). Must only be called for supported types and when at least one
 * axis is enabled. Returns the `TEX_INT`/`TEX_RGB` result flags, or zero when the type
 * has no periodic implementation.
 */
int tex_periodic_eval(const Tex *tex,
                       const float texvec[3],
                       TexResult *texres,
                       bool tile_x,
                       bool tile_y);

}  // namespace blender
