/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

struct Object;
struct RenderEngine;

namespace blender::eevee {

/**
 * Native EEVEE bake.
 *
 * The evaluated mesh is rasterized in UV space on the GPU, writing the requested data per texel of
 * the current bake image. Anti-aliasing is done by rendering at a higher resolution and filtering
 * the result down, see `scene.r.bake.eevee_aa_samples`.
 *
 * \note Only the passes that need neither material evaluation nor ray casting are implemented for
 * now: #SCE_PASS_NORMAL, #SCE_PASS_POSITION and #SCE_PASS_UV.
 */
void bake_from_object(RenderEngine *engine,
                      Object *object,
                      int pass_type,
                      int pass_filter,
                      int width,
                      int height);

}  // namespace blender::eevee
