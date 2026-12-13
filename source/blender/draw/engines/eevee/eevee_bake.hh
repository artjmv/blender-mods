/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

namespace blender {
struct Object;
struct RenderEngine;
}  // namespace blender

namespace blender::eevee {

/**
 * Native EEVEE bake.
 *
 * The evaluated mesh is rasterized in UV space on the GPU, writing the requested data per texel of
 * the current bake image. Anti-aliasing is done by rendering at a higher resolution and filtering
 * the result down on resolve, using `SceneEEVEE::bake_aa_samples` samples per axis.
 * Material passes reuse the EEVEE shading pipeline. AO traces evaluated scene geometry.
 */
void bake_from_object(RenderEngine *engine,
                      Object *object,
                      int pass_type,
                      int pass_filter,
                      int width,
                      int height);

}  // namespace blender::eevee
