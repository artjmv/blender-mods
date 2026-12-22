/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Turns a resolved display transform (#TexViewerTransform) into the color management settings used
 * by the Texture Viewer draw paths, so that the Texture Viewer (Image Editor) and the inline
 * Texture Viewer node thumbnails (Texture Node Editor) share exactly the same conversion.
 *
 * - Raw: the "Raw" view of the OCIO config (Non-Color), no look, no exposure, no gamma. Stored
 *   values reach the screen unchanged, so a data map 0.5 is displayed as mid gray.
 * - sRGB: the display encoding view ("Standard"), no look, no exposure, no gamma. Color maps are
 *   shown with display encoding and without tone mapping.
 * - Scene: the scene color management, copied from the scene settings.
 *
 * The display device and its emulation always come from the scene display settings: only the
 * conversion from scene-linear values to the device is chosen here.
 */

#include "DNA_color_types.h"
#include "DNA_scene_types.h"

#include "BKE_colortools.hh"

#include "IMB_colormanagement.hh"

#include "NOD_texture.h"

namespace blender {

void tex_viewer_color_management_get(const TexViewerTransform transform,
                                     const ColorManagedViewSettings *scene_view,
                                     const ColorManagedDisplaySettings *scene_display,
                                     ColorManagedViewSettings *r_view,
                                     ColorManagedDisplaySettings *r_display)
{
  *r_display = *scene_display;

  if (transform == TEX_VIEWER_TRANSFORM_SCENE) {
    *r_view = *scene_view;
    r_view->curve_mapping = nullptr;
    return;
  }

  const char *view_name = (transform == TEX_VIEWER_TRANSFORM_RAW) ?
                              IMB_colormanagement_view_get_raw_or_default_name(
                                  r_display->display_device) :
                              IMB_colormanagement_view_get_untonemapped_name(
                                  r_display->display_device);

  BKE_color_managed_view_settings_init(r_view, r_display, view_name);
}

}  // namespace blender
