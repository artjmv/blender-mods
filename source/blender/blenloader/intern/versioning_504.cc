/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup blenloader
 */

#define DNA_DEPRECATED_ALLOW

#include <algorithm>

#include "DNA_ID.h"
#include "DNA_brush_types.h"
#include "DNA_camera_types.h"
#include "DNA_linestyle_types.h"
#include "DNA_image_types.h"
#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_particle_types.h"
#include "DNA_scene_types.h"
#include "DNA_texture_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_view3d_types.h"
#include "DNA_windowmanager_types.h"
#include "DNA_workspace_types.h"

#include "BLI_listbase.hh"
#include "BLI_set.hh"
#include "BLI_string.hh"
#include "BLI_sys_types.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"
#include "BLT_translation.hh"

#include "BKE_brush.hh"
#include "BKE_idtype.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_remap.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_paint.hh"
#include "BKE_screen.hh"
#include "BKE_workspace.hh"

#include "MEM_guardedalloc.h"

#include "readfile.hh"

#include "versioning_common.hh"

// #include "CLG_log.h"

namespace blender {

// static CLG_LogRef LOG = {"blend.doversion"};

static void version_image_editor_render_viewer(Main &bmain)
{
  for (bScreen &screen : bmain.screens) {
    for (ScrArea &area : screen.areabase) {
      for (SpaceLink &sl : area.spacedata) {
        if (sl.spacetype != SPACE_IMAGE) {
          continue;
        }
        /* Switch from showing Render Result to Render Viewer. */
        SpaceImage &sima = reinterpret_cast<SpaceImage &>(sl);
        if (sima.image && ELEM(sima.image->type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
          if (sima.mode != SI_MODE_UV) {
            sima.mode_prev = sima.mode;
          }
          /* Same as #ED_space_image_render_viewer_set, which keeps mask mode. */
          if (sima.mode != SI_MODE_MASK) {
            sima.mode = SI_MODE_VIEW;
          }
          sima.flag |= SI_RENDER_VIEWER;
          sima.iuser.render_stage = IMA_RENDER_STAGE_COMPOSITOR;
          if (sima.image->type == IMA_TYPE_R_RESULT) {
            if (sima.iuser.flag & IMA_SHOW_SEQUENCER_SCENE) {
              sima.iuser.render_stage = IMA_RENDER_STAGE_SEQUENCER;
            }
            else if (sima.iuser.layer > 0) {
              /* Layer 0 used to be the composite result, followed by the render layers. Assume
               * there was a composite result, as the render result is not saved. */
              sima.iuser.render_stage = IMA_RENDER_STAGE_LAYERS;
              sima.iuser.layer -= 1;
            }
          }
          sima.render_display_compositor = (sima.image->type == IMA_TYPE_COMPOSITE) ?
                                               SI_RENDER_DISPLAY_COMPOSITOR_ACTIVE_VIEWER :
                                               SI_RENDER_DISPLAY_COMPOSITOR_OUTPUT;
          sima.image = nullptr;
        }
      }
    }
  }
}

static void version_remove_viewer_images(Main &bmain)
{
  /* Library mains are still split here, only local data can reference local images. */
  if (bmain.curlib) {
    return;
  }

  Vector<ID *> images;
  for (Image &ima : bmain.images) {
    if (ima.source == IMA_SRC_VIEWER && ELEM(ima.type, IMA_TYPE_R_RESULT, IMA_TYPE_COMPOSITE)) {
      images.append(&ima.id);
    }
  }

  /* Camera backgrounds now refer to the scene images through their source. */
  for (Camera &camera : bmain.cameras) {
    for (CameraBGImage &bgpic : camera.bg_images) {
      if (bgpic.source != CAM_BGIMG_SOURCE_IMAGE || !bgpic.ima || !images.contains(&bgpic.ima->id))
      {
        continue;
      }
      bgpic.source = (bgpic.ima->type == IMA_TYPE_R_RESULT) ? CAM_BGIMG_SOURCE_RENDER_RESULT :
                                                              CAM_BGIMG_SOURCE_VIEWER_NODE;
    }
  }

  /* Deleting IDs is not allowed while library data is split into separate Mains, since users in
   * other Mains would not be remapped. That is not an issue here, since only local data can use
   * these local images. */
  bmain.is_locked_for_linking = false;
  for (ID *id : images) {
    BKE_id_delete(
        &bmain,
        id,
        {.extra_remapping_flags = (ID_REMAP_FORCE_UI_POINTERS | ID_REMAP_SKIP_USER_REFCOUNT |
                                   ID_REMAP_SKIP_UPDATE_TAGGING | ID_REMAP_SKIP_USER_CLEAR),
         .prevent_liboverride_revalidation = true,
         .prevent_invariants_update = true});
  }
  bmain.is_locked_for_linking = true;
}

/**
 * The wireframe threshold moved from the 3D viewport overlay settings to the scene. Use the value
 * from the first 3D viewport displaying each scene in a window, if any.
 */
static void version_wireframe_threshold_to_scene(Main &bmain)
{
  for (Scene &scene : bmain.scenes) {
    scene.display.wireframe_threshold = 1.0f;
  }
  Set<const Scene *> scenes_done;
  for (wmWindowManager &wm : bmain.wm) {
    for (wmWindow &win : wm.windows) {
      Scene *scene = win.scene;
      if (!scene || scenes_done.contains(scene)) {
        continue;
      }
      const bScreen *screen = BKE_workspace_active_screen_get(win.workspace_hook);
      if (!screen) {
        continue;
      }
      for (const ScrArea &area : screen->areabase) {
        const SpaceLink *space = area.spacedata.first();
        if (space && space->spacetype == SPACE_VIEW3D) {
          const View3D &v3d = *reinterpret_cast<const View3D *>(space);
          scene->display.wireframe_threshold = v3d.overlay.wireframe_threshold_legacy;
          scenes_done.add(scene);
          break;
        }
      }
    }
  }
}

void do_versions_after_linking_504(FileData * /*fd*/, Main *bmain)
{
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 16)) {
    version_image_editor_render_viewer(*bmain);
    version_remove_viewer_images(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 18)) {
    version_wireframe_threshold_to_scene(*bmain);
  }

  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

static void version_float_socket_value_precision(bNodeSocketValueFloat &value)
{
  /* Zero is an invalid value. This makes the versioning idempotent. */
  if (value.step == 0.0f) {
    value.step = 0.1f;
    value.precision = 3;
  }
}

static void version_float_socket_precision(Main &bmain)
{
  FOREACH_NODETREE_BEGIN (&bmain, ntree, id) {
    for (bNode &node : ntree->nodes) {
      for (bNodeSocket &socket : node.inputs) {
        if (socket.type == SOCK_FLOAT && socket.default_value) {
          version_float_socket_value_precision(
              *static_cast<bNodeSocketValueFloat *>(socket.default_value));
        }
      }
      for (bNodeSocket &socket : node.outputs) {
        if (socket.type == SOCK_FLOAT && socket.default_value) {
          version_float_socket_value_precision(
              *static_cast<bNodeSocketValueFloat *>(socket.default_value));
        }
      }
    }
    ntree->tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      if (item.item_type == NodeTreeInterfaceItemType::Socket) {
        if (bNodeTreeInterfaceSocket *socket =
                bke::node_interface::get_item_as<bNodeTreeInterfaceSocket>(&item))
        {
          if (socket->socket_typeinfo().type == SOCK_FLOAT && socket->socket_data) {
            version_float_socket_value_precision(
                *static_cast<bNodeSocketValueFloat *>(socket->socket_data));
          }
        }
      }
      return true;
    });
  }
  FOREACH_NODETREE_END;
}

/**
 * Shader node group inputs with hidden value are evaluated as automatic inputs,
 * now stored as default input type. Hide value is kept for forward compatibility.
 *
 * Default input types stored previously were ignored by shader nodes, so are reset.
 */
static void version_shader_group_hide_value_to_default_input(Main &bmain)
{
  FOREACH_NODETREE_BEGIN (&bmain, ntree, id) {
    if (ntree->type != NTREE_SHADER) {
      continue;
    }
    ntree->tree_interface.foreach_item([&](bNodeTreeInterfaceItem &item) {
      bNodeTreeInterfaceSocket *socket =
          bke::node_interface::get_item_as<bNodeTreeInterfaceSocket>(&item);
      if (!socket) {
        return true;
      }
      const bool use_auto = (socket->flag & NODE_INTERFACE_SOCKET_INPUT) &&
                            (socket->flag & NODE_INTERFACE_SOCKET_HIDE_VALUE) &&
                            ELEM(socket->socket_typeinfo().type,
                                 SOCK_FLOAT,
                                 SOCK_INT,
                                 SOCK_BOOLEAN,
                                 SOCK_VECTOR,
                                 SOCK_RGBA);
      socket->default_input = use_auto ? NODE_DEFAULT_INPUT_AUTO : NODE_DEFAULT_INPUT_VALUE;
      return true;
    });
  }
  FOREACH_NODETREE_END;
}

void blo_do_versions_504(FileData * /*fd*/, Library * /*lib*/, Main *bmain)
{
  /* Local builds share the same file version. Zero denotes missing settings or
   * the former render-sample option. Keep explicit bake presets intact. */
  const SceneEEVEE defaults{};
  for (Scene &scene : bmain->scenes) {
    if (scene.eevee.bake_ao_samples == 0) {
      scene.eevee.bake_ao_samples = defaults.bake_ao_samples;
    }
    if (scene.eevee.bake_shadow_samples == 0) {
      scene.eevee.bake_shadow_samples = defaults.bake_shadow_samples;
    }
    if (scene.eevee.bake_diffuse_samples == 0) {
      scene.eevee.bake_diffuse_samples = defaults.bake_diffuse_samples;
    }
    if (scene.eevee.bake_glossy_samples == 0) {
      scene.eevee.bake_glossy_samples = defaults.bake_glossy_samples;
    }
    if (scene.eevee.bake_combined_samples == 0) {
      scene.eevee.bake_combined_samples = defaults.bake_combined_samples;
    }
    if (scene.eevee.bake_transmission_samples == 0) {
      scene.eevee.bake_transmission_samples = defaults.bake_transmission_samples;
    }
    if (scene.eevee.bake_aa_samples == 0) {
      scene.eevee.bake_aa_samples = defaults.bake_aa_samples;
    }
  }

  /* Tileable has no displaced-sample (Blend) mode anymore: only the on/off bit and the per-axis
   * off bits are meaningful. Mask stray bits left in reused padding by early local builds while
   * preserving the user's Tileable state and active axes. Runs unconditionally so it is also
   * idempotent for local builds that share the current file subversion. */
  {
    const char tile_mask = TEX_TILE_ON | TEX_TILE_X_OFF | TEX_TILE_Y_OFF | TEX_TILE_Z_OFF;
    for (Tex &tex : bmain->textures) {
      tex.tile_flags &= tile_mask;
    }
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      for (bNode &node : ntree->nodes) {
        if (node.type_legacy >= TEX_NODE_MODERN_NOISE &&
            node.type_legacy <= TEX_NODE_MODERN_CHECKER)
        {
          if (node.storage != nullptr) {
            static_cast<NodeTexBase *>(node.storage)->tile_flags &= tile_mask;
          }
          else if (node.type_legacy == TEX_NODE_MODERN_WHITE_NOISE) {
            node.custom2 &= int(tile_mask);
          }
        }
        else if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX &&
                 node.storage != nullptr)
        {
          static_cast<Tex *>(node.storage)->tile_flags &= tile_mask;
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 24)) {
    /* Texture Viewer nodes gained their own preview resolution. Existing files keep inheriting the
     * reference Output resolution, which is the zero-initialized storage default. */
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      for (bNode &node : ntree->nodes) {
        if (node.type_legacy != TEX_NODE_VIEWER || node.storage != nullptr) {
          continue;
        }
        node.storage = MEM_new<TexNodeViewer>(__func__);
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 23)) {
    /* The selected classic output moved from each MTex consumer into the shared Tex resource and
     * is now stored as the persistent Output node identifier. Older files stored the execution
     * index (bNode::custom1) per texture slot. Migrate the first valid selection, otherwise leave
     * the resource on its default output. */
    auto migrate_slot = [](MTex *mtex) {
      if (mtex == nullptr) {
        return;
      }
      Tex *tex = mtex->tex;
      const short index = mtex->which_output;
      mtex->which_output = 0;
      if (tex == nullptr || index == 0 || tex->texture_output_id != 0 || !tex->use_nodes ||
          tex->nodetree == nullptr)
      {
        return;
      }
      for (const bNode &node : tex->nodetree->nodes) {
        if (node.type_legacy == TEX_NODE_OUTPUT && node.custom1 == index) {
          tex->texture_output_id = node.identifier;
          break;
        }
      }
    };
    for (Brush &brush : bmain->brushes) {
      migrate_slot(&brush.mtex);
      migrate_slot(&brush.mask_mtex);
    }
    for (ParticleSettings &settings : bmain->particles) {
      for (MTex *mtex : settings.mtex) {
        migrate_slot(mtex);
      }
    }
    for (FreestyleLineStyle &linestyle : bmain->linestyles) {
      for (MTex *mtex : linestyle.mtex) {
        migrate_slot(mtex);
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 22)) {
    /* TextureNodePolygon removed its Vector and Position inputs and replaced the Tileable flags by
     * a uniform integer Tiling count in custom1. Remove the old sockets by identity so surviving
     * links stay on Radius, Rotation, Corner Radius and Softness; links to the removed inputs
     * are dropped instead of being reassigned. Old files start with one centered polygon. */
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      for (bNode &node : ntree->nodes) {
        if (node.type_legacy != TEX_NODE_POLYGON) {
          continue;
        }
        node.custom1 = 1;
        if (bNodeSocket *socket = bke::node_find_socket(node, SOCK_IN, "Vector"_ustr)) {
          bke::node_remove_socket(*ntree, node, *socket);
        }
        if (bNodeSocket *socket = bke::node_find_socket(node, SOCK_IN, "Position"_ustr)) {
          bke::node_remove_socket(*ntree, node, *socket);
        }
        if (node.storage != nullptr) {
          static_cast<NodeTexBase *>(node.storage)->tile_flags = 0;
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 21)) {
    /* TextureNodeImage gained Vector input, Color/Alpha outputs, interpolation and extension.
     * Storage stays an ImageUser; interpolation and extension live in the node custom fields.
     * Older files used nearest sampling with repeat wrapping. */
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      for (bNode &node : ntree->nodes) {
        if (node.type_legacy != TEX_NODE_IMAGE) {
          continue;
        }
        node.custom1 = SHD_INTERP_CLOSEST;
        node.custom2 = SHD_IMAGE_EXTENSION_REPEAT;
        /* Keep the socket identifier so old links still resolve after the template check. */
        for (bNodeSocket &socket : node.outputs) {
          if (STREQ(socket.name, "Image")) {
            STRNCPY(socket.name, "Color");
            break;
          }
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 20)) {
    /* Classic Texture Output gained an explicit resolution. Older files keep the 512x512
     * default and the aspect lock enabled. */
    FOREACH_NODETREE_BEGIN (bmain, ntree, id) {
      for (bNode &node : ntree->nodes) {
        if (node.type_legacy != TEX_NODE_OUTPUT || node.storage == nullptr) {
          continue;
        }
        TexNodeOutput *storage = static_cast<TexNodeOutput *>(node.storage);
        if (storage->resolution == 0 && storage->custom_width == 0 &&
            storage->custom_height == 0)
        {
          /* Migrate values stored in bNode custom fields by early local builds. */
          const int legacy_resolution = int(node.custom2);
          if (legacy_resolution == -1) {
            storage->resolution = -1;
            storage->custom_width = node.custom3 > 0.0f ? int(node.custom3) : 512;
            storage->custom_height = node.custom4 > 0.0f ? int(node.custom4) : 512;
          }
          else if (ELEM(legacy_resolution, 128, 256, 1024, 2048, 4096)) {
            storage->resolution = legacy_resolution;
            storage->custom_width = node.custom3 > 0.0f ? int(node.custom3) : 512;
            storage->custom_height = node.custom4 > 0.0f ? int(node.custom4) : 512;
          }
          else {
            storage->resolution = 0;
            storage->custom_width = 512;
            storage->custom_height = 512;
          }
          storage->custom_width = std::clamp(storage->custom_width, 1, 4096);
          storage->custom_height = std::clamp(storage->custom_height, 1, 4096);
          storage->resolution_lock = 1;
          node.custom2 = 0;
          node.custom3 = 0.0f;
          node.custom4 = 0.0f;
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 19)) {
    for (Scene &scene : bmain->scenes) {
      /* Ambient Occlusion outputs default to the legacy grayscale pass with the whole
       * exterior hemisphere, smooth normals and unlimited max distance (`fast_gi_distance`). */
      SceneEEVEE &eevee = scene.eevee;
      eevee.bake_ao_output = defaults.bake_ao_output;
      eevee.bake_ao_normal_space = defaults.bake_ao_normal_space;
      eevee.bake_ao_swizzle[0] = defaults.bake_ao_swizzle[0];
      eevee.bake_ao_swizzle[1] = defaults.bake_ao_swizzle[1];
      eevee.bake_ao_swizzle[2] = defaults.bake_ao_swizzle[2];
      eevee.bake_ao_occlusion = defaults.bake_ao_occlusion;
      eevee.bake_ao_min_distance = defaults.bake_ao_min_distance;
      eevee.bake_ao_spread = defaults.bake_ao_spread;
      eevee.use_bake_ao_relative = defaults.use_bake_ao_relative;
      eevee.use_bake_ao_smooth_normals = defaults.use_bake_ao_smooth_normals;
      eevee.use_bake_ao_invert = defaults.use_bake_ao_invert;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 18)) {
    for (Scene &scene : bmain->scenes) {
      /* New zero-initialized fields get the fixed-sampling defaults. Adaptive sampling stays
       * disabled and `aa_samples` stays zero (inherit `bake_aa_samples`) so existing files
       * keep reproducing their previous results. */
      for (BakeSamplingSettings &sampling : scene.eevee.bake_sampling) {
        if (sampling.min_samples == 0 && sampling.sample_batch == 0) {
          const BakeSamplingSettings defaults{};
          sampling = defaults;
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 17)) {
    for (Scene &scene : bmain->scenes) {
      /* Preserve thresholds saved by local 504.16 builds with Alpha enabled. */
      if (!scene.eevee.use_bake_alpha_binary && scene.eevee.bake_alpha_threshold == 0.0f) {
        scene.eevee.bake_alpha_threshold = defaults.bake_alpha_threshold;
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 16)) {
    for (Scene &scene : bmain->scenes) {
      scene.eevee.bake_thickness_samples = defaults.bake_thickness_samples;
      scene.eevee.bake_thickness_min_distance = defaults.bake_thickness_min_distance;
      scene.eevee.bake_thickness_max_distance = defaults.bake_thickness_max_distance;
      scene.eevee.bake_thickness_spread = defaults.bake_thickness_spread;
      scene.eevee.use_bake_thickness_relative = defaults.use_bake_thickness_relative;
      scene.eevee.use_bake_thickness_smooth_normals = defaults.use_bake_thickness_smooth_normals;
      scene.eevee.use_bake_thickness_invert = defaults.use_bake_thickness_invert;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 15)) {
    for (Scene &scene : bmain->scenes) {
      SceneEEVEE &eevee = scene.eevee;
      eevee.bake_curvature_samples = defaults.bake_curvature_samples;
      eevee.bake_curvature_radius = defaults.bake_curvature_radius;
      eevee.bake_curvature_intensity = defaults.bake_curvature_intensity;
      eevee.bake_curvature_contrast = defaults.bake_curvature_contrast;
      eevee.bake_curvature_convex_intensity = defaults.bake_curvature_convex_intensity;
      eevee.bake_curvature_concave_intensity = defaults.bake_curvature_concave_intensity;
      eevee.bake_curvature_fine_radius = defaults.bake_curvature_fine_radius;
      eevee.bake_curvature_medium_radius = defaults.bake_curvature_medium_radius;
      eevee.bake_curvature_large_radius = defaults.bake_curvature_large_radius;
      eevee.bake_curvature_fine_weight = defaults.bake_curvature_fine_weight;
      eevee.bake_curvature_medium_weight = defaults.bake_curvature_medium_weight;
      eevee.bake_curvature_large_weight = defaults.bake_curvature_large_weight;
      eevee.use_bake_curvature_relative = defaults.use_bake_curvature_relative;
      eevee.use_bake_curvature_smooth_normals = defaults.use_bake_curvature_smooth_normals;
    }
  }

  /* Disable "Set Background Value" input to keep old behavior of Deactivate Voxels node. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 1)) {
    for (bNodeTree &tree : bmain->nodetrees) {
      if (tree.type != NTREE_GEOMETRY) {
        continue;
      }
      for (bNode &node : tree.nodes) {
        if (STREQ(node.idname, "GeometryNodeGridDeactivateVoxels")) {
          if (!bke::node_find_socket(node, SOCK_IN, "Set Background Value"_ustr)) {
            bNodeSocket &input = version_node_add_socket(
                tree, node, SOCK_IN, "NodeSocketBool", "Set Background Value");
            input.default_value_typed<bNodeSocketValueBoolean>()->value = false;
          }
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 2)) {
    for (Mesh &mesh : bmain->meshes) {
      if (mesh.radial_symmetry[0] > 1 || mesh.radial_symmetry[1] > 1 ||
          mesh.radial_symmetry[2] > 1)
      {
        mesh.symmetry |= ME_SYMMETRY_RADIAL;
      }
    }
  }

  /* Tip roundness was added to many brush types in 5.4. Some brushes of these types
   * saved before this change stored a meaningless tip_roundness.*/
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 3)) {
    for (Brush &brush : bmain->brushes) {
      if (!(brush.ob_mode & OB_MODE_SCULPT)) {
        continue;
      }
      if (ELEM(brush.sculpt_brush_type,
               SCULPT_BRUSH_TYPE_BLOB,
               SCULPT_BRUSH_TYPE_CLAY,
               SCULPT_BRUSH_TYPE_CREASE,
               SCULPT_BRUSH_TYPE_DRAW,
               SCULPT_BRUSH_TYPE_DRAW_SHARP,
               SCULPT_BRUSH_TYPE_GRAB,
               SCULPT_BRUSH_TYPE_INFLATE,
               SCULPT_BRUSH_TYPE_LAYER,
               SCULPT_BRUSH_TYPE_NUDGE,
               SCULPT_BRUSH_TYPE_PINCH,
               SCULPT_BRUSH_TYPE_PLANE,
               SCULPT_BRUSH_TYPE_SCENE_PROJECT,
               SCULPT_BRUSH_TYPE_SLIDE_RELAX,
               SCULPT_BRUSH_TYPE_SMOOTH,
               SCULPT_BRUSH_TYPE_THUMB))
      {
        brush.tip_roundness = 1.0f;
        brush.tip_scale_x = 1.0f;
      }
    }
  }

  /* Default initialize proxy options.*/
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 4)) {
    for (Scene &scene : bmain->scenes) {
      scene.r.compositor_proxy_preview_scale = 50;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 7)) {
    version_float_socket_precision(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 8)) {
    for (bScreen &screen : bmain->screens) {
      for (ScrArea &area : screen.areabase) {
        for (SpaceLink &sl : area.spacedata) {
          if (sl.spacetype != SPACE_SEQ) {
            continue;
          }
          ListBaseT<ARegion> *regionbase = (area.spacedata.first() == &sl) ? &area.regionbase :
                                                                             &sl.regionbase;
          if (ARegion *timeline_region = BKE_region_find_in_listbase_by_type(regionbase,
                                                                             RGN_TYPE_WINDOW))
          {
            timeline_region->v2d.align &= ~V2D_ALIGN_NO_NEG_Y;
          }
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 9)) {
    for (Brush &brush : bmain->brushes) {
      if (brush.ob_mode & OB_MODE_TEXTURE_PAINT) {
        BKE_brush_init_mesh_automasking_settings(&brush);
      }
    }
    for (Scene &scene : bmain->scenes) {
      BKE_paint_mesh_automasking_settings_ensure(scene.toolsettings->imapaint.paint);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 10)) {
    for (Object &object : bmain->objects) {
      for (ModifierData &md : object.modifiers) {
        if (md.type == eModifierType_DataTransfer) {
          auto &dtmd = reinterpret_cast<DataTransferModifierData &>(md);
          /* Update when DT_TYPE_VCOL was saved (prior to eae36be372a6).
           * Nowadays, (1 << 16) is DT_TYPE_MPROPCOL_VERT so that can be checked for (but in
           * _isolation_, if this is set together with DT_TYPE_MLOOPCOL_VERT it could mean a user
           * chose to transfer "Colors" in the modifier "Vertex Data" and that should not
           * be overridden). */
          if (((dtmd.data_types & DT_TYPE_MPROPCOL_VERT) != 0) &&
              ((dtmd.data_types & DT_TYPE_MLOOPCOL_VERT) == 0))
          {
            dtmd.data_types |= DT_TYPE_MPROPCOL_LOOP | DT_TYPE_MLOOPCOL_LOOP;
          }
        }
      }
    }
  }

  /* Enable scene strip range for playback by default. */
  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 11)) {
    for (WorkSpace &workspace : bmain->workspaces) {
      workspace.flags |= WORKSPACE_USE_STRIP_SCENE_RANGE_FOR_PLAYBACK;
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 12)) {
    for (Brush &brush : bmain->brushes) {
      bke::brush::curves_ensure(brush);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 13)) {
    for (Brush &brush : bmain->brushes) {
      if (!brush.curve_plane_offset) {
        brush.curve_plane_offset = BKE_paint_default_curve();
      }
      if (!brush.curve_area_radius) {
        brush.curve_area_radius = BKE_paint_default_curve();
      }
      if (!brush.curve_flow) {
        brush.curve_flow = brush.paint_flags & BRUSH_PAINT_UNUSED_3 ?
                               BKE_paint_default_curve_inverted() :
                               BKE_paint_default_curve();
      }
      if (!brush.curve_wet_mix) {
        brush.curve_wet_mix = brush.paint_flags & BRUSH_PAINT_UNUSED_4 ?
                                  BKE_paint_default_curve_inverted() :
                                  BKE_paint_default_curve();
      }
      if (!brush.curve_wet_persistence) {
        brush.curve_wet_persistence = brush.paint_flags & BRUSH_PAINT_UNUSED_5 ?
                                          BKE_paint_default_curve_inverted() :
                                          BKE_paint_default_curve();
      }
      if (!brush.curve_density) {
        brush.curve_density = brush.paint_flags & BRUSH_PAINT_UNUSED_6 ?
                                  BKE_paint_default_curve_inverted() :
                                  BKE_paint_default_curve();
      }

      /* Pressure inversion is now handled by the pressure curves. */
      brush.paint_flags &= ~(BRUSH_PAINT_UNUSED_3 | BRUSH_PAINT_UNUSED_4 | BRUSH_PAINT_UNUSED_5 |
                             BRUSH_PAINT_UNUSED_6);
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 14)) {
    /* The brush tip angle is now stored on the brush instead of the texture slots. */
    for (Brush &brush : bmain->brushes) {
      brush.tip_settings.flags |= BRUSH_TIP_RAKE;
      if ((brush.mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) ||
          (brush.mask_mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM))
      {
        brush.tip_settings.flags |= BRUSH_TIP_RANDOM_ANGLE;
      }

      if (brush.mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) {
        brush.tip_settings.random_angle = brush.mtex.random_angle_legacy;
      }
      else if (brush.mask_mtex.brush_angle_mode_legacy & MTEX_ANGLE_RANDOM) {
        brush.tip_settings.random_angle = brush.mask_mtex.random_angle_legacy;
      }
      else {
        brush.tip_settings.random_angle = 2.0f * float(M_PI);
      }

      float tip_angle = 0.0f;
      if (brush.mtex.brush_map_mode != MTEX_MAP_MODE_STENCIL) {
        tip_angle = brush.mtex.rot_legacy;
      }
      /* Only texture paint used the texture mask slot. */
      if (tip_angle == 0.0f && brush.mask_mtex.brush_map_mode != MTEX_MAP_MODE_STENCIL &&
          brush.ob_mode & OB_MODE_TEXTURE_PAINT)
      {
        tip_angle = brush.mask_mtex.rot_legacy;
      }
      brush.tip_settings.angle = tip_angle;

      if (brush.mtex.brush_map_mode == MTEX_MAP_MODE_STENCIL) {
        brush.mtex.stencil_angle = brush.mtex.rot_legacy;
      }
      if (brush.mask_mtex.brush_map_mode == MTEX_MAP_MODE_STENCIL) {
        brush.mask_mtex.stencil_angle = brush.mask_mtex.rot_legacy;
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 15)) {
    FOREACH_NODETREE_BEGIN (bmain, tree, id) {
      for (bNode &node : tree->nodes) {
        for (ListBaseT<bNodeSocket> *sockets : {&node.inputs, &node.outputs}) {
          for (bNodeSocket &socket : *sockets) {
            if (socket.type != SOCK_CLOSURE) {
              continue;
            }
            if (socket.default_value) {
              continue;
            }
            socket.default_value = bke::socket_value_new(SOCK_CLOSURE, PROP_NONE);
          }
        }
      }
    }
    FOREACH_NODETREE_END;
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 18)) {
    version_shader_group_hide_value_to_default_input(*bmain);
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 19)) {
    for (Brush &brush : bmain->brushes) {
      if (brush.ob_mode & OB_MODE_SCULPT && ELEM(brush.sculpt_brush_type,
                                                 SCULPT_BRUSH_TYPE_SMEAR,
                                                 SCULPT_BRUSH_TYPE_DISPLACEMENT_SMEAR))
      {
        if (ELEM(brush.stroke_method, BRUSH_STROKE_ANCHORED, BRUSH_STROKE_DRAG_DOT)) {
          brush.stroke_method = BRUSH_STROKE_SPACE;
        }
      }
    }
  }

  if (!MAIN_VERSION_FILE_ATLEAST(bmain, 504, 20)) {
    /* Some Grease Pencil materials from older files can have use_nodes enabled but no node tree.
     * The 5.0 versioning skipped these materials, so create the default shader setup here. */
    for (Material &material : bmain->materials) {
      if (material.gp_style != nullptr && material.nodetree == nullptr) {
        version_material_add_default_shader_nodes(
            *bmain, material, RPT_("Versioning: Missing Grease Pencil Material Node Tree"));
      }
    }
  }

  /**
   * Always bump subversion in BKE_blender_version.h when adding versioning
   * code here, and wrap it inside a MAIN_VERSION_FILE_ATLEAST check.
   *
   * \note Keep this message at the bottom of the function.
   */
}

}  // namespace blender
