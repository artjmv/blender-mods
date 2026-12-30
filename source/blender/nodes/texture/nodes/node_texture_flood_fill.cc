/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Flood Fill for the Texture Node Editor (task REG01).
 *
 * Sockets:
 * - Mask (Float): scalar mask (red channel for Color/Vector links).
 * - Threshold (Float): a pixel is foreground when Mask > Threshold (strict comparison).
 * - Region (Float): 0 for background pixels, otherwise `root + 1` where `root` is the smallest
 *   row-major linear pixel index of the connected foreground region containing the pixel.
 *
 * Properties:
 * - connectivity: 4 (orthogonal neighbours) or 8 (orthogonal + diagonal neighbours).
 * - tileable: wraps both axes modulo the image size (toroidal connected components);
 *   otherwise regions are clipped to the image rectangle.
 *
 * Backends:
 * - CPU (`evaluate` below): per-coordinate connected-component labelling on the 1024 reference
 *   grid or the consumer resolution, using `node_texture_flood_fill_math.hh`.
 * - GPU compute: classified `OpClass::Global`. The dispatcher runs an initialization stage
 *   (label = pixel index + 1 for foreground pixels) followed by an iterative min-label
 *   propagation with pointer jumping on scratch label textures until convergence.
 * - Materials EEVEE/Cycles: no pixel grid, rejected until GPU06 materialization, like
 *   COM01/COM02/COM03/DST01.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>

#include "BKE_node.hh"

#include "DNA_texture_types.h"

#include "RNA_access.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_blur_math.hh"
#include "node_texture_flood_fill_math.hh"
#include "NOD_socket_declarations.hh"

#include "node_texture_util.hh"

namespace blender {
namespace texture_flood_fill_node {

using texture_flood_fill::Connectivity;

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_FLOAT, N_("Mask"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {SOCK_FLOAT, N_("Threshold"), 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    /* Menu socket: item values are the neighbour counts (4 orthogonal / 8 +diagonals),
     * independent of their order in the menu. */
    {SOCK_MENU, N_("Connectivity"), 4.0f, 0.0f, 0.0f, 0.0f, 4.0f, 8.0f, PROP_NONE},
    {SOCK_BOOLEAN, N_("Tileable"), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, PROP_NONE},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_FLOAT, N_("Region")},
    {SOCK_VECTOR, N_("BBox Size")},
    {SOCK_VECTOR, N_("BBox Min")},
    {SOCK_VECTOR, N_("BBox Max")},
    {SOCK_VECTOR, N_("Root Position")},
    {SOCK_FLOAT, N_("Area")},
    {SOCK_FLOAT, N_("Index")},
    {SOCK_VECTOR, N_("Local UV")},
    {SOCK_VECTOR, N_("BBox Center")},
    {SOCK_FLOAT, N_("Normalized Area")},
    {SOCK_FLOAT, N_("Aspect Ratio")},
    {SOCK_FLOAT, N_("Region Count")},
    {SOCK_FLOAT, N_("Dense Region Index")},
    {SOCK_VECTOR, N_("Centroid")},
    {SOCK_FLOAT, N_("Fill Ratio")},
    {-1, ""},
};

/* `custom1` low bit holds the connectivity enum, `custom2` bit 0 is TEX_TILE_ON. */

static int connectivity_of(const bNode *node)
{
  return texture_flood_fill::unpack_connectivity(node->custom1);
}

/* One global analysis per evaluation pass (shared via TexEvalCache when available). The mask
 * and a per-pixel threshold are sampled once per grid cell, so a linked Threshold classifies
 * each pixel coherently. Without a pass cache (classic per-pixel callers) the analysis is
 * built locally per call: correct, just not shared. */
static std::shared_ptr<const texture_flood_fill::FloodFillData> get_analysis(TexParams *p,
                                                                               bNode *node,
                                                                               bNodeStack **in,
                                                                               short thread,
                                                                               int &width_out,
                                                                               int &height_out)
{
  using namespace texture_flood_fill;
  const int width = texture_blur::grid_extent(p->resolution_x);
  const int height = texture_blur::grid_extent(p->resolution_y);
  width_out = width;
  height_out = height;
  /* One build per node per pass: claim a slot under the lock; waiters block on its future
   * (not on the lock) while the builder samples the grid once. The build follows upstream
   * edges only, so waiters can never deadlock the builder (node graph is a DAG). */
  std::shared_ptr<FloodFillAnalysisSlot> slot;
  if (p->eval_cache) {
    std::unique_lock<std::recursive_mutex> lock(p->eval_cache->flood_fill_mutex);
    auto it = p->eval_cache->flood_fill_analyses.find(node);
    if (it != p->eval_cache->flood_fill_analyses.end()) {
      return it->second;
    }
    auto sit = p->eval_cache->flood_fill_slots.find(node);
    if (sit != p->eval_cache->flood_fill_slots.end()) {
      const auto future = sit->second->future;
      lock.unlock();
      return future.get();
    }
    slot = std::make_shared<FloodFillAnalysisSlot>();
    p->eval_cache->flood_fill_slots[node] = slot;
  }
  /* Connectivity (Menu input 2: value 4 or 8 neighbours) and Tileable (Boolean
   * input 3) are the single controls, directly or through a node group. */
  const bool eight_connected = in != nullptr && in[2] != nullptr &&
                               tex_input_value(in[2], p, thread) > 6.0f;
  const bool tileable = in != nullptr && in[3] != nullptr &&
                        tex_input_value(in[3], p, thread) > 0.5f;
  const int64_t count = int64_t(width) * height;
  std::vector<uint8_t> foreground(size_t(count), 0);
  /* Serial sampling on the caller's own thread id: upstream nodes keep per-thread scratch
   * stacks indexed by this id, so foreign worker threads corrupt sampled values. The build
   * still happens once per pass (slot/promise above); upstream grid caches keep it ~1 s. */
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      float co[3];
      co[0] = texture_blur::grid_coordinate(x, width);
      co[1] = texture_blur::grid_coordinate(y, height);
      co[2] = p->co[2];
      TexParams np = *p;
      np.co = co;
      np.previewco = co;
      np.eval_cache = p->eval_cache;
      float rgba[4];
      tex_input_rgba(rgba, in[0], &np, thread);
      const float thr = tex_input_value(in[1], &np, thread);
      foreground[size_t(int64_t(y) * width + x)] = (rgba[0] > thr) ? 1 : 0; /* NaN -> bg */
    }
  }
  auto data = std::make_shared<FloodFillData>(
      analyze(foreground, width, height, eight_connected, tileable));
  if (p->eval_cache) {
    {
      std::lock_guard<std::recursive_mutex> lock(p->eval_cache->flood_fill_mutex);
      p->eval_cache->flood_fill_analyses[node] = data;
    }
    if (slot) {
      slot->promise.set_value(data);
    }
  }
  return data;
}

struct Ctx {
  std::shared_ptr<const texture_flood_fill::FloodFillData> data;
  const texture_flood_fill::RegionInfo *info = nullptr;
  int w = 0, h = 0, cx = 0, cy = 0;
};

static Ctx get_ctx(TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  Ctx c;
  c.data = get_analysis(p, node, in, thread, c.w, c.h);
  c.cx = texture_blur::grid_index(p->co[0], c.w);
  c.cy = texture_blur::grid_index(p->co[1], c.h);
  if (c.data && c.w > 0 && c.h > 0 && c.cx >= 0 && c.cx < c.w && c.cy >= 0 && c.cy < c.h) {
    const int64_t label = c.data->labels[size_t(int64_t(c.cy) * c.w + c.cx)];
    if (label > 0) {
      c.info = c.data->find(label);
    }
  }
  return c;
}

static float pos01(const int idx, const int extent)
{
  return texture_blur::grid_coordinate(idx, extent);
}

static void evaluate(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->label) : 0.0f;
}

static void evaluate_bbox_size(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->size_x) / float(c.w) : 0.0f;
  out[1] = c.info ? float(c.info->size_y) / float(c.h) : 0.0f;
  out[2] = 0.0f;
}

static void evaluate_bbox_min(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? pos01(c.info->min_x, c.w) : 0.0f;
  out[1] = c.info ? pos01(c.info->min_y, c.h) : 0.0f;
  out[2] = 0.0f;
}

static void evaluate_bbox_max(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  if (!c.info) { out[0] = out[1] = out[2] = 0.0f; return; }
  int mx = c.info->min_x + c.info->size_x - 1, my = c.info->min_y + c.info->size_y - 1;
  if (c.data->tileable) { mx %= c.w; my %= c.h; }
  out[0] = pos01(mx, c.w);
  out[1] = pos01(my, c.h);
  out[2] = 0.0f;
}

static void evaluate_root(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? pos01(c.info->root_x, c.w) : 0.0f;
  out[1] = c.info ? pos01(c.info->root_y, c.h) : 0.0f;
  out[2] = 0.0f;
}

static void evaluate_area(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->area) : 0.0f;
}

/* Normalized linear root position: (label-1)/(W*H) in [0,1). NOT a dense region index. */
static void evaluate_index(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->label - 1) / float(int64_t(c.w) * c.h) : 0.0f;
}

static void evaluate_local_uv(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  if (!c.info) { out[0] = out[1] = out[2] = 0.0f; return; }
  int ox = c.cx - c.info->min_x, oy = c.cy - c.info->min_y;
  if (c.data->tileable) { ox %= c.w; if (ox < 0) ox += c.w; oy %= c.h; if (oy < 0) oy += c.h; }
  out[0] = (float(ox) + 0.5f) / float(c.info->size_x);
  out[1] = (float(oy) + 0.5f) / float(c.info->size_y);
  out[2] = 0.0f;
}

static void evaluate_bbox_center(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  if (!c.info) { out[0] = out[1] = out[2] = 0.0f; return; }
  /* Center in unwrapped pixel space, mapped to [-1,1] via the canonical origin pixel. */
  const double cxu = double(c.info->min_x) + 0.5 * (double(c.info->size_x) - 1.0);
  const double cyu = double(c.info->min_y) + 0.5 * (double(c.info->size_y) - 1.0);
  auto to_pos = [](const double u, const int extent) {
    double w = std::fmod(u, double(extent));
    if (w < 0) w += extent;
    /* nearest pixel-center coordinate (bbox center of even sizes falls between centers) */
    return float(-1.0 + (w + 0.5) * (2.0 / double(extent)));
  };
  out[0] = to_pos(cxu, c.w);
  out[1] = to_pos(cyu, c.h);
  out[2] = 0.0f;
}

static void evaluate_normalized_area(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(double(c.info->area) / (double(c.w) * double(c.h))) : 0.0f;
}

/* Aspect ratio in pixel space: size_x / size_y (1.0 for square pixel regions). */
static void evaluate_aspect(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->size_x) / float(c.info->size_y) : 0.0f;
}

/* Global constant over foreground pixels: total region count (background returns 0). */
static void evaluate_region_count(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.data->region_count()) : 0.0f;
}

static void evaluate_dense_index(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(c.info->dense_index) : 0.0f;
}

static void evaluate_centroid(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  if (!c.info) { out[0] = out[1] = out[2] = 0.0f; return; }
  out[0] = float(-1.0 + (c.info->centroid_x + 0.5) * (2.0 / double(c.w)));
  out[1] = float(-1.0 + (c.info->centroid_y + 0.5) * (2.0 / double(c.h)));
  out[2] = 0.0f;
}

static void evaluate_fill_ratio(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  const Ctx c = get_ctx(p, node, in, thread);
  out[0] = c.info ? float(double(c.info->area) / (double(c.info->size_x) * double(c.info->size_y))) : 0.0f;
}

static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  TexCallData *call_data = static_cast<TexCallData *>(data);
  tex_output(node, execdata, in, out[0], evaluate, call_data);
  tex_output(node, execdata, in, out[1], evaluate_bbox_size, call_data);
  tex_output(node, execdata, in, out[2], evaluate_bbox_min, call_data);
  tex_output(node, execdata, in, out[3], evaluate_bbox_max, call_data);
  tex_output(node, execdata, in, out[4], evaluate_root, call_data);
  tex_output(node, execdata, in, out[5], evaluate_area, call_data);
  tex_output(node, execdata, in, out[6], evaluate_index, call_data);
  tex_output(node, execdata, in, out[7], evaluate_local_uv, call_data);
  tex_output(node, execdata, in, out[8], evaluate_bbox_center, call_data);
  tex_output(node, execdata, in, out[9], evaluate_normalized_area, call_data);
  tex_output(node, execdata, in, out[10], evaluate_aspect, call_data);
  tex_output(node, execdata, in, out[11], evaluate_region_count, call_data);
  tex_output(node, execdata, in, out[12], evaluate_dense_index, call_data);
  tex_output(node, execdata, in, out[13], evaluate_centroid, call_data);
  tex_output(node, execdata, in, out[14], evaluate_fill_ratio, call_data);
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(texture_flood_fill::pack_properties(int(Connectivity::Four)));
  node->custom2 = 0;
}

static void update(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = int16_t(texture_flood_fill::pack_properties(
      texture_flood_fill::unpack_connectivity(node->custom1)));
  /* No socket->property sync here: when the Connectivity/Tileable inputs are unlinked
   * the UI properties remain authoritative (see get_analysis()). */
}


static const EnumPropertyItem connectivity_items[] = {
    {4, "FOUR", 0, N_("4"), N_("Connect orthogonal neighbours only")},
    {8, "EIGHT", 0, N_("8"), N_("Connect orthogonal and diagonal neighbours")},
};

static void declare(nodes::NodeDeclarationBuilder &b)
{
  b.add_input<nodes::decl::Float>("Mask"_ustr).default_value(0.0f);
  b.add_input<nodes::decl::Float>("Threshold"_ustr).default_value(0.5f).min(0.0f).max(1.0f);
  b.add_input<nodes::decl::Menu>("Connectivity"_ustr)
      .default_value(nodes::MenuValue(4))
      .static_items(connectivity_items)
      .description("Neighbour count: 4 orthogonal, 8 also diagonal");
  b.add_input<nodes::decl::Bool>("Tileable"_ustr)
      .default_value(false)
      .description("Wrap across the tile boundaries");
  b.add_output<nodes::decl::Float>("Region"_ustr);
  b.add_output<nodes::decl::Vector>("BBox Size"_ustr);
  b.add_output<nodes::decl::Vector>("BBox Min"_ustr);
  b.add_output<nodes::decl::Vector>("BBox Max"_ustr);
  b.add_output<nodes::decl::Vector>("Root Position"_ustr);
  b.add_output<nodes::decl::Float>("Area"_ustr);
  b.add_output<nodes::decl::Float>("Index"_ustr);
  b.add_output<nodes::decl::Vector>("Local UV"_ustr);
  b.add_output<nodes::decl::Vector>("BBox Center"_ustr);
  b.add_output<nodes::decl::Float>("Normalized Area"_ustr);
  b.add_output<nodes::decl::Float>("Aspect Ratio"_ustr);
  b.add_output<nodes::decl::Float>("Region Count"_ustr);
  b.add_output<nodes::decl::Float>("Dense Region Index"_ustr);
  b.add_output<nodes::decl::Vector>("Centroid"_ustr);
  b.add_output<nodes::decl::Float>("Fill Ratio"_ustr);
}

}  // namespace texture_flood_fill_node

void register_node_type_tex_flood_fill()
{
  using namespace texture_flood_fill_node;
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeFloodFill"_ustr, TEX_NODE_FLOOD_FILL);
  ntype.ui_name = "Bucket Fill Core";
  ntype.ui_description = "Bucket Fill data (Region, BBox, Root, Area) to build effects with nodes";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = texture_flood_fill_node::declare;
  ntype.default_width = 180;
  ntype.initfunc = init;
  ntype.updatefunc = update;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;

  bke::node_register_type(ntype);
}

}  // namespace blender
