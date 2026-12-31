/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

/*
 * HOW TEXTURE NODES WORK
 *
 * In contrast to Shader nodes, which place a color into the output
 * stack when executed, Texture nodes place a TexDelegate* there. To
 * obtain a color value from this, a node further up the chain reads
 * the TexDelegate* from its input stack, and uses tex_call_delegate to
 * retrieve the color from the delegate.
 *
 * comments: (ton)
 *
 * This system needs recode, a node system should rely on the stack, and
 * callbacks for nodes only should evaluate their own node, not recursively go
 * over other previous ones.
 */

#include "DNA_node_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string.hh"

#include "BKE_node_runtime.hh"

#include "NOD_texture.h"

#include "node_texture_blur_math.hh"
#include "node_texture_profiler.hh"
#include "node_texture_util.hh"
#include "node_util.hh"
#include <optional>
#include <atomic>

namespace blender {

/* Cancellation of an in-flight evaluation. The pointer is owned by the consumer job (e.g.
 * wmJobWorkerStatus::stop) and is only read here. Workers inherit it when they enter the
 * materialization row callback; job threads set it around ntreeTexPreviewEval. */
static thread_local const bool *g_tex_eval_stop = nullptr;

bool tex_eval_is_cancelled()
{
  const bool *stop = g_tex_eval_stop;
  return stop != nullptr && *const_cast<const volatile bool *>(stop);
}

void tex_eval_set_cancel_source(const bool *stop)
{
  g_tex_eval_stop = stop;
}

const bool *tex_eval_get_cancel_source()
{
  return g_tex_eval_stop;
}

uint64_t tex_eval_grid_key(const void *owner,
                           const TexEvalGridKind kind,
                           const int px,
                           const int py,
                           const int grid_width,
                           const int grid_height,
                           const int resolution_x,
                           const int resolution_y,
                           const int cfra,
                           const float z_offset)
{
  uint64_t hash = 1469598103934665603ULL;
  auto mix = [&](const uint64_t value) {
    hash ^= value;
    hash *= 1099511628211ULL;
  };
  mix(uint64_t(reinterpret_cast<uintptr_t>(owner)));
  mix(uint64_t(uint32_t(kind)));
  mix(uint64_t(uint32_t(px)) | (uint64_t(uint32_t(py)) << 32));
  mix(uint64_t(uint32_t(grid_width)) | (uint64_t(uint32_t(grid_height)) << 32));
  mix(uint64_t(uint32_t(resolution_x)) | (uint64_t(uint32_t(resolution_y)) << 32));
  mix(uint64_t(uint32_t(cfra)));
  uint32_t z_bits = 0;
  memcpy(&z_bits, &z_offset, sizeof(z_bits));
  mix(uint64_t(z_bits));
  return hash;
}

std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_get(TexEvalCache *cache,
                                                           const void *owner,
                                                           const TexEvalGridKind kind,
                                                           const int width,
                                                           const int height,
                                                           const int resolution_x,
                                                           const int resolution_y,
                                                           const int cfra,
                                                           const float z_offset,
                                                           const TexEvalGridFill &fill,
                                                           const int channels)
{
  if (cache == nullptr || width <= 0 || height <= 0 || channels <= 0) {
    return nullptr;
  }
  const uint64_t key = tex_eval_grid_key(
      owner, kind, 0, 0, width, height, resolution_x, resolution_y, cfra, z_offset);
  std::shared_ptr<TexEvalGridSlot> slot;
  {
    std::lock_guard lock(cache->grid_mutex);
    auto &existing = cache->grid_slots[key];
    if (existing == nullptr) {
      existing = std::make_shared<TexEvalGridSlot>();
    }
    slot = existing;
  }
  std::lock_guard slot_lock(slot->mutex);
  if (slot->buffer != nullptr) {
    return slot->buffer;
  }
  auto buffer = std::make_shared<TexEvalGridBuffer>();
  buffer->width = width;
  buffer->height = height;
  buffer->channels = channels;
  buffer->values.resize(size_t(width) * size_t(height) * size_t(channels));
  if (!fill(buffer->values)) {
    return nullptr;
  }
  slot->buffer = buffer;
  return buffer;
}

std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_get_or_local(
    const TexParams *params,
    bNode *node,
    const TexEvalGridKind kind,
    const int width,
    const int height,
    const int channels,
    const TexEvalGridFill &fill)
{
  if (auto cached = tex_eval_grid_get(params->eval_cache,
                                     node,
                                     kind,
                                     width,
                                     height,
                                     params->resolution_x,
                                     params->resolution_y,
                                     params->cfra,
                                     params->co[2],
                                     fill,
                                     channels))
  {
    return cached;
  }
  if (tex_eval_is_cancelled() || width <= 0 || height <= 0 || channels <= 0) {
    return nullptr;
  }
  auto buffer = std::make_shared<TexEvalGridBuffer>();
  buffer->width = width;
  buffer->height = height;
  buffer->channels = channels;
  buffer->values.assign(size_t(width) * size_t(height) * size_t(channels), 0.0f);
  if (!fill(buffer->values)) {
    return nullptr;
  }
  return buffer;
}

std::shared_ptr<const TexEvalGridBuffer> tex_eval_grid_materialize_rgba(const TexParams *params,
                                                                    bNode *node,
                                                                    bNodeStack *in,
                                                                    const short thread,
                                                                    const int width,
                                                                    const int height)
{
  const TexEvalGridFill fill = [&](std::vector<float> &values) -> bool {
    for (int py = 0; py < height; py++) {
      if (tex_eval_is_cancelled()) {
        return false;
      }
      for (int px = 0; px < width; px++) {
        float co[3];
        co[0] = texture_blur::grid_coordinate(px, width);
        co[1] = texture_blur::grid_coordinate(py, height);
        co[2] = params->co[2];
        TexParams np = *params;
        np.co = co;
        np.previewco = co;
        float rgba[4];
        tex_input_rgba(rgba, in, &np, thread);
        const size_t base = (size_t(py) * size_t(width) + size_t(px)) * 4;
        for (int c = 0; c < 4; c++) {
          values[base + c] = rgba[c];
        }
      }
    }
    return true;
  };
  return tex_eval_grid_get_or_local(
      params, node, TEX_EVAL_GRID_RGBA, width, height, 4, fill);
}

bool tex_node_poll_default(const bke::bNodeType * /*ntype*/,
                           const bNodeTree *ntree,
                           const char **r_disabled_hint)
{
  if (!STREQ(ntree->idname, "TextureNodeTree")) {
    *r_disabled_hint = RPT_("Not a texture node tree");
    return false;
  }
  return true;
}

bool tex_node_poll_hidden(const bke::bNodeType * /*ntype*/,
                          const bNodeTree * /*ntree*/,
                          const char **r_disabled_hint)
{
  *r_disabled_hint = RPT_("Legacy texture node");
  return false;
}

void tex_node_type_base(bke::bNodeType *ntype,
                        UString idname,
                        const std::optional<int16_t> legacy_type)
{
  bke::node_type_base(*ntype, idname, legacy_type);

  ntype->poll = tex_node_poll_default;
  ntype->insert_link = node_insert_link_default;
}

thread_local std::vector<TexProfilerGroup> tex_profiler_cpu_groups;

static void tex_call_delegate(TexDelegate *dg, float *out, TexParams *params, short thread)
{
  if (tex_eval_is_cancelled()) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    return;
  }
  if (dg->node->runtime->need_exec) {
    TexProfilerSession *prof_session = tex_profiler_get_thread_session();
    if (prof_session != nullptr) {
      const char *key = dg->profiler_key.c_str();
      tex_profiler_auto_node_begin(key, dg->node->name, dg->node->idname);
      tex_profiler_node_add_evaluation(prof_session, key, 1, false);
      tex_profiler_node_add_samples(prof_session,
                                    key,
                                    1,
                                    params ? params->resolution_x : 0,
                                    params ? params->resolution_y : 0);
      dg->fn(out, params, dg->node, dg->in, thread);
      const double ms = tex_profiler_auto_node_end(key, TEX_PROF_BACKEND_CPU);
      for (const auto &group : dg->profiler_groups) {
        tex_profiler_add_group_time(prof_session, group, ms, TEX_PROF_BACKEND_CPU, false);
      }
      return;
    }
    dg->fn(out, params, dg->node, dg->in, thread);
  }
}

static void tex_input(float *out, int num, bNodeStack *in, TexParams *params, short thread)
{
  if (tex_eval_is_cancelled()) {
    memset(out, 0, size_t(num) * sizeof(float));
    return;
  }
  TexDelegate *dg = static_cast<TexDelegate *>(in->data);
  if (dg) {
    tex_call_delegate(dg, in->vec, params, thread);

    if (in->hasoutput && ELEM(in->sockettype, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN)) {
      in->vec[1] = in->vec[2] = in->vec[0];
    }
  }
  memcpy(out, in->vec, num * sizeof(float));
}

void tex_sdf_output_socket_init(bNodeSocket *socket)
{
  node_sock_label(socket, N_("SDF"));
  socket->color_override = SOCK_COLOR_OVERRIDE_SDF;
}

bool tex_generator_invert_get(const bNode *node)
{
  const NodeTexBase *base = static_cast<const NodeTexBase *>(node->storage);
  return base != nullptr && base->invert != 0;
}

void tex_input_vec(float *out, bNodeStack *in, TexParams *params, short thread)
{
  tex_input(out, 3, in, params, thread);
}

void tex_input_rgba(float *out, bNodeStack *in, TexParams *params, short thread)
{
  tex_input(out, 4, in, params, thread);

  if (in->hasoutput && ELEM(in->sockettype, SOCK_FLOAT, SOCK_INT, SOCK_BOOLEAN)) {
    out[1] = out[2] = out[0];
    out[3] = 1;
  }

  if (in->hasoutput && in->sockettype == SOCK_VECTOR) {
    out[0] = out[0] * 0.5f + 0.5f;
    out[1] = out[1] * 0.5f + 0.5f;
    out[2] = out[2] * 0.5f + 0.5f;
    out[3] = 1;
  }
}

void tex_input_channel(float *out,
                       bNodeStack *in,
                       const eNodeSocketDatatype target_type,
                       TexParams *params,
                       short thread)
{
  eNodeSocketDatatype source_type = eNodeSocketDatatype(in->sockettype);
  if (ELEM(source_type, SOCK_INT, SOCK_BOOLEAN)) {
    /* Integer and boolean sockets travel through the float stack as scalars. */
    source_type = SOCK_FLOAT;
  }
  float src[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  tex_input(src, 4, in, params, thread);

  const eNodeSocketDatatype normalized_target = ELEM(target_type, SOCK_INT, SOCK_BOOLEAN) ?
                                                    SOCK_FLOAT :
                                                    target_type;
  switch (normalized_target) {
    case SOCK_FLOAT: {
      float value;
      if (source_type == SOCK_RGBA) {
        value = (src[0] + src[1] + src[2]) / 3.0f;
      }
      else {
        value = src[0];
      }
      if (target_type == SOCK_INT) {
        value = float(int(value));
      }
      else if (target_type == SOCK_BOOLEAN) {
        value = (value != 0.0f) ? 1.0f : 0.0f;
      }
      out[0] = out[1] = out[2] = value;
      out[3] = 1.0f;
      break;
    }
    case SOCK_VECTOR:
      if (source_type == SOCK_FLOAT) {
        out[0] = out[1] = out[2] = src[0];
      }
      else if (source_type == SOCK_RGBA) {
        copy_v3_v3(out, src);
      }
      else {
        copy_v3_v3(out, src);
      }
      out[3] = 1.0f;
      break;
    default:
      if (source_type == SOCK_FLOAT) {
        out[0] = out[1] = out[2] = src[0];
        out[3] = 1.0f;
      }
      else if (source_type == SOCK_VECTOR) {
        out[0] = src[0] * 0.5f + 0.5f;
        out[1] = src[1] * 0.5f + 0.5f;
        out[2] = src[2] * 0.5f + 0.5f;
        out[3] = 1.0f;
      }
      else {
        copy_v4_v4(out, src);
      }
      break;
  }
}

float tex_input_value(bNodeStack *in, TexParams *params, short thread)
{
  float out[4];
  tex_input_vec(out, in, params, thread);
  return out[0];
}

bool tex_socket_is_connected(const bNodeSocket *socket)
{
  if (socket == nullptr || socket->link == nullptr) {
    return false;
  }
  const bNodeLink *link = socket->link;
  return !(link->flag & NODE_LINK_MUTED) && link->fromnode != nullptr &&
         link->fromsock != nullptr;
}

void params_from_cdata(TexParams *out, TexCallData *in)
{
  out->co = in->co;
  out->previewco = in->co;
  out->cfra = in->cfra;
  out->mtex = in->mtex;
  out->eval_cache = in->eval_cache;
}

void tex_output(bNode *node,
                bNodeExecData * /*execdata*/,
                bNodeStack **in,
                bNodeStack *out,
                TexFn texfn,
                TexCallData *cdata)
{
  TexDelegate *dg;

  if (node->is_muted()) {
    /* do not add a delegate if the node is muted */
    return;
  }
  if (out == nullptr) {
    /* Non-stack socket types (String, Menu). Their value lives on the socket default. */
    return;
  }

  if (!out->data) {
    /* Freed in tex_end_exec (node.cc) */
    dg = MEM_new<TexDelegate>("tex delegate");
    out->data = dg;
  }
  else {
    dg = static_cast<TexDelegate *>(out->data);
  }

  dg->profiler_groups = tex_profiler_cpu_groups;
  if (tex_profiler_get_thread_session()) {
    dg->profiler_key = "node";
    for (const auto &group : dg->profiler_groups) {
      dg->profiler_key += group.key.substr(group.key.rfind(':'));
    }
    dg->profiler_key += ":" + std::to_string(node->identifier);
  }
  dg->cdata = cdata;
  dg->fn = texfn;
  dg->node = node;
  memcpy(dg->in, in, MAX_SOCKET * sizeof(bNodeStack *));
  dg->type = out->sockettype;
}

void ntreeTexCheckCyclics(bNodeTree *ntree)
{
  for (bNode &node : ntree->nodes) {

    if (node.type_legacy == TEX_NODE_TEXTURE && node.id) {
      /* custom2 stops the node from rendering */
      if (node.custom1) {
        node.custom2 = 1;
        node.custom1 = 0;
      }
      else {
        Tex *tex = id_cast<Tex *>(node.id);

        node.custom2 = 0;

        node.custom1 = 1;
        if (tex->type == TEX_NODES && tex->nodetree) {
          ntreeTexCheckCyclics(tex->nodetree);
        }
        node.custom1 = 0;
      }
    }
  }
}

}  // namespace blender
