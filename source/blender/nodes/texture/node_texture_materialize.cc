/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Materialization of published Texture Node Tree outputs into generated float images.
 *
 * EEVEE and Cycles consume these images with their native image sampler instead of
 * translating every classic/multipass texture node into a shader graph. The images are cached
 * per output, resolution, frame and graph state, updated in place when stale and owned by this
 * module until the texture is released.
 */

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_math_base_c.hh"
#include "BLI_math_color_c.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"
#include "BLI_threads.hh"
#include "BLI_time.hh"
#include "CLG_log.h"
#include "MEM_guardedalloc.h"

#include "BKE_image.hh"
#include "BKE_image_gpu.hh"
#include "BKE_lib_id.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_texture.h"

#include "DEG_depsgraph_query.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_interp.hh"

#include "NOD_texture.h"
#include "NOD_texture_publish.hh"
#include "BKE_global.hh"
#include "DEG_depsgraph.hh"

#include "node_exec.hh"
#include "node_texture_gpu.hh"
#include "node_texture_gpu_integration.hh"
#include "node_texture_profiler.hh"
#include "node_texture_util.hh"

namespace blender {

CLG_LOGREF_DECLARE_GLOBAL(LOG_TEXTURE_EVAL, "texture.eval");

/* Only materialization-facing consumers publish the legacy single-slot runtime diagnostics on
 * Tex.runtime. Shader (EEVEE/Cycles) and modifier consumers keep independent diagnostics in the
 * profiler so they never overwrite what the Viewer or Image Editor last reported. */
static bool materialize_consumer_owns_runtime_stats()
{
  const char *consumer = tex_profiler_get_thread_consumer();
  if (consumer == nullptr || consumer[0] == '\0') {
    return true;
  }
  for (const char *allowed : {"Preview", "Viewer", "Materialization", "Texture Evaluation",
                              "Output", "Bake"})
  {
    if (strstr(consumer, allowed) != nullptr) {
      return true;
    }
  }
  return false;
}

/* Geometry Nodes evaluates copied ID data-blocks. Cache ownership must follow the original Tex
 * data-block so deleting or editing it releases/invalidates the entries created while sampling an
 * evaluated copy. */
static const Tex *materialize_original_texture(const Tex &texture)
{
  const ID *original = DEG_get_original_id(&texture.id);
  if (original != nullptr && GS(original->name) == ID_TE) {
    return reinterpret_cast<const Tex *>(original);
  }
  return &texture;
}

struct MaterializeEntry {
  const Tex *texture = nullptr;
  int output_identifier = 0;
  int backend_setting = TEX_EVAL_BACKEND_AUTO;
  uint64_t tree_state = 0;
  int width = 0;
  int height = 0;
  int cfra = 1;
  float z_offset = 0.0f;
  Image *image = nullptr;
  ImageUser *image_user = nullptr;
  uint8_t backend_used = TEX_EVAL_USED_NONE;
  int fallback_reason = TEX_EVAL_FALLBACK_NONE;
  /* Diagnostics of the evaluation that produced the cached payload. */
  TexEvalStats eval_stats;
  uint64_t payload_bytes = 0;
  TexOutputContract sampling;
  uint64_t contract_digest = 0;
  bool dirty = false;
};

struct OutputRequest {
  const Tex *texture;
  int identifier;
  uint64_t state;
  int frame;
  uint64_t serial;
  std::string consumer;
  int width;
  int height;
  float z_offset;
  int backend_setting;
  /* Capture was active when the consumer requested this output. The background job uses it to
   * still record its evaluation if Capture is stopped before the worker starts. */
  bool profile;
};

struct MaterializeCache {
  uint64_t serial = 0;
  std::vector<OutputRequest> requests;
  std::recursive_mutex mutex;
  std::vector<MaterializeEntry *> entries;
  TexMaterializeCacheStats stats;
};

/* A localized preview owns its generated image until the pixels have been copied.
 * Never hold the shared material mutex across an isolated worker evaluation. */
static thread_local MaterializeCache *preview_cache = nullptr;

static MaterializeCache &materialize_cache()
{
  static MaterializeCache cache;
  return cache;
}

static uint64_t materialize_mix_u64(uint64_t hash, const uint64_t value)
{
  hash ^= value;
  hash *= 1099511628211ULL;
  return hash;
}

static uint64_t materialize_image_content_hash(const Image &ima)
{
  const std::string content_hash = tex_gpu_integration::tex_image_content_hash(ima);
  uint64_t hash = 14695981039346656037ULL;
  hash = materialize_mix_u64(hash, uint64_t(reinterpret_cast<uintptr_t>(&ima)));
  for (const unsigned char byte : content_hash) {
    hash ^= uint64_t(byte);
    hash *= 1099511628211ULL;
  }
  return hash;
}

static void materialize_collect_image_state(
    const bNodeTree &ntree,
    std::unordered_set<const bNodeTree *> &visited_trees,
    std::unordered_map<const Image *, uint64_t> &image_hashes,
    uint64_t &hash)
{
  if (!visited_trees.insert(&ntree).second) {
    return;
  }
  for (const bNode &node : ntree.nodes) {
    if (node.id == nullptr) {
      continue;
    }
    const ID *id = node.id;
    if (node.type_legacy == TEX_NODE_IMAGE && GS(id->name) == ID_IM) {
      const Image *ima = id_cast<const Image *>(id);
      if (ima == nullptr) {
        continue;
      }
      uint64_t image_hash = 0;
      auto existing = image_hashes.find(ima);
      if (existing == image_hashes.end()) {
        image_hash = materialize_image_content_hash(*ima);
        image_hashes.emplace(ima, image_hash);
      }
      else {
        image_hash = existing->second;
      }
      hash = materialize_mix_u64(hash, uint64_t(uint32_t(node.identifier)));
      hash = materialize_mix_u64(hash, image_hash);
      hash = materialize_mix_u64(hash, uint64_t(uint32_t(ima->source)));
      hash = materialize_mix_u64(hash, uint64_t(uint32_t(ima->alpha_mode)));
    }
    else if (GS(id->name) == ID_NT) {
      const bNodeTree *group = id_cast<const bNodeTree *>(id);
      if (group != nullptr) {
        materialize_collect_image_state(*group, visited_trees, image_hashes, hash);
      }
    }
    else if (node.type_legacy == TEX_NODE_TEXTURE && GS(id->name) == ID_TE) {
      const Tex *nested = id_cast<const Tex *>(id);
      if (nested != nullptr && nested->use_nodes && nested->nodetree != nullptr) {
        materialize_collect_image_state(*nested->nodetree, visited_trees, image_hashes, hash);
      }
    }
  }
}

static uint64_t materialize_image_dependency_state(const bNodeTree &ntree)
{
  std::unordered_set<const bNodeTree *> visited_trees;
  std::unordered_map<const Image *, uint64_t> image_hashes;
  uint64_t hash = 0x51ed270b9e2c61f7ULL;
  materialize_collect_image_state(ntree, visited_trees, image_hashes, hash);
  return hash;
}

static bool materialize_tree_depends_on_recursive(
    const bNodeTree &ntree,
    const bNodeTree *dependency,
    std::unordered_set<const bNodeTree *> &visited)
{
  if (&ntree == dependency) {
    return true;
  }
  if (!visited.insert(&ntree).second) {
    return false;
  }
  for (const bNode &node : ntree.nodes) {
    if (node.id == nullptr) {
      continue;
    }
    if (GS(node.id->name) == ID_NT) {
      const bNodeTree *group = id_cast<const bNodeTree *>(node.id);
      if (group != nullptr &&
          materialize_tree_depends_on_recursive(*group, dependency, visited))
      {
        return true;
      }
    }
    else if (node.type_legacy == TEX_NODE_TEXTURE && GS(node.id->name) == ID_TE) {
      const Tex *nested = id_cast<const Tex *>(node.id);
      if (nested != nullptr && nested->use_nodes && nested->nodetree != nullptr &&
          materialize_tree_depends_on_recursive(*nested->nodetree, dependency, visited))
      {
        return true;
      }
    }
  }
  return false;
}

static void entry_discard_payload(MaterializeCache &cache, MaterializeEntry *entry)
{
  if (entry == nullptr || entry->image == nullptr) {
    return;
  }
  BKE_image_free_gpu_texture_caches(entry->image);
  BKE_image_free_buffers(entry->image);
  cache.stats.live_bytes -= entry->payload_bytes;
  cache.stats.buffer_releases++;
  cache.stats.invalidations++;
  entry->payload_bytes = 0;
  entry->tree_state = 0;
  if (entry->image->runtime != nullptr) {
    entry->image->runtime->update_count++;
  }
}

static void entry_free(MaterializeCache &cache, MaterializeEntry *entry)
{
  if (entry == nullptr) {
    return;
  }
  if (entry->image != nullptr) {
    if (entry->payload_bytes > 0) {
      cache.stats.live_bytes -= entry->payload_bytes;
      cache.stats.buffer_releases++;
      entry->payload_bytes = 0;
    }
    BKE_image_free_buffers(entry->image);
    BKE_id_free(nullptr, &entry->image->id);
  }
  if (entry->image_user != nullptr) {
    MEM_delete(entry->image_user);
  }
  MEM_delete(entry);
  cache.stats.entry_releases++;
  if (cache.stats.live_entries > 0) {
    cache.stats.live_entries--;
  }
}

struct MaterializeWorker {
  bool initialized = false;
  bNodeThreadStack *nts = nullptr;
  bNodeStack *color_stack = nullptr;
  bNodeStack *alpha_stack = nullptr;
  TexCallData call_data{};
  TexResult result{};
  float init_co[3] = {0.5f, 0.5f, 0.0f};
};

struct MaterializeContext {
  bNodeTreeExec *exec = nullptr;
  bNodeSocket *target_socket = nullptr;
  bNodeSocket *alpha_socket = nullptr;
  bool use_alpha = false;
  eNodeSocketDatatype target_type = SOCK_RGBA;
  int cfra = 1;
  int width = 0;
  int height = 0;
  float z_offset = 0.0f;
  float *rect = nullptr;
  std::mutex init_mutex;
  MaterializeWorker *workers = nullptr;
  TexProfilerSession *prof_session = nullptr;
  TexEvalCache eval_cache;
  /* Cancellation token of the consumer job (owned by the caller, nullptr when uncancellable). */
  const bool *stop = nullptr;
};

static void materialize_worker_init(MaterializeContext &ctx,
                                    MaterializeWorker &worker,
                                    const int thread_id)
{
  std::lock_guard lock(ctx.init_mutex);
  if (worker.initialized) {
    return;
  }
  worker.nts = ntreeGetThreadStack(ctx.exec, thread_id);
  worker.call_data.co = worker.init_co;
  worker.call_data.target = &worker.result;
  worker.call_data.viewer = nullptr;
  worker.call_data.do_preview = true;
  worker.call_data.do_manage = true;
  worker.call_data.thread = short(thread_id);
  worker.call_data.output = nullptr;
  worker.call_data.cfra = ctx.cfra;
  worker.call_data.mtex = nullptr;
  ntreeExecThreadNodes(ctx.exec, worker.nts, &worker.call_data, thread_id);
  worker.color_stack = node_get_socket_stack(worker.nts->stack, ctx.target_socket);
  worker.alpha_stack = node_get_socket_stack(worker.nts->stack, ctx.alpha_socket);
  worker.initialized = true;
}

static void materialize_rows_cb(void *userdata, const int y, const TaskParallelTLS *tls)
{
  MaterializeContext &ctx = *static_cast<MaterializeContext *>(userdata);
  const int thread_id = BLI_task_parallel_thread_id(tls);
  if (thread_id < 0 || thread_id >= BLENDER_MAX_THREADS) {
    return;
  }
  const bool *prev_stop = tex_eval_get_cancel_source();
  tex_eval_set_cancel_source(ctx.stop);
  struct CancelRestore {
    const bool *prev;
    ~CancelRestore() { tex_eval_set_cancel_source(prev); }
  } cancel_restore{prev_stop};
  if (tex_eval_is_cancelled()) {
    return;
  }
  MaterializeWorker &worker = ctx.workers[thread_id];
  if (!worker.initialized) {
    materialize_worker_init(ctx, worker, thread_id);
  }
  TexProfilerSession *prev_prof = tex_profiler_get_thread_session();
  if (ctx.prof_session != nullptr) {
    tex_profiler_set_thread_session(ctx.prof_session);
  }
  struct ProfSessionRestore {
    TexProfilerSession *prev;
    TexProfilerSession *current;
    ~ProfSessionRestore()
    {
      if (current != nullptr) {
        tex_profiler_flush_thread(current);
      }
      tex_profiler_set_thread_session(prev);
    }
  } prof_restore{prev_prof, ctx.prof_session};

  const float tex_v = ((float(y) + 0.5f) / float(ctx.height)) * 2.0f - 1.0f;
  float *pixel = ctx.rect + size_t(y) * size_t(ctx.width) * 4;
  for (int x = 0; x < ctx.width; x++, pixel += 4) {
    /* Poll the consumer stop flag at a coarse stride: cancellation latency stays far below a
     * frame while point evaluations do not pay a thread-local read for every pixel. */
    if ((x & 31) == 0 && tex_eval_is_cancelled()) {
      break;
    }
    const float tex_u = ((float(x) + 0.5f) / float(ctx.width)) * 2.0f - 1.0f;
    const float co[3] = {tex_u, tex_v, ctx.z_offset};
    TexParams params;
    params.co = co;
    params.previewco = co;
    params.cfra = ctx.cfra;
    params.mtex = nullptr;
    params.resolution_x = ctx.width;
    params.resolution_y = ctx.height;
    params.eval_cache = &ctx.eval_cache;

    float color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (worker.color_stack != nullptr) {
      tex_input_channel(color, worker.color_stack, ctx.target_type, &params, short(thread_id));
    }
    if (ctx.use_alpha) {
      const float alpha = worker.alpha_stack ?
                              tex_input_value(worker.alpha_stack, &params, short(thread_id)) :
                              1.0f;
      color[3] = std::clamp(alpha, 0.0f, 1.0f);
    }
    else if (ctx.target_type != SOCK_RGBA) {
      color[3] = 1.0f;
    }
    pixel[0] = color[0];
    pixel[1] = color[1];
    pixel[2] = color[2];
    pixel[3] = color[3];
  }
}

static ImBuf *materialize_alloc_imbuf(const TexOutputContract &contract,
                                       const int width,
                                       const int height)
{
  const bool byte_output = contract.pixel_format == TEX_OUTPUT_PIXEL_BYTE;
  ImBuf *ibuf = IMB_allocImBuf(uint(width),
                               uint(height),
                               byte_output ? ImBufFlags::ByteData : ImBufFlags::FloatData);
  if (ibuf == nullptr) {
    return nullptr;
  }
  ibuf->color_mode = ImColorMode::RGBA;
  if (byte_output) {
    const char *colorspace = contract.encode_srgb ?
                                 IMB_colormanagement_srgb_colorspace_name_get() :
                                 IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_DATA);
    IMB_colormanagement_assign_byte_colorspace(ibuf, colorspace);
  }
  else {
    const char *colorspace = IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_DATA);
    IMB_colormanagement_assign_float_colorspace(ibuf, colorspace);
  }
  /* Materialization stores straight (unassociated) RGBA values. */
  ibuf->flags |= ImBufFlags::AlphaChannelPacked;
  return ibuf;
}

bool tex_material_materialize_output(const Tex &texture,
                                     const bNode &output_node,
                                     const int cfra,
                                     int width,
                                     int height,
                                     const float z_offset,
                                     TexMaterializedOutput &r_result,
                                     char *r_error,
                                     const size_t r_error_size)
{
  r_result = {};
  if (r_error != nullptr && r_error_size > 0) {
    r_error[0] = '\0';
  }
  if (!texture.use_nodes || texture.nodetree == nullptr) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, "Texture has no node tree", r_error_size);
    }
    return false;
  }
  TexProfilerEvalSession prof_eval("Texture Materialization",
                                    texture.nodetree->id.name,
                                    "Texture Output (materialization)");
  bNode &node = const_cast<bNode &>(output_node);
  bNodeSocket *output_socket = static_cast<bNodeSocket *>(node.inputs.first());
  if (output_socket == nullptr) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, "Output node has no input socket", r_error_size);
    }
    prof_eval.mark_error();
    return false;
  }

  const bNode *target_node = &node;
  if (width <= 0 || height <= 0) {
    ntreeTexTreeResolution(texture.nodetree, target_node, width, height);
  }
  width = std::clamp(width, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);
  height = std::clamp(height, 1, TEX_NODE_OUTPUT_RESOLUTION_MAX);

  const char *idname = target_node->idname;
  const bool is_image_output = idname != nullptr && STREQ(idname, "TextureNodeImageOutput");
  const bool is_viewer = idname != nullptr && STREQ(idname, "TextureNodeViewer");
  const bool is_classic_output = idname != nullptr && STREQ(idname, "TextureNodeOutput");
  /* Only the classic Output node stores its channel in DNA custom fields. The Image Output
   * and Viewer always publish their RGB/RGBA branch as Color. */
  const TextureChannel channel = (is_classic_output || (!is_image_output && !is_viewer)) ?
                                     TextureChannel(target_node->custom2) :
                                     TextureChannel::Color;
  if (!ELEM(channel, TextureChannel::Color, TextureChannel::Float, TextureChannel::Vector)) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, "Invalid output channel", r_error_size);
    }
    prof_eval.mark_error();
    return false;
  }
  const eNodeSocketDatatype target_type = channel == TextureChannel::Float ? SOCK_FLOAT :
                                          channel == TextureChannel::Vector ? SOCK_VECTOR :
                                                                              SOCK_RGBA;
  bNodeSocket *alpha_socket = nullptr;
  bool use_alpha = false;
  if (is_image_output && target_node->storage != nullptr) {
    const TexNodeImageOutput *storage = static_cast<const TexNodeImageOutput *>(
        target_node->storage);
    use_alpha = storage->use_alpha != 0;
    if (use_alpha) {
      int socket_index = 0;
      for (bNodeSocket &socket : node.inputs) {
        if (socket_index == 1) {
          alpha_socket = &socket;
          break;
        }
        socket_index++;
      }
    }
  }
  else if (is_classic_output && channel == TextureChannel::Color) {
    /* A Color output has an independent Alpha input: a connected Alpha replaces channel A
     * only, while an open Alpha keeps the alpha coming from the Color input (including zero). */
    int socket_index = 0;
    for (bNodeSocket &socket : node.inputs) {
      if (socket_index == 1) {
        if (tex_socket_is_connected(&socket)) {
          alpha_socket = &socket;
          use_alpha = true;
        }
        break;
      }
      socket_index++;
    }
  }
  TexOutputContract contract;
  if (!tex_output_contract_get(texture.nodetree, target_node, contract, r_error, r_error_size)) {
    prof_eval.mark_error();
    return false;
  }
  const Tex *cache_texture = materialize_original_texture(texture);
  const bNodeTree *state_ntree = (cache_texture != nullptr && cache_texture->nodetree != nullptr) ?
                                     cache_texture->nodetree :
                                     texture.nodetree;
  const uint64_t contract_digest = tex_output_contract_digest(contract);
  const uint64_t state = ntreeTexBranchState(state_ntree, target_node->identifier, false) ^
                        contract_digest ^
                        materialize_image_dependency_state(*state_ntree);
  const int output_identifier = target_node->identifier;
  /* The requested backend setting is part of the cache identity: AUTO, CPU and GPU never share a
   * materialized payload, so a GPU request is never served from a CPU (or AUTO) result and the
   * effective backend reported to telemetry always matches what was asked for. */
  const int backend_setting = int(tex_eval_backend_setting());

  MaterializeCache &cache = preview_cache ? *preview_cache : materialize_cache();
  std::lock_guard<std::recursive_mutex> lock(cache.mutex);

  /* One entry per (output, resolution, frame, backend) context so consumers asking for
   * different resolutions (thumbnail vs viewer vs shader) reuse their own last result instead
   * of invalidating each other. Within the same context stale entries are updated in place to
   * keep the generated Image pointer stable for consumers that already reference it. */
  MaterializeEntry *entry = nullptr;
  MaterializeEntry *same_context = nullptr;
  int entries_for_output = 0;
  for (MaterializeEntry *candidate : cache.entries) {
    if (candidate->texture != cache_texture ||
        candidate->output_identifier != output_identifier)
    {
      continue;
    }
    entries_for_output++;
    const bool context_match = candidate->backend_setting == backend_setting &&
                               candidate->width == width && candidate->height == height &&
                               candidate->cfra == cfra && candidate->z_offset == z_offset &&
                               candidate->contract_digest == contract_digest;
    if (context_match) {
      if (same_context == nullptr) {
        same_context = candidate;
      }
      if (candidate->payload_bytes > 0 && candidate->image != nullptr &&
          candidate->image_user != nullptr && candidate->tree_state == state)
      {
        entry = candidate;
        break;
      }
    }
  }
  cache.stats.lookups++;
  const bool reuse = entry != nullptr && entry->payload_bytes > 0 && entry->image != nullptr &&
                     entry->image_user != nullptr && entry->tree_state == state &&
                     entry->backend_setting == backend_setting && entry->width == width &&
                     entry->height == height && entry->cfra == cfra &&
                     entry->z_offset == z_offset && entry->contract_digest == contract_digest;
  if (entry == nullptr) {
    entry = same_context;
  }
  /* Bound the number of retained versions per output; the least recently created entry is
   * discarded only when a new context is added beyond the cap. */
  bool cap_recycled = false;
  if (entry == nullptr && entries_for_output >= 4) {
    for (MaterializeEntry *candidate : cache.entries) {
      if (candidate->texture == cache_texture &&
          candidate->output_identifier == output_identifier)
      {
        entry_discard_payload(cache, candidate);
        entry = candidate;
        cap_recycled = true;
        break;
      }
    }
  }
  TexProfilerSession *prof_session = tex_profiler_get_thread_session();
  char prof_key[48];
  BLI_snprintf(prof_key, sizeof(prof_key), "node:%d", output_identifier);
  const uint64_t request_id = uint64_t(state) ^ (uint64_t(uint32_t(cfra)) << 29) ^
                              (uint64_t(uint32_t(width)) << 11) ^
                              uint64_t(uint32_t(height)) ^ uint64_t(backend_setting);
  if (prof_session != nullptr) {
    tex_profiler_session_set_request(prof_session,
                                     target_node->name,
                                     width,
                                     height,
                                     int(backend_setting),
                                     request_id);
    tex_profiler_node_set_info(prof_session, prof_key, target_node->name, target_node->idname);
    const int64_t prof_hit = reuse ? 1 : 0;
    tex_profiler_node_add_cache(prof_session, prof_key, prof_hit, prof_hit ? 0 : 1);
    tex_profiler_session_add_cache(prof_session,
                                   1,
                                   prof_hit,
                                   prof_hit,
                                   reuse ? double(entry->payload_bytes) : 0.0);
  }
  if (!reuse && !preview_cache && !G.background && !G.is_rendering &&
      target_node->type_legacy == TEX_NODE_OUTPUT && !(cache_texture->id.tag & ID_TAG_LOCALIZED) &&
      width == contract.width && height == contract.height && z_offset == contract.z_offset)
  {
    const bool pending = std::any_of(cache.requests.begin(), cache.requests.end(),
                                     [&](const OutputRequest &request) {
      return request.texture == cache_texture && request.identifier == output_identifier &&
             request.state == state && request.frame == cfra;
    });
    if (!pending) {
      std::erase_if(cache.requests, [&](const OutputRequest &r) {
        return r.texture == cache_texture && r.identifier == output_identifier;
      });
      const char *consumer = tex_profiler_get_thread_consumer();
      cache.requests.push_back({cache_texture,
                                output_identifier,
                                state,
                                cfra,
                                ++cache.serial,
                                consumer != nullptr ? consumer : "",
                                width,
                                height,
                                z_offset,
                                backend_setting,
                                tex_profiler_is_enabled() && !tex_profiler_is_paused()});
    }
    /* Keep a stable image binding during shader compilation. Until the first publication
     * all consumers see zero. Subsequent edits keep the last complete image. */
    bool created_placeholder = false;
    if (!entry) {
      entry = MEM_new<MaterializeEntry>("Pending texture output");
      entry->texture = cache_texture;
      entry->output_identifier = output_identifier;
      entry->image = static_cast<Image *>(BKE_id_new_nomain(ID_IM, "TextureMaterialEval"));
      entry->image->type = IMA_TYPE_IMAGE;
      entry->image->source = IMA_SRC_GENERATED;
      entry->image->alpha_mode = IMA_ALPHA_CHANNEL_PACKED;
      entry->image_user = MEM_new<ImageUser>("TexMaterialImageUser");
      *entry->image_user = {};
      entry->image_user->frames = 1;
      entry->image_user->framenr = cfra;
      entry->image_user->tile = 0;
      created_placeholder = true;
    }
    if (entry->payload_bytes == 0) {
      /* A placeholder must carry the full request identity so repeated consumers asking for the
       * same context share one stable Image, and so the background job finds it and replaces its
       * buffer in place. Without that the published result lands in a different entry and the
       * image already bound to the material keeps sampling the 1x1 zero placeholder forever. */
      if (created_placeholder || cap_recycled || !BKE_image_has_ibuf(entry->image, nullptr)) {
        ImBuf *empty = materialize_alloc_imbuf(contract, 1, 1);
        if (!empty) {
          if (created_placeholder) {
            BKE_id_free(nullptr, &entry->image->id);
            MEM_delete(entry->image_user);
            MEM_delete(entry);
          }
          prof_eval.mark_error();
          return false;
        }
        BKE_image_replace_imbuf(entry->image, empty);
        IMB_freeImBuf(empty);
      }
      if (created_placeholder) {
        cache.entries.push_back(entry);
        cache.stats.live_entries++;
      }
      entry->image->alpha_mode = IMA_ALPHA_CHANNEL_PACKED;
      entry->image_user->framenr = cfra;
      entry->image_user->tile = 0;
      entry->sampling = contract;
      entry->sampling.node = nullptr;
      entry->contract_digest = contract_digest;
      entry->dirty = false;
      entry->tree_state = 0;
      entry->backend_setting = backend_setting;
      entry->width = width;
      entry->height = height;
      entry->cfra = cfra;
      entry->z_offset = z_offset;
      entry->backend_used = TEX_EVAL_USED_NONE;
      entry->fallback_reason = TEX_EVAL_FALLBACK_NONE;
    }
    r_result.image = entry->image;
    r_result.image_user = entry->image_user;
    r_result.width = entry->width;
    r_result.height = entry->height;
    r_result.backend_used = entry->backend_used;
    r_result.fallback_reason = entry->fallback_reason;
    /* Returning a placeholder is not an evaluation: the real work runs in the background
     * job. Keep the profiling session marked as pending instead of reporting a completed
     * 0-sample evaluation that hides the job result. */
    prof_eval.mark_pending();
    return true;
  }
  if (reuse) {
    entry->dirty = false;
    cache.stats.reuses++;
  }
  else if (entry != nullptr) {
    entry_discard_payload(cache, entry);
  }

  auto fail_cleanup = [&](const char *message) {
    if (r_error != nullptr && r_error_size > 0) {
      BLI_strncpy(r_error, message, r_error_size);
    }
    prof_eval.mark_error();
    return false;
  };

  uint8_t backend_used = entry ? entry->backend_used : TEX_EVAL_USED_NONE;
  int fallback_reason = entry ? entry->fallback_reason : TEX_EVAL_FALLBACK_NONE;
  if (!reuse) {
    ImBuf *ibuf = materialize_alloc_imbuf(contract, width, height);
    if (ibuf == nullptr) {
      return fail_cleanup("Failed to allocate materialized texture image");
    }
    const bool byte_output = contract.pixel_format == TEX_OUTPUT_PIXEL_BYTE;
    std::vector<float> byte_eval;
    float *rect = nullptr;
    uchar *byte_rect = byte_output ? ibuf->byte_data_for_write() : nullptr;
    if (byte_output) {
      /* Backends evaluate to full-precision RGBA. The requested byte storage is encoded after
       * evaluation so precision/color decisions stay in one place. */
      byte_eval.resize(size_t(width) * size_t(height) * 4);
      rect = byte_eval.data();
    }
    else {
      rect = ibuf->float_data_for_write();
    }
    if (rect == nullptr || (byte_output && byte_rect == nullptr)) {
      IMB_freeImBuf(ibuf);
      return fail_cleanup("Failed to allocate materialized texture pixel storage");
    }

    bool evaluated = false;
    TexEvalStats eval_stats;
    const bool *stop = tex_eval_get_cancel_source();
    if (stop != nullptr && *stop) {
      IMB_freeImBuf(ibuf);
      return fail_cleanup("Texture evaluation cancelled");
    }
    fallback_reason = backend_setting == TEX_EVAL_BACKEND_CPU ? TEX_EVAL_FALLBACK_CPU_FORCED :
                                                                  TEX_EVAL_FALLBACK_NONE;
    if (backend_setting != TEX_EVAL_BACKEND_CPU) {
      TexEvalTarget spec;
      spec.node = target_node;
      spec.color_input_index = 0;
      const bool constant_alpha = alpha_socket && !tex_socket_is_connected(alpha_socket);
      spec.alpha_input_index = alpha_socket && !constant_alpha ? 1 : -1;
      TexEvalOptions opts;
      opts.width = width;
      opts.height = height;
      opts.cfra = cfra;
      opts.z_offset = z_offset;
      opts.full_width = width;
      opts.full_height = height;
      float *rects[1] = {rect};
      char gpu_error[192] = "";
      if (tex_gpu_evaluate(texture.nodetree,
                           Span<TexEvalTarget>(&spec, 1),
                           opts,
                           rects,
                           &eval_stats,
                           gpu_error,
                           sizeof(gpu_error)))
      {
        if (constant_alpha) {
          const float alpha = std::clamp(
              static_cast<const bNodeSocketValueFloat *>(alpha_socket->default_value)->value,
              0.0f,
              1.0f);
          for (size_t i = 0; i < size_t(width) * height; i++) {
            rect[4 * i + 3] = alpha;
          }
        }
        evaluated = true;
      }
      /* The fused target supports pointwise graphs only. Keep filter chains on the GPU
       * by evaluating each input as a separate target before replacing channel A. */
      else if (alpha_socket && eval_stats.fallback_reason == TEX_EVAL_FALLBACK_UNSUPPORTED_NODE) {
        spec.alpha_input_index = -1;
        auto evaluate_input = [&](int index, float *pixels) {
          spec.color_input_index = index;
          float *buffers[] = {pixels};
          return tex_gpu_evaluate(texture.nodetree,
                                  Span<TexEvalTarget>(&spec, 1),
                                  opts,
                                  buffers,
                                  &eval_stats,
                                  gpu_error,
                                  sizeof(gpu_error));
        };
        if (evaluate_input(0, rect)) {
          const size_t count = size_t(width) * height;
          std::vector<float> alpha(count * 4);
          if (evaluate_input(1, alpha.data())) {
            for (size_t i = 0; i < count; i++) {
              rect[4 * i + 3] = alpha[4 * i];
            }
            evaluated = true;
          }
        }
      }
      if (!evaluated) {
        fallback_reason = eval_stats.fallback_reason != TEX_EVAL_FALLBACK_NONE ?
                              eval_stats.fallback_reason :
                              TEX_EVAL_FALLBACK_EXEC_ERROR;
      }
    }

    if (!evaluated && backend_setting == TEX_EVAL_BACKEND_GPU) {
      /* Manual GPU requests still fall back to CPU when unsupported; log why. */
    }
    if (!evaluated) {
      const char *fallback_name = "unknown";
      switch (fallback_reason) {
        case TEX_EVAL_FALLBACK_CPU_FORCED: fallback_name = "cpu_forced"; break;
        case TEX_EVAL_FALLBACK_UNSUPPORTED_NODE: fallback_name = "unsupported_node"; break;
        case TEX_EVAL_FALLBACK_CYCLES: fallback_name = "cycles"; break;
        case TEX_EVAL_FALLBACK_INVALID_TARGET: fallback_name = "invalid_target"; break;
        case TEX_EVAL_FALLBACK_EMPTY: fallback_name = "empty"; break;
        default: fallback_name = "exec_error"; break;
      }
      CLOG_INFO(LOG_TEXTURE_EVAL,
                "Texture '%s' target '%s' %dx%d backend=%s used=CPU fallback=%s",
                texture.id.name, target_node->name, width, height,
                backend_setting == TEX_EVAL_BACKEND_AUTO ? "AUTO" :
                backend_setting == TEX_EVAL_BACKEND_GPU ? "GPU" : "CPU",
                fallback_name);
    }
    else if (backend_setting == TEX_EVAL_BACKEND_AUTO) {
      CLOG_DEBUG(LOG_TEXTURE_EVAL,
                "Texture '%s' target '%s' %dx%d AUTO selected GPU",
                texture.id.name, target_node->name, width, height);
    }
    if (evaluated && stop != nullptr && *stop) {
      /* Discard a GPU dispatch whose consumer already moved on. */
      IMB_freeImBuf(ibuf);
      return fail_cleanup("Texture evaluation cancelled");
    }
    if (evaluated && target_type == SOCK_VECTOR) {
      /* GPU pass targets store vector values in color convention (v * 0.5 + 0.5) because they
       * are image attachments. Decode them back to the vector value contract [-1, 1] before
       * publication, matching the CPU evaluation path. */
      const size_t pixel_count = size_t(width) * size_t(height);
      for (size_t i = 0; i < pixel_count; i++) {
        float *pixel = rect + i * 4;
        pixel[0] = pixel[0] * 2.0f - 1.0f;
        pixel[1] = pixel[1] * 2.0f - 1.0f;
        pixel[2] = pixel[2] * 2.0f - 1.0f;
      }
    }
    if (!evaluated) {
      bNodeTreeExec *exec = ntreeTexBeginExecTree(texture.nodetree);
      if (exec == nullptr) {
        IMB_freeImBuf(ibuf);
        return fail_cleanup("Failed to initialize texture materialization execution");
      }
      const double cpu_eval_start = BLI_time_now_seconds();
      TexProfilerSession *owned_prof = nullptr;
      TexProfilerSession *shared_prof = tex_profiler_get_thread_session();
      if (shared_prof == nullptr && tex_profiler_is_enabled() &&
          !tex_profiler_is_paused())
      {
        const char *consumer = tex_profiler_get_thread_consumer();
        if (consumer == nullptr || STREQ(consumer, "Texture Evaluation")) {
          consumer = "Texture Output (CPU materialization)";
        }
        owned_prof = tex_profiler_session_begin(
            consumer, texture.nodetree != nullptr ? texture.nodetree->id.name : nullptr);
        shared_prof = owned_prof;
      }
      std::vector<MaterializeWorker> workers(BLENDER_MAX_THREADS);
      MaterializeContext ctx;
      ctx.prof_session = shared_prof;
      ctx.exec = exec;
      ctx.target_socket = output_socket;
      ctx.alpha_socket = alpha_socket;
      ctx.use_alpha = use_alpha;
      ctx.target_type = target_type;
      ctx.cfra = cfra;
      ctx.width = width;
      ctx.height = height;
      ctx.z_offset = z_offset;
      ctx.rect = rect;
      ctx.workers = workers.data();
      ctx.stop = tex_eval_get_cancel_source();

      TaskParallelSettings settings;
      BLI_parallel_range_settings_defaults(&settings);
      settings.use_threading = true;
      settings.min_iter_per_thread = 4;
      BLI_task_parallel_range(0, height, &ctx, materialize_rows_cb, &settings);
      const bool cancelled = ctx.stop != nullptr && *ctx.stop;
      for (MaterializeWorker &worker : workers) {
        if (worker.initialized && worker.nts != nullptr) {
          ntreeReleaseThreadStack(worker.nts);
        }
      }
      ntreeTexEndExecTree(exec);
      if (cancelled) {
        if (owned_prof != nullptr) {
          tex_profiler_session_end(owned_prof,
                                   TEX_PROF_STATUS_CANCELLED,
                                   (BLI_time_now_seconds() - cpu_eval_start) * 1000.0,
                                   0.0,
                                   "Cancelled by consumer job");
        }
        if (entry != nullptr) {
          entry_discard_payload(cache, entry);
          entry->width = 1;
          entry->height = 1;
        }
        IMB_freeImBuf(ibuf);
        return fail_cleanup("Texture evaluation cancelled");
      }
      if (owned_prof != nullptr) {
        tex_profiler_session_end(owned_prof,
                                 TEX_PROF_STATUS_COMPLETED,
                                 (BLI_time_now_seconds() - cpu_eval_start) * 1000.0,
                                 0.0,
                                 nullptr);
      }
      eval_stats.eval_ms += (BLI_time_now_seconds() - cpu_eval_start) * 1000.0;
      (void)channel;
    }
    backend_used = evaluated ? TEX_EVAL_USED_GPU : TEX_EVAL_USED_CPU;
    eval_stats.backend_requested = uint8_t(backend_setting);
    eval_stats.backend_used = backend_used;
    eval_stats.fallback_reason = evaluated ? TEX_EVAL_FALLBACK_NONE : fallback_reason;
    if (prof_session != nullptr) {
      /* Report the resolved backend on the published output row as well as on the shader
       * nodes: consumers inspect this row for the target, so it must not stay Unknown.
       * Explicit CPU selection is a completed CPU evaluation, not a fallback. */
      const int prof_backend = backend_used == TEX_EVAL_USED_GPU ? TEX_PROF_BACKEND_GPU :
                               fallback_reason == TEX_EVAL_FALLBACK_CPU_FORCED ?
                                   TEX_PROF_BACKEND_CPU :
                                   TEX_PROF_BACKEND_CPU_FALLBACK;
      tex_profiler_node_set_backend(prof_session,
                                    prof_key,
                                    prof_backend,
                                    fallback_reason == TEX_EVAL_FALLBACK_CPU_FORCED ? 0 :
                                                                                      fallback_reason,
                                    nullptr);
      tex_profiler_node_set_resolution(prof_session, prof_key, width, height);
    }

    /* Publish the contract storage representation without changing the evaluated value contract:
     * straight alpha, alpha disabled outputs forced opaque, and sRGB gamma only for byte sRGB
     * output images. Float and Non-Color outputs keep linear scene values. */
    const size_t pixel_count = size_t(width) * size_t(height);
    if (byte_output) {
      for (size_t i = 0; i < pixel_count; i++) {
        const float *pixel = rect + i * 4;
        const float alpha = contract.has_alpha ? std::clamp(pixel[3], 0.0f, 1.0f) : 1.0f;
        const float rgb[3] = {
            contract.encode_srgb ? linearrgb_to_srgb(pixel[0]) : pixel[0],
            contract.encode_srgb ? linearrgb_to_srgb(pixel[1]) : pixel[1],
            contract.encode_srgb ? linearrgb_to_srgb(pixel[2]) : pixel[2],
        };
        byte_rect[i * 4 + 0] = unit_float_to_uchar_clamp(rgb[0]);
        byte_rect[i * 4 + 1] = unit_float_to_uchar_clamp(rgb[1]);
        byte_rect[i * 4 + 2] = unit_float_to_uchar_clamp(rgb[2]);
        byte_rect[i * 4 + 3] = unit_float_to_uchar_clamp(alpha);
      }
    }
    else {
      for (size_t i = 0; i < pixel_count; i++) {
        float *pixel = rect + i * 4;
        pixel[3] = contract.has_alpha ? std::clamp(pixel[3], 0.0f, 1.0f) : 1.0f;
      }
    }

    if (entry == nullptr) {
      entry = MEM_new<MaterializeEntry>("TexMaterializeEntry");
      entry->texture = cache_texture;
      entry->output_identifier = output_identifier;
      entry->image = static_cast<Image *>(BKE_id_new_nomain(ID_IM, "TextureMaterialEval"));
      if (entry->image == nullptr) {
        IMB_freeImBuf(ibuf);
        MEM_delete(entry);
        return fail_cleanup("Failed to create materialized texture image data-block");
      }
      entry->image->type = IMA_TYPE_IMAGE;
      entry->image->source = IMA_SRC_GENERATED;
      entry->image_user = MEM_new<ImageUser>("TexMaterialImageUser");
      *entry->image_user = {};
      entry->image_user->frames = 1;
      entry->image_user->framenr = cfra;
      entry->image_user->tile = 0;
      cache.entries.push_back(entry);
      cache.stats.live_entries++;
    }
    else {
      /* Update the existing image in place so materials already sampling it stay valid. */
      BKE_image_free_gpu_texture_caches(entry->image);
    }
    entry->image->alpha_mode = IMA_ALPHA_CHANNEL_PACKED;
    BKE_image_replace_imbuf(entry->image, ibuf);
    /* #BKE_image_replace_imbuf stores the buffer in the image cache; drop our reference. */
    IMB_freeImBuf(ibuf);
    entry->image_user->framenr = cfra;
    entry->sampling = contract;
    entry->sampling.node = nullptr;
    entry->contract_digest = contract_digest;
    entry->dirty = false;
    entry->tree_state = state;
    entry->backend_setting = backend_setting;
    entry->width = width;
    entry->height = height;
    entry->cfra = cfra;
    entry->z_offset = z_offset;
    entry->backend_used = backend_used;
    entry->fallback_reason = evaluated ? TEX_EVAL_FALLBACK_NONE : fallback_reason;
    entry->eval_stats = eval_stats;
    entry->payload_bytes = uint64_t(width) * uint64_t(height) * 4 *
                           (byte_output ? uint64_t(1) : uint64_t(4));
    cache.stats.generations++;
    cache.stats.live_bytes += entry->payload_bytes;
    if (prof_session != nullptr) {
      tex_profiler_node_add_materialization(prof_session,
                                             prof_key,
                                             1,
                                             double(entry->payload_bytes) /
                                                 (1024.0 * 1024.0));
    }
    if (entry->image->runtime != nullptr) {
      entry->image->runtime->update_count++;
    }
  }

  r_result.image = entry->image;
  r_result.image_user = entry->image_user;
  r_result.width = entry->width;
  r_result.height = entry->height;
  r_result.backend_used = entry->backend_used;
  r_result.fallback_reason = entry->fallback_reason;

  /* Publish the diagnostics of the evaluation that produced (or served) this result on the
   * original texture. Geometry Nodes evaluates copies, so writing to the local reference would
   * leave the RNA runtime properties of the user-visible data-block untouched. */
  TexEvalStats reported = entry->eval_stats;
  reported.backend_used = entry->backend_used;
  reported.fallback_reason = entry->fallback_reason;
  if (reuse) {
    /* Serving the materialized image performs no shader evaluation or transfer. */
    reported.cache_hit = true;
    reported.compile_ms = 0.0;
    reported.eval_ms = 0.0;
    reported.transfer_ms = 0.0;
  }
  if (materialize_consumer_owns_runtime_stats()) {
    tex_gpu_store_stats(const_cast<Tex *>(cache_texture), reported, entry->backend_used);
  }
  return true;
}

bool tex_texture_result_copy(const Tex &texture,
                             const bNode &output,
                             int cfra,
                             int width,
                             int height,
                             float *rgba)
{
  struct PreviewScope {
    MaterializeCache local;
    MaterializeCache *previous = preview_cache;
    ~PreviewScope()
    {
      preview_cache = previous;
      for (MaterializeEntry *entry : local.entries) {
        entry_free(local, entry);
      }
    }
  } scope;
  if (texture.id.tag & ID_TAG_LOCALIZED) {
    preview_cache = &scope.local;
  }
  TexProfilerEvalSession prof_eval("Texture Result Copy",
                                    texture.nodetree != nullptr ? texture.nodetree->id.name :
                                                                   nullptr,
                                    "Texture Output (copy)");
  TexTextureResult result;
  /* The viewer's caller knows the selected reference output and preview dimensions. */
  const bool viewer = output.type_legacy == TEX_NODE_VIEWER;
  if (!tex_texture_result_get(
          texture, &output, cfra, viewer ? width : 0, viewer ? height : 0, 0.0f, result))
  {
    prof_eval.mark_error();
    return false;
  }
  void *lock = nullptr;
  ImBuf *buffer = BKE_image_acquire_ibuf(result.image, result.image_user, &lock);
  if (!buffer) {
    prof_eval.mark_error();
    return false;
  }

  const float *src = buffer->float_data();
  std::vector<float> linear_byte;
  if (src == nullptr && buffer->byte_data() != nullptr) {
    const uchar *byte_src = buffer->byte_data();
    const size_t pixel_count = size_t(buffer->x) * size_t(buffer->y);
    linear_byte.resize(pixel_count * 4);
    threading::parallel_for(IndexRange(buffer->y), 128, [&](const IndexRange rows) {
      for (const int y : rows) {
        for (int x = 0; x < buffer->x; x++) {
          const size_t index = (size_t(y) * size_t(buffer->x) + size_t(x)) * 4;
          const uchar *in = byte_src + index;
          float *out = linear_byte.data() + index;
          out[0] = float(in[0]) * (1.0f / 255.0f);
          out[1] = float(in[1]) * (1.0f / 255.0f);
          out[2] = float(in[2]) * (1.0f / 255.0f);
          out[3] = float(in[3]) * (1.0f / 255.0f);
          if (result.contract.encode_srgb) {
            srgb_to_linearrgb_v3_v3(out, out);
          }
        }
      }
    });
    src = linear_byte.data();
  }

  const bool valid = width > 0 && height > 0 && rgba && src != nullptr;
  if (valid && buffer->x == width && buffer->y == height) {
    std::copy_n(src, int64_t(width) * height * 4, rgba);
  }
  else if (valid) {
    const float dx = float(buffer->x) / width;
    const float dy = float(buffer->y) / height;
    threading::parallel_for(IndexRange(height), 8, [&](const IndexRange rows) {
      for (const int y : rows) {
        for (int x = 0; x < width; x++) {
          math::interpolate_bilinear_fl(src,
                                        rgba + 4 * (int64_t(y) * width + x),
                                        buffer->x,
                                        buffer->y,
                                        4,
                                        (x + 0.5f) * dx - 0.5f,
                                        (y + 0.5f) * dy - 0.5f);
        }
      }
    });
  }
  BKE_image_release_ibuf(result.image, buffer, lock);
  return valid;
}

uint64_t tex_material_tree_dependency_state(const bNodeTree &ntree)
{
  return materialize_image_dependency_state(ntree);
}

void tex_material_cache_release_texture(const Tex *texture)
{
  MaterializeCache &cache = materialize_cache();
  std::lock_guard<std::recursive_mutex> lock(cache.mutex);
  std::erase_if(cache.requests, [texture](const OutputRequest &r) { return r.texture == texture; });
  for (size_t i = 0; i < cache.entries.size();) {
    if (cache.entries[i]->texture == texture) {
      MaterializeEntry *entry = cache.entries[i];
      cache.entries.erase(cache.entries.begin() + i);
      entry_free(cache, entry);
    }
    else {
      i++;
    }
  }
}

void tex_material_cache_clear()
{
  MaterializeCache &cache = materialize_cache();
  std::lock_guard<std::recursive_mutex> lock(cache.mutex);
  for (MaterializeEntry *entry : cache.entries) {
    entry_free(cache, entry);
  }
  cache.entries.clear();
  cache.requests.clear();
}

static bool materialize_entry_state_current(const MaterializeEntry &entry, uint64_t &r_state)
{
  if (entry.texture == nullptr || !entry.texture->use_nodes ||
      entry.texture->nodetree == nullptr)
  {
    return false;
  }
  const bNodeTree &tree = *entry.texture->nodetree;
  const bNode *output_node = nullptr;
  for (const bNode &candidate : tree.nodes) {
    if (candidate.identifier == entry.output_identifier) {
      output_node = &candidate;
      break;
    }
  }
  if (output_node == nullptr) {
    return false;
  }
  TexOutputContract contract;
  if (!tex_output_contract_get(&tree, output_node, contract, nullptr, 0)) {
    return false;
  }
  r_state = ntreeTexBranchState(&tree, entry.output_identifier, false) ^ tex_output_contract_digest(contract) ^
            materialize_image_dependency_state(tree);
  return true;
}

void tex_material_cache_invalidate_tree(const bNodeTree *ntree)
{
  if (ntree == nullptr) {
    return;
  }
  MaterializeCache &cache = materialize_cache();
  std::lock_guard<std::recursive_mutex> lock(cache.mutex);
  for (size_t i = 0; i < cache.entries.size();) {
    MaterializeEntry *entry = cache.entries[i];
    if (entry->texture == nullptr || entry->texture->nodetree == nullptr) {
      i++;
      continue;
    }
    std::unordered_set<const bNodeTree *> visited;
    if (!materialize_tree_depends_on_recursive(*entry->texture->nodetree, ntree, visited)) {
      i++;
      continue;
    }
    /* Node-tree updates are also triggered by updates to the materialized output image itself.
     * Only release cached pixels when the evaluation-relevant graph state actually changed. */
    uint64_t current_state = 0;
    if (!materialize_entry_state_current(*entry, current_state)) {
      /* The output node was deleted or its contract became invalid: release the entry itself so
       * repeatedly creating and deleting outputs cannot grow the cache without bound. */
      cache.entries.erase(cache.entries.begin() + i);
      entry_free(cache, entry);
      continue;
    }
    if (entry->payload_bytes > 0 && current_state != entry->tree_state) {
      entry->dirty = true;
    }
    i++;
  }
}

struct OutputJob {
  OutputRequest request;
  Vector<Tex *> copies;
  MaterializeCache local;
};

void *tex_output_job_take()
{
  MaterializeCache &cache = materialize_cache();
  std::unique_lock lock(cache.mutex, std::try_to_lock);
  if (!lock || cache.requests.empty() || G.is_rendering) {
    return nullptr;
  }
  OutputJob *job = MEM_new<OutputJob>(__func__);
  job->request = cache.requests.front();
  if (!ntreeTexPreviewSnapshot(job->request.texture, job->copies)) {
    cache.requests.erase(cache.requests.begin());
    MEM_delete(job);
    return nullptr;
  }
  lock.unlock();
  tex_gpu_ensure_context();
  return job;
}

void tex_output_job_run(void *data)
{
  OutputJob &job = *static_cast<OutputJob *>(data);
  Tex &snapshot = *job.copies.first();
  TexProfilerSession *prof_session = nullptr;
  const double prof_start = BLI_time_now_seconds() * 1000.0;
  const bool profile_inflight = job.request.profile ||
                                (tex_profiler_is_enabled() && !tex_profiler_is_paused());
  if (profile_inflight) {
    const char *consumer = job.request.consumer.empty() ?
                               "Texture Output (background job)" :
                               job.request.consumer.c_str();
    prof_session = tex_profiler_session_begin_inflight(
        consumer,
        snapshot.nodetree != nullptr ? snapshot.nodetree->id.name : nullptr);
    tex_profiler_set_thread_session(prof_session);
    tex_profiler_job_event(prof_session,
                           "job:OutputMaterialization",
                           "Texture Output Materialization",
                           consumer,
                           1,
                           0.0);
  }
  for (const bNode &node : snapshot.nodetree->nodes) {
    if (node.identifier == job.request.identifier) {
      TexTextureResult result;
      preview_cache = &job.local;
      tex_texture_result_get(snapshot, &node, job.request.frame, 0, 0, 0, result);
      preview_cache = nullptr;
      break;
    }
  }
  if (prof_session != nullptr) {
    const double elapsed = BLI_time_now_seconds() * 1000.0 - prof_start;
    tex_profiler_job_event(prof_session,
                           "job:OutputMaterialization",
                           "Texture Output Materialization",
                           job.request.consumer.empty() ?
                               "Texture Output (background job)" :
                               job.request.consumer.c_str(),
                           2,
                           elapsed);
    tex_profiler_set_thread_session(nullptr);
    tex_profiler_session_end(prof_session,
                             TEX_PROF_STATUS_COMPLETED,
                             elapsed,
                             0.0,
                             nullptr);
  }
}

void tex_output_job_publish(void *data)
{
  OutputJob &job = *static_cast<OutputJob *>(data);
  const OutputRequest &r = job.request;
  MaterializeCache &cache = materialize_cache();
  std::lock_guard lock(cache.mutex);
  if (cache.requests.empty() || cache.requests.front().serial != r.serial ||
      job.local.entries.empty()) {
    return;
  }
  MaterializeEntry *src = job.local.entries.back();
  src->texture = r.texture;
  uint64_t current;
  if (!materialize_entry_state_current(*src, current) || current != r.state ||
      src->backend_setting != int(tex_eval_backend_setting())) {
    cache.requests.erase(cache.requests.begin());
    DEG_id_tag_update(const_cast<ID *>(&r.texture->id), 0);
    return;
  }
  src->tree_state = current;
  MaterializeEntry *dst = nullptr;
  for (MaterializeEntry *candidate : cache.entries) {
    if (candidate->texture == r.texture && candidate->output_identifier == r.identifier &&
        candidate->backend_setting == src->backend_setting && candidate->width == src->width &&
        candidate->height == src->height && candidate->cfra == src->cfra &&
        candidate->z_offset == src->z_offset &&
        candidate->contract_digest == src->contract_digest)
    {
      dst = candidate;
      break;
    }
  }
  if (dst) {
    void *lock_handle = nullptr;
    ImBuf *buf = BKE_image_acquire_ibuf(src->image, src->image_user, &lock_handle);
    if (!buf) {
      return;
    }
    entry_discard_payload(cache, dst);
    BKE_image_replace_imbuf(dst->image, buf);
    BKE_image_release_ibuf(src->image, buf, lock_handle);
    Image *image = dst->image;
    ImageUser *user = dst->image_user;
    *dst = *src;
    dst->image = image;
    dst->image_user = user;
    *user = *src->image_user;
  }
  else {
    cache.entries.push_back(src);
    job.local.entries.pop_back();
    cache.stats.live_entries++;
  }
  cache.stats.live_bytes += src->payload_bytes;
  cache.stats.generations++;
  if (materialize_consumer_owns_runtime_stats()) {
    tex_gpu_store_stats(const_cast<Tex *>(r.texture), src->eval_stats, src->backend_used);
  }
  cache.requests.erase(cache.requests.begin());
  DEG_id_tag_update(const_cast<ID *>(&r.texture->id), 0);
}

void tex_output_job_free(void *data)
{
  OutputJob *job = static_cast<OutputJob *>(data);
  MaterializeCache &cache = materialize_cache();
  {
    std::lock_guard lock(cache.mutex);
    std::erase_if(cache.requests, [&](const OutputRequest &r) {
      return r.serial == job->request.serial;
    });
  }
  for (MaterializeEntry *entry : job->local.entries) {
    entry_free(job->local, entry);
  }
  ntreeTexPreviewSnapshotFree(job->copies);
  MEM_delete(job);
}

bool tex_output_sample(const Tex &texture, const bNode &output, const float co[3], float rgba[4])
{
  const Tex *owner = materialize_original_texture(texture);
  MaterializeCache &cache = preview_cache ? *preview_cache : materialize_cache();
  std::unique_lock lock(cache.mutex);
  auto lookup = [&]() -> MaterializeEntry * {
    for (MaterializeEntry *entry : cache.entries) {
      if (entry->texture == owner && entry->output_identifier == output.identifier) {
        return entry;
      }
    }
    return nullptr;
  };
  MaterializeEntry *entry = lookup();
  if (!entry || entry->dirty || !entry->payload_bytes) {
    bool pending = false;
    if (!G.background && !G.is_rendering) {
      for (const OutputRequest &r : cache.requests) {
        pending |= r.texture == owner && r.identifier == output.identifier;
      }
    }
    if (!pending) {
      TexTextureResult result;
      tex_texture_result_get(texture, &output, 1, 0, 0, 0, result);
      entry = lookup();
    }
    if (!entry || !entry->payload_bytes) {
      return false;
    }
  }
  const TexOutputContract &c = entry->sampling;
  float u = (co[0] - c.x_min) / (c.x_max - c.x_min);
  float v = (co[1] - c.y_min) / (c.y_max - c.y_min);
  auto address = [](float &x, int edge) {
    if (edge == TEX_OUTPUT_EDGE_REPEAT) {
      x -= floorf(x);
    }
    if (edge == TEX_OUTPUT_EDGE_CLIP && (x < 0 || x > 1)) {
      return false;
    }
    x = std::clamp(x, 0.0f, 1.0f);
    return true;
  };
  if (!address(u, c.edge_x) || !address(v, c.edge_y)) {
    return false;
  }
  void *handle = nullptr;
  ImBuf *buf = BKE_image_acquire_ibuf(entry->image, entry->image_user, &handle);
  if (!buf) {
    return false;
  }
  u = std::clamp(u * buf->x - 0.5f, 0.0f, float(buf->x - 1));
  v = std::clamp(v * buf->y - 0.5f, 0.0f, float(buf->y - 1));
  if (c.interpolation == TEX_OUTPUT_INTERP_NEAREST) {
    u = roundf(u);
    v = roundf(v);
  }
  const bool cubic = c.interpolation == TEX_OUTPUT_INTERP_BICUBIC;
  float4 pixel;
  if (buf->float_data()) {
    pixel = cubic ? imbuf::interpolate_cubic_bspline_fl(buf, u, v) :
                    imbuf::interpolate_bilinear_fl(buf, u, v);
  }
  else {
    pixel = float4(cubic ? imbuf::interpolate_cubic_bspline_byte(buf, u, v) :
                           imbuf::interpolate_bilinear_byte(buf, u, v)) / 255.0f;
    if (c.encode_srgb) {
      srgb_to_linearrgb_v3_v3(pixel, pixel);
    }
  }
  std::copy_n(&pixel.x, 4, rgba);
  BKE_image_release_ibuf(entry->image, buf, handle);
  return true;
}

void tex_material_cache_stats_get(TexMaterializeCacheStats *r_stats)
{
  if (r_stats == nullptr) {
    return;
  }
  MaterializeCache &cache = materialize_cache();
  std::lock_guard<std::recursive_mutex> lock(cache.mutex);
  *r_stats = cache.stats;
}

}  // namespace blender
