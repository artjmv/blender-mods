/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Blender <-> GPU infrastructure bridge (GPU01-GPU04). See node_texture_gpu_integration.hh.
 */

#include "node_texture_gpu_integration.hh"
#include "node_texture_profiler.hh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "BLI_listbase.hh"
#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "DNA_ID.h"
#include "DNA_colorband_types.h"
#include "DNA_color_types.h"
#include "DNA_image_types.h"
#include "DNA_node_types.h"
#include "DNA_packedfile_types.h"
#include "DNA_texture_types.h"

#include "BKE_global.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_image.hh"
#include "BKE_texture.h"

#include "IMB_imbuf.hh"

#include "GPU_context.hh"
#include "GPU_texture.hh"

namespace blender::tex_gpu_integration {

std::string node_key(const bNodeTree &ntree, const bNode &node)
{
  const std::string scope = tree_scope_key(ntree);
  if (node.identifier > 0) {
    return scope + ":" + std::to_string(node.identifier);
  }
  return scope + ":node:" + node.name;
}

namespace {

constexpr int MAX_RESOLVE_DEPTH = 512;

const bNodeSocket *input_socket_at(const bNode &node, const int index)
{
  if (index < 0) {
    return nullptr;
  }
  int i = 0;
  for (const bNodeSocket &sock : node.inputs) {
    if (i == index) {
      return &sock;
    }
    i++;
  }
  return nullptr;
}

int socket_index_in(const ListBaseT<bNodeSocket> &sockets, const bNodeSocket *target)
{
  int i = 0;
  for (const bNodeSocket &sock : sockets) {
    if (&sock == target) {
      return i;
    }
    i++;
  }
  return -1;
}

struct FlatCtx {
  const bNodeTree *tree = nullptr;
  TexProfilerGroup profiler_group;
  std::string profiler_path;
  /** Group/nested instance id (0 for nodes in the root tree). */
  int instance = 0;
  /** Group instance node in the parent tree; null at the root and inside nested textures. */
  const bNode *group_node = nullptr;
  const FlatCtx *parent = nullptr;
  bool nested = false;
  /** Nesting depth of group instances. */
  int depth = 0;
};

int output_index_of(const bNode &node, const bNodeSocket *sock)
{
  return socket_index_in(node.outputs, sock);
}

/** Flatten the evaluation graph once: groups expand into real nodes, per-instance keys keep
 * shared group trees distinct, reroutes/muted nodes resolve to their real producer and
 * TextureNodeParameter nodes stay as Parameter bindings. */
class FlatGraphBuilder {
 public:
  FlatGraphBuilder(const bNodeTree &root_tree, FlatGraph &graph, const Tex *root_tex)
      : root_tree_(root_tree), graph_(graph), root_tex_(root_tex)
  {
  }

  /** Resolve `sock` (input of a node in `ctx`) into its source binding. */
  FlatBinding resolve_in(const FlatCtx &ctx, const bNodeSocket &sock, const int depth)
  {
    if (depth > MAX_RESOLVE_DEPTH) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
      return {};
    }
    const bNodeLink *link = sock.link;
    if (link != nullptr && !(link->flag & NODE_LINK_MUTED) && link->fromnode != nullptr &&
        link->fromsock != nullptr)
    {
      if (!(link->flag & NODE_LINK_VALID)) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Invalid node link");
        return {};
      }
      return resolve_out(ctx, *link->fromnode, *link->fromsock, depth + 1);
    }
    return make_constant(&sock);
  }

  /** Resolve output `outsock` of `node` (living in `ctx`) into its source binding. */
  FlatBinding resolve_out(const FlatCtx &ctx,
                          const bNode &node,
                          const bNodeSocket &outsock,
                          const int depth)
  {
    if (depth > MAX_RESOLVE_DEPTH) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
      return {};
    }
    if (node.is_reroute()) {
      const bNodeSocket *in = static_cast<const bNodeSocket *>(node.inputs.first());
      if (in == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Reroute node has no input socket");
        return {};
      }
      return resolve_in(ctx, *in, depth + 1);
    }
    if (node.is_muted()) {
      const bNodeSocket *internal = outsock.runtime ? outsock.runtime->internal_link_input :
                                                      nullptr;
      if (internal != nullptr) {
        return resolve_in(ctx, *internal, depth + 1);
      }
      return make_constant(&outsock);
    }
    if (node.idname != nullptr && STREQ(node.idname, "TextureNodeParameter")) {
      FlatBinding binding;
      binding.kind = FlatBinding::Kind::Parameter;
      binding.parameter = &node;
      binding.socket = output_index_of(node, &outsock);
      return binding;
    }
    if (node.is_group_input()) {
      if (ctx.group_node != nullptr && ctx.parent != nullptr) {
        const int out_index = output_index_of(node, &outsock);
        const bNodeSocket *sock = input_socket_at(*ctx.group_node, out_index);
        if (sock != nullptr) {
          return resolve_in(*ctx.parent, *sock, depth + 1);
        }
      }
      return make_constant(&outsock);
    }
    if (node.is_group()) {
      const bNodeTree *ngroup = id_cast<const bNodeTree *>(node.id);
      if (ngroup == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Group node has no node tree");
        return {};
      }
      for (const FlatCtx *active = &ctx; active != nullptr; active = active->parent) {
        if (active->tree == ngroup) {
          fail(TEX_EVAL_FALLBACK_CYCLES, "Recursive texture dependency (group)");
          return {};
        }
      }
      if (ctx.depth + 1 > 64) {
        fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
        return {};
      }
      TexProfilerSession *profiler = tex_profiler_get_thread_session();
      const double prepare_start = profiler ? tex_profiler_now_ms() : 0.0;
      BKE_ntree_update_after_single_tree_change(*G.main, const_cast<bNodeTree &>(*ngroup));
      const_cast<bNodeTree *>(ngroup)->ensure_topology_cache();
      const bNode *gout = ngroup->group_output_node();
      if (gout == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Group has no output node");
        return {};
      }
      const int out_index = output_index_of(node, &outsock);
      const bNodeSocket *gout_sock = input_socket_at(*gout, out_index);
      if (gout_sock == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Group output socket not found");
        return {};
      }
      FlatCtx child;
      child.tree = ngroup;
      /* All outputs of one group call share its flat nodes. This lets the planner
       * keep one cross-pass image per producer socket until its last consumer.
       * Separate calls of the same group tree may have different input bindings. */
      const auto [instance, inserted] = group_instances_.try_emplace(
          std::make_pair(ctx.instance, &node), next_instance_);
      if (inserted) {
        next_instance_++;
      }
      child.instance = instance->second;
      child.group_node = &node;
      child.parent = &ctx;
      child.nested = ctx.nested;
      child.depth = ctx.depth + 1;
      if (profiler != nullptr) {
        const double prepare_ms = tex_profiler_now_ms() - prepare_start;
        std::string instance_path = ":" + std::to_string(node.identifier);
        const FlatCtx *owner = &ctx;
        while (owner->group_node != nullptr) {
          instance_path = ":" + std::to_string(owner->group_node->identifier) + instance_path;
          owner = owner->parent;
        }
        const std::string key = "group:" + tree_scope_key(*owner->tree) + instance_path;
        child.profiler_path = owner->profiler_path + instance_path;
        child.profiler_group = {key, node.name};
        tex_profiler_node_set_info(profiler, key.c_str(), node.name, "TextureNodeGroup");
        tex_profiler_node_end(profiler, key.c_str(), prepare_ms, prepare_ms, true, false);
      }
      return resolve_in(child, *gout_sock, depth + 1);
    }
    if (node.is_group_output()) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Group output cannot be used as a producer");
      return {};
    }
    const int flat = collect_node(ctx, node, depth + 1);
    if (!graph_.ok || flat < 0) {
      return {};
    }
    const int out_index = output_index_of(node, &outsock);
    if (out_index < 0) {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Output socket not found in node");
      return {};
    }
    FlatBinding binding;
    binding.kind = FlatBinding::Kind::Node;
    binding.node = flat;
    binding.socket = out_index;
    return binding;
  }

  int collect_node(const FlatCtx &ctx, const bNode &node, const int depth)
  {
    if (depth > MAX_RESOLVE_DEPTH) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too deep or has a cycle");
      return -1;
    }
    const std::pair<int, const bNode *> state_key{ctx.instance, &node};
    const auto state_it = state_.find(state_key);
    if (state_it != state_.end()) {
      if (state_it->second == 1) {
        fail(TEX_EVAL_FALLBACK_CYCLES, "Dependency cycle detected in node tree");
        return -1;
      }
      return index_.find(state_key)->second;
    }
    if (graph_.nodes.size() >= 2048) {
      fail(TEX_EVAL_FALLBACK_CYCLES, "Node tree is too large");
      return -1;
    }
    const bool is_parameter = node.idname != nullptr && STREQ(node.idname, "TextureNodeParameter");
    if (node.is_group() || node.is_group_input() || node.is_group_output() || node.is_reroute() ||
        node.is_muted() || is_parameter)
    {
      fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Node is not supported by this backend");
      return -1;
    }
    state_[state_key] = 1;
    const int flat = static_cast<int>(graph_.nodes.size());
    FlatNode fn;
    fn.node = &node;
    if (tex_profiler_get_thread_session()) {
      fn.profiler_key = "node" + ctx.profiler_path + ":" + std::to_string(node.identifier);
    }
    for (const FlatCtx *owner = &ctx; owner; owner = owner->parent) {
      if (!owner->profiler_group.key.empty()) {
        fn.profiler_groups.push_back(owner->profiler_group);
      }
    }
    fn.instance = ctx.instance;
    fn.nested = ctx.nested;
    graph_.nodes.push_back(fn);
    std::string key = node_key(root_tree_, node);
    if (ctx.instance != 0) {
      key += "|i" + std::to_string(ctx.instance);
    }
    graph_.keys.push_back(std::move(key));
    graph_.inputs.emplace_back();
    graph_.nested.emplace_back();
    index_[state_key] = flat;

    if (node.type_legacy == TEX_NODE_TEXTURE) {
      const Tex *nested = id_cast<const Tex *>(node.id);
      if (nested == nullptr || node.custom2 != 0) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Missing texture");
        return flat;
      }
      if (!nested->use_nodes || nested->nodetree == nullptr) {
        fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE, "Nested texture has no node tree");
        return flat;
      }
      if (root_tex_ == nested) {
        fail(TEX_EVAL_FALLBACK_CYCLES, "Recursive texture dependency");
        return flat;
      }
      for (const Tex *active : nested_chain_) {
        if (active == nested) {
          fail(TEX_EVAL_FALLBACK_CYCLES, "Recursive texture dependency");
          return flat;
        }
      }
      bNodeTree *nnt = nested->nodetree;
      BKE_ntree_update_after_single_tree_change(*G.main, *nnt);
      nnt->ensure_topology_cache();
      const bNode *out_node = BKE_texture_selected_output_node(nested);
      if (out_node == nullptr || out_node->inputs.first() == nullptr) {
        fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "Nested texture has no output");
        return flat;
      }
      FlatCtx nested_ctx;
      nested_ctx.tree = nnt;
      nested_ctx.instance = next_instance_++;
      nested_ctx.nested = true;
      nested_ctx.profiler_path = ctx.profiler_path + ":nested:" + std::to_string(node.identifier);
      nested_chain_.push_back(nested);
      FlatNested resolved;
      resolved.channel = int(TextureChannel(out_node->custom2));
      resolved.input = resolve_in(
          nested_ctx, *static_cast<const bNodeSocket *>(out_node->inputs.first()), 0);
      nested_chain_.pop_back();
      if (!graph_.ok) {
        return flat;
      }
      resolved.valid = true;
      graph_.nested[flat] = resolved;
    }

    /* Resolve the selector before visiting the branches. Keep socket indices stable for
     * code generation and cache dependencies. Float switches interpolate between endpoints. */
    const char *inactive = nullptr;
    for (const bNodeSocket &sock : node.inputs) {
      if ((sock.flag & SOCK_UNAVAIL) || (inactive && STREQ(sock.identifier, inactive))) {
        graph_.inputs[flat].push_back(make_constant(&sock));
        continue;
      }
      FlatBinding binding = resolve_in(ctx, sock, depth + 1);
      if (!graph_.ok) {
        return flat;
      }
      if (node.type_legacy == TEX_NODE_MODERN_SWITCH && STREQ(sock.identifier, "Factor") &&
          binding.kind == FlatBinding::Kind::Constant && binding.const_socket &&
          binding.const_socket->default_value)
      {
        const bNodeSocket &selector = *binding.const_socket;
        if (selector.type == SOCK_BOOLEAN) {
          inactive = selector.default_value_typed<bNodeSocketValueBoolean>()->value ? "False" :
                                                                                     "True";
        }
        else if (selector.type == SOCK_FLOAT) {
          const float value = selector.default_value_typed<bNodeSocketValueFloat>()->value;
          if (value == 0.0f || value == 1.0f) {
            inactive = value == 1.0f ? "False" : "True";
          }
        }
      }
      graph_.inputs[flat].push_back(binding);
    }
    state_[state_key] = 2;
    if (!ctx.nested) {
      graph_.plan_nodes.push_back(flat);
    }
    return flat;
  }

  void fail(const int reason, const std::string &message)
  {
    if (graph_.ok) {
      graph_.ok = false;
      graph_.reason = reason;
      graph_.error = message;
    }
  }

 private:
  FlatBinding make_constant(const bNodeSocket *sock)
  {
    FlatBinding binding;
    binding.kind = FlatBinding::Kind::Constant;
    binding.const_socket = sock;
    return binding;
  }

  const bNodeTree &root_tree_;
  FlatGraph &graph_;
  const Tex *root_tex_ = nullptr;
  int next_instance_ = 1;
  std::map<std::pair<int, const bNode *>, int> group_instances_;
  std::vector<const Tex *> nested_chain_;
  std::map<std::pair<int, const bNode *>, int> state_;
  std::map<std::pair<int, const bNode *>, int> index_;
};

}  // namespace

bool build_flat_graph(const bNodeTree &ntree,
                      const Span<TexEvalTarget> targets,
                      const bool allow_constant_targets,
                      const Tex *root_tex,
                      FlatGraph *r_graph)
{
  FlatGraph graph;
  if (r_graph == nullptr) {
    return false;
  }
  if (targets.is_empty()) {
    graph.ok = false;
    graph.reason = TEX_EVAL_FALLBACK_EMPTY;
    graph.error = "no evaluation targets";
    *r_graph = std::move(graph);
    return false;
  }
  BKE_ntree_update_after_single_tree_change(*G.main, const_cast<bNodeTree &>(ntree));
  const_cast<bNodeTree &>(ntree).ensure_topology_cache();

  FlatGraphBuilder builder(ntree, graph, root_tex);
  FlatCtx root;
  root.tree = &ntree;
  for (const TexEvalTarget &spec : targets) {
    if (spec.node == nullptr) {
      builder.fail(TEX_EVAL_FALLBACK_INVALID_TARGET, "target node is null");
      break;
    }
    const bNodeSocket *sock = input_socket_at(*spec.node, spec.color_input_index);
    if (sock == nullptr) {
      builder.fail(TEX_EVAL_FALLBACK_INVALID_TARGET,
                   "target has no input socket at the requested index");
      break;
    }
    FlatBinding color = builder.resolve_in(root, *sock, 0);
    if (!graph.ok) {
      break;
    }
    if (!allow_constant_targets && color.kind == FlatBinding::Kind::Constant) {
      builder.fail(TEX_EVAL_FALLBACK_UNSUPPORTED_NODE,
                   "target input is not connected to a node");
      break;
    }
    graph.targets.push_back(color);
    const bool has_alpha = spec.alpha_input_index >= 0;
    graph.target_has_alpha.push_back(has_alpha);
    if (has_alpha) {
      const bNodeSocket *alpha_sock = input_socket_at(*spec.node, spec.alpha_input_index);
      if (alpha_sock == nullptr) {
        builder.fail(TEX_EVAL_FALLBACK_INVALID_TARGET,
                     "target has no alpha input socket at the requested index");
        break;
      }
      FlatBinding alpha = builder.resolve_in(root, *alpha_sock, 0);
      if (!graph.ok) {
        break;
      }
      graph.target_alpha.push_back(alpha);
    }
    else {
      graph.target_alpha.push_back(FlatBinding{});
    }
  }
  if (!graph.ok) {
    /* Keep partial targets consistent. */
    graph.targets.clear();
    graph.target_alpha.clear();
    graph.target_has_alpha.clear();
  }
  *r_graph = std::move(graph);
  return r_graph->ok;
}

namespace {

static void add_socket_default_param(const bNodeSocket &sock,
                                     const std::string &prefix,
                                     std::vector<tex_gpu_graph::Param> &params)
{
  const void *value = sock.default_value;
  if (value == nullptr) {
    return;
  }
  switch (sock.type) {
    case SOCK_FLOAT: {
      const auto *v = static_cast<const bNodeSocketValueFloat *>(value);
      params.push_back(tex_gpu_graph::Param::number(prefix + "float", v->value));
      break;
    }
    case SOCK_INT: {
      const auto *v = static_cast<const bNodeSocketValueInt *>(value);
      params.push_back(tex_gpu_graph::Param::integer(prefix + "int", v->value));
      break;
    }
    case SOCK_BOOLEAN: {
      const auto *v = static_cast<const bNodeSocketValueBoolean *>(value);
      params.push_back(tex_gpu_graph::Param::boolean(prefix + "bool", v->value));
      break;
    }
    case SOCK_VECTOR: {
      const auto *v = static_cast<const bNodeSocketValueVector *>(value);
      params.push_back(tex_gpu_graph::Param::vector3(
          prefix + "vector", v->value[0], v->value[1], v->value[2]));
      break;
    }
    case SOCK_RGBA: {
      const auto *v = static_cast<const bNodeSocketValueRGBA *>(value);
      params.push_back(tex_gpu_graph::Param::color(
          prefix + "color", v->value[0], v->value[1], v->value[2], v->value[3]));
      break;
    }
    case SOCK_STRING: {
      const auto *v = static_cast<const bNodeSocketValueString *>(value);
      params.push_back(tex_gpu_graph::Param::text(prefix + "string", v->value));
      break;
    }
    case SOCK_MENU: {
      const auto *v = static_cast<const bNodeSocketValueMenu *>(value);
      params.push_back(tex_gpu_graph::Param::integer(prefix + "menu", v->value));
      break;
    }
    default:
      break;
  }
}

void add_socket_params(const bNode &node, std::vector<tex_gpu_graph::Param> &params)
{
  /* Input defaults carry node settings; output defaults carry values produced by dynamic
   * nodes such as TextureNodeParameter (its Value lives on the output socket). Both take
   * part in the cache revision so editing either invalidates cached results. */
  int index = 0;
  for (const bNodeSocket &sock : node.inputs) {
    add_socket_default_param(sock, "in." + std::to_string(index) + ".", params);
    index++;
  }
  index = 0;
  for (const bNodeSocket &sock : node.outputs) {
    add_socket_default_param(sock, "out." + std::to_string(index) + ".", params);
    index++;
  }
}

std::string image_content_hash(const Image &ima)
{
  /* Persistent content identifier: metadata plus a streaming FNV-1a hash of the packed or
   * external file bytes. When no bytes can be read (e.g. missing external file or generated
   * buffer) the metadata and generated settings still distinguish most edits. */
  uint64_t hash = 1469598103934665603ULL;
  auto mix_bytes = [&](const void *data, const size_t size) {
    const unsigned char *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; i++) {
      hash ^= uint64_t(bytes[i]);
      hash *= 1099511628211ULL;
    }
  };
  auto mix_string = [&](const std::string &value) {
    mix_bytes(value.data(), value.size());
    mix_bytes("|", 1);
  };
  mix_string(ima.filepath);
  mix_bytes(&ima.source, sizeof(ima.source));
  mix_bytes(&ima.type, sizeof(ima.type));
  mix_string(ima.colorspace_settings.name);
  mix_bytes(&ima.alpha_mode, sizeof(ima.alpha_mode));
  bool hashed_data = false;
  for (const ImagePackedFile &pf : ima.packedfiles) {
    if (pf.packedfile != nullptr && pf.packedfile->data != nullptr &&
        pf.packedfile->size > 0)
    {
      mix_string(std::string("packed:") + pf.filepath);
      mix_bytes(&pf.packedfile->size, sizeof(pf.packedfile->size));
      mix_bytes(pf.packedfile->data, size_t(pf.packedfile->size));
      hashed_data = true;
    }
  }
  if (!hashed_data && ima.filepath[0] != '\0' && ima.source == IMA_SRC_FILE) {
    FILE *file = fopen(ima.filepath, "rb");
    if (file != nullptr) {
      unsigned char chunk[65536];
      size_t read = 0;
      while ((read = fread(chunk, 1, sizeof(chunk), file)) > 0) {
        mix_bytes(chunk, read);
      }
      fclose(file);
      hashed_data = true;
    }
  }
  mix_bytes(&ima.gen_x, sizeof(ima.gen_x));
  mix_bytes(&ima.gen_y, sizeof(ima.gen_y));
  mix_bytes(&ima.gen_type, sizeof(ima.gen_type));
  mix_bytes(ima.gen_color, sizeof(ima.gen_color));
  /* Generated images have no file bytes; hash their live pixel buffer so edits through
   * `Image.pixels` (paint, scripts, baked buffers) invalidate cached results. */
  if (!hashed_data && ima.source == IMA_SRC_GENERATED) {
    Image *mutable_ima = const_cast<Image *>(&ima);
    ImBuf *ibuf = BKE_image_acquire_ibuf(mutable_ima, nullptr, nullptr);
    if (ibuf != nullptr) {
      mix_bytes(&ibuf->x, sizeof(ibuf->x));
      mix_bytes(&ibuf->y, sizeof(ibuf->y));
      if (const float *pixels = ibuf->float_data()) {
        mix_string("pixels:f32");
        mix_bytes(pixels, size_t(ibuf->x) * size_t(ibuf->y) * 4 * sizeof(float));
        hashed_data = true;
      }
      else if (const unsigned char *pixels = ibuf->byte_data()) {
        mix_string("pixels:u8");
        mix_bytes(pixels, size_t(ibuf->x) * size_t(ibuf->y) * 4);
        hashed_data = true;
      }
      BKE_image_release_ibuf(mutable_ima, ibuf, nullptr);
    }
  }
  std::ostringstream out;
  out << std::hex << hash << (hashed_data ? "|data" : "|meta");
  return out.str();
}

struct StorageHasher {
  uint64_t hash = 1469598103934665603ULL;

  void bytes(const void *data, const size_t size)
  {
    const unsigned char *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; i++) {
      hash ^= uint64_t(p[i]);
      hash *= 1099511628211ULL;
    }
  }
  template<typename T> void value(const T &v)
  {
    bytes(&v, sizeof(v));
  }
  std::string str() const
  {
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
  }
};

void add_node_storage_params(const bNode &node, std::vector<tex_gpu_graph::Param> &params)
{
  using tex_gpu_graph::Param;
  if (node.storage != nullptr) {
    switch (node.type_legacy) {
      case TEX_NODE_VALTORGB: {
        const ColorBand &coba = *static_cast<const ColorBand *>(node.storage);
        StorageHasher h;
        h.value(coba.tot);
        h.value(coba.ipotype);
        h.value(coba.ipotype_hue);
        h.value(coba.color_mode);
        const int count = std::clamp(int(coba.tot), 0, 32);
        for (int i = 0; i < count; i++) {
          h.value(coba.data[i].r);
          h.value(coba.data[i].g);
          h.value(coba.data[i].b);
          h.value(coba.data[i].a);
          h.value(coba.data[i].pos);
        }
        params.push_back(Param::text("storage.colorband", h.str()));
        break;
      }
      case TEX_NODE_CURVE_RGB:
      case TEX_NODE_CURVE_FLOAT:
      case TEX_NODE_CURVE_VECTOR: {
        const CurveMapping &cm = *static_cast<const CurveMapping *>(node.storage);
        StorageHasher h;
        h.value(cm.flag);
        h.value(cm.preset);
        h.value(cm.clipr);
        h.value(cm.black);
        h.value(cm.white);
        h.value(cm.tone);
        for (int c = 0; c < 4; c++) {
          const CurveMap &map = cm.cm[c];
          h.value(map.totpoint);
          h.value(map.range);
          h.value(map.mintable);
          h.value(map.maxtable);
          h.value(map.ext_in);
          h.value(map.ext_out);
          h.value(map.default_handle_type);
          const int count = std::clamp(int(map.totpoint), 0, 4096);
          if (map.curve != nullptr) {
            for (int i = 0; i < count; i++) {
              h.value(map.curve[i].x);
              h.value(map.curve[i].y);
              h.value(map.curve[i].flag);
              h.value(map.curve[i].shorty);
            }
          }
        }
        params.push_back(Param::text("storage.curvemapping", h.str()));
        break;
      }
      case TEX_NODE_MAP_RANGE: {
        const TexMapping &tm = *static_cast<const TexMapping *>(node.storage);
        StorageHasher h;
        h.value(tm.min);
        h.value(tm.max);
        h.value(tm.loc);
        h.value(tm.rot);
        h.value(tm.size);
        h.value(tm.flag);
        h.value(tm.projx);
        h.value(tm.projy);
        h.value(tm.projz);
        h.value(tm.mapping);
        h.value(tm.type);
        h.value(tm.mat);
        params.push_back(Param::text("storage.texmapping", h.str()));
        break;
      }
      case TEX_NODE_SHAPE:
      case 438: { /* Polygon node removed. */
        /* Generator nodes share #NodeTexBase for the tiling bits and the invert toggle. */
        const NodeTexBase &base = *static_cast<const NodeTexBase *>(node.storage);
        StorageHasher h;
        h.value(base.tile_flags);
        h.value(base.invert);
        params.push_back(Param::text("storage.generator", h.str()));
        break;
      }
      case TEX_NODE_TEXTURE: {
        /* Nested texture datablock; its node tree state/dependency is tracked separately. */
        break;
      }
      default: {
        if (node.idname != nullptr && STREQ(node.idname, "NodeImplicitConversion") &&
            node.storage != nullptr)
        {
          const NodeImplicitConversion &ic = *static_cast<const NodeImplicitConversion *>(
              node.storage);
          StorageHasher h;
          h.bytes(ic.type_idname, sizeof(ic.type_idname));
          params.push_back(Param::text("storage.implicit", h.str()));
        }
        else if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX) {
          const Tex &tex = *static_cast<const Tex *>(node.storage);
          StorageHasher h;
          h.value(tex.type);
          h.value(tex.noisetype);
          h.value(tex.noisebasis);
          h.value(tex.noisebasis2);
          h.value(tex.noisedepth);
          h.value(tex.noisesize);
          h.value(tex.turbul);
          h.value(tex.contrast);
          h.value(tex.bright);
          h.value(tex.rfac);
          h.value(tex.gfac);
          h.value(tex.bfac);
          h.value(tex.saturation);
          h.value(tex.flag);
          h.value(tex.tile_flags);
          h.value(tex.dist_amount);
          h.value(tex.ns_outscale);
          h.value(tex.mg_H);
          h.value(tex.mg_lacunarity);
          h.value(tex.mg_octaves);
          h.value(tex.mg_offset);
          h.value(tex.mg_gain);
          h.value(tex.stype);
          h.value(tex.vn_w1);
          h.value(tex.vn_w2);
          h.value(tex.vn_w3);
          h.value(tex.vn_w4);
          h.value(tex.vn_mexp);
          h.value(tex.vn_distm);
          h.value(tex.vn_coltype);
          h.value(tex.nabla);
          h.value(tex.checkerdist);
          params.push_back(Param::text("storage.tex", h.str()));
        }
        else if (node.type_legacy >= TEX_NODE_MODERN_FIRST &&
                 node.type_legacy < TEX_NODE_MODERN_MAX)
        {
          StorageHasher h;
          auto hash_base = [&](const void *ptr) {
            if (ptr == nullptr) {
              h.value(-1);
              return;
            }
            const NodeTexBase &base = *static_cast<const NodeTexBase *>(ptr);
            h.value(base.tile_flags);
            h.value(base.tex_mapping.loc);
            h.value(base.tex_mapping.rot);
            h.value(base.tex_mapping.size);
            h.value(base.tex_mapping.flag);
            h.value(base.tex_mapping.type);
            h.value(base.tex_mapping.mat);
            h.value(base.tex_mapping.min);
            h.value(base.tex_mapping.max);
            h.value(base.color_mapping.bright);
            h.value(base.color_mapping.contrast);
            h.value(base.color_mapping.saturation);
            h.value(base.color_mapping.flag);
            h.value(base.color_mapping.blend_color);
            h.value(base.color_mapping.blend_factor);
            h.value(base.color_mapping.blend_type);
            h.value(base.color_mapping.coba.tot);
            h.value(base.color_mapping.coba.ipotype);
            for (int ci = 0; ci < 32; ci++) {
              h.value(base.color_mapping.coba.data[ci].r);
              h.value(base.color_mapping.coba.data[ci].g);
              h.value(base.color_mapping.coba.data[ci].b);
              h.value(base.color_mapping.coba.data[ci].a);
              h.value(base.color_mapping.coba.data[ci].pos);
            }
          };
          switch (node.type_legacy) {
            case TEX_NODE_MODERN_NOISE:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexNoise *>(node.storage)->dimensions);
              h.value(static_cast<const NodeTexNoise *>(node.storage)->type);
              h.value(static_cast<const NodeTexNoise *>(node.storage)->normalize);
              break;
            case TEX_NODE_MODERN_VORONOI:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexVoronoi *>(node.storage)->dimensions);
              h.value(static_cast<const NodeTexVoronoi *>(node.storage)->feature);
              h.value(static_cast<const NodeTexVoronoi *>(node.storage)->distance);
              h.value(static_cast<const NodeTexVoronoi *>(node.storage)->normalize);
              break;
            case TEX_NODE_MODERN_GABOR:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexGabor *>(node.storage)->type);
              break;
            case TEX_NODE_MODERN_GRADIENT:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexGradient *>(node.storage)->gradient_type);
              break;
            case TEX_NODE_MODERN_WAVE:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexWave *>(node.storage)->wave_type);
              h.value(static_cast<const NodeTexWave *>(node.storage)->bands_direction);
              h.value(static_cast<const NodeTexWave *>(node.storage)->rings_direction);
              h.value(static_cast<const NodeTexWave *>(node.storage)->wave_profile);
              break;
            case TEX_NODE_MODERN_BRICK:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexBrick *>(node.storage)->offset_freq);
              h.value(static_cast<const NodeTexBrick *>(node.storage)->squash_freq);
              h.value(static_cast<const NodeTexBrick *>(node.storage)->offset);
              h.value(static_cast<const NodeTexBrick *>(node.storage)->squash);
              break;
            case TEX_NODE_MODERN_CHECKER:
              hash_base(node.storage);
              break;
            case TEX_NODE_MODERN_MAGIC:
              hash_base(node.storage);
              h.value(static_cast<const NodeTexMagic *>(node.storage)->depth);
              break;
            case TEX_NODE_MODERN_VECTORMATH:
              /* Sin storage: la operacion seleccionada vive en node.custom1. */
              h.value(int(node.custom1));
              break;
            case TEX_NODE_MODERN_SWITCH: {
              const NodeSwitch *sw = static_cast<const NodeSwitch *>(node.storage);
              h.value(sw != nullptr ? int(sw->input_type) : int(SOCK_FLOAT));
              break;
            }
            case TEX_NODE_MODERN_MIX: {
              const NodeShaderMix *mix = static_cast<const NodeShaderMix *>(node.storage);
              if (mix == nullptr) {
                h.value(-1);
                break;
              }
              h.value(int(mix->data_type));
              h.value(int(mix->factor_mode));
              h.value(int(mix->blend_type));
              h.value(int(mix->clamp_factor));
              h.value(int(mix->clamp_result));
              break;
            }
            default:
              break;
          }
          h.value(node.custom2);
          params.push_back(Param::text("storage.modern", h.str()));
        }
        break;
      }
    }
  }
}

}  // namespace

std::string tex_image_content_hash(const Image &ima)
{
  return image_content_hash(ima);
}

std::string tree_scope_key(const bNodeTree &ntree)
{
  /* Pointers are stable for the lifetime of the node tree in the running Blender process.
   * The owner id name is included for readability in diagnostics. Reopening a file creates a
   * new scope, which avoids serving stale GPU payloads across file loads. */
  char buf[96];
  const char *owner = (ntree.owner_id != nullptr && ntree.owner_id->name[0] != '\0') ?
                          ntree.owner_id->name :
                          "tree";
  SNPRINTF(buf, "%s@%p", owner, static_cast<const void *>(&ntree));
  return std::string(buf);
}

std::string current_gpu_context_key()
{
  static std::string cached;
  if (!cached.empty()) {
    return cached;
  }
  char buf[160];
  SNPRINTF(buf, "gpu:%d", int(GPU_backend_type_selection_get()));
  cached = buf;
  if (const char *override_name = std::getenv("TEXTURE_GPU_CONTEXT_KEY")) {
    if (override_name[0] != '\0') {
      cached = override_name;
    }
  }
  return cached;
}

ImageContract target_contract_from_options(const TexEvalOptions &options,
                                           const bool srgb,
                                           const tex_gpu_graph::AlphaMode alpha)
{
  ImageContract contract;
  contract.domain.kind = tex_gpu_graph::DomainKind::Texture2D;
  contract.domain.x_min = options.x_min;
  contract.domain.x_max = options.x_max;
  contract.domain.y_min = options.y_min;
  contract.domain.y_max = options.y_max;
  contract.domain.z = options.z_offset;
  contract.width = options.width > 0 ? options.width : 512;
  contract.height = options.height > 0 ? options.height : 512;
  contract.precision = tex_gpu_graph::Precision::Float32;
  contract.channels = tex_gpu_graph::Channels::RGBA;
  contract.alpha = alpha;
  contract.color_space = srgb ? tex_gpu_graph::ColorSpace::sRGB :
                                tex_gpu_graph::ColorSpace::Linear;
  contract.halo = 0;
  return contract;
}

bool build_plan_request(const bNodeTree &ntree,
                        const Span<TexEvalTarget> targets,
                        const TexEvalOptions &options,
                        const bool tileable,
                        PlanRequest *r_request,
                        std::vector<const bNode *> *r_nodes,
                        std::string *r_error,
                        std::vector<std::string> *r_node_keys,
                        std::vector<std::string> *r_profiler_keys)
{
  if (r_request == nullptr) {
    if (r_error) {
      *r_error = "null plan request";
    }
    return false;
  }
  FlatGraph graph;
  if (!build_flat_graph(ntree, targets, false, nullptr, &graph)) {
    if (r_error) {
      *r_error = graph.error;
    }
    return false;
  }

  PlanRequest request;
  request.tileable = tileable;
  request.nodes.reserve(graph.plan_nodes.size());
  if (r_profiler_keys) {
    r_profiler_keys->clear();
    r_profiler_keys->reserve(graph.plan_nodes.size());
  }
  if (r_node_keys != nullptr) {
    r_node_keys->clear();
    r_node_keys->reserve(graph.plan_nodes.size());
  }
  std::vector<int> plan_index(graph.nodes.size(), -1);
  for (const int flat : graph.plan_nodes) {
    const FlatNode &fn = graph.nodes[flat];
    tex_gpu_graph::NodeDesc desc;
    desc.key = graph.keys[flat];
    if (r_profiler_keys) {
      r_profiler_keys->push_back(fn.profiler_key);
    }
    desc.type_id = fn.node->type_legacy;
    if (fn.node->idname != nullptr && STREQ(fn.node->idname, "NodeImplicitConversion")) {
      desc.class_override.cls = tex_gpu_graph::OpClass::Pointwise;
    }
    if (r_node_keys != nullptr) {
      r_node_keys->push_back(desc.key);
    }
    plan_index[flat] = static_cast<int>(request.nodes.size());
    request.nodes.push_back(std::move(desc));
  }

  for (const int flat : graph.plan_nodes) {
    const int to_index = plan_index[flat];
    const std::vector<FlatBinding> &inputs = graph.inputs[flat];
    for (size_t in_socket = 0; in_socket < inputs.size(); in_socket++) {
      const FlatBinding &binding = inputs[in_socket];
      if (binding.kind != FlatBinding::Kind::Node) {
        continue;
      }
      const int from_index = plan_index[binding.node];
      if (from_index < 0) {
        continue;
      }
      tex_gpu_graph::Link link;
      link.from_node = from_index;
      link.from_socket = binding.socket;
      link.to_node = to_index;
      link.to_socket = static_cast<int>(in_socket);
      request.links.push_back(link);
    }
  }

  const ImageContract contract = target_contract_from_options(options);
  for (const FlatBinding &binding : graph.targets) {
    tex_gpu_graph::OutputRequest output;
    if (binding.kind != FlatBinding::Kind::Node || plan_index[binding.node] < 0) {
      if (r_error) {
        *r_error = "resolved target output socket not found";
      }
      return false;
    }
    output.node = plan_index[binding.node];
    output.socket = binding.socket;
    output.contract = contract;
    request.outputs.push_back(std::move(output));
  }

  *r_request = std::move(request);
  if (r_nodes) {
    r_nodes->clear();
    r_nodes->reserve(graph.plan_nodes.size());
    for (const int flat : graph.plan_nodes) {
      r_nodes->push_back(graph.nodes[flat].node);
    }
  }
  return true;
}

Plan plan_evaluation(const bNodeTree &ntree,
                     const Span<TexEvalTarget> targets,
                     const TexEvalOptions &options,
                     const bool tileable,
                     std::string *r_error)
{
  PlanRequest request;
  std::string error;
  if (!build_plan_request(ntree, targets, options, tileable, &request, nullptr, &error)) {
    if (r_error) {
      *r_error = error;
    }
    Plan plan;
    tex_gpu_graph::Problem problem;
    problem.kind = tex_gpu_graph::ProblemKind::InvalidInput;
    problem.message = error;
    plan.problems.push_back(std::move(problem));
    return plan;
  }
  Plan plan = tex_gpu_graph::plan_passes(request);
  if (r_error) {
    r_error->clear();
    for (const tex_gpu_graph::Problem &problem : plan.problems) {
      if (!r_error->empty()) {
        r_error->append("; ");
      }
      r_error->append(problem.message);
    }
  }
  return plan;
}

EvalContext eval_context_from_options(const TexEvalOptions &options,
                                      const bool tileable,
                                      const std::string &gpu_context)
{
  EvalContext context;
  context.frame = options.cfra;
  context.width = options.width > 0 ? options.width : 512;
  context.height = options.height > 0 ? options.height : 512;
  context.domain.kind = tex_gpu_graph::DomainKind::Texture2D;
  context.domain.x_min = options.x_min;
  context.domain.x_max = options.x_max;
  context.domain.y_min = options.y_min;
  context.domain.y_max = options.y_max;
  context.domain.z = options.z_offset;
  context.tileable = tileable;
  context.border_x = tileable ? tex_gpu_graph::Extension::Repeat :
                                tex_gpu_graph::Extension::Clip;
  context.border_y = tileable ? tex_gpu_graph::Extension::Repeat :
                                tex_gpu_graph::Extension::Clip;
  context.gpu_context = gpu_context;
  return context;
}

bool build_cache_request(const bNodeTree &ntree,
                         const Span<TexEvalTarget> targets,
                         CacheRequest *r_request,
                         std::string *r_error)
{
  if (r_request == nullptr) {
    if (r_error) {
      *r_error = "null cache request";
    }
    return false;
  }
  FlatGraph graph;
  if (!build_flat_graph(ntree, targets, false, nullptr, &graph)) {
    if (r_error) {
      *r_error = graph.error;
    }
    return false;
  }

  CacheRequest request;
  std::map<const Image *, std::string> image_ids;
  std::vector<int> plan_index(graph.nodes.size(), -1);
  for (const int flat : graph.plan_nodes) {
    const FlatNode &fn = graph.nodes[flat];
    const bNode *node = fn.node;
    tex_gpu_graph::CacheNode cn;
    cn.key = graph.keys[flat];
    cn.type_id = node->type_legacy;
    cn.type_tag = node->idname ? node->idname : "";
    cn.params.push_back(tex_gpu_graph::Param::integer("custom1", node->custom1));
    cn.params.push_back(tex_gpu_graph::Param::integer("custom2", node->custom2));
    if (node->type_legacy != TEX_NODE_OUTPUT) {
      cn.params.push_back(tex_gpu_graph::Param::number("custom3", node->custom3));
      cn.params.push_back(tex_gpu_graph::Param::number("custom4", node->custom4));
    }
    add_socket_params(*node, cn.params);
    add_node_storage_params(*node, cn.params);
    /* Resolved constants are inlined into the compiled node. Include their values so edits
     * to group instance inputs or overridden defaults invalidate the cached result. */
    const std::vector<FlatBinding> &bindings = graph.inputs[flat];
    for (size_t in_index = 0; in_index < bindings.size(); in_index++) {
      const FlatBinding &binding = bindings[in_index];
      if (binding.kind == FlatBinding::Kind::Constant && binding.const_socket != nullptr) {
        add_socket_default_param(*binding.const_socket,
                                 "in.const." + std::to_string(in_index) + ".",
                                 cn.params);
      }
    }

    if (node->id != nullptr && GS(node->id->name) == ID_IM) {
      const Image *ima = id_cast<const Image *>(node->id);
      if (ima != nullptr) {
        std::string id = std::string(ima->id.name);
        auto existing = image_ids.find(ima);
        if (existing == image_ids.end()) {
          tex_gpu_graph::ImageRef ref;
          ref.id = id;
          ref.content_hash = image_content_hash(*ima);
          ref.color_space = ima->colorspace_settings.name;
          ref.has_alpha = ima->alpha_mode != IMA_ALPHA_IGNORE;
          image_ids[ima] = id;
          request.images.push_back(std::move(ref));
        }
        cn.images.push_back(id);
      }
    }
    plan_index[flat] = static_cast<int>(request.nodes.size());
    request.nodes.push_back(std::move(cn));
  }

  for (const int flat : graph.plan_nodes) {
    const int to_index = plan_index[flat];
    const std::vector<FlatBinding> &inputs = graph.inputs[flat];
    for (size_t in_socket = 0; in_socket < inputs.size(); in_socket++) {
      const FlatBinding &binding = inputs[in_socket];
      if (binding.kind != FlatBinding::Kind::Node) {
        continue;
      }
      const int from_index = plan_index[binding.node];
      if (from_index < 0) {
        continue;
      }
      tex_gpu_graph::Link link;
      link.from_node = from_index;
      link.from_socket = binding.socket;
      link.to_node = to_index;
      link.to_socket = static_cast<int>(in_socket);
      request.links.push_back(link);
    }
  }

  /* Include the target nodes themselves so their own parameters (output channel,
   * alpha input, use_alpha/color space flags) and their linked alpha/color inputs take part in
   * the revision of the cached target output. */
  std::map<const bNode *, int> target_index;
  for (size_t ti = 0; ti < targets.size(); ti++) {
    const TexEvalTarget &spec = targets[ti];
    if (spec.node == nullptr) {
      continue;
    }
    auto existing = target_index.find(spec.node);
    int node_index = -1;
    if (existing == target_index.end()) {
      tex_gpu_graph::CacheNode cn;
      cn.key = node_key(ntree, *spec.node);
      cn.type_id = spec.node->type_legacy;
      cn.type_tag = spec.node->idname ? spec.node->idname : "target";
      cn.params.push_back(tex_gpu_graph::Param::integer("custom1", spec.node->custom1));
      cn.params.push_back(tex_gpu_graph::Param::integer("custom2", spec.node->custom2));
      add_socket_params(*spec.node, cn.params);
      add_node_storage_params(*spec.node, cn.params);
      if (spec.color_input_index >= 0 && graph.targets[ti].kind == FlatBinding::Kind::Constant &&
          graph.targets[ti].const_socket != nullptr)
      {
        add_socket_default_param(*graph.targets[ti].const_socket,
                                 "target.color.const.",
                                 cn.params);
      }
      if (spec.alpha_input_index >= 0 && graph.target_alpha[ti].kind == FlatBinding::Kind::Constant &&
          graph.target_alpha[ti].const_socket != nullptr)
      {
        add_socket_default_param(*graph.target_alpha[ti].const_socket,
                                 "target.alpha.const.",
                                 cn.params);
      }
      node_index = static_cast<int>(request.nodes.size());
      target_index[spec.node] = node_index;
      request.nodes.push_back(std::move(cn));
    }
    else {
      node_index = existing->second;
    }
    int sock_i = 0;
    for (const bNodeSocket &sock : spec.node->inputs) {
      (void)sock;
      const FlatBinding *binding = nullptr;
      if (sock_i == spec.color_input_index) {
        binding = &graph.targets[ti];
      }
      else if (sock_i == spec.alpha_input_index) {
        binding = &graph.target_alpha[ti];
      }
      if (binding != nullptr && binding->kind == FlatBinding::Kind::Node) {
        const int from_index = plan_index[binding->node];
        if (from_index >= 0) {
          tex_gpu_graph::Link link;
          link.from_node = from_index;
          link.from_socket = binding->socket;
          link.to_node = node_index;
          link.to_socket = sock_i;
          request.links.push_back(link);
        }
      }
      sock_i++;
    }
  }

  *r_request = std::move(request);
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Blender GPU texture allocator (GPU02 backend)
 * \{ */

bool BlenderTextureAllocator::create_texture(const tex_gpu_pool::GpuFormat format,
                                             const int width,
                                             const int height,
                                             const char *debug_name,
                                             void **r_handle,
                                             std::string *r_error)
{
  if (r_handle == nullptr) {
    if (r_error) {
      *r_error = "null output handle";
    }
    return false;
  }
  *r_handle = nullptr;
  if (GPU_context_active_get() == nullptr) {
    if (r_error) {
      *r_error = "no active GPU context";
    }
    return false;
  }
  if (width <= 0 || height <= 0) {
    if (r_error) {
      *r_error = "invalid texture dimensions";
    }
    return false;
  }

  gpu::TextureFormat gpu_format = gpu::TextureFormat::Invalid;
  switch (format) {
    case tex_gpu_pool::GpuFormat::R16F:
      gpu_format = gpu::TextureFormat::SFLOAT_16;
      break;
    case tex_gpu_pool::GpuFormat::RG16F:
      gpu_format = gpu::TextureFormat::SFLOAT_16_16;
      break;
    case tex_gpu_pool::GpuFormat::RGB16F:
      gpu_format = gpu::TextureFormat::SFLOAT_16_16_16;
      break;
    case tex_gpu_pool::GpuFormat::RGBA16F:
      gpu_format = gpu::TextureFormat::SFLOAT_16_16_16_16;
      break;
    case tex_gpu_pool::GpuFormat::R32F:
      gpu_format = gpu::TextureFormat::SFLOAT_32;
      break;
    case tex_gpu_pool::GpuFormat::RG32F:
      gpu_format = gpu::TextureFormat::SFLOAT_32_32;
      break;
    case tex_gpu_pool::GpuFormat::RGB32F:
      gpu_format = gpu::TextureFormat::SFLOAT_32_32_32;
      break;
    case tex_gpu_pool::GpuFormat::RGBA32F:
      gpu_format = gpu::TextureFormat::SFLOAT_32_32_32_32;
      break;
    case tex_gpu_pool::GpuFormat::Invalid:
      break;
  }
  if (gpu_format == gpu::TextureFormat::Invalid) {
    if (r_error) {
      *r_error = "unsupported GPU texture format";
    }
    return false;
  }

  const char *name = (debug_name != nullptr && debug_name[0] != '\0') ? debug_name :
                                                                        "tex_gpu_pool";
  gpu::Texture *texture = GPU_texture_create_2d(
      name, width, height, 1, gpu_format, GPU_TEXTURE_USAGE_GENERAL, nullptr);
  if (texture == nullptr) {
    if (r_error) {
      *r_error = "GPU_texture_create_2d failed";
    }
    return false;
  }
  *r_handle = static_cast<void *>(texture);
  return true;
}

void BlenderTextureAllocator::destroy_texture(void *handle)
{
  if (handle != nullptr) {
    GPU_texture_free(static_cast<gpu::Texture *>(handle));
  }
}

/** \} */

}  // namespace blender::tex_gpu_integration
