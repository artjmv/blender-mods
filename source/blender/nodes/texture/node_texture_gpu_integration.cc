/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Blender <-> GPU infrastructure bridge (GPU01-GPU04). See node_texture_gpu_integration.hh.
 */

#include "node_texture_gpu_integration.hh"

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

struct ResolvedSource {
  const bNode *node = nullptr;
  const bNodeSocket *socket = nullptr;
};

/** Follow links through reroutes and muted pass-through nodes to the real producer output. */
ResolvedSource resolve_producer(const bNodeSocket &sock, const int depth = 0)
{
  if (depth > MAX_RESOLVE_DEPTH) {
    return {};
  }
  const bNodeLink *link = sock.link;
  if (link == nullptr || (link->flag & NODE_LINK_MUTED) || link->fromnode == nullptr ||
      link->fromsock == nullptr)
  {
    return {};
  }
  const bNode *node = link->fromnode;
  const bNodeSocket *fromsock = link->fromsock;
  if (node->is_reroute()) {
    const bNodeSocket *in = static_cast<const bNodeSocket *>(node->inputs.first());
    if (in == nullptr) {
      return {};
    }
    return resolve_producer(*in, depth + 1);
  }
  if (node->is_muted()) {
    const bNodeSocket *internal = fromsock->runtime ? fromsock->runtime->internal_link_input :
                                                       nullptr;
    if (internal != nullptr) {
      return resolve_producer(*internal, depth + 1);
    }
    return {};
  }
  return {node, fromsock};
}

std::string node_key(const bNodeTree &ntree, const bNode &node)
{
  const std::string scope = tree_scope_key(ntree);
  if (node.identifier > 0) {
    return scope + ":" + std::to_string(node.identifier);
  }
  return scope + ":node:" + node.name;
}

struct CollectedGraph {
  std::vector<const bNode *> nodes;
  std::map<const bNode *, int> index;
  /** Producer output -> output request (node index, output socket index). */
  struct TargetRef {
    int node = -1;
    int socket = -1;
  };
  std::vector<TargetRef> targets;
  std::string error;
  bool ok = true;
};

void collect_node(const bNode &node,
                  const int depth,
                  std::vector<const bNode *> &ordered,
                  std::map<const bNode *, int> &index)
{
  if (depth > MAX_RESOLVE_DEPTH) {
    return;
  }
  if (index.find(&node) != index.end()) {
    return;
  }
  index[&node] = -1;
  for (const bNodeSocket &sock : node.inputs) {
    const ResolvedSource src = resolve_producer(sock, depth + 1);
    if (src.node != nullptr) {
      collect_node(*src.node, depth + 1, ordered, index);
    }
  }
  /* Post-order: producers precede consumers (not required by the planner, but deterministic). */
  index[&node] = static_cast<int>(ordered.size());
  ordered.push_back(&node);
}

CollectedGraph collect_graph(const Span<TexEvalTarget> targets)
{
  CollectedGraph graph;
  if (targets.is_empty()) {
    graph.ok = false;
    graph.error = "no evaluation targets";
    return graph;
  }
  for (const TexEvalTarget &spec : targets) {
    if (spec.node == nullptr) {
      graph.ok = false;
      graph.error = "target node is null";
      return graph;
    }
    const bNodeSocket *sock = input_socket_at(*spec.node, spec.color_input_index);
    if (sock == nullptr) {
      graph.ok = false;
      graph.error = "target has no input socket at the requested index";
      return graph;
    }
    const ResolvedSource src = resolve_producer(*sock);
    if (src.node == nullptr || src.socket == nullptr) {
      graph.ok = false;
      graph.error = "target input is not connected to a node";
      return graph;
    }
    collect_node(*src.node, 0, graph.nodes, graph.index);
    const int out_index = socket_index_in(src.node->outputs, src.socket);
    if (out_index < 0) {
      graph.ok = false;
      graph.error = "resolved target output socket not found";
      return graph;
    }
    graph.targets.push_back({graph.index[src.node], out_index});
  }
  return graph;
}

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

static void hash_group_tree_content(const bNodeTree &tree,
                                    StorageHasher &h,
                                    std::vector<const bNodeTree *> &stack);

static void hash_param_list(StorageHasher &h, const std::vector<tex_gpu_graph::Param> &params)
{
  const size_t count = params.size();
  h.value(count);
  for (const tex_gpu_graph::Param &p : params) {
    const size_t name_size = p.name.size();
    h.value(name_size);
    h.bytes(p.name.data(), name_size);
    h.value(int(p.kind));
    h.value(p.b);
    h.value(p.i);
    h.value(p.f);
    const size_t text_size = p.s.size();
    h.value(text_size);
    h.bytes(p.s.data(), text_size);
    const size_t vec_size = p.vec.size();
    h.value(vec_size);
    for (const float v : p.vec) {
      h.value(v);
    }
  }
}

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
      case TEX_NODE_POLYGON: {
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
        if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX) {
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
  if (node.is_group() && node.id != nullptr) {
    params.push_back(Param::text("group.tree", std::string(node.id->name)));
    const bNodeTree *group_tree = id_cast<const bNodeTree *>(node.id);
    if (group_tree != nullptr) {
      StorageHasher h;
      std::vector<const bNodeTree *> stack;
      for (const bNodeSocket &sock : node.outputs) {
        h.value(int(sock.type));
      }
      hash_group_tree_content(*group_tree, h, stack);
      params.push_back(Param::text("group.content", h.str()));
    }
  }
}

static void hash_group_tree_content(const bNodeTree &tree,
                                    StorageHasher &h,
                                    std::vector<const bNodeTree *> &stack)
{
  for (const bNodeTree *active : stack) {
    if (active == &tree) {
      return;
    }
  }
  stack.push_back(&tree);
  int node_count = 0;
  for (const bNode &child : tree.nodes) {
    (void)child;
    node_count++;
  }
  h.value(node_count);
  for (const bNode &child : tree.nodes) {
    h.value(child.identifier);
    h.value(child.type_legacy);
    h.value(child.custom1);
    h.value(child.custom2);
    h.value(child.custom3);
    h.value(child.custom4);
    for (const bNodeSocket &sock : child.inputs) {
      h.value(int(sock.type));
      h.value(int(sock.flag));
    }
    for (const bNodeSocket &sock : child.outputs) {
      h.value(int(sock.type));
    }
    std::vector<tex_gpu_graph::Param> tmp;
    add_socket_params(child, tmp);
    if (!child.is_group()) {
      add_node_storage_params(child, tmp);
    }
    hash_param_list(h, tmp);
    if (child.is_group()) {
      const bNodeTree *sub = id_cast<const bNodeTree *>(child.id);
      if (sub != nullptr) {
        hash_group_tree_content(*sub, h, stack);
      }
    }
  }
  stack.pop_back();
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
                        std::vector<std::string> *r_node_keys)
{
  if (r_request == nullptr) {
    if (r_error) {
      *r_error = "null plan request";
    }
    return false;
  }
  /* Match the existing evaluator: refresh topology before walking links. */
  BKE_ntree_update_after_single_tree_change(*G.main, const_cast<bNodeTree &>(ntree));
  const_cast<bNodeTree &>(ntree).ensure_topology_cache();

  const CollectedGraph graph = collect_graph(targets);
  if (!graph.ok) {
    if (r_error) {
      *r_error = graph.error;
    }
    return false;
  }

  PlanRequest request;
  request.tileable = tileable;
  request.nodes.reserve(graph.nodes.size());
  if (r_node_keys != nullptr) {
    r_node_keys->clear();
    r_node_keys->reserve(graph.nodes.size());
  }
  for (const bNode *node : graph.nodes) {
    tex_gpu_graph::NodeDesc desc;
    desc.key = node_key(ntree, *node);
    desc.type_id = node->type_legacy;
    if (node->idname != nullptr && STREQ(node->idname, "TextureNodeParameter")) {
      /* TextureNodeParameter is a dynamic node without a TEX_NODE_* id. Its output is a
       * constant (compute/preview) or shader parameter (materials), never a pixel pass. */
      desc.class_override.cls = tex_gpu_graph::OpClass::Pointwise;
    }
    if (node->is_group()) {
      /* Group nodes expand inline into their tree during compilation. They are planned as
       * pointwise consumers of their inputs; invalid or non-pointwise groups are rejected by
       * the compiler with an explicit fallback diagnostic. */
      desc.class_override.cls = tex_gpu_graph::OpClass::Pointwise;
    }
    if (r_node_keys != nullptr) {
      r_node_keys->push_back(desc.key);
    }
    request.nodes.push_back(std::move(desc));
  }

  for (size_t node_index = 0; node_index < graph.nodes.size(); node_index++) {
    const bNode &node = *graph.nodes[node_index];
    int in_socket = 0;
    for (const bNodeSocket &sock : node.inputs) {
      const ResolvedSource src = resolve_producer(sock);
      /* TextureNodeParameter is resolved inline by the GPU builder (constant in compute mode,
       * shader parameter in material mode); it never produces a pixel pass, so no plan edge
       * must request its output. */
      if (src.node != nullptr && (src.node->idname == nullptr ||
                                  !STREQ(src.node->idname, "TextureNodeParameter")))
      {
        auto it = graph.index.find(src.node);
        if (it != graph.index.end() && it->second >= 0) {
          const int out_socket = socket_index_in(src.node->outputs, src.socket);
          if (out_socket >= 0) {
            tex_gpu_graph::Link link;
            link.from_node = it->second;
            link.from_socket = out_socket;
            link.to_node = static_cast<int>(node_index);
            link.to_socket = in_socket;
            request.links.push_back(link);
          }
        }
      }
      in_socket++;
    }
  }

  const ImageContract contract = target_contract_from_options(options);
  for (const CollectedGraph::TargetRef &ref : graph.targets) {
    tex_gpu_graph::OutputRequest output;
    output.node = ref.node;
    output.socket = ref.socket;
    output.contract = contract;
    request.outputs.push_back(std::move(output));
  }

  *r_request = std::move(request);
  if (r_nodes) {
    *r_nodes = graph.nodes;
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
  BKE_ntree_update_after_single_tree_change(*G.main, const_cast<bNodeTree &>(ntree));
  const_cast<bNodeTree &>(ntree).ensure_topology_cache();

  const CollectedGraph graph = collect_graph(targets);
  if (!graph.ok) {
    if (r_error) {
      *r_error = graph.error;
    }
    return false;
  }

  CacheRequest request;
  std::map<const Image *, std::string> image_ids;
  for (const bNode *node : graph.nodes) {
    tex_gpu_graph::CacheNode cn;
    cn.key = node_key(ntree, *node);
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
    request.nodes.push_back(std::move(cn));
  }

  for (size_t node_index = 0; node_index < graph.nodes.size(); node_index++) {
    const bNode &node = *graph.nodes[node_index];
    int in_socket = 0;
    for (const bNodeSocket &sock : node.inputs) {
      const ResolvedSource src = resolve_producer(sock);
      /* TextureNodeParameter is resolved inline by the GPU builder (constant in compute mode,
       * shader parameter in material mode) and never produces a pixel pass, but its output
       * value still feeds the cache revision through this edge so editing it invalidates
       * downstream cached results. */
      if (src.node != nullptr) {
        auto it = graph.index.find(src.node);
        if (it != graph.index.end() && it->second >= 0) {
          const int out_socket = socket_index_in(src.node->outputs, src.socket);
          if (out_socket >= 0) {
            tex_gpu_graph::Link link;
            link.from_node = it->second;
            link.from_socket = out_socket;
            link.to_node = static_cast<int>(node_index);
            link.to_socket = in_socket;
            request.links.push_back(link);
          }
        }
      }
      in_socket++;
    }
  }

  /* Include the target nodes themselves so their own parameters (output channel,
   * alpha input, use_alpha/color space flags) and their linked alpha/color inputs take part in
   * the revision of the cached target output. */
  std::map<const bNode *, int> target_index;
  for (const TexEvalTarget &spec : targets) {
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
      node_index = static_cast<int>(request.nodes.size());
      target_index[spec.node] = node_index;
      request.nodes.push_back(std::move(cn));
    }
    else {
      node_index = existing->second;
    }
    int sock_i = 0;
    for (const bNodeSocket &sock : spec.node->inputs) {
      const ResolvedSource src = resolve_producer(sock);
      /* TextureNodeParameter is resolved inline by the GPU builder (constant in compute mode,
       * shader parameter in material mode); it never produces a pixel pass, so no plan edge
       * must request its output. */
      if (src.node != nullptr && (src.node->idname == nullptr ||
                                  !STREQ(src.node->idname, "TextureNodeParameter")))
      {
        auto it = graph.index.find(src.node);
        if (it != graph.index.end() && it->second >= 0) {
          const int out_socket = socket_index_in(src.node->outputs, src.socket);
          if (out_socket >= 0) {
            tex_gpu_graph::Link link;
            link.from_node = it->second;
            link.from_socket = out_socket;
            link.to_node = node_index;
            link.to_socket = sock_i;
            request.links.push_back(link);
          }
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
