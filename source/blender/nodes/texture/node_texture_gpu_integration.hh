/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Integration layer between the Blender Texture Node Editor and the GPU infrastructure
 * modules GPU01-GPU04:
 *
 * - GPU01 `node_texture_gpu_graph.hh`: builds a #PlanRequest from a `bNodeTree` and the
 *   evaluator targets / options, and runs `plan_passes`.
 * - GPU02 `node_texture_gpu_pool.hh`: provides the Blender #TextureAllocator implementation
 *   (`GPU_texture_create_2d` / `GPU_texture_free`).
 * - GPU03 `node_texture_gpu_cache.hh`: builds a #CacheRequest / #EvalContext snapshot from the
 *   tree (node identity, socket defaults, custom fields and Image datablock references).
 * - GPU04 `node_texture_gpu_sampling.hh`: exposes the shared sampling GLSL library and the
 *   CPU reference sampler for GPU05 dispatch and validation.
 *
 * The module also owns `FlatGraph`: the single flattened view of the reachable node tree
 * (groups expanded per instance, reroutes/muted nodes resolved, nested textures described).
 * Both `build_plan_request` / `build_cache_request` and the `node_texture_gpu.cc`
 * `ProgramBuilder` consume this flattened graph; there is no separate group/link walker.
 */

#pragma once

#include "node_texture_profiler.hh"

#include <cstdint>
#include <string>
#include <vector>

#include "BLI_span.hh"

#include "NOD_texture.h"

#include "node_texture_gpu_cache.hh"
#include "node_texture_gpu_graph.hh"
#include "node_texture_gpu_pool.hh"
#include "node_texture_gpu_sampling.hh"

struct bNode;
struct bNodeTree;

namespace blender::tex_gpu_integration {

using tex_gpu_graph::CacheRequest;
using tex_gpu_graph::Domain;
using tex_gpu_graph::EvalContext;
using tex_gpu_graph::ImageContract;
using tex_gpu_graph::Plan;
using tex_gpu_graph::PlanRequest;

/** One resolved input of a flattened node, a target or a nested texture output.
 *
 * Groups are flattened into real nodes, reroutes/muted nodes are resolved to their real
 * producer, and TextureNodeParameter nodes are kept as `Parameter` sources so the compiler can
 * either emit a constant (compute/preview) or bind a shader parameter (material mode). */
struct FlatBinding {
  enum class Kind : uint8_t {
    /** The constant default value of `const_socket`. */
    Constant,
    /** Output of the TextureNodeParameter node stored in `parameter`. */
    Parameter,
    /** Output `socket` of the flattened node `node`. */
    Node,
  };
  Kind kind = Kind::Constant;
  /** Node kind: index into FlatGraph::nodes. */
  int node = -1;
  /** Node/Parameter kind: output socket index on the producer node. */
  int socket = -1;
  /** Constant kind: socket supplying the type and default value. */
  const bNodeSocket *const_socket = nullptr;
  /** Parameter kind: the TextureNodeParameter node (not present in FlatGraph::nodes). */
  const bNode *parameter = nullptr;
};

/** Node of the flattened graph. A group node tree used by two group nodes yields two
 * FlatNode entries with different `instance` values and different resolved inputs. */
struct FlatNode {
  std::string profiler_key;
  std::vector<TexProfilerGroup> profiler_groups;
  const bNode *node = nullptr;
  /** Unique group/nested-texture instance id; 0 for nodes in the root tree. */
  int instance = 0;
  /** True when the node lives inside a nested Tex datablock (TEX_NODE_TEXTURE). */
  bool nested = false;
};

struct FlatNested {
  bool valid = false;
  /** TextureChannel of the selected nested output node. */
  int channel = 0;
  FlatBinding input;
};

/** Flattened evaluation graph for a set of targets. */
struct FlatGraph {
  std::vector<FlatNode> nodes;
  /** Per flat node: stable plan/cache key, unique per group instance. */
  std::vector<std::string> keys;
  /** Per flat node: one binding per input socket of `node`. */
  std::vector<std::vector<FlatBinding>> inputs;
  /** Per flat node: nested texture resolution, only valid for TEX_NODE_TEXTURE nodes. */
  std::vector<FlatNested> nested;
  /** Per target: color input binding. */
  std::vector<FlatBinding> targets;
  /** Per target with an explicit alpha input: alpha input binding. */
  std::vector<FlatBinding> target_alpha;
  std::vector<bool> target_has_alpha;
  /** Indices into `nodes` of the plan/cache nodes (excludes nested-texture content). */
  std::vector<int> plan_nodes;
  bool ok = true;
  /** TexEvalFallback reason describing why the graph could not be built. */
  int reason = 0;
  std::string error;
};

/** Resolve the targets into a flattened graph.
 *
 * `allow_constant_targets` permits targets whose color/alpha input resolves to a constant;
 * callers that require a connected producer (planner and cache) pass false. `root_tex` is the
 * Tex datablock owning `ntree` when there is one (nested texture cycle detection). */
bool build_flat_graph(const bNodeTree &ntree,
                      Span<TexEvalTarget> targets,
                      bool allow_constant_targets,
                      const Tex *root_tex,
                      FlatGraph *r_graph);
/** Build the intermediate-image contract of a target from evaluator options.
 * The current compute evaluator writes straight-alpha linear RGBA32F output, matching
 * #derive_intermediate_contract. `sRGB` and premultiply conversions belong to storage and are
 * opt-in here so callers can request them explicitly. */
ImageContract target_contract_from_options(const TexEvalOptions &options,
                                           bool srgb = false,
                                           tex_gpu_graph::AlphaMode alpha =
                                               tex_gpu_graph::AlphaMode::Straight);

/** Build a GPU01 #PlanRequest from the Blender node tree.
 *
 * Only nodes reachable from the connected producer branches of `targets` are included.
 * Reroute nodes and muted pass-through nodes are followed to their source. Unlinked targets
 * (constant output) cannot be represented as a pass and return false with `r_error`.
 * Unsupported node types are kept with their `type_legacy` so `plan_passes` reports
 * `UnknownNodeClass`. `r_nodes` (optional) receives the `bNode*` per request node index.
 */
bool build_plan_request(const bNodeTree &ntree,
                        Span<TexEvalTarget> targets,
                        const TexEvalOptions &options,
                        bool tileable,
                        PlanRequest *r_request,
                        std::vector<const bNode *> *r_nodes = nullptr,
                        std::string *r_error = nullptr,
                        std::vector<std::string> *r_node_keys = nullptr,
                        std::vector<std::string> *r_profiler_keys = nullptr);

/** Convenience: build and plan in one call. `plan.ok == false` carries diagnostics in
 * `plan.problems` and `r_error` if requested. */
Plan plan_evaluation(const bNodeTree &ntree,
                     Span<TexEvalTarget> targets,
                     const TexEvalOptions &options,
                     bool tileable,
                     std::string *r_error = nullptr);

/** Fill a GPU03 #EvalContext from evaluator options. */
EvalContext eval_context_from_options(const TexEvalOptions &options,
                                      bool tileable,
                                      const std::string &gpu_context = "gpu0");

/** Stable per-tree cache scope prefix. Node keys produced by the integration layer are
 * prefixed with this scope so identical node identifiers in different trees never collide in
 * the global output cache. */
std::string tree_scope_key(const bNodeTree &ntree);

/** Stable cache key of a node in `ntree` (`<scope>:<identifier>` or `<scope>:node:<name>`).
 * Group internals and nested trees qualify with their own tree scope. */
std::string node_key(const bNodeTree &ntree, const bNode &node);

/** GPU context identity string used in cache revisions (backend + device when available). */
std::string current_gpu_context_key();

/** Build a GPU03 #CacheRequest snapshot from the Blender tree.
 *
 * Captures node identity (`identifier`), legacy type id and `idname`, custom integer/float
 * fields, socket default values and referenced Image datablock metadata. Detailed node
 * storage (curves, color ramps, texture storage structs) is not traversed here; GPU05
 * consumers extend `params` for those node types. Image `id` is the datablock name and
 * `content_hash` is derived from available metadata (path, source, color space, alpha);
 * real file-content hashing can be plugged in by GPU05.
 */
bool build_cache_request(const bNodeTree &ntree,
                         Span<TexEvalTarget> targets,
                         CacheRequest *r_request,
                         std::string *r_error = nullptr);

/** GPU02 #TextureAllocator backed by Blender's GPU texture API.
 *
 * Must be called while a GPU context is active (the persistent secondary context owned by
 * the evaluator, or the main context). The allocated `void*` handles are `gpu::Texture*`
 * and are released with `GPU_texture_free`.
 */
class BlenderTextureAllocator final : public tex_gpu_pool::TextureAllocator {
 public:
  bool create_texture(tex_gpu_pool::GpuFormat format,
                      int width,
                      int height,
                      const char *debug_name,
                      void **r_handle,
                      std::string *r_error) override;

  void destroy_texture(void *handle) override;
};

/** Stable hash of the image datablock content used to invalidate cached evaluations when an
 * Image Texture node's referenced image pixels, packed files or metadata change. */
std::string tex_image_content_hash(const Image &ima);

}  // namespace blender::tex_gpu_integration
