/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Per-output revision keys and dependency invalidation for the native GPU Texture evaluator
 * (task GPU03).
 *
 * Every node output is identified by its #OutputIdentity (`node key`, `socket`). Its
 * #Digest revision is derived recursively from everything that can change the produced
 * pixels:
 *
 * - the node type id and type tag,
 * - its parameters (order independent, bit exact floats with -0/NaN canonicalization),
 * - the referenced image datablocks (persistent id, content hash, sequence frame, color
 *   space, alpha flag, tileable flag),
 * - the revisions of all upstream outputs feeding its input sockets,
 * - the evaluation environment: frame, width/height, coordinate domain, tileable flag,
 *   border extension and GPU context identifier.
 *
 * The cache stores entries keyed by #OutputIdentity and compares the stored digest with the
 * freshly computed one. A branch whose inputs did not change keeps its digest and yields a
 * hit; a changed parameter/image invalidates only that node and its downstream consumers.
 * Explicit dependency invalidation (`invalidate_output`, `invalidate_node`,
 * `invalidate_image`) walks the recorded upstream edges and removes all affected entries,
 * returning the payload handles that the allocator (GPU02/GPU05) must release.
 *
 * This module owns no GPU resources: it stores opaque `payload_id` handles and metadata.
 * Memory budgeting, allocation, sampling (GPU04) and dispatch (GPU05) are separate tasks.
 * No Blender dependencies: plain C++17, testable standalone with `TEX_GPU_GRAPH_STANDALONE`
 *.
 */

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "node_texture_gpu_graph.hh"

namespace blender::tex_gpu_graph {

/* -------------------------------------------------------------------- */
/** \name Hashing
 * \{ */

/** SHA-256 digest as 64 lowercase hexadecimal characters. */
using Digest = std::string;

/** SHA-256 of raw bytes. Used for cache keys and exposed to the tests. */
std::string sha256_hex(const std::string &data);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cache request description
 * \{ */

enum class ParamKind : uint8_t {
  Bool,
  Int,
  Float,
  String,
  Vector2,
  Vector3,
  Vector4,
  Color,
};

const char *param_kind_name(ParamKind kind);

/** One typed node parameter. Only the field matching `kind` participates in the revision. */
struct Param {
  std::string name;
  ParamKind kind = ParamKind::Float;
  bool b = false;
  int i = 0;
  float f = 0.0f;
  std::vector<float> vec;
  std::string s;

  static Param boolean(std::string name, bool value);
  static Param integer(std::string name, int value);
  static Param number(std::string name, float value);
  static Param text(std::string name, std::string value);
  static Param vector2(std::string name, float x, float y);
  static Param vector3(std::string name, float x, float y, float z);
  static Param vector4(std::string name, float x, float y, float z, float w);
  static Param color(std::string name, float r, float g, float b, float a);
};

/**
 * External image datablock referenced by a node (Image Texture node, image socket).
 * `content_hash` is the persistent content identifier (file hash / packed data hash /
 * generated image settings hash) supplied by the integration layer.
 */
struct ImageRef {
  std::string id;
  std::string content_hash;
  /** Frame of the image sequence; ignored unless `animated` is true. */
  int frame = 0;
  bool animated = false;
  std::string color_space = "Linear";
  bool has_alpha = true;
  bool tileable = false;

  bool operator==(const ImageRef &other) const;
  bool operator!=(const ImageRef &other) const
  {
    return !(*this == other);
  }
};

/** One node participating in the cache graph. */
struct CacheNode {
  /** Unique node key (bNode identifier converted by the integration layer). */
  std::string key;
  /** `TEX_NODE_*` id; `0` with an empty tag is rejected. */
  int type_id = 0;
  /** Optional stable type name for nodes without a `TEX_NODE_*` id yet. */
  std::string type_tag;
  std::vector<Param> params;
  /** Ids into #CacheRequest::images referenced by this node. */
  std::vector<std::string> images;
};

/** Global evaluation environment. Any change invalidates every cached output. */
struct EvalContext {
  int frame = 0;
  int width = 512;
  int height = 512;
  Domain domain;
  bool tileable = false;
  Extension border_x = Extension::Clip;
  Extension border_y = Extension::Clip;
  /** GPU context identity: device/backend/driver-relevant generation string. */
  std::string gpu_context = "gpu0";
};

struct CacheRequest {
  std::vector<CacheNode> nodes;
  /** Value links, same convention as the planner (`from_node.from_socket -> to_node`). */
  std::vector<Link> links;
  std::vector<ImageRef> images;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Revisions
 * \{ */

struct OutputIdentity {
  std::string node;
  int socket = 0;

  bool operator==(const OutputIdentity &other) const
  {
    return socket == other.socket && node == other.node;
  }
  bool operator!=(const OutputIdentity &other) const
  {
    return !(*this == other);
  }
  bool operator<(const OutputIdentity &other) const
  {
    if (node != other.node) {
      return node < other.node;
    }
    return socket < other.socket;
  }
};

std::string identity_to_string(const OutputIdentity &identity);

struct NodeRevision {
  std::string node;
  /** Digest of the node value (type, params, images, upstream revisions, environment). */
  Digest value_digest;
  /** Direct upstream output identities (sorted, unique) for dependency invalidation. */
  std::vector<OutputIdentity> upstream;
  /** Image ids directly referenced by this node (sorted, unique). */
  std::vector<std::string> image_deps;
};

/** Revision of one output socket given the node value digest and the socket index. */
Digest output_revision(const Digest &value_digest, int socket);

/** Result of #compute_revisions. When `ok` is false, `error` explains the cause. */
struct RevisionTable {
  bool ok = false;
  std::string error;
  /** One entry per request node, in request order. */
  std::vector<NodeRevision> nodes;
  /** Node key -> index into `nodes`. */
  std::map<std::string, int> index;

  const NodeRevision *find(const std::string &node_key) const;
  /** Output digest or empty string when the node is unknown, the socket negative or !ok. */
  Digest revision(const std::string &node_key, int socket) const;
};

/**
 * Compute the revision digest of every node output in `request` under `context`.
 * Link declaration order and parameter order do not affect the result. Cycles, duplicate or
 * empty node keys, invalid links, missing node types and unknown image references set
 * `ok=false` and fill `error`.
 */
RevisionTable compute_revisions(const CacheRequest &request, const EvalContext &context);

/** Text dump of a request revision table, deterministic, used by diagnostics and tests. */
std::string revisions_to_string(const CacheRequest &request, const RevisionTable &table);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Output cache
 * \{ */

enum class LookupStatus : uint8_t {
  /** No entry for this output identity. */
  Miss,
  /** Entry present with an equal revision. */
  Hit,
  /** Entry present but its revision differs from the requested one. */
  Stale,
};

const char *lookup_status_name(LookupStatus status);

struct CacheEntry {
  OutputIdentity identity;
  Digest revision;
  ImageContract contract;
  /** Opaque payload handle owned by the allocator (GPU02/GPU05). 0 means unset. */
  uint64_t payload_id = 0;
  uint64_t payload_bytes = 0;
  /** Direct upstream output identities recorded at store time. */
  std::vector<OutputIdentity> upstream;
  /** Direct image dependencies recorded at store time. */
  std::vector<std::string> image_deps;
  /** Monotonic access counter, for LRU budgeting by GPU02. */
  uint64_t last_used = 0;
  /** Accumulated cache hits for this entry. */
  uint32_t uses = 0;
};

struct LookupResult {
  LookupStatus status = LookupStatus::Miss;
  uint64_t payload_id = 0;
  uint64_t payload_bytes = 0;
  Digest stored_revision;
  uint32_t uses = 0;
  uint64_t last_used = 0;
};

struct StoreResult {
  /** No previous entry for this identity. */
  bool inserted = false;
  /** A previous entry was replaced (stale revision or same revision re-stored). */
  bool replaced = false;
  /** The previous entry carried a different payload handle that must be released. */
  bool has_released_payload = false;
  uint64_t released_payload_id = 0;
  Digest released_revision;
};

struct InvalidationResult {
  std::vector<OutputIdentity> removed;
  std::vector<uint64_t> released_payloads;
};

struct CacheStats {
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t stale = 0;
  uint64_t stores = 0;
  uint64_t stores_replaced = 0;
  uint64_t invalidations = 0;
  uint64_t payloads_released = 0;
};

class OutputCache {
 public:
  /** Current revision of an output: lookup and record a hit/stale/miss. */
  LookupResult lookup(const OutputIdentity &identity, const Digest &revision);

  /**
   * Convenience overload: lookup using the revision from `table`. Returns a miss when the
   * table has no revision for this output.
   */
  LookupResult lookup(const OutputIdentity &identity, const RevisionTable &table);

  /**
   * Insert or replace the entry of `identity`. Replaces any stale entry for the same
   * identity and reports its payload handle for release. Returns the store outcome.
   */
  StoreResult store(const OutputIdentity &identity,
                    const Digest &revision,
                    const ImageContract &contract,
                    uint64_t payload_id,
                    std::vector<OutputIdentity> upstream = {},
                    std::vector<std::string> image_deps = {},
                    uint64_t payload_bytes = 0);

  /**
   * Convenience overload: store an output with its revision, upstream edges and image
   * dependencies taken from `table`/`request`. Returns an empty result when `table` has no
   * revision for the output.
   */
  StoreResult store_from_table(const OutputIdentity &identity,
                               const RevisionTable &table,
                               const ImageContract &contract,
                               uint64_t payload_id,
                               uint64_t payload_bytes = 0);

  /** Remove `identity` and every cached entry that transitively depends on it. */
  InvalidationResult invalidate_output(const OutputIdentity &identity);
  /** Remove every cached output of `node_key` and all their downstream dependents. */
  InvalidationResult invalidate_node(const std::string &node_key);
  /** Remove every entry that directly or transitively depends on `image_id`. */
  InvalidationResult invalidate_image(const std::string &image_id);
  /**
   * Remove entries whose identity is missing from `latest` or whose stored revision differs
   * from the latest computed revision, plus every entry downstream of them.
   */
  InvalidationResult prune_stale(const RevisionTable &latest);
  /** Remove everything. */
  InvalidationResult clear();

  const CacheEntry *find(const OutputIdentity &identity) const;
  size_t size() const
  {
    return entries_.size();
  }
  /** Entries ordered by identity. */
  const std::map<OutputIdentity, CacheEntry> &entries() const
  {
    return entries_;
  }
  CacheStats stats() const
  {
    return stats_;
  }
  /** Monotonic access stamp, useful to build an LRU with GPU02. */
  uint64_t access_clock() const
  {
    return clock_;
  }

 private:
  void remove_entries(const std::vector<OutputIdentity> &seeds,
                      InvalidationResult *r_result);
  InvalidationResult finish_invalidation(InvalidationResult &result);

  std::map<OutputIdentity, CacheEntry> entries_;
  CacheStats stats_;
  uint64_t clock_ = 0;
};

/** \} */

}  // namespace blender::tex_gpu_graph
