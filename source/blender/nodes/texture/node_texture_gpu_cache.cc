/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Per-output revision keys and dependency invalidation for the native GPU Texture evaluator
 * (task GPU03). See node_texture_gpu_cache.hh for the overview.
 */

#include "node_texture_gpu_cache.hh"

#include "node_texture_profiler.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace blender::tex_gpu_graph {

/* -------------------------------------------------------------------- */
/** \name SHA-256
 * \{ */

namespace {

class Sha256 {
 public:
  Sha256()
  {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
  }

  void feed(const void *data, size_t size)
  {
    const uint8_t *bytes = static_cast<const uint8_t *>(data);
    total_bits_ += static_cast<uint64_t>(size) * 8u;
    for (size_t i = 0; i < size; i++) {
      buffer_[buffer_size_++] = bytes[i];
      if (buffer_size_ == 64) {
        compress(buffer_);
        buffer_size_ = 0;
      }
    }
  }

  void feed_string(const std::string &value)
  {
    feed(value.data(), value.size());
  }

  void feed_length_prefixed(const std::string &value)
  {
    feed_u64(static_cast<uint64_t>(value.size()));
    feed(value.data(), value.size());
  }

  void feed_u64(uint64_t value)
  {
    uint8_t bytes[8];
    for (int i = 0; i < 8; i++) {
      bytes[7 - i] = static_cast<uint8_t>((value >> (8 * i)) & 0xFFu);
    }
    feed(bytes, 8);
  }

  void feed_i32(int32_t value)
  {
    feed_u64(static_cast<uint32_t>(value));
  }

  /** Bit exact float encoding with -0.0 canonicalized to +0.0 and NaN to one quiet NaN. */
  void feed_float(float value)
  {
    uint32_t bits = 0;
    if (value == 0.0f) {
      bits = 0;
    }
    else if (std::isnan(value)) {
      bits = 0x7fc00000u;
    }
    else {
      std::memcpy(&bits, &value, sizeof(bits));
    }
    feed_u64(bits);
  }

  std::string hex()
  {
    uint8_t padding[72];
    std::memset(padding, 0, sizeof(padding));
    padding[0] = 0x80;
    const uint64_t bits = total_bits_;
    const size_t pad_size = (buffer_size_ < 56) ? (56 - buffer_size_) : (120 - buffer_size_);
    feed(padding, pad_size);
    uint8_t length_bytes[8];
    for (int i = 0; i < 8; i++) {
      length_bytes[7 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
    }
    feed(length_bytes, 8);
    static const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; i++) {
      for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(digits[(state_[i] >> shift) & 0xFu]);
      }
    }
    return out;
  }

 private:
  static uint32_t rotr(const uint32_t value, const uint32_t bits)
  {
    return (value >> bits) | (value << (32u - bits));
  }

  void compress(const uint8_t block[64])
  {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];
    for (int i = 0; i < 64; i++) {
      const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + s1 + ch + k[i] + w[i];
      const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  uint32_t state_[8];
  uint8_t buffer_[64] = {};
  size_t buffer_size_ = 0;
  uint64_t total_bits_ = 0;
};

}  // namespace

std::string sha256_hex(const std::string &data)
{
  Sha256 sha;
  sha.feed(data.data(), data.size());
  return sha.hex();
}

/* \} */

/* -------------------------------------------------------------------- */
/** \name Parameters and images
 * \{ */

const char *param_kind_name(const ParamKind kind)
{
  switch (kind) {
    case ParamKind::Bool:
      return "bool";
    case ParamKind::Int:
      return "int";
    case ParamKind::Float:
      return "float";
    case ParamKind::String:
      return "string";
    case ParamKind::Vector2:
      return "vector2";
    case ParamKind::Vector3:
      return "vector3";
    case ParamKind::Vector4:
      return "vector4";
    case ParamKind::Color:
      return "color";
  }
  return "unknown";
}

namespace {

Param make_param(std::string name, const ParamKind kind)
{
  Param p;
  p.name = std::move(name);
  p.kind = kind;
  return p;
}

}  // namespace

Param Param::boolean(std::string name, const bool value)
{
  Param p = make_param(std::move(name), ParamKind::Bool);
  p.b = value;
  return p;
}

Param Param::integer(std::string name, const int value)
{
  Param p = make_param(std::move(name), ParamKind::Int);
  p.i = value;
  return p;
}

Param Param::number(std::string name, const float value)
{
  Param p = make_param(std::move(name), ParamKind::Float);
  p.f = value;
  return p;
}

Param Param::text(std::string name, std::string value)
{
  Param p = make_param(std::move(name), ParamKind::String);
  p.s = std::move(value);
  return p;
}

Param Param::vector2(std::string name, const float x, const float y)
{
  Param p = make_param(std::move(name), ParamKind::Vector2);
  p.vec = {x, y};
  return p;
}

Param Param::vector3(std::string name, const float x, const float y, const float z)
{
  Param p = make_param(std::move(name), ParamKind::Vector3);
  p.vec = {x, y, z};
  return p;
}

Param Param::vector4(std::string name, const float x, const float y, const float z, const float w)
{
  Param p = make_param(std::move(name), ParamKind::Vector4);
  p.vec = {x, y, z, w};
  return p;
}

Param Param::color(std::string name, const float r, const float g, const float b, const float a)
{
  Param p = make_param(std::move(name), ParamKind::Color);
  p.vec = {r, g, b, a};
  return p;
}

bool ImageRef::operator==(const ImageRef &other) const
{
  if (id != other.id || content_hash != other.content_hash ||
      animated != other.animated || color_space != other.color_space ||
      has_alpha != other.has_alpha || tileable != other.tileable)
  {
    return false;
  }
  return !animated || frame == other.frame;
}

/* \} */

/* -------------------------------------------------------------------- */
/** \name Revisions
 * \{ */

std::string identity_to_string(const OutputIdentity &identity)
{
  return identity.node + ":" + std::to_string(identity.socket);
}

namespace {

void feed_u64(Sha256 &sha, const uint64_t value)
{
  sha.feed_u64(value);
}

void feed_param(Sha256 &sha, const Param &param)
{
  sha.feed_length_prefixed(param.name);
  sha.feed_length_prefixed(param_kind_name(param.kind));
  switch (param.kind) {
    case ParamKind::Bool:
      sha.feed_u64(param.b ? 1u : 0u);
      break;
    case ParamKind::Int:
      sha.feed_u64(static_cast<uint32_t>(param.i));
      break;
    case ParamKind::Float:
      sha.feed_float(param.f);
      break;
    case ParamKind::String:
      sha.feed_length_prefixed(param.s);
      break;
    case ParamKind::Vector2:
    case ParamKind::Vector3:
    case ParamKind::Vector4:
    case ParamKind::Color:
      feed_u64(sha, static_cast<uint64_t>(param.vec.size()));
      for (const float value : param.vec) {
        sha.feed_float(value);
      }
      break;
  }
}

void feed_image(Sha256 &sha, const ImageRef &image)
{
  sha.feed_length_prefixed(image.id);
  sha.feed_length_prefixed(image.content_hash);
  sha.feed_length_prefixed(image.color_space);
  sha.feed_u64(image.has_alpha ? 1u : 0u);
  sha.feed_u64(image.tileable ? 1u : 0u);
  sha.feed_u64(image.animated ? 1u : 0u);
  /* A static image ignores the sequence frame; an animated one depends on it. */
  sha.feed_u64(static_cast<uint32_t>(image.animated ? image.frame : 0));
}

Digest context_digest(const EvalContext &context)
{
  Sha256 sha;
  sha.feed_string("texgpu-env-v1");
  sha.feed_u64(static_cast<uint32_t>(context.frame));
  sha.feed_u64(static_cast<uint64_t>(context.width));
  sha.feed_u64(static_cast<uint64_t>(context.height));
  sha.feed_u64(static_cast<uint32_t>(context.domain.kind));
  sha.feed_float(context.domain.x_min);
  sha.feed_float(context.domain.x_max);
  sha.feed_float(context.domain.y_min);
  sha.feed_float(context.domain.y_max);
  sha.feed_float(context.domain.z);
  sha.feed_u64(context.tileable ? 1u : 0u);
  sha.feed_u64(static_cast<uint32_t>(context.border_x));
  sha.feed_u64(static_cast<uint32_t>(context.border_y));
  sha.feed_length_prefixed(context.gpu_context);
  return sha.hex();
}

}  // namespace

Digest output_revision(const Digest &value_digest, const int socket)
{
  Sha256 sha;
  sha.feed_string("texgpu-out-v1");
  sha.feed_length_prefixed(value_digest);
  sha.feed_u64(static_cast<uint32_t>(socket));
  return sha.hex();
}

const NodeRevision *RevisionTable::find(const std::string &node_key) const
{
  const auto it = index.find(node_key);
  if (it == index.end()) {
    return nullptr;
  }
  return &nodes[static_cast<size_t>(it->second)];
}

Digest RevisionTable::revision(const std::string &node_key, const int socket) const
{
  if (!ok || socket < 0) {
    return {};
  }
  const NodeRevision *node = find(node_key);
  if (!node) {
    return {};
  }
  return output_revision(node->value_digest, socket);
}

RevisionTable compute_revisions(const CacheRequest &request, const EvalContext &context)
{
  RevisionTable table;
  table.nodes.resize(request.nodes.size());
  const size_t node_count = request.nodes.size();

  /* Validate node keys and images. */
  for (size_t i = 0; i < node_count; i++) {
    const CacheNode &node = request.nodes[i];
    if (node.key.empty()) {
      table.error = "empty node key at index " + std::to_string(i);
      return table;
    }
    if (node.type_id == 0 && node.type_tag.empty()) {
      table.error = "node '" + node.key + "' has no type id or type tag";
      return table;
    }
    if (!table.index.emplace(node.key, static_cast<int>(i)).second) {
      table.error = "duplicate node key '" + node.key + "'";
      return table;
    }
  }

  std::map<std::string, size_t> image_index;
  for (size_t i = 0; i < request.images.size(); i++) {
    const ImageRef &image = request.images[i];
    if (image.id.empty()) {
      table.error = "empty image id at index " + std::to_string(i);
      return table;
    }
    if (!image_index.emplace(image.id, i).second) {
      table.error = "duplicate image id '" + image.id + "'";
      return table;
    }
  }

  /* Validate links and build incoming edges / indegree. */
  std::vector<std::vector<Link>> incoming(node_count);
  std::vector<int> indegree(node_count, 0);
  for (const Link &link : request.links) {
    if (link.from_node < 0 || link.from_node >= static_cast<int>(node_count) ||
        link.to_node < 0 || link.to_node >= static_cast<int>(node_count))
    {
      table.error = "link references a node index out of range";
      return table;
    }
    if (link.from_socket < 0 || link.to_socket < 0) {
      table.error = "link has a negative socket index";
      return table;
    }
    incoming[static_cast<size_t>(link.to_node)].push_back(link);
    indegree[static_cast<size_t>(link.to_node)]++;
  }

  /* Validate node image references. */
  for (const CacheNode &node : request.nodes) {
    for (const std::string &image_id : node.images) {
      if (image_index.find(image_id) == image_index.end()) {
        table.error = "node '" + node.key + "' references unknown image '" + image_id + "'";
        return table;
      }
    }
  }

  /* Kahn topological order, deterministic by request index. */
  std::set<int> ready;
  for (size_t i = 0; i < node_count; i++) {
    if (indegree[i] == 0) {
      ready.insert(static_cast<int>(i));
    }
  }
  std::vector<int> order;
  order.reserve(node_count);
  while (!ready.empty()) {
    const int index = *ready.begin();
    ready.erase(ready.begin());
    order.push_back(index);
    for (const Link &link : request.links) {
      if (link.from_node == index) {
        const int target = link.to_node;
        if (--indegree[static_cast<size_t>(target)] == 0) {
          ready.insert(target);
        }
      }
    }
  }
  if (order.size() != node_count) {
    std::string stuck;
    for (size_t i = 0; i < node_count; i++) {
      if (indegree[i] > 0) {
        if (!stuck.empty()) {
          stuck += ", ";
        }
        stuck += request.nodes[i].key;
      }
    }
    table.error = "cycle in cache graph involving: " + stuck;
    return table;
  }

  const Digest env = context_digest(context);

  for (size_t step = 0; step < order.size(); step++) {
    const int node_i = order[step];
    const CacheNode &node = request.nodes[static_cast<size_t>(node_i)];
    NodeRevision &revision = table.nodes[static_cast<size_t>(node_i)];
    revision.node = node.key;

    Sha256 sha;
    sha.feed_string("texgpu-node-v1");
    sha.feed_length_prefixed(env);
    sha.feed_i32(node.type_id);
    sha.feed_length_prefixed(node.type_tag);

    /* Parameters sorted by name; equal names keep declaration order. */
    std::vector<const Param *> params;
    params.reserve(node.params.size());
    for (const Param &param : node.params) {
      params.push_back(&param);
    }
    std::stable_sort(params.begin(), params.end(), [](const Param *a, const Param *b) {
      return a->name < b->name;
    });
    feed_u64(sha, static_cast<uint64_t>(params.size()));
    for (const Param *param : params) {
      feed_param(sha, *param);
    }

    /* Image references sorted by id (the set matters, not the socket order). */
    std::set<std::string> image_ids(node.images.begin(), node.images.end());
    std::vector<std::string> image_list(image_ids.begin(), image_ids.end());
    feed_u64(sha, static_cast<uint64_t>(image_list.size()));
    for (const std::string &image_id : image_list) {
      feed_image(sha, request.images[image_index.at(image_id)]);
      revision.image_deps.push_back(image_id);
    }

    /* Incoming links sorted by (to_socket, from node key, from_socket). */
    std::vector<Link> links = incoming[static_cast<size_t>(node_i)];
    std::stable_sort(links.begin(), links.end(), [&](const Link &a, const Link &b) {
      if (a.to_socket != b.to_socket) {
        return a.to_socket < b.to_socket;
      }
      const std::string &ka = request.nodes[static_cast<size_t>(a.from_node)].key;
      const std::string &kb = request.nodes[static_cast<size_t>(b.from_node)].key;
      if (ka != kb) {
        return ka < kb;
      }
      return a.from_socket < b.from_socket;
    });
    feed_u64(sha, static_cast<uint64_t>(links.size()));
    for (const Link &link : links) {
      const NodeRevision &upstream =
          table.nodes[static_cast<size_t>(link.from_node)];
      sha.feed_u64(static_cast<uint32_t>(link.to_socket));
      sha.feed_u64(static_cast<uint32_t>(link.from_socket));
      /* The upstream content digest, not its node key: identical content shares a key. */
      sha.feed_length_prefixed(upstream.value_digest);
    }
    for (const Link &link : links) {
      revision.upstream.push_back({request.nodes[static_cast<size_t>(link.from_node)].key,
                                   link.from_socket});
    }
    std::sort(revision.upstream.begin(), revision.upstream.end());
    revision.upstream.erase(std::unique(revision.upstream.begin(), revision.upstream.end()),
                            revision.upstream.end());

    revision.value_digest = sha.hex();
  }

  table.ok = true;
  return table;
}

std::string revisions_to_string(const CacheRequest &request, const RevisionTable &table)
{
  std::ostringstream out;
  out << "revisions ok=" << (table.ok ? "true" : "false");
  if (!table.ok) {
    out << " error=\"" << table.error << "\"\n";
    return out.str();
  }
  out << "\n";
  for (const NodeRevision &node : table.nodes) {
    out << node.node << " value=" << node.value_digest << "\n";
    for (int socket = 0; socket < 2; socket++) {
      out << "  socket " << socket << " " << output_revision(node.value_digest, socket)
          << "\n";
    }
  }
  return out.str();
}

/* \} */

/* -------------------------------------------------------------------- */
/** \name Output cache
 * \{ */

const char *lookup_status_name(const LookupStatus status)
{
  switch (status) {
    case LookupStatus::Miss:
      return "miss";
    case LookupStatus::Hit:
      return "hit";
    case LookupStatus::Stale:
      return "stale";
  }
  return "unknown";
}

/* Record a cache lookup in the active profiler session. The identity node key is
 * `scope:identifier`; the profiler addresses nodes as `node:identifier`. */
static void profiler_record_cache_lookup(const OutputIdentity &identity,
                                         const LookupStatus status,
                                         const uint64_t payload_bytes)
{
  TexProfilerSession *session = tex_profiler_get_thread_session();
  if (session == nullptr) {
    return;
  }
  const size_t pos = identity.node.rfind(':');
  if (pos == std::string::npos || pos + 1 >= identity.node.size()) {
    return;
  }
  const std::string tail = identity.node.substr(pos + 1);
  for (const char c : tail) {
    if (!std::isdigit(static_cast<unsigned char>(c))) {
      return;
    }
  }
  const std::string key = "node:" + tail;
  const int64_t hit = (status == LookupStatus::Hit) ? 1 : 0;
  const int64_t miss = hit ? 0 : 1;
  tex_profiler_node_add_cache(session, key.c_str(), hit, miss);
  tex_profiler_session_add_cache(session, 1, hit, hit, double(payload_bytes));
}

LookupResult OutputCache::lookup(const OutputIdentity &identity, const Digest &revision)
{
  stats_.lookups++;
  LookupResult result;
  const auto it = entries_.find(identity);
  if (it == entries_.end()) {
    stats_.misses++;
    result.status = LookupStatus::Miss;
    profiler_record_cache_lookup(identity, result.status, 0);
    return result;
  }
  CacheEntry &entry = it->second;
  result.stored_revision = entry.revision;
  if (entry.revision != revision) {
    stats_.stale++;
    result.status = LookupStatus::Stale;
    profiler_record_cache_lookup(identity, result.status, 0);
    return result;
  }
  stats_.hits++;
  entry.last_used = ++clock_;
  entry.uses++;
  result.status = LookupStatus::Hit;
  result.payload_id = entry.payload_id;
  result.payload_bytes = entry.payload_bytes;
  result.uses = entry.uses;
  result.last_used = entry.last_used;
  profiler_record_cache_lookup(identity, result.status, result.payload_bytes);
  return result;
}

LookupResult OutputCache::lookup(const OutputIdentity &identity, const RevisionTable &table)
{
  return lookup(identity, table.revision(identity.node, identity.socket));
}

StoreResult OutputCache::store(const OutputIdentity &identity,
                               const Digest &revision,
                               const ImageContract &contract,
                               const uint64_t payload_id,
                               std::vector<OutputIdentity> upstream,
                               std::vector<std::string> image_deps,
                               const uint64_t payload_bytes)
{
  stats_.stores++;
  StoreResult result;
  const auto it = entries_.find(identity);
  if (it != entries_.end()) {
    const CacheEntry &old = it->second;
    result.replaced = true;
    result.released_revision = old.revision;
    if (old.payload_id != payload_id && old.payload_id != 0) {
      result.has_released_payload = true;
      result.released_payload_id = old.payload_id;
      stats_.payloads_released++;
    }
    stats_.stores_replaced++;
  }
  else {
    result.inserted = true;
  }

  CacheEntry entry;
  entry.identity = identity;
  entry.revision = revision;
  entry.contract = contract;
  entry.payload_id = payload_id;
  entry.payload_bytes = payload_bytes;
  std::sort(upstream.begin(), upstream.end());
  upstream.erase(std::unique(upstream.begin(), upstream.end()), upstream.end());
  entry.upstream = std::move(upstream);
  std::sort(image_deps.begin(), image_deps.end());
  image_deps.erase(std::unique(image_deps.begin(), image_deps.end()), image_deps.end());
  entry.image_deps = std::move(image_deps);
  entry.last_used = ++clock_;
  entry.uses = 0;
  entries_[identity] = std::move(entry);
  return result;
}

StoreResult OutputCache::store_from_table(const OutputIdentity &identity,
                                          const RevisionTable &table,
                                          const ImageContract &contract,
                                          const uint64_t payload_id,
                                          const uint64_t payload_bytes)
{
  StoreResult empty;
  const NodeRevision *node = table.find(identity.node);
  if (!node || !table.ok || identity.socket < 0) {
    return empty;
  }
  const Digest revision = output_revision(node->value_digest, identity.socket);
  return store(identity,
               revision,
               contract,
               payload_id,
               node->upstream,
               node->image_deps,
               payload_bytes);
}

const CacheEntry *OutputCache::find(const OutputIdentity &identity) const
{
  const auto it = entries_.find(identity);
  return (it == entries_.end()) ? nullptr : &it->second;
}

InvalidationResult OutputCache::finish_invalidation(InvalidationResult &result)
{
  std::sort(result.removed.begin(), result.removed.end());
  return result;
}

void OutputCache::remove_entries(const std::vector<OutputIdentity> &seeds,
                                 InvalidationResult *r_result)
{
  std::set<OutputIdentity> removed;
  for (const OutputIdentity &identity : seeds) {
    removed.insert(identity);
  }
  if (removed.empty()) {
    return;
  }
  /* Cascade to every entry that transitively reads a removed output. Absent seeds stay in
   * the set so downstream entries are removed even when the upstream output itself was
   * never cached (for example an output consumed only by its consumers in this cache). */
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto &item : entries_) {
      const OutputIdentity &identity = item.first;
      if (removed.find(identity) != removed.end()) {
        continue;
      }
      const CacheEntry &entry = item.second;
      for (const OutputIdentity &upstream : entry.upstream) {
        if (removed.find(upstream) != removed.end()) {
          removed.insert(identity);
          changed = true;
          break;
        }
      }
    }
  }
  for (const OutputIdentity &identity : removed) {
    const auto it = entries_.find(identity);
    if (it == entries_.end()) {
      continue;
    }
    r_result->removed.push_back(identity);
    if (it->second.payload_id != 0) {
      r_result->released_payloads.push_back(it->second.payload_id);
      stats_.payloads_released++;
    }
    stats_.invalidations++;
    entries_.erase(it);
  }
}

InvalidationResult OutputCache::invalidate_output(const OutputIdentity &identity)
{
  InvalidationResult result;
  remove_entries({identity}, &result);
  return finish_invalidation(result);
}

InvalidationResult OutputCache::invalidate_node(const std::string &node_key)
{
  std::vector<OutputIdentity> seeds;
  for (const auto &item : entries_) {
    if (item.first.node == node_key) {
      seeds.push_back(item.first);
    }
  }
  InvalidationResult result;
  remove_entries(seeds, &result);
  return finish_invalidation(result);
}

InvalidationResult OutputCache::invalidate_image(const std::string &image_id)
{
  std::vector<OutputIdentity> seeds;
  for (const auto &item : entries_) {
    const CacheEntry &entry = item.second;
    if (std::find(entry.image_deps.begin(), entry.image_deps.end(), image_id) !=
        entry.image_deps.end())
    {
      seeds.push_back(item.first);
    }
  }
  InvalidationResult result;
  remove_entries(seeds, &result);
  return finish_invalidation(result);
}

InvalidationResult OutputCache::prune_stale(const RevisionTable &latest)
{
  std::vector<OutputIdentity> seeds;
  for (const auto &item : entries_) {
    const OutputIdentity &identity = item.first;
    if (!latest.ok || latest.revision(identity.node, identity.socket) != item.second.revision) {
      seeds.push_back(identity);
    }
  }
  InvalidationResult result;
  remove_entries(seeds, &result);
  return finish_invalidation(result);
}

InvalidationResult OutputCache::clear()
{
  InvalidationResult result;
  for (const auto &item : entries_) {
    result.removed.push_back(item.first);
    if (item.second.payload_id != 0) {
      result.released_payloads.push_back(item.second.payload_id);
      stats_.payloads_released++;
    }
  }
  stats_.invalidations += entries_.size();
  entries_.clear();
  return finish_invalidation(result);
}

/* \} */

}  // namespace blender::tex_gpu_graph
