/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 * Native Texture Node Editor profiler implementation.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "BLI_fileops.hh"
#include "BLI_string.hh"

#include "MEM_guardedalloc.h"

#include "node_texture_profiler.hh"

namespace {

using namespace blender;

struct NodeStat {
  std::string key;
  std::string name;
  std::string type;
  double self_ms = 0.0;
  double inclusive_ms = 0.0;
  bool inclusive_available = true;
  bool shared_cost = false;
  int64_t evaluations = 0;
  int64_t samples = 0;
  int64_t recalculations = 0;
  int64_t cache_hits = 0;
  int64_t cache_misses = 0;
  int64_t materializations = 0;
  int backend = TEX_PROF_BACKEND_UNKNOWN;
  int status = TEX_PROF_STATUS_COMPLETED;
  int fallback_reason = 0;
  int resolution_x = 0;
  int resolution_y = 0;
  double shader_compile_ms = 0.0;
  double transfer_ms = 0.0;
  double buffer_mb = 0.0;
  bool shader_reused = false;
  std::string fallback_text;
};

struct Session {
  mutable std::mutex mutex;
  uint64_t generation = 0;
  std::string consumer;
  std::string tree;
  double start_ms = 0.0;
  double total_ms = 0.0;
  double cpu_ms = 0.0;
  double gpu_ms = 0.0;
  double compile_ms = 0.0;
  double transfer_ms = 0.0;
  double overhead_ms = 0.0;
  int status = TEX_PROF_STATUS_RUNNING;
  int backend = TEX_PROF_BACKEND_UNKNOWN;
  int64_t jobs = 0;
  std::string target;
  int resolution_x = 0;
  int resolution_y = 0;
  int backend_requested = 0;
  uint64_t request_id = 0;
  int64_t cache_lookups = 0;
  int64_t cache_hits = 0;
  int64_t cache_reuses = 0;
  double cache_bytes = 0.0;
  int active_jobs = 0;
  int pending_jobs = 0;
  std::string note;
  /** Insertion order of node keys, used to rank nodes stably. */
  std::vector<std::string> order;
  std::unordered_map<std::string, NodeStat> nodes;
};

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_paused{false};
std::atomic<bool> g_detailed{false};
std::atomic<uint64_t> g_generation{1};

std::mutex g_registry_mutex;
std::vector<std::shared_ptr<Session>> g_active;
std::deque<std::shared_ptr<Session>> g_completed;
uint64_t g_reset_generation = 0;
constexpr size_t kMaxCompleted = 16;

double now_ms()
{
  using Clock = std::chrono::steady_clock;
  static const Clock::time_point origin = Clock::now();
  return std::chrono::duration<double, std::milli>(Clock::now() - origin).count();
}

struct StackFrame {
  TexProfilerSession *session = nullptr;
  std::string key;
  double start_ms = 0.0;
  double child_ms = 0.0;
};

thread_local std::vector<StackFrame> tls_stack;

NodeStat &ensure_node(Session &session, const char *key, const char *name, const char *type)
{
  const std::string k = key ? key : "";
  auto it = session.nodes.find(k);
  if (it == session.nodes.end()) {
    NodeStat stat;
    stat.key = k;
    if (name) {
      stat.name = name;
    }
    if (type) {
      stat.type = type;
    }
    session.order.push_back(k);
    it = session.nodes.emplace(k, std::move(stat)).first;
  }
  else {
    if (name && it->second.name.empty()) {
      it->second.name = name;
    }
    if (type && it->second.type.empty()) {
      it->second.type = type;
    }
  }
  return it->second;
}

void snapshot_row(const Session &session, TexProfilerSessionRow &row)
{
  BLI_strncpy(row.consumer, session.consumer.c_str(), sizeof(row.consumer));
  BLI_strncpy(row.tree, session.tree.c_str(), sizeof(row.tree));
  row.generation = session.generation;
  row.total_ms = session.total_ms;
  /* Realistic partition derived from node self times by backend: a GPU node's time
   * is gpu_ms, never cpu_ms. Group rows (inclusive only, self = 0) and job rows are
   * excluded so fused/group costs are counted exactly once. Unknown-backend self
   * time stays unattributed and lands in overhead_ms. */
  {
    double cpu = 0.0, gpu = 0.0, compile = 0.0, transfer = 0.0;
    for (const auto &item : session.nodes) {
      const NodeStat &stat = item.second;
      if (stat.type == "TextureNodeGroup" || stat.key.rfind("job:", 0) == 0) {
        continue;
      }
      if (stat.backend == TEX_PROF_BACKEND_CPU ||
          stat.backend == TEX_PROF_BACKEND_CPU_FALLBACK) {
        cpu += stat.self_ms;
      }
      else if (stat.backend == TEX_PROF_BACKEND_GPU) {
        gpu += stat.self_ms;
      }
      compile += stat.shader_compile_ms;
      transfer += stat.transfer_ms;
    }
    /* Legacy sessions whose nodes carry no attributed time keep their stored cpu_ms. */
    row.cpu_ms = (cpu == 0.0 && gpu == 0.0 && session.cpu_ms > 0.0) ? session.cpu_ms : cpu;
    row.gpu_ms = gpu;
    row.compile_ms = compile;
    row.transfer_ms = transfer;
    row.overhead_ms = session.total_ms - row.cpu_ms - row.gpu_ms;
    if (row.overhead_ms < 0.0) {
      row.overhead_ms = 0.0;
    }
  }
  row.nodes = int64_t(session.nodes.size());
  row.samples = 0;
  for (const auto &item : session.nodes) {
    row.samples += item.second.samples;
  }
  row.backend = session.backend;
  row.status = session.status;
  row.jobs = session.jobs;
  BLI_strncpy(row.note, session.note.c_str(), sizeof(row.note));
  BLI_strncpy(row.target, session.target.c_str(), sizeof(row.target));
  row.resolution_x = session.resolution_x;
  row.resolution_y = session.resolution_y;
  row.backend_requested = session.backend_requested;
  row.request_id = session.request_id;
}

void node_row_from_stat(const NodeStat &stat, TexProfilerNodeRow &row)
{
  memset(&row, 0, sizeof(row));
  BLI_strncpy(row.key, stat.key.c_str(), sizeof(row.key));
  BLI_strncpy(row.name, stat.name.c_str(), sizeof(row.name));
  BLI_strncpy(row.type, stat.type.c_str(), sizeof(row.type));
  row.self_ms = stat.self_ms;
  row.inclusive_ms = stat.inclusive_ms;
  row.inclusive_available = stat.inclusive_available;
  row.shared_cost = stat.shared_cost;
  row.evaluations = stat.evaluations;
  row.samples = stat.samples;
  row.recalculations = stat.recalculations;
  row.cache_hits = stat.cache_hits;
  row.cache_misses = stat.cache_misses;
  row.materializations = stat.materializations;
  row.backend = stat.backend;
  row.status = stat.status;
  row.fallback_reason = stat.fallback_reason;
  row.resolution_x = stat.resolution_x;
  row.resolution_y = stat.resolution_y;
  row.shader_compile_ms = stat.shader_compile_ms;
  row.transfer_ms = stat.transfer_ms;
  row.buffer_mb = stat.buffer_mb;
  row.shader_reused = stat.shader_reused;
  BLI_strncpy(row.fallback_text, stat.fallback_text.c_str(), sizeof(row.fallback_text));
}

bool node_has_data(const TexProfilerNodeRow &row)
{
  return row.evaluations > 0 || row.inclusive_ms > 0.0 || row.self_ms > 0.0 ||
         row.cache_hits > 0 || row.cache_misses > 0 || row.materializations > 0;
}

bool session_has_nodes(const std::shared_ptr<Session> &session)
{
  if (!session) {
    return false;
  }
  std::lock_guard lock(session->mutex);
  return !session->nodes.empty();
}

bool session_has_samples(const std::shared_ptr<Session> &session)
{
  if (!session) {
    return false;
  }
  std::lock_guard lock(session->mutex);
  for (const auto &item : session->nodes) {
    if (item.second.samples > 0) {
      return true;
    }
  }
  return false;
}

std::shared_ptr<Session> latest_completed_session()
{
  std::vector<std::shared_ptr<Session>> completed;
  std::shared_ptr<Session> active;
  {
    std::lock_guard lock(g_registry_mutex);
    completed.assign(g_completed.begin(), g_completed.end());
    if (!g_active.empty() && g_active.back()->generation >= g_reset_generation) {
      active = g_active.back();
    }
  }
  for (auto it = completed.rbegin(); it != completed.rend(); ++it) {
    if (session_has_samples(*it)) {
      return *it;
    }
  }
  for (auto it = completed.rbegin(); it != completed.rend(); ++it) {
    if (session_has_nodes(*it)) {
      return *it;
    }
  }
  if (!completed.empty()) {
    return completed.back();
  }
  return active;
}

void escape_json(std::string &out, const std::string &value)
{
  for (const char c : value) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          SNPRINTF(buf, "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        }
        else {
          out += c;
        }
    }
  }
}

}  // namespace

struct TexProfilerSession {
  std::shared_ptr<Session> session;
};

namespace {

/* Hot metrics (per-sample CPU evaluation) are aggregated thread-locally so the evaluation
 * loop never takes the session mutex. They are flushed in batches and before the session
 * ends, and every worker thread flushes before detaching from its session. */
struct PendingNode {
  std::string key;
  std::string name;
  std::string type;
  double self_ms = 0.0;
  double inclusive_ms = 0.0;
  bool inclusive_available = true;
  bool shared_cost = false;
  int64_t evaluations = 0;
  int64_t samples = 0;
  int backend = TEX_PROF_BACKEND_UNKNOWN;
  int fallback_reason = 0;
  int status = -1;
  int resolution_x = 0;
  int resolution_y = 0;
};

struct StringHash {
  using is_transparent = void;
  size_t operator()(std::string_view value) const noexcept
  {
    return std::hash<std::string_view>{}(value);
  }
};

struct StringEqual {
  using is_transparent = void;
  bool operator()(std::string_view a, std::string_view b) const noexcept
  {
    return a == b;
  }
};

struct PendingSession {
  std::unordered_map<std::string, PendingNode, StringHash, StringEqual> nodes;
  std::vector<std::string> order;
};

thread_local std::unordered_map<TexProfilerSession *, PendingSession> tls_pending;
thread_local int tls_pending_ops = 0;
constexpr int kPendingFlushOps = 4096;

PendingNode &pending_node(TexProfilerSession *api, std::string_view key)
{
  PendingSession &ps = tls_pending[api];
  auto it = ps.nodes.find(key);
  if (it != ps.nodes.end()) {
    return it->second;
  }
  PendingNode p;
  p.key.assign(key);
  ps.order.push_back(p.key);
  return ps.nodes.emplace(p.key, std::move(p)).first->second;
}

void flush_session_pending(TexProfilerSession *api)
{
  if (api == nullptr) {
    return;
  }
  auto it = tls_pending.find(api);
  if (it == tls_pending.end()) {
    return;
  }
  PendingSession ps = std::move(it->second);
  tls_pending.erase(it);
  std::lock_guard lock(api->session->mutex);
  for (const std::string &key : ps.order) {
    const PendingNode &p = ps.nodes.at(key);
    NodeStat &stat = ensure_node(*api->session,
                                  p.key.c_str(),
                                  p.name.empty() ? nullptr : p.name.c_str(),
                                  p.type.empty() ? nullptr : p.type.c_str());
    stat.self_ms += p.self_ms;
    if (p.inclusive_available) {
      stat.inclusive_ms += p.inclusive_ms;
    }
    else {
      stat.inclusive_available = false;
    }
    /* shared_cost means the recorded time is not individually attributable on this
     * node. Once a node has any individually attributed time, it is not shared. */
    stat.shared_cost = (stat.self_ms > 0.0 || p.self_ms > 0.0) ?
                           false :
                           (stat.shared_cost || p.shared_cost);
    stat.evaluations += p.evaluations;
    stat.samples += p.samples;
    if (p.backend != TEX_PROF_BACKEND_UNKNOWN) {
      stat.backend = p.backend;
      stat.fallback_reason = p.fallback_reason;
    }
    if (p.status >= 0) {
      stat.status = p.status;
    }
    if (p.resolution_x > 0) {
      stat.resolution_x = p.resolution_x;
    }
    if (p.resolution_y > 0) {
      stat.resolution_y = p.resolution_y;
    }
  }
}

void flush_all_pending()
{
  if (tls_pending.empty()) {
    return;
  }
  std::vector<TexProfilerSession *> keys;
  keys.reserve(tls_pending.size());
  for (const auto &item : tls_pending) {
    keys.push_back(item.first);
  }
  for (TexProfilerSession *api : keys) {
    flush_session_pending(api);
  }
}

void maybe_flush_pending(TexProfilerSession *api)
{
  if (++tls_pending_ops >= kPendingFlushOps) {
    tls_pending_ops = 0;
    flush_session_pending(api);
  }
}

}  // namespace

namespace blender {

double tex_profiler_now_ms()
{
  return now_ms();
}

}  // namespace blender

namespace blender {
extern "C" {

bool tex_profiler_is_enabled(void)
{
  return g_enabled.load(std::memory_order_acquire);
}

void tex_profiler_set_enabled(bool enabled)
{
  g_enabled.store(enabled, std::memory_order_release);
}

bool tex_profiler_is_paused(void)
{
  return g_paused.load(std::memory_order_acquire);
}

void tex_profiler_set_paused(bool paused)
{
  g_paused.store(paused, std::memory_order_release);
}

bool tex_profiler_is_detailed(void)
{
  return g_detailed.load(std::memory_order_relaxed);
}

void tex_profiler_set_detailed(bool detailed)
{
  g_detailed.store(detailed, std::memory_order_relaxed);
}

uint64_t tex_profiler_next_generation(void)
{
  return g_generation.fetch_add(1, std::memory_order_relaxed);
}

void tex_profiler_reset(void)
{
  std::lock_guard lock(g_registry_mutex);
  g_completed.clear();
  g_active.clear();
  g_reset_generation = g_generation.load();
}

static TexProfilerSession *session_begin_impl(const char *consumer,
                                              const char *tree_name,
                                              const bool inflight)
{
  if (!inflight && (!g_enabled.load(std::memory_order_acquire) ||
                    g_paused.load(std::memory_order_acquire)))
  {
    return nullptr;
  }
  auto session = std::make_shared<Session>();
  session->generation = tex_profiler_next_generation();
  session->consumer = consumer ? consumer : "unknown";
  session->tree = tree_name ? tree_name : "";
  session->start_ms = now_ms();
  {
    std::lock_guard lock(g_registry_mutex);
    g_active.push_back(session);
  }
  auto *api = new TexProfilerSession;
  api->session = std::move(session);
  return api;
}

TexProfilerSession *tex_profiler_session_begin(const char *consumer, const char *tree_name)
{
  return session_begin_impl(consumer, tree_name, false);
}

TexProfilerSession *tex_profiler_session_begin_inflight(const char *consumer,
                                                        const char *tree_name)
{
  return session_begin_impl(consumer, tree_name, true);
}

void tex_profiler_session_end(TexProfilerSession *api,
                              int status,
                              double total_ms,
                              double cpu_ms,
                              const char *note)
{
  if (api == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::shared_ptr<Session> session = std::move(api->session);
  delete api;
  if (!session) {
    return;
  }
  {
    std::lock_guard lock(session->mutex);
    session->status = status;
    session->total_ms = total_ms > 0.0 ? total_ms : (now_ms() - session->start_ms);
    /* Partition by backend (see snapshot_row): cpu_ms counts only CPU/fallback node
     * self time, gpu_ms only GPU node self time. The previous behaviour summed every
     * node's self time into cpu_ms, labelling GPU work as CPU. The explicit cpu_ms
     * argument (all current callers pass 0) is kept only as a legacy fallback when
     * no node time was attributed. */
    double node_cpu_ms = 0.0, node_gpu_ms = 0.0;
    bool has_cpu_time = false, has_gpu_time = false, has_fallback_time = false;
    for (const std::string &key : session->order) {
      const NodeStat &stat = session->nodes.at(key);
      if (stat.type == "TextureNodeGroup" || stat.key.rfind("job:", 0) == 0) {
        continue;
      }
      if (stat.backend == TEX_PROF_BACKEND_CPU) {
        node_cpu_ms += stat.self_ms;
        has_cpu_time = has_cpu_time || stat.self_ms > 0.0;
      }
      else if (stat.backend == TEX_PROF_BACKEND_CPU_FALLBACK) {
        node_cpu_ms += stat.self_ms;
        has_fallback_time = has_fallback_time || stat.self_ms > 0.0;
      }
      else if (stat.backend == TEX_PROF_BACKEND_GPU) {
        node_gpu_ms += stat.self_ms;
        has_gpu_time = has_gpu_time || stat.self_ms > 0.0;
      }
    }
    session->cpu_ms = node_cpu_ms;
    session->gpu_ms = node_gpu_ms;
    if (session->cpu_ms == 0.0 && session->gpu_ms == 0.0 && cpu_ms > 0.0) {
      session->cpu_ms = cpu_ms;
    }
    /* Clamp defensively: overlapping/parallel self times can exceed wall time. */
    if (session->cpu_ms > session->total_ms) {
      session->cpu_ms = session->total_ms;
    }
    if (session->gpu_ms > session->total_ms) {
      session->gpu_ms = session->total_ms;
    }
    if (has_gpu_time && (has_cpu_time || has_fallback_time)) {
      session->backend = TEX_PROF_BACKEND_MIXED;
    }
    else if (has_gpu_time) {
      session->backend = TEX_PROF_BACKEND_GPU;
    }
    else if (has_cpu_time || has_fallback_time) {
      session->backend = has_fallback_time && !has_cpu_time ? TEX_PROF_BACKEND_CPU_FALLBACK :
                                                             TEX_PROF_BACKEND_CPU;
    }
    else {
      for (const std::string &key : session->order) {
        const NodeStat &stat = session->nodes.at(key);
        if (stat.backend != TEX_PROF_BACKEND_UNKNOWN) {
          session->backend = stat.backend;
        }
      }
    }
    if (note) {
      session->note = note;
    }
  }
  {
    std::lock_guard lock(g_registry_mutex);
    g_active.erase(std::remove(g_active.begin(), g_active.end(), session), g_active.end());
    if (session->generation >= g_reset_generation) {
      g_completed.push_back(std::move(session));
      if (g_completed.size() > kMaxCompleted) {
        g_completed.pop_front();
      }
    }
  }
}

void tex_profiler_node_begin(TexProfilerSession *api,
                             const char *key,
                             const char *name,
                             const char *type)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  PendingNode &p = pending_node(api, key);
  if (p.name.empty() && name != nullptr) {
    p.name = name;
  }
  if (p.type.empty() && type != nullptr) {
    p.type = type;
  }
  p.status = TEX_PROF_STATUS_RUNNING;
  StackFrame frame;
  frame.session = api;
  frame.key = key;
  frame.start_ms = now_ms();
  tls_stack.push_back(std::move(frame));
  maybe_flush_pending(api);
}

double tex_profiler_node_end(TexProfilerSession *api,
                           const char *key,
                           double self_ms,
                           double inclusive_ms,
                           bool inclusive_available,
                           bool shared_cost)
{
  if (api == nullptr || key == nullptr) {
    return 0.0;
  }
  const double end = now_ms();
  double final_self = 0.0;
  double final_inclusive = 0.0;
  if (!tls_stack.empty() && tls_stack.back().session == api &&
      tls_stack.back().key == key)
  {
    StackFrame frame = std::move(tls_stack.back());
    tls_stack.pop_back();
    final_inclusive = end - frame.start_ms;
    final_self = final_inclusive - frame.child_ms;
    if (final_self < 0.0) {
      final_self = 0.0;
    }
    if (!tls_stack.empty()) {
      tls_stack.back().child_ms += final_inclusive;
    }
  }
  else {
    final_self = self_ms;
    final_inclusive = inclusive_ms;
  }
  PendingNode &p = pending_node(api, key);
  p.self_ms += final_self;
  p.shared_cost = (p.self_ms > 0.0) ? false : (p.shared_cost || shared_cost);
  if (inclusive_available) {
    p.inclusive_ms += final_inclusive;
  }
  else {
    p.inclusive_available = false;
  }
  if (p.status == TEX_PROF_STATUS_RUNNING || p.status < 0) {
    p.status = TEX_PROF_STATUS_COMPLETED;
  }
  maybe_flush_pending(api);
  return final_self;
}

void tex_profiler_node_set_backend(TexProfilerSession *api,
                                   const char *key,
                                   int backend,
                                   int fallback_reason,
                                   const char *fallback_text)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  if (fallback_text != nullptr) {
    flush_session_pending(api);
    std::lock_guard lock(api->session->mutex);
    NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
    stat.backend = backend;
    stat.fallback_reason = fallback_reason;
    stat.fallback_text = fallback_text;
    return;
  }
  PendingNode &p = pending_node(api, key);
  p.backend = backend;
  p.fallback_reason = fallback_reason;
  maybe_flush_pending(api);
}

void tex_profiler_node_add_group_time(TexProfilerSession *api,
                                      const char *key,
                                      const char *name,
                                      double ms,
                                      int backend,
                                      bool shared_cost)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  PendingNode &p = pending_node(api, key);
  if (p.name.empty() && name != nullptr) {
    p.name = name;
  }
  if (p.type.empty()) {
    p.type = "TextureNodeGroup";
  }
  p.backend = backend;
  p.fallback_reason = 0;
  p.inclusive_ms += ms;
  p.shared_cost = p.shared_cost || shared_cost;
  if (p.status < 0 || p.status == TEX_PROF_STATUS_RUNNING) {
    p.status = TEX_PROF_STATUS_COMPLETED;
  }
  maybe_flush_pending(api);
}

void tex_profiler_node_add_samples(TexProfilerSession *api,
                                   const char *key,
                                   int64_t samples,
                                   int resolution_x,
                                   int resolution_y)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  PendingNode &p = pending_node(api, key);
  p.samples += samples;
  if (resolution_x > 0) {
    p.resolution_x = resolution_x;
  }
  if (resolution_y > 0) {
    p.resolution_y = resolution_y;
  }
  maybe_flush_pending(api);
}

void tex_profiler_node_add_evaluation(TexProfilerSession *api,
                                      const char *key,
                                      int64_t count,
                                      bool recalculation)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  if (recalculation) {
    flush_session_pending(api);
    std::lock_guard lock(api->session->mutex);
    NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
    stat.evaluations += count;
    stat.recalculations += count;
    return;
  }
  PendingNode &p = pending_node(api, key);
  p.evaluations += count;
  maybe_flush_pending(api);
}

void tex_profiler_node_set_info(TexProfilerSession *api,
                                const char *key,
                                const char *name,
                                const char *type)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  PendingNode &p = pending_node(api, key);
  if (p.name.empty() && name != nullptr) {
    p.name = name;
  }
  if (p.type.empty() && type != nullptr) {
    p.type = type;
  }
  maybe_flush_pending(api);
}

void tex_profiler_node_add_cache(TexProfilerSession *api,
                                 const char *key,
                                 int64_t hits,
                                 int64_t misses)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
  stat.cache_hits += hits;
  stat.cache_misses += misses;
}

void tex_profiler_node_add_materialization(TexProfilerSession *api,
                                           const char *key,
                                           int64_t count,
                                           double buffer_mb)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
  stat.materializations += count;
  if (buffer_mb > 0.0) {
    stat.buffer_mb += buffer_mb;
  }
}

void tex_profiler_node_add_shader(TexProfilerSession *api,
                                  const char *key,
                                  bool reused,
                                  double compile_ms)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
  stat.shader_reused = reused;
  if (compile_ms > 0.0) {
    stat.shader_compile_ms += compile_ms;
  }
}

void tex_profiler_node_add_transfer(TexProfilerSession *api, const char *key, double transfer_ms)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
  stat.transfer_ms += transfer_ms;
}

void tex_profiler_node_set_status(TexProfilerSession *api, const char *key, int status)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  ensure_node(*api->session, key, nullptr, nullptr).status = status;
}

void tex_profiler_node_set_resolution(TexProfilerSession *api,
                                      const char *key,
                                      int resolution_x,
                                      int resolution_y)
{
  if (api == nullptr || key == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key, nullptr, nullptr);
  if (resolution_x > 0) {
    stat.resolution_x = resolution_x;
  }
  if (resolution_y > 0) {
    stat.resolution_y = resolution_y;
  }
}

void tex_profiler_session_add_cache(TexProfilerSession *api,
                                    int64_t lookups,
                                    int64_t hits,
                                    int64_t reuses,
                                    double bytes)
{
  if (api == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  api->session->cache_lookups += lookups;
  api->session->cache_hits += hits;
  api->session->cache_reuses += reuses;
  api->session->cache_bytes += bytes;
}

void tex_profiler_session_set_request(TexProfilerSession *api,
                                      const char *target,
                                      int resolution_x,
                                      int resolution_y,
                                      int backend_requested,
                                      uint64_t request_id)
{
  if (api == nullptr || api->session == nullptr) {
    return;
  }
  std::lock_guard lock(api->session->mutex);
  if (target != nullptr) {
    api->session->target = target;
  }
  if (resolution_x > 0) {
    api->session->resolution_x = resolution_x;
  }
  if (resolution_y > 0) {
    api->session->resolution_y = resolution_y;
  }
  api->session->backend_requested = backend_requested;
  api->session->request_id = request_id;
}

void tex_profiler_job_event(TexProfilerSession *api,
                            const char *key,
                            const char *name,
                            const char *type,
                            int event,
                            double ms)
{
  if (api == nullptr) {
    return;
  }
  flush_session_pending(api);
  std::lock_guard lock(api->session->mutex);
  NodeStat &stat = ensure_node(*api->session, key ? key : "job", name, type);
  if (event == 0) {
    stat.status = TEX_PROF_STATUS_PENDING;
    api->session->pending_jobs++;
  }
  else if (event == 1) {
    stat.status = TEX_PROF_STATUS_RUNNING;
    api->session->pending_jobs = std::max(0, api->session->pending_jobs - 1);
    api->session->active_jobs++;
  }
  else {
    stat.status = (event == 3) ? TEX_PROF_STATUS_CANCELLED :
                  (event == 4) ? TEX_PROF_STATUS_ERROR : TEX_PROF_STATUS_COMPLETED;
    api->session->active_jobs = std::max(0, api->session->active_jobs - 1);
    stat.evaluations++;
    /* Container/wrapper row (e.g. job:OutputMaterialization): its inclusive time is
     * the whole job, already accounted by the child node rows. Keep self_ms at 0 and
     * mark it shared so it is excluded from cpu_ms and from cost rankings. */
    stat.inclusive_ms += ms;
    stat.shared_cost = stat.self_ms <= 0.0;
    api->session->jobs++;
  }
}

namespace {
thread_local std::string tls_consumer = "Texture Evaluation";
thread_local TexProfilerSession *tls_session = nullptr;
thread_local TexProfilerSession *tls_auto_session = nullptr;
thread_local double tls_auto_start = 0.0;
thread_local int tls_auto_depth = 0;
}  // namespace

void tex_profiler_set_thread_consumer(const char *consumer)
{
  tls_consumer = consumer ? consumer : "Texture Evaluation";
}

const char *tex_profiler_get_thread_consumer(void)
{
  return tls_consumer.c_str();
}

void tex_profiler_set_thread_session(TexProfilerSession *session)
{
  tls_session = session;
}

TexProfilerSession *tex_profiler_get_thread_session(void)
{
  return tls_session;
}

void tex_profiler_flush_thread(TexProfilerSession *session)
{
  if (session != nullptr) {
    flush_session_pending(session);
  }
  else {
    flush_all_pending();
  }
}

void tex_profiler_auto_node_begin(const char *key, const char *name, const char *type)
{
  if (tls_session == nullptr && !tex_profiler_is_enabled()) {
    return;
  }
  if (tls_session == nullptr) {
    return;
  }
  tex_profiler_node_begin(tls_session, key, name, type);
}

double tex_profiler_auto_node_end(const char *key, int backend)
{
  if (tls_session == nullptr) {
    return 0.0;
  }
  if (backend != TEX_PROF_BACKEND_UNKNOWN && key != nullptr) {
    PendingNode &p = pending_node(tls_session, key);
    p.backend = backend;
    p.fallback_reason = 0;
  }
  return tex_profiler_node_end(tls_session, key, 0.0, 0.0, true, false);
}

}  /* extern "C" */

void tex_profiler_snapshot(TexProfilerSnapshot *r_snapshot)
{
  memset(r_snapshot, 0, sizeof(*r_snapshot));
  r_snapshot->enabled = g_enabled.load();
  r_snapshot->paused = g_paused.load();
  r_snapshot->detailed = g_detailed.load();

  std::shared_ptr<Session> selected;
  std::vector<std::shared_ptr<Session>> history;
  bool running = false;
  {
    std::lock_guard lock(g_registry_mutex);
    std::vector<std::shared_ptr<Session>> visible;
    for (const auto &session : g_completed) {
      if (session->generation >= g_reset_generation) {
        visible.push_back(session);
      }
    }
    const int count = int(std::min<size_t>(visible.size(), 16));
    for (size_t i = 0; i < size_t(count); i++) {
      history.push_back(visible[visible.size() - count + i]);
    }
    for (const auto &session : g_active) {
      if (session->generation >= g_reset_generation) {
        running = true;
        break;
      }
    }
  }
  selected = latest_completed_session();
  r_snapshot->running = running;
  r_snapshot->has_session = selected != nullptr;
  r_snapshot->history_count = int(history.size());
  for (int i = 0; i < int(history.size()); i++) {
    std::lock_guard lock(history[i]->mutex);
    snapshot_row(*history[i], r_snapshot->history[i]);
  }
  if (!selected) {
    return;
  }

  std::lock_guard lock(selected->mutex);
  snapshot_row(*selected, r_snapshot->selected);
  r_snapshot->cache_lookups = selected->cache_lookups;
  r_snapshot->cache_hits = selected->cache_hits;
  r_snapshot->cache_reuses = selected->cache_reuses;
  r_snapshot->cache_bytes = selected->cache_bytes;
  r_snapshot->active_jobs = selected->active_jobs;
  r_snapshot->pending_jobs = selected->pending_jobs;
  r_snapshot->cache_hit_rate =
      selected->cache_lookups > 0 ?
          double(selected->cache_hits) / double(selected->cache_lookups) :
          0.0;

  /* Ranking: sort nodes by inclusive time (then self time) descending. */
  std::vector<const NodeStat *> stats;
  stats.reserve(selected->order.size());
  for (const std::string &key : selected->order) {
    stats.push_back(&selected->nodes.at(key));
  }
  std::stable_sort(stats.begin(), stats.end(), [](const NodeStat *a, const NodeStat *b) {
    /* Shared-cost rows have no attributable time and never outrank attributed nodes. */
    if (a->shared_cost != b->shared_cost) {
      return !a->shared_cost;
    }
    if (a->inclusive_ms != b->inclusive_ms) {
      return a->inclusive_ms > b->inclusive_ms;
    }
    return a->self_ms > b->self_ms;
  });

  r_snapshot->node_count = int(stats.size());
  if (!stats.empty()) {
    r_snapshot->nodes = MEM_new_array<TexProfilerNodeRow>(stats.size(), "TexProfilerSnapshot");
    double total_mem = 0.0;
    for (size_t i = 0; i < stats.size(); i++) {
      node_row_from_stat(*stats[i], r_snapshot->nodes[i]);
      total_mem += stats[i]->buffer_mb;
    }
    r_snapshot->total_memory_mb = total_mem;
  }

  /* Diagnostics. */
  int d = 0;
  const auto add_diag = [&](const char *text) {
    if (d < 6) {
      BLI_strncpy(r_snapshot->diagnostics[d], text, sizeof(r_snapshot->diagnostics[d]));
      d++;
    }
  };
  int64_t max_evals = 0;
  const NodeStat *hot = nullptr;
  for (const NodeStat *stat : stats) {
    if (stat->evaluations > max_evals) {
      max_evals = stat->evaluations;
      hot = stat;
    }
  }
  if (hot && max_evals > 0) {
    const int64_t pixels = int64_t(hot->resolution_x) * int64_t(hot->resolution_y);
    /* Normal evaluation is one sample per pixel. Flag only genuine explosions, so a
     * plain 140x140 node preview is not reported as a problem. */
    const int64_t threshold = pixels > 0 ? pixels * 16 : 1000000;
    if (max_evals > threshold) {
      char buf[200];
      if (pixels > 0) {
        SNPRINTF(buf,
                 "High evaluation count: %s (%lld evaluations, %.1fx pixels at %dx%d)",
                 hot->name.c_str(),
                 static_cast<long long>(max_evals),
                 double(max_evals) / double(pixels),
                 hot->resolution_x,
                 hot->resolution_y);
      }
      else {
        SNPRINTF(buf,
                 "High evaluation count: %s (%lld evaluations)",
                 hot->name.c_str(),
                 static_cast<long long>(max_evals));
      }
      add_diag(buf);
    }
  }
  if (selected->cache_lookups > 0 && selected->cache_hits == 0 &&
      selected->cache_lookups >= 4)
  {
    add_diag("Cache misses on every lookup (no reuse)");
  }
  bool has_gpu = false;
  bool has_cpu = false;
  for (const NodeStat *stat : stats) {
    has_gpu |= stat->backend == TEX_PROF_BACKEND_GPU;
    has_cpu |= stat->backend == TEX_PROF_BACKEND_CPU ||
               stat->backend == TEX_PROF_BACKEND_CPU_FALLBACK;
    if (!stat->fallback_text.empty()) {
      std::string text = "Fallback: " + stat->name + " - " + stat->fallback_text;
      add_diag(text.c_str());
    }
  }
  if (has_gpu && has_cpu) {
    add_diag("Mixed CPU and GPU evaluation in the same evaluation");
  }
  r_snapshot->diagnostic_count = d;
}

void tex_profiler_snapshot_free(TexProfilerSnapshot *snapshot)
{
  if (snapshot && snapshot->nodes) {
    MEM_delete(snapshot->nodes);
    snapshot->nodes = nullptr;
  }
}

namespace {

void merge_group_stat(NodeStat &dst, bool &has, const NodeStat &src)
{
  if (!has) {
    dst = src;
    has = true;
    return;
  }
  dst.self_ms += src.self_ms;
  dst.inclusive_ms += src.inclusive_ms;
  dst.inclusive_available = dst.inclusive_available && src.inclusive_available;
  dst.shared_cost = dst.shared_cost || src.shared_cost;
  dst.evaluations += src.evaluations;
  dst.samples += src.samples;
  dst.recalculations += src.recalculations;
  dst.cache_hits += src.cache_hits;
  dst.cache_misses += src.cache_misses;
  dst.materializations += src.materializations;
  dst.shader_compile_ms += src.shader_compile_ms;
  dst.transfer_ms += src.transfer_ms;
  dst.buffer_mb = std::max(dst.buffer_mb, src.buffer_mb);
  dst.shader_reused = dst.shader_reused || src.shader_reused;
  if (dst.backend != src.backend) {
    dst.backend = TEX_PROF_BACKEND_UNKNOWN;
  }
  if (dst.fallback_text.empty()) {
    dst.fallback_text = src.fallback_text;
  }
  if (dst.fallback_reason == 0) {
    dst.fallback_reason = src.fallback_reason;
  }
  if (dst.resolution_x == 0 && dst.resolution_y == 0) {
    dst.resolution_x = src.resolution_x;
    dst.resolution_y = src.resolution_y;
  }
}

/* Group rows are keyed by their instance path, "group:<scope>:<id>" for a top-level
 * group and "group:<scope>:<outer>:<inner>" for nested groups. A group node shown in
 * the editor identifies its rows by the trailing node identifier. */
bool find_group_stat(const Session &session, int node_identifier, NodeStat &r_stat)
{
  if (node_identifier <= 0) {
    return false;
  }
  const std::string suffix = ":" + std::to_string(node_identifier);
  NodeStat top_level;
  NodeStat all_matches;
  bool has_top_level = false;
  bool has_match = false;
  for (const auto &item : session.nodes) {
    const std::string &key = item.first;
    if (key.size() <= 6 + suffix.size() || key.compare(0, 6, "group:") != 0) {
      continue;
    }
    if (key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0) {
      continue;
    }
    merge_group_stat(all_matches, has_match, item.second);
    const std::string prefix = key.substr(6, key.size() - 6 - suffix.size());
    if (!prefix.empty() && prefix.find(':') == std::string::npos) {
      merge_group_stat(top_level, has_top_level, item.second);
    }
  }
  if (has_top_level) {
    r_stat = std::move(top_level);
    return true;
  }
  if (has_match) {
    r_stat = std::move(all_matches);
    return true;
  }
  return false;
}

}  // namespace

bool tex_profiler_node_lookup(const char *node_key, const char *tree_name, TexProfilerNodeRow *r_row)
{
  if (!g_enabled.load() || node_key == nullptr) {
    return false;
  }
  const std::shared_ptr<Session> session = latest_completed_session();
  if (!session) {
    return false;
  }
  std::lock_guard lock(session->mutex);
  if (tree_name && !session->tree.empty() && session->tree != tree_name) {
    return false;
  }
  auto it = session->nodes.find(node_key);
  if (it == session->nodes.end()) {
    return false;
  }
  node_row_from_stat(it->second, *r_row);
  return node_has_data(*r_row);
}

float tex_profiler_node_cost_ratio(const char *node_key, const char *tree_name)
{
  if (!g_enabled.load() || node_key == nullptr) {
    return 0.0f;
  }
  const std::shared_ptr<Session> session = latest_completed_session();
  if (!session) {
    return 0.0f;
  }
  std::lock_guard lock(session->mutex);
  if (tree_name && !session->tree.empty() && session->tree != tree_name) {
    return 0.0f;
  }
  const auto it = session->nodes.find(node_key);
  if (it == session->nodes.end() || session->total_ms <= 0.0) {
    return 0.0f;
  }
  return static_cast<float>(std::clamp(it->second.inclusive_ms / session->total_ms, 0.0, 1.0));
}

bool tex_profiler_group_node_lookup(int node_identifier,
                                    const char *tree_name,
                                    TexProfilerNodeRow *r_row)
{
  if (!g_enabled.load() || r_row == nullptr || node_identifier <= 0) {
    return false;
  }
  const std::shared_ptr<Session> session = latest_completed_session();
  if (!session) {
    return false;
  }
  std::lock_guard lock(session->mutex);
  if (tree_name && !session->tree.empty() && session->tree != tree_name) {
    return false;
  }
  NodeStat stat;
  if (!find_group_stat(*session, node_identifier, stat)) {
    return false;
  }
  node_row_from_stat(stat, *r_row);
  return node_has_data(*r_row);
}

float tex_profiler_group_node_cost_ratio(int node_identifier, const char *tree_name)
{
  if (!g_enabled.load() || node_identifier <= 0) {
    return 0.0f;
  }
  const std::shared_ptr<Session> session = latest_completed_session();
  if (!session) {
    return 0.0f;
  }
  std::lock_guard lock(session->mutex);
  if (tree_name && !session->tree.empty() && session->tree != tree_name) {
    return 0.0f;
  }
  NodeStat stat;
  if (!find_group_stat(*session, node_identifier, stat) || session->total_ms <= 0.0) {
    return 0.0f;
  }
  return static_cast<float>(std::clamp(stat.inclusive_ms / session->total_ms, 0.0, 1.0));
}

void tex_profiler_cost_color(double ratio, unsigned char r_color[4])
{
  const double t = std::clamp(ratio, 0.0, 1.0);
  /* Green (0.35, 0.80, 0.35) -> Yellow (0.95, 0.85, 0.25) -> Red (0.95, 0.30, 0.25). */
  double r, g, b;
  if (t < 0.5) {
    const double k = t * 2.0;
    r = 0.35 + (0.95 - 0.35) * k;
    g = 0.80 + (0.85 - 0.80) * k;
    b = 0.35 + (0.25 - 0.35) * k;
  }
  else {
    const double k = (t - 0.5) * 2.0;
    r = 0.95 + (0.95 - 0.95) * k;
    g = 0.85 + (0.30 - 0.85) * k;
    b = 0.25 + (0.25 - 0.25) * k;
  }
  r_color[0] = static_cast<unsigned char>(r * 255.0);
  r_color[1] = static_cast<unsigned char>(g * 255.0);
  r_color[2] = static_cast<unsigned char>(b * 255.0);
  r_color[3] = 255;
}

bool tex_profiler_export_json(const char *path, char *r_error, size_t error_size)
{
  TexProfilerSnapshot snapshot;
  tex_profiler_snapshot(&snapshot);
  std::string out;
  out += "{\n";
  out += fmt::format("  \"enabled\": {},\n", snapshot.enabled ? "true" : "false");
  out += fmt::format("  \"paused\": {},\n", snapshot.paused ? "true" : "false");
  out += fmt::format("  \"detailed\": {},\n", snapshot.detailed ? "true" : "false");
  out += fmt::format("  \"running\": {}, \"active_jobs\": {}, \"pending_jobs\": {},\n",
                     snapshot.running ? "true" : "false",
                     snapshot.active_jobs,
                     snapshot.pending_jobs);
  out += fmt::format("  \"selected\": {{\"generation\": {}, \"consumer\": \"",
                     snapshot.selected.generation);
  escape_json(out, snapshot.selected.consumer);
  out += "\", \"tree\": \"";
  escape_json(out, snapshot.selected.tree);
  out += "\", \"target\": \"";
  escape_json(out, snapshot.selected.target);
  out += fmt::format("\", \"request_id\": {}, \"resolution_x\": {}, \"resolution_y\": {}, "
                     "\"backend_requested\": {}, \"total_ms\": {:.3f}, \"cpu_ms\": {:.3f}, "
                     "\"gpu_ms\": {:.3f}, \"compile_ms\": {:.3f}, \"transfer_ms\": {:.3f}, "
                     "\"overhead_ms\": {:.3f}, \"backend\": {}, \"status\": {}, \"jobs\": {}, "
                     "\"cache_hit_rate\": {:.3f}}},\n",
                     snapshot.selected.request_id,
                     snapshot.selected.resolution_x,
                     snapshot.selected.resolution_y,
                     snapshot.selected.backend_requested,
                     snapshot.selected.total_ms,
                     snapshot.selected.cpu_ms,
                     snapshot.selected.gpu_ms,
                     snapshot.selected.compile_ms,
                     snapshot.selected.transfer_ms,
                     snapshot.selected.overhead_ms,
                     snapshot.selected.backend,
                     snapshot.selected.status,
                     snapshot.selected.jobs,
                     snapshot.cache_hit_rate);
  out += "  \"history\": [";
  for (int i = 0; i < snapshot.history_count; i++) {
    const TexProfilerSessionRow &row = snapshot.history[i];
    if (i > 0) {
      out += ", ";
    }
    out += fmt::format("{{\"generation\": {}, \"consumer\": \"", row.generation);
    escape_json(out, row.consumer);
    out += "\", \"tree\": \"";
    escape_json(out, row.tree);
    out += "\", \"target\": \"";
    escape_json(out, row.target);
    out += fmt::format("\", \"request_id\": {}, \"resolution_x\": {}, \"resolution_y\": {}, "
                       "\"backend_requested\": {}, \"total_ms\": {:.3f}, \"cpu_ms\": {:.3f}, "
                       "\"gpu_ms\": {:.3f}, \"overhead_ms\": {:.3f}, \"compile_ms\": {:.3f}, "
                       "\"transfer_ms\": {:.3f}, \"nodes\": {}, \"samples\": {}, \"backend\": {}, "
                       "\"status\": {}}}",
                       row.request_id,
                       row.resolution_x,
                       row.resolution_y,
                       row.backend_requested,
                       row.total_ms,
                       row.cpu_ms,
                       row.gpu_ms,
                       row.overhead_ms,
                       row.compile_ms,
                       row.transfer_ms,
                       row.nodes,
                       row.samples,
                       row.backend,
                       row.status);
  }
  out += "],\n";
  out += "  \"nodes\": [";
  for (int i = 0; i < snapshot.node_count; i++) {
    const TexProfilerNodeRow &row = snapshot.nodes[i];
    if (i > 0) {
      out += ", ";
    }
    out += "{\"key\": \"";
    escape_json(out, row.key);
    out += "\", \"name\": \"";
    escape_json(out, row.name);
    out += "\", \"type\": \"";
    escape_json(out, row.type);
    out += fmt::format("\", \"self_ms\": {:.3f}, \"inclusive_ms\": {:.3f}, "
                       "\"inclusive_available\": {}, \"shared_cost\": {}, "
                       "\"evaluations\": {}, \"samples\": {}, \"recalculations\": {}, "
                       "\"cache_hits\": {}, \"cache_misses\": {}, \"materializations\": {}, "
                       "\"backend\": {}, \"status\": {}, \"fallback_reason\": {}, "
                       "\"resolution_x\": {}, \"resolution_y\": {}, \"shader_compile_ms\": {:.3f}, "
                       "\"transfer_ms\": {:.3f}, \"buffer_mb\": {:.3f}, \"shader_reused\": {}}}",
                       row.self_ms,
                       row.inclusive_ms,
                       row.inclusive_available ? "true" : "false",
                       row.shared_cost ? "true" : "false",
                       row.evaluations,
                       row.samples,
                       row.recalculations,
                       row.cache_hits,
                       row.cache_misses,
                       row.materializations,
                       row.backend,
                       row.status,
                       row.fallback_reason,
                       row.resolution_x,
                       row.resolution_y,
                       row.shader_compile_ms,
                       row.transfer_ms,
                       row.buffer_mb,
                       row.shader_reused ? "true" : "false");
  }
  out += "],\n";
  out += "  \"diagnostics\": [";
  for (int i = 0; i < snapshot.diagnostic_count; i++) {
    if (i > 0) {
      out += ", ";
    }
    out += "\"";
    escape_json(out, snapshot.diagnostics[i]);
    out += "\"";
  }
  out += "]\n";
  out += "}\n";

  FILE *file = BLI_fopen(path, "w");
  if (!file) {
    if (r_error && error_size) {
      BLI_strncpy(r_error, "Failed to open JSON export file", error_size);
    }
    tex_profiler_snapshot_free(&snapshot);
    return false;
  }
  const bool ok = fwrite(out.data(), 1, out.size(), file) == out.size();
  fclose(file);
  tex_profiler_snapshot_free(&snapshot);
  if (!ok && r_error && error_size) {
    BLI_strncpy(r_error, "Failed to write JSON export file", error_size);
  }
  return ok;
}

bool tex_profiler_export_csv(const char *path, char *r_error, size_t error_size)
{
  TexProfilerSnapshot snapshot;
  tex_profiler_snapshot(&snapshot);
  FILE *file = BLI_fopen(path, "w");
  if (!file) {
    if (r_error && error_size) {
      BLI_strncpy(r_error, "Failed to open CSV export file", error_size);
    }
    tex_profiler_snapshot_free(&snapshot);
    return false;
  }
  const auto csv_quote = [](const char *text) {
    std::string quoted = "\"";
    for (const char *p = text != nullptr ? text : ""; *p != '\0'; p++) {
      const char c = *p;
      if (c == '"') {
        quoted += "\"\"";
      }
      else if (c == '\n' || c == '\r') {
        quoted += ' ';
      }
      else {
        quoted += c;
      }
    }
    quoted += '"';
    return quoted;
  };
  fprintf(file,
          "key,name,type,self_ms,inclusive_ms,inclusive_available,shared_cost,evaluations,samples,"
          "recalculations,cache_hits,cache_misses,materializations,backend,status,"
          "fallback_reason,resolution_x,resolution_y,shader_compile_ms,transfer_ms,buffer_mb,"
          "shader_reused\n");
  for (int i = 0; i < snapshot.node_count; i++) {
    const TexProfilerNodeRow &row = snapshot.nodes[i];
    const std::string key = csv_quote(row.key);
    const std::string name = csv_quote(row.name);
    const std::string type = csv_quote(row.type);
    fprintf(file,
            "%s,%s,%s,%.3f,%.3f,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%d,%d,%d,%d,%d,"
            "%.3f,%.3f,%.3f,%d\n",
            key.c_str(),
            name.c_str(),
            type.c_str(),
            row.self_ms,
            row.inclusive_ms,
            row.inclusive_available ? 1 : 0,
            row.shared_cost ? 1 : 0,
            static_cast<long long>(row.evaluations),
            static_cast<long long>(row.samples),
            static_cast<long long>(row.recalculations),
            static_cast<long long>(row.cache_hits),
            static_cast<long long>(row.cache_misses),
            static_cast<long long>(row.materializations),
            row.backend,
            row.status,
            row.fallback_reason,
            row.resolution_x,
            row.resolution_y,
            row.shader_compile_ms,
            row.transfer_ms,
            row.buffer_mb,
            row.shader_reused ? 1 : 0);
  }
  fclose(file);
  tex_profiler_snapshot_free(&snapshot);
  return true;
}
}  // namespace blender
