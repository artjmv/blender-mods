/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Native performance profiler for the Texture Node Editor.
 *
 * All evaluation paths (classic CPU delegates, GPU planning/compilation/execution/transfer,
 * materialization, preview jobs and consumer entry points) report through this single module.
 * The profiler is disabled by default: when disabled all entry points reduce to one relaxed
 * atomic load and return nullptr immediately.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

/** Default prefix for automatic profiler export filenames. */
#define TEX_PROFILER_DEFAULT_EXPORT_PREFIX "TNE_Profiler_"

#ifdef __cplusplus
extern "C" {
#endif

/** Backend used for a recorded node evaluation. */
enum TexProfilerBackend {
  TEX_PROF_BACKEND_UNKNOWN = 0,
  TEX_PROF_BACKEND_CPU = 1,
  TEX_PROF_BACKEND_GPU = 2,
  TEX_PROF_BACKEND_CPU_FALLBACK = 3,
  TEX_PROF_BACKEND_MIXED = 4,
};

/** Execution status of a recorded node or job. */
enum TexProfilerStatus {
  TEX_PROF_STATUS_PENDING = 0,
  TEX_PROF_STATUS_RUNNING = 1,
  TEX_PROF_STATUS_COMPLETED = 2,
  TEX_PROF_STATUS_CANCELLED = 3,
  TEX_PROF_STATUS_ERROR = 4,
};

/** Per-requested-field overlay toggles, mirrored from SpaceNode overlay flags. */
enum TexProfilerField {
  TEX_PROF_FIELD_TIME = 1 << 0,
  TEX_PROF_FIELD_SELF_TIME = 1 << 1,
  TEX_PROF_FIELD_EVAL_COUNT = 1 << 2,
  TEX_PROF_FIELD_BACKEND = 1 << 3,
  TEX_PROF_FIELD_CACHE = 1 << 4,
  TEX_PROF_FIELD_MEMORY = 1 << 5,
};

typedef struct TexProfilerSession TexProfilerSession;

typedef struct TexProfilerNodeRow {
  char key[128];
  char name[96];
  char type[64];
  double self_ms;
  double inclusive_ms;
  /** Inclusive time can only be reported for single-node evaluations (not fused GPU shaders). */
  bool inclusive_available;
  bool shared_cost;
  int64_t evaluations;
  int64_t samples;
  int64_t recalculations;
  int64_t cache_hits;
  int64_t cache_misses;
  int64_t materializations;
  int backend;
  int status;
  int fallback_reason;
  int resolution_x;
  int resolution_y;
  double shader_compile_ms;
  double transfer_ms;
  double buffer_mb;
  bool shader_reused;
  char fallback_text[96];
} TexProfilerNodeRow;

typedef struct TexProfilerSessionRow {
  uint64_t generation;
  char consumer[64];
  char tree[96];
  double total_ms;
  /** Wall time attributed to CPU-backend node self times only. */
  double cpu_ms;
  /** Wall time attributed to GPU-backend node self times only. */
  double gpu_ms;
  /** Sum of per-node shader compile times (breakdown; overlaps gpu_ms when compile
   * happens inside a timed GPU pass window). */
  double compile_ms;
  /** Sum of per-node transfer/readback times (breakdown, outside pass windows). */
  double transfer_ms;
  /** total_ms - cpu_ms - gpu_ms, clamped to >= 0: planning, allocation, cache and
   * other unattributed host time. ^{cpu,gpu} come from node self times, so a fused
   * pass counted once appears once. */
  double overhead_ms;
  int64_t nodes;
  int64_t samples;
  int backend;
  int status;
  int jobs;
  char note[128];
  /* Request identity: target output node, resolution, requested/effective backend and a
   * caller-provided request id allow independent diagnostics per consumer. */
  char target[96];
  int resolution_x;
  int resolution_y;
  int backend_requested;
  uint64_t request_id;
} TexProfilerSessionRow;

typedef struct TexProfilerSnapshot {
  bool enabled;
  bool paused;
  bool detailed;
  bool has_session;
  bool running;
  int history_count;
  TexProfilerSessionRow history[16];
  int node_count;
  TexProfilerNodeRow *nodes;
  /* Summary of the selected session. */
  TexProfilerSessionRow selected;
  double cache_hit_rate;
  int64_t cache_lookups;
  int64_t cache_hits;
  int64_t cache_reuses;
  double cache_bytes;
  int active_jobs;
  int pending_jobs;
  double total_memory_mb;
  /* Diagnostics. */
  int diagnostic_count;
  char diagnostics[6][160];
} TexProfilerSnapshot;

/** Enable/disable collection. Disabled by default. */
bool tex_profiler_is_enabled(void);
void tex_profiler_set_enabled(bool enabled);
bool tex_profiler_is_paused(void);
void tex_profiler_set_paused(bool paused);
bool tex_profiler_is_detailed(void);
void tex_profiler_set_detailed(bool detailed);

/** Reset accumulated history, completed sessions and live counters. */
void tex_profiler_reset(void);

/** Generate a monotonically increasing job/session identifier. */
uint64_t tex_profiler_next_generation(void);

/** Begin a profiling session. Returns nullptr when disabled or paused. */
TexProfilerSession *tex_profiler_session_begin(const char *consumer, const char *tree_name);
/** Begin a profiling session for work that was already requested while capturing.
 * Unlike #tex_profiler_session_begin, it ignores the current enable/pause state so an
 * in-flight background job still records its result after Capture is stopped. */
TexProfilerSession *tex_profiler_session_begin_inflight(const char *consumer, const char *tree_name);
/**
 * Finish a session. \a status is a #TexProfilerStatus value.
 * \a note is optional diagnostic text (e.g. cancellation or fallback reason).
 */
void tex_profiler_session_end(TexProfilerSession *session,
                              int status,
                              double total_ms,
                              double cpu_ms,
                              const char *note);

/** Begin a node evaluation on \a session (may be nullptr). */
void tex_profiler_node_begin(TexProfilerSession *session,
                             const char *key,
                             const char *name,
                             const char *type);
/** End a node evaluation, accumulating self time and inclusive time (in milliseconds). */
double tex_profiler_node_end(TexProfilerSession *session,
                           const char *key,
                           double self_ms,
                           double inclusive_ms,
                           bool inclusive_available,
                           bool shared_cost);

/** Attach a display name and type to an existing or future node stat. */
void tex_profiler_node_set_info(TexProfilerSession *session,
                                const char *key,
                                const char *name,
                                const char *type);

/** Metric setters; all are no-ops when \a session is nullptr or disabled. */
void tex_profiler_node_set_backend(TexProfilerSession *session,
                                   const char *key,
                                   int backend,
                                   int fallback_reason,
                                   const char *fallback_text);
/** Attribute time to a group node. All enclosing groups receive the cost of their inner
 * node evaluations. */
void tex_profiler_node_add_group_time(TexProfilerSession *session,
                                      const char *key,
                                      const char *name,
                                      double ms,
                                      int backend,
                                      bool shared_cost);
void tex_profiler_node_add_samples(TexProfilerSession *session,
                                   const char *key,
                                   int64_t samples,
                                   int resolution_x,
                                   int resolution_y);
void tex_profiler_node_add_evaluation(TexProfilerSession *session,
                                      const char *key,
                                      int64_t count,
                                      bool recalculation);
void tex_profiler_node_add_cache(TexProfilerSession *session,
                                 const char *key,
                                 int64_t hits,
                                 int64_t misses);
void tex_profiler_node_add_materialization(TexProfilerSession *session,
                                           const char *key,
                                           int64_t count,
                                           double buffer_mb);
void tex_profiler_node_add_shader(TexProfilerSession *session,
                                  const char *key,
                                  bool reused,
                                  double compile_ms);
void tex_profiler_node_add_transfer(TexProfilerSession *session,
                                    const char *key,
                                    double transfer_ms);
void tex_profiler_node_set_status(TexProfilerSession *session, const char *key, int status);
void tex_profiler_node_set_resolution(TexProfilerSession *session,
                                      const char *key,
                                      int resolution_x,
                                      int resolution_y);

/** Add a global/shared cost (compile, transfer, cache etc.) not tied to a single node. */
void tex_profiler_session_add_cache(TexProfilerSession *session,
                                     int64_t lookups,
                                     int64_t hits,
                                     int64_t reuses,
                                     double bytes);

/** Record request identity (target node, resolution, requested backend, request id). */
void tex_profiler_session_set_request(TexProfilerSession *session,
                                      const char *target,
                                      int resolution_x,
                                      int resolution_y,
                                      int backend_requested,
                                      uint64_t request_id);

/** Thread-local label used for automatically created sessions (consumer attribution). */
void tex_profiler_set_thread_consumer(const char *consumer);
const char *tex_profiler_get_thread_consumer(void);
/** Thread-local explicit session binding (used by GPU dispatch). */
void tex_profiler_set_thread_session(TexProfilerSession *session);
/** Flush thread-local aggregated hot metrics into \a session (null flushes all pending).
 * Must be called by worker threads before they detach from a session. */
void tex_profiler_flush_thread(TexProfilerSession *session);
TexProfilerSession *tex_profiler_get_thread_session(void);
/** Automatic per-thread CPU evaluation session (created on demand). */
void tex_profiler_auto_node_begin(const char *key, const char *name, const char *type);
double tex_profiler_auto_node_end(const char *key, int backend);

/** Record a job (Viewer thumbnail, output materialization, Image Editor preview...). */
void tex_profiler_job_event(TexProfilerSession *session,
                            const char *key,
                            const char *name,
                            const char *type,
                            int event,
                            double ms);

/** Scoped helper used by all instrumentation points. */
typedef struct TexProfilerNodeScope {
  TexProfilerSession *session;
  const char *key;
  double start_ms;
  bool active;
} TexProfilerNodeScope;

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus

#include <string>
#include <string.h>

namespace blender {

struct TexProfilerGroup {
  std::string key;
  std::string name;
};

inline void tex_profiler_add_group_time(TexProfilerSession *session,
                                        const TexProfilerGroup &group,
                                        double ms,
                                        int backend,
                                        bool shared)
{
  tex_profiler_node_add_group_time(
      session, group.key.c_str(), group.name.c_str(), ms, backend, shared);
}

/** High-resolution monotonic clock in milliseconds. */
double tex_profiler_now_ms();

class TexProfilerScope {
 public:
  TexProfilerScope(TexProfilerSession *session, const char *key) : session_(session), key_(key)
  {
    if (session_ != nullptr) {
      tex_profiler_node_begin(session_, key_, nullptr, nullptr);
    }
  }
  ~TexProfilerScope()
  {
    if (session_ != nullptr) {
      const double elapsed = tex_profiler_now_ms() - start_ms_;
      tex_profiler_node_end(session_, key_, elapsed, elapsed, true, false);
    }
  }
  TexProfilerScope(const TexProfilerScope &) = delete;
  TexProfilerScope &operator=(const TexProfilerScope &) = delete;

 private:
  TexProfilerSession *session_;
  const char *key_;
  double start_ms_ = tex_profiler_now_ms();
};

/** RAII consumer label. No-op (no allocation) when profiling is disabled. */
class TexProfilerConsumerScope {
 public:
  explicit TexProfilerConsumerScope(const char *consumer, bool only_if_default = false)
  {
    if (consumer == nullptr || !tex_profiler_is_enabled()) {
      return;
    }
    const char *previous = tex_profiler_get_thread_consumer();
    if (only_if_default && previous != nullptr && strcmp(previous, "Texture Evaluation") != 0) {
      return;
    }
    if (previous != nullptr) {
      previous_ = previous;
    }
    active_ = true;
    tex_profiler_set_thread_consumer(consumer);
  }
  ~TexProfilerConsumerScope()
  {
    if (active_) {
      tex_profiler_set_thread_consumer(previous_.c_str());
    }
  }
  TexProfilerConsumerScope(const TexProfilerConsumerScope &) = delete;
  TexProfilerConsumerScope &operator=(const TexProfilerConsumerScope &) = delete;

 private:
  std::string previous_;
  bool active_ = false;
};

/** RAII evaluation session for consumer entry points.
 *
 * Starts a session only when the thread has none yet and profiling is enabled. Nested
 * evaluations bind to the outer session so every node cost is attributed to the consumer
 * that started the outer job. No-op when profiling is disabled. */
class TexProfilerEvalSession {
 public:
  TexProfilerEvalSession(const char *consumer, const char *tree_name, const char *fallback_consumer)
      : previous_(tex_profiler_get_thread_session()),
        start_ms_(tex_profiler_now_ms())
  {
    if (previous_ != nullptr || !tex_profiler_is_enabled() || tex_profiler_is_paused()) {
      return;
    }
    const char *label = tex_profiler_get_thread_consumer();
    if (label == nullptr) {
      label = consumer != nullptr ? consumer : fallback_consumer;
    }
    else if (fallback_consumer != nullptr && strcmp(label, "Texture Evaluation") == 0) {
      label = fallback_consumer;
    }
    if (label == nullptr) {
      label = "Texture Evaluation";
    }
    owns_ = true;
    session_ = tex_profiler_session_begin(label, tree_name);
    if (session_ != nullptr) {
      tex_profiler_set_thread_session(session_);
    }
  }
  ~TexProfilerEvalSession()
  {
    if (!owns_ || session_ == nullptr) {
      return;
    }
    tex_profiler_set_thread_session(previous_);
    tex_profiler_session_end(session_,
                             status_,
                             tex_profiler_now_ms() - start_ms_,
                             0.0,
                             nullptr);
  }
  void mark_error()
  {
    if (owns_) {
      status_ = TEX_PROF_STATUS_ERROR;
    }
  }
  void mark_cancelled()
  {
    if (owns_) {
      status_ = TEX_PROF_STATUS_CANCELLED;
    }
  }
  void mark_pending()
  {
    if (owns_) {
      status_ = TEX_PROF_STATUS_PENDING;
    }
  }
  TexProfilerEvalSession(const TexProfilerEvalSession &) = delete;
  TexProfilerEvalSession &operator=(const TexProfilerEvalSession &) = delete;

 private:
  TexProfilerSession *previous_ = nullptr;
  TexProfilerSession *session_ = nullptr;
  double start_ms_ = 0.0;
  int status_ = TEX_PROF_STATUS_COMPLETED;
  bool owns_ = false;
};

/** Snapshot APIs (implemented in C++) */
void tex_profiler_snapshot(TexProfilerSnapshot *r_snapshot);
void tex_profiler_snapshot_free(TexProfilerSnapshot *snapshot);
/** Fill the metrics for the latest completed (or active) evaluation of one node. */
bool tex_profiler_node_lookup(const char *node_key,
                              const char *tree_name,
                              TexProfilerNodeRow *r_row);
/** Inclusive time of one node divided by the session total time, clamped to [0, 1]. */
float tex_profiler_node_cost_ratio(const char *node_key, const char *tree_name);
/** Fill the metrics for a group node from the rows recorded for its hierachical group key. */
bool tex_profiler_group_node_lookup(int node_identifier,
                                    const char *tree_name,
                                    TexProfilerNodeRow *r_row);
/** Inclusive time of a group node divided by the session total time, clamped to [0, 1]. */
float tex_profiler_group_node_cost_ratio(int node_identifier, const char *tree_name);
bool tex_profiler_export_json(const char *path, char *r_error, size_t error_size);
bool tex_profiler_export_csv(const char *path, char *r_error, size_t error_size);
/** Map a [0..1] cost ratio to a green->yellow->red UI color. */
void tex_profiler_cost_color(double ratio, unsigned char r_color[4]);

}  // namespace blender

#endif
