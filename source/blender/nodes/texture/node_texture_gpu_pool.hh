/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * GPU texture pool, formats, budget and lifetime for the native GPU Texture evaluator.
 *
 * Task GPU02. The module has two layers:
 *
 * - #TexturePool: a budgeted pool of transient 2D GPU textures keyed by exact
 *   (format, width, height). Freed textures stay resident in a cache and are reused by later
 *   acquisitions; the cache is evicted least-recently-used when space is needed. The sum of live
 *   and cached bytes never exceeds #PoolConfig::budget_bytes. Backend calls go through the small
 *   #TextureAllocator interface so the same logic runs standalone (tests) and on Blender's GPU
 *   backend (`GPU_texture_create_2d` / `GPU_texture_free`) in GPU05.
 * - #PlanTextureAllocator: drives a GPU01 #tex_gpu_graph::Plan pass by pass. It acquires one
 *   texture per materialized #ImageHandle at its producer pass (physical extent includes the
 *   halo), keeps it alive until the last consuming pass has finished, retains targets until the
 *   caller releases them, and returns every freed texture to the pool. On any error the plan is
 *   aborted and all its live textures are returned to the pool.
 *
 * This file has no Blender dependencies on purpose: it is plain C++17 so it can be compiled and
 * tested outside the Blender build. The Blender
 * adapter for #TextureAllocator and the CMake registration are pending integration (GPU05).
 */

#pragma once

#include "node_texture_gpu_graph.hh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace blender::tex_gpu_pool {

using tex_gpu_graph::Channels;
using tex_gpu_graph::ImageContract;
using tex_gpu_graph::Plan;
using tex_gpu_graph::Precision;

/* -------------------------------------------------------------------- */
/** \name GPU formats
 * \{ */

/**
 * Storage format of one intermediate texture. Mirrors the `gpu::TextureFormat` names used by
 * `GPU_texture.hh` for the 16F/32F single/dual/triple/quad layouts:
 * `SFLOAT_16[_16][_16][_16]` and `SFLOAT_32[_32][_32][_32]`.
 */
enum class GpuFormat : uint8_t {
  Invalid = 0,
  R16F,
  RG16F,
  RGB16F,
  RGBA16F,
  R32F,
  RG32F,
  RGB32F,
  RGBA32F,
};

/** Storage format for a pixel layout and precision. Returns #GpuFormat::Invalid on an invalid
 * channel/precision layout. */
GpuFormat gpu_format_from_contract(const ImageContract &contract);

/** Short tag matching GPU01's `format_name` (`R16F`, `RGBA32F`, ...) or `Invalid`. */
const char *gpu_format_tag(GpuFormat format);

/** Blender `gpu::TextureFormat` enumerator name (`SFLOAT_16`, `SFLOAT_32_32_32_32`, ...).
 * Used by the pending Blender adapter. */
const char *gpu_format_blender_name(GpuFormat format);

/** Bytes per pixel: channel count * (2 for 16F, 4 for 32F); 0 for Invalid. */
int gpu_format_bytes_per_pixel(GpuFormat format);

/** Channel count (1..4); 0 for Invalid. */
int gpu_format_channel_count(GpuFormat format);

/** Whether \a format is one of the eight float layouts. */
bool gpu_format_is_valid(GpuFormat format);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Storage extent and size
 * \{ */

/** Physical texture extent in pixels. */
struct TextureExtent {
  int width = 0;
  int height = 0;
};

/**
 * Physical extent needed to store \a contract.
 *
 * - `halo >= 0`: `width + 2 * halo` by `height + 2 * halo` (one ring of `halo` pixels on every
 *   side, as required by GPU01 for neighborhood passes).
 * - `halo == RADIUS_UNBOUNDED (-1)`: no fixed ring can be allocated; the nominal `width` by
 *   `height` is stored and the whole image is read (GPU04 sampling handles the unbounded
 *   access).
 *
 * Returns false and fills \a r_error if the contract is invalid or the expanded extent does not
 * fit in `int`.
 */
bool image_storage_extent(const ImageContract &contract,
                          TextureExtent *r_extent,
                          std::string *r_error = nullptr);

/**
 * Bytes required for one texture of \a format and extent. Returns false for an invalid format,
 * non-positive dimensions or arithmetic overflow.
 */
bool texture_size_bytes(GpuFormat format,
                        int width,
                        int height,
                        size_t *r_bytes,
                        std::string *r_error = nullptr);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Status
 * \{ */

enum class PoolError : uint8_t {
  None = 0,
  /** Invalid or missing texture format. */
  InvalidFormat,
  /** Non-positive extent, extent above `max_texture_extent`, or size overflow. */
  InvalidExtent,
  /** Texture id is unknown or was already released. */
  InvalidLease,
  /** Live bytes plus the new texture exceed the configured budget. */
  BudgetExceeded,
  /** The backend allocator failed to create the texture. */
  AllocationFailed,
  /** The plan is not `ok` or violates the structural invariants expected by the allocator. */
  InvalidPlan,
  /** An image handle carries a contract that fails `validate_contract`. */
  InvalidContract,
  /** Pass calls are out of order or invalid in the current state. */
  InvalidPassOrder,
  /** Invalid output index or target state. */
  InvalidTarget,
  /** Target reference was already released. */
  AlreadyReleased,
  /** The allocator is aborted after an error. */
  FailedState,
};

const char *pool_error_name(PoolError code);

struct PoolStatus {
  PoolError code = PoolError::None;
  std::string message;

  bool ok() const
  {
    return code == PoolError::None;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Backend allocator interface
 * \{ */

/**
 * Backend hooks used by #TexturePool. The Blender adapter (pending, GPU05) implements this with
 * `GPU_texture_create_2d(debug_name, width, height, 1, blender_format, GPU_TEXTURE_USAGE_GENERAL,
 * nullptr)` and `GPU_texture_free(handle)`.
 */
class TextureAllocator {
 public:
  virtual ~TextureAllocator() = default;

  /**
   * Create one 2D texture. On success return true and set \a *r_handle to a non-null backend
   * handle. On failure return false and optionally fill \a r_error. `debug_name` is only a
   * label and never used for reuse decisions.
   */
  virtual bool create_texture(GpuFormat format,
                              int width,
                              int height,
                              const char *debug_name,
                              void **r_handle,
                              std::string *r_error) = 0;

  /** Destroy a backend texture previously returned by #create_texture. */
  virtual void destroy_texture(void *handle) = 0;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Budgeted texture pool
 * \{ */

using TextureId = uint64_t;

struct PoolConfig {
  /** Maximum resident GPU memory (live + cached textures), in bytes. Default 256 MiB. */
  size_t budget_bytes = size_t(256) * 1024 * 1024;
  /** Maximum width or height of a single stored texture (physical extent including halo). */
  int max_texture_extent = 16384;
};

/** Handle returned to the caller for a live pool texture. `id == 0` means invalid. */
struct AcquiredTexture {
  TextureId id = 0;
  void *backend_handle = nullptr;
  GpuFormat format = GpuFormat::Invalid;
  int width = 0;
  int height = 0;
  size_t bytes = 0;
  /** True when the texture came from the free cache instead of a backend allocation. */
  bool from_cache = false;

  bool valid() const
  {
    return id != 0 && backend_handle != nullptr;
  }
};

struct PoolStats {
  size_t budget_bytes = 0;
  size_t live_bytes = 0;
  size_t cached_bytes = 0;
  size_t peak_live_bytes = 0;
  size_t peak_resident_bytes = 0;
  int live_textures = 0;
  int cached_textures = 0;
  /** Total calls to #TextureAllocator::create_texture (successful or not). */
  uint64_t allocation_calls = 0;
  /** Acquisitions served from the free cache. */
  uint64_t cache_reuses = 0;
  /** Successful #TexturePool::release calls. */
  uint64_t releases = 0;
  /** Cached textures destroyed to free space or by an explicit trim. */
  uint64_t cache_evictions = 0;
  /** Allocation attempts rejected because of the budget (backend not called). */
  uint64_t budget_rejections = 0;
  /** Backend allocation attempts that failed. */
  uint64_t allocation_failures = 0;
};

/**
 * Pool of transient 2D textures with an exact-match free cache and a VRAM budget.
 *
 * Invariants:
 * - `live_bytes + cached_bytes <= budget_bytes` after every successful operation.
 * - A texture returned by #release stays resident (cached) until reused, evicted to make room
 *   for a new allocation, or trimmed/destroyed.
 * - Allocation is rejected with #PoolError::BudgetExceeded without evicting the cache when
 *   `live_bytes + bytes > budget_bytes` (cached textures cannot help while those live bytes
 *   are held). Otherwise cached textures are evicted LRU until the new texture fits.
 * - The pool does not own the allocator; the allocator must outlive the pool.
 * - The destructor destroys all remaining cached and live backend textures. Live
 *   #AcquiredTexture handles become invalid after pool destruction.
 */
class TexturePool {
 public:
  TexturePool(TextureAllocator &allocator, PoolConfig config = {});
  ~TexturePool();

  TexturePool(const TexturePool &) = delete;
  TexturePool &operator=(const TexturePool &) = delete;

  /**
   * Acquire a texture of exact key `(format, width, height)`.
   *
   * On success fills \a r_texture and returns true. On failure returns false, fills \a r_status
   * if provided and leaves \a r_texture as an invalid handle.
   */
  bool acquire(GpuFormat format,
               int width,
               int height,
               const char *debug_name,
               AcquiredTexture *r_texture,
               PoolStatus *r_status = nullptr);

  /** Return a live texture to the free cache. Releasing an unknown id fails. */
  bool release(TextureId id, PoolStatus *r_status = nullptr);

  /**
   * Destroy cached textures in LRU order until `live_bytes + cached_bytes <= target_resident`
   * or the cache is empty. Never touches live textures and never fails. Returns the number of
   * destroyed cached textures. A target below `live_bytes` trims the whole cache.
   */
  size_t evict_cached(size_t target_resident_bytes);

  /** Destroy every cached texture. Returns the number of destroyed textures. */
  size_t trim_cache();

  /** Whether \a id currently refers to a live (acquired, not released) texture. */
  bool has_live(TextureId id) const;

  const PoolStats &stats() const
  {
    return stats_;
  }

  const PoolConfig &config() const
  {
    return config_;
  }

 private:
  struct LiveEntry {
    TextureId id = 0;
    void *backend_handle = nullptr;
    GpuFormat format = GpuFormat::Invalid;
    int width = 0;
    int height = 0;
    size_t bytes = 0;
  };

  struct CachedEntry {
    void *backend_handle = nullptr;
    GpuFormat format = GpuFormat::Invalid;
    int width = 0;
    int height = 0;
    size_t bytes = 0;
    uint64_t last_used = 0;
  };

  bool evict_one_cache_entry();
  void update_peaks();

  TextureAllocator &allocator_;
  PoolConfig config_;
  PoolStats stats_;
  std::vector<LiveEntry> live_;
  std::vector<CachedEntry> cached_;
  TextureId next_id_ = 1;
  uint64_t tick_ = 0;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Plan lifetime allocator
 * \{ */

/**
 * Binds a GPU01 #Plan to a #TexturePool and enforces per-image lifetimes.
 *
 * Usage for each pass in `plan.passes` order:
 *
 * 1. `begin_pass(pass_index)`: acquires textures for `pass.outputs`. All outputs are live
 *    before dispatch. On failure the whole plan is aborted (all its live textures returned to
 *    the pool) and false is returned.
 * 2. Dispatch the pass using #image_texture for inputs and outputs.
 * 3. `end_pass(pass_index)`: releases every input image whose last consuming pass just ended
 *    and that is not retained as a target. Non-target outputs with no consumers are released
 *    immediately. Targets stay live for readback until #release_target.
 *
 * After all passes, target textures are available through #target_texture(output_index) until
 * the corresponding #release_target(output_index) (or #release_all_targets / destruction).
 * A target that is also consumed by a later pass is released when both its target references
 * and its last consuming pass are done.
 */
class PlanTextureAllocator {
 public:
  PlanTextureAllocator();
  ~PlanTextureAllocator();

  PlanTextureAllocator(const PlanTextureAllocator &) = delete;
  PlanTextureAllocator &operator=(const PlanTextureAllocator &) = delete;

  /**
   * Initialize for \a plan using \a pool. Releases any previous state first. Validates the
   * plan structure (`ok`, image ids, producer/consumer ordering, targets) and every image
   * contract. The plan is copied; the pool must outlive this allocator while initialized.
   */
  bool init(const Plan &plan, TexturePool &pool, PoolStatus *r_status = nullptr);

  /** Acquire output textures of the next pass. Must be called in pass order. */
  bool begin_pass(int pass_index, PoolStatus *r_status = nullptr);

  /** Finish the active pass and release dead inputs / consumer-less outputs to the pool. */
  bool end_pass(int pass_index, PoolStatus *r_status = nullptr);

  /** Release one target output reference. Rejected while a pass is active. */
  bool release_target(int output_index, PoolStatus *r_status = nullptr);

  /**
   * Transfer ownership of a target output texture to the caller instead of returning it to
   * the pool. Used by GPU05 to keep final results resident in the output cache without a
   * copy. When several target requests share one image, only the last detach yields the
   * texture; earlier calls return true with an invalid `r_texture`. Rejected while a pass is
   * active or when the target output was already released/detached.
   */
  bool detach_target(int output_index,
                     AcquiredTexture *r_texture,
                     PoolStatus *r_status = nullptr);

  /** Release every still-held target output reference. Rejected (returns 0) during a pass. */
  int release_all_targets();

  /** Release all live textures of the plan back to the pool and enter the aborted state. */
  void abort();

  bool initialized() const
  {
    return initialized_;
  }

  bool aborted() const
  {
    return aborted_;
  }

  /** All passes ended successfully (targets may still be live until released). */
  bool finished() const;

  /** Next pass index expected by #begin_pass (`pass_count()` when all passes ran). */
  int next_pass() const
  {
    return completed_passes_;
  }

  int completed_passes() const
  {
    return completed_passes_;
  }

  int pass_count() const
  {
    return initialized_ ? static_cast<int>(plan_.passes.size()) : 0;
  }

  int image_count() const
  {
    return initialized_ ? static_cast<int>(plan_.images.size()) : 0;
  }

  int target_count() const
  {
    return initialized_ ? static_cast<int>(plan_.targets.size()) : 0;
  }

  int live_image_count() const
  {
    return live_images_;
  }

  bool target_released(int output_index) const;

  /** Live texture of \a image_id, or nullptr when not allocated or already released. */
  const AcquiredTexture *image_texture(int image_id) const;

  /** Live texture for `plan.targets[output_index]`, or nullptr when not produced, aborted or
   * already released. */
  const AcquiredTexture *target_texture(int output_index) const;

  const Plan &plan() const
  {
    return plan_;
  }

 private:
  void reset_state();
  bool release_image(int image_id, PoolStatus *r_status);
  void abort_internal();

  Plan plan_;
  TexturePool *pool_ = nullptr;
  bool initialized_ = false;
  bool aborted_ = false;
  int current_pass_ = -1;
  int completed_passes_ = 0;
  int live_images_ = 0;
  /** Remaining pass input references (entries in `Pass::inputs`) per image. */
  std::vector<int> remaining_inputs_;
  /** Unreleased target output references per image. */
  std::vector<int> target_refs_;
  /** Live texture per image (valid() when allocated). */
  std::vector<AcquiredTexture> textures_;
  /** Per output index: target reference released. */
  std::vector<bool> target_released_;
};

/** \} */

}  // namespace blender::tex_gpu_pool
