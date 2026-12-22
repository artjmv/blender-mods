/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * GPU texture pool, formats, budget and plan lifetime (task GPU02).
 * Plain C++17 without Blender dependencies; see node_texture_gpu_pool.hh.
 */

#include "node_texture_gpu_pool.hh"

#include <algorithm>
#include <limits>
#include <utility>

namespace blender::tex_gpu_pool {

using tex_gpu_graph::ImageHandle;
using tex_gpu_graph::Pass;
using tex_gpu_graph::PassInput;

/* -------------------------------------------------------------------- */
/** \name Status helpers
 * \{ */

namespace {

void status_ok(PoolStatus *r_status)
{
  if (r_status != nullptr) {
    r_status->code = PoolError::None;
    r_status->message.clear();
  }
}

void status_error(PoolStatus *r_status, const PoolError code, std::string message)
{
  if (r_status != nullptr) {
    r_status->code = code;
    r_status->message = std::move(message);
  }
}

}  // namespace

const char *pool_error_name(const PoolError code)
{
  switch (code) {
    case PoolError::None:
      return "None";
    case PoolError::InvalidFormat:
      return "InvalidFormat";
    case PoolError::InvalidExtent:
      return "InvalidExtent";
    case PoolError::InvalidLease:
      return "InvalidLease";
    case PoolError::BudgetExceeded:
      return "BudgetExceeded";
    case PoolError::AllocationFailed:
      return "AllocationFailed";
    case PoolError::InvalidPlan:
      return "InvalidPlan";
    case PoolError::InvalidContract:
      return "InvalidContract";
    case PoolError::InvalidPassOrder:
      return "InvalidPassOrder";
    case PoolError::InvalidTarget:
      return "InvalidTarget";
    case PoolError::AlreadyReleased:
      return "AlreadyReleased";
    case PoolError::FailedState:
      return "FailedState";
  }
  return "Unknown";
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GPU formats and storage size
 * \{ */

GpuFormat gpu_format_from_contract(const ImageContract &contract)
{
  const bool half = contract.precision == Precision::Float16;
  const bool single = contract.precision == Precision::Float32;
  if (!half && !single) {
    return GpuFormat::Invalid;
  }
  switch (contract.channels) {
    case Channels::R:
      return half ? GpuFormat::R16F : GpuFormat::R32F;
    case Channels::RG:
      return half ? GpuFormat::RG16F : GpuFormat::RG32F;
    case Channels::RGB:
      return half ? GpuFormat::RGB16F : GpuFormat::RGB32F;
    case Channels::RGBA:
      return half ? GpuFormat::RGBA16F : GpuFormat::RGBA32F;
  }
  return GpuFormat::Invalid;
}

bool gpu_format_is_valid(const GpuFormat format)
{
  return gpu_format_bytes_per_pixel(format) > 0;
}

const char *gpu_format_tag(const GpuFormat format)
{
  switch (format) {
    case GpuFormat::R16F:
      return "R16F";
    case GpuFormat::RG16F:
      return "RG16F";
    case GpuFormat::RGB16F:
      return "RGB16F";
    case GpuFormat::RGBA16F:
      return "RGBA16F";
    case GpuFormat::R32F:
      return "R32F";
    case GpuFormat::RG32F:
      return "RG32F";
    case GpuFormat::RGB32F:
      return "RGB32F";
    case GpuFormat::RGBA32F:
      return "RGBA32F";
    case GpuFormat::Invalid:
      return "Invalid";
  }
  return "Invalid";
}

const char *gpu_format_blender_name(const GpuFormat format)
{
  switch (format) {
    case GpuFormat::R16F:
      return "SFLOAT_16";
    case GpuFormat::RG16F:
      return "SFLOAT_16_16";
    case GpuFormat::RGB16F:
      return "SFLOAT_16_16_16";
    case GpuFormat::RGBA16F:
      return "SFLOAT_16_16_16_16";
    case GpuFormat::R32F:
      return "SFLOAT_32";
    case GpuFormat::RG32F:
      return "SFLOAT_32_32";
    case GpuFormat::RGB32F:
      return "SFLOAT_32_32_32";
    case GpuFormat::RGBA32F:
      return "SFLOAT_32_32_32_32";
    case GpuFormat::Invalid:
      return "Invalid";
  }
  return "Invalid";
}

int gpu_format_channel_count(const GpuFormat format)
{
  switch (format) {
    case GpuFormat::R16F:
    case GpuFormat::R32F:
      return 1;
    case GpuFormat::RG16F:
    case GpuFormat::RG32F:
      return 2;
    case GpuFormat::RGB16F:
    case GpuFormat::RGB32F:
      return 3;
    case GpuFormat::RGBA16F:
    case GpuFormat::RGBA32F:
      return 4;
    case GpuFormat::Invalid:
      return 0;
  }
  return 0;
}

int gpu_format_bytes_per_pixel(const GpuFormat format)
{
  const int channels = gpu_format_channel_count(format);
  if (channels == 0) {
    return 0;
  }
  const int component_bytes = (format == GpuFormat::R16F || format == GpuFormat::RG16F ||
                               format == GpuFormat::RGB16F || format == GpuFormat::RGBA16F) ?
                                  2 :
                                  4;
  return channels * component_bytes;
}

bool image_storage_extent(const ImageContract &contract,
                          TextureExtent *r_extent,
                          std::string *r_error)
{
  if (r_extent != nullptr) {
    *r_extent = TextureExtent{};
  }
  std::string error;
  if (!tex_gpu_graph::validate_contract(contract, &error)) {
    if (r_error != nullptr) {
      *r_error = error;
    }
    return false;
  }
  const int halo = contract.halo == tex_gpu_graph::RADIUS_UNBOUNDED ? 0 : contract.halo;
  const int64_t width = int64_t(contract.width) + 2 * int64_t(halo);
  const int64_t height = int64_t(contract.height) + 2 * int64_t(halo);
  if (width <= 0 || height <= 0 || width > int64_t(std::numeric_limits<int>::max()) ||
      height > int64_t(std::numeric_limits<int>::max()))
  {
    if (r_error != nullptr) {
      *r_error = "storage extent with halo exceeds the integer range";
    }
    return false;
  }
  if (r_extent != nullptr) {
    r_extent->width = static_cast<int>(width);
    r_extent->height = static_cast<int>(height);
  }
  return true;
}

bool texture_size_bytes(const GpuFormat format,
                        const int width,
                        const int height,
                        size_t *r_bytes,
                        std::string *r_error)
{
  if (r_bytes != nullptr) {
    *r_bytes = 0;
  }
  const int bytes_per_pixel = gpu_format_bytes_per_pixel(format);
  if (bytes_per_pixel <= 0) {
    if (r_error != nullptr) {
      *r_error = "invalid texture format";
    }
    return false;
  }
  if (width <= 0 || height <= 0) {
    if (r_error != nullptr) {
      *r_error = "texture width and height must be positive";
    }
    return false;
  }
  const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  const uint64_t w = static_cast<uint64_t>(width);
  const uint64_t h = static_cast<uint64_t>(height);
  if (w > max_size / h) {
    if (r_error != nullptr) {
      *r_error = "texture byte size overflows size_t";
    }
    return false;
  }
  const uint64_t pixels = w * h;
  if (pixels > max_size / static_cast<uint64_t>(bytes_per_pixel)) {
    if (r_error != nullptr) {
      *r_error = "texture byte size overflows size_t";
    }
    return false;
  }
  if (r_bytes != nullptr) {
    *r_bytes = static_cast<size_t>(pixels * static_cast<uint64_t>(bytes_per_pixel));
  }
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name TexturePool
 * \{ */

TexturePool::TexturePool(TextureAllocator &allocator, PoolConfig config)
    : allocator_(allocator), config_(config)
{
  if (config_.max_texture_extent <= 0) {
    config_.max_texture_extent = 0;
  }
  stats_.budget_bytes = config_.budget_bytes;
}

TexturePool::~TexturePool()
{
  for (const CachedEntry &entry : cached_) {
    allocator_.destroy_texture(entry.backend_handle);
  }
  cached_.clear();
  for (const LiveEntry &entry : live_) {
    allocator_.destroy_texture(entry.backend_handle);
  }
  live_.clear();
}

void TexturePool::update_peaks()
{
  if (stats_.live_bytes > stats_.peak_live_bytes) {
    stats_.peak_live_bytes = stats_.live_bytes;
  }
  const size_t resident = stats_.live_bytes + stats_.cached_bytes;
  if (resident > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = resident;
  }
}

bool TexturePool::evict_one_cache_entry()
{
  if (cached_.empty()) {
    return false;
  }
  size_t victim = 0;
  for (size_t i = 1; i < cached_.size(); i++) {
    if (cached_[i].last_used < cached_[victim].last_used) {
      victim = i;
    }
  }
  const CachedEntry entry = cached_[victim];
  allocator_.destroy_texture(entry.backend_handle);
  stats_.cached_bytes -= entry.bytes;
  stats_.cached_textures--;
  stats_.cache_evictions++;
  cached_.erase(cached_.begin() + static_cast<std::ptrdiff_t>(victim));
  return true;
}

bool TexturePool::acquire(const GpuFormat format,
                          const int width,
                          const int height,
                          const char *debug_name,
                          AcquiredTexture *r_texture,
                          PoolStatus *r_status)
{
  status_ok(r_status);
  if (r_texture != nullptr) {
    *r_texture = AcquiredTexture{};
  }
  if (r_texture == nullptr) {
    status_error(r_status, PoolError::InvalidExtent, "acquire requires a result texture");
    return false;
  }
  if (!gpu_format_is_valid(format)) {
    status_error(r_status, PoolError::InvalidFormat, "invalid texture format");
    return false;
  }
  if (width <= 0 || height <= 0) {
    status_error(r_status, PoolError::InvalidExtent, "texture width and height must be positive");
    return false;
  }
  if (width > config_.max_texture_extent || height > config_.max_texture_extent) {
    status_error(r_status,
                 PoolError::InvalidExtent,
                 "texture extent " + std::to_string(width) + "x" + std::to_string(height) +
                     " exceeds max_texture_extent " + std::to_string(config_.max_texture_extent));
    return false;
  }
  size_t bytes = 0;
  std::string size_error;
  if (!texture_size_bytes(format, width, height, &bytes, &size_error)) {
    status_error(r_status, PoolError::InvalidExtent, size_error);
    return false;
  }
  if (bytes > config_.budget_bytes || stats_.live_bytes > config_.budget_bytes - bytes) {
    stats_.budget_rejections++;
    status_error(r_status,
                 PoolError::BudgetExceeded,
                 "texture needs " + std::to_string(bytes) + " bytes, live " +
                     std::to_string(stats_.live_bytes) + " of budget " +
                     std::to_string(config_.budget_bytes));
    return false;
  }

  /* Reuse an exact-match cached texture if one is available. */
  for (size_t i = 0; i < cached_.size(); i++) {
    const CachedEntry &entry = cached_[i];
    if (entry.format != format || entry.width != width || entry.height != height) {
      continue;
    }
    const CachedEntry reused = entry;
    cached_.erase(cached_.begin() + static_cast<std::ptrdiff_t>(i));
    stats_.cached_bytes -= reused.bytes;
    stats_.cached_textures--;
    stats_.cache_reuses++;

    LiveEntry live;
    live.id = next_id_++;
    live.backend_handle = reused.backend_handle;
    live.format = format;
    live.width = width;
    live.height = height;
    live.bytes = reused.bytes;
    live_.push_back(live);
    stats_.live_bytes += live.bytes;
    stats_.live_textures++;
    update_peaks();

    r_texture->id = live.id;
    r_texture->backend_handle = live.backend_handle;
    r_texture->format = format;
    r_texture->width = width;
    r_texture->height = height;
    r_texture->bytes = live.bytes;
    r_texture->from_cache = true;
    return true;
  }

  /* Evict cached textures in LRU order until the new texture fits. */
  while (!cached_.empty()) {
    const size_t resident = stats_.live_bytes + stats_.cached_bytes;
    if (bytes <= config_.budget_bytes - resident) {
      break;
    }
    evict_one_cache_entry();
  }

  void *handle = nullptr;
  std::string alloc_error;
  stats_.allocation_calls++;
  const bool created = allocator_.create_texture(format,
                                                 width,
                                                 height,
                                                 debug_name != nullptr ? debug_name : "",
                                                 &handle,
                                                 &alloc_error);
  if (!created || handle == nullptr) {
    stats_.allocation_failures++;
    std::string message = "backend texture allocation failed";
    if (!alloc_error.empty()) {
      message += ": " + alloc_error;
    }
    else if (created) {
      message += ": allocator returned a null handle";
    }
    status_error(r_status, PoolError::AllocationFailed, std::move(message));
    return false;
  }

  LiveEntry live;
  live.id = next_id_++;
  live.backend_handle = handle;
  live.format = format;
  live.width = width;
  live.height = height;
  live.bytes = bytes;
  live_.push_back(live);
  stats_.live_bytes += bytes;
  stats_.live_textures++;
  update_peaks();

  r_texture->id = live.id;
  r_texture->backend_handle = handle;
  r_texture->format = format;
  r_texture->width = width;
  r_texture->height = height;
  r_texture->bytes = bytes;
  r_texture->from_cache = false;
  return true;
}

bool TexturePool::release(const TextureId id, PoolStatus *r_status)
{
  status_ok(r_status);
  for (size_t i = 0; i < live_.size(); i++) {
    if (live_[i].id != id) {
      continue;
    }
    const LiveEntry entry = live_[i];
    live_.erase(live_.begin() + static_cast<std::ptrdiff_t>(i));
    stats_.live_bytes -= entry.bytes;
    stats_.live_textures--;
    stats_.releases++;

    CachedEntry cached;
    cached.backend_handle = entry.backend_handle;
    cached.format = entry.format;
    cached.width = entry.width;
    cached.height = entry.height;
    cached.bytes = entry.bytes;
    cached.last_used = ++tick_;
    cached_.push_back(cached);
    stats_.cached_bytes += cached.bytes;
    stats_.cached_textures++;
    return true;
  }
  status_error(r_status,
               PoolError::InvalidLease,
               "texture id " + std::to_string(id) + " is not live");
  return false;
}

size_t TexturePool::evict_cached(const size_t target_resident_bytes)
{
  size_t evicted = 0;
  while (!cached_.empty() &&
         stats_.live_bytes + stats_.cached_bytes > target_resident_bytes)
  {
    if (!evict_one_cache_entry()) {
      break;
    }
    evicted++;
  }
  return evicted;
}

size_t TexturePool::trim_cache()
{
  return evict_cached(stats_.live_bytes);
}

bool TexturePool::has_live(const TextureId id) const
{
  for (const LiveEntry &entry : live_) {
    if (entry.id == id) {
      return true;
    }
  }
  return false;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name PlanTextureAllocator
 * \{ */

PlanTextureAllocator::PlanTextureAllocator() = default;

PlanTextureAllocator::~PlanTextureAllocator()
{
  reset_state();
}

void PlanTextureAllocator::reset_state()
{
  if (initialized_ && pool_ != nullptr) {
    for (AcquiredTexture &texture : textures_) {
      if (texture.valid()) {
        pool_->release(texture.id, nullptr);
        texture = AcquiredTexture{};
      }
    }
  }
  plan_ = Plan{};
  pool_ = nullptr;
  initialized_ = false;
  aborted_ = false;
  current_pass_ = -1;
  completed_passes_ = 0;
  live_images_ = 0;
  remaining_inputs_.clear();
  target_refs_.clear();
  textures_.clear();
  target_released_.clear();
}

void PlanTextureAllocator::abort_internal()
{
  if (pool_ != nullptr) {
    for (AcquiredTexture &texture : textures_) {
      if (texture.valid()) {
        pool_->release(texture.id, nullptr);
        texture = AcquiredTexture{};
      }
    }
  }
  else {
    for (AcquiredTexture &texture : textures_) {
      texture = AcquiredTexture{};
    }
  }
  live_images_ = 0;
  current_pass_ = -1;
  if (initialized_) {
    aborted_ = true;
  }
}

void PlanTextureAllocator::abort()
{
  if (!initialized_) {
    return;
  }
  abort_internal();
}

bool PlanTextureAllocator::init(const Plan &plan, TexturePool &pool, PoolStatus *r_status)
{
  status_ok(r_status);
  reset_state();

  if (!plan.ok) {
    status_error(r_status, PoolError::InvalidPlan, "plan is not ok (plan_passes failed)");
    return false;
  }
  if (plan.passes.empty()) {
    status_error(r_status, PoolError::InvalidPlan, "plan has no passes");
    return false;
  }
  if (plan.images.empty()) {
    status_error(r_status, PoolError::InvalidPlan, "plan has no images");
    return false;
  }
  if (plan.targets.empty()) {
    status_error(r_status, PoolError::InvalidPlan, "plan has no targets");
    return false;
  }

  const int image_count = static_cast<int>(plan.images.size());
  const int pass_count = static_cast<int>(plan.passes.size());
  const int target_count = static_cast<int>(plan.targets.size());

  /* Validate image contracts, formats and physical extents. */
  for (int i = 0; i < image_count; i++) {
    const ImageHandle &handle = plan.images[i];
    if (handle.id != i) {
      status_error(r_status,
                   PoolError::InvalidPlan,
                   "image " + std::to_string(i) + " has mismatched id " +
                       std::to_string(handle.id));
      return false;
    }
    std::string contract_error;
    if (!tex_gpu_graph::validate_contract(handle.contract, &contract_error)) {
      status_error(r_status,
                   PoolError::InvalidContract,
                   "image " + std::to_string(i) + " contract: " + contract_error);
      return false;
    }
    if (!gpu_format_is_valid(gpu_format_from_contract(handle.contract))) {
      status_error(r_status,
                   PoolError::InvalidContract,
                   "image " + std::to_string(i) + " has an unsupported format");
      return false;
    }
    TextureExtent extent;
    std::string extent_error;
    if (!image_storage_extent(handle.contract, &extent, &extent_error)) {
      status_error(r_status,
                   PoolError::InvalidExtent,
                   "image " + std::to_string(i) + ": " + extent_error);
      return false;
    }
    if (extent.width > pool.config().max_texture_extent ||
        extent.height > pool.config().max_texture_extent)
    {
      status_error(r_status,
                   PoolError::InvalidExtent,
                   "image " + std::to_string(i) + " storage extent " +
                       std::to_string(extent.width) + "x" + std::to_string(extent.height) +
                       " exceeds max_texture_extent " +
                       std::to_string(pool.config().max_texture_extent));
      return false;
    }
  }

  /* Every image must be an output of exactly the pass recorded as its producer. */
  std::vector<int> owner(static_cast<size_t>(image_count), -1);
  for (int p = 0; p < pass_count; p++) {
    for (const int image : plan.passes[static_cast<size_t>(p)].outputs) {
      if (image < 0 || image >= image_count) {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "pass " + std::to_string(p) + " output " + std::to_string(image) +
                         " is out of range");
        return false;
      }
      if (owner[static_cast<size_t>(image)] != -1) {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "image " + std::to_string(image) + " is written by more than one pass");
        return false;
      }
      owner[static_cast<size_t>(image)] = p;
      if (plan.images[static_cast<size_t>(image)].producer_pass != p) {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "image " + std::to_string(image) + " producer_pass " +
                         std::to_string(plan.images[static_cast<size_t>(image)].producer_pass) +
                         " does not match writing pass " + std::to_string(p));
        return false;
      }
      if (plan.images[static_cast<size_t>(image)].producer_pass < 0 ||
          plan.images[static_cast<size_t>(image)].producer_pass >= pass_count)
      {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "image " + std::to_string(image) + " has an invalid producer_pass");
        return false;
      }
    }
  }
  for (int i = 0; i < image_count; i++) {
    if (owner[static_cast<size_t>(i)] == -1) {
      status_error(r_status,
                   PoolError::InvalidPlan,
                   "image " + std::to_string(i) + " has no producing pass output");
      return false;
    }
  }

  std::vector<int> remaining(static_cast<size_t>(image_count), 0);
  for (int p = 0; p < pass_count; p++) {
    for (const PassInput &input : plan.passes[static_cast<size_t>(p)].inputs) {
      if (input.image < 0 || input.image >= image_count) {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "pass " + std::to_string(p) + " input " + std::to_string(input.image) +
                         " is out of range");
        return false;
      }
      if (owner[static_cast<size_t>(input.image)] < 0 ||
          owner[static_cast<size_t>(input.image)] >= p)
      {
        status_error(r_status,
                     PoolError::InvalidPlan,
                     "pass " + std::to_string(p) + " consumes image " +
                         std::to_string(input.image) + " before it is produced");
        return false;
      }
      remaining[static_cast<size_t>(input.image)]++;
    }
  }

  std::vector<int> target_refs(static_cast<size_t>(image_count), 0);
  for (int t = 0; t < target_count; t++) {
    const int image = plan.targets[static_cast<size_t>(t)];
    if (image < 0 || image >= image_count) {
      status_error(r_status,
                   PoolError::InvalidPlan,
                   "target " + std::to_string(t) + " references image " +
                       std::to_string(image) + " out of range");
      return false;
    }
    target_refs[static_cast<size_t>(image)]++;
  }

  plan_ = plan;
  pool_ = &pool;
  remaining_inputs_ = std::move(remaining);
  target_refs_ = std::move(target_refs);
  textures_.assign(static_cast<size_t>(image_count), AcquiredTexture{});
  target_released_.assign(static_cast<size_t>(target_count), false);
  initialized_ = true;
  aborted_ = false;
  current_pass_ = -1;
  completed_passes_ = 0;
  live_images_ = 0;
  return true;
}

bool PlanTextureAllocator::begin_pass(const int pass_index, PoolStatus *r_status)
{
  status_ok(r_status);
  if (!initialized_) {
    status_error(r_status, PoolError::InvalidPassOrder, "allocator is not initialized");
    return false;
  }
  if (aborted_) {
    status_error(r_status, PoolError::FailedState, "allocator is aborted");
    return false;
  }
  if (current_pass_ != -1) {
    status_error(r_status,
                 PoolError::InvalidPassOrder,
                 "pass " + std::to_string(current_pass_) + " is still active");
    return false;
  }
  if (pass_index != completed_passes_ || pass_index < 0 || pass_index >= pass_count()) {
    status_error(r_status,
                 PoolError::InvalidPassOrder,
                 "begin_pass(" + std::to_string(pass_index) + ") expected pass " +
                     std::to_string(completed_passes_));
    return false;
  }

  const Pass &pass = plan_.passes[static_cast<size_t>(pass_index)];
  for (const int image : pass.outputs) {
    if (textures_[static_cast<size_t>(image)].valid()) {
      status_error(r_status,
                   PoolError::InvalidPlan,
                   "image " + std::to_string(image) + " is already live");
      abort_internal();
      return false;
    }
    const ImageContract &contract = plan_.images[static_cast<size_t>(image)].contract;
    TextureExtent extent;
    std::string extent_error;
    if (!image_storage_extent(contract, &extent, &extent_error)) {
      abort_internal();
      status_error(r_status,
                   PoolError::InvalidExtent,
                   "pass " + std::to_string(pass_index) + " image " + std::to_string(image) +
                       ": " + extent_error);
      return false;
    }
    const GpuFormat format = gpu_format_from_contract(contract);
    const std::string debug_name = "tex_gpu_image_" + std::to_string(image);
    AcquiredTexture acquired;
    PoolStatus acquire_status;
    if (!pool_->acquire(format,
                        extent.width,
                        extent.height,
                        debug_name.c_str(),
                        &acquired,
                        &acquire_status))
    {
      const std::string message = "pass " + std::to_string(pass_index) + " image " +
                                  std::to_string(image) + ": " + acquire_status.message;
      const PoolError code = acquire_status.code;
      abort_internal();
      status_error(r_status, code, message + " (plan aborted)");
      return false;
    }
    textures_[static_cast<size_t>(image)] = acquired;
    live_images_++;
  }
  current_pass_ = pass_index;
  return true;
}

bool PlanTextureAllocator::release_image(const int image_id, PoolStatus *r_status)
{
  AcquiredTexture &texture = textures_[static_cast<size_t>(image_id)];
  if (!texture.valid()) {
    return true;
  }
  const TextureId id = texture.id;
  if (pool_ == nullptr || !pool_->release(id, r_status)) {
    texture = AcquiredTexture{};
    if (live_images_ > 0) {
      live_images_--;
    }
    return false;
  }
  texture = AcquiredTexture{};
  if (live_images_ > 0) {
    live_images_--;
  }
  return true;
}

bool PlanTextureAllocator::end_pass(const int pass_index, PoolStatus *r_status)
{
  status_ok(r_status);
  if (!initialized_) {
    status_error(r_status, PoolError::InvalidPassOrder, "allocator is not initialized");
    return false;
  }
  if (aborted_) {
    status_error(r_status, PoolError::FailedState, "allocator is aborted");
    return false;
  }
  if (current_pass_ != pass_index || pass_index < 0 || pass_index >= pass_count()) {
    status_error(r_status,
                 PoolError::InvalidPassOrder,
                 "end_pass(" + std::to_string(pass_index) + ") does not match active pass " +
                     std::to_string(current_pass_));
    return false;
  }

  const Pass &pass = plan_.passes[static_cast<size_t>(pass_index)];
  for (const PassInput &input : pass.inputs) {
    int &remaining = remaining_inputs_[static_cast<size_t>(input.image)];
    if (remaining <= 0) {
      const std::string message = "pass " + std::to_string(pass_index) + " consumes image " +
                                  std::to_string(input.image) +
                                  " more times than planned";
      abort_internal();
      status_error(r_status, PoolError::InvalidPlan, message + " (plan aborted)");
      return false;
    }
    remaining--;
    if (remaining == 0 && target_refs_[static_cast<size_t>(input.image)] == 0) {
      PoolStatus release_status;
      if (!release_image(input.image, &release_status)) {
        const std::string message =
            "pass " + std::to_string(pass_index) + " releasing image " +
            std::to_string(input.image) + ": " + release_status.message;
        const PoolError code = release_status.code;
        abort_internal();
        status_error(r_status, code, message + " (plan aborted)");
        return false;
      }
    }
  }

  for (const int image : pass.outputs) {
    if (remaining_inputs_[static_cast<size_t>(image)] == 0 &&
        target_refs_[static_cast<size_t>(image)] == 0)
    {
      PoolStatus release_status;
      if (!release_image(image, &release_status)) {
        const std::string message = "pass " + std::to_string(pass_index) + " releasing image " +
                                    std::to_string(image) + ": " + release_status.message;
        const PoolError code = release_status.code;
        abort_internal();
        status_error(r_status, code, message + " (plan aborted)");
        return false;
      }
    }
  }

  current_pass_ = -1;
  completed_passes_++;
  return true;
}

bool PlanTextureAllocator::finished() const
{
  return initialized_ && !aborted_ && current_pass_ == -1 &&
         completed_passes_ == pass_count();
}

bool PlanTextureAllocator::target_released(const int output_index) const
{
  if (!initialized_ || output_index < 0 ||
      output_index >= static_cast<int>(target_released_.size()))
  {
    return false;
  }
  return target_released_[static_cast<size_t>(output_index)];
}

const AcquiredTexture *PlanTextureAllocator::image_texture(const int image_id) const
{
  if (!initialized_ || image_id < 0 || image_id >= static_cast<int>(textures_.size())) {
    return nullptr;
  }
  const AcquiredTexture &texture = textures_[static_cast<size_t>(image_id)];
  return texture.valid() ? &texture : nullptr;
}

const AcquiredTexture *PlanTextureAllocator::target_texture(const int output_index) const
{
  if (!initialized_ || output_index < 0 ||
      output_index >= static_cast<int>(plan_.targets.size()) ||
      target_released(output_index))
  {
    return nullptr;
  }
  return image_texture(plan_.targets[static_cast<size_t>(output_index)]);
}

bool PlanTextureAllocator::release_target(const int output_index, PoolStatus *r_status)
{
  status_ok(r_status);
  if (!initialized_) {
    status_error(r_status, PoolError::InvalidTarget, "allocator is not initialized");
    return false;
  }
  if (aborted_) {
    status_error(r_status, PoolError::FailedState, "allocator is aborted");
    return false;
  }
  if (current_pass_ != -1) {
    status_error(r_status,
                 PoolError::InvalidPassOrder,
                 "cannot release a target during active pass " +
                     std::to_string(current_pass_));
    return false;
  }
  if (output_index < 0 || output_index >= target_count()) {
    status_error(r_status,
                 PoolError::InvalidTarget,
                 "target output " + std::to_string(output_index) + " is out of range");
    return false;
  }
  if (target_released_[static_cast<size_t>(output_index)]) {
    status_error(r_status,
                 PoolError::AlreadyReleased,
                 "target output " + std::to_string(output_index) + " was already released");
    return false;
  }
  target_released_[static_cast<size_t>(output_index)] = true;
  const int image = plan_.targets[static_cast<size_t>(output_index)];
  int &refs = target_refs_[static_cast<size_t>(image)];
  if (refs > 0) {
    refs--;
  }
  if (refs == 0 && remaining_inputs_[static_cast<size_t>(image)] == 0) {
    PoolStatus release_status;
    if (!release_image(image, &release_status)) {
      status_error(r_status,
                   release_status.code,
                   "releasing target output " + std::to_string(output_index) + ": " +
                       release_status.message);
      return false;
    }
  }
  return true;
}

bool PlanTextureAllocator::detach_target(const int output_index,
                                         AcquiredTexture *r_texture,
                                         PoolStatus *r_status)
{
  if (r_texture != nullptr) {
    *r_texture = AcquiredTexture{};
  }
  status_ok(r_status);
  if (!initialized_) {
    status_error(r_status, PoolError::InvalidTarget, "allocator is not initialized");
    return false;
  }
  if (aborted_) {
    status_error(r_status, PoolError::FailedState, "allocator is aborted");
    return false;
  }
  if (current_pass_ != -1) {
    status_error(r_status,
                 PoolError::InvalidPassOrder,
                 "cannot detach a target during active pass " +
                     std::to_string(current_pass_));
    return false;
  }
  if (output_index < 0 || output_index >= target_count()) {
    status_error(r_status,
                 PoolError::InvalidTarget,
                 "target output " + std::to_string(output_index) + " is out of range");
    return false;
  }
  if (target_released_[static_cast<size_t>(output_index)]) {
    status_error(r_status,
                 PoolError::AlreadyReleased,
                 "target output " + std::to_string(output_index) + " was already released");
    return false;
  }
  target_released_[static_cast<size_t>(output_index)] = true;
  const int image = plan_.targets[static_cast<size_t>(output_index)];
  int &refs = target_refs_[static_cast<size_t>(image)];
  if (refs > 0) {
    refs--;
  }
  if (refs == 0 && remaining_inputs_[static_cast<size_t>(image)] == 0) {
    AcquiredTexture &slot = textures_[static_cast<size_t>(image)];
    if (slot.valid()) {
      if (r_texture != nullptr) {
        *r_texture = slot;
      }
      else if (pool_ != nullptr) {
        pool_->release(slot.id, nullptr);
      }
      slot = AcquiredTexture{};
      if (live_images_ > 0) {
        live_images_--;
      }
    }
  }
  return true;
}

int PlanTextureAllocator::release_all_targets()
{
  if (!initialized_ || aborted_ || current_pass_ != -1) {
    return 0;
  }
  int released = 0;
  for (int output_index = 0; output_index < target_count(); output_index++) {
    if (target_released_[static_cast<size_t>(output_index)]) {
      continue;
    }
    PoolStatus status;
    if (release_target(output_index, &status)) {
      released++;
    }
  }
  return released;
}

/** \} */

}  // namespace blender::tex_gpu_pool
