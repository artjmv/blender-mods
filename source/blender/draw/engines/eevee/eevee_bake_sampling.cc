/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "eevee_bake_sampling.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "BLI_index_range.hh"
#include "BLI_utildefines.hh"

#include "DNA_scene_types.h"

namespace blender::eevee {

BakeSamplingClass bake_sampling_class(eEEVEEBakeType type)
{
  switch (type) {
    case EEVEE_BAKE_AO:
    case EEVEE_BAKE_CURVATURE:
    case EEVEE_BAKE_THICKNESS:
      return BakeSamplingClass::Geometry;
    case EEVEE_BAKE_SHADOW:
    case EEVEE_BAKE_DIFFUSE:
    case EEVEE_BAKE_GLOSSY:
    case EEVEE_BAKE_TRANSMISSION:
    case EEVEE_BAKE_COMBINED:
      return BakeSamplingClass::Lighting;
    case EEVEE_BAKE_NORMAL:
    case EEVEE_BAKE_POSITION:
    case EEVEE_BAKE_UV:
    case EEVEE_BAKE_ROUGHNESS:
    case EEVEE_BAKE_EMIT:
    case EEVEE_BAKE_ENVIRONMENT:
    case EEVEE_BAKE_ALPHA:
      return BakeSamplingClass::Data;
  }
  return BakeSamplingClass::Data;
}

bool bake_sampling_uses_ray_samples(eEEVEEBakeType type)
{
  return bake_sampling_class(type) != BakeSamplingClass::Data;
}

BakeSamplingConfig bake_sampling_config_get(const SceneEEVEE &eevee,
                                            eEEVEEBakeType type,
                                            const int fixed_samples,
                                            const int aa)
{
  BakeSamplingConfig cfg;
  cfg.cls = bake_sampling_class(type);
  cfg.aa = std::clamp(aa, 1, 8);
  cfg.fixed_samples = std::max(fixed_samples, 1);

  const int index = int(type);
  if (index < 0 || index >= EEVEE_BAKE_SAMPLING_SLOTS) {
    return cfg;
  }
  const BakeSamplingSettings &stored = eevee.bake_sampling[index];
  const bool uses_rays = bake_sampling_uses_ray_samples(type);
  cfg.seed = std::max(stored.seed, 0);
  cfg.adaptive = uses_rays && stored.use_adaptive != 0;
  /* Data passes never evaluate rays: avoid adding convergence controls without effect. */
  cfg.adaptive_aa = stored.use_adaptive_aa != 0;
  cfg.batch = std::clamp(stored.sample_batch, 1, 64);
  cfg.threshold = std::max(stored.noise_threshold, 1e-6f);
  cfg.progressive = stored.sequence == EEVEE_BAKE_SEQUENCE_PROGRESSIVE || cfg.adaptive;

  if (uses_rays) {
    const int limit = cfg.cls == BakeSamplingClass::Geometry ? 1024 : 8192;
    cfg.min_samples = std::clamp(stored.min_samples, 1, limit);
    cfg.max_samples = std::clamp(stored.max_samples, 1, limit);
    if (cfg.max_samples < cfg.min_samples) {
      cfg.max_samples = cfg.min_samples;
    }
    /* Adaptive sampling needs at least two samples to estimate a variance. */
    cfg.min_samples = std::max(cfg.min_samples, 2);
    cfg.max_samples = std::max(cfg.max_samples, cfg.min_samples);
  }
  else {
    cfg.min_samples = 1;
    cfg.max_samples = 1;
  }
  return cfg;
}

void BakeSamplingStats::print(const char *pass_name) const
{
  const double avg = receivers > 0 ? double(rays_executed) / double(receivers) : 0.0;
  const double avoided = rays_requested > 0 ?
                             100.0 * (1.0 - double(rays_executed) / double(rays_requested)) :
                             0.0;
  const double converged = receivers > 0 ?
                               100.0 * double(receivers_converged) / double(receivers) :
                               0.0;
  printf("Bake sampling pass=%s texels=%lld receivers=%lld rays_requested=%lld "
         "rays_executed=%lld avg=%.2f avoided=%.1f%% converged=%.1f%% at_max=%lld "
         "scale_skipped=%lld setup_ms=%.2f eval_ms=%.2f resolve_ms=%.2f\n",
         pass_name,
         static_cast<long long>(texels),
         static_cast<long long>(receivers),
         static_cast<long long>(rays_requested),
         static_cast<long long>(rays_executed),
         avg,
         avoided,
         converged,
         static_cast<long long>(receivers_max),
         static_cast<long long>(scale_probes_skipped),
         time_setup * 1e3,
         time_eval * 1e3,
         time_resolve * 1e3);
}

void bake_sampling_stats_add_counts(BakeSamplingStats &stats,
                                    const int64_t *counts,
                                    const uint8_t *converged,
                                    const int64_t num_receivers,
                                    const int max_samples)
{
  for (const int64_t i : IndexRange(num_receivers)) {
    const int64_t count = counts[i];
    stats.receivers++;
    stats.rays_executed += count;
    stats.rays_requested += max_samples;
    if (converged[i]) {
      stats.receivers_converged++;
    }
    else {
      stats.receivers_max++;
    }
  }
}

}  // namespace blender::eevee
