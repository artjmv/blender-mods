/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Unified sampling configuration shared by the native EEVEE bake passes.
 *
 * The module resolves the per-pass DNA settings into the values consumed by the host and
 * classifies the passes to know which sampling controls have a real effect:
 * - Geometry: Ambient Occlusion, Curvature, Thickness. Integrate spatial queries over
 *   directions or rays and support adaptive sampling.
 * - Lighting: Shadow, Diffuse, Glossy, Transmission, Combined. Evaluate the EEVEE lighting
 *   closures; their own estimators are kept.
 * - Data: Normal, Position, UV, Roughness, Emission, Alpha and Environment. Only spatial
 *   anti-aliasing applies.
 */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_sys_types.hh"

#include "DNA_scene_types.h"

namespace blender::eevee {

/** R2 (Kronecker) low-discrepancy sequence constants, mirrored by the BSL shaders. */
static constexpr float BAKE_R2_ALPHA_X = 0.7548776662466927f;
static constexpr float BAKE_R2_ALPHA_Y = 0.5698402909980532f;

enum class BakeSamplingClass {
  Geometry,
  Lighting,
  Data,
};

/** Class of a bake pass according to the information it produces. */
BakeSamplingClass bake_sampling_class(eEEVEEBakeType type);
/** Whether the pass integrates directions or rays and can use min/max/threshold/batch. */
bool bake_sampling_uses_ray_samples(eEEVEEBakeType type);

struct BakeSamplingConfig {
  BakeSamplingClass cls = BakeSamplingClass::Data;
  /** Adaptive sampling requested and supported by the pass. */
  bool adaptive = false;
  /** Adaptive anti-aliasing requested and supported by the pass. */
  bool adaptive_aa = false;
  /** Progressive sample sequence requested or required by adaptive sampling. */
  bool progressive = false;
  int min_samples = 1;
  int max_samples = 1;
  int batch = 8;
  float threshold = 0.005f;
  uint32_t seed = 0;
  /** Effective per-axis supersampling factor. */
  int aa = 1;
  /** Fixed sample budget of the pass (`bake_*_samples`), used without adaptive sampling. */
  int fixed_samples = 1;
};

/** Resolve the stored sampling settings of \a type into effective values. */
BakeSamplingConfig bake_sampling_config_get(const SceneEEVEE &eevee,
                                            eEEVEEBakeType type,
                                            int fixed_samples,
                                            int aa);

/** Diagnostic counters collected by an adaptive bake run. */
struct BakeSamplingStats {
  int64_t texels = 0;
  int64_t receivers = 0;
  int64_t rays_executed = 0;
  int64_t rays_requested = 0;
  int64_t receivers_converged = 0;
  int64_t receivers_max = 0;
  int64_t scale_probes_skipped = 0;
  double time_setup = 0.0;
  double time_eval = 0.0;
  double time_resolve = 0.0;

  void print(const char *pass_name) const;
};

/** Accumulate one pass worth of per-receiver final sample counts. */
void bake_sampling_stats_add_counts(BakeSamplingStats &stats,
                                    const int64_t *counts,
                                    const uint8_t *converged,
                                    const int64_t num_receivers,
                                    const int max_samples);

}  // namespace blender::eevee
