/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Intermediate texture contract and pass planner for the native GPU Texture evaluator.
 *
 * The planner (task GPU01) separates a procedural node graph into passes that operate on
 * intermediate images:
 *
 * - Pointwise subgraphs depend only on the value at the same coordinate. Chains of pointwise
 *   nodes are fused into a single pass; nothing is materialized between them.
 * - Neighborhood operations depend on a pixel radius around the coordinate. Their inputs are
 *   always read from a materialized intermediate image, with a halo of `radius` pixels.
 * - Global operations depend on statistics of the whole image. Their inputs are read whole.
 *
 * Every image handle carries an explicit #ImageContract (domain, dimensions, precision,
 * channels, alpha convention and color space), so GPU02 (allocation), GPU03 (cache key),
 * GPU04 (sampling/borders) and GPU05 (dispatch) share one definition of what an intermediate
 * texture is. The planner itself allocates nothing and does not touch the GPU.
 *
 * This file has no Blender dependencies on purpose: it is plain C++17 so the planning logic
 * can be compiled and tested outside the Blender build. The classification of `TEX_NODE_*` ids lives in the
 * matching `.cc`.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace blender::tex_gpu_graph {

/* -------------------------------------------------------------------- */
/** \name Image contract
 * \{ */

/** Pixel precision of an intermediate texture. Matches the materialization targets of GPU02. */
enum class Precision : uint8_t {
  Float32,
  Float16,
};

/** Channels stored by an intermediate texture. The value is the channel count. */
enum class Channels : uint8_t {
  R = 1,
  RG = 2,
  RGB = 3,
  RGBA = 4,
};

/** Alpha convention. Only meaningful when the layout has an alpha channel. */
enum class AlphaMode : uint8_t {
  /** RGB is not multiplied by alpha (what the current compute evaluator writes). */
  Straight,
  Premultiplied,
};

/** Encoding of the stored values. */
enum class ColorSpace : uint8_t {
  Linear,
  /** sRGB transfer function already applied to the stored values. */
  sRGB,
};

/** How the coordinates of a stored image are addressed. */
enum class DomainKind : uint8_t {
  /** Implicit procedural coordinates spanning [x_min, x_max] x [y_min, y_max] at z, with
   * pixel centers at u = (x + 0.5) / width (same convention as the compute evaluator). */
  Texture2D,
  /** Explicit coordinate space supplied by node sockets (for example UV [0, 1]). */
  Image2D,
};

/** Coordinate domain of an image. Mirrors the `TexEvalOptions` domain fields. */
struct Domain {
  DomainKind kind = DomainKind::Texture2D;
  float x_min = -1.0f;
  float x_max = 1.0f;
  float y_min = -1.0f;
  float y_max = 1.0f;
  /** Z of the implicit procedural coordinate slice. */
  float z = 0.0f;

  bool operator==(const Domain &other) const;
  bool operator!=(const Domain &other) const
  {
    return !(*this == other);
  }
};

/**
 * Complete interface of one stored texture (final target or intermediate).
 *
 * `halo` is the number of extra pixels stored beyond the nominal domain on each side. It is
 * `0` for final targets and for pointwise intermediates; neighborhood consumers request
 * `radius` (or `RADIUS_UNBOUNDED` when the dependency radius is data dependent).
 */
struct ImageContract {
  Domain domain;
  int width = 512;
  int height = 512;
  Precision precision = Precision::Float32;
  Channels channels = Channels::RGBA;
  AlphaMode alpha = AlphaMode::Straight;
  ColorSpace color_space = ColorSpace::Linear;
  int halo = 0;

  bool operator==(const ImageContract &other) const;
  bool operator!=(const ImageContract &other) const
  {
    return !(*this == other);
  }
};

int channel_count(Channels channels);
bool contract_has_alpha(const ImageContract &contract);
bool domain_is_finite(const Domain &domain);

/** Short format tag, e.g. `RGBA32F`, `RGB16F`, `R32F`. */
std::string format_name(const ImageContract &contract);
/** One-line human readable description used by diagnostics and tests. */
std::string contract_to_string(const ImageContract &contract);

/** Returns false and fills \a r_error when the contract is not usable. */
bool validate_contract(const ImageContract &contract, std::string *r_error);

/**
 * Contract of the value flowing between nodes (#derive_intermediate_contract): same domain,
 * dimensions, precision and channel layout as the final target; always scene-linear with
 * straight alpha and no halo. Target encoding (sRGB, premultiply) and halo are added to
 * image handles, never to the value contract of a node. When a target asks for a contract
 * that differs from the value contract, the target gets its own image handle written by the
 * same pass, so other consumers keep reading the linear straight value.
 */
ImageContract derive_intermediate_contract(const ImageContract &target);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node classification
 * \{ */

/** Neighbor radius dependencies. */
constexpr int RADIUS_NONE = 0;
/** Data dependent radius: any pixel of the input can contribute (warp, distance transform). */
constexpr int RADIUS_UNBOUNDED = -1;

enum class OpClass : uint8_t {
  /** Use #classify_node(type_id) (input descriptor sentinel only). */
  Auto,
  /** Value depends only on the same coordinate and on parameters. */
  Pointwise,
  /** Value depends on pixels within a bounded or unbounded radius. */
  Neighborhood,
  /** Value depends on statistics of the whole image. */
  Global,
  /** No classification: the planner rejects the graph with #ProblemKind::UnknownNodeClass. */
  Unknown,
};

const char *op_class_name(OpClass cls);

/** Classification of one node type. */
struct OpClassInfo {
  OpClass cls = OpClass::Auto;
  /** Pixel radius for #OpClass::Neighborhood (RADIUS_NONE / RADIUS_UNBOUNDED). */
  int radius = RADIUS_NONE;
  /** The node re-evaluates its input sockets at transformed coordinates (Scale, Rotate,
   * Translate, Mapping, Vector Rotate, At). The edge into the node is then a Remapped read
   * when the producer is materialized. */
  bool remaps_input_coords = false;
  /** The node reads the implicit procedural coordinate (procedurals, Coordinates, image
   * lookup). Informational: passes and plans report whether coordinates are needed. */
  bool uses_implicit_coords = false;
};

/**
 * Classification for a `TEX_NODE_*` type id. Unrecognized ids (including the target nodes
 * Output / Viewer / Image Output, which must not be part of the planned node list) return
 * #OpClass::Unknown.
 */
OpClassInfo classify_node(int type_id);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Graph description
 * \{ */

/** One node of the graph. Indices into this list are the node ids used by the plan. */
struct NodeDesc {
  /** Unique key (the `bNode` identifier converted by the integration layer). */
  std::string key;
  /** `TEX_NODE_*` type id, used when `class_override.cls` is #OpClass::Auto. */
  int type_id = 0;
  /** Classification override: node types without a `TEX_NODE_*` id yet (future generators,
   * filters and masks) register their class here. */
  OpClassInfo class_override;
};

/** Directed value link `from_node.from_socket -> to_node.to_socket`. */
struct Link {
  int from_node = -1;
  int from_socket = 0;
  int to_node = -1;
  int to_socket = 0;
};

/** One requested final output (Output, Viewer or Image Output branch). */
struct OutputRequest {
  int node = -1;
  int socket = 0;
  ImageContract contract;
};

struct PlanRequest {
  std::vector<NodeDesc> nodes;
  std::vector<Link> links;
  std::vector<OutputRequest> outputs;
  /** Tileable graphs read out-of-domain neighbors with repetition instead of zero padding. */
  bool tileable = false;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Plan result
 * \{ */

/** How a pass consumes a materialized image. */
enum class InputRead : uint8_t {
  /** Same pixel / same coordinates (no interpolation needed). */
  Aligned,
  /** Coordinates transformed by a node with `remaps_input_coords`. */
  Remapped,
  /** Window of `radius` pixels around the coordinate (neighborhood op input). */
  Halo,
  /** The whole image (global op input). */
  Whole,
};

/** Interpolation of a sampled read. Mirrors `compositor::Interpolation`. */
enum class Interpolation : uint8_t {
  Nearest,
  Bilinear,
  Bicubic,
};

/** Out-of-domain extension of a sampled read. Mirrors `compositor::Extension`
 * (`Clip` is zero padding, which is the compositor default per `COM_domain.hh`). */
enum class Extension : uint8_t {
  Clip,
  Extend,
  Repeat,
};

const char *input_read_name(InputRead read);
const char *interpolation_name(Interpolation interpolation);
const char *extension_name(Extension extension);

struct PassInput {
  /** Index into #Plan::images. */
  int image = -1;
  InputRead read = InputRead::Aligned;
  Interpolation interpolation = Interpolation::Bilinear;
  Extension extension_x = Extension::Clip;
  Extension extension_y = Extension::Clip;
  /** Edge that produced this input (node indices into the request, debug / diagnostics). */
  int from_node = -1;
  int to_node = -1;
  int to_socket = 0;

  bool operator==(const PassInput &other) const;
};

/** One dispatch unit. */
struct Pass {
  /** Never Auto or Unknown. Pointwise passes contain the fused pointwise nodes in evaluation
   * order; Neighborhood and Global passes contain exactly one node. */
  OpClass kind = OpClass::Pointwise;
  /** Node indices in evaluation order (producers before consumers). */
  std::vector<int> nodes;
  /** Materialized images consumed by this pass, deduplicated. */
  std::vector<PassInput> inputs;
  /** Image handles (#Plan::images) written by this pass, in output socket order. */
  std::vector<int> outputs;
  /** Neighbor radius of a Neighborhood pass (RADIUS_UNBOUNDED when data dependent). */
  int radius = RADIUS_NONE;
  /** True when any fused node reads the implicit procedural coordinate. */
  bool uses_implicit_coords = false;
};

/** One stored texture of the plan: an intermediate shared between passes or a final target. */
struct ImageHandle {
  int id = -1;
  ImageContract contract;
  /** Pass writing this image (#Plan::passes). */
  int producer_pass = -1;
  /** Producer node and socket (indices into the request). */
  int node = -1;
  int socket = 0;
  /** Cross-pass edges consuming this image plus number of target requests referencing it. */
  int consumer_count = 0;
  /** Referenced by at least one #OutputRequest. */
  bool is_target = false;
};

enum class ProblemKind : uint8_t {
  None = 0,
  /** No output was requested. */
  EmptyRequest,
  /** Malformed graph: duplicate key, index out of range, negative socket. */
  InvalidInput,
  /** A requested target contract failed #validate_contract. */
  InvalidContract,
  /** A reachable node has no classification. */
  UnknownNodeClass,
  /** The requested subgraph contains a cycle. */
  Cycle,
  /** One value would need two different contracts (two incompatible targets share it). */
  ContractConflict,
};

const char *problem_kind_name(ProblemKind kind);

struct Problem {
  ProblemKind kind = ProblemKind::None;
  std::string message;
  /** Involved node indices. For #ProblemKind::Cycle the cycle path in link direction. */
  std::vector<int> nodes;
};

struct Plan {
  /** Copy of the request tileable flag (out-of-domain reads use Repeat when true). */
  bool tileable = false;
  /** Passes in execution order: every input image is produced by an earlier pass. */
  std::vector<Pass> passes;
  /** Materialized intermediates and targets. */
  std::vector<ImageHandle> images;
  /** Image handle per #PlanRequest::outputs entry, same order. */
  std::vector<int> targets;
  /** Pass index per request node, -1 when the node is not needed. */
  std::vector<int> node_pass;
  std::vector<Problem> problems;
  /** True when the graph was planned with no error problem. */
  bool ok = false;
};

/**
 * Plan the passes needed to produce `request.outputs`.
 *
 * Unreachable nodes are ignored. `plan.ok` is false and `plan.problems` is non-empty when the
 * graph cannot be planned; in that case `passes` is empty and nothing may be dispatched.
 */
Plan plan_passes(const PlanRequest &request);

/** Multi-line deterministic dump used by diagnostics and by the GPU01 tests. */
std::string plan_to_string(const Plan &plan);

/** \} */

}  // namespace blender::tex_gpu_graph
