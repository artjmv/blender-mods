/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 *
 * Modern procedural texture nodes for the Texture Node Editor.
 *
 * These nodes reuse the Shader Editor node storage, socket declarations, UI buttons and CPU
 * multi-function implementations. The CPU evaluator bridges the legacy bNodeStack evaluation into
 * the shared multi-function, so there is a single source of truth for the math and future shader
 * procedural nodes only need a small registration entry here.
 */

#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>

#include "DNA_node_types.h"
#include "DNA_texture_types.h"

#include "BLI_color_types.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string.hh"

#include "FN_multi_function.hh"
#include "FN_multi_function_context.hh"
#include "FN_multi_function_params.hh"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"

#include "NOD_multi_function.hh"
#include "RNA_access.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

/* Filled at node registration from the matching Shader Editor node types. */
static bke::NodeMultiFunctionBuildFunction g_modern_build_fn[TEX_NODE_MODERN_MAX] = {};
static void (*g_modern_draw_buttons[TEX_NODE_MODERN_MAX])(ui::Layout &, bContext *, PointerRNA *) = {};

static bool tex_node_is_modern(const bNode *node)
{
  return node->type_legacy >= TEX_NODE_MODERN_FIRST && node->type_legacy < TEX_NODE_MODERN_MAX;
}

/** Procedural texture nodes accept implicit procedural coordinates on an unlinked Vector. */
static bool modern_uses_implicit_coords(const bNode *node)
{
  return node->type_legacy >= TEX_NODE_MODERN_NOISE &&
         node->type_legacy <= TEX_NODE_MODERN_CHECKER;
}

static size_t modern_storage_size(const int legacy)
{
  switch (legacy) {
    case TEX_NODE_MODERN_NOISE:
      return sizeof(NodeTexNoise);
    case TEX_NODE_MODERN_VORONOI:
      return sizeof(NodeTexVoronoi);
    case TEX_NODE_MODERN_GABOR:
      return sizeof(NodeTexGabor);
    case TEX_NODE_MODERN_WHITE_NOISE:
      return 0;
    case TEX_NODE_MODERN_WAVE:
      return sizeof(NodeTexWave);
    case TEX_NODE_MODERN_GRADIENT:
      return sizeof(NodeTexGradient);
    case TEX_NODE_MODERN_MAGIC:
      return sizeof(NodeTexMagic);
    case TEX_NODE_MODERN_BRICK:
      return sizeof(NodeTexBrick);
    case TEX_NODE_MODERN_CHECKER:
      return sizeof(NodeTexChecker);
    default:
      return 0;
  }
}

static uint64_t modern_config_hash(const bNode *node)
{
  uint64_t hash = 0xcbf29ce484222325ULL;
  auto mix_byte = [&](const uint8_t b) {
    hash ^= b;
    hash *= 0x100000001b3ULL;
  };
  auto mix_value = [&](const void *data, const size_t size) {
    const uint8_t *bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; i++) {
      mix_byte(bytes[i]);
    }
  };
  mix_value(&node->type_legacy, sizeof(node->type_legacy));
  mix_value(&node->custom1, sizeof(node->custom1));
  mix_value(&node->custom2, sizeof(node->custom2));
  if (node->storage != nullptr) {
    mix_value(node->storage, modern_storage_size(node->type_legacy));
  }
  return hash;
}

struct ModernMFCacheEntry {
  bke::NodeMultiFunctionBuildFunction build_fn = nullptr;
  uint64_t config_hash = 0;
  std::shared_ptr<mf::MultiFunction> owned_fn;
  const mf::MultiFunction *fn = nullptr;
};

static thread_local std::unordered_map<const bNode *, ModernMFCacheEntry> g_modern_mf_cache;

static const mf::MultiFunction *modern_get_mf(const bNode *node, bke::NodeMultiFunctionBuildFunction build_fn)
{
  if (build_fn == nullptr) {
    return nullptr;
  }
  const uint64_t hash = modern_config_hash(node);
  ModernMFCacheEntry &entry = g_modern_mf_cache[node];
  if (entry.fn == nullptr || entry.build_fn != build_fn || entry.config_hash != hash) {
    static bNodeTree dummy_tree{};
    nodes::NodeMultiFunctionBuilder builder(*node, dummy_tree);
    build_fn(builder);
    std::shared_ptr<mf::MultiFunction> owned = builder.owned_function();
    const mf::MultiFunction *raw = owned ? owned.get() : builder.raw_function();
    entry.owned_fn = std::move(owned);
    entry.fn = raw;
    entry.build_fn = build_fn;
    entry.config_hash = hash;
  }
  return entry.fn;
}

static int modern_socket_type_for_cpp(const CPPType &type)
{
  if (type == CPPType::get<float>()) {
    return SOCK_FLOAT;
  }
  if (type == CPPType::get<float3>()) {
    return SOCK_VECTOR;
  }
  if (type == CPPType::get<ColorGeometry4f>()) {
    return SOCK_RGBA;
  }
  return 0;
}

static int modern_find_socket_by_param(const Span<const bNodeSocket *> sockets,
                                       const char *name,
                                       const int sock_type)
{
  int fallback = -1;
  int i = 0;
  const size_t name_len = strlen(name);
  for (const bNodeSocket *sock : sockets) {
    const bool exact = STREQ(sock->identifier, name);
    const bool prefixed = !exact && strncmp(sock->identifier, name, name_len) == 0 &&
                          sock->identifier[name_len] == ' ';
    if ((exact || prefixed) && int(sock->type) == sock_type) {
      if (!(sock->flag & SOCK_UNAVAIL)) {
        return i;
      }
      if (fallback < 0) {
        fallback = i;
      }
    }
    i++;
  }
  return fallback;
}

static void modern_eval_output_index(float *out,
                                     TexParams *params,
                                     bNode *node,
                                     bNodeStack **in,
                                     const short thread,
                                     const int out_index,
                                     const float *override_vector = nullptr)
{
  float co_fallback[4] = {params->co[0], params->co[1], params->co[2], 1.0f};
  (void)co_fallback;
  const bke::NodeMultiFunctionBuildFunction build_fn = g_modern_build_fn[node->type_legacy];
  const mf::MultiFunction *fn = modern_get_mf(node, build_fn);
  if (fn == nullptr) {
    zero_v4(out);
    return;
  }

  const int out_count = node->outputs.count();
  if (out_index < 0 || out_index >= out_count) {
    zero_v4(out);
    return;
  }

  /* Collect sockets without allocating (usually <= 10 sockets). */
  Vector<const bNodeSocket *> in_socks;
  Vector<const bNodeSocket *> out_socks;
  in_socks.reserve(node->inputs.count());
  out_socks.reserve(out_count);
  for (const bNodeSocket &sock : node->inputs) {
    in_socks.append(&sock);
  }
  for (const bNodeSocket &sock : node->outputs) {
    out_socks.append(&sock);
  }

  const mf::Signature &sig = fn->signature();
  const IndexMask mask(1);
  mf::ParamsBuilder builder(*fn, &mask);

  /* Fixed-size storage keeps all input buffers alive until after the call. */
  float f_in[32] = {};
  float3 v_in[16] = {};
  ColorGeometry4f c_in[16] = {};
  int f_in_count = 0, v_in_count = 0, c_in_count = 0;

  float f_out[32] = {};
  float3 v_out[16] = {};
  ColorGeometry4f c_out[16] = {};
  int f_out_count = 0, v_out_count = 0, c_out_count = 0;

  enum class OutKind { None, Float, Vector, Color };
  struct OutInfo {
    OutKind kind = OutKind::None;
    int index = 0;
    int socket_index = -1;
  };
  OutInfo out_info[32];
  int n_out_params = 0;

  bool in_used[128] = {};
  bool out_used[64] = {};
  for (int i = 0; i < in_socks.size() && i < 128; i++) {
    in_used[i] = false;
  }
  for (int i = 0; i < out_socks.size() && i < 64; i++) {
    out_used[i] = false;
  }

  for (const mf::Signature::ParamInfo &param : sig.params) {
    const int sock_type = modern_socket_type_for_cpp(param.type.data_type().single_type());
    if (param.type.category() == mf::ParamCategory::SingleInput) {
      int sock_index = modern_find_socket_by_param(in_socks, param.name, sock_type);
      /* Generic math functions have unnamed parameters; match them positionally to the
       * available sockets of the same type. */
      const bool unnamed = param.name == nullptr || param.name[0] == '\0';
      if (sock_index >= 0 && sock_index < 128 && in_used[sock_index]) {
        sock_index = -1;
      }
      if (unnamed || sock_index < 0) {
        sock_index = -1;
        int i = 0;
        for (const bNodeSocket *s : in_socks) {
          if (i >= 128) {
            break;
          }
          if (!in_used[i] && int(s->type) == sock_type && !(s->flag & SOCK_UNAVAIL)) {
            sock_index = i;
            break;
          }
          i++;
        }
      }
      if (sock_index >= 0 && sock_index < 128) {
        in_used[sock_index] = true;
      }
      float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (sock_index >= 0 && sock_index < node->inputs.count()) {
        bNodeStack *stack = in[sock_index];
        const bNodeSocket *sock = in_socks[sock_index];
        const bNodeLink *link = sock != nullptr ? sock->link : nullptr;
        const bool linked = link != nullptr && !(link->flag & NODE_LINK_MUTED) &&
                            (link->flag & NODE_LINK_VALID);
        /* Vector input: periodic evaluation override, or implicit procedural coordinates. */
        if (modern_uses_implicit_coords(node) && sock_type == SOCK_VECTOR &&
            STREQ(param.name, "Vector") && override_vector != nullptr)
        {
          vals[0] = override_vector[0];
          vals[1] = override_vector[1];
          vals[2] = override_vector[2];
          vals[3] = 1.0f;
        }
        else if (modern_uses_implicit_coords(node) && !linked && sock_type == SOCK_VECTOR &&
                 STREQ(param.name, "Vector"))
        {
          vals[0] = params->co[0];
          vals[1] = params->co[1];
          vals[2] = params->co[2];
          vals[3] = 1.0f;
        }
        else if (stack != nullptr) {
          float src[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          short source_type = sock != nullptr ? short(sock->type) : short(SOCK_FLOAT);
          if (linked) {
            /* Linked stacks may have no settled `sockettype`; read raw values through the legacy
             * delegate and use the actual source socket type for conversions. */
            const bool encoded_vector = stack != nullptr && stack->sockettype == SOCK_VECTOR;
            tex_input_rgba(src, stack, params, thread);
            if (encoded_vector) {
              /* `tex_input_rgba` encodes linked Vector outputs as RGBA (v * 0.5 + 0.5). Undo it
               * so the conversions below and the GPU shader path see the raw vector; Vector ->
               * RGBA is still encoded once by the `source_type == SOCK_VECTOR` branch. */
              for (int k = 0; k < 3; k++) {
                src[k] = (src[k] - 0.5f) * 2.0f;
              }
            }
            if (link->fromsock != nullptr) {
              source_type = short(link->fromsock->type);
            }
            if (ELEM(source_type, SOCK_INT, SOCK_BOOLEAN)) {
              /* Integer and boolean sockets carry a scalar value. */
              source_type = short(SOCK_FLOAT);
            }
          }
          else {
            for (int k = 0; k < 4; k++) {
              src[k] = stack->vec[k];
            }
          }
          if (sock_type == SOCK_FLOAT) {
            vals[0] = vals[1] = vals[2] = (source_type == SOCK_RGBA) ?
                                           (src[0] + src[1] + src[2]) / 3.0f :
                                           src[0];
            vals[3] = 1.0f;
          }
          else if (sock_type == SOCK_VECTOR) {
            if (source_type == SOCK_FLOAT) {
              vals[0] = vals[1] = vals[2] = src[0];
            }
            else {
              vals[0] = src[0];
              vals[1] = src[1];
              vals[2] = src[2];
            }
            vals[3] = 1.0f;
          }
          else {
            if (source_type == SOCK_FLOAT) {
              vals[0] = vals[1] = vals[2] = src[0];
              vals[3] = 1.0f;
            }
            else if (source_type == SOCK_VECTOR) {
              vals[0] = src[0] * 0.5f + 0.5f;
              vals[1] = src[1] * 0.5f + 0.5f;
              vals[2] = src[2] * 0.5f + 0.5f;
              vals[3] = 1.0f;
            }
            else {
              copy_v4_v4(vals, src);
            }
          }
        }
        (void)sock;
      }
      if (sock_type == SOCK_FLOAT) {
        f_in[f_in_count] = vals[0];
        builder.add_readonly_single_input(&f_in[f_in_count], StringRef(param.name));
        f_in_count++;
      }
      else if (sock_type == SOCK_VECTOR) {
        v_in[v_in_count] = float3(vals[0], vals[1], vals[2]);
        builder.add_readonly_single_input(&v_in[v_in_count], StringRef(param.name));
        v_in_count++;
      }
      else if (sock_type == SOCK_RGBA) {
        c_in[c_in_count] = ColorGeometry4f(vals[0], vals[1], vals[2], vals[3]);
        builder.add_readonly_single_input(&c_in[c_in_count], StringRef(param.name));
        c_in_count++;
      }
    }
    else if (param.type.category() == mf::ParamCategory::SingleOutput) {
      int sock_index = modern_find_socket_by_param(out_socks, param.name, sock_type);
      const bool unnamed = param.name == nullptr || param.name[0] == '\0';
      if (sock_index >= 0 && sock_index < 64 && out_used[sock_index]) {
        sock_index = -1;
      }
      if (unnamed || sock_index < 0) {
        sock_index = -1;
        int i = 0;
        for (const bNodeSocket *s : out_socks) {
          if (i >= 64) {
            break;
          }
          if (!out_used[i] && int(s->type) == sock_type && !(s->flag & SOCK_UNAVAIL)) {
            sock_index = i;
            break;
          }
          i++;
        }
      }
      if (sock_index >= 0 && sock_index < 64) {
        out_used[sock_index] = true;
      }
      OutInfo &info = out_info[n_out_params++];
      info.socket_index = sock_index;
      if (sock_type == SOCK_FLOAT) {
        info.kind = OutKind::Float;
        info.index = f_out_count;
        builder.add_uninitialized_single_output(&f_out[f_out_count], StringRef(param.name));
        f_out_count++;
      }
      else if (sock_type == SOCK_VECTOR) {
        info.kind = OutKind::Vector;
        info.index = v_out_count;
        builder.add_uninitialized_single_output(&v_out[v_out_count], StringRef(param.name));
        v_out_count++;
      }
      else if (sock_type == SOCK_RGBA) {
        info.kind = OutKind::Color;
        info.index = c_out_count;
        builder.add_uninitialized_single_output(&c_out[c_out_count], StringRef(param.name));
        c_out_count++;
      }
      else {
        info.kind = OutKind::None;
        builder.add_ignored_single_output(StringRef(param.name));
      }
    }
  }

  mf::ContextBuilder context;
  fn->call(mask, builder, context);

  for (int i = 0; i < n_out_params; i++) {
    const OutInfo &info = out_info[i];
    if (info.socket_index != out_index) {
      continue;
    }
    switch (info.kind) {
      case OutKind::Float: {
        const float v = f_out[info.index];
        out[0] = v;
        out[1] = v;
        out[2] = v;
        out[3] = 1.0f;
        break;
      }
      case OutKind::Vector: {
        const float3 &v = v_out[info.index];
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = 1.0f;
        break;
      }
      case OutKind::Color: {
        const ColorGeometry4f &c = c_out[info.index];
        out[0] = c.r;
        out[1] = c.g;
        out[2] = c.b;
        out[3] = c.a;
        break;
      }
      case OutKind::None:
        zero_v4(out);
        break;
    }
    return;
  }
  zero_v4(out);
}

template<int OutIndex> static void modern_valuefn(float *out,
                                                  TexParams *p,
                                                  bNode *node,
                                                  bNodeStack **in,
                                                  short thread)
{
  /* Modern multi-functions read Tileable flags from the shared node storage and evaluate a
   * single native periodic instance; coordinates are passed through unchanged. */
  modern_eval_output_index(out, p, node, in, thread, OutIndex);
}

static void modern_exec(void *data,
                        int /*thread*/,
                        bNode *node,
                        bNodeExecData *execdata,
                        bNodeStack **in,
                        bNodeStack **out)
{
  if (!tex_node_is_modern(node)) {
    return;
  }
  TexCallData *cdata = static_cast<TexCallData *>(data);
  const int out_count = node->outputs.count();
  TexFn fns[5] = {&modern_valuefn<0>,
                  &modern_valuefn<1>,
                  &modern_valuefn<2>,
                  &modern_valuefn<3>,
                  &modern_valuefn<4>};
  for (int i = 0; i < out_count && i < 5; i++) {
    if (out[i] != nullptr) {
      tex_output(node, execdata, in, out[i], fns[i], cdata);
    }
  }
}

static void modern_draw_buttons(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNode *node = static_cast<bNode *>(ptr->data);
  const int legacy = node->type_legacy;
  if (legacy >= 0 && legacy < TEX_NODE_MODERN_MAX &&
      g_modern_draw_buttons[legacy] != nullptr)
  {
    g_modern_draw_buttons[legacy](layout, C, ptr);
  }
  if (!modern_uses_implicit_coords(node)) {
    return;
  }
  ui::Layout &col = layout.column(false);
  col.prop(ptr, "tileable", ui::ITEM_R_SPLIT_EMPTY_NAME, IFACE_("Tileable"), ICON_NONE);
  if (RNA_boolean_get(ptr, "tileable")) {
    ui::Layout &row = col.row(false);
    row.prop(ptr, "tile_x", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("X"), ICON_NONE);
    row.prop(ptr, "tile_y", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("Y"), ICON_NONE);
    row.prop(ptr, "tile_z", ui::ITEM_R_SPLIT_EMPTY_NAME | ui::ITEM_R_EXPAND, IFACE_("Z"), ICON_NONE);
  }
}

template<typename StorageT>
static void register_modern_node(bke::bNodeType &ntype,
                                 const char *idname,
                                 const char *shader_idname,
                                 const char *storage_name,
                                 const char *ui_name,
                                 const int legacy_type)
{
  const bke::bNodeType *sh = bke::node_type_find(UString(shader_idname));
  BLI_assert(sh != nullptr);
  BLI_assert(sh->declare != nullptr);
  BLI_assert(sh->build_multi_function != nullptr);

  tex_node_type_base(&ntype, UString(idname), legacy_type);
  ntype.ui_name = ui_name;
  ntype.enum_name_legacy = nullptr;
  ntype.nclass = sh->nclass;
  ntype.declare = sh->declare;
  ntype.draw_buttons = modern_draw_buttons;
  ntype.initfunc = sh->initfunc;
  ntype.build_multi_function = sh->build_multi_function;
  ntype.default_width = sh->default_width;
  ntype.updatefunc = sh->updatefunc;
  ntype.labelfunc = sh->labelfunc;
  ntype.exec_fn = modern_exec;
  bke::node_type_storage(ntype,
                         storage_name,
                         node_free_standard_storage<StorageT>,
                         node_copy_standard_storage<StorageT>);
  g_modern_build_fn[legacy_type] = sh->build_multi_function;
  g_modern_draw_buttons[legacy_type] = sh->draw_buttons;
  bke::node_register_type(ntype);
}


void register_node_type_tex_modern_noise()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexNoise>(ntype,
                                     "TextureNodeNoise",
                                     "ShaderNodeTexNoise",
                                     "NodeTexNoise",
                                     "Noise Texture",
                                     TEX_NODE_MODERN_NOISE);
}

void register_node_type_tex_modern_voronoi()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexVoronoi>(ntype,
                                       "TextureNodeVoronoi",
                                       "ShaderNodeTexVoronoi",
                                       "NodeTexVoronoi",
                                       "Voronoi Texture",
                                       TEX_NODE_MODERN_VORONOI);
}

void register_node_type_tex_modern_gabor()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexGabor>(ntype,
                                     "TextureNodeGabor",
                                     "ShaderNodeTexGabor",
                                     "NodeTexGabor",
                                     "Gabor Texture",
                                     TEX_NODE_MODERN_GABOR);
}

/* White Noise stores no DNA storage: dimensions live in `node.custom1`, so register manually. */
void register_node_type_tex_modern_white_noise()
{
  static bke::bNodeType ntype;
  const bke::bNodeType *sh = bke::node_type_find("ShaderNodeTexWhiteNoise"_ustr);
  BLI_assert(sh != nullptr);
  tex_node_type_base(&ntype, "TextureNodeWhiteNoise"_ustr, TEX_NODE_MODERN_WHITE_NOISE);
  ntype.ui_name = "White Noise Texture";
  ntype.nclass = sh->nclass;
  ntype.declare = sh->declare;
  ntype.draw_buttons = modern_draw_buttons;
  ntype.initfunc = sh->initfunc;
  ntype.build_multi_function = sh->build_multi_function;
  ntype.default_width = sh->default_width;
  ntype.updatefunc = sh->updatefunc;
  ntype.labelfunc = sh->labelfunc;
  ntype.exec_fn = modern_exec;
  g_modern_build_fn[TEX_NODE_MODERN_WHITE_NOISE] = sh->build_multi_function;
  bke::node_register_type(ntype);
}

void register_node_type_tex_modern_wave()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexWave>(ntype,
                                    "TextureNodeWave",
                                    "ShaderNodeTexWave",
                                    "NodeTexWave",
                                    "Wave Texture",
                                    TEX_NODE_MODERN_WAVE);
}

void register_node_type_tex_modern_gradient()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexGradient>(ntype,
                                        "TextureNodeGradient",
                                        "ShaderNodeTexGradient",
                                        "NodeTexGradient",
                                        "Gradient Texture",
                                        TEX_NODE_MODERN_GRADIENT);
}

void register_node_type_tex_modern_magic()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexMagic>(ntype,
                                     "TextureNodeMagic",
                                     "ShaderNodeTexMagic",
                                     "NodeTexMagic",
                                     "Magic Texture",
                                     TEX_NODE_MODERN_MAGIC);
}

void register_node_type_tex_modern_brick()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexBrick>(ntype,
                                     "TextureNodeBrick",
                                     "ShaderNodeTexBrick",
                                     "NodeTexBrick",
                                     "Brick Texture",
                                     TEX_NODE_MODERN_BRICK);
}

void register_node_type_tex_modern_checker()
{
  static bke::bNodeType ntype;
  register_modern_node<NodeTexChecker>(ntype,
                                       "TextureNodeCheckerModern",
                                       "ShaderNodeTexChecker",
                                       "NodeTexChecker",
                                       "Checker Texture",
                                       TEX_NODE_MODERN_CHECKER);
}

/* Vector Math shares the Shader Editor node declaration, operation RNA and multi-function.
 * It uses no storage; the selected operation lives in node.custom1. */
void register_node_type_tex_modern_vector_math()
{
  static bke::bNodeType ntype;
  const bke::bNodeType *sh = bke::node_type_find("ShaderNodeVectorMath"_ustr);
  BLI_assert(sh != nullptr);
  tex_node_type_base(&ntype, "TextureNodeVectorMath"_ustr, TEX_NODE_MODERN_VECTORMATH);
  ntype.ui_name = "Vector Math";
  ntype.nclass = sh->nclass;
  ntype.declare = sh->declare;
  ntype.draw_buttons = modern_draw_buttons;
  ntype.updatefunc = sh->updatefunc;
  ntype.labelfunc = sh->labelfunc;
  ntype.build_multi_function = sh->build_multi_function;
  ntype.default_width = sh->default_width;
  ntype.exec_fn = modern_exec;
  g_modern_build_fn[TEX_NODE_MODERN_VECTORMATH] = sh->build_multi_function;
  g_modern_draw_buttons[TEX_NODE_MODERN_VECTORMATH] = sh->draw_buttons;
  bke::node_register_type(ntype);
}

}  // namespace blender
