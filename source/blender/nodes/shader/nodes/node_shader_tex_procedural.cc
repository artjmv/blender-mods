/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "node_shader_util.hh"
#include "node_util.hh"

#include "BKE_idtype.hh"
#include "BKE_image.hh"
#include "IMB_interp.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "DNA_node_types.h"
#include "DNA_texture_types.h"
#include "BKE_texture.h"
#include "NOD_multi_function.hh"
#include "RE_texture.h"
#include "NOD_texture.h"

#include "../../texture/node_texture_profiler.hh"

namespace blender {
namespace nodes::node_shader_tex_procedural_cc {

static const Tex *node_texture(const bNode *node)
{
  if (node == nullptr || node->id == nullptr || GS(node->id->name) != ID_TE) {
    return nullptr;
  }
  return reinterpret_cast<const Tex *>(node->id);
}

static const char *output_node_display_name(const bNode *output_node)
{
  if (output_node == nullptr) {
    return "<output>";
  }
  if (output_node->storage != nullptr) {
    const TexNodeOutput *storage = static_cast<const TexNodeOutput *>(output_node->storage);
    if (storage->name[0] != '\0') {
      return storage->name;
    }
  }
  return output_node->name;
}

static void declare_node(NodeDeclarationBuilder &b)
{
  const bNodeTree *tree = b.tree_or_null();
  const bNode *node = b.node_or_null();
  const Tex *texture = node_texture(node);
  if (texture != nullptr && texture->use_nodes && texture->nodetree != nullptr &&
      tex_eval_backend_setting() != TEX_EVAL_BACKEND_CPU)
  {
    /* Node declarations are built on the main thread. Initialize the GPU evaluation context
     * here so Geometry Nodes worker threads can materialize GPU-backed textures. */
    tex_gpu_is_available();
  }
  const Vector<TexPublishedSocket> published = tex_published_sockets_get(
      texture, node ? tex_consumer_output_id(*node) : 0);
  if (!published.is_empty() && published.first().output_node) {
    b.use_custom_socket_order();
    b.add_default_layout();
  }
  auto declare_outputs = [&]() {
    DeclarationListBuilder *group = &b;
    const bNode *current_output = nullptr;
    for (const TexPublishedSocket &socket : published) {
      if (socket.output_node && socket.output_node != current_output) {
        current_output = socket.output_node;
        group = &b.add_panel(UString(output_node_display_name(socket.output_node)),
                             socket.output_node->identifier)
                     .collapsible(false);
      }
      const UString name(socket.name);
      const UString id(socket.identifier);
      if (socket.alpha) {
        group->add_output<decl::Float>(name, id).min(0.0f).max(1.0f).short_label("Alpha"_ustr);
      }
      else if (socket.output_node) {
        group->add_output(eNodeSocketDatatype(socket.type), name, id)
            .short_label(socket.type == SOCK_VECTOR ? "Vector"_ustr :
                         socket.type == SOCK_FLOAT ? "Float"_ustr : "Color"_ustr);
      }
      else {
        group->add_output(eNodeSocketDatatype(socket.type), name, id);
      }
    }
  };
  if (!tree || tree->type != NTREE_SHADER) {
    b.is_function_node();
    b.add_input<decl::Vector>("Vector"_ustr).default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD);
    declare_outputs();
    return;
  }
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_input_type(NODE_DEFAULT_INPUT_UV)
      .hide_value();
  declare_outputs();
  if (!texture || !texture->use_nodes || !texture->nodetree) {
    return;
  }
  b.allow_any_socket_order();
  std::vector<std::string> input_names;
  input_names.push_back("Vector");
  auto unique_name = [](const std::string &base, std::vector<std::string> &used) {
    std::string candidate = base.empty() ? "Unnamed" : base;
    if (std::find(used.begin(), used.end(), candidate) == used.end()) {
      used.push_back(candidate);
      return candidate;
    }
    for (int suffix = 1; suffix < 10000; suffix++) {
      char tail[16];
      SNPRINTF(tail, ".%03d", suffix);
      candidate = base + tail;
      if (std::find(used.begin(), used.end(), candidate) == used.end()) {
        used.push_back(candidate);
        return candidate;
      }
    }
    return candidate;
  };
  int inputs = 1;
  for (const bNode &item : texture->nodetree->nodes) {
    if (!STREQ(item.idname, "TextureNodeParameter") || inputs >= MAX_SOCKET) {
      continue;
    }
    const UString id(std::to_string(item.identifier));
    const bool limited = item.custom3 < item.custom4;
    const float min = limited ? item.custom3 : -1.0e6f;
    const float max = limited ? item.custom4 : 1.0e6f;
    const bNodeSocket *socket = item.outputs.first();
    if (!socket || !socket->default_value) {
      continue;
    }
    const UString name(unique_name(item.label[0] ? item.label : item.name, input_names));
    if (socket->type == SOCK_FLOAT) {
      const float v = static_cast<const bNodeSocketValueFloat *>(socket->default_value)->value;
      b.add_input<decl::Float>(name, id).min(min).max(max).default_value(v);
    }
    else if (socket->type == SOCK_VECTOR) {
      const float *v = static_cast<const bNodeSocketValueVector *>(socket->default_value)->value;
      b.add_input<decl::Vector>(name, id).min(min).max(max).default_value(float3(v));
    }
    else {
      const float *v = static_cast<const bNodeSocketValueRGBA *>(socket->default_value)->value;
      b.add_input<decl::Color>(name, id).default_value({v[0],v[1],v[2],v[3]});
    }
    inputs++;
  }
}

class SampleTexture : public mf::MultiFunction {
  Tex *texture_;
  Vector<TexPublishedSocket> sockets_;
  mf::Signature signature_;

  struct SocketBuffer {
    const TexPublishedSocket *socket = nullptr;
    MutableSpan<ColorGeometry4f> color;
    MutableSpan<float> value;
    MutableSpan<float3> vector;
  };

 public:
  explicit SampleTexture(const bNode &node)
      : texture_(const_cast<Tex *>(node_texture(&node))),
        sockets_(tex_published_sockets_get(texture_, tex_consumer_output_id(node)))
  {
    mf::SignatureBuilder builder{"Texture", signature_};
    builder.single_input<float3>("Vector");
    for (const TexPublishedSocket &socket : sockets_) {
      if (socket.type == SOCK_VECTOR) {
        builder.single_output<float3>("", mf::ParamFlag::SupportsUnusedOutput);
      }
      else if (socket.type == SOCK_FLOAT) {
        builder.single_output<float>("", mf::ParamFlag::SupportsUnusedOutput);
      }
      else {
        builder.single_output<ColorGeometry4f>("", mf::ParamFlag::SupportsUnusedOutput);
      }
    }
    this->set_signature(&signature_);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    TexProfilerConsumerScope prof_consumer("Shader Texture (CPU)");
    const VArray<float3> &vectors = params.readonly_single_input<float3>(0, "");

    auto fetch_buffer = [&](const int param_index, const TexPublishedSocket &socket) {
      SocketBuffer buffer;
      buffer.socket = &socket;
      if (socket.type == SOCK_VECTOR) {
        buffer.vector = params.uninitialized_single_output_if_required<float3>(param_index, "");
      }
      else if (socket.type == SOCK_FLOAT) {
        buffer.value = params.uninitialized_single_output_if_required<float>(param_index, "");
      }
      else {
        buffer.color =
            params.uninitialized_single_output_if_required<ColorGeometry4f>(param_index, "");
      }
      return buffer;
    };

    size_t index = 0;
    while (index < static_cast<size_t>(sockets_.size())) {
      const TexPublishedSocket &first = sockets_[index];
      size_t end = index + 1;
      while (end < static_cast<size_t>(sockets_.size()) &&
             sockets_[end].output_node == first.output_node)
      {
        end++;
      }
      Vector<SocketBuffer> buffers(end - index);
      bool any_required = false;
      for (size_t i = index; i < end; i++) {
        buffers[i - index] = fetch_buffer(int(1 + i), sockets_[i]);
        if (!buffers[i - index].color.is_empty() || !buffers[i - index].value.is_empty() ||
            !buffers[i - index].vector.is_empty())
        {
          any_required = true;
        }
      }
      if (any_required) {
        if (first.output_node != nullptr) {
          this->sample_output_node(mask, vectors, *first.output_node, buffers);
        }
        else {
          this->sample_legacy(mask, vectors, buffers);
        }
      }
      index = end;
    }
  }

 private:
  void fill_fallback(const IndexMask &mask, const Span<SocketBuffer> buffers) const
  {
    mask.foreach_index([&](const int64_t i) {
      for (const SocketBuffer &buffer : buffers) {
        if (!buffer.color.is_empty()) {
          buffer.color[i] = ColorGeometry4f(1.0f, 0.0f, 1.0f, 1.0f);
        }
        if (!buffer.value.is_empty()) {
          buffer.value[i] = 1.0f;
        }
        if (!buffer.vector.is_empty()) {
          buffer.vector[i] = float3(1.0f, 0.0f, 1.0f);
        }
      }
    });
  }

  void sample_output_node(const IndexMask &mask,
                          const VArray<float3> &vectors,
                          const bNode &output_node,
                          const Span<SocketBuffer> buffers) const
  {
    TexTextureResult result;
    void *lock = nullptr;
    ImBuf *buffer = (texture_ != nullptr &&
                     tex_texture_result_get(*texture_,
                                            &output_node,
                                            1,
                                            0,
                                            0,
                                            0.0f,
                                            result))
                        ? BKE_image_acquire_ibuf(result.image, result.image_user, &lock)
                        : nullptr;
    if (buffer == nullptr) {
      const std::string failure = result.error[0] != '\0' ?
                                      result.error :
                                      "No supported output node in texture";
      fprintf(stderr,
              "[Texture CPU] %s output '%s': %s\n",
              texture_ != nullptr ? texture_->id.name + 2 : "<none>",
              output_node_display_name(&output_node),
              failure.c_str());
      this->fill_fallback(mask, buffers);
      return;
    }
    /* The materialized image is laid out over the procedural domain [-1, 1] in pixel space,
     * so consumers sample it directly with native UV coordinates. Float outputs read the
     * scalar from the first component, Vector outputs keep all XYZ components unchanged. */
    mask.foreach_index([&](const int64_t i) {
      const float3 uv = vectors[i];
      const float4 pixel = imbuf::interpolate_bilinear_fl(
          buffer, uv.x * buffer->x - 0.5f, uv.y * buffer->y - 0.5f);
      for (const SocketBuffer &target : buffers) {
        if (!target.color.is_empty()) {
          target.color[i] = ColorGeometry4f(pixel.x, pixel.y, pixel.z, pixel.w);
        }
        if (!target.value.is_empty()) {
          target.value[i] = target.socket->alpha ? pixel.w : pixel.x;
        }
        if (!target.vector.is_empty()) {
          target.vector[i] = float3(pixel.x, pixel.y, pixel.z);
        }
      }
    });
    BKE_image_release_ibuf(result.image, buffer, lock);
  }

  void sample_legacy(const IndexMask &mask,
                     const VArray<float3> &vectors,
                     const Span<SocketBuffer> buffers) const
  {
    if (texture_ != nullptr && texture_->use_nodes && texture_->nodetree != nullptr) {
      /* Node-tree textures never fall back to procedural legacy evaluation. */
      const char *failure = "No supported output node in texture";
      fprintf(stderr,
              "[Texture CPU] %s output '<output>': %s\n",
              texture_->id.name + 2,
              failure);
      this->fill_fallback(mask, buffers);
      return;
    }
    mask.foreach_index([&](const int64_t i) {
      TexResult sample{};
      if (texture_ != nullptr) {
        BKE_texture_get_value_ex(texture_, vectors[i], &sample, nullptr, false);
      }
      const float alpha = sample.talpha ? sample.trgba[3] : (texture_ ? 1.0f : 0.0f);
      for (const SocketBuffer &target : buffers) {
        if (!target.color.is_empty()) {
          target.color[i] = ColorGeometry4f(sample.trgba[0], sample.trgba[1], sample.trgba[2], alpha);
        }
        if (!target.value.is_empty()) {
          target.value[i] = target.socket->alpha ? alpha : sample.tin;
        }
        if (!target.vector.is_empty()) {
          target.vector[i] = float3(sample.trgba[0], sample.trgba[1], sample.trgba[2]);
        }
      }
    });
  }
};

static void set_gpu_fallback(GPUMaterial *mat, GPUNodeStack &target, const short socket_type)
{
  if (!target.hasoutput) {
    return;
  }
  if (socket_type == SOCK_FLOAT) {
    GPU_node_graph_link(
        GPU_material_node_graph(*mat), "set_value", {GPU_constant(1.0f)}, {&target.link});
  }
  else if (socket_type == SOCK_VECTOR) {
    GPU_node_graph_link(GPU_material_node_graph(*mat),
                        "set_rgb",
                        {GPU_constant(float3(1.0f, 0.0f, 1.0f))},
                        {&target.link});
  }
  else {
    GPU_node_graph_link(GPU_material_node_graph(*mat),
                        "set_rgba",
                        {GPU_constant(float4(1.0f, 0.0f, 1.0f, 1.0f))},
                        {&target.link});
  }
}

static int gpu(GPUMaterial *mat,
               bNode *node,
               bNodeExecData * /*execdata*/,
               GPUNodeStack *in,
               GPUNodeStack *out)
{
  TexProfilerConsumerScope prof_consumer("Shader Texture (EEVEE)");
  bool has_output = false;
  for (const bNodeSocket &socket : node->outputs) {
    if (out[socket.index()].hasoutput) {
      has_output = true;
      break;
    }
  }
  if (!has_output) {
    return true;
  }

  Tex *tex = reinterpret_cast<Tex *>(node->id);
  const Vector<TexPublishedSocket> published = tex_published_sockets_get(
      tex, tex_consumer_output_id(*node));

  struct GpuOutputSlot {
    const bNode *output_node = nullptr;
    bool ok = false;
    TexMaterializedOutput materialized;
  };
  Vector<GpuOutputSlot> slots;
  bool wrappers_added = false;
  bool logged_missing = false;

  static const char *kPublishedWrappers = R"GLSL(
void tex_mat_uv_f(sampler2D ima, vec3 uv, out float res) { res = texture(ima, uv.xy).x; }
void tex_mat_uv_a(sampler2D ima, vec3 uv, out float res) { res = texture(ima, uv.xy).a; }
void tex_mat_uv_v(sampler2D ima, vec3 uv, out vec3 res) { res = texture(ima, uv.xy).xyz; }
void tex_mat_uv_c(sampler2D ima, vec3 uv, out vec4 res) { res = texture(ima, uv.xy); }
)GLSL";

  for (const bNodeSocket &socket : node->outputs) {
    GPUNodeStack &target = out[socket.index()];
    if (!target.hasoutput) {
      continue;
    }
    const int socket_index = socket.index();
    const TexPublishedSocket *descriptor = size_t(socket_index) < published.size() ?
                                               &published[socket_index] :
                                               nullptr;
    if (descriptor == nullptr || descriptor->output_node == nullptr) {
      if (!logged_missing) {
        const char *reason = (tex != nullptr && tex->use_nodes && tex->nodetree != nullptr) ?
                                 "No supported output node in texture" :
                                 "Texture has no node tree";
        fprintf(stderr,
                "[Texture EEVEE] %s output '%s': materialization failed / %s; using fallback\n",
                node->id != nullptr ? node->id->name + 2 : "<none>",
                "<output>",
                reason);
        logged_missing = true;
      }
      set_gpu_fallback(mat, target, socket.type);
      continue;
    }

    int slot_index = -1;
    for (int s = 0; s < slots.size(); s++) {
      if (slots[s].output_node == descriptor->output_node) {
        slot_index = s;
        break;
      }
    }
    if (slot_index == -1) {
      const bNode *output_node = descriptor->output_node;
      char materialize_error[256] = "";
      GpuOutputSlot slot;
      slot.output_node = output_node;
      slot.ok = tex_material_materialize_output(
          *tex, *output_node, 1, 0, 0, 0.0f, slot.materialized, materialize_error,
          sizeof(materialize_error));
      if (slot.ok) {
        if (!wrappers_added) {
          GPU_material_add_generated_glsl(mat, kPublishedWrappers);
          wrappers_added = true;
        }
      }
      else {
        fprintf(stderr,
                "[Texture EEVEE] %s output '%s': %s%s%s; using fallback\n",
                node->id != nullptr ? node->id->name + 2 : "<none>",
                output_node_display_name(output_node),
                "materialization failed",
                materialize_error[0] != '\0' ? " / " : "",
                materialize_error);
      }
      slots.append(slot);
      slot_index = slots.size() - 1;
    }

    const GpuOutputSlot &slot = slots[slot_index];
    if (!slot.ok) {
      set_gpu_fallback(mat, target, socket.type);
      continue;
    }
    const char *fn_name = descriptor->alpha ? "tex_mat_uv_a" :
                           socket.type == SOCK_FLOAT ? "tex_mat_uv_f" :
                           socket.type == SOCK_VECTOR ? "tex_mat_uv_v" :
                                                        "tex_mat_uv_c";
    GPUType out_type = socket.type == SOCK_FLOAT ? GPU_FLOAT :
                       socket.type == SOCK_VECTOR ? GPU_VEC3 :
                                                    GPU_VEC4;
    static const GPUType kTypes[2] = {GPU_TEX2D, GPU_VEC3};
    /* Image and attribute links are consumed by GPU_link_generated. Only share the
     * materialized pixels between Color and Alpha, not their temporary links. */
    GPUSamplerState sampler_state = GPUSamplerState::default_sampler();
    sampler_state.extend_x = GPU_SAMPLER_EXTEND_MODE_EXTEND;
    sampler_state.extend_yz = GPU_SAMPLER_EXTEND_MODE_EXTEND;
    sampler_state.filtering = GPU_SAMPLER_FILTERING_LINEAR;
    GPUNodeLink *coord = in[0].link;
    if (coord == nullptr) {
      coord = GPU_attribute(mat, CD_AUTO_FROM_NAME, "");
      GPU_node_graph_link(
          GPU_material_node_graph(*mat), "differentiate_texco_float4", {coord}, {&coord});
    }
    GPUNodeLink *links[2] = {
        GPU_image(mat, slot.materialized.image, slot.materialized.image_user, sampler_state), coord};
    target.link = GPU_link_generated(mat, fn_name, 2, kTypes, links, out_type);
  }
  return true;
}

static void build(NodeMultiFunctionBuilder &builder)
{
  builder.construct_and_set_matching_fn<SampleTexture>(builder.node());
}

}  // namespace nodes::node_shader_tex_procedural_cc

void register_node_type_sh_tex_procedural()
{
  namespace file_ns = nodes::node_shader_tex_procedural_cc;
  static bke::bNodeType ntype;
  sh_geo_node_type_base(&ntype, "ShaderNodeTexProcedural"_ustr, SH_NODE_TEX_PROCEDURAL);
  ntype.ui_name = "Texture Node";
  ntype.default_width = bke::NodeWidth::_240;
  ntype.ui_description = "Sample a texture in 3D. Materials support constant and direct checker outputs";
  ntype.enum_name_legacy = "TEX_PROCEDURAL";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = file_ns::declare_node;
  ntype.gpu_fn = file_ns::gpu;
  ntype.build_multi_function = file_ns::build;
  bke::node_register_type(ntype);
}
}  // namespace blender
