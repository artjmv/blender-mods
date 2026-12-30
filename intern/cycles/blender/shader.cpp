/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/shader.h"
#include "kernel/svm/types.h"
#include "scene/background.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/osl.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "blender/image.h"
#include "blender/sync.h"
#include "blender/util.h"

#include "util/colorspace.h"
#include "util/log.h"
#include "util/set.h"
#include "util/string.h"
#include "util/task.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

#include "BLI_listbase.hh"
#include "IMB_imbuf.hh"

#include "BKE_texture.h"
#include "BKE_image.hh"
#include "NOD_texture.h"
#include "BKE_colorband.hh"
#include "BKE_colortools.hh"
#include "BKE_global.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_texture_transform.hh"
#include "BKE_duplilist.hh"
#include "BKE_image.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "NOD_shader.h"
#include "NOD_shader_nodes_inline.hh"
#include "NOD_shader_raycast.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_color_types.h"
#include "DNA_colorband_types.h"
#include "DNA_texture_types.h"
#include "DNA_light_types.h"
#include "DNA_texture_types.h"
#include "DNA_material_types.h"
#include "DNA_world_types.h"

CCL_NAMESPACE_BEGIN

using PtrInputMap = unordered_multimap<void *, ShaderInput *>;
using PtrOutputMap = map<void *, ShaderOutput *>;
using ProxyMap = map<string, ConvertNode *>;

/* Find */

void BlenderSync::find_shader(const blender::ID *id,
                              array<Node *> &used_shaders,
                              Shader *default_shader)
{
  Shader *synced_shader = (id) ? shader_map.find(id) : nullptr;
  Shader *shader = (synced_shader) ? synced_shader : default_shader;

  used_shaders.push_back_slow(shader);
  shader->tag_used(scene);
}

/* RNA translation utilities */

static VolumeSampling get_volume_sampling(blender::PointerRNA &ptr)
{
  return (VolumeSampling)get_enum(
      ptr, "volume_sampling", VOLUME_NUM_SAMPLING, VOLUME_SAMPLING_DISTANCE);
}

static VolumeInterpolation get_volume_interpolation(blender::PointerRNA &ptr)
{
  return (VolumeInterpolation)get_enum(
      ptr, "volume_interpolation", VOLUME_NUM_INTERPOLATION, VOLUME_INTERPOLATION_LINEAR);
}

static EmissionSampling get_emission_sampling(blender::PointerRNA &ptr)
{
  return (EmissionSampling)get_enum(
      ptr, "emission_sampling", EMISSION_SAMPLING_NUM, EMISSION_SAMPLING_AUTO);
}

static int validate_enum_value(const int value, const int num_values, const int default_value)
{
  if (value >= num_values) {
    return default_value;
  }
  return value;
}

static DisplacementMethod get_displacement_method(blender::Material &b_mat)
{
  const int value = b_mat.displacement_method;
  return (DisplacementMethod)validate_enum_value(value, DISPLACE_NUM_METHODS, DISPLACE_BUMP);
}

template<typename NodeType> static InterpolationType get_image_interpolation(NodeType &b_node)
{
  const int value = b_node.interpolation;
  return (InterpolationType)validate_enum_value(
      value, INTERPOLATION_NUM_TYPES, INTERPOLATION_LINEAR);
}

template<typename NodeType> static ExtensionType get_image_extension(NodeType &b_node)
{
  const int value = b_node.extension;
  return (ExtensionType)validate_enum_value(value, EXTENSION_NUM_TYPES, EXTENSION_REPEAT);
}

static ImageAlphaType get_image_alpha_type(blender::Image &b_image)
{
  const int value = b_image.alpha_mode;
  return (ImageAlphaType)validate_enum_value(value, IMAGE_ALPHA_NUM_TYPES, IMAGE_ALPHA_AUTO);
}

/* Attribute name translation utilities */

/* Since Eevee needs to know whether the attribute is uniform or varying
 * at the time it compiles the shader for the material, Blender had to
 * introduce different namespaces (types) in its attribute node. However,
 * Cycles already has object attributes that form a uniform namespace with
 * the more common varying attributes. Without completely reworking the
 * attribute handling in Cycles to introduce separate namespaces (this could
 * be especially hard for OSL which directly uses the name string), the
 * space identifier has to be added to the attribute name as a prefix.
 *
 * The prefixes include a control character to ensure the user specified
 * name can't accidentally include a special prefix.
 */

static const string_view object_attr_prefix("\x01object:");
static const string_view instancer_attr_prefix("\x01instancer:");
static const string_view view_layer_attr_prefix("\x01layer:");

static ustring blender_attribute_name_add_type(const string &name, int type)
{
  switch (type) {
    case blender::SHD_ATTRIBUTE_OBJECT:
      return ustring::concat(object_attr_prefix, name);
    case blender::SHD_ATTRIBUTE_INSTANCER:
      return ustring::concat(instancer_attr_prefix, name);
    case blender::SHD_ATTRIBUTE_VIEW_LAYER:
      return ustring::concat(view_layer_attr_prefix, name);
    default:
      return ustring(name);
  }
}

int blender_attribute_name_split_type(ustring name, string *r_real_name)
{
  const string_view sname(name);

  if (sname.substr(0, object_attr_prefix.size()) == object_attr_prefix) {
    *r_real_name = sname.substr(object_attr_prefix.size());
    return blender::SHD_ATTRIBUTE_OBJECT;
  }

  if (sname.substr(0, instancer_attr_prefix.size()) == instancer_attr_prefix) {
    *r_real_name = sname.substr(instancer_attr_prefix.size());
    return blender::SHD_ATTRIBUTE_INSTANCER;
  }

  if (sname.substr(0, view_layer_attr_prefix.size()) == view_layer_attr_prefix) {
    *r_real_name = sname.substr(view_layer_attr_prefix.size());
    return blender::SHD_ATTRIBUTE_VIEW_LAYER;
  }

  return blender::SHD_ATTRIBUTE_GEOMETRY;
}

/* Graph */

static ustring get_node_input_string(const blender::bNode &b_node, const string &name)
{
  const blender::bNodeSocket *b_sock = b_node.input_by_identifier(blender::UString(name));
  BLI_assert(b_sock->type == blender::SOCK_STRING);
  const auto &default_value = *b_sock->default_value_typed<blender::bNodeSocketValueString>();
  return ustring(default_value.value);
}

static float3 get_node_output_rgba(blender::bNode &b_node, const string &name)
{
  blender::bNodeSocket *b_sock = b_node.output_by_identifier(blender::UString(name));
  BLI_assert(b_sock->type == blender::SOCK_RGBA);
  const auto &default_value = *b_sock->default_value_typed<blender::bNodeSocketValueRGBA>();
  return make_float3(default_value.value[0], default_value.value[1], default_value.value[2]);
}

static float get_node_output_value(blender::bNode &b_node, const string &name)
{
  blender::bNodeSocket *b_sock = b_node.output_by_identifier(blender::UString(name));
  BLI_assert(b_sock->type == blender::SOCK_FLOAT);
  const auto &default_value = *b_sock->default_value_typed<blender::bNodeSocketValueFloat>();
  return default_value.value;
}

static float3 get_node_output_vector(blender::bNode &b_node, const string &name)
{
  blender::bNodeSocket *b_sock = b_node.output_by_identifier(blender::UString(name));
  BLI_assert(b_sock->type == blender::SOCK_VECTOR);
  const auto &default_value = *b_sock->default_value_typed<blender::bNodeSocketValueVector>();
  return make_float3(default_value.value[0], default_value.value[1], default_value.value[2]);
}

static SocketType::Type convert_socket_type(const blender::bNodeSocket &b_socket)
{
  switch (b_socket.type) {
    case blender::SOCK_FLOAT:
      return SocketType::FLOAT;
    case blender::SOCK_BOOLEAN:
    case blender::SOCK_INT:
      return SocketType::INT;
    case blender::SOCK_VECTOR:
      return SocketType::VECTOR;
    case blender::SOCK_RGBA:
      return SocketType::COLOR;
    case blender::SOCK_STRING:
      return SocketType::STRING;
    case blender::SOCK_SHADER:
      return SocketType::CLOSURE;

    default:
      return SocketType::UNDEFINED;
  }
}

static void set_default_value(ShaderInput *input,
                              blender::bNodeSocket &b_sock,
                              blender::Main &b_data,
                              blender::ID &b_id)
{
  Node *node = input->parent;
  const SocketType &socket = input->socket_type;

  /* copy values for non linked inputs */
  switch (input->type()) {
    case SocketType::FLOAT: {
      const auto &default_value = *b_sock.default_value_typed<blender::bNodeSocketValueFloat>();
      node->set(socket, default_value.value);
      break;
    }
    case SocketType::INT: {
      if (b_sock.type == blender::SOCK_BOOLEAN) {
        const auto &default_value =
            *b_sock.default_value_typed<blender::bNodeSocketValueBoolean>();
        /* Make sure to call the int overload of set() since this is an integer socket as far as
         * Cycles is concerned. */
        node->set(socket, default_value.value ? 1 : 0);
      }
      else {
        const auto &default_value = *b_sock.default_value_typed<blender::bNodeSocketValueInt>();
        node->set(socket, default_value.value);
      }
      break;
    }
    case SocketType::COLOR: {
      const auto &default_value = *b_sock.default_value_typed<blender::bNodeSocketValueRGBA>();
      const float *value = default_value.value;
      node->set(socket, make_float3(value[0], value[1], value[2]));
      break;
    }
    case SocketType::NORMAL:
    case SocketType::POINT:
    case SocketType::VECTOR: {
      const auto &default_value = *b_sock.default_value_typed<blender::bNodeSocketValueVector>();
      const float *value = default_value.value;
      node->set(socket, make_float3(value[0], value[1], value[2]));
      break;
    }
    case SocketType::STRING: {
      const auto &default_value = *b_sock.default_value_typed<blender::bNodeSocketValueString>();
      node->set(socket,
                (ustring)blender_absolute_path(b_data, &b_id, default_value.value).c_str());
      break;
    }
    default:
      break;
  }
}

static void get_tex_mapping(TextureNode *mapping, const blender::TexMapping *b_mapping)
{
  if (!b_mapping) {
    return;
  }

  mapping->set_tex_mapping_translation(
      make_float3(b_mapping->loc[0], b_mapping->loc[1], b_mapping->loc[2]));
  mapping->set_tex_mapping_rotation(
      make_float3(b_mapping->rot[0], b_mapping->rot[1], b_mapping->rot[2]));
  mapping->set_tex_mapping_scale(
      make_float3(b_mapping->size[0], b_mapping->size[1], b_mapping->size[2]));
  mapping->set_tex_mapping_type((TextureMapping::Type)b_mapping->type);

  mapping->set_tex_mapping_x_mapping((TextureMapping::Mapping)b_mapping->projx);
  mapping->set_tex_mapping_y_mapping((TextureMapping::Mapping)b_mapping->projy);
  mapping->set_tex_mapping_z_mapping((TextureMapping::Mapping)b_mapping->projz);
}

static bool is_image_animated(blender::eImageSource b_image_source,
                              blender::ImageUser &b_image_user)
{
  return (b_image_source == blender::IMA_SRC_MOVIE ||
          b_image_source == blender::IMA_SRC_SEQUENCE) &&
         (b_image_user.flag & blender::IMA_ANIM_ALWAYS) != 0;
}

static std::optional<RaycastNode::AttributeOutputType> raycast_get_attribute_output_type(
    const blender::eCustomDataType data_type)
{
  switch (data_type) {
    case blender::CD_PROP_FLOAT:
      return RaycastNode::ATTR_OUTPUT_FLOAT;
    case blender::CD_PROP_FLOAT3:
    case blender::CD_PROP_COLOR:
      return RaycastNode::ATTR_OUTPUT_FLOAT3;
    default:
      break;
  }
  LOG_DFATAL << "Unhandled data type " << int(data_type);
  return std::nullopt;
}

static void raycast_add_output_attribute_sockets(RaycastNode *raycast,
                                                 const blender::bNode &b_node)
{
  auto *storage = static_cast<blender::NodeShaderRaycast *>(b_node.storage);
  for (const blender::NodeRaycastSampleAttributeItem &item :
       blender::Span(storage->sample_attribute_items, storage->sample_attribute_items_num))
  {
    using blender::nodes::RaycastSampleAttributeItemsAccessor;

    const std::optional<RaycastNode::AttributeOutputType> attribute_output_type =
        raycast_get_attribute_output_type(blender::eCustomDataType(item.data_type));
    if (!attribute_output_type) {
      continue;
    }

    const string input_identifier(
        RaycastSampleAttributeItemsAccessor::input_socket_identifier_for_item(item));
    const ustring output_identifier(
        RaycastSampleAttributeItemsAccessor::output_socket_identifier_for_item(item));

    const ustring attribute_name = get_node_input_string(b_node, input_identifier);

    raycast->add_output_attribute_socket(
        attribute_name, *attribute_output_type, output_identifier);

    /* For color attributes additionally add the corresponding Alpha socket.
     * This is because colors are RGB, access to Alpha needs special handling. */
    if (item.data_type == blender::CD_PROP_COLOR) {
      const ustring alpha_output_identifier(
          RaycastSampleAttributeItemsAccessor::output_socket_identifier_for_item_alpha(item));
      raycast->add_output_attribute_socket(
          attribute_name, RaycastNode::ATTR_OUTPUT_FLOAT_ALPHA, alpha_output_identifier);
    }
  }
}

static ShaderNode *add_node(Scene *scene,
                            blender::RenderEngine &b_engine,
                            blender::Main &b_data,
                            blender::Scene &b_scene,
                            ShaderGraph *graph,
                            blender::bNodeTree &b_ntree,
                            blender::bNode &b_node)
{
  using blender::operator""_ustr;
  ShaderNode *node = nullptr;

  /* existing blender nodes */
  if (b_node.is_type("ShaderNodeRGBCurve"_ustr)) {
    const auto &mapping = *static_cast<blender::CurveMapping *>(b_node.storage);
    RGBCurvesNode *curves = graph->create_node<RGBCurvesNode>();
    array<packed_float3> curve_mapping_curves;
    float min_x;
    float max_x;
    curvemapping_color_to_array(mapping, curve_mapping_curves, RAMP_TABLE_SIZE, true);
    curvemapping_minmax(mapping, 4, &min_x, &max_x);
    curves->set_min_x(min_x);
    curves->set_max_x(max_x);
    curves->set_curves(curve_mapping_curves);
    curves->set_extrapolate((mapping.flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
    node = curves;
  }
  if (b_node.is_type("ShaderNodeVectorCurve"_ustr)) {
    const auto &mapping = *static_cast<blender::CurveMapping *>(b_node.storage);
    VectorCurvesNode *curves = graph->create_node<VectorCurvesNode>();
    array<packed_float3> curve_mapping_curves;
    float min_x;
    float max_x;
    curvemapping_color_to_array(mapping, curve_mapping_curves, RAMP_TABLE_SIZE, false);
    curvemapping_minmax(mapping, 3, &min_x, &max_x);
    curves->set_min_x(min_x);
    curves->set_max_x(max_x);
    curves->set_curves(curve_mapping_curves);
    curves->set_extrapolate((mapping.flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
    node = curves;
  }
  else if (b_node.is_type("ShaderNodeFloatCurve"_ustr)) {
    const auto &mapping = *static_cast<blender::CurveMapping *>(b_node.storage);
    FloatCurveNode *curve = graph->create_node<FloatCurveNode>();
    array<float> curve_mapping_curve;
    float min_x;
    float max_x;
    curvemapping_float_to_array(mapping, curve_mapping_curve, RAMP_TABLE_SIZE);
    curvemapping_minmax(mapping, 1, &min_x, &max_x);
    curve->set_min_x(min_x);
    curve->set_max_x(max_x);
    curve->set_curve(curve_mapping_curve);
    curve->set_extrapolate((mapping.flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
    node = curve;
  }
  else if (b_node.is_type("ShaderNodeValToRGB"_ustr)) {
    RGBRampNode *ramp = graph->create_node<RGBRampNode>();
    const auto &b_color_ramp = *static_cast<blender::ColorBand *>(b_node.storage);
    array<packed_float3> ramp_values;
    array<float> ramp_alpha;
    colorramp_to_array(b_color_ramp, ramp_values, ramp_alpha, RAMP_TABLE_SIZE);
    ramp->set_ramp(ramp_values);
    ramp->set_ramp_alpha(ramp_alpha);
    ramp->set_interpolate(b_color_ramp.ipotype != blender::COLBAND_INTERP_CONSTANT);
    node = ramp;
  }
  else if (b_node.is_type("ShaderNodeRGB"_ustr)) {
    ColorNode *color = graph->create_node<ColorNode>();
    color->set_value(get_node_output_rgba(b_node, "Color"));
    node = color;
  }
  else if (b_node.is_type("FunctionNodeInputVector"_ustr)) {
    ColorNode *value = graph->create_node<ColorNode>();
    const auto &storage = *static_cast<const blender::NodeInputVector *>(b_node.storage);
    value->set_value(make_float3(storage.vector[0], storage.vector[1], storage.vector[2]));
    node = value;
  }
  else if (b_node.is_type("ShaderNodeValue"_ustr)) {
    ValueNode *value = graph->create_node<ValueNode>();
    value->set_value(get_node_output_value(b_node, "Value"));
    node = value;
  }
  else if (b_node.is_type("FunctionNodeInputBool"_ustr)) {
    ValueNode *value = graph->create_node<ValueNode>();
    const auto &storage = *static_cast<const blender::NodeInputBool *>(b_node.storage);
    value->set_value(bool(storage.boolean));
    node = value;
  }
  else if (b_node.is_type("FunctionNodeInputInt"_ustr)) {
    ValueNode *value = graph->create_node<ValueNode>();
    const auto &storage = *static_cast<const blender::NodeInputInt *>(b_node.storage);
    value->set_value(storage.integer);
    node = value;
  }
  else if (b_node.is_type("ShaderNodeCameraData"_ustr)) {
    node = graph->create_node<CameraNode>();
  }
  else if (b_node.is_type("ShaderNodeInvert"_ustr)) {
    node = graph->create_node<InvertNode>();
  }
  else if (b_node.is_type("ShaderNodeGamma"_ustr)) {
    node = graph->create_node<GammaNode>();
  }
  else if (b_node.is_type("ShaderNodeBrightContrast"_ustr)) {
    node = graph->create_node<BrightContrastNode>();
  }
  else if (b_node.is_type("ShaderNodeMixRGB"_ustr)) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type((NodeMix)b_node.custom1);
    mix->set_use_clamp(b_node.custom2 & blender::SHD_MIXRGB_CLAMP);
    node = mix;
  }
  else if (b_node.is_type("ShaderNodeMix"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderMix *>(b_node.storage);
    if (storage.data_type == blender::SOCK_VECTOR) {
      if (storage.factor_mode == blender::NODE_MIX_MODE_UNIFORM) {
        MixVectorNode *mix_node = graph->create_node<MixVectorNode>();
        mix_node->set_use_clamp(storage.clamp_factor);
        node = mix_node;
      }
      else {
        MixVectorNonUniformNode *mix_node = graph->create_node<MixVectorNonUniformNode>();
        mix_node->set_use_clamp(storage.clamp_factor);
        node = mix_node;
      }
    }
    else if (storage.data_type == blender::SOCK_RGBA) {
      MixColorNode *mix_node = graph->create_node<MixColorNode>();
      mix_node->set_blend_type((NodeMix)storage.blend_type);
      mix_node->set_use_clamp(storage.clamp_factor);
      mix_node->set_use_clamp_result(storage.clamp_result);
      node = mix_node;
    }
    else {
      MixFloatNode *mix_node = graph->create_node<MixFloatNode>();
      mix_node->set_use_clamp(storage.clamp_factor);
      node = mix_node;
    }
  }
  else if (b_node.is_type("ShaderNodeSeparateColor"_ustr)) {
    const auto &storage = *static_cast<blender::NodeCombSepColor *>(b_node.storage);
    SeparateColorNode *separate_node = graph->create_node<SeparateColorNode>();
    separate_node->set_color_type((NodeCombSepColorType)storage.mode);
    node = separate_node;
  }
  else if (b_node.is_type("ShaderNodeCombineColor"_ustr)) {
    const auto &storage = *static_cast<blender::NodeCombSepColor *>(b_node.storage);
    CombineColorNode *combine_node = graph->create_node<CombineColorNode>();
    combine_node->set_color_type((NodeCombSepColorType)storage.mode);
    node = combine_node;
  }
  else if (b_node.is_type("ShaderNodeSeparateXYZ"_ustr)) {
    node = graph->create_node<SeparateXYZNode>();
  }
  else if (b_node.is_type("FunctionNodeGetVectorComponent"_ustr)) {
    node = graph->create_node<GetVectorComponentNode>();
  }
  else if (b_node.is_type("ShaderNodeCombineXYZ"_ustr)) {
    node = graph->create_node<CombineXYZNode>();
  }
  else if (b_node.is_type("ShaderNodeHueSaturation"_ustr)) {
    node = graph->create_node<HSVNode>();
  }
  else if (b_node.is_type("ShaderNodeRGBToBW"_ustr)) {
    node = graph->create_node<RGBToBWNode>();
  }
  else if (b_node.is_type("ShaderNodeMapRange"_ustr)) {
    const auto &storage = *static_cast<blender::NodeMapRange *>(b_node.storage);
    if (storage.data_type == blender::CD_PROP_FLOAT3) {
      VectorMapRangeNode *vector_map_range_node = graph->create_node<VectorMapRangeNode>();
      vector_map_range_node->set_use_clamp(storage.clamp);
      vector_map_range_node->set_range_type((NodeMapRangeType)storage.interpolation_type);
      node = vector_map_range_node;
    }
    else {
      MapRangeNode *map_range_node = graph->create_node<MapRangeNode>();
      map_range_node->set_clamp(storage.clamp);
      map_range_node->set_range_type((NodeMapRangeType)storage.interpolation_type);
      node = map_range_node;
    }
  }
  else if (b_node.is_type("ShaderNodeClamp"_ustr)) {
    ClampNode *clamp_node = graph->create_node<ClampNode>();
    clamp_node->set_clamp_type((NodeClampType)b_node.custom1);
    node = clamp_node;
  }
  else if (b_node.is_type("ShaderNodeMath"_ustr)) {
    MathNode *math_node = graph->create_node<MathNode>();
    math_node->set_math_type((NodeMathType)b_node.custom1);
    math_node->set_use_clamp(b_node.custom2);
    node = math_node;
  }
  else if (b_node.is_type("FunctionNodeBooleanMath"_ustr)) {
    BooleanMathNode *boolean_math_node = graph->create_node<BooleanMathNode>();
    boolean_math_node->set_math_type((NodeBooleanMathType)b_node.custom1);
    node = boolean_math_node;
  }
  else if (b_node.is_type("FunctionNodeIntegerMath"_ustr)) {
    IntegerMathNode *integer_math_node = graph->create_node<IntegerMathNode>();
    integer_math_node->set_math_type((NodeIntegerMathType)b_node.custom1);
    node = integer_math_node;
  }
  else if (b_node.is_type("ShaderNodeVectorMath"_ustr)) {
    VectorMathNode *vector_math_node = graph->create_node<VectorMathNode>();
    vector_math_node->set_math_type((NodeVectorMathType)b_node.custom1);
    node = vector_math_node;
  }
  else if (b_node.is_type("ShaderNodeVectorRotate"_ustr)) {
    VectorRotateNode *vector_rotate_node = graph->create_node<VectorRotateNode>();
    vector_rotate_node->set_rotate_type((NodeVectorRotateType)b_node.custom1);
    vector_rotate_node->set_invert(b_node.custom2);
    node = vector_rotate_node;
  }
  else if (b_node.is_type("ShaderNodeVectorTransform"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderVectTransform *>(b_node.storage);
    VectorTransformNode *vtransform = graph->create_node<VectorTransformNode>();
    vtransform->set_transform_type((NodeVectorTransformType)storage.type);
    vtransform->set_convert_from((NodeVectorTransformConvertSpace)storage.convert_from);
    vtransform->set_convert_to((NodeVectorTransformConvertSpace)storage.convert_to);
    node = vtransform;
  }
  else if (b_node.is_type("ShaderNodeNormal"_ustr)) {
    NormalNode *norm = graph->create_node<NormalNode>();
    norm->set_direction(get_node_output_vector(b_node, "Normal"));
    node = norm;
  }
  else if (b_node.is_type("ShaderNodeMapping"_ustr)) {
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type((NodeMappingType)b_node.custom1);
    node = mapping;
  }
  else if (b_node.is_type("ShaderNodeFresnel"_ustr)) {
    node = graph->create_node<FresnelNode>();
  }
  else if (b_node.is_type("ShaderNodeLayerWeight"_ustr)) {
    node = graph->create_node<LayerWeightNode>();
  }
  else if (b_node.is_type("ShaderNodeAddShader"_ustr)) {
    node = graph->create_node<AddClosureNode>();
  }
  else if (b_node.is_type("ShaderNodeMixShader"_ustr)) {
    node = graph->create_node<MixClosureNode>();
  }
  else if (b_node.is_type("ShaderNodeAttribute"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderAttribute *>(b_node.storage);
    AttributeNode *attr = graph->create_node<AttributeNode>();
    attr->set_attribute(blender_attribute_name_add_type(storage.name, storage.type));
    node = attr;
  }
  else if (b_node.is_type("ShaderNodeBackground"_ustr)) {
    node = graph->create_node<BackgroundNode>();
  }
  else if (b_node.is_type("ShaderNodeHoldout"_ustr)) {
    node = graph->create_node<HoldoutNode>();
  }
  else if (b_node.is_type("ShaderNodeBsdfDiffuse"_ustr)) {
    node = graph->create_node<DiffuseBsdfNode>();
  }
  else if (b_node.is_type("ShaderNodeSubsurfaceScattering"_ustr)) {
    SubsurfaceScatteringNode *subsurface = graph->create_node<SubsurfaceScatteringNode>();

    switch (b_node.custom1) {
      case blender::SHD_SUBSURFACE_BURLEY:
        subsurface->set_method(CLOSURE_BSSRDF_BURLEY_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK:
        subsurface->set_method(CLOSURE_BSSRDF_RANDOM_WALK_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK_SKIN:
        subsurface->set_method(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK_LEGACY:
        subsurface->set_method(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID);
        break;
    }

    node = subsurface;
  }
  else if (b_node.is_type("ShaderNodeBsdfMetallic"_ustr)) {
    MetallicBsdfNode *metal = graph->create_node<MetallicBsdfNode>();

    switch (b_node.custom1) {
      case blender::SHD_GLOSSY_BECKMANN:
        metal->set_distribution(CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
        break;
      case blender::SHD_GLOSSY_GGX:
        metal->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_ID);
        break;
      case blender::SHD_GLOSSY_MULTI_GGX:
        metal->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
        break;
    }

    switch (b_node.custom2) {
      case blender::SHD_PHYSICAL_CONDUCTOR:
        metal->set_fresnel_type(CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
        break;
      case blender::SHD_CONDUCTOR_F82:
        metal->set_fresnel_type(CLOSURE_BSDF_F82_CONDUCTOR);
        break;
    }
    node = metal;
  }
  else if (b_node.is_type("ShaderNodeBsdfAnisotropic"_ustr)) {
    GlossyBsdfNode *glossy = graph->create_node<GlossyBsdfNode>();

    switch (b_node.custom1) {
      case blender::SHD_GLOSSY_BECKMANN:
        glossy->set_distribution(CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
        break;
      case blender::SHD_GLOSSY_GGX:
        glossy->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_ID);
        break;
      case blender::SHD_GLOSSY_ASHIKHMIN_SHIRLEY:
        glossy->set_distribution(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID);
        break;
      case blender::SHD_GLOSSY_MULTI_GGX:
        glossy->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
        break;
    }
    node = glossy;
  }
  else if (b_node.is_type("ShaderNodeBsdfGlass"_ustr)) {
    GlassBsdfNode *glass = graph->create_node<GlassBsdfNode>();
    switch (b_node.custom1) {
      case blender::SHD_GLOSSY_BECKMANN:
        glass->set_distribution(CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID);
        break;
      case blender::SHD_GLOSSY_GGX:
        glass->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
        break;
      case blender::SHD_GLOSSY_MULTI_GGX:
        glass->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID);
        break;
    }
    node = glass;
  }
  else if (b_node.is_type("ShaderNodeBsdfRefraction"_ustr)) {
    RefractionBsdfNode *refraction = graph->create_node<RefractionBsdfNode>();
    switch (b_node.custom1) {
      case blender::SHD_GLOSSY_BECKMANN:
        refraction->set_distribution(CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID);
        break;
      case blender::SHD_GLOSSY_GGX:
        refraction->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID);
        break;
    }
    node = refraction;
  }
  else if (b_node.is_type("ShaderNodeBsdfToon"_ustr)) {
    ToonBsdfNode *toon = graph->create_node<ToonBsdfNode>();
    switch (b_node.custom1) {
      case blender::SHD_TOON_DIFFUSE:
        toon->set_component(CLOSURE_BSDF_DIFFUSE_TOON_ID);
        break;
      case blender::SHD_TOON_GLOSSY:
        toon->set_component(CLOSURE_BSDF_GLOSSY_TOON_ID);
        break;
    }
    node = toon;
  }
  else if (b_node.is_type("ShaderNodeBsdfHair"_ustr)) {
    HairBsdfNode *hair = graph->create_node<HairBsdfNode>();
    switch (b_node.custom1) {
      case blender::SHD_HAIR_REFLECTION:
        hair->set_component(CLOSURE_BSDF_HAIR_REFLECTION_ID);
        break;
      case blender::SHD_HAIR_TRANSMISSION:
        hair->set_component(CLOSURE_BSDF_HAIR_TRANSMISSION_ID);
        break;
    }
    node = hair;
  }
  else if (b_node.is_type("ShaderNodeBsdfHairPrincipled"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderHairPrincipled *>(b_node.storage);
    PrincipledHairBsdfNode *principled_hair = graph->create_node<PrincipledHairBsdfNode>();
    principled_hair->set_model((NodePrincipledHairModel)validate_enum_value(
        storage.model, NODE_PRINCIPLED_HAIR_MODEL_NUM, NODE_PRINCIPLED_HAIR_HUANG));
    principled_hair->set_parametrization((NodePrincipledHairParametrization)validate_enum_value(
        storage.parametrization,
        NODE_PRINCIPLED_HAIR_PARAMETRIZATION_NUM,
        NODE_PRINCIPLED_HAIR_REFLECTANCE));
    node = principled_hair;
  }
  else if (b_node.is_type("ShaderNodeBsdfOpenPBR"_ustr)) {
    node = graph->create_node<OpenPBRBsdfNode>();
  }
  else if (b_node.is_type("ShaderNodeBsdfPrincipled"_ustr)) {
    PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
    switch (b_node.custom1) {
      case blender::SHD_GLOSSY_GGX:
        principled->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
        break;
      case blender::SHD_GLOSSY_MULTI_GGX:
        principled->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID);
        break;
    }
    switch (b_node.custom2) {
      case blender::SHD_SUBSURFACE_BURLEY:
        principled->set_subsurface_method(CLOSURE_BSSRDF_BURLEY_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK:
        principled->set_subsurface_method(CLOSURE_BSSRDF_RANDOM_WALK_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK_SKIN:
        principled->set_subsurface_method(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
        break;
      case blender::SHD_SUBSURFACE_RANDOM_WALK_LEGACY:
        principled->set_subsurface_method(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID);
        break;
    }
    node = principled;
  }
  else if (b_node.is_type("ShaderNodeBsdfTranslucent"_ustr)) {
    node = graph->create_node<TranslucentBsdfNode>();
  }
  else if (b_node.is_type("ShaderNodeBsdfTransparent"_ustr)) {
    node = graph->create_node<TransparentBsdfNode>();
  }
  else if (b_node.is_type("ShaderNodeBsdfRayPortal"_ustr)) {
    node = graph->create_node<RayPortalBsdfNode>();
  }
  else if (b_node.is_type("ShaderNodeBsdfSheen"_ustr)) {
    SheenBsdfNode *sheen = graph->create_node<SheenBsdfNode>();
    switch (b_node.custom1) {
      case SHD_SHEEN_ASHIKHMIN:
        sheen->set_distribution(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID);
        break;
      case SHD_SHEEN_MICROFIBER:
        sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
        break;
    }
    node = sheen;
  }
  else if (b_node.is_type("ShaderNodeEmission"_ustr)) {
    node = graph->create_node<EmissionNode>();
  }
  else if (b_node.is_type("ShaderNodeAmbientOcclusion"_ustr)) {
    AmbientOcclusionNode *ao = graph->create_node<AmbientOcclusionNode>();
    ao->set_samples(b_node.custom1);
    ao->set_inside(b_node.custom2 & blender::SHD_AO_INSIDE);
    ao->set_only_local(b_node.custom2 & blender::SHD_AO_LOCAL);
    node = ao;
  }
  else if (b_node.is_type("ShaderNodeVolumeScatter"_ustr)) {
    ScatterVolumeNode *scatter = graph->create_node<ScatterVolumeNode>();
    switch (b_node.custom1) {
      case blender::SHD_PHASE_HENYEY_GREENSTEIN:
        scatter->set_phase(CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID);
        break;
      case blender::SHD_PHASE_FOURNIER_FORAND:
        scatter->set_phase(CLOSURE_VOLUME_FOURNIER_FORAND_ID);
        break;
      case blender::SHD_PHASE_DRAINE:
        scatter->set_phase(CLOSURE_VOLUME_DRAINE_ID);
        break;
      case blender::SHD_PHASE_RAYLEIGH:
        scatter->set_phase(CLOSURE_VOLUME_RAYLEIGH_ID);
        break;
      case blender::SHD_PHASE_MIE:
        scatter->set_phase(CLOSURE_VOLUME_MIE_ID);
        break;
    }
    node = scatter;
  }
  else if (b_node.is_type("ShaderNodeVolumeAbsorption"_ustr)) {
    node = graph->create_node<AbsorptionVolumeNode>();
  }
  else if (b_node.is_type("ShaderNodeVolumeCoefficients"_ustr)) {
    VolumeCoefficientsNode *coeffs = graph->create_node<VolumeCoefficientsNode>();
    switch (b_node.custom1) {
      case blender::SHD_PHASE_HENYEY_GREENSTEIN:
        coeffs->set_phase(CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID);
        break;
      case blender::SHD_PHASE_FOURNIER_FORAND:
        coeffs->set_phase(CLOSURE_VOLUME_FOURNIER_FORAND_ID);
        break;
      case blender::SHD_PHASE_DRAINE:
        coeffs->set_phase(CLOSURE_VOLUME_DRAINE_ID);
        break;
      case blender::SHD_PHASE_RAYLEIGH:
        coeffs->set_phase(CLOSURE_VOLUME_RAYLEIGH_ID);
        break;
      case blender::SHD_PHASE_MIE:
        coeffs->set_phase(CLOSURE_VOLUME_MIE_ID);
        break;
    }
    node = coeffs;
  }
  else if (b_node.is_type("ShaderNodeVolumePrincipled"_ustr)) {
    PrincipledVolumeNode *principled = graph->create_node<PrincipledVolumeNode>();
    node = principled;
  }
  else if (b_node.is_type("ShaderNodeNewGeometry"_ustr)) {
    node = graph->create_node<GeometryNode>();
  }
  else if (b_node.is_type("ShaderNodeWireframe"_ustr)) {
    WireframeNode *wire = graph->create_node<WireframeNode>();
    wire->set_use_pixel_size(b_node.custom1);
    node = wire;
  }
  else if (b_node.is_type("ShaderNodeWavelength"_ustr)) {
    node = graph->create_node<WavelengthNode>();
  }
  else if (b_node.is_type("ShaderNodeBlackbody"_ustr)) {
    node = graph->create_node<BlackbodyNode>();
  }
  else if (b_node.is_type("ShaderNodeLightPath"_ustr)) {
    node = graph->create_node<LightPathNode>();
  }
  else if (b_node.is_type("ShaderNodeLightFalloff"_ustr)) {
    node = graph->create_node<LightFalloffNode>();
  }
  else if (b_node.is_type("ShaderNodeObjectInfo"_ustr)) {
    node = graph->create_node<ObjectInfoNode>();
  }
  else if (b_node.is_type("ShaderNodeParticleInfo"_ustr)) {
    node = graph->create_node<ParticleInfoNode>();
  }
  else if (b_node.is_type("ShaderNodeHairInfo"_ustr)) {
    node = graph->create_node<HairInfoNode>();
  }
  else if (b_node.is_type("ShaderNodePointInfo"_ustr)) {
    node = graph->create_node<PointInfoNode>();
  }
  else if (b_node.is_type("ShaderNodeVolumeInfo"_ustr)) {
    node = graph->create_node<VolumeInfoNode>();
  }
  else if (b_node.is_type("ShaderNodeVertexColor"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderVertexColor *>(b_node.storage);
    VertexColorNode *vertex_color_node = graph->create_node<VertexColorNode>();
    vertex_color_node->set_layer_name(ustring(storage.layer_name));
    node = vertex_color_node;
  }
  else if (b_node.is_type("ShaderNodeBump"_ustr)) {
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_invert(b_node.custom1);
    node = bump;
  }
  else if (b_node.is_type("ShaderNodeScript"_ustr)) {
#ifdef WITH_OSL
    const auto &storage = *static_cast<blender::NodeShaderScript *>(b_node.storage);
    if (scene->shader_manager->use_osl()) {
      const string bytecode_hash = storage.bytecode_hash;
      if (!bytecode_hash.empty()) {
        node = OSLShaderManager::osl_node(graph, scene, "", bytecode_hash, storage.bytecode);
      }
      else {
        const string absolute_filepath = blender_absolute_path(
            b_data, &b_ntree.id, storage.filepath);
        node = OSLShaderManager::osl_node(graph, scene, absolute_filepath, "");
      }
    }
#else
    (void)b_data;
    (void)b_ntree;
#endif
  }
  else if (b_node.is_type("ShaderNodeTexImage"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexImage *>(b_node.storage);
    blender::Image *b_image = blender::id_cast<blender::Image *>(b_node.id);
    blender::ImageUser &b_image_user = const_cast<blender::ImageUser &>(storage.iuser);
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();

    image->set_interpolation(get_image_interpolation(storage));
    image->set_extension(get_image_extension(storage));
    image->set_projection((NodeImageProjection)storage.projection);
    image->set_projection_blend(storage.projection_blend);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(image, &b_texture_mapping);

    if (b_image) {
      const blender::eImageSource b_image_source = blender::eImageSource(b_image->source);
      blender::PointerRNA image_rna_ptr = RNA_id_pointer_create(&b_image->id);
      image->set_colorspace(ustring(b_image->colorspace_settings.name));
      image->set_animated(is_image_animated(b_image_source, b_image_user));
      image->set_alpha_type(get_image_alpha_type(*b_image));
      image->set_subimage_name(
          ustring(blender::BKE_image_user_exr_part_name(b_image, &b_image_user)));

      if (b_image_source == blender::IMA_SRC_TILED) {
        array<int> tiles;
        for (blender::ImageTile &b_tile : b_image->tiles) {
          tiles.push_back_slow(b_tile.tile_number);
        }
        image->set_tiles(tiles);
      }

      /* builtin images will use callback-based reading because
       * they could only be loaded correct from blender side
       */
      const bool is_builtin = image_is_builtin(*b_image, b_engine);

      if (is_builtin) {
        /* for builtin images we're using image datablock name to find an image to
         * read pixels from later
         *
         * also store frame number as well, so there's no differences in handling
         * builtin names for packed images and movies
         */
        const int scene_frame = b_scene.r.cfra;
        const int image_frame = image_user_frame_number(b_image_user, *b_image, scene_frame);
        if (b_image_source != blender::IMA_SRC_TILED) {
          image->handle = scene->image_manager->add_image(
              make_unique<BlenderImageLoader>(b_image,
                                              &b_image_user,
                                              image_frame,
                                              0,
                                              (b_engine.flag & blender::RE_ENGINE_PREVIEW) != 0),
              image->image_params());
        }
        else {
          vector<unique_ptr<ImageLoader>> loaders;
          loaders.reserve(image->get_tiles().size());
          for (const int tile_number : image->get_tiles()) {
            loaders.push_back(make_unique<BlenderImageLoader>(
                b_image,
                &b_image_user,
                image_frame,
                tile_number,
                (b_engine.flag & blender::RE_ENGINE_PREVIEW) != 0));
          }

          image->handle = scene->image_manager->add_image(std::move(loaders),
                                                          image->image_params());
        }
      }
      else {
        const ustring filename = ustring(
            image_user_file_path(b_data, b_image_user, *b_image, b_scene.r.cfra));
        image->set_filename(filename);
      }
    }
    node = image;
  }
  else if (b_node.is_type("ShaderNodeTexEnvironment"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexEnvironment *>(b_node.storage);
    blender::Image *b_image = blender::id_cast<blender::Image *>(b_node.id);
    blender::ImageUser &b_image_user = const_cast<blender::ImageUser &>(storage.iuser);
    EnvironmentTextureNode *env = graph->create_node<EnvironmentTextureNode>();

    env->set_interpolation(get_image_interpolation(storage));
    env->set_projection((NodeEnvironmentProjection)storage.projection);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(env, &b_texture_mapping);

    if (b_image) {
      const blender::eImageSource b_image_source = blender::eImageSource(b_image->source);
      blender::PointerRNA image_rna_ptr = RNA_id_pointer_create(&b_image->id);
      env->set_colorspace(ustring(b_image->colorspace_settings.name));
      env->set_animated(is_image_animated(b_image_source, b_image_user));
      env->set_alpha_type(get_image_alpha_type(*b_image));
      env->set_subimage_name(
          ustring(blender::BKE_image_user_exr_part_name(b_image, &b_image_user)));

      const bool is_builtin = image_is_builtin(*b_image, b_engine);

      if (is_builtin) {
        const int scene_frame = b_scene.r.cfra;
        const int image_frame = image_user_frame_number(b_image_user, *b_image, scene_frame);
        env->handle = scene->image_manager->add_image(
            make_unique<BlenderImageLoader>(b_image,
                                            &b_image_user,
                                            image_frame,
                                            0,
                                            (b_engine.flag & blender::RE_ENGINE_PREVIEW) != 0),
            env->image_params());
      }
      else {
        env->set_filename(
            ustring(image_user_file_path(b_data, b_image_user, *b_image, b_scene.r.cfra)));
      }
    }
    node = env;
  }
  else if (b_node.is_type("ShaderNodeTexGradient"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexGradient *>(b_node.storage);
    GradientTextureNode *gradient = graph->create_node<GradientTextureNode>();
    gradient->set_gradient_type((NodeGradientType)storage.gradient_type);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(gradient, &b_texture_mapping);
    node = gradient;
  }
  else if (b_node.is_type("ShaderNodeTexVoronoi"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexVoronoi *>(b_node.storage);
    VoronoiTextureNode *voronoi = graph->create_node<VoronoiTextureNode>();
    voronoi->set_dimensions(storage.dimensions);
    voronoi->set_feature((NodeVoronoiFeature)storage.feature);
    voronoi->set_metric((NodeVoronoiDistanceMetric)storage.distance);
    voronoi->set_use_normalize(storage.normalize);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(voronoi, &b_texture_mapping);
    node = voronoi;
  }
  else if (b_node.is_type("ShaderNodeTexMagic"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexMagic *>(b_node.storage);
    MagicTextureNode *magic = graph->create_node<MagicTextureNode>();
    magic->set_depth(storage.depth);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(magic, &b_texture_mapping);
    node = magic;
  }
  else if (b_node.is_type("ShaderNodeTexWave"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexWave *>(b_node.storage);
    WaveTextureNode *wave = graph->create_node<WaveTextureNode>();
    wave->set_wave_type((NodeWaveType)storage.wave_type);
    wave->set_bands_direction((NodeWaveBandsDirection)storage.bands_direction);
    wave->set_rings_direction((NodeWaveRingsDirection)storage.rings_direction);
    wave->set_profile((NodeWaveProfile)storage.wave_profile);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(wave, &b_texture_mapping);
    node = wave;
  }
  else if (b_node.is_type("ShaderNodeTexChecker"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexChecker *>(b_node.storage);
    CheckerTextureNode *checker = graph->create_node<CheckerTextureNode>();
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(checker, &b_texture_mapping);
    node = checker;
  }
  else if (b_node.is_type("ShaderNodeTexBrick"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexBrick *>(b_node.storage);
    BrickTextureNode *brick = graph->create_node<BrickTextureNode>();
    brick->set_offset(storage.offset);
    brick->set_offset_frequency(storage.offset_freq);
    brick->set_squash(storage.squash);
    brick->set_squash_frequency(storage.squash_freq);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(brick, &b_texture_mapping);
    node = brick;
  }
  else if (b_node.is_type("ShaderNodeTexNoise"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexNoise *>(b_node.storage);
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    noise->set_dimensions(storage.dimensions);
    noise->set_type((NodeNoiseType)storage.type);
    noise->set_use_normalize(storage.normalize);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(noise, &b_texture_mapping);
    node = noise;
  }
  else if (b_node.is_type("ShaderNodeTexGabor"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexGabor *>(b_node.storage);
    GaborTextureNode *gabor = graph->create_node<GaborTextureNode>();
    gabor->set_type((NodeGaborType)storage.type);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(gabor, &b_texture_mapping);
    node = gabor;
  }
  else if (b_node.is_type("ShaderNodeTexCoord"_ustr)) {
    TextureCoordinateNode *tex_coord = graph->create_node<TextureCoordinateNode>();
    tex_coord->set_from_dupli(b_node.custom1);
    if (const blender::ID *b_object = b_node.id) {
      tex_coord->set_use_transform(true);
      tex_coord->set_ob_tfm(
          get_transform(blender::id_cast<const blender::Object *>(b_object)->object_to_world()));
    }
    node = tex_coord;
  }
  else if (b_node.is_type("ShaderNodeTexSky"_ustr)) {
    const auto &storage = *static_cast<blender::NodeTexSky *>(b_node.storage);
    SkyTextureNode *sky = graph->create_node<SkyTextureNode>();
    sky->set_sky_type((NodeSkyType)storage.sky_model);
    sky->set_sun_direction(normalize(make_float3(
        storage.sun_direction[0], storage.sun_direction[1], storage.sun_direction[2])));
    sky->set_turbidity(storage.turbidity);
    sky->set_ground_albedo(storage.ground_albedo);
    sky->set_sun_disc(storage.sun_disc);
    sky->set_sun_size(storage.sun_size);
    sky->set_sun_intensity(storage.sun_intensity);
    sky->set_sun_elevation(storage.sun_elevation);
    sky->set_sun_rotation(storage.sun_rotation);
    sky->set_altitude(storage.altitude);
    sky->set_air_density(storage.air_density);
    sky->set_aerosol_density(storage.aerosol_density);
    sky->set_ozone_density(storage.ozone_density);
    const blender::TexMapping &b_texture_mapping = storage.base.tex_mapping;
    get_tex_mapping(sky, &b_texture_mapping);
    node = sky;
  }
  else if (b_node.is_type("ShaderNodeTexIES"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderTexIES *>(b_node.storage);
    IESLightNode *ies = graph->create_node<IESLightNode>();
    switch (storage.mode) {
      case blender::NODE_IES_EXTERNAL:
        ies->set_filename(ustring(blender_absolute_path(b_data, &b_ntree.id, storage.filepath)));
        break;
      case blender::NODE_IES_INTERNAL:
        ustring ies_content = ustring(get_text_datablock_content(b_node.id));
        ies->set_ies(ies_content);
        break;
    }
    node = ies;
  }
  else if (b_node.is_type("ShaderNodeTexWhiteNoise"_ustr)) {
    WhiteNoiseTextureNode *white_noise_node = graph->create_node<WhiteNoiseTextureNode>();
    white_noise_node->set_dimensions(b_node.custom1);
    node = white_noise_node;
  }
  else if (b_node.is_type("ShaderNodeNormalMap"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderNormalMap *>(b_node.storage);
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NodeNormalMapSpace(storage.space));
    nmap->set_attribute(ustring(storage.uv_map));
    nmap->set_convention(NodeNormalMapConvention(storage.convention));
    nmap->set_base(NodeNormalMapBase(storage.base));
    node = nmap;
  }
  else if (b_node.is_type("ShaderNodeRadialTiling"_ustr)) {
    const auto &storage = *static_cast<blender::NodeRadialTiling *>(b_node.storage);
    RadialTilingNode *radial_tiling = graph->create_node<RadialTilingNode>();
    radial_tiling->set_use_normalize(storage.normalize);
    node = radial_tiling;
  }
  else if (b_node.is_type("ShaderNodeTangent"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderTangent *>(b_node.storage);
    TangentNode *tangent = graph->create_node<TangentNode>();
    tangent->set_direction_type((NodeTangentDirectionType)storage.direction_type);
    tangent->set_axis((NodeTangentAxis)storage.axis);
    tangent->set_attribute(ustring(storage.uv_map));
    node = tangent;
  }
  else if (b_node.is_type("ShaderNodeUVMap"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderUVMap *>(b_node.storage);
    UVMapNode *uvm = graph->create_node<UVMapNode>();
    uvm->set_attribute(ustring(storage.uv_map));
    uvm->set_from_dupli(b_node.custom1);
    node = uvm;
  }
  else if (b_node.is_type("ShaderNodeBevel"_ustr)) {
    BevelNode *bevel = graph->create_node<BevelNode>();
    bevel->set_samples(b_node.custom1);
    node = bevel;
  }
  else if (b_node.is_type("ShaderNodeDisplacement"_ustr)) {
    DisplacementNode *disp = graph->create_node<DisplacementNode>();
    disp->set_space((NodeNormalMapSpace)b_node.custom1);
    node = disp;
  }
  else if (b_node.is_type("ShaderNodeVectorDisplacement"_ustr)) {
    VectorDisplacementNode *disp = graph->create_node<VectorDisplacementNode>();
    disp->set_space((NodeNormalMapSpace)b_node.custom1);
    disp->set_attribute(ustring(""));
    node = disp;
  }
  else if (b_node.is_type("ShaderNodeOutputAOV"_ustr)) {
    const auto &storage = *static_cast<blender::NodeShaderOutputAOV *>(b_node.storage);
    OutputAOVNode *aov = graph->create_node<OutputAOVNode>();
    aov->set_name(ustring(storage.name));
    node = aov;
  }
  else if (b_node.is_type("ShaderNodeRaycast"_ustr)) {
    RaycastNode *raycast = graph->create_node<RaycastNode>();
    raycast->set_only_local(b_node.custom1);
    raycast_add_output_attribute_sockets(raycast, b_node);
    node = raycast;
  }
  else if (b_node.is_type("GeometryNodeInputSceneTime"_ustr)) {
    node = graph->create_node<SceneTimeNode>();
  }

  if (node) {
    node->name = b_node.name;
  }

  return node;
}

static bool node_use_modified_socket_name(ShaderNode *node)
{
  if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
    return false;
  }

  return true;
}

static ShaderInput *node_find_input_by_name(const blender::bNode &b_node,
                                            ShaderNode *node,
                                            blender::bNodeSocket &b_socket)
{
  using blender::operator""_ustr;
  string name = b_socket.identifier;
  ShaderInput *input = node->input(name.c_str());

  if (!input && node_use_modified_socket_name(node)) {
    /* Different internal name for shader. */
    if (string_startswith(name, "Shader")) {
      string_replace(name, "Shader", "Closure");
    }

    /* Map mix node internal name for shader and procedural texture mix. */
    if (b_node.is_type("ShaderNodeMix"_ustr) || b_node.is_type("TextureNodeMix"_ustr)) {
      if (string_endswith(name, "Factor_Float")) {
        string_replace(name, "Factor_Float", "Factor");
      }
      else if (string_endswith(name, "Factor_Vector")) {
        string_replace(name, "Factor_Vector", "Factor");
      }
      else if (string_endswith(name, "A_Float")) {
        string_replace(name, "A_Float", "A");
      }
      else if (string_endswith(name, "B_Float")) {
        string_replace(name, "B_Float", "B");
      }
      else if (string_endswith(name, "A_Color")) {
        string_replace(name, "A_Color", "A");
      }
      else if (string_endswith(name, "B_Color")) {
        string_replace(name, "B_Color", "B");
      }
      else if (string_endswith(name, "A_Vector")) {
        string_replace(name, "A_Vector", "A");
      }
      else if (string_endswith(name, "B_Vector")) {
        string_replace(name, "B_Vector", "B");
      }
    }

    input = node->input(name.c_str());

    if (!input) {
      /* Different internal numbering of two sockets with same name.
       * Note that the Blender convention for unique socket names changed
       * from . to _ at some point, so we check both to handle old files. */
      if (string_endswith(name, "_001")) {
        string_replace(name, "_001", "2");
      }
      else if (string_endswith(name, ".001")) {
        string_replace(name, ".001", "2");
      }
      else if (string_endswith(name, "_002")) {
        string_replace(name, "_002", "3");
      }
      else if (string_endswith(name, ".002")) {
        string_replace(name, ".002", "3");
      }
      else {
        name += "1";
      }

      input = node->input(name.c_str());
    }
  }

  return input;
}

static ShaderOutput *node_find_output_by_name(blender::bNode &b_node,
                                              ShaderNode *node,
                                              blender::bNodeSocket &b_socket)
{
  using blender::operator""_ustr;
  string name = b_socket.identifier;
  ShaderOutput *output = node->output(name.c_str());

  if (!output && node_use_modified_socket_name(node)) {
    /* Different internal name for shader. */
    if (name == "Shader") {
      name = "Closure";
      output = node->output(name.c_str());
    }
    /* Map internal name for shader and procedural texture mix. */
    if (b_node.is_type("ShaderNodeMix"_ustr) || b_node.is_type("TextureNodeMix"_ustr)) {
      if (string_endswith(name, "Result_Float")) {
        string_replace(name, "Result_Float", "Result");
        output = node->output(name.c_str());
      }
      else if (string_endswith(name, "Result_Color")) {
        string_replace(name, "Result_Color", "Result");
        output = node->output(name.c_str());
      }
      else if (string_endswith(name, "Result_Vector")) {
        string_replace(name, "Result_Vector", "Result");
        output = node->output(name.c_str());
      }
    }
    else if (b_node.is_type("FunctionNodeInputVector"_ustr)) {
      /* FunctionNodeInputVector has an output called "Vector", and it uses ColorNode Cycles node
       * that has an output called "Color". */
      if (name == "Vector") {
        name = "Color";
        output = node->output(name.c_str());
      }
    }
  }

  return output;
}

static void add_nodes(Scene *scene,
                      blender::RenderEngine &b_engine,
                      blender::Main &b_data,
                      blender::Scene &b_scene,
                      blender::Depsgraph &b_depsgraph,
                      ShaderGraph *graph,
                      blender::bNodeTree &b_ntree,
                      const ProxyMap &proxy_input_map,
                      const ProxyMap &proxy_output_map);

/* -------------------------------------------------------------------- */
/** \name Texture Node Tree lowering for Cycles


 * \{ */

static int tex_count_sockets(const blender::ListBaseT<blender::bNodeSocket> &list)
{
  int count = 0;
  for (const blender::bNodeSocket &s : list) {
    (void)s;
    count++;
  }
  return count;
}

enum class TVKind : uint8_t { Float, Vector, Color };

struct TVal {
  TVKind kind = TVKind::Float;
  ShaderOutput *value = nullptr;
  ShaderOutput *alpha = nullptr;
};

class TexTreeLower {
 public:
  TexTreeLower(Scene *scene,
               blender::RenderEngine &b_engine,
               blender::Main &b_data,
               blender::Scene &b_scene,
               ShaderGraph *graph,
               PtrInputMap &input_map,
               const blender::Tex *root_texture,
               const blender::bNode *consumer,
               blender::ID &b_id)
      : scene_(scene),
        b_engine_(b_engine),
        b_data_(b_data),
        b_scene_(b_scene),
        graph_(graph),
        input_map_(input_map),
        root_texture_(root_texture),
        consumer_(consumer),
        b_id_(b_id)
  {
  }

  bool failed() const { return failed_; }
  const std::string &error() const { return error_; }

  ShaderOutput *float_const(const float v)
  {
    auto it = float_consts_.find(v);
    if (it != float_consts_.end()) {
      return it->second;
    }
    ValueNode *node = graph_->create_node<ValueNode>();
    node->set_value(v);
    return float_consts_[v] = node->outputs[0];
  }

  ShaderOutput *vector_const(const float3 v)
  {
    return combine_xyz(float_const(v.x), float_const(v.y), float_const(v.z));
  }

  ShaderOutput *combine_xyz(ShaderOutput *x, ShaderOutput *y, ShaderOutput *z)
  {
    CombineXYZNode *node = graph_->create_node<CombineXYZNode>();
    graph_->connect(x ? x : float_const(0.0f), node->inputs[0]);
    graph_->connect(y ? y : float_const(0.0f), node->inputs[1]);
    graph_->connect(z ? z : float_const(0.0f), node->inputs[2]);
    return node->outputs[0];
  }

  void separate_xyz(ShaderOutput *v, ShaderOutput *&x, ShaderOutput *&y, ShaderOutput *&z)
  {
    if (v == nullptr) {
      x = y = z = float_const(0.0f);
      return;
    }
    SeparateXYZNode *node = graph_->create_node<SeparateXYZNode>();
    graph_->connect(v, node->inputs[0]);
    x = node->outputs[0];
    y = node->outputs[1];
    z = node->outputs[2];
  }

  ShaderOutput *vector_x(ShaderOutput *v)
  {
    ShaderOutput *x, *y, *z;
    separate_xyz(v, x, y, z);
    return x;
  }

  MathNode *math(NodeMathType type,
                 ShaderOutput *a,
                 ShaderOutput *b = nullptr,
                 ShaderOutput *c = nullptr,
                 const bool clamp = false)
  {
    MathNode *node = graph_->create_node<MathNode>();
    node->set_math_type(type);
    node->set_use_clamp(clamp);
    if (a) {
      graph_->connect(a, node->inputs[0]);
    }
    if (b) {
      graph_->connect(b, node->inputs[1]);
    }
    if (c) {
      graph_->connect(c, node->inputs[2]);
    }
    return node;
  }

  ShaderOutput *math_out(NodeMathType type,
                         ShaderOutput *a,
                         ShaderOutput *b = nullptr,
                         ShaderOutput *c = nullptr,
                         const bool clamp = false)
  {
    return math(type, a, b, c, clamp)->outputs[0];
  }

  VectorMathNode *vec_math(NodeVectorMathType type, ShaderOutput *a, ShaderOutput *b = nullptr)
  {
    VectorMathNode *node = graph_->create_node<VectorMathNode>();
    node->set_math_type(type);
    if (a) {
      graph_->connect(a, node->inputs[0]);
    }
    if (b) {
      graph_->connect(b, node->inputs[1]);
    }
    return node;
  }

  VectorMathNode *vec_math(NodeVectorMathType type,
                           ShaderOutput *a,
                           ShaderOutput *b,
                           ShaderOutput *c)
  {
    VectorMathNode *node = graph_->create_node<VectorMathNode>();
    node->set_math_type(type);
    if (a) {
      graph_->connect(a, node->inputs[0]);
    }
    if (b) {
      graph_->connect(b, node->inputs[1]);
    }
    if (c) {
      graph_->connect(c, node->inputs[2]);
    }
    return node;
  }

  ShaderOutput *vec_mul_scalar(ShaderOutput *v, ShaderOutput *s)
  {
    return vec_math(NODE_VECTOR_MATH_MULTIPLY, v, combine_xyz(s, s, s))->output("Vector");
  }

  ShaderOutput *mix_float(ShaderOutput *fac, ShaderOutput *a, ShaderOutput *b)
  {
    MixFloatNode *node = graph_->create_node<MixFloatNode>();
    node->set_use_clamp(false);
    graph_->connect(fac, node->inputs[0]);
    graph_->connect(a, node->inputs[1]);
    graph_->connect(b, node->inputs[2]);
    return node->outputs[0];
  }

  ShaderOutput *clamp_float(ShaderOutput *v, const float min_v, const float max_v)
  {
    return math_out(NODE_MATH_MINIMUM,
                    math_out(NODE_MATH_MAXIMUM, v, float_const(min_v)),
                    float_const(max_v));
  }

  ShaderOutput *clamp_vector(ShaderOutput *v, const float min_v, const float max_v)
  {
    ShaderOutput *hi = vec_math(NODE_VECTOR_MATH_MAXIMUM, v, vector_const(make_float3(min_v)))->output("Vector");
    return vec_math(NODE_VECTOR_MATH_MINIMUM, hi, vector_const(make_float3(max_v)))->output("Vector");
  }

  ShaderOutput *rgb_mean(ShaderOutput *v)
  {
    return vec_math(NODE_VECTOR_MATH_DOT_PRODUCT,
                    v,
                    vector_const(make_float3(1.0f / 3.0f)))->output("Value");
  }

  TVal float_val(ShaderOutput *v) { return TVal{TVKind::Float, v, nullptr}; }
  TVal vector_val(ShaderOutput *v) { return TVal{TVKind::Vector, v, nullptr}; }
  TVal color_val(ShaderOutput *v, ShaderOutput *a = nullptr)
  {
    return TVal{TVKind::Color, v, a};
  }

  ShaderOutput *alpha_or_one(const TVal &v)
  {
    return (v.kind == TVKind::Color && v.alpha) ? v.alpha : float_const(1.0f);
  }

  TVal coerce(const TVal &v, const short socket_type)
  {
    if (socket_type == blender::SOCK_FLOAT) {
      return float_val(as_float_target(v));
    }
    if (socket_type == blender::SOCK_VECTOR) {
      return as_vector(v);
    }
    return as_color(v);
  }

  TVal as_vector(const TVal &v)
  {
    if (v.kind == TVKind::Vector) {
      return v;
    }
    if (v.kind == TVKind::Float) {
      return vector_val(combine_xyz(v.value, v.value, v.value));
    }
    return vector_val(v.value);
  }

  TVal as_color(const TVal &v)
  {
    if (v.kind == TVKind::Color) {
      return v;
    }
    if (v.kind == TVKind::Float) {
      return color_val(combine_xyz(v.value, v.value, v.value), nullptr);
    }
    /* Vector -> Color remaps *0.5 + 0.5 (classic Texture Editor semantics). */
    ShaderOutput *mul = vec_mul_scalar(v.value, float_const(0.5f));
    ShaderOutput *add = vec_math(NODE_VECTOR_MATH_ADD,
                                 mul,
                                 vector_const(make_float3(0.5f)))->output("Vector");
    return color_val(add, nullptr);
  }

  ShaderOutput *as_float_input(const TVal &v)
  {
    if (v.kind == TVKind::Float) {
      return v.value;
    }
    return vector_x(v.value);
  }

  ShaderOutput *as_float_target(const TVal &v)
  {
    if (v.kind == TVKind::Float) {
      return v.value;
    }
    if (v.kind == TVKind::Color) {
      return rgb_mean(v.value);
    }
    return vector_x(v.value);
  }

  TVal constant_from_socket(const blender::bNodeSocket &sock)
  {
    if (sock.default_value == nullptr) {
      if (sock.type == blender::SOCK_VECTOR) {
        return vector_val(vector_const(make_float3(0.0f)));
      }
      if (sock.type == blender::SOCK_RGBA) {
        return color_val(vector_const(make_float3(0.0f)));
      }
      return float_val(float_const(0.0f));
    }
    switch (sock.type) {
      case blender::SOCK_FLOAT: {
        const auto &v = *sock.default_value_typed<blender::bNodeSocketValueFloat>();
        return float_val(float_const(v.value));
      }
      case blender::SOCK_VECTOR: {
        const auto &v = *sock.default_value_typed<blender::bNodeSocketValueVector>();
        return vector_val(vector_const(make_float3(v.value[0], v.value[1], v.value[2])));
      }
      case blender::SOCK_RGBA: {
        const auto &v = *sock.default_value_typed<blender::bNodeSocketValueRGBA>();
        ShaderOutput *rgb = vector_const(make_float3(v.value[0], v.value[1], v.value[2]));
        ShaderOutput *a = (v.value[3] == 1.0f) ? nullptr : float_const(v.value[3]);
        return color_val(rgb, a);
      }
      default:
        return float_val(float_const(0.0f));
    }
  }

  ConvertNode *proxy_for_consumer_socket(const blender::bNodeSocket &bsock)
  {
    auto it = consumer_proxies_.find(&bsock);
    if (it != consumer_proxies_.end()) {
      return it->second;
    }
    const SocketType::Type type = convert_socket_type(bsock);
    ConvertNode *proxy = graph_->create_node<ConvertNode>(type, type, true);
    input_map_.emplace(const_cast<blender::bNodeSocket *>(&bsock), proxy->inputs[0]);
    set_default_value(proxy->inputs[0], const_cast<blender::bNodeSocket &>(bsock), b_data_, b_id_);
    consumer_proxies_[&bsock] = proxy;
    return proxy;
  }

  ShaderOutput *root_coordinate()
  {
    if (consumer_ != nullptr && consumer_->inputs.first() != nullptr) {
      const blender::bNodeSocket *vec_sock = consumer_->inputs.first();
      const blender::bNodeLink *link = vec_sock->link;
      if (link != nullptr && !(link->flag & blender::NODE_LINK_MUTED) &&
          link->fromnode != nullptr && link->fromsock != nullptr)
      {
        ConvertNode *proxy = proxy_for_consumer_socket(*vec_sock);
        return proxy->outputs[0];
      }
    }
    TextureCoordinateNode *tc = graph_->create_node<TextureCoordinateNode>();
    return tc->output("UV");
  }

  TVal resolve_input(const blender::bNode &owner,
                     const blender::bNodeSocket *sock,
                     ShaderOutput *coord,
                     const bool allow_params)
  {
    if (sock == nullptr) {
      return float_val(float_const(0.0f));
    }
    const blender::bNodeLink *link = sock->link;
    if (link != nullptr && !(link->flag & blender::NODE_LINK_MUTED) && link->fromnode != nullptr &&
        link->fromsock != nullptr && (link->flag & blender::NODE_LINK_VALID))
    {
      return lower_output(*link->fromnode, *link->fromsock, coord, allow_params);
    }
    (void)owner;
    return constant_from_socket(*sock);
  }

  TVal lower_input_index(const blender::bNode &node,
                         const int index,
                         ShaderOutput *coord,
                         const bool allow_params)
  {
    int i = 0;
    for (const blender::bNodeSocket &sock : node.inputs) {
      if (i == index) {
        return resolve_input(node, &sock, coord, allow_params);
      }
      i++;
    }
    return float_val(float_const(0.0f));
  }

  TVal lower_output(const blender::bNode &node,
                    const blender::bNodeSocket &outsock,
                    ShaderOutput *coord,
                    const bool allow_params)
  {
    if (node.is_muted() || node.is_reroute()) {
      const blender::bNodeSocket *internal = outsock.runtime ? outsock.runtime->internal_link_input :
                                                               nullptr;
      if (internal == nullptr && node.is_reroute()) {
        internal = static_cast<const blender::bNodeSocket *>(node.inputs.first());
      }
      if (internal != nullptr) {
        return resolve_input(node, internal, coord, allow_params);
      }
      return constant_from_socket(outsock);
    }
    if (STREQ(node.idname, "TextureNodeParameter")) {
      return lower_parameter(node, outsock, allow_params);
    }
    const int out_index = [&]() {
      int i = 0;
      for (const blender::bNodeSocket &s : node.outputs) {
        if (&s == &outsock) {
          return i;
        }
        i++;
      }
      return 0;
    }();

    const Key key{&node, out_index, coord, allow_params, current_context_};
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      return it->second;
    }
    const std::vector<TVal> values = lower_node(node, coord, allow_params);
    int i = 0;
    for (const blender::bNodeSocket &s : node.outputs) {
      TVal v = (i < int(values.size())) ? values[i] : float_val(float_const(0.0f));
      v = coerce(v, s.type);
      if (!failed_) {
        cache_[Key{&node, i, coord, allow_params, current_context_}] = v;
      }
      i++;
    }
    auto found = cache_.find(key);
    return (found != cache_.end()) ? found->second : float_val(float_const(0.0f));
  }

  TVal lower_parameter(const blender::bNode &node,
                       const blender::bNodeSocket &outsock,
                       const bool allow_params)
  {
    const blender::bNodeSocket *param_sock = node.outputs.first();
    if (allow_params && consumer_ != nullptr) {
      const blender::bNodeSocket *consumer_sock = nullptr;
      for (const blender::bNodeSocket &s : consumer_->inputs) {
        if (&s != consumer_->inputs.first() && atoi(s.identifier) == node.identifier) {
          consumer_sock = &s;
          break;
        }
      }
      if (consumer_sock != nullptr) {
        ConvertNode *proxy = proxy_for_consumer_socket(*consumer_sock);
        ShaderOutput *out = proxy->outputs[0];
        TVal raw_val;
        if (consumer_sock->type == blender::SOCK_RGBA) {
          raw_val = color_val(out, nullptr);
        }
        else if (consumer_sock->type == blender::SOCK_VECTOR) {
          raw_val = vector_val(out);
        }
        else {
          raw_val = float_val(out);
        }
        const TVal val = coerce(raw_val, consumer_sock->type);
        /* For color parameters, track the socket default alpha when unlinked. */
        if (val.kind == TVKind::Color && consumer_sock->default_value != nullptr &&
            consumer_sock->type == blender::SOCK_RGBA &&
            (consumer_sock->link == nullptr ||
             (consumer_sock->link->flag & blender::NODE_LINK_MUTED)))
        {
          const auto &dv = *consumer_sock->default_value_typed<blender::bNodeSocketValueRGBA>();
          TVal c = val;
          c.alpha = (dv.value[3] == 1.0f) ? nullptr : float_const(dv.value[3]);
          return coerce(c, outsock.type);
        }
        return coerce(val, outsock.type);
      }
    }
    (void)param_sock;
    return constant_from_socket(outsock);
  }

  void fail(const std::string &msg)
  {
    if (!failed_) {
      failed_ = true;
      error_ = msg;
    }
  }

  TextureClassicNode *create_classic(const int variant)
  {
    TextureClassicNode *node = graph_->create_node<TextureClassicNode>();
    node->set_variant(variant);
    return node;
  }

  void set_classic_from_tex(TextureClassicNode *cls, const blender::Tex &tex)
  {
    cls->set_noise_basis(int(tex.noisebasis));
    cls->set_noise_basis2(int(tex.noisebasis2));
    cls->set_noise_type(int(tex.noisetype));
    cls->set_noise_depth(int(tex.noisedepth));
    cls->set_stype(int(tex.stype));
    cls->set_vn_distm(int(tex.vn_distm));
    cls->set_vn_coltype(int(tex.vn_coltype));
    cls->set_contrast(tex.contrast);
    cls->set_bright(tex.bright);
    cls->set_saturation(tex.saturation);
    cls->set_rfac(tex.rfac);
    cls->set_gfac(tex.gfac);
    cls->set_bfac(tex.bfac);
    cls->set_turbul(tex.turbul);
    cls->set_dist_amount(tex.dist_amount);
    cls->set_vn_w1(tex.vn_w1);
    cls->set_vn_w2(tex.vn_w2);
    cls->set_vn_w3(tex.vn_w3);
    cls->set_vn_w4(tex.vn_w4);
    cls->set_vn_mexp(tex.vn_mexp);
    cls->set_ns_outscale(tex.ns_outscale);
    cls->set_mg_H(tex.mg_H);
    cls->set_mg_lacunarity(tex.mg_lacunarity);
    cls->set_mg_octaves(tex.mg_octaves);
    cls->set_mg_offset(tex.mg_offset);
    cls->set_mg_gain(tex.mg_gain);
    int flags = 0;
    if (tex.flag & blender::TEX_NO_CLAMP) flags |= 1;
    if (tex.flag & blender::TEX_FLIPBLEND) flags |= 2;
    cls->set_flags(flags);
    /* TEX_TILE_* are macros (not namespaced), so they cannot be qualified. */
    const bool tile_on = (tex.tile_flags & TEX_TILE_ON) != 0;
    cls->set_tile_x((tile_on && (tex.tile_flags & TEX_TILE_X_OFF) == 0) ? 1 : 0);
    cls->set_tile_y((tile_on && (tex.tile_flags & TEX_TILE_Y_OFF) == 0) ? 1 : 0);
  }

  std::vector<TVal> lower_modern_node(const blender::bNode &node,
                                      ShaderOutput *coord,
                                      const bool allow_params)
  {
    using namespace blender;
    const int out_count = tex_count_sockets(node.outputs);
    std::vector<TVal> outs(out_count, float_val(float_const(0.0f)));
    if (node.storage == nullptr && node.type_legacy != TEX_NODE_MODERN_WHITE_NOISE &&
        node.type_legacy != TEX_NODE_MODERN_VECTORMATH)
    {
      fail("Missing procedural texture parameters");
      return outs;
    }

    int tile_flags = 0;
    if (node.type_legacy >= TEX_NODE_MODERN_NOISE &&
        node.type_legacy <= TEX_NODE_MODERN_CHECKER)
    {
      if (node.storage != nullptr) {
        tile_flags = int(uint8_t(static_cast<const NodeTexBase *>(node.storage)->tile_flags));
      }
      else if (node.type_legacy == TEX_NODE_MODERN_WHITE_NOISE) {
        tile_flags = node.custom2;
      }
    }
    const int tile_axes = (tile_flags & TEX_TILE_ON) ? ((~tile_flags >> 1) & 7) : 0;

    auto make_tex_node = [&]() -> ShaderNode * {
      ShaderNode *cnode = nullptr;
      switch (node.type_legacy) {
        case TEX_NODE_MODERN_GRADIENT: {
          const auto &storage = *static_cast<const NodeTexGradient *>(node.storage);
          GradientTextureNode *gradient = graph_->create_node<GradientTextureNode>();
          gradient->set_gradient_type((NodeGradientType)storage.gradient_type);
          gradient->set_tile_axes(tile_axes);
          get_tex_mapping(gradient, &storage.base.tex_mapping);
          cnode = gradient;
          break;
        }
        case TEX_NODE_MODERN_VORONOI: {
          const auto &storage = *static_cast<const NodeTexVoronoi *>(node.storage);
          VoronoiTextureNode *voronoi = graph_->create_node<VoronoiTextureNode>();
          const int flags = storage.base.tile_flags;
          const int dim_mask = storage.dimensions == 1 ? 0 :
                               (storage.dimensions == 2 ? 3 : 7);
          voronoi->set_tile_axes((flags & TEX_TILE_ON) ? ((~flags >> 1) & dim_mask) : 0);
          voronoi->set_dimensions(storage.dimensions);
          voronoi->set_feature((NodeVoronoiFeature)storage.feature);
          voronoi->set_metric((NodeVoronoiDistanceMetric)storage.distance);
          voronoi->set_use_normalize(storage.normalize);
          get_tex_mapping(voronoi, &storage.base.tex_mapping);
          cnode = voronoi;
          break;
        }
        case TEX_NODE_MODERN_MAGIC: {
          const auto &storage = *static_cast<const NodeTexMagic *>(node.storage);
          MagicTextureNode *magic = graph_->create_node<MagicTextureNode>();
          magic->set_depth(storage.depth);
          magic->set_tile_axes(tile_axes);
          get_tex_mapping(magic, &storage.base.tex_mapping);
          cnode = magic;
          break;
        }
        case TEX_NODE_MODERN_WAVE: {
          const auto &storage = *static_cast<const NodeTexWave *>(node.storage);
          WaveTextureNode *wave = graph_->create_node<WaveTextureNode>();
          wave->set_wave_type((NodeWaveType)storage.wave_type);
          wave->set_bands_direction((NodeWaveBandsDirection)storage.bands_direction);
          wave->set_rings_direction((NodeWaveRingsDirection)storage.rings_direction);
          wave->set_profile((NodeWaveProfile)storage.wave_profile);
          wave->set_tile_axes(tile_axes);
          get_tex_mapping(wave, &storage.base.tex_mapping);
          cnode = wave;
          break;
        }
        case TEX_NODE_MODERN_CHECKER: {
          const auto &storage = *static_cast<const NodeTexChecker *>(node.storage);
          CheckerTextureNode *checker = graph_->create_node<CheckerTextureNode>();
          checker->set_tile_axes(tile_axes);
          get_tex_mapping(checker, &storage.base.tex_mapping);
          cnode = checker;
          break;
        }
        case TEX_NODE_MODERN_BRICK: {
          const auto &storage = *static_cast<const NodeTexBrick *>(node.storage);
          BrickTextureNode *brick = graph_->create_node<BrickTextureNode>();
          brick->set_offset(storage.offset);
          brick->set_offset_frequency(storage.offset_freq);
          brick->set_squash(storage.squash);
          brick->set_squash_frequency(storage.squash_freq);
          brick->set_tile_axes(tile_axes & 3);
          get_tex_mapping(brick, &storage.base.tex_mapping);
          cnode = brick;
          break;
        }
        case TEX_NODE_MODERN_NOISE: {
          const auto &storage = *static_cast<const NodeTexNoise *>(node.storage);
          NoiseTextureNode *noise = graph_->create_node<NoiseTextureNode>();
          const int flags = storage.base.tile_flags;
          const int mask = storage.dimensions == 2 ? 3 : storage.dimensions == 1 ? 0 : 7;
          noise->set_tile_axes((flags & TEX_TILE_ON) ? ((~flags >> 1) & mask) : 0);
          noise->set_dimensions(storage.dimensions);
          noise->set_type((NodeNoiseType)storage.type);
          noise->set_use_normalize(storage.normalize);
          get_tex_mapping(noise, &storage.base.tex_mapping);
          cnode = noise;
          break;
        }
        case TEX_NODE_MODERN_GABOR: {
          const auto &storage = *static_cast<const NodeTexGabor *>(node.storage);
          GaborTextureNode *gabor = graph_->create_node<GaborTextureNode>();
          gabor->set_type((NodeGaborType)storage.type);
          gabor->set_tile_axes((storage.type == SHD_GABOR_TYPE_2D) ? (tile_axes & 3) : tile_axes);
          get_tex_mapping(gabor, &storage.base.tex_mapping);
          cnode = gabor;
          break;
        }
        case TEX_NODE_MODERN_WHITE_NOISE: {
          WhiteNoiseTextureNode *white_noise = graph_->create_node<WhiteNoiseTextureNode>();
          white_noise->set_dimensions(node.custom1);
          const int wn_dims = int(node.custom1);
          const int wn_mask = wn_dims == 1 ? 0 : (wn_dims == 2 ? 3 : 7);
          white_noise->set_tile_axes((tile_flags & TEX_TILE_ON) ?
                                         ((~tile_flags >> 1) & wn_mask) :
                                         0);
          cnode = white_noise;
          break;
        }
        case TEX_NODE_MODERN_VECTORMATH: {
          VectorMathNode *vm = graph_->create_node<VectorMathNode>();
          vm->set_math_type((NodeVectorMathType)node.custom1);
          cnode = vm;
          break;
        }
        case TEX_NODE_MODERN_MIX: {
          const auto &storage = *static_cast<const NodeShaderMix *>(node.storage);
          if (storage.data_type == SOCK_VECTOR) {
            if (storage.factor_mode == NODE_MIX_MODE_UNIFORM) {
              MixVectorNode *mix = graph_->create_node<MixVectorNode>();
              mix->set_use_clamp(storage.clamp_factor);
              cnode = mix;
            }
            else {
              MixVectorNonUniformNode *mix =
                  graph_->create_node<MixVectorNonUniformNode>();
              mix->set_use_clamp(storage.clamp_factor);
              cnode = mix;
            }
          }
          else if (storage.data_type == SOCK_RGBA) {
            MixColorNode *mix = graph_->create_node<MixColorNode>();
            mix->set_blend_type((NodeMix)storage.blend_type);
            mix->set_use_clamp(storage.clamp_factor);
            mix->set_use_clamp_result(storage.clamp_result);
            cnode = mix;
          }
          else {
            MixFloatNode *mix = graph_->create_node<MixFloatNode>();
            mix->set_use_clamp(storage.clamp_factor);
            cnode = mix;
          }
          break;
        }
        default:
          break;
      }
      return cnode;
    };

    ShaderNode *first_node = make_tex_node();
    if (first_node == nullptr) {
      fail("Unsupported procedural texture");
      return outs;
    }

    struct Binding {
      const bNodeSocket *sock = nullptr;
      ShaderOutput *out = nullptr;
      bool is_vector = false;
    };
    std::vector<Binding> bindings;
    ShaderOutput *base_vector = coord;
    for (const bNodeSocket &sock : node.inputs) {
      if (sock.flag & SOCK_UNAVAIL) {
        continue;
      }
      if (node_find_input_by_name(node, first_node, const_cast<bNodeSocket &>(sock)) == nullptr) {
        continue;
      }
      const bool linked = sock.link != nullptr && !(sock.link->flag & NODE_LINK_MUTED) &&
                          (sock.link->flag & NODE_LINK_VALID);
      const bool implicit_procedural = node.type_legacy >= TEX_NODE_MODERN_NOISE &&
                                       node.type_legacy <= TEX_NODE_MODERN_CHECKER;
      const bool is_vector = sock.type == SOCK_VECTOR && STREQ(sock.identifier, "Vector");
      TVal v;
      if (!linked && is_vector && implicit_procedural) {
        v = vector_val(coord);
      }
      else {
        v = resolve_input(node, &sock, coord, allow_params);
      }
      Binding b;
      b.sock = &sock;
      b.is_vector = is_vector;
      if (is_vector) {
        base_vector = as_vector(v).value;
      }
      else if (sock.type == SOCK_FLOAT) {
        b.out = as_float_input(v);
      }
      else if (sock.type == SOCK_VECTOR) {
        b.out = as_vector(v).value;
      }
      else {
        b.out = as_color(v).value;
      }
      bindings.push_back(b);
    }

    auto connect_node_inputs = [&](ShaderNode *cnode, ShaderOutput *vector_out) {
      for (const Binding &b : bindings) {
        ShaderInput *input = node_find_input_by_name(
            node, cnode, const_cast<bNodeSocket &>(*b.sock));
        if (input == nullptr) {
          continue;
        }
        ShaderOutput *out = b.is_vector ? vector_out : b.out;
        if (out != nullptr) {
          graph_->connect(out, input);
        }
      }
    };

    connect_node_inputs(first_node, base_vector);
    int i = 0;
    for (const bNodeSocket &sock : node.outputs) {
      ShaderOutput *out = node_find_output_by_name(
          const_cast<bNode &>(node), first_node, const_cast<bNodeSocket &>(sock));
      if (out == nullptr) {
        outs[i] = float_val(float_const(0.0f));
      }
      else if (sock.type == SOCK_FLOAT) {
        outs[i] = float_val(out);
      }
      else if (sock.type == SOCK_VECTOR) {
        outs[i] = vector_val(out);
      }
      else {
        outs[i] = color_val(out, nullptr);
      }
      i++;
    }
    return outs;
  }

  std::vector<TVal> lower_node(const blender::bNode &node,
                               ShaderOutput *coord,
                               const bool allow_params)
  {
    using namespace blender;
    const int out_count = tex_count_sockets(node.outputs);
    std::vector<TVal> outs;
    outs.resize(out_count);
    auto zero_outs = [&]() {
      int i = 0;
      for (const blender::bNodeSocket &s : node.outputs) {
        outs[i++] = coerce(float_val(float_const(0.0f)), s.type);
      }
      return outs;
    };
    auto in = [&](const int i) { return lower_input_index(node, i, coord, allow_params); };

    if (node.is_group_input()) {
      if (!group_stack_.empty()) {
        const GroupCtx &ctx = group_stack_.back();
        int i = 0;
        for (const blender::bNodeSocket &s : node.outputs) {
          outs[i] = (i < int(ctx.inputs.size())) ? coerce(ctx.inputs[i], s.type) :
                                                   constant_from_socket(s);
          i++;
        }
        return outs;
      }
      return zero_outs();
    }
    if (node.is_group_output()) {
      int i = 0;
      for (const blender::bNodeSocket &s : node.outputs) {
        outs[i++] = constant_from_socket(s);
      }
      return outs;
    }
    if (node.type_legacy >= TEX_NODE_MODERN_FIRST &&
        node.type_legacy < TEX_NODE_MODERN_MAX)
    {
      return lower_modern_node(node, coord, allow_params);
    }
    if (node.is_group()) {
      blender::bNodeTree *ngroup = id_cast<blender::bNodeTree *>(node.id);
      if (ngroup == nullptr) {
        fail("Group node has no node tree");
        return zero_outs();
      }
      for (const GroupCtx &g : group_stack_) {
        if (g.tree == ngroup) {
          fail("Recursive texture dependency (group)");
          return zero_outs();
        }
      }
      BKE_ntree_update_after_single_tree_change(*G.main, *ngroup);
      ngroup->ensure_topology_cache();
      GroupCtx ctx;
      ctx.tree = ngroup;
      ctx.group_node = &node;
      for (const blender::bNodeSocket &s : node.inputs) {
        ctx.inputs.push_back(resolve_input(node, &s, coord, allow_params));
      }
      group_stack_.push_back(std::move(ctx));
      const void *prev_context = current_context_;
      current_context_ = &node;
      const blender::bNode *group_out = ngroup->group_output_node();
      int i = 0;
      for (const blender::bNodeSocket &s : node.outputs) {
        if (group_out != nullptr && i < tex_count_sockets(group_out->inputs)) {
          int idx = 0;
          for (const blender::bNodeSocket &in_s : group_out->inputs) {
            if (idx == i) {
              outs[i] = coerce(resolve_input(*group_out, &in_s, coord, false), s.type);
              break;
            }
            idx++;
          }
        }
        else {
          outs[i] = constant_from_socket(s);
        }
        i++;
      }
      current_context_ = prev_context;
      group_stack_.pop_back();
      return outs;
    }

    switch (node.type_legacy) {
      case TEX_NODE_PATTERN: {
        /* Pattern generator: mirrors the cell fields of `node_texture_pattern.cc` and the GLSL
         * emitted by `node_texture_gpu.cc` using shared Cycles math nodes. */
        const blender::bNodeSocket *coord_sock = node.inputs.first();
        const blender::bNodeLink *coord_link = coord_sock != nullptr ? coord_sock->link : nullptr;
        const bool coord_linked = coord_link != nullptr &&
                                  !(coord_link->flag & blender::NODE_LINK_MUTED) &&
                                  (coord_link->flag & blender::NODE_LINK_VALID) &&
                                  coord_link->fromnode != nullptr &&
                                  coord_link->fromsock != nullptr;
        ShaderOutput *pattern_co = coord_linked ? as_vector(in(0)).value : coord;
        const int kind = std::clamp(
            int(node.custom1), 0, int(blender::TEX_PATTERN_MAX) - 1);

        ShaderOutput *cx, *cy, *cz_unused;
        separate_xyz(pattern_co, cx, cy, cz_unused);
        ShaderOutput *rx = as_float_input(in(1));
        ShaderOutput *ry = as_float_input(in(2));
        ShaderOutput *offset = as_float_input(in(3));
        ShaderOutput *width = as_float_input(in(4));
        ShaderOutput *soft = as_float_input(in(5));

        auto floor_out = [&](ShaderOutput *v) { return math_out(NODE_MATH_FLOOR, v); };
        auto abs_out = [&](ShaderOutput *v) { return math_out(NODE_MATH_ABSOLUTE, v); };
        auto even_count = [&](ShaderOutput *r) {
          ShaderOutput *scaled = math_out(NODE_MATH_MULTIPLY, r, float_const(0.5f));
          ShaderOutput *shifted = math_out(NODE_MATH_ADD, scaled, float_const(0.5f));
          ShaderOutput *clamped = clamp_float(floor_out(shifted), 1.0f, 32.0f);
          return math_out(NODE_MATH_MULTIPLY, clamped, float_const(2.0f));
        };
        auto odd_count = [&](ShaderOutput *r) {
          ShaderOutput *shifted = math_out(NODE_MATH_ADD, r, float_const(0.5f));
          return clamp_float(floor_out(shifted), 1.0f, 64.0f);
        };

        ShaderOutput *nx = (kind == blender::TEX_PATTERN_CHECKER) ? even_count(rx) :
                                                                    odd_count(rx);
        ShaderOutput *ny = (kind == blender::TEX_PATTERN_CHECKER ||
                            kind == blender::TEX_PATTERN_BRICKS) ?
                               even_count(ry) :
                               odd_count(ry);
        ShaderOutput *qx = math_out(NODE_MATH_MULTIPLY,
                                    math_out(NODE_MATH_MULTIPLY, cx, float_const(0.5f)),
                                    nx);
        ShaderOutput *qy = math_out(NODE_MATH_MULTIPLY,
                                    math_out(NODE_MATH_MULTIPLY, cy, float_const(0.5f)),
                                    ny);

        ShaderOutput *soft_safe = math_out(NODE_MATH_MAXIMUM, soft, float_const(1.0e-6f));
        ShaderOutput *is_soft = math_out(NODE_MATH_GREATER_THAN, soft, float_const(1.0e-6f));

        /* Shared edge smoothing: hard step when Softness <= 1e-6, smoothstep band otherwise. */
        auto smooth_edge = [&](ShaderOutput *d) {
          ShaderOutput *hard = math_out(NODE_MATH_GREATER_THAN, d, float_const(0.0f));
          ShaderOutput *t = clamp_float(
              math_out(NODE_MATH_ADD,
                       math_out(NODE_MATH_DIVIDE, d, soft_safe),
                       float_const(0.5f)),
              0.0f,
              1.0f);
          ShaderOutput *t2 = math_out(NODE_MATH_MULTIPLY, t, t);
          ShaderOutput *smooth = math_out(
              NODE_MATH_MULTIPLY,
              t2,
              math_out(NODE_MATH_SUBTRACT,
                       float_const(3.0f),
                       math_out(NODE_MATH_MULTIPLY, float_const(2.0f), t)));
          return math_out(NODE_MATH_MULTIPLY_ADD,
                          is_soft,
                          math_out(NODE_MATH_SUBTRACT, smooth, hard),
                          hard);
        };

        if (kind >= blender::TEX_PATTERN_STRIPES) {
          /* GEN08 advanced periodic families: mirrors `evaluate_advanced` in
           * `node_texture_pattern.cc` and the GLSL emitted by `node_texture_gpu.cc`. */
          ShaderOutput *phase = as_float_input(in(6));
          ShaderOutput *orientation = as_float_input(in(7));
          ShaderOutput *contrast_in = as_float_input(in(8));
          auto add = [&](ShaderOutput *a, ShaderOutput *b) {
            return math_out(NODE_MATH_ADD, a, b);
          };
          auto sub = [&](ShaderOutput *a, ShaderOutput *b) {
            return math_out(NODE_MATH_SUBTRACT, a, b);
          };
          auto mul = [&](ShaderOutput *a, ShaderOutput *b) {
            return math_out(NODE_MATH_MULTIPLY, a, b);
          };
          auto min_out = [&](ShaderOutput *a, ShaderOutput *b) {
            return math_out(NODE_MATH_MINIMUM, a, b);
          };
          auto max_out = [&](ShaderOutput *a, ShaderOutput *b) {
            return math_out(NODE_MATH_MAXIMUM, a, b);
          };
          auto fract_out = [&](ShaderOutput *v) { return sub(v, floor_out(v)); };

          ShaderOutput *turns = floor_out(add(mul(orientation, float_const(1.0f / 90.0f)),
                                              float_const(0.5f)));
          ShaderOutput *quarter = sub(
              turns, mul(float_const(4.0f), floor_out(mul(turns, float_const(0.25f)))));
          ShaderOutput *angle = mul(quarter, float_const(1.5707963267948966f));
          ShaderOutput *cs = math_out(NODE_MATH_COSINE, angle);
          ShaderOutput *sn = math_out(NODE_MATH_SINE, angle);
          ShaderOutput *ax = add(mul(cs, qx), mul(sn, qy));
          ShaderOutput *ay = add(mul(mul(float_const(-1.0f), sn), qx), mul(cs, qy));
          ax = add(ax, phase);
          ShaderOutput *fx = fract_out(ax);
          ShaderOutput *fy = fract_out(ay);
          ShaderOutput *aux = sub(fx, float_const(0.5f));
          ShaderOutput *auy = sub(fy, float_const(0.5f));
          ShaderOutput *half_w = mul(float_const(0.5f), clamp_float(width, 0.0f, 1.0f));

          ShaderOutput *result = nullptr;
          if (kind == blender::TEX_PATTERN_MOTIF) {
            const int raw_motif = int(node.custom2);
            const int motif = (raw_motif == int(blender::TEX_SHAPE_CIRCLE) ||
                               raw_motif == int(blender::TEX_SHAPE_DIAMOND) ||
                               raw_motif == int(blender::TEX_SHAPE_HEXAGON) ||
                               raw_motif == int(blender::TEX_SHAPE_STAR) ||
                               raw_motif == int(blender::TEX_SHAPE_CROSS) ||
                               raw_motif == int(blender::TEX_SHAPE_RING) ||
                               raw_motif == int(blender::TEX_SHAPE_CRESCENT) ||
                               raw_motif == int(blender::TEX_SHAPE_ARROW)) ?
                                  raw_motif :
                                  int(blender::TEX_SHAPE_STAR);
            TextureShapeNode *sh = graph_->create_node<TextureShapeNode>();
            sh->set_shape(motif);
            sh->set_tile_flags(0);
            graph_->connect(combine_xyz(aux, auy, float_const(0.0f)), sh->input("Vector"));
            graph_->connect(vector_const(make_float3(0.0f, 0.0f, 0.0f)), sh->input("Position"));
            ShaderOutput *scale = max_out(half_w, float_const(0.05f));
            graph_->connect(combine_xyz(scale, scale, float_const(0.0f)), sh->input("Size"));
            graph_->connect(float_const(0.0f), sh->input("Rotation"));
            graph_->connect(soft, sh->input("Softness"));
            graph_->connect(float_const(6.0f), sh->input("Sides"));
            graph_->connect(float_const(5.0f), sh->input("Points"));
            graph_->connect(float_const(0.5f), sh->input("Inner Radius"));
            graph_->connect(float_const(1.0f), sh->input("Outer Radius"));
            graph_->connect(float_const(0.0f), sh->input("Roundness"));
            graph_->connect(float_const(0.25f), sh->input("Corner Radius"));
            graph_->connect(float_const(0.25f), sh->input("Thickness"));
            graph_->connect(float_const(0.0f), sh->input("Start Angle"));
            graph_->connect(float_const(3.14159265f), sh->input("Sweep Angle"));
            graph_->connect(float_const(0.0f), sh->input("Offset"));
            graph_->connect(float_const(1.0f), sh->input("Falloff"));
            graph_->connect(float_const(1.0f), sh->input("Profile Height"));
            graph_->connect(float_const(2.0f), sh->input("Sharpness"));
            graph_->connect(float_const(0.25f), sh->input("Sigma"));
            graph_->connect(float_const(1.0f), sh->input("Intensity"));
            graph_->connect(float_const(0.0f), sh->input("Phase"));
            graph_->connect(float_const(4.0f), sh->input("Repetitions"));
            graph_->connect(float_const(2.0f), sh->input("Frequency"));
            graph_->connect(float_const(0.25f), sh->input("Amplitude"));
            graph_->connect(float_const(0.5f), sh->input("Contrast"));
            graph_->connect(float_const(0.5f), sh->input("Distribution"));
            graph_->connect(float_const(2.0f), sh->input("Exponent"));
            graph_->connect(float_const(0.15f), sh->input("Bevel Width"));
            graph_->connect(float_const(0.5f), sh->input("Bevel Profile"));
            graph_->connect(float_const(0.6f), sh->input("Head Width"));
            graph_->connect(float_const(0.4f), sh->input("Head Length"));
            graph_->connect(float_const(0.3f), sh->input("Shaft Width"));
            result = sh->output("Mask");
          }
          else {
            ShaderOutput *abs_x = abs_out(aux);
            ShaderOutput *abs_y = abs_out(auy);
            ShaderOutput *grid_d = max_out(sub(half_w, abs_x), sub(half_w, abs_y));
            ShaderOutput *d = float_const(0.0f);
            switch (kind) {
              case blender::TEX_PATTERN_STRIPES: {
                ShaderOutput *d_main = sub(half_w, abs_x);
                ShaderOutput *d_second = sub(mul(float_const(0.35f), half_w),
                                             sub(float_const(0.5f), abs_x));
                d = max_out(d_main, d_second);
                break;
              }
              case blender::TEX_PATTERN_WAVES: {
                ShaderOutput *y0 = mul(
                    float_const(0.25f),
                    math_out(NODE_MATH_SINE,
                             mul(float_const(6.2831853071795865f), fx)));
                d = sub(half_w, abs_out(sub(auy, y0)));
                break;
              }
              case blender::TEX_PATTERN_ZIGZAG: {
                ShaderOutput *tri = sub(mul(float_const(2.0f),
                                            abs_out(sub(mul(float_const(2.0f), fx),
                                                        float_const(1.0f)))),
                                        float_const(1.0f));
                ShaderOutput *y0 = mul(float_const(0.25f), tri);
                d = sub(half_w, abs_out(sub(auy, y0)));
                break;
              }
              case blender::TEX_PATTERN_RETICLE: {
                ShaderOutput *frame_w = mul(float_const(0.25f), half_w);
                ShaderOutput *frame_x = sub(frame_w, sub(float_const(0.5f), abs_x));
                ShaderOutput *frame_y = sub(frame_w, sub(float_const(0.5f), abs_y));
                ShaderOutput *frame = max_out(frame_x, frame_y);
                ShaderOutput *arm = mul(float_const(0.35f), half_w);
                ShaderOutput *cross_h = min_out(sub(arm, abs_x),
                                                sub(float_const(0.25f), abs_y));
                ShaderOutput *cross_v = min_out(sub(float_const(0.25f), abs_x),
                                                sub(arm, abs_y));
                d = max_out(frame, max_out(cross_h, cross_v));
                break;
              }
              case blender::TEX_PATTERN_TRI_GRID: {
                ShaderOutput *sum = add(ax, ay);
                ShaderOutput *fs = fract_out(sum);
                ShaderOutput *edge = min_out(fs, sub(float_const(1.0f), fs));
                ShaderOutput *diag = sub(half_w, edge);
                d = max_out(grid_d, diag);
                break;
              }
              default:
                break;
            }
            result = smooth_edge(d);
          }
          ShaderOutput *c_exp = mul(sub(clamp_float(contrast_in, 0.0f, 1.0f),
                                        float_const(0.5f)),
                                    float_const(4.0f));
          ShaderOutput *c = math_out(NODE_MATH_POWER, float_const(2.0f), c_exp);
          outs[0] = float_val(clamp_float(
              add(float_const(0.5f), mul(sub(result, float_const(0.5f)), c)),
              0.0f,
              1.0f));
          break;
        }

        if (kind == blender::TEX_PATTERN_CHECKER) {
          ShaderOutput *cell_x = floor_out(qx);
          ShaderOutput *cell_y = floor_out(qy);
          ShaderOutput *px = math_out(
              NODE_MATH_SUBTRACT,
              cell_x,
              math_out(NODE_MATH_MULTIPLY,
                       float_const(2.0f),
                       floor_out(math_out(NODE_MATH_MULTIPLY, cell_x, float_const(0.5f)))));
          ShaderOutput *py = math_out(
              NODE_MATH_SUBTRACT,
              cell_y,
              math_out(NODE_MATH_MULTIPLY,
                       float_const(2.0f),
                       floor_out(math_out(NODE_MATH_MULTIPLY, cell_y, float_const(0.5f)))));
          ShaderOutput *ux = math_out(
              NODE_MATH_SUBTRACT,
              math_out(NODE_MATH_SUBTRACT, qx, cell_x),
              float_const(0.5f));
          ShaderOutput *uy = math_out(
              NODE_MATH_SUBTRACT,
              math_out(NODE_MATH_SUBTRACT, qy, cell_y),
              float_const(0.5f));
          ShaderOutput *edge = math_out(
              NODE_MATH_SUBTRACT,
              float_const(0.5f),
              math_out(NODE_MATH_MAXIMUM, abs_out(ux), abs_out(uy)));
          ShaderOutput *parity = math_out(
              NODE_MATH_GREATER_THAN,
              abs_out(math_out(NODE_MATH_SUBTRACT, px, py)),
              float_const(0.5f));
          ShaderOutput *t = clamp_float(
              math_out(NODE_MATH_DIVIDE, edge, soft_safe), 0.0f, 1.0f);
          ShaderOutput *t2 = math_out(NODE_MATH_MULTIPLY, t, t);
          ShaderOutput *s = math_out(
              NODE_MATH_MULTIPLY,
              t2,
              math_out(NODE_MATH_SUBTRACT,
                       float_const(3.0f),
                       math_out(NODE_MATH_MULTIPLY, float_const(2.0f), t)));
          ShaderOutput *smooth = math_out(NODE_MATH_MULTIPLY_ADD,
                                          math_out(NODE_MATH_SUBTRACT,
                                                   parity,
                                                   float_const(0.5f)),
                                          s,
                                          float_const(0.5f));
          outs[0] = float_val(math_out(NODE_MATH_MULTIPLY_ADD,
                                       is_soft,
                                       math_out(NODE_MATH_SUBTRACT, smooth, parity),
                                       parity));
          break;
        }

        ShaderOutput *fx;
        if (kind == blender::TEX_PATTERN_BRICKS) {
          ShaderOutput *row = floor_out(qy);
          ShaderOutput *row_parity = math_out(
              NODE_MATH_SUBTRACT,
              row,
              math_out(NODE_MATH_MULTIPLY,
                       float_const(2.0f),
                       floor_out(math_out(NODE_MATH_MULTIPLY, row, float_const(0.5f)))));
          ShaderOutput *shifted = math_out(
              NODE_MATH_SUBTRACT, qx, math_out(NODE_MATH_MULTIPLY, row_parity, offset));
          fx = math_out(NODE_MATH_SUBTRACT, shifted, floor_out(shifted));
        }
        else {
          fx = math_out(NODE_MATH_SUBTRACT, qx, floor_out(qx));
        }
        ShaderOutput *fy = math_out(NODE_MATH_SUBTRACT, qy, floor_out(qy));
        ShaderOutput *ux = math_out(NODE_MATH_SUBTRACT, fx, float_const(0.5f));
        ShaderOutput *uy = math_out(NODE_MATH_SUBTRACT, fy, float_const(0.5f));
        ShaderOutput *half = math_out(
            NODE_MATH_MULTIPLY,
            float_const(0.5f),
            clamp_float(width, 0.0f, 1.0f));
        ShaderOutput *abs_x = abs_out(ux);
        ShaderOutput *abs_y = abs_out(uy);

        ShaderOutput *d = nullptr;
        switch (kind) {
          case blender::TEX_PATTERN_BRICKS:
            d = math_out(NODE_MATH_MINIMUM,
                         math_out(NODE_MATH_SUBTRACT, half, abs_x),
                         math_out(NODE_MATH_SUBTRACT, half, abs_y));
            break;
          case blender::TEX_PATTERN_DIAMOND:
            d = math_out(NODE_MATH_SUBTRACT,
                         half,
                         math_out(NODE_MATH_ADD, abs_x, abs_y));
            break;
          case blender::TEX_PATTERN_LINES_H:
            d = math_out(NODE_MATH_SUBTRACT, half, abs_y);
            break;
          case blender::TEX_PATTERN_LINES_V:
            d = math_out(NODE_MATH_SUBTRACT, half, abs_x);
            break;
          case blender::TEX_PATTERN_GRID:
            d = math_out(NODE_MATH_MAXIMUM,
                         math_out(NODE_MATH_SUBTRACT, half, abs_x),
                         math_out(NODE_MATH_SUBTRACT, half, abs_y));
            break;
          case blender::TEX_PATTERN_DOTS: {
            ShaderOutput *rad2 = math_out(NODE_MATH_MULTIPLY_ADD,
                                          ux,
                                          ux,
                                          math_out(NODE_MATH_MULTIPLY, uy, uy));
            d = math_out(NODE_MATH_SUBTRACT,
                         half,
                         math_out(NODE_MATH_SQRT, rad2));
            break;
          }
          case blender::TEX_PATTERN_DIAGONAL: {
            ShaderOutput *s = math_out(NODE_MATH_ADD, qx, qy);
            ShaderOutput *fs = math_out(NODE_MATH_SUBTRACT, s, floor_out(s));
            d = math_out(NODE_MATH_SUBTRACT,
                         half,
                         abs_out(math_out(NODE_MATH_SUBTRACT, fs, float_const(0.5f))));
            break;
          }
          default:
            d = float_const(0.0f);
            break;
        }
        outs[0] = float_val(smooth_edge(d));
        break;
      }
      case TEX_NODE_RANDOM_TRANSFORM: {
        /* Random Transform: mirrors `node_texture_random_transform.cc` and the GLSL emitted by
         * `node_texture_gpu.cc` using shared Cycles math nodes (exact integer hash mod 2048). */
        const blender::bNodeSocket *rt_coord_sock = node.inputs.first();
        const blender::bNodeLink *rt_coord_link = rt_coord_sock != nullptr ? rt_coord_sock->link :
                                                                             nullptr;
        const bool rt_coord_linked = rt_coord_link != nullptr &&
                                     !(rt_coord_link->flag & blender::NODE_LINK_MUTED) &&
                                     (rt_coord_link->flag & blender::NODE_LINK_VALID) &&
                                     rt_coord_link->fromnode != nullptr &&
                                     rt_coord_link->fromsock != nullptr;
        ShaderOutput *rt_co = rt_coord_linked ? as_vector(in(0)).value : coord;
        const blender::NodeTexBase *rt_base = static_cast<const blender::NodeTexBase *>(
            node.storage);
        const int rt_tile_flags = rt_base != nullptr ? int(rt_base->tile_flags) : 0;

        ShaderOutput *rt_x, *rt_y, *rt_z;
        separate_xyz(rt_co, rt_x, rt_y, rt_z);
        auto rt_wrap = [&](ShaderOutput *v) {
          ShaderOutput *plus = math_out(NODE_MATH_ADD, v, float_const(1.0f));
          ShaderOutput *scaled = math_out(NODE_MATH_MULTIPLY, plus, float_const(0.5f));
          ShaderOutput *floored = math_out(NODE_MATH_FLOOR, scaled);
          ShaderOutput *doubled = math_out(NODE_MATH_MULTIPLY, float_const(2.0f), floored);
          return math_out(NODE_MATH_SUBTRACT, v, doubled);
        };
        if (rt_tile_flags & TEX_TILE_ON) {
          if ((rt_tile_flags & TEX_TILE_X_OFF) == 0) {
            rt_x = rt_wrap(rt_x);
          }
          if ((rt_tile_flags & TEX_TILE_Y_OFF) == 0) {
            rt_y = rt_wrap(rt_y);
          }
        }

        ShaderOutput *rt_tiles_x, *rt_tiles_y, *rt_tiles_z_unused;
        separate_xyz(as_vector(in(1)).value, rt_tiles_x, rt_tiles_y, rt_tiles_z_unused);
        ShaderOutput *rt_tx = math_out(NODE_MATH_MAXIMUM, rt_tiles_x, float_const(1.0f));
        ShaderOutput *rt_ty = math_out(NODE_MATH_MAXIMUM, rt_tiles_y, float_const(1.0f));
        ShaderOutput *rt_step_x = math_out(NODE_MATH_DIVIDE, float_const(2.0f), rt_tx);
        ShaderOutput *rt_step_y = math_out(NODE_MATH_DIVIDE, float_const(2.0f), rt_ty);
        ShaderOutput *rt_cell_x = math_out(
            NODE_MATH_FLOOR,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_MULTIPLY,
                              math_out(NODE_MATH_ADD, rt_x, float_const(1.0f)),
                              float_const(0.5f)),
                     rt_tx));
        ShaderOutput *rt_cell_y = math_out(
            NODE_MATH_FLOOR,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_MULTIPLY,
                              math_out(NODE_MATH_ADD, rt_y, float_const(1.0f)),
                              float_const(0.5f)),
                     rt_ty));
        ShaderOutput *rt_center_x = math_out(
            NODE_MATH_ADD,
            float_const(-1.0f),
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_ADD, rt_cell_x, float_const(0.5f)),
                     rt_step_x));
        ShaderOutput *rt_center_y = math_out(
            NODE_MATH_ADD,
            float_const(-1.0f),
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_ADD, rt_cell_y, float_const(0.5f)),
                     rt_step_y));

        auto rt_mod = [&](ShaderOutput *v) {
          ShaderOutput *divided = math_out(NODE_MATH_DIVIDE, v, float_const(2048.0f));
          ShaderOutput *floored = math_out(NODE_MATH_FLOOR, divided);
          ShaderOutput *multiplied = math_out(NODE_MATH_MULTIPLY, float_const(2048.0f), floored);
          return math_out(NODE_MATH_SUBTRACT, v, multiplied);
        };
        auto rt_mix = [&](ShaderOutput *v) {
          ShaderOutput *squared = math_out(NODE_MATH_MULTIPLY, v, v);
          ShaderOutput *linear = math_out(NODE_MATH_MULTIPLY, v, float_const(3.0f));
          ShaderOutput *sum = math_out(NODE_MATH_ADD, squared, linear);
          return rt_mod(math_out(NODE_MATH_ADD, sum, float_const(7.0f)));
        };

        ShaderOutput *rt_hx = rt_mod(rt_cell_x);
        ShaderOutput *rt_hy = rt_mod(rt_cell_y);
        ShaderOutput *rt_hs = rt_mod(math_out(NODE_MATH_FLOOR, as_float_input(in(2))));
        ShaderOutput *rt_hash = rt_mod(math_out(
            NODE_MATH_ADD,
            math_out(NODE_MATH_MULTIPLY, rt_hx, float_const(1733.0f)),
            float_const(17.0f)));
        rt_hash = rt_mod(math_out(NODE_MATH_ADD,
                                  rt_hash,
                                  math_out(NODE_MATH_MULTIPLY, rt_hy, float_const(4051.0f))));
        rt_hash = rt_mod(math_out(NODE_MATH_ADD,
                                  rt_hash,
                                  math_out(NODE_MATH_MULTIPLY, rt_hs, float_const(2137.0f))));
        rt_hash = rt_mix(rt_mix(rt_mix(rt_hash)));

        auto rt_channel = [&](const float offset) {
          ShaderOutput *shifted = rt_mod(math_out(NODE_MATH_ADD, rt_hash, float_const(offset)));
          return math_out(NODE_MATH_DIVIDE, rt_mix(shifted), float_const(2048.0f));
        };
        ShaderOutput *rt_r_offset_x = rt_channel(101.0f);
        ShaderOutput *rt_r_offset_y = rt_channel(2029.0f);
        ShaderOutput *rt_r_rotation = rt_channel(3001.0f);
        ShaderOutput *rt_r_scale = rt_channel(717.0f);

        auto rt_xy = [&](const int input_index, ShaderOutput *&ox, ShaderOutput *&oy) {
          ShaderOutput *oz_unused;
          separate_xyz(as_vector(in(input_index)).value, ox, oy, oz_unused);
        };
        ShaderOutput *rt_omin_x, *rt_omin_y, *rt_omax_x, *rt_omax_y;
        rt_xy(3, rt_omin_x, rt_omin_y);
        rt_xy(4, rt_omax_x, rt_omax_y);
        ShaderOutput *rt_offset_x = math_out(
            NODE_MATH_ADD,
            rt_omin_x,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_SUBTRACT, rt_omax_x, rt_omin_x),
                     rt_r_offset_x));
        ShaderOutput *rt_offset_y = math_out(
            NODE_MATH_ADD,
            rt_omin_y,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_SUBTRACT, rt_omax_y, rt_omin_y),
                     rt_r_offset_y));

        ShaderOutput *rt_rot_min = as_float_input(in(5));
        ShaderOutput *rt_rot_max = as_float_input(in(6));
        ShaderOutput *rt_scale_min = as_float_input(in(7));
        ShaderOutput *rt_scale_max = as_float_input(in(8));
        ShaderOutput *rt_rotation = math_out(
            NODE_MATH_ADD,
            rt_rot_min,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_SUBTRACT, rt_rot_max, rt_rot_min),
                     rt_r_rotation));
        /* Quantized rotation: nearest multiple of Rotation Step when the step is positive. */
        ShaderOutput *rt_step = as_float_input(in(11));
        ShaderOutput *rt_step_safe = math_out(NODE_MATH_MAXIMUM, rt_step, float_const(1e-30f));
        ShaderOutput *rt_step_quant = math_out(
            NODE_MATH_MULTIPLY,
            math_out(NODE_MATH_FLOOR,
                     math_out(NODE_MATH_ADD,
                              math_out(NODE_MATH_DIVIDE, rt_rotation, rt_step_safe),
                              float_const(0.5f))),
            rt_step);
        ShaderOutput *rt_step_on = math_out(NODE_MATH_GREATER_THAN, rt_step, float_const(0.0f));
        ShaderOutput *rt_rotation_q = math_out(
            NODE_MATH_ADD,
            rt_rotation,
            math_out(NODE_MATH_MULTIPLY,
                     rt_step_on,
                     math_out(NODE_MATH_SUBTRACT, rt_step_quant, rt_rotation)));
        ShaderOutput *rt_scale_raw = math_out(
            NODE_MATH_ADD,
            rt_scale_min,
            math_out(NODE_MATH_MULTIPLY,
                     math_out(NODE_MATH_SUBTRACT, rt_scale_max, rt_scale_min),
                     rt_r_scale));
        ShaderOutput *rt_scale_x = math_out(
            NODE_MATH_MAXIMUM, rt_scale_raw, float_const(1.0e-4f));
        ShaderOutput *rt_scale_y = rt_scale_x;
        const int rt_custom1 = int(node.custom1);
        if (rt_custom1 & 1) {
          ShaderOutput *rt_r_scale_y = rt_channel(1237.0f);
          ShaderOutput *rt_scale_y_raw = math_out(
              NODE_MATH_ADD,
              rt_scale_min,
              math_out(NODE_MATH_MULTIPLY,
                       math_out(NODE_MATH_SUBTRACT, rt_scale_max, rt_scale_min),
                       rt_r_scale_y));
          rt_scale_y = math_out(NODE_MATH_MAXIMUM, rt_scale_y_raw, float_const(1.0e-4f));
        }

        ShaderOutput *rt_pivot_x, *rt_pivot_y, *rt_trans_x, *rt_trans_y;
        rt_xy(9, rt_pivot_x, rt_pivot_y);
        rt_xy(10, rt_trans_x, rt_trans_y);

        ShaderOutput *rt_dx = math_out(
            NODE_MATH_SUBTRACT,
            math_out(NODE_MATH_SUBTRACT,
                     math_out(NODE_MATH_SUBTRACT,
                              math_out(NODE_MATH_SUBTRACT, rt_x, rt_center_x),
                              rt_offset_x),
                     rt_trans_x),
            rt_pivot_x);
        ShaderOutput *rt_dy = math_out(
            NODE_MATH_SUBTRACT,
            math_out(NODE_MATH_SUBTRACT,
                     math_out(NODE_MATH_SUBTRACT,
                              math_out(NODE_MATH_SUBTRACT, rt_y, rt_center_y),
                              rt_offset_y),
                     rt_trans_y),
            rt_pivot_y);
        if (rt_custom1 & 2) {
          /* Mirror sign: 1 - 2 * floor(channel * 2), matching the CPU and GLSL emitters. */
          ShaderOutput *rt_r_mirror_x = rt_channel(1601.0f);
          ShaderOutput *rt_r_mirror_y = rt_channel(1907.0f);
          ShaderOutput *rt_mirror_x = math_out(
              NODE_MATH_SUBTRACT,
              float_const(1.0f),
              math_out(NODE_MATH_MULTIPLY,
                       float_const(2.0f),
                       math_out(NODE_MATH_FLOOR,
                                math_out(NODE_MATH_MULTIPLY,
                                         rt_r_mirror_x,
                                         float_const(2.0f)))));
          ShaderOutput *rt_mirror_y = math_out(
              NODE_MATH_SUBTRACT,
              float_const(1.0f),
              math_out(NODE_MATH_MULTIPLY,
                       float_const(2.0f),
                       math_out(NODE_MATH_FLOOR,
                                math_out(NODE_MATH_MULTIPLY,
                                         rt_r_mirror_y,
                                         float_const(2.0f)))));
          rt_dx = math_out(NODE_MATH_MULTIPLY, rt_dx, rt_mirror_x);
          rt_dy = math_out(NODE_MATH_MULTIPLY, rt_dy, rt_mirror_y);
        }
        ShaderOutput *rt_cos = math_out(NODE_MATH_COSINE, rt_rotation_q);
        ShaderOutput *rt_sin = math_out(NODE_MATH_SINE, rt_rotation_q);
        ShaderOutput *rt_local_x = math_out(NODE_MATH_MULTIPLY_ADD,
                                            rt_cos,
                                            rt_dx,
                                            math_out(NODE_MATH_MULTIPLY, rt_sin, rt_dy));
        ShaderOutput *rt_local_y = math_out(
            NODE_MATH_SUBTRACT,
            math_out(NODE_MATH_MULTIPLY, rt_cos, rt_dy),
            math_out(NODE_MATH_MULTIPLY, rt_sin, rt_dx));
        ShaderOutput *rt_out_x = math_out(
            NODE_MATH_ADD,
            math_out(NODE_MATH_DIVIDE, rt_local_x, rt_scale_x),
            rt_pivot_x);
        ShaderOutput *rt_out_y = math_out(
            NODE_MATH_ADD,
            math_out(NODE_MATH_DIVIDE, rt_local_y, rt_scale_y),
            rt_pivot_y);
        outs[0] = vector_val(combine_xyz(rt_out_x, rt_out_y, rt_z));
        break;
      }
      case TEX_NODE_SHAPE: {
        /* GEN01 Shape generator: delegates to the TextureShapeNode SVM kernel, which mirrors the
         * shared C++/GLSL math library. */
        const blender::bNodeSocket *coord_sock = node.inputs.first();
        const blender::bNodeLink *coord_link = coord_sock != nullptr ? coord_sock->link : nullptr;
        const bool coord_linked = coord_link != nullptr &&
                                  !(coord_link->flag & blender::NODE_LINK_MUTED) &&
                                  (coord_link->flag & blender::NODE_LINK_VALID) &&
                                  coord_link->fromnode != nullptr &&
                                  coord_link->fromsock != nullptr;
        const blender::NodeTexBase *base = static_cast<const blender::NodeTexBase *>(node.storage);
        const int tile_flags = base != nullptr ? int(base->tile_flags) : 0;

        TextureShapeNode *sh = graph_->create_node<TextureShapeNode>();
        sh->set_shape(std::clamp(int(node.custom1),
                                 int(blender::TEX_SHAPE_CIRCLE),
                                 int(blender::TEX_SHAPE_MAX) - 1));
        sh->set_tile_flags(tile_flags);
        ShaderOutput *vec_in = coord_linked ? as_vector(in(0)).value : coord;
        graph_->connect(vec_in, sh->input("Vector"));
        graph_->connect(as_vector(in(1)).value, sh->input("Position"));
        graph_->connect(as_vector(in(2)).value, sh->input("Size"));
        auto connect_f = [&](const int idx, const char *name) {
          graph_->connect(as_float_input(in(idx)), sh->input(name));
        };
        connect_f(3, "Rotation");
        connect_f(4, "Softness");
        connect_f(5, "Sides");
        connect_f(6, "Points");
        connect_f(7, "Inner Radius");
        connect_f(8, "Outer Radius");
        connect_f(9, "Roundness");
        connect_f(10, "Corner Radius");
        connect_f(11, "Thickness");
        connect_f(12, "Start Angle");
        connect_f(13, "Sweep Angle");
        connect_f(14, "Offset");
        connect_f(15, "Falloff");
        connect_f(16, "Profile Height");
        connect_f(17, "Sharpness");
        connect_f(18, "Sigma");
        connect_f(19, "Intensity");
        connect_f(20, "Phase");
        connect_f(21, "Repetitions");
        connect_f(22, "Frequency");
        connect_f(23, "Amplitude");
        connect_f(24, "Contrast");
        connect_f(25, "Distribution");
        connect_f(26, "Exponent");
        connect_f(27, "Bevel Width");
        connect_f(28, "Bevel Profile");
        connect_f(29, "Head Width");
        connect_f(30, "Head Length");
        connect_f(31, "Shaft Width");
        ShaderOutput *mask = sh->output("Mask");
        ShaderOutput *distance = sh->output("Distance");
        if (base != nullptr && base->invert != 0) {
          /* Invert swaps inside and outside: complement Mask and negate the SDF. Height and Local
           * Vector describe the shape itself, so they stay as is. */
          mask = math_out(NODE_MATH_SUBTRACT, float_const(1.0f), mask);
          distance = math_out(NODE_MATH_MULTIPLY, distance, float_const(-1.0f));
        }
        outs[0] = float_val(mask);
        if (int(outs.size()) > 1) {
          outs[1] = float_val(distance);
        }
        if (int(outs.size()) > 2) {
          outs[2] = float_val(sh->output("Height"));
        }
        if (int(outs.size()) > 3) {
          outs[3] = vector_val(sh->output("Local Vector"));
        }
        break;
      }
      case TEX_NODE_POLYGON: {
        /* Polygon generator: exact folded-sector signed distance of a regular polygon on the
         * internal 2D generator coordinates, split into a uniform Tiling x Tiling grid.
         * Mirrors `node_texture_polygon.cc` and the GLSL emitted by `node_texture_gpu.cc`. */
        const int tiling = std::clamp(int(node.custom1), 1, 64);

        ShaderOutput *cx, *cy, *cz_unused;
        separate_xyz(coord, cx, cy, cz_unused);
        auto tile_axis = [&](ShaderOutput *v) {
          ShaderOutput *plus = math_out(NODE_MATH_ADD, v, float_const(1.0f));
          ShaderOutput *scaled = math_out(NODE_MATH_MULTIPLY, plus, float_const(0.5f));
          ShaderOutput *cell = math_out(NODE_MATH_MULTIPLY, scaled, float_const(float(tiling)));
          ShaderOutput *floored = math_out(NODE_MATH_FLOOR, cell);
          ShaderOutput *local = math_out(NODE_MATH_SUBTRACT, cell, floored);
          return math_out(NODE_MATH_SUBTRACT,
                          math_out(NODE_MATH_MULTIPLY, local, float_const(2.0f)),
                          float_const(1.0f));
        };
        ShaderOutput *dx = tile_axis(cx);
        ShaderOutput *dy = tile_axis(cy);

        ShaderOutput *radius = clamp_float(
            math_out(NODE_MATH_ABSOLUTE, as_float_input(in(0))), 0.0f, 1.0f);
        ShaderOutput *rotation = as_float_input(in(1));
        ShaderOutput *corner_raw = as_float_input(in(2));
        ShaderOutput *soft = as_float_input(in(3));

        const double pi = 3.14159265358979323846;
        const int sides = std::clamp(int(node.custom2), 3, 64);
        const double half_d = pi / double(sides);
        const float sector = float(2.0 * half_d);
        const float cos_half = float(std::cos(half_d));
        const float sin_half = float(std::sin(half_d));
        const float rot_offset = float(pi * 0.5);

        ShaderOutput *corner_clamped = math_out(
            NODE_MATH_MINIMUM,
            math_out(NODE_MATH_MAXIMUM, corner_raw, float_const(0.0f)),
            math_out(NODE_MATH_MULTIPLY, radius, float_const(cos_half)));
        ShaderOutput *inner_radius = math_out(
            NODE_MATH_MAXIMUM,
            math_out(NODE_MATH_SUBTRACT,
                     radius,
                     math_out(NODE_MATH_DIVIDE, corner_clamped, float_const(cos_half))),
            float_const(0.0f));

        ShaderOutput *angle = math_out(
            NODE_MATH_SUBTRACT,
            math_out(NODE_MATH_ARCTAN2, dy, dx),
            math_out(NODE_MATH_ADD, rotation, float_const(rot_offset)));
        ShaderOutput *sector_scaled = math_out(
            NODE_MATH_DIVIDE, angle, float_const(sector));
        ShaderOutput *folded = math_out(
            NODE_MATH_SUBTRACT,
            angle,
            math_out(NODE_MATH_MULTIPLY,
                     float_const(sector),
                     math_out(NODE_MATH_FLOOR, sector_scaled)));
        ShaderOutput *wedge = math_out(
            NODE_MATH_MINIMUM,
            folded,
            math_out(NODE_MATH_SUBTRACT, float_const(sector), folded));

        ShaderOutput *rho = math_out(
            NODE_MATH_SQRT,
            math_out(NODE_MATH_MULTIPLY_ADD,
                     dx,
                     dx,
                     math_out(NODE_MATH_MULTIPLY, dy, dy)));
        ShaderOutput *qx = math_out(NODE_MATH_MULTIPLY, rho, math_out(NODE_MATH_COSINE, wedge));
        ShaderOutput *qy = math_out(NODE_MATH_MULTIPLY, rho, math_out(NODE_MATH_SINE, wedge));

        ShaderOutput *dot = math_out(
            NODE_MATH_MULTIPLY_ADD,
            qx,
            float_const(cos_half),
            math_out(NODE_MATH_MULTIPLY, qy, float_const(sin_half)));
        ShaderOutput *dline = math_out(
            NODE_MATH_SUBTRACT,
            dot,
            math_out(NODE_MATH_MULTIPLY, inner_radius, float_const(cos_half)));
        ShaderOutput *proj = math_out(
            NODE_MATH_MULTIPLY_ADD,
            qy,
            float_const(cos_half),
            math_out(NODE_MATH_MULTIPLY, qx, float_const(-sin_half)));
        ShaderOutput *proj_low = math_out(
            NODE_MATH_MULTIPLY, inner_radius, float_const(-sin_half));
        ShaderOutput *u = math_out(
            NODE_MATH_MINIMUM,
            math_out(NODE_MATH_MAXIMUM, proj, proj_low),
            float_const(0.0f));
        ShaderOutput *edge_delta = math_out(NODE_MATH_SUBTRACT, proj, u);
        ShaderOutput *vx = math_out(
            NODE_MATH_MULTIPLY_ADD,
            dline,
            float_const(cos_half),
            math_out(NODE_MATH_MULTIPLY, edge_delta, float_const(-sin_half)));
        ShaderOutput *vy = math_out(
            NODE_MATH_MULTIPLY_ADD,
            dline,
            float_const(sin_half),
            math_out(NODE_MATH_MULTIPLY, edge_delta, float_const(cos_half)));
        ShaderOutput *inner_dist = math_out(
            NODE_MATH_SQRT,
            math_out(NODE_MATH_MULTIPLY_ADD,
                     vx,
                     vx,
                     math_out(NODE_MATH_MULTIPLY, vy, vy)));
        ShaderOutput *negative = math_out(NODE_MATH_LESS_THAN, dline, float_const(0.0f));
        ShaderOutput *sign = math_out(
            NODE_MATH_MULTIPLY_ADD, float_const(-2.0f), negative, float_const(1.0f));
        ShaderOutput *sdf = math_out(
            NODE_MATH_SUBTRACT,
            math_out(NODE_MATH_MULTIPLY, inner_dist, sign),
            corner_clamped);

        ShaderOutput *soft_max = math_out(NODE_MATH_MAXIMUM, soft, float_const(1.0e-6f));
        ShaderOutput *lin = math_out(
            NODE_MATH_SUBTRACT,
            float_const(0.5f),
            math_out(NODE_MATH_DIVIDE, sdf, soft_max));
        ShaderOutput *ft = math_out(
            NODE_MATH_MAXIMUM,
            math_out(NODE_MATH_MINIMUM, lin, float_const(1.0f)),
            float_const(0.0f));
        ShaderOutput *ft2 = math_out(NODE_MATH_MULTIPLY, ft, ft);
        ShaderOutput *smooth = math_out(
            NODE_MATH_MULTIPLY,
            ft2,
            math_out(NODE_MATH_SUBTRACT,
                     float_const(3.0f),
                     math_out(NODE_MATH_MULTIPLY, float_const(2.0f), ft)));
        ShaderOutput *hard = math_out(
            NODE_MATH_SUBTRACT,
            float_const(1.0f),
            math_out(NODE_MATH_GREATER_THAN, sdf, float_const(0.0f)));
        ShaderOutput *is_soft = math_out(
            NODE_MATH_GREATER_THAN, soft, float_const(1.0e-6f));
        ShaderOutput *mixed = math_out(
            NODE_MATH_MULTIPLY_ADD,
            is_soft,
            math_out(NODE_MATH_SUBTRACT, smooth, hard),
            hard);
        const blender::NodeTexBase *poly_base = static_cast<const blender::NodeTexBase *>(
            node.storage);
        if (poly_base != nullptr && poly_base->invert != 0) {
          /* Invert swaps inside and outside: complement Mask and negate the SDF. */
          mixed = math_out(NODE_MATH_SUBTRACT, float_const(1.0f), mixed);
          sdf = math_out(NODE_MATH_MULTIPLY, sdf, float_const(-1.0f));
        }
        outs[0] = float_val(mixed);
        outs[1] = float_val(sdf);
        break;
      }
      case TEX_NODE_COORD: {
        outs[0] = vector_val(coord);
        break;
      }
      case TEX_NODE_CHECKER: {
        const TVal c1 = as_color(in(0));
        const TVal c2 = as_color(in(1));
        ShaderOutput *sz = as_float_input(in(2));
        TextureClassicNode *cls = create_classic(0);
        cls->set_variant(0);
        graph_->connect(coord, cls->input("Vector"));
        graph_->connect(c1.value, cls->input("Color1"));
        graph_->connect(c2.value, cls->input("Color2"));
        graph_->connect(sz, cls->input("F1"));
        ShaderOutput *fac = cls->output("Fac");
        ShaderOutput *a1 = alpha_or_one(c1);
        ShaderOutput *a2 = alpha_or_one(c2);
        ShaderOutput *alpha = (c1.alpha == nullptr && c2.alpha == nullptr) ?
                                  nullptr :
                                  mix_float(fac, a2, a1);
        outs[0] = color_val(cls->output("Color"), alpha);
        break;
      }
      case TEX_NODE_MATH: {
        ShaderOutput *a = as_float_input(in(0));
        ShaderOutput *b = as_float_input(in(1));
        ShaderOutput *c = as_float_input(in(2));
        MathNode *m = math((NodeMathType)node.custom1, a, b, c, (node.custom2 & SHD_MATH_CLAMP) != 0);
        outs[0] = float_val(m->outputs[0]);
        break;
      }
      case TEX_NODE_CLAMP: {
        ClampNode *clamp = graph_->create_node<ClampNode>();
        clamp->set_clamp_type((NodeClampType)node.custom1);
        for (int i = 0; i < 3; i++) {
          graph_->connect(as_float_input(in(i)), clamp->inputs[i]);
        }
        outs[0] = float_val(clamp->output("Result"));
        break;
      }
      case TEX_NODE_MAP_RANGE: {
        if (!node.storage) {
          fail("Map Range: missing settings");
          break;
        }
        const auto &settings = *static_cast<const blender::NodeMapRange *>(node.storage);
        const bool vector = settings.data_type == blender::CD_PROP_FLOAT3;
        const auto mode = (NodeMapRangeType)settings.interpolation_type;
        ShaderNode *range;
        if (vector) {
          VectorMapRangeNode *v = graph_->create_node<VectorMapRangeNode>();
          v->set_use_clamp(settings.clamp);
          v->set_range_type(mode);
          range = v;
        }
        else {
          MapRangeNode *f = graph_->create_node<MapRangeNode>();
          f->set_clamp(settings.clamp);
          f->set_range_type(mode);
          range = f;
        }
        const int count = settings.interpolation_type == blender::NODE_MAP_RANGE_STEPPED ? 6 : 5;
        for (int i = 0; i < count; i++) {
          ShaderOutput *value = vector ? as_vector(in(i + 6)).value : as_float_input(in(i));
          graph_->connect(value, range->inputs[i]);
        }
        if (vector) {
          outs[1] = vector_val(range->output("Vector"));
        }
        else {
          outs[0] = float_val(range->output("Result"));
        }
        break;
      }
      case TEX_NODE_MAPPING: {
        MappingNode *mapping = graph_->create_node<MappingNode>();
        mapping->set_mapping_type((NodeMappingType)node.custom1);
        graph_->connect(as_vector(in(0)).value, mapping->input("Vector"));
        if (node.custom1 == blender::NODE_MAPPING_TYPE_POINT ||
            node.custom1 == blender::NODE_MAPPING_TYPE_TEXTURE)
        {
          graph_->connect(as_vector(in(1)).value, mapping->input("Location"));
        }
        graph_->connect(as_vector(in(2)).value, mapping->input("Rotation"));
        graph_->connect(as_vector(in(3)).value, mapping->input("Scale"));
        outs[0] = vector_val(mapping->output("Vector"));
        break;
      }
      case TEX_NODE_GAMMA:
      case TEX_NODE_BRIGHTCONTRAST: {
        const TVal c = as_color(in(0));
        ShaderNode *adjust;
        if (node.type_legacy == TEX_NODE_GAMMA) {
          adjust = graph_->create_node<GammaNode>();
          graph_->connect(as_float_input(in(1)), adjust->input("Gamma"));
        }
        else {
          adjust = graph_->create_node<BrightContrastNode>();
          graph_->connect(as_float_input(in(1)), adjust->input("Bright"));
          graph_->connect(as_float_input(in(2)), adjust->input("Contrast"));
        }
        graph_->connect(c.value, adjust->input("Color"));
        outs[0] = color_val(adjust->output("Color"), alpha_or_one(c));
        break;
      }
      case TEX_NODE_LEVELS: {
        const TVal color = as_color(in(0));
        ShaderOutput *in_min = as_float_input(in(1));
        ShaderOutput *in_max = as_float_input(in(2));
        ShaderOutput *gamma = as_float_input(in(3));
        ShaderOutput *out_min = as_float_input(in(4));
        ShaderOutput *out_max = as_float_input(in(5));
        const bool clamp_output = (node.custom1 & 1) != 0;

        /* t = (color - in_min) / span, with zero when the input range is degenerate. */
        ShaderOutput *span = math_out(NODE_MATH_SUBTRACT, in_max, in_min);
        /* Exact zero test (Math Compare has an epsilon tolerance that CPU/GLSL do not use). */
        ShaderOutput *span_nonzero = math_out(
            NODE_MATH_ABSOLUTE, math_out(NODE_MATH_SIGN, span));
        ShaderOutput *span_is_zero = math_out(
            NODE_MATH_SUBTRACT, float_const(1.0f), span_nonzero);
        ShaderOutput *safe_span = math_out(NODE_MATH_ADD, span, span_is_zero);
        ShaderOutput *nonzero = span_nonzero;
        ShaderOutput *num = vec_math(NODE_VECTOR_MATH_SUBTRACT,
                                     color.value,
                                     combine_xyz(in_min, in_min, in_min))->output("Vector");
        ShaderOutput *t = vec_math(NODE_VECTOR_MATH_DIVIDE,
                                   num,
                                   combine_xyz(safe_span, safe_span, safe_span))
                              ->output("Vector");
        t = vec_mul_scalar(t, nonzero);
        if (clamp_output) {
          t = clamp_vector(t, 0.0f, 1.0f);
        }
        ShaderOutput *gamma_positive = math_out(NODE_MATH_GREATER_THAN, gamma, float_const(0.0f));
        ShaderOutput *safe_gamma = mix_float(gamma_positive, float_const(1.0f), gamma);
        ShaderOutput *exponent = math_out(NODE_MATH_DIVIDE, float_const(1.0f), safe_gamma);
        GammaNode *levels_gamma = graph_->create_node<GammaNode>();
        graph_->connect(t, levels_gamma->input("Color"));
        graph_->connect(exponent, levels_gamma->input("Gamma"));
        t = levels_gamma->output("Color");

        ShaderOutput *out_span = math_out(NODE_MATH_SUBTRACT, out_max, out_min);
        ShaderOutput *mapped = vec_math(NODE_VECTOR_MATH_ADD,
                                        vec_mul_scalar(t, out_span),
                                        combine_xyz(out_min, out_min, out_min))
                                   ->output("Vector");
        outs[0] = color_val(mapped, alpha_or_one(color));
        break;
      }
      case TEX_NODE_VALUE_SCAN: {
        /* Mirrors `node_texture_value_scan.cc` and the GLSL emitted by
         * `node_texture_gpu.cc`: a Substance Levels adjustment with input bounds derived from
         * Position, Contrast and Invert Position. */
        ShaderOutput *vs_v = as_float_input(in(0));
        ShaderOutput *vs_pos = as_float_input(in(1));
        ShaderOutput *vs_con = as_float_input(in(2));
        const bool invert_position = (node.custom1 & 1) != 0;
        ShaderOutput *vs_p = invert_position ?
                                 vs_pos :
                                 math_out(NODE_MATH_SUBTRACT, float_const(1.0f), vs_pos);
        ShaderOutput *vs_p2 = math_out(NODE_MATH_MULTIPLY, vs_p, float_const(2.0f));
        ShaderOutput *vs_a = math_out(NODE_MATH_MINIMUM, vs_p2, float_const(1.0f));
        ShaderOutput *vs_b = math_out(
            NODE_MATH_MAXIMUM,
            math_out(NODE_MATH_SUBTRACT, vs_p2, float_const(1.0f)),
            float_const(0.0f));
        ShaderOutput *vs_c = clamp_float(
            math_out(NODE_MATH_MULTIPLY, vs_con, float_const(0.5f)), 0.0f, 1.0f);
        ShaderOutput *vs_ab = math_out(NODE_MATH_SUBTRACT, vs_a, vs_b);
        ShaderOutput *vs_cab = math_out(NODE_MATH_MULTIPLY, vs_c, vs_ab);
        ShaderOutput *vs_lo = math_out(NODE_MATH_ADD, vs_b, vs_cab);
        ShaderOutput *vs_hi = math_out(NODE_MATH_SUBTRACT, vs_a, vs_cab);
        ShaderOutput *vs_span = math_out(NODE_MATH_SUBTRACT, vs_hi, vs_lo);
        /* Exact zero test (Math Compare has an epsilon tolerance that CPU/GLSL do not use). */
        ShaderOutput *vs_nonzero = math_out(
            NODE_MATH_ABSOLUTE, math_out(NODE_MATH_SIGN, vs_span));
        ShaderOutput *vs_is_zero = math_out(
            NODE_MATH_SUBTRACT, float_const(1.0f), vs_nonzero);
        ShaderOutput *vs_safe_span = math_out(NODE_MATH_ADD, vs_span, vs_is_zero);
        ShaderOutput *vs_t = math_out(NODE_MATH_DIVIDE,
                                      math_out(NODE_MATH_SUBTRACT, vs_v, vs_lo),
                                      vs_safe_span);
        vs_t = math_out(NODE_MATH_MULTIPLY, vs_t, vs_nonzero);
        ShaderOutput *vs_soft = clamp_float(vs_t, 0.0f, 1.0f);
        ShaderOutput *vs_lt = math_out(NODE_MATH_LESS_THAN, vs_v, vs_lo);
        ShaderOutput *vs_hard = math_out(NODE_MATH_SUBTRACT, float_const(1.0f), vs_lt);
        ShaderOutput *vs_r = math_out(
            NODE_MATH_ADD,
            math_out(NODE_MATH_MULTIPLY, vs_nonzero, vs_soft),
            math_out(NODE_MATH_MULTIPLY, vs_is_zero, vs_hard));
        outs[0] = float_val(vs_r);
        break;
      }
      case TEX_NODE_VALUE_SELECT: {
        ShaderOutput *value = as_float_input(in(0));
        ShaderOutput *position = clamp_float(as_float_input(in(1)), 0.0f, 1.0f);
        ShaderOutput *width = clamp_float(as_float_input(in(2)), 0.0f, 1.0f);
        ShaderOutput *contrast = clamp_float(as_float_input(in(3)), 0.0f, 1.0f);
        ShaderOutput *one = float_const(1.0f);
        ShaderOutput *zero = float_const(0.0f);
        ShaderOutput *distance = math_out(
            NODE_MATH_ABSOLUTE, math_out(NODE_MATH_SUBTRACT, value, position));
        ShaderOutput *feather = math_out(
            NODE_MATH_MULTIPLY, width, math_out(NODE_MATH_SUBTRACT, one, contrast));
        ShaderOutput *outer_radius = math_out(
            NODE_MATH_MULTIPLY, math_out(NODE_MATH_ADD, width, feather), float_const(0.5f));
        ShaderOutput *margin = math_out(NODE_MATH_SUBTRACT, outer_radius, distance);
        ShaderOutput *soft = clamp_float(
            math_out(NODE_MATH_DIVIDE, margin, feather), 0.0f, 1.0f);
        ShaderOutput *hard = math_out(
            NODE_MATH_SUBTRACT, one, math_out(NODE_MATH_LESS_THAN, margin, zero));
        ShaderOutput *has_feather = math_out(NODE_MATH_GREATER_THAN, feather, zero);
        outs[0] = float_val(mix_float(has_feather, hard, soft));
        break;
      }
      case TEX_NODE_VALUE_RANGE: {
        /* Mirrors `node_texture_value_range.cc` and the GLSL emitted by
         * `node_texture_gpu.cc`: reduce and offset the output window with Range and Position. */
        ShaderOutput *vr_v = as_float_input(in(0));
        ShaderOutput *vr_range = as_float_input(in(1));
        ShaderOutput *vr_pos = as_float_input(in(2));
        ShaderOutput *vr_half = math_out(
            NODE_MATH_MULTIPLY, vr_range, float_const(0.5f));
        ShaderOutput *vr_high = math_out(
            NODE_MATH_MINIMUM,
            math_out(NODE_MATH_ADD, vr_pos, vr_half),
            math_out(NODE_MATH_MULTIPLY, vr_pos, float_const(2.0f)));
        ShaderOutput *vr_low = math_out(
            NODE_MATH_MAXIMUM,
            math_out(NODE_MATH_SUBTRACT, vr_pos, vr_half),
            math_out(NODE_MATH_SUBTRACT,
                     math_out(NODE_MATH_MULTIPLY, vr_pos, float_const(2.0f)),
                     float_const(1.0f)));
        ShaderOutput *vr_t = clamp_float(vr_v, 0.0f, 1.0f);
        ShaderOutput *vr_out = math_out(
            NODE_MATH_ADD,
            vr_low,
            math_out(NODE_MATH_MULTIPLY,
                     vr_t,
                     math_out(NODE_MATH_SUBTRACT, vr_high, vr_low)));
        outs[0] = float_val(vr_out);
        break;
      }
      case TEX_NODE_HEIGHT_BLEND: {
        /* Mirrors `node_texture_height_blend.cc` and the GLSL emitted by `node_texture_gpu.cc`:
         * a height difference drives a clamped weight that mixes foreground and background. */
        const TVal hb_fg = as_color(in(0));
        const TVal hb_bg = as_color(in(1));
        ShaderOutput *hb_hf = as_float_input(in(2));
        ShaderOutput *hb_hbg = as_float_input(in(3));
        ShaderOutput *hb_off = as_float_input(in(4));
        ShaderOutput *hb_con = math_out(
            NODE_MATH_MAXIMUM, as_float_input(in(5)), float_const(0.0f));
        ShaderOutput *hb_opa = clamp_float(as_float_input(in(6)), 0.0f, 1.0f);
        ShaderOutput *hb_d = math_out(NODE_MATH_SUBTRACT, hb_hf, hb_hbg);
        ShaderOutput *hb_raw = math_out(NODE_MATH_MULTIPLY_ADD,
                                        hb_d,
                                        hb_con,
                                        math_out(NODE_MATH_ADD, hb_off, float_const(0.5f)));
        ShaderOutput *hb_w = math_out(
            NODE_MATH_MULTIPLY, clamp_float(hb_raw, 0.0f, 1.0f), hb_opa);
        ShaderOutput *hb_w3 = combine_xyz(hb_w, hb_w, hb_w);
        ShaderOutput *hb_diff = vec_math(NODE_VECTOR_MATH_SUBTRACT, hb_fg.value, hb_bg.value)
                                    ->output("Vector");
        ShaderOutput *hb_rgb = vec_math(
            NODE_VECTOR_MATH_MULTIPLY_ADD, hb_diff, hb_w3, hb_bg.value)->output("Vector");
        ShaderOutput *hb_alpha = mix_float(hb_w, alpha_or_one(hb_bg), alpha_or_one(hb_fg));
        outs[0] = color_val(hb_rgb, hb_alpha);
        if (out_count > 1) {
          outs[1] = float_val(math_out(NODE_MATH_MULTIPLY_ADD, hb_d, hb_w, hb_hbg));
        }
        break;
      }
      case TEX_NODE_NORMAL_TO_HEIGHT: {
        /* PBR07 Normal to Height integrates tangent-space slopes over a whole pixel grid; the
         * SVM graph is evaluated per shading point without one. Fail explicitly until GPU06
         * materialization. */
        fail("Normal to Height (TextureNodeNormalToHeight) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_HEIGHT_TO_NORMAL: {
        /* PBR02 Height to Normal needs a pixel grid (3x3 Scharr neighborhood); the SVM graph is
         * evaluated per shading point without one. Fail explicitly until GPU06 materialization. */
        fail("Height to Normal (TextureNodeHeightToNormal) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_VALUE_TO_NORMAL: {
        /* PBR09 Value to Normal shares the PBR02 pixel-grid Scharr kernel; fail explicitly in
         * Cycles materials until GPU06 materialization. */
        fail("Value to Normal (TextureNodeValueToNormal) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_VALUE_TO_AO: {
        /* PBR03 Value to AO needs a pixel grid (directional horizon sampling over the value
         * field); the SVM graph is evaluated per shading point without one. Fail explicitly
         * until GPU06 materialization. */
        fail("Value to AO (TextureNodeValueToAO) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_NORMAL_TO_AO: {
        /* PBR10 Normal to AO needs a pixel grid (directional horizon integration of the
         * normal field); the SVM graph is evaluated per shading point without one. Fail
         * explicitly until GPU06 materialization. */
        fail("Normal to AO (TextureNodeNormalToAO) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_BLUR: {
        /* COM01 Blur needs a pixel grid (pixel-radius neighborhood filter); the SVM graph is
         * evaluated per shading point without one. Fail explicitly instead of returning a
         * blurred-looking value that is not actually blurred. GPU06 decides materialization. */
        fail("Blur (TextureNodeBlur) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_BILATERAL_BLUR: {
        /* COM02 Bilateral Blur also requires a pixel grid and a guide neighborhood. */
        fail("Bilateral Blur (TextureNodeBilateralBlur) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_DILATE_ERODE: {
        /* COM03 Dilate/Erode is a morphological filter over a pixels grid. */
        fail("Dilate/Erode (TextureNodeDilateErode) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_FILTER: {
        /* COM04 Filter is a fixed 3x3 convolution over a pixel grid. */
        fail("Filter (TextureNodeFilter) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_WARP: {
        /* WRP01 Warp is a height-gradient resampling over a pixel grid. */
        fail("Warp (TextureNodeWarp) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_DIRECTIONAL_WARP: {
        /* WRP02 Directional Warp is a directional resampling over a pixel grid. */
        fail("Directional Warp (TextureNodeDirectionalWarp) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_MULTI_DIRECTIONAL_WARP: {
        /* WRP03 Multi Directional Warp combines several directional resamplings over a pixel
         * grid; materials consume it through the GPU06 materialized image. */
        fail("Multi Directional Warp (TextureNodeMultiDirectionalWarp) is not supported in Cycles "
             "materials");
        return zero_outs();
      }
      case TEX_NODE_NON_UNIFORM_BLUR: {
        fail("Non Uniform Blur Grayscale is not supported directly in Cycles materials");
        break;
      }
      case TEX_NODE_SLOPE_BLUR: {
        /* WRP04 Slope Blur takes iterative gradient-aligned samples over a pixel grid; materials
         * consume it through the GPU06 materialized image. */
        fail("Slope Blur (TextureNodeSlopeBlur) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_PATTERN_MAKER: {
        /* Pattern Maker: deterministic cell grid that samples the connected Texture input at
         * the cell-local coordinate. Mirrors `node_texture_pattern_maker_math.hh` and the GLSL
         * emitted by `node_texture_gpu.cc`. */
        const blender::bNodeSocket *tex_sock = node.inputs.first();
        const blender::bNodeSocket *coord_sock = tex_sock != nullptr ? tex_sock->next : nullptr;
        const blender::bNodeLink *coord_link = coord_sock != nullptr ? coord_sock->link : nullptr;
        const bool coord_linked = coord_link != nullptr &&
                                  !(coord_link->flag & blender::NODE_LINK_MUTED) &&
                                  (coord_link->flag & blender::NODE_LINK_VALID) &&
                                  coord_link->fromnode != nullptr &&
                                  coord_link->fromsock != nullptr;
        ShaderOutput *pm_coord = coord_linked ? as_vector(in(1)).value : coord;
        const int mode = std::clamp(
            int(node.custom1), 0, int(blender::TEX_PATTERN_MAKER_MAX) - 1);

        ShaderOutput *pm_cx, *pm_cy, *pm_cz;
        separate_xyz(pm_coord, pm_cx, pm_cy, pm_cz);
        auto floor_out = [&](ShaderOutput *v) { return math_out(NODE_MATH_FLOOR, v); };
        auto mul = [&](ShaderOutput *a, ShaderOutput *b) {
          return math_out(NODE_MATH_MULTIPLY, a, b);
        };
        auto add = [&](ShaderOutput *a, ShaderOutput *b) {
          return math_out(NODE_MATH_ADD, a, b);
        };
        auto sub = [&](ShaderOutput *a, ShaderOutput *b) {
          return math_out(NODE_MATH_SUBTRACT, a, b);
        };
        auto even_count = [&](ShaderOutput *r) {
          ShaderOutput *scaled = mul(r, float_const(0.5f));
          ShaderOutput *shifted = add(scaled, float_const(0.5f));
          ShaderOutput *clamped = clamp_float(floor_out(shifted), 1.0f, 32.0f);
          return mul(clamped, float_const(2.0f));
        };
        auto odd_count = [&](ShaderOutput *r) {
          ShaderOutput *shifted = add(r, float_const(0.5f));
          return clamp_float(floor_out(shifted), 1.0f, 64.0f);
        };
        auto wrap = [&](ShaderOutput *v, ShaderOutput *m) {
          ShaderOutput *q = math_out(NODE_MATH_DIVIDE, v, m);
          return sub(v, mul(m, floor_out(q)));
        };
        auto one_minus = [&](ShaderOutput *v) {
          return sub(float_const(1.0f), v);
        };
        auto ge = [&](ShaderOutput *a, ShaderOutput *b) {
          return one_minus(math_out(NODE_MATH_LESS_THAN, a, b));
        };
        auto le = [&](ShaderOutput *a, ShaderOutput *b) {
          return one_minus(math_out(NODE_MATH_GREATER_THAN, a, b));
        };

        const bool even_x = mode == blender::TEX_PATTERN_MAKER_MIRROR_X ||
                            mode == blender::TEX_PATTERN_MAKER_CHECKER_MIRROR ||
                            mode == blender::TEX_PATTERN_MAKER_CHECKER_SWAP;
        const bool even_y = mode == blender::TEX_PATTERN_MAKER_MIRROR_Y ||
                            mode == blender::TEX_PATTERN_MAKER_CHECKER_MIRROR ||
                            mode == blender::TEX_PATTERN_MAKER_CHECKER_SWAP;
        ShaderOutput *rx = clamp_float(as_float_input(in(2)), 1.0f, 64.0f);
        ShaderOutput *ry = clamp_float(as_float_input(in(3)), 1.0f, 64.0f);
        ShaderOutput *row_offset = clamp_float(as_float_input(in(4)), -1.0f, 1.0f);
        ShaderOutput *nx = even_x ? even_count(rx) : odd_count(rx);
        ShaderOutput *ny = even_y ? even_count(ry) : odd_count(ry);

        ShaderOutput *qy = mul(mul(pm_cy, float_const(0.5f)), ny);
        ShaderOutput *row = floor_out(qy);
        ShaderOutput *rowp = sub(row, mul(float_const(2.0f), floor_out(mul(row, float_const(0.5f)))));
        ShaderOutput *qx_base = mul(mul(pm_cx, float_const(0.5f)), nx);
        ShaderOutput *qx = sub(qx_base, mul(rowp, row_offset));
        ShaderOutput *cell_x = floor_out(qx);
        ShaderOutput *cell_y = row;
        ShaderOutput *fx = sub(qx, cell_x);
        ShaderOutput *fy = sub(qy, cell_y);
        ShaderOutput *px = sub(cell_x,
                               mul(float_const(2.0f), floor_out(mul(cell_x, float_const(0.5f)))));
        ShaderOutput *sum_xy = add(cell_x, cell_y);
        ShaderOutput *chk = sub(sum_xy,
                                mul(float_const(2.0f), floor_out(mul(sum_xy, float_const(0.5f)))));

        ShaderOutput *sx = fx;
        ShaderOutput *sy = fy;
        if (mode == blender::TEX_PATTERN_MAKER_MIRROR_X) {
          sx = mix_float(
              math_out(NODE_MATH_GREATER_THAN, px, float_const(0.5f)), fx, one_minus(fx));
        }
        else if (mode == blender::TEX_PATTERN_MAKER_MIRROR_Y) {
          sy = mix_float(
              math_out(NODE_MATH_GREATER_THAN, rowp, float_const(0.5f)), fy, one_minus(fy));
        }
        else if (mode == blender::TEX_PATTERN_MAKER_CHECKER_MIRROR) {
          ShaderOutput *flip = math_out(NODE_MATH_GREATER_THAN, chk, float_const(0.5f));
          sx = mix_float(flip, fx, one_minus(fx));
          sy = mix_float(flip, fy, one_minus(fy));
        }

        ShaderOutput *margin = clamp_float(as_float_input(in(10)), 0.0f, 0.49f);
        ShaderOutput *hi = one_minus(margin);
        ShaderOutput *covered = mul(mul(ge(fx, margin), le(fx, hi)),
                                    mul(ge(fy, margin), le(fy, hi)));
        ShaderOutput *swapped = (mode == blender::TEX_PATTERN_MAKER_CHECKER_SWAP) ?
                                    math_out(NODE_MATH_GREATER_THAN, chk, float_const(0.5f)) :
                                    float_const(0.0f);
        ShaderOutput *bgflag = math_out(NODE_MATH_MAXIMUM, one_minus(covered), swapped);

        ShaderOutput *margin_scale = one_minus(mul(float_const(2.0f), margin));
        ShaderOutput *base_x = mul(mul(sub(sx, float_const(0.5f)), float_const(2.0f)),
                                   margin_scale);
        ShaderOutput *base_y = mul(mul(sub(sy, float_const(0.5f)), float_const(2.0f)),
                                   margin_scale);

        ShaderOutput *pm_wx = wrap(cell_x, nx);
        ShaderOutput *pm_wy = wrap(cell_y, ny);
        ShaderOutput *seed = as_float_input(in(17));
        auto hash_channel = [&](const float channel) {
          const float hash_mod = 1021.0f;
          const float out_mod = 8191.0f;
          ShaderOutput *ha = wrap(
              add(add(add(mul(pm_wx, float_const(131.0f)),
                          mul(pm_wy, float_const(271.0f))),
                      mul(seed, float_const(337.0f))),
                  float_const(channel * 419.0f + 17.0f)),
              float_const(hash_mod));
          ha = wrap(add(mul(ha, ha),
                        add(mul(ha, float_const(13.0f)), float_const(7.0f))),
                    float_const(hash_mod));
          ShaderOutput *hb = wrap(
              add(add(add(mul(pm_wx, float_const(97.0f)),
                          mul(pm_wy, float_const(173.0f))),
                      mul(seed, float_const(211.0f))),
                  float_const(channel * 331.0f + 5.0f)),
              float_const(hash_mod));
          hb = wrap(add(mul(hb, hb),
                        add(mul(hb, float_const(29.0f)), float_const(11.0f))),
                    float_const(hash_mod));
          ShaderOutput *rnd = wrap(
              add(add(mul(ha, float_const(8237.0f)), mul(hb, float_const(4919.0f))),
                  float_const(4099.0f)),
              float_const(out_mod));
          return math_out(NODE_MATH_DIVIDE, rnd, float_const(out_mod));
        };
        auto signed_rand = [&](const float channel) {
          return sub(mul(hash_channel(channel), float_const(2.0f)), float_const(1.0f));
        };

        ShaderOutput *off_x = add(
            clamp_float(as_float_input(in(5)), -2.0f, 2.0f),
            mul(clamp_float(as_float_input(in(12)), 0.0f, 2.0f), signed_rand(2.0f)));
        ShaderOutput *off_y = add(
            clamp_float(as_float_input(in(6)), -2.0f, 2.0f),
            mul(clamp_float(as_float_input(in(13)), 0.0f, 2.0f), signed_rand(3.0f)));
        ShaderOutput *scl_x = mul(
            clamp_float(as_float_input(in(8)), -64.0f, 64.0f),
            add(float_const(1.0f),
                mul(clamp_float(as_float_input(in(15)), 0.0f, 0.95f), signed_rand(5.0f))));
        ShaderOutput *scl_y = mul(
            clamp_float(as_float_input(in(9)), -64.0f, 64.0f),
            add(float_const(1.0f),
                mul(clamp_float(as_float_input(in(16)), 0.0f, 0.95f), signed_rand(6.0f))));
        ShaderOutput *angle_deg = add(
            clamp_float(as_float_input(in(7)), -360.0f, 360.0f),
            mul(clamp_float(as_float_input(in(14)), 0.0f, 360.0f), signed_rand(4.0f)));
        ShaderOutput *angle = mul(angle_deg, float_const(0.017453292519943295f));
        ShaderOutput *tr_px = sub(base_x, off_x);
        ShaderOutput *tr_py = sub(base_y, off_y);
        ShaderOutput *ca = math_out(NODE_MATH_COSINE, angle);
        ShaderOutput *sa = math_out(NODE_MATH_SINE, angle);
        ShaderOutput *zero_x = math_out(
            NODE_MATH_LESS_THAN,
            math_out(NODE_MATH_ABSOLUTE, scl_x),
            float_const(1.0e-6f));
        ShaderOutput *zero_y = math_out(
            NODE_MATH_LESS_THAN,
            math_out(NODE_MATH_ABSOLUTE, scl_y),
            float_const(1.0e-6f));
        ShaderOutput *zero_scale = math_out(NODE_MATH_MAXIMUM, zero_x, zero_y);
        ShaderOutput *inv_x = math_out(
            NODE_MATH_DIVIDE,
            float_const(1.0f),
            math_out(NODE_MATH_ADD, scl_x, float_const(1.0e-12f)));
        ShaderOutput *inv_y = math_out(
            NODE_MATH_DIVIDE,
            float_const(1.0f),
            math_out(NODE_MATH_ADD, scl_y, float_const(1.0e-12f)));
        ShaderOutput *lx = mul(
            add(mul(ca, tr_px), mul(sa, tr_py)), inv_x);
        ShaderOutput *ly = mul(
            sub(mul(ca, tr_py), mul(sa, tr_px)), inv_y);
        ShaderOutput *local_coord = combine_xyz(lx, ly, pm_cz);
        /* Sampling outside the canonical [-1, 1] cell frame falls to Background: periodic
         * sources such as Polygon would otherwise wrap and draw seam fragments. */
        ShaderOutput *out_of_frame = math_out(
            NODE_MATH_MAXIMUM,
            math_out(NODE_MATH_GREATER_THAN,
                     math_out(NODE_MATH_ABSOLUTE, lx),
                     float_const(1.0f)),
            math_out(NODE_MATH_GREATER_THAN,
                     math_out(NODE_MATH_ABSOLUTE, ly),
                     float_const(1.0f)));
        bgflag = math_out(NODE_MATH_MAXIMUM, bgflag, math_out(NODE_MATH_MAXIMUM, out_of_frame, zero_scale));

        TVal sampled = as_color(resolve_input(node, tex_sock, local_coord, allow_params));
        TVal bg = as_color(in(11));
        ShaderOutput *fac3 = combine_xyz(bgflag, bgflag, bgflag);
        ShaderOutput *diff = vec_math(NODE_VECTOR_MATH_SUBTRACT, sampled.value, bg.value)
                                 ->output("Vector");
        ShaderOutput *rgb = vec_math(NODE_VECTOR_MATH_MULTIPLY_ADD, diff, fac3, bg.value)
                                ->output("Vector");
        ShaderOutput *alpha = mix_float(
            bgflag, alpha_or_one(sampled), alpha_or_one(bg));
        outs[0] = color_val(rgb, alpha);
        if (out_count > 1) {
          outs[1] = float_val(alpha);
        }
        ShaderOutput *pm_rand = hash_channel(1.0f);
        if (out_count > 2) {
          outs[2] = float_val(pm_rand);
        }
        if (out_count > 3) {
          ShaderOutput *value_random = clamp_float(as_float_input(in(18)), 0.0f, 1.0f);
          ShaderOutput *value_expr = sub(
              float_const(1.0f), mul(value_random, one_minus(pm_rand)));
          ShaderOutput *alpha_positive = math_out(
              NODE_MATH_GREATER_THAN, alpha_or_one(sampled), float_const(0.0f));
          ShaderOutput *active = mul(one_minus(bgflag), alpha_positive);
          outs[3] = float_val(mul(active, value_expr));
        }
        break;
      }
      case TEX_NODE_SCATTER: {
        /* GEN06 Scatter distributes a connected pattern by a density and mask field. */
        fail("Scatter (TextureNodeScatter) is not supported in Cycles materials");
        return zero_outs();
      }
      case TEX_NODE_COMBINE_XYZ: {
        ShaderOutput *x = as_float_input(in(0));
        ShaderOutput *y = as_float_input(in(1));
        ShaderOutput *z = as_float_input(in(2));
        outs[0] = vector_val(combine_xyz(x, y, z));
        break;
      }
      case TEX_NODE_SEPARATE_XYZ: {
        ShaderOutput *x, *y, *z;
        separate_xyz(as_vector(in(0)).value, x, y, z);
        outs[0] = float_val(x);
        outs[1] = float_val(y);
        outs[2] = float_val(z);
        break;
      }
      case TEX_NODE_COMBINE_COLOR: {
        ShaderOutput *r = as_float_input(in(0));
        ShaderOutput *g = as_float_input(in(1));
        ShaderOutput *b = as_float_input(in(2));
        ShaderOutput *a = as_float_input(in(3));
        CombineColorNode *cc = graph_->create_node<CombineColorNode>();
        cc->set_color_type((NodeCombSepColorType)node.custom1);
        graph_->connect(r, cc->input("Red"));
        graph_->connect(g, cc->input("Green"));
        graph_->connect(b, cc->input("Blue"));
        outs[0] = color_val(cc->output("Color"), a);
        break;
      }
      case TEX_NODE_SEPARATE_COLOR: {
        const TVal c = as_color(in(0));
        SeparateColorNode *sc = graph_->create_node<SeparateColorNode>();
        sc->set_color_type((NodeCombSepColorType)node.custom1);
        graph_->connect(c.value, sc->input("Color"));
        outs[0] = float_val(sc->output("Red"));
        outs[1] = float_val(sc->output("Green"));
        outs[2] = float_val(sc->output("Blue"));
        outs[3] = float_val(alpha_or_one(c));
        break;
      }
      case TEX_NODE_RGBTOBW: {
        const TVal c = as_color(in(0));
        RGBToBWNode *bw = graph_->create_node<RGBToBWNode>();
        graph_->connect(c.value, bw->input("Color"));
        outs[0] = float_val(bw->output("Val"));
        break;
      }
      case TEX_NODE_HUE_SAT: {
        ShaderOutput *hue = as_float_input(in(0));
        ShaderOutput *sat = as_float_input(in(1));
        ShaderOutput *val = as_float_input(in(2));
        ShaderOutput *fac = as_float_input(in(3));
        const TVal col = as_color(in(4));
        HSVNode *hsv = graph_->create_node<HSVNode>();
        graph_->connect(math_out(NODE_MATH_ADD, hue, float_const(0.5f)), hsv->input("Hue"));
        graph_->connect(sat, hsv->input("Saturation"));
        graph_->connect(val, hsv->input("Value"));
        graph_->connect(fac, hsv->input("Fac"));
        graph_->connect(col.value, hsv->input("Color"));
        outs[0] = color_val(hsv->output("Color"), col.alpha);
        break;
      }
      case TEX_NODE_INVERT: {
        const TVal c = as_color(in(0));
        InvertNode *inv = graph_->create_node<InvertNode>();
        graph_->connect(c.value, inv->input("Color"));
        graph_->connect(float_const(1.0f), inv->input("Fac"));
        outs[0] = color_val(inv->output("Color"), c.alpha);
        break;
      }
      case TEX_NODE_SCALE: {
        const TVal s = as_vector(in(1));
        ShaderOutput *pivot = as_vector(in(2)).value;
        ShaderOutput *local = vec_math(NODE_VECTOR_MATH_SUBTRACT, coord, pivot)->output("Vector");
        ShaderOutput *scaled = vec_math(NODE_VECTOR_MATH_MULTIPLY, local, s.value)->output("Vector");
        ShaderOutput *nco = vec_math(NODE_VECTOR_MATH_ADD, scaled, pivot)->output("Vector");
        if (node.custom2 == 1) {
          /* Repeat X/Y (material route): wrap X/Y into [0, 1), period 1; Z unchanged. */
          ShaderOutput *qx, *qy, *qz;
          separate_xyz(nco, qx, qy, qz);
          auto wrap01 = [&](ShaderOutput *v) {
            ShaderOutput *floored = math_out(NODE_MATH_FLOOR, v);
            return math_out(NODE_MATH_SUBTRACT, v, floored);
          };
          nco = combine_xyz(wrap01(qx), wrap01(qy), qz);
        }
        outs[0] = as_color(lower_input_index(node, 0, nco, allow_params));
        break;
      }
      case TEX_NODE_TRANSLATE: {
        ShaderOutput *delta = as_vector(in(1)).value;
        if (node.custom1 != 0) {
          const auto factor = blender::texture_translate_factor(node);
          ShaderOutput *mult = vector_const(make_float3(factor[0], factor[1], 1.0f));
          delta = vec_math(NODE_VECTOR_MATH_MULTIPLY, delta, mult)->output("Vector");
        }
        if (node.custom2 & 1) {
          delta = vec_math(NODE_VECTOR_MATH_SUBTRACT, as_vector(in(2)).value, delta)->output("Vector");
        }
        ShaderOutput *nco = vec_math(NODE_VECTOR_MATH_ADD, coord, delta)->output("Vector");
        outs[0] = as_color(lower_input_index(node, 0, nco, allow_params));
        break;
      }
      case TEX_NODE_ROTATE: {
        ShaderOutput *turns = as_float_input(in(1));
        const TVal axis = as_vector(in(2));
        ShaderOutput *pivot = as_vector(in(3)).value;
        ShaderOutput *local = vec_math(NODE_VECTOR_MATH_SUBTRACT, coord, pivot)->output("Vector");
        ShaderOutput *angle = math_out(NODE_MATH_MULTIPLY, turns, float_const(6.28318530717958647692f));
        ShaderOutput *ca = math_out(NODE_MATH_COSINE, angle);
        ShaderOutput *sa = math_out(NODE_MATH_SINE, angle);
        ShaderOutput *dot = vec_math(NODE_VECTOR_MATH_DOT_PRODUCT, local, axis.value)->output("Value");
        ShaderOutput *para_f = math_out(NODE_MATH_MULTIPLY,
                                        dot,
                                        math_out(NODE_MATH_SUBTRACT, float_const(1.0f), ca));
        ShaderOutput *para = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                                      axis.value,
                                      combine_xyz(para_f, para_f, para_f))->output("Vector");
        ShaderOutput *perp = vec_mul_scalar(local, ca);
        ShaderOutput *cp = vec_mul_scalar(
            vec_math(NODE_VECTOR_MATH_CROSS_PRODUCT, axis.value, local)->output("Vector"), sa);
        ShaderOutput *sum = vec_math(NODE_VECTOR_MATH_ADD, para, perp)->output("Vector");
        ShaderOutput *nco = vec_math(NODE_VECTOR_MATH_ADD, sum, cp)->output("Vector");
        nco = vec_math(NODE_VECTOR_MATH_ADD, nco, pivot)->output("Vector");
        outs[0] = as_color(lower_input_index(node, 0, nco, allow_params));
        break;
      }
      case TEX_NODE_AT: {
        const TVal t = as_vector(in(1));
        outs[0] = as_color(lower_input_index(node, 0, t.value, allow_params));
        break;
      }
      case TEX_NODE_DISTANCE: {
        const TVal a = as_vector(in(0));
        const TVal b = as_vector(in(1));
        ShaderOutput *d = vec_math(NODE_VECTOR_MATH_DISTANCE, a.value, b.value)->output("Value");
        outs[0] = float_val(d);
        break;
      }
      case TEX_NODE_NORMAL_BLEND: {
        /* PBR04 Normal Blend: Normal Format bits in custom2 (bit 0 A, bit 1 B, bit 2 output;
         * set = DirectX -Y). Keep in sync with node_texture_normal_blend_math.hh and the GLSL
         * emitter in node_texture_gpu.cc. */
        int mode = int(node.custom1);
        if (mode < 0 || mode > 3) {
          mode = 0;
        }
        const bool directx_a = (int(node.custom2) & (1 << 0)) != 0;
        const bool directx_b = (int(node.custom2) & (1 << 1)) != 0;
        const bool directx_out = (int(node.custom2) & (1 << 2)) != 0;
        const TVal ca = as_color(in(0));
        const TVal cb = as_color(in(1));
        ShaderOutput *factor_in = as_float_input(in(2));
        ShaderOutput *mask_in = as_float_input(in(3));
        auto safe_normalize = [&](ShaderOutput *v) -> ShaderOutput * {
          ShaderOutput *l2 = vec_math(NODE_VECTOR_MATH_DOT_PRODUCT, v, v)->output("Value");
          ShaderOutput *valid = math_out(NODE_MATH_GREATER_THAN, l2, float_const(1e-12f));
          ShaderOutput *n = vec_math(NODE_VECTOR_MATH_NORMALIZE, v)->output("Vector");
          MixVectorNode *mix = graph_->create_node<MixVectorNode>();
          mix->set_use_clamp(false);
          graph_->connect(vector_const(make_float3(0.0f, 0.0f, 1.0f)), mix->input("A"));
          graph_->connect(n, mix->input("B"));
          graph_->connect(valid, mix->input("Factor"));
          return mix->output("Result");
        };
        auto decode_safe = [&](ShaderOutput *rgb, const bool directx) -> ShaderOutput * {
          ShaderOutput *scaled = vec_mul_scalar(rgb, float_const(2.0f));
          ShaderOutput *v = vec_math(NODE_VECTOR_MATH_SUBTRACT,
                                     scaled,
                                     vector_const(make_float3(1.0f)))
                                ->output("Vector");
          if (directx) {
            v = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                         v,
                         vector_const(make_float3(1.0f, -1.0f, 1.0f)))
                    ->output("Vector");
          }
          return safe_normalize(v);
        };
        auto mix_vec = [&](ShaderOutput *a, ShaderOutput *b, ShaderOutput *fac) -> ShaderOutput * {
          MixVectorNode *mix = graph_->create_node<MixVectorNode>();
          mix->set_use_clamp(false);
          graph_->connect(a, mix->input("A"));
          graph_->connect(b, mix->input("B"));
          graph_->connect(fac, mix->input("Factor"));
          return mix->output("Result");
        };
        ShaderOutput *a = decode_safe(ca.value, directx_a);
        ShaderOutput *b = decode_safe(cb.value, directx_b);
        ShaderOutput *w = clamp_float(math_out(NODE_MATH_MULTIPLY, factor_in, mask_in), 0.0f, 1.0f);
        ShaderOutput *r;
        if (mode == 3) {
          r = mix_vec(a, b, w);
        }
        else {
          ShaderOutput *ax, *ay, *az, *bx, *by, *bz;
          separate_xyz(a, ax, ay, az);
          separate_xyz(b, bx, by, bz);
          ShaderOutput *blended;
          if (mode == 1) {
            ShaderOutput *tz = math_out(NODE_MATH_ADD, az, float_const(1.0f));
            ShaderOutput *t = combine_xyz(ax, ay, tz);
            ShaderOutput *u = combine_xyz(math_out(NODE_MATH_MULTIPLY, bx, float_const(-1.0f)),
                                           math_out(NODE_MATH_MULTIPLY, by, float_const(-1.0f)),
                                           bz);
            ShaderOutput *d = vec_math(NODE_VECTOR_MATH_DOT_PRODUCT, t, u)->output("Value");
            ShaderOutput *td = vec_math(NODE_VECTOR_MATH_MULTIPLY, t, combine_xyz(d, d, d))
                                   ->output("Vector");
            ShaderOutput *uz = vec_math(NODE_VECTOR_MATH_MULTIPLY, u, combine_xyz(tz, tz, tz))
                                   ->output("Vector");
            blended = vec_math(NODE_VECTOR_MATH_SUBTRACT, td, uz)->output("Vector");
          }
          else if (mode == 2) {
            blended = combine_xyz(math_out(NODE_MATH_ADD, ax, bx),
                                  math_out(NODE_MATH_ADD, ay, by),
                                  az);
          }
          else {
            blended = combine_xyz(math_out(NODE_MATH_ADD, ax, bx),
                                  math_out(NODE_MATH_ADD, ay, by),
                                  math_out(NODE_MATH_MULTIPLY, az, bz));
          }
          blended = safe_normalize(blended);
          r = mix_vec(a, blended, w);
        }
        r = safe_normalize(r);
        ShaderOutput *encoded = vec_math(NODE_VECTOR_MATH_ADD,
                                         vec_mul_scalar(r, float_const(0.5f)),
                                         vector_const(make_float3(0.5f)))
                                    ->output("Vector");
        if (directx_out) {
          ShaderOutput *ex, *ey, *ez;
          separate_xyz(encoded, ex, ey, ez);
          encoded = combine_xyz(ex, math_out(NODE_MATH_SUBTRACT, float_const(1.0f), ey), ez);
        }
        outs[0] = color_val(encoded, alpha_or_one(ca));
        break;
      }
      case TEX_NODE_NORMAL_INTENSITY: {
        /* PBR06 Normal Intensity: Normal Format bits in custom2 (bit 0 input, bit 1 output;
         * set = DirectX -Y). Keep in sync with node_texture_normal_intensity_math.hh and the GLSL
         * emitter in node_texture_gpu.cc. */
        const bool directx_in = (int(node.custom2) & (1 << 0)) != 0;
        const bool directx_out = (int(node.custom2) & (1 << 1)) != 0;
        const TVal ca = as_color(in(0));
        ShaderOutput *intensity = as_float_input(in(1));
        auto safe_normalize = [&](ShaderOutput *v) -> ShaderOutput * {
          ShaderOutput *l2 = vec_math(NODE_VECTOR_MATH_DOT_PRODUCT, v, v)->output("Value");
          ShaderOutput *valid = math_out(NODE_MATH_GREATER_THAN, l2, float_const(1e-12f));
          ShaderOutput *n = vec_math(NODE_VECTOR_MATH_NORMALIZE, v)->output("Vector");
          MixVectorNode *mix = graph_->create_node<MixVectorNode>();
          mix->set_use_clamp(false);
          graph_->connect(vector_const(make_float3(0.0f, 0.0f, 1.0f)), mix->input("A"));
          graph_->connect(n, mix->input("B"));
          graph_->connect(valid, mix->input("Factor"));
          return mix->output("Result");
        };
        ShaderOutput *scaled = vec_mul_scalar(ca.value, float_const(2.0f));
        ShaderOutput *v = vec_math(NODE_VECTOR_MATH_SUBTRACT,
                                   scaled,
                                   vector_const(make_float3(1.0f)))
                              ->output("Vector");
        if (directx_in) {
          v = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                       v,
                       vector_const(make_float3(1.0f, -1.0f, 1.0f)))
                  ->output("Vector");
        }
        v = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                     v,
                     combine_xyz(intensity, intensity, float_const(1.0f)))
                ->output("Vector");
        ShaderOutput *n = safe_normalize(v);
        ShaderOutput *near_zero = math_out(NODE_MATH_LESS_THAN,
                                           math_out(NODE_MATH_ABSOLUTE, intensity),
                                           float_const(1e-12f));
        MixVectorNode *flat_mix = graph_->create_node<MixVectorNode>();
        flat_mix->set_use_clamp(false);
        graph_->connect(vector_const(make_float3(0.0f, 0.0f, 1.0f)), flat_mix->input("A"));
        graph_->connect(n, flat_mix->input("B"));
        graph_->connect(near_zero, flat_mix->input("Factor"));
        n = flat_mix->output("Result");
        ShaderOutput *enc = vec_math(NODE_VECTOR_MATH_ADD,
                                     vec_mul_scalar(n, float_const(0.5f)),
                                     vector_const(make_float3(0.5f)))
                                ->output("Vector");
        if (directx_out) {
          ShaderOutput *ex, *ey, *ez;
          separate_xyz(enc, ex, ey, ez);
          enc = combine_xyz(ex, math_out(NODE_MATH_SUBTRACT, float_const(1.0f), ey), ez);
        }
        outs[0] = color_val(enc, alpha_or_one(ca));
        break;
      }
      case TEX_NODE_NORMAL_FORMAT_CONVERT: {
        /* PBR08 Normal Format Convert: Source/Target Normal Format bits in custom2 (bit 0 source,
         * bit 1 target; set = DirectX -Y). Keep in sync with
         * node_texture_normal_format_convert_math.hh and the GLSL emitter in
         * node_texture_gpu.cc. */
        const bool directx_source = (int(node.custom2) & (1 << 0)) != 0;
        const bool directx_target = (int(node.custom2) & (1 << 1)) != 0;
        const TVal ca = as_color(in(0));
        if (directx_source == directx_target) {
          outs[0] = color_val(ca.value, alpha_or_one(ca));
          break;
        }
        ShaderOutput *ex, *ey, *ez;
        separate_xyz(ca.value, ex, ey, ez);
        ShaderOutput *enc = combine_xyz(
            ex, math_out(NODE_MATH_SUBTRACT, float_const(1.0f), ey), ez);
        outs[0] = color_val(enc, alpha_or_one(ca));
        break;
      }
      case TEX_NODE_NORMAL_COMBINE: {
        /* PBR05 Normal Combine: Normal Format bits in custom2 (bit 0 A, bit 1 B, bit 2 output;
         * set = DirectX -Y). Keep in sync with node_texture_normal_combine_math.hh and the GLSL
         * emitter in node_texture_gpu.cc. */
        const bool directx_a = (int(node.custom2) & (1 << 0)) != 0;
        const bool directx_b = (int(node.custom2) & (1 << 1)) != 0;
        const bool directx_out = (int(node.custom2) & (1 << 2)) != 0;
        const TVal ca = as_color(in(0));
        const TVal cb = as_color(in(1));
        ShaderOutput *strength = as_float_input(in(2));
        auto safe_normalize = [&](ShaderOutput *v) -> ShaderOutput * {
          ShaderOutput *l2 = vec_math(NODE_VECTOR_MATH_DOT_PRODUCT, v, v)->output("Value");
          ShaderOutput *valid = math_out(NODE_MATH_GREATER_THAN, l2, float_const(1e-12f));
          ShaderOutput *n = vec_math(NODE_VECTOR_MATH_NORMALIZE, v)->output("Vector");
          MixVectorNode *mix = graph_->create_node<MixVectorNode>();
          mix->set_use_clamp(false);
          graph_->connect(vector_const(make_float3(0.0f, 0.0f, 1.0f)), mix->input("A"));
          graph_->connect(n, mix->input("B"));
          graph_->connect(valid, mix->input("Factor"));
          return mix->output("Result");
        };
        auto decode_safe = [&](ShaderOutput *rgb, const bool directx) -> ShaderOutput * {
          ShaderOutput *scaled = vec_mul_scalar(rgb, float_const(2.0f));
          ShaderOutput *v = vec_math(NODE_VECTOR_MATH_SUBTRACT,
                                     scaled,
                                     vector_const(make_float3(1.0f)))
                                ->output("Vector");
          if (directx) {
            v = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                         v,
                         vector_const(make_float3(1.0f, -1.0f, 1.0f)))
                    ->output("Vector");
          }
          return safe_normalize(v);
        };
        ShaderOutput *a = decode_safe(ca.value, directx_a);
        ShaderOutput *b = decode_safe(cb.value, directx_b);
        ShaderOutput *ax, *ay, *az, *bx, *by, *bz;
        separate_xyz(a, ax, ay, az);
        separate_xyz(b, bx, by, bz);
        ShaderOutput *za = math_out(NODE_MATH_MAXIMUM, az, float_const(1e-4f));
        ShaderOutput *zb = math_out(NODE_MATH_MAXIMUM, bz, float_const(1e-4f));
        ShaderOutput *sx = math_out(NODE_MATH_ADD,
                                    math_out(NODE_MATH_DIVIDE, ax, za),
                                    math_out(NODE_MATH_MULTIPLY,
                                             strength,
                                             math_out(NODE_MATH_DIVIDE, bx, zb)));
        ShaderOutput *sy = math_out(NODE_MATH_ADD,
                                    math_out(NODE_MATH_DIVIDE, ay, za),
                                    math_out(NODE_MATH_MULTIPLY,
                                             strength,
                                             math_out(NODE_MATH_DIVIDE, by, zb)));
        ShaderOutput *n = vec_math(NODE_VECTOR_MATH_NORMALIZE,
                                   combine_xyz(sx, sy, float_const(1.0f)))
                              ->output("Vector");
        ShaderOutput *enc = vec_math(NODE_VECTOR_MATH_ADD,
                                     vec_mul_scalar(n, float_const(0.5f)),
                                     vector_const(make_float3(0.5f)))
                                ->output("Vector");
        if (directx_out) {
          ShaderOutput *ex, *ey, *ez;
          separate_xyz(enc, ex, ey, ez);
          enc = combine_xyz(ex, math_out(NODE_MATH_SUBTRACT, float_const(1.0f), ey), ez);
        }
        ShaderOutput *alpha = math_out(NODE_MATH_MULTIPLY, alpha_or_one(ca), alpha_or_one(cb));
        outs[0] = color_val(enc, alpha);
        break;
      }
      case TEX_NODE_VALTORGB: {
        const TVal fac = in(0);
        ShaderOutput *f = as_float_input(fac);
        const blender::ColorBand *coba = static_cast<const blender::ColorBand *>(node.storage);
        if (coba == nullptr) {
          fail("Missing color ramp");
          return zero_outs();
        }
        RGBRampNode *ramp = graph_->create_node<RGBRampNode>();
        array<packed_float3> ramp_values;
        array<float> ramp_alpha;
        colorramp_to_array(*coba, ramp_values, ramp_alpha, RAMP_TABLE_SIZE);
        ramp->set_ramp(ramp_values);
        ramp->set_ramp_alpha(ramp_alpha);
        ramp->set_interpolate(coba->ipotype != blender::COLBAND_INTERP_CONSTANT);
        graph_->connect(f, ramp->input("Fac"));
        outs[0] = color_val(ramp->output("Color"), ramp->output("Alpha"));
        break;
      }
      case TEX_NODE_VECTOR_ROTATE: {
        VectorRotateNode *rotation = graph_->create_node<VectorRotateNode>();
        rotation->set_rotate_type((NodeVectorRotateType)node.custom1);
        rotation->set_invert(node.custom2 != 0);
        graph_->connect(as_vector(in(0)).value, rotation->input("Vector"));
        graph_->connect(as_vector(in(1)).value, rotation->input("Center"));
        if (node.custom1 == blender::NODE_VECTOR_ROTATE_TYPE_EULER_XYZ) {
          graph_->connect(as_vector(in(4)).value, rotation->input("Rotation"));
        }
        else {
          if (node.custom1 == blender::NODE_VECTOR_ROTATE_TYPE_AXIS) {
            graph_->connect(as_vector(in(2)).value, rotation->input("Axis"));
          }
          graph_->connect(as_float_input(in(3)), rotation->input("Angle"));
        }
        outs[0] = vector_val(rotation->output("Vector"));
        break;
      }
      case TEX_NODE_CURVE_VECTOR: {
        const auto *mapping = static_cast<const blender::CurveMapping *>(node.storage);
        if (!mapping) {
          fail("Vector Curves: missing curve mapping");
          return zero_outs();
        }
        VectorCurvesNode *curve = graph_->create_node<VectorCurvesNode>();
        array<packed_float3> values;
        float min_x, max_x;
        curvemapping_color_to_array(*mapping, values, RAMP_TABLE_SIZE, false);
        curvemapping_minmax(*mapping, 3, &min_x, &max_x);
        curve->set_min_x(min_x);
        curve->set_max_x(max_x);
        curve->set_curves(values);
        curve->set_extrapolate((mapping->flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
        graph_->connect(as_float_input(in(0)), curve->input("Fac"));
        graph_->connect(as_vector(in(1)).value, curve->input("Vector"));
        outs[0] = vector_val(curve->output("Vector"));
        break;
      }
      case TEX_NODE_CURVE_RGB: {
        const TVal c = as_color(in(0));
        blender::CurveMapping *mapping = static_cast<blender::CurveMapping *>(node.storage);
        if (mapping == nullptr) {
          fail("Missing curve mapping");
          return zero_outs();
        }
        RGBCurvesNode *curves = graph_->create_node<RGBCurvesNode>();
        array<packed_float3> curve_mapping_curves;
        float min_x, max_x;
        curvemapping_color_to_array(*mapping, curve_mapping_curves, RAMP_TABLE_SIZE, true);
        curvemapping_minmax(*mapping, 4, &min_x, &max_x);
        curves->set_min_x(min_x);
        curves->set_max_x(max_x);
        curves->set_curves(curve_mapping_curves);
        curves->set_extrapolate((mapping->flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
        curves->set_fac(1.0f);
        graph_->connect(c.value, curves->input("Color"));
        outs[0] = color_val(curves->output("Color"), c.alpha);
        break;
      }
      case TEX_NODE_CURVE_FLOAT:
      case TEX_NODE_CURVE_TIME: {
        blender::CurveMapping *mapping = static_cast<blender::CurveMapping *>(node.storage);
        if (mapping == nullptr) {
          fail("Missing curve mapping");
          return zero_outs();
        }
        FloatCurveNode *curve = graph_->create_node<FloatCurveNode>();
        array<float> curve_mapping_curve;
        float min_x, max_x;
        curvemapping_float_to_array(*mapping, curve_mapping_curve, RAMP_TABLE_SIZE);
        curvemapping_minmax(*mapping, 1, &min_x, &max_x);
        curve->set_min_x(min_x);
        curve->set_max_x(max_x);
        curve->set_curve(curve_mapping_curve);
        curve->set_extrapolate((mapping->flag & blender::CUMA_EXTEND_EXTRAPOLATE) != 0);
        if (node.type_legacy == TEX_NODE_CURVE_FLOAT) {
          graph_->connect(as_float_input(in(0)), curve->input("Factor"));
          graph_->connect(as_float_input(in(1)), curve->input("Value"));
          outs[0] = float_val(curve->output("Value"));
          break;
        }
        curve->set_fac(1.0f);
        ShaderOutput *fac = float_const(0.0f);
        if (node.custom1 < node.custom2) {
          SceneTimeNode *st = graph_->create_node<SceneTimeNode>();
          ShaderOutput *frame = st->output("Frame");
          ShaderOutput *num = math_out(NODE_MATH_SUBTRACT,
                                       frame,
                                       float_const(float(node.custom1)));
          fac = math_out(NODE_MATH_DIVIDE,
                         num,
                         float_const(float(node.custom2 - node.custom1)));
        }
        graph_->connect(fac, curve->input("Value"));
        outs[0] = float_val(curve->output("Value"));
        break;
      }
      case TEX_NODE_BRICKS: {
        const TVal c1 = as_color(in(0));
        const TVal c2 = as_color(in(1));
        const TVal mortar = as_color(in(2));
        ShaderOutput *thickness = as_float_input(in(3));
        ShaderOutput *bias = as_float_input(in(4));
        ShaderOutput *bw = as_float_input(in(5));
        ShaderOutput *rh = as_float_input(in(6));
        TextureClassicNode *cls = create_classic(11);
        cls->set_brick_offset(node.custom3);
        cls->set_brick_squash(node.custom4);
        cls->set_brick_offset_freq(node.custom1);
        cls->set_brick_squash_freq(node.custom2);
        graph_->connect(coord, cls->input("Vector"));
        graph_->connect(c1.value, cls->input("Color1"));
        graph_->connect(c2.value, cls->input("Color2"));
        graph_->connect(mortar.value, cls->input("Color3"));
        graph_->connect(thickness, cls->input("F1"));
        graph_->connect(bias, cls->input("F2"));
        graph_->connect(bw, cls->input("F3"));
        graph_->connect(rh, cls->input("F4"));
        outs[0] = color_val(cls->output("Color"), nullptr);
        break;
      }
      case TEX_NODE_IMAGE: {
        blender::Image *b_image = blender::id_cast<blender::Image *>(node.id);
        blender::ImageUser *b_iuser = static_cast<blender::ImageUser *>(node.storage);
        if (b_image == nullptr || b_iuser == nullptr) {
          fail("Missing image");
          return zero_outs();
        }
        ImageTextureNode *image_node = graph_->create_node<ImageTextureNode>();
        image_node->set_interpolation((InterpolationType)validate_enum_value(
            node.custom1, INTERPOLATION_NUM_TYPES, INTERPOLATION_LINEAR));
        image_node->set_extension((ExtensionType)validate_enum_value(
            node.custom2, EXTENSION_NUM_TYPES, EXTENSION_REPEAT));
        image_node->set_projection(NODE_IMAGE_PROJ_FLAT);
        const blender::eImageSource b_image_source = blender::eImageSource(b_image->source);
        image_node->set_colorspace(ustring(b_image->colorspace_settings.name));
        image_node->set_animated(is_image_animated(b_image_source, *b_iuser));
        ImageAlphaType alpha_type = get_image_alpha_type(*b_image);
        {
          void *img_lock = nullptr;
          blender::ImBuf *ibuf = blender::BKE_image_acquire_ibuf(b_image, b_iuser, &img_lock);
          const bool is_float = (ibuf != nullptr && ibuf->float_data() != nullptr);
          if (ibuf != nullptr) {
            blender::BKE_image_release_ibuf(b_image, ibuf, img_lock);
          }
          /* The Texture Editor reads ImBuf float buffers directly (premultiplied
           * convention), while Cycles would associate straight float images again. */
          if (is_float) {
            alpha_type = IMAGE_ALPHA_CHANNEL_PACKED;
          }
        }
        image_node->set_alpha_type(alpha_type);
        if (b_image_source == blender::IMA_SRC_TILED) {
          array<int> tiles;
          for (blender::ImageTile &b_tile : b_image->tiles) {
            tiles.push_back_slow(b_tile.tile_number);
          }
          image_node->set_tiles(tiles);
        }
        const bool is_builtin = image_is_builtin(*b_image, b_engine_);
        if (is_builtin) {
          const int scene_frame = b_scene_.r.cfra;
          const int image_frame = image_user_frame_number(*b_iuser, *b_image, scene_frame);
          if (b_image_source != blender::IMA_SRC_TILED) {
            image_node->handle = scene_->image_manager->add_image(
                make_unique<BlenderImageLoader>(b_image,
                                                b_iuser,
                                                image_frame,
                                                0,
                                                (b_engine_.flag & blender::RE_ENGINE_PREVIEW) != 0),
                image_node->image_params());
          }
          else {
            vector<unique_ptr<ImageLoader>> loaders;
            loaders.reserve(image_node->get_tiles().size());
            for (const int tile_number : image_node->get_tiles()) {
              loaders.push_back(make_unique<BlenderImageLoader>(
                  b_image,
                  b_iuser,
                  image_frame,
                  tile_number,
                  (b_engine_.flag & blender::RE_ENGINE_PREVIEW) != 0));
            }
            image_node->handle = scene_->image_manager->add_image(std::move(loaders),
                                                                  image_node->image_params());
          }
        }
        else {
          const ustring filename = ustring(
              image_user_file_path(b_data_, *b_iuser, *b_image, b_scene_.r.cfra));
          image_node->set_filename(filename);
        }
        const blender::bNodeSocket *vec_sock = node.inputs.first();
        const blender::bNodeLink *vlink = (vec_sock != nullptr) ? vec_sock->link : nullptr;
        if (vlink != nullptr && !(vlink->flag & blender::NODE_LINK_MUTED) &&
            vlink->fromnode != nullptr && vlink->fromsock != nullptr &&
            (vlink->flag & blender::NODE_LINK_VALID))
        {
          const TVal v = as_vector(resolve_input(node, vec_sock, coord, allow_params));
          graph_->connect(v.value, image_node->input("Vector"));
        }
        else {
          ShaderOutput *uv = vec_math(NODE_VECTOR_MATH_MULTIPLY,
                                      coord,
                                      vector_const(make_float3(0.5f)))->output("Vector");
          uv = vec_math(NODE_VECTOR_MATH_ADD, uv, vector_const(make_float3(0.5f)))
                   ->output("Vector");
          graph_->connect(uv, image_node->input("Vector"));
        }
        ShaderOutput *alpha = image_node->output("Alpha");
        outs[0] = color_val(image_node->output("Color"), alpha);
        if (out_count > 1) {
          outs[1] = float_val(alpha);
        }
        break;
      }
      case TEX_NODE_TEXTURE: {
        const blender::Tex *nested = blender::id_cast<const blender::Tex *>(node.id);
        if (nested == nullptr || node.custom2) {
          fail("Missing texture");
          return zero_outs();
        }
        if (!nested->use_nodes || nested->nodetree == nullptr) {
          fail("Nested texture has no node tree");
          return zero_outs();
        }
        for (const blender::Tex *active : nested_stack_) {
          if (active == nested) {
            fail("Recursive texture dependency");
            return zero_outs();
          }
        }
        if (root_texture_ == nested) {
          fail("Recursive texture dependency");
          return zero_outs();
        }
        ShaderOutput *nco = coord;
        const blender::bNodeSocket *vec_sock = nullptr;
        {
          int i = 0;
          for (const blender::bNodeSocket &s : node.inputs) {
            if (i == 2) { vec_sock = &s; break; }
            i++;
          }
        }
        if (vec_sock != nullptr && vec_sock->link != nullptr &&
            !(vec_sock->link->flag & blender::NODE_LINK_MUTED) &&
            vec_sock->link->fromnode != nullptr && (vec_sock->link->flag & blender::NODE_LINK_VALID))
        {
          nco = as_vector(resolve_input(node, vec_sock, coord, allow_params)).value;
        }
        nested_stack_.push_back(nested);
        const void *prev_context = current_context_;
        current_context_ = nested;
        blender::bNodeTree *nnt = nested->nodetree;
        blender::BKE_ntree_update_after_single_tree_change(*G.main, *nnt);
        nnt->ensure_topology_cache();
        const blender::bNode *out_node = blender::BKE_texture_selected_output_node(nested);
        if (out_node == nullptr || out_node->inputs.first() == nullptr) {
          current_context_ = prev_context;
          nested_stack_.pop_back();
          fail("Nested texture has no output");
          return zero_outs();
        }
        const int channel = int(out_node->custom2);
        const TVal raw = resolve_input(*out_node, out_node->inputs.first(), nco, false);
        TVal color_out;
        ShaderOutput *tin_out = float_const(0.0f);
        ShaderOutput *alpha_out = nullptr;
        if (channel == int(blender::TextureChannel::Float)) {
          ShaderOutput *v = as_float_target(raw);
          if (out_node->custom3 < out_node->custom4) {
            v = clamp_float(v, out_node->custom3, out_node->custom4);
          }
          color_out = color_val(combine_xyz(v, v, v), nullptr);
          tin_out = v;
          alpha_out = nullptr;
        }
        else if (channel == int(blender::TextureChannel::Vector)) {
          TVal v = as_vector(raw);
          if (out_node->custom3 < out_node->custom4) {
            v.value = clamp_vector(v.value, out_node->custom3, out_node->custom4);
          }
          color_out = color_val(v.value, nullptr);
          tin_out = vector_x(v.value);
          alpha_out = nullptr;
        }
        else {
          TVal c = as_color(raw);
          color_out = c;
          tin_out = rgb_mean(c.value);
          alpha_out = c.alpha;
        }
        current_context_ = prev_context;
        nested_stack_.pop_back();
        outs[0] = color_out;
        if (out_count > 1) outs[1] = float_val(tin_out);
        if (out_count > 2) outs[2] = float_val(alpha_out ? alpha_out : float_const(1.0f));
        break;
      }
      default: {
        if (node.type_legacy >= TEX_NODE_PROC && node.type_legacy < TEX_NODE_PROC_MAX) {
          const blender::Tex *tex = static_cast<const blender::Tex *>(node.storage);
          if (tex == nullptr) {
            fail("Missing texture parameters");
            return zero_outs();
          }
          int variant = -1;
          switch (tex->type) {
            case blender::TEX_CLOUDS: variant = 1; break;
            case blender::TEX_WOOD: variant = 2; break;
            case blender::TEX_MARBLE: variant = 3; break;
            case blender::TEX_MAGIC: variant = 4; break;
            case blender::TEX_BLEND: variant = 5; break;
            case blender::TEX_STUCCI: variant = 6; break;
            case blender::TEX_MUSGRAVE: variant = 7; break;
            case blender::TEX_VORONOI: variant = 8; break;
            case blender::TEX_DISTNOISE: variant = 9; break;
            case blender::TEX_NOISE: variant = 10; break;
            default: break;
          }
          if (variant < 0) {
            fail("Unsupported procedural texture");
            return zero_outs();
          }
          const TVal c1 = as_color(in(0));
          const TVal c2 = as_color(in(1));
          TextureClassicNode *cls = create_classic(variant);
          set_classic_from_tex(cls, *tex);
          if (variant == 10) {
            int flags = 0;
            if (tex->flag & blender::TEX_NO_CLAMP) flags |= 1;
            if (tex->flag & blender::TEX_FLIPBLEND) flags |= 2;
            flags |= ((int(node.identifier) & 0xff) << 8);
            cls->set_flags(flags);
          }
          graph_->connect(coord, cls->input("Vector"));
          graph_->connect(c1.value, cls->input("Color1"));
          graph_->connect(c2.value, cls->input("Color2"));
          const int n_floats = std::max(0, tex_count_sockets(node.inputs) - 2);
          for (int i = 0; i < n_floats && i < 10; i++) {
            ShaderOutput *f = as_float_input(lower_input_index(node, 2 + i, coord, allow_params));
            char name[8];
            SNPRINTF(name, "F%d", i + 1);
            graph_->connect(f, cls->input(name));
          }
          bool is_rgb = false;
          if (variant == 1 && tex->stype == blender::TEX_COLOR) is_rgb = true;
          if (variant == 4) is_rgb = true;
          if (variant == 8 && ELEM(tex->vn_coltype,
                                             blender::TEX_COL1,
                                             blender::TEX_COL2,
                                             blender::TEX_COL3))
          {
            is_rgb = true;
          }
          ShaderOutput *alpha = nullptr;
          if (!is_rgb && (c1.alpha != nullptr || c2.alpha != nullptr)) {
            ShaderOutput *fac = cls->output("Fac");
            alpha = mix_float(fac, alpha_or_one(c1), alpha_or_one(c2));
          }
          outs[0] = color_val(cls->output("Color"), alpha);
        }
        else {
          fail("Unsupported texture node in Cycles");
          return zero_outs();
        }
        break;
      }
    }
    return outs;
  }

  ShaderOutput *lower_target(const blender::bNode &consumer,
                             const blender::bNodeSocket &socket)
  {
    using namespace blender;
    const Tex *texture = id_cast<const Tex *>(consumer.id);
    if (texture == nullptr || !texture->use_nodes || texture->nodetree == nullptr) {
      error_ = "Texture has no node tree";
      return nullptr;
    }
    const bNode *out_node = nullptr;
    bool is_alpha = false;
    {
      const auto published = tex_published_sockets_get(texture, tex_consumer_output_id(consumer));
      if (socket.index() < 0 || static_cast<size_t>(socket.index()) >= published.size()) {
        error_ = "Socket does not match published texture outputs";
        return nullptr;
      }
      const TexPublishedSocket &published_socket = published[socket.index()];
      out_node = published_socket.output_node;
      is_alpha = published_socket.alpha;
    }
    if (out_node == nullptr) {
      error_ = "No supported output node in texture";
      return nullptr;
    }
    if (out_node->inputs.first() == nullptr) {
      error_ = "Output node has no input socket";
      return nullptr;
    }
    TexMaterializedOutput materialized;
    char materialize_error[256] = "";
    if (!tex_material_materialize_output(*texture,
                                         *out_node,
                                         b_scene_.r.cfra,
                                         0,
                                         0,
                                         0.0f,
                                         materialized,
                                         materialize_error,
                                         sizeof(materialize_error)))
    {
      error_ = std::string("Texture Output: ") + materialize_error;
      failed_ = true;
      return nullptr;
    }
    ImageTextureNode *image_node = graph_->create_node<ImageTextureNode>();
    image_node->set_interpolation(INTERPOLATION_LINEAR);
    image_node->set_extension(EXTENSION_EXTEND);
    image_node->set_projection(NODE_IMAGE_PROJ_FLAT);
    image_node->set_colorspace(ustring("Non-Color"));
    image_node->set_animated(false);
    image_node->set_alpha_type(IMAGE_ALPHA_CHANNEL_PACKED);
    image_node->handle = scene_->image_manager->add_image(
        make_unique<BlenderImageLoader>(materialized.image,
                                        materialized.image_user,
                                        0,
                                        0,
                                        (b_engine_.flag & blender::RE_ENGINE_PREVIEW) != 0),
        image_node->image_params());
    graph_->connect(root_coordinate(), image_node->input("Vector"));
    ShaderOutput *color = image_node->output("Color");
    ShaderOutput *value = nullptr;
    if (socket.type == blender::SOCK_FLOAT) {
      if (is_alpha) {
        value = image_node->output("Alpha");
      }
      else {
        SeparateColorNode *sc = graph_->create_node<SeparateColorNode>();
        graph_->connect(color, sc->input("Color"));
        value = sc->output("Red");
      }
    }
    else {
      value = color;
    }
    failed_ = false;
    error_.clear();
    return value;
  }

 private:
  struct Key {
    const blender::bNode *node;
    int out;
    ShaderOutput *coord;
    bool allow_params;
    const void *context;
    bool operator<(const Key &o) const
    {
      if (node != o.node) return node < o.node;
      if (out != o.out) return out < o.out;
      if (coord != o.coord) return coord < o.coord;
      if (allow_params != o.allow_params) return allow_params < o.allow_params;
      return context < o.context;
    }
  };

  struct GroupCtx {
    const blender::bNodeTree *tree = nullptr;
    const blender::bNode *group_node = nullptr;
    std::vector<TVal> inputs;
  };

  Scene *scene_;
  blender::RenderEngine &b_engine_;
  blender::Main &b_data_;
  blender::Scene &b_scene_;
  ShaderGraph *graph_;
  PtrInputMap &input_map_;
  const blender::Tex *root_texture_;
  const blender::bNode *consumer_;
  blender::ID &b_id_;
  bool failed_ = false;
  std::string error_;
  std::map<Key, TVal> cache_;
  std::map<float, ShaderOutput *> float_consts_;
  std::map<const blender::bNodeSocket *, ConvertNode *> consumer_proxies_;
  std::vector<const blender::Tex *> nested_stack_;
  std::vector<GroupCtx> group_stack_;
  const void *current_context_ = nullptr;
};

/** \} */


static void add_nodes_inlined(Scene *scene,
                              blender::RenderEngine &b_engine,
                              blender::Main &b_data,
                              blender::Scene &b_scene,
                              blender::Depsgraph &b_depsgraph,
                              ShaderGraph *graph,
                              blender::bNodeTree &b_ntree,
                              const ProxyMap &proxy_input_map,
                              const ProxyMap &proxy_output_map)
{
  using blender::operator""_ustr;
  /* add nodes */
  PtrInputMap input_map;
  PtrOutputMap output_map;

  /* find the node to use for output if there are multiple */
  const blender::bNode *output_node = ntreeShaderOutputNode(&b_ntree, blender::SHD_OUTPUT_CYCLES);

  /* add nodes */
  for (blender::bNode *b_node : b_ntree.all_nodes()) {
    if (b_node->is_muted() || b_node->is_reroute()) {
      /* replace muted node with internal links */
      for (blender::bNodeInternalLink &b_link : b_node->runtime->internal_links) {
        blender::bNodeSocket *to_socket = b_link.out;
        const SocketType::Type to_socket_type = convert_socket_type(*to_socket);
        if (to_socket_type == SocketType::UNDEFINED) {
          continue;
        }

        ConvertNode *proxy = graph->create_node<ConvertNode>(to_socket_type, to_socket_type, true);

        /* Muted nodes can result in multiple Cycles input sockets mapping to the same Blender
         * input socket, so this needs to be a multimap. */
        input_map.emplace(b_link.in, proxy->inputs[0]);
        output_map[b_link.out] = proxy->outputs[0];
      }
    }
    else if (b_node->is_type("ShaderNodeTexProcedural"_ustr)) {
      const blender::Tex *texture = blender::id_cast<const blender::Tex *>(b_node->id);
      TexTreeLower lower(scene,
                         b_engine,
                         b_data,
                         b_scene,
                         graph,
                         input_map,
                         texture,
                         b_node,
                         b_ntree.id);
      for (blender::bNodeSocket *socket : b_node->output_sockets()) {
        if (!socket->is_directly_linked()) {
          continue;
        }
        ShaderOutput *value = nullptr;
        if (texture != nullptr && socket->is_available()) {
          value = lower.lower_target(*b_node, *socket);
          if (value == nullptr) {
            fprintf(stderr,
                    "[Texture Cycles] %s: %s\n",
                    socket->name,
                    lower.error().c_str());
          }
        }
        if (value == nullptr) {
          if (socket->type == blender::SOCK_FLOAT) {
            ValueNode *error = graph->create_node<ValueNode>();
            error->set_value(1.0f);
            value = error->outputs[0];
          }
          else {
            ColorNode *error = graph->create_node<ColorNode>();
            error->set_value(make_float3(1.0f, 0.0f, 1.0f));
            value = error->outputs[0];
          }
        }
        output_map[socket] = value;
      }
    }
    else if (b_node->is_group()) {
      blender::bNodeTree *b_group_ntree = blender::id_cast<blender::bNodeTree *>(b_node->id);

      ProxyMap group_proxy_input_map;
      ProxyMap group_proxy_output_map;

      /* Add a proxy node for each socket
       * Do this even if the node group has no internal tree,
       * so that links have something to connect to and assert won't fail.
       */
      for (blender::bNodeSocket *b_input : b_node->input_sockets()) {
        const SocketType::Type input_type = convert_socket_type(*b_input);
        if (input_type == SocketType::UNDEFINED) {
          continue;
        }

        ConvertNode *proxy = graph->create_node<ConvertNode>(input_type, input_type, true);

        /* register the proxy node for internal binding */
        group_proxy_input_map[b_input->identifier] = proxy;

        input_map.emplace(b_input, proxy->inputs[0]);

        set_default_value(proxy->inputs[0], *b_input, b_data, b_ntree.id);
      }
      for (blender::bNodeSocket *b_output : b_node->output_sockets()) {
        const SocketType::Type output_type = convert_socket_type(*b_output);
        if (output_type == SocketType::UNDEFINED) {
          continue;
        }

        ConvertNode *proxy = graph->create_node<ConvertNode>(output_type, output_type, true);

        /* register the proxy node for internal binding */
        group_proxy_output_map[b_output->identifier] = proxy;

        output_map[b_output] = proxy->outputs[0];
      }

      if (b_group_ntree) {
        add_nodes(scene,
                  b_engine,
                  b_data,
                  b_scene,
                  b_depsgraph,
                  graph,
                  *b_group_ntree,
                  group_proxy_input_map,
                  group_proxy_output_map);
      }
    }
    else if (b_node->is_type("NodeGroupInput"_ustr)) {
      /* map each socket to a proxy node */
      for (blender::bNodeSocket *b_output : b_node->output_sockets()) {
        const ProxyMap::const_iterator proxy_it = proxy_input_map.find(b_output->identifier);
        if (proxy_it != proxy_input_map.end()) {
          ConvertNode *proxy = proxy_it->second;

          output_map[b_output] = proxy->outputs[0];
        }
      }
    }
    else if (b_node->is_type("NodeGroupOutput"_ustr)) {
      /* only the active group output is used */
      if (b_node->flag & blender::NODE_DO_OUTPUT) {
        /* map each socket to a proxy node */
        for (blender::bNodeSocket *b_input : b_node->input_sockets()) {
          const ProxyMap::const_iterator proxy_it = proxy_output_map.find(b_input->identifier);
          if (proxy_it != proxy_output_map.end()) {
            ConvertNode *proxy = proxy_it->second;

            input_map.emplace(b_input, proxy->inputs[0]);

            set_default_value(proxy->inputs[0], *b_input, b_data, b_ntree.id);
          }
        }
      }
    }
    /* TODO: All the previous cases can be removed? */
    else {
      ShaderNode *node = nullptr;

      if (b_node == output_node) {
        node = graph->output();
      }
      else {
        node = add_node(scene, b_engine, b_data, b_scene, graph, b_ntree, *b_node);
      }

      if (node) {
        /* map node sockets for linking */
        for (blender::bNodeSocket *b_input : b_node->input_sockets()) {
          if (!b_input->is_available()) {
            /* Skip unavailable sockets. */
            continue;
          }
          ShaderInput *input = node_find_input_by_name(*b_node, node, *b_input);
          if (!input) {
            /* XXX should not happen, report error? */
            continue;
          }
          input_map.emplace(b_input, input);

          set_default_value(input, *b_input, b_data, b_ntree.id);
        }
        for (blender::bNodeSocket *b_output : b_node->output_sockets()) {
          if (!b_output->is_available()) {
            /* Skip unavailable sockets. */
            continue;
          }
          ShaderOutput *output = node_find_output_by_name(*b_node, node, *b_output);
          if (!output) {
            /* XXX should not happen, report error? */
            continue;
          }
          output_map[b_output] = output;
        }
      }
    }
  }

  /* connect nodes */
  for (blender::bNodeLink *b_link : b_ntree.all_links()) {
    /* Ignore invalid links to avoid unwanted cycles created in graph.
     * Also ignore links with unavailable sockets. */
    if (!((b_link->flag & blender::NODE_LINK_VALID) != 0 && b_link->fromsock->is_available() &&
          b_link->tosock->is_available()) ||
        b_link->is_muted())
    {
      continue;
    }
    /* get blender link data */
    blender::bNodeSocket *b_from_sock = b_link->fromsock;
    blender::bNodeSocket *b_to_sock = b_link->tosock;

    ShaderOutput *output = nullptr;
    const PtrOutputMap::iterator output_it = output_map.find(b_from_sock);
    if (output_it != output_map.end()) {
      output = output_it->second;
    }

    /* either socket may be nullptr when the node was not exported, typically
     * because the node type is not supported */
    if (output != nullptr) {
      ShaderOutput *output = output_it->second;
      auto inputs = input_map.equal_range(b_to_sock);
      for (PtrInputMap::iterator input_it = inputs.first; input_it != inputs.second; ++input_it) {
        ShaderInput *input = input_it->second;
        if (input != nullptr) {
          graph->connect(output, input);
        }
      }
    }
  }
}

static void store_shader_node_errors(
    blender::Depsgraph &b_depsgraph,
    const blender::Span<blender::nodes::InlineShaderNodeTreeParams::ErrorMessage> errors)
{
  if (!DEG_is_active(&b_depsgraph)) {
    return;
  }
  for (const blender::nodes::InlineShaderNodeTreeParams::ErrorMessage &error : errors) {
    const blender::bNodeTree &tree = error.node->owner_tree();
    if (const blender::bNodeTree *tree_orig = DEG_get_original(&tree)) {
      std::lock_guard lock(tree_orig->runtime->shader_node_errors_mutex);
      tree_orig->runtime->shader_node_errors.lookup_or_add_default(error.node->identifier)
          .add({error.type, error.message});
    }
  }
}

static void add_nodes(Scene *scene,
                      blender::RenderEngine &b_engine,
                      blender::Main &b_data,
                      blender::Scene &b_scene,
                      blender::Depsgraph &b_depsgraph,
                      ShaderGraph *graph,
                      blender::bNodeTree &b_ntree,
                      const ProxyMap &proxy_input_map,
                      const ProxyMap &proxy_output_map)
{
  blender::bNodeTree *localtree = blender::bke::node_tree_add_tree(
      nullptr, (blender::StringRef(b_ntree.id.name) + " Inlined").c_str(), b_ntree.idname);
  blender::nodes::InlineShaderNodeTreeParams inline_params;
  inline_params.allow_preserving_repeat_zones = false;
  inline_params.target_engine_ = blender::SHD_OUTPUT_CYCLES;
  blender::nodes::inline_shader_node_tree(b_ntree, *localtree, inline_params);

  store_shader_node_errors(b_depsgraph, inline_params.r_error_messages);

  add_nodes_inlined(scene,
                    b_engine,
                    b_data,
                    b_scene,
                    b_depsgraph,
                    graph,
                    *localtree,
                    proxy_input_map,
                    proxy_output_map);

  /* Skip UI callbacks that access global data, this is a temporary copy. */
  BKE_id_free_ex(nullptr, &localtree->id, blender::LIB_ID_FREE_NO_UI_USER, true);
}

static void add_nodes(Scene *scene,
                      blender::RenderEngine &b_engine,
                      blender::Main &b_data,
                      blender::Scene &b_scene,
                      blender::Depsgraph &b_depsgraph,
                      ShaderGraph *graph,
                      blender::bNodeTree &b_ntree)
{
  static const ProxyMap empty_proxy_map;
  add_nodes(scene,
            b_engine,
            b_data,
            b_scene,
            b_depsgraph,
            graph,
            b_ntree,
            empty_proxy_map,
            empty_proxy_map);
}

/* Look up and constant fold all references to View Layer attributes. */
bool BlenderSync::resolve_view_layer_attributes(ShaderGraph *graph,
                                                blender::Depsgraph &b_depsgraph)
{
  bool updated = false;

  for (ShaderNode *node : graph->nodes) {
    if (node->is_a(AttributeNode::get_node_type())) {
      AttributeNode *attr_node = static_cast<AttributeNode *>(node);

      std::string real_name;
      const int type = blender_attribute_name_split_type(attr_node->get_attribute(), &real_name);

      if (type == blender::SHD_ATTRIBUTE_VIEW_LAYER) {
        /* Look up the value. */
        const blender::ViewLayer *b_layer = DEG_get_evaluated_view_layer(&b_depsgraph);
        const blender::Scene *b_scene = DEG_get_evaluated_scene(&b_depsgraph);
        float4 value;

        BKE_view_layer_find_rgba_attribute(b_scene, b_layer, real_name.c_str(), &value.x);

        /* Replace all outgoing links, using appropriate output types. */
        const float val_avg = (value.x + value.y + value.z) / 3.0f;

        for (ShaderOutput *output : node->outputs) {
          float val_float;
          float3 val_float3;

          if (output->type() == SocketType::FLOAT) {
            val_float = (output->name() == "Alpha") ? value.w : val_avg;
            val_float3 = make_float3(val_float);
          }
          else {
            val_float = val_avg;
            val_float3 = make_float3(value);
          }

          for (ShaderInput *sock : output->links) {
            if (sock->type() == SocketType::FLOAT) {
              sock->set(val_float);
            }
            else if (SocketType::is_float3(sock->type())) {
              sock->set(val_float3);
            }

            sock->constant_folded_in = true;
          }

          graph->disconnect(output);
        }

        /* Clear the attribute name to avoid further attempts to look up. */
        attr_node->set_attribute(ustring());
        updated = true;
      }
    }
  }

  return updated;
}

bool BlenderSync::scene_attr_needs_recalc(Shader *shader, blender::Depsgraph &b_depsgraph)
{
  if (shader && shader_map.test_flag(shader, SHADER_WITH_LAYER_ATTRS)) {
    blender::Scene *scene = DEG_get_evaluated_scene(&b_depsgraph);

    return shader_map.check_recalc(&scene->id) ||
           shader_map.check_recalc(reinterpret_cast<blender::ID *>(scene->world)) ||
           shader_map.check_recalc(reinterpret_cast<blender::ID *>(scene->camera));
  }

  return false;
}

/* Sync Materials */

void BlenderSync::sync_materials(blender::Depsgraph &b_depsgraph,
                                 bool update_all,
                                 bool update_time)
{
  shader_map.set_default(scene->default_surface);

  /* When consecutive view layers to be rendered have different AOVs or if those AOVs are merely
   * reordered, the AOV offsets in the shaders that have AOV output nodes must be updated via
   * OutputAOVNode::simplify_settings() further down the line.
   * This tracking ensures that the inputs of the AOV output nodes are connected when needed,
   * disconnected when not, and that the offsets, which also depend on the data types, are correct.
   * Storing the new AOV data must take place even if no shaders are affected so the new data
   * is available as the old data when the next view layer is rendered, but the check could be
   * deferred.
   */
  blender::Vector<std::pair<std::string, int>> new_shader_view_layer_aovs;
  /* Store info on the new AOVs. */
  blender::ViewLayer *const b_view_layer = DEG_get_evaluated_view_layer(&b_depsgraph);
  for (blender::ViewLayerAOV &b_aov : b_view_layer->aovs) {
    if ((b_aov.flag & blender::AOV_CONFLICT) != 0) {
      continue;
    }
    new_shader_view_layer_aovs.append({b_aov.name, b_aov.type});
  }
  const bool aovs_changed_between_view_layers = new_shader_view_layer_aovs !=
                                                shader_view_layer_aovs;

  /* Materials to sync. */
  struct MaterialSync {
    blender::Material *b_mat;
    Shader *shader;
    bool has_layer_attrs = false;
  };
  vector<MaterialSync> materials;

  /* Find materials that need to be synced. The shader map is not thread-safe, so this
   * happens before creating the shader graphs in parallel. */
  blender::DEGIDIterData data{};
  data.graph = &b_depsgraph;
  ITER_BEGIN (blender::DEG_iterator_ids_begin,
              blender::DEG_iterator_ids_next,
              blender::DEG_iterator_ids_end,
              &data,
              blender::ID *,
              b_id)
  {
    if (b_id->id_type() != blender::ID_MA) {
      continue;
    }

    blender::Material &b_mat = blender::id_cast<blender::Material &>(*b_id);
    Shader *shader;

    /* test if we need to sync */
    if (shader_map.add_or_update(&shader, &b_mat.id) || update_all ||
        scene_attr_needs_recalc(shader, b_depsgraph) || aovs_changed_between_view_layers ||
        (shader->has_time_dependency && update_time))
    {
      materials.push_back({&b_mat, shader});
    }
  }
  ITER_END;

  /* Create shader graphs in parallel, each material only modifies its own shader. */
  parallel_for_each(materials, [&](MaterialSync &material) {
    blender::Material &b_mat = *material.b_mat;
    Shader *shader = material.shader;
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    shader->name = BKE_id_name(b_mat.id);
    shader->set_pass_id(b_mat.index);

    /* create nodes */
    if (b_mat.nodetree) {
      add_nodes(scene, *b_engine, *b_data, *b_scene, b_depsgraph, graph.get(), *b_mat.nodetree);
    }
    else {
      DiffuseBsdfNode *diffuse = graph->create_node<DiffuseBsdfNode>();
      diffuse->set_color(make_float3(b_mat.r, b_mat.g, b_mat.b));

      ShaderNode *out = graph->output();
      graph->connect(diffuse->output("BSDF"), out->input("Surface"));
    }

    material.has_layer_attrs = resolve_view_layer_attributes(graph.get(), b_depsgraph);

    /* settings */
    blender::PointerRNA mat_rna_ptr = RNA_id_pointer_create(&b_mat.id);
    blender::PointerRNA cmat = RNA_pointer_get(&mat_rna_ptr, "cycles");
    shader->set_emission_sampling_method(get_emission_sampling(cmat));
    shader->set_use_transparent_shadow(b_mat.blend_flag & blender::MA_BL_TRANSPARENT_SHADOW);
    shader->set_use_bump_map_correction(get_boolean(cmat, "use_bump_map_correction"));
    shader->set_volume_sampling_method(get_volume_sampling(cmat));
    shader->set_volume_interpolation_method(get_volume_interpolation(cmat));
    shader->set_volume_step_rate(get_float(cmat, "volume_step_rate"));
    shader->set_displacement_method(get_displacement_method(b_mat));

    shader->set_graph(std::move(graph));

    /* By simplifying the shader graph as soon as possible, some
     * redundant shader nodes might be removed which prevents loading
     * unnecessary attributes later.
     *
     * However, since graph simplification also accounts for mix
     * weight, this would cause frequent expensive resyncs in interactive
     * sessions, so for those sessions optimization is only performed
     * right before compiling.
     */
    if (!preview) {
      shader->graph->simplify(scene);
    }
  });

  /* Info on the new AOVs becomes info on the old AOVs. */
  shader_view_layer_aovs = std::move(new_shader_view_layer_aovs);

  /* Update shaders outside of the threads, since this accesses and writes to scene data. */
  for (const MaterialSync &material : materials) {
    shader_map.set_flag(material.shader, SHADER_WITH_LAYER_ATTRS, material.has_layer_attrs);
    material.shader->tag_update(scene);
  }
}

/* Sync World */

void BlenderSync::sync_world(blender::Depsgraph &b_depsgraph,
                             blender::bScreen *b_screen,
                             blender::View3D *b_v3d,
                             bool update_all,
                             bool update_time)
{
  Background *background = scene->background;
  Integrator *integrator = scene->integrator;
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");

  blender::World *b_world = view_layer.world_override ? view_layer.world_override : b_scene->world;

  const BlenderViewportParameters new_viewport_parameters(b_screen, b_v3d, use_developer_ui);

  Shader *shader = scene->default_background;

  if (world_recalc || update_all || b_world != world_map ||
      viewport_parameters.shader_modified(new_viewport_parameters) ||
      scene_attr_needs_recalc(shader, b_depsgraph) || (shader->has_time_dependency && update_time))
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    /* create nodes */
    if (new_viewport_parameters.use_scene_world && b_world && b_world->nodetree) {
      add_nodes(scene, *b_engine, *b_data, *b_scene, b_depsgraph, graph.get(), *b_world->nodetree);

      /* volume */
      blender::PointerRNA world_rna_ptr = RNA_id_pointer_create(&b_world->id);
      blender::PointerRNA cworld = RNA_pointer_get(&world_rna_ptr, "cycles");
      shader->set_volume_sampling_method(get_volume_sampling(cworld));
      shader->set_volume_interpolation_method(get_volume_interpolation(cworld));
      shader->set_volume_step_rate(get_float(cworld, "volume_step_size"));
    }
    else if (new_viewport_parameters.use_scene_world && b_world) {
      BackgroundNode *background = graph->create_node<BackgroundNode>();
      background->set_color(make_float3(b_world->horr, b_world->horg, b_world->horb));

      ShaderNode *out = graph->output();
      graph->connect(background->output("Background"), out->input("Surface"));
    }
    else if (!new_viewport_parameters.use_scene_world) {
      float3 world_color;
      if (b_world) {
        world_color = make_float3(b_world->horr, b_world->horg, b_world->horb);
      }
      else {
        world_color = zero_float3();
      }

      BackgroundNode *background = graph->create_node<BackgroundNode>();
      LightPathNode *light_path = graph->create_node<LightPathNode>();

      MixNode *mix_scene_with_background = graph->create_node<MixNode>();
      mix_scene_with_background->set_color2(world_color);

      EnvironmentTextureNode *texture_environment = graph->create_node<EnvironmentTextureNode>();
      texture_environment->set_tex_mapping_type(TextureMapping::VECTOR);
      float3 rotation_z = texture_environment->get_tex_mapping_rotation();
      rotation_z[2] = new_viewport_parameters.studiolight_rotate_z;
      texture_environment->set_tex_mapping_rotation(rotation_z);
      texture_environment->set_filename(new_viewport_parameters.studiolight_path);
      texture_environment->set_colorspace(u_colorspace_auto);

      MixNode *mix_intensity = graph->create_node<MixNode>();
      mix_intensity->set_mix_type(NODE_MIX_MUL);
      mix_intensity->set_fac(1.0f);
      mix_intensity->set_color2(make_float3(new_viewport_parameters.studiolight_intensity,
                                            new_viewport_parameters.studiolight_intensity,
                                            new_viewport_parameters.studiolight_intensity));

      TextureCoordinateNode *texture_coordinate = graph->create_node<TextureCoordinateNode>();

      MixNode *mix_background_with_environment = graph->create_node<MixNode>();
      mix_background_with_environment->set_fac(
          new_viewport_parameters.studiolight_background_alpha);
      mix_background_with_environment->set_color1(world_color);

      ShaderNode *out = graph->output();

      graph->connect(texture_coordinate->output("Generated"),
                     texture_environment->input("Vector"));
      graph->connect(texture_environment->output("Color"), mix_intensity->input("Color1"));
      graph->connect(light_path->output("Is Camera Ray"), mix_scene_with_background->input("Fac"));
      graph->connect(mix_intensity->output("Color"), mix_scene_with_background->input("Color1"));
      graph->connect(mix_intensity->output("Color"),
                     mix_background_with_environment->input("Color2"));
      graph->connect(mix_background_with_environment->output("Color"),
                     mix_scene_with_background->input("Color2"));
      graph->connect(mix_scene_with_background->output("Color"), background->input("Color"));
      graph->connect(background->output("Background"), out->input("Surface"));
    }

    /* Visibility */
    if (b_world) {
      blender::PointerRNA world_rna_ptr = RNA_id_pointer_create(&b_world->id);
      blender::PointerRNA cvisibility = RNA_pointer_get(&world_rna_ptr, "cycles_visibility");
      PathRayVisibility visibility = PATH_RAY_VISIBILITY_NONE;

      visibility |= get_boolean(cvisibility, "camera") ? PATH_RAY_VISIBILITY_CAMERA :
                                                         PATH_RAY_VISIBILITY_NONE;
      visibility |= get_boolean(cvisibility, "diffuse") ? PATH_RAY_VISIBILITY_DIFFUSE :
                                                          PATH_RAY_VISIBILITY_NONE;
      visibility |= get_boolean(cvisibility, "glossy") ? PATH_RAY_VISIBILITY_GLOSSY :
                                                         PATH_RAY_VISIBILITY_NONE;
      visibility |= get_boolean(cvisibility, "transmission") ? PATH_RAY_VISIBILITY_TRANSMIT :
                                                               PATH_RAY_VISIBILITY_NONE;
      visibility |= get_boolean(cvisibility, "scatter") ? PATH_RAY_VISIBILITY_VOLUME_SCATTER :
                                                          PATH_RAY_VISIBILITY_NONE;

      background->set_visibility(visibility);
    }

    shader_map.set_flag(
        shader, SHADER_WITH_LAYER_ATTRS, resolve_view_layer_attributes(graph.get(), b_depsgraph));

    shader->set_graph(std::move(graph));
    shader->tag_update(scene);
  }

  /* Fast GI */
  if (b_world) {
    enum { FAST_GI_METHOD_REPLACE = 0, FAST_GI_METHOD_ADD = 1, FAST_GI_METHOD_NUM };

    const bool use_fast_gi = get_boolean(cscene, "use_fast_gi");
    if (use_fast_gi) {
      const int fast_gi_method = get_enum(
          cscene, "fast_gi_method", FAST_GI_METHOD_NUM, FAST_GI_METHOD_REPLACE);
      integrator->set_ao_factor((fast_gi_method == FAST_GI_METHOD_REPLACE) ? b_world->aoenergy :
                                                                             0.0f);
      integrator->set_ao_additive_factor(
          (fast_gi_method == FAST_GI_METHOD_ADD) ? b_world->aoenergy : 0.0f);
    }
    else {
      integrator->set_ao_factor(0.0f);
      integrator->set_ao_additive_factor(0.0f);
    }

    integrator->set_ao_distance(b_world->aodist);
  }
  else {
    integrator->set_ao_factor(0.0f);
    integrator->set_ao_additive_factor(0.0f);
    integrator->set_ao_distance(10.0f);
  }

  background->set_transparent((b_scene->r.alphamode & blender::R_ALPHAPREMUL) != 0);

  if (background->get_transparent()) {
    background->set_transparent_glass(get_boolean(cscene, "film_transparent_glass"));
    background->set_transparent_roughness_threshold(
        get_float(cscene, "film_transparent_roughness"));
  }
  else {
    background->set_transparent_glass(false);
    background->set_transparent_roughness_threshold(0.0f);
  }

  background->set_use_shader(view_layer.use_background_shader ||
                             viewport_parameters.use_custom_shader());

  background->set_lightgroup(
      ustring((b_world && b_world->lightgroup) ? b_world->lightgroup->name : ""));

  background->tag_update(scene);
}

/* Sync Lights */

void BlenderSync::sync_lights(blender::Depsgraph &b_depsgraph, bool update_all, bool update_time)
{
  shader_map.set_default(scene->default_light);

  blender::DEGIDIterData data{};
  data.graph = &b_depsgraph;
  ITER_BEGIN (blender::DEG_iterator_ids_begin,
              blender::DEG_iterator_ids_next,
              blender::DEG_iterator_ids_end,
              &data,
              blender::ID *,
              b_id)
  {
    if (b_id->id_type() != blender::ID_LA) {
      continue;
    }

    blender::Light &b_light = blender::id_cast<blender::Light &>(*b_id);
    Shader *shader;

    /* test if we need to sync */
    if (shader_map.add_or_update(&shader, &b_light.id) || update_all ||
        scene_attr_needs_recalc(shader, b_depsgraph) ||
        (shader->has_time_dependency && update_time))
    {
      unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

      /* create nodes */
      if (b_light.nodetree) {
        shader->name = BKE_id_name(b_light.id);

        add_nodes(
            scene, *b_engine, *b_data, *b_scene, b_depsgraph, graph.get(), *b_light.nodetree);
      }
      else {
        EmissionNode *emission = graph->create_node<EmissionNode>();
        emission->set_color(one_float3());
        emission->set_strength(1.0f);

        ShaderNode *out = graph->output();
        graph->connect(emission->output("Emission"), out->input("Surface"));
      }

      shader_map.set_flag(shader,
                          SHADER_WITH_LAYER_ATTRS,
                          resolve_view_layer_attributes(graph.get(), b_depsgraph));

      shader->set_graph(std::move(graph));
      shader->tag_update(scene);
    }
  }
  ITER_END;
}

void BlenderSync::sync_shaders(blender::Depsgraph &b_depsgraph,
                               blender::bScreen *b_screen,
                               blender::View3D *b_v3d,
                               bool update_all,
                               bool update_time)
{
  shader_map.pre_sync();

  sync_world(b_depsgraph, b_screen, b_v3d, update_all, update_time);
  sync_lights(b_depsgraph, update_all, update_time);
  sync_materials(b_depsgraph, update_all, update_time);
}

CCL_NAMESPACE_END
