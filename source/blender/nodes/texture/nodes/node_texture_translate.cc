/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include "BLI_math_vector_c.hh"
#include "BKE_texture_transform.hh"
#include "node_texture_util.hh"

namespace blender {

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_RGBA, N_("Color"), 0.0f, 0.0f, 0.0f, 1.0f},
    {SOCK_VECTOR, N_("Offset"), 0.0f, 0.0f, 0.0f, 0.0f, -10000.0f, 10000.0f, PROP_TRANSLATION},
    {SOCK_VECTOR, N_("Pivot"), 0.0f, 0.0f, 0.0f, 0.0f, -10000.0f, 10000.0f, PROP_XYZ},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {-1, ""},
};

static void update(bNodeTree *tree, bNode *node)
{
  /* Files predating reference dimensions have zero-initialized custom fields. */
  if (node->custom3 < 1.0f) {
    node->custom3 = 1024.0f;
  }
  if (node->custom4 < 1.0f) {
    node->custom4 = 1024.0f;
  }
  if (bNodeSocket *pivot = bke::node_find_socket(*node, SOCK_IN, "Pivot"_ustr)) {
    bke::node_set_socket_availability(*tree, *pivot, (node->custom2 & 1) != 0);
  }
}

static void colorfn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float offset[3], new_co[3];
  TexParams np = *p;
  np.co = new_co;

  tex_input_vec(offset, in[1], p, thread);

  const auto factor = texture_translate_factor(*node);
  offset[0] *= factor[0];
  offset[1] *= factor[1];
  if (node->custom2 & 1) {
    /* Inverse sampling places the source pivot at the requested destination. */
    float pivot[3];
    tex_input_vec(pivot, in[2], p, thread);
    sub_v3_v3v3(offset, pivot, offset);
  }
  add_v3_v3v3(new_co, p->co, offset);

  if ((node->custom2 & 2) != 0 &&
      (new_co[0] < -1.0f || new_co[0] >= 1.0f || new_co[1] < -1.0f || new_co[1] >= 1.0f)) {
    /* No Tiling (CPU/Viewer domain [-1, 1)): outside the base tile there is no
     * repeated copy of the source, so the sample is transparent black. */
    zero_v4(out);
    return;
  }

  tex_input_rgba(out, in[0], &np, thread);
}
static void exec(void *data,
                 int /*thread*/,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], &colorfn, static_cast<TexCallData *>(data));
}

void register_node_type_tex_translate()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeTranslate"_ustr, TEX_NODE_TRANSLATE);
  ntype.ui_name = "Translate";
  ntype.enum_name_legacy = "TRANSLATE";
  ntype.nclass = NODE_CLASS_DISTORT;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.exec_fn = exec;
  ntype.updatefunc = update;

  bke::node_register_type(ntype);
}

}  // namespace blender
