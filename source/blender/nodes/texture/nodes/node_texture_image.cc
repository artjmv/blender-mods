/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup texnodes
 */

#include <algorithm>
#include <cmath>

#include "BLI_math_vector_c.hh"
#include "BLI_threads.hh"
#include "BLI_utildefines.hh"

#include "DNA_node_types.h"

#include "IMB_imbuf.hh"

#include "BKE_image.hh"

#include "MEM_guardedalloc.h"

#include "node_texture_util.hh"
#include "node_util.hh"

namespace blender {

namespace {

/* Pixel-space sampling helpers. The coordinate domain of the Vector input is UV [0, 1]. When the
 * Vector input is unconnected the legacy texture coordinate `co` (procedural domain [-1, 1]) is
 * remapped with `uv = (co + 1) * 0.5`, preserving the classic Image node behaviour. */

int wrap_periodic(int x, const int width)
{
  x %= width;
  if (x < 0) {
    x += width;
  }
  return x;
}

int wrap_clamp(const int x, const int width)
{
  return std::clamp(x, 0, width - 1);
}

int wrap_mirror(const int x, const int width)
{
  const int m = std::abs(x + (x < 0)) % (2 * width);
  if (m >= width) {
    return 2 * width - m - 1;
  }
  return m;
}

float frac_unit(const float x, int *ix)
{
  const int i = int(x) - ((x < 0.0f) ? 1 : 0);
  *ix = i;
  return x - float(i);
}

struct ImageSampler {
  const float *data = nullptr;
  int width = 0;
  int height = 0;
  int interpolation = SHD_INTERP_LINEAR;
  int extension = SHD_IMAGE_EXTENSION_REPEAT;

  void fetch(const int px, const int py, float out[4]) const
  {
    if (px < 0 || py < 0 || px >= width || py >= height || data == nullptr) {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }
    const float *p = data + (size_t(px) + size_t(py) * size_t(width)) * 4;
    copy_v4_v4(out, p);
  }

  void sample_closest(const float u, const float v, float out[4]) const
  {
    int ix, iy;
    frac_unit(u * float(width), &ix);
    frac_unit(v * float(height), &iy);
    switch (extension) {
      case SHD_IMAGE_EXTENSION_CLIP:
        /* Unwrapped indices return zero outside the image bounds. */
        fetch(ix, iy, out);
        return;
      case SHD_IMAGE_EXTENSION_EXTEND:
        ix = wrap_clamp(ix, width);
        iy = wrap_clamp(iy, height);
        break;
      case SHD_IMAGE_EXTENSION_MIRROR:
        ix = wrap_mirror(ix, width);
        iy = wrap_mirror(iy, height);
        break;
      case SHD_IMAGE_EXTENSION_REPEAT:
      default:
        ix = wrap_periodic(ix, width);
        iy = wrap_periodic(iy, height);
        break;
    }
    fetch(ix, iy, out);
  }

  void sample_linear(const float u, const float v, float out[4]) const
  {
    int pix, piy, nix, niy;
    const float nfx = frac_unit(u * float(width) - 0.5f, &pix);
    const float nfy = frac_unit(v * float(height) - 0.5f, &piy);

    switch (extension) {
      case SHD_IMAGE_EXTENSION_CLIP:
        nix = pix + 1;
        niy = piy + 1;
        break;
      case SHD_IMAGE_EXTENSION_EXTEND:
        nix = wrap_clamp(pix + 1, width);
        niy = wrap_clamp(piy + 1, height);
        pix = wrap_clamp(pix, width);
        piy = wrap_clamp(piy, height);
        break;
      case SHD_IMAGE_EXTENSION_MIRROR:
        nix = wrap_mirror(pix + 1, width);
        niy = wrap_mirror(piy + 1, height);
        pix = wrap_mirror(pix, width);
        piy = wrap_mirror(piy, height);
        break;
      case SHD_IMAGE_EXTENSION_REPEAT:
      default:
        pix = wrap_periodic(pix, width);
        piy = wrap_periodic(piy, height);
        nix = wrap_periodic(pix + 1, width);
        niy = wrap_periodic(piy + 1, height);
        break;
    }

    const float ptx = 1.0f - nfx;
    const float pty = 1.0f - nfy;
    float c00[4], c10[4], c01[4], c11[4];
    fetch(pix, piy, c00);
    fetch(nix, piy, c10);
    fetch(pix, niy, c01);
    fetch(nix, niy, c11);
    for (int i = 0; i < 4; i++) {
      out[i] = c00[i] * ptx * pty + c10[i] * nfx * pty + c01[i] * ptx * nfy + c11[i] * nfx * nfy;
    }
  }

  void sample_cubic(const float u, const float v, float out[4]) const
  {
    int pix, piy;
    const float tx = frac_unit(u * float(width) - 0.5f, &pix);
    const float ty = frac_unit(v * float(height) - 0.5f, &piy);
    int ppix, ppiy, nix, niy, nnix, nniy;
    switch (extension) {
      case SHD_IMAGE_EXTENSION_CLIP:
        ppix = pix - 1;
        ppiy = piy - 1;
        nix = pix + 1;
        niy = piy + 1;
        nnix = pix + 2;
        nniy = piy + 2;
        break;
      case SHD_IMAGE_EXTENSION_EXTEND:
        ppix = wrap_clamp(pix - 1, width);
        ppiy = wrap_clamp(piy - 1, height);
        nix = wrap_clamp(pix + 1, width);
        niy = wrap_clamp(piy + 1, height);
        nnix = wrap_clamp(pix + 2, width);
        nniy = wrap_clamp(piy + 2, height);
        pix = wrap_clamp(pix, width);
        piy = wrap_clamp(piy, height);
        break;
      case SHD_IMAGE_EXTENSION_MIRROR:
        ppix = wrap_mirror(pix - 1, width);
        ppiy = wrap_mirror(piy - 1, height);
        nix = wrap_mirror(pix + 1, width);
        niy = wrap_mirror(piy + 1, height);
        nnix = wrap_mirror(pix + 2, width);
        nniy = wrap_mirror(piy + 2, height);
        pix = wrap_mirror(pix, width);
        piy = wrap_mirror(piy, height);
        break;
      case SHD_IMAGE_EXTENSION_REPEAT:
      default:
        pix = wrap_periodic(pix, width);
        piy = wrap_periodic(piy, height);
        ppix = wrap_periodic(pix - 1, width);
        ppiy = wrap_periodic(piy - 1, height);
        nix = wrap_periodic(pix + 1, width);
        niy = wrap_periodic(piy + 1, height);
        nnix = wrap_periodic(pix + 2, width);
        nniy = wrap_periodic(piy + 2, height);
        break;
    }

    const int xc[4] = {ppix, pix, nix, nnix};
    const int yc[4] = {ppiy, piy, niy, nniy};
    float wu[4], wv[4];
    wu[0] = (((-1.0f / 6.0f) * tx + 0.5f) * tx - 0.5f) * tx + (1.0f / 6.0f);
    wu[1] = ((0.5f * tx - 1.0f) * tx) * tx + (2.0f / 3.0f);
    wu[2] = ((-0.5f * tx + 0.5f) * tx + 0.5f) * tx + (1.0f / 6.0f);
    wu[3] = (1.0f / 6.0f) * tx * tx * tx;
    wv[0] = (((-1.0f / 6.0f) * ty + 0.5f) * ty - 0.5f) * ty + (1.0f / 6.0f);
    wv[1] = ((0.5f * ty - 1.0f) * ty) * ty + (2.0f / 3.0f);
    wv[2] = ((-0.5f * ty + 0.5f) * ty + 0.5f) * ty + (1.0f / 6.0f);
    wv[3] = (1.0f / 6.0f) * ty * ty * ty;

    out[0] = out[1] = out[2] = out[3] = 0.0f;
    for (int y = 0; y < 4; y++) {
      for (int x = 0; x < 4; x++) {
        float c[4];
        fetch(xc[x], yc[y], c);
        const float w = wu[x] * wv[y];
        for (int k = 0; k < 4; k++) {
          out[k] += c[k] * w;
        }
      }
    }
  }

  void sample(const float u, const float v, float out[4]) const
  {
    if (width <= 0 || height <= 0 || data == nullptr) {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return;
    }
    switch (interpolation) {
      case SHD_INTERP_CLOSEST:
        sample_closest(u, v, out);
        break;
      case SHD_INTERP_CUBIC:
      case SHD_INTERP_SMART:
        sample_cubic(u, v, out);
        break;
      case SHD_INTERP_LINEAR:
      default:
        sample_linear(u, v, out);
        break;
    }
  }
};

bool sample_image(struct bNode *node, TexParams *p, bNodeStack **in, const short thread, float out[4])
{
  out[0] = out[1] = out[2] = out[3] = 0.0f;
  Image *ima = id_cast<Image *>(node->id);
  ImageUser *iuser = static_cast<ImageUser *>(node->storage);
  if (ima == nullptr || iuser == nullptr) {
    return false;
  }

  float uv[2];
  const bNodeSocket *vector_socket = node->inputs.first();
  const bool linked = vector_socket != nullptr && vector_socket->link != nullptr &&
                      !(vector_socket->link->flag & NODE_LINK_MUTED) &&
                      vector_socket->link->fromnode != nullptr;
  if (linked && in[0] != nullptr) {
    float vec[3];
    tex_input_vec(vec, in[0], p, thread);
    uv[0] = vec[0];
    uv[1] = vec[1];
  }
  else {
    uv[0] = (p->co[0] + 1.0f) * 0.5f;
    uv[1] = (p->co[1] + 1.0f) * 0.5f;
  }

  ImBuf *ibuf = BKE_image_acquire_ibuf(ima, iuser, nullptr);
  if (ibuf == nullptr) {
    return false;
  }
  if (ibuf->float_data() == nullptr) {
    BLI_thread_lock(LOCK_IMAGE);
    if (ibuf->float_data() == nullptr) {
      IMB_float_from_byte(ibuf);
    }
    BLI_thread_unlock(LOCK_IMAGE);
  }
  const float *data = ibuf->float_data();
  if (data != nullptr && ibuf->x > 0 && ibuf->y > 0) {
    ImageSampler sampler;
    sampler.data = data;
    sampler.width = ibuf->x;
    sampler.height = ibuf->y;
    sampler.interpolation = node->custom1;
    sampler.extension = node->custom2;
    sampler.sample(uv[0], uv[1], out);
  }
  BKE_image_release_ibuf(ima, ibuf, nullptr);
  return data != nullptr;
}

void colorfn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  sample_image(node, p, in, thread, out);
}

void alphafn(float *out, TexParams *p, bNode *node, bNodeStack **in, short thread)
{
  float rgba[4];
  sample_image(node, p, in, thread, rgba);
  out[0] = out[1] = out[2] = out[3] = rgba[3];
}

}  // namespace

static bke::bNodeSocketTemplate inputs[] = {
    {SOCK_VECTOR, N_("Vector")},
    {-1, ""},
};

static bke::bNodeSocketTemplate outputs[] = {
    {SOCK_RGBA, N_("Color")},
    {SOCK_FLOAT, N_("Alpha")},
    {-1, ""},
};

static void exec(void *data,
                 int thread,
                 bNode *node,
                 bNodeExecData *execdata,
                 bNodeStack **in,
                 bNodeStack **out)
{
  tex_output(node, execdata, in, out[0], &colorfn, static_cast<TexCallData *>(data));
  tex_output(node, execdata, in, out[1], &alphafn, static_cast<TexCallData *>(data));
}

static void init(bNodeTree * /*ntree*/, bNode *node)
{
  ImageUser *iuser = MEM_new<ImageUser>("node image");
  node->storage = iuser;
  BKE_image_user_default(iuser);
  iuser->sfra = 1;
  iuser->flag |= IMA_ANIM_ALWAYS;
  node->custom1 = SHD_INTERP_LINEAR;
  node->custom2 = SHD_IMAGE_EXTENSION_REPEAT;
}

void register_node_type_tex_image()
{
  static bke::bNodeType ntype;

  tex_node_type_base(&ntype, "TextureNodeImage"_ustr, TEX_NODE_IMAGE);
  ntype.ui_name = "Image Texture";
  ntype.enum_name_legacy = "IMAGE";
  ntype.nclass = NODE_CLASS_INPUT;
  bke::node_type_socket_templates(&ntype, inputs, outputs);
  ntype.initfunc = init;
  bke::node_type_storage(ntype,
                         "ImageUser",
                         node_free_standard_storage<ImageUser>,
                         node_copy_standard_storage<ImageUser>);
  ntype.exec_fn = exec;
  ntype.labelfunc = node_image_label;
  ntype.flag |= NODE_PREVIEW;

  bke::node_register_type(ntype);
}

}  // namespace blender
