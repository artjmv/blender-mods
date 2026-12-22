/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
namespace blender {
struct Tex;
struct bNode;
bool tex_output_sample(const Tex &texture, const bNode &output, const float co[3], float rgba[4]);
void *tex_output_job_take();
void tex_output_job_run(void *data);
void tex_output_job_publish(void *data);
void tex_output_job_free(void *data);
}
