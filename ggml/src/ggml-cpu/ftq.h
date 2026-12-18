#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

// FTQ weights (src0) for MUL_MAT, MUL_MAT_ID and GET_ROWS
bool   ggml_cpu_ftq_supports_op(const struct ggml_tensor * op);
size_t ggml_cpu_ftq_work_size(const struct ggml_tensor * op, int n_tasks);

void ggml_cpu_ftq_mul_mat   (const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_cpu_ftq_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_cpu_ftq_get_rows  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
