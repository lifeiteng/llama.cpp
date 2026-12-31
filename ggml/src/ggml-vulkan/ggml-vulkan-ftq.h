#pragma once

#include "ggml-vulkan-common.h"

#ifdef GGML_USE_FTQ

void ggml_vk_ftq_pending_write(ggml_backend_vk_context * ctx, VkBuffer buf, const ggml_tensor * dst);
void ggml_vk_ftq_writes_complete(ggml_backend_vk_context * ctx);

using ggml_vk_ftq_f16_matmul_fn = void (*)(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    bool disable_split_k);

using ggml_vk_ftq_f32_mul_mat_id_fn = void (*)(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);

bool ggml_vk_ftq_supports_op(const vk_device & device, const ggml_tensor * op);

bool ggml_vk_ftq_can_fuse(
    const ggml_backend_vk_context * ctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    std::initializer_list<enum ggml_op> ops);

bool ggml_vk_ftq_match_fusion(
    const ggml_backend_vk_context * ctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_fusion & out);

void ggml_vk_ftq_compute_fused(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f16_matmul_fn f16_matmul);

void ggml_vk_ftq_get_rows(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

void ggml_vk_ftq_mul_mat(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f16_matmul_fn f16_matmul);

void ggml_vk_ftq_mul_mat_id(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f32_mul_mat_id_fn f32_mul_mat_id);

void ggml_vk_ftq_graph_cleanup(ggml_backend_vk_context * ctx);
void ggml_vk_ftq_context_cleanup(ggml_backend_vk_context * ctx);
void ggml_vk_ftq_device_cleanup(vk_device_struct * device);

void ggml_vk_ftq_on_set_tensor(
    const vk_device_struct * device,
    VkBuffer buf,
    size_t dev_write_off,
    const ggml_tensor * tensor,
    size_t tensor_base_dev_off,
    const void * host_data,
    size_t size);

void ggml_vk_ftq_on_set_tensor_2d(
    const vk_device_struct * device,
    VkBuffer buf,
    size_t dev_write_off,
    const ggml_tensor * tensor,
    size_t tensor_base_dev_off,
    const void * host_data,
    size_t size,
    size_t n_copies,
    size_t stride_tensor,
    size_t stride_data);

void ggml_vk_ftq_on_memset_tensor(const vk_device_struct * device, VkBuffer buf, size_t dev_off, size_t size);
void ggml_vk_ftq_on_buffer_copy(const vk_device_struct * device, VkBuffer dst_buf, size_t dst_off, VkBuffer src_buf, size_t src_off, size_t size);
void ggml_vk_ftq_on_buffer_destroy(const vk_device_struct * device, VkBuffer buf);

#endif // GGML_USE_FTQ
