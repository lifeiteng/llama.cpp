#pragma once

#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

// FTQ weights (src0) for MUL_MAT, MUL_MAT_ID and GET_ROWS
bool ggml_metal_ftq_supports_op(const struct ggml_tensor * op);

// encodes the FTQ GET_ROWS op into cmd_buf (optionally borrowing an open compute encoder)
// returns true if dst is complete (native ftq_get_rows)
// returns false if the weights were dequantized to F32 [K, N, ne02, ne03] in *bid_w32 and rows must be gathered from there
bool ggml_metal_ftq_encode_get_rows(
        ggml_metal_device_t          dev,
        ggml_metal_cmd_buf_t         cmd_buf,
        ggml_metal_encoder_t         enc,
        bool                         is_concurrent,
        const struct ggml_tensor   * op,
        struct ggml_metal_buffer_id  bid_src0,
        struct ggml_metal_buffer_id  bid_src1,
        struct ggml_metal_buffer_id  bid_dst,
        struct ggml_metal_buffer_id * bid_w32);

// encodes the FTQ part of op into cmd_buf (optionally borrowing an open compute encoder)
// returns true if dst is complete (single src1 row, fused FTQ gemv / gemm / moe)
// returns false if the weights were dequantized to F16 [K, N, ne02, ne03] in *bid_w16 and op must be computed from there
bool ggml_metal_ftq_encode(
        ggml_metal_device_t          dev,
        ggml_metal_cmd_buf_t         cmd_buf,
        ggml_metal_encoder_t         enc,
        bool                         is_concurrent,
        const struct ggml_tensor   * op,
        struct ggml_metal_buffer_id  bid_src0,
        struct ggml_metal_buffer_id  bid_src1,
        struct ggml_metal_buffer_id  bid_src2,
        struct ggml_metal_buffer_id  bid_dst,
        struct ggml_metal_buffer_id * bid_w16);

// a FTQ GEMM + epilogue group, resolved from the nodes of a GGML_METAL_FUSION_FTQ pattern:
//   dst = up + up_bias                                    (MUL_MAT[_ID] + ADD[_ID])
//   dst = glu(gate [+ gate_bias], up [+ up_bias])         (split GLU)
//   dst = glu(up) with up holding packed [gate; up] rows  (packed GLU, gate == NULL)
struct ggml_metal_ftq_fused {
    const struct ggml_tensor * up;
    const struct ggml_tensor * gate;
    const struct ggml_tensor * pre_mm;   // independent MUL_MAT executed before up (e.g. qkv before z), or NULL
    const struct ggml_tensor * up_add;   // ADD[_ID] node of up, or NULL
    const struct ggml_tensor * gate_add; // ADD[_ID] node of gate, or NULL
    const struct ggml_tensor * up_bias;
    const struct ggml_tensor * gate_bias;
    const struct ggml_tensor * dst;
    bool  packed_swapped;
    bool  is_situ;
    bool  ext_up;                        // single-matrix GLU: up computes gate, up_bias supplies external up
    float situ_beta;
    float situ_lb;
};

// assign the roles from the wiring of the n_nodes pattern nodes, returns false if the wiring does not match
bool ggml_metal_ftq_fused_init(struct ggml_metal_ftq_fused * f, const struct ggml_tensor * const * nodes, int n_nodes);

// shapes, strides, precision and bias layout supported by the fused FTQ kernels
// full adds the batch size limits and the buffer alignment, which need the allocated tensors
bool ggml_metal_ftq_fused_supported(const struct ggml_metal_ftq_fused * f, bool full);

// encodes a group that passed ggml_metal_ftq_fused_supported(f, true) into the open compute encoder enc
void ggml_metal_ftq_encode_fused(
        ggml_metal_device_t                 dev,
        ggml_metal_cmd_buf_t                cmd_buf,
        ggml_metal_encoder_t                enc,
        bool                                is_concurrent,
        const struct ggml_metal_ftq_fused * f);

bool ggml_metal_ftq_moe_reduce_supported(
        const struct ggml_tensor * mm,
        const struct ggml_tensor * probs,
        const struct ggml_tensor * res,
        const struct ggml_tensor * dst);

void ggml_metal_ftq_encode_moe_reduce(
        ggml_metal_device_t        dev,
        ggml_metal_cmd_buf_t       cmd_buf,
        ggml_metal_encoder_t       enc,
        bool                       is_concurrent,
        const struct ggml_tensor * mm,
        const struct ggml_tensor * probs,
        const struct ggml_tensor * res,
        const struct ggml_tensor * dst);

// drop the cached FTQ views of an MTLBuffer before it is released or overwritten
void ggml_metal_ftq_evict_buffer(ggml_metal_device_t dev, void * mtl_buf);
bool ggml_metal_ftq_evict_range(ggml_metal_device_t dev, void * mtl_buf, size_t offs, size_t size);

void ggml_metal_ftq_device_free(ggml_metal_device_t dev);

void ggml_metal_ftq_track_async_write(
        ggml_metal_device_t  dev,
        void               * mtl_buf,
        size_t               offs,
        size_t               size,
        ggml_metal_cmd_buf_t order_cmd_buf,
        ggml_metal_cmd_buf_t write_cmd_buf,
        bool                 is_ftq_or_weights);
void ggml_metal_ftq_enqueue_cmd_buf(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf);
void ggml_metal_ftq_enqueue_cmd_bufs(ggml_metal_device_t dev, const ggml_metal_cmd_buf_t * cmd_bufs, size_t count);
void ggml_metal_ftq_untrack_cmd_buf(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf);
bool ggml_metal_ftq_synchronize(ggml_metal_device_t dev);

#ifdef __cplusplus
}
#endif
