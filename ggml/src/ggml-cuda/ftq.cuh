#pragma once

#include "common-context.cuh"

#include <memory>
#include <vector>

// FTQ weights (src0) for MUL_MAT, MUL_MAT_ID and GET_ROWS
bool ggml_cuda_ftq_supports_op(const ggml_tensor * op);

// returns true if op allows FP16/W8A8 execution (false when F32 precision is requested)
bool ggml_cuda_ftq_allow_fp16(const ggml_tensor * mm);

// gathers rows from FTQ src0 into F32 dst (native ftq_get_rows or F32 decode fallback for ROT_OUT_128)
void ggml_cuda_ftq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// a single src1 row or batched GEMM through fused FTQ kernels, returns false if the op has to use the F16 path
bool ggml_cuda_ftq_mul_mat_vec(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// top-level FTQ MUL_MAT / MUL_MAT_ID dispatcher (respects GGML_PREC_F32 fallback)
void ggml_cuda_mul_mat_ftq(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// MoE routed MUL_MAT_ID through fused FTQ table kernel, returns false if the op has to use the F16 path
bool ggml_cuda_ftq_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// fused FTQ GEMM + epilogue dispatchers (return false if not eligible, falling back to unfused ops)
bool ggml_cuda_ftq_can_fuse_mul_mat_add(const ggml_tensor * mm, const ggml_tensor * add, const ggml_tensor * bias);
bool ggml_cuda_ftq_mul_mat_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * bias, ggml_tensor * dst);

bool ggml_cuda_ftq_can_fuse_mul_mat_glu(
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * glu,
        const ggml_tensor * up_bias   = nullptr,
        const ggml_tensor * gate_bias = nullptr);
bool ggml_cuda_ftq_mul_mat_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * up_bias,
        const ggml_tensor * gate_bias,
        ggml_tensor * glu);

bool ggml_cuda_ftq_can_fuse_packed_glu(
        const ggml_tensor * mm,
        const ggml_tensor * glu,
        bool                packed_swapped = false,
        bool                from_views     = false);
bool ggml_cuda_ftq_packed_glu(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               mm,
        ggml_tensor *               glu,
        bool                        packed_swapped = false,
        bool                        from_views     = false);

bool ggml_cuda_ftq_can_fuse_ext_up_glu(
        const ggml_tensor * gate_mm,
        const ggml_tensor * pre_mm,
        const ggml_tensor * ext_up,
        const ggml_tensor * glu);
bool ggml_cuda_ftq_ext_up_glu(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               gate_mm,
        ggml_tensor *               pre_mm,
        const ggml_tensor *         ext_up,
        ggml_tensor *               glu);

bool ggml_cuda_ftq_can_fuse_situ(
        const ggml_tensor * mm,
        const ggml_tensor * dst,
        float               beta,
        float               lb,
        bool                packed_swapped);
bool ggml_cuda_ftq_situ(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               mm,
        ggml_tensor *               dst,
        float                       beta,
        float                       lb,
        bool                        packed_swapped);

bool ggml_cuda_ftq_can_fuse_moe_weighted_reduce(
        const ggml_tensor * mm,
        const ggml_tensor * probs,
        const ggml_tensor * res,
        const ggml_tensor * dst);
bool ggml_cuda_ftq_moe_weighted_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         mm,
        const ggml_tensor *         probs,
        const ggml_tensor *         res,
        ggml_tensor *               dst);

// dequantizes all matrices of src0 into a contiguous F16 [K, N, ne02, ne03] tensor
void ggml_cuda_ftq_dequant_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, half * dst);

// dequantizes all matrices of src0 into a contiguous F32 [K, N, ne02, ne03] tensor
void ggml_cuda_ftq_dequant_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, float * dst);

// packs a strided/overlapping F32 tensor into a contiguous F32 buffer (e.g. when nb[1] < K*sizeof(float) for cuBLAS)
void ggml_cuda_ftq_pack_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src, float * dst);

// drops the cached FTQ views of the device memory [ptr, ptr + size)
void ggml_cuda_ftq_evict(int device, const void * ptr, size_t size);

// returns the cache eviction generation counter for the device (invalidates CUDA graphs on re-upload)
uint64_t ggml_cuda_ftq_evict_epoch(int device);

// returns true if an FTQ node can be executed inside a CUDA graph without host synchronization
bool ggml_cuda_ftq_node_graph_safe(const ggml_tensor * node);

// pre-warms cached FTQ tensor/MoE views on the device before starting CUDA graph capture
// and optionally stores strong handles to keep cached views alive across graph capture and replay
bool ggml_cuda_ftq_prepare_graph(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        std::vector<std::shared_ptr<void>> * out_handles = nullptr);

// pins prepared FTQ handles for the duration of CUDA graph capture so concurrent evictions
// cannot force a stream synchronization inside capture
struct ggml_cuda_ftq_capture_pin {
    const void * prev   = nullptr;
    bool         active = false;

    explicit ggml_cuda_ftq_capture_pin(const std::vector<std::shared_ptr<void>> * handles);
    ~ggml_cuda_ftq_capture_pin();

    ggml_cuda_ftq_capture_pin(const ggml_cuda_ftq_capture_pin &) = delete;
    ggml_cuda_ftq_capture_pin & operator=(const ggml_cuda_ftq_capture_pin &) = delete;
};
