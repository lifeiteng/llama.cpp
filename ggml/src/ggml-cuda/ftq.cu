#include "ftq.cuh"
#include "getrows.cuh"
#include "mm.cuh"

#ifdef GGML_USE_FTQ
#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_counters.hpp"
#endif

#include <ftq/ftq_cuda.h>

#if !defined(FTQ_ABI_VERSION) || FTQ_ABI_VERSION != 1u
#error "llama.cpp requires FTQ C11 ABI (FTQ_ABI_VERSION == 1)"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using ftq_weight_ptr    = std::shared_ptr<ftq_weight>;
using ftq_moe_table_ptr = std::shared_ptr<ftq_moe_table>;

struct ggml_cuda_ftq_state {
    ftq_ctx * ctx = nullptr;

    // FTQ views of the weight blobs, keyed by (device pointer, blob size)
    // a view copies the small sections (scales, row metadata), so only immutable weights are cached
    struct cached_tensor {
        ftq_weight_ptr weight;
        int64_t        cols = 0;
        int64_t        rows = 0;
        uint32_t       caps = 0;
        uint32_t       flags = 0;
    };
    struct cached_moe_table {
        ftq_moe_table_ptr table;
        int64_t           cols = 0;
        int64_t           rows = 0;
        uint32_t          caps = 0;
        bool              is_row_tile = false;
    };
    std::map<std::pair<const void *, size_t>, cached_tensor> tensors;
    std::map<std::tuple<const void *, size_t, uint32_t>, cached_moe_table> moe_tables;
};

static std::mutex            g_ftq_mtx;
static ggml_cuda_ftq_state   g_ftq_states[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_ftq_evict_epoch[GGML_CUDA_MAX_DEVICES];

struct ggml_cuda_ftq_pinned_cache {
    std::map<std::pair<const void *, size_t>, ggml_cuda_ftq_state::cached_tensor> tensors;
    std::map<std::tuple<const void *, size_t, uint32_t>, ggml_cuda_ftq_state::cached_moe_table> moe_tables;
};

static thread_local const ggml_cuda_ftq_pinned_cache * g_ftq_capture_pinned = nullptr;

static void ggml_cuda_ftq_check(ftq_status st, const char * what) {
    if (st != FTQ_OK) {
        GGML_ABORT("%s failed: %s", what, ftq_strerror(st));
    }
}

static bool ggml_cuda_ftq_cacheable(const ggml_tensor * src0) {
    const ggml_tensor * w = src0->view_src ? src0->view_src : src0;
    return w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static ggml_cuda_ftq_state::cached_tensor ggml_cuda_ftq_get_tensor(
        ggml_backend_cuda_context & ctx, const void * d_blob, size_t blob_bytes,
        int64_t expected_cols, int64_t expected_rows, bool cache,
        ftq_ctx ** out_ctx = nullptr) {
    GGML_ASSERT(blob_bytes >= 64);

    std::lock_guard<std::mutex> lock(g_ftq_mtx);

    ggml_cuda_ftq_state & st = g_ftq_states[ctx.device];
    if (st.ctx == nullptr) {
        const int phys_dev = ggml_cuda_info().devices[ctx.device].physical_device;
        ggml_cuda_ftq_check(ftq_ctx_create_cuda(phys_dev, &st.ctx), "ftq_ctx_create_cuda");
    }
    if (out_ctx) {
        *out_ctx = st.ctx;
    }

    const auto key = std::make_pair(d_blob, blob_bytes);

    if (cache) {
        if (g_ftq_capture_pinned != nullptr) {
            auto pit = g_ftq_capture_pinned->tensors.find(key);
            if (pit != g_ftq_capture_pinned->tensors.end()) {
                GGML_ASSERT(pit->second.cols == expected_cols && pit->second.rows == expected_rows);
                return pit->second;
            }
        }
        auto it = st.tensors.find(key);
        if (it != st.tensors.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            return it->second;
        }
    }

    // the header is parsed on the host, the rest of the blob stays on the device
    uint8_t hdr[64];
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_DOWNLOAD, sizeof(hdr));
#endif
    CUDA_CHECK(cudaMemcpyAsync(hdr, d_blob, sizeof(hdr), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    ftq_blob_layout lay;
    ggml_cuda_ftq_check(ftq_blob_parse_header_bounded(hdr, (uint64_t) blob_bytes, &lay),
                        "ftq_blob_parse_header_bounded");
    if ((int64_t) lay.fmt.cols != expected_cols || (int64_t) lay.fmt.rows != expected_rows) {
        GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                lay.fmt.cols, lay.fmt.rows, expected_cols, expected_rows);
    }

    ftq_weight_bind_desc bdesc;
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags      = FTQ_BIND_DEFAULT;
    bdesc.blob       = ftq_buf_ptr(d_blob, (uint64_t) lay.blob_bytes);
    bdesc.host_hdr64 = hdr;

    ftq_weight * raw = nullptr;
    ggml_cuda_ftq_check(ftq_weight_bind(st.ctx, &bdesc, &raw), "ftq_weight_bind");

    ftq_weight_info winfo;
    ftq_weight_info_init(&winfo);
    ggml_cuda_ftq_check(ftq_weight_get_info(raw, &winfo), "ftq_weight_get_info");

    ftq_weight_ptr w(raw, ftq_weight_destroy);
    const ggml_cuda_ftq_state::cached_tensor entry = { w, expected_cols, expected_rows, winfo.caps, lay.fmt.flags };
    if (cache) {
        st.tensors[key] = entry;
    }

    return entry;
}

static bool ggml_cuda_ftq_tensor_aligned_4(const ggml_tensor * t) {
    if (!t) {
        return false;
    }
    size_t off_sum = 0;
    for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
        off_sum += cur->view_offs;
    }
    if ((off_sum & 3u) != 0u) {
        return false;
    }
    if (t->data != nullptr && ((uintptr_t) t->data & 3u) != 0u) {
        return false;
    }
    return true;
}

bool ggml_cuda_ftq_supports_op(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (!src0 || !src1 || src0->type != GGML_TYPE_FTQ) {
        return false;
    }

    if (src0->nb[1] != 0 || src0->nb[2] < 64) {
        return false;
    }

    if (src0->ne[3] != 1 && src0->nb[3] != (size_t) src0->ne[2] * src0->nb[2]) {
        return false;
    }

    if (op->op == GGML_OP_GET_ROWS) {
        return op->type == GGML_TYPE_F32 &&
               src1->type == GGML_TYPE_I32 &&
               src1->nb[0] == sizeof(int32_t) &&
               (src1->nb[1] & 3u) == 0u &&
               (src1->nb[2] & 3u) == 0u &&
               op->nb[0] == sizeof(float) &&
               (op->nb[1] & 3u) == 0u &&
               (op->nb[2] & 3u) == 0u &&
               (op->nb[3] & 3u) == 0u &&
               op->nb[1] >= (size_t) src0->ne[0] * sizeof(float);
    }

    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }

    if (src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }

    if (!ggml_cuda_ftq_tensor_aligned_4(src1) || !ggml_cuda_ftq_tensor_aligned_4(op)) {
        return false;
    }

    if (ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr) {
        return false;
    }

    const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
    if (prec_src1 == GGML_PREC_BF16) {
        return false;
    }

    if (op->op == GGML_OP_MUL_MAT) {
        if ((src1->ne[1] > 1 && (src1->nb[1] & 3u) != 0u) ||
            (src1->ne[2] > 1 && (src1->nb[2] & 3u) != 0u) ||
            (src1->ne[3] > 1 && (src1->nb[3] & 3u) != 0u) ||
            (op->ne[1] > 1 && (op->nb[1] & 3u) != 0u) ||
            (op->ne[2] > 1 && (op->nb[2] & 3u) != 0u) ||
            (op->ne[3] > 1 && (op->nb[3] & 3u) != 0u)) {
            return false;
        }
    }

    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || src0->ne[3] != 1) {
            return false;
        }
        if (!ggml_cuda_ftq_tensor_aligned_4(ids)) {
            return false;
        }
        if ((src1->ne[1] > 1 && (src1->nb[1] & 3u) != 0u) ||
            (src1->ne[2] > 1 && (src1->nb[2] & 3u) != 0u) ||
            (src1->ne[3] > 1 && (src1->nb[3] & 3u) != 0u) ||
            (op->ne[1] > 1 && (op->nb[1] & 3u) != 0u) ||
            (op->ne[2] > 1 && (op->nb[2] & 3u) != 0u) ||
            (op->ne[3] > 1 && (op->nb[3] & 3u) != 0u) ||
            (ids->ne[0] > 1 && (ids->nb[0] & 3u) != 0u) ||
            (ids->ne[1] > 1 && (ids->nb[1] & 3u) != 0u) ||
            (ids->ne[2] > 1 && (ids->nb[2] & 3u) != 0u) ||
            (ids->ne[3] > 1 && (ids->nb[3] & 3u) != 0u)) {
            return false;
        }
    }

    return true;
}

static __global__ void ftq_get_rows_f32_checked_kernel(
        const float * __restrict__ w32,
        const char  * __restrict__ ids_bytes,
        char        * __restrict__ dst_bytes,
        int64_t K, int64_t N, int64_t ne02,
        int64_t ne10, int64_t ne11, int64_t ne12,
        int64_t r2, int64_t r3,
        size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3) {
    const int64_t total_sl = ne11 * ne12;
    for (int64_t sl = (int64_t) blockIdx.z; sl < total_sl; sl += (int64_t) gridDim.z) {
        const int64_t i11 = sl % ne11;
        const int64_t i12 = sl / ne11;
        const int64_t i02 = i11 / r2;
        const int64_t i03 = i12 / r3;
        const int64_t mat_idx = i03 * ne02 + i02;
        for (int64_t row = (int64_t) blockIdx.y * blockDim.y + threadIdx.y; row < ne10; row += (int64_t) gridDim.y * blockDim.y) {
            int32_t row_id = 0;
            memcpy(&row_id, ids_bytes + (size_t) row * nb10 + (size_t) i11 * nb11 + (size_t) i12 * nb12, sizeof(int32_t));
            const bool in_bounds = (row_id >= 0 && (int64_t) row_id < N);
            for (int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; col < K; col += (int64_t) gridDim.x * blockDim.x) {
                const float val = in_bounds ? w32[(mat_idx * N + (int64_t) row_id) * K + col] : 0.0f;
                memcpy(dst_bytes + (size_t) row * nb1 + (size_t) i11 * nb2 + (size_t) i12 * nb3 + (size_t) col * sizeof(float), &val, sizeof(float));
            }
        }
    }
}

void ggml_cuda_ftq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);

    const int64_t K      = src0->ne[0];
    const int64_t N      = src0->ne[1];
    const int64_t ne02   = src0->ne[2];
    const int64_t ne03   = src0->ne[3];
    const int64_t n_mats = ne02 * ne03;
    const size_t  blob   = src0->nb[2];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    if (ne10 == 0 || ne11 == 0 || ne12 == 0) {
        return;
    }

    const int64_t r2 = std::max<int64_t>(ne11 / ne02, 1);
    const int64_t r3 = std::max<int64_t>(ne12 / ne03, 1);
    const bool cache = ggml_cuda_ftq_cacheable(src0);

    std::vector<ggml_cuda_ftq_state::cached_tensor> w_mats;
    w_mats.reserve((size_t) n_mats);
    ftq_ctx * fctx = nullptr;
    bool any_rot_out_non_tile = false;
    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            const void * d_blob = (const char *) src0->data + (size_t) i02 * src0->nb[2] + (size_t) i03 * src0->nb[3];
            auto w = ggml_cuda_ftq_get_tensor(ctx, d_blob, blob, K, N, cache, &fctx);
            if ((w.flags & FTQ_FLAG_ROW_TILE) == 0u && (w.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
                any_rot_out_non_tile = true;
            }
            w_mats.push_back(std::move(w));
        }
    }

    const bool aligned_ok = (((uintptr_t) src1->data & 3u) == 0u) && (((uintptr_t) dst->data & 3u) == 0u);
    if (!any_rot_out_non_tile && aligned_ok && ne10 <= UINT32_MAX) {
        const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);
        const uint64_t ids_span = (uint64_t) ne10 * sizeof(int32_t);
        const uint64_t dst_span = (uint64_t) (ne10 - 1) * dst->nb[1] + (uint64_t) K * sizeof(float);
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i03 = i12 / r3;
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t i02 = i11 / r2;
                const char * p_ids = (const char *) src1->data + (size_t) i11 * src1->nb[1] + (size_t) i12 * src1->nb[2];
                char       * p_dst = (char *)       dst->data  + (size_t) i11 * dst->nb[2]  + (size_t) i12 * dst->nb[3];

                ftq_get_rows_op gop;
                ftq_get_rows_op_init(&gop);
                gop.row_ids              = ftq_buf_ptr(p_ids, ids_span);
                gop.n_rows               = (uint32_t) ne10;
                gop.dst                  = ftq_buf_ptr(p_dst, dst_span);
                gop.dst_row_stride_bytes = (uint64_t) dst->nb[1];
                gop.dst_dtype            = FTQ_DTYPE_F32;
                gop.flags                = FTQ_GET_ROWS_DEFAULT;

                ggml_cuda_ftq_check(
                    ftq_get_rows(fctx, &cmd, w_mats[(size_t) (i03 * ne02 + i02)].weight.get(), &gop),
                    "ftq_get_rows");
            }
        }
        return;
    }

    // Fallback for ROT_OUT_128 non-row-tile weights, unaligned pointers, or ne10 > UINT32_MAX:
    // decode to F32 and run bounds-checked byte-safe gather kernel.
    ggml_cuda_pool_alloc<float> w32_alloc(ctx.pool(), (size_t) K * (size_t) N * (size_t) n_mats);
    ggml_cuda_ftq_dequant_f32(ctx, src0, w32_alloc.get());
    const uint32_t bx = (uint32_t) std::min<int64_t>(64, K);
    const uint32_t by = (uint32_t) std::min<int64_t>(4, 256 / bx);
    const dim3 block(bx, by, 1);
    const dim3 grid(
        (uint32_t) std::min<int64_t>(65535, (K + bx - 1) / bx),
        (uint32_t) std::min<int64_t>(65535, (ne10 + by - 1) / by),
        (uint32_t) std::min<int64_t>(65535, ne11 * ne12));
    ftq_get_rows_f32_checked_kernel<<<grid, block, 0, ctx.stream()>>>(
        w32_alloc.get(),
        (const char *) src1->data,
        (char *) dst->data,
        K, N, ne02,
        ne10, ne11, ne12,
        r2, r3,
        src1->nb[0], src1->nb[1], src1->nb[2],
        dst->nb[1], dst->nb[2], dst->nb[3]);
}

static ggml_cuda_ftq_state::cached_moe_table ggml_cuda_ftq_get_moe_table(
        ggml_backend_cuda_context & ctx, const void * d_blobs_base, size_t blob_stride_bytes,
        uint32_t n_slots, int64_t expected_cols, int64_t expected_rows,
        bool cache, ftq_ctx ** out_ctx = nullptr) {
    GGML_ASSERT(n_slots > 0 && blob_stride_bytes >= 64 && (blob_stride_bytes & 7u) == 0);

    std::lock_guard<std::mutex> lock(g_ftq_mtx);

    ggml_cuda_ftq_state & st = g_ftq_states[ctx.device];
    if (st.ctx == nullptr) {
        const int phys_dev = ggml_cuda_info().devices[ctx.device].physical_device;
        ggml_cuda_ftq_check(ftq_ctx_create_cuda(phys_dev, &st.ctx), "ftq_ctx_create_cuda");
    }
    if (out_ctx) {
        *out_ctx = st.ctx;
    }

    const auto key = std::make_tuple(d_blobs_base, blob_stride_bytes, n_slots);
    if (cache) {
        if (g_ftq_capture_pinned != nullptr) {
            auto pit = g_ftq_capture_pinned->moe_tables.find(key);
            if (pit != g_ftq_capture_pinned->moe_tables.end()) {
                GGML_ASSERT(pit->second.cols == expected_cols && pit->second.rows == expected_rows);
                return pit->second;
            }
        }
        auto it = st.moe_tables.find(key);
        if (it != st.moe_tables.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            return it->second;
        }
    }

    std::vector<uint8_t> hdrs((size_t) n_slots * 64u);
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_DOWNLOAD, hdrs.size());
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(hdrs.data(), 64u, d_blobs_base, blob_stride_bytes,
                                 64u, (size_t) n_slots, cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    ftq_blob_layout lay{};
    ggml_cuda_ftq_check(ftq_blob_parse_header_bounded(hdrs.data(), (uint64_t) blob_stride_bytes, &lay),
                        "ftq_blob_parse_header_bounded");
    if ((int64_t) lay.fmt.cols != expected_cols || (int64_t) lay.fmt.rows != expected_rows) {
        GGML_ABORT("FTQ MoE blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                   lay.fmt.cols, lay.fmt.rows, expected_cols, expected_rows);
    }

    if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
        const ggml_cuda_ftq_state::cached_moe_table entry = { nullptr, expected_cols, expected_rows, 0u, true };
        if (cache) {
            st.moe_tables[key] = entry;
        }
        return entry;
    }

    ftq_moe_part_desc part;
    ftq_moe_part_desc_init(&part);
    part.base         = ftq_buf_ptr(d_blobs_base, (uint64_t) n_slots * (uint64_t) blob_stride_bytes);
    part.offset       = 0u;
    part.stride_bytes = (uint64_t) blob_stride_bytes;

    ftq_moe_table_desc td;
    ftq_moe_table_desc_init(&td);
    td.mode           = FTQ_MOE_TABLE_STATIC;
    td.n_slots        = n_slots;
    td.n_parts        = 1u;
    td.parts          = &part;
    td.host_headers64 = hdrs.data();

    ftq_moe_table * raw = nullptr;
    ggml_cuda_ftq_check(ftq_moe_table_create(st.ctx, &td, &raw), "ftq_moe_table_create");

    ftq_moe_table_info minfo;
    ftq_moe_table_info_init(&minfo);
    ggml_cuda_ftq_check(ftq_moe_table_get_info(raw, 0u, &minfo), "ftq_moe_table_get_info");

    ftq_moe_table_ptr mt(raw, ftq_moe_table_destroy);
    const ggml_cuda_ftq_state::cached_moe_table entry = { mt, expected_cols, expected_rows, minfo.caps, false };
    if (cache) {
        st.moe_tables[key] = entry;
    }

    return entry;
}

static bool ggml_cuda_ftq_w8a8_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_FTQ_W8A8");
        if (!env || !*env) {
            return true;
        }
        std::string v(env);
        for (char & ch : v) {
            ch = (char) std::tolower((unsigned char) ch);
        }
        if (v == "1" || v == "true" || v == "on" || v == "yes") {
            return true;
        }
        if (v == "0" || v == "false" || v == "off" || v == "no") {
            return false;
        }
        GGML_LOG_WARN("%s: unknown GGML_CUDA_FTQ_W8A8 value '%s', defaulting to enabled\n", __func__, env);
        return true;
    }();
    return enabled;
}

bool ggml_cuda_ftq_allow_fp16(const ggml_tensor * mm) {
    const enum ggml_prec prec_acc  = ggml_prec_get_acc(mm);
    const enum ggml_prec prec_src1 = ggml_prec_get_src(mm, 1);
    return prec_acc  != GGML_PREC_F32 && prec_acc  != GGML_PREC_BF16 &&
           prec_src1 != GGML_PREC_F32 && prec_src1 != GGML_PREC_BF16;
}

static bool ggml_cuda_ftq_prec_acc_ok(const ggml_tensor * t) {
    const enum ggml_prec prec_acc = ggml_prec_get_acc(t);
    return prec_acc != GGML_PREC_F32 && prec_acc != GGML_PREC_BF16;
}

static bool ggml_cuda_ftq_w8a8_allowed(const ggml_tensor * mm) {
    return ggml_cuda_ftq_allow_fp16(mm) && ggml_prec_get_src(mm, 1) != GGML_PREC_F16 && ggml_cuda_ftq_w8a8_enabled();
}

static uint32_t ggml_cuda_ftq_prec_flags(const ggml_tensor * mm, bool allow_w8a8) {
    if (!ggml_cuda_ftq_allow_fp16(mm)) {
        return FTQ_PREC_F32;
    }
    const bool use_w8a8 = allow_w8a8 && ggml_cuda_ftq_w8a8_allowed(mm);
    return FTQ_PREC_ALLOW_FP16 | (use_w8a8 ? FTQ_PREC_ALLOW_W8A8 : 0u);
}

bool ggml_cuda_ftq_mul_mat_vec(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    // - FP16 MMA (5.5-8.0 bpw) uses fused kernel for M <= 128, falls back to decode_f16 + cuBLAS for M > 128;
    // - W8A8 MMA (1.5-4.5 bpw) uses fused kernel for 32 <= M <= 256, falls back for larger batches.
    // - F32 precision uses FTQ_PREC_F32 for M <= 128, falls back to decode_f32 + F32 matmul for M > 128.
    constexpr int64_t max_f16_fused_batch  = 128;
    constexpr int64_t min_w8a8_batch       = 32;
    constexpr int64_t max_w8a8_fused_batch = 256;

    const bool allow_fp16 = ggml_cuda_ftq_allow_fp16(dst);
    const bool w8a8_on = allow_fp16 && ggml_cuda_ftq_w8a8_allowed(dst);
    const int64_t max_batch = w8a8_on ? std::max(max_f16_fused_batch, max_w8a8_fused_batch) : max_f16_fused_batch;
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (M < 1 || M > max_batch ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_cuda_ftq_tensor_aligned_4(src1) || !ggml_cuda_ftq_tensor_aligned_4(dst) ||
        src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (M > 1 && (src1->nb[1] < (size_t) K * sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
                   dst->nb[1] < (size_t) N * sizeof(float) || (dst->nb[1] % sizeof(float)) != 0))) {
        return false;
    }

    ftq_ctx * fctx = nullptr;
    const auto w = ggml_cuda_ftq_get_tensor(
        ctx, src0->data, src0->nb[2], K, N, ggml_cuda_ftq_cacheable(src0), &fctx);
    if ((w.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
        return false;
    }

    const bool use_w8a8 = w8a8_on && M >= min_w8a8_batch && M <= max_w8a8_fused_batch &&
                          (w.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u;
    if (!use_w8a8 && M > max_f16_fused_batch) {
        return false;
    }

    ftq_linear_op lop;
    ftq_linear_op_init(&lop);
    lop.batch              = (uint32_t) M;
    lop.x_dtype            = FTQ_DTYPE_F32;
    lop.y_dtype            = FTQ_DTYPE_F32;
    lop.prec_flags         = ggml_cuda_ftq_prec_flags(dst, use_w8a8);
    lop.x                  = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
    lop.y                  = ftq_buf_ptr(dst->data, FTQ_BUF_UNSIZED);
    lop.x_row_stride_bytes = (M > 1) ? (uint64_t) src1->nb[1] : 0ull;
    lop.y_row_stride_bytes = (M > 1) ? (uint64_t) dst->nb[1]  : 0ull;

    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);
    ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w.weight.get(), &lop), "ftq_linear");

    return true;
}

static constexpr int64_t FTQ_FUSED_MOE_MAX_TOKENS = 8;

static bool ggml_cuda_ftq_moe_valid(const ggml_tensor * mm, int64_t max_tokens, bool require_cacheable, bool require_fp16_ok = true) {
    if (!mm || mm->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_ftq_supports_op(mm)) {
        return false;
    }
    if (require_fp16_ok && !ggml_cuda_ftq_allow_fp16(mm)) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    if (!src0 || !src1 || !ids) {
        return false;
    }
    if (require_cacheable && !ggml_cuda_ftq_cacheable(src0)) {
        return false;
    }

    const int64_t K         = src0->ne[0];
    const int64_t N         = src0->ne[1];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_x_slots = src1->ne[1];
    const int64_t n_tokens  = src1->ne[2];
    const int64_t top_k     = ids->ne[0];

    if (n_experts < 1 || n_experts > UINT32_MAX ||
        n_tokens  < 1 || n_tokens  > max_tokens || n_tokens > UINT32_MAX ||
        top_k     < 1 || top_k     > UINT32_MAX ||
        n_tokens > (int64_t(UINT32_MAX - 256u) / top_k) ||
        n_x_slots < 1 || (top_k % n_x_slots) != 0) {
        return false;
    }

    if (src0->ne[3] != 1 || src0->nb[1] != 0 || src0->nb[2] < 64 || (src0->nb[2] & 7u) != 0 ||
        ((uintptr_t) src0->data & 7u) != 0) {
        return false;
    }
    if (src1->ne[0] != K || src1->ne[3] != 1 ||
        src1->nb[0] != sizeof(float) ||
        src1->nb[1] < (size_t) K * sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        src1->nb[2] < (size_t) n_x_slots * src1->nb[1] || (src1->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] < sizeof(int32_t) || (ids->nb[0] % sizeof(int32_t)) != 0 ||
        ids->nb[1] < (size_t) top_k * ids->nb[0] || (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (mm->ne[0] != N || mm->ne[1] != top_k || mm->ne[2] != n_tokens || mm->ne[3] != 1 ||
        mm->nb[0] != sizeof(float) ||
        mm->nb[1] < (size_t) N * sizeof(float) || (mm->nb[1] % sizeof(float)) != 0 ||
        mm->nb[2] < (size_t) top_k * mm->nb[1] || (mm->nb[2] % sizeof(float)) != 0) {
        return false;
    }

    return true;
}

static bool ggml_cuda_ftq_dense_gemv_valid(const ggml_tensor * mm) {
    if (!mm || mm->op != GGML_OP_MUL_MAT || !ggml_cuda_ftq_supports_op(mm) || !ggml_cuda_ftq_allow_fp16(mm)) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!ggml_cuda_ftq_cacheable(src0)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    return K >= 1 && N >= 1 &&
           src0->ne[2] == 1 && src0->ne[3] == 1 &&
           src1->ne[0] == K && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           mm->ne[0] == N && mm->ne[1] == 1 && mm->ne[2] == 1 && mm->ne[3] == 1;
}

static ftq_moe_routed_op ggml_cuda_ftq_make_moe_op(
        const ggml_tensor * mm, const ggml_tensor * dst, uint32_t prec_flags) {
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    ftq_moe_routed_op mop;
    ftq_moe_routed_op_init(&mop);
    mop.n_tokens               = (uint32_t) src1->ne[2];
    mop.top_k                  = (uint32_t) ids->ne[0];
    mop.n_x_slots              = (uint32_t) src1->ne[1];
    mop.n_logical_experts      = 0u;
    mop.x_dtype                = FTQ_DTYPE_F32;
    mop.y_dtype                = FTQ_DTYPE_F32;
    mop.prec_flags             = prec_flags;
    mop.output_mode            = FTQ_MOE_OUT_SLOTS;
    mop.ids                    = ftq_buf_ptr(ids->data, FTQ_BUF_UNSIZED);
    mop.x                      = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
    mop.y                      = ftq_buf_ptr(dst->data, FTQ_BUF_UNSIZED);
    mop.ids_slot_stride_bytes  = (uint64_t) ids->nb[0];
    mop.ids_token_stride_bytes = (uint64_t) ids->nb[1];
    mop.x_slot_stride_bytes    = (uint64_t) src1->nb[1];
    mop.x_token_stride_bytes   = (uint64_t) src1->nb[2];
    mop.y_slot_stride_bytes    = (uint64_t) dst->nb[1];
    mop.y_token_stride_bytes   = (uint64_t) dst->nb[2];
    return mop;
}

bool ggml_cuda_ftq_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_ftq_moe_valid(dst, UINT32_MAX, false, false)) {
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int64_t K         = src0->ne[0];
    const int64_t N         = src0->ne[1];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_tokens  = src1->ne[2];
    const int64_t top_k     = ids->ne[0];

    const bool use_moe_w8a8 = n_tokens >= 32 && (n_tokens * top_k) >= 4 * n_experts;

    ftq_ctx * fctx = nullptr;
    const auto tbl = ggml_cuda_ftq_get_moe_table(
        ctx, src0->data, src0->nb[2], (uint32_t) n_experts, K, N,
        ggml_cuda_ftq_cacheable(src0), &fctx);
    if (tbl.is_row_tile || !tbl.table) {
        return false;
    }

    const ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(dst, dst, ggml_cuda_ftq_prec_flags(dst, use_moe_w8a8));
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);
    ggml_cuda_ftq_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.table.get(), 0u), &mop), "ftq_moe_routed");

    return true;
}

static uint32_t ggml_cuda_ftq_glu_op(const ggml_tensor * glu) {
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:       return FTQ_GLU_SWIGLU;
        case GGML_GLU_OP_GEGLU:        return FTQ_GLU_GEGLU;
        case GGML_GLU_OP_GEGLU_ERF:    return FTQ_GLU_GEGLU_ERF;
        case GGML_GLU_OP_SWIGLU_OAI: {
            // FTQ kernels interpret glu_alpha==0 or glu_limit==0 as defaults, whereas ggml uses exact 0;
            // non-positive or non-finite parameters also fall back to the unfused path.
            const float alpha = ggml_get_op_params_f32(glu, 2);
            const float limit = ggml_get_op_params_f32(glu, 3);
            if (!(std::isfinite(alpha) && alpha > 0.0f) || !(std::isfinite(limit) && limit > 0.0f)) {
                return FTQ_GLU_NONE;
            }
            return FTQ_GLU_SWIGLU_OAI;
        }
        case GGML_GLU_OP_SWIGLU_CLAMP: {
            const float limit = ggml_get_op_params_f32(glu, 3);
            if (!(std::isfinite(limit) && limit > 0.0f)) {
                return FTQ_GLU_NONE;
            }
            return FTQ_GLU_SWIGLU_CLAMP;
        }
        default:                       return FTQ_GLU_NONE;
    }
}

static bool ggml_cuda_ftq_dst_valid(
        const ggml_tensor * mm, const ggml_tensor * dst, int64_t out_rows, bool allow_batched_dense = false) {
    if (!dst || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) || !ggml_cuda_ftq_prec_acc_ok(dst)) {
        return false;
    }
    if (mm->op == GGML_OP_MUL_MAT) {
        const int64_t M = allow_batched_dense ? mm->ne[1] : 1;
        return dst->ne[0] == out_rows && dst->ne[1] == M && dst->ne[2] == 1 && dst->ne[3] == 1 &&
               (M <= 1 || (dst->nb[1] >= (size_t) out_rows * sizeof(float) && (dst->nb[1] % sizeof(float)) == 0));
    }
    const int64_t top_k    = mm->src[2]->ne[0];
    const int64_t n_tokens = mm->src[1]->ne[2];
    return dst->ne[0] == out_rows && dst->ne[1] == top_k && dst->ne[2] == n_tokens && dst->ne[3] == 1 &&
           dst->nb[1] >= (size_t) out_rows * sizeof(float) && (dst->nb[1] % sizeof(float)) == 0 &&
           dst->nb[2] >= (size_t) top_k * dst->nb[1] && (dst->nb[2] % sizeof(float)) == 0;
}

static bool ggml_cuda_ftq_resolve_bias(
        const ggml_tensor * mm,
        const ggml_tensor * bias_node,
        const ggml_tensor * bias,
        uint32_t &          out_kind,
        uint64_t &          out_row_stride,
        uint64_t &          out_token_stride) {
    if (bias == nullptr) {
        out_kind         = FTQ_BIAS_NONE;
        out_row_stride   = 0u;
        out_token_stride = 0u;
        return true;
    }

    if (!bias_node || bias == mm || bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float)) {
        return false;
    }
    if (bias_node->type != GGML_TYPE_F32 || bias_node->nb[0] != sizeof(float) ||
        !ggml_cuda_ftq_prec_acc_ok(bias_node) || !ggml_are_same_shape(mm, bias_node)) {
        return false;
    }

    const int64_t N = mm->src[0]->ne[1];
    if (mm->op == GGML_OP_MUL_MAT) {
        if (bias_node->op != GGML_OP_ADD) {
            return false;
        }
        const bool wired = (bias_node->src[0] == mm && bias_node->src[1] == bias) ||
                           (bias_node->src[1] == mm && bias_node->src[0] == bias);
        if (!wired || bias->ne[0] != N || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
        out_kind         = FTQ_BIAS_FULL;
        out_row_stride   = 0u;
        out_token_stride = 0u;
        return true;
    }

    // GGML_OP_MUL_MAT_ID
    const int64_t n_experts = mm->src[0]->ne[2];

    if (bias_node->op == GGML_OP_ADD_ID) {
        if (bias_node->src[0] != mm || bias_node->src[1] != bias || bias_node->src[2] != mm->src[2]) {
            return false;
        }
        if (bias->ne[0] != N || bias->ne[1] != n_experts || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            bias->nb[1] < (size_t) N * sizeof(float) || (bias->nb[1] % sizeof(float)) != 0) {
            return false;
        }
        out_kind         = FTQ_BIAS_EXPERT;
        out_row_stride   = (uint64_t) bias->nb[1];
        out_token_stride = 0u;
        return true;
    }

    return false;
}

static bool ggml_cuda_ftq_resolve_mul_mat_add(
        const ggml_tensor * mm, const ggml_tensor * dst, const ggml_tensor * bias, ftq_epilogue & ep) {
    if (!mm || !dst || !bias) {
        return false;
    }
    const bool mm_ok = (mm->op == GGML_OP_MUL_MAT) ? ggml_cuda_ftq_dense_gemv_valid(mm)
                                                   : ggml_cuda_ftq_moe_valid(mm, FTQ_FUSED_MOE_MAX_TOKENS, true);
    if (!mm_ok || !ggml_cuda_ftq_dst_valid(mm, dst, mm->src[0]->ne[1])) {
        return false;
    }
    ftq_epilogue_init(&ep);
    if (!ggml_cuda_ftq_resolve_bias(mm, dst, bias, ep.bias_kind, ep.bias_row_stride_bytes, ep.bias_token_stride_bytes)) {
        return false;
    }
    ep.bias = ftq_buf_ptr(bias->data, FTQ_BUF_UNSIZED);
    return true;
}

bool ggml_cuda_ftq_can_fuse_mul_mat_add(const ggml_tensor * mm, const ggml_tensor * add, const ggml_tensor * bias) {
    ftq_epilogue ep{};
    return ggml_cuda_ftq_resolve_mul_mat_add(mm, add, bias, ep);
}

bool ggml_cuda_ftq_mul_mat_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * bias, ggml_tensor * dst) {
    ftq_epilogue ep{};
    if (!ggml_cuda_ftq_resolve_mul_mat_add(mm, dst, bias, ep)) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];

    ftq_ctx * fctx = nullptr;
    const uint32_t prec_flags = ggml_cuda_ftq_prec_flags(mm, false);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    if (mm->op == GGML_OP_MUL_MAT) {
        const auto w = ggml_cuda_ftq_get_tensor(ctx, src0->data, src0->nb[2], K, N, true, &fctx);
        if ((w.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
            return false;
        }
        ftq_linear_op lop;
        ftq_linear_op_init(&lop);
        lop.batch      = 1u;
        lop.x_dtype    = FTQ_DTYPE_F32;
        lop.y_dtype    = FTQ_DTYPE_F32;
        lop.prec_flags = prec_flags;
        lop.x          = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
        lop.y          = ftq_buf_ptr(dst->data, FTQ_BUF_UNSIZED);
        lop.epilogue   = &ep;
        ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w.weight.get(), &lop), "ftq_linear(add)");
    } else {
        const auto tbl = ggml_cuda_ftq_get_moe_table(
            ctx, src0->data, src0->nb[2], (uint32_t) src0->ne[2], K, N, true, &fctx);
        if (tbl.is_row_tile || !tbl.table) {
            return false;
        }
        ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(mm, dst, prec_flags);
        mop.epilogue = &ep;
        ggml_cuda_ftq_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.table.get(), 0u), &mop), "ftq_moe_routed(add)");
    }
    return true;
}

static bool ggml_cuda_ftq_resolve_mul_mat_glu(
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * glu,
        const ggml_tensor * up_bias,
        const ggml_tensor * gate_bias,
        ftq_epilogue &      ep) {
    if (!up || !gate || !glu || up->op != gate->op || glu->op != GGML_OP_GLU) {
        return false;
    }
    const uint32_t glu_op = ggml_cuda_ftq_glu_op(glu);
    if (ggml_get_op_params_i32(glu, 1) != 0 || glu_op == FTQ_GLU_NONE) {
        return false;
    }

    const bool is_dense = (up->op == GGML_OP_MUL_MAT);
    const bool up_ok   = is_dense ? ggml_cuda_ftq_dense_gemv_valid(up)   : ggml_cuda_ftq_moe_valid(up,   FTQ_FUSED_MOE_MAX_TOKENS, true);
    const bool gate_ok = is_dense ? ggml_cuda_ftq_dense_gemv_valid(gate) : ggml_cuda_ftq_moe_valid(gate, FTQ_FUSED_MOE_MAX_TOKENS, true);
    if (!up_ok || !gate_ok) {
        return false;
    }

    if (up->src[0]->ne[0] != gate->src[0]->ne[0] || up->src[0]->ne[1] != gate->src[0]->ne[1] ||
        up->src[1] != gate->src[1]) {
        return false;
    }
    if (!is_dense && (up->src[0]->ne[2] != gate->src[0]->ne[2] || up->src[2] != gate->src[2])) {
        return false;
    }

    if (!ggml_cuda_ftq_dst_valid(up, glu, up->src[0]->ne[1])) {
        return false;
    }

    const ggml_tensor * gate_out = glu->src[0];
    const ggml_tensor * up_out   = glu->src[1];
    if (!gate_out || !up_out) {
        return false;
    }
    if (up_bias == nullptr && up_out != up) {
        return false;
    }
    if (gate_bias == nullptr && gate_out != gate) {
        return false;
    }

    ftq_epilogue_init(&ep);
    ep.glu_op = glu_op;
    if (glu_op == FTQ_GLU_SWIGLU_OAI) {
        ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = ggml_get_op_params_f32(glu, 2);
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    } else if (glu_op == FTQ_GLU_SWIGLU_CLAMP) {
        ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    }

    if (!ggml_cuda_ftq_resolve_bias(up, up_out, up_bias, ep.bias_kind, ep.bias_row_stride_bytes, ep.bias_token_stride_bytes) ||
        !ggml_cuda_ftq_resolve_bias(gate, gate_out, gate_bias, ep.gate_bias_kind, ep.gate_bias_row_stride_bytes, ep.gate_bias_token_stride_bytes)) {
        return false;
    }
    if (ep.bias_kind != FTQ_BIAS_NONE && up_bias != nullptr) {
        ep.bias = ftq_buf_ptr(up_bias->data, FTQ_BUF_UNSIZED);
    }
    if (ep.gate_bias_kind != FTQ_BIAS_NONE && gate_bias != nullptr) {
        ep.gate_bias = ftq_buf_ptr(gate_bias->data, FTQ_BUF_UNSIZED);
    }
    return true;
}

bool ggml_cuda_ftq_can_fuse_mul_mat_glu(
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * glu,
        const ggml_tensor * up_bias,
        const ggml_tensor * gate_bias) {
    ftq_epilogue ep{};
    return ggml_cuda_ftq_resolve_mul_mat_glu(up, gate, glu, up_bias, gate_bias, ep);
}

bool ggml_cuda_ftq_mul_mat_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up,
        const ggml_tensor * gate,
        const ggml_tensor * up_bias,
        const ggml_tensor * gate_bias,
        ggml_tensor * glu) {
    ftq_epilogue ep{};
    if (!ggml_cuda_ftq_resolve_mul_mat_glu(up, gate, glu, up_bias, gate_bias, ep)) {
        return false;
    }

    const ggml_tensor * up_w   = up->src[0];
    const ggml_tensor * gate_w = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    const int64_t K = up_w->ne[0];
    const int64_t N = up_w->ne[1];

    ftq_ctx * fctx = nullptr;
    const uint32_t prec_flags = ggml_cuda_ftq_prec_flags(up, false);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    if (up->op == GGML_OP_MUL_MAT) {
        const auto w_up   = ggml_cuda_ftq_get_tensor(ctx, up_w->data,   up_w->nb[2],   K, N, true, &fctx);
        const auto w_gate = ggml_cuda_ftq_get_tensor(ctx, gate_w->data, gate_w->nb[2], K, N, true, &fctx);
        if ((w_up.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u || (w_gate.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
            return false;
        }
        ep.w_gate = w_gate.weight.get();

        ftq_linear_op lop;
        ftq_linear_op_init(&lop);
        lop.batch      = 1u;
        lop.x_dtype    = FTQ_DTYPE_F32;
        lop.y_dtype    = FTQ_DTYPE_F32;
        lop.prec_flags = prec_flags;
        lop.x          = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
        lop.y          = ftq_buf_ptr(glu->data, FTQ_BUF_UNSIZED);
        lop.epilogue   = &ep;
        ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w_up.weight.get(), &lop), "ftq_linear(glu)");
    } else {
        const uint32_t n_experts = (uint32_t) up_w->ne[2];
        const auto tbl_up   = ggml_cuda_ftq_get_moe_table(ctx, up_w->data,   up_w->nb[2],   n_experts, K, N, true, &fctx);
        const auto tbl_gate = ggml_cuda_ftq_get_moe_table(ctx, gate_w->data, gate_w->nb[2], n_experts, K, N, true, &fctx);
        if (tbl_up.is_row_tile || !tbl_up.table || tbl_gate.is_row_tile || !tbl_gate.table) {
            return false;
        }
        ep.gate_proj = ftq_proj(tbl_gate.table.get(), 0u);

        ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(up, glu, prec_flags);
        mop.epilogue = &ep;
        ggml_cuda_ftq_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl_up.table.get(), 0u), &mop), "ftq_moe_routed(glu)");
    }
    return true;
}

static __device__ __forceinline__ float ggml_cuda_ftq_apply_glu(
        uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            const float a   = (alpha != 0.0f) ? alpha : 1.702f;
            const float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g * a))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            const float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            const float act = (alpha * tanhf(g / alpha)) * (1.0f / (1.0f + expf(-g)));
            const float lin = (limit > 0.0f) ? (limit * tanhf(u / limit)) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

static __global__ void ftq_strided_glu_f32_kernel(
        uint32_t batch, uint32_t out_rows,
        uint32_t glu_op, float glu_alpha, float glu_limit,
        const float * src_g, ptrdiff_t ld_g,
        const float * src_u, ptrdiff_t ld_u,
        float * dst, ptrdiff_t ld_y) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= out_rows) {
        return;
    }
    for (uint32_t m = blockIdx.y; m < batch; m += gridDim.y) {
        const float g = src_g[ptrdiff_t(m) * ld_g + r];
        const float u = src_u[ptrdiff_t(m) * ld_u + r];
        dst[ptrdiff_t(m) * ld_y + r] = ggml_cuda_ftq_apply_glu(glu_op, g, u, glu_alpha, glu_limit);
    }
}

static void ggml_cuda_ftq_launch_strided_glu(
        uint32_t batch, uint32_t out_rows,
        uint32_t glu_op, float glu_alpha, float glu_limit,
        const float * src_g, ptrdiff_t ld_g,
        const float * src_u, ptrdiff_t ld_u,
        float * dst, ptrdiff_t ld_y,
        cudaStream_t stream) {
    const dim3 grid((out_rows + 255u) / 256u, std::min<uint32_t>(batch, 65535u));
    ftq_strided_glu_f32_kernel<<<grid, 256u, 0, stream>>>(
        batch, out_rows, glu_op, glu_alpha, glu_limit, src_g, ld_g, src_u, ld_u, dst, ld_y);
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_ftq_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t sa = ggml_nbytes(a);
    const size_t sb = ggml_nbytes(b);
    const uintptr_t a1 = (sa <= UINTPTR_MAX - a0) ? (a0 + sa) : UINTPTR_MAX;
    const uintptr_t b1 = (sb <= UINTPTR_MAX - b0) ? (b0 + sb) : UINTPTR_MAX;
    return a1 > b0 && b1 > a0;
}

static bool ggml_cuda_ftq_resolve_packed_glu(
        const ggml_tensor * mm, const ggml_tensor * glu,
        bool packed_swapped, bool from_views,
        ftq_epilogue & ep, bool & allow_w8a8) {
    allow_w8a8 = false;
    if (!mm || !glu || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (!from_views && (glu->src[0] != mm || glu->src[1] != nullptr)) {
        return false;
    }
    const uint32_t glu_op = ggml_cuda_ftq_glu_op(glu);
    if (glu_op == FTQ_GLU_NONE) {
        return false;
    }
    const int64_t N_packed = mm->src[0] ? mm->src[0]->ne[1] : 0;
    if (N_packed < 2 || (N_packed % 2) != 0) {
        return false;
    }
    bool mm_ok = false;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (ggml_cuda_ftq_dense_gemv_valid(mm)) {
            mm_ok = true;
        } else if (from_views &&
                   ggml_cuda_ftq_supports_op(mm) && ggml_cuda_ftq_allow_fp16(mm) && ggml_cuda_ftq_cacheable(mm->src[0]) &&
                   mm->data != nullptr && ggml_is_contiguous(mm) && mm->ne[1] > 1 && mm->ne[2] == 1 && mm->ne[3] == 1 &&
                   mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
                   mm->src[1]->ne[2] == 1 && mm->src[1]->ne[3] == 1 &&
                   !ggml_cuda_ftq_overlap(mm, mm->src[0]) && !ggml_cuda_ftq_overlap(mm, mm->src[1])) {
            mm_ok = true;
        }
    } else {
        if (!ggml_cuda_ftq_moe_valid(mm, UINT32_MAX, true)) {
            return false;
        }
        const int64_t K         = mm->src[0] ? mm->src[0]->ne[0] : 0;
        const int64_t n_tokens  = mm->src[1] ? mm->src[1]->ne[2] : 0;
        const int64_t n_experts = mm->src[0] ? mm->src[0]->ne[2] : 0;
        const int64_t top_k     = mm->src[2] ? mm->src[2]->ne[0] : 0;
        const bool    decode_ok = (n_tokens >= 1 && n_tokens <= FTQ_FUSED_MOE_MAX_TOKENS);
        const bool    prefill_shape_ok = ggml_cuda_ftq_w8a8_allowed(mm) &&
                                         K > 0 && K <= 133120 &&
                                         n_tokens >= 32 && (N_packed % 32) == 0 &&
                                         n_experts > 0 && n_experts <= INT64_MAX / 4 && top_k > 0 &&
                                         (n_tokens * top_k) >= 4 * n_experts;
        allow_w8a8 = prefill_shape_ok;
        mm_ok = decode_ok || prefill_shape_ok;
    }
    if (!mm_ok || !ggml_is_contiguous_1(mm) || !ggml_cuda_ftq_dst_valid(mm, glu, N_packed / 2, from_views)) {
        return false;
    }

    const bool op_swapped = ggml_get_op_params_i32(glu, 1) != 0;
    const bool swapped    = op_swapped != packed_swapped;
    ftq_epilogue_init(&ep);
    ep.glu_op = glu_op;
    ep.flags  = FTQ_EPI_PACKED_GATE_UP | (swapped ? FTQ_EPI_PACKED_SWAPPED : 0u);
    if (glu_op == FTQ_GLU_SWIGLU_OAI) {
        ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = ggml_get_op_params_f32(glu, 2);
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    } else if (glu_op == FTQ_GLU_SWIGLU_CLAMP) {
        ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    }
    return true;
}

bool ggml_cuda_ftq_can_fuse_packed_glu(
        const ggml_tensor * mm, const ggml_tensor * glu, bool packed_swapped, bool from_views) {
    ftq_epilogue ep{};
    bool allow_w8a8 = false;
    return ggml_cuda_ftq_resolve_packed_glu(mm, glu, packed_swapped, from_views, ep, allow_w8a8);
}

static void ggml_cuda_ftq_run_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (dst->op == GGML_OP_MUL_MAT && !ggml_cuda_ftq_allow_fp16(dst)) {
        ggml_cuda_mul_mat_ftq(ctx, dst);
        return;
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_cuda_ftq_mul_mat_vec(ctx, src0, src1, dst)) {
        return;
    }
    ggml_cuda_pool_alloc<half> w16_alloc(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_ftq_dequant_f16(ctx, src0, w16_alloc.get());

    ggml_tensor w16 = *src0;
    w16.type     = GGML_TYPE_F16;
    w16.nb[0]    = ggml_type_size(GGML_TYPE_F16);
    w16.nb[1]    = w16.nb[0]*w16.ne[0];
    w16.nb[2]    = w16.nb[1]*w16.ne[1];
    w16.nb[3]    = w16.nb[2]*w16.ne[2];
    w16.data     = w16_alloc.get();
    w16.view_src = nullptr;
    w16.extra    = nullptr;

    ggml_tensor dst_w16 = *dst;
    dst_w16.src[0] = &w16;
    ggml_cuda_op_mul_mat(ctx, &dst_w16);
}

bool ggml_cuda_ftq_packed_glu(
        ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * glu, bool packed_swapped, bool from_views) {
    ftq_epilogue ep{};
    bool allow_w8a8 = false;
    if (!ggml_cuda_ftq_resolve_packed_glu(mm, glu, packed_swapped, from_views, ep, allow_w8a8)) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t K        = src0->ne[0];
    const int64_t N_packed = src0->ne[1];

    if (mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 1) {
        const uint32_t M        = (uint32_t) mm->ne[1];
        const uint32_t out_rows = (uint32_t) (N_packed / 2);
        const bool swapped      = (ep.flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
        ggml_cuda_pool_alloc<float> scratch_mm(ctx.pool());
        ggml_tensor   tmp_mm   = *mm;
        ggml_tensor * run_mm   = mm;
        if (ggml_cuda_ftq_overlap(mm, glu)) {
            scratch_mm.alloc((size_t) N_packed * (size_t) M);
            tmp_mm.data = scratch_mm.get();
            run_mm      = &tmp_mm;
        }
        ggml_cuda_ftq_run_mul_mat(ctx, run_mm);
        const float * base  = (const float *) run_mm->data;
        const float * src_g = base + (swapped ? out_rows : 0u);
        const float * src_u = base + (swapped ? 0u : out_rows);
        const ptrdiff_t ld_mm = ptrdiff_t(run_mm->nb[1] / sizeof(float));
        const ptrdiff_t ld_y  = ptrdiff_t(glu->nb[1] / sizeof(float));
        ggml_cuda_ftq_launch_strided_glu(
            M, out_rows, ep.glu_op, ep.glu_alpha, ep.glu_limit,
            src_g, ld_mm, src_u, ld_mm, (float *) glu->data, ld_y, ctx.stream());
        return true;
    }

    ftq_ctx * fctx = nullptr;
    const uint32_t prec_flags = ggml_cuda_ftq_prec_flags(mm, allow_w8a8);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    if (mm->op == GGML_OP_MUL_MAT) {
        const auto w = ggml_cuda_ftq_get_tensor(ctx, src0->data, src0->nb[2], K, N_packed, true, &fctx);
        if ((w.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
            return false;
        }
        ftq_linear_op lop;
        ftq_linear_op_init(&lop);
        lop.batch      = 1u;
        lop.x_dtype    = FTQ_DTYPE_F32;
        lop.y_dtype    = FTQ_DTYPE_F32;
        lop.prec_flags = prec_flags;
        lop.x          = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
        lop.y          = ftq_buf_ptr(glu->data, FTQ_BUF_UNSIZED);
        lop.epilogue   = &ep;
        ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w.weight.get(), &lop), "ftq_linear(packed_glu)");
    } else {
        const auto tbl = ggml_cuda_ftq_get_moe_table(
            ctx, src0->data, src0->nb[2], (uint32_t) src0->ne[2], K, N_packed, true, &fctx);
        if (tbl.is_row_tile || !tbl.table) {
            return false;
        }
        if (src1->ne[2] > FTQ_FUSED_MOE_MAX_TOKENS &&
            (tbl.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) == 0u) {
            return false;
        }
        ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(mm, glu, prec_flags);
        mop.epilogue = &ep;
        ggml_cuda_ftq_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.table.get(), 0u), &mop), "ftq_moe_routed(packed_glu)");
    }
    return true;
}

static bool ggml_cuda_ftq_resolve_ext_up_glu(
        const ggml_tensor * gate_mm,
        const ggml_tensor * pre_mm,
        const ggml_tensor * ext_up,
        const ggml_tensor * glu,
        ftq_epilogue &      ep) {
    if (!gate_mm || gate_mm->op != GGML_OP_MUL_MAT || !ext_up || !glu || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (!ggml_cuda_ftq_supports_op(gate_mm) || !ggml_cuda_ftq_allow_fp16(gate_mm) ||
        !ggml_cuda_ftq_cacheable(gate_mm->src[0])) {
        return false;
    }
    const uint32_t glu_op = ggml_cuda_ftq_glu_op(glu);
    if (ggml_get_op_params_i32(glu, 1) != 0 || glu_op == FTQ_GLU_NONE) {
        return false;
    }
    const int64_t K = gate_mm->src[0]->ne[0];
    const int64_t N = gate_mm->src[0]->ne[1];
    const int64_t M = gate_mm->ne[1];
    if (K < 1 || N < 1 || M < 1 ||
        gate_mm->src[0]->ne[2] != 1 || gate_mm->src[0]->ne[3] != 1 ||
        gate_mm->src[1]->ne[0] != K || gate_mm->src[1]->ne[1] != M ||
        gate_mm->src[1]->ne[2] != 1 || gate_mm->src[1]->ne[3] != 1 ||
        gate_mm->ne[0] != N || gate_mm->ne[2] != 1 || gate_mm->ne[3] != 1) {
        return false;
    }
    if (ext_up->type != GGML_TYPE_F32 || ext_up->nb[0] != sizeof(float) ||
        ext_up->ne[0] != N || ext_up->ne[1] != M || ext_up->ne[2] != 1 || ext_up->ne[3] != 1 ||
        (M > 1 && (ext_up->nb[1] < (size_t) N * sizeof(float) || (ext_up->nb[1] % sizeof(float)) != 0))) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_cuda_ftq_prec_acc_ok(glu) || glu->nb[0] != sizeof(float) ||
        glu->ne[0] != N || glu->ne[1] != M || glu->ne[2] != 1 || glu->ne[3] != 1 ||
        (M > 1 && (glu->nb[1] < (size_t) N * sizeof(float) || (glu->nb[1] % sizeof(float)) != 0))) {
        return false;
    }
    if (M > 1) {
        if (gate_mm->data == nullptr || !ggml_is_contiguous(gate_mm) ||
            ggml_cuda_ftq_overlap(gate_mm, gate_mm->src[0]) ||
            ggml_cuda_ftq_overlap(gate_mm, gate_mm->src[1]) ||
            ggml_cuda_ftq_overlap(gate_mm, ext_up)) {
            return false;
        }
    }
    if (pre_mm != nullptr) {
        if (pre_mm->op != GGML_OP_MUL_MAT || !ggml_cuda_ftq_supports_op(pre_mm) ||
            !ggml_cuda_ftq_allow_fp16(pre_mm) || !ggml_cuda_ftq_cacheable(pre_mm->src[0]) ||
            pre_mm->data == nullptr ||
            pre_mm->src[0]->ne[2] != 1 || pre_mm->src[0]->ne[3] != 1 ||
            pre_mm->src[1]->ne[2] != 1 || pre_mm->src[1]->ne[3] != 1 ||
            ggml_cuda_ftq_overlap(pre_mm, pre_mm->src[0]) ||
            ggml_cuda_ftq_overlap(pre_mm, pre_mm->src[1]) ||
            ggml_cuda_ftq_overlap(pre_mm, gate_mm->src[0]) ||
            ggml_cuda_ftq_overlap(pre_mm, gate_mm->src[1]) ||
            ggml_cuda_ftq_overlap(pre_mm, glu) ||
            (M > 1 && ggml_cuda_ftq_overlap(pre_mm, gate_mm))) {
            return false;
        }
    }

    ftq_epilogue_init(&ep);
    ep.flags                        = FTQ_EPI_EXT_UP;
    ep.glu_op                       = glu_op;
    ep.bias_kind                    = FTQ_BIAS_NONE;
    ep.gate_bias_kind               = FTQ_BIAS_NONE;
    ep.bias                         = ftq_buf_null();
    ep.gate_bias                    = ftq_buf_null();
    ep.external_up                  = ftq_buf_ptr(ext_up->data, FTQ_BUF_UNSIZED);
    ep.external_up_row_stride_bytes = (M > 1) ? (uint64_t) ext_up->nb[1] : 0ull;
    if (glu_op == FTQ_GLU_SWIGLU_OAI) {
        ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = ggml_get_op_params_f32(glu, 2);
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    } else if (glu_op == FTQ_GLU_SWIGLU_CLAMP) {
        ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_limit = ggml_get_op_params_f32(glu, 3);
    }
    return true;
}

bool ggml_cuda_ftq_can_fuse_ext_up_glu(
        const ggml_tensor * gate_mm, const ggml_tensor * pre_mm, const ggml_tensor * ext_up, const ggml_tensor * glu) {
    ftq_epilogue ep{};
    return ggml_cuda_ftq_resolve_ext_up_glu(gate_mm, pre_mm, ext_up, glu, ep);
}

bool ggml_cuda_ftq_ext_up_glu(
        ggml_backend_cuda_context & ctx, ggml_tensor * gate_mm, ggml_tensor * pre_mm, const ggml_tensor * ext_up, ggml_tensor * glu) {
    ftq_epilogue ep{};
    if (!ggml_cuda_ftq_resolve_ext_up_glu(gate_mm, pre_mm, ext_up, glu, ep)) {
        return false;
    }

    const int64_t M = gate_mm->ne[1];
    if (M == 1) {
        const ggml_tensor * src0 = gate_mm->src[0];
        const ggml_tensor * src1 = gate_mm->src[1];
        ftq_ctx * fctx = nullptr;
        const auto w = ggml_cuda_ftq_get_tensor(ctx, src0->data, src0->nb[2], src0->ne[0], src0->ne[1], true, &fctx);
        if ((w.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
            return false;
        }
        if (pre_mm != nullptr) {
            ggml_cuda_ftq_run_mul_mat(ctx, pre_mm);
        }
        const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

        ep.external_up = ftq_buf_ptr(ext_up->data, FTQ_BUF_UNSIZED);

        ftq_linear_op lop;
        ftq_linear_op_init(&lop);
        lop.batch      = 1u;
        lop.x_dtype    = FTQ_DTYPE_F32;
        lop.y_dtype    = FTQ_DTYPE_F32;
        lop.prec_flags = ggml_cuda_ftq_prec_flags(gate_mm, false);
        lop.x          = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
        lop.y          = ftq_buf_ptr(glu->data, FTQ_BUF_UNSIZED);
        lop.epilogue   = &ep;
        ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w.weight.get(), &lop), "ftq_linear(ext_up)");
        return true;
    }

    if (pre_mm != nullptr) {
        ggml_cuda_ftq_run_mul_mat(ctx, pre_mm);
    }

    const uint32_t N = (uint32_t) gate_mm->ne[0];
    ggml_cuda_pool_alloc<float> scratch_g(ctx.pool());
    ggml_tensor   tmp_g = *gate_mm;
    ggml_tensor * run_g = gate_mm;
    if (ggml_cuda_ftq_overlap(gate_mm, glu) && (gate_mm->data != glu->data || gate_mm->nb[1] != glu->nb[1])) {
        scratch_g.alloc((size_t) N * (size_t) M);
        tmp_g.data = scratch_g.get();
        run_g      = &tmp_g;
    }
    ggml_cuda_ftq_run_mul_mat(ctx, run_g);
    const ptrdiff_t ld_g = ptrdiff_t(run_g->nb[1] / sizeof(float));
    const ptrdiff_t ld_u = ptrdiff_t(ext_up->nb[1] / sizeof(float));
    const ptrdiff_t ld_y = ptrdiff_t(glu->nb[1] / sizeof(float));
    ggml_cuda_ftq_launch_strided_glu(
        (uint32_t) M, N, ep.glu_op, ep.glu_alpha, ep.glu_limit,
        (const float *) run_g->data, ld_g,
        (const float *) ext_up->data, ld_u,
        (float *) glu->data, ld_y, ctx.stream());
    return true;
}

static bool ggml_cuda_ftq_resolve_situ(
        const ggml_tensor * mm, const ggml_tensor * dst,
        float beta, float lb, bool packed_swapped,
        ftq_epilogue & ep, bool & allow_w8a8) {
    allow_w8a8 = false;
    if (!mm || !dst || dst->op != GGML_OP_MUL) {
        return false;
    }
    if (!(std::isfinite(beta) && beta > 0.0f && std::isfinite(lb) && lb >= 0.0f)) {
        return false;
    }
    const int64_t N_packed = mm->src[0] ? mm->src[0]->ne[1] : 0;
    if (N_packed < 2 || (N_packed % 2) != 0) {
        return false;
    }
    bool mm_ok = false;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (ggml_cuda_ftq_dense_gemv_valid(mm)) {
            mm_ok = true;
        } else if (ggml_cuda_ftq_supports_op(mm) && ggml_cuda_ftq_allow_fp16(mm) && ggml_cuda_ftq_cacheable(mm->src[0]) &&
                   mm->data != nullptr && ggml_is_contiguous(mm) && mm->ne[1] > 1 && mm->ne[2] == 1 && mm->ne[3] == 1 &&
                   mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
                   mm->src[1]->ne[2] == 1 && mm->src[1]->ne[3] == 1 &&
                   !ggml_cuda_ftq_overlap(mm, mm->src[0]) && !ggml_cuda_ftq_overlap(mm, mm->src[1])) {
            mm_ok = true;
        }
    } else {
        if (!ggml_cuda_ftq_moe_valid(mm, UINT32_MAX, true)) {
            return false;
        }
        const int64_t K         = mm->src[0] ? mm->src[0]->ne[0] : 0;
        const int64_t n_tokens  = mm->src[1] ? mm->src[1]->ne[2] : 0;
        const int64_t n_experts = mm->src[0] ? mm->src[0]->ne[2] : 0;
        const int64_t top_k     = mm->src[2] ? mm->src[2]->ne[0] : 0;
        const bool    decode_ok = (n_tokens >= 1 && n_tokens <= FTQ_FUSED_MOE_MAX_TOKENS);
        const bool    prefill_shape_ok = ggml_cuda_ftq_w8a8_allowed(mm) &&
                                         K > 0 && K <= 133120 &&
                                         n_tokens >= 32 && (N_packed % 32) == 0 &&
                                         n_experts > 0 && n_experts <= INT64_MAX / 4 && top_k > 0 &&
                                         (n_tokens * top_k) >= 4 * n_experts;
        allow_w8a8 = prefill_shape_ok;
        mm_ok = decode_ok || prefill_shape_ok;
    }
    if (!mm_ok || !ggml_is_contiguous_1(mm) || !ggml_cuda_ftq_dst_valid(mm, dst, N_packed / 2, true)) {
        return false;
    }

    ftq_epilogue_init(&ep);
    ep.glu_op    = FTQ_GLU_SITU;
    ep.flags     = FTQ_EPI_PACKED_GATE_UP |
                   (packed_swapped ? FTQ_EPI_PACKED_SWAPPED : 0u) |
                   FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
    ep.glu_alpha = beta;
    ep.glu_limit = lb;
    return true;
}

bool ggml_cuda_ftq_can_fuse_situ(
        const ggml_tensor * mm, const ggml_tensor * dst, float beta, float lb, bool packed_swapped) {
    ftq_epilogue ep{};
    bool allow_w8a8 = false;
    return ggml_cuda_ftq_resolve_situ(mm, dst, beta, lb, packed_swapped, ep, allow_w8a8);
}

bool ggml_cuda_ftq_situ(
        ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * dst,
        float beta, float lb, bool packed_swapped) {
    ftq_epilogue ep{};
    bool allow_w8a8 = false;
    if (!ggml_cuda_ftq_resolve_situ(mm, dst, beta, lb, packed_swapped, ep, allow_w8a8)) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t K        = src0->ne[0];
    const int64_t N_packed = src0->ne[1];

    if (mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 1) {
        const uint32_t M        = (uint32_t) mm->ne[1];
        const uint32_t out_rows = (uint32_t) (N_packed / 2);
        ggml_cuda_pool_alloc<float> scratch_mm(ctx.pool());
        ggml_tensor   tmp_mm = *mm;
        ggml_tensor * run_mm = mm;
        if (ggml_cuda_ftq_overlap(mm, dst)) {
            scratch_mm.alloc((size_t) N_packed * (size_t) M);
            tmp_mm.data = scratch_mm.get();
            run_mm      = &tmp_mm;
        }
        ggml_cuda_ftq_run_mul_mat(ctx, run_mm);
        const float * base  = (const float *) run_mm->data;
        const float * src_g = base + (packed_swapped ? out_rows : 0u);
        const float * src_u = base + (packed_swapped ? 0u : out_rows);
        const ptrdiff_t ld_mm = ptrdiff_t(run_mm->nb[1] / sizeof(float));
        const ptrdiff_t ld_y  = ptrdiff_t(dst->nb[1] / sizeof(float));
        ggml_cuda_ftq_launch_strided_glu(
            M, out_rows, ep.glu_op, ep.glu_alpha, ep.glu_limit,
            src_g, ld_mm, src_u, ld_mm, (float *) dst->data, ld_y, ctx.stream());
        return true;
    }

    ftq_ctx * fctx = nullptr;
    const uint32_t prec_flags = ggml_cuda_ftq_prec_flags(mm, allow_w8a8);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    if (mm->op == GGML_OP_MUL_MAT) {
        const auto w = ggml_cuda_ftq_get_tensor(ctx, src0->data, src0->nb[2], K, N_packed, true, &fctx);
        if ((w.caps & FTQ_WEIGHT_CAP_ROW_TILE) != 0u) {
            return false;
        }
        ftq_linear_op lop;
        ftq_linear_op_init(&lop);
        lop.batch      = 1u;
        lop.x_dtype    = FTQ_DTYPE_F32;
        lop.y_dtype    = FTQ_DTYPE_F32;
        lop.prec_flags = prec_flags;
        lop.x          = ftq_buf_ptr(src1->data, FTQ_BUF_UNSIZED);
        lop.y          = ftq_buf_ptr(dst->data, FTQ_BUF_UNSIZED);
        lop.epilogue   = &ep;
        ggml_cuda_ftq_check(ftq_linear(fctx, &cmd, w.weight.get(), &lop), "ftq_linear(situ)");
    } else {
        const auto tbl = ggml_cuda_ftq_get_moe_table(
            ctx, src0->data, src0->nb[2], (uint32_t) src0->ne[2], K, N_packed, true, &fctx);
        if (tbl.is_row_tile || !tbl.table) {
            return false;
        }
        if (src1->ne[2] > FTQ_FUSED_MOE_MAX_TOKENS &&
            (tbl.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) == 0u) {
            return false;
        }
        ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(mm, dst, prec_flags);
        mop.epilogue = &ep;
        ggml_cuda_ftq_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.table.get(), 0u), &mop), "ftq_moe_routed(situ)");
    }
    return true;
}

bool ggml_cuda_ftq_can_fuse_moe_weighted_reduce(
        const ggml_tensor * mm, const ggml_tensor * probs, const ggml_tensor * res, const ggml_tensor * dst) {
    if (!mm || mm->op != GGML_OP_MUL_MAT_ID || !probs || !dst) {
        return false;
    }
    if (!ggml_cuda_ftq_moe_valid(mm, 4, true)) {
        return false;
    }
    const int64_t N        = mm->src[0]->ne[1];
    const int64_t top_k    = mm->ne[1];
    const int64_t n_tokens = mm->ne[2];
    if (probs->type != GGML_TYPE_F32 ||
        probs->ne[0] != 1 || probs->ne[1] != top_k || probs->ne[2] != n_tokens || probs->ne[3] != 1 ||
        probs->nb[0] != sizeof(float) ||
        probs->nb[1] < sizeof(float) || (probs->nb[1] % sizeof(float)) != 0 ||
        (n_tokens > 1 && (probs->nb[2] < (size_t) top_k * probs->nb[1] || (probs->nb[2] % sizeof(float)) != 0))) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_cuda_ftq_prec_acc_ok(dst) || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != N || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        (n_tokens > 1 && (dst->nb[1] < (size_t) N * sizeof(float) || (dst->nb[1] % sizeof(float)) != 0))) {
        return false;
    }
    if (res != nullptr) {
        if (res->type != GGML_TYPE_F32 || res->nb[0] != sizeof(float) ||
            res->ne[0] != N || res->ne[1] != n_tokens || res->ne[2] != 1 || res->ne[3] != 1 ||
            (n_tokens > 1 && (res->nb[1] < (size_t) N * sizeof(float) || (res->nb[1] % sizeof(float)) != 0))) {
            return false;
        }
        if (ggml_cuda_ftq_overlap(dst, res) && !(dst->data == res->data && (n_tokens <= 1 || dst->nb[1] == res->nb[1]))) {
            return false;
        }
    }
    if (ggml_cuda_ftq_overlap(dst, mm->src[0]) || ggml_cuda_ftq_overlap(dst, mm->src[1]) ||
        ggml_cuda_ftq_overlap(dst, mm->src[2]) || ggml_cuda_ftq_overlap(dst, probs)) {
        return false;
    }
    return true;
}

bool ggml_cuda_ftq_moe_weighted_reduce(
        ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * probs,
        const ggml_tensor * res, ggml_tensor * dst) {
    if (!ggml_cuda_ftq_can_fuse_moe_weighted_reduce(mm, probs, res, dst)) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    const uint32_t n_tokens  = (uint32_t) src1->ne[2];

    ftq_ctx * fctx = nullptr;
    const auto tbl = ggml_cuda_ftq_get_moe_table(
        ctx, src0->data, src0->nb[2], (uint32_t) src0->ne[2], src0->ne[0], src0->ne[1], true, &fctx);
    if (tbl.is_row_tile || !tbl.table) {
        return false;
    }

    const uint64_t p_slot_b = (uint64_t) probs->nb[1];
    const uint64_t p_tok_b  = (n_tokens > 1u) ? (uint64_t) probs->nb[2] : 0ull;
    const uint64_t res_rb   = (res != nullptr && n_tokens > 1u) ? (uint64_t) res->nb[1] : 0ull;
    const uint64_t dst_rb   = (n_tokens > 1u) ? (uint64_t) dst->nb[1] : 0ull;

    ftq_moe_routed_op mop = ggml_cuda_ftq_make_moe_op(mm, dst, ggml_cuda_ftq_prec_flags(mm, false));
    mop.output_mode               = FTQ_MOE_OUT_WEIGHTED_REDUCE;
    mop.probs                     = ftq_buf_ptr(probs->data, FTQ_BUF_UNSIZED);
    mop.residual                  = res ? ftq_buf_ptr(res->data, FTQ_BUF_UNSIZED) : ftq_buf_null();
    mop.probs_slot_stride_bytes   = p_slot_b;
    mop.probs_token_stride_bytes  = p_tok_b;
    mop.residual_row_stride_bytes = res_rb;
    mop.y_slot_stride_bytes       = 0ull;
    mop.y_token_stride_bytes      = dst_rb;

    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);
    const ftq_status st = ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.table.get(), 0u), &mop);
    if (st == FTQ_OK) {
        return true;
    }
    if (st != FTQ_ERROR_UNSUPPORTED) {
        ggml_cuda_ftq_check(st, "ftq_moe_routed(weighted_reduce)");
    }
    return false;
}

void ggml_cuda_ftq_dequant_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, half * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_FTQ);

    const int64_t K      = src0->ne[0];
    const int64_t N      = src0->ne[1];
    const int64_t n_mats = src0->ne[2]*src0->ne[3];
    const size_t  blob   = src0->nb[2];

    const bool cache = ggml_cuda_ftq_cacheable(src0);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    std::vector<ftq_weight_ptr> tmp;
    if (!cache) {
        tmp.reserve((size_t) n_mats);
    }
    for (int64_t im = 0; im < n_mats; ++im) {
        ftq_ctx * fctx = nullptr;
        auto w = ggml_cuda_ftq_get_tensor(
            ctx, (const char *) src0->data + im*blob, blob, K, N, cache, &fctx);

        ftq_decode_op dop;
        ftq_decode_op_init(&dop);
        dop.dst_dtype            = FTQ_DTYPE_F16;
        dop.domain               = FTQ_DOMAIN_LOGICAL;
        dop.flags                = FTQ_DECODE_DEFAULT;
        dop.dst                  = ftq_buf_ptr(dst + im*N*K, (uint64_t) N * (uint64_t) K * sizeof(half));
        dop.dst_row_stride_bytes = (uint64_t) K * sizeof(half);
        ggml_cuda_ftq_check(ftq_decode(fctx, &cmd, w.weight.get(), &dop), "ftq_decode");
        if (!cache) {
            tmp.push_back(std::move(w.weight));
        }
    }
}

void ggml_cuda_ftq_dequant_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, float * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_FTQ);

    const int64_t K      = src0->ne[0];
    const int64_t N      = src0->ne[1];
    const int64_t n_mats = src0->ne[2]*src0->ne[3];
    const size_t  blob   = src0->nb[2];

    const bool cache = ggml_cuda_ftq_cacheable(src0);
    const ftq_cmd cmd = ftq_cmd_cuda(ctx.stream(), ftq_buf_null(), FTQ_CMD_DEFAULT);

    std::vector<ftq_weight_ptr> tmp;
    if (!cache) {
        tmp.reserve((size_t) n_mats);
    }
    for (int64_t im = 0; im < n_mats; ++im) {
        ftq_ctx * fctx = nullptr;
        auto w = ggml_cuda_ftq_get_tensor(
            ctx, (const char *) src0->data + im*blob, blob, K, N, cache, &fctx);

        ftq_decode_op dop;
        ftq_decode_op_init(&dop);
        dop.dst_dtype            = FTQ_DTYPE_F32;
        dop.domain               = FTQ_DOMAIN_LOGICAL;
        dop.flags                = FTQ_DECODE_DEFAULT;
        dop.dst                  = ftq_buf_ptr(dst + im*N*K, (uint64_t) N * (uint64_t) K * sizeof(float));
        dop.dst_row_stride_bytes = (uint64_t) K * sizeof(float);
        ggml_cuda_ftq_check(ftq_decode(fctx, &cmd, w.weight.get(), &dop), "ftq_decode(f32)");
        if (!cache) {
            tmp.push_back(std::move(w.weight));
        }
    }
}

static __global__ void ftq_pack_f32_4d_kernel(
        const char * __restrict__ src,
        float      * __restrict__ dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t total,
        size_t  nb0, size_t  nb1, size_t  nb2, size_t  nb3) {
    const int64_t ne01  = ne0 * ne1;
    const int64_t ne012 = ne01 * ne2;
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t i3  = idx / ne012;
        const int64_t rem = idx - i3 * ne012;
        const int64_t i2  = rem / ne01;
        const int64_t r2  = rem - i2 * ne01;
        const int64_t i1  = r2 / ne0;
        const int64_t i0  = r2 - i1 * ne0;
        const char * p = src + (size_t) i3 * nb3 + (size_t) i2 * nb2 + (size_t) i1 * nb1 + (size_t) i0 * nb0;
        dst[idx] = *(const float *) p;
    }
}

void ggml_cuda_ftq_pack_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src, float * dst) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    const int64_t total = ggml_nelements(src);
    if (total <= 0) {
        return;
    }
    const unsigned block = 256u;
    const unsigned grid  = (unsigned) std::min<int64_t>((total + (int64_t) block - 1) / (int64_t) block, 65535);
    ftq_pack_f32_4d_kernel<<<grid, block, 0, ctx.stream()>>>(
        (const char *) src->data, dst,
        src->ne[0], src->ne[1], src->ne[2], total,
        src->nb[0], src->nb[1], src->nb[2], src->nb[3]);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_ftq_evict(int device, const void * ptr, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || size == 0) {
        return;
    }

    std::vector<ftq_weight_ptr>    evicted_tensors;
    std::vector<ftq_moe_table_ptr> evicted_tables;

    {
        std::lock_guard<std::mutex> lock(g_ftq_mtx);

        ggml_cuda_ftq_state & st = g_ftq_states[device];
        if (st.tensors.empty() && st.moe_tables.empty()) {
            return;
        }

        const uintptr_t u0 = (uintptr_t) ptr;
        const uintptr_t u1 = (size <= UINTPTR_MAX - u0) ? (u0 + size) : UINTPTR_MAX;

        for (auto it = st.tensors.begin(); it != st.tensors.end(); ) {
            const uintptr_t p0 = (uintptr_t) it->first.first;
            const size_t blob_sz = it->first.second;
            const uintptr_t p1 = (blob_sz <= UINTPTR_MAX - p0) ? (p0 + blob_sz) : UINTPTR_MAX;
            if (p1 > u0 && p0 < u1) {
                evicted_tensors.push_back(std::move(it->second.weight));
                it = st.tensors.erase(it);
            } else {
                ++it;
            }
        }

        for (auto it = st.moe_tables.begin(); it != st.moe_tables.end(); ) {
            const uintptr_t b0 = (uintptr_t) std::get<0>(it->first);
            const size_t stride = std::get<1>(it->first);
            const uint32_t slots = std::get<2>(it->first);
            const size_t span = (slots == 0 || stride > SIZE_MAX / (size_t) slots) ? SIZE_MAX : (stride * (size_t) slots);
            const uintptr_t b1 = (span <= UINTPTR_MAX - b0) ? (b0 + span) : UINTPTR_MAX;
            if (b1 > u0 && b0 < u1) {
                evicted_tables.push_back(std::move(it->second.table));
                it = st.moe_tables.erase(it);
            } else {
                ++it;
            }
        }

        if (!evicted_tensors.empty() || !evicted_tables.empty()) {
            g_ftq_evict_epoch[device].fetch_add(1, std::memory_order_release);
        }
    }
}

uint64_t ggml_cuda_ftq_evict_epoch(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    return g_ftq_evict_epoch[device].load(std::memory_order_acquire);
}

bool ggml_cuda_ftq_node_graph_safe(const ggml_tensor * node) {
    if (!node || !ggml_cuda_ftq_supports_op(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    if (!ggml_cuda_ftq_cacheable(src0)) {
        return false;
    }
    if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_GET_ROWS) {
        return src0->nb[1] == 0 && src0->nb[2] >= 64 &&
               (src0->ne[3] == 1 || src0->nb[3] == (size_t) src0->ne[2] * src0->nb[2]);
    }
    return ggml_cuda_ftq_moe_valid(node, UINT32_MAX, true, false);
}

ggml_cuda_ftq_capture_pin::ggml_cuda_ftq_capture_pin(const std::vector<std::shared_ptr<void>> * handles) {
    if (handles != nullptr && !handles->empty()) {
        prev                 = g_ftq_capture_pinned;
        active               = true;
        g_ftq_capture_pinned = static_cast<const ggml_cuda_ftq_pinned_cache *>((*handles)[0].get());
    }
}

ggml_cuda_ftq_capture_pin::~ggml_cuda_ftq_capture_pin() {
    if (active) {
        g_ftq_capture_pinned = static_cast<const ggml_cuda_ftq_pinned_cache *>(prev);
    }
}

bool ggml_cuda_ftq_prepare_graph(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        std::vector<std::shared_ptr<void>> * out_handles) {
    std::shared_ptr<ggml_cuda_ftq_pinned_cache> pinned;
    if (out_handles != nullptr) {
        out_handles->clear();
        pinned = std::make_shared<ggml_cuda_ftq_pinned_cache>();
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_GET_ROWS) ||
            !node->src[0] || node->src[0]->type != GGML_TYPE_FTQ) {
            continue;
        }
        if (!ggml_cuda_ftq_node_graph_safe(node) || !node->src[0]->data) {
            return false;
        }
        const ggml_tensor * src0 = node->src[0];
        ftq_ctx * fctx = nullptr;
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_GET_ROWS) {
            if (node->op == GGML_OP_GET_ROWS) {
                if (!node->src[1] || !node->src[1]->data || !node->data ||
                    (((uintptr_t) node->src[1]->data & 3u) != 0u) ||
                    (((uintptr_t) node->data & 3u) != 0u) ||
                    node->src[1]->ne[0] > UINT32_MAX) {
                    return false;
                }
            }
            const int64_t K      = src0->ne[0];
            const int64_t N      = src0->ne[1];
            const int64_t n_mats = src0->ne[2] * src0->ne[3];
            const size_t  blob   = src0->nb[2];
            for (int64_t im = 0; im < n_mats; ++im) {
                const void * d_blob = (const char *) src0->data + im * blob;
                auto t = ggml_cuda_ftq_get_tensor(ctx, d_blob, blob, K, N, true, &fctx);
                if (node->op == GGML_OP_GET_ROWS &&
                    (t.flags & FTQ_FLAG_ROW_TILE) == 0u && (t.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
                    // ROT_OUT_128 GET_ROWS uses pool decode fallback; keep out of graph capture.
                    return false;
                }
                if (pinned) {
                    pinned->tensors[std::make_pair(d_blob, blob)] = std::move(t);
                }
            }
        } else {
            const int64_t  K       = src0->ne[0];
            const int64_t  N       = src0->ne[1];
            const uint32_t n_slots = (uint32_t) src0->ne[2];
            auto tbl = ggml_cuda_ftq_get_moe_table(
                ctx, src0->data, src0->nb[2], n_slots, K, N, true, &fctx);
            const bool is_row_tile = tbl.is_row_tile || !tbl.table;
            if (is_row_tile) {
                // ROW_TILE MUL_MAT_ID falls back to dequant-to-F16 + ggml_cuda_mul_mat_id, which syncs stream.
                return false;
            }
            if (pinned) {
                pinned->moe_tables[std::make_tuple(src0->data, src0->nb[2], n_slots)] = std::move(tbl);
            }
        }
        ftq_ctx_info cinfo;
        ftq_ctx_info_init(&cinfo);
        if (ftq_ctx_get_info(fctx, &cinfo) != FTQ_OK || (cinfo.caps & FTQ_CAP_GRAPH_CAPTURE_SAFE) == 0u) {
            return false;
        }
    }
    if (pinned && (!pinned->tensors.empty() || !pinned->moe_tables.empty())) {
        out_handles->push_back(std::static_pointer_cast<void>(std::move(pinned)));
    }
    return true;
}

#endif // GGML_USE_FTQ
