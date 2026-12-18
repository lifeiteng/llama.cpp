#include "ftq.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <ftq/ftq.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

static inline int32_t read_i32_unaligned(const void * p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static void ftq_check(ftq_status st, const char * what) {
    if (st != FTQ_OK) {
        GGML_ABORT("%s failed: %s", what, ftq_strerror(st));
    }
}

// zero-copy view of one blob, the header is parsed without the full-blob CRC32 check
static void ftq_view(const void * blob, size_t blob_bytes, int64_t expected_cols, int64_t expected_rows, ftq_tensor & t) {
    if (blob_bytes < 64) {
        GGML_ABORT("invalid FTQ blob size: %zu", blob_bytes);
    }
    const uint8_t * bp = (const uint8_t *) blob;

    ftq_blob_layout lay = {};
    ftq_status st = ftq_blob_parse_header_bounded(bp, blob_bytes, &lay);
    if (st != FTQ_OK) {
        GGML_ABORT("invalid FTQ blob header: %s", ftq_strerror(st));
    }
    if ((int64_t) lay.fmt.cols != expected_cols || (int64_t) lay.fmt.rows != expected_rows) {
        GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                lay.fmt.cols, lay.fmt.rows, expected_cols, expected_rows);
    }

    ftq_section_spans sp = {};
    sp.payload       = bp + lay.payload_offset;
    sp.payload_bytes = lay.payload_bytes;
    sp.scales        = bp + lay.scales_offset;
    sp.scales_bytes  = lay.scales_bytes;
    if (lay.lut_bytes) {
        sp.lut       = bp + lay.lut_offset;
        sp.lut_bytes = lay.lut_bytes;
    }
    if (lay.signs_in_bytes) {
        sp.signs_in       = bp + lay.signs_in_offset;
        sp.signs_in_bytes = lay.signs_in_bytes;
    }
    if (lay.signs_out_bytes) {
        sp.signs_out       = bp + lay.signs_out_offset;
        sp.signs_out_bytes = lay.signs_out_bytes;
    }
    if (lay.row_meta_bytes) {
        sp.row_meta       = bp + lay.row_meta_offset;
        sp.row_meta_bytes = lay.row_meta_bytes;
    }

    st = ftq_tensor_from_sections(&lay.fmt, &sp, &t);
    if (st != FTQ_OK) {
        GGML_ABORT("invalid FTQ blob: %s", ftq_strerror(st));
    }
}

// remembers the last parsed blob, consecutive work items usually use the same matrix
struct ftq_view_cache {
    const void * blob = nullptr;
    ftq_tensor   t    = {};

    const ftq_tensor & get(const void * blob_new, size_t blob_bytes, int64_t expected_cols, int64_t expected_rows) {
        if (blob_new != blob) {
            ftq_view(blob_new, blob_bytes, expected_cols, expected_rows, t);
            blob = blob_new;
        } else if ((int64_t) t.fmt.cols != expected_cols || (int64_t) t.fmt.rows != expected_rows) {
            GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                    t.fmt.cols, t.fmt.rows, expected_cols, expected_rows);
        }
        return t;
    }
};

static ftq_ctx * ftq_get_serial_cpu_ctx() {
    static std::once_flag once;
    static ftq_ctx * ctx = nullptr;
    std::call_once(once, []() {
        ftq_cpu_cfg cfg;
        ftq_cpu_cfg_init(&cfg);
        cfg.n_threads = 0u;
        ftq_check(ftq_ctx_create_cpu(&cfg, &ctx), "ftq_ctx_create_cpu");
    });
    return ctx;
}

struct ftq_weight_cache {
    ftq_ctx       * ctx  = ftq_get_serial_cpu_ctx();
    const void    * blob = nullptr;
    ftq_weight    * w    = nullptr;
    ftq_weight_info info = {};

    ~ftq_weight_cache() {
        if (w) {
            ftq_weight_destroy(w);
        }
    }

    std::pair<const ftq_weight *, const ftq_weight_info *> get(
            const void * blob_new, size_t blob_bytes, int64_t expected_cols, int64_t expected_rows) {
        if (blob_new != blob) {
            if (w) {
                ftq_weight_destroy(w);
                w = nullptr;
            }
            ftq_tensor t = {};
            ftq_view(blob_new, blob_bytes, expected_cols, expected_rows, t);

            ftq_weight_bind_desc d;
            ftq_weight_bind_desc_init(&d);
            d.flags       = FTQ_BIND_FROM_HOST_TENSOR;
            d.host_tensor = &t;
            ftq_check(ftq_weight_bind(ctx, &d, &w), "ftq_weight_bind");

            ftq_weight_info_init(&info);
            ftq_check(ftq_weight_get_info(w, &info), "ftq_weight_get_info");
            blob = blob_new;
        } else if ((int64_t) info.fmt.cols != expected_cols || (int64_t) info.fmt.rows != expected_rows) {
            GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                    info.fmt.cols, info.fmt.rows, expected_cols, expected_rows);
        }
        return { w, &info };
    }
};

// pools are created once per thread count and never destroyed, idle workers sleep on a condition variable
static ftq_pool * ftq_get_pool(int n_threads) {
    static std::mutex mtx;
    static std::map<int, ftq_pool *> pools;

    std::lock_guard<std::mutex> lock(mtx);

    auto it = pools.find(n_threads);
    if (it != pools.end()) {
        return it->second;
    }

    ftq_pool * pool = nullptr;
    const ftq_status st = ftq_pool_create((uint32_t) n_threads, &pool);
    if (st != FTQ_OK) {
        GGML_ABORT("ftq_pool_create failed: %s", ftq_strerror(st));
    }
    pools[n_threads] = pool;

    return pool;
}

static size_t ftq_pad128(int64_t n) {
    return ((size_t) n + 127) & ~(size_t) 127;
}

// per thread: one src1 row in F32 + the gemv scratch (padded x and y)
static size_t ftq_thread_ws_size(int64_t K, int64_t N) {
    return GGML_PAD((size_t) K*sizeof(float), 64) + GGML_PAD((ftq_pad128(K) + ftq_pad128(N))*sizeof(float) + 128, 64);
}

struct ftq_thread_ws {
    float * x;
    void  * gemv_ws;
    size_t  gemv_ws_size;
};

static ftq_thread_ws ftq_get_thread_ws(const ggml_compute_params * params, int64_t K, int64_t N) {
    const size_t size = ftq_thread_ws_size(K, N);

    char * base = (char *) GGML_PAD((uintptr_t) params->wdata, 64);
    GGML_ASSERT(base + (size_t)(params->ith + 1)*size <= (char *) params->wdata + params->wsize);

    char * ws = base + (size_t) params->ith*size;

    ftq_thread_ws res;
    res.x            = (float *) ws;
    res.gemv_ws      = ws + GGML_PAD((size_t) K*sizeof(float), 64);
    res.gemv_ws_size = size - GGML_PAD((size_t) K*sizeof(float), 64);

    return res;
}

static bool ftq_src1_type_ok(enum ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// returns a pointer to K contiguous F32 values, converting into tmp when needed
static const float * ftq_src1_row(const ggml_tensor * src1, const char * row, float * tmp) {
    const int64_t K    = src1->ne[0];
    const size_t  nb10 = src1->nb[0];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                if (nb10 == sizeof(float)) {
                    return (const float *) row;
                }
                for (int64_t i = 0; i < K; ++i) {
                    tmp[i] = *(const float *)(row + i*nb10);
                }
            } break;
        case GGML_TYPE_F16:
            {
                for (int64_t i = 0; i < K; ++i) {
                    tmp[i] = GGML_FP16_TO_FP32(*(const ggml_fp16_t *)(row + i*nb10));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                for (int64_t i = 0; i < K; ++i) {
                    tmp[i] = GGML_BF16_TO_FP32(*(const ggml_bf16_t *)(row + i*nb10));
                }
            } break;
        default:
            GGML_ABORT("unsupported src1 type for FTQ: %s", ggml_type_name(src1->type));
    }

    return tmp;
}

static bool ftq_src0_layout_ok(const ggml_tensor * src0) {
    if (src0 == nullptr || src0->nb[1] != 0 || src0->nb[2] < 64) {
        return false;
    }
    if (src0->ne[3] <= 1) {
        return true;
    }
    if (src0->ne[2] <= 0 || src0->nb[2] > SIZE_MAX / (size_t) src0->ne[2]) {
        return false;
    }
    return src0->nb[3] == (size_t) src0->ne[2] * src0->nb[2];
}

bool ggml_cpu_ftq_supports_op(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (src0 == nullptr || src0->type != GGML_TYPE_FTQ || !ftq_src0_layout_ok(src0)) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return op->type == GGML_TYPE_F32 && ftq_src1_type_ok(src1->type) &&
                   ggml_get_src_scale(op, 0) == nullptr && ggml_get_src_scale(op, 1) == nullptr;
        case GGML_OP_GET_ROWS:
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32;
        default:
            return false;
    }
}

size_t ggml_cpu_ftq_work_size(const struct ggml_tensor * op, int n_tasks) {
    const ggml_tensor * src0 = op->src[0];
    if (!ftq_src0_layout_ok(src0)) {
        return 0;
    }

    switch (op->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return (size_t) n_tasks*ftq_thread_ws_size(op->src[0]->ne[0], op->src[0]->ne[1]) + 64;
        default:
            return 0;
    }
}

void ggml_cpu_ftq_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && nb0 == sizeof(float));
    GGML_ASSERT(ne00 == ne10 && ne0 == ne01);
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    const int64_t n_cols = ne11*ne12*ne13;

    // a single matrix-vector product is parallelized over tile rows by a pool owned by thread 0
    if (n_cols == 1 && nth > 1) {
        if (ith != 0) {
            return;
        }

        const ftq_thread_ws ws = ftq_get_thread_ws(params, ne00, ne01);

        ftq_tensor t = {};
        ftq_view(src0->data, nb02, ne00, ne01, t);

        const float * x = ftq_src1_row(src1, (const char *) src1->data, ws.x);

        ftq_linear_op op;
        ftq_linear_op_init(&op);
        op.batch      = 1u;
        op.x_dtype    = FTQ_DTYPE_F32;
        op.y_dtype    = FTQ_DTYPE_F32;
        op.prec_flags = FTQ_PREC_F32;
        op.x          = ftq_buf_ptr(x, (uint64_t) ne00 * sizeof(float));
        op.y          = ftq_buf_ptr(dst->data, (uint64_t) ne01 * sizeof(float));

        const ftq_cmd cmd = ftq_cmd_cpu(
            ftq_pool_parallel_for,
            ftq_get_pool(nth),
            (uint32_t) nth,
            ftq_buf_ptr(ws.gemv_ws, ws.gemv_ws_size));
        ftq_check(ftq_cpu_linear_view(&t, nullptr, &op, &cmd), "ftq_cpu_linear_view");
        return;
    }

    const ftq_thread_ws ws = ftq_get_thread_ws(params, ne00, ne01);
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_ptr(ws.gemv_ws, ws.gemv_ws_size));

    ftq_view_cache cache;

    const bool src1_f32_rows = src1->type == GGML_TYPE_F32 && nb10 == sizeof(float) &&
                               nb11 >= (size_t) ne10*sizeof(float) && nb1 >= (size_t) ne0*sizeof(float);

    const int64_t c0 = n_cols*ith/nth;
    const int64_t c1 = n_cols*(ith + 1)/nth;

    for (int64_t c = c0; c < c1; ) {
        const int64_t i11 = c % ne11;
        const int64_t i12 = (c/ne11) % ne12;
        const int64_t i13 = c/(ne11*ne12);

        const int64_t i02 = i12/r2;
        const int64_t i03 = i13/r3;

        const ftq_tensor & t = cache.get((const char *) src0->data + i02*nb02 + i03*nb03, nb02, ne00, ne01);

        const int64_t n = std::min<int64_t>({ c1 - c, ne11 - i11, UINT32_MAX });

        const char * x0 = (const char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13;
        char       * y0 = (char       *) dst->data  + i11*nb1  + i12*nb2  + i13*nb3;

        if (src1_f32_rows) {
            ftq_linear_op op;
            ftq_linear_op_init(&op);
            op.batch              = (uint32_t) n;
            op.x_dtype            = FTQ_DTYPE_F32;
            op.y_dtype            = FTQ_DTYPE_F32;
            op.prec_flags         = FTQ_PREC_F32;
            op.x                  = ftq_buf_ptr(x0, (uint64_t)(n - 1) * (uint64_t) nb11 + (uint64_t) ne00 * sizeof(float));
            op.y                  = ftq_buf_ptr(y0, (uint64_t)(n - 1) * (uint64_t) nb1  + (uint64_t) ne01 * sizeof(float));
            op.x_row_stride_bytes = (uint64_t) nb11;
            op.y_row_stride_bytes = (uint64_t) nb1;
            ftq_check(ftq_cpu_linear_view(&t, nullptr, &op, &cmd), "ftq_cpu_linear_view");
        } else {
            for (int64_t j = 0; j < n; ++j) {
                const float * x = ftq_src1_row(src1, x0 + j*nb11, ws.x);
                ftq_linear_op op;
                ftq_linear_op_init(&op);
                op.batch      = 1u;
                op.x_dtype    = FTQ_DTYPE_F32;
                op.y_dtype    = FTQ_DTYPE_F32;
                op.prec_flags = FTQ_PREC_F32;
                op.x          = ftq_buf_ptr(x, (uint64_t) ne00 * sizeof(float));
                op.y          = ftq_buf_ptr(y0 + j*nb1, (uint64_t) ne01 * sizeof(float));
                ftq_check(ftq_cpu_linear_view(&t, nullptr, &op, &cmd), "ftq_cpu_linear_view");
            }
        }

        c += n;
    }
}

void ggml_cpu_ftq_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && nb0 == sizeof(float));
    GGML_ASSERT(ne00 == ne10 && ne0 == ne01);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n_ids   = ids->ne[0];
    const int64_t n_units = n_ids*ne12;

    const bool use_pool = n_units == 1 && nth > 1;
    if (use_pool && ith != 0) {
        return;
    }

    const ftq_thread_ws ws = ftq_get_thread_ws(params, ne00, ne01);
    const ftq_cmd cmd = ftq_cmd_cpu(
        use_pool ? ftq_pool_parallel_for : nullptr,
        use_pool ? ftq_get_pool(nth)     : nullptr,
        use_pool ? (uint32_t) nth        : 1u,
        ftq_buf_ptr(ws.gemv_ws, ws.gemv_ws_size));

    ftq_view_cache cache;

    const int64_t u0 = use_pool ? 0       : n_units*ith/nth;
    const int64_t u1 = use_pool ? n_units : n_units*(ith + 1)/nth;

    for (int64_t u = u0; u < u1; ++u) {
        const int64_t iid = u % n_ids;
        const int64_t i12 = u / n_ids;

        const int32_t i02 = read_i32_unaligned((const char *) ids->data + iid*ids->nb[0] + i12*ids->nb[1]);
        GGML_ASSERT(i02 >= -1 && i02 < ne02);

        float * y = (float *)((char *) dst->data + iid*nb1 + i12*nb2);
        if (i02 == -1) {
            std::memset(y, 0, (size_t) ne0*sizeof(float));
            continue;
        }

        const ftq_tensor & t = cache.get((const char *) src0->data + i02*nb02, nb02, ne00, ne01);

        const int64_t i11 = iid % ne11;

        const float * x = ftq_src1_row(src1, (const char *) src1->data + i11*nb11 + i12*nb12, ws.x);

        ftq_linear_op op;
        ftq_linear_op_init(&op);
        op.batch      = 1u;
        op.x_dtype    = FTQ_DTYPE_F32;
        op.y_dtype    = FTQ_DTYPE_F32;
        op.prec_flags = FTQ_PREC_F32;
        op.x          = ftq_buf_ptr(x, (uint64_t) ne00 * sizeof(float));
        op.y          = ftq_buf_ptr(y, (uint64_t) ne01 * sizeof(float));

        ftq_check(ftq_cpu_linear_view(&t, nullptr, &op, &cmd), "ftq_cpu_linear_view");
    }
}

void ggml_cpu_ftq_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && nb0 == sizeof(float));
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ne0 == ne00);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = ne10*ne11*ne12;
    const int64_t ir0 = nr*ith/nth;
    const int64_t ir1 = nr*(ith + 1)/nth;
    if (ir0 >= ir1) {
        return;
    }

    ftq_weight_cache cache;
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    std::vector<int32_t> row_ids;

    // decoded rows [row0, row0 + n_rows) of blob_dec
    std::vector<float> buf;
    const void * blob_dec = nullptr;
    int64_t row0   = 0;
    int64_t n_rows = 0;

    for (int64_t ir = ir0; ir < ir1; ) {
        const int64_t i10 = ir % ne10;
        const int64_t i11 = (ir/ne10) % ne11;
        const int64_t i12 = ir/(ne10*ne11);

        const void * blob = (const char *) src0->data + i11*nb02 + i12*nb03;
        const auto [w, winfo] = cache.get(blob, nb02, ne00, ne01);

        if ((winfo->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
            const int64_t slice_end = std::min<int64_t>({ ir1, (ir/ne10 + 1)*ne10, ir + (int64_t) UINT32_MAX });
            const int64_t n = slice_end - ir;

            const char * src1_base = (const char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12;
            const int32_t * ids_ptr = nullptr;
            if (nb10 == sizeof(int32_t) && ((uintptr_t) src1_base % alignof(int32_t)) == 0) {
                ids_ptr = (const int32_t *) src1_base;
                for (int64_t k = 0; k < n; ++k) {
                    const int64_t r = ids_ptr[k];
                    GGML_ASSERT(r >= 0 && r < ne01);
                }
            } else {
                row_ids.resize((size_t) n);
                for (int64_t k = 0; k < n; ++k) {
                    const int32_t r = read_i32_unaligned(src1_base + (size_t) k*nb10);
                    GGML_ASSERT(r >= 0 && r < ne01);
                    row_ids[(size_t) k] = r;
                }
                ids_ptr = row_ids.data();
            }

            char * dst_base = (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3;
            const bool stride_ok = nb1 >= (size_t) ne00*sizeof(float) && (nb1 % sizeof(float)) == 0;
            if (stride_ok) {
                ftq_get_rows_op op;
                ftq_get_rows_op_init(&op);
                op.n_rows               = (uint32_t) n;
                op.dst_dtype            = FTQ_DTYPE_F32;
                op.flags                = FTQ_GET_ROWS_STRICT_OOB;
                op.row_ids              = ftq_buf_ptr(ids_ptr, (uint64_t) n * sizeof(int32_t));
                op.dst                  = ftq_buf_ptr(dst_base, (uint64_t)(n - 1) * (uint64_t) nb1 + (uint64_t) ne00 * sizeof(float));
                op.dst_row_stride_bytes = (uint64_t) nb1;
                ftq_check(ftq_get_rows(cache.ctx, &cmd, w, &op), "ftq_get_rows");
            } else {
                for (int64_t k = 0; k < n; ++k) {
                    ftq_get_rows_op op;
                    ftq_get_rows_op_init(&op);
                    op.n_rows    = 1u;
                    op.dst_dtype = FTQ_DTYPE_F32;
                    op.flags     = FTQ_GET_ROWS_STRICT_OOB;
                    op.row_ids   = ftq_buf_ptr(ids_ptr + k, sizeof(int32_t));
                    op.dst       = ftq_buf_ptr(dst_base + (size_t) k*nb1, (uint64_t) ne00 * sizeof(float));
                    ftq_check(ftq_get_rows(cache.ctx, &cmd, w, &op), "ftq_get_rows");
                }
            }

            blob_dec = nullptr;
            ir = slice_end;
            continue;
        }

        const int64_t r = read_i32_unaligned((const char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);
        GGML_ASSERT(r >= 0 && r < ne01);

        if (blob != blob_dec || r < row0 || r >= row0 + n_rows) {
            // the output rotation mixes 128 rows (8 tile rows), so decode the whole group
            const uint32_t align_rows  = (winfo->fmt.flags & FTQ_FLAG_ROT_OUT_128) ? 127u : 15u;
            const uint32_t padded_rows = (uint32_t) (((uint64_t) winfo->fmt.rows + align_rows) & ~(uint64_t) align_rows);
            const uint32_t group       = (winfo->fmt.flags & FTQ_FLAG_ROT_OUT_128) ? 8 : 1;
            const uint32_t total_tr    = padded_rows/FTQ_TILE_DIM;

            uint32_t tr0 = (uint32_t)(r/FTQ_TILE_DIM)/group*group;
            uint32_t tr1 = std::min(tr0 + group, total_tr);
            if (group > 1 && tr1 % group != 0) {
                tr0 = 0;
                tr1 = total_tr;
            }

            row0   = (int64_t) tr0*FTQ_TILE_DIM;
            n_rows = std::min((int64_t) tr1*FTQ_TILE_DIM, ne01) - row0;

            buf.resize((size_t)(n_rows*ne00));

            ftq_decode_op op;
            ftq_decode_op_init(&op);
            op.tile_row_begin       = tr0;
            op.tile_row_end         = tr1;
            op.dst_dtype            = FTQ_DTYPE_F32;
            op.domain               = FTQ_DOMAIN_LOGICAL;
            op.flags                = FTQ_DECODE_DEFAULT;
            op.dst                  = ftq_buf_ptr(buf.data(), (uint64_t) buf.size() * sizeof(float));
            op.dst_row_stride_bytes = (uint64_t) ne00 * sizeof(float);
            ftq_check(ftq_decode(cache.ctx, &cmd, w, &op), "ftq_decode");

            blob_dec = blob;
        }

        memcpy((char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3, buf.data() + (r - row0)*ne00, ne00*sizeof(float));
        ++ir;
    }
}
