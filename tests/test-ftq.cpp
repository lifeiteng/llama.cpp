// FTQ (GGML_TYPE_FTQ) tests: GGUF round trip and MUL_MAT / MUL_MAT_ID / GET_ROWS on all available backends

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-ftq-cache.hpp"
#include "gguf.h"

#include <ftq/ftq.h>
#include <ftq/ftq.hpp>
#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif

#if !defined(FTQ_ABI_VERSION) || FTQ_ABI_VERSION != 1u
#error "llama.cpp tests require FTQ C11 ABI (FTQ_ABI_VERSION == 1)"
#endif

static ftq_ctx * test_ftq_cpu_ctx() {
    static ftq_ctx * g_ctx = []() {
        ftq_cpu_cfg cfg{};
        ftq_cpu_cfg_init(&cfg);
        cfg.n_threads = 0u;
        ftq_ctx * c = nullptr;
        const ftq_status st = ftq_ctx_create_cpu(&cfg, &c);
        if (st != FTQ_OK) {
            fprintf(stderr, "FATAL: ftq_ctx_create_cpu failed: %s\n", ftq_strerror(st));
            std::abort();
        }
        return c;
    }();
    return g_ctx;
}

static ftq_status test_ftq_gemv_f32(const ftq_tensor * t, const float * x, float * y) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch              = 1u;
    op.x                  = ftq_buf_ptr(x, static_cast<uint64_t>(t->fmt.cols) * sizeof(float));
    op.x_row_stride_bytes = static_cast<uint64_t>(t->fmt.cols) * sizeof(float);
    op.x_dtype            = FTQ_DTYPE_F32;
    op.y                  = ftq_buf_ptr(y, static_cast<uint64_t>(t->fmt.rows) * sizeof(float));
    op.y_row_stride_bytes = static_cast<uint64_t>(t->fmt.rows) * sizeof(float);
    op.y_dtype            = FTQ_DTYPE_F32;
    op.prec_flags         = FTQ_PREC_F32;
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    return ftq_cpu_linear_view(t, nullptr, &op, &cmd);
}

static ftq_status test_ftq_gemm_f32(
    const ftq_tensor * t, uint32_t batch,
    const float * x, ptrdiff_t x_row_stride_bytes,
    float * y, ptrdiff_t y_row_stride_bytes) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch              = batch;
    op.x                  = ftq_buf_ptr(x, FTQ_BUF_UNSIZED);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.x_dtype            = FTQ_DTYPE_F32;
    op.y                  = ftq_buf_ptr(y, FTQ_BUF_UNSIZED);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    op.y_dtype            = FTQ_DTYPE_F32;
    op.prec_flags         = FTQ_PREC_F32;
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    return ftq_cpu_linear_view(t, nullptr, &op, &cmd);
}

static ftq_status test_ftq_decode_f32(const ftq_tensor * t, float * dst, ptrdiff_t dst_row_stride_bytes) {
    ftq_ctx * ctx = test_ftq_cpu_ctx();
    ftq_weight_bind_desc bdesc{};
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags       = FTQ_BIND_FROM_HOST_TENSOR;
    bdesc.host_tensor = t;
    ftq_weight * w = nullptr;
    ftq_status st = ftq_weight_bind(ctx, &bdesc, &w);
    if (st != FTQ_OK) {
        return st;
    }
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst                  = ftq_buf_ptr(dst, FTQ_BUF_UNSIZED);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    op.dst_dtype            = FTQ_DTYPE_F32;
    op.domain               = FTQ_DOMAIN_LOGICAL;
    op.flags                = FTQ_DECODE_DEFAULT;
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    st = ftq_decode(ctx, &cmd, w, &op);
    ftq_weight_destroy(w);
    return st;
}

static ftq_status test_ftq_get_rows_f32(
    const ftq_tensor * t, const int32_t * row_ids, uint32_t n_rows,
    float * dst, ptrdiff_t dst_row_stride_bytes) {
    ftq_ctx * ctx = test_ftq_cpu_ctx();
    ftq_weight_bind_desc bdesc{};
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags       = FTQ_BIND_FROM_HOST_TENSOR;
    bdesc.host_tensor = t;
    ftq_weight * w = nullptr;
    ftq_status st = ftq_weight_bind(ctx, &bdesc, &w);
    if (st != FTQ_OK) {
        return st;
    }
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows               = n_rows;
    op.row_ids              = ftq_buf_ptr(row_ids, static_cast<uint64_t>(n_rows) * sizeof(int32_t));
    op.dst                  = ftq_buf_ptr(dst, FTQ_BUF_UNSIZED);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    op.dst_dtype            = FTQ_DTYPE_F32;
    op.flags                = FTQ_GET_ROWS_DEFAULT;
    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    st = ftq_get_rows(ctx, &cmd, w, &op);
    ftq_weight_destroy(w);
    return st;
}

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

static const char * g_test_argv0 = nullptr;

static bool ftq_parse_hex_u(const char * & p, unsigned & out, int & digits_out) {
    if (!std::isxdigit((unsigned char) *p)) {
        return false;
    }
    unsigned long long val = 0;
    int digits = 0;
    while (std::isxdigit((unsigned char) *p)) {
        if (digits >= 8) {
            return false;
        }
        const unsigned char ch = (unsigned char) *p++;
        const unsigned d = (ch >= '0' && ch <= '9') ? (unsigned) (ch - '0')
                         : (ch >= 'a' && ch <= 'f') ? (unsigned) (ch - 'a' + 10)
                                                    : (unsigned) (ch - 'A' + 10);
        val = (val << 4) | d;
        ++digits;
    }
    out = (unsigned) val;
    digits_out = digits;
    return true;
}

static bool ftq_parse_pci_bus_id(const char * s, unsigned & dom, unsigned & bus, unsigned & dev) {
    if (!s || !*s) {
        return false;
    }
    const char * p = s;
    while (*p && std::isspace((unsigned char) *p)) {
        ++p;
    }
    unsigned d = 0, b = 0, v = 0;
    int d_len = 0, b_len = 0, v_len = 0;
    if (!ftq_parse_hex_u(p, d, d_len) || (d_len != 4 && d_len != 8) || *p != ':') {
        return false;
    }
    ++p;
    if (!ftq_parse_hex_u(p, b, b_len) || b_len != 2 || *p != ':') {
        return false;
    }
    ++p;
    if (!ftq_parse_hex_u(p, v, v_len) || v_len != 2 || v >= 0x20u) {
        return false;
    }
    if (*p == '.') {
        ++p;
        unsigned fn = 0;
        int f_len = 0;
        if (!ftq_parse_hex_u(p, fn, f_len) || f_len != 1 || fn >= 8u) {
            return false;
        }
    }
    while (*p && std::isspace((unsigned char) *p)) {
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    dom = d;
    bus = b;
    dev = v;
    return true;
}

static int ftq_query_cuda_sm_major(ggml_backend_dev_t dev) {
    if (!dev) {
        return -1;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    unsigned want_dom = 0, want_bus = 0, want_dev = 0;
    if (!ftq_parse_pci_bus_id(props.device_id, want_dom, want_bus, want_dev)) {
        return -1;
    }
#if !defined(_WIN32)
    FILE * fp = popen("nvidia-smi --query-gpu=pci.bus_id,compute_cap --format=csv,noheader 2>/dev/null", "r");
    if (fp) {
        char line[256];
        int found = -1;
        while (std::fgets(line, sizeof(line), fp)) {
            char * comma = std::strchr(line, ',');
            if (!comma) {
                continue;
            }
            *comma = '\0';
            unsigned dom = 0, bus = 0, d = 0;
            if (ftq_parse_pci_bus_id(line, dom, bus, d) && dom == want_dom && bus == want_bus && d == want_dev) {
                found = std::atoi(comma + 1);
                break;
            }
        }
        pclose(fp);
        if (found > 0) {
            return found;
        }
    }
#endif
    return -1;
}

#define TEST_ASSERT(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return false; } } while (0)

static void ftq_sync_format_flags(ftq_format & fmt, uint32_t flags) {
#ifdef FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3
    ftq_format_set_flags(&fmt, flags);
#else
    fmt.flags    = flags;
    fmt.lut_kind = ftq_default_lut_kind(fmt.rate_q3);
    if ((flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        fmt.lut_id      = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = 0u;
    } else {
        fmt.lut_id      = ftq_default_lut_id(fmt.lut_kind, flags, fmt.rate_q3);
        fmt.lut_version = FTQ_LUT_VER_V1;
    }
#endif
}

static std::vector<uint8_t> ftq_make_custom_e2m1_lut(uint32_t seed) {
    std::vector<uint8_t> lut(FTQ_LUT_FIB1024, 0u);
    uint32_t st = seed ^ 0xA5A5F00Du;
    for (size_t i = 0; i < lut.size(); ++i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        const uint8_t lo = (uint8_t) (st & 7u);
        const uint8_t hi = (uint8_t) ((st >> 3) & 7u);
        lut[i] = (uint8_t) (lo | (hi << 4));
    }
    return lut;
}

static uint32_t ftq_test_crc32(const uint8_t * data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return ~crc;
}

// one FTQ tensor: n_exp consecutive equal-size blobs, each one encodes a [N, K] matrix
struct ftq_case {
    std::string name;
    int64_t  K       = 0;
    int64_t  N       = 0;
    int64_t  n_exp   = 1;
    uint16_t rate_q3 = 0;
    uint32_t flags   = 0;

    size_t               blob_bytes = 0;
    std::vector<uint8_t> data;
};

static bool ftq_case_encode(ftq_case & c, ftq::ThreadPool & pool, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.quality = FTQ_QUALITY_FAST;
    eo.refine_iters = 1u;

    std::vector<float> W(c.N*c.K);
    for (int64_t e = 0; e < c.n_exp; ++e) {
        for (float & v : W) {
            v = nd(rng);
        }
        ftq::OwnedTensor enc = ftq::encode_f32(W.data(), (uint32_t) c.N, (uint32_t) c.K, c.rate_q3, c.flags, FTQ_QUALITY_FAST, &pool, &eo);
        const ftq_tensor tv = enc.view();

        uint64_t bsz = 0;
        TEST_ASSERT(ftq_blob_size(&tv, &bsz) == FTQ_OK, "ftq_blob_size");
        if (e == 0) {
            c.blob_bytes = bsz;
            c.data.assign(c.blob_bytes*c.n_exp, 0);
        }
        TEST_ASSERT(bsz == c.blob_bytes, "blob sizes differ between experts");

        uint64_t bw = 0;
        TEST_ASSERT(ftq_blob_write(&tv, c.data.data() + e*c.blob_bytes, bsz, &bw) == FTQ_OK && bw == bsz, "ftq_blob_write");
    }
    return true;
}

static bool ftq_case_fill_synthetic(
        ftq_case & c,
        uint32_t seed,
        int lut_kind_override = -1,
        int lut_id_override = -1,
        const std::vector<uint8_t> * custom_lut = nullptr) {
    uint32_t st = seed ^ 0x9e3779b9u;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return st;
    };
    for (int64_t e = 0; e < c.n_exp; ++e) {
        ftq::OwnedTensor enc;
        ftq_format_init(&enc.fmt, (uint32_t) c.N, (uint32_t) c.K, c.rate_q3);
        ftq_sync_format_flags(enc.fmt, c.flags);
        if (lut_kind_override >= 0) {
            enc.fmt.lut_kind = (uint8_t) lut_kind_override;
            if ((c.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
                enc.fmt.lut_id      = FTQ_LUT_ID_CUSTOM;
                enc.fmt.lut_version = 0u;
            } else {
                enc.fmt.lut_id = lut_id_override >= 0
                    ? (uint16_t) lut_id_override
                    : ftq_default_lut_id(enc.fmt.lut_kind, c.flags, c.rate_q3);
                enc.fmt.lut_version = FTQ_LUT_VER_V1;
            }
        }
        if (custom_lut != nullptr) {
            enc.custom_lut = *custom_lut;
        }
        enc.fmt.scale_kind = FTQ_SCALE_FP32;
        ftq_buffer_sizes sz{};
        TEST_ASSERT(ftq_encode_sizes(&enc.fmt, nullptr, &sz) == FTQ_OK, "ftq_encode_sizes");
        enc.payload.resize(sz.payload_bytes);
        enc.scales.resize(sz.scales_bytes);
        if (sz.signs_in_bytes) enc.signs_in.resize(sz.signs_in_bytes);
        if (sz.signs_out_bytes) enc.signs_out.resize(sz.signs_out_bytes);
        for (size_t i = 0; i < enc.payload.size(); ++i) enc.payload[i] = uint8_t(next_u32() & 0xFFu);
        auto * fp = reinterpret_cast<float *>(enc.scales.data());
        for (size_t i = 0; i < enc.scales.size() / sizeof(float); ++i) {
            fp[i] = 0.25f + 0.05f * float(next_u32() & 31u);
        }
        for (size_t i = 0; i < enc.signs_in.size(); ++i) enc.signs_in[i] = uint8_t(next_u32() & 0xFFu);
        for (size_t i = 0; i < enc.signs_out.size(); ++i) enc.signs_out[i] = uint8_t(next_u32() & 0xFFu);

        const ftq_tensor tv = enc.view();
        uint64_t bsz = 0;
        TEST_ASSERT(ftq_blob_size(&tv, &bsz) == FTQ_OK, "ftq_blob_size synthetic");
        if (e == 0) {
            c.blob_bytes = bsz;
            c.data.assign(c.blob_bytes * c.n_exp, 0);
        }
        TEST_ASSERT(bsz == c.blob_bytes, "synthetic blob sizes differ");
        uint64_t bw = 0;
        TEST_ASSERT(ftq_blob_write(&tv, c.data.data() + e * c.blob_bytes, bsz, &bw) == FTQ_OK && bw == bsz, "ftq_blob_write synthetic");
    }
    return true;
}

static bool ftq_case_encode_e2m1(
        ftq_case & c,
        ftq::ThreadPool & pool,
        uint32_t seed,
        uint16_t lut_id,
        const std::vector<uint8_t> * custom_lut_e0 = nullptr,
        const std::vector<uint8_t> * custom_lut_odd = nullptr,
        const std::vector<uint16_t> * row_rates = nullptr) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W((size_t) c.N * c.K);

    ftq_format fmt{};
    const uint16_t init_rq = c.rate_q3 > 0 ? c.rate_q3 : FTQ_BPW_2_500;
    ftq_format_init(&fmt, (uint32_t) c.N, (uint32_t) c.K, init_rq);
    ftq_sync_format_flags(fmt, c.flags);
    fmt.lut_kind = FTQ_LUT_E2M1_1024;
    if ((c.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        TEST_ASSERT(custom_lut_e0 != nullptr && custom_lut_e0->size() == FTQ_LUT_FIB1024, "e2m1 custom_lut size");
        fmt.lut_id      = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = 0u;
    } else {
        fmt.lut_id      = lut_id;
        fmt.lut_version = FTQ_LUT_VER_V1;
    }
    if (row_rates != nullptr) {
        fmt.rate_q3 = 0u;
    }

    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.quality      = FTQ_QUALITY_FAST;
    opts.refine_iters = 1u;
    if (row_rates != nullptr) {
        opts.row_rates_q3 = row_rates->data();
    }

    ftq_buffer_sizes sz{};
    TEST_ASSERT(ftq_encode_sizes(&fmt, row_rates ? row_rates->data() : nullptr, &sz) == FTQ_OK, "e2m1 encode_sizes");
    TEST_ASSERT(sz.lut_bytes == FTQ_LUT_FIB1024, "e2m1 lut_bytes must be 1024 (got %zu)", (size_t) sz.lut_bytes);

    for (int64_t e = 0; e < c.n_exp; ++e) {
        for (float & v : W) {
            v = nd(rng);
        }
        std::vector<uint8_t> lut_buf;
        if ((c.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
            const std::vector<uint8_t> * clut = ((e & 1) != 0 && custom_lut_odd != nullptr) ? custom_lut_odd : custom_lut_e0;
            lut_buf = *clut;
        }
        size_t ws_b = 0, ws_a = 64;
        TEST_ASSERT(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, pool.threads(), &ws_b, &ws_a) == FTQ_OK, "e2m1 ws");
        ftq::Workspace ws;
        ws.reserve(ws_b, ws_a);

        std::vector<uint8_t> payload(sz.payload_bytes), scales(sz.scales_bytes);
        std::vector<uint8_t> signs_in(sz.signs_in_bytes), signs_out(sz.signs_out_bytes);
        std::vector<ftq_row_meta> row_meta(sz.row_meta_entries);

        ftq_exec ex{};
        ex.ws        = ws.data();
        ex.ws_bytes  = ws.size();
        ex.pfor      = ftq_pool_parallel_for;
        ex.pfor_ctx  = pool.raw();
        ex.n_workers = pool.threads();

        ftq_encode_out eo{};
        eo.payload       = payload.data();
        eo.payload_cap   = payload.size();
        eo.scales        = scales.data();
        eo.scales_cap    = scales.size();
        eo.lut_out       = lut_buf.empty() ? nullptr : lut_buf.data();
        eo.lut_cap       = lut_buf.size();
        eo.signs_in      = signs_in.empty() ? nullptr : signs_in.data();
        eo.signs_in_cap  = signs_in.size();
        eo.signs_out     = signs_out.empty() ? nullptr : signs_out.data();
        eo.signs_out_cap = signs_out.size();
        eo.row_meta      = row_meta.empty() ? nullptr : row_meta.data();
        eo.row_meta_cap  = row_meta.size();

        TEST_ASSERT(ftq_encode_f32(&fmt, &opts, W.data(), (ptrdiff_t) c.K * sizeof(float), &eo, &ex) == FTQ_OK, "e2m1 encode_f32");

        ftq_tensor tv{};
        tv.fmt            = fmt;
        tv.fmt.fine_delta = eo.fitted_fine_delta;
        tv.payload        = payload.data();
        tv.payload_bytes  = eo.payload_bytes;
        tv.scales         = scales.data();
        tv.scales_bytes   = eo.scales_bytes;
        tv.lut            = lut_buf.empty() ? ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version) : lut_buf.data();
        tv.signs_in       = signs_in.empty() ? nullptr : signs_in.data();
        tv.signs_out      = signs_out.empty() ? nullptr : signs_out.data();
        tv.row_meta       = row_meta.empty() ? nullptr : row_meta.data();
        TEST_ASSERT(tv.lut != nullptr, "e2m1 lut resolve");

        uint64_t bsz = 0;
        TEST_ASSERT(ftq_blob_size(&tv, &bsz) == FTQ_OK, "e2m1 blob_size");
        if (e == 0) {
            c.blob_bytes = (size_t) bsz;
            c.data.assign(c.blob_bytes * (size_t) c.n_exp, 0u);
        }
        TEST_ASSERT((size_t) bsz == c.blob_bytes, "e2m1 expert blob_bytes mismatch");
        uint64_t bw = 0;
        uint8_t * dst_p = c.data.data() + (size_t) e * c.blob_bytes;
        TEST_ASSERT(ftq_blob_write(&tv, dst_p, bsz, &bw) == FTQ_OK && bw == bsz, "e2m1 blob_write");

        ftq_blob_layout lay{};
        TEST_ASSERT(ftq_blob_parse_header(dst_p, bsz, &lay) == FTQ_OK, "e2m1 parse_header");
        TEST_ASSERT(lay.fmt.lut_kind == FTQ_LUT_E2M1_1024, "e2m1 header lut_kind");
        const uint64_t want_lut_bytes = ((c.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) ? 1024u : 0u;
        TEST_ASSERT(lay.lut_bytes == want_lut_bytes, "e2m1 header lut_bytes=%llu", (unsigned long long) lay.lut_bytes);
    }
    return true;
}
static bool ftq_case_view(const ftq_case & c, int64_t e, ftq_tensor & t) {
    TEST_ASSERT(ftq_blob_read(c.data.data() + e*c.blob_bytes, c.blob_bytes, &t) == FTQ_OK, "ftq_blob_read");
    return true;
}

static ggml_tensor * ftq_new_tensor(ggml_context * ctx, const ftq_case & c) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_FTQ, c.K, c.N, c.n_exp);
    t->nb[0] = 1;
    t->nb[1] = 0;
    t->nb[2] = c.blob_bytes;
    t->nb[3] = c.blob_bytes*c.n_exp;
    return t;
}

static double rel_err(const float * y, const float * ref, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num += ((double) y[i] - ref[i])*((double) y[i] - ref[i]);
        den += (double) ref[i]*ref[i];
    }
    return std::sqrt(num/(den + 1e-30));
}

//
// GGUF round trip
//

static bool test_gguf_roundtrip(std::vector<ftq_case> & cases, const char * fname) {
    ggml_init_params ip = { ggml_tensor_overhead()*(cases.size() + 1), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.name", "ftq-test");

    for (ftq_case & c : cases) {
        ggml_tensor * t = ftq_new_tensor(ctx, c);
        ggml_set_name(t, c.name.c_str());
        t->data = c.data.data();
        TEST_ASSERT(ggml_nbytes(t) == c.blob_bytes*c.n_exp, "%s: ggml_nbytes", c.name.c_str());
        TEST_ASSERT(ggml_is_contiguous(t) && !ggml_is_transposed(t) && !ggml_is_permuted(t), "%s: layout predicates", c.name.c_str());
        gguf_add_tensor(gctx, t);
    }

    TEST_ASSERT(gguf_write_to_file(gctx, fname, false), "gguf_write_to_file");
    gguf_free(gctx);
    ggml_free(ctx);

    for (int no_alloc = 0; no_alloc < 2; ++no_alloc) {
        ggml_context * ctx_data = nullptr;
        gguf_init_params gp = { (bool) no_alloc, &ctx_data };
        gguf_context * g = gguf_init_from_file(fname, gp);
        TEST_ASSERT(g != nullptr, "gguf_init_from_file");

        for (const ftq_case & c : cases) {
            const int64_t id = gguf_find_tensor(g, c.name.c_str());
            TEST_ASSERT(id >= 0, "%s: not found", c.name.c_str());
            TEST_ASSERT(gguf_get_tensor_type(g, id) == GGML_TYPE_FTQ, "%s: type", c.name.c_str());
            TEST_ASSERT(gguf_get_tensor_size(g, id) == c.blob_bytes*c.n_exp, "%s: gguf_get_tensor_size", c.name.c_str());

            const ggml_tensor * t = ggml_get_tensor(ctx_data, c.name.c_str());
            TEST_ASSERT(t != nullptr, "%s: no tensor", c.name.c_str());
            TEST_ASSERT(t->ne[0] == c.K && t->ne[1] == c.N && t->ne[2] == c.n_exp && t->ne[3] == 1, "%s: ne", c.name.c_str());
            TEST_ASSERT(t->nb[0] == 1 && t->nb[1] == 0 && t->nb[2] == c.blob_bytes && t->nb[3] == c.blob_bytes*c.n_exp, "%s: nb", c.name.c_str());
            TEST_ASSERT(ggml_nbytes(t) == c.blob_bytes*c.n_exp, "%s: ggml_nbytes", c.name.c_str());
            if (!no_alloc) {
                TEST_ASSERT(memcmp(t->data, c.data.data(), c.data.size()) == 0, "%s: data mismatch", c.name.c_str());
            }
        }

        gguf_free(g);
        ggml_free(ctx_data);
    }

    // a corrupted header must be rejected
    {
        FILE * f = fopen(fname, "r+b");
        TEST_ASSERT(f != nullptr, "fopen");
        fseek(f, 0, SEEK_END);
        const long size = ftell(f);
        // the last tensor is the last blob of the file, its size is known
        const long offs = size - (long) GGML_PAD(cases.back().blob_bytes*cases.back().n_exp, GGUF_DEFAULT_ALIGNMENT);
        fseek(f, offs, SEEK_SET);
        const char bad[4] = { 'X', 'X', 'X', 'X' };
        fwrite(bad, 1, 4, f);
        fclose(f);

        ggml_context * ctx_data = nullptr;
        gguf_init_params gp = { true, &ctx_data };
        gguf_context * g = gguf_init_from_file(fname, gp);
        TEST_ASSERT(g == nullptr, "corrupted FTQ header was accepted");
    }

    printf("  [PASS] GGUF write/read of %zu FTQ tensors (ne, nb, ggml_nbytes, data, corrupt header rejected)\n", cases.size());
    return true;
}

//
// backend ops
//

struct backend_run {
    ggml_backend_t backend;
    const char *   name;
    bool           is_cpu;
    int            sm_major = 8;
};

// builds the graph with build(), the FTQ weights go to ctx_w which is allocated in a separate buffer
// with weights usage (as the model loader does), then uploads the data with init() and runs the graph n_iter times
// reupload(iter) is called before each iteration after the first one and returns all outputs of all iterations
template <typename BuildFn, typename InitFn, typename ReuploadFn>
static int run_graph(const backend_run & br, BuildFn build, InitFn init, ReuploadFn reupload, int n_iter, bool weights_usage,
        std::vector<std::vector<float>> & outs, const char * label, bool check_reuse = false) {
    ggml_init_params ip = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(ip);
    ggml_context * ctx_w = ggml_init(ip);

    std::vector<ggml_tensor *> results;
    std::vector<ggml_tensor *> nodes = build(ctx_w, ctx, results);

    for (ggml_tensor * node : nodes) {
        if (!ggml_backend_supports_op(br.backend, node)) {
            ggml_free(ctx);
            ggml_free(ctx_w);
            return 0;
        }
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * r : results) {
        ggml_build_forward_expand(gf, r);
    }

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx,   br.backend);
    if (!buf_w || !buf) {
        fprintf(stderr, "FAIL %s: buffer allocation\n", label);
        return -1;
    }
    if (weights_usage) {
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    init();

    int res = 1;

    std::vector<std::weak_ptr<ftq_weight>> bindings;
    outs.clear();
    for (int iter = 0; iter < n_iter; ++iter) {
        if (iter > 0) {
            reupload(iter);
        }
#ifdef FTQ_TEST_COUNTERS
        // Rebuild long-running graphs midway without replacing their weight buffers.
        if (n_iter >= 100 && iter == n_iter / 2) {
            ggml_graph_clear(gf);
            for (auto * r : results) { ggml_build_forward_expand(gf, r); }
        }
        const ftq_test_snapshot work;
#endif
        if (ggml_backend_graph_compute(br.backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL %s: graph compute\n", label);
            res = -1;
            break;
        }
#ifdef FTQ_TEST_COUNTERS
        if (check_reuse && iter == 0 && !work.delta(FTQ_TEST_BIND) && !work.delta(FTQ_TEST_TABLE)) {
            fprintf(stderr, "FAIL %s: no cold weight or table creation observed\n", label);
            res = -1;
            break;
        }
        if (check_reuse && iter > 0 && !work.steady(label)) {
            res = -1;
            break;
        }
#endif
        if (check_reuse && br.is_cpu) {
            auto cache = ggml_ftq_cpu_cache_for(buf_w);
            if (!cache || cache->entries.empty()) {
                fprintf(stderr, "FAIL %s: no CPU weight bindings\n", label);
                res = -1;
                break;
            }
            if (iter == 0) {
                for (const auto & item : cache->entries) {
                    bindings.emplace_back(item.second.weight);
                }
            } else if (bindings.size() != cache->entries.size() ||
                       std::any_of(bindings.begin(), bindings.end(), [](const auto & w) { return w.expired(); })) {
                fprintf(stderr, "FAIL %s: bindings changed on repeated evaluation\n", label);
                res = -1;
                break;
            }
        }
        for (ggml_tensor * r : results) {
            std::vector<float> v(ggml_nelements(r));
            ggml_backend_tensor_get(r, v.data(), 0, ggml_nbytes(r));
            outs.push_back(std::move(v));
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    for (const auto & w : bindings) {
        if (!w.expired()) {
            fprintf(stderr, "FAIL %s: binding outlived its buffer\n", label);
            res = -1;
            break;
        }
    }
    ggml_free(ctx);
    ggml_free(ctx_w);
    return res;
}

static void no_reupload(int) {}

static void fill_rand(std::vector<float> & v, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & x : v) {
        x = nd(rng);
    }
}

static bool check_outputs_quiet(const std::vector<std::vector<float>> & outs, const std::vector<float> & ref, double tol, double & err_max) {
    err_max = 0.0;
    for (const auto & o : outs) {
        if (o.size() != ref.size()) {
            return false;
        }
        const double err = rel_err(o.data(), ref.data(), ref.size());
        err_max = std::max(err_max, err);
        if (!std::isfinite(err) || err >= tol) {
            return false;
        }
    }
    return true;
}

static bool check_outputs(const std::vector<std::vector<float>> & outs, const std::vector<float> & ref, double tol, const char * label, double & err_max) {
    err_max = 0.0;
    for (const auto & o : outs) {
        TEST_ASSERT(o.size() == ref.size(), "%s: output size", label);
        const double err = rel_err(o.data(), ref.data(), ref.size());
        err_max = std::max(err_max, err);
        TEST_ASSERT(std::isfinite(err) && err < tol, "%s: rel_err = %.3e >= %.1e", label, err, tol);
    }
    return true;
}

static bool ftq_env_w8a8() {
    const char * v = std::getenv("GGML_CUDA_FTQ_W8A8");
    if (v == nullptr || *v == '\0') {
        return true;
    }
    std::string s(v);
    for (char & ch : s) {
        ch = (char) std::tolower((unsigned char) ch);
    }
    return !(s == "0" || s == "false" || s == "off" || s == "no");
}

static bool ftq_env_metal_w8a8() {
    const char * v = std::getenv("GGML_METAL_FTQ_W8A8");
    if (v == nullptr || *v == '\0') {
        return false;
    }
    std::string s(v);
    for (char & ch : s) {
        ch = (char) std::tolower((unsigned char) ch);
    }
    return (s == "1" || s == "true" || s == "on" || s == "yes");
}

static bool ftq_is_metal(const backend_run & br) {
    return !br.is_cpu && std::strncmp(br.name, "MTL", 3) == 0;
}

static double ftq_gpu_dense_tol(const backend_run & br, int64_t batch) {
    if (br.is_cpu) {
        return 1e-5;
    }
    if (ftq_is_metal(br)) {
        return (batch >= 16 && ftq_env_metal_w8a8()) ? 1.5e-2 : 3e-3;
    }
    return (batch >= 32 && ftq_env_w8a8()) ? 1.5e-2 : 3e-3;
}

static double ftq_gpu_moe_tol(const backend_run & br, int64_t n_tokens, int64_t top_k) {
    if (br.is_cpu) {
        return 1e-5;
    }
    if (ftq_is_metal(br)) {
        return ((n_tokens * top_k) >= 16 && ftq_env_metal_w8a8()) ? 1.5e-2 : 3e-3;
    }
    return (n_tokens >= 32 && ftq_env_w8a8()) ? 1.5e-2 : 3e-3;
}

static bool test_ftq_packed_glu_prefill_contract(const backend_run & br, const ftq_case & c, bool w8a8_hw_ok) {
    if (!std::strstr(br.name, "CUDA")) {
        return true;
    }
    const int64_t n_tokens = 40;
    const int64_t top_k    = 8;
    const int64_t out_rows = c.N / 2;
    TEST_ASSERT((c.N % 32) == 0 && c.n_exp >= top_k && (n_tokens * top_k) >= 4 * c.n_exp,
                "packed GLU prefill contract case shape/experts invalid");

    std::mt19937 rng(4343);
    std::vector<float> x(c.K * n_tokens), x_q8(c.K * n_tokens);
    fill_rand(x, rng);
    for (int64_t t = 0; t < n_tokens; ++t) {
        x[t * c.K + (t * 17 + 5) % c.K] = 25.0f;
        float amax = 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            amax = std::max(amax, std::fabs(x[t * c.K + k]));
        }
        const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_s = scale > 0.0f ? (127.0f / amax) : 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            const float q = std::max(-127.0f, std::min(127.0f, std::nearbyintf(x[t * c.K + k] * inv_s)));
            x_q8[t * c.K + k] = q * scale;
        }
    }

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> perm(c.n_exp);
        for (int64_t e = 0; e < c.n_exp; ++e) {
            perm[e] = (int32_t) e;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) {
            ids[t * top_k + s] = perm[s];
        }
    }

    auto compute_ref = [&](const std::vector<float> & in_x, std::vector<float> & out) {
        out.assign(out_rows * top_k * n_tokens, 0.0f);
        std::vector<float> tmp_row(c.N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                if (!ftq_case_view(c, ids[t * top_k + s], ft)) {
                    return false;
                }
                TEST_ASSERT(test_ftq_gemv_f32(&ft, in_x.data() + t * c.K, tmp_row.data()) == FTQ_OK, "ref gemv");
                float * dst_p = out.data() + (t * top_k + s) * out_rows;
                for (int64_t r = 0; r < out_rows; ++r) {
                    const float g = tmp_row[r];
                    const float u = tmp_row[out_rows + r];
                    dst_p[r] = (g / (1.0f + std::exp(-g))) * u;
                }
            }
        }
        return true;
    };
    std::vector<float> ref_f32, ref_w8a8;
    if (!compute_ref(x, ref_f32) || !compute_ref(x_q8, ref_w8a8)) {
        return false;
    }
    const double q8_vs_f32 = rel_err(ref_w8a8.data(), ref_f32.data(), ref_f32.size());
    TEST_ASSERT(q8_vs_f32 > 5e-3, "%s packed GLU contract: outlier gap %.3e <= 5e-3", br.name, q8_vs_f32);

    const bool w8a8_env = ftq_env_w8a8();
    const char * disable_fusion_env = std::getenv("GGML_CUDA_DISABLE_FUSION");
    const bool fusion_disabled = disable_fusion_env && std::atoi(disable_fusion_env) != 0;
    auto run_case = [&](bool explicit_f16, bool expect_prefill_fusible, bool fallback_direct_w8a8) -> bool {
        const bool expect_w8a8  = w8a8_hw_ok && w8a8_env && !explicit_f16;
        const bool expect_fused = expect_prefill_fusible && expect_w8a8 && !fusion_disabled;
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);

        ggml_tensor * tw   = ftq_new_tensor(ctx_w, c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        TEST_ASSERT(buf_w != nullptr, "packed contract buf_w");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        if (explicit_f16) {
            TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F16, 1), "packed contract prec_set_src F16");
        }
        ggml_tensor * glu  = ggml_swiglu(ctx, mm);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        TEST_ASSERT(buf != nullptr, "packed contract buf");

        ggml_backend_tensor_set(tx,   x.data(),   0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        const size_t mm_elems = (size_t) ggml_nelements(mm);
        const std::vector<float> sentinel(mm_elems, 12345.0f);
        ggml_backend_tensor_set(mm, sentinel.data(), 0, sentinel.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "packed contract compute");

        std::vector<float> mm_out(mm_elems), glu_out((size_t) ggml_nelements(glu));
        ggml_backend_tensor_get(mm,  mm_out.data(),  0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, glu_out.data(), 0, glu_out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);

        bool mm_untouched = true;
        for (float v : mm_out) {
            if (v != 12345.0f) {
                mm_untouched = false;
                break;
            }
        }
        TEST_ASSERT(mm_untouched == expect_fused,
                    "%s packed GLU prefill (f16=%d, w8a8=%d): expected fused=%d, got mm_untouched=%d",
                    br.name, (int) explicit_f16, (int) w8a8_env, (int) expect_fused, (int) mm_untouched);

        const bool use_q8_ref = (expect_prefill_fusible || fallback_direct_w8a8) && expect_w8a8;
        const std::vector<float> & expected = use_q8_ref ? ref_w8a8 : ref_f32;
        const double tol = use_q8_ref ? 2e-3 : (expect_w8a8 ? 1e-2 : 3e-3);
        const double e = rel_err(glu_out.data(), expected.data(), expected.size());
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s packed GLU prefill contract (f16=%d): rel_err=%.3e >= %.1e",
                    br.name, (int) explicit_f16, e, tol);
        printf("  [PASS] %-8s PACKED_GLU prefill contract (case=%s f16=%d w8a8=%d expect_w8=%d fused=%d) rel_err=%.3e\n",
               br.name, c.name.c_str(), (int) explicit_f16, (int) (w8a8_hw_ok && w8a8_env), (int) expect_w8a8, (int) mm_untouched, e);
        return true;
    };

    const bool has_rot_in  = (c.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool has_rot_out = (c.flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    const bool is_norot    = !has_rot_in && !has_rot_out;
    const bool fallback_direct_w8a8 = !is_norot && !has_rot_in;
    if (!run_case(false, is_norot, fallback_direct_w8a8) || !run_case(true, is_norot, fallback_direct_w8a8)) {
        return false;
    }

    if (c.name == "moe128x256x10_3bpw_norot") {
        auto compute_oai0_ref = [&](const std::vector<float> & in_x, std::vector<float> & out) {
            out.assign(out_rows * top_k * n_tokens, 0.0f);
            std::vector<float> tmp_row(c.N);
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t s = 0; s < top_k; ++s) {
                    ftq_tensor ft{};
                    if (!ftq_case_view(c, ids[t * top_k + s], ft)) {
                        return false;
                    }
                    TEST_ASSERT(test_ftq_gemv_f32(&ft, in_x.data() + t * c.K, tmp_row.data()) == FTQ_OK, "oai0 ref gemv");
                    float * dst_p = out.data() + (t * top_k + s) * out_rows;
                    for (int64_t r = 0; r < out_rows; ++r) {
                        const float g = std::min(tmp_row[r], 7.0f);
                        const float u = std::max(std::min(tmp_row[out_rows + r], 7.0f), -7.0f);
                        dst_p[r] = 0.5f * g * (1.0f + u);
                    }
                }
            }
            return true;
        };
        std::vector<float> ref_oai0_f32, ref_oai0_w8a8;
        if (!compute_oai0_ref(x, ref_oai0_f32) || !compute_oai0_ref(x_q8, ref_oai0_w8a8)) {
            return false;
        }
        for (int zmode = 0; zmode < 2; ++zmode) {
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);

            ggml_tensor * tw   = ftq_new_tensor(ctx_w, c);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            TEST_ASSERT(buf_w != nullptr, "zero-param GLU buf_w");
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

            ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
            ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
            ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
            ggml_tensor * glu  = (zmode == 0)
                                 ? ggml_swiglu_clamp(ctx, mm, nullptr, 0.0f)
                                 : ggml_swiglu_oai(ctx, mm, nullptr, 0.0f, 7.0f);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            TEST_ASSERT(buf != nullptr, "zero-param GLU buf");

            ggml_backend_tensor_set(tx,   x.data(),   0, x.size() * sizeof(float));
            ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
            const size_t mm_elems = (size_t) ggml_nelements(mm);
            const std::vector<float> sentinel(mm_elems, 12345.0f);
            ggml_backend_tensor_set(mm, sentinel.data(), 0, sentinel.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, glu);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "zero-param GLU compute");

            std::vector<float> mm_out(mm_elems), glu_out((size_t) ggml_nelements(glu));
            ggml_backend_tensor_get(mm,  mm_out.data(),  0, mm_out.size() * sizeof(float));
            ggml_backend_tensor_get(glu, glu_out.data(), 0, glu_out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);

            bool mm_untouched = true;
            for (float v : mm_out) {
                if (v != 12345.0f) {
                    mm_untouched = false;
                    break;
                }
            }
            TEST_ASSERT(!mm_untouched, "%s zero-param GLU (mode=%d) unexpectedly fused", br.name, zmode);
            if (zmode == 0) {
                for (float v : glu_out) {
                    TEST_ASSERT(std::isfinite(v) && std::fabs(v) == 0.0f, "%s swiglu_clamp(0) expected exact 0, got %g", br.name, v);
                }
                printf("  [PASS] %-8s PACKED_GLU zero-param guard (swiglu_clamp limit=0 unfused, exact 0)\n", br.name);
            } else {
                const bool use_q8 = w8a8_hw_ok && w8a8_env;
                const std::vector<float> & exp_oai0 = use_q8 ? ref_oai0_w8a8 : ref_oai0_f32;
                const double e = rel_err(glu_out.data(), exp_oai0.data(), exp_oai0.size());
                TEST_ASSERT(std::isfinite(e) && e < 2e-3, "%s swiglu_oai(0,7) rel_err=%.3e", br.name, e);
                printf("  [PASS] %-8s PACKED_GLU zero-param guard (swiglu_oai alpha=0,limit=7 unfused) rel_err=%.3e\n",
                       br.name, e);
            }
        }
    }
    return true;
}

static bool test_gpu_f32_prec_contract(const backend_run & br, const ftq_case & c) {
    if (br.is_cpu) {
        return true;
    }

    // 1) Explicit BF16 precision rank must stay rejected by CUDA/Vulkan FTQ backends.
    if (std::strncmp(br.name, "MTL", 3) != 0) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx   = ggml_init(ip);
        ggml_context * ctx_w = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, 40);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_BF16, 1), "%s BF16: ggml_prec_set_src failed", br.name);
        TEST_ASSERT(!ggml_backend_supports_op(br.backend, mm), "%s BF16: expected supports_op=false", br.name);
        ggml_free(ctx);
        ggml_free(ctx_w);
    }

    // 2) Explicit GGML_PREC_F32 (both prec_src1 and mul_mat_set_prec) must be accepted and match FP32 ref even with outliers.
    ftq_tensor t;
    if (!ftq_case_view(c, 0, t)) {
        return false;
    }
    for (int64_t B : { 1, 40, 160 }) {
        std::mt19937 rng(9100 + (uint32_t) B);
        std::vector<float> x(c.K * B);
        fill_rand(x, rng);
        for (int64_t b = 0; b < B; ++b) {
            x[b * c.K + (b * 19 + 7) % c.K] = 25.0f;
        }
        std::vector<float> ref_f32(c.N * B);
        for (int64_t b = 0; b < B; ++b) {
            TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + b * c.K, ref_f32.data() + b * c.N) == FTQ_OK, "ref f32 gemv");
        }
        for (int mode = 0; mode < 2; ++mode) {
            char label[256];
            snprintf(label, sizeof(label), "%-8s PREC_F32(%s) %-18s B=%" PRId64,
                     br.name, mode == 0 ? "src1" : "acc ", c.name.c_str(), B);
            ggml_tensor * tw = nullptr;
            ggml_tensor * tx = nullptr;
            auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
                tw = ftq_new_tensor(ctx_w, c);
                tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, B);
                ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
                if (mode == 0) {
                    const bool set_ok = ggml_prec_set_src(mm, GGML_PREC_F32, 1);
                    GGML_ASSERT(set_ok);
                } else {
                    const bool set_ok = ggml_prec_set_acc(mm, GGML_PREC_F32);
                    GGML_ASSERT(set_ok);
                }
                results.push_back(mm);
                results.push_back(ggml_scale(ctx, mm, 1.0f));
                return std::vector<ggml_tensor *>{ mm };
            };
            auto init = [&]() {
                ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
                ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            };
            std::vector<std::vector<float>> outs;
            const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
            TEST_ASSERT(res > 0, "%s: run failed or skipped (res=%d)", label, res);
            double err = 0.0;
            if (!check_outputs(outs, ref_f32, 1e-4, label, err)) {
                return false;
            }
            printf("  [PASS] %s rel_err=%.3e\n", label, err);
        }
    }

    // 3) EXT_UP_GLU pre_mm with explicit GGML_PREC_F32 on src1 at B=160 must stay accurate.
    if (std::strstr(br.name, "CUDA") != nullptr) {
        const int64_t K = c.K, N = c.N, B = 160;
        std::mt19937 rng(9301);
        std::vector<float> x(K * B);
        fill_rand(x, rng);
        for (int64_t b = 0; b < B; ++b) {
            x[b * K + (b * 17 + 5) % K] = 25.0f;
        }
        std::vector<float> ref_pre(N * B), gate_ref_out(N * B), ref_glu(N * B);
        for (int64_t b = 0; b < B; ++b) {
            TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + b * K, ref_pre.data() + b * N) == FTQ_OK, "ref pre gemv");
        }
        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32(ext_up pre_mm) %-14s B=%" PRId64, br.name, c.name.c_str(), B);
        ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx_g = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        // Match default-precision gate on this backend (CUDA may use W8A8 at B=160).
        ggml_tensor * tx_g      = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, B);
        ggml_tensor * gate_only = ggml_mul_mat(ctx_g, tw, tx_g);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, br.backend);
        ggml_backend_tensor_set(tx_g, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf_g = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf_g, gate_only);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf_g) == GGML_STATUS_SUCCESS, "%s: gate ref compute failed", label);
        ggml_backend_tensor_get(gate_only, gate_ref_out.data(), 0, gate_ref_out.size() * sizeof(float));
        ggml_backend_buffer_free(buf_g);
        ggml_free(ctx_g);
        for (size_t i = 0; i < ref_glu.size(); ++i) {
            ref_glu[i] = (gate_ref_out[i] / (1.0f + std::exp(-gate_ref_out[i]))) * ref_pre[i];
        }
        ggml_tensor * tx     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
        ggml_tensor * gate   = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * pre_mm = ggml_mul_mat(ctx, tw, tx);
        ggml_set_output(pre_mm);
        const bool set_ok = ggml_prec_set_src(pre_mm, GGML_PREC_F32, 1);
        GGML_ASSERT(set_ok);
        ggml_tensor * vw   = ggml_view_2d(ctx, pre_mm, N, B, pre_mm->nb[1], 0);
        ggml_tensor * c_up = ggml_cont(ctx, vw);
        ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, c_up);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        // Verify exact CUDA Pattern 3d node order: gate, pre_mm, VIEW, CONT, GLU.
        int n_found = ggml_graph_n_nodes(gf);
        bool order_ok = false;
        for (int ni = 0; ni + 4 < n_found; ++ni) {
            if (ggml_graph_node(gf, ni) == gate &&
                ggml_graph_node(gf, ni + 1) == pre_mm &&
                ggml_graph_node(gf, ni + 2) == vw &&
                ggml_graph_node(gf, ni + 3) == c_up &&
                ggml_graph_node(gf, ni + 4) == glu) {
                order_ok = true;
                break;
            }
        }
        TEST_ASSERT(order_ok, "%s: expected Pattern 3d order (gate, pre_mm, VIEW, CONT, GLU)", label);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s: compute failed", label);
        std::vector<float> pre_out(ref_pre.size()), glu_out(ref_glu.size());
        ggml_backend_tensor_get(pre_mm, pre_out.data(), 0, pre_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, glu_out.data(), 0, glu_out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        double e_pre = rel_err(pre_out.data(), ref_pre.data(), ref_pre.size());
        double e_glu = rel_err(glu_out.data(), ref_glu.data(), ref_glu.size());
        TEST_ASSERT(std::isfinite(e_pre) && e_pre < 1e-4, "%s: pre_mm rel_err=%.3e", label, e_pre);
        TEST_ASSERT(std::isfinite(e_glu) && e_glu < 1e-3, "%s: glu rel_err=%.3e", label, e_glu);
        printf("  [PASS] %s pre_mm_rel_err=%.3e glu_rel_err=%.3e\n", label, e_pre, e_glu);
    }
    return true;
}

static bool test_mul_mat_prec_contract(const backend_run & br, const ftq_case & c, bool * out_w8a8_hw_ok) {
    const bool is_cuda = std::strstr(br.name, "CUDA") != nullptr;
    if (!is_cuda) {
        return true;
    }

    const int64_t B = 40;
    const int64_t ne12 = 1;

    // 1) Explicit BF16 precision rank must be rejected by FTQ CUDA supports_op; F32 must be accepted
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx   = ggml_init(ip);
        ggml_context * ctx_w = ggml_init(ip);

        ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
        ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, B, ne12);
        ggml_tensor * mm_bf16 = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_src(mm_bf16, GGML_PREC_BF16, 1), "%s BF16: ggml_prec_set_src failed", br.name);
        TEST_ASSERT(!ggml_backend_supports_op(br.backend, mm_bf16), "%s BF16: expected supports_op=false", br.name);

        ggml_tensor * mm_f32 = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_src(mm_f32, GGML_PREC_F32, 1), "%s F32: ggml_prec_set_src failed", br.name);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm_f32), "%s F32: expected supports_op=true", br.name);

        ggml_free(ctx);
        ggml_free(ctx_w);
    }

    // 2) Outlier-containing activations separate FP16 path (<3e-3 vs F32 ref) from W8A8 path (<1.5e-3 vs Q8 ref)
    std::mt19937 rng(4242);
    std::vector<float> x(c.K * B);
    fill_rand(x, rng);
    for (int64_t b = 0; b < B; ++b) {
        x[b * c.K + (b * 19 + 7) % c.K] = 25.0f;
    }

    std::vector<float> x_q8(c.K * B);
    for (int64_t b = 0; b < B; ++b) {
        float amax = 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            const float v = x[b * c.K + k];
            x_q8[b * c.K + k] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_s = scale > 0.0f ? (127.0f / amax) : 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            const float q = std::max(-127.0f, std::min(127.0f, std::nearbyintf(x_q8[b * c.K + k] * inv_s)));
            x_q8[b * c.K + k] = q * scale;
        }
    }

    ftq_tensor t;
    if (!ftq_case_view(c, 0, t)) {
        return false;
    }
    std::vector<float> ref_f32(c.N * B);
    std::vector<float> ref_w8a8(c.N * B);
    for (int64_t b = 0; b < B; ++b) {
        TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + b * c.K, ref_f32.data() + b * c.N) == FTQ_OK, "ref f32 gemv");
        TEST_ASSERT(test_ftq_gemv_f32(&t, x_q8.data() + b * c.K, ref_w8a8.data() + b * c.N) == FTQ_OK, "ref w8a8 gemv");
    }
    const double q8_vs_f32 = rel_err(ref_w8a8.data(), ref_f32.data(), ref_f32.size());
    TEST_ASSERT(q8_vs_f32 > 5e-3, "%s prec contract: outlier gap %.3e <= 5e-3", br.name, q8_vs_f32);

    auto run_prec = [&](enum ggml_prec prec, const std::vector<float> & expected, double tol, const char * prec_name) -> bool {
        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_%-4s  %-22s B=%" PRId64, br.name, prec_name, c.name.c_str(), B);

        ggml_tensor * tw = nullptr;
        ggml_tensor * tx = nullptr;

        auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
            tw = ftq_new_tensor(ctx_w, c);
            tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, B, ne12);
            ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
            ggml_prec_set_src(mm, prec, 1);
            results.push_back(mm);
            results.push_back(ggml_scale(ctx, mm, 1.0f));
            return std::vector<ggml_tensor *>{ mm };
        };
        auto init = [&]() {
            ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        };

        std::vector<std::vector<float>> outs;
        const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
        TEST_ASSERT(res > 0, "%s: run failed or skipped (res=%d)", label, res);

        double err = 0.0;
        if (!check_outputs(outs, expected, tol, label, err)) {
            return false;
        }
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
        return true;
    };

    const bool w8a8_env = ftq_env_w8a8();
    const bool hw_known = (br.sm_major > 0);
    bool w8a8_hw_ok = !hw_known || (br.sm_major >= 8);

    if (!run_prec(GGML_PREC_F16, ref_f32, 3e-3, "F16")) {
        return false;
    }
    if (hw_known || !w8a8_env) {
        const bool expect_w8a8 = w8a8_env && w8a8_hw_ok;
        if (!run_prec(GGML_PREC_Q8, expect_w8a8 ? ref_w8a8 : ref_f32, expect_w8a8 ? 1.5e-3 : 3e-3, "Q8")) {
            return false;
        }
        if (!run_prec(GGML_PREC_Q4, expect_w8a8 ? ref_w8a8 : ref_f32, expect_w8a8 ? 1.5e-3 : 3e-3, "Q4")) {
            return false;
        }
    } else {
        auto run_prec_unknown = [&](enum ggml_prec prec, const char * prec_name, bool * out_is_w8a8) -> bool {
            char label[256];
            snprintf(label, sizeof(label), "%-8s PREC_%-4s  %-22s B=%" PRId64, br.name, prec_name, c.name.c_str(), B);
            ggml_tensor * tw = nullptr, * tx = nullptr;
            auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
                tw = ftq_new_tensor(ctx_w, c);
                tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, B, ne12);
                ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
                ggml_prec_set_src(mm, prec, 1);
                results.push_back(mm);
                results.push_back(ggml_scale(ctx, mm, 1.0f));
                return std::vector<ggml_tensor *>{ mm };
            };
            auto init = [&]() {
                ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
                ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            };
            std::vector<std::vector<float>> outs;
            const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
            TEST_ASSERT(res > 0, "%s: run failed or skipped (res=%d)", label, res);
            double e_q8 = 0.0, e_f32 = 0.0;
            const bool ok_q8  = check_outputs_quiet(outs, ref_w8a8, 1.5e-3, e_q8);
            const bool ok_f32 = check_outputs_quiet(outs, ref_f32,  3e-3,   e_f32);
            TEST_ASSERT(ok_q8 || ok_f32, "%s unknown SM: e_q8=%.3e e_f32=%.3e", label, e_q8, e_f32);
            *out_is_w8a8 = ok_q8;
            printf("  [PASS] %s (unknown SM, w8a8=%d) rel_err=%.3e\n", label, (int) ok_q8, std::min(e_q8, e_f32));
            return true;
        };
        bool q8_used_w8a8 = false, q4_used_w8a8 = false;
        if (!run_prec_unknown(GGML_PREC_Q8, "Q8", &q8_used_w8a8) ||
            !run_prec_unknown(GGML_PREC_Q4, "Q4", &q4_used_w8a8)) {
            return false;
        }
        TEST_ASSERT(q8_used_w8a8 == q4_used_w8a8, "%s unknown SM Q8/Q4 mismatch: q8=%d q4=%d",
                    br.name, (int) q8_used_w8a8, (int) q4_used_w8a8);
        w8a8_hw_ok = q8_used_w8a8;
    }
    if (out_w8a8_hw_ok) {
        *out_w8a8_hw_ok = w8a8_hw_ok;
    }
    printf("  [PASS] %-8s PREC_BF16 rejected, PREC_F32 accepted; w8a8_env=%d w8a8_hw_ok=%d outlier gap=%.3e\n",
           br.name, (int) w8a8_env, (int) w8a8_hw_ok, q8_vs_f32);
    return true;
}

static bool ftq_ref_gemv_mat(const ftq_tensor & t, const float * x, float * y, std::vector<float> & w_scratch) {
    if ((t.fmt.flags & FTQ_FLAG_ROW_TILE) == 0u) {
        TEST_ASSERT(test_ftq_gemv_f32(&t, x, y) == FTQ_OK, "ref gemv");
        return true;
    }
    const size_t need = (size_t) t.fmt.rows * (size_t) t.fmt.cols;
    if (w_scratch.size() != need) {
        w_scratch.resize(need);
        TEST_ASSERT(test_ftq_decode_f32(&t, w_scratch.data(), (ptrdiff_t) t.fmt.cols * sizeof(float)) == FTQ_OK, "ref decode row_tile");
    }
    for (uint32_t r = 0; r < t.fmt.rows; ++r) {
        double acc = 0.0;
        const float * wr = w_scratch.data() + (size_t) r * t.fmt.cols;
        for (uint32_t k = 0; k < t.fmt.cols; ++k) {
            acc += (double) wr[k] * (double) x[k];
        }
        y[r] = (float) acc;
    }
    return true;
}

static bool test_gpu_f32_rowtile_prec_contract(const backend_run & br) {
    if (br.is_cpu) {
        return true;
    }
    const int64_t K = 256, N = 256;
    auto check_dense = [&](int64_t n_exp, int64_t ne12, int64_t B, uint32_t seed, const char * tag) -> bool {
        ftq_case rc;
        rc.name    = tag;
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = n_exp;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, seed), "%s fixture", tag);

        std::mt19937 rng(seed + 101u);
        std::vector<float> x((size_t) K * B * ne12);
        fill_rand(x, rng);

        std::vector<float> ref((size_t) N * B * ne12);
        std::vector<float> w_scratch;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            ftq_tensor t{};
            TEST_ASSERT(ftq_case_view(rc, i12 % n_exp, t), "%s view", tag);
            w_scratch.clear();
            for (int64_t b = 0; b < B; ++b) {
                TEST_ASSERT(ftq_ref_gemv_mat(t, x.data() + ((size_t) i12 * B + b) * K,
                                             ref.data() + ((size_t) i12 * B + b) * N, w_scratch),
                            "%s ref", tag);
            }
        }

        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32(%s) ne12=%" PRId64 " B=%" PRId64, br.name, tag, ne12, B);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, B, ne12);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
        return true;
    };

    if (!check_dense(1, 1, 8, 9401u, "rowtile_dense")) {
        return false;
    }
    if (!check_dense(2, 2, 8, 9402u, "rowtile_bcast")) {
        return false;
    }

    // Case C: MUL_MAT_ID ROW_TILE with n_tokens=16 (> MMVF_MAX_BATCH_SIZE=8) and strict GGML_PREC_F32.
    {
        const int64_t n_exp = 4, top_k = 2, n_tokens = 16;
        ftq_case rc;
        rc.name    = "rowtile_mmid";
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = n_exp;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9403u), "rowtile_mmid fixture");

        std::mt19937 rng(9404u);
        std::vector<float> x((size_t) K * n_tokens);
        fill_rand(x, rng);
        std::vector<int32_t> ids((size_t) top_k * n_tokens);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                ids[(size_t) tok * top_k + k] = (int32_t) ((tok + k) % n_exp);
            }
        }
        std::vector<float> ref((size_t) N * top_k * n_tokens);
        std::vector<std::vector<float>> w_cache((size_t) n_exp);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                const int32_t e = ids[(size_t) tok * top_k + k];
                ftq_tensor t{};
                TEST_ASSERT(ftq_case_view(rc, e, t), "rowtile_mmid view");
                TEST_ASSERT(ftq_ref_gemv_mat(t, x.data() + (size_t) tok * K,
                                             ref.data() + ((size_t) tok * top_k + k) * N, w_cache[(size_t) e]),
                            "rowtile_mmid ref");
            }
        }

        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32(rowtile_mmid) tokens=%" PRId64 " top_k=%" PRId64, br.name, n_tokens, top_k);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw   = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tokens);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // H1 regression: DUAL_GLU mixed precision (gate=F16, up=DEFAULT) at B=16.
    if (std::strncmp(br.name, "Vulkan", 6) == 0) {
        const int64_t B = 16;
        ftq_case rc;
        rc.name    = "dual_glu_mixprec";
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = 1;
        rc.rate_q3 = FTQ_BPW_3_000;
        rc.flags   = FTQ_FLAG_ROT_IN_128;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9405u), "dual_glu_mixprec fixture");

        std::mt19937 rng(9406u);
        std::vector<float> x((size_t) K * B);
        fill_rand(x, rng);
        for (int64_t b = 0; b < B; ++b) {
            x[(size_t) b * K + (size_t) ((b * 13 + 7) % K)] = 20.0f;
        }
        ftq_tensor t{};
        TEST_ASSERT(ftq_case_view(rc, 0, t), "dual_glu_mixprec view");
        std::vector<float> ref_u((size_t) N * B), ref_g((size_t) N * B), ref((size_t) N * B);
        for (int64_t b = 0; b < B; ++b) {
            TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + (size_t) b * K, ref_u.data() + (size_t) b * N) == FTQ_OK, "ref up");
            TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + (size_t) b * K, ref_g.data() + (size_t) b * N) == FTQ_OK, "ref gate");
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            ref[i] = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
        }

        char label[256];
        snprintf(label, sizeof(label), "%-8s DUAL_GLU(gate=F16,up=DEF) B=%" PRId64, br.name, B);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw   = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
        ggml_tensor * gate = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_src(gate, GGML_PREC_F16, 1), "%s prec_set_src gate", label);
        ggml_tensor * up   = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 2e-3, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // B8/H6 regression: padded-stride src1 ROW_TILE MUL_MAT_ID with strict GGML_PREC_F32.
    const bool is_cuda = std::strstr(br.name, "CUDA") != nullptr;
    for (int pad_mode = 0; pad_mode < (is_cuda ? 4 : 2); ++pad_mode) {
        const int64_t n_exp = 4, top_k = 2, n_tokens = 16;
        const size_t row_bytes = (size_t) K * sizeof(float);
        const size_t nb11 = (pad_mode == 2) ? 12u : (pad_mode == 3) ? 0u : row_bytes;
        const size_t nb12 = (pad_mode == 0) ? (2u * row_bytes) : (row_bytes + 16u);
        const char * tag  = (pad_mode == 0) ? "rowtile_mmid_pad" :
                            (pad_mode == 1) ? "rowtile_mmid_pad16" :
                            (pad_mode == 2) ? "rowtile_mmid_nb11_12" : "rowtile_mmid_nb11_0";
        ftq_case rc;
        rc.name    = tag;
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = n_exp;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9501u + (uint32_t) pad_mode), "%s fixture", tag);

        std::mt19937 rng(9510u + (uint32_t) pad_mode);
        const size_t x_stride_f = nb12 / sizeof(float);
        std::vector<float> x_raw((size_t) n_tokens * x_stride_f, -77.0f);
        std::vector<float> x_tok((size_t) K);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            fill_rand(x_tok, rng);
            std::memcpy(x_raw.data() + (size_t) tok * x_stride_f, x_tok.data(), row_bytes);
        }
        std::vector<int32_t> ids((size_t) top_k * n_tokens);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                ids[(size_t) tok * top_k + k] = (int32_t) ((tok + k) % n_exp);
            }
        }
        std::vector<float> ref((size_t) N * top_k * n_tokens);
        std::vector<std::vector<float>> w_cache((size_t) n_exp);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                const int32_t e = ids[(size_t) tok * top_k + k];
                ftq_tensor t{};
                TEST_ASSERT(ftq_case_view(rc, e, t), "%s view", tag);
                TEST_ASSERT(ftq_ref_gemv_mat(t, x_raw.data() + (size_t) tok * x_stride_f,
                                             ref.data() + ((size_t) tok * top_k + k) * N, w_cache[(size_t) e]),
                            "%s ref", tag);
            }
        }

        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32(%s) nb12=%zu", br.name, tag, nb12);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw   = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
        ggml_tensor * tx      = ggml_view_3d(ctx, tx_base, K, 1, n_tokens, nb11, nb12, 0);
        ggml_tensor * tids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm      = ggml_mul_mat_id(ctx, tw, tx, tids);
        TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // H4 regression: accumulator-only GGML_PREC_F32 on large-batch ROW_TILE dense and MMID.
    for (int64_t B : { (int64_t) 40, (int64_t) 160 }) {
        ftq_case rc;
        rc.name    = "rowtile_acc_dense";
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = 1;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9520u + (uint32_t) B), "rowtile_acc_dense fixture");
        std::mt19937 rng(9530u + (uint32_t) B);
        std::vector<float> x((size_t) K * B);
        fill_rand(x, rng);
        std::vector<float> ref((size_t) N * B), w_scratch;
        ftq_tensor t{};
        TEST_ASSERT(ftq_case_view(rc, 0, t), "rowtile_acc_dense view");
        for (int64_t b = 0; b < B; ++b) {
            TEST_ASSERT(ftq_ref_gemv_mat(t, x.data() + (size_t) b * K, ref.data() + (size_t) b * N, w_scratch), "rowtile_acc_dense ref");
        }
        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32_ACC(rowtile_dense) B=%" PRId64, br.name, B);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        TEST_ASSERT(ggml_prec_set_acc(mm, GGML_PREC_F32), "%s prec_set_acc", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }
    {
        const int64_t n_exp = 4, top_k = 2, n_tokens = 40;
        ftq_case rc;
        rc.name    = "rowtile_acc_mmid";
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = n_exp;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9540u), "rowtile_acc_mmid fixture");
        std::mt19937 rng(9541u);
        std::vector<float> x((size_t) K * n_tokens);
        fill_rand(x, rng);
        std::vector<int32_t> ids((size_t) top_k * n_tokens);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                ids[(size_t) tok * top_k + k] = (int32_t) ((tok + k) % n_exp);
            }
        }
        std::vector<float> ref((size_t) N * top_k * n_tokens);
        std::vector<std::vector<float>> w_cache((size_t) n_exp);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                const int32_t e = ids[(size_t) tok * top_k + k];
                ftq_tensor t{};
                TEST_ASSERT(ftq_case_view(rc, e, t), "rowtile_acc_mmid view");
                TEST_ASSERT(ftq_ref_gemv_mat(t, x.data() + (size_t) tok * K,
                                             ref.data() + ((size_t) tok * top_k + k) * N, w_cache[(size_t) e]),
                            "rowtile_acc_mmid ref");
            }
        }
        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32_ACC(rowtile_mmid) tokens=%" PRId64, br.name, n_tokens);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw   = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tokens);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        TEST_ASSERT(ggml_prec_set_acc(mm, GGML_PREC_F32), "%s prec_set_acc", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // Multi-slot non-multiple padded-stride packing coverage (ne11=2, nb11=1024, nb12=2064).
    {
        const int64_t n_exp = 4, ne11 = 2, top_k = 2, n_tokens = 16;
        const size_t row_bytes = (size_t) K * sizeof(float);
        const size_t nb11 = row_bytes;
        const size_t nb12 = 2u * row_bytes + 16u;
        ftq_case rc;
        rc.name    = "rowtile_mmid_2slot_pad16";
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = n_exp;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9550u), "rowtile_mmid_2slot_pad16 fixture");

        std::mt19937 rng(9551u);
        const size_t x_stride_f = nb12 / sizeof(float);
        std::vector<float> x_raw((size_t) n_tokens * x_stride_f, -77.0f);
        std::vector<float> x_tok((size_t) K);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t s = 0; s < ne11; ++s) {
                fill_rand(x_tok, rng);
                std::memcpy(x_raw.data() + (size_t) tok * x_stride_f + (size_t) s * K, x_tok.data(), row_bytes);
            }
        }
        std::vector<int32_t> ids((size_t) top_k * n_tokens);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                ids[(size_t) tok * top_k + k] = (int32_t) ((tok + k) % n_exp);
            }
        }
        std::vector<float> ref((size_t) N * top_k * n_tokens);
        std::vector<std::vector<float>> w_cache((size_t) n_exp);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            for (int64_t k = 0; k < top_k; ++k) {
                const int32_t e = ids[(size_t) tok * top_k + k];
                ftq_tensor t{};
                TEST_ASSERT(ftq_case_view(rc, e, t), "rowtile_mmid_2slot_pad16 view");
                const float * x_ptr = x_raw.data() + (size_t) tok * x_stride_f + (size_t) (k % ne11) * K;
                TEST_ASSERT(ftq_ref_gemv_mat(t, x_ptr,
                                             ref.data() + ((size_t) tok * top_k + k) * N, w_cache[(size_t) e]),
                            "rowtile_mmid_2slot_pad16 ref");
            }
        }
        char label[256];
        snprintf(label, sizeof(label), "%-8s PREC_F32(rowtile_mmid_2slot_pad16) nb12=%zu", br.name, nb12);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw      = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
        ggml_tensor * tx      = ggml_view_3d(ctx, tx_base, K, ne11, n_tokens, nb11, nb12, 0);
        ggml_tensor * tids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm      = ggml_mul_mat_id(ctx, tw, tx, tids);
        TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // H9/H10/H11/H13 regression: ROW_TILE Dense with non-16-byte-aligned stride or offset (+ positive control).
    for (int mode = 0; mode < 7; ++mode) {
        const bool strict_f32 = (mode < 3);
        const int64_t B = (mode == 2) ? 1 : 2;
        const size_t row_bytes = (size_t) K * sizeof(float);
        const size_t nb1 = (mode == 0 || mode == 2 || mode == 3) ? (row_bytes + 4u) :
                           (mode == 5) ? (row_bytes + 8u) :
                           (mode == 6) ? (row_bytes + 16u) : row_bytes;
        const size_t off = (mode == 1 || mode == 4) ? 4u : 0u;
        const char * tag = (mode == 0) ? "rowtile_dense_nb1_1028" :
                           (mode == 1) ? "rowtile_dense_off4" :
                           (mode == 2) ? "rowtile_dense_b1_nb1_1028" :
                           (mode == 3) ? "rowtile_dense_def_nb1_1028" :
                           (mode == 4) ? "rowtile_dense_def_off4" :
                           (mode == 5) ? "rowtile_dense_def_nb1_1032" :
                                         "rowtile_dense_def_nb1_1040";
        ftq_case rc;
        rc.name    = tag;
        rc.K       = K;
        rc.N       = N;
        rc.n_exp   = 1;
        rc.rate_q3 = FTQ_BPW_8_000;
        rc.flags   = FTQ_FLAG_ROW_TILE;
        TEST_ASSERT(ftq_case_fill_synthetic(rc, 9560u + (uint32_t) mode), "%s fixture", tag);

        std::mt19937 rng(9562u + (uint32_t) mode);
        const size_t stride_f = nb1 / sizeof(float);
        const size_t off_f = off / sizeof(float);
        std::vector<float> x_raw(off_f + (size_t) B * stride_f, -77.0f);
        std::vector<float> x_col((size_t) K);
        for (int64_t b = 0; b < B; ++b) {
            fill_rand(x_col, rng);
            std::memcpy(x_raw.data() + off_f + (size_t) b * stride_f, x_col.data(), row_bytes);
        }
        std::vector<float> ref((size_t) N * B), w_scratch;
        ftq_tensor t{};
        TEST_ASSERT(ftq_case_view(rc, 0, t), "%s view", tag);
        for (int64_t b = 0; b < B; ++b) {
            TEST_ASSERT(ftq_ref_gemv_mat(t, x_raw.data() + off_f + (size_t) b * stride_f,
                                         ref.data() + (size_t) b * N, w_scratch),
                        "%s ref", tag);
        }
        char label[256];
        snprintf(label, sizeof(label), "%-8s %s(%s)", br.name, strict_f32 ? "PREC_F32" : "DEFAULT", tag);
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw      = ftq_new_tensor(ctx_w, rc);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
        ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
        ggml_tensor * tx      = ggml_view_2d(ctx, tx_base, K, B, nb1, off);
        ggml_tensor * mm      = ggml_mul_mat(ctx, tw, tx);
        if (strict_f32) {
            TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
        }
        TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        double err = rel_err(out.data(), ref.data(), ref.size());
        const double tol = strict_f32 ? 1e-4 : 5e-3;
        TEST_ASSERT(std::isfinite(err) && err < tol, "%s rel_err=%.3e", label, err);
        printf("  [PASS] %s rel_err=%.3e\n", label, err);
    }

    // H12/H13/H14 regression: default-precision ROW_TILE MMID with nb11=0, transposed IDs,
    // 8-byte-aligned nb12=1032, or overlapping 2-slot view (nb12/nb11=1 < ne11=2) on CUDA.
    if (is_cuda) {
        for (int h12_mode = 0; h12_mode < 4; ++h12_mode) {
            const int64_t n_exp = 4, ne11 = (h12_mode == 3) ? 2 : 1, top_k = 2, n_tokens = 16;
            const size_t row_bytes = (size_t) K * sizeof(float);
            const size_t nb11 = (h12_mode == 0) ? 0u :
                                (h12_mode == 2) ? (row_bytes + 8u) : row_bytes;
            const size_t nb12 = (h12_mode == 0) ? (row_bytes + 16u) :
                                (h12_mode == 2) ? (row_bytes + 8u) : row_bytes;
            const char * tag  = (h12_mode == 0) ? "rowtile_mmid_def_nb11_0" :
                                (h12_mode == 1) ? "rowtile_mmid_def_tids" :
                                (h12_mode == 2) ? "rowtile_mmid_def_nb12_1032" :
                                                  "rowtile_mmid_def_overlap_2slot";
            ftq_case rc;
            rc.name    = tag;
            rc.K       = K;
            rc.N       = N;
            rc.n_exp   = n_exp;
            rc.rate_q3 = FTQ_BPW_8_000;
            rc.flags   = FTQ_FLAG_ROW_TILE;
            TEST_ASSERT(ftq_case_fill_synthetic(rc, 9570u + (uint32_t) h12_mode), "%s fixture", tag);

            std::mt19937 rng(9572u + (uint32_t) h12_mode);
            const size_t x_stride_f = nb12 / sizeof(float);
            const size_t x_raw_f = (h12_mode == 3)
                ? ((size_t) (n_tokens + ne11 - 1) * (size_t) K)
                : ((size_t) n_tokens * x_stride_f);
            std::vector<float> x_raw(x_raw_f, -77.0f);
            std::vector<float> x_tok((size_t) K);
            const int64_t n_rows_fill = (h12_mode == 3) ? (n_tokens + ne11 - 1) : n_tokens;
            for (int64_t tok = 0; tok < n_rows_fill; ++tok) {
                fill_rand(x_tok, rng);
                std::memcpy(x_raw.data() + (size_t) tok * x_stride_f, x_tok.data(), row_bytes);
            }
            std::vector<int32_t> ids((size_t) top_k * n_tokens);
            std::vector<int32_t> ids_store((size_t) top_k * n_tokens);
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                for (int64_t k = 0; k < top_k; ++k) {
                    const int32_t e = (int32_t) ((tok + k) % n_exp);
                    ids[(size_t) tok * top_k + k] = e;
                    if (h12_mode == 1) {
                        ids_store[(size_t) k * n_tokens + tok] = e;
                    } else {
                        ids_store[(size_t) tok * top_k + k] = e;
                    }
                }
            }
            std::vector<float> ref((size_t) N * top_k * n_tokens);
            std::vector<std::vector<float>> w_cache((size_t) n_exp);
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                for (int64_t k = 0; k < top_k; ++k) {
                    const int32_t e = ids[(size_t) tok * top_k + k];
                    ftq_tensor t{};
                    TEST_ASSERT(ftq_case_view(rc, e, t), "%s view", tag);
                    const float * x_ptr = x_raw.data() + (size_t) tok * x_stride_f + (size_t) (k % ne11) * (nb11 / sizeof(float));
                    TEST_ASSERT(ftq_ref_gemv_mat(t, x_ptr,
                                                 ref.data() + ((size_t) tok * top_k + k) * N, w_cache[(size_t) e]),
                                "%s ref", tag);
                }
            }
            char label[256];
            snprintf(label, sizeof(label), "%-8s DEFAULT(%s)", br.name, tag);
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw      = ftq_new_tensor(ctx_w, rc);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
            ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
            ggml_tensor * tx      = ggml_view_3d(ctx, tx_base, K, ne11, n_tokens, nb11, nb12, 0);
            ggml_tensor * tids_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) ids_store.size());
            ggml_tensor * tids    = (h12_mode == 1)
                ? ggml_transpose(ctx, ggml_view_2d(ctx, tids_b, n_tokens, top_k, (size_t) n_tokens * sizeof(int32_t), 0))
                : ggml_view_2d(ctx, tids_b, top_k, n_tokens, (size_t) top_k * sizeof(int32_t), 0);
            ggml_tensor * mm      = ggml_mul_mat_id(ctx, tw, tx, tids);
            TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
            ggml_backend_tensor_set(tids_b, ids_store.data(), 0, ids_store.size() * sizeof(int32_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
            std::vector<float> out(ref.size());
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            double err = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(err) && err < 5e-3, "%s rel_err=%.3e", label, err);
            printf("  [PASS] %s rel_err=%.3e\n", label, err);
        }

        // H16/H18 regression: plain F32 weights with 8-byte-aligned overlapping src1 (nb1=520, stride=130)
        // under both DEFAULT (MMF on Ampere+) and PREC_F32_ACC (cuBLAS fallback; must pack when ldb < K).
        for (int h16_prec = 0; h16_prec < 2; ++h16_prec) {
            const bool strict_acc = (h16_prec == 1);
            const int64_t B = 8;
            const size_t nb1 = 520u;
            const size_t stride_f = nb1 / sizeof(float);
            std::mt19937 rng(9580u);
            std::vector<float> w_f32((size_t) K * (size_t) N);
            fill_rand(w_f32, rng);
            std::vector<float> x_raw((size_t) (B - 1) * stride_f + (size_t) K);
            fill_rand(x_raw, rng);
            std::vector<float> ref((size_t) N * (size_t) B, 0.0f);
            for (int64_t b = 0; b < B; ++b) {
                const float * x_col = x_raw.data() + (size_t) b * stride_f;
                for (int64_t n = 0; n < N; ++n) {
                    const float * w_row = w_f32.data() + (size_t) n * (size_t) K;
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += (double) w_row[k] * (double) x_col[k];
                    }
                    ref[(size_t) b * (size_t) N + (size_t) n] = (float) acc;
                }
            }
            char label[256];
            snprintf(label, sizeof(label), "%-8s %s(f32_overlap_nb1_520) B=%" PRId64,
                     br.name, strict_acc ? "PREC_F32_ACC" : "DEFAULT", B);
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw      = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, N);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, w_f32.data(), 0, w_f32.size() * sizeof(float));
            ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
            ggml_tensor * tx      = ggml_view_2d(ctx, tx_base, K, B, nb1, 0);
            ggml_tensor * mm      = ggml_mul_mat(ctx, tw, tx);
            if (strict_acc) {
                TEST_ASSERT(ggml_prec_set_acc(mm, GGML_PREC_F32), "%s prec_set_acc", label);
            }
            TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
            std::vector<float> out(ref.size());
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            double err = rel_err(out.data(), ref.data(), ref.size());
            // Plain F32 cuBLAS runs with CUBLAS_TF32_TENSOR_OP_MATH by default in ggml-cuda.
            TEST_ASSERT(std::isfinite(err) && err < 5e-3, "%s rel_err=%.3e", label, err);
            printf("  [PASS] %s rel_err=%.3e\n", label, err);
        }

        // H17 regression: strict-F32 FTQ Dense with overlapping src1 (nb1 < K*sizeof(float))
        // must pack src1 contiguously before calling cuBLAS instead of passing ldb < K.
        for (int h17_mode = 0; h17_mode < 3; ++h17_mode) {
            const bool is_rowtile = (h17_mode == 2);
            const int64_t B       = (h17_mode == 0) ? 8 : (h17_mode == 1) ? 160 : 1;
            const size_t nb1      = (h17_mode == 2) ? 0u : 512u;
            const size_t stride_f = nb1 / sizeof(float);
            const char * tag      = (h17_mode == 2) ? "rowtile_b1_nb1_0" : "ftq_overlap_nb1_512";

            ftq_case rc;
            rc.name    = tag;
            rc.K       = K;
            rc.N       = N;
            rc.n_exp   = 1;
            rc.rate_q3 = FTQ_BPW_8_000;
            rc.flags   = is_rowtile ? FTQ_FLAG_ROW_TILE : 0u;
            TEST_ASSERT(ftq_case_fill_synthetic(rc, 9590u + (uint32_t) h17_mode), "%s fixture", tag);

            std::mt19937 rng(9595u + (uint32_t) h17_mode);
            std::vector<float> x_raw((size_t) (B - 1) * stride_f + (size_t) K);
            fill_rand(x_raw, rng);
            std::vector<float> ref((size_t) N * (size_t) B), w_scratch;
            ftq_tensor t{};
            TEST_ASSERT(ftq_case_view(rc, 0, t), "%s view", tag);
            for (int64_t b = 0; b < B; ++b) {
                TEST_ASSERT(ftq_ref_gemv_mat(t, x_raw.data() + (size_t) b * stride_f,
                                             ref.data() + (size_t) b * (size_t) N, w_scratch),
                            "%s ref", tag);
            }
            char label[256];
            snprintf(label, sizeof(label), "%-8s PREC_F32(%s) B=%" PRId64, br.name, tag, B);
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw      = ftq_new_tensor(ctx_w, rc);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
            ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
            ggml_tensor * tx      = ggml_view_2d(ctx, tx_base, K, B, nb1, 0);
            ggml_tensor * mm      = ggml_mul_mat(ctx, tw, tx);
            TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F32, 1), "%s prec_set_src", label);
            TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
            std::vector<float> out(ref.size());
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            double err = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s rel_err=%.3e", label, err);
            printf("  [PASS] %s rel_err=%.3e\n", label, err);
        }

        // H19 regression: DEFAULT precision ROW_TILE FTQ B=1 with unused stride nb1 < K*sizeof(float)
        // or byte-offset 4 decodes to F16 and converts F32->F16 in cuBLAS; must sanitize ldb >= K.
        for (int h19_mode = 0; h19_mode < 3; ++h19_mode) {
            const size_t nb1 = (h19_mode == 0) ? 513u : (h19_mode == 1) ? 4u : 0u;
            const size_t off = (h19_mode == 2) ? 4u : 0u;
            const char * tag = (h19_mode == 0) ? "rowtile_def_b1_nb1_513" :
                               (h19_mode == 1) ? "rowtile_def_b1_nb1_4" :
                                                 "rowtile_def_b1_nb1_0_off4";
            ftq_case rc;
            rc.name    = tag;
            rc.K       = K;
            rc.N       = N;
            rc.n_exp   = 1;
            rc.rate_q3 = FTQ_BPW_8_000;
            rc.flags   = FTQ_FLAG_ROW_TILE;
            TEST_ASSERT(ftq_case_fill_synthetic(rc, 9610u + (uint32_t) h19_mode), "%s fixture", tag);

            std::mt19937 rng(9615u + (uint32_t) h19_mode);
            const size_t off_f = off / sizeof(float);
            std::vector<float> x_raw(off_f + (size_t) K, -77.0f);
            std::vector<float> x_row((size_t) K);
            fill_rand(x_row, rng);
            std::memcpy(x_raw.data() + off_f, x_row.data(), (size_t) K * sizeof(float));

            std::vector<float> ref((size_t) N), w_scratch;
            ftq_tensor t{};
            TEST_ASSERT(ftq_case_view(rc, 0, t), "%s view", tag);
            TEST_ASSERT(ftq_ref_gemv_mat(t, x_raw.data() + off_f, ref.data(), w_scratch), "%s ref", tag);

            char label[256];
            snprintf(label, sizeof(label), "%-8s DEFAULT(%s)", br.name, tag);
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw      = ftq_new_tensor(ctx_w, rc);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, rc.data.data(), 0, rc.data.size());
            ggml_tensor * tx_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) x_raw.size());
            ggml_tensor * tx      = ggml_view_2d(ctx, tx_base, K, 1, nb1, off);
            ggml_tensor * mm      = ggml_mul_mat(ctx, tw, tx);
            TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "%s unsupported", label);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx_base, x_raw.data(), 0, x_raw.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s compute", label);
            std::vector<float> out(ref.size());
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            double err = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(err) && err < 5e-3, "%s rel_err=%.3e", label, err);
            printf("  [PASS] %s rel_err=%.3e\n", label, err);
        }
    }
    return true;
}

static bool test_gpu_unaligned_mm_rejected(const backend_run & br, const ftq_case & dense_c, const ftq_case & moe_c) {
    if (std::strncmp(br.name, "Vulkan", 6) != 0 && std::strstr(br.name, "CUDA") == nullptr) {
        return true;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tw   = ftq_new_tensor(ctx, dense_c);
    ggml_tensor * xb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dense_c.K * 2 + 4);
    ggml_tensor * x_u  = ggml_view_2d(ctx, xb, dense_c.K, 2, (size_t) dense_c.K * sizeof(float), 1);
    ggml_tensor * mm_u = ggml_mul_mat(ctx, tw, x_u);

    ggml_tensor * we     = ftq_new_tensor(ctx, moe_c);
    ggml_tensor * xeb    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_c.K * 2 + 4);
    ggml_tensor * xe_ok  = ggml_view_3d(ctx, xeb, moe_c.K, 1, 2, (size_t) moe_c.K * sizeof(float), (size_t) moe_c.K * sizeof(float), 0);
    ggml_tensor * xe_u   = ggml_view_3d(ctx, xeb, moe_c.K, 1, 2, (size_t) moe_c.K * sizeof(float), (size_t) moe_c.K * sizeof(float), 1);
    ggml_tensor * ib     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    ggml_tensor * i_ok   = ggml_view_2d(ctx, ib, 2, 2, 2 * sizeof(int32_t), 0);
    ggml_tensor * i_u    = ggml_view_2d(ctx, ib, 2, 2, 2 * sizeof(int32_t), 1);
    ggml_tensor * mmi_iu = ggml_mul_mat_id(ctx, we, xe_ok, i_u);
    ggml_tensor * mmi_xu = ggml_mul_mat_id(ctx, we, xe_u, i_ok);

    const bool ok_mm  = !ggml_backend_supports_op(br.backend, mm_u);
    const bool ok_iu  = !ggml_backend_supports_op(br.backend, mmi_iu);
    const bool ok_xu  = !ggml_backend_supports_op(br.backend, mmi_xu);

    // H8 regression: unaligned MMID strides (even with 4-byte-aligned base addresses) must be rejected on CUDA.
    bool ok_h8 = true;
    int h8_bad_x12 = 0, h8_bad_ids = 0, h8_bad_x11 = 0;
    if (std::strstr(br.name, "CUDA") != nullptr) {
        const size_t rb = (size_t) moe_c.K * sizeof(float);
        ggml_tensor * xb8    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_c.K * 4 + 16);
        ggml_tensor * ib8    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
        ggml_tensor * x_s12  = ggml_view_3d(ctx, xb8, moe_c.K, 1, 2, rb, rb + 1u, 0);
        ggml_tensor * x_s16  = ggml_view_3d(ctx, xb8, moe_c.K, 1, 2, rb, rb + 16u, 0);
        ggml_tensor * x_s11  = ggml_view_3d(ctx, xb8, moe_c.K, 2, 2, rb + 1u, 2u * (rb + 1u), 0);
        ggml_tensor * id_ok  = ggml_view_2d(ctx, ib8, 2, 2, 8u, 0);
        ggml_tensor * id_bad = ggml_view_2d(ctx, ib8, 2, 2, 9u, 0);
        ggml_tensor * m_x12  = ggml_mul_mat_id(ctx, we, x_s12, id_ok);
        ggml_tensor * m_ids  = ggml_mul_mat_id(ctx, we, x_s16, id_bad);
        ggml_tensor * m_x11  = ggml_mul_mat_id(ctx, we, x_s11, id_ok);
        h8_bad_x12 = ggml_backend_supports_op(br.backend, m_x12) ? 1 : 0;
        h8_bad_ids = ggml_backend_supports_op(br.backend, m_ids) ? 1 : 0;
        h8_bad_x11 = ggml_backend_supports_op(br.backend, m_x11) ? 1 : 0;
        ok_h8 = (h8_bad_x12 == 0 && h8_bad_ids == 0 && h8_bad_x11 == 0);
    }
    ggml_free(ctx);
    TEST_ASSERT(ok_mm && ok_iu && ok_xu && ok_h8,
                "%s unaligned views/strides must be rejected (mm=%d mmi_ids=%d mmi_x=%d h8_x12=%d h8_ids=%d h8_x11=%d)",
                br.name, (int) !ok_mm, (int) !ok_iu, (int) !ok_xu, h8_bad_x12, h8_bad_ids, h8_bad_x11);
    printf("  [PASS] %-8s UNALIGNED_MM_MOE_REJECTED (+1 byte views & MMID strides)\n", br.name);
    return true;
}

// dst = scale(mul_mat(w, x), 1) - the second node runs after the FTQ op in the same command buffer
static bool test_mul_mat(const backend_run & br, const ftq_case & c, int64_t B, int64_t r2, int iterations = 2) {
    std::mt19937 rng(1234 + (uint32_t) B);

    const int64_t ne12 = c.n_exp*r2;
    std::vector<float> x(c.K*B*ne12);
    fill_rand(x, rng);

    // reference: per column FP32 gemv on the CRC-checked blob
    std::vector<float> ref(c.N*B*ne12);
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        ftq_tensor t;
        if (!ftq_case_view(c, i12/r2, t)) {
            return false;
        }
        std::vector<float> w_scratch;
        for (int64_t b = 0; b < B; ++b) {
            if (!ftq_ref_gemv_mat(t, x.data() + (i12*B + b)*c.K, ref.data() + (i12*B + b)*c.N, w_scratch)) {
                return false;
            }
        }
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s MUL_MAT    %-22s B=%" PRId64 " ne12=%" PRId64, br.name, c.name.c_str(), B, ne12);

    ggml_tensor * tw = nullptr;
    ggml_tensor * tx = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw = ftq_new_tensor(ctx_w, c);
        tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, B, ne12);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        results.push_back(mm);
        results.push_back(ggml_scale(ctx, mm, 1.0f));
        return std::vector<ggml_tensor *>{ mm };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx, x.data(), 0, x.size()*sizeof(float));
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, iterations, true, outs, label, /*check_reuse=*/true);
    TEST_ASSERT(res > 0, "%s: expected supported execution (res=%d)", label, res);

    const double tol = ftq_gpu_dense_tol(br, B);
    double err = 0.0;
    if (!check_outputs(outs, ref, tol, label, err)) {
        return false;
    }
    printf("  [PASS] %s rel_err = %.2e\n", label, err);
    return true;
}

static bool test_mul_mat_id(const backend_run & br, const ftq_case & c, int64_t n_tokens, int64_t n_used, bool bcast, bool edge_ids = false, int64_t ne11_override = 0, int iterations = 2) {
    std::mt19937 rng(4321 + (uint32_t) n_tokens + (edge_ids ? 99u : 0u));

    const int64_t ne11 = ne11_override > 0 ? ne11_override : (bcast ? 1 : n_used);

    std::vector<float> x(c.K*ne11*n_tokens);
    fill_rand(x, rng);

    std::vector<int32_t> ids(n_used*n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        if (edge_ids) {
            for (int64_t i = 0; i < n_used; ++i) {
                if ((t == 0 && i == 0) || (t % 3 == 2 && i == n_used - 1)) {
                    ids[t*n_used + i] = -1;
                } else if (i < 2) {
                    ids[t*n_used + i] = (int32_t) (t % c.n_exp); // duplicate expert in token
                } else {
                    ids[t*n_used + i] = (int32_t) ((t + i) % c.n_exp);
                }
            }
            continue;
        }
        // distinct experts per token
        std::vector<int32_t> perm(c.n_exp);
        for (int64_t e = 0; e < c.n_exp; ++e) {
            perm[e] = (int32_t) e;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t i = 0; i < n_used; ++i) {
            ids[t*n_used + i] = perm[i];
        }
    }

    std::vector<float> ref(c.N*n_used*n_tokens, 0.0f);
    std::vector<std::vector<float>> expert_w((size_t) c.n_exp);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t i = 0; i < n_used; ++i) {
            const int32_t eid = ids[t*n_used + i];
            if (eid < 0) {
                continue;
            }
            ftq_tensor ft;
            if (!ftq_case_view(c, eid, ft)) {
                return false;
            }
            const float * xr = x.data() + ((i % ne11) + t*ne11)*c.K;
            if (!ftq_ref_gemv_mat(ft, xr, ref.data() + (t*n_used + i)*c.N, expert_w[(size_t) eid])) {
                return false;
            }
        }
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s MUL_MAT_ID %-22s tokens=%" PRId64 " used=%" PRId64 " ne11=%" PRId64 "%s",
        br.name, c.name.c_str(), n_tokens, n_used, ne11, edge_ids ? " edge" : "");

    ggml_tensor * tw   = nullptr;
    ggml_tensor * tx   = nullptr;
    ggml_tensor * tids = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw   = ftq_new_tensor(ctx_w, c);
        tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, ne11, n_tokens);
        tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * mm = ggml_mul_mat_id(ctx, tw, tx, tids);
        results.push_back(mm);
        results.push_back(ggml_scale(ctx, mm, 1.0f));
        return std::vector<ggml_tensor *>{ mm };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx, x.data(), 0, x.size()*sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size()*sizeof(int32_t));
    };

    std::vector<std::vector<float>> outs;
#ifdef FTQ_TEST_COUNTERS
    const ftq_test_snapshot routed;
#endif
    const int res = run_graph(br, build, init, no_reupload, iterations, true, outs, label, /*check_reuse=*/true);
#ifdef FTQ_TEST_COUNTERS
    if (br.is_cpu && n_tokens == 1 && !edge_ids) {
        TEST_ASSERT(routed.delta(FTQ_TEST_BIND) == uint64_t(n_used), "%s: expected one bind per active expert", label);
    }
#endif
    TEST_ASSERT(res > 0, "%s: expected supported execution (res=%d)", label, res);

    const double tol = ftq_gpu_moe_tol(br, n_tokens, n_used);
    double err = 0.0;
    if (!check_outputs(outs, ref, tol, label, err)) {
        return false;
    }
    printf("  [PASS] %s rel_err = %.2e\n", label, err);
    return true;
}

// y[N, B] = W x[K, B] for the first matrix of c
static bool ref_mul_mat(const ftq_case & c, const std::vector<float> & x, int64_t B, std::vector<float> & y) {
    ftq_tensor t;
    if (!ftq_case_view(c, 0, t)) {
        return false;
    }
    y.assign(c.N*B, 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        TEST_ASSERT(test_ftq_gemv_f32(&t, x.data() + b*c.K, y.data() + b*c.N) == FTQ_OK, "ref gemv");
    }
    return true;
}

// two FTQ matmuls of different sizes in one graph, each followed by a residual add (the add can be fused into the matmul)
static bool test_mul_mat_add(const backend_run & br, const ftq_case & ca, const ftq_case & cb, int64_t B) {
    std::mt19937 rng(777 + (uint32_t) B);

    std::vector<float> xa(ca.K*B), ra(ca.N*B), xb(cb.K*B), rb(cb.N*B);
    fill_rand(xa, rng);
    fill_rand(ra, rng);
    fill_rand(xb, rng);
    fill_rand(rb, rng);

    std::vector<float> refa, refb;
    if (!ref_mul_mat(ca, xa, B, refa) || !ref_mul_mat(cb, xb, B, refb)) {
        return false;
    }
    for (size_t i = 0; i < refa.size(); ++i) {
        refa[i] += ra[i];
    }
    for (size_t i = 0; i < refb.size(); ++i) {
        refb[i] += rb[i];
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s MUL_MAT+ADD %s, %s B=%" PRId64, br.name, ca.name.c_str(), cb.name.c_str(), B);

    ggml_tensor * twa = nullptr;
    ggml_tensor * twb = nullptr;
    ggml_tensor * txa = nullptr;
    ggml_tensor * txb = nullptr;
    ggml_tensor * tra = nullptr;
    ggml_tensor * trb = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twa = ftq_new_tensor(ctx_w, ca);
        twb = ftq_new_tensor(ctx_w, cb);
        txa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ca.K, B);
        txb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cb.K, B);
        tra = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ca.N, B);
        trb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cb.N, B);
        ggml_tensor * mma = ggml_mul_mat(ctx, twa, txa);
        ggml_tensor * mmb = ggml_mul_mat(ctx, twb, txb);
        results.push_back(ggml_add(ctx, mma, tra));
        results.push_back(ggml_add(ctx, mmb, trb));
        return std::vector<ggml_tensor *>{ mma, mmb };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twa, ca.data.data(), 0, ca.data.size());
        ggml_backend_tensor_set(twb, cb.data.data(), 0, cb.data.size());
        ggml_backend_tensor_set(txa, xa.data(), 0, xa.size()*sizeof(float));
        ggml_backend_tensor_set(txb, xb.data(), 0, xb.size()*sizeof(float));
        ggml_backend_tensor_set(tra, ra.data(), 0, ra.size()*sizeof(float));
        ggml_backend_tensor_set(trb, rb.data(), 0, rb.size()*sizeof(float));
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, 2, true, outs, label);
    TEST_ASSERT(res > 0, "%s: expected supported execution (res=%d)", label, res);

    const double tol = ftq_gpu_dense_tol(br, B);
    double err_a = 0.0;
    double err_b = 0.0;
    for (size_t i = 0; i < outs.size(); i += 2) {
        err_a = std::max(err_a, rel_err(outs[i + 0].data(), refa.data(), refa.size()));
        err_b = std::max(err_b, rel_err(outs[i + 1].data(), refb.data(), refb.size()));
    }
    TEST_ASSERT(std::isfinite(err_a) && err_a < tol && std::isfinite(err_b) && err_b < tol, "%s: rel_err = %.3e, %.3e", label, err_a, err_b);
    printf("  [PASS] %s rel_err = %.2e, %.2e\n", label, err_a, err_b);
    return true;
}

// new data uploaded into the same tensor (including cached WEIGHTS buffers) must invalidate & update next compute
static bool test_reupload(const backend_run & br, const ftq_case & c1, const ftq_case & c2, int64_t B, bool weights_usage, bool use_async = false) {
    std::mt19937 rng(999 + (uint32_t) B + (use_async ? 10000u : 0u));

    std::vector<float> x(c1.K*B);
    fill_rand(x, rng);

    std::vector<float> ref1, ref2;
    if (!ref_mul_mat(c1, x, B, ref1) || !ref_mul_mat(c2, x, B, ref2)) {
        return false;
    }
    TEST_ASSERT(c1.data.size() == c2.data.size(), "re-upload cases differ in size");

    char label[256];
    snprintf(label, sizeof(label), "%-8s RE-UPLOAD(%s%s) %-18s B=%" PRId64,
             br.name, weights_usage ? "W" : "C", use_async ? ",A" : "", c1.name.c_str(), B);

    ggml_tensor * tw = nullptr;
    ggml_tensor * tx = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw = ftq_new_tensor(ctx_w, c1);
        tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c1.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        results.push_back(mm);
        return std::vector<ggml_tensor *>{ mm };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c1.data.data(), 0, c1.data.size());
        ggml_backend_tensor_set(tx, x.data(), 0, x.size()*sizeof(float));
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            if (use_async) {
                ggml_backend_tensor_set_async(br.backend, tw, c2.data.data(), 0, c2.data.size());
                ggml_backend_synchronize(br.backend);
            } else {
                ggml_backend_tensor_set(tw, c2.data.data(), 0, c2.data.size());
            }
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 3, weights_usage, outs, label);
    TEST_ASSERT(res > 0, "%s: expected supported execution (res=%d)", label, res);
    TEST_ASSERT(outs.size() == 3, "%s: outputs", label);

    const double tol = ftq_gpu_dense_tol(br, B);
    const double e0 = rel_err(outs[0].data(), ref1.data(), ref1.size());
    const double e1 = rel_err(outs[1].data(), ref1.data(), ref1.size());
    const double e2 = rel_err(outs[2].data(), ref2.data(), ref2.size());
    TEST_ASSERT(e0 < tol && e1 < tol && e2 < tol, "%s: rel_err = %.3e, %.3e, %.3e (after re-upload)", label, e0, e1, e2);
    printf("  [PASS] %s rel_err = %.2e, %.2e, %.2e (after re-upload)\n", label, e0, e1, e2);
    return true;
}

static bool test_reupload_moe(const backend_run & br, const ftq_case & c, int64_t n_tokens, int async_mode = 0) {
    TEST_ASSERT(c.n_exp >= 2, "MoE reupload needs >= 2 experts");
    std::mt19937 rng(2027 + (uint32_t) n_tokens + (uint32_t) async_mode * 10000u);
    const int64_t top_k = 2;
    std::vector<float> x((size_t) c.K * n_tokens);
    fill_rand(x, rng);
    std::vector<int32_t> ids((size_t) top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        ids[t * top_k + 0] = (int32_t) (t % c.n_exp);
        ids[t * top_k + 1] = (int32_t) ((t + 1) % c.n_exp);
    }

    auto compute_ref = [&](const std::vector<uint8_t> & blob_bytes, std::vector<float> & ref) {
        ref.assign((size_t) c.N * top_k * n_tokens, 0.0f);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                int32_t e = ids[t * top_k + s];
                ftq_tensor tv{};
                TEST_ASSERT(ftq_blob_read(blob_bytes.data() + (size_t) e * c.blob_bytes, c.blob_bytes, &tv) == FTQ_OK, "moe reupload blob_read");
                TEST_ASSERT(test_ftq_gemv_f32(&tv, x.data() + t * c.K, ref.data() + (t * top_k + s) * c.N) == FTQ_OK, "moe reupload ref");
            }
        }
        return true;
    };

    std::vector<uint8_t> swapped(c.data.size());
    const size_t data_stride = c.blob_bytes + 64u;
    std::vector<uint8_t> strided_2d((size_t)(c.n_exp - 1) * data_stride, 0xA5u);
    for (int64_t e = 0; e < c.n_exp; ++e) {
        int64_t src_e = (async_mode == 2 && e == 0) ? 0 : ((e + 1) % c.n_exp);
        std::memcpy(swapped.data() + (size_t) e * c.blob_bytes, c.data.data() + (size_t) src_e * c.blob_bytes, c.blob_bytes);
        if (async_mode == 2 && e > 0) {
            std::memcpy(strided_2d.data() + (size_t)(e - 1) * data_stride,
                        swapped.data() + (size_t) e * c.blob_bytes, c.blob_bytes);
        }
    }
    std::vector<float> ref1, ref2;
    if (!compute_ref(c.data, ref1) || !compute_ref(swapped, ref2)) {
        return false;
    }

    char label[256];
    const char * am_str = (async_mode == 2) ? "(2D,A)" : (async_mode == 1 ? "(A)" : "   ");
    snprintf(label, sizeof(label), "%-8s RE-UPLOAD-MOE%s %-14s T=%" PRId64,
             br.name, am_str, c.name.c_str(), n_tokens);

    ggml_tensor * tw = nullptr, * tx = nullptr, * tids = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw   = ftq_new_tensor(ctx_w, c);
        tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
        tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm = ggml_mul_mat_id(ctx, tw, tx, tids);
        results.push_back(mm);
        return std::vector<ggml_tensor *>{ mm };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            if (async_mode == 2) {
                ggml_backend_tensor_set_2d_async(
                    br.backend, tw, strided_2d.data(),
                    c.blob_bytes, c.blob_bytes, (size_t)(c.n_exp - 1), c.blob_bytes, data_stride);
                ggml_backend_synchronize(br.backend);
            } else if (async_mode == 1) {
                ggml_backend_tensor_set_async(br.backend, tw, swapped.data(), 0, swapped.size());
                ggml_backend_synchronize(br.backend);
            } else {
                ggml_backend_tensor_set(tw, swapped.data(), 0, swapped.size());
            }
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 3, true, outs, label);
    TEST_ASSERT(res > 0, "%s: expected supported execution (res=%d)", label, res);
    TEST_ASSERT(outs.size() == 3, "%s: outputs", label);
    const double tol = ftq_gpu_moe_tol(br, n_tokens, top_k);
    const double e0 = rel_err(outs[0].data(), ref1.data(), ref1.size());
    const double e1 = rel_err(outs[1].data(), ref1.data(), ref1.size());
    const double e2 = rel_err(outs[2].data(), ref2.data(), ref2.size());
    TEST_ASSERT(e0 < tol && e1 < tol && e2 < tol, "%s: rel_err = %.3e, %.3e, %.3e (after MoE re-upload)", label, e0, e1, e2);
    printf("  [PASS] %s rel_err = %.2e, %.2e, %.2e (after MoE re-upload)\n", label, e0, e1, e2);
    return true;
}

#ifdef FTQ_TEST_COUNTERS
static bool test_cpu_row_work(const backend_run & br, int32_t rows) {
    ftq_case c;
    c.K = 128;
    c.N = rows;
    c.rate_q3 = 8;
    c.flags = FTQ_FLAG_ROW_TILE;
    TEST_ASSERT(ftq_case_fill_synthetic(c, 42), "row work fixture");
    ggml_tensor * w = nullptr;
    ggml_tensor * ids = nullptr;
    auto build = [&](ggml_context * cw, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        w = ftq_new_tensor(cw, c);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
        results.push_back(ggml_get_rows(ctx, w, ids));
        return results;
    };
    auto set_ids = [&](bool high) {
        int32_t indices[16];
        for (int i = 0; i < 16; ++i) { indices[i] = high ? rows - 1 - i : i; }
        ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    };
    auto init = [&]() {
        set_ids(true);
        ggml_backend_tensor_set(w, c.data.data(), 0, c.data.size());
    };
    ftq_test_snapshot phase;
    bool ok = true;
    auto before = [&](int iter) {
        set_ids(iter <= 50 || iter > 100);
        if (iter == 1 || iter == 102) {
            ok &= phase.delta(FTQ_TEST_BIND) == 1 && phase.delta(FTQ_TEST_VALIDATE) == 1 &&
                  phase.delta(FTQ_TEST_SCALES) == uint64_t(rows);
            phase = ftq_test_snapshot{};
        } else if (iter == 101) {
            ok &= phase.steady("CPU GET_ROWS") && phase.delta(FTQ_TEST_ROW_LOAD) == 1600;
            ok &= ftq_case_fill_synthetic(c, 77);
            ggml_backend_tensor_set(w, c.data.data(), 0, c.data.size());
            phase = ftq_test_snapshot{};
        }
    };
    std::vector<std::vector<float>> outs;
    TEST_ASSERT(run_graph(br, build, init, before, 103, true, outs, "row work") == 1, "row work graph");
    TEST_ASSERT(ok && phase.steady("CPU GET_ROWS after write") && phase.delta(FTQ_TEST_ROW_LOAD) == 16,
                "unexpected work at %d rows", rows);
    for (int i = 1; i <= 100; ++i) {
        TEST_ASSERT(outs[i] == outs[i <= 50 ? 0 : 51], "warm output changed");
    }
    TEST_ASSERT(outs[0] != outs[51], "new IDs returned stale rows");
    TEST_ASSERT(outs[101] != outs[0] && outs[102] == outs[101], "stale output after weight update");
    printf("CPU GET_ROWS %d rows, 100 x 16 IDs, 1600 loads, one bind per generation\n", rows);
    return true;
}
#endif

// Compare warm lookups with forced rebinds on the same machine and graph.
static bool test_cpu_ftq_reuse(const backend_run & br) {
    ftq_case c;
    c.K = 128;
    c.N = 1 << 20;
    c.rate_q3 = 8;
    c.flags = FTQ_FLAG_ROW_TILE;
    TEST_ASSERT(ftq_case_fill_synthetic(c, 42), "large row table");
    ggml_tensor * w = nullptr;
    ggml_tensor * ids = nullptr;
    auto build = [&](ggml_context * cw, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        w = ftq_new_tensor(cw, c);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        results.push_back(ggml_get_rows(ctx, w, ids));
        return results;
    };
    auto init = [&]() {
        const int32_t id = c.N - 1;
        ggml_backend_tensor_set(w, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(ids, &id, 0, sizeof(id));
    };
    int64_t start = 0;
    std::vector<int64_t> warm, cold;
    std::weak_ptr<ftq_weight> previous;
    bool reused = true;
    auto before = [&](int iter) {
        if (iter > 1) {
            ((iter % 2) ? cold : warm).push_back(ggml_time_us() - start);
        }
        auto cache = ggml_ftq_cpu_cache_for(w->buffer);
        if (!cache || cache->entries.size() != 1) {
            reused = false;
        } else if (iter % 2 == 1) {
            previous = cache->entries.begin()->second.weight;
        } else {
            reused &= !previous.expired();
            cache.reset(); // Let the write release the buffer-owned cache.
            ggml_backend_tensor_set(w, c.data.data(), 0, 64);
            reused &= previous.expired();
        }
        start = ggml_time_us();
    };
    std::vector<std::vector<float>> outs;
    TEST_ASSERT(run_graph(br, build, init, before, 12, true, outs, "CPU FTQ reuse") == 1, "CPU reuse graph");
    for (const auto & out : outs) {
        TEST_ASSERT(out == outs.front(), "CPU reuse changed output");
    }
    std::sort(warm.begin(), warm.end());
    std::sort(cold.begin(), cold.end());
    printf("CPU FTQ GET_ROWS warm %lld us, rebind %lld us\n", (long long) warm[2], (long long) cold[2]);
    TEST_ASSERT(reused && previous.expired(), "CPU binding changed before a write or survived invalidation");
    return true;
}

static bool test_get_rows(const backend_run & br, const ftq_case & c, bool resident = true, int iterations = 2) {
    const std::vector<int32_t> rows = { -1, 0, 17, (int32_t) c.N - 1, (int32_t) c.N, (int32_t) c.N / 2, 1, (int32_t) c.N + 7, (int32_t) c.N - 1 };
    const int64_t n_rows = (int64_t) rows.size();

    std::vector<float> ref(c.K*n_rows*c.n_exp, 0.0f);
    for (int64_t e = 0; e < c.n_exp; ++e) {
        ftq_tensor t;
        if (!ftq_case_view(c, e, t)) {
            return false;
        }
        std::vector<float> W(c.N*c.K);
        TEST_ASSERT(test_ftq_decode_f32(&t, W.data(), c.K*sizeof(float)) == FTQ_OK, "ref decode");
        for (int64_t i = 0; i < n_rows; ++i) {
            if (rows[i] >= 0 && rows[i] < (int32_t) c.N) {
                memcpy(ref.data() + (e*n_rows + i)*c.K, W.data() + rows[i]*c.K, c.K*sizeof(float));
            }
        }
    }

    std::vector<int32_t> idx(n_rows*c.n_exp);
    for (int64_t e = 0; e < c.n_exp; ++e) {
        memcpy(idx.data() + e*n_rows, rows.data(), n_rows*sizeof(int32_t));
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s GET_ROWS   %-22s", br.name, c.name.c_str());

    ggml_tensor * tw   = nullptr;
    ggml_tensor * tidx = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw   = ftq_new_tensor(ctx_w, c);
        tidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, c.n_exp);
        ggml_tensor * gr = ggml_get_rows(ctx, tw, tidx);
        results.push_back(gr);
        return std::vector<ggml_tensor *>{ gr };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tidx, idx.data(), 0, idx.size()*sizeof(int32_t));
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, iterations, true, outs, label, resident);
    TEST_ASSERT(res >= 0, "%s: run failed", label);
    if (res == 0) {
        TEST_ASSERT(br.is_cpu, "%s: GPU backend unexpectedly skipped GET_ROWS!", label);
        printf("  [SKIP] %s (not supported, runs on CPU)\n", label);
        return true;
    }

    double err = 0.0;
    if (!check_outputs(outs, ref, 1e-6, label, err)) {
        return false;
    }
    printf("  [PASS] %s rel_err = %.2e\n", label, err);

    // Unaligned byte-offset (+1 byte) ID view check (B4/H3 regression) on all backends including Vulkan.
    if (resident && iterations >= 1 && c.n_exp == 1) {
        const std::vector<int32_t> u_rows = { -1, 0, (int32_t) c.N - 1, (int32_t) c.N };
        const int64_t nu = (int64_t) u_rows.size();
        std::vector<float> u_ref(c.K * nu, 0.0f);
        ftq_tensor t{};
        TEST_ASSERT(ftq_case_view(c, 0, t), "unaligned view");
        std::vector<float> W(c.N * c.K);
        TEST_ASSERT(test_ftq_decode_f32(&t, W.data(), c.K * sizeof(float)) == FTQ_OK, "unaligned ref decode");
        for (int64_t i = 0; i < nu; ++i) {
            if (u_rows[i] >= 0 && u_rows[i] < (int32_t) c.N) {
                memcpy(u_ref.data() + i * c.K, W.data() + u_rows[i] * c.K, c.K * sizeof(float));
            }
        }
        std::vector<uint8_t> raw_ids((size_t) (nu + 1) * sizeof(int32_t), 0x5au);
        memcpy(raw_ids.data() + 1, u_rows.data(), (size_t) nu * sizeof(int32_t));
        ggml_init_params ip = { ggml_tensor_overhead() * 12 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw2 = ftq_new_tensor(ctx_w, c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw2, c.data.data(), 0, c.data.size());
        ggml_tensor * tid_base = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nu + 1);
        ggml_tensor * tid_unaligned = ggml_view_1d(ctx, tid_base, nu, 1);
        ggml_tensor * gr_u = ggml_get_rows(ctx, tw2, tid_unaligned);
        TEST_ASSERT(ggml_backend_supports_op(br.backend, gr_u), "%s unaligned GET_ROWS unsupported", br.name);
        {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tid_base, raw_ids.data(), 0, raw_ids.size());
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, gr_u);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s unaligned GET_ROWS compute", br.name);
            std::vector<float> out_u(u_ref.size());
            ggml_backend_tensor_get(gr_u, out_u.data(), 0, out_u.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            double ue = rel_err(out_u.data(), u_ref.data(), u_ref.size());
            TEST_ASSERT(std::isfinite(ue) && ue < 1e-6, "%s unaligned GET_ROWS rel_err=%.3e", br.name, ue);
        }
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
    }
    return true;
}

static float ftq_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static bool ref_mul_mat_add_vec(const ftq_case & c, const std::vector<float> & x, const std::vector<float> & bias, std::vector<float> & y) {
    if (!ref_mul_mat(c, x, 1, y)) {
        return false;
    }
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] += bias[i];
    }
    return true;
}

static bool test_ftq_fused_mul_mat_add(
        const backend_run & br,
        const ftq_case & c,
        bool swap_add_order,
        bool inplace_bias,
        std::vector<float> * cpu_ref) {
    std::mt19937 rng(3101 + (swap_add_order ? 10u : 0u) + (inplace_bias ? 100u : 0u));

    std::vector<float> x0(c.K), x1(c.K), b0(c.N), b1(c.N);
    fill_rand(x0, rng);
    fill_rand(x1, rng);
    fill_rand(b0, rng);
    fill_rand(b1, rng);

    std::vector<float> ref0, ref1;
    if (!ref_mul_mat_add_vec(c, x0, b0, ref0) || !ref_mul_mat_add_vec(c, x1, b1, ref1)) {
        return false;
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s FUSED MM+ADD(%s%s) %-18s",
             br.name, swap_add_order ? "x+mm" : "mm+x", inplace_bias ? ",inplace" : "", c.name.c_str());

    ggml_tensor * tw = nullptr;
    ggml_tensor * tx = nullptr;
    ggml_tensor * tb = nullptr;

    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw = ftq_new_tensor(ctx_w, c);
        tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, 1);
        tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.N, 1);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * out = nullptr;
        if (inplace_bias) {
            out = ggml_add_inplace(ctx, tb, mm);
        } else {
            out = swap_add_order ? ggml_add(ctx, tb, mm) : ggml_add(ctx, mm, tb);
        }
        results.push_back(out);
        return std::vector<ggml_tensor *>{ mm, out };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx, x0.data(), 0, x0.size() * sizeof(float));
        ggml_backend_tensor_set(tb, b0.data(), 0, b0.size() * sizeof(float));
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
        }
        if (inplace_bias || iter == 2) {
            const std::vector<float> & b_cur = (iter >= 2) ? b1 : b0;
            ggml_backend_tensor_set(tb, b_cur.data(), 0, b_cur.size() * sizeof(float));
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 4, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 4, "%s: run failed (res=%d)", label, res);

    const double tol = br.is_cpu ? 1e-5 : 3e-3;
    double err = 0.0;
    for (int iter = 0; iter < 4; ++iter) {
        const std::vector<float> & ref = (iter >= 2) ? ref1 : ref0;
        const double e = rel_err(outs[iter].data(), ref.data(), ref.size());
        err = std::max(err, e);
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s iter=%d: rel_err = %.3e >= %.1e", label, iter, e, tol);
    }
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = outs[3];
    } else if (!br.is_cpu && cpu_ref) {
        const double e_cpu = rel_err(outs[3].data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
    }
    printf("  [PASS] %s rel_err = %.2e (4 iters w/ graph)\n", label, err);
    return true;
}

static bool test_ftq_fused_mul_mat_glu(
        const backend_run & br,
        const ftq_case & gate_c,
        const ftq_case & up_c,
        bool with_bias,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT(gate_c.K == up_c.K && gate_c.N == up_c.N, "gate/up shape mismatch");
    std::mt19937 rng(3201 + (with_bias ? 50u : 0u));

    const int64_t K = gate_c.K;
    const int64_t N = gate_c.N;

    std::vector<float> x0(K), x1(K), bg(N), bu(N);
    fill_rand(x0, rng);
    fill_rand(x1, rng);
    fill_rand(bg, rng);
    fill_rand(bu, rng);

    auto compute_ref = [&](const std::vector<float> & x, std::vector<float> & out) {
        std::vector<float> rg, ru;
        if (!ref_mul_mat(gate_c, x, 1, rg) || !ref_mul_mat(up_c, x, 1, ru)) {
            return false;
        }
        out.resize(N);
        for (int64_t i = 0; i < N; ++i) {
            const float gv = rg[i] + (with_bias ? bg[i] : 0.0f);
            const float uv = ru[i] + (with_bias ? bu[i] : 0.0f);
            out[i] = ftq_silu(gv) * uv;
        }
        return true;
    };
    std::vector<float> ref0, ref1;
    if (!compute_ref(x0, ref0) || !compute_ref(x1, ref1)) {
        return false;
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s FUSED MM+SWIGLU_SPLIT%s %-14s",
             br.name, with_bias ? "+ADD" : "    ", gate_c.name.c_str());

    ggml_tensor * twg = nullptr, * twu = nullptr, * tx = nullptr, * tbg = nullptr, * tbu = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twg = ftq_new_tensor(ctx_w, gate_c);
        twu = ftq_new_tensor(ctx_w, up_c);
        tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * g = ggml_mul_mat(ctx, twg, tx);
        ggml_tensor * u = ggml_mul_mat(ctx, twu, tx);
        std::vector<ggml_tensor *> ops = { g, u };
        if (with_bias) {
            tbg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
            tbu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
            g = ggml_add(ctx, g, tbg);
            u = ggml_add(ctx, u, tbu);
            ops.push_back(g);
            ops.push_back(u);
        }
        ggml_tensor * glu = ggml_swiglu_split(ctx, g, u);
        ops.push_back(glu);
        results.push_back(glu);
        return ops;
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twg, gate_c.data.data(), 0, gate_c.data.size());
        ggml_backend_tensor_set(twu, up_c.data.data(),   0, up_c.data.size());
        ggml_backend_tensor_set(tx,  x0.data(), 0, x0.size() * sizeof(float));
        if (with_bias) {
            ggml_backend_tensor_set(tbg, bg.data(), 0, bg.size() * sizeof(float));
            ggml_backend_tensor_set(tbu, bu.data(), 0, bu.size() * sizeof(float));
        }
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 4, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 4, "%s: run failed (res=%d)", label, res);

    const double tol = br.is_cpu ? 1e-5 : 3e-3;
    double err = 0.0;
    for (int iter = 0; iter < 4; ++iter) {
        const std::vector<float> & ref = (iter >= 2) ? ref1 : ref0;
        const double e = rel_err(outs[iter].data(), ref.data(), ref.size());
        err = std::max(err, e);
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s iter=%d: rel_err = %.3e >= %.1e", label, iter, e, tol);
    }
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = outs[3];
    } else if (!br.is_cpu && cpu_ref) {
        const double e_cpu = rel_err(outs[3].data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
    }
    printf("  [PASS] %s rel_err = %.2e (4 iters w/ graph)\n", label, err);
    return true;
}

static bool test_ftq_glu_zero_limit(
        const backend_run & br,
        const ftq_case & gate_c,
        const ftq_case & up_c,
        bool clamp_op,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT(gate_c.K == up_c.K && gate_c.N == up_c.N, "gate/up shape mismatch");
    std::mt19937 rng(3251 + (clamp_op ? 17u : 0u));

    const int64_t K = gate_c.K;
    const int64_t N = gate_c.N;

    std::vector<float> x(K);
    fill_rand(x, rng);

    std::vector<float> rg, ru;
    if (!ref_mul_mat(gate_c, x, 1, rg) || !ref_mul_mat(up_c, x, 1, ru)) {
        return false;
    }
    std::vector<float> ref(N, 0.0f);
    if (!clamp_op) {
        for (int64_t i = 0; i < N; ++i) {
            const float gx = std::min(rg[i], 0.0f);
            ref[i] = gx / (1.0f + std::exp(1.702f * (-gx)));
        }
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s GLU_%s(limit=0) %-14s",
             br.name, clamp_op ? "SWIGLU_CLAMP" : "SWIGLU_OAI  ", gate_c.name.c_str());

    ggml_tensor * twg = nullptr, * twu = nullptr, * tx = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twg = ftq_new_tensor(ctx_w, gate_c);
        twu = ftq_new_tensor(ctx_w, up_c);
        tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * g = ggml_mul_mat(ctx, twg, tx);
        ggml_tensor * u = ggml_mul_mat(ctx, twu, tx);
        ggml_tensor * glu = clamp_op ? ggml_swiglu_clamp(ctx, g, u, 0.0f)
                                     : ggml_swiglu_oai(ctx, g, u, 1.702f, 0.0f);
        results.push_back(glu);
        return std::vector<ggml_tensor *>{ g, u, glu };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twg, gate_c.data.data(), 0, gate_c.data.size());
        ggml_backend_tensor_set(twu, up_c.data.data(),   0, up_c.data.size());
        ggml_backend_tensor_set(tx,  x.data(), 0, x.size() * sizeof(float));
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 1, "%s: run failed (res=%d)", label, res);

    const double tol = br.is_cpu ? 1e-5 : 3e-3;
    if (clamp_op) {
        double max_abs = 0.0;
        for (float v : outs[0]) {
            TEST_ASSERT(std::isfinite(v), "%s: non-finite output", label);
            max_abs = std::max(max_abs, (double) std::fabs(v));
        }
        TEST_ASSERT(max_abs <= 1e-6, "%s: max_abs = %.3e > 1e-6", label, max_abs);
        printf("  [PASS] %s max_abs = %.2e\n", label, max_abs);
    } else {
        const double e = rel_err(outs[0].data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s: rel_err = %.3e >= %.1e", label, e, tol);
        if (br.is_cpu && cpu_ref) {
            *cpu_ref = outs[0];
        } else if (!br.is_cpu && cpu_ref && !cpu_ref->empty()) {
            const double e_cpu = rel_err(outs[0].data(), cpu_ref->data(), cpu_ref->size());
            TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
        }
        printf("  [PASS] %s rel_err = %.2e\n", label, e);
    }
    return true;
}

static bool test_ftq_fused_packed_glu(
        const backend_run & br,
        const ftq_case & c,
        int64_t n_tokens,
        int64_t top_k,
        bool swapped,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT((c.N % 2) == 0 && c.n_exp >= top_k, "packed GLU case shape/experts invalid");
    std::mt19937 rng(3301 + (uint32_t) n_tokens + (swapped ? 77u : 0u));

    const int64_t out_rows = c.N / 2;
    std::vector<float> x0(c.K * n_tokens), x1(c.K * n_tokens);
    fill_rand(x0, rng);
    fill_rand(x1, rng);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> perm(c.n_exp);
        for (int64_t e = 0; e < c.n_exp; ++e) {
            perm[e] = (int32_t) e;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) {
            ids[t * top_k + s] = perm[s];
        }
    }

    auto compute_ref = [&](const std::vector<float> & x, std::vector<float> & out) {
        out.assign(out_rows * top_k * n_tokens, 0.0f);
        std::vector<float> tmp_row(c.N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                if (!ftq_case_view(c, ids[t * top_k + s], ft)) {
                    return false;
                }
                TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * c.K, tmp_row.data()) == FTQ_OK, "ref gemv");
                const float * gate_p = tmp_row.data() + (swapped ? out_rows : 0);
                const float * up_p   = tmp_row.data() + (swapped ? 0 : out_rows);
                float * dst_p = out.data() + (t * top_k + s) * out_rows;
                for (int64_t r = 0; r < out_rows; ++r) {
                    dst_p[r] = ftq_silu(gate_p[r]) * up_p[r];
                }
            }
        }
        return true;
    };
    std::vector<float> ref0, ref1;
    if (!compute_ref(x0, ref0) || !compute_ref(x1, ref1)) {
        return false;
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s FUSED MOE_PACKED_GLU%s T=%" PRId64 " top_k=%" PRId64,
             br.name, swapped ? "(S)" : "   ", n_tokens, top_k);

    ggml_tensor * tw = nullptr, * tx = nullptr, * tids = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        tw   = ftq_new_tensor(ctx_w, c);
        tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
        tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm  = ggml_mul_mat_id(ctx, tw, tx, tids);
        ggml_tensor * glu = swapped ? ggml_swiglu_swapped(ctx, mm) : ggml_swiglu(ctx, mm);
        results.push_back(glu);
        return std::vector<ggml_tensor *>{ mm, glu };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(tw,   c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx,   x0.data(),     0, x0.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(),    0, ids.size() * sizeof(int32_t));
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 4, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 4, "%s: run failed (res=%d)", label, res);

    const double tol = ftq_gpu_moe_tol(br, n_tokens, top_k);
    double err = 0.0;
    for (int iter = 0; iter < 4; ++iter) {
        const std::vector<float> & ref = (iter >= 2) ? ref1 : ref0;
        const double e = rel_err(outs[iter].data(), ref.data(), ref.size());
        err = std::max(err, e);
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s iter=%d: rel_err = %.3e >= %.1e", label, iter, e, tol);
    }
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = outs[3];
    } else if (!br.is_cpu && cpu_ref) {
        const double e_cpu = rel_err(outs[3].data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
    }
    printf("  [PASS] %s rel_err = %.2e (4 iters w/ graph)\n", label, err);
    return true;
}

static bool test_ftq_fused_moe_glu_add_id(
        const backend_run & br,
        const ftq_case & gate_c,
        const ftq_case & up_c,
        int64_t n_tokens,
        int64_t top_k,
        bool with_bias,
        bool edge_ids,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT(gate_c.K == up_c.K && gate_c.N == up_c.N && gate_c.n_exp == up_c.n_exp, "MoE gate/up mismatch");
    std::mt19937 rng(3401 + (uint32_t) n_tokens + (with_bias ? 31u : 0u) + (edge_ids ? 99u : 0u));

    const int64_t K     = gate_c.K;
    const int64_t N     = gate_c.N;
    const int64_t n_exp = gate_c.n_exp;

    std::vector<float> x0(K * n_tokens), x1(K * n_tokens), bg(N * n_exp), bu(N * n_exp);
    fill_rand(x0, rng);
    fill_rand(x1, rng);
    fill_rand(bg, rng);
    fill_rand(bu, rng);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            if (edge_ids && t == 0 && s == 0) {
                ids[t * top_k + s] = -1;
            } else {
                ids[t * top_k + s] = (int32_t) ((t * 3 + s) % n_exp);
            }
        }
    }

    auto compute_ref = [&](const std::vector<float> & x, std::vector<float> & out) {
        out.assign(N * top_k * n_tokens, 0.0f);
        std::vector<float> rg(N), ru(N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                const int32_t eid = ids[t * top_k + s];
                if (eid < 0) {
                    continue;
                }
                ftq_tensor ftg{}, ftu{};
                if (!ftq_case_view(gate_c, eid, ftg) || !ftq_case_view(up_c, eid, ftu)) {
                    return false;
                }
                TEST_ASSERT(test_ftq_gemv_f32(&ftg, x.data() + t * K, rg.data()) == FTQ_OK, "ref gate");
                TEST_ASSERT(test_ftq_gemv_f32(&ftu, x.data() + t * K, ru.data()) == FTQ_OK, "ref up");
                float * dst_p = out.data() + (t * top_k + s) * N;
                for (int64_t r = 0; r < N; ++r) {
                    const float gv = rg[r] + (with_bias ? bg[eid * N + r] : 0.0f);
                    const float uv = ru[r] + (with_bias ? bu[eid * N + r] : 0.0f);
                    dst_p[r] = ftq_silu(gv) * uv;
                }
            }
        }
        return true;
    };
    std::vector<float> ref0, ref1;
    if (!compute_ref(x0, ref0) || !compute_ref(x1, ref1)) {
        return false;
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s FUSED MOE_SWIGLU_SPLIT%s T=%" PRId64 " top_k=%" PRId64 "%s",
             br.name, with_bias ? "+ADD_ID" : "       ", n_tokens, top_k, edge_ids ? " edge" : "");

    ggml_tensor * twg = nullptr, * twu = nullptr, * tx = nullptr, * tids = nullptr, * tbg = nullptr, * tbu = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twg  = ftq_new_tensor(ctx_w, gate_c);
        twu  = ftq_new_tensor(ctx_w, up_c);
        tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tokens);
        tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * g = ggml_mul_mat_id(ctx, twg, tx, tids);
        ggml_tensor * u = ggml_mul_mat_id(ctx, twu, tx, tids);
        std::vector<ggml_tensor *> ops = { g, u };
        if (with_bias) {
            tbg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
            tbu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
            g = ggml_add_id(ctx, g, tbg, tids);
            u = ggml_add_id(ctx, u, tbu, tids);
            ops.push_back(g);
            ops.push_back(u);
        }
        ggml_tensor * glu = ggml_swiglu_split(ctx, g, u);
        ops.push_back(glu);
        results.push_back(glu);
        return ops;
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twg,  gate_c.data.data(), 0, gate_c.data.size());
        ggml_backend_tensor_set(twu,  up_c.data.data(),   0, up_c.data.size());
        ggml_backend_tensor_set(tx,   x0.data(), 0, x0.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        if (with_bias) {
            ggml_backend_tensor_set(tbg, bg.data(), 0, bg.size() * sizeof(float));
            ggml_backend_tensor_set(tbu, bu.data(), 0, bu.size() * sizeof(float));
        }
    };
    auto reupload = [&](int iter) {
        if (iter == 2) {
            ggml_backend_tensor_set(tx, x1.data(), 0, x1.size() * sizeof(float));
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, reupload, 4, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 4, "%s: run failed (res=%d)", label, res);

    const double tol = ftq_gpu_moe_tol(br, n_tokens, top_k);
    double err = 0.0;
    for (int iter = 0; iter < 4; ++iter) {
        const std::vector<float> & ref = (iter >= 2) ? ref1 : ref0;
        const double e = rel_err(outs[iter].data(), ref.data(), ref.size());
        err = std::max(err, e);
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s iter=%d: rel_err = %.3e >= %.1e", label, iter, e, tol);
    }
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = outs[3];
    } else if (!br.is_cpu && cpu_ref) {
        const double e_cpu = rel_err(outs[3].data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
    }
    printf("  [PASS] %s rel_err = %.2e (4 iters w/ graph)\n", label, err);
    return true;
}

static bool test_ftq_fused_view_glu(
        const backend_run & br,
        const ftq_case & c,
        int64_t n_tokens,
        int64_t top_k,
        bool swapped) {
    TEST_ASSERT((c.N % 2) == 0 && c.n_exp >= top_k, "view GLU case invalid");
    std::mt19937 rng(3451 + (uint32_t) n_tokens + (swapped ? 19u : 0u));
    const int64_t out_rows = c.N / 2;
    std::vector<float> x(c.K * n_tokens);
    fill_rand(x, rng);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> perm(c.n_exp);
        for (int64_t e = 0; e < c.n_exp; ++e) perm[e] = (int32_t) e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = perm[s];
    }

    std::vector<float> ref(out_rows * top_k * n_tokens, 0.0f);
    {
        std::vector<float> tmp_row(c.N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                if (!ftq_case_view(c, ids[t * top_k + s], ft)) return false;
                TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * c.K, tmp_row.data()) == FTQ_OK, "ref gemv");
                const float * gate_p = tmp_row.data() + (swapped ? out_rows : 0);
                const float * up_p   = tmp_row.data() + (swapped ? 0 : out_rows);
                float * dst_p = ref.data() + (t * top_k + s) * out_rows;
                for (int64_t r = 0; r < out_rows; ++r) dst_p[r] = ftq_silu(gate_p[r]) * up_p[r];
            }
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * tw   = ftq_new_tensor(ctx_w, c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "view GLU buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

    ggml_tensor * tx     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
    ggml_tensor * tids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * mm     = ggml_mul_mat_id(ctx, tw, tx, tids);
    const size_t gate_offs = swapped ? (size_t) out_rows * mm->nb[0] : 0u;
    const size_t up_offs   = swapped ? 0u : (size_t) out_rows * mm->nb[0];
    ggml_tensor * gate_v = ggml_view_3d(ctx, mm, out_rows, mm->ne[1], mm->ne[2], mm->nb[1], mm->nb[2], gate_offs);
    ggml_tensor * up_v   = ggml_view_3d(ctx, mm, out_rows, mm->ne[1], mm->ne[2], mm->nb[1], mm->nb[2], up_offs);
    ggml_tensor * glu    = ggml_swiglu_split(ctx, gate_v, up_v);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
    TEST_ASSERT(buf != nullptr, "view GLU buf");
    ggml_backend_tensor_set(tx,   x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
    const size_t mm_elems = (size_t) ggml_nelements(mm);
    const std::vector<float> sentinel(mm_elems, 12345.0f);
    ggml_backend_tensor_set(mm, sentinel.data(), 0, sentinel.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, glu);
    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "view GLU compute");

    std::vector<float> mm_out(mm_elems), glu_out((size_t) ggml_nelements(glu));
    ggml_backend_tensor_get(mm,  mm_out.data(),  0, mm_out.size() * sizeof(float));
    ggml_backend_tensor_get(glu, glu_out.data(), 0, glu_out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    bool mm_untouched = true;
    for (float v : mm_out) {
        if (v != 12345.0f) { mm_untouched = false; break; }
    }
    if (!br.is_cpu && (c.flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) == 0u) {
        TEST_ASSERT(mm_untouched, "%s view+SWIGLU_SPLIT T=%" PRId64 " was not fused!", br.name, n_tokens);
    }
    const double tol = br.is_cpu ? 1e-5 : 1.5e-2;
    const double e = rel_err(glu_out.data(), ref.data(), ref.size());
    TEST_ASSERT(std::isfinite(e) && e < tol, "%s view+SWIGLU_SPLIT T=%" PRId64 ": rel_err=%.3e >= %.1e", br.name, n_tokens, e, tol);
    printf("  [PASS] %-8s VIEW+SWIGLU_SPLIT%s T=%" PRId64 " fused=%d rel_err=%.2e\n",
           br.name, swapped ? "(S)" : "   ", n_tokens, (int) mm_untouched, e);
    return true;
}

static bool test_ftq_fused_situ(
        const backend_run & br,
        const ftq_case & c,
        int64_t n_tokens,
        int64_t top_k,
        float beta,
        float lb,
        bool swapped) {
    TEST_ASSERT((c.N % 2) == 0 && c.n_exp >= top_k, "SITU case invalid");
    std::mt19937 rng(3481 + (uint32_t) n_tokens + (lb > 0.0f ? 11u : 0u) + (swapped ? 23u : 0u));
    const int64_t out_rows = c.N / 2;
    std::vector<float> x(c.K * n_tokens);
    fill_rand(x, rng);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> perm(c.n_exp);
        for (int64_t e = 0; e < c.n_exp; ++e) perm[e] = (int32_t) e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = perm[s];
    }

    std::vector<float> ref(out_rows * top_k * n_tokens, 0.0f);
    {
        std::vector<float> tmp_row(c.N);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                if (!ftq_case_view(c, ids[t * top_k + s], ft)) return false;
                TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * c.K, tmp_row.data()) == FTQ_OK, "ref gemv");
                const float * gate_p = tmp_row.data() + (swapped ? out_rows : 0);
                const float * up_p   = tmp_row.data() + (swapped ? 0 : out_rows);
                float * dst_p = ref.data() + (t * top_k + s) * out_rows;
                for (int64_t r = 0; r < out_rows; ++r) {
                    const float g = gate_p[r];
                    const float u = up_p[r];
                    const float act = (beta * std::tanh(g / beta)) * (1.0f / (1.0f + std::exp(-g)));
                    const float lin = (lb > 0.0f) ? (lb * std::tanh(u / lb)) : u;
                    dst_p[r] = act * lin;
                }
            }
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * tw   = ftq_new_tensor(ctx_w, c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "SITU buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

    ggml_tensor * tx     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, n_tokens);
    ggml_tensor * tids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * mm     = ggml_mul_mat_id(ctx, tw, tx, tids);
    const size_t gate_offs = swapped ? (size_t) out_rows * mm->nb[0] : 0u;
    const size_t up_offs   = swapped ? 0u : (size_t) out_rows * mm->nb[0];
    ggml_tensor * gate_v = ggml_view_3d(ctx, mm, out_rows, mm->ne[1], mm->ne[2], mm->nb[1], mm->nb[2], gate_offs);
    ggml_tensor * up_v   = ggml_view_3d(ctx, mm, out_rows, mm->ne[1], mm->ne[2], mm->nb[1], mm->nb[2], up_offs);
    ggml_tensor * act    = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate_v, 1.0f / beta)), beta);
    act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate_v));
    if (lb > 0.0f) {
        up_v = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up_v, 1.0f / lb)), lb);
    }
    ggml_tensor * situ = ggml_mul(ctx, act, up_v);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
    TEST_ASSERT(buf != nullptr, "SITU buf");
    ggml_backend_tensor_set(tx,   x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
    const size_t mm_elems = (size_t) ggml_nelements(mm);
    const std::vector<float> sentinel(mm_elems, 12345.0f);
    ggml_backend_tensor_set(mm, sentinel.data(), 0, sentinel.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, situ);
    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "SITU compute");

    std::vector<float> mm_out(mm_elems), situ_out((size_t) ggml_nelements(situ));
    ggml_backend_tensor_get(mm,   mm_out.data(),   0, mm_out.size() * sizeof(float));
    ggml_backend_tensor_get(situ, situ_out.data(), 0, situ_out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    bool mm_untouched = true;
    for (float v : mm_out) {
        if (v != 12345.0f) { mm_untouched = false; break; }
    }
    if (!br.is_cpu && (c.flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) == 0u) {
        TEST_ASSERT(mm_untouched, "%s MOE SITU lb=%.1f T=%" PRId64 " was not fused!", br.name, lb, n_tokens);
    }
    const double tol = br.is_cpu ? 1e-5 : 1.5e-2;
    const double e = rel_err(situ_out.data(), ref.data(), ref.size());
    TEST_ASSERT(std::isfinite(e) && e < tol, "%s MOE SITU lb=%.1f T=%" PRId64 ": rel_err=%.3e >= %.1e",
                br.name, lb, n_tokens, e, tol);
    printf("  [PASS] %-8s VIEW+SITU%s lb=%.1f T=%" PRId64 " fused=%d rel_err=%.2e\n",
           br.name, swapped ? "(S)" : "   ", lb, n_tokens, (int) mm_untouched, e);
    return true;
}

static bool test_vk_ftq_fusion_contracts(
        const backend_run & br,
        const ftq_case & dense_c,
        const ftq_case & dense_up_c,
        const ftq_case & moe_c,
        const ftq_case & moe_up_c,
        const ftq_case & packed_c) {
    if (br.is_cpu) {
        return true;
    }
    const bool is_vk = std::strncmp(br.name, "Vulkan", 6) == 0;
    const float sentinel_val = 12345.0f;
    auto check_fused_mm_untouched = [&](const std::vector<float> & mm_out, const char * op_tag) -> bool {
        for (float v : mm_out) {
            if (v != sentinel_val) {
                fprintf(stderr, "FAIL: %s %s was NOT fused (intermediate mm buffer overwritten)\n", br.name, op_tag);
                return false;
            }
        }
        return true;
    };

    // 1. MUL_MAT + ADD (1D broadcast, B=4; Vulkan supports 1D broadcast at B > 1)
    if (is_vk) {
        const int64_t K = dense_c.K, N = dense_c.N, B = 4;
        std::mt19937 rng(7101);
        std::vector<float> x(K * B), b(N), ref(N * B);
        fill_rand(x, rng);
        fill_rand(b, rng);
        ref_mul_mat(dense_c, x, B, ref);
        for (int64_t r = 0; r < B; ++r) {
            for (int64_t i = 0; i < N; ++i) {
                ref[r * N + i] += b[i];
            }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, dense_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, dense_c.data.data(), 0, dense_c.data.size());
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
        ggml_tensor * tb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * mm  = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * add = ggml_add(ctx, mm, tb);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tb, b.data(), 0, b.size() * sizeof(float));
        std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
        ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s BCAST ADD compute", br.name);
        std::vector<float> mm_out(sent.size()), out((size_t) ggml_nelements(add));
        ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(add, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        TEST_ASSERT(check_fused_mm_untouched(mm_out, "MM+ADD(BCAST)"), "%s BCAST ADD not fused", br.name);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 1e-4, "%s BCAST ADD err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK MM+ADD(BCAST)       fused=1 rel_err=%.2e\n", br.name, e);
    }

    // 2. MUL_MAT_ID + ADD_ID (EXPERT)
    {
        const int64_t K = moe_c.K, N = moe_c.N, E = moe_c.n_exp, top_k = 4, T = 2;
        std::mt19937 rng(7102);
        std::vector<float> x(K * T), b(N * E), ref(N * top_k * T);
        fill_rand(x, rng); fill_rand(b, rng);
        std::vector<int32_t> ids(top_k * T);
        for (int64_t t = 0; t < T; ++t) for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = (int32_t) ((t + s) % E);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                int32_t e = ids[t * top_k + s];
                ftq_tensor ft{};
                TEST_ASSERT(ftq_case_view(moe_c, e, ft), "view");
                TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * K, ref.data() + (t * top_k + s) * N) == FTQ_OK, "gemv");
                for (int64_t r = 0; r < N; ++r) ref[(t * top_k + s) * N + r] += b[e * N + r];
            }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, moe_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, moe_c.data.data(), 0, moe_c.data.size());
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, T);
        ggml_tensor * tb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, E);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        ggml_tensor * add  = ggml_add_id(ctx, mm, tb, tids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tb, b.data(), 0, b.size() * sizeof(float));
        std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
        ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s ADD_ID compute", br.name);
        std::vector<float> mm_out(sent.size()), out((size_t) ggml_nelements(add));
        ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(add, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        TEST_ASSERT(check_fused_mm_untouched(mm_out, "MM_ID+ADD_ID"), "%s ADD_ID not fused", br.name);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s ADD_ID err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK MM_ID+ADD_ID        fused=1 rel_err=%.2e\n", br.name, e);
    }

    // 3. DUAL_GLU (dense)
    {
        const int64_t K = dense_c.K, N = dense_c.N;
        std::mt19937 rng(7103);
        std::vector<float> x(K), rg, ru, ref(N);
        fill_rand(x, rng);
        ref_mul_mat(dense_c, x, 1, rg);
        ref_mul_mat(dense_up_c, x, 1, ru);
        for (int64_t r = 0; r < N; ++r) ref[r] = ftq_silu(rg[r]) * ru[r];
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * twg = ftq_new_tensor(ctx_w, dense_c);
        ggml_tensor * twu = ftq_new_tensor(ctx_w, dense_up_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(twg, dense_c.data.data(), 0, dense_c.data.size());
        ggml_backend_tensor_set(twu, dense_up_c.data.data(), 0, dense_up_c.data.size());
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * mg  = ggml_mul_mat(ctx, twg, tx);
        ggml_tensor * mu  = ggml_mul_mat(ctx, twu, tx);
        ggml_tensor * glu = ggml_swiglu_split(ctx, mg, mu);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        std::vector<float> sent((size_t) ggml_nelements(mg), sentinel_val);
        ggml_backend_tensor_set(mg, sent.data(), 0, sent.size() * sizeof(float));
        ggml_backend_tensor_set(mu, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s DUAL_GLU compute", br.name);
        std::vector<float> mg_out(sent.size()), mu_out(sent.size()), out((size_t) ggml_nelements(glu));
        ggml_backend_tensor_get(mg, mg_out.data(), 0, mg_out.size() * sizeof(float));
        ggml_backend_tensor_get(mu, mu_out.data(), 0, mu_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        TEST_ASSERT(check_fused_mm_untouched(mg_out, "DUAL_GLU gate") &&
                    check_fused_mm_untouched(mu_out, "DUAL_GLU up"), "%s DUAL_GLU not fused", br.name);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s DUAL_GLU err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK DUAL_GLU            fused=1 rel_err=%.2e\n", br.name, e);
    }

    // 4. MOE_WEIGHTED_REDUCE (both sequential VIEW-first and interleaved VIEW+ADD DFS orders, with/without residual;
    // unrotated packed_c satisfies all GPU MOE_WEIGHTED_REDUCE caps)
    for (int interleaved = 0; interleaved < 2; ++interleaved) {
        for (int with_res = 0; with_res < 2; ++with_res) {
            const int64_t K = packed_c.K, N = packed_c.N, E = packed_c.n_exp, top_k = 4, T = 2;
            std::mt19937 rng(7104 + (uint32_t) (interleaved * 2 + with_res));
            std::vector<float> x(K * T), probs(top_k * T), res(N * T, 0.0f), ref(N * T, 0.0f);
            fill_rand(x, rng);
            fill_rand(probs, rng);
            if (with_res) {
                fill_rand(res, rng);
            }
            std::vector<int32_t> ids(top_k * T);
            for (int64_t t = 0; t < T; ++t) for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = (int32_t) ((t + s) % E);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < N; ++r) ref[t * N + r] = res[t * N + r];
                std::vector<float> tmp(N);
                for (int64_t s = 0; s < top_k; ++s) {
                    ftq_tensor ft{};
                    TEST_ASSERT(ftq_case_view(packed_c, ids[t * top_k + s], ft), "view");
                    TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * K, tmp.data()) == FTQ_OK, "gemv");
                    const float p = probs[t * top_k + s];
                    for (int64_t r = 0; r < N; ++r) ref[t * N + r] += tmp[r] * p;
                }
            }
            ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw = ftq_new_tensor(ctx_w, packed_c);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, packed_c.data.data(), 0, packed_c.data.size());
            ggml_tensor * tx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * tids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, T);
            ggml_tensor * tprob = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, top_k, T);
            ggml_tensor * tres  = with_res ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T) : nullptr;
            ggml_tensor * mm    = ggml_mul_mat_id(ctx, tw, tx, tids);
            ggml_tensor * mul   = ggml_mul(ctx, mm, tprob);
            ggml_cgraph * gf    = ggml_new_graph(ctx);
            ggml_tensor * acc   = nullptr;
            if (interleaved) {
                acc = ggml_view_2d(ctx, mul, N, T, mul->nb[2], 0);
                for (int64_t s = 1; s < top_k; ++s) {
                    ggml_tensor * v = ggml_view_2d(ctx, mul, N, T, mul->nb[2], (size_t) s * mul->nb[1]);
                    acc = ggml_add(ctx, acc, v);
                }
            } else {
                ggml_build_forward_expand(gf, mul);
                std::vector<ggml_tensor *> vs((size_t) top_k, nullptr);
                for (int64_t s = 0; s < top_k; ++s) {
                    vs[(size_t) s] = ggml_view_2d(ctx, mul, N, T, mul->nb[2], (size_t) s * mul->nb[1]);
                    ggml_build_forward_expand(gf, vs[(size_t) s]);
                }
                acc = vs[0];
                for (int64_t s = 1; s < top_k; ++s) {
                    acc = ggml_add(ctx, acc, vs[(size_t) s]);
                    ggml_build_forward_expand(gf, acc);
                }
            }
            ggml_tensor * dst = with_res ? ggml_add(ctx, acc, tres) : acc;
            ggml_build_forward_expand(gf, dst);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(tprob, probs.data(), 0, probs.size() * sizeof(float));
            if (tres) {
                ggml_backend_tensor_set(tres, res.data(), 0, res.size() * sizeof(float));
            }
            std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
            ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s MOE_WEIGHTED_REDUCE compute", br.name);
            std::vector<float> mm_out(sent.size()), out((size_t) ggml_nelements(dst));
            ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
            char tag[64];
            snprintf(tag, sizeof(tag), "MOE_WEIGHTED_REDUCE(%s,%s)", interleaved ? "interleaved" : "seq", with_res ? "res" : "nores");
            TEST_ASSERT(check_fused_mm_untouched(mm_out, tag), "%s %s not fused", br.name, tag);
            double e = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s %s err=%.3e", br.name, tag, e);
            printf("  [PASS] %-8s FUSION_CHECK %-36s fused=1 rel_err=%.2e\n", br.name, tag, e);
        }
    }

    // 5. PACKED_GLU (direct)
    {
        const int64_t K = packed_c.K, N = packed_c.N, out_rows = N / 2, top_k = 4, T = 2;
        std::mt19937 rng(7105);
        std::vector<float> x(K * T), ref(out_rows * top_k * T);
        fill_rand(x, rng);
        std::vector<int32_t> ids(top_k * T);
        for (int64_t t = 0; t < T; ++t) for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = (int32_t) ((t + s) % packed_c.n_exp);
        std::vector<float> tmp(N);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                TEST_ASSERT(ftq_case_view(packed_c, ids[t * top_k + s], ft), "view");
                TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * K, tmp.data()) == FTQ_OK, "gemv");
                for (int64_t r = 0; r < out_rows; ++r) ref[(t * top_k + s) * out_rows + r] = ftq_silu(tmp[r]) * tmp[out_rows + r];
            }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, packed_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, packed_c.data.data(), 0, packed_c.data.size());
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, T);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        ggml_tensor * glu  = ggml_swiglu(ctx, mm);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
        ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s PACKED_GLU compute", br.name);
        std::vector<float> mm_out(sent.size()), out((size_t) ggml_nelements(glu));
        ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        TEST_ASSERT(check_fused_mm_untouched(mm_out, "PACKED_GLU"), "%s PACKED_GLU not fused", br.name);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s PACKED_GLU err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK PACKED_GLU          fused=1 rel_err=%.2e\n", br.name, e);
    }

    // 6. B2 regression: MOE_WEIGHTED_REDUCE must NOT consume an interior partial sum as residual.
    {
        const int64_t K = packed_c.K, N = packed_c.N, E = packed_c.n_exp, top_k = 3, T = 1;
        std::mt19937 rng(7106);
        std::vector<float> x(K * T), probs(top_k * T), ref(N * T, 0.0f);
        fill_rand(x, rng); fill_rand(probs, rng);
        std::vector<int32_t> ids(top_k * T);
        for (int64_t s = 0; s < top_k; ++s) ids[s] = (int32_t) (s % E);
        std::vector<std::vector<float>> ev(top_k, std::vector<float>(N));
        for (int64_t s = 0; s < top_k; ++s) {
            ftq_tensor ft{};
            TEST_ASSERT(ftq_case_view(packed_c, ids[s], ft), "view");
            TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data(), ev[s].data()) == FTQ_OK, "gemv");
            for (int64_t r = 0; r < N; ++r) ev[s][r] *= probs[s];
        }
        for (int64_t r = 0; r < N; ++r) {
            const float a = ev[0][r] + ev[1][r];
            const float b = a + ev[2][r];
            ref[r] = b + a;
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, packed_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, packed_c.data.data(), 0, packed_c.data.size());
        ggml_tensor * tx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * tids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, T);
        ggml_tensor * tprob = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, top_k, T);
        ggml_tensor * mm    = ggml_mul_mat_id(ctx, tw, tx, tids);
        ggml_tensor * mul   = ggml_mul(ctx, mm, tprob);
        ggml_tensor * v0    = ggml_view_2d(ctx, mul, N, T, mul->nb[2], 0);
        ggml_tensor * v1    = ggml_view_2d(ctx, mul, N, T, mul->nb[2], (size_t) 1 * mul->nb[1]);
        ggml_tensor * v2    = ggml_view_2d(ctx, mul, N, T, mul->nb[2], (size_t) 2 * mul->nb[1]);
        ggml_tensor * a     = ggml_add(ctx, v0, v1);
        ggml_tensor * b     = ggml_add(ctx, a, v2);
        ggml_tensor * dst   = ggml_add(ctx, b, a);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tprob, probs.data(), 0, probs.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s MOE_REDUCE interior res compute", br.name);
        std::vector<float> out((size_t) ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s MOE_REDUCE interior res err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK MOE_REDUCE_INT_RES        rel_err=%.2e\n", br.name, e);
    }

    // 7. N2 regression: EXT_UP_GLU { MUL_MAT, VIEW, CONT, GLU } must fuse cleanly.
    {
        const int64_t K = dense_c.K, N = dense_c.N;
        std::mt19937 rng(7107);
        std::vector<float> x(K), ext_up(N), rg, ref(N);
        fill_rand(x, rng);
        fill_rand(ext_up, rng);
        ref_mul_mat(dense_c, x, 1, rg);
        for (int64_t r = 0; r < N; ++r) ref[r] = ftq_silu(rg[r]) * ext_up[r];
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, dense_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, dense_c.data.data(), 0, dense_c.data.size());
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * te  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * mm  = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * vw  = ggml_view_2d(ctx, te, N, 1, te->nb[1], 0);
        ggml_tensor * c_u = ggml_cont(ctx, vw);
        ggml_tensor * glu = ggml_swiglu_split(ctx, mm, c_u);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(te, ext_up.data(), 0, ext_up.size() * sizeof(float));
        std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
        ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s EXT_UP_GLU view compute", br.name);
        std::vector<float> mm_out(sent.size()), out((size_t) ggml_nelements(glu));
        ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(buf_w); ggml_free(ctx); ggml_free(ctx_w);
        TEST_ASSERT(check_fused_mm_untouched(mm_out, "EXT_UP_GLU(VIEW)"), "%s EXT_UP_GLU(VIEW) not fused", br.name);
        double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < 3e-3, "%s EXT_UP_GLU(VIEW) err=%.3e", br.name, e);
        printf("  [PASS] %-8s FUSION_CHECK EXT_UP_GLU(VIEW)    fused=1 rel_err=%.2e\n", br.name, e);
    }

    (void) moe_up_c;
    return true;
}

static bool test_ftq_fused_gallocr(const backend_run & br, const ftq_case & dense_c, const ftq_case & moe_packed_c) {
    // Exercise ggml_gallocr buffer reuse (e.g. residual buffer shared with dst) + graph_optimize + CUDA Graph replay
    std::mt19937 rng(3501);
    std::vector<float> xd(dense_c.K), bd(dense_c.N), xm(moe_packed_c.K * 2);
    fill_rand(xd, rng);
    fill_rand(bd, rng);
    fill_rand(xm, rng);
    const int64_t top_k = 8;
    const int64_t n_tokens = 2;
    const int64_t out_rows = moe_packed_c.N / 2;
    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            ids[t * top_k + s] = (int32_t) ((t + s) % moe_packed_c.n_exp);
        }
    }

    std::vector<float> ref_d;
    if (!ref_mul_mat_add_vec(dense_c, xd, bd, ref_d)) {
        return false;
    }
    std::vector<float> ref_m(out_rows * top_k * n_tokens, 0.0f);
    std::vector<float> tmp_row(moe_packed_c.N);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            ftq_tensor ft{};
            if (!ftq_case_view(moe_packed_c, ids[t * top_k + s], ft)) {
                return false;
            }
            TEST_ASSERT(test_ftq_gemv_f32(&ft, xm.data() + t * moe_packed_c.K, tmp_row.data()) == FTQ_OK, "ref gemv");
            for (int64_t r = 0; r < out_rows; ++r) {
                ref_m[(t * top_k + s) * out_rows + r] = ftq_silu(tmp_row[r]) * tmp_row[out_rows + r];
            }
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(ip);
    ggml_context * ctx_w = ggml_init(ip);

    ggml_tensor * twd  = ftq_new_tensor(ctx_w, dense_c);
    ggml_tensor * twm  = ftq_new_tensor(ctx_w, moe_packed_c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "gallocr buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(twd, dense_c.data.data(),      0, dense_c.data.size());
    ggml_backend_tensor_set(twm, moe_packed_c.data.data(), 0, moe_packed_c.data.size());

    ggml_tensor * txd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dense_c.K, 1);
    ggml_tensor * tbd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dense_c.N, 1);
    ggml_tensor * mmd  = ggml_mul_mat(ctx, twd, txd);
    ggml_tensor * outd = ggml_add(ctx, mmd, tbd);

    ggml_tensor * txm  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_packed_c.K, 1, n_tokens);
    ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * mmm  = ggml_mul_mat_id(ctx, twm, txm, tids);
    ggml_tensor * outm = ggml_swiglu(ctx, mmm);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, outd);
    ggml_build_forward_expand(gf, outm);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(br.backend));
    TEST_ASSERT(ggml_gallocr_alloc_graph(galloc, gf), "ggml_gallocr_alloc_graph");

    ggml_backend_tensor_set(txd,  xd.data(),  0, xd.size()  * sizeof(float));
    ggml_backend_tensor_set(tbd,  bd.data(),  0, bd.size()  * sizeof(float));
    ggml_backend_tensor_set(txm,  xm.data(),  0, xm.size()  * sizeof(float));
    ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));

    const double tol_d = ftq_gpu_dense_tol(br, 1);
    const double tol_m = ftq_gpu_moe_tol(br, n_tokens, top_k);
    double err_d = 0.0, err_m = 0.0;
    for (int iter = 0; iter < 4; ++iter) {
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "gallocr compute");
        std::vector<float> od(dense_c.N), om(out_rows * top_k * n_tokens);
        ggml_backend_tensor_get(outd, od.data(), 0, ggml_nbytes(outd));
        ggml_backend_tensor_get(outm, om.data(), 0, ggml_nbytes(outm));
        err_d = std::max(err_d, rel_err(od.data(), ref_d.data(), ref_d.size()));
        err_m = std::max(err_m, rel_err(om.data(), ref_m.data(), ref_m.size()));
        TEST_ASSERT(err_d < tol_d && err_m < tol_m, "%s gallocr iter=%d: rel_err = %.3e, %.3e", br.name, iter, err_d, err_m);
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    printf("  [PASS] %-8s FUSED GALLOCR (MM+ADD & MOE_PACKED_GLU) rel_err = %.2e, %.2e (4 iters w/ graph)\n",
           br.name, err_d, err_m);
    return true;
}

static bool test_reject_4d_noncanonical(const backend_run & br, const ftq_case & c) {
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w  = ftq_new_tensor(ctx, c);
    ggml_tensor * w4 = ggml_view_4d(ctx, w, c.K, c.N, 2, 2,
                                    0, c.blob_bytes, c.blob_bytes, 0);
    ggml_tensor * x  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, 1, 2, 2);
    ggml_tensor * mm = ggml_mul_mat(ctx, w4, x);
    const bool supported = ggml_backend_supports_op(br.backend, mm);
    ggml_free(ctx);
    TEST_ASSERT(!supported, "%s: non-canonical 4D view must be rejected", br.name);
    printf("  [PASS] %-8s 4D non-canonical view rejected\n", br.name);
    return true;
}

// Regression 1 (Codex H1): MUL_MAT_ID + plain ADD (both direct and + GLU) with mixed valid and id = -1 slots
static bool test_ftq_moe_plain_add_missing_slots(
        const backend_run & br,
        const ftq_case & c,
        const ftq_case & c_gate,
        int64_t n_tokens,
        int64_t top_k,
        bool full_bias,
        bool with_glu) {
    TEST_ASSERT(c.K == c_gate.K && c.N == c_gate.N && c.n_exp == c_gate.n_exp, "MoE plain ADD case mismatch");
    std::mt19937 rng(4601 + (uint32_t) n_tokens + (full_bias ? 13u : 0u) + (with_glu ? 37u : 0u));

    const int64_t K = c.K;
    const int64_t N = c.N;
    std::vector<float> x(K * n_tokens);
    fill_rand(x, rng);

    const int64_t bias_elems = full_bias ? (N * top_k * n_tokens) : N;
    std::vector<float> bu(bias_elems), bg(bias_elems);
    fill_rand(bu, rng);
    fill_rand(bg, rng);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            if ((t == 0 && s == 0) || (t % 2 == 1 && s == top_k - 1)) {
                ids[t * top_k + s] = -1;
            } else {
                ids[t * top_k + s] = (int32_t) ((t * 3 + s) % c.n_exp);
            }
        }
    }

    std::vector<float> ref(N * top_k * n_tokens, 0.0f);
    std::vector<float> ru(N), rg(N);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            const int32_t eid = ids[t * top_k + s];
            if (eid >= 0) {
                ftq_tensor ftu{}, ftg{};
                if (!ftq_case_view(c, eid, ftu)) {
                    return false;
                }
                TEST_ASSERT(test_ftq_gemv_f32(&ftu, x.data() + t * K, ru.data()) == FTQ_OK, "ref u");
                if (with_glu) {
                    if (!ftq_case_view(c_gate, eid, ftg)) {
                        return false;
                    }
                    TEST_ASSERT(test_ftq_gemv_f32(&ftg, x.data() + t * K, rg.data()) == FTQ_OK, "ref g");
                }
            } else {
                std::fill(ru.begin(), ru.end(), 0.0f);
                std::fill(rg.begin(), rg.end(), 0.0f);
            }
            const size_t boff = full_bias ? (size_t) (t * top_k + s) * N : 0u;
            float * dst_p = ref.data() + (t * top_k + s) * N;
            for (int64_t r = 0; r < N; ++r) {
                const float uv = ru[r] + bu[boff + r];
                if (with_glu) {
                    const float gv = rg[r] + bg[boff + r];
                    dst_p[r] = ftq_silu(gv) * uv;
                } else {
                    dst_p[r] = uv;
                }
            }
        }
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s MOE_PLAIN_ADD%s(%s) T=%" PRId64 " top_k=%" PRId64,
             br.name, with_glu ? "+GLU" : "    ", full_bias ? "full " : "bcast", n_tokens, top_k);

    ggml_tensor * twu = nullptr, * twg = nullptr, * tx = nullptr, * tids = nullptr, * tbu = nullptr, * tbg = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twu  = ftq_new_tensor(ctx_w, c);
        tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tokens);
        tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        tbu  = full_bias ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, top_k, n_tokens)
                         : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, 1, 1);
        ggml_tensor * mmu = ggml_mul_mat_id(ctx, twu, tx, tids);
        ggml_tensor * au  = ggml_add(ctx, mmu, tbu);
        std::vector<ggml_tensor *> ops = { mmu, au };
        if (with_glu) {
            twg = ftq_new_tensor(ctx_w, c_gate);
            tbg = full_bias ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, top_k, n_tokens)
                            : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, 1, 1);
            ggml_tensor * mmg = ggml_mul_mat_id(ctx, twg, tx, tids);
            ggml_tensor * ag  = ggml_add(ctx, mmg, tbg);
            ggml_tensor * glu = ggml_swiglu_split(ctx, ag, au);
            ops.push_back(mmg);
            ops.push_back(ag);
            ops.push_back(glu);
            results.push_back(glu);
        } else {
            results.push_back(au);
        }
        return ops;
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twu,  c.data.data(), 0, c.data.size());
        ggml_backend_tensor_set(tx,   x.data(),      0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(),    0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tbu,  bu.data(),     0, bu.size() * sizeof(float));
        if (with_glu) {
            ggml_backend_tensor_set(twg, c_gate.data.data(), 0, c_gate.data.size());
            ggml_backend_tensor_set(tbg, bg.data(),          0, bg.size() * sizeof(float));
        }
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 1, "%s: run failed (res=%d)", label, res);

    const double tol = ftq_gpu_moe_tol(br, n_tokens, top_k);
    double err = 0.0;
    if (!check_outputs(outs, ref, tol, label, err)) {
        return false;
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            if (ids[t * top_k + s] != -1) {
                continue;
            }
            const float * out_p = outs[0].data() + (t * top_k + s) * N;
            const float * ref_p = ref.data()     + (t * top_k + s) * N;
            for (int64_t r = 0; r < N; ++r) {
                TEST_ASSERT(std::fabs(out_p[r] - ref_p[r]) < 1e-5f,
                            "%s: id=-1 bias not preserved at (%" PRId64 ",%" PRId64 ",%" PRId64 "): got %g exp %g",
                            label, t, s, r, out_p[r], ref_p[r]);
            }
        }
    }
    printf("  [PASS] %s rel_err = %.2e (id=-1 bias preserved)\n", label, err);
    return true;
}

// Regression 2: Dual GLU with interior bias (gb = g + b, ub = u + gb, GLU(gb, ub))
static bool test_ftq_dual_glu_interior_bias(
        const backend_run & br,
        const ftq_case & gate_c,
        const ftq_case & up_c,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT(gate_c.K == up_c.K && gate_c.N == up_c.N, "interior bias shape mismatch");
    std::mt19937 rng(4701);

    const int64_t K = gate_c.K;
    const int64_t N = gate_c.N;
    std::vector<float> x(K), b(N);
    fill_rand(x, rng);
    fill_rand(b, rng);

    std::vector<float> rg, ru;
    if (!ref_mul_mat(gate_c, x, 1, rg) || !ref_mul_mat(up_c, x, 1, ru)) {
        return false;
    }
    std::vector<float> ref(N);
    for (int64_t i = 0; i < N; ++i) {
        const float gb = rg[i] + b[i];
        const float ub = ru[i] + gb;
        ref[i] = ftq_silu(gb) * ub;
    }

    char label[256];
    snprintf(label, sizeof(label), "%-8s DUAL_GLU interior_bias %-16s", br.name, gate_c.name.c_str());

    ggml_tensor * twg = nullptr, * twu = nullptr, * tx = nullptr, * tb = nullptr;
    auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
        twg = ftq_new_tensor(ctx_w, gate_c);
        twu = ftq_new_tensor(ctx_w, up_c);
        tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        tb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * g   = ggml_mul_mat(ctx, twg, tx);
        ggml_tensor * gb  = ggml_add(ctx, g, tb);
        ggml_tensor * u   = ggml_mul_mat(ctx, twu, tx);
        ggml_tensor * ub  = ggml_add(ctx, u, gb);
        ggml_tensor * glu = ggml_swiglu_split(ctx, gb, ub);
        results.push_back(glu);
        return std::vector<ggml_tensor *>{ g, gb, u, ub, glu };
    };
    auto init = [&]() {
        ggml_backend_tensor_set(twg, gate_c.data.data(), 0, gate_c.data.size());
        ggml_backend_tensor_set(twu, up_c.data.data(),   0, up_c.data.size());
        ggml_backend_tensor_set(tx,  x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tb,  b.data(), 0, b.size() * sizeof(float));
    };

    std::vector<std::vector<float>> outs;
    const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
    TEST_ASSERT(res > 0 && outs.size() == 1, "%s: run failed (res=%d)", label, res);

    const double tol = br.is_cpu ? 1e-5 : 3e-3;
    double err = 0.0;
    if (!check_outputs(outs, ref, tol, label, err)) {
        return false;
    }
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = outs[0];
    } else if (!br.is_cpu && cpu_ref && !cpu_ref->empty()) {
        const double e_cpu = rel_err(outs[0].data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s vs CPU: rel_err = %.3e >= %.1e", label, e_cpu, tol);
    }
    printf("  [PASS] %s rel_err = %.2e\n", label, err);
    return true;
}

// Regression 3: Singleton MoE (n_exp = 1, top_k = 1, n_tokens = 1) in-place ADD_ID residual via ggml_gallocr
static bool test_ftq_singleton_moe_inplace_add_id(const backend_run & br, const ftq_case & c, int32_t slot_id) {
    TEST_ASSERT(c.n_exp == 1, "singleton MoE needs n_exp == 1");
    std::mt19937 rng(4801 + (uint32_t) (slot_id + 2));

    std::vector<float> x(c.K), b(c.N);
    fill_rand(x, rng);
    fill_rand(b, rng);

    std::vector<float> ref(c.N, 0.0f);
    if (slot_id == 0) {
        if (!ref_mul_mat(c, x, 1, ref)) {
            return false;
        }
        for (int64_t i = 0; i < c.N; ++i) {
            ref[i] += b[i];
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "singleton MoE buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

    ggml_tensor * tx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, 1);
    ggml_tensor * tids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor * tb_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.N, 1);
    ggml_tensor * tb    = ggml_scale(ctx, tb_in, 1.0f);
    ggml_tensor * mm    = ggml_mul_mat_id(ctx, tw, tx, tids);
    ggml_tensor * out   = ggml_add_id(ctx, mm, tb, tids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(br.backend));
    TEST_ASSERT(ggml_gallocr_alloc_graph(galloc, gf), "singleton MoE gallocr");

    ggml_backend_tensor_set(tx,    x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tb_in, b.data(),   0, b.size() * sizeof(float));
    ggml_backend_tensor_set(tids,  &slot_id,   0, sizeof(slot_id));

    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "singleton MoE compute");

    std::vector<float> out_v(c.N);
    ggml_backend_tensor_get(out, out_v.data(), 0, out_v.size() * sizeof(float));

    const bool aliased = (tb->data != nullptr && tb->data == out->data);
    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    if (slot_id < 0) {
        double max_abs = 0.0;
        for (float v : out_v) {
            TEST_ASSERT(std::isfinite(v), "singleton MoE id=-1 non-finite");
            max_abs = std::max(max_abs, (double) std::fabs(v));
        }
        TEST_ASSERT(max_abs <= 1e-6, "%s singleton MoE id=-1 aliased=%d: max_abs=%.3e", br.name, (int) aliased, max_abs);
        printf("  [PASS] %-8s SINGLETON_MOE ADD_ID id=-1 aliased=%d max_abs=%.2e\n", br.name, (int) aliased, max_abs);
    } else {
        const double tol = br.is_cpu ? 1e-5 : 3e-3;
        const double e = rel_err(out_v.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s singleton MoE id=0 aliased=%d: rel_err=%.3e >= %.1e",
                    br.name, (int) aliased, e, tol);
        printf("  [PASS] %-8s SINGLETON_MOE ADD_ID id=0  aliased=%d rel_err=%.2e\n", br.name, (int) aliased, e);
    }
    return true;
}

// Regression 3b (Codex M6): Singleton MoE (n_exp = 1, top_k = 1, n_tokens = 1) plain ADD aliasing via ggml_gallocr
static bool test_ftq_singleton_moe_inplace_add(
        const backend_run & br,
        const ftq_case & c,
        int32_t slot_id,
        std::vector<float> * cpu_ref) {
    TEST_ASSERT(c.n_exp == 1, "singleton MoE needs n_exp == 1");
    std::mt19937 rng(4851 + (uint32_t) (slot_id + 2));

    std::vector<float> x(c.K), b(c.N);
    fill_rand(x, rng);
    fill_rand(b, rng);

    std::vector<float> ref(b.begin(), b.end());
    if (slot_id == 0) {
        std::vector<float> mm_ref;
        if (!ref_mul_mat(c, x, 1, mm_ref)) {
            return false;
        }
        for (int64_t i = 0; i < c.N; ++i) {
            ref[i] += mm_ref[i];
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "singleton MoE plain ADD buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

    ggml_tensor * tx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, 1);
    ggml_tensor * tids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor * tb_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.N, 1, 1);
    ggml_tensor * tb    = ggml_scale(ctx, tb_in, 1.0f);
    ggml_tensor * mm    = ggml_mul_mat_id(ctx, tw, tx, tids);
    ggml_tensor * out   = ggml_add(ctx, tb, mm);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(br.backend));
    TEST_ASSERT(ggml_gallocr_alloc_graph(galloc, gf), "singleton MoE plain ADD gallocr");

    ggml_backend_tensor_set(tx,    x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tb_in, b.data(),   0, b.size() * sizeof(float));
    ggml_backend_tensor_set(tids,  &slot_id,   0, sizeof(slot_id));

    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "singleton MoE plain ADD compute");

    std::vector<float> out_v(c.N);
    ggml_backend_tensor_get(out, out_v.data(), 0, out_v.size() * sizeof(float));

    const bool aliased = (tb->data != nullptr && tb->data == out->data);
    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    const double tol = (slot_id < 0) ? 1e-5 : (br.is_cpu ? 1e-5 : 3e-3);
    const double e = rel_err(out_v.data(), ref.data(), ref.size());
    TEST_ASSERT(std::isfinite(e) && e < tol, "%s singleton MoE plain ADD id=%d aliased=%d: rel_err=%.3e >= %.1e",
                br.name, slot_id, (int) aliased, e, tol);
    if (br.is_cpu && cpu_ref) {
        *cpu_ref = out_v;
    } else if (!br.is_cpu && cpu_ref && !cpu_ref->empty()) {
        const double e_cpu = rel_err(out_v.data(), cpu_ref->data(), cpu_ref->size());
        TEST_ASSERT(std::isfinite(e_cpu) && e_cpu < tol, "%s singleton MoE plain ADD id=%d vs CPU: rel_err=%.3e >= %.1e",
                    br.name, slot_id, e_cpu, tol);
    }
    printf("  [PASS] %-8s SINGLETON_MOE ADD    id=%-2d aliased=%d rel_err=%.2e\n", br.name, slot_id, (int) aliased, e);
    return true;
}

// Regression 5: Metal W8A8 (GGML_METAL_FTQ_W8A8 ON & GGML_PREC_F16 override) accuracy/parity check
static bool test_metal_w8a8_contract(const backend_run & br, const ftq_case & dense_c, const ftq_case & moe_c) {
    if (!ftq_is_metal(br)) {
        return true;
    }

    bool is_m5_plus = false;
    if (ggml_backend_dev_t dev = ggml_backend_get_device(br.backend)) {
        if (const char * desc = ggml_backend_dev_description(dev)) {
            if (const char * p = std::strstr(desc, "Apple M")) {
                if (std::isdigit((unsigned char) p[7])) {
                    is_m5_plus = std::strtol(p + 7, nullptr, 10) >= 5;
                }
            }
        }
    }

    const int64_t B = 40;
    std::mt19937 rng(4901);
    std::vector<float> x(dense_c.K * B);
    fill_rand(x, rng);
    for (int64_t b = 0; b < B; ++b) {
        x[b * dense_c.K + (b * 19 + 7) % dense_c.K] = 25.0f;
    }

    auto quantize_x_q8 = [](const std::vector<float> & in, int64_t rows, int64_t cols) {
        std::vector<float> out(in.size());
        for (int64_t r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                amax = std::max(amax, std::fabs(in[r * cols + c]));
            }
            const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_s = scale > 0.0f ? (127.0f / amax) : 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const float q = std::max(-127.0f, std::min(127.0f, std::nearbyintf(in[r * cols + c] * inv_s)));
                out[r * cols + c] = q * scale;
            }
        }
        return out;
    };

    const std::vector<float> x_q8 = quantize_x_q8(x, B, dense_c.K);
    std::vector<float> bias(dense_c.N * B);
    fill_rand(bias, rng);

    ftq_tensor td{};
    if (!ftq_case_view(dense_c, 0, td)) {
        return false;
    }
    std::vector<float> ref_f32(dense_c.N * B), ref_w8a8(dense_c.N * B);
    std::vector<float> ref_add_f32(dense_c.N * B), ref_add_w8a8(dense_c.N * B);
    for (int64_t b = 0; b < B; ++b) {
        TEST_ASSERT(test_ftq_gemv_f32(&td, x.data()    + b * dense_c.K, ref_f32.data()  + b * dense_c.N) == FTQ_OK, "mtl w8a8 ref f32");
        TEST_ASSERT(test_ftq_gemv_f32(&td, x_q8.data() + b * dense_c.K, ref_w8a8.data() + b * dense_c.N) == FTQ_OK, "mtl w8a8 ref q8");
        for (int64_t r = 0; r < dense_c.N; ++r) {
            ref_add_f32[b * dense_c.N + r]  = ref_f32[b * dense_c.N + r]  + bias[b * dense_c.N + r];
            ref_add_w8a8[b * dense_c.N + r] = ref_w8a8[b * dense_c.N + r] + bias[b * dense_c.N + r];
        }
    }
    const double q8_vs_f32 = rel_err(ref_w8a8.data(), ref_f32.data(), ref_f32.size());
    TEST_ASSERT(q8_vs_f32 > 5e-3, "%s dense W8A8 outlier gap %.3e <= 5e-3", br.name, q8_vs_f32);

    const bool w8a8_env = ftq_env_metal_w8a8();
    bool metal_w8a8_hw_ok = false;

    auto run_dense = [&](bool force_f16, bool with_add, bool & out_is_w8a8) -> bool {
        char label[256];
        snprintf(label, sizeof(label), "%-8s MTL_W8A8_%s(%s) %-16s",
                 br.name, with_add ? "ADD" : "MM ", force_f16 ? "PREC_F16" : "DEFAULT ", dense_c.name.c_str());

        ggml_tensor * tw = nullptr, * tx = nullptr, * tb = nullptr;
        auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
            tw = ftq_new_tensor(ctx_w, dense_c);
            tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dense_c.K, B);
            ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
            if (force_f16) {
                if (!ggml_prec_set_src(mm, GGML_PREC_F16, 1)) {
                    fprintf(stderr, "FAIL %s:%d: prec_set_src F16\n", __FILE__, __LINE__);
                    std::abort();
                }
            }
            if (with_add) {
                tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dense_c.N, B);
                ggml_tensor * out = ggml_add(ctx, mm, tb);
                results.push_back(out);
                return std::vector<ggml_tensor *>{ mm, out };
            }
            results.push_back(mm);
            results.push_back(ggml_scale(ctx, mm, 1.0f));
            return std::vector<ggml_tensor *>{ mm };
        };
        auto init = [&]() {
            ggml_backend_tensor_set(tw, dense_c.data.data(), 0, dense_c.data.size());
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            if (with_add) {
                ggml_backend_tensor_set(tb, bias.data(), 0, bias.size() * sizeof(float));
            }
        };

        std::vector<std::vector<float>> outs;
        const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
        TEST_ASSERT(res > 0, "%s: run failed (res=%d)", label, res);

        const std::vector<float> & r_f32 = with_add ? ref_add_f32  : ref_f32;
        const std::vector<float> & r_q8  = with_add ? ref_add_w8a8 : ref_w8a8;
        double e_q8 = 0.0, e_f32 = 0.0;
        const bool ok_q8  = check_outputs_quiet(outs, r_q8,  2e-3, e_q8);
        const bool ok_f32 = check_outputs_quiet(outs, r_f32, 3e-3, e_f32);
        if (force_f16 || !w8a8_env) {
            TEST_ASSERT(ok_f32, "%s: expected F32 parity (<3e-3), got e_f32=%.3e (e_q8=%.3e)", label, e_f32, e_q8);
            out_is_w8a8 = false;
        } else if (is_m5_plus) {
            TEST_ASSERT(ok_q8, "%s: expected W8A8 parity on M5+ (<2e-3), got e_q8=%.3e (e_f32=%.3e)", label, e_q8, e_f32);
            out_is_w8a8 = true;
        } else {
            TEST_ASSERT(ok_q8 || ok_f32, "%s: e_q8=%.3e e_f32=%.3e", label, e_q8, e_f32);
            out_is_w8a8 = ok_q8;
        }
        printf("  [PASS] %s (w8a8=%d) rel_err=%.3e\n", label, (int) out_is_w8a8, out_is_w8a8 ? e_q8 : e_f32);
        return true;
    };

    bool dense_f16_w8 = false, dense_def_w8 = false, add_f16_w8 = false, add_def_w8 = false;
    if (!run_dense(true,  false, dense_f16_w8) ||
        !run_dense(false, false, dense_def_w8) ||
        !run_dense(true,  true,  add_f16_w8)   ||
        !run_dense(false, true,  add_def_w8)) {
        return false;
    }
    TEST_ASSERT(dense_def_w8 == add_def_w8, "%s dense vs dense+ADD W8A8 mismatch (%d vs %d)",
                br.name, (int) dense_def_w8, (int) add_def_w8);
    if (is_m5_plus && w8a8_env) {
        TEST_ASSERT(dense_def_w8, "%s: W8A8 must run on M5+ when GGML_METAL_FTQ_W8A8=1", br.name);
    }
    metal_w8a8_hw_ok = dense_def_w8;

    const int64_t n_tokens = 40;
    const int64_t top_k    = 8;
    const int64_t out_rows = moe_c.N / 2;
    TEST_ASSERT((moe_c.N % 2) == 0 && moe_c.n_exp >= top_k, "MTL W8A8 MoE case invalid");

    std::vector<float> xm(moe_c.K * n_tokens);
    fill_rand(xm, rng);
    for (int64_t t = 0; t < n_tokens; ++t) {
        xm[t * moe_c.K + (t * 17 + 5) % moe_c.K] = 25.0f;
    }
    const std::vector<float> xm_q8 = quantize_x_q8(xm, n_tokens, moe_c.K);

    std::vector<int32_t> ids(top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> perm(moe_c.n_exp);
        for (int64_t e = 0; e < moe_c.n_exp; ++e) perm[e] = (int32_t) e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) ids[t * top_k + s] = perm[s];
    }

    auto compute_moe_refs = [&](const std::vector<float> & in_x, std::vector<float> & mm_ref, std::vector<float> & glu_ref) {
        mm_ref.assign(moe_c.N * top_k * n_tokens, 0.0f);
        glu_ref.assign(out_rows * top_k * n_tokens, 0.0f);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < top_k; ++s) {
                ftq_tensor ft{};
                if (!ftq_case_view(moe_c, ids[t * top_k + s], ft)) return false;
                float * mm_p = mm_ref.data() + (t * top_k + s) * moe_c.N;
                TEST_ASSERT(test_ftq_gemv_f32(&ft, in_x.data() + t * moe_c.K, mm_p) == FTQ_OK, "mtl moe ref");
                float * glu_p = glu_ref.data() + (t * top_k + s) * out_rows;
                for (int64_t r = 0; r < out_rows; ++r) {
                    glu_p[r] = ftq_silu(mm_p[r]) * mm_p[out_rows + r];
                }
            }
        }
        return true;
    };

    std::vector<float> moe_mm_f32, moe_glu_f32, moe_mm_q8, moe_glu_q8;
    if (!compute_moe_refs(xm,    moe_mm_f32, moe_glu_f32) ||
        !compute_moe_refs(xm_q8, moe_mm_q8,  moe_glu_q8)) {
        return false;
    }

    auto run_moe = [&](bool force_f16, bool with_glu) -> bool {
        char label[256];
        snprintf(label, sizeof(label), "%-8s MTL_W8A8_MOE_%s(%s)",
                 br.name, with_glu ? "GLU" : "ID ", force_f16 ? "PREC_F16" : "DEFAULT ");

        ggml_tensor * tw = nullptr, * tx = nullptr, * tids = nullptr;
        auto build = [&](ggml_context * ctx_w, ggml_context * ctx, std::vector<ggml_tensor *> & results) {
            tw   = ftq_new_tensor(ctx_w, moe_c);
            tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_c.K, 1, n_tokens);
            tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
            ggml_tensor * mm = ggml_mul_mat_id(ctx, tw, tx, tids);
            if (force_f16) {
                if (!ggml_prec_set_src(mm, GGML_PREC_F16, 1)) {
                    fprintf(stderr, "FAIL %s:%d: moe prec_set_src F16\n", __FILE__, __LINE__);
                    std::abort();
                }
            }
            if (with_glu) {
                ggml_tensor * glu = ggml_swiglu(ctx, mm);
                results.push_back(glu);
                return std::vector<ggml_tensor *>{ mm, glu };
            }
            results.push_back(mm);
            results.push_back(ggml_scale(ctx, mm, 1.0f));
            return std::vector<ggml_tensor *>{ mm };
        };
        auto init = [&]() {
            ggml_backend_tensor_set(tw,   moe_c.data.data(), 0, moe_c.data.size());
            ggml_backend_tensor_set(tx,   xm.data(),         0, xm.size() * sizeof(float));
            ggml_backend_tensor_set(tids, ids.data(),        0, ids.size() * sizeof(int32_t));
        };

        std::vector<std::vector<float>> outs;
        const int res = run_graph(br, build, init, no_reupload, 1, true, outs, label);
        TEST_ASSERT(res > 0, "%s: run failed (res=%d)", label, res);

        const bool expect_q8 = (metal_w8a8_hw_ok || is_m5_plus) && w8a8_env && !force_f16;
        const std::vector<float> & expected = with_glu
            ? (expect_q8 ? moe_glu_q8 : moe_glu_f32)
            : (expect_q8 ? moe_mm_q8  : moe_mm_f32);
        const double tol = expect_q8 ? 2.5e-3 : 3e-3;
        double err = 0.0;
        if (!check_outputs(outs, expected, tol, label, err)) {
            return false;
        }
        printf("  [PASS] %s (w8a8=%d) rel_err=%.3e\n", label, (int) expect_q8, err);
        return true;
    };

    if (!run_moe(true,  false) || !run_moe(false, false) ||
        !run_moe(true,  true)  || !run_moe(false, true)) {
        return false;
    }

    return true;
}

static bool ftq_is_vulkan(const backend_run & br) {
    return !br.is_cpu && std::strstr(br.name, "Vulkan") != nullptr;
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char * n, const char * val) : name(n) {
        const char * cur = std::getenv(n);
        if (cur != nullptr) {
            had_prev = true;
            prev_val = cur;
        }
        set(val);
    }

    ~ScopedEnvVar() {
        set(had_prev ? prev_val.c_str() : nullptr);
    }

    void set(const char * val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val != nullptr) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

static bool encode_fp32_scale_case(
    ftq_case & c, ftq::ThreadPool & pool, uint32_t seed, float weight_stddev) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, weight_stddev);
    std::vector<float> W((size_t) c.N * c.K);
    ftq_format fmt{};
    ftq_format_init(&fmt, (uint32_t) c.N, (uint32_t) c.K, c.rate_q3);
    ftq_sync_format_flags(fmt, c.flags);
    fmt.scale_kind = FTQ_SCALE_FP32;
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.quality = FTQ_QUALITY_FAST;
    opts.refine_iters = 1u;

    ftq_buffer_sizes sz{};
    TEST_ASSERT(ftq_encode_sizes(&fmt, nullptr, &sz) == FTQ_OK, "fp32_scale encode_sizes");
    size_t ws_b = 0, ws_a = 64;
    TEST_ASSERT(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, pool.threads(), &ws_b, &ws_a) == FTQ_OK, "fp32_scale ws");
    ftq::Workspace ws;
    ws.reserve(ws_b, ws_a);
    std::vector<uint8_t> payload(sz.payload_bytes), scales(sz.scales_bytes);
    std::vector<uint8_t> signs_in(sz.signs_in_bytes), signs_out(sz.signs_out_bytes);
    ftq_exec ex{};
    ex.ws = ws.data();
    ex.ws_bytes = ws.size();
    ex.pfor = ftq_pool_parallel_for;
    ex.pfor_ctx = pool.raw();
    ex.n_workers = pool.threads();

    ftq_encode_out eo{};
    eo.payload       = payload.data();
    eo.payload_cap   = payload.size();
    eo.scales        = scales.data();
    eo.scales_cap    = scales.size();
    eo.signs_in      = signs_in.empty() ? nullptr : signs_in.data();
    eo.signs_in_cap  = signs_in.size();
    eo.signs_out     = signs_out.empty() ? nullptr : signs_out.data();
    eo.signs_out_cap = signs_out.size();

    for (int64_t e = 0; e < c.n_exp; ++e) {
        for (float & v : W) {
            v = nd(rng);
        }
        TEST_ASSERT(ftq_encode_f32(&fmt, &opts, W.data(), (ptrdiff_t) c.K * sizeof(float), &eo, &ex) == FTQ_OK, "fp32_scale encode");
        ftq_tensor tv{};
        tv.fmt            = fmt;
        tv.fmt.fine_delta = eo.fitted_fine_delta;
        tv.payload        = payload.data();
        tv.payload_bytes  = eo.payload_bytes;
        tv.scales         = scales.data();
        tv.scales_bytes   = eo.scales_bytes;
        tv.lut            = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
        tv.signs_in       = signs_in.empty() ? nullptr : signs_in.data();
        tv.signs_out      = signs_out.empty() ? nullptr : signs_out.data();

        uint64_t bsz = 0;
        TEST_ASSERT(ftq_blob_size(&tv, &bsz) == FTQ_OK, "fp32_scale blob_size");
        if (e == 0) {
            c.blob_bytes = bsz;
            c.data.assign(bsz * (size_t) c.n_exp, 0);
        }
        TEST_ASSERT(bsz == c.blob_bytes, "fp32_scale blob_bytes mismatch");
        uint64_t bw = 0;
        TEST_ASSERT(ftq_blob_write(&tv, c.data.data() + (size_t) e * bsz, bsz, &bw) == FTQ_OK && bw == bsz, "fp32_scale write");
    }
    return true;
}

// LLAMA-01: Async copy invalidation (same-device, pinned-host fast/async, cold-cache) without explicit synchronize
static bool test_vk_async_cpy_reupload(
    const backend_run & br, ggml_backend_t cpu_be,
    const ftq_case & c1, const ftq_case & c2, const ftq_case & moe_c) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    TEST_ASSERT(c1.data.size() == c2.data.size(), "async cpy dense cases differ in size");
    const int64_t B = 40;
    std::mt19937 rng(7001);
    std::vector<float> x((size_t) c1.K * B);
    fill_rand(x, rng);
    std::vector<float> ref1, ref2;
    if (!ref_mul_mat(c1, x, B, ref1) || !ref_mul_mat(c2, x, B, ref2)) {
        return false;
    }
    const double tol = ftq_gpu_dense_tol(br, B);

    // 1) Same-device copy_async (warm cache on dst, warm & cold cache on src) + immediate graph_compute without sync
    for (int cold_src = 0; cold_src < 2; ++cold_src) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);

        ggml_tensor * tw     = ftq_new_tensor(ctx_w, c1);
        ggml_tensor * tw_src = ftq_new_tensor(ctx_w, c2);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        TEST_ASSERT(buf_w != nullptr, "async cpy buf_w");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, c1.data.data(), 0, c1.data.size());

        ggml_backend_buffer_t cold_buf = nullptr;
        ggml_tensor * tw_cold = nullptr;
        if (cold_src) {
            // Upload c2.data via a GGML_TYPE_I8 tensor so FTQ sidecar header cache has no entry for cold_buf
            ggml_tensor * ti8 = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I8, c2.data.size());
            cold_buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(br.backend), c2.data.size() + 4096);
            TEST_ASSERT(cold_buf != nullptr, "async cpy cold_buf");
            ggml_tallocr ta = ggml_tallocr_new(cold_buf);
            TEST_ASSERT(ggml_tallocr_alloc(&ta, ti8) == GGML_STATUS_SUCCESS, "tallocr ti8");
            ggml_backend_tensor_set(ti8, c2.data.data(), 0, c2.data.size());

            tw_cold = ftq_new_tensor(ctx_w, c2);
            tw_cold->buffer = cold_buf;
            tw_cold->data   = ti8->data;
        } else {
            ggml_backend_tensor_set(tw_src, c2.data.data(), 0, c2.data.size());
        }

        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c1.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        TEST_ASSERT(buf != nullptr, "async cpy buf");
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);

        // Warm cache with c1
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async cpy warm");
        std::vector<float> out1((size_t) c1.N * B), out2((size_t) c1.N * B);
        ggml_backend_tensor_get(mm, out1.data(), 0, out1.size() * sizeof(float));
        TEST_ASSERT(rel_err(out1.data(), ref1.data(), ref1.size()) < tol, "async cpy warm err");

        // Same-device async copy WITHOUT synchronize before compute
        ggml_backend_tensor_copy_async(br.backend, br.backend, cold_src ? tw_cold : tw_src, tw);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async cpy after copy");
        ggml_backend_tensor_get(mm, out2.data(), 0, out2.size() * sizeof(float));
        const double err2 = rel_err(out2.data(), ref2.data(), ref2.size());
        TEST_ASSERT(err2 < tol, "%s same-dev async cpy (cold=%d): rel_err=%.3e >= %.1e", br.name, cold_src, err2, tol);

        ggml_backend_buffer_free(buf);
        if (cold_buf) {
            ggml_backend_buffer_free(cold_buf);
        }
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        printf("  [PASS] %-8s ASYNC_CPY_SAME_DEV (cold_src=%d) rel_err=%.2e\n", br.name, cold_src, err2);
    }

    // 2) Pinned host -> Vulkan copy_async (fast CPU path & async write path) without explicit synchronize
    ggml_backend_dev_t dev = ggml_backend_get_device(br.backend);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft != nullptr) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx_h = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);

        ggml_tensor * tw      = ftq_new_tensor(ctx_w, c1);
        ggml_tensor * tw_host = ftq_new_tensor(ctx_h, c2);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_t buf_h = ggml_backend_alloc_ctx_tensors_from_buft(ctx_h, host_buft);
        TEST_ASSERT(buf_w != nullptr && buf_h != nullptr, "async cpy host bufs");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, c1.data.data(), 0, c1.data.size());
        std::memcpy(tw_host->data, c2.data.data(), c2.data.size());

        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c1.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        TEST_ASSERT(buf != nullptr, "async cpy host act buf");
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async cpy host warm");

        ggml_backend_tensor_copy_async(cpu_be, br.backend, tw_host, tw);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async cpy host after copy");
        std::vector<float> out2((size_t) c1.N * B);
        ggml_backend_tensor_get(mm, out2.data(), 0, out2.size() * sizeof(float));
        const double err2 = rel_err(out2.data(), ref2.data(), ref2.size());
        TEST_ASSERT(err2 < tol, "%s pinned-host async cpy: rel_err=%.3e >= %.1e", br.name, err2, tol);

        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_h);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_h);
        ggml_free(ctx_w);
        printf("  [PASS] %-8s ASYNC_CPY_HOST_PINNED rel_err=%.2e\n", br.name, err2);
    }

    // 3) MoE same-device copy_async invalidation without explicit synchronize
    {
        const int64_t n_tokens = 40;
        const int64_t top_k = 2;
        std::vector<float> xm((size_t) moe_c.K * n_tokens);
        fill_rand(xm, rng);
        std::vector<int32_t> ids((size_t) top_k * n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            ids[t * top_k + 0] = (int32_t) (t % moe_c.n_exp);
            ids[t * top_k + 1] = (int32_t) ((t + 1) % moe_c.n_exp);
        }
        std::vector<uint8_t> swapped(moe_c.data.size());
        for (int64_t e = 0; e < moe_c.n_exp; ++e) {
            int64_t src_e = (e + 1) % moe_c.n_exp;
            std::memcpy(swapped.data() + (size_t) e * moe_c.blob_bytes,
                        moe_c.data.data() + (size_t) src_e * moe_c.blob_bytes,
                        moe_c.blob_bytes);
        }
        auto compute_moe_ref = [&](const std::vector<uint8_t> & blobs, std::vector<float> & ref) {
            ref.assign((size_t) moe_c.N * top_k * n_tokens, 0.0f);
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t s = 0; s < top_k; ++s) {
                    ftq_tensor ft{};
                    TEST_ASSERT(ftq_blob_read(blobs.data() + (size_t) ids[t * top_k + s] * moe_c.blob_bytes,
                                              moe_c.blob_bytes, &ft) == FTQ_OK, "async moe blob_read");
                    TEST_ASSERT(test_ftq_gemv_f32(&ft, xm.data() + t * moe_c.K, ref.data() + (t * top_k + s) * moe_c.N) == FTQ_OK, "async moe ref");
                }
            }
            return true;
        };
        std::vector<float> mref1, mref2;
        if (!compute_moe_ref(moe_c.data, mref1) || !compute_moe_ref(swapped, mref2)) {
            return false;
        }

        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw     = ftq_new_tensor(ctx_w, moe_c);
        ggml_tensor * tw_src = ftq_new_tensor(ctx_w, moe_c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        TEST_ASSERT(buf_w != nullptr, "async moe buf_w");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, moe_c.data.data(), 0, moe_c.data.size());
        ggml_backend_tensor_set(tw_src, swapped.data(), 0, swapped.size());

        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_c.K, 1, n_tokens);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        TEST_ASSERT(buf != nullptr, "async moe buf");
        ggml_backend_tensor_set(tx, xm.data(), 0, xm.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async moe warm");

        ggml_backend_tensor_copy_async(br.backend, br.backend, tw_src, tw);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "async moe after copy");
        std::vector<float> mout(mref2.size());
        ggml_backend_tensor_get(mm, mout.data(), 0, mout.size() * sizeof(float));
        const double mtol = ftq_gpu_moe_tol(br, n_tokens, top_k);
        const double merr = rel_err(mout.data(), mref2.data(), mref2.size());
        TEST_ASSERT(merr < mtol, "%s moe async cpy: rel_err=%.3e >= %.1e", br.name, merr, mtol);

        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        printf("  [PASS] %-8s ASYNC_CPY_MOE_SAME_DEV rel_err=%.2e\n", br.name, merr);
    }
    return true;
}

// LLAMA-02: Blob shape mismatch detection via isolated child process
static int run_vk_shape_mismatch_subtest(bool is_moe) {
    ggml_backend_t vk_be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strstr(name, "Vulkan") != nullptr) {
            vk_be = ggml_backend_dev_init(dev, nullptr);
            break;
        }
    }
    if (!vk_be) {
        fprintf(stderr, "no Vulkan backend in subtest\n");
        return 0;
    }

    ftq::ThreadPool pool(4);
    ftq_case small_c{ "small", 128, 128, 1, FTQ_BPW_4_000, FTQ_FLAG_ROT_BOTH_128, 0, {} };
    ftq_case big_c  { "big",   256, 256, is_moe ? 2 : 1, FTQ_BPW_4_000, FTQ_FLAG_ROT_BOTH_128, 0, {} };
    if (!ftq_case_encode(small_c, pool, 11) || !ftq_case_encode(big_c, pool, 22)) {
        return 2;
    }
    if (small_c.blob_bytes > big_c.blob_bytes) {
        return 2;
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * tw = ftq_new_tensor(ctx_w, big_c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, vk_be);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, big_c.data.data(), 0, big_c.data.size());
    // Overwrite slot 0 (dense) or slot 1 (MoE) with valid 128x128 blob inside 256x256 slot
    const size_t target_off = is_moe ? big_c.blob_bytes : 0u;
    ggml_backend_tensor_set(tw, small_c.data.data(), target_off, small_c.blob_bytes);

    ggml_tensor * mm = nullptr;
    if (is_moe) {
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, big_c.K, 1, 2);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
        mm = ggml_mul_mat_id(ctx, tw, tx, tids);
    } else {
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, big_c.K, 1);
        mm = ggml_mul_mat(ctx, tw, tx);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk_be);
    std::vector<float> sentinel((size_t) ggml_nelements(mm), 12345.0f);
    ggml_backend_tensor_set(mm, sentinel.data(), 0, sentinel.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);
    ggml_backend_graph_compute(vk_be, gf); // Expected to GGML_ABORT with shape mismatch

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    ggml_backend_free(vk_be);
    return 0;
}

static bool test_vk_blob_shape_mismatch(const backend_run & br) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
#if !defined(_WIN32)
    TEST_ASSERT(g_test_argv0 != nullptr, "g_test_argv0 unset");
    for (int is_moe = 0; is_moe < 2; ++is_moe) {
        int pipefd[2];
        TEST_ASSERT(pipe(pipefd) == 0, "pipe");
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0, "fork");
        if (pid == 0) {
            close(pipefd[0]);
            dup2(pipefd[1], STDERR_FILENO);
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            const char * flag = is_moe ? "--subtest-vk-shape-mismatch-moe" : "--subtest-vk-shape-mismatch-dense";
            execl(g_test_argv0, g_test_argv0, flag, (char *) nullptr);
            _exit(127);
        }
        close(pipefd[1]);
        std::string child_log;
        char buf[512];
        ssize_t n = 0;
        while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
            child_log.append(buf, (size_t) n);
        }
        close(pipefd[0]);
        int st = 0;
        TEST_ASSERT(waitpid(pid, &st, 0) == pid, "waitpid");
        const bool aborted = WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) != 0);
        TEST_ASSERT(aborted, "%s shape mismatch (%s) did not abort", br.name, is_moe ? "MoE" : "dense");
        TEST_ASSERT(child_log.find("shape mismatch") != std::string::npos,
                    "%s shape mismatch (%s) missing diagnostic: %s",
                    br.name, is_moe ? "MoE" : "dense", child_log.c_str());
        printf("  [PASS] %-8s BLOB_SHAPE_MISMATCH (%s aborted cleanly)\n", br.name, is_moe ? "MoE" : "dense");
    }
#endif
    return true;
}

static int run_vk_clean_exit_subtest(const char * target_dev_name) {
#if !defined(_WIN32)
    // Registered before backend enumeration so LIFO runs it after ICD atexit handlers
    // (e.g. libEGL_nvidia.so.0 -> dlclose(libnvidia-eglcore.so)), helping expose any
    // leaked Vulkan driver worker threads that wake up before process termination.
    if (std::atexit([]() { usleep(300000); }) != 0) {
        fprintf(stderr, "std::atexit registration failed\n");
        return 4;
    }
#endif
    ggml_backend_dev_t vk_dev = nullptr;
    ggml_backend_t vk_be      = nullptr;
    ggml_backend_t cuda_be    = nullptr;
    std::string chosen_name;
    const bool want_exact = target_dev_name != nullptr && target_dev_name[0] != '\0';
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (!name) {
            continue;
        }
        if (!vk_be && (want_exact ? (std::strcmp(name, target_dev_name) == 0) : (std::strstr(name, "Vulkan") != nullptr))) {
            vk_be = ggml_backend_dev_init(dev, nullptr);
            if (vk_be) {
                vk_dev = dev;
                chosen_name = name;
            }
        } else if (!cuda_be && std::strstr(name, "CUDA") != nullptr) {
            cuda_be = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (!vk_be) {
        if (cuda_be) {
            ggml_backend_free(cuda_be);
        }
        if (want_exact) {
            fprintf(stderr, "requested Vulkan backend %s not found in subtest\n", target_dev_name);
            return 5;
        }
        fprintf(stderr, "no Vulkan backend in subtest\n");
        return 0;
    }

    ftq::ThreadPool pool(2);
    ftq_case c{ "clean_exit", 128, 128, 1, FTQ_BPW_4_000, 0, 0, {} };
    if (!ftq_case_encode(c, pool, 42)) {
        if (cuda_be) {
            ggml_backend_free(cuda_be);
        }
        ggml_backend_free(vk_be);
        return 2;
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, vk_be);
    if (!buf_w) {
        ggml_free(ctx);
        ggml_free(ctx_w);
        if (cuda_be) {
            ggml_backend_free(cuda_be);
        }
        ggml_backend_free(vk_be);
        fprintf(stderr, "clean_exit buf_w allocation failed\n");
        return 6;
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());

    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, 1);
    ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk_be);
    if (!buf) {
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        if (cuda_be) {
            ggml_backend_free(cuda_be);
        }
        ggml_backend_free(vk_be);
        fprintf(stderr, "clean_exit buf allocation failed\n");
        return 7;
    }
    std::vector<float> x((size_t) c.K, 0.25f);
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));

    // Verify backend event can outlive ggml_backend_free(vk_be) safely (vk_event retains vk_device).
    ggml_backend_event_t ev_before = ggml_backend_event_new(vk_dev);
    ggml_backend_event_t ev_after  = ggml_backend_event_new(vk_dev);
    if (!ev_before || !ev_after) {
        if (ev_before) ggml_backend_event_free(ev_before);
        if (ev_after)  ggml_backend_event_free(ev_after);
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        if (cuda_be) {
            ggml_backend_free(cuda_be);
        }
        ggml_backend_free(vk_be);
        fprintf(stderr, "clean_exit event creation failed\n");
        return 8;
    }
    ggml_backend_event_free(ev_before);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);
    const ggml_status st = ggml_backend_graph_compute(vk_be, gf);
    ggml_backend_synchronize(vk_be);

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    if (cuda_be) {
        ggml_backend_free(cuda_be);
    }
    ggml_backend_free(vk_be);
    ggml_backend_event_free(ev_after);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "clean_exit compute failed: %d\n", (int) st);
        return 3;
    }
    printf("SUBTEST_VK_CLEAN_EXIT_OK:%s\n", chosen_name.c_str());
    std::fflush(stdout);
    return 0;
}

static int run_vk_invalid_env_subtest() {
    // Invoked after exec (single-threaded) so setenv is safe; verifies partial instance init
    // leaves no live VkInstance with an uninitialized dispatcher for exit guards to destroy.
#if !defined(_WIN32)
    if (setenv("GGML_VK_PERF_LOGGER_FREQUENCY", "invalid", 1) != 0) {
        fprintf(stderr, "setenv GGML_VK_PERF_LOGGER_FREQUENCY failed\n");
        return 1;
    }
#endif
    (void) ggml_backend_dev_count();
    printf("SUBTEST_VK_INVALID_ENV_OK\n");
    std::fflush(stdout);
    return 0;
}

#if !defined(_WIN32)
static bool run_vk_exit_subprocess(
    const char * label,
    const char * flag,
    const char * arg,
    const std::string & expected_marker,
    std::string & err_out) {
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        err_out = std::string(label) + ": pipe failed";
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        err_out = std::string(label) + ": fork failed";
        return false;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        execl(g_test_argv0, g_test_argv0, flag, arg, (char *) nullptr);
        _exit(127);
    }
    close(pipefd[1]);
    std::string child_log;
    char buf[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            child_log.append(buf, (size_t) n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pipefd[0]);
    int st = 0;
    pid_t wr = -1;
    do {
        wr = waitpid(pid, &st, 0);
    } while (wr < 0 && errno == EINTR);
    if (wr != pid) {
        err_out = std::string(label) + ": waitpid failed";
        return false;
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        err_out = std::string(label) + " failed (signaled=" + std::to_string(WIFSIGNALED(st) ? 1 : 0) +
                  " sig=" + std::to_string(WIFSIGNALED(st) ? WTERMSIG(st) : 0) +
                  " exit=" + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -1) + "): " + child_log;
        return false;
    }
    if (child_log.find(expected_marker) == std::string::npos) {
        err_out = std::string(label) + " missing marker '" + expected_marker + "': " + child_log;
        return false;
    }
    return true;
}
#endif

static bool test_vk_clean_exit(const backend_run & br) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
#if !defined(_WIN32)
    TEST_ASSERT(g_test_argv0 != nullptr, "g_test_argv0 unset");
    std::string err;
    const std::string expected = std::string("SUBTEST_VK_CLEAN_EXIT_OK:") + br.name;
    TEST_ASSERT(run_vk_exit_subprocess(br.name, "--subtest-vk-clean-exit", br.name, expected, err),
                "%s", err.c_str());
    printf("  [PASS] %-8s CLEAN_EXIT (subprocess exited 0)\n", br.name);

    static bool tested_invalid_env = false;
    if (!tested_invalid_env) {
        tested_invalid_env = true;
        TEST_ASSERT(run_vk_exit_subprocess(
                        "Vulkan invalid env", "--subtest-vk-invalid-env", nullptr,
                        "SUBTEST_VK_INVALID_ENV_OK", err),
                    "%s", err.c_str());
        printf("  [PASS] %-8s INVALID_ENV_ROLLBACK (subprocess exited 0)\n", br.name);
    }
#endif
    return true;
}

// LLAMA-03: Sub-allocation inside large single buffer (>128 MiB when VRAM allows)
static bool test_vk_large_buffer_suballoc(const backend_run & br, const ftq_case & norot_c, const ftq_case & moe_c) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(br.backend);
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(br.backend);
    const size_t max_buft = ggml_backend_buft_get_max_size(buft);
    const size_t big_sz = std::min<size_t>(max_buft, 192ull * 1024ull * 1024ull);
    if (free_mem < big_sz * 2 || big_sz < 4ull * 1024ull * 1024ull) {
        printf("  [SKIP] %-8s LARGE_BUF_SUBALLOC (free=%zu MiB, max=%zu MiB)\n",
               br.name, free_mem >> 20, max_buft >> 20);
        return true;
    }

    ggml_backend_buffer_t big_buf = ggml_backend_buft_alloc_buffer(buft, big_sz);
    TEST_ASSERT(big_buf != nullptr, "%s alloc big_buf (%zu bytes)", br.name, big_sz);

    std::mt19937 rng(7003);
    const int64_t B = 8;
    const int64_t n_tokens = 4;
    const int64_t top_k = 2;
    std::vector<float> xd((size_t) norot_c.K * B), bd((size_t) norot_c.N * B), xm((size_t) moe_c.K * n_tokens);
    fill_rand(xd, rng);
    fill_rand(bd, rng);
    fill_rand(xm, rng);

    std::vector<float> ref_plain, ref_add;
    if (!ref_mul_mat(norot_c, xd, B, ref_plain)) {
        return false;
    }
    ref_add = ref_plain;
    for (size_t i = 0; i < ref_add.size(); ++i) {
        ref_add[i] += bd[i];
    }

    std::vector<int32_t> ids((size_t) top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        ids[t * top_k + 0] = (int32_t) (t % moe_c.n_exp);
        ids[t * top_k + 1] = (int32_t) ((t + 1) % moe_c.n_exp);
    }
    std::vector<float> ref_moe((size_t) moe_c.N * top_k * n_tokens, 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            ftq_tensor ft{};
            if (!ftq_case_view(moe_c, ids[t * top_k + s], ft)) {
                return false;
            }
            TEST_ASSERT(test_ftq_gemv_f32(&ft, xm.data() + t * moe_c.K, ref_moe.data() + (t * top_k + s) * moe_c.N) == FTQ_OK, "big_buf moe ref");
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * twd  = ftq_new_tensor(ctx, norot_c);
    ggml_tensor * txd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, norot_c.K, B);
    ggml_tensor * tb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, norot_c.N, B);
    ggml_tensor * mmp  = ggml_mul_mat(ctx, twd, txd);
    ggml_tensor * mma  = ggml_mul_mat(ctx, twd, txd);
    ggml_tensor * adda = ggml_add(ctx, mma, tb);

    ggml_tensor * twm  = ftq_new_tensor(ctx, moe_c);
    ggml_tensor * txm  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_c.K, 1, n_tokens);
    ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * mmm  = ggml_mul_mat_id(ctx, twm, txm, tids);

    ggml_tallocr ta = ggml_tallocr_new(big_buf);
    for (ggml_tensor * t : { twd, txd, tb, mmp, mma, adda, twm, txm, tids, mmm }) {
        TEST_ASSERT(ggml_tallocr_alloc(&ta, t) == GGML_STATUS_SUCCESS, "tallocr big_buf");
    }

    ggml_backend_tensor_set(twd,  norot_c.data.data(), 0, norot_c.data.size());
    ggml_backend_tensor_set(txd,  xd.data(),           0, xd.size() * sizeof(float));
    ggml_backend_tensor_set(tb,   bd.data(),           0, bd.size() * sizeof(float));
    ggml_backend_tensor_set(twm,  moe_c.data.data(),   0, moe_c.data.size());
    ggml_backend_tensor_set(txm,  xm.data(),           0, xm.size() * sizeof(float));
    ggml_backend_tensor_set(tids, ids.data(),          0, ids.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mmp);
    ggml_build_forward_expand(gf, adda);
    ggml_build_forward_expand(gf, mmm);
    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "big_buf compute");

    std::vector<float> op(ref_plain.size()), oa(ref_add.size()), om(ref_moe.size());
    ggml_backend_tensor_get(mmp,  op.data(), 0, op.size() * sizeof(float));
    ggml_backend_tensor_get(adda, oa.data(), 0, oa.size() * sizeof(float));
    ggml_backend_tensor_get(mmm,  om.data(), 0, om.size() * sizeof(float));

    ggml_backend_buffer_free(big_buf);
    ggml_free(ctx);

    const double ep = rel_err(op.data(), ref_plain.data(), ref_plain.size());
    const double ea = rel_err(oa.data(), ref_add.data(), ref_add.size());
    const double em = rel_err(om.data(), ref_moe.data(), ref_moe.size());
    TEST_ASSERT(ep < 3e-3 && ea < 3e-3 && em < 3e-3,
                "%s large buf suballoc (%zu MiB): err=%.3e, %.3e, %.3e", br.name, big_sz >> 20, ep, ea, em);
    {
        // Strided ADD bias view regression (LLAMA-03): ensure bias nb[1] > N*4 binds and computes exact epilogue
        ggml_init_params sip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * sctx = ggml_init(sip);
        ggml_tensor * sw = ftq_new_tensor(sctx, norot_c);
        ggml_tensor * sx = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, norot_c.K, B);
        ggml_tensor * sb_raw = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, norot_c.N + 16, B);
        ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(sctx, br.backend);
        TEST_ASSERT(sbuf != nullptr, "strided bias buf");
        ggml_tensor * sb_view = ggml_view_2d(sctx, sb_raw, norot_c.N, B, sb_raw->nb[1], 0);
        ggml_tensor * smm = ggml_mul_mat(sctx, sw, sx);
        ggml_tensor * sadd = ggml_add(sctx, smm, sb_view);
        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(sctx, br.backend);
        TEST_ASSERT(rbuf != nullptr, "strided bias result buf");
        std::vector<float> sb_host(static_cast<size_t>(norot_c.N + 16) * B, 0.0f);
        for (int64_t r = 0; r < B; ++r) {
            for (int64_t c = 0; c < norot_c.N; ++c) {
                sb_host[static_cast<size_t>(r) * (norot_c.N + 16) + c] = bd[static_cast<size_t>(r) * norot_c.N + c];
            }
        }
        ggml_backend_tensor_set(sw, norot_c.data.data(), 0, norot_c.data.size());
        ggml_backend_tensor_set(sx, xd.data(), 0, xd.size() * sizeof(float));
        ggml_backend_tensor_set(sb_raw, sb_host.data(), 0, sb_host.size() * sizeof(float));
        ggml_cgraph * sgf = ggml_new_graph(sctx);
        ggml_build_forward_expand(sgf, sb_view);
        ggml_build_forward_expand(sgf, sadd);
        int smm_idx = -1, sadd_idx = -1;
        const int n_snodes = ggml_graph_n_nodes(sgf);
        for (int ni = 0; ni < n_snodes; ++ni) {
            if (ggml_graph_node(sgf, ni) == smm) smm_idx = ni;
            if (ggml_graph_node(sgf, ni) == sadd) sadd_idx = ni;
        }
        TEST_ASSERT(smm_idx >= 0 && smm_idx + 1 == sadd_idx,
                    "strided fused ADD bias graph must place MUL_MAT immediately before ADD");
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, sgf) == GGML_STATUS_SUCCESS, "strided bias compute");
        std::vector<float> soa(ref_add.size());
        ggml_backend_tensor_get(sadd, soa.data(), 0, soa.size() * sizeof(float));
        const double esa = rel_err(soa.data(), ref_add.data(), ref_add.size());
        TEST_ASSERT(esa < 3e-3, "%s strided fused ADD bias err=%.3e", br.name, esa);
        ggml_backend_buffer_free(rbuf);
        ggml_backend_buffer_free(sbuf);
        ggml_free(sctx);
    }
    printf("  [PASS] %-8s LARGE_BUF_SUBALLOC (%zu MiB) err=%.2e, %.2e, %.2e\n", br.name, big_sz >> 20, ep, ea, em);
    return true;
}

// Regression coverage: ROW_TILE dense (B=1,31,32) and MUL_MAT_ID MoE across GPU backends
static bool test_gpu_row_tile_dense_and_moe(
    const backend_run & br, const ftq_case & rt_single, const ftq_case & rt_dual) {
    if (br.is_cpu) {
        return true;
    }
    for (const ftq_case & c : { rt_single, rt_dual }) {
        for (int64_t B : { (int64_t) 1, (int64_t) 31, (int64_t) 32 }) {
            if (!test_mul_mat(br, c, B, 1)) {
                return false;
            }
        }
    }
    if (!test_mul_mat_id(br, rt_dual, 4, 2, false)) {
        return false;
    }
    if (!test_mul_mat_id(br, rt_dual, 40, 2, true, true)) {
        return false;
    }
    printf("  [PASS] %-8s GPU_ROW_TILE_DENSE(B=1/31/32) & ROW_TILE_MOE\n", br.name);
    return true;
}

// LLAMA-04: ROW_TILE dense B=31/32 (auto & dequant) and ROW_TILE MUL_MAT_ID MoE
static bool test_vk_row_tile_dense_and_moe(
    const backend_run & br, const ftq_case & rt_single, const ftq_case & rt_dual) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    for (const ftq_case & c : { rt_single, rt_dual }) {
        for (int64_t B : { (int64_t) 31, (int64_t) 32 }) {
            for (const char * mode : { "auto", "dequant" }) {
                ScopedEnvVar env("GGML_VK_FTQ_PREFILL", mode);
                if (!test_mul_mat(br, c, B, 1)) {
                    return false;
                }
            }
        }
    }
    if (!test_mul_mat_id(br, rt_dual, 4, 2, false)) {
        return false;
    }
    if (!test_mul_mat_id(br, rt_dual, 40, 2, true, true)) {
        return false;
    }
    {
        // LLAMA-04 cold-header check: uncached FTQ tensor with n_tokens > 65536 must be rejected by supports_op
        ggml_init_params ip = { ggml_tensor_overhead() * 12 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        TEST_ASSERT(ctx_w != nullptr && ctx != nullptr, "cold moe supports_op ctx");
        ggml_tensor * w = ftq_new_tensor(ctx_w, rt_dual);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        TEST_ASSERT(buf_w != nullptr, "cold moe buf_w");
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rt_dual.K, 1, 65537);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 65537);
        ggml_tensor * mm  = ggml_mul_mat_id(ctx, w, x, ids);
        TEST_ASSERT(!ggml_backend_supports_op(br.backend, mm),
                    "cold-header MUL_MAT_ID with n_tokens=65537 must be rejected");
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
    }
    printf("  [PASS] %-8s ROW_TILE_DENSE(B=31/32) & ROW_TILE_MOE\n", br.name);
    return true;
}

// LLAMA-05: Unaligned src1 view (+4 bytes) at B=31/32 falls back from F16 prefill to direct FTQ GEMM
static bool test_vk_unaligned_src1_prefill(const backend_run & br, ftq::ThreadPool & pool) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    ftq_case hi_scale{ "w128x128_4bpw_hiscale", 128, 128, 1, FTQ_BPW_4_000, 0, 0, {} };
    if (!encode_fp32_scale_case(hi_scale, pool, 7005, 70000.0f)) {
        return false;
    }

    for (int64_t B : { (int64_t) 31, (int64_t) 32 }) {
        std::mt19937 rng(7005 + (uint32_t) B);
        std::vector<float> x_raw((size_t) (1 + hi_scale.K * B));
        fill_rand(x_raw, rng);
        for (float & v : x_raw) {
            v *= 1e-4f;
        }
        std::vector<float> x_slice((size_t) hi_scale.K * B);
        std::memcpy(x_slice.data(), x_raw.data() + 1, x_slice.size() * sizeof(float));
        std::vector<float> ref;
        if (!ref_mul_mat(hi_scale, x_slice, B, ref)) {
            return false;
        }

        for (const char * mode : { "auto", "dequant" }) {
            ScopedEnvVar env("GGML_VK_FTQ_PREFILL", mode);
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);

            ggml_tensor * tw     = ftq_new_tensor(ctx_w, hi_scale);
            ggml_tensor * tx_par = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 + hi_scale.K * B);
            ggml_tensor * tx     = ggml_view_2d(ctx, tx_par, hi_scale.K, B, (size_t) hi_scale.K * sizeof(float), sizeof(float));
            ggml_tensor * mm     = ggml_mul_mat(ctx, tw, tx);

            TEST_ASSERT(ggml_backend_supports_op(br.backend, mm), "unaligned src1 must stay supported");
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            TEST_ASSERT(buf_w != nullptr && buf != nullptr, "unaligned src1 bufs");
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw,     hi_scale.data.data(), 0, hi_scale.data.size());
            ggml_backend_tensor_set(tx_par, x_raw.data(),         0, x_raw.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "unaligned src1 compute");

            std::vector<float> out(ref.size());
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);

            const double err = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(err) && err < 3e-3,
                        "%s unaligned src1 (B=%" PRId64 ", mode=%s): rel_err=%.3e", br.name, B, mode, err);
        }
    }
    printf("  [PASS] %-8s UNALIGNED_SRC1_VIEW (B=31/32 prefill fallback)\n", br.name);
    return true;
}

// LLAMA-06: ROT_OUT GET_ROWS table whose decoded F32 size > 128 MiB (scheduler fallback when > maxStorageBufferRange)
static bool test_vk_rotout_get_rows_large(const backend_run & br, ggml_backend_t cpu_be, ftq::ThreadPool & pool) {
    (void) pool;
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(br.backend);
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    if (free_mem < 512ull * 1024ull * 1024ull) {
        printf("  [SKIP] %-8s ROTOUT_GET_ROWS_LARGE (free=%zu MiB)\n", br.name, free_mem >> 20);
        return true;
    }

    // 4096 x 16384 @ 1.0 bpw + ROT_OUT: compressed ~8 MiB, decoded F32 = 256 MiB (> 128 MiB SSBO limit)
    ftq_case big_rot{ "w4096x16384_1bpw_rotout", 4096, 16384, 1, FTQ_BPW_1_000, FTQ_FLAG_ROT_OUT_128, 0, {} };
    if (!ftq_case_fill_synthetic(big_rot, 7006)) {
        return false;
    }

    const std::vector<int32_t> row_ids = { 0, 127, 16383 };
    const int64_t n_rows = (int64_t) row_ids.size();
    ftq_tensor ft{};
    if (!ftq_case_view(big_rot, 0, ft)) {
        return false;
    }
    std::vector<float> ref((size_t) n_rows * big_rot.K);
    TEST_ASSERT(test_ftq_get_rows_f32(&ft, row_ids.data(), (uint32_t) n_rows, ref.data(), (ptrdiff_t) big_rot.K * sizeof(float)) == FTQ_OK, "big_rot cpu ref");

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * tw   = ftq_new_tensor(ctx_w, big_rot);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "big_rot buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, big_rot.data.data(), 0, big_rot.data.size());

    ggml_tensor * tidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
    ggml_tensor * gr   = ggml_get_rows(ctx, tw, tidx);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, gr);

    ggml_backend_t bes[2] = { br.backend, cpu_be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    TEST_ASSERT(ggml_backend_sched_alloc_graph(sched, gf), "big_rot sched alloc");
    ggml_backend_tensor_set(tidx, row_ids.data(), 0, row_ids.size() * sizeof(int32_t));
    TEST_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "big_rot sched compute");

    std::vector<float> out(ref.size());
    ggml_backend_tensor_get(gr, out.data(), 0, out.size() * sizeof(float));
    const double err = rel_err(out.data(), ref.data(), ref.size());

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    TEST_ASSERT(std::isfinite(err) && err < 1e-5, "%s ROT_OUT GET_ROWS large: rel_err=%.3e", br.name, err);
    {
        // LLAMA-06 padded scratch edge: 4080 x 8224 @ 1bpw + ROT_OUT -> logical F32 = 134,215,680 B (< 128 MiB),
        // padded ROT_OUT decode workspace = 8320 x 4080 x 4 = 135,782,400 B (> 128 MiB).
        ftq_case edge_rot{ "w4080x8224_1bpw_rotout", 4080, 8224, 1, FTQ_BPW_1_000, FTQ_FLAG_ROT_OUT_128, 0, {} };
        if (!ftq_case_fill_synthetic(edge_rot, 7009)) {
            return false;
        }
        const std::vector<int32_t> edge_ids = { 0, 127, 8223 };
        const int64_t n_edge = (int64_t) edge_ids.size();
        ftq_tensor eft{};
        if (!ftq_case_view(edge_rot, 0, eft)) {
            return false;
        }
        std::vector<float> eref((size_t) n_edge * edge_rot.K);
        TEST_ASSERT(test_ftq_get_rows_f32(&eft, edge_ids.data(), (uint32_t) n_edge, eref.data(), (ptrdiff_t) edge_rot.K * sizeof(float)) == FTQ_OK, "edge_rot cpu ref");

        ggml_init_params eip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ectx_w = ggml_init(eip);
        ggml_context * ectx   = ggml_init(eip);
        ggml_tensor * etw     = ftq_new_tensor(ectx_w, edge_rot);
        ggml_backend_buffer_t ebuf_w = ggml_backend_alloc_ctx_tensors(ectx_w, br.backend);
        TEST_ASSERT(ebuf_w != nullptr, "edge_rot buf_w");
        ggml_backend_buffer_set_usage(ebuf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(etw, edge_rot.data.data(), 0, edge_rot.data.size());

        ggml_tensor * etidx = ggml_new_tensor_1d(ectx, GGML_TYPE_I32, n_edge);
        ggml_tensor * egr   = ggml_get_rows(ectx, etw, etidx);
        ggml_cgraph * egf   = ggml_new_graph(ectx);
        ggml_build_forward_expand(egf, egr);

        ggml_backend_t ebes[2] = { br.backend, cpu_be };
        ggml_backend_sched_t esched = ggml_backend_sched_new(ebes, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        TEST_ASSERT(ggml_backend_sched_alloc_graph(esched, egf), "edge_rot sched alloc");
        ggml_backend_tensor_set(etidx, edge_ids.data(), 0, edge_ids.size() * sizeof(int32_t));
        TEST_ASSERT(ggml_backend_sched_graph_compute(esched, egf) == GGML_STATUS_SUCCESS, "edge_rot sched compute");

        std::vector<float> eout(eref.size());
        ggml_backend_tensor_get(egr, eout.data(), 0, eout.size() * sizeof(float));
        const double eerr = rel_err(eout.data(), eref.data(), eref.size());

        ggml_backend_sched_free(esched);
        TEST_ASSERT(std::isfinite(eerr) && eerr < 1e-5, "%s ROT_OUT GET_ROWS padded edge: rel_err=%.3e", br.name, eerr);

        // Also cover MUL_MAT B=32 on w4080x8224_1bpw_rotout (prefill F16 <= 128 MiB but dec_ws > 128 MiB)
        const int64_t mB = 32;
        std::mt19937 mrng(7010);
        std::vector<float> mx((size_t) edge_rot.K * mB);
        fill_rand(mx, mrng);
        std::vector<float> mref((size_t) edge_rot.N * mB);
        TEST_ASSERT(test_ftq_gemm_f32(&eft, (uint32_t) mB, mx.data(), (ptrdiff_t) edge_rot.K * sizeof(float), mref.data(), (ptrdiff_t) edge_rot.N * sizeof(float)) == FTQ_OK,
                    "edge_rot mul_mat cpu ref");

        double max_merr = 0.0;
        for (const char * mode_val : { "auto", "dequant", "fused" }) {
            ScopedEnvVar env("GGML_VK_FTQ_PREFILL", mode_val);
            ggml_context * mctx = ggml_init(eip);
            ggml_tensor * mtx = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, edge_rot.K, mB);
            ggml_tensor * mmm = ggml_mul_mat(mctx, etw, mtx);
            ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(mctx, br.backend);
            TEST_ASSERT(mbuf != nullptr, "edge_rot mul_mat buf");
            ggml_backend_tensor_set(mtx, mx.data(), 0, mx.size() * sizeof(float));

            ggml_cgraph * mgf = ggml_new_graph(mctx);
            ggml_build_forward_expand(mgf, mmm);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, mgf) == GGML_STATUS_SUCCESS, "edge_rot mul_mat compute");

            std::vector<float> mout(mref.size());
            ggml_backend_tensor_get(mmm, mout.data(), 0, mout.size() * sizeof(float));
            const double merr = rel_err(mout.data(), mref.data(), mref.size());

            ggml_backend_buffer_free(mbuf);
            ggml_free(mctx);
            const double mtol = (std::strcmp(mode_val, "fused") == 0) ? 3e-3 : 1.5e-2;
            TEST_ASSERT(std::isfinite(merr) && merr < mtol,
                        "%s ROT_OUT MUL_MAT B=32 (%s) padded edge: rel_err=%.3e >= %.1e", br.name, mode_val, merr, mtol);
            max_merr = std::max(max_merr, merr);
        }

        ggml_backend_buffer_free(ebuf_w);
        ggml_free(ectx);
        ggml_free(ectx_w);
        printf("  [PASS] %-8s ROTOUT_EDGE_4080x8224 (GET_ROWS + MUL_MAT B=32 auto/dequant/fused) rel_err=%.2e\n", br.name, max_merr);
    }
    printf("  [PASS] %-8s ROTOUT_GET_ROWS_LARGE (256 MiB F32 table) rel_err=%.2e\n", br.name, err);
    return true;
}

// LLAMA-07: Transposed ids in MUL_MAT_ID rejected cleanly by Vulkan supports_op and computed via CPU scheduler fallback
static bool test_vk_transposed_ids_moe(const backend_run & br, ggml_backend_t cpu_be, const ftq_case & moe_c) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    const int64_t n_tokens = 4;
    const int64_t top_k = 2;
    std::mt19937 rng(7007);
    std::vector<float> x((size_t) moe_c.K * n_tokens);
    fill_rand(x, rng);

    std::vector<int32_t> ids_contig((size_t) top_k * n_tokens);
    std::vector<int32_t> ids_transposed_src((size_t) n_tokens * top_k);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            const int32_t id = (int32_t) ((t + s) % moe_c.n_exp);
            ids_contig[t * top_k + s] = id;
            ids_transposed_src[s * n_tokens + t] = id;
        }
    }

    std::vector<float> ref((size_t) moe_c.N * top_k * n_tokens, 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            ftq_tensor ft{};
            if (!ftq_case_view(moe_c, ids_contig[t * top_k + s], ft)) {
                return false;
            }
            TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * moe_c.K, ref.data() + (t * top_k + s) * moe_c.N) == FTQ_OK, "transposed ids ref");
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w   = ggml_init(ip);
    ggml_context * ctx_ids = ggml_init(ip);
    ggml_context * ctx     = ggml_init(ip);

    ggml_tensor * tw   = ftq_new_tensor(ctx_w, moe_c);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    TEST_ASSERT(buf_w != nullptr, "transposed ids buf_w");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw, moe_c.data.data(), 0, moe_c.data.size());

    ggml_tensor * tids_raw = ggml_new_tensor_2d(ctx_ids, GGML_TYPE_I32, n_tokens, top_k);
    ggml_backend_buffer_t buf_ids = ggml_backend_alloc_ctx_tensors(ctx_ids, cpu_be);
    TEST_ASSERT(buf_ids != nullptr, "transposed ids buf_ids");
    ggml_backend_tensor_set(tids_raw, ids_transposed_src.data(), 0, ids_transposed_src.size() * sizeof(int32_t));

    ggml_tensor * tx       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_c.K, 1, n_tokens);
    ggml_tensor * tids_t   = ggml_transpose(ctx, tids_raw);
    ggml_tensor * mm       = ggml_mul_mat_id(ctx, tw, tx, tids_t);

    TEST_ASSERT(!ggml_backend_supports_op(br.backend, mm),
                "%s transposed ids MUL_MAT_ID must return supports_op=false", br.name);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);

    ggml_backend_t bes[2] = { br.backend, cpu_be };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    TEST_ASSERT(ggml_backend_sched_alloc_graph(sched, gf), "transposed ids sched alloc");
    TEST_ASSERT(ggml_backend_sched_get_tensor_backend(sched, mm) == cpu_be, "transposed ids expected CPU fallback");
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    TEST_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "transposed ids compute");

    std::vector<float> out(ref.size());
    ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
    const double err = rel_err(out.data(), ref.data(), ref.size());

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_ids);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_ids);
    ggml_free(ctx_w);

    TEST_ASSERT(std::isfinite(err) && err < 1e-4, "%s transposed ids: rel_err=%.3e", br.name, err);
    printf("  [PASS] %-8s TRANSPOSED_IDS_MOE (rejected supports_op + CPU fallback) rel_err=%.2e\n", br.name, err);
    return true;
}

// LLAMA-08: Large MoE batch exceeding 65535 pairs (8200 * 8 = 65600) with missing (-1) expert IDs
static bool test_vk_large_moe_batch(const backend_run & br, const ftq_case & moe_c) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    const int64_t n_tokens = 8200;
    const int64_t top_k = 8;
    std::mt19937 rng(7008);
    std::vector<float> x((size_t) moe_c.K * n_tokens);
    fill_rand(x, rng);

    std::vector<int32_t> ids((size_t) top_k * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < top_k; ++s) {
            if ((t == 0 || t == n_tokens - 1 || t == 8191) && s == top_k - 1) {
                ids[t * top_k + s] = -1;
            } else {
                ids[t * top_k + s] = (int32_t) ((t + s) % moe_c.n_exp);
            }
        }
    }

    // Precompute per-expert outputs for unique tokens modulo n_exp or run test_ftq_gemv_f32 directly on boundary tokens + sample
    std::vector<ftq_tensor> experts((size_t) moe_c.n_exp);
    for (int64_t e = 0; e < moe_c.n_exp; ++e) {
        if (!ftq_case_view(moe_c, e, experts[e])) {
            return false;
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * tw   = ftq_new_tensor(ctx_w, moe_c);
    ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, moe_c.K, 1, n_tokens);
    ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
    TEST_ASSERT(buf_w != nullptr && buf != nullptr, "large moe bufs");
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(tw,   moe_c.data.data(), 0, moe_c.data.size());
    ggml_backend_tensor_set(tx,   x.data(),          0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tids, ids.data(),        0, ids.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);
    TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "large moe compute");

    std::vector<float> out((size_t) moe_c.N * top_k * n_tokens);
    ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);

    // Check boundary tokens around 65535 pairs (t=0, 8190, 8191, 8192, n_tokens-1) + missing -1 zeroing
    std::vector<float> tmp_ref((size_t) moe_c.N);
    double max_err = 0.0;
    for (int64_t t : { (int64_t) 0, (int64_t) 100, (int64_t) 8190, (int64_t) 8191, (int64_t) 8192, n_tokens - 1 }) {
        for (int64_t s = 0; s < top_k; ++s) {
            const float * got = out.data() + (t * top_k + s) * moe_c.N;
            const int32_t eid = ids[t * top_k + s];
            if (eid < 0) {
                for (int64_t r = 0; r < moe_c.N; ++r) {
                    TEST_ASSERT(got[r] == 0.0f, "%s large moe missing slot not zeroed at t=%" PRId64, br.name, t);
                }
            } else {
                TEST_ASSERT(test_ftq_gemv_f32(&experts[eid], x.data() + t * moe_c.K, tmp_ref.data()) == FTQ_OK, "large moe ref");
                max_err = std::max(max_err, rel_err(got, tmp_ref.data(), (size_t) moe_c.N));
            }
        }
    }
    TEST_ASSERT(std::isfinite(max_err) && max_err < 3e-3, "%s large moe (65600 pairs): rel_err=%.3e", br.name, max_err);
    printf("  [PASS] %-8s LARGE_MOE_BATCH (8200x8=65600 pairs) rel_err=%.2e\n", br.name, max_err);
    return true;
}

// LLAMA-09 + LLAMA-10 hygiene: non-ROT_OUT prefill scratch & GGML_VK_FTQ_PREFILL mode parsing
static bool test_vk_prefill_modes_and_scratch(const backend_run & br, ftq::ThreadPool & pool) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    // 1) Mode parsing via FP16 dynamic range separator (scale ~70000 overflows decode_f16, finite in fused F32 GEMM)
    ftq_case hi_scale{ "w128x128_4bpw_hiscale", 128, 128, 1, FTQ_BPW_4_000, 0, 0, {} };
    if (!encode_fp32_scale_case(hi_scale, pool, 7009, 70000.0f)) {
        return false;
    }

    auto run_mode_batch = [&](const char * mode_val, int64_t B, bool & out_finite, double & out_err) -> bool {
        ScopedEnvVar env("GGML_VK_FTQ_PREFILL", mode_val);
        std::mt19937 rng(7009 + (uint32_t) B);
        std::vector<float> x((size_t) hi_scale.K * B);
        fill_rand(x, rng);
        for (float & v : x) {
            v *= 1e-4f;
        }
        std::vector<float> ref;
        if (!ref_mul_mat(hi_scale, x, B, ref)) {
            return false;
        }

        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, hi_scale);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hi_scale.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        TEST_ASSERT(buf_w != nullptr && buf != nullptr, "prefill mode bufs");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, hi_scale.data.data(), 0, hi_scale.data.size());
        ggml_backend_tensor_set(tx, x.data(),             0, x.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "prefill mode compute");

        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);

        out_finite = true;
        for (float v : out) {
            if (!std::isfinite(v)) {
                out_finite = false;
                break;
            }
        }
        out_err = out_finite ? rel_err(out.data(), ref.data(), ref.size()) : 1e9;
        return true;
    };

    bool fin_auto_31 = false, fin_auto_32 = false;
    double err_auto_31 = 0.0, err_auto_32 = 0.0;
    if (!run_mode_batch("auto", 31, fin_auto_31, err_auto_31) ||
        !run_mode_batch("auto", 32, fin_auto_32, err_auto_32)) {
        return false;
    }
    TEST_ASSERT(fin_auto_31 && err_auto_31 < 3e-3, "%s prefill auto B=31 failed: fin=%d err=%.3e", br.name, (int) fin_auto_31, err_auto_31);

    const bool fp16_prefill_active = !fin_auto_32;
    for (const char * fused_alias : { "fused", "off" }) {
        for (int64_t B : { (int64_t) 31, (int64_t) 32 }) {
            bool fin = false;
            double err = 0.0;
            if (!run_mode_batch(fused_alias, B, fin, err)) {
                return false;
            }
            TEST_ASSERT(fin && err < 3e-3, "%s prefill %s B=%" PRId64 " must use fused F32 (fin=%d err=%.3e)",
                        br.name, fused_alias, B, (int) fin, err);
        }
    }
    if (fp16_prefill_active) {
        for (const char * dequant_alias : { "dequant", "on" }) {
            for (int64_t B : { (int64_t) 31, (int64_t) 32 }) {
                bool fin = false;
                double err = 0.0;
                if (!run_mode_batch(dequant_alias, B, fin, err)) {
                    return false;
                }
                TEST_ASSERT(!fin, "%s prefill %s B=%" PRId64 " must select F16 dequant prefill",
                            br.name, dequant_alias, B);
            }
        }
        bool fin_unk_31 = false, fin_unk_32 = false;
        double err_unk_31 = 0.0, err_unk_32 = 0.0;
        if (!run_mode_batch("bogus_prefill_mode", 31, fin_unk_31, err_unk_31) ||
            !run_mode_batch("bogus_prefill_mode", 32, fin_unk_32, err_unk_32)) {
            return false;
        }
        TEST_ASSERT(fin_unk_31 && err_unk_31 < 3e-3 && !fin_unk_32,
                    "%s unknown prefill mode must fall back to auto", br.name);
    }

    // 2) Fresh Vulkan context non-ROT_OUT prefill (exercises OP_DECODE zero scratch path)
    {
        ScopedEnvVar env("GGML_VK_FTQ_PREFILL", "dequant");
        ftq_case norot_1k{ "w1024x1024_4bpw_norot", 1024, 1024, 1, FTQ_BPW_4_000, 0, 0, {} };
        if (!ftq_case_encode(norot_1k, pool, 7010)) {
            return false;
        }
        std::mt19937 rng(7010);
        const int64_t B = 40;
        std::vector<float> x((size_t) norot_1k.K * B);
        fill_rand(x, rng);
        std::vector<float> ref;
        if (!ref_mul_mat(norot_1k, x, B, ref)) {
            return false;
        }

        ggml_backend_t vk_fresh = ggml_backend_dev_init(ggml_backend_get_device(br.backend), nullptr);
        TEST_ASSERT(vk_fresh != nullptr, "fresh vk init");

        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, norot_1k);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, norot_1k.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, vk_fresh);
        ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, vk_fresh);
        TEST_ASSERT(buf_w != nullptr && buf != nullptr, "fresh vk bufs");
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, norot_1k.data.data(), 0, norot_1k.data.size());
        ggml_backend_tensor_set(tx, x.data(),             0, x.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(vk_fresh, gf) == GGML_STATUS_SUCCESS, "fresh vk norot compute");

        std::vector<float> out(ref.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        ggml_backend_free(vk_fresh);

        const double err = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(err) && err < 1.5e-2, "%s norot 1k prefill: rel_err=%.3e", br.name, err);
    }

    printf("  [PASS] %-8s PREFILL_MODES(auto/fused/dequant/on/off, fp16=%d) & NON_ROTOUT_SCRATCH\n",
           br.name, (int) fp16_prefill_active);
    return true;
}

static bool test_ftq_dup_tensor_preserves_strides(const ftq_case & c_2d, const ftq_case & c_3d) {
    ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context * ctx_src = ggml_init(ip);
    ggml_context * ctx_dst = ggml_init(ip);
    const ftq_case * list[2] = { &c_2d, &c_3d };
    bool ok = true;
    for (int k = 0; k < 2; ++k) {
        const ftq_case & c = *list[k];
        ggml_tensor * src = ftq_new_tensor(ctx_src, c);
        ggml_tensor * dup = ggml_dup_tensor(ctx_dst, src);
        bool match = dup != nullptr && dup->type == GGML_TYPE_FTQ;
        for (int d = 0; d < GGML_MAX_DIMS && match; ++d) {
            match = match && (dup->ne[d] == src->ne[d]) && (dup->nb[d] == src->nb[d]);
        }
        match = match && (ggml_nbytes(dup) == ggml_nbytes(src)) && ggml_is_contiguous(dup);
        if (!match) {
            fprintf(stderr, "FAIL: ggml_dup_tensor lost FTQ strides for %s (dup nb=[%zu,%zu,%zu,%zu] vs src nb=[%zu,%zu,%zu,%zu])\n",
                    c.name.c_str(),
                    dup ? dup->nb[0] : 0, dup ? dup->nb[1] : 0, dup ? dup->nb[2] : 0, dup ? dup->nb[3] : 0,
                    src->nb[0], src->nb[1], src->nb[2], src->nb[3]);
            ok = false;
        }
    }

    // Regression: when no_alloc == false, ggml_dup_tensor must allocate ggml_nbytes(src)
    // bytes for FTQ tensors (not logical element count), even when blob > ne0*ne1*ne2*ne3.
    {
        ggml_tensor * src = ftq_new_tensor(ctx_src, c_2d);
        const size_t logical = (size_t) ggml_nelements(src);
        const size_t inflated_blob = logical + 1024;
        src->nb[2] = inflated_blob;
        src->nb[3] = inflated_blob * (size_t) src->ne[2];
        const size_t expected_bytes = ggml_nbytes(src);

        const size_t pool_size = expected_bytes + ggml_tensor_overhead() * 4 + 4096;
        ggml_init_params ap = { pool_size, nullptr, false };
        ggml_context * ctx_alloc = ggml_init(ap);
        const size_t before = ggml_used_mem(ctx_alloc);
        ggml_tensor * dup = ggml_dup_tensor(ctx_alloc, src);
        const size_t after = ggml_used_mem(ctx_alloc);
        ggml_tensor * neighbor = ggml_new_tensor_1d(ctx_alloc, GGML_TYPE_I32, 4);
        if (neighbor && neighbor->data) {
            const uint32_t magic[4] = { 0xDEADBEEFu, 0xCAFEBABEu, 0x12345678u, 0x9ABCDEF0u };
            std::memcpy(neighbor->data, magic, sizeof(magic));
            if (!dup || !dup->data || after - before < ggml_tensor_overhead() + expected_bytes) {
                fprintf(stderr, "FAIL: ggml_dup_tensor under-allocated FTQ tensor (used=%zu < needed=%zu)\n",
                        after - before, ggml_tensor_overhead() + expected_bytes);
                ok = false;
            } else {
                std::memset(dup->data, 0x5A, expected_bytes);
                if (std::memcmp(neighbor->data, magic, sizeof(magic)) != 0) {
                    fprintf(stderr, "FAIL: ggml_dup_tensor FTQ write corrupted neighbor tensor\n");
                    ok = false;
                }
            }
        } else {
            fprintf(stderr, "FAIL: failed to allocate neighbor tensor in ggml_dup_tensor test\n");
            ok = false;
        }
        ggml_free(ctx_alloc);
    }

#if !defined(_WIN32)
    // Regression: ggml_nbytes / ggml_dup_tensor must abort on FTQ byte-size multiplication overflow.
    {
        const pid_t pid = fork();
        if (pid == 0) {
            if (!std::freopen("/dev/null", "w", stderr)) {
                _exit(2);
            }
            struct ggml_tensor bad{};
            bad.type  = GGML_TYPE_FTQ;
            bad.ne[0] = 128;
            bad.ne[1] = 128;
            bad.ne[2] = 2;
            bad.ne[3] = 1;
            bad.nb[2] = (SIZE_MAX / 2u) + 1u;
            bad.nb[3] = bad.nb[2];
            volatile size_t sink = ggml_nbytes(&bad);
            (void) sink;
            _exit(0);
        }
        if (pid > 0) {
            int status = 0;
            if (waitpid(pid, &status, 0) != pid || !WIFSIGNALED(status)) {
                fprintf(stderr, "FAIL: ggml_nbytes did not abort on FTQ byte-size overflow (status=%d)\n", status);
                ok = false;
            }
        }
    }
#endif

    ggml_free(ctx_dst);
    ggml_free(ctx_src);
    return ok;
}

#ifdef GGML_FTQ_TEST_HOST
static bool test_vk_host_update(const backend_run & br, bool pinned, bool late_usage = false) {
    ftq_case a;
    a.K = a.N = 128;
    a.rate_q3 = 32;
    a.flags = FTQ_FLAG_ROW_TILE;
    ftq_case b = a;
    TEST_ASSERT(ftq_case_fill_synthetic(a, 3) && ftq_case_fill_synthetic(b, 77), "host update data");
    auto dev = ggml_backend_get_device(br.backend);
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    auto cw = ggml_init(ip);
    auto ctx = ggml_init(ip);
    auto w = ftq_new_tensor(cw, a);
    auto src = ftq_new_tensor(cw, b);
    auto buft = pinned ? ggml_backend_dev_host_buffer_type(dev) : ggml_backend_get_default_buffer_type(br.backend);
    auto bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    TEST_ASSERT(bw, "host update weights");
    if (!late_usage) {
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_backend_tensor_set(w, a.data.data(), 0, a.data.size());
    ggml_backend_tensor_set(src, b.data.data(), 0, b.data.size());
    auto ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto out = ggml_get_rows(ctx, w, ids);
    auto gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
    int32_t id = 2;
    ggml_backend_tensor_set(ids, &id, 0, sizeof(id));
    auto run = [&](std::vector<float> & row) {
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "host update compute");
        ggml_backend_tensor_get(out, row.data(), 0, row.size() * sizeof(float));
        return true;
    };
    std::vector<float> before(a.K), after(a.K), expected(a.K);
    TEST_ASSERT(run(before), "warm");
    if (pinned) {
        ggml_backend_tensor_set(w, b.data.data(), 0, b.data.size());
    } else {
        auto writer = ggml_backend_dev_init(dev, nullptr);
        TEST_ASSERT(writer, "second Vulkan context");
        ggml_backend_tensor_copy_async(writer, writer, src, w);
        if (late_usage) {
            ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        TEST_ASSERT(run(after), "read before submission");
        ggml_backend_synchronize(writer);
        ggml_backend_free(writer);
    }
    TEST_ASSERT(run(after), "read after update");
    ggml_backend_tensor_set(w, b.data.data(), 0, b.data.size());
    TEST_ASSERT(run(expected), "reference");
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(bw);
    ggml_free(ctx);
    ggml_free(cw);
    TEST_ASSERT(before != after && after == expected, "stale host weight (pinned=%d)", int(pinned));
    return true;
}

// Force both host paths on small buffers, independent of the device SSBO limit.
static bool test_vk_host_reuse(const backend_run & br) {
    ftq_case c;
    c.name = "host_cache";
    c.K = c.N = 128;
    c.n_exp = 2;
    c.rate_q3 = 32;
    c.flags = FTQ_FLAG_ROW_TILE;
    TEST_ASSERT(ftq_case_fill_synthetic(c, 47), "host test weights");
    ScopedEnvVar env("GGML_VK_FTQ_TEST_HOST", "1");
    ggml_log_callback prev;
    void * user;
    ggml_log_get(&prev, &user);
    int reads = 0;
    ggml_log_set([](ggml_log_level, const char * text, void * data) {
        if (std::strstr(text, "FTQ host weight read")) {
            ++*static_cast<int *>(data);
        }
    }, &reads);
#ifdef FTQ_TEST_COUNTERS
    const ftq_test_snapshot transfers;
#endif
    const bool rows = test_get_rows(br, c);
    const int row_reads = reads;
    const bool moe = test_mul_mat_id(br, c, 4, 2, false);
    const int moe_reads = reads - row_reads;
    reads = 0;
    bool limited;
    {
        ScopedEnvVar tiny("GGML_VK_FTQ_TEST_HOST", "tiny");
        limited = test_get_rows(br, c, /*resident=*/false);
    }
    ggml_log_set(prev, user);
    TEST_ASSERT(limited && reads == 4, "host cache byte limit ignored, reads=%d", reads);
#ifdef FTQ_TEST_COUNTERS
    TEST_ASSERT(transfers.delta(FTQ_TEST_DOWNLOAD) == 8 * c.blob_bytes, "incorrect host transfer byte count");
    TEST_ASSERT(transfers.delta(FTQ_TEST_EVICT) == 3, "expected three capacity evictions");
#endif
    const bool fresh = test_vk_host_update(br, false) && test_vk_host_update(br, false, true);
    const bool uma = ggml_backend_dev_type(ggml_backend_get_device(br.backend)) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    if (!uma) {
        printf("  [SKIP] %s pinned host update requires UMA\n", br.name);
    }
    const bool pinned = !uma || test_vk_host_update(br, true);
    TEST_ASSERT(rows && moe && fresh && pinned, "host fallback correctness");
    TEST_ASSERT(row_reads == 2 && moe_reads == 2,
                "expected one download per slice, got GET_ROWS=%d MoE=%d", row_reads, moe_reads);

    // 100 resident warm host-cache calls on FTQ_LUT_E2M1_1024 (built-in P1_UNROT and 1024-byte custom LUT).
    for (int custom = 0; custom < 2; ++custom) {
        ftq_case ec;
        ec.name    = custom ? "host_cache_e2m1_custom" : "host_cache_e2m1_unrot";
        ec.K       = 128;
        ec.N       = 128;
        ec.n_exp   = 2;
        ec.rate_q3 = FTQ_BPW_2_500;
        ec.flags   = FTQ_FLAG_ROW_TILE | (custom ? FTQ_FLAG_CUSTOM_LUT : 0u);
        const std::vector<uint8_t> hc_clut = ftq_make_custom_e2m1_lut(9047u);
        TEST_ASSERT(ftq_case_fill_synthetic(
                        ec, 147u + (uint32_t) custom, FTQ_LUT_E2M1_1024,
                        custom ? FTQ_LUT_ID_CUSTOM : FTQ_LUT_ID_E2M1_P1_UNROT,
                        custom ? &hc_clut : nullptr),
                    "e2m1 host cache weights");
        int e_reads = 0;
        ggml_log_set([](ggml_log_level, const char * text, void * data) {
            if (std::strstr(text, "FTQ host weight read")) {
                ++*static_cast<int *>(data);
            }
        }, &e_reads);
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot e_transfers;
#endif
        const bool e_rows = test_get_rows(br, ec, true, 101);
        const int  e_row_reads = e_reads;
        const bool e_moe  = test_mul_mat_id(br, ec, 4, 2, false, false, 0, 101);
        const int  e_moe_reads = e_reads - e_row_reads;
        ggml_log_set(prev, user);
        TEST_ASSERT(e_rows && e_moe, "e2m1 host fallback 100-iter correctness (custom=%d)", custom);
        TEST_ASSERT(e_row_reads == 2 && e_moe_reads == 2,
                    "e2m1 host cache expected 2 downloads per 2-slice buffer across 101 calls, got GET_ROWS=%d MoE=%d",
                    e_row_reads, e_moe_reads);
#ifdef FTQ_TEST_COUNTERS
        TEST_ASSERT(e_transfers.delta(FTQ_TEST_DOWNLOAD) == 4 * ec.blob_bytes,
                    "e2m1 host cache unexpected download bytes");
#endif
    }
    return true;
}

#endif

#ifdef FTQ_TEST_COUNTERS
// Reuse the exact storage address without depending on malloc returning it.
static bool test_cpu_buffer_generation(const backend_run & br) {
    ftq_case c;
    c.K = c.N = 128;
    c.rate_q3 = 8;
    c.flags = FTQ_FLAG_ROW_TILE;
    std::vector<uint8_t> storage;
    std::vector<float> previous;
    for (int generation = 0; generation < 2; ++generation) {
        TEST_ASSERT(ftq_case_fill_synthetic(c, 31 + generation), "generation fixture");
        if (storage.empty()) { storage.resize(c.blob_bytes + 255); }
        auto * base = reinterpret_cast<void *>((uintptr_t(storage.data()) + 255) & ~uintptr_t(255));
        std::memcpy(base, c.data.data(), c.blob_bytes);
        auto * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
        auto * w = ftq_new_tensor(ctx, c);
        auto bw = ggml_backend_cpu_buffer_from_ptr(base, c.blob_bytes);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        TEST_ASSERT(ggml_backend_tensor_alloc(bw, w, base) == GGML_STATUS_SUCCESS, "borrowed storage");
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        auto * out = ggml_get_rows(ctx, w, ids);
        auto * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        const int32_t id = 8;
        ggml_backend_tensor_set(ids, &id, 0, sizeof(id));
        std::weak_ptr<ggml_ftq_cpu_cache> cache = ggml_ftq_cpu_cache_for(bw);
        const ftq_test_snapshot work;
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "generation graph");
        std::vector<float> row(c.K);
        ggml_backend_tensor_get(out, row.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(bw);
        ggml_free(ctx);
        TEST_ASSERT(cache.expired() && work.delta(FTQ_TEST_BIND) == 1, "binding survived buffer generation");
        TEST_ASSERT(previous != row, "address reuse returned stale data");
        previous = std::move(row);
    }
    return true;
}

static bool test_backend_work(const backend_run & br) {
    if (br.is_cpu) {
        if (!test_cpu_buffer_generation(br)) { return false; }
        for (int rows : {1024, 65536, 1048576}) {
            if (!test_cpu_row_work(br, rows)) { return false; }
        }
    }
    ftq_case c;
    c.name = "work";
    c.K = c.N = 128;
    c.rate_q3 = 32;
    TEST_ASSERT(ftq_case_fill_synthetic(c, 71), "dense work fixture");
    if (!br.is_cpu && !test_get_rows(br, c, true, 101)) { return false; }
    if (!test_mul_mat(br, c, 1, 1, 101) || !test_mul_mat(br, c, 40, 1, 101)) { return false; }
    for (int experts : {2, 64}) {
        c.n_exp = experts;
        TEST_ASSERT(ftq_case_fill_synthetic(c, 83), "expert work fixture");
        if (!test_mul_mat_id(br, c, 1, 2, false, false, 0, 101)) { return false; }
    }

    // 100 resident warm calls on FTQ_LUT_E2M1_1024 (built-in P1_UNROT and shared 1024-byte custom LUT).
    ftq_case e2m1_w;
    e2m1_w.name    = "work_e2m1_unrot";
    e2m1_w.K       = 128;
    e2m1_w.N       = 128;
    e2m1_w.rate_q3 = FTQ_BPW_2_500;
    TEST_ASSERT(ftq_case_fill_synthetic(e2m1_w, 171, FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_P1_UNROT), "e2m1 dense work fixture");
    if (!br.is_cpu && !test_get_rows(br, e2m1_w, true, 101)) { return false; }
    if (!test_mul_mat(br, e2m1_w, 1, 1, 101) || !test_mul_mat(br, e2m1_w, 40, 1, 101)) { return false; }
    for (int experts : {2, 16}) {
        e2m1_w.n_exp = experts;
        TEST_ASSERT(ftq_case_fill_synthetic(e2m1_w, 183, FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_P1_UNROT), "e2m1 expert work fixture");
        if (!test_mul_mat_id(br, e2m1_w, 1, 2, false, false, 0, 101)) { return false; }
    }

    ftq_case e2m1_cw;
    e2m1_cw.name    = "work_e2m1_custom";
    e2m1_cw.K       = 128;
    e2m1_cw.N       = 128;
    e2m1_cw.rate_q3 = FTQ_BPW_2_500;
    e2m1_cw.flags   = FTQ_FLAG_CUSTOM_LUT;
    const std::vector<uint8_t> work_clut = ftq_make_custom_e2m1_lut(7717u);
    TEST_ASSERT(ftq_case_fill_synthetic(e2m1_cw, 271, FTQ_LUT_E2M1_1024, FTQ_LUT_ID_CUSTOM, &work_clut), "e2m1 custom dense work fixture");
    if (!test_mul_mat(br, e2m1_cw, 1, 1, 101)) { return false; }
    e2m1_cw.n_exp = 4;
    TEST_ASSERT(ftq_case_fill_synthetic(e2m1_cw, 283, FTQ_LUT_E2M1_1024, FTQ_LUT_ID_CUSTOM, &work_clut), "e2m1 custom shared expert work fixture");
    if (!test_mul_mat_id(br, e2m1_cw, 1, 2, false, false, 0, 101)) { return false; }
    return true;
}
#endif

struct ftq_e2m1_suite {
    ftq_case unrot_dense;
    ftq_case unrot_dense_b;
    ftq_case rot_dense;
    ftq_case rot_lo_dense;
    ftq_case custom_dense;
    ftq_case custom_moe_shared;
    ftq_case custom_moe_mixed;
    ftq_case moe_split_a;
    ftq_case moe_split_b;
    ftq_case moe_packed_unrot;
    ftq_case row_tile_unrot;
    ftq_case row_tile_rotin;
    ftq_case rotout_moe;
    ftq_case var_rate_unrot;
};

static bool ftq_e2m1_suite_init(ftq_e2m1_suite & s, ftq::ThreadPool & pool, uint32_t & seed) {
    const std::vector<uint8_t> clut_a = ftq_make_custom_e2m1_lut(5101u);
    const std::vector<uint8_t> clut_b = ftq_make_custom_e2m1_lut(5102u);

    s.unrot_dense       = { "e2m1_256x256_unrot",       256, 256, 1,  FTQ_BPW_2_500, 0, 0, {} };
    s.unrot_dense_b     = { "e2m1_256x256_unrot_b",     256, 256, 1,  FTQ_BPW_2_500, 0, 0, {} };
    s.rot_dense         = { "e2m1_200x144_rot",         200, 144, 1,  FTQ_BPW_2_500, FTQ_FLAG_ROT_BOTH_128, 0, {} };
    s.rot_lo_dense      = { "e2m1_128x128_rot_lo",      128, 128, 1,  FTQ_BPW_1_500, FTQ_FLAG_ROT_BOTH_128, 0, {} };
    s.custom_dense      = { "e2m1_128x128_custom",      128, 128, 1,  FTQ_BPW_2_500, FTQ_FLAG_CUSTOM_LUT, 0, {} };
    s.custom_moe_shared = { "e2m1_128x128x4_cust_sh",   128, 128, 4,  FTQ_BPW_2_500, FTQ_FLAG_CUSTOM_LUT, 0, {} };
    s.custom_moe_mixed  = { "e2m1_128x128x4_cust_mx",   128, 128, 4,  FTQ_BPW_2_500, FTQ_FLAG_CUSTOM_LUT, 0, {} };
    s.moe_split_a       = { "e2m1_moe128x128x8_a",      128, 128, 8,  FTQ_BPW_2_500, 0, 0, {} };
    s.moe_split_b       = { "e2m1_moe128x128x8_b",      128, 128, 8,  FTQ_BPW_2_500, 0, 0, {} };
    s.moe_packed_unrot  = { "e2m1_moe128x256x10_unrot", 128, 256, 10, FTQ_BPW_2_500, 0, 0, {} };
    s.row_tile_unrot    = { "e2m1_128x67_rowtile",      128, 67,  1,  FTQ_BPW_2_500, FTQ_FLAG_ROW_TILE, 0, {} };
    s.row_tile_rotin    = { "e2m1_256x67x2_rt_rotin",   256, 67,  2,  FTQ_BPW_2_500, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, 0, {} };
    s.rotout_moe        = { "e2m1_128x144x2_rotout",    128, 144, 2,  FTQ_BPW_2_500, FTQ_FLAG_ROT_OUT_128, 0, {} };
    s.var_rate_unrot    = { "e2m1_192x144_varrate",     192, 144, 1,  0,             FTQ_FLAG_VAR_RATE, 0, {} };

    const uint32_t vr_tile_rows = (uint32_t) ((s.var_rate_unrot.N + 15) / 16);
    std::vector<uint16_t> vr_rates(vr_tile_rows);
    for (uint32_t tr = 0; tr < vr_tile_rows; ++tr) {
        vr_rates[tr] = (tr % 3 == 0) ? FTQ_BPW_2_000 : ((tr % 3 == 1) ? FTQ_BPW_2_500 : FTQ_BPW_3_000);
    }

    return ftq_case_encode_e2m1(s.unrot_dense,       pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.unrot_dense_b,     pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.rot_dense,         pool, seed++, FTQ_LUT_ID_E2M1_P1_ROT) &&
           ftq_case_encode_e2m1(s.rot_lo_dense,      pool, seed++, FTQ_LUT_ID_E2M1_P1_ROT_LO) &&
           ftq_case_encode_e2m1(s.custom_dense,      pool, seed++, FTQ_LUT_ID_CUSTOM, &clut_a) &&
           ftq_case_encode_e2m1(s.custom_moe_shared, pool, seed++, FTQ_LUT_ID_CUSTOM, &clut_a) &&
           ftq_case_encode_e2m1(s.custom_moe_mixed,  pool, seed++, FTQ_LUT_ID_CUSTOM, &clut_a, &clut_b) &&
           ftq_case_encode_e2m1(s.moe_split_a,       pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.moe_split_b,       pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.moe_packed_unrot,  pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.row_tile_unrot,    pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT) &&
           ftq_case_encode_e2m1(s.row_tile_rotin,    pool, seed++, FTQ_LUT_ID_E2M1_P1_ROT) &&
           ftq_case_encode_e2m1(s.rotout_moe,        pool, seed++, FTQ_LUT_ID_E2M1_P1_ROT) &&
           ftq_case_encode_e2m1(s.var_rate_unrot,    pool, seed++, FTQ_LUT_ID_E2M1_P1_UNROT, nullptr, nullptr, &vr_rates);
}

static bool test_ftq_e2m1_lut_ladder_and_corrupt(const ftq_e2m1_suite & s) {
    TEST_ASSERT(ftq_lut_byte_size(FTQ_LUT_E2M1_1024) == 1024u, "FTQ_LUT_E2M1_1024 byte size must be 1024");
    for (uint16_t id : { (uint16_t) FTQ_LUT_ID_GAUSS_FIB,
                         (uint16_t) FTQ_LUT_ID_E2M1_S150,
                         (uint16_t) FTQ_LUT_ID_E2M1_R165,
                         (uint16_t) FTQ_LUT_ID_E2M1_P1_ROT,
                         (uint16_t) FTQ_LUT_ID_E2M1_P1_UNROT,
                         (uint16_t) FTQ_LUT_ID_E2M1_P1_ROT_LO }) {
        const auto * lut = static_cast<const uint8_t *>(ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, id, FTQ_LUT_VER_V1));
        TEST_ASSERT(lut != nullptr, "missing built-in E2M1 LUT id=%u", (unsigned) id);
        for (size_t i = 0; i < FTQ_LUT_FIB1024; ++i) {
            TEST_ASSERT((lut[i] & 0x88u) == 0u, "built-in E2M1 LUT id=%u has sign bit set at %zu", (unsigned) id, i);
        }
    }
    TEST_ASSERT(ftq_default_lut_id(FTQ_LUT_E2M1_1024, 0u, FTQ_BPW_2_500) == FTQ_LUT_ID_E2M1_P1_UNROT, "E2M1 unrot default id");
    TEST_ASSERT(ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_500) == FTQ_LUT_ID_E2M1_P1_ROT, "E2M1 rot default id");
    TEST_ASSERT(ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_1_500) == FTQ_LUT_ID_E2M1_P1_ROT_LO, "E2M1 rot_lo default id");

#ifdef FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3
    for (uint16_t rq = FTQ_RATE_Q3_MIN; rq <= FTQ_RATE_Q3_MAX; ++rq) {
        const uint8_t want_unrot = (rq >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3) ? FTQ_LUT_FP16_1024
                                 : (rq <= FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3) ? FTQ_LUT_E2M1_1024
                                                                              : FTQ_LUT_INT8_1024;
        TEST_ASSERT(ftq_default_lut_kind(rq) == want_unrot, "ftq_default_lut_kind(%u)", (unsigned) rq);
        TEST_ASSERT(ftq_default_lut_kind_for(0u, rq) == want_unrot, "ftq_default_lut_kind_for(0, %u)", (unsigned) rq);
        TEST_ASSERT(ftq_default_lut_kind_for(FTQ_FLAG_ROW_TILE, rq) == want_unrot, "ftq_default_lut_kind_for(ROW_TILE, %u)", (unsigned) rq);

        for (uint32_t rflags : { (uint32_t) FTQ_FLAG_ROT_IN_128, (uint32_t) FTQ_FLAG_ROT_OUT_128, (uint32_t) FTQ_FLAG_ROT_BOTH_128 }) {
            const uint8_t want_rot = (rq >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3) ? FTQ_LUT_FP16_1024
                                   : (rq <= FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3) ? FTQ_LUT_E2M1_1024
                                                                              : FTQ_LUT_INT8_1024;
            TEST_ASSERT(ftq_default_lut_kind_for(rflags, rq) == want_rot, "ftq_default_lut_kind_for(0x%x, %u)", rflags, (unsigned) rq);
        }

        ftq_format fmt{};
        ftq_format_init(&fmt, 128u, 128u, rq);
        TEST_ASSERT(fmt.lut_kind == want_unrot, "ftq_format_init lut_kind(%u)", (unsigned) rq);
        TEST_ASSERT(fmt.lut_id == ftq_default_lut_id(want_unrot, 0u, rq), "ftq_format_init lut_id(%u)", (unsigned) rq);
        TEST_ASSERT(ftq_format_validate(&fmt) == FTQ_OK, "ftq_format_init validate(%u)", (unsigned) rq);

        ftq_format_set_flags(&fmt, FTQ_FLAG_ROT_BOTH_128);
        const uint8_t want_rot = ftq_default_lut_kind_for(FTQ_FLAG_ROT_BOTH_128, rq);
        TEST_ASSERT(fmt.flags == FTQ_FLAG_ROT_BOTH_128 && fmt.lut_kind == want_rot &&
                    fmt.lut_id == ftq_default_lut_id(want_rot, FTQ_FLAG_ROT_BOTH_128, rq),
                    "ftq_format_set_flags(ROT_BOTH_128) at rq=%u", (unsigned) rq);
        TEST_ASSERT(ftq_format_validate(&fmt) == FTQ_OK, "ftq_format_set_flags(ROT_BOTH_128) validate(%u)", (unsigned) rq);

        ftq_format_set_flags(&fmt, FTQ_FLAG_CUSTOM_LUT);
        TEST_ASSERT(fmt.lut_id == FTQ_LUT_ID_CUSTOM && fmt.lut_version == 0u &&
                    ftq_format_validate(&fmt) == FTQ_OK,
                    "ftq_format_set_flags(CUSTOM_LUT) at rq=%u", (unsigned) rq);
    }
    {
        ftq_format fmt_ovr{};
        ftq_format_init(&fmt_ovr, 128u, 128u, FTQ_BPW_2_000);
        fmt_ovr.lut_kind = FTQ_LUT_INT8_512;
        fmt_ovr.lut_id   = FTQ_LUT_ID_GAUSS_FIB;
        ftq_format_set_flags(&fmt_ovr, FTQ_FLAG_ROT_IN_128);
        TEST_ASSERT(fmt_ovr.lut_kind == FTQ_LUT_INT8_512 && fmt_ovr.lut_id == FTQ_LUT_ID_GAUSS_FIB,
                    "ftq_format_set_flags must preserve explicit INT8_512 override");

        ftq_moe_class_desc cls_u{}, cls_r{};
        ftq_moe_class_desc_init(&cls_u, 128u, 128u, 0u, FTQ_BPW_2_000);
        ftq_moe_class_desc_init(&cls_r, 128u, 128u, FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_500);
        TEST_ASSERT(cls_u.lut_kind == ftq_default_lut_kind_for(0u, FTQ_BPW_2_000) &&
                    cls_u.lut_id == ftq_default_lut_id(cls_u.lut_kind, 0u, FTQ_BPW_2_000),
                    "ftq_moe_class_desc_init unrot");
        TEST_ASSERT(cls_r.lut_kind == ftq_default_lut_kind_for(FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_500) &&
                    cls_r.lut_id == ftq_default_lut_id(cls_r.lut_kind, FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_500),
                    "ftq_moe_class_desc_init rot");
    }
#endif

    // Corrupt custom E2M1 nibble sign bits (0x08 / 0x80 / 0x88) with valid CRC32 must be rejected with FTQ_ERROR_CORRUPT.
    ftq_blob_layout lay{};
    TEST_ASSERT(ftq_blob_parse_header(s.custom_dense.data.data(), s.custom_dense.blob_bytes, &lay) == FTQ_OK, "custom e2m1 header");
    TEST_ASSERT(lay.lut_bytes == 1024u, "custom e2m1 lut_bytes");
    {
        std::vector<uint8_t> probe = s.custom_dense.data;
        uint32_t orig_crc = 0;
        std::memcpy(&orig_crc, probe.data() + 56, sizeof(uint32_t));
        std::memset(probe.data() + 56, 0, sizeof(uint32_t));
        const uint32_t check_crc = ftq_test_crc32(probe.data(), probe.size());
        TEST_ASSERT(check_crc == orig_crc, "crc32 helper mismatch");
    }
    for (uint8_t bad_mask : { (uint8_t) 0x08u, (uint8_t) 0x80u, (uint8_t) 0x88u }) {
        for (size_t pos : { (size_t) 0u, (size_t) 511u, (size_t) 1023u }) {
            alignas(16) std::vector<uint8_t> bad = s.custom_dense.data;
            bad[(size_t) lay.lut_offset + pos] |= bad_mask;
            std::memset(bad.data() + 56, 0, sizeof(uint32_t));
            const uint32_t crc = ftq_test_crc32(bad.data(), bad.size());
            std::memcpy(bad.data() + 56, &crc, sizeof(uint32_t));

            ftq_tensor t_bad{};
            TEST_ASSERT(ftq_blob_read(bad.data(), bad.size(), &t_bad) == FTQ_ERROR_CORRUPT,
                        "ftq_blob_read accepted corrupt E2M1 nibble 0x%02x at %zu", (unsigned) bad_mask, pos);
            TEST_ASSERT(ftq_blob_read_nocrc(bad.data(), bad.size(), &t_bad) == FTQ_ERROR_CORRUPT,
                        "ftq_blob_read_nocrc accepted corrupt E2M1 nibble 0x%02x at %zu", (unsigned) bad_mask, pos);
        }
    }
    printf("  [PASS] E2M1_1024 LUT ladder, built-in IDs 1..6, and corrupt-nibble (0x08/0x80/0x88) rejection\n");
    return true;
}

static bool test_ftq_e2m1_all_glu_and_ext_fusions(const backend_run & br, const ftq_e2m1_suite & s) {
    const float sentinel_val = 12345.0f;
    const auto is_untouched = [&](const std::vector<float> & buf) {
        for (float v : buf) {
            if (v != sentinel_val) {
                return false;
            }
        }
        return true;
    };
    const double tol = br.is_cpu ? 1e-5 : 3e-3;

    // 1. Dense MM + ADD (B=1) sentinel check
    {
        const int64_t K = s.unrot_dense.K, N = s.unrot_dense.N;
        std::mt19937 rng(8101);
        std::vector<float> x(K), b(N), ref;
        fill_rand(x, rng);
        fill_rand(b, rng);
        if (!ref_mul_mat(s.unrot_dense, x, 1, ref)) {
            return false;
        }
        for (int64_t r = 0; r < N; ++r) {
            ref[r] += b[r];
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, s.unrot_dense);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, s.unrot_dense.data.data(), 0, s.unrot_dense.data.size());
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * tb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1);
        ggml_tensor * mm  = ggml_mul_mat(ctx, tw, tx);
        ggml_tensor * add = ggml_add(ctx, mm, tb);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(tb, b.data(), 0, b.size() * sizeof(float));
        std::vector<float> sent((size_t) N, sentinel_val);
        ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s E2M1 MM+ADD compute", br.name);
        std::vector<float> mm_out(sent.size()), out((size_t) N);
        ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
        ggml_backend_tensor_get(add, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        if (!br.is_cpu) {
            TEST_ASSERT(is_untouched(mm_out), "%s E2M1 MM+ADD was not fused!", br.name);
        }
        const double e = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e) && e < tol, "%s E2M1 MM+ADD rel_err=%.3e", br.name, e);
        printf("  [PASS] %-8s E2M1 FUSED MM+ADD              fused=%d rel_err=%.2e\n", br.name, (int) is_untouched(mm_out), e);
    }

    // 2. All 5 GGML GLU ops (SWIGLU, GEGLU, GEGLU_ERF, SWIGLU_OAI, SWIGLU_CLAMP) on E2M1 DUAL_GLU (dense) and PACKED_GLU (MoE)
    const char * glu_names[5] = { "SWIGLU", "GEGLU", "GEGLU_ERF", "SWIGLU_OAI", "SWIGLU_CLAMP" };
    const auto eval_glu_ref = [](int op_idx, float g, float u) -> float {
        switch (op_idx) {
            case 0: return (g / (1.0f + std::exp(-g))) * u;
            case 1: {
                const float k0 = 0.7978845608028654f;
                return 0.5f * g * (1.0f + std::tanh(k0 * (g + 0.044715f * g * g * g))) * u;
            }
            case 2: return 0.5f * g * (1.0f + std::erff(g * 0.7071067811865475f)) * u;
            case 3: {
                const float gx = std::fmin(g, 7.0f);
                const float ux = std::fmax(std::fmin(u, 7.0f), -7.0f);
                return (gx / (1.0f + std::exp(-1.702f * gx))) * (1.0f + ux);
            }
            default: {
                const float gx = std::fmin(g, 7.0f);
                const float ux = std::fmax(std::fmin(u, 7.0f), -7.0f);
                return (gx / (1.0f + std::exp(-gx))) * ux;
            }
        }
    };

    for (int op_idx = 0; op_idx < 5; ++op_idx) {
        const double glu_tol = br.is_cpu ? ((op_idx == 1 || op_idx == 2) ? 2e-4 : 1e-5) : 3e-3;
        // 2a. Dense DUAL_GLU (B=1)
        {
            const int64_t K = s.unrot_dense.K, N = s.unrot_dense.N;
            std::mt19937 rng(8200 + (uint32_t) op_idx);
            std::vector<float> x(K), rg, ru, ref(N);
            fill_rand(x, rng);
            if (!ref_mul_mat(s.unrot_dense, x, 1, rg) || !ref_mul_mat(s.unrot_dense_b, x, 1, ru)) {
                return false;
            }
            for (int64_t r = 0; r < N; ++r) {
                ref[r] = eval_glu_ref(op_idx, rg[r], ru[r]);
            }
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * twg = ftq_new_tensor(ctx_w, s.unrot_dense);
            ggml_tensor * twu = ftq_new_tensor(ctx_w, s.unrot_dense_b);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(twg, s.unrot_dense.data.data(), 0, s.unrot_dense.data.size());
            ggml_backend_tensor_set(twu, s.unrot_dense_b.data.data(), 0, s.unrot_dense_b.data.size());
            ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * mg = ggml_mul_mat(ctx, twg, tx);
            ggml_tensor * mu = ggml_mul_mat(ctx, twu, tx);
            ggml_tensor * glu = (op_idx == 0) ? ggml_swiglu_split(ctx, mg, mu)
                              : (op_idx == 1) ? ggml_geglu_split(ctx, mg, mu)
                              : (op_idx == 2) ? ggml_geglu_erf_split(ctx, mg, mu)
                              : (op_idx == 3) ? ggml_swiglu_oai(ctx, mg, mu, 1.702f, 7.0f)
                                              : ggml_swiglu_clamp(ctx, mg, mu, 7.0f);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            std::vector<float> sent((size_t) N, sentinel_val);
            ggml_backend_tensor_set(mg, sent.data(), 0, sent.size() * sizeof(float));
            ggml_backend_tensor_set(mu, sent.data(), 0, sent.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, glu);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s E2M1 DUAL %s compute", br.name, glu_names[op_idx]);
            std::vector<float> mg_out(sent.size()), mu_out(sent.size()), out((size_t) N);
            ggml_backend_tensor_get(mg, mg_out.data(), 0, mg_out.size() * sizeof(float));
            ggml_backend_tensor_get(mu, mu_out.data(), 0, mu_out.size() * sizeof(float));
            ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            const bool fused = is_untouched(mg_out) && is_untouched(mu_out);
            if (!br.is_cpu) {
                TEST_ASSERT(fused, "%s E2M1 DUAL_GLU %s was not fused!", br.name, glu_names[op_idx]);
            }
            const double e = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(e) && e < glu_tol, "%s E2M1 DUAL_GLU %s rel_err=%.3e", br.name, glu_names[op_idx], e);
        }

        // 2b. MoE PACKED_GLU (T=2, top_k=4)
        {
            const ftq_case & mc = s.moe_packed_unrot;
            const int64_t K = mc.K, N = mc.N, out_rows = N / 2, top_k = 4, T = 2;
            std::mt19937 rng(8300 + (uint32_t) op_idx);
            std::vector<float> x(K * T), ref(out_rows * top_k * T);
            fill_rand(x, rng);
            std::vector<int32_t> ids(top_k * T);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t sl = 0; sl < top_k; ++sl) {
                    ids[t * top_k + sl] = (int32_t) ((t * 3 + sl) % mc.n_exp);
                }
            }
            std::vector<float> tmp(N);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t sl = 0; sl < top_k; ++sl) {
                    ftq_tensor ft{};
                    TEST_ASSERT(ftq_case_view(mc, ids[t * top_k + sl], ft), "e2m1 moe glu view");
                    TEST_ASSERT(test_ftq_gemv_f32(&ft, x.data() + t * K, tmp.data()) == FTQ_OK, "e2m1 moe glu ref");
                    for (int64_t r = 0; r < out_rows; ++r) {
                        ref[(t * top_k + sl) * out_rows + r] = eval_glu_ref(op_idx, tmp[r], tmp[out_rows + r]);
                    }
                }
            }
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_context * ctx   = ggml_init(ip);
            ggml_tensor * tw = ftq_new_tensor(ctx_w, mc);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(tw, mc.data.data(), 0, mc.data.size());
            ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
            ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, T);
            ggml_tensor * mm   = ggml_mul_mat_id(ctx, tw, tx, tids);
            ggml_tensor * glu  = nullptr;
            if (op_idx == 0) {
                glu = ggml_swiglu(ctx, mm);
            } else if (op_idx == 1) {
                glu = ggml_geglu(ctx, mm);
            } else if (op_idx == 2) {
                glu = ggml_geglu_erf(ctx, mm);
            } else {
                ggml_tensor * gv = ggml_view_3d(ctx, mm, out_rows, top_k, T, mm->nb[1], mm->nb[2], 0);
                ggml_tensor * uv = ggml_view_3d(ctx, mm, out_rows, top_k, T, mm->nb[1], mm->nb[2], (size_t) out_rows * sizeof(float));
                glu = (op_idx == 3) ? ggml_swiglu_oai(ctx, gv, uv, 1.702f, 7.0f)
                                    : ggml_swiglu_clamp(ctx, gv, uv, 7.0f);
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
            ggml_backend_tensor_set(tids, ids.data(), 0, ids.size() * sizeof(int32_t));
            std::vector<float> sent((size_t) ggml_nelements(mm), sentinel_val);
            ggml_backend_tensor_set(mm, sent.data(), 0, sent.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, glu);
            TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s E2M1 MOE %s compute", br.name, glu_names[op_idx]);
            std::vector<float> mm_out(sent.size()), out(ref.size());
            ggml_backend_tensor_get(mm, mm_out.data(), 0, mm_out.size() * sizeof(float));
            ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx);
            ggml_free(ctx_w);
            const bool fused = is_untouched(mm_out);
            if (!br.is_cpu) {
                TEST_ASSERT(fused, "%s E2M1 MOE PACKED_GLU %s was not fused!", br.name, glu_names[op_idx]);
            }
            const double e = rel_err(out.data(), ref.data(), ref.size());
            TEST_ASSERT(std::isfinite(e) && e < glu_tol, "%s E2M1 MOE PACKED_GLU %s rel_err=%.3e", br.name, glu_names[op_idx], e);
            printf("  [PASS] %-8s E2M1 FUSED GLU %-12s    fused=%d rel_err=%.2e\n", br.name, glu_names[op_idx], (int) fused, e);
        }
    }

    // 3. EXT_UP_GLU with dual-output pre_mm escape { gate_mm, pre_mm(output), VIEW, CONT, GLU } (B=1)
    {
        const int64_t K = s.unrot_dense.K, N = s.unrot_dense.N;
        std::mt19937 rng(8401);
        std::vector<float> x(K), rg, rpre, ref(N);
        fill_rand(x, rng);
        if (!ref_mul_mat(s.unrot_dense, x, 1, rg) || !ref_mul_mat(s.unrot_dense_b, x, 1, rpre)) {
            return false;
        }
        for (int64_t r = 0; r < N; ++r) {
            ref[r] = (rg[r] / (1.0f + std::exp(-rg[r]))) * rpre[r];
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * twg = ftq_new_tensor(ctx_w, s.unrot_dense);
        ggml_tensor * twp = ftq_new_tensor(ctx_w, s.unrot_dense_b);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(twg, s.unrot_dense.data.data(), 0, s.unrot_dense.data.size());
        ggml_backend_tensor_set(twp, s.unrot_dense_b.data.data(), 0, s.unrot_dense_b.data.size());
        ggml_tensor * tx     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * gate   = ggml_mul_mat(ctx, twg, tx);
        ggml_tensor * pre_mm = ggml_mul_mat(ctx, twp, tx);
        ggml_set_output(pre_mm);
        ggml_tensor * vw   = ggml_view_2d(ctx, pre_mm, N, 1, pre_mm->nb[1], 0);
        ggml_tensor * c_up = ggml_cont(ctx, vw);
        ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, c_up);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        std::vector<float> sent((size_t) N, sentinel_val);
        ggml_backend_tensor_set(gate, sent.data(), 0, sent.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, glu);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "%s E2M1 EXT_UP_GLU(pre_mm) compute", br.name);
        std::vector<float> gate_out(sent.size()), pre_out((size_t) N), out((size_t) N);
        ggml_backend_tensor_get(gate, gate_out.data(), 0, gate_out.size() * sizeof(float));
        ggml_backend_tensor_get(pre_mm, pre_out.data(), 0, pre_out.size() * sizeof(float));
        ggml_backend_tensor_get(glu, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        const bool fused = is_untouched(gate_out);
        if (!br.is_cpu) {
            TEST_ASSERT(fused, "%s E2M1 EXT_UP_GLU(pre_mm) was not fused!", br.name);
        }
        const double e_pre = rel_err(pre_out.data(), rpre.data(), rpre.size());
        const double e_glu = rel_err(out.data(), ref.data(), ref.size());
        TEST_ASSERT(std::isfinite(e_pre) && e_pre < tol, "%s E2M1 EXT_UP_GLU pre_mm err=%.3e", br.name, e_pre);
        TEST_ASSERT(std::isfinite(e_glu) && e_glu < tol, "%s E2M1 EXT_UP_GLU glu err=%.3e", br.name, e_glu);
        printf("  [PASS] %-8s E2M1 FUSED EXT_UP_GLU(pre_mm)  fused=%d rel_err=%.2e\n", br.name, (int) fused, e_glu);
    }

    return true;
}

static bool test_vk_e2m1_prec_contract(const backend_run & br, const ftq_case & c) {
    if (!ftq_is_vulkan(br)) {
        return true;
    }
    const int64_t B = 40;
    std::mt19937 rng(8501);
    std::vector<float> x((size_t) c.K * B), x_q8((size_t) c.K * B);
    fill_rand(x, rng);
    for (int64_t b = 0; b < B; ++b) {
        x[b * c.K + (b * 19 + 7) % c.K] = 25.0f;
        float amax = 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            amax = std::max(amax, std::fabs(x[b * c.K + k]));
        }
        const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv_s = scale > 0.0f ? (127.0f / amax) : 0.0f;
        for (int64_t k = 0; k < c.K; ++k) {
            const float q = std::max(-127.0f, std::min(127.0f, std::nearbyintf(x[b * c.K + k] * inv_s)));
            x_q8[b * c.K + k] = q * scale;
        }
    }
    ftq_tensor t{};
    TEST_ASSERT(ftq_case_view(c, 0, t), "vk e2m1 prec view");
    std::vector<float> ref_f32((size_t) c.N * B), ref_q8((size_t) c.N * B);
    for (int64_t b = 0; b < B; ++b) {
        TEST_ASSERT(test_ftq_gemv_f32(&t, x.data()    + b * c.K, ref_f32.data() + b * c.N) == FTQ_OK, "vk e2m1 ref f32");
        TEST_ASSERT(test_ftq_gemv_f32(&t, x_q8.data() + b * c.K, ref_q8.data()  + b * c.N) == FTQ_OK, "vk e2m1 ref q8");
    }
    for (int force_f16 = 0; force_f16 < 2; ++force_f16) {
        ggml_init_params ip = { ggml_tensor_overhead() * 12 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(ip);
        ggml_context * ctx   = ggml_init(ip);
        ggml_tensor * tw = ftq_new_tensor(ctx_w, c);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, br.backend);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, c.data.data(), 0, c.data.size());
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, B);
        ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);
        if (force_f16) {
            TEST_ASSERT(ggml_prec_set_src(mm, GGML_PREC_F16, 1), "vk e2m1 set PREC_F16");
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, br.backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        TEST_ASSERT(ggml_backend_graph_compute(br.backend, gf) == GGML_STATUS_SUCCESS, "vk e2m1 prec compute");
        std::vector<float> out(ref_f32.size());
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        ggml_free(ctx_w);
        const double e_f32 = rel_err(out.data(), ref_f32.data(), ref_f32.size());
        const double e_q8  = rel_err(out.data(), ref_q8.data(),  ref_q8.size());
        if (force_f16) {
            TEST_ASSERT(std::isfinite(e_f32) && e_f32 < 3e-3, "%s E2M1 PREC_F16 err=%.3e", br.name, e_f32);
        } else {
            TEST_ASSERT((std::isfinite(e_q8) && e_q8 < 2.5e-3) || (std::isfinite(e_f32) && e_f32 < 3e-3),
                        "%s E2M1 DEFAULT(W8A8/F16) e_q8=%.3e e_f32=%.3e", br.name, e_q8, e_f32);
        }
        printf("  [PASS] %-8s E2M1 VK_PREC(%s)          e_f32=%.2e e_q8=%.2e\n",
               br.name, force_f16 ? "ALLOW_FP16" : "ALLOW_W8A8", e_f32, e_q8);
    }
    return true;
}

static bool test_ftq_e2m1_backend_suite(const backend_run & br, const ftq_e2m1_suite & s) {
    // 1. Dense ops & GET_ROWS across built-in P1_UNROT (5), P1_ROT (4), P1_ROT_LO (6), CUSTOM_LUT (1024B), ROW_TILE, VAR_RATE
    for (const ftq_case * dc : { &s.unrot_dense, &s.rot_dense, &s.rot_lo_dense, &s.custom_dense }) {
        if (!test_mul_mat(br, *dc, 1, 1) ||
            !test_mul_mat(br, *dc, 6, 1) ||
            !test_mul_mat(br, *dc, 3, 2) ||
            !test_mul_mat(br, *dc, 40, 1) ||
            !test_get_rows(br, *dc)) {
            return false;
        }
    }
    if (!test_mul_mat(br, s.var_rate_unrot, 1, 1) ||
        !test_mul_mat(br, s.var_rate_unrot, 40, 1) ||
        !test_get_rows(br, s.var_rate_unrot) ||
        !test_get_rows(br, s.row_tile_unrot) ||
        !test_get_rows(br, s.row_tile_rotin) ||
        !test_get_rows(br, s.rotout_moe)) {
        return false;
    }

    // 2. MoE MUL_MAT_ID & GET_ROWS (including shared 1024B custom-LUT deduplication and mixed custom LUTs)
    for (const ftq_case * mc : { &s.custom_moe_shared, &s.custom_moe_mixed, &s.moe_packed_unrot, &s.rotout_moe }) {
        if (!test_mul_mat(br, *mc, 1, 1) ||
            !test_mul_mat_id(br, *mc, 1, 2, false) ||
            !test_mul_mat_id(br, *mc, 4, 2, true) ||
            !test_mul_mat_id(br, *mc, 40, 2, false) ||
            !test_get_rows(br, *mc)) {
            return false;
        }
    }

    // 3. Fused epilogues & MoE fusions (fused=1 sentinel checks on all GPUs)
    if (!test_ftq_fused_mul_mat_add(br, s.unrot_dense, false, false, nullptr) ||
        !test_ftq_fused_mul_mat_add(br, s.unrot_dense, true,  true,  nullptr) ||
        !test_ftq_fused_packed_glu(br, s.moe_packed_unrot, 1,  8, false, nullptr) ||
        !test_ftq_fused_packed_glu(br, s.moe_packed_unrot, 40, 8, false, nullptr) ||
        !test_ftq_fused_packed_glu(br, s.moe_packed_unrot, 40, 8, true,  nullptr) ||
        !test_ftq_fused_moe_glu_add_id(br, s.moe_split_a, s.moe_split_b, 1, 4, false, false, nullptr) ||
        !test_ftq_fused_moe_glu_add_id(br, s.moe_split_a, s.moe_split_b, 4, 4, true,  true,  nullptr) ||
        !test_ftq_fused_view_glu(br, s.moe_packed_unrot, 1,  8, false) ||
        !test_ftq_fused_view_glu(br, s.moe_packed_unrot, 40, 8, true) ||
        !test_ftq_fused_situ(br, s.moe_packed_unrot, 1,  8, 2.0f, 4.0f, false) ||
        !test_ftq_fused_situ(br, s.moe_packed_unrot, 40, 8, 2.0f, 0.0f, true) ||
        !test_vk_ftq_fusion_contracts(br, s.unrot_dense, s.unrot_dense_b, s.moe_split_a, s.moe_split_b, s.moe_packed_unrot) ||
        !test_ftq_e2m1_all_glu_and_ext_fusions(br, s)) {
        return false;
    }

    // 4. GPU precision contracts (GGML_PREC_F32 at B=1/40/160, FTQ_PREC_ALLOW_FP16, FTQ_PREC_ALLOW_W8A8) & zero GPU GET_ROWS skip
    if (!br.is_cpu) {
        if (!test_gpu_row_tile_dense_and_moe(br, s.row_tile_unrot, s.row_tile_rotin) ||
            !test_gpu_f32_prec_contract(br, s.unrot_dense) ||
            !test_metal_w8a8_contract(br, s.unrot_dense, s.moe_packed_unrot) ||
            !test_vk_e2m1_prec_contract(br, s.unrot_dense)) {
            return false;
        }
        bool e2m1_w8a8_hw_ok = false;
        if (!test_mul_mat_prec_contract(br, s.unrot_dense, &e2m1_w8a8_hw_ok) ||
            !test_ftq_packed_glu_prefill_contract(br, s.moe_packed_unrot, e2m1_w8a8_hw_ok)) {
            return false;
        }

        ggml_init_params ip = { ggml_tensor_overhead() * 32, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * ir1  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * ir2  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
        ggml_tensor * ir4  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 4);
        const bool gr_ok =
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.unrot_dense), ir1)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.custom_dense), ir1)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.custom_moe_shared), ir4)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.row_tile_unrot), ir1)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.row_tile_rotin), ir2)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.rotout_moe), ir2)) &&
            ggml_backend_supports_op(br.backend, ggml_get_rows(ctx, ftq_new_tensor(ctx, s.var_rate_unrot), ir1));
        ggml_free(ctx);
        TEST_ASSERT(gr_ok, "%s GPU skipped GET_ROWS on an E2M1_1024 fixture!", br.name);
    }

    return true;
}

int main(int argc, char ** argv) {
    const bool device_work = argc == 2 && std::strcmp(argv[1], "--subtest-device-work") == 0;
    if (device_work || (argc == 2 && std::strcmp(argv[1], "--subtest-work") == 0)) {
#ifdef FTQ_TEST_COUNTERS
        if (device_work) {
            bool ran = false;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto dev = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(dev);
                if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) { continue; }
                auto be = ggml_backend_dev_init(dev, nullptr);
                if (!be) { return 1; }
                const char * name = ggml_backend_dev_name(dev);
                const int sm = std::strstr(name, "CUDA") ? ftq_query_cuda_sm_major(dev) : -1;
                const bool ok = test_backend_work({be, name, false, sm});
                ggml_backend_free(be);
                if (!ok) { return 1; }
                ran = true;
            }
            return ran ? 0 : 77;
        }
        auto cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 4);
        const bool ok = test_backend_work({cpu, "CPU", true, 0});
        ggml_backend_free(cpu);
        return ok ? 0 : 1;
#else
        fprintf(stderr, "Reconfigure with -DFTQ_TEST_COUNTERS=ON\n");
        return 1;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--subtest-cpu-reuse") == 0) {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 4);
        const bool ok = test_cpu_ftq_reuse({ cpu, "CPU", true, 0 });
        ggml_backend_free(cpu);
        return ok ? 0 : 1;
    }
#ifdef GGML_FTQ_TEST_HOST
    if (argc == 2 && std::strcmp(argv[1], "--subtest-host-cache") == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (std::strstr(ggml_backend_dev_name(dev), "Vulkan")) {
                auto be = ggml_backend_dev_init(dev, nullptr);
                if (!be) { return 1; }
                const bool ok = test_vk_host_reuse({be, ggml_backend_name(be), false});
                ggml_backend_free(be);
                return ok ? 0 : 1;
            }
        }
        return 77;
    }
#endif
#ifndef GGML_FTQ_TEST_HOST
    if (argc == 2 && std::strcmp(argv[1], "--subtest-host-cache") == 0) {
        fprintf(stderr, "Reconfigure with -DGGML_VK_FTQ_TEST_HOST=ON and Vulkan FTQ\n");
        return 1;
    }
#endif
    g_test_argv0 = argc > 0 ? argv[0] : nullptr;
    if (argc >= 2 && std::strcmp(argv[1], "--subtest-vk-shape-mismatch-dense") == 0) {
        return run_vk_shape_mismatch_subtest(false);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--subtest-vk-shape-mismatch-moe") == 0) {
        return run_vk_shape_mismatch_subtest(true);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--subtest-vk-clean-exit") == 0) {
        return run_vk_clean_exit_subtest(argc >= 3 ? argv[2] : nullptr);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--subtest-vk-invalid-env") == 0) {
        return run_vk_invalid_env_subtest();
    }

    const char * fname = argc > 1 ? argv[1] : "test-ftq.gguf";

    printf("FTQ v%s, CPU ISA mask 0x%x\n", ftq_version_string(), ftq_cpu_features());

    ftq::ThreadPool pool(8);

    std::vector<ftq_case> cases;
    auto add_case = [&](const char * name, int64_t K, int64_t N, int64_t n_exp, uint16_t rate_q3, uint32_t flags) {
        ftq_case c;
        c.name    = name;
        c.K       = K;
        c.N       = N;
        c.n_exp   = n_exp;
        c.rate_q3 = rate_q3;
        c.flags   = flags;
        cases.push_back(c);
    };
    add_case("w256x256_4bpw_rot",     256, 256, 1, FTQ_BPW_4_000, FTQ_FLAG_ROT_BOTH_128);
    add_case("w256x256_3bpw_norot",   256, 256, 1, FTQ_BPW_3_000, 0);
    add_case("w144x200_2.5bpw_rot",   200, 144, 1, FTQ_BPW_2_500, FTQ_FLAG_ROT_BOTH_128);
    add_case("w144x200_2.5bpw_norot", 200, 144, 1, FTQ_BPW_2_500, 0);
    add_case("w200x144_2.5bpw_rot",   144, 200, 1, FTQ_BPW_2_500, FTQ_FLAG_ROT_BOTH_128);
    add_case("moe128x128x4_2bpw_rot", 128, 128, 4, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128);
    // same shape and rate as the first case, other weights
    add_case("w256x256_4bpw_rot_b",   256, 256, 1, FTQ_BPW_4_000, FTQ_FLAG_ROT_BOTH_128);
    // >=5.5 bpw default FP16_1024 LUT case (exercises FP16_1024 decode & W8A8 fallback on CPU/CUDA)
    add_case("w256x256_6bpw_rot_fp16", 256, 256, 1, FTQ_BPW_6_000, FTQ_FLAG_ROT_BOTH_128);
    // MoE fusion cases (split gate+up w/ ADD_ID & packed [gate; up] with top_k=8)
    add_case("moe128x128x8_3bpw_rot",    128, 128, 8,  FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128);
    add_case("moe128x128x8_3bpw_rot_b",  128, 128, 8,  FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128);
    add_case("moe128x256x10_3bpw_rot",    128, 256, 10, FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128);
    add_case("moe128x256x10_3bpw_norot",  128, 256, 10, FTQ_BPW_3_000, 0);
    add_case("moe128x256x10_3bpw_rotout", 128, 256, 10, FTQ_BPW_3_000, FTQ_FLAG_ROT_OUT_128);

    uint32_t seed = 42;
    for (ftq_case & c : cases) {
        if (!ftq_case_encode(c, pool, seed++)) {
            return 1;
        }
        printf("  encoded %-22s K=%4" PRId64 " N=%4" PRId64 " n_exp=%" PRId64 " %.3f bpw flags=0x%x blob=%zu bytes\n",
            c.name.c_str(), c.K, c.N, c.n_exp, c.rate_q3/8.0, c.flags, c.blob_bytes);
    }
    {
        ftq_tensor t6{};
        if (!ftq_case_view(cases[7], 0, t6)) {
            fprintf(stderr, "FAIL: failed to parse 6.0 bpw case view\n");
            return 1;
        }
        if (t6.fmt.lut_kind != FTQ_LUT_FP16_1024) {
            fprintf(stderr, "FAIL: 6.0 bpw default LUT must be FTQ_LUT_FP16_1024 (got %u)\n",
                    (unsigned) t6.fmt.lut_kind);
            return 1;
        }
    }

    printf("GGUF:\n");
    if (!test_gguf_roundtrip(cases, fname)) {
        return 1;
    }
    remove(fname);

    ftq_e2m1_suite e2m1_suite{};
    if (!ftq_e2m1_suite_init(e2m1_suite, pool, seed)) {
        fprintf(stderr, "FAIL: ftq_e2m1_suite_init\n");
        return 1;
    }
    if (!test_ftq_e2m1_lut_ladder_and_corrupt(e2m1_suite)) {
        return 1;
    }
    {
        std::vector<ftq_case> e2m1_gguf_cases = {
            e2m1_suite.unrot_dense,
            e2m1_suite.rot_dense,
            e2m1_suite.rot_lo_dense,
            e2m1_suite.custom_dense,
            e2m1_suite.custom_moe_shared,
            e2m1_suite.row_tile_unrot,
            e2m1_suite.var_rate_unrot,
        };
        if (!test_gguf_roundtrip(e2m1_gguf_cases, fname)) {
            return 1;
        }
        remove(fname);
    }

    std::vector<backend_run> backends;
    backends.push_back({ ggml_backend_cpu_init(), "CPU", true, 0 });
    ggml_backend_cpu_set_n_threads(backends.back().backend, 4);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            if (be) {
                const char * bname = ggml_backend_dev_name(dev);
                const int sm = (bname && std::strstr(bname, "CUDA")) ? ftq_query_cuda_sm_major(dev) : -1;
                backends.push_back({ be, bname, false, sm });
            }
        }
    }

    ftq_case packed_zero_delta_case;
    packed_zero_delta_case.name    = "moe128x256x10_3.75bpw_norot_fd0";
    packed_zero_delta_case.K       = 128;
    packed_zero_delta_case.N       = 256;
    packed_zero_delta_case.n_exp   = 10;
    packed_zero_delta_case.rate_q3 = FTQ_BPW_3_750;
    packed_zero_delta_case.flags   = 0;
    {
        std::mt19937 rng_fd(seed++);
        std::normal_distribution<float> nd_fd(0.0f, 1.0f);
        std::vector<float> W_fd((size_t) packed_zero_delta_case.N * packed_zero_delta_case.K);
        ftq_encode_opts opts_fd{};
        ftq_encode_opts_init(&opts_fd);
        opts_fd.quality = FTQ_QUALITY_FAST;
        opts_fd.refine_iters = 1u;
        ftq_format fmt_fd{};
        ftq_format_init(&fmt_fd, (uint32_t) packed_zero_delta_case.N, (uint32_t) packed_zero_delta_case.K, FTQ_BPW_3_750);
        fmt_fd.fine_delta = 0.625f;
        ftq_buffer_sizes sz_fd{};
        if (ftq_encode_sizes(&fmt_fd, nullptr, &sz_fd) != FTQ_OK) {
            fprintf(stderr, "FAIL: fd0 encode_sizes\n");
            return 1;
        }
        size_t ws_b = 0, ws_a = 64;
        if (ftq_workspace_size(FTQ_OP_ENCODE, &fmt_fd, &opts_fd, pool.threads(), &ws_b, &ws_a) != FTQ_OK) {
            fprintf(stderr, "FAIL: fd0 workspace_size\n");
            return 1;
        }
        ftq::Workspace ws_fd;
        ws_fd.reserve(ws_b, ws_a);
        std::vector<uint8_t> payload_fd(sz_fd.payload_bytes), scales_fd(sz_fd.scales_bytes);
        ftq_exec ex_fd{};
        ex_fd.ws = ws_fd.data();
        ex_fd.ws_bytes = ws_fd.size();
        ex_fd.pfor = ftq_pool_parallel_for;
        ex_fd.pfor_ctx = pool.raw();
        ex_fd.n_workers = pool.threads();
        ftq_encode_out eo_fd{};
        eo_fd.payload = payload_fd.data();
        eo_fd.payload_cap = payload_fd.size();
        eo_fd.scales = scales_fd.data();
        eo_fd.scales_cap = scales_fd.size();
        for (int64_t e = 0; e < packed_zero_delta_case.n_exp; ++e) {
            for (float & v : W_fd) v = nd_fd(rng_fd);
            if (ftq_encode_f32(&fmt_fd, &opts_fd, W_fd.data(), (ptrdiff_t) packed_zero_delta_case.K * sizeof(float), &eo_fd, &ex_fd) != FTQ_OK) {
                fprintf(stderr, "FAIL: fd0 encode_f32\n");
                return 1;
            }
            ftq::OwnedTensor ot_fd;
            ot_fd.fmt = fmt_fd;
            ot_fd.fmt.fine_delta = 0.0f;
            ot_fd.payload = payload_fd;
            ot_fd.scales = scales_fd;
            const ftq_tensor tv_fd = ot_fd.view();
            uint64_t bsz = 0;
            if (ftq_blob_size(&tv_fd, &bsz) != FTQ_OK) {
                fprintf(stderr, "FAIL: fd0 blob_size\n");
                return 1;
            }
            if (e == 0) {
                packed_zero_delta_case.blob_bytes = bsz;
                packed_zero_delta_case.data.assign(bsz * (size_t) packed_zero_delta_case.n_exp, 0);
            }
            uint64_t bw = 0;
            if (bsz != packed_zero_delta_case.blob_bytes ||
                ftq_blob_write(&tv_fd, packed_zero_delta_case.data.data() + (size_t) e * bsz, bsz, &bw) != FTQ_OK ||
                bw != bsz) {
                fprintf(stderr, "FAIL: fd0 write expert\n");
                return 1;
            }
        }
    }

    ftq_case singleton_moe_case;
    singleton_moe_case.name    = "moe128x128x1_3bpw_rot";
    singleton_moe_case.K       = 128;
    singleton_moe_case.N       = 128;
    singleton_moe_case.n_exp   = 1;
    singleton_moe_case.rate_q3 = FTQ_BPW_3_000;
    singleton_moe_case.flags   = FTQ_FLAG_ROT_BOTH_128;
    if (!ftq_case_encode(singleton_moe_case, pool, seed++)) {
        return 1;
    }

    // Regression 4 (Codex M2): FTQ_FLAG_VAR_RATE tensor with fmt.rate_q3 == 0 (CPU GET_ROWS)
    ftq_case var_rate_zero_case;
    var_rate_zero_case.name    = "w192x144_varrate_rq0_rot";
    var_rate_zero_case.K       = 192;
    var_rate_zero_case.N       = 144;
    var_rate_zero_case.n_exp   = 1;
    var_rate_zero_case.rate_q3 = 0;
    var_rate_zero_case.flags   = FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROT_BOTH_128;
    {
        std::mt19937 rng_vr(seed++);
        std::normal_distribution<float> nd_vr(0.0f, 1.0f);
        std::vector<float> W_vr((size_t) var_rate_zero_case.N * var_rate_zero_case.K);
        for (float & v : W_vr) {
            v = nd_vr(rng_vr);
        }
        ftq_format fmt_vr{};
        ftq_format_init(&fmt_vr, (uint32_t) var_rate_zero_case.N, (uint32_t) var_rate_zero_case.K, FTQ_BPW_3_000);
        ftq_sync_format_flags(fmt_vr, var_rate_zero_case.flags);
        fmt_vr.rate_q3 = 0;
        const uint32_t padded_rows_vr = (uint32_t) (((uint64_t) fmt_vr.rows + 127u) & ~127ull);
        const uint32_t tile_rows_vr   = padded_rows_vr / FTQ_TILE_DIM;
        std::vector<uint16_t> row_rates_vr(tile_rows_vr);
        for (uint32_t tr = 0; tr < tile_rows_vr; ++tr) {
            row_rates_vr[tr] = (tr % 3 == 0) ? FTQ_BPW_2_500 : ((tr % 3 == 1) ? FTQ_BPW_3_500 : FTQ_BPW_4_000);
        }
        ftq_encode_opts opts_vr{};
        ftq_encode_opts_init(&opts_vr);
        opts_vr.quality      = FTQ_QUALITY_FAST;
        opts_vr.refine_iters = 1u;
        opts_vr.row_rates_q3 = row_rates_vr.data();
        ftq_buffer_sizes sz_vr{};
        if (ftq_encode_sizes(&fmt_vr, row_rates_vr.data(), &sz_vr) != FTQ_OK) {
            fprintf(stderr, "FAIL: var_rate_zero encode_sizes\n");
            return 1;
        }
        size_t ws_b = 0, ws_a = 64;
        if (ftq_workspace_size(FTQ_OP_ENCODE, &fmt_vr, &opts_vr, pool.threads(), &ws_b, &ws_a) != FTQ_OK) {
            fprintf(stderr, "FAIL: var_rate_zero workspace_size\n");
            return 1;
        }
        ftq::Workspace ws_vr;
        ws_vr.reserve(ws_b, ws_a);
        std::vector<uint8_t> payload_vr(sz_vr.payload_bytes), scales_vr(sz_vr.scales_bytes);
        std::vector<uint8_t> signs_in_vr(sz_vr.signs_in_bytes), signs_out_vr(sz_vr.signs_out_bytes);
        std::vector<ftq_row_meta> row_meta_vr(sz_vr.row_meta_entries);
        ftq_exec ex_vr{};
        ex_vr.ws = ws_vr.data();
        ex_vr.ws_bytes = ws_vr.size();
        ex_vr.pfor = ftq_pool_parallel_for;
        ex_vr.pfor_ctx = pool.raw();
        ex_vr.n_workers = pool.threads();
        ftq_encode_out eo_vr{};
        eo_vr.payload       = payload_vr.data();
        eo_vr.payload_cap   = payload_vr.size();
        eo_vr.scales        = scales_vr.data();
        eo_vr.scales_cap    = scales_vr.size();
        eo_vr.signs_in      = signs_in_vr.data();
        eo_vr.signs_in_cap  = signs_in_vr.size();
        eo_vr.signs_out     = signs_out_vr.data();
        eo_vr.signs_out_cap = signs_out_vr.size();
        eo_vr.row_meta      = row_meta_vr.data();
        eo_vr.row_meta_cap  = row_meta_vr.size();
        if (ftq_encode_f32(&fmt_vr, &opts_vr, W_vr.data(), (ptrdiff_t) var_rate_zero_case.K * sizeof(float), &eo_vr, &ex_vr) != FTQ_OK) {
            fprintf(stderr, "FAIL: var_rate_zero encode_f32\n");
            return 1;
        }
        ftq_tensor tv_vr{};
        tv_vr.fmt            = fmt_vr;
        tv_vr.fmt.fine_delta = eo_vr.fitted_fine_delta;
        tv_vr.payload        = payload_vr.data();
        tv_vr.payload_bytes  = eo_vr.payload_bytes;
        tv_vr.scales         = scales_vr.data();
        tv_vr.scales_bytes   = eo_vr.scales_bytes;
        tv_vr.lut            = ftq_builtin_lut_resolve(fmt_vr.lut_kind, fmt_vr.lut_id, fmt_vr.lut_version);
        tv_vr.signs_in       = signs_in_vr.data();
        tv_vr.signs_out      = signs_out_vr.data();
        tv_vr.row_meta       = row_meta_vr.data();
        uint64_t bsz = 0;
        if (ftq_blob_size(&tv_vr, &bsz) != FTQ_OK) {
            fprintf(stderr, "FAIL: var_rate_zero blob_size\n");
            return 1;
        }
        var_rate_zero_case.blob_bytes = bsz;
        var_rate_zero_case.data.assign(bsz, 0);
        uint64_t bw = 0;
        if (ftq_blob_write(&tv_vr, var_rate_zero_case.data.data(), bsz, &bw) != FTQ_OK || bw != bsz) {
            fprintf(stderr, "FAIL: var_rate_zero blob_write\n");
            return 1;
        }
    }

    // Regression 5: FTQ_FLAG_ROW_TILE (1x128 row-independent tiles, CPU GET_ROWS)
    ftq_case row_tile_8bpw_case;
    row_tile_8bpw_case.name    = "w128x137_rowtile_8bpw";
    row_tile_8bpw_case.K       = 128;
    row_tile_8bpw_case.N       = 137;
    row_tile_8bpw_case.n_exp   = 1;
    row_tile_8bpw_case.rate_q3 = FTQ_BPW_8_000;
    row_tile_8bpw_case.flags   = FTQ_FLAG_ROW_TILE;
    if (!ftq_case_encode(row_tile_8bpw_case, pool, seed++)) {
        return 1;
    }

    ftq_case row_tile_5p5bpw_rotin_case;
    row_tile_5p5bpw_rotin_case.name    = "w256x67x2_rowtile_5.5";
    row_tile_5p5bpw_rotin_case.K       = 256;
    row_tile_5p5bpw_rotin_case.N       = 67;
    row_tile_5p5bpw_rotin_case.n_exp   = 2;
    row_tile_5p5bpw_rotin_case.rate_q3 = FTQ_BPW_5_500;
    row_tile_5p5bpw_rotin_case.flags   = FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128;
    if (!ftq_case_encode(row_tile_5p5bpw_rotin_case, pool, seed++)) {
        return 1;
    }

    bool ok = true;
    int  n_gpu_mm = 0;

    std::vector<float> ref_mm_add[4];
    std::vector<float> ref_mm_glu[2];
    std::vector<float> ref_dual_interior;
    std::vector<float> ref_glu_zero_oai;
    std::vector<float> ref_packed_glu[6];
    std::vector<float> ref_moe_glu[5];
    std::vector<float> ref_singleton_add[2];

    for (const backend_run & br : backends) {
        if (br.is_cpu && !test_cpu_ftq_reuse(br)) {
            return 1;
        }
        printf("Backend %s:\n", br.name);
        for (const ftq_case & c : cases) {
            if (c.n_exp == 1) {
                ok = ok && test_mul_mat(br, c, 1, 1);
                ok = ok && test_mul_mat(br, c, 6, 1);
                ok = ok && test_mul_mat(br, c, 3, 2);
                ok = ok && test_mul_mat(br, c, 40, 1); // matrix-matrix kernels on the GPU
            } else {
                ok = ok && test_mul_mat(br, c, 1, 1);
                ok = ok && test_mul_mat(br, c, 6, 1);
                ok = ok && test_mul_mat_id(br, c, 1, 2, false);
                ok = ok && test_mul_mat_id(br, c, 4, 2, false);
                ok = ok && test_mul_mat_id(br, c, 1, 2, true);
                ok = ok && test_mul_mat_id(br, c, 4, 2, true);
                ok = ok && test_mul_mat_id(br, c, 40, 2, false);
                ok = ok && test_mul_mat_id(br, c, 4, 3, true, true);
                ok = ok && test_mul_mat_id(br, c, 40, 3, false, true);
                ok = ok && test_mul_mat_id(br, c, 40, 4, false, true, 2);
            }
            ok = ok && test_get_rows(br, c);
        }
        for (int64_t B : { 1, 2, 4, 16, 40 }) {
            ok = ok && test_mul_mat_add(br, cases[0], cases[4], B);
            ok = ok && test_reupload(br, cases[0], cases[6], B, false);
            ok = ok && test_reupload(br, cases[0], cases[6], B, true);
        }
        ok = ok && test_reupload(br, cases[0], cases[6], 40, true, true);
        ok = ok && test_reupload_moe(br, cases[5], 40, 0);
        ok = ok && test_reupload_moe(br, cases[5], 40, 1);
        ok = ok && test_reupload_moe(br, cases[5], 40, 2);
        ok = ok && test_reject_4d_noncanonical(br, cases[5]);

        // Fused FTQ epilogues + CUDA graph capture & replay + CPU vs GPU parity
        ok = ok && test_ftq_fused_mul_mat_add(br, cases[0], false, false, &ref_mm_add[0]);
        ok = ok && test_ftq_fused_mul_mat_add(br, cases[0], true,  false, &ref_mm_add[1]);
        ok = ok && test_ftq_fused_mul_mat_add(br, cases[0], true,  true,  &ref_mm_add[2]);
        ok = ok && test_ftq_fused_mul_mat_add(br, cases[4], false, true,  &ref_mm_add[3]);

        ok = ok && test_ftq_fused_mul_mat_glu(br, cases[0], cases[6], false, &ref_mm_glu[0]);
        ok = ok && test_ftq_fused_mul_mat_glu(br, cases[0], cases[6], true,  &ref_mm_glu[1]);
        ok = ok && test_ftq_glu_zero_limit(br, cases[0], cases[6], false, &ref_glu_zero_oai);
        ok = ok && test_ftq_glu_zero_limit(br, cases[0], cases[6], true,  nullptr);

        ok = ok && test_ftq_fused_packed_glu(br, cases[10], 1,  8, false, &ref_packed_glu[0]);
        ok = ok && test_ftq_fused_packed_glu(br, cases[10], 4,  8, false, &ref_packed_glu[1]);
        ok = ok && test_ftq_fused_packed_glu(br, cases[10], 1,  8, true,  &ref_packed_glu[2]);
        ok = ok && test_ftq_fused_packed_glu(br, cases[10], 4,  8, true,  &ref_packed_glu[3]);
        ok = ok && test_ftq_fused_packed_glu(br, cases[11], 40, 8, false, &ref_packed_glu[4]);
        ok = ok && test_ftq_fused_packed_glu(br, cases[11], 40, 8, true,  &ref_packed_glu[5]);

        ok = ok && test_ftq_fused_moe_glu_add_id(br, cases[8], cases[9], 1, 4, false, false, &ref_moe_glu[0]);
        ok = ok && test_ftq_fused_moe_glu_add_id(br, cases[8], cases[9], 4, 4, false, false, &ref_moe_glu[1]);
        ok = ok && test_ftq_fused_moe_glu_add_id(br, cases[8], cases[9], 1, 4, true,  false, &ref_moe_glu[2]);
        ok = ok && test_ftq_fused_moe_glu_add_id(br, cases[8], cases[9], 4, 4, true,  false, &ref_moe_glu[3]);
        ok = ok && test_ftq_fused_moe_glu_add_id(br, cases[8], cases[9], 4, 4, true,  true,  &ref_moe_glu[4]);

        ok = ok && test_ftq_fused_view_glu(br, cases[10], 1,  8, false);
        ok = ok && test_ftq_fused_view_glu(br, cases[10], 40, 8, false);
        ok = ok && test_ftq_fused_view_glu(br, cases[10], 40, 8, true);
        ok = ok && test_ftq_fused_situ(br, cases[10], 1,  8, 2.0f, 4.0f, false);
        ok = ok && test_ftq_fused_situ(br, cases[10], 40, 8, 2.0f, 4.0f, false);
        ok = ok && test_ftq_fused_situ(br, cases[10], 1,  8, 2.0f, 0.0f, false);
        ok = ok && test_ftq_fused_situ(br, cases[10], 40, 8, 2.0f, 0.0f, true);
        ok = ok && test_ftq_fused_situ(br, cases[11], 1,  8, 2.0f, 4.0f, false);
        ok = ok && test_ftq_fused_situ(br, cases[11], 4,  8, 2.0f, 0.0f, true);
        ok = ok && test_ftq_fused_view_glu(br, cases[11], 1, 8, false);
        ok = ok && test_vk_ftq_fusion_contracts(br, cases[0], cases[6], cases[8], cases[9], cases[11]);

        ok = ok && test_ftq_fused_gallocr(br, cases[0], cases[10]);

        // Regression tests
        ok = ok && test_get_rows(br, var_rate_zero_case);
        ok = ok && test_get_rows(br, row_tile_8bpw_case);
        ok = ok && test_get_rows(br, row_tile_5p5bpw_rotin_case);
        ok = ok && test_ftq_moe_plain_add_missing_slots(br, cases[8], cases[9], 4, 4, false, false);
        ok = ok && test_ftq_moe_plain_add_missing_slots(br, cases[8], cases[9], 4, 4, true,  false);
        ok = ok && test_ftq_moe_plain_add_missing_slots(br, cases[8], cases[9], 4, 4, false, true);
        ok = ok && test_ftq_dual_glu_interior_bias(br, cases[0], cases[6], &ref_dual_interior);
        ok = ok && test_ftq_singleton_moe_inplace_add_id(br, singleton_moe_case, 0);
        ok = ok && test_ftq_singleton_moe_inplace_add_id(br, singleton_moe_case, -1);
        ok = ok && test_ftq_singleton_moe_inplace_add(br, singleton_moe_case, 0, &ref_singleton_add[0]);
        ok = ok && test_ftq_singleton_moe_inplace_add(br, singleton_moe_case, -1, &ref_singleton_add[1]);
        ok = ok && test_metal_w8a8_contract(br, cases[1], cases[11]);

        if (ftq_is_vulkan(br)) {
            ggml_backend_t cpu_be = backends[0].backend;
#ifdef GGML_FTQ_TEST_HOST
            ok = ok && test_vk_host_reuse(br);
#endif
            ok = ok && test_vk_async_cpy_reupload(br, cpu_be, cases[0], cases[6], cases[5]);
            ok = ok && test_vk_blob_shape_mismatch(br);
            ok = ok && test_vk_clean_exit(br);
            ok = ok && test_vk_large_buffer_suballoc(br, cases[1], cases[5]);
            ok = ok && test_vk_row_tile_dense_and_moe(br, row_tile_8bpw_case, row_tile_5p5bpw_rotin_case);
            ok = ok && test_vk_unaligned_src1_prefill(br, pool);
            ok = ok && test_vk_rotout_get_rows_large(br, cpu_be, pool);
            ok = ok && test_vk_transposed_ids_moe(br, cpu_be, cases[5]);
            ok = ok && test_vk_large_moe_batch(br, cases[8]);
            ok = ok && test_vk_prefill_modes_and_scratch(br, pool);
        }

        if (!br.is_cpu) {
            ok = ok && test_gpu_row_tile_dense_and_moe(br, row_tile_8bpw_case, row_tile_5p5bpw_rotin_case);
            ok = ok && test_gpu_f32_prec_contract(br, cases[1]);
            ok = ok && test_gpu_f32_rowtile_prec_contract(br);
            ok = ok && test_gpu_unaligned_mm_rejected(br, cases[1], cases[5]);
            bool w8a8_hw_ok = false;
            ok = ok && test_mul_mat_prec_contract(br, cases[1], &w8a8_hw_ok);
            ok = ok && test_ftq_packed_glu_prefill_contract(br, cases[11], w8a8_hw_ok);
            ok = ok && test_ftq_packed_glu_prefill_contract(br, packed_zero_delta_case, w8a8_hw_ok);
            ok = ok && test_ftq_packed_glu_prefill_contract(br, cases[10], w8a8_hw_ok);
            ok = ok && test_ftq_packed_glu_prefill_contract(br, cases[12], w8a8_hw_ok);
            // the GPU must run dense matmuls, multi-expert matmuls, and GET_ROWS itself; a CPU fallback does not count
            ggml_init_params ip = { ggml_tensor_overhead()*24, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w  = ftq_new_tensor(ctx, cases[0]);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cases[0].K, 1);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            ggml_tensor * we = ftq_new_tensor(ctx, cases[5]);
            ggml_tensor * xe = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cases[5].K, 1, 1);
            ggml_tensor * ie = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
            ggml_tensor * me = ggml_mul_mat_id(ctx, we, xe, ie);
            ggml_tensor * ir = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
            ggml_tensor * gr = ggml_get_rows(ctx, w, ir);
            ggml_tensor * wr = ftq_new_tensor(ctx, row_tile_8bpw_case);
            ggml_tensor * gr_rt = ggml_get_rows(ctx, wr, ir);
            ggml_tensor * wro = ftq_new_tensor(ctx, cases[12]);
            ggml_tensor * iro = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, cases[12].n_exp);
            ggml_tensor * gr_ro = ggml_get_rows(ctx, wro, iro);
            n_gpu_mm += ggml_backend_supports_op(br.backend, mm) &&
                        ggml_backend_supports_op(br.backend, me) &&
                        ggml_backend_supports_op(br.backend, gr) &&
                        ggml_backend_supports_op(br.backend, gr_rt) &&
                        ggml_backend_supports_op(br.backend, gr_ro);
            ggml_free(ctx);
        }
        ok = ok && test_ftq_e2m1_backend_suite(br, e2m1_suite);
        if (!ok) {
            break;
        }
    }

    for (const backend_run & br : backends) {
        ggml_backend_free(br.backend);
    }

    if (ok) {
        ok = ok && test_ftq_dup_tensor_preserves_strides(cases[0], cases[5]);
    }

    if (ok && backends.size() > 1 && n_gpu_mm != (int) backends.size() - 1) {
        fprintf(stderr, "FAIL: a GPU backend does not support FTQ MUL_MAT / MUL_MAT_ID / GET_ROWS\n");
        ok = false;
    }

    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
