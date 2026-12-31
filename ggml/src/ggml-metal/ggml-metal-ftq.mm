#import "ggml-metal-ftq.h"

#import "ggml-backend.h"
#import "ggml-backend-impl.h"
#import "ggml-impl.h"

#include <ftq/ftq_metal.h>

#if !defined(FTQ_ABI_VERSION) || FTQ_ABI_VERSION != 1u
#error "llama.cpp requires FTQ C11 ABI (FTQ_ABI_VERSION == 1)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if !__has_feature(objc_arc)
#error "ggml-metal-ftq.mm must be compiled with ARC (-fobjc-arc)"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static const char * ggml_metal_ftq_kernels = R"(
#include <metal_stdlib>
using namespace metal;

kernel void ftq_f32_gather(
        device const char  * src [[buffer(0)]],
        device       float * dst [[buffer(1)]],
        constant     ulong & nb  [[buffer(2)]],
        constant     uint  & n   [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) {
        dst[i] = *((device const float *)(src + i*nb));
    }
}

struct ftq_moe_reduce_args {
    uint  rows;
    uint  top_k;
    uint  n_tokens;
    uint  has_res;
    ulong probs_slot_s;
    ulong probs_tok_s;
    ulong res_row_s;
    ulong y_row_s;
};

kernel void ftq_moe_reduce_add(
        device const float  * experts [[buffer(0)]],
        device const float  * probs   [[buffer(1)]],
        device const float  * res     [[buffer(2)]],
        device       float  * dst     [[buffer(3)]],
        constant     ftq_moe_reduce_args & a [[buffer(4)]],
        uint2 tid [[thread_position_in_grid]]) {
    uint r = tid.x;
    uint t = tid.y;
    if (r >= a.rows || t >= a.n_tokens) {
        return;
    }
    float sum = (a.has_res != 0u) ? res[ulong(t)*a.res_row_s + r] : 0.0f;
    device const float * e_base = experts + ulong(t)*a.top_k*a.rows + r;
    device const uchar * p_base = (device const uchar *)probs + ulong(t)*a.probs_tok_s;
    for (uint k = 0u; k < a.top_k; ++k) {
        float w = *(device const float *)(p_base + ulong(k)*a.probs_slot_s);
        sum += w * e_base[ulong(k)*a.rows];
    }
    dst[ulong(t)*a.y_row_s + r] = sum;
}

struct ftq_get_rows_checked_args {
    ulong K;
    ulong N;
    ulong ne02;
    ulong ne10;
    ulong ne11;
    ulong ne12;
    ulong r2;
    ulong r3;
    ulong nb10;
    ulong nb11;
    ulong nb12;
    ulong nb1;
    ulong nb2;
    ulong nb3;
};

static inline int ftq_load_i32_unaligned(device const uchar * p) {
    uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    return as_type<int>(v);
}

static inline void ftq_store_f32_unaligned(device uchar * p, float x) {
    uint v = as_type<uint>(x);
    p[0] = uchar(v & 0xffu);
    p[1] = uchar((v >> 8) & 0xffu);
    p[2] = uchar((v >> 16) & 0xffu);
    p[3] = uchar((v >> 24) & 0xffu);
}

kernel void ftq_get_rows_f32_checked(
        device const float * w32 [[buffer(0)]],
        device const uchar * ids [[buffer(1)]],
        device       uchar * dst [[buffer(2)]],
        constant ftq_get_rows_checked_args & a [[buffer(3)]],
        uint3 tid [[thread_position_in_grid]]) {
    ulong col = tid.x;
    ulong row = tid.y;
    ulong sl  = tid.z;
    if (col >= a.K || row >= a.ne10 || sl >= a.ne11 * a.ne12) {
        return;
    }
    ulong i11 = sl % a.ne11;
    ulong i12 = sl / a.ne11;
    ulong i02 = i11 / a.r2;
    ulong i03 = i12 / a.r3;
    int row_id = ftq_load_i32_unaligned(ids + row * a.nb10 + i11 * a.nb11 + i12 * a.nb12);
    float val = 0.0f;
    if (row_id >= 0 && ulong(row_id) < a.N) {
        ulong mat_idx = i03 * a.ne02 + i02;
        val = w32[(mat_idx * a.N + ulong(row_id)) * a.K + col];
    }
    ftq_store_f32_unaligned(dst + row * a.nb1 + i11 * a.nb2 + i12 * a.nb3 + col * 4ul, val);
}
)";

static size_t ggml_metal_ftq_hash_combine(size_t h, size_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

struct ggml_metal_ftq_key {
    void * buf;
    size_t offs;
    size_t size;

    bool operator==(const ggml_metal_ftq_key & other) const {
        return buf == other.buf && offs == other.offs && size == other.size;
    }
};

struct ggml_metal_ftq_key_hash {
    size_t operator()(const ggml_metal_ftq_key & k) const noexcept {
        size_t h = std::hash<void *>()(k.buf);
        h = ggml_metal_ftq_hash_combine(h, k.offs);
        h = ggml_metal_ftq_hash_combine(h, k.size);
        return h;
    }
};

using ftq_weight_ptr    = std::shared_ptr<ftq_weight>;
using ftq_moe_table_ptr = std::shared_ptr<ftq_moe_table>;

struct ggml_metal_ftq_entry {
    ftq_weight_ptr weight;
    uint32_t       cols = 0;
    uint32_t       rows = 0;
    uint32_t       caps = 0;
    uint32_t       flags = 0;
};

struct ggml_metal_ftq_moe_key {
    void *   buf;
    size_t   offs;
    size_t   stride;
    uint32_t n_slots;

    bool operator==(const ggml_metal_ftq_moe_key & other) const {
        return buf == other.buf && offs == other.offs && stride == other.stride && n_slots == other.n_slots;
    }
};

struct ggml_metal_ftq_moe_key_hash {
    size_t operator()(const ggml_metal_ftq_moe_key & k) const noexcept {
        size_t h = std::hash<void *>()(k.buf);
        h = ggml_metal_ftq_hash_combine(h, k.offs);
        h = ggml_metal_ftq_hash_combine(h, k.stride);
        h = ggml_metal_ftq_hash_combine(h, k.n_slots);
        return h;
    }
};

struct ggml_metal_ftq_moe_entry {
    ftq_moe_table_ptr table;
    uint32_t          cols = 0;
    uint32_t          rows = 0;
    uint32_t          caps = 0;
    bool              is_row_tile = false;
};

struct ggml_metal_ftq_scratch_pool {
    std::mutex                 mtx;
    std::vector<id<MTLBuffer>> free_bufs;
    bool                       alive = true;
};

struct ggml_metal_ftq_pending_write {
    void *               mtl_buf = nullptr;
    size_t               offs    = 0;
    size_t               size    = 0;
    id<MTLCommandBuffer> cmd_buf = nil;
    uint64_t             seq     = 0;
};

struct ggml_metal_ftq_state {
    // Lock order: mtx -> write_mtx. Never hold either lock across [cb waitUntilCompleted].
    std::mutex mtx;
    std::mutex write_mtx;

    id<MTLDevice> device = nil;
    ftq_ctx     * ctx    = nullptr;

    id<MTLComputePipelineState> pipeline_f32_gather = nil;
    id<MTLComputePipelineState> pipeline_moe_reduce_add = nil;
    id<MTLComputePipelineState> pipeline_get_rows_f32_checked = nil;

    // per-command-buffer reusable scratch pool (recycled via MTLCommandBuffer completion handler)
    std::shared_ptr<ggml_metal_ftq_scratch_pool> scratch_pool;

    // FTQ views of the weight buffers, keyed by (MTLBuffer, offset, blob size)
    // a view copies the small sections (scales, row metadata), so only immutable weights are cached
    std::unordered_map<ggml_metal_ftq_key, ggml_metal_ftq_entry, ggml_metal_ftq_key_hash> tensors;
    std::unordered_map<ggml_metal_ftq_moe_key, ggml_metal_ftq_moe_entry, ggml_metal_ftq_moe_key_hash> moe_tables;

    // monotonic queue ordering + in-flight async writes guarded by write_mtx
    std::atomic<bool> has_pending_writes{false};
    uint64_t next_seq = 0;
    std::vector<ggml_metal_ftq_pending_write> pending_writes;
    std::unordered_map<void *, uint64_t> active_cmd_seqs;
};

static std::mutex g_ftq_states_mtx;
static std::unordered_map<ggml_metal_device_t, ggml_metal_ftq_state *> g_ftq_states;
static std::atomic<uint64_t> g_ftq_states_gen{1};

static void ggml_metal_ftq_check(ftq_status st, const char * what) {
    if (st != FTQ_OK) {
        GGML_ABORT("%s failed: %s", what, ftq_strerror(st));
    }
}

static ftq_buf ggml_metal_ftq_buf_mtl(const ggml_metal_buffer_id & bid) {
    if (bid.metal == nullptr) {
        return ftq_buf_null();
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>) bid.metal;
    const uint64_t len = (uint64_t) buf.length;
    const uint64_t sz  = (bid.offs < len) ? (len - (uint64_t) bid.offs) : 0u;
    if (sz == 0u) {
        return ftq_buf_null();
    }
    return ftq_buf_mtl(bid.metal, (uint64_t) bid.offs, sz);
}

static id<MTLComputePipelineState> ggml_metal_ftq_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, const char * name) {
    NSError * error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> res = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!res) {
        GGML_ABORT("failed to create FTQ pipeline %s: %s", name, error ? [[error localizedDescription] UTF8String] : "function not found");
    }
    return res;
}

static ggml_metal_ftq_state * ggml_metal_ftq_get_state(ggml_metal_device_t dev) {
    thread_local ggml_metal_device_t    tl_dev = nullptr;
    thread_local ggml_metal_ftq_state * tl_st  = nullptr;
    thread_local uint64_t               tl_gen = 0;

    const uint64_t gen = g_ftq_states_gen.load(std::memory_order_acquire);
    if (tl_gen == gen && tl_dev == dev && tl_st != nullptr) {
        return tl_st;
    }

    std::lock_guard<std::mutex> lock(g_ftq_states_mtx);

    ggml_metal_ftq_state * st = nullptr;
    auto it = g_ftq_states.find(dev);
    if (it != g_ftq_states.end()) {
        st = it->second;
    } else {
        st = new ggml_metal_ftq_state();
        st->device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        g_ftq_states[dev] = st;
    }

    tl_dev = dev;
    tl_st  = st;
    tl_gen = g_ftq_states_gen.load(std::memory_order_acquire);

    return st;
}

// requires st->mtx
static void ggml_metal_ftq_ensure_init(ggml_metal_ftq_state * st) {
    if (st->ctx != nullptr) {
        return;
    }

    st->scratch_pool = std::make_shared<ggml_metal_ftq_scratch_pool>();

    ggml_metal_ftq_check(ftq_ctx_create_metal((__bridge void *) st->device, &st->ctx), "ftq_ctx_create_metal");

    @autoreleasepool {
        NSError * error = nil;
        id<MTLLibrary> lib = [st->device newLibraryWithSource:[NSString stringWithUTF8String:ggml_metal_ftq_kernels] options:nil error:&error];
        if (!lib) {
            GGML_ABORT("failed to compile the FTQ kernels: %s", [[error localizedDescription] UTF8String]);
        }
        st->pipeline_f32_gather = ggml_metal_ftq_pipeline(st->device, lib, "ftq_f32_gather");
        st->pipeline_moe_reduce_add = ggml_metal_ftq_pipeline(st->device, lib, "ftq_moe_reduce_add");
        st->pipeline_get_rows_f32_checked = ggml_metal_ftq_pipeline(st->device, lib, "ftq_get_rows_f32_checked");
    }
}

static bool ggml_metal_ftq_ranges_overlap(size_t a0, size_t a_sz, size_t b0, size_t b_sz) {
    if (a_sz == 0 || b_sz == 0) {
        return false;
    }
    const size_t a1 = (a_sz <= SIZE_MAX - a0) ? (a0 + a_sz) : SIZE_MAX;
    const size_t b1 = (b_sz <= SIZE_MAX - b0) ? (b0 + b_sz) : SIZE_MAX;
    return a1 > b0 && a0 < b1;
}

// requires st->mtx
static bool ggml_metal_ftq_evict_range_locked(
        ggml_metal_ftq_state * st, void * mtl_buf, size_t offs, size_t size,
        std::vector<ftq_weight_ptr> * out_tensors = nullptr,
        std::vector<ftq_moe_table_ptr> * out_tables = nullptr) {
    if (mtl_buf == nullptr || size == 0 || (st->tensors.empty() && st->moe_tables.empty())) {
        return false;
    }

    bool evicted = false;

    for (auto it = st->tensors.begin(); it != st->tensors.end(); ) {
        if (it->first.buf == mtl_buf &&
            ggml_metal_ftq_ranges_overlap(it->first.offs, it->first.size, offs, size)) {
            if (out_tensors) {
                out_tensors->push_back(std::move(it->second.weight));
            }
            it = st->tensors.erase(it);
            evicted = true;
            continue;
        }
        ++it;
    }

    for (auto it = st->moe_tables.begin(); it != st->moe_tables.end(); ) {
        if (it->first.buf == mtl_buf) {
            const size_t span = (it->first.n_slots == 0 || it->first.stride > SIZE_MAX / (size_t) it->first.n_slots)
                ? SIZE_MAX
                : (it->first.stride * (size_t) it->first.n_slots);
            if (ggml_metal_ftq_ranges_overlap(it->first.offs, span, offs, size)) {
                if (out_tables) {
                    out_tables->push_back(std::move(it->second.table));
                }
                it = st->moe_tables.erase(it);
                evicted = true;
                continue;
            }
        }
        ++it;
    }

    return evicted;
}

static MTLCommandBufferStatus ggml_metal_ftq_wait_pending_write(id<MTLCommandBuffer> cb) {
    while ([cb status] == MTLCommandBufferStatusNotEnqueued) {
        std::this_thread::yield();
    }
    const MTLCommandBufferStatus status = [cb status];
    if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) {
        [cb waitUntilCompleted];
    }
    return [cb status];
}

// requires st_lock locked on entry; returns with st_lock held and zero TOCTOU window
static void ggml_metal_ftq_wait_overlapping_locked(
        ggml_metal_ftq_state * st, std::unique_lock<std::mutex> & st_lock,
        void * consumer_cmd_buf, void * mtl_buf, size_t offs, size_t size,
        bool * out_has_future_write) {
    if (out_has_future_write) {
        *out_has_future_write = false;
    }
    if (!st->has_pending_writes.load(std::memory_order_acquire)) {
        return;
    }

    for (;;) {
        bool has_future = false;
        std::vector<id<MTLCommandBuffer>> to_wait;
        {
            std::lock_guard<std::mutex> wlock(st->write_mtx);
            bool tracked_consumer = false;
            uint64_t limit_seq = UINT64_MAX;
            if (consumer_cmd_buf != nullptr) {
                auto sit = st->active_cmd_seqs.find(consumer_cmd_buf);
                if (sit != st->active_cmd_seqs.end()) {
                    tracked_consumer = true;
                    limit_seq = sit->second;
                }
            }
            for (auto it = st->pending_writes.begin(); it != st->pending_writes.end(); ) {
                if ([it->cmd_buf status] == MTLCommandBufferStatusCompleted) {
                    it = st->pending_writes.erase(it);
                    continue;
                }
                if (it->mtl_buf == mtl_buf &&
                    ggml_metal_ftq_ranges_overlap(it->offs, it->size, offs, size)) {
                    if (consumer_cmd_buf != nullptr && !tracked_consumer) {
                        has_future = true;
                    } else if (it->seq < limit_seq) {
                        to_wait.push_back(it->cmd_buf);
                    } else {
                        has_future = true;
                    }
                }
                ++it;
            }
            st->has_pending_writes.store(!st->pending_writes.empty(), std::memory_order_release);
        }

        if (to_wait.empty()) {
            if (out_has_future_write) {
                *out_has_future_write = has_future;
            }
            return;
        }

        st_lock.unlock();
        for (id<MTLCommandBuffer> cb : to_wait) {
            const MTLCommandBufferStatus status = ggml_metal_ftq_wait_pending_write(cb);
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_ABORT("%s: FTQ async-write command buffer failed with status %d%s%s",
                        __func__, (int) status,
                        status == MTLCommandBufferStatusError ? ": " : "",
                        status == MTLCommandBufferStatusError ? [[cb error].localizedDescription UTF8String] : "");
            }
        }
        st_lock.lock();
    }
}

extern "C" void ggml_metal_ftq_track_async_write(
        ggml_metal_device_t  dev,
        void               * mtl_buf,
        size_t               offs,
        size_t               size,
        ggml_metal_cmd_buf_t order_cmd_buf,
        ggml_metal_cmd_buf_t write_cmd_buf,
        bool                 is_ftq_or_weights) {
    if (mtl_buf == nullptr || size == 0 || order_cmd_buf == nullptr || write_cmd_buf == nullptr) {
        return;
    }

    ggml_metal_ftq_state * st = nullptr;
    if (is_ftq_or_weights) {
        st = ggml_metal_ftq_get_state(dev);
    } else {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return;
        }
        st = it->second;
    }

    std::vector<ftq_weight_ptr>    evicted_tensors;
    std::vector<ftq_moe_table_ptr> evicted_tables;

    @autoreleasepool {
        id<MTLCommandBuffer> order_cb = (__bridge id<MTLCommandBuffer>) order_cmd_buf;
        id<MTLCommandBuffer> write_cb = (__bridge id<MTLCommandBuffer>) write_cmd_buf;
        std::lock_guard<std::mutex> lock(st->mtx);
        const bool evicted = ggml_metal_ftq_evict_range_locked(st, mtl_buf, offs, size, &evicted_tensors, &evicted_tables);
        if (!evicted && !is_ftq_or_weights) {
            return;
        }
        std::lock_guard<std::mutex> wlock(st->write_mtx);
        [order_cb enqueue];
        if (write_cb != order_cb) {
            [write_cb enqueue];
        }
        const uint64_t seq = ++st->next_seq;
        for (auto it = st->pending_writes.begin(); it != st->pending_writes.end(); ) {
            if ([it->cmd_buf status] == MTLCommandBufferStatusCompleted) {
                it = st->pending_writes.erase(it);
            } else {
                ++it;
            }
        }
        st->pending_writes.push_back({ mtl_buf, offs, size, write_cb, seq });
        st->has_pending_writes.store(true, std::memory_order_release);
    }
}

extern "C" void ggml_metal_ftq_enqueue_cmd_buf(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf) {
    ggml_metal_ftq_enqueue_cmd_bufs(dev, &cmd_buf, 1);
}

extern "C" void ggml_metal_ftq_enqueue_cmd_bufs(ggml_metal_device_t dev, const ggml_metal_cmd_buf_t * cmd_bufs, size_t count) {
    if (cmd_bufs == nullptr || count == 0) {
        return;
    }
    ggml_metal_ftq_state * st = ggml_metal_ftq_get_state(dev);
    @autoreleasepool {
        std::lock_guard<std::mutex> wlock(st->write_mtx);
        for (size_t i = 0; i < count; ++i) {
            if (cmd_bufs[i] == nullptr) {
                continue;
            }
            id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) cmd_bufs[i];
            [cb enqueue];
            st->active_cmd_seqs[cmd_bufs[i]] = ++st->next_seq;
        }
    }
}

extern "C" void ggml_metal_ftq_untrack_cmd_buf(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf) {
    if (cmd_buf == nullptr) {
        return;
    }
    ggml_metal_ftq_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return;
        }
        st = it->second;
    }
    std::lock_guard<std::mutex> wlock(st->write_mtx);
    st->active_cmd_seqs.erase(cmd_buf);
}

extern "C" bool ggml_metal_ftq_synchronize(ggml_metal_device_t dev) {
    ggml_metal_ftq_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return true;
        }
        st = it->second;
    }

    if (!st->has_pending_writes.load(std::memory_order_acquire)) {
        return true;
    }

    {
        std::lock_guard<std::mutex> wlock(st->write_mtx);
        if (st->pending_writes.empty()) {
            st->has_pending_writes.store(false, std::memory_order_release);
            return true;
        }
    }

    @autoreleasepool {
        std::vector<id<MTLCommandBuffer>> to_wait;
        {
            std::lock_guard<std::mutex> wlock(st->write_mtx);
            to_wait.reserve(st->pending_writes.size());
            for (const auto & pw : st->pending_writes) {
                to_wait.push_back(pw.cmd_buf);
            }
        }
        bool ok = true;
        for (id<MTLCommandBuffer> cb : to_wait) {
            const MTLCommandBufferStatus status = ggml_metal_ftq_wait_pending_write(cb);
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: FTQ async-write command buffer failed with status %d\n",
                        __func__, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cb error].localizedDescription UTF8String]);
                }
                ok = false;
            }
        }
        {
            std::lock_guard<std::mutex> wlock(st->write_mtx);
            for (auto it = st->pending_writes.begin(); it != st->pending_writes.end(); ) {
                if (std::find(to_wait.begin(), to_wait.end(), it->cmd_buf) != to_wait.end() ||
                    [it->cmd_buf status] == MTLCommandBufferStatusCompleted) {
                    it = st->pending_writes.erase(it);
                } else {
                    ++it;
                }
            }
            st->has_pending_writes.store(!st->pending_writes.empty(), std::memory_order_release);
        }
        return ok;
    }
}

// requires st_lock locked on entry (temporarily unlocked only when waiting on prior async writes)
// returns shared_ptr keeping the weight alive even if concurrently evicted from cache during subsequent wait
static ggml_metal_ftq_entry ggml_metal_ftq_get_tensor(
        ggml_metal_ftq_state * st, std::unique_lock<std::mutex> & st_lock, void * consumer_cmd_buf,
        id<MTLBuffer> buf, size_t offs, size_t size,
        int64_t expected_cols, int64_t expected_rows, bool cache) {
    const ggml_metal_ftq_key key = { (__bridge void *) buf, offs, size };

    if (cache) {
        auto it = st->tensors.find(key);
        if (it != st->tensors.end()) {
            if ((int64_t) it->second.cols != expected_cols || (int64_t) it->second.rows != expected_rows) {
                GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                        it->second.cols, it->second.rows, expected_cols, expected_rows);
            }
            return it->second;
        }
    }

    if (size < 64 || offs > buf.length || size > buf.length - offs) {
        GGML_ABORT("FTQ blob bounds invalid: offs=%zu size=%zu buf_length=%zu", offs, size, (size_t) buf.length);
    }

    // the header is parsed on the CPU
    if (buf.storageMode != MTLStorageModeShared || buf.contents == nullptr) {
        GGML_ABORT("FTQ weights must be in a shared Metal buffer");
    }

    bool has_future_write = false;
    ggml_metal_ftq_wait_overlapping_locked(st, st_lock, consumer_cmd_buf, (__bridge void *) buf, offs, size, &has_future_write);

    const bool eff_cache = cache && !has_future_write;

    if (eff_cache) {
        auto it = st->tensors.find(key);
        if (it != st->tensors.end()) {
            if ((int64_t) it->second.cols != expected_cols || (int64_t) it->second.rows != expected_rows) {
                GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                        it->second.cols, it->second.rows, expected_cols, expected_rows);
            }
            return it->second;
        }
    }

    const uint8_t * hdr = (const uint8_t *) buf.contents + offs;

    ftq_blob_layout lay = {};
    ggml_metal_ftq_check(ftq_blob_parse_header_bounded(hdr, (uint64_t) size, &lay), "ftq_blob_parse_header_bounded");
    const size_t blob_bytes = (size_t) lay.blob_bytes;
    if ((int64_t) lay.fmt.cols != expected_cols || (int64_t) lay.fmt.rows != expected_rows) {
        GGML_ABORT("FTQ blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                lay.fmt.cols, lay.fmt.rows, expected_cols, expected_rows);
    }

    ftq_weight_bind_desc bdesc;
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags      = FTQ_BIND_DEFAULT;
    bdesc.blob       = ftq_buf_mtl((__bridge void *) buf, (uint64_t) offs, (uint64_t) blob_bytes);
    bdesc.host_hdr64 = hdr;

    ftq_weight * raw = nullptr;
    ggml_metal_ftq_check(ftq_weight_bind(st->ctx, &bdesc, &raw), "ftq_weight_bind");

    ftq_weight_info winfo;
    ftq_weight_info_init(&winfo);
    ggml_metal_ftq_check(ftq_weight_get_info(raw, &winfo), "ftq_weight_get_info");

    ftq_weight_ptr w(raw, ftq_weight_destroy);
    const ggml_metal_ftq_entry entry = { w, lay.fmt.cols, lay.fmt.rows, winfo.caps, lay.fmt.flags };
    if (eff_cache) {
        st->tensors[key] = entry;
    }

    return entry;
}

// requires st_lock locked on entry (temporarily unlocked only when waiting on prior async writes)
static ggml_metal_ftq_moe_entry ggml_metal_ftq_get_moe_table(
        ggml_metal_ftq_state * st, std::unique_lock<std::mutex> & st_lock, void * consumer_cmd_buf,
        id<MTLBuffer> buf, size_t offs,
        size_t stride, uint32_t n_slots, int64_t expected_cols, int64_t expected_rows, bool cache) {
    const ggml_metal_ftq_moe_key key = { (__bridge void *) buf, offs, stride, n_slots };

    if (cache) {
        auto it = st->moe_tables.find(key);
        if (it != st->moe_tables.end()) {
            if ((int64_t) it->second.cols != expected_cols || (int64_t) it->second.rows != expected_rows) {
                GGML_ABORT("FTQ MoE blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                        it->second.cols, it->second.rows, expected_cols, expected_rows);
            }
            return it->second;
        }
    }

    if (stride < 64 || n_slots == 0 || offs > buf.length || (size_t) n_slots > (buf.length - offs) / stride) {
        GGML_ABORT("FTQ MoE blob bounds invalid: offs=%zu stride=%zu n_slots=%" PRIu32 " buf_length=%zu",
                offs, stride, n_slots, (size_t) buf.length);
    }
    if (buf.storageMode != MTLStorageModeShared || buf.contents == nullptr) {
        GGML_ABORT("FTQ MoE weights must be in a shared Metal buffer");
    }
    const size_t span = stride * (size_t) n_slots;

    bool has_future_write = false;
    ggml_metal_ftq_wait_overlapping_locked(st, st_lock, consumer_cmd_buf, (__bridge void *) buf, offs, span, &has_future_write);

    const bool eff_cache = cache && !has_future_write;

    if (eff_cache) {
        auto it = st->moe_tables.find(key);
        if (it != st->moe_tables.end()) {
            if ((int64_t) it->second.cols != expected_cols || (int64_t) it->second.rows != expected_rows) {
                GGML_ABORT("FTQ MoE blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                        it->second.cols, it->second.rows, expected_cols, expected_rows);
            }
            return it->second;
        }
    }

    const uint8_t * base = (const uint8_t *) buf.contents + offs;
    std::vector<uint8_t> hdrs((size_t) n_slots * 64u);
    for (uint32_t s = 0; s < n_slots; ++s) {
        std::memcpy(hdrs.data() + (size_t) s * 64u, base + (size_t) s * stride, 64u);
    }

    ftq_blob_layout lay0 = {};
    ggml_metal_ftq_check(ftq_blob_parse_header_bounded(hdrs.data(), (uint64_t) stride, &lay0), "ftq_blob_parse_header_bounded");
    if ((int64_t) lay0.fmt.cols != expected_cols || (int64_t) lay0.fmt.rows != expected_rows) {
        GGML_ABORT("FTQ MoE blob shape mismatch: blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
                lay0.fmt.cols, lay0.fmt.rows, expected_cols, expected_rows);
    }

    if ((lay0.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
        const ggml_metal_ftq_moe_entry entry = { nullptr, (uint32_t) expected_cols, (uint32_t) expected_rows, 0u, true };
        if (eff_cache) {
            st->moe_tables[key] = entry;
        }
        return entry;
    }

    ftq_moe_part_desc part;
    ftq_moe_part_desc_init(&part);
    part.base         = ftq_buf_mtl((__bridge void *) buf, (uint64_t) offs, (uint64_t) span);
    part.offset       = 0u;
    part.stride_bytes = (uint64_t) stride;

    ftq_moe_table_desc td;
    ftq_moe_table_desc_init(&td);
    td.mode           = FTQ_MOE_TABLE_STATIC;
    td.n_slots        = n_slots;
    td.n_parts        = 1u;
    td.parts          = &part;
    td.host_headers64 = hdrs.data();

    ftq_moe_table * raw = nullptr;
    ggml_metal_ftq_check(ftq_moe_table_create(st->ctx, &td, &raw), "ftq_moe_table_create");

    ftq_moe_table_info minfo;
    ftq_moe_table_info_init(&minfo);
    ggml_metal_ftq_check(ftq_moe_table_get_info(raw, 0u, &minfo), "ftq_moe_table_get_info");

    ftq_moe_table_ptr tbl(raw, ftq_moe_table_destroy);
    const ggml_metal_ftq_moe_entry entry = { tbl, (uint32_t) expected_cols, (uint32_t) expected_rows, minfo.caps, false };
    if (eff_cache) {
        st->moe_tables[key] = entry;
    }

    return entry;
}

// checkout a per-command-buffer scratch buffer of >= size bytes and recycle on GPU completion
static id<MTLBuffer> ggml_metal_ftq_checkout_scratch(
        ggml_metal_ftq_state * st, id<MTLCommandBuffer> cmd, size_t size) {
    GGML_ASSERT(cmd != nil);
    const size_t req_size   = std::max<size_t>(size, 1);
    const size_t alloc_size = GGML_PAD(req_size, (size_t) 1 << 20);
    id<MTLBuffer> buf = nil;

    if (st->scratch_pool) {
        std::lock_guard<std::mutex> lock(st->scratch_pool->mtx);
        size_t best_idx = SIZE_MAX;
        for (size_t i = 0; i < st->scratch_pool->free_bufs.size(); ++i) {
            id<MTLBuffer> cand = st->scratch_pool->free_bufs[i];
            if (cand.length >= req_size) {
                if (best_idx == SIZE_MAX || cand.length < st->scratch_pool->free_bufs[best_idx].length) {
                    best_idx = i;
                }
            }
        }
        if (best_idx != SIZE_MAX) {
            buf = st->scratch_pool->free_bufs[best_idx];
            st->scratch_pool->free_bufs.erase(st->scratch_pool->free_bufs.begin() + best_idx);
        } else if (st->scratch_pool->free_bufs.size() >= 16) {
            size_t min_idx = 0;
            for (size_t i = 1; i < st->scratch_pool->free_bufs.size(); ++i) {
                if (st->scratch_pool->free_bufs[i].length < st->scratch_pool->free_bufs[min_idx].length) {
                    min_idx = i;
                }
            }
            st->scratch_pool->free_bufs.erase(st->scratch_pool->free_bufs.begin() + min_idx);
        }
    }

    if (buf == nil) {
        buf = [st->device newBufferWithLength:alloc_size options:MTLResourceStorageModePrivate];
        if (buf == nil) {
            GGML_ABORT("failed to allocate %zu bytes of FTQ scratch", alloc_size);
        }
    }

    std::weak_ptr<ggml_metal_ftq_scratch_pool> weak_pool = st->scratch_pool;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed_cmd) {
        GGML_UNUSED(completed_cmd);
        @autoreleasepool {
            if (auto pool = weak_pool.lock()) {
                std::lock_guard<std::mutex> lock(pool->mtx);
                if (pool->alive && pool->free_bufs.size() < 32) {
                    pool->free_bufs.push_back(buf);
                }
            }
        }
    }];

    return buf;
}

static bool ggml_metal_ftq_w8a8_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_METAL_FTQ_W8A8");
        if (env == nullptr || *env == '\0') {
            return false;
        }
        std::string v(env);
        for (char & ch : v) {
            ch = (char) std::tolower((unsigned char) ch);
        }
        if (v == "0" || v == "false" || v == "off" || v == "no") {
            return false;
        }
        if (v == "1" || v == "true" || v == "on" || v == "yes") {
            return true;
        }
        GGML_LOG_WARN("%s: ignoring invalid GGML_METAL_FTQ_W8A8='%s', defaulting to disabled\n", __func__, env);
        return false;
    }();
    return enabled;
}

static bool ggml_metal_ftq_allow_fp16(const ggml_tensor * mm) {
    // Metal FTQ FP16 MMA and W8A8 paths always accumulate in F32 (or int32 -> F32),
    // so GGML_PREC_BF16 / GGML_PREC_F16 accumulator requirements are satisfied.
    const enum ggml_prec prec_acc  = ggml_prec_get_acc(mm);
    const enum ggml_prec prec_src1 = ggml_prec_get_src(mm, 1);
    return prec_acc  != GGML_PREC_F32 &&
           prec_src1 != GGML_PREC_F32 && prec_src1 != GGML_PREC_BF16;
}

static uint32_t ggml_metal_ftq_prec_flags(const ggml_tensor * mm, bool allow_w8a8) {
    if (!ggml_metal_ftq_allow_fp16(mm)) {
        return FTQ_PREC_F32;
    }
    const bool use_w8a8 = allow_w8a8 &&
        ggml_prec_get_src(mm, 1) != GGML_PREC_F16 &&
        ggml_metal_ftq_w8a8_enabled();
    return FTQ_PREC_ALLOW_FP16 | (use_w8a8 ? FTQ_PREC_ALLOW_W8A8 : 0u);
}

static void ggml_metal_ftq_dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, uint32_t n) {
    const NSUInteger nth = MIN((NSUInteger) 256, pipeline.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreadgroups:MTLSizeMake((n + nth - 1)/nth, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
}

// only the views of immutable weights are cached
static bool ggml_metal_ftq_cacheable(const ggml_tensor * src0) {
    const ggml_tensor * w = src0->view_src ? src0->view_src : src0;
    return w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

bool ggml_metal_ftq_supports_op(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (!src0 || !src1 || src0->type != GGML_TYPE_FTQ) {
        return false;
    }

    if (src0->nb[1] != 0 || src0->nb[2] < 64) {
        return false;
    }

    if (src0->ne[3] > 1 && src0->nb[3] != (size_t) src0->ne[2] * src0->nb[2]) {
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

    if (ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr) {
        return false;
    }

    if (op->op == GGML_OP_MUL_MAT_ID) {
        if (op->src[2] == nullptr || op->src[2]->type != GGML_TYPE_I32 || src0->ne[3] != 1) {
            return false;
        }
    }

    return true;
}

void ggml_metal_ftq_encode_get_rows(
        ggml_metal_device_t         dev,
        ggml_metal_cmd_buf_t        cmd_buf,
        ggml_metal_encoder_t        enc,
        bool                        is_concurrent,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_src0,
        struct ggml_metal_buffer_id bid_src1,
        struct ggml_metal_buffer_id bid_dst) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32);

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

    const bool cache = ggml_metal_ftq_cacheable(src0);
    ggml_metal_ftq_state * st = ggml_metal_ftq_get_state(dev);

    void * raw_enc = enc ? ggml_metal_encoder_raw(enc) : nullptr;
    const ftq_cmd cmd_mtl = ftq_cmd_metal(
        cmd_buf,
        raw_enc,
        ftq_buf_null(),
        (raw_enc != nullptr && is_concurrent) ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd  = (__bridge id<MTLCommandBuffer>) cmd_buf;
        id<MTLBuffer>        buf0 = (__bridge id<MTLBuffer>) bid_src0.metal;
        if (cmd_buf != nullptr) {
            GGML_ASSERT(cmd.retainedReferences);
        }

        std::unique_lock<std::mutex> lock(st->mtx);
        ggml_metal_ftq_ensure_init(st);

        std::vector<ggml_metal_ftq_entry> w_mats;
        w_mats.reserve((size_t) n_mats);
        bool any_rot_out_non_tile = false;
        for (int64_t i03 = 0; i03 < ne03; ++i03) {
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const size_t slice_off0 = bid_src0.offs + (size_t) i02 * src0->nb[2] + (size_t) i03 * src0->nb[3];
                auto entry = ggml_metal_ftq_get_tensor(st, lock, cmd_buf, buf0, slice_off0, blob, K, N, cache);
                if ((entry.flags & FTQ_FLAG_ROW_TILE) == 0u && (entry.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
                    any_rot_out_non_tile = true;
                }
                w_mats.push_back(std::move(entry));
            }
        }

        id<MTLBuffer> buf1 = (__bridge id<MTLBuffer>) bid_src1.metal;
        id<MTLBuffer> bufd = (__bridge id<MTLBuffer>) bid_dst.metal;

        const bool aligned_ok = ((bid_src1.offs & 3u) == 0u) && ((bid_dst.offs & 3u) == 0u);
        if (!any_rot_out_non_tile && aligned_ok && ne10 <= UINT32_MAX) {
            lock.unlock();

            const uint64_t ids_span = (uint64_t) ne10 * sizeof(int32_t);
            const uint64_t dst_span = (uint64_t) (ne10 - 1) * op->nb[1] + (uint64_t) K * sizeof(float);

            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                const int64_t i03 = i12 / r3;
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    const int64_t i02 = i11 / r2;
                    const size_t off1 = bid_src1.offs + (size_t) i11 * src1->nb[1] + (size_t) i12 * src1->nb[2];
                    const size_t offd = bid_dst.offs  + (size_t) i11 * op->nb[2]   + (size_t) i12 * op->nb[3];

                    ftq_get_rows_op gop;
                    ftq_get_rows_op_init(&gop);
                    gop.row_ids              = ftq_buf_mtl((__bridge void *) buf1, (uint64_t) off1, ids_span);
                    gop.n_rows               = (uint32_t) ne10;
                    gop.dst                  = ftq_buf_mtl((__bridge void *) bufd, (uint64_t) offd, dst_span);
                    gop.dst_row_stride_bytes = (uint64_t) op->nb[1];
                    gop.dst_dtype            = FTQ_DTYPE_F32;
                    gop.flags                = FTQ_GET_ROWS_DEFAULT;

                    ggml_metal_ftq_check(
                        ftq_get_rows(st->ctx, &cmd_mtl, w_mats[(size_t) (i03 * ne02 + i02)].weight.get(), &gop),
                        "ftq_get_rows");
                }
            }
            return;
        }

        // Fallback: decode to F32 scratch buffer, then run bounds-checked byte-safe gather kernel.
        GGML_ASSERT(raw_enc != nullptr);
        const size_t mat_bytes = (size_t) K * (size_t) N * sizeof(float);
        GGML_ASSERT(n_mats > 0 && mat_bytes <= SIZE_MAX / (size_t) n_mats);
        id<MTLBuffer> sw = ggml_metal_ftq_checkout_scratch(st, cmd, mat_bytes * (size_t) n_mats);
        id<MTLComputePipelineState> pso = st->pipeline_get_rows_f32_checked;
        lock.unlock();

        for (int64_t im = 0; im < n_mats; ++im) {
            ftq_decode_op dop;
            ftq_decode_op_init(&dop);
            dop.tile_row_begin       = 0u;
            dop.tile_row_end         = 0u;
            dop.dst_dtype            = FTQ_DTYPE_F32;
            dop.domain               = FTQ_DOMAIN_LOGICAL;
            dop.flags                = FTQ_DECODE_DEFAULT;
            dop.dst                  = ftq_buf_mtl((__bridge void *) sw, (uint64_t) im * (uint64_t) mat_bytes, (uint64_t) mat_bytes);
            dop.dst_row_stride_bytes = (uint64_t) K * sizeof(float);

            ggml_metal_ftq_check(
                ftq_decode(st->ctx, &cmd_mtl, w_mats[(size_t) im].weight.get(), &dop),
                "ftq_decode(get_rows_f32)");
        }

        id<MTLComputeCommandEncoder> mtl_enc = (__bridge id<MTLComputeCommandEncoder>) raw_enc;
        if (is_concurrent) {
            id<MTLResource> res[1] = { sw };
            [mtl_enc memoryBarrierWithResources:res count:1];
        }

        struct ftq_get_rows_checked_args {
            uint64_t K;
            uint64_t N;
            uint64_t ne02;
            uint64_t ne10;
            uint64_t ne11;
            uint64_t ne12;
            uint64_t r2;
            uint64_t r3;
            uint64_t nb10;
            uint64_t nb11;
            uint64_t nb12;
            uint64_t nb1;
            uint64_t nb2;
            uint64_t nb3;
        } args = {
            (uint64_t) K,
            (uint64_t) N,
            (uint64_t) ne02,
            (uint64_t) ne10,
            (uint64_t) ne11,
            (uint64_t) ne12,
            (uint64_t) r2,
            (uint64_t) r3,
            (uint64_t) src1->nb[0],
            (uint64_t) src1->nb[1],
            (uint64_t) src1->nb[2],
            (uint64_t) op->nb[1],
            (uint64_t) op->nb[2],
            (uint64_t) op->nb[3],
        };
        [mtl_enc setComputePipelineState:pso];
        [mtl_enc setBuffer:sw   offset:0             atIndex:0];
        [mtl_enc setBuffer:buf1 offset:bid_src1.offs atIndex:1];
        [mtl_enc setBuffer:bufd offset:bid_dst.offs  atIndex:2];
        [mtl_enc setBytes:&args length:sizeof(args)  atIndex:3];
        const NSUInteger tx = MIN((NSUInteger) 64, MIN((NSUInteger) K, pso.maxTotalThreadsPerThreadgroup));
        const NSUInteger ty = MIN((NSUInteger) 4,  pso.maxTotalThreadsPerThreadgroup / tx);
        const NSUInteger gx = ((NSUInteger) K + tx - 1) / tx;
        const NSUInteger gy = ((NSUInteger) ne10 + ty - 1) / ty;
        const NSUInteger gz = (NSUInteger) (ne11 * ne12);
        [mtl_enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    }
}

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
        struct ggml_metal_buffer_id * bid_w16,
        enum ggml_type              * out_w_type) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;

    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);

    ggml_metal_ftq_state * st = ggml_metal_ftq_get_state(dev);

    const int64_t K      = src0->ne[0];
    const int64_t N      = src0->ne[1];
    const int64_t n_mats = src0->ne[2]*src0->ne[3];
    const size_t  blob   = src0->nb[2];

    const bool cache = ggml_metal_ftq_cacheable(src0);

    void * raw_enc = enc ? ggml_metal_encoder_raw(enc) : nullptr;
    const ftq_cmd cmd_mtl = ftq_cmd_metal(
        cmd_buf,
        raw_enc,
        ftq_buf_null(),
        (raw_enc != nullptr && is_concurrent) ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);

    @autoreleasepool {
        id<MTLCommandBuffer>         cmd     = (__bridge id<MTLCommandBuffer>) cmd_buf;
        id<MTLComputeCommandEncoder> mtl_enc = raw_enc ? (__bridge id<MTLComputeCommandEncoder>) raw_enc : nil;
        id<MTLBuffer>                buf0    = (__bridge id<MTLBuffer>) bid_src0.metal;
        if (cmd_buf != nullptr) {
            GGML_ASSERT(cmd.retainedReferences);
        }

        std::unique_lock<std::mutex> lock(st->mtx);
        ggml_metal_ftq_ensure_init(st);

        ggml_metal_ftq_entry     held_tensor0;
        ggml_metal_ftq_moe_entry held_table0;

        if (op->op == GGML_OP_MUL_MAT_ID && ids != nullptr && ids->type == GGML_TYPE_I32 && bid_src2.metal != nullptr) {
            const int64_t n_experts = src0->ne[2];
            const int64_t n_x_slots = src1->ne[1];
            const int64_t n_tokens  = src1->ne[2];
            const int64_t top_k     = ids->ne[0];

            // Route all MUL_MAT_ID sizes (decode and grouped MMA prefill) directly through FTQ.
            const bool can_moe_direct =
                src0->ne[3] == 1 && n_experts >= 1 && n_experts <= UINT32_MAX &&
                n_tokens >= 1 && n_tokens <= UINT32_MAX &&
                top_k >= 1 && top_k <= UINT32_MAX &&
                n_x_slots >= 1 && (top_k % n_x_slots) == 0 &&
                (bid_src0.offs & 7u) == 0 && (blob & 7u) == 0 &&
                (bid_src1.offs & 3u) == 0 && (bid_src2.offs & 3u) == 0 && (bid_dst.offs & 3u) == 0 &&
                src1->ne[0] == K && src1->ne[3] == 1 &&
                src1->nb[0] == sizeof(float) &&
                src1->nb[1] >= (size_t) K * sizeof(float) && (src1->nb[1] % sizeof(float)) == 0 &&
                src1->nb[2] >= (size_t) n_x_slots * src1->nb[1] && (src1->nb[2] % sizeof(float)) == 0 &&
                ids->ne[1] == n_tokens && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                ids->nb[0] >= sizeof(int32_t) && (ids->nb[0] % sizeof(int32_t)) == 0 &&
                ids->nb[1] >= (size_t) top_k * ids->nb[0] && (ids->nb[1] % sizeof(int32_t)) == 0 &&
                op->ne[0] == N && op->ne[1] == top_k && op->ne[2] == n_tokens && op->ne[3] == 1 &&
                op->nb[0] == sizeof(float) &&
                op->nb[1] >= (size_t) N * sizeof(float) && (op->nb[1] % sizeof(float)) == 0 &&
                op->nb[2] >= (size_t) top_k * op->nb[1] && (op->nb[2] % sizeof(float)) == 0;

            if (can_moe_direct) {
                held_table0 = ggml_metal_ftq_get_moe_table(
                    st, lock, cmd_buf, buf0, bid_src0.offs, blob, (uint32_t) n_experts, K, N, cache);
                if (!held_table0.is_row_tile && held_table0.table) {
                    lock.unlock();

                    const bool allow_w8a8 =
                        ((uint64_t) n_tokens * (uint64_t) top_k >= 16u) &&
                        (held_table0.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u;

                    ftq_moe_routed_op mop;
                    ftq_moe_routed_op_init(&mop);
                    mop.n_tokens               = (uint32_t) n_tokens;
                    mop.top_k                  = (uint32_t) top_k;
                    mop.n_x_slots              = (uint32_t) n_x_slots;
                    mop.n_logical_experts      = 0u;
                    mop.x_dtype                = FTQ_DTYPE_F32;
                    mop.y_dtype                = FTQ_DTYPE_F32;
                    mop.prec_flags             = ggml_metal_ftq_prec_flags(op, allow_w8a8);
                    mop.output_mode            = FTQ_MOE_OUT_SLOTS;
                    mop.ids                    = ggml_metal_ftq_buf_mtl(bid_src2);
                    mop.x                      = ggml_metal_ftq_buf_mtl(bid_src1);
                    mop.y                      = ggml_metal_ftq_buf_mtl(bid_dst);
                    mop.ids_slot_stride_bytes  = (uint64_t) ids->nb[0];
                    mop.ids_token_stride_bytes = (uint64_t) ids->nb[1];
                    mop.x_slot_stride_bytes    = (uint64_t) src1->nb[1];
                    mop.x_token_stride_bytes   = (uint64_t) src1->nb[2];
                    mop.y_slot_stride_bytes    = (uint64_t) op->nb[1];
                    mop.y_token_stride_bytes   = (uint64_t) op->nb[2];

                    ggml_metal_ftq_check(
                        ftq_moe_routed(st->ctx, &cmd_mtl, ftq_proj(held_table0.table.get(), 0u), &mop),
                        "ftq_moe_routed");

                    return true;
                }
            }
        }

        if (op->op == GGML_OP_MUL_MAT &&
            src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->ne[2] == 1 && src1->ne[3] == 1 &&
            src1->ne[1] >= 1 && src1->ne[1] <= UINT32_MAX &&
            src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
            (bid_src1.offs & 3u) == 0u && (bid_dst.offs & 3u) == 0u &&
            (src1->ne[1] == 1 ||
             (src1->nb[1] >= (size_t) K * sizeof(float) && (src1->nb[1] % sizeof(float)) == 0 &&
              op->nb[1] >= (size_t) N * sizeof(float) && (op->nb[1] % sizeof(float)) == 0))) {
            held_tensor0 = ggml_metal_ftq_get_tensor(st, lock, cmd_buf, buf0, bid_src0.offs, blob, K, N, cache);
            if ((held_tensor0.caps & FTQ_WEIGHT_CAP_ROW_TILE) == 0u) {
                lock.unlock();

                const bool allow_w8a8 =
                    (src1->ne[1] >= 16) && (held_tensor0.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u;

                ftq_linear_op lop;
                ftq_linear_op_init(&lop);
                lop.batch              = (uint32_t) src1->ne[1];
                lop.x_dtype            = FTQ_DTYPE_F32;
                lop.y_dtype            = FTQ_DTYPE_F32;
                lop.prec_flags         = ggml_metal_ftq_prec_flags(op, allow_w8a8);
                lop.x                  = ggml_metal_ftq_buf_mtl(bid_src1);
                lop.y                  = ggml_metal_ftq_buf_mtl(bid_dst);
                lop.x_row_stride_bytes = src1->ne[1] > 1 ? (uint64_t) src1->nb[1] : 0u;
                lop.y_row_stride_bytes = src1->ne[1] > 1 ? (uint64_t) op->nb[1] : 0u;

                ggml_metal_ftq_check(
                    ftq_linear(st->ctx, &cmd_mtl, held_tensor0.weight.get(), &lop),
                    "ftq_linear");

                return true;
            }
        }

        // strided or unaligned M == 1 fallback via gather/blit
        if (op->op == GGML_OP_MUL_MAT && ggml_nrows(src1) == 1) {
            if (!held_tensor0.weight) {
                held_tensor0 = ggml_metal_ftq_get_tensor(st, lock, cmd_buf, buf0, bid_src0.offs, blob, K, N, cache);
            }
            if ((held_tensor0.caps & FTQ_WEIGHT_CAP_ROW_TILE) == 0u) {
                lock.unlock();

                const size_t off_y = GGML_PAD((size_t) K*sizeof(float), 256);
                id<MTLBuffer> sv = ggml_metal_ftq_checkout_scratch(st, cmd, off_y + (size_t) N*sizeof(float));

                {
                    id<MTLComputeCommandEncoder> genc = mtl_enc ? mtl_enc : [cmd computeCommandEncoder];
                    const uint64_t nb = src1->nb[0];
                    const uint32_t n  = (uint32_t) K;
                    [genc setComputePipelineState:st->pipeline_f32_gather];
                    [genc setBuffer:(__bridge id<MTLBuffer>) bid_src1.metal offset:bid_src1.offs atIndex:0];
                    [genc setBuffer:sv offset:0 atIndex:1];
                    [genc setBytes:&nb length:sizeof(nb) atIndex:2];
                    [genc setBytes:&n  length:sizeof(n)  atIndex:3];
                    ggml_metal_ftq_dispatch_1d(genc, st->pipeline_f32_gather, n);
                    if (!mtl_enc) {
                        [genc endEncoding];
                    } else if (is_concurrent) {
                        id<MTLResource> r = sv;
                        [genc memoryBarrierWithResources:&r count:1u];
                    }
                }

                const bool dst_aligned = (bid_dst.offs & 3u) == 0u;
                id<MTLBuffer> dst_buf = dst_aligned ? (__bridge id<MTLBuffer>) bid_dst.metal : sv;
                const size_t  dst_off = dst_aligned ? bid_dst.offs : off_y;

                ftq_linear_op lop;
                ftq_linear_op_init(&lop);
                lop.batch      = 1u;
                lop.x_dtype    = FTQ_DTYPE_F32;
                lop.y_dtype    = FTQ_DTYPE_F32;
                lop.prec_flags = FTQ_PREC_F32;
                lop.x          = ftq_buf_mtl((__bridge void *) sv, 0u, (uint64_t) K * sizeof(float));
                lop.y          = ftq_buf_mtl((__bridge void *) dst_buf, (uint64_t) dst_off, (uint64_t) N * sizeof(float));

                ggml_metal_ftq_check(
                    ftq_linear(st->ctx, &cmd_mtl, held_tensor0.weight.get(), &lop),
                    "ftq_linear");

                if (!dst_aligned) {
                    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                    [blit copyFromBuffer:sv sourceOffset:off_y toBuffer:(__bridge id<MTLBuffer>) bid_dst.metal
                            destinationOffset:bid_dst.offs size:(size_t) N*sizeof(float)];
                    [blit endEncoding];
                }

                return true;
            }
        }

        std::vector<ggml_metal_ftq_entry> w_mats;
        w_mats.reserve((size_t) n_mats);
        for (int64_t im = 0; im < n_mats; ++im) {
            w_mats.push_back(ggml_metal_ftq_get_tensor(st, lock, cmd_buf, buf0, bid_src0.offs + im*blob, blob, K, N, cache));
        }

        const bool use_f32 = !ggml_metal_ftq_allow_fp16(op);
        const size_t elem_size = use_f32 ? sizeof(float) : sizeof(uint16_t);
        const size_t mat_bytes = (size_t) K*N*elem_size;
        GGML_ASSERT(n_mats > 0 && mat_bytes <= SIZE_MAX / (size_t) n_mats);
        id<MTLBuffer> sw = ggml_metal_ftq_checkout_scratch(st, cmd, mat_bytes*(size_t) n_mats);

        for (int64_t im = 0; im < n_mats; ++im) {
            ftq_decode_op dop;
            ftq_decode_op_init(&dop);
            dop.tile_row_begin       = 0u;
            dop.tile_row_end         = 0u;
            dop.dst_dtype            = use_f32 ? FTQ_DTYPE_F32 : FTQ_DTYPE_F16;
            dop.domain               = FTQ_DOMAIN_LOGICAL;
            dop.flags                = FTQ_DECODE_DEFAULT;
            dop.dst                  = ftq_buf_mtl((__bridge void *) sw, (uint64_t) im * (uint64_t) mat_bytes, (uint64_t) mat_bytes);
            dop.dst_row_stride_bytes = (uint64_t) K * elem_size;

            ggml_metal_ftq_check(
                ftq_decode(st->ctx, &cmd_mtl, w_mats[(size_t) im].weight.get(), &dop),
                "ftq_decode");
        }

        // sw is retained by cmd, it was bound by the dequantization encoders
        bid_w16->metal = (__bridge void *) sw;
        bid_w16->offs  = 0;
        if (out_w_type) {
            *out_w_type = use_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
        }

        return false;
    }
}

//
// fused FTQ GEMM + epilogue
//

static ggml_metal_buffer_id ggml_metal_ftq_buffer_id(const ggml_tensor * t) {
    if (t == nullptr) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;
    if (buffer == nullptr || buffer->context == nullptr) {
        return { nullptr, 0 };
    }

    return ggml_metal_buffer_get_id((ggml_metal_buffer_t) buffer->context, t);
}

// the bias operand of an ADD or ADD_ID node that reads mm
static const ggml_tensor * ggml_metal_ftq_bias_operand(const ggml_tensor * add, const ggml_tensor * mm) {
    if (add->op == GGML_OP_ADD) {
        if (add->src[0] == mm && add->src[1] != mm) {
            return add->src[1];
        }
        if (add->src[1] == mm && add->src[0] != mm) {
            return add->src[0];
        }
        return nullptr;
    }
    if (add->op == GGML_OP_ADD_ID && add->src[0] == mm && add->src[2] == mm->src[2]) {
        return add->src[1];
    }
    return nullptr;
}

// check whether gate_v and up_v are non-overlapping halves of packed [gate; up] or [up; gate] mm
static bool ggml_metal_ftq_packed_views(
        const ggml_tensor * mm,
        const ggml_tensor * gate_v,
        const ggml_tensor * up_v,
        bool              * out_swapped) {
    if (gate_v == nullptr || up_v == nullptr ||
        gate_v->op != GGML_OP_VIEW || up_v->op != GGML_OP_VIEW ||
        gate_v->view_src != mm || up_v->view_src != mm) {
        return false;
    }

    if (mm->ne[0] < 2 || (mm->ne[0] % 2) != 0) {
        return false;
    }

    const int64_t n_ff = mm->ne[0] / 2;
    const auto half_ok = [&](const ggml_tensor * v) {
        return v->type  == mm->type  &&
               v->ne[0] == n_ff      && v->ne[1] == mm->ne[1] &&
               v->ne[2] == mm->ne[2] && v->ne[3] == mm->ne[3] &&
               v->nb[0] == mm->nb[0] && v->nb[1] == mm->nb[1] &&
               v->nb[2] == mm->nb[2] && v->nb[3] == mm->nb[3];
    };
    if (!half_ok(gate_v) || !half_ok(up_v)) {
        return false;
    }

    const size_t half_bytes = (size_t) n_ff * mm->nb[0];
    if (gate_v->view_offs == 0 && up_v->view_offs == half_bytes) {
        *out_swapped = false;
        return true;
    }
    if (gate_v->view_offs == half_bytes && up_v->view_offs == 0) {
        *out_swapped = true;
        return true;
    }
    return false;
}

bool ggml_metal_ftq_fused_init(struct ggml_metal_ftq_fused * f, const struct ggml_tensor * const * nodes, int n_nodes) {
    *f = {};

    switch (n_nodes) {
        case 2:
            {
                f->up  = nodes[0];
                f->dst = nodes[1];
                if (f->dst->op == GGML_OP_GLU) {
                    // packed [gate; up] directly, split via two half-row VIEWs, or single-matrix external up
                    const bool direct_packed = (f->dst->src[0] == f->up && f->dst->src[1] == nullptr);
                    const bool view_packed   = ggml_metal_ftq_packed_views(f->up, f->dst->src[0], f->dst->src[1], &f->packed_swapped);
                    if (!direct_packed && !view_packed) {
                        if (f->up->op == GGML_OP_MUL_MAT &&
                            f->dst->src[0] == f->up && f->dst->src[1] != nullptr && f->dst->src[1] != f->up) {
                            f->up_bias = f->dst->src[1];
                            f->ext_up  = true;
                        } else {
                            return false;
                        }
                    }
                } else {
                    f->up_add  = f->dst;
                    f->up_bias = ggml_metal_ftq_bias_operand(f->up_add, f->up);
                    if (f->up_bias == nullptr) {
                        return false;
                    }
                }
            } break;
        case 3:
            {
                f->dst = nodes[2];
                if (f->dst->op != GGML_OP_GLU) {
                    return false;
                }
                if (nodes[0]->op == GGML_OP_MUL_MAT && nodes[1]->op == GGML_OP_CONT) {
                    const ggml_tensor * c   = nodes[1];
                    const ggml_tensor * cvw = c->src[0];
                    if (f->dst->src[0] != nodes[0] || f->dst->src[1] != c ||
                        cvw == nullptr || cvw->op != GGML_OP_VIEW ||
                        c->type != GGML_TYPE_F32 || !ggml_are_same_shape(c, cvw)) {
                        return false;
                    }
                    f->up      = nodes[0];
                    f->up_bias = cvw;
                    f->ext_up  = true;
                } else {
                    f->gate = f->dst->src[0];
                    f->up   = f->dst->src[1];
                    const bool wired = (f->gate == nodes[0] && f->up == nodes[1]) || (f->gate == nodes[1] && f->up == nodes[0]);
                    if (!wired) {
                        return false;
                    }
                }
            } break;
        case 4:
            {
                f->dst = nodes[3];
                if (f->dst->op != GGML_OP_GLU) {
                    return false;
                }
                if (nodes[1]->op == GGML_OP_CONT && nodes[2]->op == GGML_OP_CONT) {
                    f->up = nodes[0];
                    const ggml_tensor * g_c = f->dst->src[0];
                    const ggml_tensor * u_c = f->dst->src[1];
                    const bool wired = (g_c == nodes[1] && u_c == nodes[2]) || (g_c == nodes[2] && u_c == nodes[1]);
                    if (!wired ||
                        g_c->type != GGML_TYPE_F32 || u_c->type != GGML_TYPE_F32 ||
                        g_c->src[0] == nullptr || u_c->src[0] == nullptr ||
                        !ggml_are_same_shape(g_c, g_c->src[0]) || !ggml_are_same_shape(u_c, u_c->src[0]) ||
                        !ggml_metal_ftq_packed_views(f->up, g_c->src[0], u_c->src[0], &f->packed_swapped)) {
                        return false;
                    }
                } else if (nodes[0]->op == GGML_OP_MUL_MAT && nodes[1]->op == GGML_OP_MUL_MAT && nodes[2]->op == GGML_OP_CONT) {
                    const ggml_tensor * pre = nodes[1];
                    const ggml_tensor * c   = nodes[2];
                    const ggml_tensor * cvw = c->src[0];
                    if (pre->src[0] == nodes[0] || pre->src[1] == nodes[0] ||
                        f->dst->src[0] != nodes[0] || f->dst->src[1] != c ||
                        cvw == nullptr || cvw->op != GGML_OP_VIEW || cvw->view_src != pre ||
                        c->type != GGML_TYPE_F32 || !ggml_are_same_shape(c, cvw)) {
                        return false;
                    }
                    f->up      = nodes[0];
                    f->pre_mm  = pre;
                    f->up_bias = cvw;
                    f->ext_up  = true;
                } else {
                    return false;
                }
            } break;
        case 5:
            {
                f->dst = nodes[4];
                if (f->dst->op != GGML_OP_GLU) {
                    return false;
                }
                f->gate_add = f->dst->src[0];
                f->up_add   = f->dst->src[1];
                if (f->gate_add == nodes[1] && f->up_add == nodes[3]) {
                    f->gate = nodes[0];
                    f->up   = nodes[2];
                } else if (f->gate_add == nodes[3] && f->up_add == nodes[1]) {
                    f->gate = nodes[2];
                    f->up   = nodes[0];
                } else {
                    return false;
                }
                f->up_bias   = ggml_metal_ftq_bias_operand(f->up_add,   f->up);
                f->gate_bias = ggml_metal_ftq_bias_operand(f->gate_add, f->gate);
                if (f->up_bias == nullptr || f->gate_bias == nullptr) {
                    return false;
                }
            } break;
        case 7:
        case 10:
            {
                // packed SITU activation on two half-row VIEWs of gate_up:
                //   nodes[0] = MUL_MAT[_ID](gate_up)
                //   nodes[1..5] = SCALE(gate_v, 1/beta) -> TANH -> SCALE(beta) -> SIGMOID(gate_v) -> MUL
                //   case 10: nodes[6..9] = SCALE(up_v, 1/lb) -> TANH -> SCALE(lb) -> MUL(act, lin)
                //   case 7:  nodes[6]    = MUL(act, up_v)
                f->up  = nodes[0];
                f->dst = nodes[n_nodes - 1];

                const auto is_mul_of = [](const ggml_tensor * mul, const ggml_tensor * a, const ggml_tensor * b) {
                    return mul->op == GGML_OP_MUL &&
                           ((mul->src[0] == a && mul->src[1] == b) || (mul->src[0] == b && mul->src[1] == a));
                };

                if (nodes[1]->op != GGML_OP_SCALE ||
                    nodes[2]->op != GGML_OP_UNARY || ggml_get_unary_op(nodes[2]) != GGML_UNARY_OP_TANH ||
                    nodes[3]->op != GGML_OP_SCALE ||
                    nodes[4]->op != GGML_OP_UNARY || ggml_get_unary_op(nodes[4]) != GGML_UNARY_OP_SIGMOID) {
                    return false;
                }

                const ggml_tensor * gate_v = nodes[1]->src[0];
                if (nodes[2]->src[0] != nodes[1] || nodes[3]->src[0] != nodes[2] ||
                    nodes[4]->src[0] != gate_v   || !is_mul_of(nodes[5], nodes[3], nodes[4])) {
                    return false;
                }

                const auto inv_scale_ok = [](float s_inv, float s) {
                    if (!std::isfinite(s) || s <= 0.0f || !std::isfinite(s_inv) || s_inv <= 0.0f) {
                        return false;
                    }
                    const float inv = 1.0f / s;
                    return std::isfinite(inv) && std::fabs(s_inv - inv) <= 1e-5f * inv;
                };

                const float s0 = ggml_get_op_params_f32(nodes[1], 0);
                const float b0 = ggml_get_op_params_f32(nodes[1], 1);
                const float s1 = ggml_get_op_params_f32(nodes[3], 0);
                const float b1 = ggml_get_op_params_f32(nodes[3], 1);
                if (b0 != 0.0f || b1 != 0.0f || !inv_scale_ok(s0, s1)) {
                    return false;
                }

                const ggml_tensor * up_v = nullptr;
                float lb = 0.0f;
                if (n_nodes == 10) {
                    if (nodes[6]->op != GGML_OP_SCALE ||
                        nodes[7]->op != GGML_OP_UNARY || ggml_get_unary_op(nodes[7]) != GGML_UNARY_OP_TANH ||
                        nodes[8]->op != GGML_OP_SCALE) {
                        return false;
                    }
                    up_v = nodes[6]->src[0];
                    if (nodes[7]->src[0] != nodes[6] || nodes[8]->src[0] != nodes[7] ||
                        !is_mul_of(nodes[9], nodes[5], nodes[8])) {
                        return false;
                    }
                    const float s2 = ggml_get_op_params_f32(nodes[6], 0);
                    const float b2 = ggml_get_op_params_f32(nodes[6], 1);
                    const float s3 = ggml_get_op_params_f32(nodes[8], 0);
                    const float b3 = ggml_get_op_params_f32(nodes[8], 1);
                    if (b2 != 0.0f || b3 != 0.0f || !inv_scale_ok(s2, s3)) {
                        return false;
                    }
                    lb = s3;
                } else {
                    if (nodes[6]->op != GGML_OP_MUL) {
                        return false;
                    }
                    up_v = (nodes[6]->src[0] == nodes[5]) ? nodes[6]->src[1]
                         : (nodes[6]->src[1] == nodes[5]) ? nodes[6]->src[0]
                         : nullptr;
                }

                if (!ggml_metal_ftq_packed_views(f->up, gate_v, up_v, &f->packed_swapped)) {
                    return false;
                }
                for (int k = 1; k < n_nodes; ++k) {
                    if (nodes[k]->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate_v, nodes[k])) {
                        return false;
                    }
                }

                f->is_situ   = true;
                f->situ_beta = s1;
                f->situ_lb   = lb;
            } break;
        default:
            return false;
    }

    const auto is_ftq_mm = [](const ggml_tensor * mm) {
        return (mm->op == GGML_OP_MUL_MAT || mm->op == GGML_OP_MUL_MAT_ID) && mm->src[0]->type == GGML_TYPE_FTQ;
    };

    if (!is_ftq_mm(f->up) ||
        (f->gate != nullptr && (!is_ftq_mm(f->gate) || f->gate->op != f->up->op)) ||
        (f->pre_mm != nullptr && !is_ftq_mm(f->pre_mm))) {
        return false;
    }

    // reject groups where a bias operand (or its view source) is itself an interior node omitted from execution
    const auto aliases_node = [](const ggml_tensor * bias, const ggml_tensor * node) {
        for (const ggml_tensor * t = bias; t != nullptr; t = t->view_src) {
            if (t == node) {
                return true;
            }
        }
        return false;
    };
    for (int i = 0; i < n_nodes; ++i) {
        if ((f->up_bias && nodes[i] != f->pre_mm && aliases_node(f->up_bias, nodes[i])) ||
            (f->gate_bias && aliases_node(f->gate_bias, nodes[i]))) {
            return false;
        }
    }

    return true;
}

static uint32_t ggml_metal_ftq_glu_op(const ggml_tensor * glu) {
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:       return FTQ_GLU_SWIGLU;
        case GGML_GLU_OP_GEGLU:        return FTQ_GLU_GEGLU;
        case GGML_GLU_OP_GEGLU_ERF:    return FTQ_GLU_GEGLU_ERF;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                // FTQ kernels interpret glu_alpha==0 or glu_limit==0 as defaults, and require finite positive params.
                const float alpha = ggml_get_op_params_f32(glu, 2);
                const float limit = ggml_get_op_params_f32(glu, 3);
                if (!std::isfinite(alpha) || alpha <= 0.0f || !std::isfinite(limit) || limit <= 0.0f) {
                    return FTQ_GLU_NONE;
                }
                return FTQ_GLU_SWIGLU_OAI;
            }
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                const float limit = ggml_get_op_params_f32(glu, 3);
                if (!std::isfinite(limit) || limit <= 0.0f) {
                    return FTQ_GLU_NONE;
                }
                return FTQ_GLU_SWIGLU_CLAMP;
            }
        default:                       return FTQ_GLU_NONE;
    }
}

// a MUL_MAT or MUL_MAT_ID with cached FTQ weights (both decode and prefill)
// note: structural checks accept 0 tokens, so that a no-output batch packs like the others
static bool ggml_metal_ftq_fused_mm_ok(const ggml_tensor * mm, bool full) {
    if (!ggml_metal_ftq_supports_op(mm) || !ggml_metal_ftq_allow_fp16(mm)) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    if (!ggml_metal_ftq_cacheable(src0) || src1->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) {
        return false;
    }

    if (full) {
        const ggml_metal_buffer_id bid_w = ggml_metal_ftq_buffer_id(src0);
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>) bid_w.metal;
        if (buf == nil || buf.storageMode != MTLStorageModeShared || buf.contents == nullptr ||
            bid_w.offs > buf.length || buf.length - bid_w.offs < 64u) {
            return false;
        }
        ftq_blob_layout lay = {};
        if (ftq_blob_parse_header_bounded((const uint8_t *) buf.contents + bid_w.offs, (uint64_t) src0->nb[2], &lay) != FTQ_OK ||
            (lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
            return false;
        }
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];

    if (mm->op == GGML_OP_MUL_MAT) {
        return K >= 1 && N >= 1 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
               src1->ne[0] == K && src1->ne[1] >= (full ? 1 : 0) && src1->ne[1] <= UINT32_MAX &&
               src1->ne[2] == 1 && src1->ne[3] == 1 &&
               src1->nb[1] >= (size_t) K * sizeof(float) && (src1->nb[1] % sizeof(float)) == 0 &&
               mm->ne[0] == N && mm->ne[1] == src1->ne[1] && mm->ne[2] == 1 && mm->ne[3] == 1;
    }

    const ggml_tensor * ids = mm->src[2];

    const int64_t n_experts = src0->ne[2];
    const int64_t n_x_slots = src1->ne[1];
    const int64_t n_tokens  = src1->ne[2];
    const int64_t top_k     = ids->ne[0];

    if (n_experts < 1 || n_experts > UINT32_MAX ||
        n_tokens  < (full ? 1 : 0) || n_tokens  > UINT32_MAX ||
        top_k     < 1 || top_k     > UINT32_MAX ||
        n_x_slots < 1 || (top_k % n_x_slots) != 0) {
        return false;
    }

    if ((src0->nb[2] & 7u) != 0) {
        return false;
    }
    if (src1->ne[0] != K || src1->ne[3] != 1 ||
        src1->nb[1] < (size_t) K * sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        src1->nb[2] < (size_t) n_x_slots * src1->nb[1] || (src1->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] < sizeof(int32_t) || (ids->nb[0] % sizeof(int32_t)) != 0 ||
        ids->nb[1] < (size_t) top_k * ids->nb[0] || (ids->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }

    return mm->ne[0] == N && mm->ne[1] == top_k && mm->ne[2] == n_tokens && mm->ne[3] == 1;
}

static bool ggml_metal_ftq_fused_dst_ok(const ggml_tensor * mm, const ggml_tensor * dst, int64_t out_rows) {
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }

    if (mm->op == GGML_OP_MUL_MAT) {
        return dst->ne[0] == out_rows && dst->ne[1] == mm->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1 &&
               dst->nb[1] >= (size_t) out_rows * sizeof(float) && (dst->nb[1] % sizeof(float)) == 0;
    }

    const int64_t top_k    = mm->ne[1];
    const int64_t n_tokens = mm->ne[2];

    return dst->ne[0] == out_rows && dst->ne[1] == top_k && dst->ne[2] == n_tokens && dst->ne[3] == 1 &&
           dst->nb[1] >= (size_t) out_rows * sizeof(float) && (dst->nb[1] % sizeof(float)) == 0 &&
           dst->nb[2] >= (size_t) top_k * dst->nb[1] && (dst->nb[2] % sizeof(float)) == 0;
}

// the epilogue layout of the bias that add adds to mm, FTQ_BIAS_NONE without add
static bool ggml_metal_ftq_fused_bias(
        const ggml_tensor * mm,
        const ggml_tensor * add,
        const ggml_tensor * bias,
        uint32_t          & kind,
        uint64_t          & row_stride,
        uint64_t          & token_stride) {
    kind         = FTQ_BIAS_NONE;
    row_stride   = 0;
    token_stride = 0;

    if (add == nullptr) {
        return true;
    }

    if (bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float) ||
        add->type  != GGML_TYPE_F32 || add->nb[0]  != sizeof(float) || !ggml_are_same_shape(mm, add)) {
        return false;
    }

    const int64_t N = mm->src[0]->ne[1];

    if (mm->op == GGML_OP_MUL_MAT) {
        if (add->op != GGML_OP_ADD || bias->ne[0] != N || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
        if (bias->ne[1] == 1 && mm->ne[1] != 1) {
            kind = FTQ_BIAS_BCAST;
            return true;
        }
        if (bias->ne[1] == mm->ne[1] &&
            (mm->ne[1] <= 1 || (bias->nb[1] >= (size_t) N * sizeof(float) && (bias->nb[1] % sizeof(float)) == 0))) {
            kind       = FTQ_BIAS_FULL;
            row_stride = mm->ne[1] > 1 ? (uint64_t) bias->nb[1] : 0;
            return true;
        }
        return false;
    }

    const int64_t n_experts = mm->src[0]->ne[2];

    if (add->op == GGML_OP_ADD_ID) {
        if (bias->ne[0] != N || bias->ne[1] != n_experts || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            bias->nb[1] < (size_t) N * sizeof(float) || (bias->nb[1] % sizeof(float)) != 0) {
            return false;
        }
        kind       = FTQ_BIAS_EXPERT;
        row_stride = (uint64_t) bias->nb[1];
        return true;
    }

    return false;
}

static bool ggml_metal_ftq_fused_epilogue(
        const ggml_metal_ftq_fused * f,
        ftq_epilogue               & ep,
        bool                         bind_buffers,
        const ftq_weight           * w_gate,
        const ftq_moe_table        * m_gate) {
    ftq_epilogue_init(&ep);

    if (f->is_situ) {
        ep.glu_op    = FTQ_GLU_SITU;
        ep.flags     = FTQ_EPI_PACKED_GATE_UP |
                       (f->packed_swapped ? FTQ_EPI_PACKED_SWAPPED : 0u) |
                       FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = f->situ_beta;
        ep.glu_limit = f->situ_lb;
    } else if (f->dst->op == GGML_OP_GLU) {
        ep.glu_op = ggml_metal_ftq_glu_op(f->dst);
        if (ep.glu_op == FTQ_GLU_NONE) {
            return false;
        }

        const bool op_swapped = ggml_get_op_params_i32(f->dst, 1) != 0;
        if (f->ext_up) {
            const ggml_tensor * ext = f->up_bias;
            const int64_t       N   = f->up->src[0]->ne[1];
            const int64_t       M   = f->up->ne[1];
            if (f->up->op != GGML_OP_MUL_MAT || f->gate != nullptr || ext == nullptr || op_swapped ||
                ext->type != GGML_TYPE_F32 || ext->nb[0] != sizeof(float) ||
                ext->ne[0] != N || ext->ne[1] != M || ext->ne[2] != 1 || ext->ne[3] != 1 ||
                (M > 1 && (ext->nb[1] < (size_t) N * sizeof(float) || (ext->nb[1] % sizeof(float)) != 0))) {
                return false;
            }
            ep.flags                        = FTQ_EPI_EXT_UP;
            ep.bias_kind                    = FTQ_BIAS_NONE;
            ep.gate_bias_kind               = FTQ_BIAS_NONE;
            ep.bias                         = ftq_buf_null();
            ep.gate_bias                    = ftq_buf_null();
            ep.external_up_row_stride_bytes = M > 1 ? (uint64_t) ext->nb[1] : 0u;
            if (bind_buffers) {
                ep.external_up = ggml_metal_ftq_buf_mtl(ggml_metal_ftq_buffer_id(ext));
            }
            if (ep.glu_op == FTQ_GLU_SWIGLU_OAI) {
                ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_alpha = ggml_get_op_params_f32(f->dst, 2);
                ep.glu_limit = ggml_get_op_params_f32(f->dst, 3);
            } else if (ep.glu_op == FTQ_GLU_SWIGLU_CLAMP) {
                ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_limit = ggml_get_op_params_f32(f->dst, 3);
            }
            return true;
        }
        if (f->gate == nullptr) {
            const bool swapped = op_swapped != f->packed_swapped;
            ep.flags = FTQ_EPI_PACKED_GATE_UP | (swapped ? FTQ_EPI_PACKED_SWAPPED : 0u);
        } else if (op_swapped) {
            return false;
        } else if (bind_buffers) {
            if (f->up->op == GGML_OP_MUL_MAT) {
                ep.w_gate = w_gate;
            } else {
                ep.gate_proj = ftq_proj(m_gate, 0u);
            }
        }

        if (ep.glu_op == FTQ_GLU_SWIGLU_OAI) {
            ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
            ep.glu_alpha = ggml_get_op_params_f32(f->dst, 2);
            ep.glu_limit = ggml_get_op_params_f32(f->dst, 3);
        } else if (ep.glu_op == FTQ_GLU_SWIGLU_CLAMP) {
            ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
            ep.glu_limit = ggml_get_op_params_f32(f->dst, 3);
        }
    }

    if (!ggml_metal_ftq_fused_bias(f->up, f->up_add, f->up_bias, ep.bias_kind, ep.bias_row_stride_bytes, ep.bias_token_stride_bytes)) {
        return false;
    }
    if (bind_buffers && ep.bias_kind != FTQ_BIAS_NONE) {
        ep.bias = ggml_metal_ftq_buf_mtl(ggml_metal_ftq_buffer_id(f->up_bias));
    }

    if (f->gate != nullptr) {
        if (!ggml_metal_ftq_fused_bias(f->gate, f->gate_add, f->gate_bias, ep.gate_bias_kind, ep.gate_bias_row_stride_bytes, ep.gate_bias_token_stride_bytes)) {
            return false;
        }
        if (bind_buffers && ep.gate_bias_kind != FTQ_BIAS_NONE) {
            ep.gate_bias = ggml_metal_ftq_buf_mtl(ggml_metal_ftq_buffer_id(f->gate_bias));
        }
    }

    return true;
}

static size_t ggml_metal_ftq_tensor_span_bytes(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    if (t->type == GGML_TYPE_FTQ) {
        return ggml_nbytes(t);
    }
    size_t span = ggml_nbytes(t);
    if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
        size_t s = ggml_blck_size(t->type) > 1
            ? ggml_row_size(t->type, t->ne[0])
            : (size_t) t->ne[0] * t->nb[0];
        s += (size_t) (t->ne[1] - 1) * t->nb[1];
        s += (size_t) (t->ne[2] - 1) * t->nb[2];
        s += (size_t) (t->ne[3] - 1) * t->nb[3];
        span = std::max(span, s);
    }
    return span;
}

static bool ggml_metal_ftq_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const ggml_metal_buffer_id bid_a = ggml_metal_ftq_buffer_id(a);
    const ggml_metal_buffer_id bid_b = ggml_metal_ftq_buffer_id(b);
    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }
    const size_t span_a = ggml_metal_ftq_tensor_span_bytes(a);
    const size_t span_b = ggml_metal_ftq_tensor_span_bytes(b);
    return bid_a.offs <= bid_b.offs
        ? (bid_b.offs - bid_a.offs < span_a)
        : (bid_a.offs - bid_b.offs < span_b);
}

bool ggml_metal_ftq_fused_supported(const struct ggml_metal_ftq_fused * f, bool full) {
    const ggml_tensor * up   = f->up;
    const ggml_tensor * gate = f->gate;

    if (!ggml_metal_ftq_fused_mm_ok(up, full) ||
        (gate != nullptr && !ggml_metal_ftq_fused_mm_ok(gate, full)) ||
        (f->pre_mm != nullptr && (f->pre_mm->op != GGML_OP_MUL_MAT || !ggml_metal_ftq_fused_mm_ok(f->pre_mm, full)))) {
        return false;
    }

    const bool packed = (f->dst->op == GGML_OP_GLU || f->is_situ) && gate == nullptr && !f->ext_up;

    int64_t out_rows = up->src[0]->ne[1];
    if (packed) {
        if (out_rows < 2 || (out_rows % 2) != 0 || !ggml_is_contiguous_1(up)) {
            return false;
        }
        out_rows /= 2;
    }

    if (gate != nullptr) {
        if (up->src[0]->ne[0] != gate->src[0]->ne[0] || up->src[0]->ne[1] != gate->src[0]->ne[1] ||
            up->src[0]->ne[2] != gate->src[0]->ne[2] || up->src[1] != gate->src[1] || up->src[2] != gate->src[2] ||
            (ggml_prec_get_src(up, 1) == GGML_PREC_F16) != (ggml_prec_get_src(gate, 1) == GGML_PREC_F16)) {
            return false;
        }
    }

    ftq_epilogue ep{};
    if (!ggml_metal_ftq_fused_dst_ok(up, f->dst, out_rows) ||
        !ggml_metal_ftq_fused_epilogue(f, ep, false, nullptr, nullptr)) {
        return false;
    }

    if (!full) {
        return true;
    }

    const auto aligned = [](const ggml_tensor * t, size_t align) {
        if (t == nullptr) {
            return true;
        }
        const ggml_metal_buffer_id bid = ggml_metal_ftq_buffer_id(t);
        return bid.metal != nullptr && (bid.offs % align) == 0;
    };

    const bool is_moe = up->op == GGML_OP_MUL_MAT_ID;

    if (!aligned(up->src[0], is_moe ? 8 : 1) || !aligned(gate ? gate->src[0] : nullptr, is_moe ? 8 : 1) ||
        !aligned(up->src[1], 4) || !aligned(up->src[2], 4) ||
        !aligned(f->up_bias, 4) || !aligned(f->gate_bias, 4) || !aligned(f->dst, 4) ||
        (f->pre_mm != nullptr &&
         (!aligned(f->pre_mm->src[0], 1) || !aligned(f->pre_mm->src[1], 4) || !aligned(f->pre_mm, 4)))) {
        return false;
    }

    if (ggml_metal_ftq_overlap(f->dst, up->src[0]) ||
        ggml_metal_ftq_overlap(f->dst, gate ? gate->src[0] : nullptr) ||
        ggml_metal_ftq_overlap(f->dst, up->src[1]) ||
        ggml_metal_ftq_overlap(f->dst, up->src[2]) ||
        ggml_metal_ftq_overlap(f->dst, f->gate_bias) ||
        (f->pre_mm != nullptr &&
         (ggml_metal_ftq_overlap(f->dst, f->pre_mm->src[0]) ||
          ggml_metal_ftq_overlap(f->dst, f->pre_mm->src[1]) ||
          ggml_metal_ftq_overlap(f->pre_mm, f->pre_mm->src[0]) ||
          ggml_metal_ftq_overlap(f->pre_mm, f->pre_mm->src[1]) ||
          ggml_metal_ftq_overlap(f->pre_mm, up->src[0]) ||
          ggml_metal_ftq_overlap(f->pre_mm, up->src[1]) ||
          ggml_metal_ftq_overlap(f->pre_mm, f->dst)))) {
        return false;
    }

    if (f->up_bias != nullptr && ggml_metal_ftq_overlap(f->dst, f->up_bias)) {
        const ggml_metal_buffer_id bid_b   = ggml_metal_ftq_buffer_id(f->up_bias);
        const ggml_metal_buffer_id bid_dst = ggml_metal_ftq_buffer_id(f->dst);
        const bool exact_inplace_residual =
            ((ep.glu_op == FTQ_GLU_NONE && ep.bias_kind == FTQ_BIAS_FULL) || f->ext_up) &&
            bid_b.metal == bid_dst.metal &&
            bid_b.offs  == bid_dst.offs  &&
            ggml_are_same_shape(f->up_bias, f->dst) &&
            ggml_are_same_stride(f->up_bias, f->dst);
        if (!exact_inplace_residual) {
            return false;
        }
    }

    return true;
}

void ggml_metal_ftq_encode_fused(
        ggml_metal_device_t                 dev,
        ggml_metal_cmd_buf_t                cmd_buf,
        ggml_metal_encoder_t                enc,
        bool                                is_concurrent,
        const struct ggml_metal_ftq_fused * f) {
    GGML_ASSERT(enc != nullptr);

    const ggml_tensor * up   = f->up;
    const ggml_tensor * gate = f->gate;
    const ggml_tensor * dst  = f->dst;
    const ggml_tensor * w    = up->src[0];
    const ggml_tensor * src1 = up->src[1];

    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];

    const ggml_metal_buffer_id bid_w      = ggml_metal_ftq_buffer_id(w);
    const ggml_metal_buffer_id bid_w_gate = ggml_metal_ftq_buffer_id(gate ? gate->src[0] : nullptr);
    const ggml_metal_buffer_id bid_x      = ggml_metal_ftq_buffer_id(src1);
    const ggml_metal_buffer_id bid_ids    = ggml_metal_ftq_buffer_id(up->src[2]);
    const ggml_metal_buffer_id bid_dst    = ggml_metal_ftq_buffer_id(dst);

    void * raw_enc = ggml_metal_encoder_raw(enc);
    const ftq_cmd cmd_mtl = ftq_cmd_metal(
        cmd_buf,
        raw_enc,
        ftq_buf_null(),
        is_concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);

    ggml_metal_ftq_state * st = ggml_metal_ftq_get_state(dev);

    @autoreleasepool {
        if (cmd_buf != nullptr) {
            id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>) cmd_buf;
            GGML_ASSERT(cmd.retainedReferences);
        }

        std::unique_lock<std::mutex> lock(st->mtx);
        ggml_metal_ftq_ensure_init(st);

        ggml_metal_ftq_entry     held_t_up, held_t_gate, held_t_pre;
        ggml_metal_ftq_moe_entry held_m_up, held_m_gate;

        if (up->op == GGML_OP_MUL_MAT) {
            held_t_up = ggml_metal_ftq_get_tensor(st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_w.metal, bid_w.offs, w->nb[2], K, N, true);
            if (gate != nullptr) {
                held_t_gate = ggml_metal_ftq_get_tensor(st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_w_gate.metal, bid_w_gate.offs, gate->src[0]->nb[2], K, N, true);
            }
            if (f->pre_mm != nullptr) {
                const ggml_tensor * pw = f->pre_mm->src[0];
                const ggml_metal_buffer_id bid_pw = ggml_metal_ftq_buffer_id(pw);
                held_t_pre = ggml_metal_ftq_get_tensor(
                    st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_pw.metal, bid_pw.offs, pw->nb[2], pw->ne[0], pw->ne[1], true);
            }
            lock.unlock();

            id<MTLComputeCommandEncoder> mtl_enc = (__bridge id<MTLComputeCommandEncoder>) raw_enc;

            if (f->pre_mm != nullptr) {
                const ggml_tensor * pre      = f->pre_mm;
                const ggml_tensor * pre_src1 = pre->src[1];
                const ggml_metal_buffer_id bid_px   = ggml_metal_ftq_buffer_id(pre_src1);
                const ggml_metal_buffer_id bid_pdst = ggml_metal_ftq_buffer_id(pre);
                const bool allow_w8a8_pre =
                    (pre_src1->ne[1] >= 16) &&
                    (held_t_pre.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u;

                ftq_linear_op pre_op;
                ftq_linear_op_init(&pre_op);
                pre_op.batch              = (uint32_t) pre_src1->ne[1];
                pre_op.x_dtype            = FTQ_DTYPE_F32;
                pre_op.y_dtype            = FTQ_DTYPE_F32;
                pre_op.prec_flags         = ggml_metal_ftq_prec_flags(pre, allow_w8a8_pre);
                pre_op.x                  = ggml_metal_ftq_buf_mtl(bid_px);
                pre_op.y                  = ggml_metal_ftq_buf_mtl(bid_pdst);
                pre_op.x_row_stride_bytes = pre_src1->ne[1] > 1 ? (uint64_t) pre_src1->nb[1] : 0u;
                pre_op.y_row_stride_bytes = pre_src1->ne[1] > 1 ? (uint64_t) pre->nb[1] : 0u;

                ggml_metal_ftq_check(
                    ftq_linear(st->ctx, &cmd_mtl, held_t_pre.weight.get(), &pre_op),
                    "ftq_linear");
                if (is_concurrent && mtl_enc != nil) {
                    id<MTLBuffer> buf_pre = (__bridge id<MTLBuffer>) bid_pdst.metal;
                    [mtl_enc memoryBarrierWithResources:&buf_pre count:1];
                }
            }

            ftq_epilogue ep{};
            GGML_ASSERT(ggml_metal_ftq_fused_epilogue(f, ep, true, held_t_gate.weight.get(), nullptr));

            const bool allow_w8a8 =
                (src1->ne[1] >= 16) &&
                (held_t_up.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u &&
                (!held_t_gate.weight || (held_t_gate.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u);

            ftq_linear_op lop;
            ftq_linear_op_init(&lop);
            lop.batch              = (uint32_t) src1->ne[1];
            lop.x_dtype            = FTQ_DTYPE_F32;
            lop.y_dtype            = FTQ_DTYPE_F32;
            lop.prec_flags         = ggml_metal_ftq_prec_flags(up, allow_w8a8);
            lop.x                  = ggml_metal_ftq_buf_mtl(bid_x);
            lop.y                  = ggml_metal_ftq_buf_mtl(bid_dst);
            lop.x_row_stride_bytes = src1->ne[1] > 1 ? (uint64_t) src1->nb[1] : 0u;
            lop.y_row_stride_bytes = src1->ne[1] > 1 ? (uint64_t) dst->nb[1] : 0u;
            lop.epilogue           = &ep;

            ggml_metal_ftq_check(
                ftq_linear(st->ctx, &cmd_mtl, held_t_up.weight.get(), &lop),
                "ftq_linear");
        } else {
            const ggml_tensor * ids = up->src[2];

            const uint32_t n_experts = (uint32_t) w->ne[2];

            held_m_up = ggml_metal_ftq_get_moe_table(
                st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_w.metal, bid_w.offs, w->nb[2], n_experts, K, N, true);
            if (gate != nullptr) {
                held_m_gate = ggml_metal_ftq_get_moe_table(
                    st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_w_gate.metal, bid_w_gate.offs, gate->src[0]->nb[2], n_experts, K, N, true);
            }
            lock.unlock();

            ftq_epilogue ep{};
            GGML_ASSERT(ggml_metal_ftq_fused_epilogue(f, ep, true, nullptr, held_m_gate.table.get()));

            const bool allow_w8a8 =
                ((uint64_t) src1->ne[2] * (uint64_t) ids->ne[0] >= 16u) &&
                (held_m_up.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u &&
                (!held_m_gate.table || (held_m_gate.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u);

            ftq_moe_routed_op mop;
            ftq_moe_routed_op_init(&mop);
            mop.n_tokens               = (uint32_t) src1->ne[2];
            mop.top_k                  = (uint32_t) ids->ne[0];
            mop.n_x_slots              = (uint32_t) src1->ne[1];
            mop.n_logical_experts      = 0u;
            mop.x_dtype                = FTQ_DTYPE_F32;
            mop.y_dtype                = FTQ_DTYPE_F32;
            mop.prec_flags             = ggml_metal_ftq_prec_flags(up, allow_w8a8);
            mop.output_mode            = FTQ_MOE_OUT_SLOTS;
            mop.ids                    = ggml_metal_ftq_buf_mtl(bid_ids);
            mop.x                      = ggml_metal_ftq_buf_mtl(bid_x);
            mop.y                      = ggml_metal_ftq_buf_mtl(bid_dst);
            mop.ids_slot_stride_bytes  = (uint64_t) ids->nb[0];
            mop.ids_token_stride_bytes = (uint64_t) ids->nb[1];
            mop.x_slot_stride_bytes    = (uint64_t) src1->nb[1];
            mop.x_token_stride_bytes   = (uint64_t) src1->nb[2];
            mop.y_slot_stride_bytes    = (uint64_t) dst->nb[1];
            mop.y_token_stride_bytes   = (uint64_t) dst->nb[2];
            mop.epilogue               = &ep;

            ggml_metal_ftq_check(
                ftq_moe_routed(st->ctx, &cmd_mtl, ftq_proj(held_m_up.table.get(), 0u), &mop),
                "ftq_moe_routed");
        }
    }
}

bool ggml_metal_ftq_moe_reduce_supported(
        const struct ggml_tensor * mm,
        const struct ggml_tensor * probs,
        const struct ggml_tensor * res,
        const struct ggml_tensor * dst) {
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT_ID || probs == nullptr || dst == nullptr) {
        return false;
    }
    if (!ggml_metal_ftq_fused_mm_ok(mm, true)) {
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
    if (dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != N || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        dst->nb[0] != sizeof(float) ||
        (n_tokens > 1 && (dst->nb[1] < (size_t) N * sizeof(float) || (dst->nb[1] % sizeof(float)) != 0))) {
        return false;
    }
    if (res != nullptr) {
        if (res->type != GGML_TYPE_F32 ||
            res->ne[0] != N || res->ne[1] != n_tokens || res->ne[2] != 1 || res->ne[3] != 1 ||
            res->nb[0] != sizeof(float) ||
            (n_tokens > 1 && (res->nb[1] < (size_t) N * sizeof(float) || (res->nb[1] % sizeof(float)) != 0))) {
            return false;
        }
    }

    const auto aligned4 = [](const ggml_tensor * t) {
        if (t == nullptr) {
            return true;
        }
        const ggml_metal_buffer_id bid = ggml_metal_ftq_buffer_id(t);
        return bid.metal != nullptr && (bid.offs & 3u) == 0u;
    };
    const ggml_metal_buffer_id bid_w = ggml_metal_ftq_buffer_id(mm->src[0]);
    if (bid_w.metal == nullptr || (bid_w.offs & 7u) != 0u ||
        !aligned4(mm->src[1]) || !aligned4(mm->src[2]) || !aligned4(probs) || !aligned4(res) || !aligned4(dst)) {
        return false;
    }

    if (ggml_metal_ftq_overlap(dst, mm->src[0]) ||
        ggml_metal_ftq_overlap(dst, mm->src[1]) ||
        ggml_metal_ftq_overlap(dst, mm->src[2]) ||
        ggml_metal_ftq_overlap(dst, probs)) {
        return false;
    }
    if (res != nullptr && ggml_metal_ftq_overlap(dst, res)) {
        const ggml_metal_buffer_id bid_res = ggml_metal_ftq_buffer_id(res);
        const ggml_metal_buffer_id bid_dst = ggml_metal_ftq_buffer_id(dst);
        if (!(bid_res.metal == bid_dst.metal && bid_res.offs == bid_dst.offs &&
              (n_tokens <= 1 || res->nb[1] == dst->nb[1]))) {
            return false;
        }
    }

    return true;
}

void ggml_metal_ftq_encode_moe_reduce(
        ggml_metal_device_t        dev,
        ggml_metal_cmd_buf_t       cmd_buf,
        ggml_metal_encoder_t       enc,
        bool                       is_concurrent,
        const struct ggml_tensor * mm,
        const struct ggml_tensor * probs,
        const struct ggml_tensor * res,
        const struct ggml_tensor * dst) {
    GGML_ASSERT(enc != nullptr);
    const ggml_tensor * w    = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];

    const int64_t K          = w->ne[0];
    const int64_t N          = w->ne[1];
    const uint32_t n_experts = (uint32_t) w->ne[2];
    const uint32_t n_tokens  = (uint32_t) src1->ne[2];
    const uint32_t top_k     = (uint32_t) ids->ne[0];
    const uint32_t n_x_slots = (uint32_t) src1->ne[1];

    const ggml_metal_buffer_id bid_w     = ggml_metal_ftq_buffer_id(w);
    const ggml_metal_buffer_id bid_x     = ggml_metal_ftq_buffer_id(src1);
    const ggml_metal_buffer_id bid_ids   = ggml_metal_ftq_buffer_id(ids);
    const ggml_metal_buffer_id bid_probs = ggml_metal_ftq_buffer_id(probs);
    const ggml_metal_buffer_id bid_res   = ggml_metal_ftq_buffer_id(res);
    const ggml_metal_buffer_id bid_dst   = ggml_metal_ftq_buffer_id(dst);

    void * raw_enc = ggml_metal_encoder_raw(enc);
    const ftq_cmd cmd_mtl = ftq_cmd_metal(
        cmd_buf,
        raw_enc,
        ftq_buf_null(),
        is_concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);

    ggml_metal_ftq_state * st = ggml_metal_ftq_get_state(dev);

    @autoreleasepool {
        id<MTLCommandBuffer>         cmd     = (__bridge id<MTLCommandBuffer>) cmd_buf;
        id<MTLComputeCommandEncoder> mtl_enc = (__bridge id<MTLComputeCommandEncoder>) raw_enc;
        GGML_ASSERT(cmd != nil && cmd.retainedReferences);

        std::unique_lock<std::mutex> lock(st->mtx);
        ggml_metal_ftq_ensure_init(st);

        ggml_metal_ftq_moe_entry held_tbl = ggml_metal_ftq_get_moe_table(
            st, lock, cmd_buf, (__bridge id<MTLBuffer>) bid_w.metal, bid_w.offs, w->nb[2], n_experts, K, N, true);
        lock.unlock();

        const bool allow_w8a8 =
            ((uint64_t) n_tokens * (uint64_t) top_k >= 16u) &&
            (held_tbl.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u;

        const uint64_t p_slot_b = (uint64_t) probs->nb[1];
        const uint64_t p_tok_b  = n_tokens > 1u ? (uint64_t) probs->nb[2] : 0ull;
        const uint64_t res_rb   = (res != nullptr && n_tokens > 1u) ? (uint64_t) res->nb[1] : 0ull;
        const uint64_t dst_rb   = n_tokens > 1u ? (uint64_t) dst->nb[1] : 0ull;

        ftq_moe_routed_op mop;
        ftq_moe_routed_op_init(&mop);
        mop.n_tokens                 = n_tokens;
        mop.top_k                    = top_k;
        mop.n_x_slots                = n_x_slots;
        mop.n_logical_experts        = 0u;
        mop.x_dtype                  = FTQ_DTYPE_F32;
        mop.y_dtype                  = FTQ_DTYPE_F32;
        mop.prec_flags               = ggml_metal_ftq_prec_flags(mm, allow_w8a8);
        mop.output_mode              = FTQ_MOE_OUT_WEIGHTED_REDUCE;
        mop.ids                      = ggml_metal_ftq_buf_mtl(bid_ids);
        mop.x                        = ggml_metal_ftq_buf_mtl(bid_x);
        mop.y                        = ggml_metal_ftq_buf_mtl(bid_dst);
        mop.probs                    = ggml_metal_ftq_buf_mtl(bid_probs);
        mop.residual                 = ggml_metal_ftq_buf_mtl(bid_res);
        mop.ids_slot_stride_bytes    = (uint64_t) ids->nb[0];
        mop.ids_token_stride_bytes   = (uint64_t) ids->nb[1];
        mop.x_slot_stride_bytes      = (uint64_t) src1->nb[1];
        mop.x_token_stride_bytes     = (uint64_t) src1->nb[2];
        mop.y_token_stride_bytes     = dst_rb;
        mop.probs_slot_stride_bytes  = p_slot_b;
        mop.probs_token_stride_bytes = p_tok_b;
        mop.residual_row_stride_bytes = res_rb;

        const ftq_status status = ftq_moe_routed(st->ctx, &cmd_mtl, ftq_proj(held_tbl.table.get(), 0u), &mop);
        if (status == FTQ_OK) {
            return;
        }
        if (status != FTQ_ERROR_UNSUPPORTED) {
            ggml_metal_ftq_check(status, "ftq_moe_routed");
        }

        // Fallback for rotated or non-uniform MoE tables: encode MoE GEMM into scratch, then weighted-reduce + residual.
        const size_t tmp_bytes = (size_t) n_tokens * (size_t) top_k * (size_t) N * sizeof(float);
        id<MTLBuffer> tmp = ggml_metal_ftq_checkout_scratch(st, cmd, tmp_bytes);

        mop.output_mode               = FTQ_MOE_OUT_SLOTS;
        mop.probs                     = ftq_buf_null();
        mop.residual                  = ftq_buf_null();
        mop.probs_slot_stride_bytes   = 0u;
        mop.probs_token_stride_bytes  = 0u;
        mop.residual_row_stride_bytes = 0u;
        mop.y                         = ftq_buf_mtl((__bridge void *) tmp, 0u, (uint64_t) tmp_bytes);
        mop.y_slot_stride_bytes       = (uint64_t) N * sizeof(float);
        mop.y_token_stride_bytes      = (uint64_t) top_k * (uint64_t) N * sizeof(float);

        ggml_metal_ftq_check(
            ftq_moe_routed(st->ctx, &cmd_mtl, ftq_proj(held_tbl.table.get(), 0u), &mop),
            "ftq_moe_routed");

        if (is_concurrent) {
            id<MTLResource> r = tmp;
            [mtl_enc memoryBarrierWithResources:&r count:1u];
        }

        struct ftq_moe_reduce_args_host {
            uint32_t rows;
            uint32_t top_k;
            uint32_t n_tokens;
            uint32_t has_res;
            uint64_t probs_slot_s;
            uint64_t probs_tok_s;
            uint64_t res_row_s;
            uint64_t y_row_s;
        } rargs = {
            (uint32_t) N,
            top_k,
            n_tokens,
            res != nullptr ? 1u : 0u,
            p_slot_b,
            p_tok_b ? p_tok_b : (uint64_t) top_k * p_slot_b,
            (res != nullptr) ? ((res_rb ? res_rb : (uint64_t) N * sizeof(float)) / sizeof(float)) : 0ull,
            (dst_rb ? dst_rb : (uint64_t) N * sizeof(float)) / sizeof(float),
        };
        [mtl_enc setComputePipelineState:st->pipeline_moe_reduce_add];
        [mtl_enc setBuffer:tmp offset:0 atIndex:0];
        [mtl_enc setBuffer:(__bridge id<MTLBuffer>) bid_probs.metal offset:bid_probs.offs atIndex:1];
        [mtl_enc setBuffer:(bid_res.metal ? (__bridge id<MTLBuffer>) bid_res.metal : (__bridge id<MTLBuffer>) bid_dst.metal)
                    offset:(bid_res.metal ? bid_res.offs : bid_dst.offs) atIndex:2];
        [mtl_enc setBuffer:(__bridge id<MTLBuffer>) bid_dst.metal offset:bid_dst.offs atIndex:3];
        [mtl_enc setBytes:&rargs length:sizeof(rargs) atIndex:4];
        const NSUInteger nth = MIN((NSUInteger) 256, st->pipeline_moe_reduce_add.maxTotalThreadsPerThreadgroup);
        [mtl_enc dispatchThreadgroups:MTLSizeMake(((NSUInteger) N + nth - 1) / nth, n_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    }
}

void ggml_metal_ftq_evict_buffer(ggml_metal_device_t dev, void * mtl_buf) {
    ggml_metal_ftq_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return;
        }
        st = it->second;
    }

    std::vector<ftq_weight_ptr>    evicted_tensors;
    std::vector<ftq_moe_table_ptr> evicted_tables;
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        for (auto it = st->tensors.begin(); it != st->tensors.end(); ) {
            if (it->first.buf == mtl_buf) {
                evicted_tensors.push_back(std::move(it->second.weight));
                it = st->tensors.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = st->moe_tables.begin(); it != st->moe_tables.end(); ) {
            if (it->first.buf == mtl_buf) {
                evicted_tables.push_back(std::move(it->second.table));
                it = st->moe_tables.erase(it);
            } else {
                ++it;
            }
        }
    }
}

bool ggml_metal_ftq_evict_range(ggml_metal_device_t dev, void * mtl_buf, size_t offs, size_t size) {
    if (mtl_buf == nullptr || size == 0) {
        return false;
    }

    ggml_metal_ftq_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return false;
        }
        st = it->second;
    }

    std::vector<ftq_weight_ptr>    evicted_tensors;
    std::vector<ftq_moe_table_ptr> evicted_tables;
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        return ggml_metal_ftq_evict_range_locked(st, mtl_buf, offs, size, &evicted_tensors, &evicted_tables);
    }
}

void ggml_metal_ftq_device_free(ggml_metal_device_t dev) {
    ggml_metal_ftq_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ftq_states_mtx);
        auto it = g_ftq_states.find(dev);
        if (it == g_ftq_states.end()) {
            return;
        }
        st = it->second;
        g_ftq_states.erase(it);
        g_ftq_states_gen.fetch_add(1, std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> lock(st->mtx);
        {
            std::lock_guard<std::mutex> wlock(st->write_mtx);
            st->pending_writes.clear();
            st->has_pending_writes.store(false, std::memory_order_release);
            st->active_cmd_seqs.clear();
        }

        if (st->scratch_pool) {
            std::lock_guard<std::mutex> pool_lock(st->scratch_pool->mtx);
            st->scratch_pool->alive = false;
            st->scratch_pool->free_bufs.clear();
        }
        st->scratch_pool.reset();

        st->tensors.clear();
        st->moe_tables.clear();

        if (st->ctx != nullptr) {
            ftq_ctx_destroy(st->ctx);
            st->ctx = nullptr;
        }
    }

    delete st;
}
