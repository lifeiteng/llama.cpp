#include "ggml-vulkan-ftq.h"
#include <unordered_set>

#ifdef GGML_USE_FTQ
#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_counters.hpp"
#endif

#include "ggml-impl.h"

#include <ftq/ftq_vulkan.h>

#if !defined(FTQ_ABI_VERSION) || FTQ_ABI_VERSION != 1u || !defined(FTQ_VULKAN_ABI_VERSION) || FTQ_VULKAN_ABI_VERSION != 1u
#error "llama.cpp requires FTQ C11 ABI (FTQ_ABI_VERSION == 1 && FTQ_VULKAN_ABI_VERSION == 1)"
#endif

#include <algorithm>
#include <array>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static bool test_host_fallback() {
#ifdef GGML_FTQ_TEST_HOST
    return std::getenv("GGML_VK_FTQ_TEST_HOST") != nullptr;
#else
    return false;
#endif
}

static void read_host_weight(vk_buffer & buf, size_t offset, void * dst, size_t size) {
    if (test_host_fallback()) {
        GGML_LOG_INFO("FTQ host weight read\n");
    }
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_DOWNLOAD, size);
#endif
    ggml_vk_buffer_read(buf, offset, dst, size);
}

static void ftq_vk_check(ftq_status st, const char * what) {
    if (st != FTQ_OK) {
        GGML_ABORT("%s failed: %s", what, ftq_strerror(st));
    }
}

static ftq_ctx * get_host_cpu_ctx() {
    static ftq_ctx * g_cpu_ctx = []() {
        ftq_cpu_cfg cfg{};
        ftq_cpu_cfg_init(&cfg);
        cfg.n_threads = 0u; // synchronous serial host fallback
        ftq_ctx * c = nullptr;
        ftq_vk_check(ftq_ctx_create_cpu(&cfg, &c), "ftq_ctx_create_cpu(host_fallback)");
        return c;
    }();
    return g_cpu_ctx;
}

static size_t hash_combine(size_t h, size_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

static bool safe_mul_size(size_t a, size_t b, size_t * out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > SIZE_MAX / b) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool safe_add_size(size_t a, size_t b, size_t * out) {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool tight_3d_span(
    size_t elem_bytes,
    int64_t n0, size_t nb0,
    int64_t n1, size_t nb1,
    int64_t n2, size_t nb2,
    size_t * out_span) {
    if (n0 <= 0 || n1 <= 0 || n2 <= 0 || elem_bytes == 0) {
        *out_span = 0;
        return true;
    }
    size_t s0 = 0, s1 = 0, s2 = 0, total = 0;
    if (!safe_mul_size(static_cast<size_t>(n0 - 1), nb0, &s0) ||
        !safe_add_size(s0, elem_bytes, &total) ||
        !safe_mul_size(static_cast<size_t>(n1 - 1), nb1, &s1) ||
        !safe_add_size(total, s1, &total) ||
        !safe_mul_size(static_cast<size_t>(n2 - 1), nb2, &s2) ||
        !safe_add_size(total, s2, &total)) {
        return false;
    }
    *out_span = total;
    return true;
}

static ftq_buf make_checked_vk_slice(const vk_buffer & buf, size_t off, size_t span) {
    GGML_ASSERT(buf != nullptr && off <= buf->size && span <= buf->size - off);
    return ftq_buf_vk(static_cast<VkBuffer>(buf->buffer), off, span);
}

static bool ranges_overlap(size_t a0, size_t a_sz, size_t b0, size_t b_sz) {
    if (a_sz == 0 || b_sz == 0) {
        return false;
    }
    const size_t a1 = (a_sz <= SIZE_MAX - a0) ? (a0 + a_sz) : SIZE_MAX;
    const size_t b1 = (b_sz <= SIZE_MAX - b0) ? (b0 + b_sz) : SIZE_MAX;
    return a1 > b0 && a0 < b1;
}

enum class FtqPrefillMode {
    Auto,
    Fused,
    Dequant,
};

static FtqPrefillMode parse_prefill_mode() {
    const char * env = std::getenv("GGML_VK_FTQ_PREFILL");
    if (!env || !*env) {
        return FtqPrefillMode::Auto;
    }
    std::string s(env);
    for (char & ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (s == "auto") {
        return FtqPrefillMode::Auto;
    }
    if (s == "fused" || s == "off") {
        return FtqPrefillMode::Fused;
    }
    if (s == "dequant" || s == "on") {
        return FtqPrefillMode::Dequant;
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("ggml_vulkan: unknown GGML_VK_FTQ_PREFILL='%s' (expected auto/fused/dequant/on/off), using auto\n", env);
    }
    return FtqPrefillMode::Auto;
}

struct SidecarHeader {
    std::array<uint8_t, 64> bytes{};
    uint64_t valid_mask = 0; // bit i == byte i populated
};

struct TensorKey {
    VkBuffer buf = VK_NULL_HANDLE;
    size_t   offs = 0;
    size_t   size = 0;

    bool operator==(const TensorKey & o) const {
        return buf == o.buf && offs == o.offs && size == o.size;
    }
};

struct TensorKeyHash {
    size_t operator()(const TensorKey & k) const {
        size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.buf));
        h = hash_combine(h, std::hash<size_t>{}(k.offs));
        h = hash_combine(h, std::hash<size_t>{}(k.size));
        return h;
    }
};

struct MoeKey {
    VkBuffer buf = VK_NULL_HANDLE;
    size_t   offs = 0;
    size_t   stride = 0;
    uint32_t n_slots = 0;

    bool operator==(const MoeKey & o) const {
        return buf == o.buf && offs == o.offs && stride == o.stride && n_slots == o.n_slots;
    }
};

struct MoeKeyHash {
    size_t operator()(const MoeKey & k) const {
        size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.buf));
        h = hash_combine(h, std::hash<size_t>{}(k.offs));
        h = hash_combine(h, std::hash<size_t>{}(k.stride));
        h = hash_combine(h, std::hash<uint32_t>{}(k.n_slots));
        return h;
    }
};

struct TensorEntry {
    std::shared_ptr<ftq_weight> handle;
    int64_t    cols = 0;
    int64_t    rows = 0;
    size_t     span = 0;
    uint32_t   caps = 0;
    ftq_format fmt{};
};

struct MoeEntry {
    std::shared_ptr<ftq_moe_table> handle;
    int64_t    cols = 0;
    int64_t    rows = 0;
    size_t     span = 0;
    uint32_t   caps = 0;
    ftq_format fmt{};
};

struct HostWeight {
    uint64_t last_use = 0;
    std::once_flag once;
    std::vector<uint8_t> blob;
    ftq_format fmt{};
    std::shared_ptr<ftq_weight> weight;
};

struct FtqVkDeviceState {
    size_t host_bytes = 0;
    uint64_t host_clock = 0;
    std::unordered_map<ggml_backend_vk_context *, std::unordered_set<VkBuffer>> pending;
    std::unordered_map<TensorKey, std::shared_ptr<HostWeight>, TensorKeyHash> host_weights;
    std::mutex mtx;
    ftq_ctx * ftq_ctx_handle = nullptr;
    std::unordered_map<TensorKey, TensorEntry, TensorKeyHash> tensors;
    std::unordered_map<MoeKey, MoeEntry, MoeKeyHash> moe_tables;
    std::unordered_map<VkBuffer, std::map<size_t, SidecarHeader>> headers;
    std::vector<std::shared_ptr<void>> retired_garbage;
};

struct FtqVkContextState {
    std::mutex mtx;
    ftq_vk_encoder * encoder = nullptr;
    vk_buffer scratch;
    vk_buffer moe_decode_buf;
    std::vector<std::shared_ptr<void>> inflight;
};

static std::mutex & states_mtx() {
    static auto * m = new std::mutex();
    return *m;
}

static std::unordered_map<const vk_device_struct *, std::unique_ptr<FtqVkDeviceState>> & dev_states() {
    static auto * m = new std::unordered_map<const vk_device_struct *, std::unique_ptr<FtqVkDeviceState>>();
    return *m;
}

static std::unordered_map<const ggml_backend_vk_context *, std::unique_ptr<FtqVkContextState>> & ctx_states() {
    static auto * m = new std::unordered_map<const ggml_backend_vk_context *, std::unique_ptr<FtqVkContextState>>();
    return *m;
}

static FtqVkDeviceState * get_device_state(const vk_device_struct * dev, bool create) {
    std::lock_guard<std::mutex> lock(states_mtx());
    auto & map = dev_states();
    auto it = map.find(dev);
    if (it != map.end()) {
        return it->second.get();
    }
    if (!create) {
        return nullptr;
    }
    auto st = std::make_unique<FtqVkDeviceState>();
    auto * raw = st.get();
    map[dev] = std::move(st);
    return raw;
}

static FtqVkContextState * get_ctx_state(const ggml_backend_vk_context * ctx, bool create) {
    std::lock_guard<std::mutex> lock(states_mtx());
    auto & map = ctx_states();
    auto it = map.find(ctx);
    if (it != map.end()) {
        return it->second.get();
    }
    if (!create) {
        return nullptr;
    }
    auto st = std::make_unique<FtqVkContextState>();
    auto * raw = st.get();
    map[ctx] = std::move(st);
    return raw;
}

// requires ds->mtx
static void ensure_ftq_ctx_locked(FtqVkDeviceState * ds, const vk_device & dev) {
    if (ds->ftq_ctx_handle != nullptr) {
        return;
    }
    GGML_ASSERT(dev != nullptr && dev->compute_queue != nullptr && dev->compute_queue->handle != nullptr);

    ftq_vulkan_external_device_desc desc{};
    ftq_vulkan_external_device_desc_init(&desc);
    desc.instance               = static_cast<VkInstance>(vk_instance.instance);
    desc.physical_device        = static_cast<VkPhysicalDevice>(dev->physical_device);
    desc.device                 = static_cast<VkDevice>(dev->device);
    desc.compute_queue          = static_cast<VkQueue>(dev->compute_queue->handle->queue);
    desc.queue_family_index     = dev->compute_queue->queue_family_index;
    desc.get_instance_proc_addr = ggml_vk_default_dispatcher().vkGetInstanceProcAddr;
    desc.get_device_proc_addr   = ggml_vk_default_dispatcher().vkGetDeviceProcAddr;

    desc.enabled_features.shader_float16         = dev->fp16 ? 1u : 0u;
    desc.enabled_features.storage_buffer_16bit   = dev->fp16 ? 1u : 0u;
    desc.enabled_features.shader_int8            = 1u;
    desc.enabled_features.storage_buffer_8bit    = 1u;
    desc.enabled_features.subgroup_shuffle       = dev->subgroup_shuffle ? 1u : 0u;
    desc.enabled_features.subgroup_arithmetic    = dev->subgroup_arithmetic ? 1u : 0u;
    desc.enabled_features.push_descriptor        = 0u; // descriptor-pool mode for borrowed VkDevice

    ftq_vk_check(ftq_ctx_create_vulkan_with_device(&desc, &ds->ftq_ctx_handle), "ftq_ctx_create_vulkan_with_device");
}

static void record_header_bytes_locked(
    FtqVkDeviceState * ds, VkBuffer buf, size_t dev_write_off,
    const ggml_tensor * tensor, size_t tensor_base_dev_off,
    const void * host_data, size_t size) {
    if (!tensor || tensor->type != GGML_TYPE_FTQ || !host_data || size == 0 || tensor->nb[2] < 64) {
        return;
    }
    if (dev_write_off < tensor_base_dev_off) {
        return;
    }
    const size_t blob_stride = static_cast<size_t>(tensor->nb[2]);
    const int64_t n_blobs = tensor->ne[2] * tensor->ne[3];
    if (n_blobs <= 0) {
        return;
    }
    auto & map = ds->headers[buf];
    const size_t write_end = dev_write_off + size;
    const uint8_t * src = static_cast<const uint8_t *>(host_data);

    // Find blob index range whose 64-byte header overlaps [dev_write_off, write_end)
    const size_t rel0 = dev_write_off - tensor_base_dev_off;
    int64_t b0 = static_cast<int64_t>(rel0 / blob_stride);
    if (b0 > 0 && (rel0 % blob_stride) >= 64) {
        ++b0;
    }
    for (int64_t b = b0; b < n_blobs; ++b) {
        const size_t hdr_off = tensor_base_dev_off + static_cast<size_t>(b) * blob_stride;
        if (hdr_off >= write_end) {
            break;
        }
        const size_t ov0 = std::max(dev_write_off, hdr_off);
        const size_t ov1 = std::min(write_end, hdr_off + 64u);
        if (ov1 <= ov0) {
            continue;
        }
        SidecarHeader & entry = map[hdr_off];
        const size_t dst_idx = ov0 - hdr_off;
        const size_t len = ov1 - ov0;
        std::memcpy(entry.bytes.data() + dst_idx, src + (ov0 - dev_write_off), len);
        for (size_t i = dst_idx; i < dst_idx + len; ++i) {
            entry.valid_mask |= (uint64_t(1) << i);
        }
    }
}

static void evict_range_locked(FtqVkDeviceState * ds, VkBuffer buf, size_t off, size_t size) {
    if (size == 0 || buf == VK_NULL_HANDLE) {
        return;
    }
    for (auto it = ds->host_weights.begin(); it != ds->host_weights.end(); ) {
        if (it->first.buf == buf && ranges_overlap(it->first.offs, it->first.size, off, size)) {
            ds->host_bytes -= it->first.size;
            it = ds->host_weights.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = ds->tensors.begin(); it != ds->tensors.end(); ) {
        if (it->first.buf == buf && ranges_overlap(it->first.offs, it->second.span, off, size)) {
            ds->retired_garbage.push_back(it->second.handle);
            it = ds->tensors.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = ds->moe_tables.begin(); it != ds->moe_tables.end(); ) {
        if (it->first.buf == buf && ranges_overlap(it->first.offs, it->second.span, off, size)) {
            ds->retired_garbage.push_back(it->second.handle);
            it = ds->moe_tables.erase(it);
        } else {
            ++it;
        }
    }
    auto hit = ds->headers.find(buf);
    if (hit != ds->headers.end()) {
        auto & hmap = hit->second;
        for (auto it = hmap.begin(); it != hmap.end(); ) {
            if (ranges_overlap(it->first, 64u, off, size)) {
                it = hmap.erase(it);
            } else {
                ++it;
            }
        }
        if (hmap.empty()) {
            ds->headers.erase(hit);
        }
    }
}

static bool resolve_tensor_buf(
    const ggml_backend_vk_context * ctx,
    const ggml_tensor * t,
    vk_buffer & out_buf,
    size_t & out_off) {
    out_buf = nullptr;
    out_off = 0;
    if (!t) {
        return false;
    }
    if (ctx->device->uma && t->data != nullptr) {
        ggml_vk_host_get(ctx->device, t->data, out_buf, out_off);
        if (out_buf != nullptr) {
            return true;
        }
    }
    ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
    if (!b || !ggml_backend_buffer_is_vk(b)) {
        return false;
    }
    auto * bctx = static_cast<ggml_backend_vk_buffer_context *>(b->context);
    out_buf = bctx->dev_buffer;
    out_off = vk_tensor_offset(t) + t->view_offs;
    return out_buf != nullptr;
}

static bool cacheable_weight(const ggml_tensor * src0) {
    const ggml_tensor * w = src0->view_src ? src0->view_src : src0;
    // CPU writes to UMA host buffers bypass the Vulkan invalidation hooks.
    return w->buffer && ggml_backend_buffer_is_vk(w->buffer) &&
           ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static void sync_ctx_for_host_read(ggml_backend_vk_context * ctx, vk_context * subctx) {
    if (!ctx) {
        return;
    }
    if (ctx->active_capture_graph != nullptr) {
        ctx->active_capture_graph->disabled = true;
    }
    const bool has_pending =
        !ctx->compute_ctx.expired() ||
        !ctx->transfer_ctx.expired() ||
        ctx->submit_pending ||
        ctx->almost_ready_fence_pending ||
        (ctx->device->async_use_transfer_queue &&
         ctx->transfer_semaphore_last_submitted < ctx->transfer_semaphore.value);
    if (!has_pending) {
        return;
    }
    if (subctx != nullptr && *subctx != nullptr && !ctx->compute_ctx.expired()) {
        for (auto & mset : (*subctx)->memsets) {
            std::memset(mset.dst, mset.val, mset.n);
        }
        (*subctx)->memsets.clear();
        ggml_vk_synchronize(ctx);
        (*subctx)->in_memcpys.clear();
        (*subctx)->out_memcpys.clear();
        GGML_ASSERT(ctx->compute_ctx.expired());
        ggml_vk_ctx_begin(ctx->device, *subctx);
        ctx->compute_ctx = *subctx;
    } else {
        ggml_vk_synchronize(ctx);
    }
    ctx->unsynced_nodes_written.clear();
    ctx->unsynced_nodes_read.clear();
    ctx->prealloc_x_need_sync = false;
    ctx->prealloc_y_need_sync = false;
    ctx->prealloc_split_k_need_sync = false;
}

static void read_hdr64(
    ggml_backend_vk_context * ctx,
    vk_context * subctx,
    FtqVkDeviceState * ds,
    const vk_buffer & dev_buf,
    size_t hdr_off,
    uint8_t out_hdr[64]) {
    const VkBuffer vk_buf = static_cast<VkBuffer>(dev_buf->buffer);
    {
        std::lock_guard<std::mutex> lock(ds->mtx);
        auto it = ds->headers.find(vk_buf);
        if (it != ds->headers.end()) {
            auto hit = it->second.find(hdr_off);
            if (hit != it->second.end() && hit->second.valid_mask == UINT64_MAX) {
                std::memcpy(out_hdr, hit->second.bytes.data(), 64u);
                return;
            }
        }
    }
    sync_ctx_for_host_read(ctx, subctx);
    {
        vk_buffer mutable_buf = dev_buf;
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_DOWNLOAD, 64);
#endif
        ggml_vk_buffer_read(mutable_buf, hdr_off, out_hdr, 64u);
    }
    {
        std::lock_guard<std::mutex> lock(ds->mtx);
        SidecarHeader & entry = ds->headers[vk_buf][hdr_off];
        std::memcpy(entry.bytes.data(), out_hdr, 64u);
        entry.valid_mask = UINT64_MAX;
    }
}

static bool try_peek_cached_ftq_format(
    const vk_device & device,
    const ggml_tensor * src0,
    int64_t i02,
    int64_t i03,
    ftq_format * out_fmt) {
    if (!device || !src0 || src0->type != GGML_TYPE_FTQ || !out_fmt) {
        return false;
    }
    ggml_backend_buffer_t b = src0->view_src ? src0->view_src->buffer : src0->buffer;
    if (!b || !ggml_backend_buffer_is_vk(b)) {
        return false;
    }
    auto * bctx = static_cast<ggml_backend_vk_buffer_context *>(b->context);
    const vk_buffer & dev_buf = bctx->dev_buffer;
    if (!dev_buf) {
        return false;
    }
    FtqVkDeviceState * ds = get_device_state(device.get(), false);
    if (!ds) {
        return false;
    }
    const size_t slice_off0 = vk_tensor_offset(src0) + src0->view_offs +
                              static_cast<size_t>(i02) * src0->nb[2] +
                              static_cast<size_t>(i03) * src0->nb[3];
    const VkBuffer vk_buf = static_cast<VkBuffer>(dev_buf->buffer);
    std::array<uint8_t, 64> hdr{};
    {
        std::lock_guard<std::mutex> lock(ds->mtx);
        auto it = ds->headers.find(vk_buf);
        if (it == ds->headers.end()) {
            return false;
        }
        auto hit = it->second.find(slice_off0);
        if (hit == it->second.end() || hit->second.valid_mask != UINT64_MAX) {
            return false;
        }
        hdr = hit->second.bytes;
    }
    ftq_blob_layout lay{};
    if (ftq_blob_parse_header_bounded(hdr.data(), static_cast<uint64_t>(src0->nb[2]), &lay) != FTQ_OK) {
        return false;
    }
    *out_fmt = lay.fmt;
    return true;
}

static ftq_blob_layout parse_and_validate_hdr64(
    const uint8_t hdr64[64],
    size_t max_bytes,
    int64_t expected_cols,
    int64_t expected_rows,
    const char * ctx_label,
    uint32_t slot_idx) {
    ftq_blob_layout lay{};
    ftq_vk_check(
        ftq_blob_parse_header_bounded(hdr64, static_cast<uint64_t>(max_bytes), &lay),
        "ftq_blob_parse_header_bounded");
    if (static_cast<int64_t>(lay.fmt.cols) != expected_cols ||
        static_cast<int64_t>(lay.fmt.rows) != expected_rows) {
        GGML_ABORT(
            "%s shape mismatch (slot=%" PRIu32 "): blob=(%" PRIu32 ", %" PRIu32 "), expected=(%" PRId64 ", %" PRId64 ")",
            ctx_label, slot_idx, lay.fmt.cols, lay.fmt.rows, expected_cols, expected_rows);
    }
    return lay;
}

// Never hold the device lock across a synchronous transfer. Eviction removes
// the slot immediately, while active calls keep both the weight and its backing.
static std::shared_ptr<HostWeight> get_host_weight(
        FtqVkDeviceState * ds, vk_buffer & buf, size_t off, size_t bytes,
        int64_t cols, int64_t rows, bool cache) {
    GGML_ASSERT(off <= buf->size && bytes <= buf->size - off);
    std::shared_ptr<HostWeight> host;
    size_t budget = 512u << 20;
#ifdef GGML_FTQ_TEST_HOST
    const char * mode = std::getenv("GGML_VK_FTQ_TEST_HOST");
    if (mode && std::strcmp(mode, "tiny") == 0) {
        budget = bytes;
    }
#endif
    if (cache && bytes <= budget) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        const TensorKey key{static_cast<VkBuffer>(buf->buffer), off, bytes};
        const bool pending = std::any_of(ds->pending.begin(), ds->pending.end(),
                [&](const auto & item) { return item.second.count(key.buf) != 0; });
        if (!pending) {
            auto & slot = ds->host_weights[key];
            if (!slot) {
                slot = std::make_shared<HostWeight>();
                ds->host_bytes += bytes;
            }
            host = slot;
            host->last_use = ++ds->host_clock;
            while (ds->host_bytes > budget) {
                auto victim = std::min_element(ds->host_weights.begin(), ds->host_weights.end(),
                        [](const auto & a, const auto & b) { return a.second->last_use < b.second->last_use; });
                ds->host_bytes -= victim->first.size;
#ifdef FTQ_TEST_COUNTERS
                ftq_test_add(FTQ_TEST_EVICT, 1);
#endif
                ds->host_weights.erase(victim);
            }
        }
    }
    if (!host) {
        host = std::make_shared<HostWeight>();
    }
    std::call_once(host->once, [&] {
        host->blob.resize(bytes);
        auto * base = host->blob.data();
        read_host_weight(buf, off, base, bytes);
        const auto lay = parse_and_validate_hdr64(base, bytes, cols, rows, "FTQ host fallback", 0);
        host->fmt = lay.fmt;
        auto section = [&](uint64_t offset, uint64_t size) {
            return size ? ftq_buf_ptr(base + offset, size) : ftq_buf_null();
        };
        ftq_sections parts;
        ftq_sections_init(&parts);
        parts.payload    = section(lay.payload_offset, lay.payload_bytes);
        parts.scales     = section(lay.scales_offset, lay.scales_bytes);
        parts.lut        = section(lay.lut_offset, lay.lut_bytes);
        parts.signs_in   = section(lay.signs_in_offset, lay.signs_in_bytes);
        parts.signs_out  = section(lay.signs_out_offset, lay.signs_out_bytes);
        parts.row_meta   = section(lay.row_meta_offset, lay.row_meta_bytes);

        ftq_weight_bind_desc desc;
        ftq_weight_bind_desc_init(&desc);
        desc.flags = FTQ_BIND_FROM_SECTIONS;
        desc.fmt = &host->fmt;
        desc.sections = &parts;
        ftq_weight * raw = nullptr;
        ftq_vk_check(ftq_weight_bind(get_host_cpu_ctx(), &desc, &raw), "ftq_weight_bind(host)");
        host->weight.reset(raw, ftq_weight_destroy);
    });
    GGML_ASSERT(host->fmt.cols == cols && host->fmt.rows == rows);
    return host;
}

static std::shared_ptr<ftq_weight> get_ftq_weight(
    ggml_backend_vk_context * ctx,
    vk_context * subctx,
    FtqVkContextState * cs,
    const vk_buffer & blob_vk_buf,
    size_t blob_off,
    size_t blob_bytes,
    int64_t expected_cols,
    int64_t expected_rows,
    bool cache,
    ftq_format * out_fmt = nullptr,
    uint32_t * out_caps = nullptr) {
    GGML_ASSERT(blob_bytes >= 64u);
    GGML_ASSERT(blob_vk_buf != nullptr && blob_off <= blob_vk_buf->size && blob_bytes <= blob_vk_buf->size - blob_off);
    FtqVkDeviceState * ds = get_device_state(ctx->device.get(), true);
    const VkBuffer vk_buf = static_cast<VkBuffer>(blob_vk_buf->buffer);
    const TensorKey key{vk_buf, blob_off, blob_bytes};

    if (cache) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        ensure_ftq_ctx_locked(ds, ctx->device);
        auto it = ds->tensors.find(key);
        if (it != ds->tensors.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            if (out_fmt) {
                *out_fmt = it->second.fmt;
            }
            if (out_caps) {
                *out_caps = it->second.caps;
            }
            std::lock_guard<std::mutex> clock(cs->mtx);
            cs->inflight.push_back(it->second.handle);
            return it->second.handle;
        }
    }

    uint8_t hdr64[64];
    read_hdr64(ctx, subctx, ds, blob_vk_buf, blob_off, hdr64);
    const ftq_blob_layout lay = parse_and_validate_hdr64(
        hdr64, blob_bytes, expected_cols, expected_rows, "FTQ blob", 0u);

    std::lock_guard<std::mutex> lock(ds->mtx);
    ensure_ftq_ctx_locked(ds, ctx->device);
    if (cache) {
        auto it = ds->tensors.find(key);
        if (it != ds->tensors.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            if (out_fmt) {
                *out_fmt = it->second.fmt;
            }
            if (out_caps) {
                *out_caps = it->second.caps;
            }
            std::lock_guard<std::mutex> clock(cs->mtx);
            cs->inflight.push_back(it->second.handle);
            return it->second.handle;
        }
    }

    ftq_weight_bind_desc bdesc{};
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags = FTQ_BIND_DEFAULT;
    bdesc.blob = ftq_buf_vk(vk_buf, blob_off, blob_bytes);
    bdesc.host_hdr64 = hdr64;

    ftq_weight * raw = nullptr;
    ftq_vk_check(ftq_weight_bind(ds->ftq_ctx_handle, &bdesc, &raw), "ftq_weight_bind");

    ftq_weight_info winfo{};
    ftq_weight_info_init(&winfo);
    ftq_vk_check(ftq_weight_get_info(raw, &winfo), "ftq_weight_get_info");

    std::shared_ptr<ftq_weight> handle(raw, ftq_weight_destroy);
    if (cache) {
        ds->tensors[key] = TensorEntry{handle, expected_cols, expected_rows, blob_bytes, winfo.caps, lay.fmt};
    }
    if (out_fmt) {
        *out_fmt = lay.fmt;
    }
    if (out_caps) {
        *out_caps = winfo.caps;
    }
    {
        std::lock_guard<std::mutex> clock(cs->mtx);
        cs->inflight.push_back(handle);
    }
    return handle;
}

static std::shared_ptr<ftq_moe_table> get_ftq_moe_table(
    ggml_backend_vk_context * ctx,
    vk_context * subctx,
    FtqVkContextState * cs,
    const vk_buffer & blob_vk_buf,
    size_t blob_off,
    size_t blob_stride,
    uint32_t n_slots,
    int64_t expected_cols,
    int64_t expected_rows,
    bool cache,
    uint32_t * out_caps = nullptr) {
    GGML_ASSERT(n_slots > 0 && blob_stride >= 64u);
    size_t total_span = 0;
    GGML_ASSERT(safe_mul_size(static_cast<size_t>(n_slots), blob_stride, &total_span));
    GGML_ASSERT(blob_vk_buf != nullptr && blob_off <= blob_vk_buf->size && total_span <= blob_vk_buf->size - blob_off);
    FtqVkDeviceState * ds = get_device_state(ctx->device.get(), true);
    const VkBuffer vk_buf = static_cast<VkBuffer>(blob_vk_buf->buffer);
    const MoeKey key{vk_buf, blob_off, blob_stride, n_slots};

    if (cache) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        ensure_ftq_ctx_locked(ds, ctx->device);
        auto it = ds->moe_tables.find(key);
        if (it != ds->moe_tables.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            if (out_caps) {
                *out_caps = it->second.caps;
            }
            std::lock_guard<std::mutex> clock(cs->mtx);
            cs->inflight.push_back(it->second.handle);
            return it->second.handle;
        }
    }

    std::vector<uint8_t> headers(static_cast<size_t>(n_slots) * 64u);
    ftq_format first_fmt{};
    for (uint32_t e = 0; e < n_slots; ++e) {
        uint8_t * hp = headers.data() + static_cast<size_t>(e) * 64u;
        read_hdr64(ctx, subctx, ds, blob_vk_buf, blob_off + static_cast<size_t>(e) * blob_stride, hp);
        const ftq_blob_layout lay = parse_and_validate_hdr64(
            hp, blob_stride, expected_cols, expected_rows, "FTQ MoE blob", e);
        if (e == 0u) {
            first_fmt = lay.fmt;
        }
    }

    std::lock_guard<std::mutex> lock(ds->mtx);
    ensure_ftq_ctx_locked(ds, ctx->device);
    if (cache) {
        auto it = ds->moe_tables.find(key);
        if (it != ds->moe_tables.end()) {
            GGML_ASSERT(it->second.cols == expected_cols && it->second.rows == expected_rows);
            if (out_caps) {
                *out_caps = it->second.caps;
            }
            std::lock_guard<std::mutex> clock(cs->mtx);
            cs->inflight.push_back(it->second.handle);
            return it->second.handle;
        }
    }

    ftq_moe_part_desc part{};
    ftq_moe_part_desc_init(&part);
    part.base = ftq_buf_vk(vk_buf, blob_off, total_span);
    part.offset = 0u;
    part.stride_bytes = static_cast<uint64_t>(blob_stride);

    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 1u;
    td.parts = &part;
    td.host_headers64 = headers.data();

    ftq_moe_table * raw = nullptr;
    ftq_vk_check(
        ftq_moe_table_create(ds->ftq_ctx_handle, &td, &raw),
        "ftq_moe_table_create");

    ftq_moe_table_info minfo{};
    ftq_moe_table_info_init(&minfo);
    ftq_vk_check(ftq_moe_table_get_info(raw, 0u, &minfo), "ftq_moe_table_get_info");

    std::shared_ptr<ftq_moe_table> handle(raw, ftq_moe_table_destroy);
    if (cache) {
        ds->moe_tables[key] = MoeEntry{handle, expected_cols, expected_rows, total_span, minfo.caps, first_fmt};
    }
    if (out_caps) {
        *out_caps = minfo.caps;
    }
    {
        std::lock_guard<std::mutex> clock(cs->mtx);
        cs->inflight.push_back(handle);
    }
    return handle;
}

static ftq_ctx * get_or_create_vk_ftq_ctx(const vk_device & dev) {
    FtqVkDeviceState * ds = get_device_state(dev.get(), true);
    std::lock_guard<std::mutex> lock(ds->mtx);
    ensure_ftq_ctx_locked(ds, dev);
    return ds->ftq_ctx_handle;
}

static ftq_vk_encoder * begin_ftq_encoder(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    FtqVkContextState * cs,
    size_t min_scratch_bytes,
    ftq_ctx ** out_fctx = nullptr) {
    if (ctx->active_capture_graph != nullptr) {
        ctx->active_capture_graph->disabled = true;
    }
    ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);
    if (out_fctx) {
        *out_fctx = fctx;
    }

    if (cs->encoder == nullptr) {
        ftq_vk_check(ftq_vk_encoder_create(fctx, &cs->encoder), "ftq_vk_encoder_create");
    }

    if (min_scratch_bytes > 0 && (cs->scratch == nullptr || cs->scratch->size < min_scratch_bytes)) {
        size_t alloc_sz = std::max(min_scratch_bytes, size_t(1024u * 1024u));
        if (cs->scratch != nullptr) {
            alloc_sz = std::max(alloc_sz, cs->scratch->size * 2u);
            std::lock_guard<std::mutex> clock(cs->mtx);
            cs->inflight.push_back(cs->scratch);
            cs->scratch.reset();
        }
        cs->scratch = ggml_vk_create_buffer_device(ctx->device, alloc_sz);
    }

    ggml_vk_sync_buffers(ctx, subctx);

    GGML_ASSERT(subctx != nullptr && subctx->s != nullptr && subctx->s->buffer != nullptr);
    VkCommandBuffer vk_cb = static_cast<VkCommandBuffer>(subctx->s->buffer->buf);
    ftq_vk_check(ftq_vk_encoder_begin(cs->encoder, vk_cb), "ftq_vk_encoder_begin");
    if (cs->scratch != nullptr) {
        ftq_buf sbuf = ftq_buf_vk(
            static_cast<VkBuffer>(cs->scratch->buffer), 0u, cs->scratch->size);
        ftq_vk_check(ftq_vk_encoder_set_scratch(cs->encoder, sbuf), "ftq_vk_encoder_set_scratch");
    }
    return cs->encoder;
}

static void end_ftq_encoder(ggml_backend_vk_context * ctx, vk_context & subctx, ftq_vk_encoder * enc) {
    ftq_vk_check(ftq_vk_encoder_end(enc), "ftq_vk_encoder_end");
    ggml_vk_sync_buffers(ctx, subctx);
}

static size_t estimate_dense_scratch_bytes(int64_t batch, int64_t K, int64_t N) {
    const int64_t pk = ((K + 127) / 128) * 128;
    const int64_t pn = ((N + 127) / 128) * 128;
    return static_cast<size_t>(std::max<int64_t>(batch, 1)) * static_cast<size_t>(pk + 2 * pn) * sizeof(float) + 65536u;
}

static bool ggml_vk_ftq_w8a8_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_VK_FTQ_W8A8");
        if (!env || !*env) {
            return true;
        }
        std::string v(env);
        for (char & ch : v) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (v == "1" || v == "true" || v == "on" || v == "yes") {
            return true;
        }
        if (v == "0" || v == "false" || v == "off" || v == "no") {
            return false;
        }
        GGML_LOG_WARN("ggml_vulkan: unknown GGML_VK_FTQ_W8A8='%s', defaulting to enabled\n", env);
        return true;
    }();
    return enabled;
}

static bool ggml_vk_ftq_allow_fp16(const ggml_tensor * op) {
    const enum ggml_prec prec_acc  = ggml_prec_get_acc(op);
    const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
    return prec_acc  != GGML_PREC_F32 && prec_acc  != GGML_PREC_BF16 &&
           prec_src1 != GGML_PREC_F32 && prec_src1 != GGML_PREC_BF16;
}

static uint32_t ggml_vk_ftq_prec_flags(const ggml_tensor * op, bool allow_w8a8) {
    if (!ggml_vk_ftq_allow_fp16(op)) {
        return FTQ_PREC_F32;
    }
    const bool use_w8a8 = allow_w8a8 &&
        ggml_prec_get_src(op, 1) != GGML_PREC_F16 &&
        ggml_vk_ftq_w8a8_enabled();
    return FTQ_PREC_ALLOW_FP16 | (use_w8a8 ? FTQ_PREC_ALLOW_W8A8 : 0u);
}

} // namespace

bool ggml_vk_ftq_supports_op(const vk_device & device, const ggml_tensor * op) {
    if (!op || !op->src[0] || op->src[0]->type != GGML_TYPE_FTQ) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (!src1) {
        return false;
    }
    if (src0->nb[1] != 0 || src0->nb[2] < 64) {
        return false;
    }
    if (src0->ne[3] > 1 && src0->nb[3] != static_cast<size_t>(src0->ne[2]) * src0->nb[2]) {
        return false;
    }
    const size_t src0_off = vk_tensor_offset(src0) + src0->view_offs;
    if ((src0_off & 7u) != 0u) {
        return false;
    }
    const uint64_t max_ssbo = device->properties.limits.maxStorageBufferRange;
    const uint64_t align_slack = (device->properties.limits.minStorageBufferOffsetAlignment > 1u)
        ? (device->properties.limits.minStorageBufferOffsetAlignment - 1u)
        : 0u;
    const uint64_t max_ssbo_aligned = (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;
    if (ggml_nbytes(src0) > max_ssbo_aligned) {
        return false;
    }

    if (op->op == GGML_OP_GET_ROWS) {
        if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32) {
            return false;
        }
        if (src1->nb[0] != sizeof(int32_t) || (src1->nb[1] & 3u) != 0u || (src1->nb[2] & 3u) != 0u) {
            return false;
        }
        if (op->nb[0] != sizeof(float) || (op->nb[1] & 3u) != 0u || (op->nb[2] & 3u) != 0u || (op->nb[3] & 3u) != 0u) {
            return false;
        }
        if (op->nb[1] < static_cast<size_t>(src0->ne[0]) * sizeof(float)) {
            return false;
        }
        size_t ids_span = 0, dst_span = 0;
        if (!tight_3d_span(sizeof(int32_t), src1->ne[0], src1->nb[0], 1, 0, 1, 0, &ids_span) ||
            ids_span > max_ssbo_aligned) {
            return false;
        }
        if (!tight_3d_span(static_cast<size_t>(src0->ne[0]) * sizeof(float), 1, 0, src1->ne[0], op->nb[1], 1, 0, &dst_span) ||
            dst_span > max_ssbo_aligned) {
            return false;
        }
        // If headers are already resident, reject ROT_OUT GET_ROWS when the decoded F32 buffer or ROT_OUT workspace exceeds maxStorageBufferRange
        for (int64_t i03 = 0; i03 < src0->ne[3]; ++i03) {
            for (int64_t i02 = 0; i02 < src0->ne[2]; ++i02) {
                ftq_format fmt{};
                if (try_peek_cached_ftq_format(device, src0, i02, i03, &fmt) &&
                    (fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
                    const uint32_t pr = ((static_cast<uint32_t>(src0->ne[1]) + 127u) / 128u) * 128u;
                    const uint32_t pc_mult = (fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u ? 128u : 16u;
                    const uint32_t pc = ((static_cast<uint32_t>(src0->ne[0]) + pc_mult - 1u) / pc_mult) * pc_mult;
                    size_t f32_elems = 0, total_f32_bytes = 0, padded_elems = 0, padded_ws_bytes = 0;
                    if (!safe_mul_size(static_cast<size_t>(src0->ne[0]), static_cast<size_t>(src0->ne[1]), &f32_elems) ||
                        !safe_mul_size(f32_elems, static_cast<size_t>(src0->ne[2]), &f32_elems) ||
                        !safe_mul_size(f32_elems, static_cast<size_t>(src0->ne[3]), &f32_elems) ||
                        !safe_mul_size(f32_elems, sizeof(float), &total_f32_bytes) ||
                        !safe_mul_size(static_cast<size_t>(pr), static_cast<size_t>(pc), &padded_elems) ||
                        !safe_mul_size(padded_elems, sizeof(float), &padded_ws_bytes) ||
                        total_f32_bytes > max_ssbo_aligned ||
                        padded_ws_bytes > max_ssbo_aligned) {
                        return false;
                    }
                    break;
                }
            }
        }
        return true;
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
    if ((src1->nb[1] & 3u) != 0u || (op->nb[1] & 3u) != 0u) {
        return false;
    }
    if (src1->nb[1] < static_cast<size_t>(src0->ne[0]) * sizeof(float) ||
        op->nb[1] < static_cast<size_t>(src0->ne[1]) * sizeof(float)) {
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
        size_t x_span = 0, y_span = 0;
        if (!tight_3d_span(static_cast<size_t>(src0->ne[0]) * sizeof(float), 1, 0, src1->ne[1], src1->nb[1], 1, 0, &x_span) ||
            x_span > max_ssbo_aligned) {
            return false;
        }
        if (!tight_3d_span(static_cast<size_t>(src0->ne[1]) * sizeof(float), 1, 0, src1->ne[1], op->nb[1], 1, 0, &y_span) ||
            y_span > max_ssbo_aligned) {
            return false;
        }
        return true;
    }

    // GGML_OP_MUL_MAT_ID
    const ggml_tensor * ids = op->src[2];
    if (!ids || ids->type != GGML_TYPE_I32 || src0->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (ids->ne[0] <= 0 || src1->ne[1] <= 0 || (ids->ne[0] % src1->ne[1]) != 0) {
        return false;
    }
    if (static_cast<uint64_t>(ids->ne[0]) > device->properties.limits.maxComputeWorkGroupCount[1]) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] & 3u) != 0u ||
        ids->nb[1] < static_cast<size_t>(ids->ne[0]) * ids->nb[0]) {
        return false;
    }
    if ((src1->nb[2] & 3u) != 0u || src1->nb[2] < static_cast<size_t>(src1->ne[1]) * src1->nb[1]) {
        return false;
    }
    if ((op->nb[2] & 3u) != 0u || op->nb[2] < static_cast<size_t>(ids->ne[0]) * op->nb[1]) {
        return false;
    }
    size_t ids_span = 0, x_span = 0, y_span = 0;
    if (!tight_3d_span(sizeof(int32_t), ids->ne[0], ids->nb[0], ids->ne[1], ids->nb[1], 1, 0, &ids_span) ||
        ids_span > max_ssbo_aligned) {
        return false;
    }
    if (!tight_3d_span(static_cast<size_t>(src0->ne[0]) * sizeof(float), 1, 0, src1->ne[1], src1->nb[1], ids->ne[1], src1->nb[2], &x_span) ||
        x_span > max_ssbo_aligned) {
        return false;
    }
    if (!tight_3d_span(static_cast<size_t>(src0->ne[1]) * sizeof(float), 1, 0, ids->ne[0], op->nb[1], ids->ne[1], op->nb[2], &y_span) ||
        y_span > max_ssbo_aligned) {
        return false;
    }
    bool any_row_tile = false;
    bool all_cached   = true;
    for (int64_t e = 0; e < src0->ne[2]; ++e) {
        ftq_format fmt{};
        if (!try_peek_cached_ftq_format(device, src0, e, 0, &fmt)) {
            all_cached = false;
        } else if ((fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
            any_row_tile = true;
            break;
        }
    }
    if (any_row_tile) {
        size_t f32_elems = 0, total_f32_bytes = 0;
        if (!safe_mul_size(static_cast<size_t>(src0->ne[0]), static_cast<size_t>(src0->ne[1]), &f32_elems) ||
            !safe_mul_size(f32_elems, static_cast<size_t>(src0->ne[2]), &f32_elems) ||
            !safe_mul_size(f32_elems, sizeof(float), &total_f32_bytes) ||
            total_f32_bytes > max_ssbo) {
            return false;
        }
    }
    if ((any_row_tile || !all_cached) && ids->ne[1] > 8) {
        if (ids->ne[0] > int64_t(UINT16_MAX) + 1 || ids->ne[1] > int64_t(UINT16_MAX) + 1) {
            return false;
        }
        if (any_row_tile &&
            !device->mul_mat_id_s[GGML_TYPE_F32] &&
            !device->mul_mat_id_m[GGML_TYPE_F32] &&
            !device->mul_mat_id_l[GGML_TYPE_F32]) {
            return false;
        }
    }
    return true;
}

bool ggml_vk_ftq_can_fuse(
    const ggml_backend_vk_context * ctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    std::initializer_list<enum ggml_op> ops) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(ops);
    const ggml_tensor * base = cgraph->nodes[node_idx];
    if (!base || !base->src[0] || base->src[0]->type != GGML_TYPE_FTQ) {
        return true;
    }
    // All FTQ fusions are matched by ggml_vk_ftq_match_fusion in ggml_vk_graph_compute.
    return false;
}

static uint64_t vk_max_ssbo_aligned(const vk_device & device) {
    const uint64_t max_ssbo = device->properties.limits.maxStorageBufferRange;
    const uint64_t align_slack = (device->properties.limits.minStorageBufferOffsetAlignment > 1u)
        ? (device->properties.limits.minStorageBufferOffsetAlignment - 1u)
        : 0u;
    return (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;
}

static const ggml_tensor * vk_ftq_bias_operand(const ggml_tensor * add, const ggml_tensor * mm) {
    if (add->op == GGML_OP_ADD) {
        if (add->src[0] == mm && add->src[1] != mm) {
            return add->src[1];
        }
        if (add->src[1] == mm && add->src[0] != mm) {
            return add->src[0];
        }
        return nullptr;
    }
    if (add->op == GGML_OP_ADD_ID) {
        return (add->src[0] == mm && add->src[2] == mm->src[2]) ? add->src[1] : nullptr;
    }
    return nullptr;
}

static bool vk_ftq_packed_views(const ggml_tensor * mm, const ggml_tensor * gate_v, const ggml_tensor * up_v, bool * out_swapped) {
    if (!gate_v || !up_v || gate_v->op != GGML_OP_VIEW || up_v->op != GGML_OP_VIEW ||
        gate_v->view_src != mm || up_v->view_src != mm ||
        (mm->ne[0] % 2) != 0) {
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
    const size_t half_bytes = static_cast<size_t>(n_ff) * mm->nb[0];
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

static uint32_t vk_ftq_glu_op(const ggml_tensor * glu) {
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:       return FTQ_GLU_SWIGLU;
        case GGML_GLU_OP_GEGLU:        return FTQ_GLU_GEGLU;
        case GGML_GLU_OP_GEGLU_ERF:    return FTQ_GLU_GEGLU_ERF;
        case GGML_GLU_OP_SWIGLU_OAI: {
            const float alpha = ggml_get_op_params_f32(glu, 2);
            const float limit = ggml_get_op_params_f32(glu, 3);
            if (!std::isfinite(alpha) || alpha <= 0.0f || !std::isfinite(limit) || limit <= 0.0f) {
                return FTQ_GLU_NONE;
            }
            return FTQ_GLU_SWIGLU_OAI;
        }
        case GGML_GLU_OP_SWIGLU_CLAMP: {
            const float limit = ggml_get_op_params_f32(glu, 3);
            if (!std::isfinite(limit) || limit <= 0.0f) {
                return FTQ_GLU_NONE;
            }
            return FTQ_GLU_SWIGLU_CLAMP;
        }
        default: return FTQ_GLU_NONE;
    }
}

static bool vk_ftq_bias_layout_ok(
    const ggml_backend_vk_context * ctx,
    const ggml_tensor * mm,
    const ggml_tensor * add,
    const ggml_tensor * bias,
    uint32_t & kind,
    uint64_t & row_stride,
    uint64_t & token_stride) {
    kind         = FTQ_BIAS_NONE;
    row_stride   = 0;
    token_stride = 0;
    if (!add) {
        return true;
    }
    if (!bias || bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float) ||
        add->type != GGML_TYPE_F32 || add->nb[0] != sizeof(float) || !ggml_are_same_shape(mm, add)) {
        return false;
    }
    const int64_t N = mm->src[0]->ne[1];
    const uint64_t max_ssbo_aligned = vk_max_ssbo_aligned(ctx->device);
    size_t b_span = 0;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (add->op != GGML_OP_ADD || bias->ne[0] != N || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
        if (bias->ne[1] == 1 && mm->ne[1] != 1) {
            if (!tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, 1, 0, 1, 0, &b_span) ||
                b_span > max_ssbo_aligned) {
                return false;
            }
            kind = FTQ_BIAS_BCAST;
            return true;
        }
        if (bias->ne[1] == mm->ne[1] &&
            (mm->ne[1] <= 1 || (bias->nb[1] >= static_cast<size_t>(N) * sizeof(float) && (bias->nb[1] & 3u) == 0u))) {
            if (!tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, bias->ne[1], bias->nb[1], 1, 0, &b_span) ||
                b_span > max_ssbo_aligned) {
                return false;
            }
            kind       = FTQ_BIAS_FULL;
            row_stride = mm->ne[1] > 1 ? static_cast<uint64_t>(bias->nb[1]) : 0u;
            return true;
        }
        return false;
    }
    const int64_t n_experts = mm->src[0]->ne[2];
    if (add->op == GGML_OP_ADD_ID) {
        if (bias->ne[0] != N || bias->ne[1] != n_experts || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            bias->nb[1] < static_cast<size_t>(N) * sizeof(float) || (bias->nb[1] & 3u) != 0u) {
            return false;
        }
        if (!tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, n_experts, bias->nb[1], 1, 0, &b_span) ||
            b_span > max_ssbo_aligned) {
            return false;
        }
        kind       = FTQ_BIAS_EXPERT;
        row_stride = static_cast<uint64_t>(bias->nb[1]);
        return true;
    }
    return false;
}

static bool vk_ftq_fused_mm_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * mm) {
    if (!mm || !ctx || !ctx->device ||
        !ggml_vk_ftq_supports_op(ctx->device, mm) ||
        !ggml_vk_ftq_allow_fp16(mm) ||
        !cacheable_weight(mm->src[0])) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t n_slices = src0->ne[2] * src0->ne[3];
    if (mm->op == GGML_OP_MUL_MAT) {
        if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[1] < 1 || src1->ne[1] > UINT32_MAX ||
            mm->ne[2] != 1 || mm->ne[3] != 1) {
            return false;
        }
    } else {
        const ggml_tensor * ids = mm->src[2];
        if (!ids || ids->ne[1] < 1 || ids->ne[0] < 1 ||
            src0->ne[2] < 1 || src0->ne[3] != 1 ||
            src1->ne[3] != 1 || mm->ne[3] != 1 ||
            (src0->nb[2] & 7u) != 0u) {
            return false;
        }
    }
    for (int64_t s = 0; s < n_slices; ++s) {
        ftq_format fmt{};
        if (!try_peek_cached_ftq_format(ctx->device, src0, s, 0, &fmt)) {
            return false;
        }
        if ((fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
            return false;
        }
    }
    return true;
}

static bool vk_ftq_fused_dst_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * mm, const ggml_tensor * dst, int64_t out_rows) {
    if (!dst || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint64_t max_ssbo_aligned = vk_max_ssbo_aligned(ctx->device);
    size_t y_span = 0;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (dst->ne[0] != out_rows || dst->ne[1] != mm->ne[1] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[1] < static_cast<size_t>(out_rows) * sizeof(float) || (dst->nb[1] & 3u) != 0u) {
            return false;
        }
        return tight_3d_span(static_cast<size_t>(out_rows) * sizeof(float), 1, 0, dst->ne[1], dst->nb[1], 1, 0, &y_span) &&
               y_span <= max_ssbo_aligned;
    }
    const int64_t top_k    = mm->ne[1];
    const int64_t n_tokens = mm->ne[2];
    if (dst->ne[0] != out_rows || dst->ne[1] != top_k || dst->ne[2] != n_tokens || dst->ne[3] != 1 ||
        dst->nb[1] < static_cast<size_t>(out_rows) * sizeof(float) || (dst->nb[1] & 3u) != 0u ||
        dst->nb[2] < static_cast<size_t>(top_k) * dst->nb[1] || (dst->nb[2] & 3u) != 0u) {
        return false;
    }
    return tight_3d_span(static_cast<size_t>(out_rows) * sizeof(float), 1, 0, top_k, dst->nb[1], n_tokens, dst->nb[2], &y_span) &&
           y_span <= max_ssbo_aligned;
}

static bool vk_ftq_buffers_aligned(const ggml_backend_vk_context * ctx, const ggml_tensor * t, size_t align) {
    if (!t) {
        return true;
    }
    vk_buffer buf = nullptr;
    size_t off = 0;
    if (!resolve_tensor_buf(ctx, t, buf, off)) {
        return false;
    }
    return (off % align) == 0u;
}

static bool vk_ftq_tensors_overlap(const ggml_backend_vk_context * ctx, const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }
    vk_buffer ba = nullptr, bb = nullptr;
    size_t oa = 0, ob = 0;
    if (!resolve_tensor_buf(ctx, a, ba, oa) || !resolve_tensor_buf(ctx, b, bb, ob)) {
        return false;
    }
    if (ba->buffer != bb->buffer) {
        return false;
    }
    return ranges_overlap(oa, ggml_nbytes(a), ob, ggml_nbytes(b));
}

static bool vk_ftq_build_epilogue(
    const ggml_backend_vk_context * ctx,
    const ggml_vk_ftq_fusion & f,
    ftq_epilogue & ep,
    bool bind_buffers,
    const ftq_weight * w_gate,
    const ftq_moe_table * m_gate) {
    ftq_epilogue_init(&ep);
    const bool is_glu = (f.kind == ggml_vk_ftq_fusion::DUAL_GLU ||
                         f.kind == ggml_vk_ftq_fusion::PACKED_GLU ||
                         f.kind == ggml_vk_ftq_fusion::EXT_UP_GLU ||
                         f.kind == ggml_vk_ftq_fusion::SITU);
    if (f.kind == ggml_vk_ftq_fusion::SITU) {
        ep.glu_op    = FTQ_GLU_SITU;
        ep.flags     = FTQ_EPI_PACKED_GATE_UP |
                       (f.packed_swapped ? FTQ_EPI_PACKED_SWAPPED : 0u) |
                       FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = f.situ_beta;
        ep.glu_limit = f.situ_lb;
        return true;
    }
    if (is_glu) {
        ep.glu_op = vk_ftq_glu_op(f.dst);
        if (ep.glu_op == FTQ_GLU_NONE) {
            return false;
        }
        const bool op_swapped = ggml_get_op_params_i32(f.dst, 1) != 0;
        if (f.kind == ggml_vk_ftq_fusion::EXT_UP_GLU) {
            const ggml_tensor * ext = f.up_bias;
            const int64_t N = f.up->src[0]->ne[1];
            const int64_t M = f.up->ne[1];
            if (f.up->op != GGML_OP_MUL_MAT || !ext || op_swapped ||
                ext->type != GGML_TYPE_F32 || ext->nb[0] != sizeof(float) ||
                ext->ne[0] != N || ext->ne[1] != M || ext->ne[2] != 1 || ext->ne[3] != 1 ||
                (M > 1 && (ext->nb[1] < static_cast<size_t>(N) * sizeof(float) || (ext->nb[1] & 3u) != 0u))) {
                return false;
            }
            size_t e_span = 0;
            if (!tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, M, ext->nb[1], 1, 0, &e_span) ||
                e_span > vk_max_ssbo_aligned(ctx->device)) {
                return false;
            }
            ep.flags                        = FTQ_EPI_EXT_UP;
            ep.bias_kind                    = FTQ_BIAS_NONE;
            ep.gate_bias_kind               = FTQ_BIAS_NONE;
            ep.bias                         = ftq_buf_null();
            ep.gate_bias                    = ftq_buf_null();
            ep.external_up_row_stride_bytes = M > 1 ? static_cast<uint64_t>(ext->nb[1]) : 0u;
            if (bind_buffers) {
                vk_buffer be = nullptr;
                size_t oe = 0;
                GGML_ASSERT(resolve_tensor_buf(ctx, ext, be, oe));
                ep.external_up = make_checked_vk_slice(be, oe, e_span);
            }
            if (ep.glu_op == FTQ_GLU_SWIGLU_OAI) {
                ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_alpha = ggml_get_op_params_f32(f.dst, 2);
                ep.glu_limit = ggml_get_op_params_f32(f.dst, 3);
            } else if (ep.glu_op == FTQ_GLU_SWIGLU_CLAMP) {
                ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_limit = ggml_get_op_params_f32(f.dst, 3);
            }
            return true;
        }
        if (f.kind == ggml_vk_ftq_fusion::PACKED_GLU) {
            const bool swapped = op_swapped != f.packed_swapped;
            ep.flags = FTQ_EPI_PACKED_GATE_UP | (swapped ? FTQ_EPI_PACKED_SWAPPED : 0u);
        } else {
            if (op_swapped) {
                return false;
            }
            if (bind_buffers) {
                if (f.up->op == GGML_OP_MUL_MAT) {
                    ep.w_gate = w_gate;
                } else {
                    ep.gate_proj = ftq_proj(m_gate, 0u);
                }
            }
        }
        if (ep.glu_op == FTQ_GLU_SWIGLU_OAI) {
            ep.flags    |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
            ep.glu_alpha = ggml_get_op_params_f32(f.dst, 2);
            ep.glu_limit = ggml_get_op_params_f32(f.dst, 3);
        } else if (ep.glu_op == FTQ_GLU_SWIGLU_CLAMP) {
            ep.flags    |= FTQ_EPI_CUSTOM_LIMIT;
            ep.glu_limit = ggml_get_op_params_f32(f.dst, 3);
        }
    }

    if (!vk_ftq_bias_layout_ok(ctx, f.up, f.up_add, f.up_bias, ep.bias_kind, ep.bias_row_stride_bytes, ep.bias_token_stride_bytes)) {
        return false;
    }
    if (bind_buffers && ep.bias_kind != FTQ_BIAS_NONE) {
        vk_buffer bb = nullptr;
        size_t ob = 0;
        GGML_ASSERT(resolve_tensor_buf(ctx, f.up_bias, bb, ob));
        size_t b_span = 0;
        const int64_t N = f.up->src[0]->ne[1];
        if (ep.bias_kind == FTQ_BIAS_BCAST) {
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, 1, 0, 1, 0, &b_span));
        } else if (ep.bias_kind == FTQ_BIAS_FULL) {
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, f.up_bias->ne[1], f.up_bias->nb[1], 1, 0, &b_span));
        } else {
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, f.up_bias->ne[1], f.up_bias->nb[1], 1, 0, &b_span));
        }
        ep.bias = make_checked_vk_slice(bb, ob, b_span);
    }

    if (f.gate != nullptr) {
        if (!vk_ftq_bias_layout_ok(ctx, f.gate, f.gate_add, f.gate_bias, ep.gate_bias_kind, ep.gate_bias_row_stride_bytes, ep.gate_bias_token_stride_bytes)) {
            return false;
        }
        if (bind_buffers && ep.gate_bias_kind != FTQ_BIAS_NONE) {
            vk_buffer bg = nullptr;
            size_t og = 0;
            GGML_ASSERT(resolve_tensor_buf(ctx, f.gate_bias, bg, og));
            size_t bg_span = 0;
            const int64_t N = f.gate->src[0]->ne[1];
            if (ep.gate_bias_kind == FTQ_BIAS_BCAST) {
                GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, 1, 0, 1, 0, &bg_span));
            } else {
                GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, f.gate_bias->ne[1], f.gate_bias->nb[1], 1, 0, &bg_span));
            }
            ep.gate_bias = make_checked_vk_slice(bg, og, bg_span);
        }
    }
    return true;
}

static bool vk_ftq_match_situ(const struct ggml_cgraph * cgraph, int i, ggml_vk_ftq_fusion & out) {
    const ggml_tensor * first = cgraph->nodes[i];
    if ((first->op != GGML_OP_MUL_MAT && first->op != GGML_OP_MUL_MAT_ID) || (first->src[0]->ne[1] % 2) != 0) {
        return false;
    }
    const auto inv_scale_ok = [](float s_inv, float s) {
        if (!std::isfinite(s) || s <= 0.0f || !std::isfinite(s_inv) || s_inv <= 0.0f) {
            return false;
        }
        const float inv = 1.0f / s;
        return std::isfinite(inv) && std::fabs(s_inv - inv) <= 1e-5f * inv;
    };
    const auto is_mul_of = [](const ggml_tensor * mul, const ggml_tensor * a, const ggml_tensor * b) {
        return mul->op == GGML_OP_MUL &&
               ((mul->src[0] == a && mul->src[1] == b) || (mul->src[0] == b && mul->src[1] == a));
    };

    const int max_raw = 13;
    const ggml_tensor * logical[10];
    int n_logical = 0;
    int raw_count = 1;
    int n_views   = 0;
    while (i + raw_count < cgraph->n_nodes && raw_count < max_raw && n_logical < 10) {
        const ggml_tensor * n = cgraph->nodes[i + raw_count];
        if (n->op == GGML_OP_VIEW && n->view_src == first && n_views < 2) {
            ++n_views;
            ++raw_count;
            continue;
        }
        logical[n_logical++] = n;
        ++raw_count;
        if ((n_logical == 6 || n_logical == 9) && n->op == GGML_OP_MUL) {
            break;
        }
    }
    if (n_logical != 6 && n_logical != 9) {
        return false;
    }
    if (logical[0]->op != GGML_OP_SCALE ||
        logical[1]->op != GGML_OP_UNARY || ggml_get_unary_op(logical[1]) != GGML_UNARY_OP_TANH ||
        logical[2]->op != GGML_OP_SCALE ||
        logical[3]->op != GGML_OP_UNARY || ggml_get_unary_op(logical[3]) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * gate_v = logical[0]->src[0];
    if (logical[1]->src[0] != logical[0] || logical[2]->src[0] != logical[1] ||
        logical[3]->src[0] != gate_v     || !is_mul_of(logical[4], logical[2], logical[3])) {
        return false;
    }
    const float s0 = ggml_get_op_params_f32(logical[0], 0);
    const float b0 = ggml_get_op_params_f32(logical[0], 1);
    const float s1 = ggml_get_op_params_f32(logical[2], 0);
    const float b1 = ggml_get_op_params_f32(logical[2], 1);
    if (b0 != 0.0f || b1 != 0.0f || !inv_scale_ok(s0, s1)) {
        return false;
    }
    const ggml_tensor * up_v = nullptr;
    float lb = 0.0f;
    if (n_logical == 9) {
        if (logical[5]->op != GGML_OP_SCALE ||
            logical[6]->op != GGML_OP_UNARY || ggml_get_unary_op(logical[6]) != GGML_UNARY_OP_TANH ||
            logical[7]->op != GGML_OP_SCALE) {
            return false;
        }
        up_v = logical[5]->src[0];
        if (logical[6]->src[0] != logical[5] || logical[7]->src[0] != logical[6] ||
            !is_mul_of(logical[8], logical[4], logical[7])) {
            return false;
        }
        const float s2 = ggml_get_op_params_f32(logical[5], 0);
        const float b2 = ggml_get_op_params_f32(logical[5], 1);
        const float s3 = ggml_get_op_params_f32(logical[7], 0);
        const float b3 = ggml_get_op_params_f32(logical[7], 1);
        if (b2 != 0.0f || b3 != 0.0f || !inv_scale_ok(s2, s3)) {
            return false;
        }
        lb = s3;
    } else {
        if (logical[5]->op != GGML_OP_MUL) {
            return false;
        }
        up_v = (logical[5]->src[0] == logical[4]) ? logical[5]->src[1]
             : (logical[5]->src[1] == logical[4]) ? logical[5]->src[0]
             : nullptr;
    }
    bool swapped = false;
    if (!vk_ftq_packed_views(first, gate_v, up_v, &swapped)) {
        return false;
    }
    for (int k = 0; k < n_logical; ++k) {
        if (logical[k]->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate_v, logical[k])) {
            return false;
        }
    }
    ggml_op raw_ops[13];
    for (int k = 0; k < raw_count; ++k) {
        raw_ops[k] = cgraph->nodes[i + k]->op;
    }
    const int out_idx = i + raw_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, raw_count, raw_ops, &out_idx, 1)) {
        return false;
    }
    out = {};
    out.kind           = ggml_vk_ftq_fusion::SITU;
    out.skip           = raw_count - 1;
    out.up             = first;
    out.dst            = cgraph->nodes[out_idx];
    out.packed_swapped = swapped;
    out.situ_beta      = s1;
    out.situ_lb        = lb;
    return true;
}

static bool vk_ftq_match_moe_weighted_reduce(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int i, ggml_vk_ftq_fusion & out) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT_ID || mm->type != GGML_TYPE_F32) {
        return false;
    }
    const auto node = [&](int k) -> ggml_tensor * { return (k < cgraph->n_nodes) ? cgraph->nodes[k] : nullptr; };
    ggml_op ops[31];
    int n_ops = 0;
    ops[n_ops++] = GGML_OP_MUL_MAT_ID;
    int k = i + 1;
    const ggml_tensor * mul = node(k++);
    if (!mul || mul->op != GGML_OP_MUL || mul->src[0] != mm || mul->src[1] == mm || mul->type != GGML_TYPE_F32) {
        return false;
    }
    ops[n_ops++] = GGML_OP_MUL;
    const ggml_tensor * views[31];
    int n_views = 0;
    const ggml_tensor * last = nullptr;
    int n_adds = 0;
    while (k < cgraph->n_nodes && n_ops < 31) {
        const ggml_tensor * t = node(k);
        if (t->op == GGML_OP_VIEW && t->src[0] == mul) {
            views[n_views++] = t;
            ops[n_ops++] = GGML_OP_VIEW;
            ++k;
            if (!last) {
                last = t;
            }
            continue;
        }
        if (t->op == GGML_OP_ADD && t->type == GGML_TYPE_F32 && last != nullptr) {
            // Find which view is paired with `last`.
            const ggml_tensor * v_other = (t->src[0] == last) ? t->src[1] : (t->src[1] == last) ? t->src[0] : nullptr;
            bool is_mul_view = false;
            for (int vi = 0; vi < n_views; ++vi) {
                if (views[vi] == v_other) {
                    is_mul_view = true;
                    break;
                }
            }
            if (is_mul_view) {
                last = t;
                ops[n_ops++] = GGML_OP_ADD;
                ++n_adds;
                ++k;
                continue;
            }
        }
        break;
    }
    const int n_used = n_views;
    if (n_used < 2 || n_used != mm->ne[1] || n_adds != n_used - 1) {
        return false;
    }
    const int64_t N        = mm->src[0]->ne[1];
    const int64_t top_k    = mm->ne[1];
    const int64_t n_tokens = mm->ne[2];
    const ggml_tensor * probs = mul->src[1];
    if (!probs || probs->type != GGML_TYPE_F32 || probs->nb[0] != sizeof(float) ||
        probs->ne[0] != 1 || probs->ne[1] != top_k || probs->ne[2] != n_tokens || probs->ne[3] != 1 ||
        probs->nb[1] < sizeof(float) || (probs->nb[1] & 3u) != 0u ||
        (n_tokens > 1 && (probs->nb[2] < static_cast<size_t>(top_k) * probs->nb[1] || (probs->nb[2] & 3u) != 0u))) {
        return false;
    }
    for (int e = 0; e < n_used; ++e) {
        const ggml_tensor * v = views[e];
        if (v->ne[0] != N || v->ne[1] != n_tokens || v->nb[1] != mul->nb[2] ||
            v->view_offs != static_cast<size_t>(e) * mul->nb[1]) {
            return false;
        }
    }
    const ggml_tensor * res = nullptr;
    ggml_tensor * dst = const_cast<ggml_tensor *>(last);
    const ggml_tensor * maybe_res_add = node(k);
    if (maybe_res_add && n_ops < 31 && maybe_res_add->op == GGML_OP_ADD && maybe_res_add->type == GGML_TYPE_F32 &&
        (maybe_res_add->src[0] == last) != (maybe_res_add->src[1] == last)) {
        const ggml_tensor * cand_res = (maybe_res_add->src[0] == last) ? maybe_res_add->src[1] : maybe_res_add->src[0];
        if (cand_res && cand_res->type == GGML_TYPE_F32 && ggml_are_same_shape(cand_res, last) &&
            cand_res->nb[0] == sizeof(float) &&
            (n_tokens <= 1 || (cand_res->nb[1] >= static_cast<size_t>(N) * sizeof(float) && (cand_res->nb[1] & 3u) == 0u))) {
            ops[n_ops] = GGML_OP_ADD;
            const int res_out_idx = i + n_ops;
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops + 1, ops, &res_out_idx, 1)) {
                ++n_ops;
                res = cand_res;
                dst = const_cast<ggml_tensor *>(maybe_res_add);
            }
        }
    }
    const int out_idx = i + n_ops - 1;
    if (!res && !ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, &out_idx, 1)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != N || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        (n_tokens > 1 && (dst->nb[1] < static_cast<size_t>(N) * sizeof(float) || (dst->nb[1] & 3u) != 0u))) {
        return false;
    }
    const uint64_t max_ssbo_aligned = vk_max_ssbo_aligned(ctx->device);
    size_t p_span = 0, y_span = 0, r_span = 0;
    if (!tight_3d_span(sizeof(float), 1, 0, top_k, probs->nb[1], n_tokens, probs->nb[2], &p_span) ||
        p_span > max_ssbo_aligned ||
        !tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, n_tokens, dst->nb[1], 1, 0, &y_span) ||
        y_span > max_ssbo_aligned) {
        return false;
    }
    if (res && (!tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, n_tokens, res->nb[1], 1, 0, &r_span) ||
                r_span > max_ssbo_aligned)) {
        return false;
    }
    if (!vk_ftq_buffers_aligned(ctx, mm->src[0], 8) ||
        !vk_ftq_buffers_aligned(ctx, mm->src[1], 4) ||
        !vk_ftq_buffers_aligned(ctx, mm->src[2], 4) ||
        !vk_ftq_buffers_aligned(ctx, probs, 4) ||
        !vk_ftq_buffers_aligned(ctx, res, 4) ||
        !vk_ftq_buffers_aligned(ctx, dst, 4)) {
        return false;
    }
    bool in_place = false;
    if (res && vk_ftq_tensors_overlap(ctx, dst, res)) {
        vk_buffer bd = nullptr, br = nullptr;
        size_t od = 0, or_ = 0;
        if (resolve_tensor_buf(ctx, dst, bd, od) && resolve_tensor_buf(ctx, res, br, or_) &&
            bd->buffer == br->buffer && od == or_ &&
            ggml_are_same_shape(dst, res) && (n_tokens <= 1 || dst->nb[1] == res->nb[1])) {
            in_place = true;
        } else {
            return false;
        }
    }
    out = {};
    out.kind          = ggml_vk_ftq_fusion::MOE_WEIGHTED_REDUCE;
    out.skip          = n_ops - 1;
    out.up            = mm;
    out.probs         = probs;
    out.residual      = res;
    out.dst           = dst;
    out.in_place_bias = in_place;
    return true;
}

static bool vk_ftq_finalize_fusion(
    const ggml_backend_vk_context * ctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_fusion & f) {
    if (f.skip <= 0 || f.skip >= 31 || node_idx + f.skip >= cgraph->n_nodes) {
        return false;
    }
    // Reject groups where a bias operand (or its view source) is an interior node omitted from execution.
    auto aliases_node = [](const ggml_tensor * bias, const ggml_tensor * node) {
        for (const ggml_tensor * t = bias; t != nullptr; t = t->view_src) {
            if (t == node) {
                return true;
            }
        }
        return false;
    };
    for (int k = 0; k <= f.skip; ++k) {
        const ggml_tensor * n = cgraph->nodes[node_idx + k];
        if ((f.up_bias && n != f.pre_mm && aliases_node(f.up_bias, n)) ||
            (f.gate_bias && aliases_node(f.gate_bias, n))) {
            return false;
        }
    }
    if (!vk_ftq_fused_mm_ok(ctx, f.up)) {
        return false;
    }
    if (f.gate && !vk_ftq_fused_mm_ok(ctx, f.gate)) {
        return false;
    }
    if (f.pre_mm && (f.pre_mm->op != GGML_OP_MUL_MAT || !vk_ftq_fused_mm_ok(ctx, f.pre_mm))) {
        return false;
    }
    const bool packed = (f.kind == ggml_vk_ftq_fusion::PACKED_GLU || f.kind == ggml_vk_ftq_fusion::SITU);
    int64_t out_rows = f.up->src[0]->ne[1];
    if (packed) {
        if (out_rows < 2 || (out_rows & 1) != 0 || !ggml_is_contiguous_1(f.up)) {
            return false;
        }
        out_rows /= 2;
    }
    if (f.gate) {
        if (f.up->op != f.gate->op ||
            f.up->src[0]->ne[0] != f.gate->src[0]->ne[0] ||
            f.up->src[0]->ne[1] != f.gate->src[0]->ne[1] ||
            f.up->src[0]->ne[2] != f.gate->src[0]->ne[2] ||
            f.up->src[1] != f.gate->src[1] || f.up->src[2] != f.gate->src[2]) {
            return false;
        }
    }
    if (!vk_ftq_fused_dst_ok(ctx, f.up, f.dst, out_rows)) {
        return false;
    }
    ftq_epilogue ep{};
    if (!vk_ftq_build_epilogue(ctx, f, ep, false, nullptr, nullptr)) {
        return false;
    }
    const size_t w_align = (f.up->op == GGML_OP_MUL_MAT_ID) ? 8u : 4u;
    if (!vk_ftq_buffers_aligned(ctx, f.up->src[0], w_align) ||
        !vk_ftq_buffers_aligned(ctx, f.gate ? f.gate->src[0] : nullptr, w_align) ||
        !vk_ftq_buffers_aligned(ctx, f.up->src[1], 4) ||
        !vk_ftq_buffers_aligned(ctx, f.up->src[2], 4) ||
        !vk_ftq_buffers_aligned(ctx, f.up_bias, 4) ||
        !vk_ftq_buffers_aligned(ctx, f.gate_bias, 4) ||
        !vk_ftq_buffers_aligned(ctx, f.dst, 4) ||
        (f.pre_mm && (!vk_ftq_buffers_aligned(ctx, f.pre_mm->src[0], 4) ||
                      !vk_ftq_buffers_aligned(ctx, f.pre_mm->src[1], 4) ||
                      !vk_ftq_buffers_aligned(ctx, f.pre_mm, 4)))) {
        return false;
    }
    if (vk_ftq_tensors_overlap(ctx, f.dst, f.up->src[0]) ||
        vk_ftq_tensors_overlap(ctx, f.dst, f.gate ? f.gate->src[0] : nullptr) ||
        vk_ftq_tensors_overlap(ctx, f.dst, f.up->src[1]) ||
        vk_ftq_tensors_overlap(ctx, f.dst, f.up->src[2]) ||
        vk_ftq_tensors_overlap(ctx, f.dst, f.gate_bias) ||
        (f.pre_mm && (vk_ftq_tensors_overlap(ctx, f.dst, f.pre_mm->src[0]) ||
                      vk_ftq_tensors_overlap(ctx, f.dst, f.pre_mm->src[1]) ||
                      vk_ftq_tensors_overlap(ctx, f.pre_mm, f.pre_mm->src[0]) ||
                      vk_ftq_tensors_overlap(ctx, f.pre_mm, f.pre_mm->src[1]) ||
                      vk_ftq_tensors_overlap(ctx, f.pre_mm, f.up->src[0]) ||
                      vk_ftq_tensors_overlap(ctx, f.pre_mm, f.up->src[1]) ||
                      vk_ftq_tensors_overlap(ctx, f.pre_mm, f.dst)))) {
        return false;
    }
    f.in_place_bias = false;
    if (f.up_bias && vk_ftq_tensors_overlap(ctx, f.dst, f.up_bias)) {
        vk_buffer bd = nullptr, bb = nullptr;
        size_t od = 0, ob = 0;
        const bool exact_inplace =
            ((ep.glu_op == FTQ_GLU_NONE && ep.bias_kind == FTQ_BIAS_FULL) || f.kind == ggml_vk_ftq_fusion::EXT_UP_GLU) &&
            resolve_tensor_buf(ctx, f.dst, bd, od) && resolve_tensor_buf(ctx, f.up_bias, bb, ob) &&
            bd->buffer == bb->buffer && od == ob &&
            ggml_are_same_shape(f.up_bias, f.dst) && ggml_are_same_stride(f.up_bias, f.dst);
        if (!exact_inplace) {
            return false;
        }
        f.in_place_bias = true;
    }
    return true;
}

bool ggml_vk_ftq_match_fusion(
    const ggml_backend_vk_context * ctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_fusion & out) {
    out = {};
    if (!ctx || !ctx->device || !cgraph || node_idx < 0 || node_idx >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (!first || !first->src[0] || first->src[0]->type != GGML_TYPE_FTQ) {
        return false;
    }
    if (first->op != GGML_OP_MUL_MAT && first->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (!vk_ftq_fused_mm_ok(ctx, first)) {
        return false;
    }
    const ggml_op op = first->op;
    const ggml_op bias_op = (op == GGML_OP_MUL_MAT) ? GGML_OP_ADD : GGML_OP_ADD_ID;

    // 1. MOE_WEIGHTED_REDUCE
    if (op == GGML_OP_MUL_MAT_ID && vk_ftq_match_moe_weighted_reduce(ctx, cgraph, node_idx, out)) {
        return true;
    }
    // 2. SITU (packed half-row views)
    if (vk_ftq_match_situ(cgraph, node_idx, out)) {
        if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
            return true;
        }
        out = {};
    }
    // 3. PACKED_GLU: { op, VIEW, CONT, VIEW, CONT, GLU } (skip = 5)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_GLU }, { node_idx + 5 })) {
        const ggml_tensor * c1  = cgraph->nodes[node_idx + 2];
        const ggml_tensor * c2  = cgraph->nodes[node_idx + 4];
        ggml_tensor * glu       = cgraph->nodes[node_idx + 5];
        const ggml_tensor * g_c = glu->src[0];
        const ggml_tensor * u_c = glu->src[1];
        const bool wired = (g_c == c1 && u_c == c2) || (g_c == c2 && u_c == c1);
        bool swapped = false;
        if (wired && g_c->type == GGML_TYPE_F32 && u_c->type == GGML_TYPE_F32 &&
            g_c->src[0] && u_c->src[0] &&
            ggml_are_same_shape(g_c, g_c->src[0]) && ggml_are_same_shape(u_c, u_c->src[0]) &&
            vk_ftq_packed_views(first, g_c->src[0], u_c->src[0], &swapped)) {
            out = {};
            out.kind = ggml_vk_ftq_fusion::PACKED_GLU;
            out.skip = 5;
            out.up   = first;
            out.dst  = glu;
            out.packed_swapped = swapped;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    // 4. DUAL_GLU with bias: { op, bias_op, op, bias_op, GLU } (skip = 4)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, bias_op, op, bias_op, GGML_OP_GLU }, { node_idx + 4 })) {
        ggml_tensor * glu = cgraph->nodes[node_idx + 4];
        const ggml_tensor * g_add = glu->src[0];
        const ggml_tensor * u_add = glu->src[1];
        const ggml_tensor * g_mm = nullptr;
        const ggml_tensor * u_mm = nullptr;
        if (g_add == cgraph->nodes[node_idx + 1] && u_add == cgraph->nodes[node_idx + 3]) {
            g_mm = cgraph->nodes[node_idx];
            u_mm = cgraph->nodes[node_idx + 2];
        } else if (g_add == cgraph->nodes[node_idx + 3] && u_add == cgraph->nodes[node_idx + 1]) {
            g_mm = cgraph->nodes[node_idx + 2];
            u_mm = cgraph->nodes[node_idx];
        }
        if (g_mm && u_mm) {
            const ggml_tensor * u_b = vk_ftq_bias_operand(u_add, u_mm);
            const ggml_tensor * g_b = vk_ftq_bias_operand(g_add, g_mm);
            if (u_b && g_b) {
                out = {};
                out.kind      = ggml_vk_ftq_fusion::DUAL_GLU;
                out.skip      = 4;
                out.up        = u_mm;
                out.gate      = g_mm;
                out.up_add    = u_add;
                out.gate_add  = g_add;
                out.up_bias   = u_b;
                out.gate_bias = g_b;
                out.dst       = glu;
                if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                    return true;
                }
                out = {};
            }
        }
    }
    // 5. EXT_UP_GLU with pre_mm: { MUL_MAT, MUL_MAT, VIEW, CONT, GLU } (skip = 4, pre_mm at +1)
    if (op == GGML_OP_MUL_MAT) {
        const ggml_op pat_ext_pre[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_GLU };
        const int idxs[] = { node_idx, node_idx + 1, node_idx + 2, node_idx + 3, node_idx + 4 };
        const int outs[] = { node_idx + 1, node_idx + 4 };
        if (node_idx + 4 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, pat_ext_pre, outs, 2)) {
            ggml_tensor * pre = cgraph->nodes[node_idx + 1];
            const ggml_tensor * vw  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * c   = cgraph->nodes[node_idx + 3];
            ggml_tensor * glu       = cgraph->nodes[node_idx + 4];
            if (pre->src[0] != first && pre->src[1] != first &&
                glu->src[0] == first && glu->src[1] == c &&
                c->src[0] == vw && vw->view_src == pre &&
                c->type == GGML_TYPE_F32 && ggml_are_same_shape(c, vw)) {
                out = {};
                out.kind          = ggml_vk_ftq_fusion::EXT_UP_GLU;
                out.skip          = 4;
                out.pre_mm_offset = 1;
                out.up            = first;
                out.pre_mm        = pre;
                out.up_bias       = vw;
                out.dst           = glu;
                if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                    return true;
                }
                out = {};
            }
        }
    }
    // 6. PACKED_GLU: { op, VIEW, VIEW, GLU } (skip = 3)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU }, { node_idx + 3 })) {
        ggml_tensor * glu = cgraph->nodes[node_idx + 3];
        bool swapped = false;
        if (vk_ftq_packed_views(first, glu->src[0], glu->src[1], &swapped)) {
            out = {};
            out.kind           = ggml_vk_ftq_fusion::PACKED_GLU;
            out.skip           = 3;
            out.up             = first;
            out.dst            = glu;
            out.packed_swapped = swapped;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    // 7. EXT_UP_GLU with VIEW+CONT: { MUL_MAT, VIEW, CONT, GLU } (skip = 3)
    if (op == GGML_OP_MUL_MAT &&
        ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_GLU }, { node_idx + 3 })) {
        const ggml_tensor * vw = cgraph->nodes[node_idx + 1];
        const ggml_tensor * c  = cgraph->nodes[node_idx + 2];
        ggml_tensor * glu      = cgraph->nodes[node_idx + 3];
        if (glu->src[0] == first && glu->src[1] == c &&
            c->src[0] == vw && c->type == GGML_TYPE_F32 && ggml_are_same_shape(c, vw)) {
            out = {};
            out.kind    = ggml_vk_ftq_fusion::EXT_UP_GLU;
            out.skip    = 3;
            out.up      = first;
            out.up_bias = vw;
            out.dst     = glu;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    // 8. DUAL_GLU without bias: { op, op, GLU } (skip = 2)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, op, GGML_OP_GLU }, { node_idx + 2 })) {
        ggml_tensor * glu = cgraph->nodes[node_idx + 2];
        const ggml_tensor * g_mm = glu->src[0];
        const ggml_tensor * u_mm = glu->src[1];
        const bool wired = (g_mm == cgraph->nodes[node_idx] && u_mm == cgraph->nodes[node_idx + 1]) ||
                           (g_mm == cgraph->nodes[node_idx + 1] && u_mm == cgraph->nodes[node_idx]);
        if (wired && g_mm->src[0] && g_mm->src[0]->type == GGML_TYPE_FTQ &&
            u_mm->src[0] && u_mm->src[0]->type == GGML_TYPE_FTQ &&
            u_mm->src[1] == g_mm->src[1]) {
            out = {};
            out.kind = ggml_vk_ftq_fusion::DUAL_GLU;
            out.skip = 2;
            out.up   = u_mm;
            out.gate = g_mm;
            out.dst  = glu;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    // 9 & 10. PACKED_GLU direct or EXT_UP_GLU direct: { op, GLU } (skip = 1)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, GGML_OP_GLU }, { node_idx + 1 })) {
        ggml_tensor * glu = cgraph->nodes[node_idx + 1];
        if (glu->src[0] == first && glu->src[1] == nullptr && (first->src[0]->ne[1] % 2) == 0) {
            out = {};
            out.kind = ggml_vk_ftq_fusion::PACKED_GLU;
            out.skip = 1;
            out.up   = first;
            out.dst  = glu;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        } else if (op == GGML_OP_MUL_MAT && glu->src[0] == first && glu->src[1] && glu->src[1] != first) {
            out = {};
            out.kind    = ggml_vk_ftq_fusion::EXT_UP_GLU;
            out.skip    = 1;
            out.up      = first;
            out.up_bias = glu->src[1];
            out.dst     = glu;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    // 11. ADD / ADD_ID: { op, bias_op } (skip = 1)
    if (ggml_can_fuse_subgraph(cgraph, node_idx, { op, bias_op }, { node_idx + 1 })) {
        ggml_tensor * add = cgraph->nodes[node_idx + 1];
        const ggml_tensor * bias = vk_ftq_bias_operand(add, first);
        if (bias) {
            out = {};
            out.kind    = ggml_vk_ftq_fusion::ADD;
            out.skip    = 1;
            out.up      = first;
            out.up_add  = add;
            out.up_bias = bias;
            out.dst     = add;
            if (vk_ftq_finalize_fusion(ctx, cgraph, node_idx, out)) {
                return true;
            }
            out = {};
        }
    }
    return false;
}

void ggml_vk_ftq_compute_fused(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f16_matmul_fn f16_matmul) {
    GGML_UNUSED(f16_matmul);
    const ggml_vk_ftq_fusion f = ctx->ftq_fusion;
    GGML_ASSERT(f.kind != ggml_vk_ftq_fusion::NONE && f.up != nullptr && f.dst != nullptr);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(node_idx);

    FtqVkContextState * cs = get_ctx_state(ctx, true);
    const bool cache = true;

    // Run optional independent pre_mm first (e.g. QKV projection before attention gate)
    if (f.pre_mm != nullptr) {
        const ggml_tensor * pw = f.pre_mm->src[0];
        const ggml_tensor * px = f.pre_mm->src[1];
        vk_buffer bufpw = nullptr, bufpx = nullptr, bufpd = nullptr;
        size_t offpw = 0, offpx = 0, offpd = 0;
        GGML_ASSERT(resolve_tensor_buf(ctx, pw, bufpw, offpw));
        GGML_ASSERT(resolve_tensor_buf(ctx, px, bufpx, offpx));
        GGML_ASSERT(resolve_tensor_buf(ctx, f.pre_mm, bufpd, offpd));
        const int64_t pK = pw->ne[0], pN = pw->ne[1], pB = px->ne[1];
        uint32_t pcaps = 0;
        auto wt_pre = get_ftq_weight(ctx, &subctx, cs, bufpw, offpw, pw->nb[2], pK, pN, cache, nullptr, &pcaps);
        size_t px_span = 0, pd_span = 0;
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(pK) * sizeof(float), 1, 0, pB, px->nb[1], 1, 0, &px_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(pN) * sizeof(float), 1, 0, pB, f.pre_mm->nb[1], 1, 0, &pd_span));

        ftq_linear_op pop{};
        ftq_linear_op_init(&pop);
        pop.batch              = static_cast<uint32_t>(pB);
        pop.x_dtype            = FTQ_DTYPE_F32;
        pop.y_dtype            = FTQ_DTYPE_F32;
        pop.prec_flags         = ggml_vk_ftq_prec_flags(f.pre_mm, (pB >= 16) && (pcaps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u);
        pop.x                  = make_checked_vk_slice(bufpx, offpx, px_span);
        pop.x_row_stride_bytes = pB > 1 ? static_cast<uint64_t>(px->nb[1]) : 0u;
        pop.y                  = make_checked_vk_slice(bufpd, offpd, pd_span);
        pop.y_row_stride_bytes = pB > 1 ? static_cast<uint64_t>(f.pre_mm->nb[1]) : 0u;

        ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight  = wt_pre.get();
        arg.op_desc = &pop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(pre_mm)");
        GGML_ASSERT(req.supported != 0u);

        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, req.scratch_bytes + req.scratch_align);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        ftq_vk_check(ftq_linear(fctx, &cmd, wt_pre.get(), &pop), "ftq_linear(pre_mm)");
        end_ftq_encoder(ctx, subctx, enc);
    }

    const ggml_tensor * src0 = f.up->src[0];
    const ggml_tensor * src1 = f.up->src[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const size_t blob_bytes = static_cast<size_t>(src0->nb[2]);

    vk_buffer buf0 = nullptr, buf1 = nullptr, bufd = nullptr;
    size_t off0 = 0, off1 = 0, offd = 0;
    GGML_ASSERT(resolve_tensor_buf(ctx, src0, buf0, off0));
    GGML_ASSERT(resolve_tensor_buf(ctx, src1, buf1, off1));
    GGML_ASSERT(resolve_tensor_buf(ctx, f.dst, bufd, offd));

    if (f.kind == ggml_vk_ftq_fusion::MOE_WEIGHTED_REDUCE) {
        const ggml_tensor * ids = f.up->src[2];
        vk_buffer bufi = nullptr, bufp = nullptr, bufr = nullptr;
        size_t offi = 0, offp = 0, offr = 0;
        GGML_ASSERT(resolve_tensor_buf(ctx, ids, bufi, offi));
        GGML_ASSERT(resolve_tensor_buf(ctx, f.probs, bufp, offp));
        if (f.residual) {
            GGML_ASSERT(resolve_tensor_buf(ctx, f.residual, bufr, offr));
        }
        const uint32_t n_slots   = static_cast<uint32_t>(src0->ne[2]);
        const uint32_t top_k     = static_cast<uint32_t>(ids->ne[0]);
        const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
        const uint32_t n_x_slots = static_cast<uint32_t>(src1->ne[1]);
        uint32_t caps = 0;
        auto tbl = get_ftq_moe_table(ctx, &subctx, cs, buf0, off0, blob_bytes, n_slots, K, N, cache, &caps);
        ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);

        const uint32_t max_wg_y = std::max<uint32_t>(ctx->device->properties.limits.maxComputeWorkGroupCount[1], 1u);
        const uint32_t max_chunk_tokens = std::max<uint32_t>(1u, max_wg_y / top_k);
        const bool allow_w8a8 = (static_cast<uint64_t>(n_tokens) * top_k >= 16u) && (caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u;
        const uint32_t prec_flags = ggml_vk_ftq_prec_flags(f.up, allow_w8a8);

        for (uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk_tokens) {
            const uint32_t ct = std::min(max_chunk_tokens, n_tokens - t0);
            size_t ids_span = 0, x_span = 0, p_span = 0, y_span = 0, r_span = 0;
            GGML_ASSERT(tight_3d_span(sizeof(int32_t), top_k, ids->nb[0], ct, ids->nb[1], 1, 0, &ids_span));
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, n_x_slots, src1->nb[1], ct, src1->nb[2], &x_span));
            GGML_ASSERT(tight_3d_span(sizeof(float), 1, 0, top_k, f.probs->nb[1], ct, f.probs->nb[2], &p_span));
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, ct, f.dst->nb[1], 1, 0, &y_span));
            if (f.residual) {
                GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, ct, f.residual->nb[1], 1, 0, &r_span));
            }
            ftq_moe_routed_op mop{};
            ftq_moe_routed_op_init(&mop);
            mop.n_tokens                  = ct;
            mop.top_k                     = top_k;
            mop.n_x_slots                 = n_x_slots;
            mop.n_logical_experts         = 0u;
            mop.output_mode               = FTQ_MOE_OUT_WEIGHTED_REDUCE;
            mop.x_dtype                   = FTQ_DTYPE_F32;
            mop.y_dtype                   = FTQ_DTYPE_F32;
            mop.prec_flags                = prec_flags;
            mop.ids                       = make_checked_vk_slice(bufi, offi + static_cast<size_t>(t0) * ids->nb[1], ids_span);
            mop.x                         = make_checked_vk_slice(buf1, off1 + static_cast<size_t>(t0) * src1->nb[2], x_span);
            mop.y                         = make_checked_vk_slice(bufd, offd + static_cast<size_t>(t0) * f.dst->nb[1], y_span);
            mop.probs                     = make_checked_vk_slice(bufp, offp + static_cast<size_t>(t0) * f.probs->nb[2], p_span);
            mop.residual                  = f.residual ? make_checked_vk_slice(bufr, offr + static_cast<size_t>(t0) * f.residual->nb[1], r_span) : ftq_buf_null();
            mop.ids_slot_stride_bytes     = static_cast<uint64_t>(ids->nb[0]);
            mop.ids_token_stride_bytes    = static_cast<uint64_t>(ids->nb[1]);
            mop.x_slot_stride_bytes       = static_cast<uint64_t>(src1->nb[1]);
            mop.x_token_stride_bytes      = static_cast<uint64_t>(src1->nb[2]);
            mop.probs_slot_stride_bytes   = static_cast<uint64_t>(f.probs->nb[1]);
            mop.probs_token_stride_bytes  = ct > 1u ? static_cast<uint64_t>(f.probs->nb[2]) : 0ull;
            mop.residual_row_stride_bytes = (f.residual && ct > 1u) ? static_cast<uint64_t>(f.residual->nb[1]) : 0ull;
            mop.y_slot_stride_bytes       = 0ull;
            mop.y_token_stride_bytes      = ct > 1u ? static_cast<uint64_t>(f.dst->nb[1]) : 0ull;

            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
            arg.moe_proj = ftq_proj(tbl.get(), 0u);
            arg.op_desc  = &mop;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(moe_weighted_reduce)");
            if (req.supported == 0u) {
                GGML_ABORT("ftq_op_check(moe_weighted_reduce) unsupported: %s", ftq_strerror(req.reject_reason));
            }
            ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, req.scratch_bytes + req.scratch_align);
            const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
            ftq_vk_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.get(), 0u), &mop), "ftq_moe_routed(weighted_reduce)");
            end_ftq_encoder(ctx, subctx, enc);
        }
        return;
    }

    const bool packed = (f.kind == ggml_vk_ftq_fusion::PACKED_GLU || f.kind == ggml_vk_ftq_fusion::SITU);
    const int64_t out_rows = packed ? (N / 2) : N;

    if (f.up->op == GGML_OP_MUL_MAT) {
        const int64_t B = src1->ne[1];
        uint32_t caps_up = 0, caps_gate = 0;
        auto wt_up = get_ftq_weight(ctx, &subctx, cs, buf0, off0, blob_bytes, K, N, cache, nullptr, &caps_up);
        std::shared_ptr<ftq_weight> wt_gate;
        if (f.gate) {
            vk_buffer bufg = nullptr;
            size_t offg = 0;
            GGML_ASSERT(resolve_tensor_buf(ctx, f.gate->src[0], bufg, offg));
            wt_gate = get_ftq_weight(ctx, &subctx, cs, bufg, offg, f.gate->src[0]->nb[2], K, N, cache, nullptr, &caps_gate);
        }
        ftq_epilogue ep{};
        GGML_ASSERT(vk_ftq_build_epilogue(ctx, f, ep, true, wt_gate.get(), nullptr));

        size_t x_span = 0, y_span = 0;
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, B, src1->nb[1], 1, 0, &x_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(out_rows) * sizeof(float), 1, 0, B, f.dst->nb[1], 1, 0, &y_span));
        const bool allow_w8a8 = (B >= 16) &&
            (caps_up & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u &&
            (!wt_gate || (caps_gate & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u);

        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch              = static_cast<uint32_t>(B);
        lop.x                  = make_checked_vk_slice(buf1, off1, x_span);
        lop.x_row_stride_bytes = B > 1 ? static_cast<uint64_t>(src1->nb[1]) : 0u;
        lop.x_dtype            = FTQ_DTYPE_F32;
        lop.y                  = make_checked_vk_slice(bufd, offd, y_span);
        lop.y_row_stride_bytes = B > 1 ? static_cast<uint64_t>(f.dst->nb[1]) : 0u;
        lop.y_dtype            = FTQ_DTYPE_F32;
        lop.prec_flags         = ggml_vk_ftq_prec_flags(f.up, allow_w8a8);
        lop.epilogue           = &ep;

        ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight  = wt_up.get();
        arg.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(linear_fused)");
        if (req.supported == 0u) {
            GGML_ABORT("ftq_op_check(linear_fused) unsupported: %s", ftq_strerror(req.reject_reason));
        }

        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, req.scratch_bytes + req.scratch_align);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        ftq_vk_check(ftq_linear(fctx, &cmd, wt_up.get(), &lop), "ftq_linear(vulkan_fused)");
        end_ftq_encoder(ctx, subctx, enc);
        return;
    }

    // MoE fused epilogue
    const ggml_tensor * ids = f.up->src[2];
    vk_buffer bufi = nullptr;
    size_t offi = 0;
    GGML_ASSERT(resolve_tensor_buf(ctx, ids, bufi, offi));
    const uint32_t n_slots   = static_cast<uint32_t>(src0->ne[2]);
    const uint32_t top_k     = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
    const uint32_t n_x_slots = static_cast<uint32_t>(src1->ne[1]);
    uint32_t caps_up = 0, caps_gate = 0;
    auto tbl_up = get_ftq_moe_table(ctx, &subctx, cs, buf0, off0, blob_bytes, n_slots, K, N, cache, &caps_up);
    std::shared_ptr<ftq_moe_table> tbl_gate;
    if (f.gate) {
        vk_buffer bufg = nullptr;
        size_t offg = 0;
        GGML_ASSERT(resolve_tensor_buf(ctx, f.gate->src[0], bufg, offg));
        tbl_gate = get_ftq_moe_table(ctx, &subctx, cs, bufg, offg, f.gate->src[0]->nb[2], n_slots, K, N, cache, &caps_gate);
    }
    ftq_epilogue ep{};
    GGML_ASSERT(vk_ftq_build_epilogue(ctx, f, ep, true, nullptr, tbl_gate.get()));

    const uint32_t max_wg_y = std::max<uint32_t>(ctx->device->properties.limits.maxComputeWorkGroupCount[1], 1u);
    const uint32_t max_chunk_tokens = std::max<uint32_t>(1u, max_wg_y / top_k);
    const bool allow_w8a8 = (static_cast<uint64_t>(n_tokens) * top_k >= 16u) &&
        (caps_up & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u &&
        (!tbl_gate || (caps_gate & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u);
    const uint32_t prec_flags = ggml_vk_ftq_prec_flags(f.up, allow_w8a8);
    ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk_tokens) {
        const uint32_t ct = std::min(max_chunk_tokens, n_tokens - t0);
        size_t ids_span = 0, x_span = 0, y_span = 0;
        GGML_ASSERT(tight_3d_span(sizeof(int32_t), top_k, ids->nb[0], ct, ids->nb[1], 1, 0, &ids_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, n_x_slots, src1->nb[1], ct, src1->nb[2], &x_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(out_rows) * sizeof(float), 1, 0, top_k, f.dst->nb[1], ct, f.dst->nb[2], &y_span));

        ftq_epilogue chunk_ep = ep;
        if (chunk_ep.bias_kind == FTQ_BIAS_FULL && t0 > 0) {
            vk_buffer bb = nullptr;
            size_t ob = 0;
            GGML_ASSERT(resolve_tensor_buf(ctx, f.up_bias, bb, ob));
            size_t b_span = 0;
            GGML_ASSERT(tight_3d_span(static_cast<size_t>(out_rows) * sizeof(float), 1, 0, f.up_bias->ne[1], f.up_bias->nb[1], 1, 0, &b_span));
            chunk_ep.bias = make_checked_vk_slice(bb, ob, b_span);
        }

        ftq_moe_routed_op mop{};
        ftq_moe_routed_op_init(&mop);
        mop.n_tokens               = ct;
        mop.top_k                  = top_k;
        mop.n_x_slots              = n_x_slots;
        mop.n_logical_experts      = 0u;
        mop.output_mode            = FTQ_MOE_OUT_SLOTS;
        mop.x_dtype                = FTQ_DTYPE_F32;
        mop.y_dtype                = FTQ_DTYPE_F32;
        mop.prec_flags             = prec_flags;
        mop.ids                    = make_checked_vk_slice(bufi, offi + static_cast<size_t>(t0) * ids->nb[1], ids_span);
        mop.x                      = make_checked_vk_slice(buf1, off1 + static_cast<size_t>(t0) * src1->nb[2], x_span);
        mop.y                      = make_checked_vk_slice(bufd, offd + static_cast<size_t>(t0) * f.dst->nb[2], y_span);
        mop.ids_slot_stride_bytes  = static_cast<uint64_t>(ids->nb[0]);
        mop.ids_token_stride_bytes = static_cast<uint64_t>(ids->nb[1]);
        mop.x_slot_stride_bytes    = static_cast<uint64_t>(src1->nb[1]);
        mop.x_token_stride_bytes   = static_cast<uint64_t>(src1->nb[2]);
        mop.y_slot_stride_bytes    = static_cast<uint64_t>(f.dst->nb[1]);
        mop.y_token_stride_bytes   = static_cast<uint64_t>(f.dst->nb[2]);
        mop.epilogue               = &chunk_ep;

        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
        arg.moe_proj = ftq_proj(tbl_up.get(), 0u);
        arg.op_desc  = &mop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(moe_fused)");
        if (req.supported == 0u) {
            GGML_ABORT("ftq_op_check(moe_fused) unsupported: %s", ftq_strerror(req.reject_reason));
        }

        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, req.scratch_bytes + req.scratch_align);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        ftq_vk_check(ftq_moe_routed(fctx, &cmd, ftq_proj(tbl_up.get(), 0u), &mop), "ftq_moe_routed(vulkan_fused)");
        end_ftq_encoder(ctx, subctx, enc);
    }
}

void ggml_vk_ftq_get_rows(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    FtqVkContextState * cs = get_ctx_state(ctx, true);

    vk_buffer buf0 = nullptr, buf1 = nullptr, bufd = nullptr;
    size_t off0 = 0, off1 = 0, offd = 0;
    GGML_ASSERT(resolve_tensor_buf(ctx, src0, buf0, off0));
    GGML_ASSERT(resolve_tensor_buf(ctx, src1, buf1, off1));
    GGML_ASSERT(resolve_tensor_buf(ctx, dst, bufd, offd));

    const bool cache = cacheable_weight(src0);
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const size_t blob_bytes = static_cast<size_t>(src0->nb[2]);

    const uint32_t ne10 = static_cast<uint32_t>(src1->ne[0]);
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t r2 = std::max<int64_t>(ne11 / ne02, 1);
    const int64_t r3 = std::max<int64_t>(ne12 / ne03, 1);

    if (ne10 == 0 || ne11 == 0 || ne12 == 0) {
        return;
    }

    const bool ids_contig0 = (src1->nb[0] == sizeof(int32_t));
    GGML_ASSERT(ids_contig0);

    std::vector<std::shared_ptr<ftq_weight>> slice_wts;
    std::vector<ftq_format> slice_fmts;
    slice_wts.reserve(static_cast<size_t>(ne02 * ne03));
    slice_fmts.reserve(static_cast<size_t>(ne02 * ne03));
    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            const size_t slice_off0 = off0 + static_cast<size_t>(i02) * src0->nb[2] + static_cast<size_t>(i03) * src0->nb[3];
            ftq_format fmt{};
            slice_wts.push_back(get_ftq_weight(ctx, &subctx, cs, buf0, slice_off0, blob_bytes, K, N, cache, &fmt));
            slice_fmts.push_back(fmt);
        }
    }

    size_t ids_span = 0, dst_span = 0;
    GGML_ASSERT(tight_3d_span(sizeof(int32_t), ne10, src1->nb[0], 1, 0, 1, 0, &ids_span));
    GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, ne10, dst->nb[1], 1, 0, &dst_span));

    bool any_rot_out = false;
    for (const ftq_format & fmt : slice_fmts) {
        if ((fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
            any_rot_out = true;
            break;
        }
    }

    bool needs_f32_decode_fallback = any_rot_out || test_host_fallback();
    if (!needs_f32_decode_fallback) {
        ftq_ctx * fctx = nullptr;
        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, 0u, &fctx);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        for (int64_t i12 = 0; i12 < ne12 && !needs_f32_decode_fallback; ++i12) {
            const int64_t i03 = i12 / r3;
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t i02 = i11 / r2;
                const size_t slice_off1 = off1 + static_cast<size_t>(i11) * src1->nb[1] + static_cast<size_t>(i12) * src1->nb[2];
                const size_t slice_offd = offd + static_cast<size_t>(i11) * dst->nb[2] + static_cast<size_t>(i12) * dst->nb[3];

                auto & wt = slice_wts[static_cast<size_t>(i03 * ne02 + i02)];
                ftq_get_rows_op gop{};
                ftq_get_rows_op_init(&gop);
                gop.row_ids              = make_checked_vk_slice(buf1, slice_off1, ids_span);
                gop.n_rows               = ne10;
                gop.dst                  = make_checked_vk_slice(bufd, slice_offd, dst_span);
                gop.dst_row_stride_bytes = static_cast<uint64_t>(dst->nb[1]);
                gop.dst_dtype            = FTQ_DTYPE_F32;
                gop.flags                = FTQ_GET_ROWS_DEFAULT;

                ftq_status st = ftq_get_rows(fctx, &cmd, wt.get(), &gop);
                if (st == FTQ_ERROR_UNSUPPORTED) {
                    needs_f32_decode_fallback = true;
                    break;
                }
                ftq_vk_check(st, "ftq_get_rows(vulkan)");
            }
        }
        end_ftq_encoder(ctx, subctx, enc);
    }

    if (needs_f32_decode_fallback) {
        const size_t slice_f32_bytes = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);
        const uint64_t total_f32_bytes = static_cast<uint64_t>(ne02 * ne03) * slice_f32_bytes;
        const uint64_t max_ssbo = ctx->device->properties.limits.maxStorageBufferRange;
        const uint64_t align_slack = (ctx->device->properties.limits.minStorageBufferOffsetAlignment > 1u)
            ? (ctx->device->properties.limits.minStorageBufferOffsetAlignment - 1u)
            : 0u;
        const uint64_t max_ssbo_aligned = (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;

        ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);
        size_t dec_ws = 0;
        size_t max_ws_bytes = 0;
        bool decode_ok = !test_host_fallback();
        for (const auto & wt : slice_wts) {
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype            = FTQ_DTYPE_F32;
            dop.domain               = FTQ_DOMAIN_LOGICAL;
            dop.flags                = FTQ_DECODE_DEFAULT;
            dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(float);

            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_DECODE);
            arg.weight  = wt.get();
            arg.op_desc = &dop;

            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(FTQ_OP_DECODE)");
            if (req.supported == 0u) {
                decode_ok = false;
                break;
            }
            GGML_ASSERT(req.scratch_bytes <= SIZE_MAX - req.scratch_align);
            max_ws_bytes = std::max(max_ws_bytes, static_cast<size_t>(req.scratch_bytes));
            if (req.scratch_bytes > 0) {
                dec_ws = std::max(dec_ws, static_cast<size_t>(req.scratch_bytes + req.scratch_align));
            }
        }

        if (decode_ok && total_f32_bytes <= max_ssbo_aligned && max_ws_bytes <= max_ssbo_aligned) {
            if (ctx->prealloc_size_x < total_f32_bytes) {
                ctx->prealloc_size_x = static_cast<size_t>(total_f32_bytes);
                ggml_vk_preallocate_buffers(ctx, subctx);
            }
            ftq_vk_encoder * dec_enc = begin_ftq_encoder(ctx, subctx, cs, dec_ws);
            const ftq_cmd dec_cmd = ftq_cmd_vulkan(dec_enc, ftq_buf_null());
            const VkBuffer vk_pre = static_cast<VkBuffer>(ctx->prealloc_x->buffer);
            for (int64_t s = 0; s < ne02 * ne03; ++s) {
                ftq_decode_op dop{};
                ftq_decode_op_init(&dop);
                dop.dst                  = ftq_buf_vk(vk_pre, static_cast<size_t>(s) * slice_f32_bytes, slice_f32_bytes);
                dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(float);
                dop.dst_dtype            = FTQ_DTYPE_F32;
                dop.domain               = FTQ_DOMAIN_LOGICAL;
                dop.flags                = FTQ_DECODE_DEFAULT;
                ftq_vk_check(
                    ftq_decode(fctx, &dec_cmd, slice_wts[static_cast<size_t>(s)].get(), &dop),
                    "ftq_decode(get_rows_f32)");
            }
            end_ftq_encoder(ctx, subctx, dec_enc);

            std::string tmp_name = "ftq_prealloc_get_rows_f32";
            ggml_backend_vk_buffer_context fake_bctx(ctx->device, vk_buffer(ctx->prealloc_x), tmp_name);
            ggml_backend_buffer fake_buf{};
            fake_buf.buft = &ctx->device->buffer_type;
            fake_buf.context = &fake_bctx;
            fake_buf.size = ctx->prealloc_x->size;

            ggml_tensor src0_f32{};
            src0_f32.type = GGML_TYPE_F32;
            src0_f32.buffer = &fake_buf;
            src0_f32.data = vk_ptr_base;
            src0_f32.ne[0] = K;
            src0_f32.ne[1] = N;
            src0_f32.ne[2] = ne02;
            src0_f32.ne[3] = ne03;
            src0_f32.nb[0] = sizeof(float);
            src0_f32.nb[1] = src0_f32.nb[0] * static_cast<size_t>(K);
            src0_f32.nb[2] = src0_f32.nb[1] * static_cast<size_t>(N);
            src0_f32.nb[3] = src0_f32.nb[2] * static_cast<size_t>(ne02);

            ggml_vk_get_rows(ctx, subctx, &src0_f32, src1, dst);
            ctx->prealloc_x_need_sync = true;
        } else if (decode_ok && slice_f32_bytes <= max_ssbo_aligned && max_ws_bytes <= max_ssbo_aligned) {
            if (ctx->prealloc_size_x < slice_f32_bytes) {
                ctx->prealloc_size_x = slice_f32_bytes;
                ggml_vk_preallocate_buffers(ctx, subctx);
            }
            const VkBuffer vk_pre = static_cast<VkBuffer>(ctx->prealloc_x->buffer);
            std::string tmp_name = "ftq_prealloc_get_rows_f32_slice";
            ggml_backend_vk_buffer_context fake_bctx(ctx->device, vk_buffer(ctx->prealloc_x), tmp_name);
            ggml_backend_buffer fake_buf{};
            fake_buf.buft = &ctx->device->buffer_type;
            fake_buf.context = &fake_bctx;
            fake_buf.size = ctx->prealloc_x->size;

            ggml_tensor src0_f32{};
            src0_f32.type = GGML_TYPE_F32;
            src0_f32.buffer = &fake_buf;
            src0_f32.data = vk_ptr_base;
            src0_f32.ne[0] = K;
            src0_f32.ne[1] = N;
            src0_f32.ne[2] = 1;
            src0_f32.ne[3] = 1;
            src0_f32.nb[0] = sizeof(float);
            src0_f32.nb[1] = src0_f32.nb[0] * static_cast<size_t>(K);
            src0_f32.nb[2] = src0_f32.nb[1] * static_cast<size_t>(N);
            src0_f32.nb[3] = src0_f32.nb[2];

            for (int64_t i03 = 0; i03 < ne03; ++i03) {
                for (int64_t i02 = 0; i02 < ne02; ++i02) {
                    const size_t s = static_cast<size_t>(i03 * ne02 + i02);
                    ftq_vk_encoder * dec_enc = begin_ftq_encoder(ctx, subctx, cs, dec_ws);
                    const ftq_cmd dec_cmd = ftq_cmd_vulkan(dec_enc, ftq_buf_null());
                    ftq_decode_op dop{};
                    ftq_decode_op_init(&dop);
                    dop.dst                  = ftq_buf_vk(vk_pre, 0u, slice_f32_bytes);
                    dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(float);
                    dop.dst_dtype            = FTQ_DTYPE_F32;
                    dop.domain               = FTQ_DOMAIN_LOGICAL;
                    dop.flags                = FTQ_DECODE_DEFAULT;
                    ftq_vk_check(
                        ftq_decode(fctx, &dec_cmd, slice_wts[s].get(), &dop),
                        "ftq_decode(get_rows_slice)");
                    end_ftq_encoder(ctx, subctx, dec_enc);

                    for (int64_t i12 = i03 * r3; i12 < std::min(ne12, (i03 + 1) * r3); ++i12) {
                        for (int64_t i11 = i02 * r2; i11 < std::min(ne11, (i02 + 1) * r2); ++i11) {
                            const size_t rel1 = static_cast<size_t>(i11) * src1->nb[1] + static_cast<size_t>(i12) * src1->nb[2];
                            ggml_tensor src1_v = *src1;
                            src1_v.ne[1] = 1;
                            src1_v.ne[2] = 1;
                            src1_v.ne[3] = 1;
                            src1_v.view_src = const_cast<ggml_tensor *>(src1->view_src ? src1->view_src : src1);
                            src1_v.view_offs = src1->view_offs + rel1;
                            if (src1_v.data != nullptr) {
                                src1_v.data = static_cast<char *>(src1->data) + rel1;
                            }

                            const size_t reld = static_cast<size_t>(i11) * dst->nb[2] + static_cast<size_t>(i12) * dst->nb[3];
                            ggml_tensor dst_v = *dst;
                            dst_v.ne[2] = 1;
                            dst_v.ne[3] = 1;
                            dst_v.view_src = dst->view_src ? dst->view_src : dst;
                            dst_v.view_offs = dst->view_offs + reld;
                            if (dst_v.data != nullptr) {
                                dst_v.data = static_cast<char *>(dst->data) + reld;
                            }

                            ggml_vk_get_rows(ctx, subctx, &src0_f32, &src1_v, &dst_v);
                            ggml_vk_sync_buffers(ctx, subctx);
                        }
                    }
                    ctx->prealloc_x_need_sync = true;
                }
            }
        } else {
            // Single-slice decoded F32 table exceeds maxStorageBufferRange: gather requested rows on host via ftq_get_rows
            sync_ctx_for_host_read(ctx, &subctx);
            ftq_ctx * cpu_ctx = get_host_cpu_ctx();
            const ftq_cmd cpu_cmd = ftq_cmd_cpu(nullptr, nullptr, 0u, ftq_buf_null());
            std::vector<int32_t> ids_host(ne10);
            std::vector<float> out_host(static_cast<size_t>(ne10) * static_cast<size_t>(K));
            for (int64_t i03 = 0; i03 < ne03; ++i03) {
                for (int64_t i02 = 0; i02 < ne02; ++i02) {
                    const size_t slice_off0 = off0 + static_cast<size_t>(i02) * src0->nb[2] + static_cast<size_t>(i03) * src0->nb[3];
                    const auto host = get_host_weight(get_device_state(ctx->device.get(), true), buf0, slice_off0, blob_bytes, K, N, cache);
                    const ftq_weight * host_w = host->weight.get();

                    for (int64_t i12 = i03 * r3; i12 < std::min(ne12, (i03 + 1) * r3); ++i12) {
                        for (int64_t i11 = i02 * r2; i11 < std::min(ne11, (i02 + 1) * r2); ++i11) {
                            const size_t slice_off1 = off1 + static_cast<size_t>(i11) * src1->nb[1] + static_cast<size_t>(i12) * src1->nb[2];
                            const size_t slice_offd = offd + static_cast<size_t>(i11) * dst->nb[2] + static_cast<size_t>(i12) * dst->nb[3];
                            ggml_vk_buffer_read(buf1, slice_off1, ids_host.data(), ids_span);

                            ftq_get_rows_op gop{};
                            ftq_get_rows_op_init(&gop);
                            gop.row_ids              = ftq_buf_ptr(ids_host.data(), static_cast<uint64_t>(ne10) * sizeof(int32_t));
                            gop.n_rows               = ne10;
                            gop.dst                  = ftq_buf_ptr(out_host.data(), static_cast<uint64_t>(ne10) * static_cast<uint64_t>(K) * sizeof(float));
                            gop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(float);
                            gop.dst_dtype            = FTQ_DTYPE_F32;
                            gop.flags                = FTQ_GET_ROWS_DEFAULT;
                            ftq_vk_check(
                                ftq_get_rows(cpu_ctx, &cpu_cmd, host_w, &gop),
                                "ftq_get_rows(host_fallback)");

                            const size_t row_bytes = static_cast<size_t>(K) * sizeof(float);
                            ggml_vk_buffer_write_2d(bufd, slice_offd, out_host.data(), row_bytes, dst->nb[1], row_bytes, ne10);
                        }
                    }
                }
            }
        }
    }
}

void ggml_vk_ftq_mul_mat(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f16_matmul_fn f16_matmul) {
    ggml_tensor * mm_dst = cgraph->nodes[node_idx];
    const ggml_tensor * src0 = mm_dst->src[0];
    const ggml_tensor * src1 = mm_dst->src[1];
    ggml_tensor * out_dst = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];

    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_F32 && out_dst->type == GGML_TYPE_F32);
    FtqVkContextState * cs = get_ctx_state(ctx, true);

    vk_buffer buf0 = nullptr, buf1 = nullptr, bufd = nullptr;
    size_t off0 = 0, off1 = 0, offd = 0;
    GGML_ASSERT(resolve_tensor_buf(ctx, src0, buf0, off0));
    GGML_ASSERT(resolve_tensor_buf(ctx, src1, buf1, off1));
    GGML_ASSERT(resolve_tensor_buf(ctx, out_dst, bufd, offd));

    const bool cache = cacheable_weight(src0);
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t B = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t r2 = std::max<int64_t>(ne12 / ne02, 1);
    const int64_t r3 = std::max<int64_t>(ne13 / ne03, 1);
    const size_t blob_bytes = static_cast<size_t>(src0->nb[2]);

    if (B == 0 || ne12 == 0 || ne13 == 0) {
        return;
    }

    // Check dequant+F16 matmul prefill path
    const FtqPrefillMode pmode = parse_prefill_mode();
    const uint64_t f16_total_bytes =
        static_cast<uint64_t>(K) * static_cast<uint64_t>(N) *
        static_cast<uint64_t>(ne02) * static_cast<uint64_t>(ne03) * sizeof(ggml_fp16_t);
    const size_t min_ssbo_align = ctx->device->properties.limits.minStorageBufferOffsetAlignment;
    const uint64_t max_ssbo = ctx->device->properties.limits.maxStorageBufferRange;
    const uint64_t align_slack = (min_ssbo_align > 1u) ? (min_ssbo_align - 1u) : 0u;
    const uint64_t max_ssbo_aligned = (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;
    const bool offsets_aligned =
        (min_ssbo_align <= 1u) ||
        ((off1 % min_ssbo_align) == 0u && (offd % min_ssbo_align) == 0u);
    const bool dequant_candidate =
        f16_matmul != nullptr &&
        ggml_vk_ftq_allow_fp16(mm_dst) &&
        ctx->num_additional_fused_ops == 0 &&
        ctx->device->fp16 &&
        ggml_vk_dim01_contiguous(src1) &&
        offsets_aligned &&
        f16_total_bytes <= max_ssbo_aligned &&
        (f16_total_bytes % 4u) == 0u &&
        (pmode == FtqPrefillMode::Dequant || (pmode == FtqPrefillMode::Auto && B >= 32));

    bool use_dequant = dequant_candidate;
    std::vector<std::shared_ptr<ftq_weight>> prefill_wts;
    if (dequant_candidate) {
        prefill_wts.reserve(static_cast<size_t>(ne02 * ne03));
        for (int64_t i03 = 0; i03 < ne03; ++i03) {
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const size_t slice_off0 = off0 + static_cast<size_t>(i02) * src0->nb[2] + static_cast<size_t>(i03) * src0->nb[3];
                ftq_format fmt{};
                prefill_wts.push_back(get_ftq_weight(ctx, &subctx, cs, buf0, slice_off0, blob_bytes, K, N, cache, &fmt));
                if ((fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                    use_dequant = false;
                }
            }
        }
    }

    size_t dec_ws = 0;
    if (use_dequant) {
        ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);
        size_t max_ws_bytes = 0;
        for (const auto & wt : prefill_wts) {
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype            = FTQ_DTYPE_F16;
            dop.domain               = FTQ_DOMAIN_LOGICAL;
            dop.flags                = FTQ_DECODE_DEFAULT;
            dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(ggml_fp16_t);

            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_DECODE);
            arg.weight  = wt.get();
            arg.op_desc = &dop;

            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(FTQ_OP_DECODE F16)");
            if (req.supported == 0u) {
                use_dequant = false;
                break;
            }
            GGML_ASSERT(req.scratch_bytes <= SIZE_MAX - req.scratch_align);
            max_ws_bytes = std::max(max_ws_bytes, static_cast<size_t>(req.scratch_bytes));
            if (req.scratch_bytes > 0) {
                dec_ws = std::max(dec_ws, static_cast<size_t>(req.scratch_bytes + req.scratch_align));
            }
        }
        if (max_ws_bytes > max_ssbo_aligned) {
            use_dequant = false;
        }
    }

    if (use_dequant) {
        if (ctx->prealloc_size_x < f16_total_bytes) {
            ctx->prealloc_size_x = static_cast<size_t>(f16_total_bytes);
            ggml_vk_preallocate_buffers(ctx, subctx);
        }

        ftq_ctx * fctx = nullptr;
        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, dec_ws, &fctx);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        const VkBuffer vk_pre = static_cast<VkBuffer>(ctx->prealloc_x->buffer);
        const size_t slice_f16_bytes = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(ggml_fp16_t);

        for (int64_t i03 = 0; i03 < ne03; ++i03) {
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const size_t s = static_cast<size_t>(i03 * ne02 + i02);
                const size_t dst_f16_off = s * slice_f16_bytes;
                ftq_decode_op dop{};
                ftq_decode_op_init(&dop);
                dop.dst                  = ftq_buf_vk(vk_pre, dst_f16_off, slice_f16_bytes);
                dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(ggml_fp16_t);
                dop.dst_dtype            = FTQ_DTYPE_F16;
                dop.domain               = FTQ_DOMAIN_LOGICAL;
                dop.flags                = FTQ_DECODE_DEFAULT;
                ftq_vk_check(
                    ftq_decode(fctx, &cmd, prefill_wts[s].get(), &dop),
                    "ftq_decode(prefill_f16)");
            }
        }
        end_ftq_encoder(ctx, subctx, enc);

        std::string tmp_name = "ftq_prealloc_f16";
        ggml_backend_vk_buffer_context fake_bctx(ctx->device, vk_buffer(ctx->prealloc_x), tmp_name);
        ggml_backend_buffer fake_buf{};
        fake_buf.buft = &ctx->device->buffer_type;
        fake_buf.context = &fake_bctx;
        fake_buf.size = ctx->prealloc_x->size;

        ggml_tensor src0_f16{};
        src0_f16.type = GGML_TYPE_F16;
        src0_f16.buffer = &fake_buf;
        src0_f16.data = vk_ptr_base;
        src0_f16.ne[0] = K;
        src0_f16.ne[1] = N;
        src0_f16.ne[2] = ne02;
        src0_f16.ne[3] = ne03;
        src0_f16.nb[0] = sizeof(ggml_fp16_t);
        src0_f16.nb[1] = src0_f16.nb[0] * static_cast<size_t>(K);
        src0_f16.nb[2] = src0_f16.nb[1] * static_cast<size_t>(N);
        src0_f16.nb[3] = src0_f16.nb[2] * static_cast<size_t>(ne02);

        f16_matmul(ctx, subctx, &src0_f16, src1, out_dst, false);
        ctx->prealloc_x_need_sync = true;
        return;
    }

    size_t x_span = 0, y_span = 0;
    GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, B, src1->nb[1], 1, 0, &x_span));
    GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, B, out_dst->nb[1], 1, 0, &y_span));

    if (prefill_wts.empty()) {
        prefill_wts.reserve(static_cast<size_t>(ne02 * ne03));
        for (int64_t i03 = 0; i03 < ne03; ++i03) {
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const size_t slice_off0 = off0 + static_cast<size_t>(i02) * src0->nb[2] + static_cast<size_t>(i03) * src0->nb[3];
                prefill_wts.push_back(get_ftq_weight(ctx, &subctx, cs, buf0, slice_off0, blob_bytes, K, N, cache));
            }
        }
    }

    uint32_t caps0 = 0;
    if (ne02 == 1 && ne03 == 1) {
        (void) get_ftq_weight(ctx, &subctx, cs, buf0, off0, blob_bytes, K, N, cache, nullptr, &caps0);
    }
    const bool allow_w8a8 = (B >= 16) && (ne02 == 1 && ne03 == 1) && (caps0 & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u;
    const uint32_t prec_flags = ggml_vk_ftq_prec_flags(mm_dst, allow_w8a8);

    ftq_ctx * fctx = nullptr;
    ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, estimate_dense_scratch_bytes(B, K, N), &fctx);
    const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        const int64_t i03 = i13 / r3;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i02 = i12 / r2;
            const size_t slice_off1 = off1 + static_cast<size_t>(i12) * src1->nb[2] + static_cast<size_t>(i13) * src1->nb[3];
            const size_t slice_offd = offd + static_cast<size_t>(i12) * out_dst->nb[2] + static_cast<size_t>(i13) * out_dst->nb[3];

            auto & wt = prefill_wts[static_cast<size_t>(i03 * ne02 + i02)];
            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch              = static_cast<uint32_t>(B);
            lop.x                  = make_checked_vk_slice(buf1, slice_off1, x_span);
            lop.x_row_stride_bytes = static_cast<uint64_t>(src1->nb[1]);
            lop.x_dtype            = FTQ_DTYPE_F32;
            lop.y                  = make_checked_vk_slice(bufd, slice_offd, y_span);
            lop.y_row_stride_bytes = static_cast<uint64_t>(out_dst->nb[1]);
            lop.y_dtype            = FTQ_DTYPE_F32;
            lop.prec_flags         = prec_flags;

            ftq_vk_check(ftq_linear(fctx, &cmd, wt.get(), &lop), "ftq_linear(vulkan)");
        }
    }
    end_ftq_encoder(ctx, subctx, enc);
}

void ggml_vk_ftq_mul_mat_id(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const struct ggml_cgraph * cgraph,
    int node_idx,
    ggml_vk_ftq_f32_mul_mat_id_fn f32_mul_mat_id) {
    ggml_tensor * dst = cgraph->nodes[node_idx];
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_FTQ && src1->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    FtqVkContextState * cs = get_ctx_state(ctx, true);

    vk_buffer buf0 = nullptr, buf1 = nullptr, bufi = nullptr, bufd = nullptr;
    size_t off0 = 0, off1 = 0, offi = 0, offd = 0;
    GGML_ASSERT(resolve_tensor_buf(ctx, src0, buf0, off0));
    GGML_ASSERT(resolve_tensor_buf(ctx, src1, buf1, off1));
    GGML_ASSERT(resolve_tensor_buf(ctx, ids, bufi, offi));
    GGML_ASSERT(resolve_tensor_buf(ctx, dst, bufd, offd));

    const bool cache = cacheable_weight(src0);
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const uint32_t n_slots = static_cast<uint32_t>(src0->ne[2]);
    const uint32_t top_k = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
    const uint32_t n_x_slots = static_cast<uint32_t>(src1->ne[1]);
    const size_t blob_stride = static_cast<size_t>(src0->nb[2]);

    if (n_tokens == 0 || top_k == 0) {
        return;
    }

    FtqVkDeviceState * ds = get_device_state(ctx->device.get(), true);
    bool any_row_tile = false;
    {
        uint8_t hdr64[64];
        for (uint32_t e = 0; e < n_slots; ++e) {
            read_hdr64(ctx, &subctx, ds, buf0, off0 + static_cast<size_t>(e) * blob_stride, hdr64);
            const ftq_blob_layout lay = parse_and_validate_hdr64(
                hdr64, blob_stride, K, N, "FTQ MoE blob", e);
            if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                any_row_tile = true;
            }
        }
    }

    if (any_row_tile) {
        const uint64_t max_ssbo = ctx->device->properties.limits.maxStorageBufferRange;
        const uint64_t align_slack = (ctx->device->properties.limits.minStorageBufferOffsetAlignment > 1u)
            ? (ctx->device->properties.limits.minStorageBufferOffsetAlignment - 1u)
            : 0u;
        const uint64_t max_ssbo_aligned = (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;
        const bool has_native_f32_mmi =
            ctx->device->mul_mat_id_s[GGML_TYPE_F32] ||
            ctx->device->mul_mat_id_m[GGML_TYPE_F32] ||
            ctx->device->mul_mat_id_l[GGML_TYPE_F32];

        const size_t min_align = std::max<size_t>(ctx->device->properties.limits.minStorageBufferOffsetAlignment, 16u);
        auto align_up_sz = [](size_t v, size_t a) -> size_t {
            return ((v + a - 1u) / a) * a;
        };

        const bool x_need_stage = ((off1 % min_align) != 0u);
        const bool y_need_stage = ((offd % min_align) != 0u);
        size_t slice_f32_bytes = 0, total_f32_bytes = 0;
        size_t x_span = 0, y_span = 0;
        size_t buf_need = 0, x_stage_off = 0, y_stage_off = 0;
        bool gpu_f32_ok =
            safe_mul_size(static_cast<size_t>(K), static_cast<size_t>(N), &slice_f32_bytes) &&
            safe_mul_size(slice_f32_bytes, sizeof(float), &slice_f32_bytes) &&
            safe_mul_size(static_cast<size_t>(n_slots), slice_f32_bytes, &total_f32_bytes) &&
            tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, n_x_slots, src1->nb[1], n_tokens, src1->nb[2], &x_span) &&
            tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, top_k, dst->nb[1], n_tokens, dst->nb[2], &y_span);

        if (gpu_f32_ok) {
            buf_need = total_f32_bytes;
            if (x_need_stage) {
                x_stage_off = align_up_sz(buf_need, min_align);
                if (!safe_add_size(x_stage_off, x_span, &buf_need)) {
                    gpu_f32_ok = false;
                }
            }
            if (gpu_f32_ok && y_need_stage) {
                y_stage_off = align_up_sz(buf_need, min_align);
                if (!safe_add_size(y_stage_off, y_span, &buf_need)) {
                    gpu_f32_ok = false;
                }
            }
        }
        if (gpu_f32_ok) {
            gpu_f32_ok =
                (total_f32_bytes <= max_ssbo) &&
                (slice_f32_bytes <= max_ssbo_aligned) &&
                (!x_need_stage || x_span <= max_ssbo_aligned) &&
                (!y_need_stage || y_span <= max_ssbo_aligned) &&
                (f32_mul_mat_id != nullptr) &&
                (n_tokens <= 8u || (has_native_f32_mmi && top_k <= 65536u && n_tokens <= 65536u));
        }

        if (!gpu_f32_ok || test_host_fallback()) {
            sync_ctx_for_host_read(ctx, &subctx);
            ftq_ctx * cpu_ctx = get_host_cpu_ctx();
            const ftq_cmd cpu_cmd = ftq_cmd_cpu(nullptr, nullptr, 0u, ftq_buf_null());
            const size_t ids_row_bytes = static_cast<size_t>(top_k) * sizeof(int32_t);
            const size_t x_row_bytes   = static_cast<size_t>(K) * sizeof(float);
            const size_t y_row_bytes   = static_cast<size_t>(N) * sizeof(float);

            std::vector<int32_t> ids_host(static_cast<size_t>(n_tokens) * top_k);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const size_t src_off = offi + static_cast<size_t>(t) * ids->nb[1];
                int32_t * row_dst = ids_host.data() + static_cast<size_t>(t) * top_k;
                ggml_vk_buffer_read(bufi, src_off, row_dst, ids_row_bytes);
            }

            std::vector<float> x_host(static_cast<size_t>(n_tokens) * n_x_slots * static_cast<size_t>(K));
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                    const size_t src_off = off1 + static_cast<size_t>(t) * src1->nb[2] + static_cast<size_t>(xs) * src1->nb[1];
                    float * row_dst = x_host.data() + (static_cast<size_t>(t) * n_x_slots + xs) * static_cast<size_t>(K);
                    ggml_vk_buffer_read(buf1, src_off, row_dst, x_row_bytes);
                }
            }

            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> expert_pairs(n_slots);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    const int32_t e = ids_host[static_cast<size_t>(t) * top_k + s];
                    if (e >= 0 && static_cast<uint32_t>(e) < n_slots) {
                        expert_pairs[static_cast<uint32_t>(e)].emplace_back(t, s);
                    }
                }
            }

            std::vector<float> y_host(static_cast<size_t>(n_tokens) * top_k * static_cast<size_t>(N), 0.0f);
            std::vector<float> w_blk;

            for (uint32_t e = 0; e < n_slots; ++e) {
                const auto & pairs = expert_pairs[e];
                if (pairs.empty()) {
                    continue;
                }
                const size_t slice_off0 = off0 + static_cast<size_t>(e) * blob_stride;
                const auto host = get_host_weight(ds, buf0, slice_off0, blob_stride, K, N, cache);
                const ftq_weight * host_w = host->weight.get();

                if ((host->fmt.flags & FTQ_FLAG_ROT_OUT_128) == 0u) {
                    w_blk.resize(static_cast<size_t>(64) * static_cast<size_t>(K));
                    for (uint32_t r0 = 0; r0 < static_cast<uint32_t>(N); r0 += 64u) {
                        const uint32_t rc = std::min<uint32_t>(64u, static_cast<uint32_t>(N) - r0);
                        int32_t rids[64];
                        for (uint32_t ri = 0; ri < rc; ++ri) {
                            rids[ri] = static_cast<int32_t>(r0 + ri);
                        }
                        ftq_get_rows_op gop{};
                        ftq_get_rows_op_init(&gop);
                        gop.row_ids              = ftq_buf_ptr(rids, static_cast<uint64_t>(rc) * sizeof(int32_t));
                        gop.n_rows               = rc;
                        gop.dst                  = ftq_buf_ptr(w_blk.data(), static_cast<uint64_t>(rc) * static_cast<uint64_t>(K) * sizeof(float));
                        gop.dst_row_stride_bytes = static_cast<uint64_t>(x_row_bytes);
                        gop.dst_dtype            = FTQ_DTYPE_F32;
                        gop.flags                = FTQ_GET_ROWS_DEFAULT;
                        ftq_vk_check(
                            ftq_get_rows(cpu_ctx, &cpu_cmd, host_w, &gop),
                            "ftq_get_rows(moe_host_fallback)");
                        for (const auto & pr : pairs) {
                            const uint32_t t = pr.first;
                            const uint32_t s = pr.second;
                            const uint32_t xs = s % n_x_slots;
                            const float * xp = x_host.data() + (static_cast<size_t>(t) * n_x_slots + xs) * static_cast<size_t>(K);
                            float * yp = y_host.data() + (static_cast<size_t>(t) * top_k + s) * static_cast<size_t>(N);
                            for (uint32_t ri = 0; ri < rc; ++ri) {
                                const float * wp = w_blk.data() + static_cast<size_t>(ri) * static_cast<size_t>(K);
                                double acc = 0.0;
                                for (int64_t k = 0; k < K; ++k) {
                                    acc += static_cast<double>(wp[k]) * static_cast<double>(xp[k]);
                                }
                                yp[r0 + ri] = static_cast<float>(acc);
                            }
                        }
                    }
                } else {
                    w_blk.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                    ftq_decode_op dop{};
                    ftq_decode_op_init(&dop);
                    dop.dst                  = ftq_buf_ptr(w_blk.data(), static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * sizeof(float));
                    dop.dst_row_stride_bytes = static_cast<uint64_t>(x_row_bytes);
                    dop.dst_dtype            = FTQ_DTYPE_F32;
                    dop.domain               = FTQ_DOMAIN_LOGICAL;
                    dop.flags                = FTQ_DECODE_DEFAULT;
                    ftq_vk_check(
                        ftq_decode(cpu_ctx, &cpu_cmd, host_w, &dop),
                        "ftq_decode(moe_host_fallback)");
                    for (const auto & pr : pairs) {
                        const uint32_t t = pr.first;
                        const uint32_t s = pr.second;
                        const uint32_t xs = s % n_x_slots;
                        const float * xp = x_host.data() + (static_cast<size_t>(t) * n_x_slots + xs) * static_cast<size_t>(K);
                        float * yp = y_host.data() + (static_cast<size_t>(t) * top_k + s) * static_cast<size_t>(N);
                        for (int64_t r = 0; r < N; ++r) {
                            const float * wp = w_blk.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                            double acc = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(wp[k]) * static_cast<double>(xp[k]);
                            }
                            yp[r] = static_cast<float>(acc);
                        }
                    }
                }
            }

            if (dst->nb[1] == y_row_bytes && dst->nb[2] == static_cast<size_t>(top_k) * y_row_bytes) {
                const size_t total_out_bytes = static_cast<size_t>(n_tokens) * top_k * y_row_bytes;
                ggml_vk_buffer_write(bufd, offd, y_host.data(), total_out_bytes);
            } else {
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    for (uint32_t s = 0; s < top_k; ++s) {
                        const size_t dst_off = offd + static_cast<size_t>(t) * dst->nb[2] + static_cast<size_t>(s) * dst->nb[1];
                        const float * src_row = y_host.data() + (static_cast<size_t>(t) * top_k + s) * static_cast<size_t>(N);
                        ggml_vk_buffer_write(bufd, dst_off, src_row, y_row_bytes);
                    }
                }
            }
            return;
        }

        if (cs->moe_decode_buf == nullptr || cs->moe_decode_buf->size < buf_need) {
            if (cs->moe_decode_buf != nullptr) {
                std::lock_guard<std::mutex> clock(cs->mtx);
                cs->inflight.push_back(cs->moe_decode_buf);
                cs->moe_decode_buf.reset();
            }
            cs->moe_decode_buf = ggml_vk_create_buffer_device(ctx->device, buf_need);
        }

        std::vector<std::shared_ptr<ftq_weight>> expert_wts;
        expert_wts.reserve(n_slots);
        for (uint32_t e = 0; e < n_slots; ++e) {
            const size_t slice_off0 = off0 + static_cast<size_t>(e) * blob_stride;
            expert_wts.push_back(get_ftq_weight(ctx, &subctx, cs, buf0, slice_off0, blob_stride, K, N, cache));
        }

        ftq_ctx * fctx = nullptr;
        ftq_vk_encoder * dec_enc = begin_ftq_encoder(ctx, subctx, cs, 0u, &fctx);
        const ftq_cmd dec_cmd = ftq_cmd_vulkan(dec_enc, ftq_buf_null());
        const VkBuffer vk_dec = static_cast<VkBuffer>(cs->moe_decode_buf->buffer);
        for (uint32_t e = 0; e < n_slots; ++e) {
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst                  = ftq_buf_vk(vk_dec, static_cast<size_t>(e) * slice_f32_bytes, slice_f32_bytes);
            dop.dst_row_stride_bytes = static_cast<uint64_t>(K) * sizeof(float);
            dop.dst_dtype            = FTQ_DTYPE_F32;
            dop.domain               = FTQ_DOMAIN_LOGICAL;
            dop.flags                = FTQ_DECODE_DEFAULT;
            ftq_vk_check(
                ftq_decode(fctx, &dec_cmd, expert_wts[e].get(), &dop),
                "ftq_decode(moe_row_tile)");
        }
        end_ftq_encoder(ctx, subctx, dec_enc);

        if (x_need_stage) {
            ggml_vk_buffer_copy_async(subctx, cs->moe_decode_buf, x_stage_off, buf1, off1, x_span);
            ggml_vk_sync_buffers(ctx, subctx);
        }

        std::string tmp_name = "ftq_moe_row_tile_f32";
        ggml_backend_vk_buffer_context fake_bctx(ctx->device, vk_buffer(cs->moe_decode_buf), tmp_name);
        ggml_backend_buffer fake_buf{};
        fake_buf.buft = &ctx->device->buffer_type;
        fake_buf.context = &fake_bctx;
        fake_buf.size = cs->moe_decode_buf->size;

        ggml_tensor src0_f32{};
        src0_f32.type = GGML_TYPE_F32;
        src0_f32.buffer = &fake_buf;
        src0_f32.data = vk_ptr_base;
        src0_f32.ne[0] = K;
        src0_f32.ne[1] = N;
        src0_f32.ne[2] = n_slots;
        src0_f32.ne[3] = 1;
        src0_f32.nb[0] = sizeof(float);
        src0_f32.nb[1] = src0_f32.nb[0] * static_cast<size_t>(K);
        src0_f32.nb[2] = src0_f32.nb[1] * static_cast<size_t>(N);
        src0_f32.nb[3] = src0_f32.nb[2] * static_cast<size_t>(n_slots);

        ggml_tensor src1_stage = *src1;
        const ggml_tensor * src1_use = src1;
        if (x_need_stage) {
            src1_stage.buffer = &fake_buf;
            src1_stage.view_src = nullptr;
            src1_stage.view_offs = 0;
            src1_stage.data = static_cast<uint8_t *>(vk_ptr_base) + x_stage_off;
            src1_use = &src1_stage;
        }

        ggml_tensor dst_stage = *dst;
        ggml_tensor * dst_use = dst;
        if (y_need_stage) {
            dst_stage.buffer = &fake_buf;
            dst_stage.view_src = nullptr;
            dst_stage.view_offs = 0;
            dst_stage.data = static_cast<uint8_t *>(vk_ptr_base) + y_stage_off;
            dst_use = &dst_stage;
        }

        GGML_ASSERT(n_tokens <= 8u || (top_k <= 65536u && n_tokens <= 65536u));
        f32_mul_mat_id(ctx, subctx, &src0_f32, src1_use, ids, dst_use);

        if (y_need_stage) {
            ggml_vk_sync_buffers(ctx, subctx);
            const size_t row_bytes = static_cast<size_t>(N) * sizeof(float);
            if (dst->nb[1] == row_bytes && dst->nb[2] == static_cast<size_t>(top_k) * row_bytes) {
                ggml_vk_buffer_copy_async(subctx, bufd, offd, cs->moe_decode_buf, y_stage_off, y_span);
            } else {
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    for (uint32_t s = 0; s < top_k; ++s) {
                        const size_t rel = static_cast<size_t>(t) * dst->nb[2] + static_cast<size_t>(s) * dst->nb[1];
                        ggml_vk_buffer_copy_async(subctx, bufd, offd + rel, cs->moe_decode_buf, y_stage_off + rel, row_bytes);
                    }
                }
            }
            ggml_vk_sync_buffers(ctx, subctx);
        }
        return;
    }

    uint32_t moe_caps = 0;
    auto tbl = get_ftq_moe_table(ctx, &subctx, cs, buf0, off0, blob_stride, n_slots, K, N, cache, &moe_caps);
    ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);

    const uint32_t max_wg_y = std::max<uint32_t>(ctx->device->properties.limits.maxComputeWorkGroupCount[1], 1u);
    const uint32_t max_chunk_tokens = std::max<uint32_t>(1u, max_wg_y / top_k);
    const bool allow_w8a8 = (static_cast<uint64_t>(n_tokens) * top_k >= 16u) && (moe_caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u;
    const uint32_t prec_flags = ggml_vk_ftq_prec_flags(dst, allow_w8a8);

    ftq_moe_routed_op mop{};
    ftq_moe_routed_op_init(&mop);
    mop.n_tokens               = std::min(n_tokens, max_chunk_tokens);
    mop.top_k                  = top_k;
    mop.n_x_slots              = n_x_slots;
    mop.n_logical_experts      = 0u;
    mop.output_mode            = FTQ_MOE_OUT_SLOTS;
    mop.x_dtype                = FTQ_DTYPE_F32;
    mop.y_dtype                = FTQ_DTYPE_F32;
    mop.prec_flags             = prec_flags;
    mop.ids_slot_stride_bytes  = static_cast<uint64_t>(ids->nb[0]);
    mop.ids_token_stride_bytes = static_cast<uint64_t>(ids->nb[1]);
    mop.x_slot_stride_bytes    = static_cast<uint64_t>(src1->nb[1]);
    mop.x_token_stride_bytes   = static_cast<uint64_t>(src1->nb[2]);
    mop.y_slot_stride_bytes    = static_cast<uint64_t>(dst->nb[1]);
    mop.y_token_stride_bytes   = static_cast<uint64_t>(dst->nb[2]);

    ftq_op_check_arg arg{};
    ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
    arg.moe_proj = ftq_proj(tbl.get(), 0u);
    arg.op_desc  = &mop;

    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    ftq_vk_check(ftq_op_check(fctx, &arg, &req), "ftq_op_check(FTQ_OP_MOE_ROUTED)");
    if (req.supported == 0u) {
        GGML_ABORT("ftq_op_check(FTQ_OP_MOE_ROUTED) unsupported: %s", ftq_strerror(req.reject_reason));
    }

    for (uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk_tokens) {
        const uint32_t chunk_tokens = std::min(max_chunk_tokens, n_tokens - t0);
        mop.n_tokens = chunk_tokens;

        const size_t chunk_offi = offi + static_cast<size_t>(t0) * ids->nb[1];
        const size_t chunk_off1 = off1 + static_cast<size_t>(t0) * src1->nb[2];
        const size_t chunk_offd = offd + static_cast<size_t>(t0) * dst->nb[2];

        size_t ids_span = 0, x_span = 0, y_span = 0;
        GGML_ASSERT(tight_3d_span(sizeof(int32_t), top_k, ids->nb[0], chunk_tokens, ids->nb[1], 1, 0, &ids_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(K) * sizeof(float), 1, 0, n_x_slots, src1->nb[1], chunk_tokens, src1->nb[2], &x_span));
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, top_k, dst->nb[1], chunk_tokens, dst->nb[2], &y_span));

        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, req.scratch_bytes + req.scratch_align);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
        mop.ids = make_checked_vk_slice(bufi, chunk_offi, ids_span);
        mop.x   = make_checked_vk_slice(buf1, chunk_off1, x_span);
        mop.y   = make_checked_vk_slice(bufd, chunk_offd, y_span);

        ftq_vk_check(
            ftq_moe_routed(fctx, &cmd, ftq_proj(tbl.get(), 0u), &mop),
            "ftq_moe_routed(vulkan)");
        end_ftq_encoder(ctx, subctx, enc);
    }
}

// Another context may read the old bytes between command recording and submission.
// Keep those reads transient until all writers to the buffer have synchronized.
void ggml_vk_ftq_pending_write(ggml_backend_vk_context * ctx, VkBuffer buf, const ggml_tensor * dst) {
    // A loader may assign WEIGHTS after recording its upload.
    const auto * base = dst->view_src ? dst->view_src : dst;
    if (base->buffer && ggml_backend_buffer_is_vk(base->buffer)) {
        auto * ds = get_device_state(ctx->device.get(), true);
        std::lock_guard<std::mutex> lock(ds->mtx);
        ds->pending[ctx].insert(buf);
    }
}

void ggml_vk_ftq_writes_complete(ggml_backend_vk_context * ctx) {
    if (auto * ds = get_device_state(ctx->device.get(), false)) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        ds->pending.erase(ctx);
    }
}

void ggml_vk_ftq_graph_cleanup(ggml_backend_vk_context * ctx) {
    if (!ctx) {
        return;
    }
    if (FtqVkContextState * cs = get_ctx_state(ctx, false)) {
        std::lock_guard<std::mutex> lock(cs->mtx);
        if (cs->encoder != nullptr) {
            ftq_vk_encoder_retire(cs->encoder);
        }
        cs->inflight.clear();
    }
    if (ctx->device != nullptr) {
        if (FtqVkDeviceState * ds = get_device_state(ctx->device.get(), false)) {
            std::lock_guard<std::mutex> lock(ds->mtx);
            ds->retired_garbage.clear();
        }
    }
}

void ggml_vk_ftq_context_cleanup(ggml_backend_vk_context * ctx) {
    if (!ctx) {
        return;
    }
    ggml_vk_ftq_writes_complete(ctx);
    std::unique_ptr<FtqVkContextState> cs;
    {
        std::lock_guard<std::mutex> lock(states_mtx());
        auto & map = ctx_states();
        auto it = map.find(ctx);
        if (it == map.end()) {
            return;
        }
        cs = std::move(it->second);
        map.erase(it);
    }
    if (cs->encoder != nullptr) {
        ftq_vk_encoder_retire(cs->encoder);
        ftq_vk_encoder_destroy(cs->encoder);
        cs->encoder = nullptr;
    }
    cs->inflight.clear();
    if (cs->scratch != nullptr) {
        ggml_vk_destroy_buffer(cs->scratch);
    }
    if (cs->moe_decode_buf != nullptr) {
        ggml_vk_destroy_buffer(cs->moe_decode_buf);
    }
}

void ggml_vk_ftq_device_cleanup(vk_device_struct * device) {
    if (!device) {
        return;
    }
    std::unique_ptr<FtqVkDeviceState> ds;
    {
        std::lock_guard<std::mutex> lock(states_mtx());
        auto & map = dev_states();
        auto it = map.find(device);
        if (it == map.end()) {
            return;
        }
        ds = std::move(it->second);
        map.erase(it);
    }
    ds->pending.clear();
    ds->host_weights.clear();
    ds->host_bytes = 0;
    ds->tensors.clear();
    ds->moe_tables.clear();
    ds->headers.clear();
    ds->retired_garbage.clear();
    if (ds->ftq_ctx_handle != nullptr) {
        ftq_ctx_destroy(ds->ftq_ctx_handle);
        ds->ftq_ctx_handle = nullptr;
    }
}

void ggml_vk_ftq_on_set_tensor(
    const vk_device_struct * device,
    VkBuffer buf,
    size_t dev_write_off,
    const ggml_tensor * tensor,
    size_t tensor_base_dev_off,
    const void * host_data,
    size_t size) {
    if (buf == VK_NULL_HANDLE || size == 0 || device == nullptr) {
        return;
    }
    FtqVkDeviceState * ds = get_device_state(device, tensor && tensor->type == GGML_TYPE_FTQ);
    if (!ds) {
        return;
    }
    std::lock_guard<std::mutex> lock(ds->mtx);
    evict_range_locked(ds, buf, dev_write_off, size);
    record_header_bytes_locked(ds, buf, dev_write_off, tensor, tensor_base_dev_off, host_data, size);
}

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
    size_t stride_data) {
    if (buf == VK_NULL_HANDLE || size == 0 || n_copies == 0 || device == nullptr) {
        return;
    }
    FtqVkDeviceState * ds = get_device_state(device, tensor && tensor->type == GGML_TYPE_FTQ);
    if (!ds) {
        return;
    }
    std::lock_guard<std::mutex> lock(ds->mtx);
    const uint8_t * hsrc = static_cast<const uint8_t *>(host_data);
    for (size_t i = 0; i < n_copies; ++i) {
        const size_t woff = dev_write_off + i * stride_tensor;
        evict_range_locked(ds, buf, woff, size);
        if (hsrc != nullptr) {
            record_header_bytes_locked(ds, buf, woff, tensor, tensor_base_dev_off, hsrc + i * stride_data, size);
        }
    }
}

void ggml_vk_ftq_on_memset_tensor(const vk_device_struct * device, VkBuffer buf, size_t dev_off, size_t size) {
    if (buf == VK_NULL_HANDLE || size == 0 || device == nullptr) {
        return;
    }
    if (FtqVkDeviceState * ds = get_device_state(device, false)) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        evict_range_locked(ds, buf, dev_off, size);
    }
}

void ggml_vk_ftq_on_buffer_copy(
    const vk_device_struct * device,
    VkBuffer dst_buf,
    size_t dst_off,
    VkBuffer src_buf,
    size_t src_off,
    size_t size) {
    if (dst_buf == VK_NULL_HANDLE || size == 0 || device == nullptr) {
        return;
    }
    if (FtqVkDeviceState * ds = get_device_state(device, false)) {
        std::lock_guard<std::mutex> lock(ds->mtx);
        std::vector<std::pair<size_t, SidecarHeader>> propagated;
        if (src_buf != VK_NULL_HANDLE && size >= 64u) {
            auto sit = ds->headers.find(src_buf);
            if (sit != ds->headers.end()) {
                for (auto it = sit->second.lower_bound(src_off); it != sit->second.end(); ++it) {
                    const size_t h_off = it->first;
                    if (h_off - src_off > size - 64u) {
                        break;
                    }
                    if (it->second.valid_mask == UINT64_MAX) {
                        propagated.emplace_back(dst_off + (h_off - src_off), it->second);
                    }
                }
            }
        }
        evict_range_locked(ds, dst_buf, dst_off, size);
        if (!propagated.empty()) {
            auto & dst_map = ds->headers[dst_buf];
            for (const auto & item : propagated) {
                dst_map[item.first] = item.second;
            }
        }
    }
}

void ggml_vk_ftq_on_buffer_destroy(const vk_device_struct * device, VkBuffer buf) {
    if (buf == VK_NULL_HANDLE || device == nullptr) {
        return;
    }
    if (FtqVkDeviceState * ds = get_device_state(device, false)) {
        std::lock_guard<std::mutex> lock(ds->mtx);
#ifdef GGML_FTQ_TEST_HOST
        // Simulate a cancelled writer without freeing a buffer in use by the GPU.
        if (test_host_fallback()) {
            ds->pending[nullptr].insert(buf);
        }
#endif
        // Vulkan may reuse this handle before the next writer synchronization.
        for (auto it = ds->pending.begin(); it != ds->pending.end(); ) {
            it->second.erase(buf);
            if (it->second.empty()) {
                it = ds->pending.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = ds->host_weights.begin(); it != ds->host_weights.end(); ) {
            if (it->first.buf == buf) {
                ds->host_bytes -= it->first.size;
                it = ds->host_weights.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = ds->tensors.begin(); it != ds->tensors.end(); ) {
            if (it->first.buf == buf) {
                ds->retired_garbage.push_back(it->second.handle);
                it = ds->tensors.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = ds->moe_tables.begin(); it != ds->moe_tables.end(); ) {
            if (it->first.buf == buf) {
                ds->retired_garbage.push_back(it->second.handle);
                it = ds->moe_tables.erase(it);
            } else {
                ++it;
            }
        }
        ds->headers.erase(buf);
#ifdef GGML_FTQ_TEST_HOST
        GGML_ASSERT(ds->pending.count(nullptr) == 0 && "destroyed buffer retained by pending writer");
#endif
    }
}

#endif // GGML_USE_FTQ
