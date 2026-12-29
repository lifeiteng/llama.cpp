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
    ftq_format fmt{};
};

struct MoeEntry {
    std::shared_ptr<ftq_moe_table> handle;
    int64_t    cols = 0;
    int64_t    rows = 0;
    size_t     span = 0;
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
    ftq_format * out_fmt = nullptr) {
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

    std::shared_ptr<ftq_weight> handle(raw, ftq_weight_destroy);
    if (cache) {
        ds->tensors[key] = TensorEntry{handle, expected_cols, expected_rows, blob_bytes, lay.fmt};
    }
    if (out_fmt) {
        *out_fmt = lay.fmt;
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
    bool cache) {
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

    std::shared_ptr<ftq_moe_table> handle(raw, ftq_moe_table_destroy);
    if (cache) {
        ds->moe_tables[key] = MoeEntry{handle, expected_cols, expected_rows, total_span, first_fmt};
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

static uint32_t ggml_vk_ftq_prec_flags(const ggml_tensor * op) {
    return (ggml_prec_get_src(op, 1) == GGML_PREC_F32) ? FTQ_PREC_F32 : FTQ_PREC_ALLOW_FP16;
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
    if (prec_src1 == GGML_PREC_BF16 || prec_src1 == GGML_PREC_F32) {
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
    const ggml_tensor * base = cgraph->nodes[node_idx];
    if (!base || !base->src[0] || base->src[0]->type != GGML_TYPE_FTQ) {
        return true;
    }
    // Only fuse single MUL_MAT + ADD when bias shape/layout matches FTQ epilogue
    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_ADD) {
        const ggml_tensor * mm = base;
        const ggml_tensor * add = cgraph->nodes[node_idx + 1];
        const ggml_tensor * bias = (add->src[0] == mm) ? add->src[1] : add->src[0];
        if (add->src[0] != mm && add->src[1] != mm) {
            return false;
        }
        if (bias->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
            return false;
        }
        if (mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1 ||
            mm->src[1]->ne[2] != 1 || mm->src[1]->ne[3] != 1) {
            return false;
        }
        if (!ggml_are_same_shape(mm, bias) || !ggml_are_same_shape(mm, add)) {
            return false;
        }
        if (bias->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) ||
            (bias->nb[1] & 3u) != 0u || (add->nb[1] & 3u) != 0u) {
            return false;
        }
        if (bias->nb[1] < static_cast<size_t>(bias->ne[0]) * sizeof(float) ||
            add->nb[1] < static_cast<size_t>(add->ne[0]) * sizeof(float)) {
            return false;
        }
        if (ctx && ctx->device) {
            const uint64_t max_ssbo = ctx->device->properties.limits.maxStorageBufferRange;
            const uint64_t align_slack = (ctx->device->properties.limits.minStorageBufferOffsetAlignment > 1u)
                ? (ctx->device->properties.limits.minStorageBufferOffsetAlignment - 1u)
                : 0u;
            const uint64_t max_ssbo_aligned = (max_ssbo > align_slack) ? (max_ssbo - align_slack) : 0u;
            size_t b_span = 0, y_span = 0;
            if (!tight_3d_span(static_cast<size_t>(bias->ne[0]) * sizeof(float), 1, 0, bias->ne[1], bias->nb[1], 1, 0, &b_span) ||
                b_span > max_ssbo_aligned) {
                return false;
            }
            if (!tight_3d_span(static_cast<size_t>(add->ne[0]) * sizeof(float), 1, 0, add->ne[1], add->nb[1], 1, 0, &y_span) ||
                y_span > max_ssbo_aligned) {
                return false;
            }
        }
        return true;
    }
    return false;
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

    const uint32_t prec_flags = ggml_vk_ftq_prec_flags(mm_dst);
    const bool has_add_fusion = (ctx->num_additional_fused_ops == 1 && cgraph->nodes[node_idx + 1]->op == GGML_OP_ADD);

    if (has_add_fusion) {
        const ggml_tensor * add = cgraph->nodes[node_idx + 1];
        const ggml_tensor * bias = (add->src[0] == mm_dst) ? add->src[1] : add->src[0];
        vk_buffer bufb = nullptr;
        size_t offb = 0;
        GGML_ASSERT(resolve_tensor_buf(ctx, bias, bufb, offb));
        size_t b_span = 0;
        GGML_ASSERT(tight_3d_span(static_cast<size_t>(N) * sizeof(float), 1, 0, B, bias->nb[1], 1, 0, &b_span));

        auto wt = get_ftq_weight(ctx, &subctx, cs, buf0, off0, blob_bytes, K, N, cache);
        ftq_ctx * fctx = nullptr;
        ftq_vk_encoder * enc = begin_ftq_encoder(ctx, subctx, cs, estimate_dense_scratch_bytes(B, K, N), &fctx);
        const ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op                = FTQ_GLU_NONE;
        ep.bias_kind             = FTQ_BIAS_FULL;
        ep.bias                  = make_checked_vk_slice(bufb, offb, b_span);
        ep.bias_row_stride_bytes = static_cast<uint64_t>(bias->nb[1]);

        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch              = static_cast<uint32_t>(B);
        lop.x                  = make_checked_vk_slice(buf1, off1, x_span);
        lop.x_row_stride_bytes = static_cast<uint64_t>(src1->nb[1]);
        lop.x_dtype            = FTQ_DTYPE_F32;
        lop.y                  = make_checked_vk_slice(bufd, offd, y_span);
        lop.y_row_stride_bytes = static_cast<uint64_t>(out_dst->nb[1]);
        lop.y_dtype            = FTQ_DTYPE_F32;
        lop.prec_flags         = prec_flags;
        lop.epilogue           = &ep;

        ftq_vk_check(ftq_linear(fctx, &cmd, wt.get(), &lop), "ftq_linear(vulkan+add)");
        end_ftq_encoder(ctx, subctx, enc);
        return;
    }

    if (prefill_wts.empty()) {
        prefill_wts.reserve(static_cast<size_t>(ne02 * ne03));
        for (int64_t i03 = 0; i03 < ne03; ++i03) {
            for (int64_t i02 = 0; i02 < ne02; ++i02) {
                const size_t slice_off0 = off0 + static_cast<size_t>(i02) * src0->nb[2] + static_cast<size_t>(i03) * src0->nb[3];
                prefill_wts.push_back(get_ftq_weight(ctx, &subctx, cs, buf0, slice_off0, blob_bytes, K, N, cache));
            }
        }
    }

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

    auto tbl = get_ftq_moe_table(ctx, &subctx, cs, buf0, off0, blob_stride, n_slots, K, N, cache);
    ftq_ctx * fctx = get_or_create_vk_ftq_ctx(ctx->device);

    const uint32_t max_wg_y = std::max<uint32_t>(ctx->device->properties.limits.maxComputeWorkGroupCount[1], 1u);
    const uint32_t max_chunk_tokens = std::max<uint32_t>(1u, max_wg_y / top_k);
    const uint32_t prec_flags = ggml_vk_ftq_prec_flags(dst);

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
