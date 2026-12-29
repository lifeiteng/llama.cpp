#pragma once

#include "ggml-backend.h"
#include <ftq/ftq.h>

#include <map>
#include <memory>
#include <mutex>
#include <tuple>

// Each entry borrows the blob from its weight buffer. Concurrent readers
// share the first bind, even when they visit different experts in one op.
struct ggml_ftq_cpu_cache {
    struct entry {
        std::once_flag once;
        std::shared_ptr<ftq_weight> weight;
        ftq_weight_info info{};
    };

    std::mutex mutex;
    std::map<std::tuple<uintptr_t, uintptr_t, size_t>, entry> entries;
};

GGML_API std::shared_ptr<ggml_ftq_cpu_cache> ggml_ftq_cpu_cache_for(ggml_backend_buffer_t buffer);
