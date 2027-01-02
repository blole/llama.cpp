#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <condition_variable>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // implemented, but pipeline parallelism, which this turns on, is not
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
        props->caps.fast_async_host_input = props->caps.fast_async_host_input && tmp_props.caps.fast_async_host_input;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

// false for a ggml_internal_cache_fill of rows with a split that the devices cannot copy by slices
static bool ggml_backend_meta_supports_cache_fill(const ggml_tensor * op);

// true if device j leaves out op, a ggml_internal_cache_fill or ggml_internal_host_lookup, because it has no part of the rows
static bool ggml_backend_meta_skips_cache_op(const ggml_tensor * op, size_t j);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    if (!ggml_backend_meta_supports_cache_fill(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    for (size_t j = 0; j < meta_dev_ctx->simple_devs.size(); j++) {
        if (!ggml_backend_dev_supports_op(meta_dev_ctx->simple_devs[j], op) && !ggml_backend_meta_skips_cache_op(op, j)) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    // only expert matmuls: the scheduler's copies of other host weights are mirrored, each device would compute all of the op
    if (op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    // a device without a part of the experts gets no upload, so it has no say
    ggml_backend_meta_split_state split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    if (op->src[0] != nullptr) {
        split_state = meta_dev_ctx->get_split_state(op->src[0], meta_dev_ctx->get_split_state_ud);
    }
    const size_t n_devs = meta_dev_ctx->simple_devs.size();
    auto has_part = [&](size_t j) {
        if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS) {
            return true;
        }
        for (size_t s = 0; s < split_state.n_segments; s++) {
            if (split_state.ne[s*n_devs + j] > 0) {
                return true;
            }
        }
        return false;
    };
    for (size_t j = 0; j < n_devs; j++) {
        if (has_part(j) && !ggml_backend_dev_offload_op(meta_dev_ctx->simple_devs[j], op)) {
            return false;
        }
    }
    return true;
}

// one event per simple device
struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_ptr> simple_events;
};

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    auto ctx = std::make_unique<ggml_backend_meta_event_context>();
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ctx->simple_events.emplace_back(ggml_backend_event_new(simple_dev));
        if (!ctx->simple_events.back()) {
            return nullptr;
        }
    }
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ ctx.release(),
    };
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    delete (ggml_backend_meta_event_context *) event->context;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    for (const auto & simple_event : ((ggml_backend_meta_event_context *) event->context)->simple_events) {
        ggml_backend_event_synchronize(simple_event.get());
    }
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ ggml_backend_meta_device_offload_op,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static bool ggml_backend_meta_expert_copy_name(const struct ggml_tensor * tensor, std::string & weight);

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    // the scheduler's copies of the experts are split, every device only needs room for the largest slice
    std::string weight_name;
    if (ggml_backend_meta_expert_copy_name(tensor, weight_name)) {
        const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) ggml_backend_buft_get_device(buft)->context;
        ggml_tensor weight = *tensor;
        ggml_set_name(&weight, weight_name.c_str());
        const ggml_backend_meta_split_state split_state = dev_ctx->get_split_state(&weight, dev_ctx->get_split_state_ud);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) {
            size_t max_alloc_size = 0;
            for (size_t j = 0; j < n_simple_bufts; j++) {
                ggml_tensor slice = *tensor;
                slice.ne[split_state.axis] = 0;
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    slice.ne[split_state.axis] += split_state.ne[s*n_simple_bufts + j] * split_state.nr[s];
                }
                slice.nb[1] = ggml_row_size(slice.type, slice.ne[0]);
                slice.nb[2] = slice.nb[1]*slice.ne[1];
                slice.nb[3] = slice.nb[2]*slice.ne[2];
                max_alloc_size = std::max(max_alloc_size, ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, j), &slice));
            }
            return max_alloc_size;
        }
    }

    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 2 "compute" containers to hold external views, works correctly for llama.cpp.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[2];
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    // Changes when the tensors of the current "compute" container are no longer the current ones, also when the buffer is freed.
    std::shared_ptr<uint64_t> stc_epoch = std::make_shared<uint64_t>(0);
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container & stc_compute_0,
            ggml_backend_meta_simple_tensor_container & stc_compute_1,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute{std::move(stc_compute_0), std::move(stc_compute_1)} {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ~ggml_backend_meta_buffer_context() {
        ++*stc_epoch;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    auto it = stc.simple_tensors.find(tensor);
    if (it == stc.simple_tensors.end()) {
        return nullptr;
    }
    return it->second[index];
}

// ggml_internal_cache_fill copies rows from host memory to the rows of src[1], each device copies its slice of them
static bool ggml_backend_meta_is_cache_fill(const struct ggml_tensor * tensor) {
    const char * id = ggml_internal_op_id(tensor);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// ggml_internal_host_lookup takes the rows that it is for as src[1], and gives the same list on every device that has a part of them
static bool ggml_backend_meta_is_host_lookup(const struct ggml_tensor * tensor) {
    const char * id = ggml_internal_op_id(tensor);
    return id != nullptr && strcmp(id, "ggml_internal_host_lookup") == 0;
}

// the scheduler copies host weights to compute buffers as "<backend>#<weight>#<copy>"
// experts are split like the weight, so that each device only gets and computes its slice, other weights are mirrored
static bool ggml_backend_meta_expert_copy_name(const struct ggml_tensor * tensor, std::string & weight) {
    if (tensor->op != GGML_OP_NONE || tensor->view_src != nullptr) {
        return false;
    }
    static const std::string suffix = "_exps.weight";
    const std::string name = tensor->name;
    const size_t first = name.find('#');
    const size_t last  = name.rfind('#');
    if (first == std::string::npos || last <= first + suffix.size()) {
        return false;
    }
    weight = name.substr(first + 1, last - first - 1);
    return weight.size() > suffix.size() && weight.compare(weight.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            // each device concatenates its own slices, both sources have to be split in the same ratio (checked below)
            return {concat_axis, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    // a singleton dimension cannot be split, the slices are in the one below it
                    while (dim > 0 && tensor->ne[dim] == 1 && tensor->src[0]->ne[axis] != 1) {
                        dim--;
                    }
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented: node=%s src=%s axis=%d", tensor->name, tensor->src[0]->name, axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        std::string weight_name;
        const bool is_expert_copy = ggml_backend_meta_expert_copy_name(tensor, weight_name);
        if ((ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) || is_expert_copy) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_tensor weight = *tensor;
            if (is_expert_copy) {
                ggml_set_name(&weight, weight_name.c_str());
            }
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(&weight, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        if (tensor->op == GGML_OP_NONE) {
            if (tensor->view_src != nullptr) {
                // full-tensor view created with ggml_view_tensor (including scheduler alloc_dep nodes),
                // transparent for the split state regardless of any dummy src[] entries
                return ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        if (ggml_backend_meta_is_cache_fill(tensor) || ggml_backend_meta_is_host_lookup(tensor)) {
            // the result is the list of the copies in place, the same on every device
            return ggml_backend_meta_get_split_state(stc, tensor->src[0], assume_sync);
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                GGML_ABORT("unknown split state: node=%s (%s) src%zu=%s (%s) ne=[%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "]",
                    tensor->name, ggml_op_desc(tensor), i, tensor->src[i]->name, ggml_op_desc(tensor->src[i]),
                    tensor->src[i]->ne[0], tensor->src[i]->ne[1], tensor->src[i]->ne[2], tensor->src[i]->ne[3]);
            }
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_TOP_K: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                    GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    // After the cache was cleared, the states of all the nodes before this one can be missing. With thousands of nodes
    // the recursion through the sources would overflow the stack, so the missing ones are calculated from the first on.
    auto is_cached = [](const ggml_tensor * t, bool sync) {
        const auto & cache = ((const ggml_backend_meta_buffer_context *) t->buffer->context)->split_state_cache;
        const auto it = cache.find(std::make_pair(t, sync));
        return it != cache.end() && memcmp(it->second.second, (const char *) t, sizeof(it->second.second)) == 0;
    };
    if (!is_cached(tensor, assume_sync)) {
        std::vector<const ggml_tensor *> todo;
        // the tensors that calculate_split_state() asks for
        auto push_missing = [&](const ggml_tensor * t) {
            const size_t n_before = todo.size();
            auto push = [&](const ggml_tensor * src) {
                if (src != nullptr && src != t && !is_cached(src, true)) {
                    todo.push_back(src);
                }
            };
            if (ggml_nelements(t) == 0 || (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr)) {
                return false;
            }
            if (t->op == GGML_OP_NONE) {
                push(t->view_src);
            } else if (ggml_backend_meta_is_cache_fill(t) || ggml_backend_meta_is_host_lookup(t)) {
                push(t->src[0]);
            } else {
                for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                    push(t->src[i]);
                }
            }
            return todo.size() > n_before;
        };
        push_missing(tensor);
        while (!todo.empty()) {
            const ggml_tensor * t = todo.back();
            if (is_cached(t, true) || !push_missing(t)) {
                todo.pop_back();
                ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
            }
        }
    }

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.clear();
        it = buf_ctx->split_state_cache.end();
    }

    if (it == buf_ctx->split_state_cache.end()) {
        buf_ctx->split_state_cache[key].first = calculate_split_state();
        memcpy(buf_ctx->split_state_cache[key].second, tensor, sizeof(buf_ctx->split_state_cache[key].second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    ggml_backend_meta_split_state ret = buf_ctx->split_state_cache[key].first;
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static bool ggml_backend_meta_can_slice_cache_fill(const ggml_backend_meta_split_state & split_state);

static bool ggml_backend_meta_supports_cache_fill(const ggml_tensor * op) {
    if (!ggml_backend_meta_is_cache_fill(op) || !ggml_backend_buffer_is_meta(op->src[1]->buffer)) {
        return true;
    }
    return ggml_backend_meta_can_slice_cache_fill(ggml_backend_meta_get_split_state(op->src[1], /*assume_sync =*/ true));
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static bool ggml_backend_meta_skips_cache_op(const ggml_tensor * op, size_t j) {
    if ((!ggml_backend_meta_is_cache_fill(op) && !ggml_backend_meta_is_host_lookup(op)) || !ggml_backend_buffer_is_meta(op->src[1]->buffer)) {
        return false;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(op->src[1]->buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(op->src[1], /*assume_sync =*/ true);
    if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS) {
        return split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0;
    }
    for (size_t s = 0; s < split_state.n_segments; s++) {
        if (split_state.ne[s*n_bufs + j] != 0) {
            return false;
        }
    }
    return true;
}

// true if each device can copy its slice of the rows of a ggml_internal_cache_fill
static bool ggml_backend_meta_can_slice_cache_fill(const ggml_backend_meta_split_state & split_state) {
    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        return true;
    }
    // the parts of a repeated segment are like lines: e.g. fused gate and up projections, of which a device has a slice of both
    return split_state.n_segments == 1 &&
        ((split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 && split_state.nr[0] == 1) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
}

// point a ggml_internal_cache_fill of device j to its slice of the host memory, rows is the tensor of all the devices
static void ggml_backend_meta_slice_cache_fill(
        ggml_tensor * fill, const ggml_tensor * rows, const ggml_backend_meta_split_state & split_state, size_t j) {
    GGML_ASSERT(ggml_backend_meta_can_slice_cache_fill(split_state));
    if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS) {
        return;
    }
    int64_t ne_before = 0;
    for (size_t k = 0; k < j; k++) {
        ne_before += split_state.ne[k];
    }
    int64_t addr;
    memcpy(&addr, &fill->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    if (addr != 0 || fill->op_params[GGML_INTERNAL_OP_PARAMS + 5] != 0) {
        addr += split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_row_size(rows->type, ne_before) : ne_before*rows->nb[1];
        memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    }
    GGML_ASSERT(rows->nb[2] <= INT32_MAX);
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) rows->nb[2];
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 4] = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? (int32_t) rows->nb[1] : 0;
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 6] = 0;
    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 && split_state.nr[0] > 1) {
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 4] = (int32_t) (rows->nb[2]/split_state.nr[0]);
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) split_state.nr[0];
    }
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (ggml_backend_meta_is_cache_fill(tensor)) {
            ggml_backend_meta_slice_cache_fill(t_ij, tensor->src[1], ggml_backend_meta_get_split_state(tensor->src[1], /*assume_sync =*/ true), j);
        }
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // the other devices may not know these ops, e.g. those of an RPC server, which could not read the id either
    if (ggml_backend_meta_is_cache_fill(tensor) || ggml_backend_meta_is_host_lookup(tensor)) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (ggml_backend_meta_skips_cache_op(tensor, j)) {
                ggml_tensor * t_ij = simple_tensors[j];
                t_ij->op = GGML_OP_NONE;
                memset(t_ij->op_params, 0, sizeof(t_ij->op_params));
                std::fill(std::begin(t_ij->src), std::end(t_ij->src), nullptr);
            }
        }
    }

    if (tensor->extra != nullptr) {
        // - ggml_tensor::extra can hold arbitrary data
        // - the CUDA backend stores a pointer to a scratch tensor
        // - this is NOT the case in general so casting ggml_tensor::extra is also not valid in general
        // - however, because stc.simple_tensors only uses valid pointers as keys this is safe to do here
        auto it = stc.simple_tensors.find((const ggml_tensor *) tensor->extra);
        if (it != stc.simple_tensors.end()) {
            const ggml_tensor * extra_meta = (const ggml_tensor *) tensor->extra;
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (simple_tensors[j]->extra == nullptr) {
                    simple_tensors[j]->extra = it->second[j];
                    if (extra_meta->extra == tensor && it->second[j]->extra == nullptr) {
                        it->second[j]->extra = simple_tensors[j];
                    }
                }
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->stc_compute_index != buf_ctx->stc_compute_index_next) {
        buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
        ++*buf_ctx->stc_epoch;
    }
    return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->get_simple_tensor_container(tensor), tensor);
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts);

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

// Submits the subgraphs of the devices in parallel, one thread per device, the calling thread is the one of device 0.
// A subgraph ends at each reduction, so there are many small ones. In token generation the devices can compute them faster than one thread
//     launches their kernels for all the devices.
// The threads spin between the subgraphs of a graph, and sleep between graphs.
struct ggml_backend_meta_submit_threads {
    using func_t = ggml_status (*)(void * ctx, size_t j);

    std::vector<std::thread> threads;
    std::mutex               mutex;
    std::condition_variable  cv;
    std::atomic<bool>        active{false}; // a graph is being submitted
    bool                     stop = false;

    func_t                 func = nullptr;
    void *                 ctx  = nullptr;
    std::atomic<uint64_t>  i_task{0};
    std::atomic<size_t>    n_pending{0};
    std::atomic<int>       status{GGML_STATUS_SUCCESS};

    explicit ggml_backend_meta_submit_threads(size_t n_devices) {
        for (size_t j = 1; j < n_devices; j++) {
            threads.emplace_back([this, j] { work(j); });
        }
    }

    ~ggml_backend_meta_submit_threads() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        for (std::thread & t : threads) {
            t.join();
        }
    }

    static void relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void work(size_t j) {
        uint64_t i_done = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || active.load(); });
                if (stop) {
                    return;
                }
            }
            while (active.load(std::memory_order_acquire) || i_task.load(std::memory_order_acquire) != i_done) {
                if (i_task.load(std::memory_order_acquire) == i_done) {
                    relax();
                    continue;
                }
                i_done++;
                const ggml_status res = func(ctx, j);
                if (res != GGML_STATUS_SUCCESS) {
                    status.store(res);
                }
                n_pending.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    void begin() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            active.store(true);
        }
        cv.notify_all();
    }

    void end() {
        active.store(false);
    }

    // call func for each device, returns when all of them are done
    ggml_status run(func_t func, void * ctx) {
        this->func = func;
        this->ctx  = ctx;
        status.store(GGML_STATUS_SUCCESS);
        n_pending.store(threads.size(), std::memory_order_relaxed);
        i_task.fetch_add(1, std::memory_order_release);
        const ggml_status res = func(ctx, 0);
        while (n_pending.load(std::memory_order_acquire) != 0) {
            relax();
        }
        return res != GGML_STATUS_SUCCESS ? res : (ggml_status) status.load();
    }
};

struct ggml_backend_meta_context {
    std::unique_ptr<ggml_backend_meta_submit_threads> submit_threads;
    enum sync_op_type {
        SYNC_NONE = 0,
        SYNC_ALLREDUCE,
        SYNC_TOP_K,
        SYNC_GET_ROWS,
        SYNC_FIRST, // the first backend computes it, the others get a copy
    };
    struct subgraph_sync_config {
        sync_op_type               type = SYNC_NONE;
        std::vector<ggml_tensor *> nodes;   // [n_backends] simple tensor of the sync node on each backend
        std::vector<int64_t>       offsets; // [n_backends] global element offset along split axis
    };
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    // The value of ggml_backend_meta_buffer_context::stc_epoch for the buffers of a graph when it was built.
    using buffer_epochs = std::vector<std::pair<std::shared_ptr<uint64_t>, uint64_t>>;

    // What the members of the same names are for the graph that was built last, for another graph:
    // the first one of a leapfrog pair, or another split of the scheduler's graph.
    struct held_plan {
        std::vector<std::vector<cgraph_config>> cgraphs; // [n_backends]
        std::vector<std::vector<ggml_tensor *>> nodes;   // [n_backends]
        std::vector<subgraph_sync_config>       subgraph_sync;
        ggml_context_ptr                        ctx;
        std::vector<ggml_cgraph *>              cgraphs_aux;
        std::vector<ggml_tensor *>              nodes_aux;
        int                                     max_nnodes    = 0;
        size_t                                  max_subgraphs = 0;
        size_t                                  n_subgraphs   = 0;
        uint64_t                                uid           = 0;
        buffer_epochs                           epochs;
    };
    // The subgraphs that use a tensor which both graphs can see, e.g. of the KV cache.
    struct tensor_use {
        int first       = INT_MAX;
        int last        = -1;
        int first_write = INT_MAX;
        int last_write  = -1;
    };
    using tensor_uses = std::map<const ggml_tensor *, tensor_use>;

    enum leapfrog_phase {
        LEAPFROG_OFF = 0,
        LEAPFROG_FIRST,  // the next graph is kept
        LEAPFROG_HELD,   // it is, and waits for the second one
        LEAPFROG_SECOND, // the next graph runs together with it
    };
    leapfrog_phase leapfrog     = LEAPFROG_OFF;
    int            leapfrog_lag = -2; // what the last pair did, only for the log
    held_plan      held;

    // With several splits per graph, e.g. for the experts in host memory, each of them keeps its subgraphs while the graph is reused.
    // Otherwise they would be built, and sent to the devices behind a network, again and again.
    std::vector<std::unique_ptr<held_plan>> split_plans;

    tensor_uses    held_uses;
    std::string                       name;
    std::vector<backend_config>       backend_configs;
    std::vector<subgraph_sync_config> subgraph_sync;
    ggml_context_ptr                  ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;
    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;
    buffer_epochs               epochs;

    std::vector<size_t> start_order;

    // Devices of different kinds round differently, so that on near ties each selects other experts of a MoE model.
    // Then the first one computes the tensors with GGML_TENSOR_FLAG_AGREE for all.
    bool                                 sync_agree     = false;

    // graphs of ggml_backend_meta_get_top_k(), which all write to the same buffers
    struct top_k_graphs {
        int64_t                    k;
        int64_t                    n_rows;
        std::vector<const void *>  src; // the data of each device's slice
        std::vector<ggml_tensor *> ids; // nullptr for a device without a slice
        std::vector<ggml_tensor *> vals;
        std::vector<ggml_cgraph *> cgraphs;
        ggml_context_ptr           ctx;
    };
    std::vector<top_k_graphs>            top_k_cache;
    std::vector<ggml_backend_buffer_ptr> top_k_bufs;
    bool                                 top_k_unsupported = false;

    void *                               comm_ctx       = nullptr;
    ggml_backend_reg_t                   comm_reg       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;

    ggml_backend_comm_allreduce_tensor_begin_t comm_allreduce_begin = nullptr;
    ggml_backend_comm_allreduce_tensor_wait_t  comm_allreduce_wait  = nullptr;

    void swap_plan(held_plan & held) {
        held.cgraphs.resize(backend_configs.size());
        held.nodes.resize(backend_configs.size());
        for (size_t j = 0; j < backend_configs.size(); j++) {
            std::swap(held.cgraphs[j], backend_configs[j].cgraphs);
            std::swap(held.nodes[j],   backend_configs[j].nodes);
        }
        std::swap(held.subgraph_sync, subgraph_sync);
        std::swap(held.ctx,           ctx);
        std::swap(held.cgraphs_aux,   cgraphs_aux);
        std::swap(held.nodes_aux,     nodes_aux);
        std::swap(held.max_nnodes,    max_nnodes);
        std::swap(held.max_subgraphs, max_subgraphs);
        std::swap(held.n_subgraphs,   n_subgraphs);
        std::swap(held.uid,           uid);
        std::swap(held.epochs,        epochs);
    }

    void swap_held() {
        swap_plan(held);
    }

    static bool is_current(const buffer_epochs & epochs) {
        for (const auto & [epoch, value] : epochs) {
            if (*epoch != value) {
                return false;
            }
        }
        return true;
    }

    // Before the graph uid_next: switch to its subgraphs if they are still there, and keep those of the last graph if they can be used again.
    void select_split_plan(uint64_t uid_next) {
        if (uid_next == 0 || uid_next == uid) {
            return;
        }
        held_plan * unused = nullptr;
        for (auto & plan : split_plans) {
            if (!is_current(plan->epochs)) {
                plan->uid = 0;
            }
            if (plan->uid == uid_next) {
                swap_plan(*plan);
                return;
            }
            if (plan->uid == 0) {
                unused = plan.get();
            }
        }
        if (uid == 0 || !is_current(epochs)) {
            return;
        }
        if (unused == nullptr) {
            split_plans.push_back(std::make_unique<held_plan>());
            unused = split_plans.back().get();
        }
        swap_plan(*unused);
    }

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
            // the description of a device behind a network is its address, so nothing is known about its kind
            sync_agree = sync_agree || (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(simple_dev)), "RPC") != 0 &&
                strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_meta_dev_simple_dev(meta_dev, 0))), "RPC") != 0 &&
                strcmp(ggml_backend_dev_description(simple_dev), ggml_backend_dev_description(ggml_backend_meta_dev_simple_dev(meta_dev, 0))) != 0);
        }
        name += ")";

        const char * GGML_META_SYNC_EXPERTS = getenv("GGML_META_SYNC_EXPERTS");
        if (GGML_META_SYNC_EXPERTS != nullptr) {
            sync_agree = atoi(GGML_META_SYNC_EXPERTS) != 0;
        }

        // the first backend may not know how to reduce with the others while a later one does (e.g. RPC with a local device)
        for (size_t i = 0; i < n_devs && n_devs > 1 && comm_ctx == nullptr; i++) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
            if (i > 0 && reg == ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i - 1]))) {
                continue;
            }
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
                comm_reg = reg;
            }
        }
        // start remote devices first: that only queues a message, while starting a local one keeps this thread busy
        for (const bool remote : {true, false}) {
            for (size_t i = 0; i < n_devs; i++) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
                if ((strcmp(ggml_backend_reg_name(reg), "RPC") == 0) == remote) {
                    start_order.push_back(i);
                }
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(comm_reg, "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
            comm_allreduce_begin = (ggml_backend_comm_allreduce_tensor_begin_t)
                ggml_backend_reg_get_proc_address(comm_reg, "ggml_backend_comm_allreduce_tensor_begin");
            comm_allreduce_wait = (ggml_backend_comm_allreduce_tensor_wait_t)
                ggml_backend_reg_get_proc_address(comm_reg, "ggml_backend_comm_allreduce_tensor_wait");

            // CUDA and HIP can launch on different devices from different threads, remote devices rely on the start order
            bool can_thread = strcmp(ggml_backend_reg_name(comm_reg), "RPC") != 0;
            for (ggml_backend_t backend : simple_backends) {
                can_thread = can_thread && ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)) == comm_reg;
            }
            const char * GGML_META_SUBMIT_THREADS = getenv("GGML_META_SUBMIT_THREADS");
            if (can_thread && GGML_META_SUBMIT_THREADS != nullptr && atoi(GGML_META_SUBMIT_THREADS) != 0) {
                submit_threads = std::make_unique<ggml_backend_meta_submit_threads>(n_devs);
            }
        }
    }

    ~ggml_backend_meta_context() {
        submit_threads.reset();
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(comm_reg, "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        top_k_bufs.clear();
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static enum ggml_status ggml_backend_meta_leapfrog_submit_held(ggml_backend_t backend);

// Whoever goes on with the first graph of a pair before the second one is announced needs it to be launched.
static void ggml_backend_meta_launch_held(ggml_backend_t backend) {
    if (((ggml_backend_meta_context *) backend->context)->leapfrog == ggml_backend_meta_context::LEAPFROG_HELD) {
        const ggml_status status = ggml_backend_meta_leapfrog_submit_held(backend);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_meta_launch_held(backend);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ggml_backend_synchronize(backend);
        ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, i_start*chunk_size_j, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ggml_backend_synchronize(backend);
        ggml_backend_meta_buffer_get_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, i_start*chunk_size_j, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    ggml_backend_meta_launch_held(backend);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

enum ggml_backend_meta_compute_mode {
    GGML_BACKEND_META_BUILD_AND_SUBMIT,
    GGML_BACKEND_META_BUILD,  // split the graph into the subgraphs per simple backend, even if it is the last one again
    GGML_BACKEND_META_SUBMIT, // run the subgraphs of the last build, needs no graph
};

static void ggml_backend_meta_copy_first(ggml_backend_meta_context * backend_ctx, const ggml_backend_meta_context::subgraph_sync_config & sync) {
    for (size_t j = 1; j < backend_ctx->backend_configs.size(); j++) {
        ggml_backend_tensor_copy_async(backend_ctx->backend_configs[0].backend, backend_ctx->backend_configs[j].backend, sync.nodes[0], sync.nodes[j]);
    }
}

static enum ggml_status ggml_backend_meta_graph_compute_impl(
        ggml_backend_t backend, struct ggml_cgraph * cgraph, enum ggml_backend_meta_compute_mode mode) {
    GGML_ASSERT(cgraph == nullptr || cgraph->grads == nullptr);
    GGML_ASSERT(cgraph != nullptr || mode == GGML_BACKEND_META_SUBMIT);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    if (mode == GGML_BACKEND_META_BUILD_AND_SUBMIT) {
        backend_ctx->select_split_plan(cgraph->uid);
    }

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = mode == GGML_BACKEND_META_BUILD ||
        (mode == GGML_BACKEND_META_BUILD_AND_SUBMIT && (cgraph->uid == 0 || cgraph->uid != backend_ctx->uid));

    bool max_nnodes_raised = false;
    if (cgraph != nullptr && cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::set<ggml_backend_buffer_t> used_buffers;
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                used_buffers.emplace(cgraph->leafs[i]->buffer);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (ggml_backend_buffer_is_meta(node->buffer)) {
                used_buffers.emplace(node->buffer);
            }
            // The sources also need to be considered: the scheduler can allocate views of them that are not nodes of this graph,
            //     e.g. the alloc_dep nodes for the weights, which would otherwise never be freed.
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = node->src[j];
                if (src != nullptr && ggml_backend_buffer_is_meta(src->buffer)) {
                    used_buffers.emplace(src->buffer);
                }
            }
        }
        backend_ctx->epochs.clear();
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            backend_ctx->epochs.emplace_back(buf_ctx->stc_epoch, *buf_ctx->stc_epoch);
            buf_ctx->stc_compute_index_next = buf_ctx->stc_compute_index ^ 1;
            ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[buf_ctx->stc_compute_index_next];
            for (ggml_context_ptr & ctx : stc.ctxs) {
                ggml_reset(ctx.get());
            }
            stc.simple_tensors.clear();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;
        backend_ctx->subgraph_sync.clear();

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            auto get_node_sync_op = [&](const ggml_tensor * node) -> ggml_backend_meta_context::sync_op_type {
                if (n_backends <= 1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_nelements(node) == 0) {
                    return ggml_backend_meta_context::SYNC_NONE;
                }
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    return ggml_backend_meta_context::SYNC_NONE;
                }
                const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    return ggml_backend_meta_context::SYNC_ALLREDUCE;
                }
                if (node->op == GGML_OP_TOP_K &&
                        ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_0) {
                    return ggml_backend_meta_context::SYNC_TOP_K;
                }
                if (node->op == GGML_OP_GET_ROWS &&
                        ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                        ggml_backend_meta_get_split_state(node->src[1], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    return ggml_backend_meta_context::SYNC_GET_ROWS;
                }
                if (backend_ctx->sync_agree && (node->flags & GGML_TENSOR_FLAG_AGREE) && node->op != GGML_OP_NONE && node->view_src == nullptr &&
                        ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && ggml_is_contiguous(node)) {
                    return ggml_backend_meta_context::SYNC_FIRST;
                }
                return ggml_backend_meta_context::SYNC_NONE;
            };

            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (get_node_sync_op(next) != ggml_backend_meta_context::SYNC_NONE) {
                            break;
                        }
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            struct merged_branches {
                int i;               // the partial result of the first branch
                int i_delayed;       // its last node
                int i_other;         // the same for the second branch, the sum is the node after i_other_delayed
                int i_other_delayed;
            };
            std::vector<merged_branches> merges;

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    const auto next_sync = get_node_sync_op(next);
                    if (next_sync == ggml_backend_meta_context::SYNC_TOP_K ||
                            next_sync == ggml_backend_meta_context::SYNC_GET_ROWS ||
                            next_sync == ggml_backend_meta_context::SYNC_FIRST) {
                        return i_delayed;
                    }
                    if (next_sync != ggml_backend_meta_context::SYNC_ALLREDUCE) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    // the same for two results side by side: concat(AllReduce(a), AllReduce(b)) == AllReduce(concat(a, b))
                    const bool is_add    = sum->op == GGML_OP_ADD && ggml_are_same_shape(node, other);
                    const bool is_concat = sum->op == GGML_OP_CONCAT && ggml_get_op_params_i32(sum, 0) == 0;
                    if (!(is_add || is_concat) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    // a device can compute only one of the branches, e.g. because it has no part of the experts of the other one:
                    // its part of the sum is then the branch that it computes (see merge_branches)
                    bool same_compute = true;
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        same_compute = same_compute && compute == compute_other;
                    }
                    if (!same_compute && !is_add) {
                        return i_delayed;
                    }
                    merges.push_back({ i, i_delayed, i_other, i_other_delayed });
                    // the sum of the branches can be delayed like one branch, e.g. the cached and the missing experts of a layer
                    return get_i_delayed_branch(i_other_delayed + 1);
                }
                return i_delayed;
            };

            // disable the nodes of device j in (i, i_last] that depend on the disabled node i
            auto disable_dependents = [&](size_t j, int i, int i_last) {
                auto & bcj = backend_ctx->backend_configs[j];
                std::set<const ggml_tensor *> disabled;
                disabled.insert(bcj.nodes[i]);
                for (int ii = i + 1; ii <= i_last; ii++) {
                    ggml_tensor * node_ii = bcj.nodes[ii];
                    if ((node_ii->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        disabled.insert(node_ii);
                        continue;
                    }
                    bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                    for (int s = 0; !depends && s < GGML_MAX_SRC; s++) {
                        if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                            depends = true;
                        }
                    }
                    if (depends) {
                        node_ii->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                        disabled.insert(node_ii);
                    }
                }
            };

            // On the devices that compute only one of two merged branches, the sum is a copy of that branch.
            // Returns false if device j computes none of them.
            auto merge_branches = [&](size_t j, const merged_branches & m) -> bool {
                auto & bcj = backend_ctx->backend_configs[j];
                const bool compute       = bcj.nodes[m.i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                const bool compute_other = bcj.nodes[m.i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                if (compute != compute_other) {
                    if (compute) {
                        disable_dependents(j, m.i_other, m.i_other_delayed);
                    } else {
                        disable_dependents(j, m.i, m.i_delayed);
                    }
                    ggml_tensor * sum = bcj.nodes[m.i_other_delayed + 1];
                    sum->src[0] = bcj.nodes[compute ? m.i_delayed : m.i_other_delayed];
                    sum->op     = sum->data == sum->src[0]->data ? GGML_OP_RESHAPE : GGML_OP_CONT; // the sum can be in place
                    sum->src[1] = nullptr;
                    memset(sum->op_params, 0, sizeof(sum->op_params));
                }
                return compute || compute_other;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                const auto sync_op = get_node_sync_op(node);
                const bool new_subgraph = (i + 1 == cgraph->n_nodes) || (sync_op != ggml_backend_meta_context::SYNC_NONE);
                if (!new_subgraph) {
                    continue;
                }

                if (sync_op == ggml_backend_meta_context::SYNC_FIRST) {
                    for (size_t j = 1; j < n_backends; j++) {
                        backend_ctx->backend_configs[j].nodes[i]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                }

                merges.clear();
                const int i_delayed = sync_op == ggml_backend_meta_context::SYNC_ALLREDUCE ? get_i_delayed(i) : i;

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if (!merges.empty() && merge_branches(j, merges.front())) {
                            continue;
                        }
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            disable_dependents(j, i, i_delayed);
                        }
                    }
                }

                i = i_delayed;
                if (sync_op == ggml_backend_meta_context::SYNC_ALLREDUCE) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(cgraph->nodes[i]));
                } else if (sync_op == ggml_backend_meta_context::SYNC_TOP_K) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                } else if (sync_op == ggml_backend_meta_context::SYNC_GET_ROWS) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node->src[1]));
                }

                ggml_backend_meta_context::subgraph_sync_config cfg;
                cfg.type = sync_op;
                if (sync_op != ggml_backend_meta_context::SYNC_NONE) {
                    cfg.nodes.resize(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        cfg.nodes[j] = backend_ctx->backend_configs[j].nodes[i];
                    }
                    if (sync_op == ggml_backend_meta_context::SYNC_TOP_K ||
                            sync_op == ggml_backend_meta_context::SYNC_GET_ROWS) {
                        const ggml_backend_meta_split_state src0_ss =
                            ggml_backend_meta_get_split_state(cgraph->nodes[i]->src[0], /*assume_sync =*/ true);
                        GGML_ASSERT(src0_ss.n_segments == 1 && src0_ss.nr[0] == 1);
                        cfg.offsets.resize(n_backends);
                        int64_t off = 0;
                        for (size_t j = 0; j < n_backends; j++) {
                            cfg.offsets[j] = off;
                            off += src0_ss.ne[j];
                        }
                    }
                }
                backend_ctx->subgraph_sync.push_back(std::move(cfg));

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset    = i_start;
                }
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        backend_ctx->uid         = cgraph->uid;
        backend_ctx->n_subgraphs = n_subgraphs;

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_main = backend_ctx->max_subgraphs*ggml_graph_overhead_custom(backend_ctx->max_nnodes, cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->max_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(backend_ctx->ctx.get(), backend_ctx->max_nnodes, /*grads =*/ false);
                }
            }
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                const auto & sync = backend_ctx->subgraph_sync[i_graph];
                if (sync.type == ggml_backend_meta_context::SYNC_GET_ROWS) {
                    // never run GET_ROWS with global indices against a local slice
                    GGML_ASSERT(i_node_stop > i_node_start);
                    i_node_stop--;
                } else if (sync.type == ggml_backend_meta_context::SYNC_TOP_K) {
                    GGML_ASSERT(i_node_stop > i_node_start);
                    ggml_tensor * node_j = sync.nodes[j];
                    if (node_j->src[0]->ne[0] < node_j->ne[0]) {
                        i_node_stop--;
                    }
                }
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
    }

    if (mode == GGML_BACKEND_META_BUILD) {
        return GGML_STATUS_SUCCESS;
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        GGML_ASSERT(ina < backend_ctx->nodes_aux.size());
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        const size_t req_size = std::max(backend_ctx->max_tmp_size,
            ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(ggml_backend_get_device(bcj.backend)), tensor));
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < req_size) {
            if (buf_ptr) {
                ggml_backend_synchronize(bcj.backend);
            }
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, req_size));
            GGML_ASSERT(buf_ptr != nullptr);
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        GGML_ASSERT(iga < backend_ctx->cgraphs_aux.size());
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        const auto & sync = backend_ctx->subgraph_sync[i];
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = sync.nodes[j];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = sync.nodes[j_src];
            ggml_tensor * node_dst = sync.nodes[j_dst];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = sync.nodes[j - 2*offset_j_max];
            ggml_tensor * node_dst = sync.nodes[j];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };

    auto sync_top_k = [&](size_t i) -> ggml_status {
        const auto & sync = backend_ctx->subgraph_sync[i];
        ggml_tensor * node_0 = sync.nodes[0];
        ggml_tensor * src0_0 = node_0->src[0];
        GGML_ASSERT(node_0->type == GGML_TYPE_I32);
        GGML_ASSERT(src0_0->type == GGML_TYPE_F32);
        GGML_ASSERT(src0_0->nb[0] == sizeof(float));
        GGML_ASSERT(ggml_is_contiguous(node_0));

        const int64_t k      = node_0->ne[0];
        const int64_t n_rows = node_0->ne[1] * node_0->ne[2] * node_0->ne[3];
        if (k == 0 || n_rows == 0) {
            return GGML_STATUS_SUCCESS;
        }
        GGML_ASSERT(sync.offsets.back() + sync.nodes.back()->src[0]->ne[0] <= INT32_MAX);

        std::vector<ggml_tensor *> aux_vals(n_backends, nullptr);
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node_j = sync.nodes[j];
            ggml_tensor * src0_j = node_j->src[0];
            const int64_t ne0_j  = src0_j->ne[0];
            if (ne0_j < k) {
                continue;
            }

            const bool src0_cont = ggml_is_contiguous(src0_j);
            GGML_ASSERT(src0_cont || src0_j->ne[3] == 1);
            const int64_t d2 = src0_cont ? n_rows : src0_j->ne[1];
            const int64_t d3 = src0_cont ? 1      : src0_j->ne[2];
            const size_t  s2 = src0_cont ? (size_t) ne0_j * sizeof(float) : src0_j->nb[1];
            const size_t  s3 = src0_cont ? s2 * (size_t) n_rows           : src0_j->nb[2];

            ggml_tensor * aux_src0 = get_node_aux(src0_j);
            ggml_tensor * aux_idx  = get_node_aux(node_j);
            ggml_tensor * aux_val  = get_node_aux(node_j);

            aux_src0->type  = GGML_TYPE_F32;
            aux_src0->ne[0] = 1;
            aux_src0->ne[1] = ne0_j;
            aux_src0->ne[2] = d2;
            aux_src0->ne[3] = d3;
            aux_src0->nb[0] = sizeof(float);
            aux_src0->nb[1] = sizeof(float);
            aux_src0->nb[2] = s2;
            aux_src0->nb[3] = s3;

            aux_idx->type  = GGML_TYPE_I32;
            aux_idx->ne[0] = k;
            aux_idx->ne[1] = d2;
            aux_idx->ne[2] = d3;
            aux_idx->ne[3] = 1;
            aux_idx->nb[0] = sizeof(int32_t);
            aux_idx->nb[1] = (size_t) k * sizeof(int32_t);
            aux_idx->nb[2] = aux_idx->nb[1] * (size_t) d2;
            aux_idx->nb[3] = aux_idx->nb[2] * (size_t) d3;

            aux_val->type  = GGML_TYPE_F32;
            aux_val->ne[0] = 1;
            aux_val->ne[1] = k;
            aux_val->ne[2] = d2;
            aux_val->ne[3] = d3;
            aux_val->nb[0] = sizeof(float);
            aux_val->nb[1] = sizeof(float);
            aux_val->nb[2] = (size_t) k * sizeof(float);
            aux_val->nb[3] = aux_val->nb[2] * (size_t) d2;

            aux_src0->view_src  = src0_j->view_src == nullptr ? src0_j : src0_j->view_src;
            aux_src0->view_offs = src0_j->view_offs;
            ggml_backend_view_init(aux_src0);

            aux_idx->view_src  = node_j->view_src == nullptr ? node_j : node_j->view_src;
            aux_idx->view_offs = node_j->view_offs;
            ggml_backend_view_init(aux_idx);

            aux_val->op     = GGML_OP_GET_ROWS;
            aux_val->src[0] = aux_src0;
            aux_val->src[1] = aux_idx;
            aux_val->flags |= GGML_TENSOR_FLAG_COMPUTE;
            set_tmp_data(aux_val, j, 0);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = aux_val;
            cgraph_aux->n_nodes  = 1;
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cgraph_aux);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            aux_vals[j] = aux_val;
        }

        std::vector<std::vector<int32_t>> local_idxs(n_backends);
        std::vector<std::vector<float>>   local_vals(n_backends);
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node_j = sync.nodes[j];
            ggml_tensor * src0_j = node_j->src[0];
            const int64_t ne0_j  = src0_j->ne[0];
            if (ne0_j == 0) {
                continue;
            }
            if (ne0_j >= k) {
                local_idxs[j].resize((size_t) k * (size_t) n_rows);
                local_vals[j].resize((size_t) k * (size_t) n_rows);
                ggml_backend_tensor_get_async(bcj.backend, node_j, local_idxs[j].data(), 0, local_idxs[j].size() * sizeof(int32_t));
                ggml_backend_tensor_get_async(bcj.backend, aux_vals[j], local_vals[j].data(), 0, local_vals[j].size() * sizeof(float));
            } else {
                local_vals[j].resize((size_t) ne0_j * (size_t) n_rows);
                if (ggml_is_contiguous(src0_j)) {
                    ggml_backend_tensor_get_async(bcj.backend, src0_j, local_vals[j].data(), 0, local_vals[j].size() * sizeof(float));
                } else {
                    ggml_backend_synchronize(bcj.backend);
                    for (int64_t i3 = 0; i3 < src0_j->ne[3]; i3++) {
                        for (int64_t i2 = 0; i2 < src0_j->ne[2]; i2++) {
                            for (int64_t i1 = 0; i1 < src0_j->ne[1]; i1++) {
                                const size_t row_idx = (size_t) ((i3 * src0_j->ne[2] + i2) * src0_j->ne[1] + i1);
                                const size_t src_off = (size_t) i3 * src0_j->nb[3] + (size_t) i2 * src0_j->nb[2] + (size_t) i1 * src0_j->nb[1];
                                ggml_backend_tensor_get(src0_j, local_vals[j].data() + row_idx * (size_t) ne0_j, src_off, (size_t) ne0_j * sizeof(float));
                            }
                        }
                    }
                }
            }
        }
        for (size_t j = 0; j < n_backends; j++) {
            if (sync.nodes[j]->src[0]->ne[0] > 0) {
                ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
            }
        }

        struct cand {
            float   val;
            int32_t idx;
        };
        auto cand_better = [](const cand & a, const cand & b) -> bool {
            const bool a_nan = std::isnan(a.val);
            const bool b_nan = std::isnan(b.val);
            if (a_nan || b_nan) {
                return !a_nan && b_nan;
            }
            if (a.val != b.val) {
                return a.val > b.val;
            }
            return a.idx < b.idx;
        };

        std::vector<int32_t> out_idx((size_t) k * (size_t) n_rows);
        std::vector<cand>    row_cands;
        row_cands.reserve(n_backends * (size_t) k);

        for (int64_t r = 0; r < n_rows; r++) {
            row_cands.clear();
            for (size_t j = 0; j < n_backends; j++) {
                const int64_t ne0_j = sync.nodes[j]->src[0]->ne[0];
                const int64_t off_j = sync.offsets[j];
                if (ne0_j == 0) {
                    continue;
                }
                if (ne0_j >= k) {
                    for (int64_t t = 0; t < k; t++) {
                        const size_t  pos  = (size_t) r * (size_t) k + (size_t) t;
                        const int32_t lidx = local_idxs[j][pos];
                        GGML_ASSERT(lidx >= 0 && lidx < ne0_j);
                        row_cands.push_back({local_vals[j][pos], (int32_t) (off_j + lidx)});
                    }
                } else {
                    for (int64_t t = 0; t < ne0_j; t++) {
                        const size_t pos = (size_t) r * (size_t) ne0_j + (size_t) t;
                        row_cands.push_back({local_vals[j][pos], (int32_t) (off_j + t)});
                    }
                }
            }
            GGML_ASSERT((int64_t) row_cands.size() >= k);
            std::partial_sort(row_cands.begin(), row_cands.begin() + k, row_cands.end(), cand_better);
            for (int64_t t = 0; t < k; t++) {
                out_idx[(size_t) r * (size_t) k + (size_t) t] = row_cands[t].idx;
            }
        }

        // synchronize before out_idx goes out of scope
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_tensor_set_async(backend_ctx->backend_configs[j].backend, sync.nodes[j], out_idx.data(), 0, out_idx.size() * sizeof(int32_t));
        }
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
        }
        return GGML_STATUS_SUCCESS;
    };

    auto sync_get_rows = [&](size_t i) -> ggml_status {
        const auto & sync = backend_ctx->subgraph_sync[i];
        ggml_tensor * node_0 = sync.nodes[0];
        ggml_tensor * src0_0 = node_0->src[0];
        ggml_tensor * src1_0 = node_0->src[1];
        GGML_ASSERT(src1_0->type == GGML_TYPE_I32);
        GGML_ASSERT(src1_0->nb[0] == sizeof(int32_t));
        GGML_ASSERT(src1_0->ne[3] == 1);
        GGML_ASSERT(ggml_is_contiguous(node_0));

        const int64_t d0          = src0_0->ne[0];
        const int64_t n_idx       = src1_0->ne[0];
        const int64_t ne2         = src1_0->ne[1];
        const int64_t ne3         = src1_0->ne[2];
        const int64_t n_total_idx = n_idx * ne2 * ne3;
        const size_t  row_bytes   = node_0->nb[1];
        if (d0 == 0 || n_total_idx == 0) {
            return GGML_STATUS_SUCCESS;
        }
        const size_t total_bytes = ggml_nbytes(node_0);
        GGML_ASSERT(total_bytes == (size_t) n_total_idx * row_bytes);

        std::vector<int32_t> global_idx((size_t) n_total_idx);
        {
            auto & bc0 = backend_ctx->backend_configs[0];
            if (ggml_is_contiguous(src1_0)) {
                ggml_backend_tensor_get_async(bc0.backend, src1_0, global_idx.data(), 0, global_idx.size() * sizeof(int32_t));
                ggml_backend_synchronize(bc0.backend);
            } else {
                ggml_backend_synchronize(bc0.backend);
                for (int64_t i2 = 0; i2 < ne3; i2++) {
                    for (int64_t i1 = 0; i1 < ne2; i1++) {
                        const size_t dst_off = ((size_t) i2 * (size_t) ne2 + (size_t) i1) * (size_t) n_idx;
                        const size_t src_off = (size_t) i2 * src1_0->nb[2] + (size_t) i1 * src1_0->nb[1];
                        ggml_backend_tensor_get(src1_0, global_idx.data() + dst_off, src_off, (size_t) n_idx * sizeof(int32_t));
                    }
                }
            }
        }

        const int64_t ne1_total = sync.offsets.back() + sync.nodes.back()->src[0]->ne[1];
        std::vector<size_t>               owners((size_t) n_total_idx, 0);
        std::vector<bool>                 dev_active(n_backends, false);
        std::vector<std::vector<int32_t>> local_idxs(n_backends);

        for (int64_t m = 0; m < n_total_idx; m++) {
            const int32_t gidx = global_idx[(size_t) m];
            GGML_ASSERT(gidx >= 0 && gidx < ne1_total);
            size_t owner = n_backends;
            for (size_t j = 0; j < n_backends; j++) {
                const int64_t off_j = sync.offsets[j];
                const int64_t len_j = sync.nodes[j]->src[0]->ne[1];
                if (gidx >= off_j && gidx < off_j + len_j) {
                    owner = j;
                    break;
                }
            }
            GGML_ASSERT(owner < n_backends);
            owners[(size_t) m] = owner;
            dev_active[owner]  = true;
        }

        for (size_t j = 0; j < n_backends; j++) {
            if (!dev_active[j]) {
                continue;
            }
            local_idxs[j].assign((size_t) n_total_idx, 0);
            for (int64_t m = 0; m < n_total_idx; m++) {
                if (owners[(size_t) m] == j) {
                    local_idxs[j][(size_t) m] = (int32_t) (global_idx[(size_t) m] - sync.offsets[j]);
                }
            }
        }

        // local_idxs must stay alive until after sync below
        for (size_t j = 0; j < n_backends; j++) {
            if (!dev_active[j]) {
                continue;
            }
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node_j = sync.nodes[j];

            ggml_tensor * idx_tmp = get_node_aux(src1_0);
            idx_tmp->type  = GGML_TYPE_I32;
            idx_tmp->ne[0] = n_idx;
            idx_tmp->ne[1] = ne2;
            idx_tmp->ne[2] = ne3;
            idx_tmp->ne[3] = 1;
            idx_tmp->nb[0] = sizeof(int32_t);
            idx_tmp->nb[1] = (size_t) n_idx * sizeof(int32_t);
            idx_tmp->nb[2] = idx_tmp->nb[1] * (size_t) ne2;
            idx_tmp->nb[3] = idx_tmp->nb[2] * (size_t) ne3;
            set_tmp_data(idx_tmp, j, 0);
            ggml_backend_tensor_set_async(bcj.backend, idx_tmp, local_idxs[j].data(), 0, local_idxs[j].size() * sizeof(int32_t));

            ggml_tensor * out_j = get_node_aux(node_j);
            out_j->view_src  = node_j->view_src == nullptr ? node_j : node_j->view_src;
            out_j->view_offs = node_j->view_offs;
            out_j->op        = GGML_OP_GET_ROWS;
            out_j->src[0]    = node_j->src[0];
            out_j->src[1]    = idx_tmp;
            out_j->flags    |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(out_j);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = out_j;
            cgraph_aux->n_nodes  = 1;
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cgraph_aux);
            if (status != GGML_STATUS_SUCCESS) {
                for (size_t jj = 0; jj <= j; jj++) {
                    if (dev_active[jj]) {
                        ggml_backend_synchronize(backend_ctx->backend_configs[jj].backend);
                    }
                }
                return status;
            }
        }

        std::vector<std::vector<uint8_t>> dev_outs(n_backends);
        for (size_t j = 0; j < n_backends; j++) {
            if (!dev_active[j]) {
                continue;
            }
            dev_outs[j].resize(total_bytes);
            ggml_backend_tensor_get_async(backend_ctx->backend_configs[j].backend, sync.nodes[j], dev_outs[j].data(), 0, total_bytes);
        }
        for (size_t j = 0; j < n_backends; j++) {
            if (dev_active[j]) {
                ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
            }
        }

        std::vector<uint8_t> out(total_bytes);
        for (int64_t m = 0; m < n_total_idx; m++) {
            const size_t off = (size_t) m * row_bytes;
            memcpy(out.data() + off, dev_outs[owners[(size_t) m]].data() + off, row_bytes);
        }

        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_tensor_set_async(backend_ctx->backend_configs[j].backend, sync.nodes[j], out.data(), 0, total_bytes);
        }
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
        }
        return GGML_STATUS_SUCCESS;
    };

    struct submit_t {
        ggml_backend_meta_context * backend_ctx;
        size_t                      i; // subgraph

        static ggml_status run(void * ctx, size_t j) {
            const submit_t * s = (const submit_t *) ctx;
            auto & bcj = s->backend_ctx->backend_configs[j];
            if (bcj.cgraphs[s->i].cgraph_main->n_nodes == 0) {
                return GGML_STATUS_SUCCESS;
            }
            return ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[s->i].cgraph_main);
        }
    } submit = { backend_ctx, 0 };

    // not worth waking the threads for a single subgraph
    ggml_backend_meta_submit_threads * threads = backend_ctx->n_subgraphs > 1 ? backend_ctx->submit_threads.get() : nullptr;
    struct threads_guard_t {
        ggml_backend_meta_submit_threads * threads;
        explicit threads_guard_t(ggml_backend_meta_submit_threads * threads) : threads(threads) { if (threads) { threads->begin(); } }
        ~threads_guard_t() { if (threads) { threads->end(); } }
    } threads_guard(threads);

    for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
        submit.i = i;
        if (threads) {
            const ggml_status status = threads->run(submit_t::run, &submit);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        } else {
            for (const size_t j : backend_ctx->start_order) {
                const ggml_status status = submit_t::run(&submit, j);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }

        if (n_backends <= 1) {
            continue;
        }

        const auto sync_type = backend_ctx->subgraph_sync[i].type;
        if (sync_type == ggml_backend_meta_context::SYNC_ALLREDUCE) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, backend_ctx->subgraph_sync[i].nodes.data());
            }

            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        } else if (sync_type == ggml_backend_meta_context::SYNC_TOP_K) {
            const ggml_status status = sync_top_k(i);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        } else if (sync_type == ggml_backend_meta_context::SYNC_GET_ROWS) {
            const ggml_status status = sync_get_rows(i);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        } else if (sync_type == ggml_backend_meta_context::SYNC_FIRST) {
            ggml_backend_meta_copy_first(backend_ctx, backend_ctx->subgraph_sync[i]);
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_leapfrog_submit_held(ggml_backend_t backend) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    backend_ctx->leapfrog = ggml_backend_meta_context::LEAPFROG_OFF;
    backend_ctx->swap_held();
    const ggml_status status = ggml_backend_meta_graph_compute_impl(backend, nullptr, GGML_BACKEND_META_SUBMIT);
    backend_ctx->swap_held();
    return status;
}

// Which subgraphs of the graph that was built last use the tensors that exist outside of it.
static ggml_backend_meta_context::tensor_uses ggml_backend_meta_get_tensor_uses(
        const ggml_backend_meta_context * backend_ctx, const ggml_cgraph * cgraph) {
    ggml_backend_meta_context::tensor_uses uses;
    auto use = [&](const ggml_tensor * tensor, int i_graph, bool write) {
        const ggml_tensor * root = tensor->view_src != nullptr ? tensor->view_src : tensor;
        if (root->op != GGML_OP_NONE) {
            return; // the graph's own
        }
        auto & u = uses[root];
        u.first = std::min(u.first, i_graph);
        u.last  = std::max(u.last,  i_graph);
        if (write) {
            u.first_write = std::min(u.first_write, i_graph);
            u.last_write  = std::max(u.last_write,  i_graph);
        }
    };
    const auto & cgraphs = backend_ctx->backend_configs[0].cgraphs;
    size_t i_graph = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        while (i_graph + 1 < backend_ctx->n_subgraphs && i >= cgraphs[i_graph + 1].offset) {
            i_graph++;
        }
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (node->src[s] != nullptr) {
                use(node->src[s], i_graph, /*write =*/ false);
            }
        }
        if (node->view_src != nullptr) {
            use(node, i_graph, /*write =*/ true);
        }
    }
    return uses;
}

// How many subgraphs the first graph has to be ahead, so that each graph finds the shared tensors as if it ran alone.
static int ggml_backend_meta_get_leapfrog_lag(
        const ggml_backend_meta_context::tensor_uses & first, const ggml_backend_meta_context::tensor_uses & second) {
    int lag = 0;
    for (const auto & [tensor, u1] : first) {
        const auto it = second.find(tensor);
        if (it == second.end()) {
            continue;
        }
        const auto & u2 = it->second;
        if (u1.last_write >= 0) {
            lag = std::max(lag, u1.last_write - u2.first);
        }
        if (u2.last_write >= 0) {
            lag = std::max(lag, u1.last - u2.first_write);
        }
    }
    return lag;
}

// The subgraphs of the two graphs take turns: while one computes, the results of the other are reduced.
static enum ggml_status ggml_backend_meta_leapfrog_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    ggml_status status = ggml_backend_meta_graph_compute_impl(backend, cgraph, GGML_BACKEND_META_BUILD);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }

    // with more than this there is little left to do at the same time
    const int max_lag = 4;
    int lag = ggml_backend_meta_get_leapfrog_lag(backend_ctx->held_uses, ggml_backend_meta_get_tensor_uses(backend_ctx, cgraph));
    if (lag > max_lag) {
        lag = -1;
    }
    for (const auto * syncs : { &backend_ctx->held.subgraph_sync, &backend_ctx->subgraph_sync }) {
        const int group = syncs == &backend_ctx->subgraph_sync;
        for (const auto & sync : *syncs) {
            if (lag < 0 || sync.type == ggml_backend_meta_context::SYNC_NONE) {
                continue;
            }
            if (sync.type == ggml_backend_meta_context::SYNC_FIRST) {
                continue; // the devices copy it in the order of their queues, and it belongs to its graph
            }
            // a shared tensor is only up to date once it is reduced, which the lag does not know about
            const ggml_tensor * node = sync.nodes[0];
            if (sync.type != ggml_backend_meta_context::SYNC_ALLREDUCE || (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE) ||
                    !backend_ctx->comm_allreduce_begin(backend_ctx->comm_ctx, const_cast<ggml_tensor **>(sync.nodes.data()), group, /*probe =*/ true)) {
                lag = -1;
            }
        }
    }
    if (lag != backend_ctx->leapfrog_lag) {
        backend_ctx->leapfrog_lag = lag;
        if (lag < 0) {
            GGML_LOG_INFO("%s: these graphs can't take turns, they run one after the other\n", __func__);
        } else {
            GGML_LOG_INFO("%s: two graphs of %zu and %zu parts take turns, the second one %d parts behind\n",
                __func__, backend_ctx->held.n_subgraphs, backend_ctx->n_subgraphs, lag);
        }
    }
    if (lag < 0) {
        status = ggml_backend_meta_leapfrog_submit_held(backend);
        return status != GGML_STATUS_SUCCESS ? status : ggml_backend_meta_graph_compute_impl(backend, nullptr, GGML_BACKEND_META_SUBMIT);
    }
    backend_ctx->leapfrog = ggml_backend_meta_context::LEAPFROG_OFF;

    auto submit = [&](int group, size_t i) -> ggml_status {
        const auto & sync = (group == 0 ? backend_ctx->held.subgraph_sync : backend_ctx->subgraph_sync)[i];
        backend_ctx->comm_allreduce_wait(backend_ctx->comm_ctx, group);
        for (const size_t j : backend_ctx->start_order) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_cgraph * cgraph_ij = (group == 0 ? backend_ctx->held.cgraphs[j] : bcj.cgraphs)[i].cgraph_main;
            if (cgraph_ij->n_nodes == 0) {
                continue;
            }
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cgraph_ij);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        if (sync.type == ggml_backend_meta_context::SYNC_ALLREDUCE &&
                !backend_ctx->comm_allreduce_begin(backend_ctx->comm_ctx, const_cast<ggml_tensor **>(sync.nodes.data()), group, /*probe =*/ false)) {
            return GGML_STATUS_FAILED;
        }
        if (sync.type == ggml_backend_meta_context::SYNC_FIRST) {
            ggml_backend_meta_copy_first(backend_ctx, sync);
        }
        return GGML_STATUS_SUCCESS;
    };
    const size_t n_turns = std::max(backend_ctx->held.n_subgraphs, backend_ctx->n_subgraphs + lag);
    for (size_t i = 0; i < n_turns; i++) {
        if (i < backend_ctx->held.n_subgraphs) {
            status = submit(0, i);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        if (i >= (size_t) lag && i - lag < backend_ctx->n_subgraphs) {
            status = submit(1, i - lag);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    for (int group = 0; group < 2; group++) {
        backend_ctx->comm_allreduce_wait(backend_ctx->comm_ctx, group);
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    switch (backend_ctx->leapfrog) {
        case ggml_backend_meta_context::LEAPFROG_OFF:
            break;
        case ggml_backend_meta_context::LEAPFROG_FIRST: {
            backend_ctx->swap_held();
            const ggml_status status = ggml_backend_meta_graph_compute_impl(backend, cgraph, GGML_BACKEND_META_BUILD);
            backend_ctx->held_uses = ggml_backend_meta_get_tensor_uses(backend_ctx, cgraph);
            backend_ctx->swap_held();
            backend_ctx->leapfrog = ggml_backend_meta_context::LEAPFROG_HELD;
            return status;
        }
        case ggml_backend_meta_context::LEAPFROG_HELD: {
            // the first graph has more than one part for this backend, with something in between
            const ggml_status status = ggml_backend_meta_leapfrog_submit_held(backend);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        } break;
        case ggml_backend_meta_context::LEAPFROG_SECOND:
            return ggml_backend_meta_leapfrog_compute(backend, cgraph);
    }
    return ggml_backend_meta_graph_compute_impl(backend, cgraph, GGML_BACKEND_META_BUILD_AND_SUBMIT);
}

bool ggml_backend_meta_leapfrog_begin(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    GGML_ASSERT(backend_ctx->leapfrog == ggml_backend_meta_context::LEAPFROG_OFF);
    if (backend_ctx->comm_allreduce_begin == nullptr || backend_ctx->comm_allreduce_wait == nullptr) {
        return false;
    }
    backend_ctx->leapfrog = ggml_backend_meta_context::LEAPFROG_FIRST;
    return true;
}

void ggml_backend_meta_leapfrog_next(ggml_backend_t meta_backend) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    backend_ctx->leapfrog = backend_ctx->leapfrog == ggml_backend_meta_context::LEAPFROG_HELD ?
        ggml_backend_meta_context::LEAPFROG_SECOND : ggml_backend_meta_context::LEAPFROG_OFF;
}

enum ggml_status ggml_backend_meta_leapfrog_end(ggml_backend_t meta_backend) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    if (backend_ctx->leapfrog == ggml_backend_meta_context::LEAPFROG_HELD ||
            backend_ctx->leapfrog == ggml_backend_meta_context::LEAPFROG_SECOND) {
        return ggml_backend_meta_leapfrog_submit_held(meta_backend);
    }
    backend_ctx->leapfrog = ggml_backend_meta_context::LEAPFROG_OFF;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_graph_optimize(
        ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (n_backends == 0) {
        return;
    }

    ggml_backend_t simple_0 = ggml_backend_meta_simple_backend(backend, 0);
    auto graph_optimize_0 = simple_0->iface.graph_optimize;
    if (graph_optimize_0 == nullptr) {
        return;
    }

    for (size_t j = 1; j < n_backends; j++) {
        if (ggml_backend_meta_simple_backend(backend, j)->iface.graph_optimize != graph_optimize_0) {
            return;
        }
    }

    graph_optimize_0(simple_0, cgraph, params);
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    const auto & simple_events = ((ggml_backend_meta_event_context *) event->context)->simple_events;
    for (size_t i = 0; i < simple_events.size(); i++) {
        ggml_backend_event_record(simple_events[i].get(), ggml_backend_meta_simple_backend(backend, i));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(event->device == backend->device);
    const auto & simple_events = ((ggml_backend_meta_event_context *) event->context)->simple_events;
    for (size_t i = 0; i < simple_events.size(); i++) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, i), simple_events[i].get());
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

struct ggml_tensor * ggml_backend_meta_get_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    GGML_ASSERT(index < ggml_backend_meta_buffer_n_bufs(tensor->buffer));
    return ggml_backend_meta_buffer_simple_tensor(tensor, index);
}

bool ggml_backend_meta_get_top_k(ggml_backend_t meta_backend, const ggml_tensor * tensor, int64_t n_rows, int64_t k, int32_t * ids, float * vals) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);

    // with more of them there is less to gain, and the buffers have a fixed size
    const int64_t k_max      = 128;
    const int64_t n_rows_max = 64;

    if (backend_ctx->top_k_unsupported || k < 1 || k > k_max || n_rows < 1 || n_rows > n_rows_max || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1 || n_rows > tensor->ne[1] || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return false;
    }
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_0 || split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return false;
    }

    std::vector<const ggml_tensor *> slices(n_backends);
    std::vector<const void *>        src(n_backends);
    for (size_t j = 0; j < n_backends; j++) {
        slices[j] = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        src[j]    = slices[j]->data;
        if (slices[j]->ne[0] != 0 && slices[j]->ne[0] < k) {
            return false;
        }
    }

    // the same graphs again can keep their uid, which spares sending them to remote devices
    auto & cache = backend_ctx->top_k_cache;
    auto it = std::find_if(cache.begin(), cache.end(), [&](const ggml_backend_meta_context::top_k_graphs & g) {
        return g.k == k && g.n_rows == n_rows && g.src == src;
    });
    if (it == cache.end()) {
        const size_t size_half = GGML_PAD(k_max*n_rows_max*sizeof(float), 1024);
        if (backend_ctx->top_k_bufs.empty()) {
            std::vector<ggml_backend_buffer_ptr> bufs;
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);
                bufs.emplace_back(ggml_backend_alloc_buffer(simple_backend, 2*size_half));
                if (bufs.back() == nullptr) {
                    return false;
                }
            }
            backend_ctx->top_k_bufs = std::move(bufs);
        }
        if (cache.size() >= 32) {
            cache.clear();
        }

        const size_t n_tensors = 8;
        ggml_init_params params = {
            /*.mem_size   =*/ n_backends*(n_tensors*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_tensors, /*grads =*/ false)),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_backend_meta_context::top_k_graphs g;
        g.k      = k;
        g.n_rows = n_rows;
        g.src    = src;
        g.ctx.reset(ggml_init(params));
        for (size_t j = 0; j < n_backends; j++) {
            if (slices[j]->ne[0] == 0) {
                g.ids    .push_back(nullptr);
                g.vals   .push_back(nullptr);
                g.cgraphs.push_back(nullptr);
                continue;
            }
            ggml_context * ctx = g.ctx.get();
            ggml_backend_buffer_t buf = backend_ctx->top_k_bufs[j].get();

            // a leaf, so that the graph does not compute the slice again
            ggml_tensor * slice = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, slices[j]->ne[0], n_rows);
            slice->buffer = slices[j]->view_src != nullptr ? slices[j]->view_src->buffer : slices[j]->buffer;
            slice->data   = slices[j]->data;

            ggml_tensor * ids_j = ggml_top_k(ctx, slice, k);
            GGML_ASSERT(ggml_backend_tensor_alloc(buf, ids_j, ggml_backend_buffer_get_base(buf)) == GGML_STATUS_SUCCESS);

            ggml_tensor * column = ggml_reshape_3d(ctx, slice, 1, slice->ne[0], n_rows);
            GGML_ASSERT(ggml_backend_view_init(column) == GGML_STATUS_SUCCESS);

            ggml_tensor * vals_j = ggml_get_rows(ctx, column, ids_j);
            GGML_ASSERT(ggml_backend_tensor_alloc(buf, vals_j, (char *) ggml_backend_buffer_get_base(buf) + size_half) == GGML_STATUS_SUCCESS);

            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);
            if (!ggml_backend_supports_op(simple_backend, ids_j) || !ggml_backend_supports_op(simple_backend, vals_j)) {
                backend_ctx->top_k_unsupported = true;
                return false;
            }

            ggml_cgraph * cgraph = ggml_new_graph_custom(ctx, n_tensors, /*grads =*/ false);
            ggml_build_forward_expand(cgraph, vals_j);
            cgraph->uid = ggml_graph_next_uid();

            g.ids    .push_back(ids_j);
            g.vals   .push_back(vals_j);
            g.cgraphs.push_back(cgraph);
        }
        cache.push_back(std::move(g));
        it = cache.end() - 1;
    }

    const size_t n_part = k*n_rows;
    std::vector<int32_t> ids_all (n_part*n_backends);
    std::vector<float>   vals_all(n_part*n_backends);
    bool ok = true;
    for (size_t j = 0; j < n_backends && ok; j++) {
        if (it->cgraphs[j] != nullptr) {
            ok = ggml_backend_graph_compute_async(ggml_backend_meta_simple_backend(meta_backend, j), it->cgraphs[j]) == GGML_STATUS_SUCCESS;
        }
    }
    for (size_t j = 0; j < n_backends && ok; j++) {
        if (it->cgraphs[j] != nullptr) {
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);
            ggml_backend_tensor_get_async(simple_backend, it->ids [j], ids_all .data() + j*n_part, 0, n_part*sizeof(int32_t));
            ggml_backend_tensor_get_async(simple_backend, it->vals[j], vals_all.data() + j*n_part, 0, n_part*sizeof(float));
        }
    }
    ggml_backend_synchronize(meta_backend);
    if (!ok) {
        return false;
    }

    std::vector<std::pair<float, int32_t>> row;
    for (int64_t i = 0; i < n_rows; i++) {
        row.clear();
        int64_t offset = 0;
        for (size_t j = 0; j < n_backends; j++) {
            for (int64_t l = 0; l < k && it->cgraphs[j] != nullptr; l++) {
                const size_t pos = j*n_part + i*k + l;
                row.emplace_back(vals_all[pos], (int32_t) offset + ids_all[pos]);
            }
            offset += slices[j]->ne[0];
        }
        std::partial_sort(row.begin(), row.begin() + k, row.end(), [](const auto & a, const auto & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (int64_t l = 0; l < k; l++) {
            vals[i*k + l] = row[l].first;
            ids [i*k + l] = row[l].second;
        }
    }
    return true;
}

bool ggml_backend_meta_copy_matrices_async(ggml_backend_t meta_backend, const ggml_tensor * src, int64_t i_src, ggml_tensor * dst, int64_t i_dst, int64_t n) {
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    if (!ggml_backend_buffer_is_meta(src->buffer) || !ggml_backend_buffer_is_meta(dst->buffer)) {
        return false;
    }
    GGML_ASSERT(i_src + n <= src->ne[2] && i_dst + n <= dst->ne[2]);

    const int axis = ggml_backend_meta_get_split_state(src, /*assume_sync =*/ false).axis;
    if (axis != ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false).axis || axis == GGML_BACKEND_SPLIT_AXIS_2 || axis == GGML_BACKEND_SPLIT_AXIS_3) {
        return false;
    }
    for (size_t j = 0; j < n_backends; j++) {
        const ggml_tensor * src_j = ggml_backend_meta_buffer_simple_tensor(src, j);
        const ggml_tensor * dst_j = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (src_j == nullptr || dst_j == nullptr || src_j->type != dst_j->type || src_j->ne[0] != dst_j->ne[0] || src_j->ne[1] != dst_j->ne[1]) {
            return false;
        }
        for (int i = 0; i < 3; i++) {
            if (src_j->nb[i] != dst_j->nb[i]) {
                return false;
            }
        }
    }

    // not ggml_view_3d, the meta buffers keep the slices of each view until the next graph is built
    auto view = [n](const ggml_tensor * t, int64_t i) {
        ggml_tensor res = *t;
        res.ne[2]     = n;
        res.nb[3]     = n*t->nb[2];
        res.view_src  = const_cast<ggml_tensor *>(t->view_src != nullptr ? t->view_src : t);
        res.view_offs = t->view_offs + i*t->nb[2];
        res.data      = (char *) t->data + i*t->nb[2];
        return res;
    };
    for (size_t j = 0; j < n_backends; j++) {
        const ggml_tensor * src_j = ggml_backend_meta_buffer_simple_tensor(src, j);
        const ggml_tensor * dst_j = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (ggml_nelements(src_j) == 0) {
            continue;
        }
        const ggml_tensor view_src = view(src_j, i_src);
        ggml_tensor       view_dst = view(dst_j, i_dst);
        ggml_backend_t backend_j = ggml_backend_meta_simple_backend(meta_backend, j);
        ggml_backend_tensor_copy_async(backend_j, backend_j, &view_src, &view_dst);
    }
    return true;
}
