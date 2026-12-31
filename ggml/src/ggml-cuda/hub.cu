#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "hub.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#if !defined(GGML_USE_MUSA)

static constexpr int GGML_CUDA_HUB_BLOCKS     = 8;
static constexpr int GGML_CUDA_HUB_BLOCK_SIZE = 256;

static __device__ __forceinline__ void ggml_cuda_hub_wait(const volatile int * p, int token) {
    while (*p != token) {
#if defined(GGML_USE_HIP)
        __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        __nanosleep(100);
#else
        // no __nanosleep before Volta: about 100 ns between two reads of the host memory
        for (const uint32_t t0 = clock(); (uint32_t) clock() - t0 < 170; ) {}
#endif // GGML_USE_HIP
    }
}

// Steps 1 to 3 of ggml-backend-hub.h for one device. The blocks each take a stripe of the vectors and signal it.
template <typename T_wire>
static __global__ void ggml_cuda_hub_kernel(
        float        * __restrict__ data,
        T_wire       * __restrict__ contrib,
        const T_wire * __restrict__ result,
        int                * arrival,
        const volatile int * ready,
        int                * consumed,
        int                  count,
        int                  token,
        bool                 zero,
        bool                 contribute,
        bool                 store) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);

    const int gtid = blockIdx.x*blockDim.x + threadIdx.x;
    const int gnt  = gridDim.x*blockDim.x;

    for (int i = gtid; contribute && i*ELEMS_PER_VEC < count; i += gnt) {
        const int off = i*ELEMS_PER_VEC;
        T_wire wire[ELEMS_PER_VEC];
        // the buffers have room for whole vectors, the tensor does not
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            wire[k] = ggml_cuda_cast<T_wire>(zero || off + k >= count ? 0.0f : data[off + k]);
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&contrib[off], wire);
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        if (contribute) {
            *(volatile int *) (arrival + blockIdx.x*GGML_BACKEND_HUB_STRIDE) = token;
            __threadfence_system();
        }
        if (store) {
            ggml_cuda_hub_wait(ready, token);
        }
    }
    if (!store) {
        return;
    }
    __syncthreads();
    __threadfence_system();

    for (int i = gtid; i*ELEMS_PER_VEC < count; i += gnt) {
        const int off = i*ELEMS_PER_VEC;
        T_wire wire[ELEMS_PER_VEC];
        ggml_cuda_memcpy_1<sizeof(wire)>(wire, &result[off]);
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            if (off + k < count) {
                data[off + k] = ggml_cuda_cast<float>(wire[k]);
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        *(volatile int *) (consumed + blockIdx.x*GGML_BACKEND_HUB_STRIDE) = token;
        __threadfence_system();
    }
}

struct ggml_cuda_hub_mapping {
    uint8_t * host = nullptr;
    uint8_t * dev  = nullptr;

    bool alloc(size_t bytes) {
        if (cudaHostAlloc((void **) &host, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            host = nullptr;
            return false;
        }
        memset(host, 0, bytes);
        return cudaHostGetDevicePointer((void **) &dev, host, 0) == cudaSuccess;
    }

    ~ggml_cuda_hub_mapping() {
        if (host != nullptr) {
            CUDA_CHECK(cudaFreeHost(host));
        }
    }
};

struct ggml_cuda_hub_priv {
    std::vector<int>                                    devices;
    std::vector<std::unique_ptr<ggml_cuda_hub_mapping>> contrib;
    ggml_cuda_hub_mapping                               result;
    ggml_cuda_hub_mapping                               signals; // arrival, consumed, ready
};

ggml_backend_hub * ggml_backend_cuda_hub_init(ggml_backend_t * backends, size_t n_backends, size_t slot_bytes, int n_slots) {
    auto hub  = std::make_unique<ggml_backend_hub>();
    auto priv = std::make_unique<ggml_cuda_hub_priv>();
    memset(hub.get(), 0, sizeof(*hub));
    if (n_backends == 0 || n_backends > sizeof(hub->contrib)/sizeof(hub->contrib[0])) {
        return nullptr;
    }
    hub->n_devices  = (int) n_backends;
    hub->n_slots    = n_slots;
    hub->n_blocks   = GGML_CUDA_HUB_BLOCKS;
    hub->slot_bytes = slot_bytes;

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
        const int device = ((ggml_backend_cuda_context *) backends[i]->context)->device;
        // a device cannot wait for a result that needs work it has yet to do for another rank
        if (std::find(priv->devices.begin(), priv->devices.end(), device) != priv->devices.end() ||
                ggml_cuda_info().device_count > ggml_cuda_info().physical_device_count) {
            return nullptr;
        }
        priv->devices.push_back(device);
        ggml_cuda_set_device(device);
        priv->contrib.push_back(std::make_unique<ggml_cuda_hub_mapping>());
        if (!priv->contrib.back()->alloc(n_slots*slot_bytes)) {
            return nullptr;
        }
        hub->contrib[i] = priv->contrib.back()->host;
    }
    const size_t n_signals = ggml_backend_hub_signal(hub.get(), n_slots, 0, 0);
    if (!priv->result.alloc(n_slots*slot_bytes) ||
            !priv->signals.alloc((2*n_signals + n_slots*GGML_BACKEND_HUB_STRIDE)*sizeof(int))) {
        return nullptr;
    }
    hub->result   = priv->result.host;
    hub->arrival  = (volatile int *) priv->signals.host;
    hub->consumed = hub->arrival + n_signals;
    hub->ready    = hub->consumed + n_signals;
    hub->priv     = priv.release();
    return hub.release();
}

void ggml_backend_cuda_hub_free(ggml_backend_hub * hub) {
    delete (ggml_cuda_hub_priv *) hub->priv;
    delete hub;
}

void ggml_backend_cuda_hub_launch(ggml_backend_hub * hub, ggml_backend_t * backends, ggml_tensor ** tensors,
                                  int64_t offset, int64_t count, enum ggml_type wire_type, int slot, int token,
                                  bool contribute, bool store) {
    const auto * priv = (const ggml_cuda_hub_priv *) hub->priv;
    auto to_dev = [&](const volatile int * p) {
        return (int *) (priv->signals.dev + ((const uint8_t *) p - priv->signals.host));
    };
    for (int i = 0; i < hub->n_devices; ++i) {
        auto * cuda_ctx = (ggml_backend_cuda_context *) backends[i]->context;
        GGML_ASSERT(cuda_ctx->device == priv->devices[i]);
        ggml_cuda_set_device(cuda_ctx->device);
        float      * data = (float *) tensors[i]->data + offset;
        const bool   zero = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;

        uint8_t       * contrib  = priv->contrib[i]->dev + slot*hub->slot_bytes;
        const uint8_t * result   = priv->result.dev      + slot*hub->slot_bytes;
        int           * arrival  = to_dev(hub->arrival  + ggml_backend_hub_signal(hub, slot, i, 0));
        int           * consumed = to_dev(hub->consumed + ggml_backend_hub_signal(hub, slot, i, 0));
        const int     * ready    = to_dev(hub->ready    + slot*GGML_BACKEND_HUB_STRIDE);

        if (wire_type == GGML_TYPE_BF16) {
            ggml_cuda_hub_kernel<nv_bfloat16><<<GGML_CUDA_HUB_BLOCKS, GGML_CUDA_HUB_BLOCK_SIZE, 0, cuda_ctx->stream()>>>(
                data, (nv_bfloat16 *) contrib, (const nv_bfloat16 *) result, arrival, ready, consumed, (int) count, token, zero, contribute, store);
        } else {
            GGML_ASSERT(wire_type == GGML_TYPE_F32);
            ggml_cuda_hub_kernel<float><<<GGML_CUDA_HUB_BLOCKS, GGML_CUDA_HUB_BLOCK_SIZE, 0, cuda_ctx->stream()>>>(
                data, (float *) contrib, (const float *) result, arrival, ready, consumed, (int) count, token, zero, contribute, store);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

#else // GGML_USE_MUSA

ggml_backend_hub * ggml_backend_cuda_hub_init(ggml_backend_t *, size_t, size_t, int) {
    return nullptr;
}
void ggml_backend_cuda_hub_free(ggml_backend_hub *) {
}
void ggml_backend_cuda_hub_launch(ggml_backend_hub *, ggml_backend_t *, ggml_tensor **, int64_t, int64_t, enum ggml_type, int, int, bool, bool) {
}

#endif // !GGML_USE_MUSA
