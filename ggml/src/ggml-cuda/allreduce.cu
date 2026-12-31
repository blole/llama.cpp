#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__linux__) && !defined(GGML_USE_HIP)
#include <dirent.h>
#include <limits.h>
#include <stdlib.h>
#define GGML_CUDA_AR_BOARDS
#endif

// here rather than in common.cuh, since a change there recompiles every CUDA file
#define GGML_CUDA_CC_MAXWELL 500

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two or more GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on all GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
//     With more than two GPUs each one sums only its own slice of the tensor
//     and the others fetch that sum, so that what a GPU receives stays below
//     twice the tensor's size however many GPUs there are.
//
// Two GPUs on one board with a PCIe switch of its own, as on a Tesla M60, reach
// each other's memory through that switch, much faster than host memory, whose
// link they share.  Such pairs sum between themselves first and stage only the
// board's sum through host memory, half of it each ("boards" below).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// With more than two GPUs a GPU spins on the arrival int of each peer in turn.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU), the peers only read, so we
// don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// What one launch of the chunked kernel needs to know about all ranks, its own
// included: where each one stages its data and where it signals.
struct ggml_cuda_ar_ranks {
    const void * host[GGML_CUDA_MAX_DEVICES];
    int        * arrival[GGML_CUDA_MAX_DEVICES];
    int          n;
    int          rank;
};

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- supports float, half, and bfloat16.
//
// All GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine and the
// peers' host buffers carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to the own arrival int; spin until
//                          every peer's arrival int == token.
//   Phase 3 (all threads): read T_wire vectors from each peer's host buffer
//                          and sum them with the local sendbuf value (also
//                          rounded through T_wire so that all GPUs truncate
//                          identically), in the order of the ranks -- this
//                          guarantees bit-equivalent results on all devices.
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        ggml_cuda_ar_ranks          ranks,
        int                         count,
        int                         token) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot of each peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        ggml_cuda_ar_signal_set(ranks.arrival[ranks.rank] + bid * ARRIVAL_INTS, token);
        __threadfence_system(); // make our signal visible system-wide

        for (int r = 0; r < ranks.n; ++r) {
            if (r == ranks.rank) {
                continue;
            }
            const int * other_slot = ranks.arrival[r] + bid * ARRIVAL_INTS;
            while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
                // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#else
                // no __nanosleep before Volta: about 100 ns between two reads of the host memory
                for (const uint32_t t0 = clock(); (uint32_t) clock() - t0 < 170; ) {}
#endif // GGML_USE_HIP
            }
        }
    }

    __syncthreads();

    // Acquire the peers' host writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read the peers' T_wire vectors, cast the own values through
    // T_wire for bit-equivalence, sum in rank order in float precision, and
    // write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            float sum[ELEMS_PER_VEC];
            for (int r = 0; r < ranks.n; ++r) {
                T_wire wire[ELEMS_PER_VEC];
                if (r == ranks.rank) {
                    #pragma unroll
                    for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                        wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                    }
                } else {
                    ggml_cuda_memcpy_1<sizeof(wire)>(wire, static_cast<const T_wire *>(ranks.host[r]) + off);
                }
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    const float v = ggml_cuda_cast<float>(wire[k]);
                    sum[k] = r == 0 ? v : sum[k] + v;
                }
            }
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(sum[k]);
            }
        }
        if (bid == 0 && tid < count - tail) {
            float sum = 0.0f;
            for (int r = 0; r < ranks.n; ++r) {
                const float v = ggml_cuda_cast<float>(r == ranks.rank ?
                    ggml_cuda_cast<T_wire>(sendbuf[tail + tid]) : static_cast<const T_wire *>(ranks.host[r])[tail + tid]);
                sum = r == 0 ? v : sum + v;
            }
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(sum);
        }
    }
}

// Spin until another rank's block has signalled `token`.
static __device__ __forceinline__ void ggml_cuda_ar_wait(const int * p, int token) {
    while (ggml_cuda_ar_signal_get(p) != token) {
#ifdef GGML_USE_HIP
        // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
        __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        __nanosleep(100);
#else
        // no __nanosleep before Volta: about 100 ns between two reads of the host memory
        for (const uint32_t t0 = clock(); (uint32_t) clock() - t0 < 170; ) {}
#endif // GGML_USE_HIP
    }
}

// Chunked kernel AllReduce in two rounds, for more than two GPUs: each GPU sums
// one slice of the tensor and fetches the sums of the other slices.  It waits
// for its peers twice, but reads 2*(n - 1)/n times the tensor's size over PCIe
// instead of (n - 1) times.
//
// host_mine holds this rank's contributions to the slices of the others and,
// in the place of its own slice, that slice's sum.  Block b handles the same
// stripe of every slice on all GPUs, so it only waits for block b of the peers.
// The second signal is the int after the first in the block's arrival slot.
// count must be a multiple of the vector size.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_scatter_kernel(
        T_dst *            buf,
        T_wire *           host_mine,
        ggml_cuda_ar_ranks ranks,
        int                count,
        int                token) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int nt        = blockDim.x;
    const int gtid      = blockIdx.x * nt + threadIdx.x;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int slice     = (count_vec + ranks.n - 1) / ranks.n; // vectors per slice, the last ones can be shorter
    const int own_begin = ranks.rank * slice;
    const int own_end   = min(own_begin + slice, count_vec);
    int * const arrival = ranks.arrival[ranks.rank] + blockIdx.x * ARRIVAL_INTS;

    // Contributions to the slices of the others.
    for (int r = 0; r < ranks.n; ++r) {
        if (r == ranks.rank) {
            continue;
        }
        const int end = min((r + 1) * slice, count_vec);
        for (int i = r * slice + gtid; i < end; i += gnt) {
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(buf[i * ELEMS_PER_VEC + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[i * ELEMS_PER_VEC], wire);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ggml_cuda_ar_signal_set(arrival, token);
        __threadfence_system();
        for (int r = 0; r < ranks.n; ++r) {
            if (r != ranks.rank) {
                ggml_cuda_ar_wait(ranks.arrival[r] + blockIdx.x * ARRIVAL_INTS, token);
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    // Sum the own slice in rank order, and round it like the peers will get it.
    for (int i = own_begin + gtid; i < own_end; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        float sum[ELEMS_PER_VEC];
        for (int r = 0; r < ranks.n; ++r) {
            T_wire wire[ELEMS_PER_VEC];
            if (r == ranks.rank) {
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = ggml_cuda_cast<T_wire>(buf[off + k]);
                }
            } else {
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, static_cast<const T_wire *>(ranks.host[r]) + off);
            }
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const float v = ggml_cuda_cast<float>(wire[k]);
                sum[k] = r == 0 ? v : sum[k] + v;
            }
        }
        T_wire wire[ELEMS_PER_VEC];
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            wire[k]      = ggml_cuda_cast<T_wire>(sum[k]);
            buf[off + k] = ggml_cuda_cast<T_dst>(wire[k]);
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ggml_cuda_ar_signal_set(arrival + 1, token);
        __threadfence_system();
        for (int r = 0; r < ranks.n; ++r) {
            if (r != ranks.rank) {
                ggml_cuda_ar_wait(ranks.arrival[r] + blockIdx.x * ARRIVAL_INTS + 1, token);
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    // The sums of the other slices.
    for (int r = 0; r < ranks.n; ++r) {
        if (r == ranks.rank) {
            continue;
        }
        const int end = min((r + 1) * slice, count_vec);
        for (int i = r * slice + gtid; i < end; i += gnt) {
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, static_cast<const T_wire *>(ranks.host[r]) + i * ELEMS_PER_VEC);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                buf[i * ELEMS_PER_VEC + k] = ggml_cuda_cast<T_dst>(wire[k]);
            }
        }
    }
}

#ifdef GGML_CUDA_AR_BOARDS
// What one launch of the boards kernel needs to know.  A tensor has two halves.
// Of two GPUs on one board each one owns a half, a GPU alone owns both.
struct ggml_cuda_ar_boards {
    const void * host[GGML_CUDA_MAX_DEVICES];
    int        * arrival[GGML_CUDA_MAX_DEVICES];
    int8_t       owns[GGML_CUDA_MAX_DEVICES];  // bit 0: first half, bit 1: second half
    void       * inbox;        // in this GPU's memory, written by its mate
    void       * inbox_mate;   // in the mate's memory, nullptr without a mate
    int        * flags;        // two ints per block, next to the inbox
    int        * flags_mate;
    int          n;
    int          rank;
    bool         one_board;    // all GPUs are on one board: nothing goes through host memory
};

// Copies the vectors [begin, end) of ELEMS elements that belong to this block, the
// same ones as "for (i = begin + gtid; i < end; i += gnt)" does over all its threads.
// Neighbouring threads copy neighbouring bytes also when such a vector is wider than
// one store: with gaps between them the stores don't leave the GPU as whole lines, and
// writing to the mate is several times slower.
template <int ELEMS, typename T>
static __device__ __forceinline__ void ggml_cuda_ar_copy_block(T * dst, const T * src, int begin, int end) {
    constexpr int STEP   = ggml_cuda_get_max_cpy_bytes() / sizeof(T);
    constexpr int STORES = ELEMS / STEP;
    static_assert(ELEMS % STEP == 0, "whole stores only");
    const int nt = blockDim.x;
    for (int row = begin + blockIdx.x * nt; row < end; row += gridDim.x * nt) {
        #pragma unroll
        for (int k = 0; k < STORES; ++k) {
            const int j = row * STORES + k * nt + threadIdx.x;
            if (j < end * STORES) {
                ggml_cuda_memcpy_1<STEP * sizeof(T)>(dst + j * STEP, src + j * STEP);
            }
        }
    }
}

// Chunked kernel AllReduce with boards of two GPUs:
//   1. Mates send each other their contribution to the half that the other owns.
//   2. The owner of a half adds its own and stages the board's sum in host memory.
//   3. The owners of the same half on all boards sum those, in the order of the
//      ranks and from T_wire, so that the results are bit-equivalent.
//   4. Mates send each other the finished halves.
// Per link to the host the tensor goes out once and comes in (boards - 1) times.
// Mates send T_dst, as their link is fast: with T_wire every step would round
// once more.  Only the boards' sums are rounded, so this is closer to the exact
// sum than the kernels above.
// The signals work like those of the kernels above, between mates in GPU memory.
// count must be a multiple of the vector size.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_boards_kernel(
        T_dst *             buf,
        T_wire *            host_mine,
        ggml_cuda_ar_boards b,
        int                 count,
        int                 token) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int nt        = blockDim.x;
    const int gtid      = blockIdx.x * nt + threadIdx.x;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int mid       = count_vec / 2;
    const int owns      = b.owns[b.rank];
    const int slot      = blockIdx.x * ARRIVAL_INTS;
    const bool mate     = b.inbox_mate != nullptr;
    T_dst * const inbox      = static_cast<T_dst *>(b.inbox);
    T_dst * const inbox_mate = static_cast<T_dst *>(b.inbox_mate);

    // the owned part, and for a GPU with a mate the other one
    const int own_begin   = owns & 1 ? 0 : mid;
    const int own_end     = owns & 2 ? count_vec : mid;
    const int other_begin = owns & 1 ? mid : 0;
    const int other_end   = owns & 1 ? count_vec : mid;

    if (mate) {
        ggml_cuda_ar_copy_block<ELEMS_PER_VEC>(inbox_mate, buf, other_begin, other_end);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            ggml_cuda_ar_signal_set(b.flags_mate + slot, token);
            __threadfence_system();
            ggml_cuda_ar_wait(b.flags + slot, token);
        }
        __syncthreads();
        __threadfence_system();
    }

    // This board's sum of the owned part, kept in buf.
    for (int i = own_begin + gtid; i < own_end; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        if (mate) {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                buf[off + k] = ggml_cuda_cast<T_dst>(ggml_cuda_cast<float>(buf[off + k]) + ggml_cuda_cast<float>(inbox[off + k]));
            }
        }
        if (!b.one_board) {
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(buf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (!b.one_board) {
        if (threadIdx.x == 0) {
            ggml_cuda_ar_signal_set(b.arrival[b.rank] + slot, token);
            __threadfence_system();
            for (int r = 0; r < b.n; ++r) {
                if (r != b.rank && (b.owns[r] & owns)) {
                    ggml_cuda_ar_wait(b.arrival[r] + slot, token);
                }
            }
        }
        __syncthreads();
        __threadfence_system();

        for (int i = own_begin + gtid; i < own_end; i += gnt) {
            const int off  = i * ELEMS_PER_VEC;
            const int part = i < mid ? 1 : 2;
            float sum[ELEMS_PER_VEC];
            bool  first = true;
            for (int r = 0; r < b.n; ++r) {
                if (!(b.owns[r] & part)) {
                    continue;
                }
                T_wire wire[ELEMS_PER_VEC];
                if (r == b.rank) {
                    #pragma unroll
                    for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                        wire[k] = ggml_cuda_cast<T_wire>(buf[off + k]);
                    }
                } else {
                    ggml_cuda_memcpy_1<sizeof(wire)>(wire, static_cast<const T_wire *>(b.host[r]) + off);
                }
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    const float v = ggml_cuda_cast<float>(wire[k]);
                    sum[k] = first ? v : sum[k] + v;
                }
                first = false;
            }
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                buf[off + k] = ggml_cuda_cast<T_dst>(sum[k]);
            }
        }
        __syncthreads();
    }

    if (mate) {
        ggml_cuda_ar_copy_block<ELEMS_PER_VEC>(inbox_mate, buf, own_begin, own_end);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            ggml_cuda_ar_signal_set(b.flags_mate + slot + 1, token);
            __threadfence_system();
            ggml_cuda_ar_wait(b.flags + slot + 1, token);
        }
        __syncthreads();
        __threadfence_system();
        ggml_cuda_ar_copy_block<ELEMS_PER_VEC>(buf, inbox, other_begin, other_end);
    }
}
#endif // GGML_CUDA_AR_BOARDS

// ---------------------------------------------------------------------------
// Kernels for the AllReduce beside the computing (ggml_cuda_ar_allreduce_begin)
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_pack_kernel(const T_dst * src, T_wire * dst, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[i] = ggml_cuda_cast<T_wire>(src[i]);
    }
}

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_unpack_kernel(const T_wire * src, T_dst * dst, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[i] = ggml_cuda_cast<T_dst>(src[i]);
    }
}

template <typename T>
static __global__ void ggml_cuda_ar_add_mate_kernel(T * dst, const T * src, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[i] = ggml_cuda_cast<T>(ggml_cuda_cast<float>(dst[i]) + ggml_cuda_cast<float>(src[i]));
    }
}

// Sums this GPU's values with those of n - 1 others, in the order of the ranks and
// from T_wire, so that all get the same.  src holds the others' one after the other.
// If the sum goes on to other GPUs (out), it is rounded to T_wire here as well.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_sum_kernel(T_dst * dst, const T_wire * src, T_wire * out, int count, int n, int rank) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float own = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(dst[i]));
        float sum = 0.0f;
        for (int r = 0; r < n; ++r) {
            sum += r == rank ? own : ggml_cuda_cast<float>(src[(size_t) (r < rank ? r : r - 1) * count + i]);
        }
        if (out) {
            out[i] = ggml_cuda_cast<T_wire>(sum);
            dst[i] = ggml_cuda_cast<T_dst>(out[i]);
        } else {
            dst[i] = ggml_cuda_cast<T_dst>(sum);
        }
    }
}

// Values in 8 bits: blocks of them share a scale.
struct ggml_cuda_ar_q8 {
    static constexpr int N = 32;
    float  scale;
    int8_t q[N];
};

static __device__ __forceinline__ void ggml_cuda_ar_to_q8(const float * x, int n, ggml_cuda_ar_q8 & out) {
    float max = 0.0f;
    bool  finite = true;
    for (int k = 0; k < n; ++k) {
        max    = fmaxf(max, fabsf(x[k]));
        finite = finite && isfinite(x[k]);
    }
    const float scale = finite ? max / 127.0f : NAN;
    const float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
    out.scale = scale;
    for (int k = 0; k < ggml_cuda_ar_q8::N; ++k) {
        out.q[k] = k < n ? (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[k] * inv))) : 0;
    }
}

static __global__ void ggml_cuda_ar_pack_q8_kernel(const float * src, ggml_cuda_ar_q8 * dst, int count) {
    constexpr int N = ggml_cuda_ar_q8::N;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b * N < count; b += gridDim.x * blockDim.x) {
        ggml_cuda_ar_to_q8(src + b * N, min(N, count - b * N), dst[b]);
    }
}

static __global__ void ggml_cuda_ar_unpack_q8_kernel(const ggml_cuda_ar_q8 * src, float * dst, int count) {
    constexpr int N = ggml_cuda_ar_q8::N;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[i] = src[i / N].scale * src[i / N].q[i % N];
    }
}

// where the values of the ranks are
struct ggml_cuda_ar_srcs {
    const void * data[GGML_CUDA_MAX_DEVICES];
    bool         q8  [GGML_CUDA_MAX_DEVICES];
};

// Sums this GPU's values with those of n - 1 others, some of them in 8 bits, and leaves the sum in 8 bits.
template <typename T_wire>
static __global__ void ggml_cuda_ar_sum_q8_kernel(const float * own, ggml_cuda_ar_srcs srcs, ggml_cuda_ar_q8 * out, int count, int n, int rank) {
    constexpr int N = ggml_cuda_ar_q8::N;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b * N < count; b += gridDim.x * blockDim.x) {
        const int m = min(N, count - b * N);
        float sum[N] = {};
        for (int r = 0; r < n; ++r) {
            const ggml_cuda_ar_q8 * q = static_cast<const ggml_cuda_ar_q8 *>(srcs.data[r]) + b;
            const T_wire          * w = static_cast<const T_wire *>(srcs.data[r]) + b * N;
            for (int k = 0; k < m; ++k) {
                sum[k] += r == rank ? own[b * N + k] : srcs.q8[r] ? q->scale * q->q[k] : ggml_cuda_cast<float>(w[k]);
            }
        }
        ggml_cuda_ar_to_q8(sum, m, out[b]);
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// Copy-engine path with more than two GPUs: sum one slice of the tensor in
// float precision and leave it in T_wire, for the peers to fetch.  The own
// contribution is at `mine`, that of rank r at tmp + r*stride, where the sum
// takes the own rank's place.
template <typename T_wire>
static __global__ void ggml_cuda_ar_slice_sum_kernel(
        const T_wire * __restrict__ mine,
        T_wire       *              tmp,
        int64_t stride, int n_ranks, int rank, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        float sum = 0.0f;
        for (int r = 0; r < n_ranks; ++r) {
            const float v = ggml_cuda_cast<float>(r == rank ? mine[i] : tmp[r*stride + i]);
            sum = r == 0 ? v : sum + v;
        }
        tmp[rank*stride + i] = ggml_cuda_cast<T_wire>(sum);
    }
}

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_store_kernel(
        T_dst        * __restrict__ dst,
        const T_wire * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = ggml_cuda_cast<T_dst>(src[i]);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for all devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Bytes that a GPU would read from all its peers in one round, (n - 1) chunks on
// the wire, from which more than two GPUs use the two-round kernel.  Measured on
// four halves of Tesla M60s.  Override via GGML_CUDA_AR_SCATTER_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_SCATTER_THRESHOLD_DEFAULT = 48 * 1024;
// Bytes on the wire from which pairs of GPUs on one board sum between themselves
// first.  Override via GGML_CUDA_AR_BOARDS_THRESHOLD.  Measured on Tesla
// M60s: 4 KB took 17 instead of 15 us on two halves of one, 29 instead of 22 on four.
static constexpr size_t GGML_CUDA_AR_BOARDS_THRESHOLD_DEFAULT = 8 * 1024;
// Per link to the host the boards take in (boards - 1) times a tensor, the two
// halves of a board with the two-round kernel and the copy-engine path less than
// 4 times, and a GPU alone less than twice.  So large tensors only go by board
// up to this many boards, and with no GPU alone.
static constexpr int GGML_CUDA_AR_BOARDS_LARGE_MAX = 4;
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t sum = nullptr;  // more than two GPUs: own slice summed on the device
    cudaEvent_t out = nullptr;  // more than two GPUs: own slice's sum in host memory
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// Pieces of a tensor that go through ggml_cuda_ar_allreduce_begin one after the other if a GPU has a slow link,
// so that it is used in both directions at once.  Every piece adds kernels, which wait for their turn beside the
// computing, so that more of them, or any without a slow link, cost more than they give.
static constexpr int    GGML_CUDA_AR_MAX_CHUNKS  = 2;
static constexpr size_t GGML_CUDA_AR_CHUNK_BYTES = 256 * 1024;

// One of the two groups whose AllReduces run beside the computing.
struct ggml_cuda_ar_group {
    // for each GPU
    struct member {
        cudaStream_t up   = nullptr; // from the GPU to host memory, and to the mate
        cudaStream_t down = nullptr; // from host memory to the GPU
        cudaEvent_t  app     = nullptr; // the computing before it is done
        cudaEvent_t  swapped = nullptr; // the mate has this GPU's values
        cudaEvent_t  sent    = nullptr; // the mate has the finished half
        cudaEvent_t  done    = nullptr;
        cudaEvent_t  staged[GGML_CUDA_AR_MAX_CHUNKS] = {}; // this GPU's values are in host memory
        cudaEvent_t  summed[GGML_CUDA_AR_MAX_CHUNKS] = {}; // the sum of its slice is in host memory
        char * from_mate = nullptr;
        char * pack      = nullptr; // the values as they go to host memory
        char * sum       = nullptr; // the sums, of its own slices and from host memory
        char * recv      = nullptr; // the others' values for its slice of a chunk
        ggml_cuda_ar_host_mapping host; // two slots of 2 * wire_bytes: values, then the slices' sums
    };
    size_t   bytes      = 0; // the largest tensor that fits, in its own type
    size_t   wire_bytes = 0; // and in the type it is sent in
    size_t   recv_bytes = 0;
    uint64_t calls = 0;
    bool     busy  = false;
    member   gpus[GGML_CUDA_MAX_DEVICES];
};

struct ggml_cuda_ar_pipeline {
    ggml_cuda_ar_group groups[2];

    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   scatter_threshold; // more than two GPUs: from this many bytes to read per GPU, take the two-round kernel
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    // More than two GPUs: H2D copies on a stream of their own, so that they
    // overlap with the D2H copies on streams[].
    cudaStream_t             streams_h2d[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Pairs of GPUs on one board: the rank of the other one, or -1, and what it
    // writes to in this GPU's memory, a ring of staging buffers with the flags
    // behind them.
    bool     boards;            // there is at least one such pair
    bool     boards_all;        // all GPUs are in such pairs
    bool     slow[GGML_CUDA_MAX_DEVICES]; // a much slower link to host memory than the fastest GPU's, see ggml_cuda_ar_find_slow
    bool     slow_known;
    // GGML_CUDA_AR_SLOW_Q8=1: with a slow link the sums in host memory and that GPU's values are in 8 bits
    // (ggml_cuda_ar_allreduce_begin, tensors from bf16_threshold on)
    bool     slow_q8;
    bool     boards_large;      // that is also the fastest way for large tensors
    size_t   boards_threshold;  // chunks of at least this many bytes on the wire go that way
    int      mate[GGML_CUDA_MAX_DEVICES];
    char   * inbox[GGML_CUDA_MAX_DEVICES];
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

#ifdef GGML_CUDA_AR_BOARDS
// The PCIe switch right above a GPU, or "" if it's in a slot of the host's.
static std::string ggml_cuda_ar_switch(int device) {
    char id[32] = {};
    if (cudaDeviceGetPCIBusId(id, sizeof(id), device) != cudaSuccess) {
        return "";
    }
    std::string path = std::string("/sys/bus/pci/devices/") + id;
    std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c) { return (char) tolower(c); });
    char * real = realpath(path.c_str(), nullptr);
    if (real == nullptr) {
        return "";
    }
    path = real;
    free(real);
    // .../<port of the host>/<switch>/<port of the switch>/<GPU>
    int devices = 0;
    for (size_t at = path.find("/0000:"); at != std::string::npos; at = path.find("/0000:", at + 1)) {
        devices++;
    }
    if (devices < 4) {
        return "";
    }
    path.resize(path.rfind('/'));
    path.resize(path.rfind('/'));
    return path;
}

// An IOMMU refuses what a GPU sends to another one's memory: the copy never
// ends, although CUDA reports that the GPUs can access each other.
static bool ggml_cuda_ar_iommu() {
    DIR * dir = opendir("/sys/class/iommu");
    if (dir == nullptr) {
        return false;
    }
    bool found = false;
    while (const dirent * entry = readdir(dir)) {
        found = found || entry->d_name[0] != '.';
    }
    closedir(dir);
    return found;
}

// A chunk is at most buf_bytes in T_wire, and mates send T_dst, at most twice as wide.
static size_t ggml_cuda_ar_inbox_slot_bytes(const ggml_cuda_ar_pipeline * p) {
    return 2 * p->buf_bytes;
}

static size_t ggml_cuda_ar_inbox_bytes(const ggml_cuda_ar_pipeline * p) {
    return GGML_CUDA_AR_POOL_SIZE * (ggml_cuda_ar_inbox_slot_bytes(p) + GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE);
}

static int * ggml_cuda_ar_inbox_flags(const ggml_cuda_ar_pipeline * p, int rank, int slot) {
    return reinterpret_cast<int *>(p->inbox[rank] + GGML_CUDA_AR_POOL_SIZE * ggml_cuda_ar_inbox_slot_bytes(p) +
        (size_t) slot * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE);
}

// Find the pairs of GPUs on one board.  Without any, everything goes through host memory.
static void ggml_cuda_ar_boards_init(ggml_cuda_ar_pipeline * p) {
    if (ggml_cuda_ar_env_u64("GGML_CUDA_AR_BOARDS", 1) == 0) {
        return;
    }
    std::string above[GGML_CUDA_MAX_DEVICES];
    for (int i = 0; i < p->n_devices; ++i) {
        above[i] = ggml_cuda_ar_switch(p->devices[i]);
    }
    int pairs = 0;
    for (int i = 0; i < p->n_devices; ++i) {
        for (int j = i + 1; j < p->n_devices && p->mate[i] < 0; ++j) {
            int there = 0;
            int back  = 0;
            if (p->mate[j] >= 0 || above[i].empty() || above[i] != above[j] ||
                cudaDeviceCanAccessPeer(&there, p->devices[i], p->devices[j]) != cudaSuccess ||
                cudaDeviceCanAccessPeer(&back,  p->devices[j], p->devices[i]) != cudaSuccess || !there || !back) {
                continue;
            }
            if (ggml_cuda_ar_iommu()) {
                GGML_LOG_WARN("%s: GPUs %d and %d share a board, but the IOMMU keeps them from each other's memory; "
                              "turning it off (VT-d) makes AllReduce faster\n", __func__, p->devices[i], p->devices[j]);
                return;
            }
            p->mate[i] = j;
            p->mate[j] = i;
            pairs++;
        }
    }
    bool ok = true;
    for (int i = 0; i < p->n_devices && ok; ++i) {
        if (p->mate[i] < 0) {
            continue;
        }
        ggml_cuda_set_device(p->devices[i]);
        const cudaError_t rc = cudaDeviceEnablePeerAccess(p->devices[p->mate[i]], 0);
        ok = (rc == cudaSuccess || rc == cudaErrorPeerAccessAlreadyEnabled) &&
            cudaMalloc(reinterpret_cast<void **>(&p->inbox[i]), ggml_cuda_ar_inbox_bytes(p)) == cudaSuccess &&
            cudaMemset(p->inbox[i], 0, ggml_cuda_ar_inbox_bytes(p)) == cudaSuccess;
    }
    (void) cudaGetLastError();
    p->boards       = ok && pairs > 0;
    p->boards_all   = p->boards && 2 * pairs == p->n_devices;
    p->boards_large = p->boards && 2 * pairs == p->n_devices && pairs <= GGML_CUDA_AR_BOARDS_LARGE_MAX;
    if (p->boards) {
        GGML_LOG_INFO("%s: %d pair(s) of GPUs on one board sum directly\n", __func__, pairs);
    }
}
#endif // GGML_CUDA_AR_BOARDS

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

static void ggml_cuda_ar_group_free(ggml_cuda_ar_pipeline * p, ggml_cuda_ar_group & g) {
    // all of them first, as they wait for each other
    for (int i = 0; i < p->n_devices; ++i) {
        for (cudaStream_t stream : { g.gpus[i].up, g.gpus[i].down }) {
            if (stream) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
    }
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_ar_group::member & m = g.gpus[i];
        ggml_cuda_set_device(p->devices[i]);
        m.host.free();
        if (m.from_mate) {
            CUDA_CHECK(cudaFree(m.from_mate)); // the others are parts of it
        }
        std::vector<cudaEvent_t> events = { m.app, m.swapped, m.sent, m.done };
        events.insert(events.end(), std::begin(m.staged), std::end(m.staged));
        events.insert(events.end(), std::begin(m.summed), std::end(m.summed));
        for (cudaEvent_t ev : events) {
            if (ev) {
                CUDA_CHECK(cudaEventDestroy(ev));
            }
        }
        for (cudaStream_t stream : { m.up, m.down }) {
            if (stream) {
                CUDA_CHECK(cudaStreamDestroy(stream));
            }
        }
    }
    g = {};
}

// A GPU in a slot with few lanes only sends its values and reads the sums, the others do the adding.
static void ggml_cuda_ar_find_slow(ggml_cuda_ar_pipeline * p, ggml_cuda_ar_group & g) {
    if (p->slow_known) {
        return;
    }
    const size_t bytes = std::min({ g.recv_bytes, g.wire_bytes, (size_t) 4 * 1024 * 1024 });
    double best[GGML_CUDA_MAX_DEVICES] = {};
    double fastest = 0.0;
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        // more than once, as an idle GPU may first have to raise the speed of its link
        for (int k = 0; k < 4; ++k) {
            const int64_t t0 = ggml_time_us();
            CUDA_CHECK(cudaMemcpyAsync(g.gpus[i].recv, g.gpus[i].host.host, bytes, cudaMemcpyHostToDevice, g.gpus[i].down));
            CUDA_CHECK(cudaStreamSynchronize(g.gpus[i].down));
            best[i] = std::max(best[i], (double) bytes / std::max<int64_t>(ggml_time_us() - t0, 1));
        }
        fastest = std::max(fastest, best[i]);
    }
    for (int i = 0; i < p->n_devices; ++i) {
        p->slow[i] = best[i] < fastest / 6;
        if (p->slow[i]) {
            GGML_LOG_INFO("%s: GPU %d is on a slow link (%.1f GB/s), the others do its part of the sums\n", __func__, p->devices[i], best[i] / 1000);
        }
    }
    p->slow_known = true;
}

// Makes room for tensors of this many bytes.
static bool ggml_cuda_ar_group_reserve(ggml_cuda_ar_pipeline * p, ggml_cuda_ar_group & g, size_t bytes, size_t wire_bytes) {
    if (bytes <= g.bytes && wire_bytes <= g.wire_bytes) {
        return true;
    }
    bytes      = GGML_PAD(std::max(bytes,      g.bytes),      1024 * 1024);
    wire_bytes = GGML_PAD(std::max(wire_bytes, g.wire_bytes), 1024 * 1024);
    ggml_cuda_ar_group_free(p, g);
    // see n_chunks in ggml_cuda_ar_begin_impl
    const size_t chunk_bytes = std::max(2 * GGML_CUDA_AR_CHUNK_BYTES, wire_bytes / GGML_CUDA_AR_MAX_CHUNKS) + 256;
    const size_t recv_bytes  = std::max(wire_bytes, chunk_bytes * std::max(1, p->n_devices - 1));
    const size_t mate_bytes  = p->boards_all ? GGML_PAD(bytes / 2, 1024) + 1024 : 0;
    bool ok = true;
    for (int i = 0; ok && i < p->n_devices; ++i) {
        ggml_cuda_ar_group::member & m = g.gpus[i];
        ggml_cuda_set_device(p->devices[i]);
        ok = cudaStreamCreateWithFlags(&m.up,   cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&m.down, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void **>(&m.from_mate), mate_bytes + 2 * wire_bytes + recv_bytes) == cudaSuccess &&
             m.host.alloc(4 * wire_bytes) == cudaSuccess;
        m.pack = m.from_mate + mate_bytes;
        m.sum  = m.pack      + wire_bytes;
        m.recv = m.sum       + wire_bytes;
        std::vector<cudaEvent_t *> events = { &m.app, &m.swapped, &m.sent, &m.done };
        for (int c = 0; c < GGML_CUDA_AR_MAX_CHUNKS; ++c) {
            events.push_back(&m.staged[c]);
            events.push_back(&m.summed[c]);
        }
        for (cudaEvent_t * ev : events) {
            ok = ok && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: no memory for sums beside the computing (%zu bytes)\n", __func__, bytes);
        ggml_cuda_ar_group_free(p, g);
        return false;
    }
    g.bytes      = bytes;
    g.wire_bytes = wire_bytes;
    g.recv_bytes = recv_bytes;
    ggml_cuda_ar_find_slow(p, g);
    return true;
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices < 2 || n_devices > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_DEBUG("%s: internal AllReduce needs at least 2 devices (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // not tested on GPUs older than Maxwell
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_MAXWELL) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_MAXWELL, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 128 KiB: like with NCCL and 2 devices, tensors of at least 32768
    // F32 values take the BF16 round-trip, smaller ones (e.g. those of
    // generation) stay exact.  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable the
    // round-trip, or to 1 to use it for all sizes.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 32768*sizeof(float));
    p->scatter_threshold = ggml_cuda_ar_env_u64("GGML_CUDA_AR_SCATTER_THRESHOLD", GGML_CUDA_AR_SCATTER_THRESHOLD_DEFAULT);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
        p->mate[i]    = -1;
    }
    p->slow_q8 = ggml_cuda_ar_env_u64("GGML_CUDA_AR_SLOW_Q8", 0) != 0;
    p->boards_threshold = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BOARDS_THRESHOLD", GGML_CUDA_AR_BOARDS_THRESHOLD_DEFAULT);

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        if (n_devices > 2) {
            if (cudaStreamCreateWithFlags(&p->streams_h2d[i], cudaStreamNonBlocking) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                               __func__, p->devices[i]);
                p->streams_h2d[i] = nullptr;
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].sum, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].out, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

#ifdef GGML_CUDA_AR_BOARDS
    ggml_cuda_ar_boards_init(p);
#endif

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
        if (p->streams_h2d[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams_h2d[i]));
        }
    }

    for (ggml_cuda_ar_group & g : p->groups) {
        ggml_cuda_ar_group_free(p, g);
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->inbox[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->inbox[i]));
        }
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].sum) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].sum)); }
            if (p->ev_pool[i][s].out) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].out)); }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
        if (p->streams_h2d[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams_h2d[i]));
        }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// copy_impl for more than two GPUs: each GPU sums its own slice of the tensor
// and the others fetch that sum (reduce-scatter, then all-gather).  Per GPU
// and tensor size S, S goes out and 2*(n - 1)/n*S comes in, where fetching
// every peer's whole tensor would take (n - 1)*S.
//
// host_large[i] holds rank i's contributions to the slices of the others and,
// in the place of its own slice, that slice's sum.  dev_tmp[i] first holds the
// peers' contributions to slice i, one slice's length apart, and in the end
// the whole result.
template <typename T_wire, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl_n(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_wire * const          src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    const int n = p->n_devices;
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const int     slot  = ggml_cuda_ar_acquire_slot(p).slot;
    const int64_t slice = (ne + n - 1) / n;

    auto slice_ne = [&](const int r) -> int64_t {
        return std::max<int64_t>(0, std::min(slice, ne - r*slice));
    };
    auto n_blocks = [](const int64_t count, const int block_size) -> int {
        return (int) std::min<int64_t>(1024, (count + block_size - 1) / block_size);
    };
    const int block_size = 256;

    ggml_backend_cuda_context * cuda_ctx[GGML_CUDA_MAX_DEVICES] = {};

    // Stage 1: each GPU copies its contributions to the slices of the others to host memory.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_event_slot & ev = p->ev_pool[i][slot];
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, cuda_ctx[i]->stream()));
        }
        CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i],     ev.app));
        CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], ev.app));

        // the peers may still be reading the previous result out of host_large[i]
        if (p->host_large_read_done_valid) {
            for (int peer = 0; peer < n; ++peer) {
                if (peer != i) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
                }
            }
        }

        // starting with the next rank's slice, so that not all GPUs wait for the same one
        for (int k = 1; k < n; ++k) {
            const int r = (i + k) % n;
            if (slice_ne(r) > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    reinterpret_cast<T_wire *>(p->host_large[i].host) + r*slice, src_buf[i] + r*slice,
                    slice_ne(r)*sizeof(T_wire), cudaMemcpyDeviceToHost, p->streams[i]));
            }
            CUDA_CHECK(cudaEventRecord(ev.cpy[r], p->streams[i]));
        }
    }

    // Stage 2: each GPU fetches the contributions to its own slice, sums them and copies the sum to host memory.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        ggml_cuda_ar_event_slot & ev  = p->ev_pool[i][slot];
        T_wire                  * tmp = reinterpret_cast<T_wire *>(p->dev_tmp[i]);

        // the previous AR's store kernel (on the compute stream) may still be reading dev_tmp
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], p->dev_tmp_kernel_done[i]));
        }

        if (slice_ne(i) > 0) {
            // the peer whose stage 1 began with this slice first
            for (int k = 1; k < n; ++k) {
                const int peer = (i - k + n) % n;
                CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], p->ev_pool[peer][slot].cpy[i]));
                CUDA_CHECK(cudaMemcpyAsync(
                    tmp + peer*slice, reinterpret_cast<T_wire *>(p->host_large[peer].host) + i*slice,
                    slice_ne(i)*sizeof(T_wire), cudaMemcpyHostToDevice, p->streams_h2d[i]));
            }
            ggml_cuda_ar_slice_sum_kernel<T_wire><<<n_blocks(slice_ne(i), block_size), block_size, 0, p->streams_h2d[i]>>>(
                src_buf[i] + i*slice, tmp, slice, n, i, (int) slice_ne(i));
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(ev.sum, p->streams_h2d[i]));

        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], ev.sum));
        if (slice_ne(i) > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<T_wire *>(p->host_large[i].host) + i*slice, tmp + i*slice,
                slice_ne(i)*sizeof(T_wire), cudaMemcpyDeviceToHost, p->streams[i]));
        }
        CUDA_CHECK(cudaEventRecord(ev.out, p->streams[i]));
    }

    // Stage 3: each GPU fetches the sums of the other slices and stores the whole result.  The owner of a slice
    // takes its own sum from T_wire as well, so that the results are bit-equivalent.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        ggml_cuda_ar_event_slot & ev  = p->ev_pool[i][slot];
        T_wire                  * tmp = reinterpret_cast<T_wire *>(p->dev_tmp[i]);

        for (int k = 1; k < n; ++k) {
            const int peer = (i + k) % n;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams_h2d[i], p->ev_pool[peer][slot].out));
            if (slice_ne(peer) > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    tmp + peer*slice, reinterpret_cast<T_wire *>(p->host_large[peer].host) + peer*slice,
                    slice_ne(peer)*sizeof(T_wire), cudaMemcpyHostToDevice, p->streams_h2d[i]));
            }
        }
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams_h2d[i]));
        CUDA_CHECK(cudaEventRecord(ev.h2d, p->streams_h2d[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), ev.h2d));

        ggml_cuda_ar_store_kernel<T_dst, T_wire><<<n_blocks(ne, block_size), block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i], tmp, (int) ne);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(ev.ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid  = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = p->n_devices == 2 ?
            ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
                p, backends, src, dst, compute, outer_ne, outer_nbytes) :
            ggml_cuda_ar_allreduce_copy_impl_n<T_src, T_dst>(
                p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    // The boards kernel beats the copy engine at all sizes.
    const bool use_copy_engine =
        !p->boards_large &&
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool scatter = n > 2 && (n - 1) * chunk_elems * type_size >= p->scatter_threshold && chunk_elems * type_size % 16 == 0;
            const bool boards = p->boards && chunk_elems * type_size >= p->boards_threshold && chunk_elems * type_size % 16 == 0 &&
                (p->boards_large || (n - 1) * chunk_elems * type_size < 2 * p->scatter_threshold);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            ggml_cuda_ar_ranks ranks = {};
            ranks.n = n;
            for (int i = 0; i < n; ++i) {
                ranks.host[i]    = p->host_buf[i].dev + (size_t) slot * p->buf_bytes;
                ranks.arrival[i] = ggml_cuda_ar_arrival_ptr(p, slot, i);
            }

#ifdef GGML_CUDA_AR_BOARDS
            ggml_cuda_ar_boards on_boards = {};
            on_boards.n         = n;
            on_boards.one_board = n == 2 && p->boards;
            for (int i = 0; i < n; ++i) {
                on_boards.host[i]    = ranks.host[i];
                on_boards.arrival[i] = ranks.arrival[i];
                on_boards.owns[i]    = p->mate[i] < 0 ? 3 : i < p->mate[i] ? 1 : 2;
            }
#endif

            for (int i = 0; i < n; ++i) {
                ranks.rank = i;
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#ifdef GGML_CUDA_AR_BOARDS
                if (boards) {
                    const int mate = p->mate[i];
                    on_boards.rank       = i;
                    on_boards.inbox      = mate < 0 ? nullptr : p->inbox[i]    + (size_t) slot * ggml_cuda_ar_inbox_slot_bytes(p);
                    on_boards.inbox_mate = mate < 0 ? nullptr : p->inbox[mate] + (size_t) slot * ggml_cuda_ar_inbox_slot_bytes(p);
                    on_boards.flags      = mate < 0 ? nullptr : ggml_cuda_ar_inbox_flags(p, i,    slot);
                    on_boards.flags_mate = mate < 0 ? nullptr : ggml_cuda_ar_inbox_flags(p, mate, slot);
                }
#define LAUNCH_AR_BOARDS_KERNEL(T_dst, T_wire) \
                if (boards) { \
                    ggml_cuda_ar_boards_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                        reinterpret_cast<T_dst *>(data), \
                        reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                        on_boards, static_cast<int>(chunk_elems), token); \
                } else
#else
#define LAUNCH_AR_BOARDS_KERNEL(T_dst, T_wire)
#endif

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                LAUNCH_AR_BOARDS_KERNEL(T_dst, T_wire) if (scatter) { \
                    ggml_cuda_ar_scatter_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                        reinterpret_cast<T_dst *>(data), \
                        reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                        ranks, static_cast<int>(chunk_elems), token); \
                } else ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    ranks, \
                    static_cast<int>(chunk_elems), \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
#undef LAUNCH_AR_BOARDS_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

// ---------------------------------------------------------------------------
// AllReduce beside the computing, with the copy engines
//
// The compute streams stay free: everything runs on the group's own streams, and
// the few kernels there are short.
//
//   1. With boards of two GPUs only, mates send each other the half that the other
//      one owns, and add it to their own.  Otherwise each GPU owns all of the tensor.
//   2. The GPUs that own the same part sum it through host memory: two GPUs each read
//      the other's values.  More than two take a slice each, sum it, and read the
//      other finished slices, so that a tensor goes in less than twice per GPU.
//      GPUs on slow links take no slice.
//      With such a link this goes chunk by chunk, so that results come back while values still leave.
//      In 8 bits (GGML_CUDA_AR_SLOW_Q8) all GPUs read the sums from there, so that they get the same.
//   3. Mates send each other the finished halves.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static void ggml_cuda_ar_begin_impl(ggml_cuda_ar_pipeline * p, ggml_cuda_ar_group & g, T_dst ** data, int64_t ne, bool q8 = false) {
    const int  n      = p->n_devices;
    const bool boards = p->boards_all;
    const dim3 grid(64);
    const dim3 block(256);

    // the same slot is used again two calls later, by then all have read it, as they waited for each other in between
    const size_t slot = (g.calls++ % 2) * 2 * g.wire_bytes;

    const int64_t mid = std::min<int64_t>(GGML_PAD(ne / 2, 64), ne);
    auto part_off = [&](int i) { return boards && p->mate[i] < i ? mid : (int64_t) 0; };
    auto part_len = [&](int i) { return !boards ? ne : p->mate[i] < i ? ne - mid : mid; };

    if (boards) {
        for (int i = 0; i < n; ++i) {
            const int m = p->mate[i];
            ggml_cuda_set_device(p->devices[i]);
            if (part_len(m) > 0) {
                CUDA_CHECK(cudaMemcpyPeerAsync(g.gpus[m].from_mate, p->devices[m], data[i] + part_off(m), p->devices[i], part_len(m) * sizeof(T_dst), g.gpus[i].up));
            }
            CUDA_CHECK(cudaEventRecord(g.gpus[i].swapped, g.gpus[i].up));
        }
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(g.gpus[i].up, g.gpus[p->mate[i]].swapped));
            if (part_len(i) > 0) {
                ggml_cuda_ar_add_mate_kernel<T_dst><<<grid, block, 0, g.gpus[i].up>>>(data[i] + part_off(i), reinterpret_cast<T_dst *>(g.gpus[i].from_mate), (int) part_len(i));
            }
            // for the case that there is nothing to do in host memory
            CUDA_CHECK(cudaEventRecord(g.gpus[i].staged[0], g.gpus[i].up));
            CUDA_CHECK(cudaStreamWaitEvent(g.gpus[i].down, g.gpus[i].staged[0]));
        }
    }

    // the GPUs that own the same part, in the order of the ranks
    for (int side = 0; side < (boards ? 2 : 1); ++side) {
        std::vector<int> team;
        std::vector<int> adders;
        for (int i = 0; i < n; ++i) {
            if (!boards || (p->mate[i] < i) == (side == 1)) {
                team.push_back(i);
                if (!p->slow[i]) {
                    adders.push_back(i);
                }
            }
        }
        if (adders.empty()) {
            adders = team;
        }
        const int     size     = (int) team.size();
        const int64_t len      = part_len(team[0]);
        const int64_t base     = part_off(team[0]);
        const int     n_adders = (int) adders.size();
        if (size < 2 || len == 0) {
            continue;
        }
        const bool slices   = size > 2 || q8;
        const int  max_c    = n_adders < size ? GGML_CUDA_AR_MAX_CHUNKS : 1;
        const int  n_chunks = (int) std::min<int64_t>(max_c, std::max<int64_t>(1, len * sizeof(T_wire) / GGML_CUDA_AR_CHUNK_BYTES));
        // in 8 bits everything starts at a block of values
        auto to_block  = [&](int64_t off)  { return q8 && off < len ? off / ggml_cuda_ar_q8::N * ggml_cuda_ar_q8::N : off; };
        auto chunk_off = [&](int c)        { return to_block(len * c / n_chunks); };
        auto slice_off = [&](int c, int a) { return a == n_adders ? chunk_off(c + 1) : to_block(chunk_off(c) + (chunk_off(c + 1) - chunk_off(c)) * a / n_adders); };
        // bytes of so many values
        auto bytes_of  = [&](bool in_q8, int64_t count) -> size_t {
            return in_q8 ? (count + ggml_cuda_ar_q8::N - 1) / ggml_cuda_ar_q8::N * sizeof(ggml_cuda_ar_q8) : count * sizeof(T_wire);
        };
        auto vals_q8   = [&](int i) { return q8 && p->slow[i]; };
        auto host_vals = [&](int i) { return g.gpus[i].host.host + slot; };
        auto host_sums = [&](int i) { return g.gpus[i].host.host + slot + g.wire_bytes; };

        for (const int i : team) {
            ggml_cuda_ar_group::member & m = g.gpus[i];
            ggml_cuda_set_device(p->devices[i]);
            const bool in_q8 = vals_q8(i);
            if constexpr (std::is_same_v<T_dst, float>) {
                if (in_q8) {
                    ggml_cuda_ar_pack_q8_kernel<<<grid, block, 0, m.up>>>(data[i] + base, reinterpret_cast<ggml_cuda_ar_q8 *>(m.pack), (int) len);
                }
            }
            if (!in_q8) {
                ggml_cuda_ar_pack_kernel<T_dst, T_wire><<<grid, block, 0, m.up>>>(data[i] + base, reinterpret_cast<T_wire *>(m.pack), (int) len);
            }
            for (int c = 0; c < n_chunks; ++c) {
                const size_t off = bytes_of(in_q8, chunk_off(c));
                CUDA_CHECK(cudaMemcpyAsync(host_vals(i) + off, m.pack + off, bytes_of(in_q8, chunk_off(c + 1) - chunk_off(c)), cudaMemcpyDeviceToHost, m.up));
                CUDA_CHECK(cudaEventRecord(m.staged[c], m.up));
            }
        }

        // sums the values from host memory
        auto add = [&](int k, int64_t off, int64_t count, int c) {
            const int i = team[k];
            ggml_cuda_ar_group::member & m = g.gpus[i];
            ggml_cuda_set_device(p->devices[i]);
            ggml_cuda_ar_srcs srcs = {};
            size_t at = 0;
            for (int r = 0; r < size; ++r) {
                const int j = team[r];
                CUDA_CHECK(cudaStreamWaitEvent(m.down, g.gpus[j].staged[c])); // also its own, as it is overwritten now
                if (j != i && count > 0) {
                    const size_t bytes = bytes_of(vals_q8(j), count);
                    CUDA_CHECK(cudaMemcpyAsync(m.recv + at, host_vals(j) + bytes_of(vals_q8(j), off), bytes, cudaMemcpyHostToDevice, m.down));
                    srcs.data[r] = m.recv + at;
                    srcs.q8[r]   = vals_q8(j);
                    // ggml_cuda_ar_sum_kernel expects them right after each other
                    at += q8 ? GGML_PAD(bytes, 64) : bytes;
                }
            }
            if (count > 0) {
                char * out = slices ? m.sum + bytes_of(q8, off) : nullptr;
                if constexpr (std::is_same_v<T_dst, float>) {
                    if (q8) {
                        ggml_cuda_ar_sum_q8_kernel<T_wire><<<grid, block, 0, m.down>>>(data[i] + base + off, srcs, reinterpret_cast<ggml_cuda_ar_q8 *>(out), (int) count, size, k);
                    }
                }
                if (!q8) {
                    ggml_cuda_ar_sum_kernel<T_dst, T_wire><<<grid, block, 0, m.down>>>(data[i] + base + off, reinterpret_cast<T_wire *>(m.recv), reinterpret_cast<T_wire *>(out), (int) count, size, k);
                }
                if (slices) {
                    CUDA_CHECK(cudaMemcpyAsync(host_sums(i) + bytes_of(q8, off), out, bytes_of(q8, count), cudaMemcpyDeviceToHost, m.down));
                }
            }
            CUDA_CHECK(cudaEventRecord(m.summed[c], m.down));
        };
        // reads the sums of the other slices
        auto fetch = [&](int i, int c) {
            ggml_cuda_ar_group::member & m = g.gpus[i];
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(m.down, m.staged[c]));
            for (int a = 0; a < n_adders; ++a) {
                const int     j     = adders[a];
                const size_t  off   = bytes_of(q8, slice_off(c, a));
                const int64_t count = slice_off(c, a + 1) - slice_off(c, a);
                if (j == i || count == 0) {
                    continue;
                }
                CUDA_CHECK(cudaStreamWaitEvent(m.down, g.gpus[j].summed[c]));
                CUDA_CHECK(cudaMemcpyAsync(m.sum + off, host_sums(j) + off, bytes_of(q8, count), cudaMemcpyHostToDevice, m.down));
            }
            if (c == n_chunks - 1) {
                // one kernel for all of it, as each has to wait for its turn beside the computing
                if constexpr (std::is_same_v<T_dst, float>) {
                    if (q8) {
                        ggml_cuda_ar_unpack_q8_kernel<<<grid, block, 0, m.down>>>(reinterpret_cast<ggml_cuda_ar_q8 *>(m.sum), data[i] + base, (int) len);
                    }
                }
                if (!q8) {
                    ggml_cuda_ar_unpack_kernel<T_dst, T_wire><<<grid, block, 0, m.down>>>(reinterpret_cast<T_wire *>(m.sum), data[i] + base, (int) len);
                }
            }
        };
        // the sums of the next chunk before the results of this one, which the others are still working on
        for (int c = 0; c <= n_chunks; ++c) {
            for (int k = 0; c < n_chunks && k < size; ++k) {
                if (!slices) {
                    add(k, chunk_off(c), chunk_off(c + 1) - chunk_off(c), c);
                    continue;
                }
                const auto it = std::find(adders.begin(), adders.end(), team[k]);
                if (it != adders.end()) {
                    const int a = (int) (it - adders.begin());
                    add(k, slice_off(c, a), slice_off(c, a + 1) - slice_off(c, a), c);
                }
            }
            for (int k = 0; slices && c > 0 && k < size; ++k) {
                fetch(team[k], c - 1);
            }
        }
    }

    for (int i = 0; boards && i < n; ++i) {
        const int m = p->mate[i];
        ggml_cuda_set_device(p->devices[i]);
        if (part_len(i) > 0) {
            CUDA_CHECK(cudaMemcpyPeerAsync(data[m] + part_off(i), p->devices[m], data[i] + part_off(i), p->devices[i], part_len(i) * sizeof(T_dst), g.gpus[i].down));
        }
        CUDA_CHECK(cudaEventRecord(g.gpus[i].sent, g.gpus[i].down));
    }
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (boards) {
            CUDA_CHECK(cudaStreamWaitEvent(g.gpus[i].down, g.gpus[p->mate[i]].sent));
        }
        CUDA_CHECK(cudaEventRecord(g.gpus[i].done, g.gpus[i].down));
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_ar_allreduce_begin(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, ggml_tensor ** tensors, int group, bool probe) {
    GGML_ASSERT(group == 0 || group == 1);
    ggml_cuda_ar_group & g = p->groups[group];

    const int64_t ne     = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    const bool    to_bf16 = tensors[0]->type == GGML_TYPE_F32 && p->bf16_threshold > 0 && nbytes >= p->bf16_threshold;
    if (probe) {
        return ggml_cuda_ar_group_reserve(p, g, nbytes, to_bf16 ? nbytes / 2 : nbytes);
    }
    GGML_ASSERT(nbytes <= g.bytes && !g.busy);

    void * data[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_set_device(p->devices[i]);
        data[i] = tensors[i]->data;
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(data[i], 0, nbytes, cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaEventRecord(g.gpus[i].app, cuda_ctx->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(g.gpus[i].up, g.gpus[i].app));
    }
    g.busy = true;

    switch (tensors[0]->type) {
        case GGML_TYPE_F32:
            if (to_bf16) {
                const bool q8 = p->slow_q8 && std::any_of(p->slow, p->slow + p->n_devices, [](bool slow) { return slow; });
                ggml_cuda_ar_begin_impl<float, nv_bfloat16>(p, g, reinterpret_cast<float **>(data), ne, q8);
            } else {
                ggml_cuda_ar_begin_impl<float, float>(p, g, reinterpret_cast<float **>(data), ne);
            }
            break;
        case GGML_TYPE_F16:  ggml_cuda_ar_begin_impl<half, half>(p, g, reinterpret_cast<half **>(data), ne);                      break;
        case GGML_TYPE_BF16: ggml_cuda_ar_begin_impl<nv_bfloat16, nv_bfloat16>(p, g, reinterpret_cast<nv_bfloat16 **>(data), ne); break;
        default: GGML_ABORT("unsupported type");
    }
    return true;
}

void ggml_cuda_ar_allreduce_wait(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, int group) {
    ggml_cuda_ar_group & g = p->groups[group];
    if (!g.busy) {
        return;
    }
    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), g.gpus[i].done));
    }
    g.busy = false;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_allreduce_begin(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, int, bool) {
    return false;
}
void ggml_cuda_ar_allreduce_wait(ggml_cuda_ar_pipeline *, ggml_backend_t *, int) {
}

#endif // !defined(GGML_USE_MUSA)
