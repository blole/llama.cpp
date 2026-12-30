#pragma once
// Matrix-vector product for k-quants on NVIDIA GPUs without __dp4a (compute capability < 6.1, e.g. Maxwell).
//
// Principle: on these GPUs the int8 dot product of the generic MMVQ path is emulated byte by byte and the kernels
// become instruction-bound well below the memory bandwidth. Here the weights are dequantized in registers and
// multiplied with the fp32 activations by FMA, so the kernel is bound by reading the weights:
//   - a lane reads 16 bytes of quants (32 weights) per step; 8 lanes cover one 256-weight super-block,
//   - a warp processes R rows at once, the activations a lane needs are loaded once and reused for the R rows,
//   - per-block scales are decoded without branches from whole 32-bit words,
//   - weights become floats by byte_perm into the mantissa (bf), not by int-to-float conversion,
//   - with 16-byte aligned rows (k a multiple of 2048) mvg is used: all loads are 16 bytes wide, also for Q6_K.
//   - for 2-4 vectors (mvgn) the weights are decoded once and used for all vectors, each column bit-identical to mvg.
// Self-contained (byte offsets of the ggml block layouts), so the same code can be tested outside ggml.

#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace mmv_nodp4a {

constexpr int QK = 256;

// 16 bytes from an address that is only 2-byte aligned (Q6_K blocks are 210 bytes)
static __device__ __forceinline__ uint4 load16_unaligned(const uint8_t * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t sh = 8u * (uint32_t) (a & 3);
    const uint32_t w0 = __ldg(w), w1 = __ldg(w + 1), w2 = __ldg(w + 2), w3 = __ldg(w + 3), w4 = __ldg(w + 4);
    return make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                      __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
}

// 0.5 + b/256 for byte k of v (each byte < 128): the byte goes to the top mantissa bits, which is cheaper than an
// int-to-float conversion (quarter rate on Maxwell). A dot product of such weights is 0.5*sum(x) + sum(b*x)/256.
static __device__ __forceinline__ float bf(uint32_t v, int k) {
    return __uint_as_float(__byte_perm(v, 0x3F000000u, 0x7054 | (k << 8)));
}

// 16 bytes at p, where p is M bytes past a 16-byte boundary (M even, known at compile time): 16-byte loads only
template <int M>
static __device__ __forceinline__ uint4 load16_m(const uint8_t * p) {
    if constexpr (M == 0) {
        return __ldg((const uint4 *) p);
    } else {
        const uint4 * a = (const uint4 *) (p - M);
        const uint4 c0 = __ldg(a), c1 = __ldg(a + 1);
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        constexpr int o = M / 4;
        if constexpr (M % 4 == 0) {
            return make_uint4(w[o], w[o + 1], w[o + 2], w[o + 3]);
        } else {
            return make_uint4(__byte_perm(w[o], w[o + 1], 0x5432), __byte_perm(w[o + 1], w[o + 2], 0x5432),
                              __byte_perm(w[o + 2], w[o + 3], 0x5432), __byte_perm(w[o + 3], w[o + 4], 0x5432));
        }
    }
}

template <int I, int N, typename F>
static __device__ __forceinline__ void static_for(F && f) {
    if constexpr (I < N) {
        f(std::integral_constant<int, I>{});
        static_for<I + 1, N>(f);
    }
}

// Q4_K / Q5_K scales and mins of sub-blocks 2c and 2c+1 from the three 32-bit words of scales[12]
static __device__ __forceinline__ void k4_scales(int c, uint32_t u0, uint32_t u1, uint32_t u2,
                                                 float & sc1, float & sc2, float & m1, float & m2) {
    const uint32_t d = c < 2 ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
    const uint32_t m = c < 2 ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
    const int b = 16 * (c & 1);
    sc1 = (float) ((d >> b) & 0xFF); sc2 = (float) ((d >> (b + 8)) & 0xFF);
    m1  = (float) ((m >> b) & 0xFF); m2  = (float) ((m >> (b + 8)) & 0xFF);
}

// Each type: block size, where a lane's 16 low-nibble and 16 high-nibble weights sit inside the super-block
// (x offsets), the raw data a lane loads from a block, its weights as bytes < 128 (decode, 4 bytes per word) and
// the lane's partial dot product of the block from the sums dl, dh of bf(weight) * x and the activation sums sl, sh.
// Lane coordinates inside its 8-lane group: p = 0..7.

struct q4_K {
    static constexpr int bytes = 144;  // d, dmin, scales[12], qs[128]
    struct raw { uint4 hd, q; };
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int c = p >> 1, h = p & 1;
        return { __ldg((const uint4 *) blk), __ldg((const uint4 *) (blk + 16 + c*32 + 16*h)) };
    }
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) { return load(blk, p); }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const uint32_t qw[4] = {w.q.x, w.q.y, w.q.z, w.q.w};
#pragma unroll
        for (int t = 0; t < 4; t++) { l[t] = qw[t] & 0x0F0F0F0Fu; h[t] = (qw[t] >> 4) & 0x0F0F0F0Fu; }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        float sc1, sc2, m1, m2; k4_scales(p >> 1, w.hd.y, w.hd.z, w.hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &w.hd.x);
        return 256.f*dm.x*(sc1*(dl - 0.5f*sl) + sc2*(dh - 0.5f*sh)) - dm.y*(m1*sl + m2*sh);
    }
};

struct q5_K {
    static constexpr int bytes = 176;  // d, dmin, scales[12], qh[32], qs[128]
    struct raw { uint4 hd, qh, q; };
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int c = p >> 1, h = p & 1;
        return { __ldg((const uint4 *) blk), __ldg((const uint4 *) (blk + 16 + 16*h)), __ldg((const uint4 *) (blk + 48 + c*32 + 16*h)) };
    }
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) { return load(blk, p); }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const int c = p >> 1;
        const uint32_t qw[4] = {w.q.x, w.q.y, w.q.z, w.q.w}, hw[4] = {w.qh.x, w.qh.y, w.qh.z, w.qh.w};
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t g = hw[t] >> (2*c);  // bit 0 / 1 of each byte: bit 2c / 2c+1 of each qh byte
            l[t] = (qw[t] & 0x0F0F0F0Fu) | ((g << 4) & 0x10101010u);
            h[t] = ((qw[t] >> 4) & 0x0F0F0F0Fu) | ((g << 3) & 0x10101010u);
        }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        return q4_K::combine({w.hd, w.q}, p, dl, dh, sl, sh);
    }
};

struct q6_K {
    static constexpr int bytes = 210;  // ql[128], qh[64], scales[16] (int8), d
    struct raw { uint4 ql, qh; int s1, s2; unsigned short d; };
    // p: half n = p/4 (128 weights each), q = p%4; low nibbles -> 128n + 16q + k, high nibbles -> +64
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int n = p >> 2, q = p & 3; lo = 128*n + 16*q; hi = lo + 64; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        const int8_t * sc = (const int8_t *) (blk + 192 + 8*n);
        return { load16_unaligned(blk + 64*n + 16*q), load16_unaligned(blk + 128 + 32*n + 16*odd),
                 __ldg(sc + odd + 2*upper), __ldg(sc + odd + 2*upper + 4), __ldg((const unsigned short *) (blk + 208)) };
    }
    // the same for a block M bytes past a 16-byte boundary
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        // scales and d: bytes 192..209, from the 32 bytes at the 16-byte boundary before byte 192
        const uint4 * a = (const uint4 *) (blk + 192 - M);
        const uint4 c0 = __ldg(a), c1 = __ldg(a + 1);
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        constexpr int o = M / 4, b0 = M % 4;
        // scales[8n + odd + 2 upper] and the one 4 bytes later: byte b0 + odd + 2 upper of the word pairs at o + 2n, o + 2n + 1
        const uint32_t p0 = n ? w[o + 2] : w[o], p1 = n ? w[o + 3] : w[o + 1], p2 = n ? w[o + 4] : w[o + 2];
        const int sel = b0 + odd + 2*upper;
        return { load16_m<M>(blk + 64*n + 16*q), load16_m<M>(blk + 128 + 32*n + 16*odd),
                 (int8_t) __byte_perm(p0, p1, sel), (int8_t) __byte_perm(p1, p2, sel),
                 (unsigned short) (w[(16 + M) / 4] >> (8*((16 + M) % 4))) };
    }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const int upper = (p >> 1) & 1;
        // qh bit pairs: (0,4) for ql[l], (2,6) for ql[l+32]; moved to bits 4,5 of each byte
        const int shl = 4 - 2*upper, shh = 2*upper;
        const uint32_t lw[4] = {w.ql.x, w.ql.y, w.ql.z, w.ql.w}, hw[4] = {w.qh.x, w.qh.y, w.qh.z, w.qh.w};
#pragma unroll
        for (int t = 0; t < 4; t++) {
            l[t] = (lw[t] & 0x0F0F0F0Fu) | ((hw[t] << shl) & 0x30303030u);
            h[t] = ((lw[t] >> 4) & 0x0F0F0F0Fu) | ((hw[t] >> shh) & 0x30303030u);
        }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        const float d = __half2float(__ushort_as_half(w.d));
        return 256.f*d*((float) w.s1*(dl - 0.625f*sl) + (float) w.s2*(dh - 0.625f*sh));
    }
};

template <typename T>
static __device__ __forceinline__ float dot(const typename T::raw & w, int p, const float * xl, const float * xh, float sl, float sh) {
    uint32_t l[4], h[4];
    T::decode(w, p, l, h);
    float dl = 0.f, dh = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            dl += bf(l[t], k) * xl[4*t + k];
            dh += bf(h[t], k) * xh[4*t + k];
        }
    }
    return T::combine(w, p, dl, dh, sl, sh);
}

// Lane group s of a warp: acc[r] += its part of row row0 + r over blocks i = i0, i0 + di, ... < nb. Rows beyond nrows
// read the last row, so that all loads are unconditional. XS: x is staged in shared memory (padded, see xpad).
constexpr int XSB = QK + 16;  // floats per staged super-block: +4 per 64 so that the 8 lanes of a group read distinct banks
static __device__ __forceinline__ int xpad(int k) { return k + 4*(k >> 6); }

template <typename T, int R, bool XS>
static __device__ __forceinline__ void rows_dot(const uint8_t * __restrict__ W, const float * __restrict__ x, int64_t row_stride,
                                                int row0, int nrows, int i0, int di, int nb, int p, float * acc) {
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        acc[r] = 0.f;
        wr[r] = W + (int64_t) min(row0 + r, nrows - 1)*row_stride + (int64_t) i0*T::bytes;
    }
    for (int i = i0; i < nb; i += di) {
        typename T::raw w[R];
#pragma unroll
        for (int r = 0; r < R; r++) { w[r] = T::load(wr[r], p); wr[r] += di*T::bytes; }
        float xl[16], xh[16];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float4 a, b;
            if (XS) {
                a = ((const float4 *) &x[i*XSB + xpad(lo)])[t];
                b = ((const float4 *) &x[i*XSB + xpad(hi)])[t];
            } else {
                a = __ldg((const float4 *) (x + (int64_t) i*QK + lo) + t);
                b = __ldg((const float4 *) (x + (int64_t) i*QK + hi) + t);
            }
            xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
            xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
        }
        float sl = 0.f, sh = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] += dot<T>(w[r], p, xl, xh, sl, sh);
    }
}

// mv with each 8-lane group on rows of its own (rows row0 + 4r of the warp, r < RG) over all super-blocks, in chunks of 8.
// With 16-byte aligned rows (nb % 8 == 0) super-block i starts 2*(i % 8) bytes past a 16-byte boundary in every row:
// a compile-time constant in a loop unrolled by 8, so that Q6_K (210-byte blocks) is read with 16-byte loads only.
// The activations of a chunk are staged in shared memory, the 4 groups of a warp read the same ones.
constexpr int G_CHUNK = 8;

template <typename T, int RG>
static __device__ __forceinline__ void mvg_body(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int nb, int64_t row_stride, float * xs) {
    const int wrow0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4*RG;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7, tid = threadIdx.y*32 + lane;
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[RG];
    float acc[RG];
#pragma unroll
    for (int r = 0; r < RG; r++) {
        acc[r] = 0.f;
        wr[r] = W + (int64_t) min(wrow0 + s + 4*r, nrows - 1)*row_stride;
    }
    for (int i0 = 0; i0 < nb; i0 += G_CHUNK) {  // every warp takes part in the staging, also with rows beyond nrows
        if (i0 > 0) __syncthreads();
        for (int k = tid*4; k < G_CHUNK*QK; k += blockDim.x*blockDim.y*4) {
            *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + (int64_t) i0*QK + k));
        }
        __syncthreads();
        if (wrow0 >= nrows) continue;
        // one super-block of the chunk, ld loads it
        auto block = [&](int u, auto ld) {
            typename T::raw w[RG];
#pragma unroll
            for (int r = 0; r < RG; r++) w[r] = ld(wr[r] + (i0 + u)*T::bytes);
            float xl[16], xh[16];
#pragma unroll
            for (int t = 0; t < 4; t++) {
                const float4 a = ((const float4 *) &xs[u*XSB + xpad(lo)])[t];
                const float4 b = ((const float4 *) &xs[u*XSB + xpad(hi)])[t];
                xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
                xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
            }
            float sl = 0.f, sh = 0.f;
#pragma unroll
            for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
            for (int r = 0; r < RG; r++) acc[r] += dot<T>(w[r], p, xl, xh, sl, sh);
        };
        if constexpr (T::bytes % 16 != 0) {
            static_for<0, G_CHUNK>([&](auto u) {
                constexpr int U = decltype(u)::value;
                block(U, [&](const uint8_t * b) { return T::template load_m<2*U>(b, p); });
            });
        } else {
#pragma unroll 2
            for (int u = 0; u < G_CHUNK; u++) {
                block(u, [&](const uint8_t * b) { return T::load(b, p); });
            }
        }
    }
    if (wrow0 >= nrows) return;
#pragma unroll
    for (int r = 0; r < RG; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (p == 0 && wrow0 + s + 4*r < nrows) y[wrow0 + s + 4*r] = a;
    }
}

template <typename T, int RG, int MINB>
static __global__ void __launch_bounds__(256, MINB) mvg(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                       int nrows, int nb, int64_t row_stride) {
    __shared__ __align__(16) float xs[G_CHUNK*XSB];
    mvg_body<T, RG>(W, x, y, nrows, nb, row_stride, xs);
}

// mvg for N vectors x_j = x + j*x_stride (y_j = y + j*y_stride): the weights of a super-block are loaded and decoded
// once, then each vector takes the operations of mvg in the same order, so every column is bit-identical to mvg.
// The activations of the N vectors are staged XC super-blocks at a time, with the sums of their 16-float segments
// (the sl, sh of mvg), which are computed once per block instead of once per warp.
template <int N, int XC> struct mvgn_smem {
    float x[N*XC*XSB];
    float sum[N*XC*16];
};

template <typename T, int RG, int N, int XC>
static __device__ __forceinline__ void mvgn_body(const uint8_t * __restrict__ W, const float * __restrict__ x, int64_t x_stride,
                                                 float * __restrict__ y, int64_t y_stride, int nrows, int nb, int64_t row_stride,
                                                 mvgn_smem<N, XC> & sm) {
    static_assert(G_CHUNK % XC == 0, "XC must divide G_CHUNK");
    const int wrow0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4*RG;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7, tid = threadIdx.y*32 + lane, nt = blockDim.x*blockDim.y;
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[RG];
    float acc[RG][N];
#pragma unroll
    for (int r = 0; r < RG; r++) {
        wr[r] = W + (int64_t) min(wrow0 + s + 4*r, nrows - 1)*row_stride;
#pragma unroll
        for (int j = 0; j < N; j++) acc[r][j] = 0.f;
    }
    // super-block U of the chunk at i0, staged at slot u
    auto block = [&](int i0, int U, int u, auto ld) {
        typename T::raw w[RG];
        uint32_t l[RG][4], h[RG][4];
        float dl[RG][N], dh[RG][N];
#pragma unroll
        for (int r = 0; r < RG; r++) {
            w[r] = ld(wr[r] + (i0 + U)*T::bytes);
            T::decode(w[r], p, l[r], h[r]);
#pragma unroll
            for (int j = 0; j < N; j++) { dl[r][j] = 0.f; dh[r][j] = 0.f; }
        }
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float wl[RG][4], wh[RG][4];
#pragma unroll
            for (int r = 0; r < RG; r++) {
#pragma unroll
                for (int k = 0; k < 4; k++) { wl[r][k] = bf(l[r][t], k); wh[r][k] = bf(h[r][t], k); }
            }
#pragma unroll
            for (int j = 0; j < N; j++) {
                const float * xb = sm.x + (j*XC + u)*XSB;
                const float4 a = ((const float4 *) &xb[xpad(lo)])[t];
                const float4 b = ((const float4 *) &xb[xpad(hi)])[t];
                const float xl[4] = {a.x, a.y, a.z, a.w}, xh[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int r = 0; r < RG; r++) {
#pragma unroll
                    for (int k = 0; k < 4; k++) { dl[r][j] += wl[r][k] * xl[k]; dh[r][j] += wh[r][k] * xh[k]; }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; j++) {
            const float * sb = sm.sum + (j*XC + u)*16;
            const float sl = sb[lo/16], sh = sb[hi/16];
#pragma unroll
            for (int r = 0; r < RG; r++) acc[r][j] += T::combine(w[r], p, dl[r][j], dh[r][j], sl, sh);
        }
    };
    for (int i0 = 0; i0 < nb; i0 += G_CHUNK) {
        static_for<0, G_CHUNK/XC>([&](auto sc) {
            constexpr int S0 = decltype(sc)::value * XC;
            // every warp takes part in the staging, also with rows beyond nrows; a thread stages 16-float segments
            __syncthreads();
            for (int g = tid; g < N*XC*16; g += nt) {
                const int j = g / (XC*16), f = 16*(g - j*(XC*16));
                const float4 * src = (const float4 *) (x + j*x_stride + (int64_t) (i0 + S0)*QK + f);
                float * dst = sm.x + (j*XC + f / QK)*XSB + xpad(f % QK);
                float sum = 0.f;
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const float4 v = __ldg(src + t);
                    ((float4 *) dst)[t] = v;
                    sum += v.x; sum += v.y; sum += v.z; sum += v.w;
                }
                sm.sum[g] = sum;
            }
            __syncthreads();
            if (wrow0 < nrows) {
                if constexpr (T::bytes % 16 != 0) {
                    static_for<0, XC>([&](auto u) {
                        constexpr int U = S0 + decltype(u)::value;
                        block(i0, U, decltype(u)::value, [&](const uint8_t * b) { return T::template load_m<2*U>(b, p); });
                    });
                } else {
#pragma unroll 2
                    for (int u = 0; u < XC; u++) {
                        block(i0, S0 + u, u, [&](const uint8_t * b) { return T::load(b, p); });
                    }
                }
            }
        });
    }
    if (wrow0 >= nrows) return;
#pragma unroll
    for (int r = 0; r < RG; r++) {
#pragma unroll
        for (int j = 0; j < N; j++) {
            float a = acc[r][j];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (p == 0 && wrow0 + s + 4*r < nrows) y[j*y_stride + wrow0 + s + 4*r] = a;
        }
    }
}

template <typename T, int RG, int N, int XC, int MINB>
static __global__ void __launch_bounds__(256, MINB) mvgn(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                        int nrows, int nb, int64_t row_stride, int64_t x_stride, int64_t y_stride) {
    __shared__ __align__(16) mvgn_smem<N, XC> sm;
    mvgn_body<T, RG, N, XC>(W, x, x_stride, y, y_stride, nrows, nb, row_stride, sm);
}

// y[row] = sum_k W[row][k] x[k]; W rows are nb super-blocks, row stride in bytes
template <typename T, int R>
static __global__ void __launch_bounds__(128) mv(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int nb, int64_t row_stride) {
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    float acc[R];
    rows_dot<T, R, false>(W, x, row_stride, row0, nrows, s, 4, nb, p, acc);
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

// mv with the activation vector, which every row reads, staged once per block in shared memory: the lanes of mv read
// their 32 activations of a super-block scattered over ~16 cache lines per warp instruction, which costs ~1 ms of the
// ~7 ms of a token. The arithmetic and its order are those of mv: bit-identical.
template <typename T, int R>
static __global__ void __launch_bounds__(256) mv_xs(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                   int nrows, int nb, int64_t row_stride) {
    extern __shared__ float xs[];
    for (int k = (threadIdx.y*32 + threadIdx.x)*4; k < nb*QK; k += blockDim.x*blockDim.y*4) {
        *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + k));
    }
    __syncthreads();
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    float acc[R];
    rows_dot<T, R, true>(W, xs, row_stride, row0, nrows, s, 4, nb, p, acc);
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

constexpr int ROWS_PER_WARP = 4, WARPS_PER_BLOCK = 2;

// mv_xs: rows per warp and warps per block tuned on Qwen3.5-2B matrix shapes
constexpr int XS_ROWS_PER_WARP = 4, XS_WARPS_PER_BLOCK = 8;
constexpr size_t XS_MAX_BYTES = 48*1024;  // shared memory of a block without opt-in

// mvg: rows per group and warps per block measured on M10 at m = 256..4096, k = 2048 and 14336; the register cap
// (min. blocks per SM) helps Q4_K / Q5_K, not Q6_K
constexpr int G_RG = 2, G_WARPS = 4;

static inline bool mvg_ok(int nb, const void * W, int64_t row_stride) {
    return nb % G_CHUNK == 0 && (uintptr_t) W % 16 == 0 && row_stride % 16 == 0;
}

// type_id: 0 = Q4_K, 1 = Q5_K, 2 = Q6_K. ncols must be a multiple of 256, x 16-byte aligned.
static inline void launch(int type_id, const void * W, const float * x, float * y, int nrows, int ncols,
                          int64_t row_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    const uint8_t * w = (const uint8_t *) W;
    if (mvg_ok(nb, W, row_stride)) {
        const dim3 block(32, G_WARPS), grid((nrows + G_WARPS*4*G_RG - 1) / (G_WARPS*4*G_RG));
        switch (type_id) {
            case 0: mvg<q4_K, G_RG, 3><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 1: mvg<q5_K, G_RG, 3><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 2: mvg<q6_K, G_RG, 1><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        }
        return;
    }
    const size_t xs_bytes = (size_t) nb*XSB*sizeof(float);
    if (xs_bytes <= XS_MAX_BYTES) {
        const dim3 block(32, XS_WARPS_PER_BLOCK), grid((nrows + XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP - 1) / (XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP));
        switch (type_id) {
            case 0: mv_xs<q4_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 1: mv_xs<q5_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 2: mv_xs<q6_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
        }
        return;
    }
    const dim3 block(32, WARPS_PER_BLOCK), grid((nrows + WARPS_PER_BLOCK*ROWS_PER_WARP - 1) / (WARPS_PER_BLOCK*ROWS_PER_WARP));
    switch (type_id) {
        case 0: mv<q4_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 1: mv<q5_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 2: mv<q6_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
    }
}

// N vectors (2..MAX_N), x_j = x + j*x_stride, y_j = y + j*y_stride (in floats, x_stride a multiple of 4). Same
// requirements as launch(). Returns false if not supported (only mvg shapes).
constexpr int MAX_N = 4;

// mvgn: measured on M10 at m = 256..4096, k = 2048 and 14336
template <int N> constexpr int GN_XC = N <= 3 ? 8 : 4;
constexpr int GN_WARPS = 8, GN_MINB = 2;

template <int N>
static inline void launch_n_impl(int type_id, const uint8_t * w, const float * x, float * y, int nrows, int nb,
                                 int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const dim3 block(32, GN_WARPS), grid((nrows + GN_WARPS*4*G_RG - 1) / (GN_WARPS*4*G_RG));
    switch (type_id) {
        case 0: mvgn<q4_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 1: mvgn<q5_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 2: mvgn<q6_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
    }
}

static inline bool launch_n(int type_id, int n, const void * W, const float * x, float * y, int nrows, int ncols,
                            int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    if (!mvg_ok(nb, W, row_stride)) {
        return false;
    }
    const uint8_t * w = (const uint8_t *) W;
    switch (n) {
        case 2: launch_n_impl<2>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 3: launch_n_impl<3>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 4: launch_n_impl<4>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        default: return false;
    }
    return true;
}

}  // namespace mmv_nodp4a
