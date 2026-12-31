// dense_g12.cu — Unpacked, bit-exact 180-SM GB202 ports of g12-8 dense kernels + L2 preload
// for PAIR8K K64a (DeepSeek-V4.1-Flash 763B, BVT v3.3).
//
// Kernels exported (single cubin module, one shared 3.5 MiB .bss reduction buffer):
//   - x_gemm_q16 / x_gemm_q   (1280 -> 32768 MXFP8xMXFP8 + fused RoPE; WPB=12, grid=171 <= 180)
//   - x_gemm_a16 / x_gemm_a   (5120 -> 1792  MXFP8xMXFP8 5-slice;      WPB=4,  grid=140 <= 180, ns=1 exact)
//   - x_woas8w / x_woas8 / x_woas4 (W_oa 8x1024x4096 MXFP8xBF16 + inv RoPE; WPB=12, grid=171 <= 180)
//   - x_os4w / x_os8w / x_os4 / x_os8 (o_proj 5120x8192 MXFP8xBF16;    WPB=8, BPC=40, grid=160 <= 180, 0 dead warps)
//   - x_l2pf                  (L2 dense-weight preload P1/P2/head;     block=32, grid<=180, 2 KB static SMEM)
//
// Dynamic shared memory is used for all dense kernels so every kernel >48 KiB SMEM works
// cleanly under Flare 0.8.0's ensure_kernel_dynamic_shared_memory_with (attribute 8).
// x_l2pf keeps its 2 KiB static SMEM reservation (pad[512]) so co-scheduled kernels share SMs cleanly.

#include <cstdint>

#ifndef DEP_WAIT
#define DEP_WAIT asm volatile("griddepcontrol.wait;" ::: "memory");
#define DEP_GO   asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

// Single shared 3.5 MiB reduction buffer for x_woas* and x_os* (strictly separated by
// non-programmatic completion edges in every graph — verified by packager).
extern "C" {
__device__ __align__(256) float    g_seg_buf[7][512][2][32][4];
__device__ __align__(256) uint32_t g_seg_cnt[512];
__device__ unsigned                g_l2pf_sink;
__device__ __align__(256) int      g_l2pf_pos;
}

namespace gq {
typedef unsigned long long u64;
constexpr int K = 1280, M = 32768, KT = K / 128, RS = 144;

struct W8 { uint32_t v[8]; };

static __device__ __forceinline__ void ld256(W8& r, const uint8_t* p) {
    asm volatile("ld.global.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(p));
}
static __device__ __forceinline__ void ldx(W8& r, const uint8_t* p) {
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(p));
}
static __device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    uint32_t r;
    asm volatile("ld.global.b32 %0,[%1];" : "=r"(r) : "l"(p));
    return r;
}
static __device__ __forceinline__ void st128(uint32_t a, const uint32_t* v) {
    asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"
        :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
}
static __device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void ldm2(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
template <int I>
static __device__ __forceinline__ void qmma(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,0},%11,{%12,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(I));
}
static __device__ __forceinline__ uint16_t to_bf(float f) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(f));
    return r;
}
static __device__ __forceinline__ float from_bf(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}
static __device__ __forceinline__ float mul(float a, float b) {
    float r;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static __device__ __forceinline__ float fma3(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

// x_gemm_q (rows 1..8): dynamic SMEM = WPB*2*16*144 + 8*1296 = 65,664 B for WPB=12
template <int WPB, int DEEP, int PRE>
static __device__ __forceinline__ void run(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* rot, uint16_t* out, int rows
) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr uint32_t SW_BYTES = WPB * 2 * 16 * RS;
    uint8_t* sw_base = smem;
    uint8_t* sx_base = smem + SW_BYTES;

    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3;
    const int r = blockIdx.x * WPB + w;
    const bool live = r < M / 16;
    const int row = r * 16 + g;
    const uint8_t* wp = W + (u64)row * K + q * 32;
    const uint8_t* wq = wp + (u64)8 * K;
    const int srow = r * 16 + (q & 1 ? g + 8 : g);
    const uint8_t* sp = S + (u64)((srow >> 7) * KT) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;

    W8 a[DEEP], b[DEEP];
    uint32_t sa[DEEP], sb[KT];
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) {
            ld256(a[s], wp + s * 128);
            ld256(b[s], wq + s * 128);
            sa[s] = ld32(sp + s * 512);
        }
    }
    DEP_WAIT
    constexpr int NX = (8 * (K / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) ldx(xv[j], x + i * 32);
    }
    if (live) {
        const int col = g < rows ? g : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) sb[s] = ld32(xs + s * 512 + col * 16);
#pragma unroll
        for (int s = PRE; s < DEEP; s++) {
            ld256(a[s], wp + s * 128);
            ld256(b[s], wq + s * 128);
            sa[s] = ld32(sp + s * 512);
        }
    }
    const uint32_t xb = (uint32_t)__cvta_generic_to_shared(sx_base);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const uint32_t o = xb + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    __syncthreads();
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(sw_base) + w * (2 * 16 * RS);
    const int mt = lane >> 3, mr = lane & 7;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1);
    const uint32_t boff = xb + mr * (K + 16) + 16 * (mt & 1);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < KT; s++) {
        const int d = s % DEEP;
        const uint32_t bs = buf + (s & 1) * (16 * RS);
        const uint32_t o = bs + g * RS + q * 32;
        const uint32_t za = sa[d], zb = sb[s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4);
        st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < KT) {
            ld256(a[d], wp + (s + DEEP) * 128);
            ld256(b[d], wq + (s + DEEP) * 128);
            sa[d] = ld32(sp + (s + DEEP) * 512);
        }
        uint32_t f[4], e[2];
        ldm4(f, bs + aoff);      ldm2(e, boff + s * 128);      qmma<0>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); qmma<1>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); qmma<2>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); qmma<3>(c, f, e, za, zb);
    }
    uint16_t h[4];
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = to_bf(c[i]);
    if ((r & 31) >= 28) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int m = row + (i >> 1) * 8, col = 2 * q + (i & 1), p = (m & 63) >> 1;
            const float v = from_bf(h[i]), u = __shfl_xor_sync(0xffffffffu, v, 4);
            if (col >= rows) continue;
            const float t0 = rot[col * 64 + p], t1 = rot[col * 64 + 32 + p];
            h[i] = to_bf((m & 1) ? fma3(t1, u, mul(t0, v)) : fma3(t0, v, -mul(t1, u)));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int col = 2 * q + (i & 1);
        if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = h[i];
    }
    DEP_GO
}

// x_gemm_q16 (rows 9..16): dynamic SMEM = WPB*2*16*144 + 16*1296 = 76,032 B for WPB=12
template <int WPB, int DEEP, int PRE>
static __device__ __forceinline__ void run16(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* rot, uint16_t* out, int rows
) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr uint32_t SW_BYTES = WPB * 2 * 16 * RS;
    uint8_t* sw_base = smem;
    uint8_t* sx_base = smem + SW_BYTES;

    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3;
    const int r = blockIdx.x * WPB + w;
    const bool live = r < M / 16;
    const int row = r * 16 + g;
    const uint8_t* wp = W + (u64)row * K + q * 32;
    const uint8_t* wq = wp + (u64)8 * K;
    const int srow = r * 16 + (q & 1 ? g + 8 : g);
    const uint8_t* sp = S + (u64)((srow >> 7) * KT) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;

    W8 a[DEEP], b[DEEP];
    uint32_t sa[DEEP], sb[2][KT];
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) {
            ld256(a[s], wp + s * 128);
            ld256(b[s], wq + s * 128);
            sa[s] = ld32(sp + s * 512);
        }
    }
    DEP_WAIT
    constexpr int NX = (16 * (K / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) ldx(xv[j], x + i * 32);
    }
    if (live) {
        const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) {
            sb[0][s] = ld32(xs + s * 512 + c0 * 16);
            sb[1][s] = ld32(xs + s * 512 + c1 * 16);
        }
#pragma unroll
        for (int s = PRE; s < DEEP; s++) {
            ld256(a[s], wp + s * 128);
            ld256(b[s], wq + s * 128);
            sa[s] = ld32(sp + s * 512);
        }
    }
    const uint32_t xb = (uint32_t)__cvta_generic_to_shared(sx_base);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const uint32_t o = xb + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    __syncthreads();
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(sw_base) + w * (2 * 16 * RS);
    const int mt = lane >> 3, mr = lane & 7;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1);
    const uint32_t boff = xb + mr * (K + 16) + 16 * (mt & 1);
    constexpr uint32_t H = 8 * (K + 16);
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < KT; s++) {
        const int d = s % DEEP;
        const uint32_t bs = buf + (s & 1) * (16 * RS);
        const uint32_t o = bs + g * RS + q * 32;
        const uint32_t za = sa[d], zb = sb[0][s], zc = sb[1][s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4);
        st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < KT) {
            ld256(a[d], wp + (s + DEEP) * 128);
            ld256(b[d], wq + (s + DEEP) * 128);
            sa[d] = ld32(sp + (s + DEEP) * 512);
        }
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff);      ldm2(e, boff + s * 128);      ldm2(h, boff + H + s * 128);      qmma<0>(c[0], f, e, za, zb); qmma<0>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); ldm2(h, boff + H + s * 128 + 32); qmma<1>(c[0], f, e, za, zb); qmma<1>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); ldm2(h, boff + H + s * 128 + 64); qmma<2>(c[0], f, e, za, zb); qmma<2>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); ldm2(h, boff + H + s * 128 + 96); qmma<3>(c[0], f, e, za, zb); qmma<3>(c[1], f, h, za, zc);
    }
#pragma unroll
    for (int z = 0; z < 2; z++) {
        uint16_t h[4];
#pragma unroll
        for (int i = 0; i < 4; i++) h[i] = to_bf(c[z][i]);
        if ((r & 31) >= 28) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int m = row + (i >> 1) * 8, col = 8 * z + 2 * q + (i & 1), p = (m & 63) >> 1;
                const float v = from_bf(h[i]), u = __shfl_xor_sync(0xffffffffu, v, 4);
                if (col >= rows) continue;
                const float t0 = rot[col * 64 + p], t1 = rot[col * 64 + 32 + p];
                h[i] = to_bf((m & 1) ? fma3(t1, u, mul(t0, v)) : fma3(t0, v, -mul(t1, u)));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int col = 8 * z + 2 * q + (i & 1);
            if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = h[i];
        }
    }
    DEP_GO
}

// x_gemm_a (rows 1..8) with WPB=4: R16=112=28*4 -> every block stays inside 1 slice (ns=1 exact, 0 dead warps)!
// Dynamic SMEM = 4*2*16*144 + 8*1040 = 26,752 B
template <int WPB, int DEEP, int PRE>
static __device__ __forceinline__ void run_a_nosplit(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* alpha, float* out, u64 os2, int rows
) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    static_assert(R16 % WPB == 0, "WPB must divide R16=112 for exact 1-slice blocks");
    constexpr int BPS = R16 / WPB;  // 28 blocks per slice, 140 total <= 180 SMs

    extern __shared__ __align__(128) uint8_t smem[];
    constexpr uint32_t SW_BYTES = WPB * 2 * 16 * RS;
    uint8_t* sw_base = smem;
    uint8_t* sx_base = smem + SW_BYTES;

    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3;
    const int slice = blockIdx.x / BPS;
    const int r = (blockIdx.x % BPS) * WPB + w;
    const int row = r * 16 + g;
    const uint8_t* wp = W + (u64)row * KA + slice * KL + q * 32;
    const uint8_t* wq = wp + (u64)8 * KA;
    const int srow = r * 16 + (q & 1 ? g + 8 : g);
    const uint8_t* sp = S + (u64)((srow >> 7) * (KA / 128) + slice * ST) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;

    W8 a[DEEP], b[DEEP];
    uint32_t sa[DEEP], sb[ST];
#pragma unroll
    for (int s = 0; s < PRE; s++) {
        ld256(a[s], wp + s * 128);
        ld256(b[s], wq + s * 128);
        sa[s] = ld32(sp + s * 512);
    }
    DEP_WAIT
    const float al = *(const volatile float*)alpha;
    constexpr int NX = (8 * (KL / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nx = rows * (KL / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) ldx(xv[j], x + (u64)(i / (KL / 32)) * KA + slice * KL + (i % (KL / 32)) * 32);
    }
    const int col = g < rows ? g : 0;
#pragma unroll
    for (int s = 0; s < ST; s++) sb[s] = ld32(xs + (slice * ST + s) * 512 + col * 16);
#pragma unroll
    for (int s = PRE; s < DEEP; s++) {
        ld256(a[s], wp + s * 128);
        ld256(b[s], wq + s * 128);
        sa[s] = ld32(sp + s * 512);
    }
    const uint32_t xb = (uint32_t)__cvta_generic_to_shared(sx_base);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const uint32_t o = xb + (i / (KL / 32)) * (KL + 16) + (i % (KL / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    __syncthreads();
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(sw_base) + w * (2 * 16 * RS);
    const int mt = lane >> 3, mr = lane & 7;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1);
    const uint32_t boff = xb + mr * (KL + 16) + 16 * (mt & 1);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < ST; s++) {
        const int d = s % DEEP;
        const uint32_t bs = buf + (s & 1) * (16 * RS);
        const uint32_t o = bs + g * RS + q * 32;
        const uint32_t za = sa[d], zb = sb[s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4);
        st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < ST) {
            ld256(a[d], wp + (s + DEEP) * 128);
            ld256(b[d], wq + (s + DEEP) * 128);
            sa[d] = ld32(sp + (s + DEEP) * 512);
        }
        uint32_t f[4], e[2];
        ldm4(f, bs + aoff);      ldm2(e, boff + s * 128);      qmma<0>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); qmma<1>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); qmma<2>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); qmma<3>(c, f, e, za, zb);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int ccol = 2 * q + (i & 1);
        if (ccol < rows) out[(u64)slice * os2 + (u64)ccol * MA + row + (i >> 1) * 8] = mul(al, c[i]);
    }
    DEP_GO
}

// x_gemm_a16 (rows 9..16) with WPB=4: exact 1-slice blocks, 140 blocks <= 180 SMs,
// Dynamic SMEM = 4*2*16*144 + 16*1040 = 35,072 B
template <int WPB, int DEEP, int PRE>
static __device__ __forceinline__ void run_a16_nosplit(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* alpha, float* out, u64 os2, int rows
) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    static_assert(R16 % WPB == 0, "WPB must divide R16=112 for exact 1-slice blocks");
    constexpr int BPS = R16 / WPB;  // 28 blocks per slice, 140 total <= 180 SMs

    extern __shared__ __align__(128) uint8_t smem[];
    constexpr uint32_t SW_BYTES = WPB * 2 * 16 * RS;
    uint8_t* sw_base = smem;
    uint8_t* sx_base = smem + SW_BYTES;

    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3;
    const int slice = blockIdx.x / BPS;
    const int r = (blockIdx.x % BPS) * WPB + w;
    const int row = r * 16 + g;
    const uint8_t* wp = W + (u64)row * KA + slice * KL + q * 32;
    const uint8_t* wq = wp + (u64)8 * KA;
    const int srow = r * 16 + (q & 1 ? g + 8 : g);
    const uint8_t* sp = S + (u64)((srow >> 7) * (KA / 128) + slice * ST) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;

    W8 a[DEEP], b[DEEP];
    uint32_t sa[DEEP], sb[2][ST];
#pragma unroll
    for (int s = 0; s < PRE; s++) {
        ld256(a[s], wp + s * 128);
        ld256(b[s], wq + s * 128);
        sa[s] = ld32(sp + s * 512);
    }
    DEP_WAIT
    const float al = *(const volatile float*)alpha;
    constexpr int NX = (16 * (KL / 32) + 32 * WPB - 1) / (32 * WPB);
    W8 xv[NX];
    const int nx = rows * (KL / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) ldx(xv[j], x + (u64)(i / (KL / 32)) * KA + slice * KL + (i % (KL / 32)) * 32);
    }
    const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
    for (int s = 0; s < ST; s++) {
        sb[0][s] = ld32(xs + (slice * ST + s) * 512 + c0 * 16);
        sb[1][s] = ld32(xs + (slice * ST + s) * 512 + c1 * 16);
    }
#pragma unroll
    for (int s = PRE; s < DEEP; s++) {
        ld256(a[s], wp + s * 128);
        ld256(b[s], wq + s * 128);
        sa[s] = ld32(sp + s * 512);
    }
    const uint32_t xb = (uint32_t)__cvta_generic_to_shared(sx_base);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * 32 * WPB;
        if (i < nx) {
            const uint32_t o = xb + (i / (KL / 32)) * (KL + 16) + (i % (KL / 32)) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    __syncthreads();
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(sw_base) + w * (2 * 16 * RS);
    const int mt = lane >> 3, mr = lane & 7;
    const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1);
    const uint32_t boff = xb + mr * (KL + 16) + 16 * (mt & 1);
    constexpr uint32_t H = 8 * (KL + 16);
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < ST; s++) {
        const int d = s % DEEP;
        const uint32_t bs = buf + (s & 1) * (16 * RS);
        const uint32_t o = bs + g * RS + q * 32;
        const uint32_t za = sa[d], zb = sb[0][s], zc = sb[1][s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4);
        st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < ST) {
            ld256(a[d], wp + (s + DEEP) * 128);
            ld256(b[d], wq + (s + DEEP) * 128);
            sa[d] = ld32(sp + (s + DEEP) * 512);
        }
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff);      ldm2(e, boff + s * 128);      ldm2(h, boff + H + s * 128);      qmma<0>(c[0], f, e, za, zb); qmma<0>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); ldm2(h, boff + H + s * 128 + 32); qmma<1>(c[0], f, e, za, zb); qmma<1>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); ldm2(h, boff + H + s * 128 + 64); qmma<2>(c[0], f, e, za, zb); qmma<2>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); ldm2(h, boff + H + s * 128 + 96); qmma<3>(c[0], f, e, za, zb); qmma<3>(c[1], f, h, za, zc);
    }
#pragma unroll
    for (int v = 0; v < 2; v++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int ccol = 8 * v + 2 * q + (i & 1);
            if (ccol < rows) out[(u64)slice * os2 + (u64)ccol * MA + row + (i >> 1) * 8] = mul(al, c[v][i]);
        }
    DEP_GO
}
} // namespace gq

namespace sg {
using gq::W8; using gq::ld256; using gq::ldx; using gq::st128; using gq::to_bf; using gq::mul; using gq::fma3;
typedef unsigned long long u64;

static __device__ __forceinline__ uint32_t ld8(const uint8_t* p) {
    uint32_t r;
    asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(p));
    return r;
}
static __device__ __forceinline__ uint32_t up_lo(uint32_t w, uint16_t s) {
    uint32_t r;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)w), "h"(s));
    return r;
}
static __device__ __forceinline__ uint32_t up_hi(uint32_t w, uint16_t s) {
    uint32_t r;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)(w >> 16)), "h"(s));
    return r;
}
static __device__ __forceinline__ void mma(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t to_bf2(float hi, float lo) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
static __device__ __forceinline__ uint32_t unrot(uint32_t v, float co, float si) {
    const float ev = __uint_as_float(v << 16), od = __uint_as_float(v & 0xffff0000u);
    return to_bf2(fma3(si, -ev, mul(co, od)), fma3(si, od, mul(co, ev)));
}
static __device__ __forceinline__ void put4(float* p, const float (&c)[4]) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
        :: "l"(p), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]) : "memory");
}
static __device__ __forceinline__ void get4(float (&c)[4], const float* p) {
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3},[%4];"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : "l"(p) : "memory");
}

template <bool ROT, int K, int NR, int ST, int CH, int WPB, int BPC, int DEEP, int PRE, int HV, int ORD = 0>
static __device__ __forceinline__ void run(
    const uint8_t* x, u64 gs, u64 rs, const long long* pos, const float* rot,
    const uint8_t* Wm, const uint8_t* Sc, uint16_t* out, u64 os, int rows,
    float* part, uint32_t* cnt
) {
    constexpr int SC = ST / CH, QS = ORD == 2 ? ST : SC, L = ST * 128, PR = L / 16, T = WPB * 32;
    constexpr int MR = 8 * HV, NZ = BPC ? 1 : 2, NX = (NZ * MR * PR + T - 1) / T, RSX = L * 2 + 16;
    static_assert(T % 32 == 0 && PRE <= DEEP && DEEP <= ST, "");

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sx_base = smem;

    const int t = threadIdx.x, lane = t & 31, w = t >> 5, q = lane & 3, g = lane >> 2, b = blockIdx.x;
    int cls, rho, cm0, z = 0, ns = 1;
    bool live;
    if constexpr (BPC > 0) {
        cls = b / BPC; rho = (b % BPC) * WPB + w; cm0 = cls; live = cls < 4 && rho < NR;
    } else {
        const int u = b * WPB + w;
        cls = u / NR; rho = u % NR; live = u < 4 * NR;
        cm0 = (b * WPB) >> 6;
        int e = b * WPB + WPB - 1;
        if (e >= 4 * NR) e = 4 * NR - 1;
        ns = (e >> 6) - cm0 + 1;
        z = (u >> 6) - cm0;
    }
    const int row = rho * 16 + g;
    const uint8_t* wp = Wm + (u64)row * K + cls * QS * 128 + q * 32;
    const uint8_t* wq = wp + (u64)8 * K;
    auto scp = [&](int r) {
        return Sc + ((u64)((r >> 7) * (K / 128) + cls * QS) * 512 + ((r & 31) * 16 + ((r >> 5) & 3) * 4 + q));
    };
    const uint8_t* sp = scp(row);
    const uint8_t* sq = scp(row + 8);
    auto km = [](int s) { return ORD == 2 ? s : (s / SC) * 4 * SC + s % SC; };

    W8 a[DEEP], c1[DEEP];
    uint32_t s0[DEEP], s1[DEEP];
    auto load = [&](int s) {
        const int d = s % DEEP, k = km(s);
        ld256(a[d], wp + k * 128);
        ld256(c1[d], wq + k * 128);
        s0[d] = ld8(sp + k * 512);
        s1[d] = ld8(sq + k * 512);
    };
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) load(s);
    }
    DEP_WAIT
    W8 xv[NX];
    const int nr = rows * PR, nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * T;
        if (i < nx) {
            const int zz = NZ > 1 && i >= nr, e = zz ? i - nr : i;
            const int c = e / PR, p = e % PR, s = p >> 3;
            const int cc = BPC ? cm0 : (cm0 + zz) >> 3, gg = ROT ? (cm0 + zz) & 7 : 0;
            ldx(xv[j], x + (u64)gg * gs + (u64)c * rs + ((cc * QS + km(s)) * 128 + (p & 7) * 16) * 2);
        }
    }
    if (live) {
#pragma unroll
        for (int s = PRE; s < DEEP; s++) load(s);
    }
    if constexpr (ROT) if ((t & 31) >= 28) {
        auto tab = [&](int i) {
            const int e = i >= nr ? i - nr : i;
            return (const uint8_t*)(rot + pos[e / PR] * 64 + ((e & 31) - 28) * 8);
        };
        uint32_t zz = 0, tc[2 * NX];
#pragma unroll
        for (int j = 0; j < NX; j++) {
            const int i = t + j * T;
            tc[2 * j] = tc[2 * j + 1] = 0;
            if (i < nx) {
                const uint32_t* rp = (const uint32_t*)tab(i);
                tc[2 * j] = rp[0];
                tc[2 * j + 1] = rp[32];
            }
        }
#pragma unroll
        for (int j = 0; j < 2 * NX; j++) zz |= tc[j];
#pragma unroll
        for (int j = 0; j < NX; j++) {
            const int i = t + j * T;
            if (i < nx) {
                W8 co, si;
                const uint8_t* rp = tab(i) + (zz == 0xffffffffu ? 4 : 0);
                ldx(co, rp);
                ldx(si, rp + 128);
#pragma unroll
                for (int e = 0; e < 8; e++)
                    xv[j].v[e] = unrot(xv[j].v[e], __uint_as_float(co.v[e]), __uint_as_float(si.v[e]));
            }
        }
    }
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sx_base);
#pragma unroll
    for (int j = 0; j < NX; j++) {
        const int i = t + j * T;
        if (i < nx) {
            const int zz = NZ > 1 && i >= nr, e = zz ? i - nr : i;
            const uint32_t o = sb + (zz * MR + e / PR) * RSX + (e % PR) * 32;
            st128(o, xv[j].v);
            st128(o + 16, xv[j].v + 4);
        }
    }
    __syncthreads();
    if (!live) { DEP_GO return; }
    float c[HV][4], c0[HV][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) c[h][i] = 0.f;
    const uint8_t* xp[HV];
#pragma unroll
    for (int h = 0; h < HV; h++) {
        const int col = g + 8 * h < rows ? g + 8 * h : rows - 1;
        xp[h] = sx_base + ((z * MR + col) * RSX + q * 64);
    }
#pragma unroll
    for (int s = 0; s < ST; s++) {
        const int d = s % DEEP;
        const uint16_t e0 = (uint16_t)(s0[d] * 0x101u), e1 = (uint16_t)(s1[d] * 0x101u);
        if (CH == 2 && s == SC) {
#pragma unroll
            for (int h = 0; h < HV; h++)
#pragma unroll
                for (int i = 0; i < 4; i++) { c0[h][i] = c[h][i]; c[h][i] = 0.f; }
        }
        const W8 A = a[d], B = c1[d];
        if (s + DEEP < ST) load(s + DEEP);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const uint32_t a0 = up_lo(A.v[j], e0),     a1 = up_lo(B.v[j], e1),
                           a2 = up_hi(A.v[j], e0),     a3 = up_hi(B.v[j], e1),
                           b0 = up_lo(A.v[j + 1], e0), b1 = up_lo(B.v[j + 1], e1),
                           b2 = up_hi(A.v[j + 1], e0), b3 = up_hi(B.v[j + 1], e1);
#pragma unroll
            for (int h = 0; h < HV; h++) {
                const uint4 v = *(const uint4*)(xp[h] + s * 256 + j * 8);
                mma(c[h], a0, a1, a2, a3, v.x, v.y);
                mma(c[h], b0, b1, b2, b3, v.z, v.w);
            }
        }
    }
    if (CH == 2 && (ORD != 2 || cls == 0)) {
#pragma unroll
        for (int h = 0; h < HV; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[h][i] = c0[h][i] + c[h][i];
    }
    auto pp = [&](int cl, int h) { return part + ((((u64)cl * NR + rho) * 2 + h) * 32 + lane) * 4; };
    constexpr int SL = ORD == 2 ? 7 : 4;
#pragma unroll
    for (int h = 0; h < HV; h++) {
        if (ORD != 2) put4(pp(cls, h), c[h]);
        else if (cls == 0) put4(pp(0, h), c[h]);
        else { put4(pp(2 * cls - 1, h), c0[h]); put4(pp(2 * cls, h), c[h]); }
    }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    uint32_t n = 0;
    if (lane == 0) {
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;" : "=r"(n) : "l"(cnt + rho) : "memory");
        if (n == 3u) asm volatile("st.relaxed.gpu.global.u32 [%0],0;" :: "l"(cnt + rho) : "memory");
    }
    n = __shfl_sync(0xffffffffu, n, 0);
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    if (n != 3u) { DEP_GO return; }
    float p[HV][SL][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int k = 0; k < SL; k++) get4(p[h][k], pp(k, h));
#pragma unroll
    for (int h = 0; h < HV; h++) {
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (ORD == 2) {
                r[i] = p[h][0][i];
#pragma unroll
                for (int k = 1; k < SL; k++) r[i] += p[h][k][i];
            } else {
                r[i] = ORD == 1
                    ? (p[h][0][i] + p[h][2][i]) + (p[h][1][i] + p[h][3][i])
                    : ((p[h][0][i] + p[h][1][i]) + p[h][2][i]) + p[h][3][i];
            }
        }
        const int c2 = 8 * h + 2 * q;
        if (c2 < rows)     { out[(u64)c2 * os + row] = to_bf(r[0]); out[(u64)c2 * os + row + 8] = to_bf(r[2]); }
        if (c2 + 1 < rows) { out[(u64)(c2 + 1) * os + row] = to_bf(r[1]); out[(u64)(c2 + 1) * os + row + 8] = to_bf(r[3]); }
    }
    DEP_GO
}
} // namespace sg

namespace l2pf {
static __device__ __forceinline__ unsigned ld(const char* q) {
    unsigned v;
    asm volatile("ld.global.u32 %0,[%1];" : "=r"(v) : "l"(q));
    return v;
}
static __device__ __forceinline__ int pos() {
    int v;
    asm volatile("ld.volatile.global.s32 %0,[%1];" : "=r"(v) : "l"(&g_l2pf_pos));
    return v;
}
static __device__ __forceinline__ unsigned clk() {
    unsigned c;
    asm volatile("mov.u32 %0,%%clock;" : "=r"(c) :: "memory");
    return c;
}
template <int N>
static __device__ __forceinline__ unsigned body(
    const char* p0, unsigned k0, const char* p1, unsigned k1,
    const char* p2, unsigned k2, const char* p3, unsigned k3,
    const char* p4, unsigned k4, const char* p5, unsigned k5,
    const char* p6, unsigned k6, const char* p7, unsigned k7,
    int me, unsigned th
) {
    const unsigned B = gridDim.x;
    const unsigned long long lane = threadIdx.x * 32ull;
    unsigned c = blockIdx.x, a = 0, got = 0, w = 0;
    bool slow = false;
    for (int r = 0; r < 8; r++) {
        const char* base = p0;
        unsigned n = k0;
        switch (r) {
            case 0: base = p0; n = k0; break;
            case 1: base = p1; n = k1; break;
            case 2: base = p2; n = k2; break;
            case 3: base = p3; n = k3; break;
            case 4: base = p4; n = k4; break;
            case 5: base = p5; n = k5; break;
            case 6: base = p6; n = k6; break;
            default: base = p7; n = k7; break;
        }
        const char* p = base + lane;
        while (c < n) {
            const unsigned t0 = clk();
            unsigned v[N];
            unsigned k = 1;
            const int po = pos();
            v[0] = ld(p + ((unsigned long long)c << 10));
            if (!slow) {
#pragma unroll
                for (int i = 1; i < N; i++) {
                    v[i] = 0;
                    if (c + i * B < n) {
                        v[i] = ld(p + ((unsigned long long)(c + i * B) << 10));
                        k = i + 1;
                    }
                }
            }
            a += v[0];
            if (a == 0x9e3779b9u) g_l2pf_sink = a;
            const unsigned lat = clk() - t0;
            if (!slow) {
#pragma unroll
                for (int i = 1; i < N; i++) a += v[i];
                if (a == 0x9e3779b9u) g_l2pf_sink = a;
            }
            c += k * B;
            got += k;
            if (po > me) goto end;
            if (th) {
                slow = lat > th;
                if (slow) {
                    w++;
                    const unsigned t1 = clk();
                    while (clk() - t1 < 1500u);
                }
            }
        }
        c -= n;
    }
end:
    if (a == 0x12345679u) g_l2pf_sink = a + 1;
    return got | (w << 20);
}
} // namespace l2pf

// ---- Exported Entry Points (180-SM 1-wave grids) ----

// q_b: 171 blocks x 384 threads (WPB=12), dynamic SMEM 65,664 B (q) / 76,032 B (q16)
extern "C" __global__ __launch_bounds__(384, 1) void x_gemm_q(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* rot, uint16_t* out, int rows
) { gq::run<12, 3, 1>(x, xs, W, S, rot, out, rows); }

extern "C" __global__ __launch_bounds__(384, 1) void x_gemm_q16(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* rot, uint16_t* out, int rows
) { gq::run16<12, 3, 1>(x, xs, W, S, rot, out, rows); }

// qkv_a: 140 blocks x 128 threads (WPB=4, ns=1 exact, 0 dead warps), dynamic SMEM 26,752 B (a) / 35,072 B (a16)
extern "C" __global__ __launch_bounds__(128, 1) void x_gemm_a(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* alpha, float* out, unsigned long long os2, int rows
) { gq::run_a_nosplit<4, 4, 2>(x, xs, W, S, alpha, out, os2, rows); }

extern "C" __global__ __launch_bounds__(128, 1) void x_gemm_a16(
    const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S,
    const float* alpha, float* out, unsigned long long os2, int rows
) { gq::run_a16_nosplit<4, 4, 2>(x, xs, W, S, alpha, out, os2, rows); }

// W_oa: 171 blocks x 384 threads (WPB=12, BPC=0), dynamic SMEM 33,024 B (4/8) / 66,048 B (8w)
#define SGA(NAME, CH, DEEP, PRE, HV, ORD) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* x, unsigned long long gs, unsigned long long rs, \
    const long long* pos, const float* rot, const uint8_t* W, const uint8_t* S, \
    uint16_t* out, unsigned long long os, int rows) { \
    sg::run<true, 4096, 512, 8, CH, 12, 0, DEEP, PRE, HV, ORD>( \
        x, gs, rs, pos, rot, W, S, out, os, rows, &g_seg_buf[0][0][0][0][0], g_seg_cnt); \
}
SGA(x_woas4,  1, 4, 2, 1, 1)
SGA(x_woas8,  2, 4, 2, 1, 0)
SGA(x_woas8w, 2, 3, 1, 2, 2)

// o_proj: 160 blocks x 256 threads (WPB=8, BPC=40 exact, 0 dead warps), dynamic SMEM 32,896 B (4/8) / 65,792 B (4w/8w)
#define SGO(NAME, CH, DEEP, PRE, HV, ORD) \
extern "C" __global__ __launch_bounds__(256, 1) void NAME( \
    const uint16_t* x, unsigned long long xs, const uint8_t* W, const uint8_t* S, \
    uint16_t* out, unsigned long long os, int rows) { \
    sg::run<false, 8192, 320, 16, CH, 8, 40, DEEP, PRE, HV, ORD>( \
        (const uint8_t*)x, 0, xs * 2, nullptr, nullptr, W, S, out, os, rows, \
        &g_seg_buf[0][0][0][0][0], g_seg_cnt); \
}
SGO(x_os4,  1, 5, 2, 1, 1)
SGO(x_os8,  2, 5, 2, 1, 0)
SGO(x_os4w, 1, 5, 2, 2, 0)
SGO(x_os8w, 2, 5, 2, 2, 2)

// x_l2pf: 1 warp per block (32 threads), <=180 blocks, 2 KiB static SMEM (pad[512])
// Defaults from g12-8 l2pf.cu: P1 no-miss = governed (th=2048 clk), P1 miss = ungoverned,
// P1 N=2, P2/head N=4. Clean standalone build without g_knob dependency.
extern "C" __global__ __launch_bounds__(32) void x_l2pf(
    const char* p0, unsigned k0, const char* p1, unsigned k1,
    const char* p2, unsigned k2, const char* p3, unsigned k3,
    const char* p4, unsigned k4, const char* p5, unsigned k5,
    const char* p6, unsigned k6, const char* p7, unsigned k7,
    const int* wait_slot, const int* active, const int* src_slot, int what
) {
    using namespace l2pf;
    __shared__ unsigned pad[512];
    const int bit = what & 127;
    const int layer = what >> 8;
    const int me = 2 * layer + (bit == 1 ? 0 : 1);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (me == 0) *(volatile int*)&g_l2pf_pos = 0;
        else atomicMax(&g_l2pf_pos, me);
    }
    unsigned th = 0;
    if (bit == 0) {
        const int U = *active;
        bool miss = false;
        for (int u = threadIdx.x; u < U && u < 64; u += 32) {
            if (wait_slot[u] >= 0 || src_slot[u] < 0) miss = true;
        }
        miss = __any_sync(0xffffffffu, miss);
        if (!miss) th = 2048u;  // L2PF_DEF_A=3, L2PF_DEF_T=4 -> 2048 clocks governor on no-miss layers
    }
    const int lim = (bit == 2) ? (1 << 30) : me;
    const unsigned a = (bit == 0)
        ? body<2>(p0, k0, p1, k1, p2, k2, p3, k3, p4, k4, p5, k5, p6, k6, p7, k7, lim, th)
        : body<4>(p0, k0, p1, k1, p2, k2, p3, k3, p4, k4, p5, k5, p6, k6, p7, k7, lim, th);
    if (a == 0x12345679u) {
        pad[(a >> 3) % 512] = a;
        __syncthreads();
        g_l2pf_sink = pad[bit];
    }
}
