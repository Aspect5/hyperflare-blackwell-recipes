// x_gemm_q: MXFP8 matrix 32768 x 1280 (E4M3, one E8 scale per 32 weights along k) times up to 8 MXFP8 rows of 1280 -> bf16, with the rotation of outputs 448..511 of every head of 512. For weights that are already in L2.
// Same arithmetic as the package's DenseGemmKernel (module 1364): per output one chain of 40 scaled mma m16n8k32 in rising k from zero, one rounding to bf16, then the rotation on the rounded values with the same two roundings.
// Here the weights are operand A and the activations operand B (the package has them the other way round); bench/t12.cpp compares the bits.
// Different: all 2048 groups of 16 outputs run at once, 11 warps per block and one block per SM (187 blocks), so every SM has the same work; the package hands 256 tile rows to 188 SMs, 68 of them get two.
#include <cstdint>
#ifdef GQ_TL
extern "C" { __device__ long long* g_tl; }
#define TL_DECL const long long tl_g0 = tl_gt(), tl_c0 = clock64(); long long tl_c1 = 0, tl_c2 = 0;
#define TL_MARK(v) v = clock64();
#define TL_END(id) { const long long c3 = clock64(), g1 = tl_gt(); if (!(threadIdx.x & 31)) { long long* p = g_tl + (long long)(id) * 8; p[0] = tl_g0; p[1] = g1; p[2] = tl_c1 - tl_c0; p[3] = tl_c2 - tl_c0; p[4] = c3 - tl_c0; int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); p[5] = sm; } }
static __device__ __forceinline__ long long tl_gt() { long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
#else
#define TL_DECL
#define TL_MARK(v)
#define TL_END(id)
#endif
#ifndef DEP_WAIT
#define DEP_WAIT asm volatile("griddepcontrol.wait;" ::: "memory");
#define DEP_GO asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
namespace gq {
typedef unsigned long long u64;
constexpr int K = 1280, M = 32768, KT = K / 128, RS = 144;   // row stride in shared memory 144 instead of 128 bytes, activations 1296 instead of 1280: the 8 rows of one ldmatrix then lie in 8 different bank groups
struct W8 { uint32_t v[8]; };
static __device__ __forceinline__ void ld256(W8& r, const uint8_t* p) { asm volatile("ld.global.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];" : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) : "l"(p)); }
static __device__ __forceinline__ void ldx(W8& r, const uint8_t* p) { asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];" : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) : "l"(p)); }
static __device__ __forceinline__ uint32_t ld32(const uint8_t* p) { uint32_t r; asm volatile("ld.global.b32 %0,[%1];" : "=r"(r) : "l"(p)); return r; }
static __device__ __forceinline__ void st128(uint32_t a, const uint32_t* v) { asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};" :: "r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])); }
static __device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
static __device__ __forceinline__ void ldm2(uint32_t (&r)[2], uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a)); }
template <int I> static __device__ __forceinline__ void qmma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,0},%11,{%12,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(I)); }
static __device__ __forceinline__ uint16_t to_bf(float f) { uint16_t r; asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(f)); return r; }
static __device__ __forceinline__ float from_bf(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
static __device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.rn.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float fma3(float a, float b, float c) { float r; asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void run(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) {
    __shared__ __align__(128) uint8_t sw[WPB][2][16 * RS]; __shared__ __align__(128) uint8_t sx[8][K + 16];
    TL_DECL
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, r = blockIdx.x * WPB + w; const bool live = r < M / 16;
    const int row = r * 16 + g; const uint8_t* wp = W + (u64)row * K + q * 32; const uint8_t* wq = wp + (u64)8 * K;
    const int srow = r * 16 + (q & 1 ? g + 8 : g); const uint8_t* sp = S + (u64)((srow >> 7) * KT) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;
    W8 a[DEEP], b[DEEP]; uint32_t sa[DEEP], sb[KT];
    if (live) {      // weights depend on nothing: PRE stages before the wait for the kernels before this one
#pragma unroll
        for (int s = 0; s < PRE; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
    DEP_WAIT
    // every load of the start is issued before anything waits: activations in pieces of 32 bytes, their scales, the first DEEP stages of weights. Rows that do not exist keep whatever shared memory holds, their results are thrown away
    constexpr int NX = (8 * (K / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) ldx(xv[j], x + i * 32); }
    if (live) { const int col = g < rows ? g : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) sb[s] = ld32(xs + s * 512 + col * 16);
#pragma unroll
        for (int s = PRE; s < DEEP; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[0][0]) + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    __syncthreads();
    TL_MARK(tl_c1)
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (K + 16) + 16 * (mt & 1); float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < KT; s++) { const int d = s % DEEP; const uint32_t bs = buf + (s & 1) * (16 * RS), o = bs + g * RS + q * 32; const uint32_t za = sa[d], zb = sb[s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4); st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < KT) { ld256(a[d], wp + (s + DEEP) * 128); ld256(b[d], wq + (s + DEEP) * 128); sa[d] = ld32(sp + (s + DEEP) * 512); }
        uint32_t f[4], e[2];
        ldm4(f, bs + aoff); ldm2(e, boff + s * 128); qmma<0>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); qmma<1>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); qmma<2>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); qmma<3>(c, f, e, za, zb); }
    uint16_t h[4];
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = to_bf(c[i]);
    if ((r & 31) >= 28) {        // outputs 448..511 of a head: pairs (even, odd) of neighbouring outputs, table per row: 32 factors, then 32 more
#pragma unroll
        for (int i = 0; i < 4; i++) { const int m = row + (i >> 1) * 8, col = 2 * q + (i & 1), p = (m & 63) >> 1; const float v = from_bf(h[i]), u = __shfl_xor_sync(0xffffffffu, v, 4); if (col >= rows) continue;
            const float t0 = rot[col * 64 + p], t1 = rot[col * 64 + 32 + p]; h[i] = to_bf((m & 1) ? fma3(t1, u, mul(t0, v)) : fma3(t0, v, -mul(t1, u))); }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) { const int col = 2 * q + (i & 1); if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = h[i]; }
    DEP_GO
    TL_END(r)
}
// x_gemm_a: MXFP8 matrix 1792 x 5120 times up to 8 MXFP8 rows of 5120, k cut into 5 slices of 1024 with one float32 result each (the next kernel adds the slices and rounds), as the package's node "5120 > 1792" (module 928, grid 1 x 5 x 28).
// 560 warps (slice x 16 outputs), WPB per block; a block holds the activations of the at most two slices its warps belong to.
template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void run_a(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, u64 os2, int rows) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    __shared__ __align__(128) uint8_t sw[WPB][2][16 * RS]; __shared__ __align__(128) uint8_t sx[2][8][KL + 16];
    TL_DECL
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, u = blockIdx.x * WPB + w, sl0 = (blockIdx.x * WPB) / R16, slice = u / R16, r = u % R16; const bool live = u < NS * R16;
    const int row = r * 16 + g; const uint8_t* wp = W + (u64)row * KA + slice * KL + q * 32; const uint8_t* wq = wp + (u64)8 * KA;
    const int srow = r * 16 + (q & 1 ? g + 8 : g); const uint8_t* sp = S + (u64)((srow >> 7) * (KA / 128) + slice * ST) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;
    W8 a[DEEP], b[DEEP]; uint32_t sa[DEEP], sb[ST];
    const int ns = (blockIdx.x * WPB + WPB - 1) / R16 > sl0 && sl0 + 1 < NS ? 2 : 1; 
    if (live) {      // weights depend on nothing: PRE stages before the wait for the kernels before this one
#pragma unroll
        for (int s = 0; s < PRE; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
    DEP_WAIT
    // every load of the start is issued before anything waits (see run)
    const float al = *(const volatile float*)alpha;      // the package multiplies every result by this scalar
    constexpr int NX = (2 * 8 * (KL / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nr = rows * (KL / 32), nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; ldx(xv[j], x + (u64)(e / (KL / 32)) * KA + (sl0 + z) * KL + (e % (KL / 32)) * 32); } }
    if (live) { const int col = g < rows ? g : 0;
#pragma unroll
        for (int s = 0; s < ST; s++) sb[s] = ld32(xs + (slice * ST + s) * 512 + col * 16);
#pragma unroll
        for (int s = PRE; s < DEEP; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]) + (e / (KL / 32)) * (KL + 16) + (e % (KL / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    __syncthreads();
    TL_MARK(tl_c1)
    if (!live) { DEP_GO return; }
    const int z = slice - sl0; const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (KL + 16) + 16 * (mt & 1); float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < ST; s++) { const int d = s % DEEP; const uint32_t bs = buf + (s & 1) * (16 * RS), o = bs + g * RS + q * 32; const uint32_t za = sa[d], zb = sb[s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4); st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#ifdef GQ_TL
        if (s == 0) TL_MARK(tl_c2)
#endif
        if (s + DEEP < ST) { ld256(a[d], wp + (s + DEEP) * 128); ld256(b[d], wq + (s + DEEP) * 128); sa[d] = ld32(sp + (s + DEEP) * 512); }
        uint32_t f[4], e[2];
        ldm4(f, bs + aoff); ldm2(e, boff + s * 128); qmma<0>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); qmma<1>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); qmma<2>(c, f, e, za, zb);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); qmma<3>(c, f, e, za, zb); }
#pragma unroll
    for (int i = 0; i < 4; i++) { const int col = 2 * q + (i & 1); if (col < rows) out[(u64)slice * os2 + (u64)col * MA + row + (i >> 1) * 8] = mul(al, c[i]); }
    DEP_GO
    TL_END(u)
}
}
#define GQ(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) { gq::run<WPB, DEEP, PRE>(x, xs, W, S, rot, out, rows); }
#define GA(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, unsigned long long os2, int rows) { gq::run_a<WPB, DEEP, PRE>(x, xs, W, S, alpha, out, os2, rows); }
GQ(x_gemm_q, 11, 3, 1)
GA(x_gemm_a, 3, 4, 2)
#ifdef GQ_ALL      // other shapes, only for the bench
GQ(x_gemm_q2, 11, 2, 1)
GQ(x_gemm_q8, 8, 3, 1)
GA(x_gemm_a2, 3, 4, 1)
GA(x_gemm_a7, 7, 4, 1)
#endif
