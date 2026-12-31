// x_woas*, x_os*: W_oa (8 groups of 1024 x 4096) and o_proj (5120 x 8192), MXFP8 (E4M3, one E8 scale per 32 weights along k, scales in 128 x 128 tiles of 512 bytes) times up to 8 or 16 bf16 rows, for weights that already lie in the L2 cache.
// Same arithmetic in the same order as the package's GroupedWoaTCGemvKernel and MXFP8MultiRowTCGemvKernel: every row of 16 outputs is cut along k into 8 segments (256 threads per block there) or 4 (128 threads), each segment is one chain of mma m16n8k16 (bf16, float32 sum) in rising k,
// then up to 8 rows ((s0+s4)+(s1+s5))+(s2+s6))+(s3+s7) or with 4 segments (s0+s2)+(s1+s3), with more than 8 rows s0+s1+s2+... from the left (8 or 4 segments); one rounding to bf16. w16/tn.cpp compares the bits.
// Different: the work is split along k, not along the outputs. A block takes one quarter of k (segments i and i + 4, or 2i and 2i + 1, or segment i of 4) for many outputs, so an SM reads 1/4 of the inputs instead of all of them (package: with 12 rows 50 MB of inputs for 34 MB of weights).
// The sums of the quarters go through global memory (g_seg_*, float32): every warp writes its own and adds 1 to the counter of its 16 outputs; the one that comes last (counter was 3) reads all of them, adds in the fixed order, writes the outputs and sets the counter to 0 again. Nobody waits for another block.
// Needs gemm_q.cu before it (namespace gq).
#pragma once
extern "C" { __device__ __align__(256) float g_seg_a[7][512][2][32][4]; __device__ __align__(256) float g_seg_o[7][320][2][32][4]; __device__ __align__(256) float g_seg_s[7][288][2][32][4]; __device__ __align__(256) uint32_t g_seg_cs[288]; __device__ __align__(256) uint32_t g_seg_ca[512]; __device__ __align__(256) uint32_t g_seg_co[320]; }
namespace sg {
using gq::W8; using gq::ld256; using gq::ldx; using gq::st128; using gq::to_bf; using gq::mul; using gq::fma3; typedef unsigned long long u64;
static __device__ __forceinline__ uint32_t ld8(const uint8_t* p) { uint32_t r; asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(p)); return r; }
static __device__ __forceinline__ uint32_t up_lo(uint32_t w, uint16_t s) { uint32_t r; asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)w), "h"(s)); return r; }
static __device__ __forceinline__ uint32_t up_hi(uint32_t w, uint16_t s) { uint32_t r; asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(r) : "h"((uint16_t)(w >> 16)), "h"(s)); return r; }
static __device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
static __device__ __forceinline__ uint32_t to_bf2(float hi, float lo) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
static __device__ __forceinline__ uint32_t unrot(uint32_t v, float co, float si) { const float ev = __uint_as_float(v << 16), od = __uint_as_float(v & 0xffff0000u); return to_bf2(fma3(si, -ev, mul(co, od)), fma3(si, od, mul(co, ev))); }
static __device__ __forceinline__ void put4(float* p, const float (&c)[4]) { asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};" :: "l"(p), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]) : "memory"); }
static __device__ __forceinline__ void get4(float (&c)[4], const float* p) { asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3},[%4];" : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : "l"(p) : "memory"); }
// K inputs, NR rows of 16 outputs, ST stages of 128 inputs per warp in CH chains (2: segments i and i + 4 of 8, with ORD 2 segments 2i and 2i + 1; 1: segment i of 4), WPB warps per block; BPC blocks per quarter (0: units run on over block borders, then a block may touch two combinations of quarter and group),
// DEEP stages of weights in flight, PRE of them before griddepcontrol.wait, HV halves of 8 rows; ROT: groups of 64 rows of outputs with own inputs (x + group * gs), inverse rotation on inputs 448..511 of every 512
template <bool ROT, int K, int NR, int ST, int CH, int WPB, int BPC, int DEEP, int PRE, int HV, int ORD = 0>
static __device__ __forceinline__ void run(const uint8_t* x, u64 gs, u64 rs, const long long* pos, const float* rot, const uint8_t* Wm, const uint8_t* Sc, uint16_t* out, u64 os, int rows, float* part, uint32_t* cnt) {
    constexpr int SC = ST / CH, QS = ORD == 2 ? ST : SC, L = ST * 128, PR = L / 16, T = WPB * 32, MR = 8 * HV, NZ = BPC ? 1 : 2, NX = (NZ * MR * PR + T - 1) / T, RSX = L * 2 + 16; static_assert(T % 32 == 0 && PRE <= DEEP && DEEP <= ST, "");
    __shared__ __align__(128) uint8_t sx[NZ][MR][RSX];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, q = lane & 3, g = lane >> 2, b = blockIdx.x; int cls, rho, cm0, z = 0, ns = 1; bool live;
    if constexpr (BPC > 0) { cls = b / BPC; rho = (b % BPC) * WPB + w; cm0 = cls; live = cls < 4 && rho < NR; }
    else { const int u = b * WPB + w; cls = u / NR; rho = u % NR; live = u < 4 * NR; cm0 = (b * WPB) >> 6; int e = b * WPB + WPB - 1; if (e >= 4 * NR) e = 4 * NR - 1; ns = (e >> 6) - cm0 + 1; z = (u >> 6) - cm0; }
    const int row = rho * 16 + g; const uint8_t* wp = Wm + (u64)row * K + cls * QS * 128 + q * 32; const uint8_t* wq = wp + (u64)8 * K;
    auto scp = [&](int r) { return Sc + ((u64)((r >> 7) * (K / 128) + cls * QS) * 512 + ((r & 31) * 16 + ((r >> 5) & 3) * 4 + q)); }; const uint8_t* sp = scp(row); const uint8_t* sq = scp(row + 8);
    auto km = [](int s) { return ORD == 2 ? s : (s / SC) * 4 * SC + s % SC; };      // stage of the unit -> stage of the row, without the quarter's own offset
    W8 a[DEEP], c1[DEEP]; uint32_t s0[DEEP], s1[DEEP];
    auto load = [&](int s) { const int d = s % DEEP, k = km(s); ld256(a[d], wp + k * 128); ld256(c1[d], wq + k * 128); s0[d] = ld8(sp + k * 512); s1[d] = ld8(sq + k * 512); };
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) load(s);
    }
    DEP_WAIT
    // inputs in pieces of 32 bytes = 16 values: combination, row, piece; stored in the order of the stages
    W8 xv[NX]; const int nr = rows * PR, nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * T; if (i < nx) { const int zz = NZ > 1 && i >= nr, e = zz ? i - nr : i, c = e / PR, p = e % PR, s = p >> 3, cc = BPC ? cm0 : (cm0 + zz) >> 3, gg = ROT ? (cm0 + zz) & 7 : 0; ldx(xv[j], x + (u64)gg * gs + (u64)c * rs + ((cc * QS + km(s)) * 128 + (p & 7) * 16) * 2); } }
    if (live) {
#pragma unroll
        for (int s = PRE; s < DEEP; s++) load(s);
    }
    if constexpr (ROT) if ((t & 31) >= 28) {      // T is a multiple of 32: a thread's pieces all lie at the same place of a segment of 512
        auto tab = [&](int i) { const int e = i >= nr ? i - nr : i; return (const uint8_t*)(rot + pos[e / PR] * 64 + ((e & 31) - 28) * 8); };
        uint32_t zz = 0, tc[2 * NX];      // one word of each table piece first (brings all of them into L1 in one round trip), then piece by piece
#pragma unroll
        for (int j = 0; j < NX; j++) { const int i = t + j * T; tc[2 * j] = tc[2 * j + 1] = 0; if (i < nx) { const uint32_t* rp = (const uint32_t*)tab(i); tc[2 * j] = rp[0]; tc[2 * j + 1] = rp[32]; } }
#pragma unroll
        for (int j = 0; j < 2 * NX; j++) zz |= tc[j];
#pragma unroll
        for (int j = 0; j < NX; j++) { const int i = t + j * T; if (i < nx) { W8 co, si; const uint8_t* rp = tab(i) + (zz == 0xffffffffu ? 4 : 0); ldx(co, rp); ldx(si, rp + 128);
#pragma unroll
            for (int e = 0; e < 8; e++) xv[j].v[e] = unrot(xv[j].v[e], __uint_as_float(co.v[e]), __uint_as_float(si.v[e])); } }
    }
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(&sx[0][0][0]);
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * T; if (i < nx) { const int zz = NZ > 1 && i >= nr, e = zz ? i - nr : i; const uint32_t o = sb + (zz * MR + e / PR) * RSX + (e % PR) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    __syncthreads();
    if (!live) { DEP_GO return; }
    float c[HV][4], c0[HV][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) c[h][i] = 0.f;
    const uint8_t* xp[HV];
#pragma unroll
    for (int h = 0; h < HV; h++) { const int col = g + 8 * h < rows ? g + 8 * h : rows - 1; xp[h] = &sx[z][col][q * 64]; }
#pragma unroll
    for (int s = 0; s < ST; s++) { const int d = s % DEEP; const uint16_t e0 = (uint16_t)(s0[d] * 0x101u), e1 = (uint16_t)(s1[d] * 0x101u);
        if (CH == 2 && s == SC) {
#pragma unroll
            for (int h = 0; h < HV; h++)
#pragma unroll
                for (int i = 0; i < 4; i++) { c0[h][i] = c[h][i]; c[h][i] = 0.f; } }
        const W8 A = a[d], B = c1[d]; if (s + DEEP < ST) load(s + DEEP);
#pragma unroll
        for (int j = 0; j < 8; j += 2) { const uint32_t a0 = up_lo(A.v[j], e0), a1 = up_lo(B.v[j], e1), a2 = up_hi(A.v[j], e0), a3 = up_hi(B.v[j], e1), b0 = up_lo(A.v[j + 1], e0), b1 = up_lo(B.v[j + 1], e1), b2 = up_hi(A.v[j + 1], e0), b3 = up_hi(B.v[j + 1], e1);
#pragma unroll
            for (int h = 0; h < HV; h++) { const uint4 v = *(const uint4*)(xp[h] + s * 256 + j * 8); mma(c[h], a0, a1, a2, a3, v.x, v.y); mma(c[h], b0, b1, b2, b3, v.z, v.w); } } }
    if (CH == 2 && (ORD != 2 || cls == 0)) {
#pragma unroll
        for (int h = 0; h < HV; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[h][i] = c0[h][i] + c[h][i];
    }
    auto pp = [&](int cl, int h) { return part + ((((u64)cl * NR + rho) * 2 + h) * 32 + lane) * 4; };
    constexpr int SL = ORD == 2 ? 7 : 4;      // sums per output: A0..A3, s0..s3, or s0 + s1, s2, ..., s7
#pragma unroll
    for (int h = 0; h < HV; h++) { if (ORD != 2) put4(pp(cls, h), c[h]); else if (cls == 0) put4(pp(0, h), c[h]); else { put4(pp(2 * cls - 1, h), c0[h]); put4(pp(2 * cls, h), c[h]); } }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); uint32_t n = 0; if (lane == 0) { asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;" : "=r"(n) : "l"(cnt + rho) : "memory"); if (n == 3u) asm volatile("st.relaxed.gpu.global.u32 [%0],0;" :: "l"(cnt + rho) : "memory"); }
    n = __shfl_sync(0xffffffffu, n, 0); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); if (n != 3u) { DEP_GO return; }      // the barrier orders the reads of all lanes behind the atom of lane 0
    float p[HV][SL][4];
#pragma unroll
    for (int h = 0; h < HV; h++)
#pragma unroll
        for (int k = 0; k < SL; k++) get4(p[h][k], pp(k, h));
#pragma unroll
    for (int h = 0; h < HV; h++) { float r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { if (ORD == 2) { r[i] = p[h][0][i];
#pragma unroll
                for (int k = 1; k < SL; k++) r[i] += p[h][k][i]; }
            else r[i] = ORD == 1 ? (p[h][0][i] + p[h][2][i]) + (p[h][1][i] + p[h][3][i]) : ((p[h][0][i] + p[h][1][i]) + p[h][2][i]) + p[h][3][i]; }
        const int c2 = 8 * h + 2 * q;
        if (c2 < rows) { out[(u64)c2 * os + row] = to_bf(r[0]); out[(u64)c2 * os + row + 8] = to_bf(r[2]); }
        if (c2 + 1 < rows) { out[(u64)(c2 + 1) * os + row] = to_bf(r[1]); out[(u64)(c2 + 1) * os + row + 8] = to_bf(r[3]); } }
    DEP_GO
}
}
// W_oa: 187 blocks of 11 warps; 8 segments (x_woas8, x_woas8w) or 4 (x_woas4); w: 9 to 16 rows
#define SGA(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint8_t* x, unsigned long long gs, unsigned long long rs, const long long* pos, const float* rot, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) { \
    sg::run<true, 4096, 512, 8, CH, 11, 0, DEEP, PRE, HV, ORD>(x, gs, rs, pos, rot, W, S, out, os, rows, &g_seg_a[0][0][0][0][0], g_seg_ca); }
SGA(x_woas4, 1, 4, 2, 1, 1)
SGA(x_woas8, 2, 4, 2, 1, 0)
SGA(x_woas8w, 2, 3, 1, 2, 2)
// o_proj: 184 blocks of 7 warps, 46 per quarter; x: rows of 8192 bf16, xs elements apart
#define SGO(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint16_t* x, unsigned long long xs, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) { \
    sg::run<false, 8192, 320, 16, CH, 7, 46, DEEP, PRE, HV, ORD>((const uint8_t*)x, 0, xs * 2, nullptr, nullptr, W, S, out, os, rows, &g_seg_o[0][0][0][0][0], g_seg_co); }
SGO(x_os4, 1, 5, 2, 1, 1)
SGO(x_os8, 2, 5, 2, 1, 0)
SGO(x_os4w, 1, 5, 2, 2, 0)
SGO(x_os8w, 2, 5, 2, 2, 2)
// shared expert 5120 > 4608: 168 blocks of 7 warps, every quarter of k has its own 42 blocks; segments of 640
#define SGE(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint16_t* x, unsigned long long xs, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) { \
    sg::run<false, 5120, 288, 10, CH, 7, 42, DEEP, PRE, HV, ORD>((const uint8_t*)x, 0, xs * 2, nullptr, nullptr, W, S, out, os, rows, &g_seg_s[0][0][0][0][0], g_seg_cs); }
SGE(x_ss8, 2, 5, 2, 1, 0)
SGE(x_ss8w, 2, 5, 2, 2, 2)
