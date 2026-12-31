// Hyper-connections in two launches per site instead of add + partial + finalize + quantizer (site A, before the attention) or partial + finalize (site B, before the router).
//   x_hca / x_hcb   on the main path: mix the four residual streams with the last site's coefficients, add the block's output, collapse them with the last site's weights, normalise
//                   (and quantise at site A). A row is one cluster of blocks. Everything the last site wrote is read before the wait.
//   x_hcc           beside the main path: this site's coefficients (projection, sigmoid, Sinkhorn). Read only by the next site and by the route guess.
// Same numbers bit for bit as modules 1386, 631, 77 and 1340 of the package; every rounding is spelled out because this file is compiled with fast math.
#include <cooperative_groups.h>
namespace tiered_moe {

static __device__ __forceinline__ float hc_fm(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
static __device__ __forceinline__ float hc_ml(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float hc_ad(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float hc_sb(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float hc_mx(float a, float b) { float r; asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float hc_ab(float a) { float r; asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_dv(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
static __device__ __forceinline__ float hc_rq(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_ex(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_ez(float a) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_rc(float a) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_rr(float a) { float r; asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
static __device__ __forceinline__ uint32_t hc_pk(float hi, float lo) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
static __device__ __forceinline__ uint32_t hc_a2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
static __device__ __forceinline__ uint32_t hc_e4(float hi, float lo) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
static __device__ __forceinline__ uint32_t hc_tf(float a) { uint32_t r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(a)); return r; }
static __device__ __forceinline__ float hc_lo(uint32_t v) { return __uint_as_float(v << 16); }
static __device__ __forceinline__ float hc_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
template <int D> static __device__ __forceinline__ float hc_bf(float a) { return __shfl_xor_sync(0xffffffffu, a, D); }      // not inline assembly: the compiler would move that into a branch

#ifdef HC_EV
extern "C" { __device__ __align__(256) uint64_t g_spe[512][40][32]; __device__ int32_t g_hcs; }      // the hook's dump takes this name; [step][layer][time]
static __device__ __forceinline__ uint64_t* hc_ev(int layer) { return g_spe[(g_evn - 1u) % 512u][layer < 0 ? 0 : layer > 39 ? 39 : layer]; }
static __device__ __forceinline__ void hc_t0(int layer, int k) { if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0 && g_knob[14] != 0.0f) hc_ev(layer)[k] = ev_now(); }
static __device__ __forceinline__ void hc_t1(int layer, int k) { if (threadIdx.x == 0 && g_knob[14] != 0.0f) atomicMax(reinterpret_cast<unsigned long long*>(hc_ev(layer) + k), static_cast<unsigned long long>(ev_now())); }
extern "C" __global__ __launch_bounds__(32) void x_probe(int k) {      // when was the node before this one done? 2 KB of shared memory: then the SM keeps the large split
    __shared__ uint32_t pad[512]; if (threadIdx.x == 0 && g_knob[14] != 0.0f) hc_ev(g_evl + 1)[k] = ev_now();
    if (k == 12345) { pad[threadIdx.x] = k; __syncthreads(); g_hcs = pad[31 - threadIdx.x]; }
}
#define HCE(...) __VA_ARGS__
#else
#define HCE(...)
#endif
#ifdef HC_PROF
extern "C" { __device__ long long g_prof[160][12]; }
#define HCP(k) { __asm__ volatile("" ::: "memory"); if (threadIdx.x == 0) pcs[k] = clock(); }
#define HCPEND { if (threadIdx.x == 0) { const int b = HCLAST ? 159 : blockIdx.x; g_prof[b][0]++; for (int z = 1; z < 12; z++) if (pcs[z]) g_prof[b][z] += static_cast<unsigned>(pcs[z] - pc0); } }
#else
#define HCP(k)
#define HCPEND
#endif
struct Hc4 { uint32_t v[4]; };
struct Hf4 { float v[4]; };
static __device__ __forceinline__ Hc4 hc_ld(const void* p) { const uint4 x = *static_cast<const uint4*>(p); return {{x.x, x.y, x.z, x.w}}; }
static __device__ __forceinline__ Hf4 hc_lf(const float* p) { const float4 x = *reinterpret_cast<const float4*>(p); return {{x.x, x.y, x.z, x.w}}; }
static __device__ __forceinline__ void hc_st(void* p, const Hc4& x) { *static_cast<uint4*>(p) = make_uint4(x.v[0], x.v[1], x.v[2], x.v[3]); }

#ifndef HC_CL
#define HC_CL 5                                                   // blocks per row (a cluster, they exchange their sums through each other's shared memory); 1, 2, 4, 5 or 8
#endif
#ifndef HC_COL
#define HC_COL 4                                                  // columns per thread, 4 or 8
#endif
#ifndef HC_KBA
#define HC_KBA 2                                                  // KB of shared memory per block of x_hca, x_hcb
#endif
constexpr int kHcS = 160 / HC_CL, kHcQ = 32 / HC_COL, kHcT = kHcS * kHcQ, kHcW = HC_COL / 2;      // splits of 32 columns per block, lanes per split, threads, words per thread
struct alignas(4 * kHcW) HcW { uint32_t v[kHcW]; };
static __device__ __forceinline__ HcW hc_lw(const uint16_t* p) {
    HcW r; if constexpr (kHcW == 4) *reinterpret_cast<uint4*>(&r) = *reinterpret_cast<const uint4*>(p); else *reinterpret_cast<uint2*>(&r) = *reinterpret_cast<const uint2*>(p); return r;
}
static __device__ __forceinline__ void hc_sw(uint16_t* p, const HcW& x) {
    if constexpr (kHcW == 4) *reinterpret_cast<uint4*>(p) = make_uint4(x.v[0], x.v[1], x.v[2], x.v[3]); else *reinterpret_cast<uint2*>(p) = make_uint2(x.v[0], x.v[1]);
}
template <typename F> static __device__ __forceinline__ float hc_split(float s, F f) { s = f(s, hc_bf<1>(s)); s = f(s, hc_bf<2>(s)); if constexpr (kHcQ == 8) s = f(s, hc_bf<4>(s)); return s; }

template <bool kA> static __device__ __forceinline__ void hc_main(const uint16_t* a, const uint16_t* b, const uint16_t* res, const float* post, const float* comb, const float* inc, uint16_t* out,
                                                                  const uint16_t* norm, uint16_t* y, uint8_t* fp8, uint32_t* s2) {
#ifdef HC_PROF
    const clock_t pc0 = clock(); clock_t pcs[12] = {};
#endif
    static __shared__ float ss[HC_KBA * 256];      // split sums of the row (the first 160); its size decides how the driver splits the SM's memory while this kernel is on it
    const int row = blockIdx.x / HC_CL, part = blockIdx.x % HC_CL, t = threadIdx.x, l = t & 31, rows = gridDim.x / HC_CL, col = part * kHcS * 32 + t * HC_COL;
    const uint16_t* rp = res + static_cast<size_t>(row) * 20480 + col; HcW r[4]; Hf4 c[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { r[i] = hc_lw(rp + i * 5120); c[i] = hc_lf(comb + row * 16 + i * 4); }
    const Hf4 p = hc_lf(post + row * 4), in = hc_lf(inc + row * 4); const HcW w = hc_lw(norm + col);
    HCE(hc_t0(g_evl + 1, kA ? 0 : 3); if (blockIdx.x == 0 && t == 0) g_hcs = kA ? 0 : 1;)
    cudaGridDependencySynchronize();
    HCE(hc_t0(g_evl + 1, kA ? 1 : 4);)
    HCP(1)
#ifndef HC_LATE
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    HcW x = hc_lw(a + static_cast<size_t>(row) * 5120 + col);
    if constexpr (kA) {
        const HcW z = hc_lw(b + static_cast<size_t>(row) * 5120 + col);
#pragma unroll
        for (int h = 0; h < kHcW; h++) x.v[h] = hc_a2(x.v[h], z.v[h]);
    }
    HcW o[4], v; float e[HC_COL];
#pragma unroll
    for (int h = 0; h < kHcW; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float lo = hc_ml(hc_lo(r[0].v[h]), c[0].v[j]), hi = hc_ml(hc_hi(r[0].v[h]), c[0].v[j]);
            lo = hc_fm(hc_lo(x.v[h]), p.v[j], lo); hi = hc_fm(hc_hi(x.v[h]), p.v[j], hi);
#pragma unroll
            for (int i = 1; i < 4; i++) { lo = hc_fm(hc_lo(r[i].v[h]), c[i].v[j], lo); hi = hc_fm(hc_hi(r[i].v[h]), c[i].v[j], hi); }
            o[j].v[h] = hc_pk(hi, lo);
        }
        float lo = hc_ml(hc_lo(o[1].v[h]), in.v[1]), hi = hc_ml(hc_hi(o[1].v[h]), in.v[1]);
        lo = hc_fm(hc_lo(o[0].v[h]), in.v[0], lo); hi = hc_fm(hc_hi(o[0].v[h]), in.v[0], hi);
        lo = hc_fm(hc_lo(o[2].v[h]), in.v[2], lo); hi = hc_fm(hc_hi(o[2].v[h]), in.v[2], hi);
        lo = hc_fm(hc_lo(o[3].v[h]), in.v[3], lo); hi = hc_fm(hc_hi(o[3].v[h]), in.v[3], hi);
        v.v[h] = hc_pk(hi, lo);
        const float vl = hc_lo(v.v[h]), vh = hc_hi(v.v[h]); e[2 * h] = hc_ml(vl, vl); e[2 * h + 1] = hc_ml(vh, vh);
    }
    uint16_t* op = out + static_cast<size_t>(row) * 20480 + col;
#ifdef HC_OLDSYNC
#pragma unroll
    for (int j = 0; j < 4; j++) hc_sw(op + j * 5120, o[j]);
#endif
    HCP(2)
    float s = hc_ad(hc_ad(e[0], e[1]), hc_ad(e[2], e[3])); if constexpr (HC_COL == 8) s = hc_ad(s, hc_ad(hc_ad(e[4], e[5]), hc_ad(e[6], e[7])));
    s = hc_split(s, [](float x, float y) { return hc_ad(x, y); });
#if HC_CL == 1
    if (!(t % kHcQ)) ss[t / kHcQ] = s;
    __syncthreads();
#else
    // every block needs all 160 sums of its row; the lanes of a split share the stores to the blocks of the cluster
    { const int u = t % kHcQ; const auto cl = cooperative_groups::this_cluster();
      if (u < HC_CL) cl.map_shared_rank(ss, u)[part * kHcS + t / kHcQ] = s;
      HCP(3)
#ifdef HC_OLDSYNC
      cl.sync(); }
#else
      // the barrier's release waits for all earlier writes of the thread, so the large ones to global memory come after the arrival: nobody in the cluster reads them
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; j++) hc_sw(op + j * 5120, o[j]);
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
#endif
    HCP(4)
#endif
    // sixteen sums of ten splits in the package's order, one per lane, then its butterfly; every warp does it for itself, which saves a second barrier
    const int g = (l & 15) * 10; float q = hc_ad(0.0f, ss[g]);
#pragma unroll
    for (int i = 1; i < 10; i++) q = hc_ad(q, ss[g + i]);
    q = hc_ad(q, hc_bf<1>(q)); q = hc_ad(q, hc_bf<2>(q)); q = hc_ad(q, hc_bf<4>(q)); q = hc_ad(q, hc_bf<8>(q));
    const float inv = hc_rq(hc_ad(hc_dv(q, 5120.0f), 9.999999682655225389e-21f));
    HCP(5)
#pragma unroll
    for (int h = 0; h < kHcW; h++)
        v.v[h] = hc_pk(hc_ml(hc_ml(inv, hc_hi(v.v[h])), hc_hi(w.v[h])), hc_ml(hc_ml(inv, hc_lo(v.v[h])), hc_lo(w.v[h])));
    if (!kA || y) hc_sw(y + static_cast<size_t>(row) * 5120 + col, v);      // site A: only in the layers where a second kernel (index search, engram) reads the row unquantised
    if constexpr (kA) {
        float m = 0.0f; uint32_t f[kHcW];
#pragma unroll
        for (int h = 0; h < kHcW; h++) m = hc_mx(m, hc_mx(hc_ab(hc_lo(v.v[h])), hc_ab(hc_hi(v.v[h]))));
        m = hc_split(m, [](float x, float y) { return hc_mx(x, y); }); m = hc_mx(m, 9.9999997473787516356e-05f);
        uint32_t u = __float_as_uint(hc_ml(m, 0.0022321429569274187088f)); if (u & 0x7fffffu) u = (u + 0x800000u) & 0x7f800000u;
        const uint32_t k = (u >> 23) & 0xffu; const float sc = hc_ex(static_cast<float>(127 - static_cast<int>(k)));
#pragma unroll
        for (int h = 0; h < kHcW; h++) f[h] = hc_e4(hc_ml(sc, hc_hi(v.v[h])), hc_ml(sc, hc_lo(v.v[h])));
        uint8_t* fo = fp8 + static_cast<size_t>(row) * 5120 + col;
        if constexpr (kHcW == 4) *reinterpret_cast<uint2*>(fo) = make_uint2(f[0] | f[1] << 16, f[2] | f[3] << 16); else *reinterpret_cast<uint32_t*>(fo) = f[0] | f[1] << 16;
        constexpr int G = 4 * kHcQ; const int z = l / G * G;      // four splits share a scale word
        const uint32_t kw = k | __shfl_sync(0xffffffffu, k, z + kHcQ) << 8 | __shfl_sync(0xffffffffu, k, z + 2 * kHcQ) << 16 | __shfl_sync(0xffffffffu, k, z + 3 * kHcQ) << 24;
        constexpr uint32_t pad = 0x7f7f7f7fu; uint4* sp = reinterpret_cast<uint4*>(s2) + (part * kHcS / 4 + t / G) * 32;
        if (!(l % G)) sp[row] = make_uint4(kw, pad, pad, pad);
        for (int i = rows + row + rows * (l % G); i < 32; i += rows * G) sp[i] = make_uint4(pad, pad, pad, pad);
        static_assert(G >= 16);
    }
    HCP(6)
#ifdef HC_PROF
#define HCLAST false
    HCPEND
#undef HCLAST
#define HCLAST fin
#endif
    HCE(hc_t1(g_evl + 1, kA ? 2 : 5);)
#ifdef HC_LATE
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
#if HC_CL == 1
#define HC_ATTR __launch_bounds__(kHcT)
#else
#define HC_ATTR __launch_bounds__(kHcT) __cluster_dims__(HC_CL)
#endif
extern "C" __global__ HC_ATTR void x_hca(const uint16_t* a, const uint16_t* b, const uint16_t* res, const float* post, const float* comb, const float* inc, uint16_t* out,
                                         const uint16_t* norm, uint16_t* y, uint8_t* fp8, uint32_t* s2) { hc_main<true>(a, b, res, post, comb, inc, out, norm, y, fp8, s2); }
extern "C" __global__ HC_ATTR void x_hcb(const uint16_t* x, const uint16_t* res, const float* post, const float* comb, const float* inc, uint16_t* out,
                                         const uint16_t* norm, uint16_t* y) { hc_main<false>(x, nullptr, res, post, comb, inc, out, norm, y, nullptr, nullptr); }

// ---------------------------------------------------------------- coefficients
constexpr int kHcRows = 32;                                       // rows per graph at most
__device__ float g_hccw[kHcRows * 16 * 32];                       // [row][group of ten splits][square, 4 pre, 4 post, 16 comb]
__device__ __align__(256) uint32_t g_hccn;                        // blocks that have written theirs; the last one resets it

static __device__ __forceinline__ void hc_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 x 4 exchange inside a lane quad: afterwards lane i of the quad holds word i of lanes 0..3
static __device__ __forceinline__ void hc_tr(uint32_t (&m)[4], int l) {
    const bool o1 = l & 1, o2 = l & 2; uint32_t s, u;
    s = o1 ? m[0] : m[1]; u = o1 ? m[2] : m[3]; s = __shfl_xor_sync(0xffffffffu, s, 1); u = __shfl_xor_sync(0xffffffffu, u, 1);
    if (o1) { m[0] = s; m[2] = u; } else { m[1] = s; m[3] = u; }
    s = o2 ? m[0] : m[2]; u = o2 ? m[1] : m[3]; s = __shfl_xor_sync(0xffffffffu, s, 2); u = __shfl_xor_sync(0xffffffffu, u, 2);
    if (o2) { m[0] = s; m[1] = u; } else { m[2] = s; m[3] = u; }
}
// A cluster of five blocks takes one group of ten splits (32 columns of the four streams each), a warp triple one split. Everything that depends only on the weights is done before the wait.
// The ten sums of every value are added in the package's order in one block (value v in block v / 5), the sixteen groups by whichever block comes last.
extern "C" __global__ __launch_bounds__(192) __cluster_dims__(5) void x_hcc(const uint16_t* out, const float* fn, const float* scale, const float* bias, float* pre, float* post, float* comb, int rows) {
    static __shared__ __align__(16) float loc[5][160], part[5][160];      // sums of one split, [block they go to / come from][split of the block, row, value]; the last block keeps the sixteen weights of up to 32 rows in part afterwards
    static __shared__ uint32_t fin;
#ifdef HC_PROF
    const clock_t pc0 = clock(); clock_t pcs[12] = {};
#endif
    const int l = threadIdx.x & 31, W = threadIdx.x >> 5, tr = W / 3, n3 = W - 3 * tr, q = l & 3, rr = l >> 2, r0 = blockIdx.y * 16 + rr, rl = r0 + (q & 2 ? 8 : 0);
    const int group = blockIdx.x / 5, me = blockIdx.x % 5, sp = me * 2 + tr, col = (group * 10 + sp) * 32, n0 = n3 * 8 + q * 2; const bool live = rl < rows;
    const auto cl = cooperative_groups::this_cluster();
    HCE(const int site = g_hcs, hl = g_evl + 1; hc_t0(hl, 6 + 2 * site);)
    const float bi = l > 0 && l < 25 ? bias[l - 1] : 0.0f, sk = scale[l < 5 ? 0 : l < 9 ? 1 : 2];      // value l of a row: its gain and offset, for the end
    uint32_t f[8][4];
    {
        Hf4 B[8]; const float* fp = fn + static_cast<size_t>(n3 * 8 + rr) * 20480 + col + q * 4;
#pragma unroll
        for (int j = 0; j < 8; j++) B[j] = hc_lf(fp + (j >> 1) * 5120 + (j & 1) * 16);
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) f[j][i] = __float_as_uint(B[j].v[i]);
            hc_tr(f[j], l);
        }
    }
    HCP(1)
    cudaGridDependencySynchronize();
    HCP(2)
    Hc4 A[8]; const uint16_t* ap = out + static_cast<size_t>(rl) * 20480 + col + (q & 1) * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) { if (live) A[j] = hc_ld(ap + (j >> 1) * 5120 + (j & 1) * 16); else A[j] = {{0u, 0u, 0u, 0u}}; }
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f}, hi[4], lo[4], sm = 0.0f;
    if (n3 == 0) {                                                // squares of the four streams, 2 x 8 columns per lane
        float u[2];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float e[8];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const uint32_t v0 = A[c].v[h], v1 = A[c + 2].v[h], v2 = A[c + 4].v[h], v3 = A[c + 6].v[h];
                float x = hc_ml(hc_lo(v1), hc_lo(v1)), y = hc_ml(hc_hi(v1), hc_hi(v1)); x = hc_fm(hc_lo(v0), hc_lo(v0), x); y = hc_fm(hc_hi(v0), hc_hi(v0), y);
                x = hc_fm(hc_lo(v2), hc_lo(v2), x); y = hc_fm(hc_hi(v2), hc_hi(v2), y); e[2 * h] = hc_fm(hc_lo(v3), hc_lo(v3), x); e[2 * h + 1] = hc_fm(hc_hi(v3), hc_hi(v3), y);
            }
            float z = hc_ad(hc_ad(hc_ad(e[0], e[1]), hc_ad(e[2], e[3])), hc_ad(hc_ad(e[4], e[5]), hc_ad(e[6], e[7]))); u[c] = hc_ad(z, hc_bf<1>(z));
        }
        sm = hc_ad(u[0], u[1]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        // A[j] of the quad: rows r0 (lanes 0, 1) and r0 + 8 (lanes 2, 3), eight columns each for matrix steps 2j (lanes 0, 2) and 2j + 1 (lanes 1, 3)
        uint32_t m[4] = {(A[j].v[0] & 0xffffu) | A[j].v[2] << 16, A[j].v[0] >> 16 | (A[j].v[2] & 0xffff0000u), (A[j].v[1] & 0xffffu) | A[j].v[3] << 16, A[j].v[1] >> 16 | (A[j].v[3] & 0xffff0000u)};
        hc_tr(m, l);
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const uint32_t a[4] = {m[k] << 16, m[k + 2] << 16, m[k] & 0xffff0000u, m[k + 2] & 0xffff0000u};
            const float b0 = __uint_as_float(f[j][2 * k]), b1 = __uint_as_float(f[j][2 * k + 1]); const uint32_t h0 = hc_tf(b0), h1 = hc_tf(b1);
            const uint32_t l0 = hc_tf(hc_sb(b0, __uint_as_float(h0))), l1 = hc_tf(hc_sb(b1, __uint_as_float(h1)));
            if (!(j & 1) && !k) {
#pragma unroll
                for (int i = 0; i < 4; i++) hi[i] = lo[i] = 0.0f;
            }
            hc_mma(hi, a, h0, h1); hc_mma(lo, a, l0, l1);
        }
        if (j & 1) {
#pragma unroll
            for (int i = 0; i < 4; i++) tot[i] = hc_ad(tot[i], hc_ad(hi[i], lo[i]));
        }
    }
    HCP(3)
    const int nr = min(rows - static_cast<int>(blockIdx.y) * 16, 16), n4 = (2 * nr * 5 + 3) / 4;
    {   // every sum to the block that adds its value (value v in block v / 5): first into the own shared memory, then in pieces of 16 bytes to the others. Single words to other blocks take about 19 clocks each.
        auto put = [&](int v, int row, float x) { loc[v / 5][(tr * nr + row) * 5 + v % 5] = x; };
        if (rr < nr) { put(1 + n0, rr, tot[0]); put(2 + n0, rr, tot[1]); }
        if (rr + 8 < nr) { put(1 + n0, rr + 8, tot[2]); put(2 + n0, rr + 8, tot[3]); }
        if (n3 == 0 && live && !(q & 1)) put(0, rl - blockIdx.y * 16, sm);
        __syncthreads();
#pragma unroll 1
        for (int c = threadIdx.x; c < 5 * n4; c += 192) { const int o = c / n4, k = c % n4; *reinterpret_cast<float4*>(cl.map_shared_rank(&part[0][0], o) + me * 160 + k * 4) = *reinterpret_cast<const float4*>(&loc[o][k * 4]); }
    }
    cl.sync();
    HCP(4)
    if (threadIdx.x < 80) {
        const int row = threadIdx.x / 5, k = threadIdx.x % 5;
        if (row < nr) {
            float z = 0.0f;
#pragma unroll
            for (int s = 0; s < 10; s++) z = hc_ad(z, part[s >> 1][((s & 1) * nr + row) * 5 + k]);
            g_hccw[((blockIdx.y * 16 + row) * 16 + group) * 32 + me * 5 + k] = z;
        }
    }
    __syncthreads();
    HCP(5)
    if (threadIdx.x == 0) {      // release: everything above is visible before the count; acquire: what the other blocks wrote is visible to the block that counts last
        uint32_t k; asm volatile("fence.acq_rel.gpu;" ::: "memory"); asm volatile("atom.acquire.gpu.global.add.u32 %0, [%1], %2;" : "=r"(k) : "l"(&g_hccn), "r"(1u) : "memory");
        const bool last = k + 1u == gridDim.x * gridDim.y; if (last) g_hccn = 0u; fin = last;
    }
    __syncthreads();
    HCP(6)
    if (!fin) { HCPEND return; }
    // the last block: every value of a row in a lane of its own (rows W, W + 6, ...), then all sixteen weights of a row in one lane, so that the 40 normalisations need no exchange between lanes
    float* run = &part[0][0];
#pragma unroll 1
    for (int r = W; r < rows; r += 12) {
        float v[2] = {0.0f, 0.0f}, x[2][16]; const bool two = r + 6 < rows;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float* g = g_hccw + (r + 6 * h) * 512 + l;
#pragma unroll
            for (int i = 0; i < 16; i++) { x[h][i] = 0.0f; if (!h || two) asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(x[h][i]) : "l"(g + i * 32)); }
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (h && !two) break;
            const int rh = r + 6 * h;
#pragma unroll
            for (int i = 0; i < 16; i++) v[h] = hc_ad(v[h], x[h][i]);
            const float inv = hc_rq(hc_ad(hc_dv(__shfl_sync(0xffffffffu, v[h], 0), 20480.0f), 9.999999682655225389e-21f));
            const float w = hc_fm(hc_ml(inv, v[h]), sk, bi);
            if (l > 0 && l < 9) {
                const float e1 = hc_ad(hc_ez(hc_ml(w, -1.4426950216293334961f)), 1.0f);
                if (l < 5) pre[rh * 4 + l - 1] = hc_ad(hc_rr(e1), 9.9999999747524270788e-07f); else post[rh * 4 + l - 5] = hc_dv(2.0f, e1);
            }
            if (l > 8 && l < 25) run[rh * 16 + l - 9] = w;
        }
    }
    __syncthreads();
    HCP(7)
    if (threadIdx.x < rows) {      // threads 0..rows-1: one row each
        const int r = threadIdx.x; float c[16]; const float* h = run + r * 16; constexpr float eps = 9.9999999747524270788e-07f;
#pragma unroll
        for (int i = 0; i < 16; i++) c[i] = h[i];
#pragma unroll
        for (int i = 0; i < 16; i += 4) {      // softmax of each group of four
            float m0 = c[i + 1] > c[i] ? c[i + 1] : c[i], m1 = c[i + 3] > c[i + 2] ? c[i + 3] : c[i + 2]; const float m = m1 > m0 ? m1 : m0;
#pragma unroll
            for (int k = 0; k < 4; k++) c[i + k] = hc_ez(hc_ml(hc_sb(c[i + k], m), 1.4426950216293334961f));
            const float z = hc_rc(hc_ad(hc_ad(c[i], c[i + 1]), hc_ad(c[i + 2], c[i + 3])));
#pragma unroll
            for (int k = 0; k < 4; k++) c[i + k] = hc_fm(c[i + k], z, eps);
        }
        auto cols = [&]() {
            float z[4];
#pragma unroll
            for (int k = 0; k < 4; k++) z[k] = hc_rc(hc_ad(hc_ad(hc_ad(c[k], c[4 + k]), hc_ad(c[8 + k], c[12 + k])), eps));
#pragma unroll
            for (int i = 0; i < 16; i++) c[i] = hc_ml(c[i], z[i & 3]);
        };
        auto lines = [&]() {
            float z[4];
#pragma unroll
            for (int k = 0; k < 4; k++) z[k] = hc_rc(hc_ad(hc_ad(hc_ad(c[4 * k], c[4 * k + 1]), hc_ad(c[4 * k + 2], c[4 * k + 3])), eps));
#pragma unroll
            for (int i = 0; i < 16; i++) c[i] = hc_ml(c[i], z[i >> 2]);
        };
        cols();
#pragma unroll 1
        for (int it = 0; it < 19; it++) { lines(); cols(); }      // stopping early does not pay: on usual matrices the last bits keep changing to the end (hc/sink)
#pragma unroll
        for (int i = 0; i < 16; i += 4) *reinterpret_cast<float4*>(comb + r * 16 + i) = make_float4(c[i], c[i + 1], c[i + 2], c[i + 3]);
    }
    HCP(8)
    HCPEND
    HCE(hc_t1(hl, 7 + 2 * site);)
}

}  // namespace tiered_moe
