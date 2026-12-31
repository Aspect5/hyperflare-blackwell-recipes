// x_l2pf (b5): loads the next dense matrices into the L2 cache while the memory bus has room (expert kernels, waits). Reads only; no result depends on it.
// P1 (bit 0, after x_demand of layer L): 5120>1792, q, W_oa of layer L+1. P2 (bit 1, after the expert sum that starts a layer's dense part): its o_proj, router, shared expert. Head (bit 2).
// One warp per block, one block per SM. The 2 KB of shared memory are never used but must stay: from them the driver derives how the SM splits its 256 KB into L1 and shared memory while this
// kernel is on it; with 2 KB every package kernel can run beside it (t9). The loaded words must be used, otherwise ptxas removes the loads (check with ana/ldg.py).
// Expert weights are read with L2::evict_first, so these normal lines stay. One word per 32 byte sector.
// Stop rule: P2 of layer l writes position 2l, P1 of layer l position 2l+1. A preload ends as soon as the position has passed its own: P1 when the next dense part begins, P2 when the experts begin.
// (What is left then is read by the dense kernels themselves; loading it twice would only cost bandwidth.)
// Governor: a burst of N loads per lane; if its oldest load takes longer than th clocks the memory is busy: pause, then try with one load per lane until the latency is below th again.
// Live switch g_knob[40] = off + 8 N1 + 128 N2 + 2048 T + 32768 A + 131072 W + 524288 D; off: 1 = P1, 2 = P2, 4 = head; N1, N2: loads in flight (1, 2, 3, 4, 8; 0 = default); T: threshold in units of 512 clocks (0 = default);
//   A: P1 in layers without a missing expert, W: P1 in layers with one: 0 = default, 1 = off, 2 = on, 3 = on with governor; D: P2 starts 0 / 10 / 20 us later
#ifndef L2PF_DEF_A
#define L2PF_DEF_A 3      // layers without a missing expert
#define L2PF_DEF_W 2      // layers with one
#define L2PF_DEF_T 4      // 2048 clocks
#endif
extern "C" { __device__ unsigned g_l2pf_sink; __device__ __align__(256) int g_l2pf_pos; __device__ __align__(256) unsigned g_l2pf_acc[3][4][4]; __device__ unsigned long long g_l2pf_t0[3][4]; }
namespace l2pf {
static __device__ __forceinline__ unsigned ld(const char* q) { unsigned v; asm volatile("ld.global.u32 %0,[%1];" : "=r"(v) : "l"(q)); return v; }
static __device__ __forceinline__ int pos() { int v; asm volatile("ld.volatile.global.s32 %0,[%1];" : "=r"(v) : "l"(&g_l2pf_pos)); return v; }
static __device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0,%%clock;" : "=r"(c) :: "memory"); return c; }
static __device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(t)); return t; }
template <int N> static __device__ __noinline__ unsigned body(const char* const* P, const unsigned* K, int me, unsigned th, int kind) {      // -> KiB loaded | pauses << 20
    const unsigned B = gridDim.x; const unsigned long long lane = threadIdx.x * 32ull; unsigned c = blockIdx.x, a = 0, got = 0, w = 0; bool slow = false;      // c: next KiB of this block, counted from the start of range r
    for (int r = 0; r < 8; r++) {
        const unsigned n = K[r]; const char* p = P[r] + lane;
        while (c < n) {
            const unsigned t0 = clk(); unsigned v[N]; unsigned k = 1; const int po = pos(); v[0] = ld(p + ((unsigned long long)c << 10));
            if (!slow) {
#pragma unroll
                for (int i = 1; i < N; i++) { v[i] = 0; if (c + i * B < n) { v[i] = ld(p + ((unsigned long long)(c + i * B) << 10)); k = i + 1; } }
            }
            a += v[0]; if (a == 0x9e3779b9u) g_l2pf_sink = a;                                  // the branch makes the warp wait for its oldest loads
            const unsigned lat = clk() - t0;
            if (!slow) {
#pragma unroll
                for (int i = 1; i < N; i++) a += v[i];
                if (a == 0x9e3779b9u) g_l2pf_sink = a;
            }
            c += k * B; got += k; if (po > me) goto end;
            if (th) { slow = lat > th; if (slow) { w++; const unsigned t1 = clk(); while (clk() - t1 < 1500u); } }
        }
        c -= n;
    }
end:
    if (a == 0x12345679u) g_l2pf_sink = a + 1;
    return got | w << 20;
}
}
extern "C" __global__ void x_l2pf(const char* p0, unsigned k0, const char* p1, unsigned k1, const char* p2, unsigned k2, const char* p3, unsigned k3, const char* p4, unsigned k4, const char* p5, unsigned k5, const char* p6, unsigned k6, const char* p7, unsigned k7,
    const int* wait_slot, const int* active, const int* src_slot, int what) {   // k: size in KiB; what: bit | 128 in the graphs with 9 to 16 rows | layer << 8
    using namespace l2pf; __shared__ unsigned pad[512]; const int sw = (int)tiered_moe::g_knob[L2PF_KNOB], bit = what & 127, layer = what >> 8, me = 2 * layer + (bit == 1 ? 0 : 1); const bool ev = tiered_moe::g_knob[14] != 0.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) { if (me == 0) *(volatile int*)&g_l2pf_pos = 0; else atomicMax(&g_l2pf_pos, me); if (ev) *(volatile unsigned long long*)&g_l2pf_t0[bit][layer & 3] = now(); }      // also when switched off: the other one needs it
    if (sw >> bit & 1 || (what & 128 && sw >> 21 & 1)) return;      // 128 in what: a graph with 9 to 16 rows, 2097152 in 40: off in those only
    unsigned th = 0; int kind = bit == 1 ? 3 : bit == 2 ? 4 : 0;
    if (bit == 0) {
        const int U = *active; bool miss = false; for (int u = threadIdx.x; u < U && u < 64; u += 32) if (wait_slot[u] >= 0 || src_slot[u] < 0) miss = true; miss = __any_sync(0xffffffffu, miss);
        int m = miss ? sw >> 17 & 3 : sw >> 15 & 3; if (!m) m = miss ? L2PF_DEF_W : L2PF_DEF_A; if (m == 1) return; kind = miss ? 2 : 1;
        if (m == 3) { th = sw >> 11 & 15; if (!th) th = L2PF_DEF_T; th *= 512; }
    } else if (bit == 1) { const int d = sw >> 19 & 3; if (d) { const unsigned long long t = now(); while (now() - t < d * 10000ull); } }
    const char* P[8] = {p0, p1, p2, p3, p4, p5, p6, p7}; const unsigned K[8] = {k0, k1, k2, k3, k4, k5, k6, k7}; int n = bit == 1 ? sw >> 7 & 15 : sw >> 3 & 15; if (!n || what & 128) n = bit == 1 ? 4 : 2; unsigned a;      // graphs with 9 to 16 rows: always 2 and 4 loads in flight (more of them in P1 make the experts of the same layer slower there: +22 against +15 us, 280 steps each)
    const int lim = bit == 2 ? 1 << 30 : me;
    if (n == 1) a = body<1>(P, K, lim, th, kind); else if (n == 2) a = body<2>(P, K, lim, th, kind); else if (n == 3) a = body<3>(P, K, lim, th, kind); else if (n == 4) a = body<4>(P, K, lim, th, kind); else a = body<8>(P, K, lim, th, kind);
#ifdef L2PF_STAT      // test build only: sums per layer in tiered_moe::g_accp (768 words of 64 bits, otherwise used by the measuring modes of the depth part): [kind 1 P1 no miss, 2 P1 miss, 3 P2, 4 head][layer] {launches, start, end, MiB}; times in ns, P1 and head from the request, P2 from the end of the experts before
    if (ev && threadIdx.x == 0) {
        unsigned* A = g_l2pf_acc[bit][layer & 3]; atomicAdd(A + 1, a & 0xfffffu); atomicAdd(A + 2, a >> 20); __threadfence();
        if (atomicAdd(A, 1u) == gridDim.x - 1) {
            const unsigned long long t1 = now(), t0 = *(volatile unsigned long long*)&g_l2pf_t0[bit][layer & 3], r = bit == 1 ? (layer ? *(volatile uint64_t*)(tiered_moe::ev_at(layer - 1) + 5) : t0) : *(volatile uint64_t*)tiered_moe::ev_at(layer);
            unsigned long long* d = (unsigned long long*)tiered_moe::g_accp + 4 * (40 * (kind - 1) + layer); d[0]++; d[1] += t0 > r ? t0 - r : 0; d[2] += t1 > r ? t1 - r : 0; d[3] += A[1] >> 10; A[1] = A[2] = 0; __threadfence(); *(volatile unsigned*)A = 0;
        }
    }
#endif
    if (a == 0x12345679u) { pad[(a >> 3) % 512] = a; __syncthreads(); g_l2pf_sink = pad[bit]; }        // never true (a KiB count): keeps the reservation
}
