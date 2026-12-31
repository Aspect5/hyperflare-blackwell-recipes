// x_gemm_q16, x_gemm_a16: the same two matrices as x_gemm_q (1280 > 32768) and x_gemm_a (5120 > 1792) in gemm_q.cu, for 9 to 16 rows: every warp multiplies its 16 x 32 weights with two groups of 8 rows. Same arithmetic per output (one chain of scaled mma m16n8k32 in rising k from zero, then the same roundings), so the bits are those of the package's DenseGemm (modules 1364 and 928). Needs gemm_q.cu before it.
namespace gq {
template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void run16(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) {
    __shared__ __align__(128) uint8_t sw[WPB][2][16 * RS]; __shared__ __align__(128) uint8_t sx[16][K + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, r = blockIdx.x * WPB + w; const bool live = r < M / 16;
    const int row = r * 16 + g; const uint8_t* wp = W + (u64)row * K + q * 32; const uint8_t* wq = wp + (u64)8 * K;
    const int srow = r * 16 + (q & 1 ? g + 8 : g); const uint8_t* sp = S + (u64)((srow >> 7) * KT) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;
    W8 a[DEEP], b[DEEP]; uint32_t sa[DEEP], sb[2][KT];
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
    DEP_WAIT
    constexpr int NX = (16 * (K / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) ldx(xv[j], x + i * 32); }
    if (live) { const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) { sb[0][s] = ld32(xs + s * 512 + c0 * 16); sb[1][s] = ld32(xs + s * 512 + c1 * 16); }
#pragma unroll
        for (int s = PRE; s < DEEP; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[0][0]) + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    __syncthreads();
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (K + 16) + 16 * (mt & 1); constexpr uint32_t H = 8 * (K + 16); float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < KT; s++) { const int d = s % DEEP; const uint32_t bs = buf + (s & 1) * (16 * RS), o = bs + g * RS + q * 32; const uint32_t za = sa[d], zb = sb[0][s], zc = sb[1][s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4); st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < KT) { ld256(a[d], wp + (s + DEEP) * 128); ld256(b[d], wq + (s + DEEP) * 128); sa[d] = ld32(sp + (s + DEEP) * 512); }
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff); ldm2(e, boff + s * 128); ldm2(h, boff + H + s * 128); qmma<0>(c[0], f, e, za, zb); qmma<0>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); ldm2(h, boff + H + s * 128 + 32); qmma<1>(c[0], f, e, za, zb); qmma<1>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); ldm2(h, boff + H + s * 128 + 64); qmma<2>(c[0], f, e, za, zb); qmma<2>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); ldm2(h, boff + H + s * 128 + 96); qmma<3>(c[0], f, e, za, zb); qmma<3>(c[1], f, h, za, zc); }
#pragma unroll
    for (int z = 0; z < 2; z++) { uint16_t h[4];
#pragma unroll
        for (int i = 0; i < 4; i++) h[i] = to_bf(c[z][i]);
        if ((r & 31) >= 28) {
#pragma unroll
            for (int i = 0; i < 4; i++) { const int m = row + (i >> 1) * 8, col = 8 * z + 2 * q + (i & 1), p = (m & 63) >> 1; const float v = from_bf(h[i]), u = __shfl_xor_sync(0xffffffffu, v, 4); if (col >= rows) continue;
                const float t0 = rot[col * 64 + p], t1 = rot[col * 64 + 32 + p]; h[i] = to_bf((m & 1) ? fma3(t1, u, mul(t0, v)) : fma3(t0, v, -mul(t1, u))); }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) { const int col = 8 * z + 2 * q + (i & 1); if (col < rows) out[(u64)col * M + row + (i >> 1) * 8] = h[i]; } }
    DEP_GO
}
template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void run_a16(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, u64 os2, int rows) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    __shared__ __align__(128) uint8_t sw[WPB][2][16 * RS]; __shared__ __align__(128) uint8_t sx[2][16][KL + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, u = blockIdx.x * WPB + w, sl0 = (blockIdx.x * WPB) / R16, slice = u / R16, r = u % R16; const bool live = u < NS * R16;
    const int row = r * 16 + g; const uint8_t* wp = W + (u64)row * KA + slice * KL + q * 32; const uint8_t* wq = wp + (u64)8 * KA;
    const int srow = r * 16 + (q & 1 ? g + 8 : g); const uint8_t* sp = S + (u64)((srow >> 7) * (KA / 128) + slice * ST) * 512 + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;
    W8 a[DEEP], b[DEEP]; uint32_t sa[DEEP], sb[2][ST];
    const int ns = (blockIdx.x * WPB + WPB - 1) / R16 > sl0 && sl0 + 1 < NS ? 2 : 1;
    if (live) {
#pragma unroll
        for (int s = 0; s < PRE; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
    DEP_WAIT
    const float al = *(const volatile float*)alpha;
    constexpr int NX = (2 * 16 * (KL / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nr = rows * (KL / 32), nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; ldx(xv[j], x + (u64)(e / (KL / 32)) * KA + (sl0 + z) * KL + (e % (KL / 32)) * 32); } }
    if (live) { const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < ST; s++) { sb[0][s] = ld32(xs + (slice * ST + s) * 512 + c0 * 16); sb[1][s] = ld32(xs + (slice * ST + s) * 512 + c1 * 16); }
#pragma unroll
        for (int s = PRE; s < DEEP; s++) { ld256(a[s], wp + s * 128); ld256(b[s], wq + s * 128); sa[s] = ld32(sp + s * 512); }
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]) + (e / (KL / 32)) * (KL + 16) + (e % (KL / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    __syncthreads();
    if (!live) { DEP_GO return; }
    const int z = slice - sl0; const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (KL + 16) + 16 * (mt & 1); constexpr uint32_t H = 8 * (KL + 16); float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < ST; s++) { const int d = s % DEEP; const uint32_t bs = buf + (s & 1) * (16 * RS), o = bs + g * RS + q * 32; const uint32_t za = sa[d], zb = sb[0][s], zc = sb[1][s];
        st128(o, a[d].v); st128(o + 16, a[d].v + 4); st128(o + 8 * RS, b[d].v); st128(o + 8 * RS + 16, b[d].v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (s + DEEP < ST) { ld256(a[d], wp + (s + DEEP) * 128); ld256(b[d], wq + (s + DEEP) * 128); sa[d] = ld32(sp + (s + DEEP) * 512); }
        uint32_t f[4], e[2], h[2];
        ldm4(f, bs + aoff); ldm2(e, boff + s * 128); ldm2(h, boff + H + s * 128); qmma<0>(c[0], f, e, za, zb); qmma<0>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 32); ldm2(e, boff + s * 128 + 32); ldm2(h, boff + H + s * 128 + 32); qmma<1>(c[0], f, e, za, zb); qmma<1>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 64); ldm2(e, boff + s * 128 + 64); ldm2(h, boff + H + s * 128 + 64); qmma<2>(c[0], f, e, za, zb); qmma<2>(c[1], f, h, za, zc);
        ldm4(f, bs + aoff + 96); ldm2(e, boff + s * 128 + 96); ldm2(h, boff + H + s * 128 + 96); qmma<3>(c[0], f, e, za, zb); qmma<3>(c[1], f, h, za, zc); }
#pragma unroll
    for (int v = 0; v < 2; v++)
#pragma unroll
        for (int i = 0; i < 4; i++) { const int col = 8 * v + 2 * q + (i & 1); if (col < rows) out[(u64)slice * os2 + (u64)col * MA + row + (i >> 1) * 8] = mul(al, c[v][i]); }
    DEP_GO
}
}
#define GQ16(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) { gq::run16<WPB, DEEP, PRE>(x, xs, W, S, rot, out, rows); }
#define GA16(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, unsigned long long os2, int rows) { gq::run_a16<WPB, DEEP, PRE>(x, xs, W, S, alpha, out, os2, rows); }
GQ16(x_gemm_q16, 11, 3, 1)
GA16(x_gemm_a16, 3, 4, 2)
