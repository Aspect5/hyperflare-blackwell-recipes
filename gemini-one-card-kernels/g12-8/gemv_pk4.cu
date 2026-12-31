// made by pkg2/gen.py, do not edit. Needs gemm_q.cu, gemm_q16.cu, seg.cu, pkf.cuh, feed.cuh before it
namespace gq {
template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void prun(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) {
    typedef pkf::Feed<pkf::Q, 1, DEEP, PRE> FD; __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sw[WPB][16 * RS]; __shared__ __align__(128) uint8_t sx[8][K + 16];
    TL_DECL
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, r = blockIdx.x * WPB + w; const bool live = r < M / 16;
    const int row = r * 16 + g; FD fd; fd.init(W, r, 0, 0, lane); const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]); uint32_t sb[KT];
    if (live) fd.head();
    DEP_WAIT
    // every load of the start is issued before anything waits: activations in pieces of 32 bytes, their scales, the first DEEP stages of weights. Rows that do not exist keep whatever shared memory holds, their results are thrown away
    constexpr int NX = (8 * (K / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) ldx(xv[j], x + i * 32); }
    if (live) { const int col = g < rows ? g : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) sb[s] = ld32(xs + s * 512 + col * 16);
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[0][0]) + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    if (live) fd.masks(xpb);
    __syncthreads();
    TL_MARK(tl_c1)
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (K + 16) + 16 * (mt & 1); float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < KT; s++) { W8 A, B; fd.get(s, xpb, A, B); const uint32_t bs = buf, o = bs + g * RS + q * 32; const uint32_t za = fd.four(s), zb = sb[s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v); st128(o + 16, A.v + 4); st128(o + 8 * RS, B.v); st128(o + 8 * RS + 16, B.v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        fd.next(s);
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

template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void prun_a(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, u64 os2, int rows) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    typedef pkf::Feed<pkf::D, 1, DEEP, PRE> FD; __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sw[WPB][16 * RS]; __shared__ __align__(128) uint8_t sx[2][8][KL + 16];
    TL_DECL
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, u = blockIdx.x * WPB + w, sl0 = (blockIdx.x * WPB) / R16, slice = u / R16, r = u % R16; const bool live = u < NS * R16;
    const int row = r * 16 + g; FD fd; fd.init(W, r, slice, slice, lane); const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]); uint32_t sb[ST];
    const int ns = (blockIdx.x * WPB + WPB - 1) / R16 > sl0 && sl0 + 1 < NS ? 2 : 1; 
    if (live) fd.head();
    DEP_WAIT
    // every load of the start is issued before anything waits (see run)
    const float al = *(const volatile float*)alpha;      // the package multiplies every result by this scalar
    constexpr int NX = (2 * 8 * (KL / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nr = rows * (KL / 32), nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; ldx(xv[j], x + (u64)(e / (KL / 32)) * KA + (sl0 + z) * KL + (e % (KL / 32)) * 32); } }
    if (live) { const int col = g < rows ? g : 0;
#pragma unroll
        for (int s = 0; s < ST; s++) sb[s] = ld32(xs + (slice * ST + s) * 512 + col * 16);
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]) + (e / (KL / 32)) * (KL + 16) + (e % (KL / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    if (live) fd.masks(xpb);
    __syncthreads();
    TL_MARK(tl_c1)
    if (!live) { DEP_GO return; }
    const int z = slice - sl0; const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (KL + 16) + 16 * (mt & 1); float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < ST; s++) { W8 A, B; fd.get(s, xpb, A, B); const uint32_t bs = buf, o = bs + g * RS + q * 32; const uint32_t za = fd.four(s), zb = sb[s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v); st128(o + 16, A.v + 4); st128(o + 8 * RS, B.v); st128(o + 8 * RS + 16, B.v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#ifdef GQ_TL
        if (s == 0) TL_MARK(tl_c2)
#endif
        fd.next(s);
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

template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void prun16(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) {
    typedef pkf::Feed<pkf::Q, 1, DEEP, PRE> FD; __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sw[WPB][16 * RS]; __shared__ __align__(128) uint8_t sx[16][K + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, r = blockIdx.x * WPB + w; const bool live = r < M / 16;
    const int row = r * 16 + g; FD fd; fd.init(W, r, 0, 0, lane); const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]); uint32_t sb[2][KT];
    if (live) fd.head();
    DEP_WAIT
    constexpr int NX = (16 * (K / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nx = rows * (K / 32);
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) ldx(xv[j], x + i * 32); }
    if (live) { const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < KT; s++) { sb[0][s] = ld32(xs + s * 512 + c0 * 16); sb[1][s] = ld32(xs + s * 512 + c1 * 16); }
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[0][0]) + (i / (K / 32)) * (K + 16) + (i % (K / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    if (live) fd.masks(xpb);
    __syncthreads();
    if (!live) { DEP_GO return; }
    const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (K + 16) + 16 * (mt & 1); constexpr uint32_t H = 8 * (K + 16); float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < KT; s++) { W8 A, B; fd.get(s, xpb, A, B); const uint32_t bs = buf, o = bs + g * RS + q * 32; const uint32_t za = fd.four(s), zb = sb[0][s], zc = sb[1][s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v); st128(o + 16, A.v + 4); st128(o + 8 * RS, B.v); st128(o + 8 * RS + 16, B.v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        fd.next(s);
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

template <int WPB, int DEEP, int PRE> static __device__ __forceinline__ void prun_a16(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, u64 os2, int rows) {
    constexpr int KA = 5120, NS = 5, KL = KA / NS, ST = KL / 128, MA = 1792, R16 = MA / 16;
    typedef pkf::Feed<pkf::D, 1, DEEP, PRE> FD; __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sw[WPB][16 * RS]; __shared__ __align__(128) uint8_t sx[2][16][KL + 16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, q = lane & 3, u = blockIdx.x * WPB + w, sl0 = (blockIdx.x * WPB) / R16, slice = u / R16, r = u % R16; const bool live = u < NS * R16;
    const int row = r * 16 + g; FD fd; fd.init(W, r, slice, slice, lane); const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]); uint32_t sb[2][ST];
    const int ns = (blockIdx.x * WPB + WPB - 1) / R16 > sl0 && sl0 + 1 < NS ? 2 : 1;
    if (live) fd.head();
    DEP_WAIT
    const float al = *(const volatile float*)alpha;
    constexpr int NX = (2 * 16 * (KL / 32) + 32 * WPB - 1) / (32 * WPB); W8 xv[NX]; const int nr = rows * (KL / 32), nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; ldx(xv[j], x + (u64)(e / (KL / 32)) * KA + (sl0 + z) * KL + (e % (KL / 32)) * 32); } }
    if (live) { const int c0 = g < rows ? g : 0, c1 = g + 8 < rows ? g + 8 : 0;
#pragma unroll
        for (int s = 0; s < ST; s++) { sb[0][s] = ld32(xs + (slice * ST + s) * 512 + c0 * 16); sb[1][s] = ld32(xs + (slice * ST + s) * 512 + c1 * 16); }
        fd.more();
    }
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * 32 * WPB; if (i < nx) { const int z = i >= nr, e = z ? i - nr : i; const uint32_t o = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]) + (e / (KL / 32)) * (KL + 16) + (e % (KL / 32)) * 32; st128(o, xv[j].v); st128(o + 16, xv[j].v + 4); } }
    if (live) fd.masks(xpb);
    __syncthreads();
    if (!live) { DEP_GO return; }
    const int z = slice - sl0; const uint32_t buf = (uint32_t)__cvta_generic_to_shared(&sw[w][0]), xb = (uint32_t)__cvta_generic_to_shared(&sx[z][0][0]);
    const int mt = lane >> 3, mr = lane & 7; const uint32_t aoff = (mr + 8 * (mt & 1)) * RS + 16 * (mt >> 1), boff = xb + mr * (KL + 16) + 16 * (mt & 1); constexpr uint32_t H = 8 * (KL + 16); float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < ST; s++) { W8 A, B; fd.get(s, xpb, A, B); const uint32_t bs = buf, o = bs + g * RS + q * 32; const uint32_t za = fd.four(s), zb = sb[0][s], zc = sb[1][s];
        if (s) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        st128(o, A.v); st128(o + 16, A.v + 4); st128(o + 8 * RS, B.v); st128(o + 8 * RS + 16, B.v + 4); asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        fd.next(s);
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
namespace pkf { template <int K> struct Pick; template <> struct Pick<4096> { typedef A F; }; template <> struct Pick<8192> { typedef O F; }; template <> struct Pick<5120> { typedef S F; }; }
namespace sg {
template <bool ROT, int K, int NR, int ST, int CH, int WPB, int BPC, int DEEP, int PRE, int HV, int ORD = 0>
static __device__ __forceinline__ void prun(const uint8_t* x, u64 gs, u64 rs, const long long* pos, const float* rot, const uint8_t* Wm, const uint8_t* Sc, uint16_t* out, u64 os, int rows, float* part, uint32_t* cnt) {
    constexpr int SC = ST / CH, QS = ORD == 2 ? ST : SC, L = ST * 128, PR = L / 16, T = WPB * 32, MR = 8 * HV, NZ = BPC ? 1 : 2, NX = (NZ * MR * PR + T - 1) / T, RSX = L * 2 + 16; static_assert(T % 32 == 0 && PRE <= DEEP && DEEP <= ST, "");
    typedef typename pkf::Pick<K>::F F; typedef pkf::Feed<F, 2, DEEP, PRE> FD; static_assert(FD::STU == ST, ""); __shared__ __align__(16) uint32_t xm[WPB][FD::MB];
    __shared__ __align__(128) uint8_t sx[NZ][MR][RSX];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, q = lane & 3, g = lane >> 2, b = blockIdx.x; int cls, rho, cm0, z = 0, ns = 1; bool live;
    if constexpr (BPC > 0) { cls = b / BPC; rho = (b % BPC) * WPB + w; cm0 = cls; live = cls < 4 && rho < NR; }
    else { const int u = b * WPB + w; cls = u / NR; rho = u % NR; live = u < 4 * NR; cm0 = (b * WPB) >> 6; int e = b * WPB + WPB - 1; if (e >= 4 * NR) e = 4 * NR - 1; ns = (e >> 6) - cm0 + 1; z = (u >> 6) - cm0; }
    const int row = rho * 16 + g; constexpr bool ADJ = ORD == 2 || CH == 1; FD fd; fd.init(Wm, rho, ADJ ? 2 * cls : cls, ADJ ? 2 * cls + 1 : cls + 4, lane); const uint32_t xpb = (uint32_t)__cvta_generic_to_shared(&xm[w][0]);
    auto km = [](int s) { return ORD == 2 ? s : (s / SC) * 4 * SC + s % SC; };      // stage of the unit -> stage of the row, without the quarter's own offset
    if (live) fd.head();
    DEP_WAIT
    // inputs in pieces of 32 bytes = 16 values: combination, row, piece; stored in the order of the stages
    W8 xv[NX]; const int nr = rows * PR, nx = ns * nr;
#pragma unroll
    for (int j = 0; j < NX; j++) { const int i = t + j * T; if (i < nx) { const int zz = NZ > 1 && i >= nr, e = zz ? i - nr : i, c = e / PR, p = e % PR, s = p >> 3, cc = BPC ? cm0 : (cm0 + zz) >> 3, gg = ROT ? (cm0 + zz) & 7 : 0; ldx(xv[j], x + (u64)gg * gs + (u64)c * rs + ((cc * QS + km(s)) * 128 + (p & 7) * 16) * 2); } }
    if (live) fd.more();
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
    if (live) fd.masks(xpb);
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
    for (int s = 0; s < ST; s++) { const uint16_t e0 = (uint16_t)(fd.e8(s, 0) * 0x101u), e1 = (uint16_t)(fd.e8(s, 1) * 0x101u);
        if (CH == 2 && s == SC) {
#pragma unroll
            for (int h = 0; h < HV; h++)
#pragma unroll
                for (int i = 0; i < 4; i++) { c0[h][i] = c[h][i]; c[h][i] = 0.f; } }
        W8 A, B; fd.get(s, xpb, A, B); fd.next(s);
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
#define PGQ(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) { gq::prun<WPB, DEEP, PRE>(x, xs, W, S, rot, out, rows); }
#define PGA(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, unsigned long long os2, int rows) { gq::prun_a<WPB, DEEP, PRE>(x, xs, W, S, alpha, out, os2, rows); }
PGQ(x_pgemm_q, 11, 3, 1)
PGA(x_pgemm_a, 3, 4, 2)
#define PGQ16(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* rot, uint16_t* out, int rows) { gq::prun16<WPB, DEEP, PRE>(x, xs, W, S, rot, out, rows); }
#define PGA16(NAME, WPB, DEEP, PRE) extern "C" __global__ void NAME(const uint8_t* x, const uint8_t* xs, const uint8_t* W, const uint8_t* S, const float* alpha, float* out, unsigned long long os2, int rows) { gq::prun_a16<WPB, DEEP, PRE>(x, xs, W, S, alpha, out, os2, rows); }
PGQ16(x_pgemm_q16, 11, 3, 1)
PGA16(x_pgemm_a16, 3, 4, 2)
#define PSGA(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint8_t* x, unsigned long long gs, unsigned long long rs, const long long* pos, const float* rot, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) {  sg::prun<true, 4096, 512, 8, CH, 11, 0, DEEP, PRE, HV, ORD>(x, gs, rs, pos, rot, W, S, out, os, rows, &g_seg_a[0][0][0][0][0], g_seg_ca); }
#define PSGA152(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ __maxnreg__(152) void NAME(const uint8_t* x, unsigned long long gs, unsigned long long rs, const long long* pos, const float* rot, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) {  sg::prun<true, 4096, 512, 8, CH, 11, 0, DEEP, PRE, HV, ORD>(x, gs, rs, pos, rot, W, S, out, os, rows, &g_seg_a[0][0][0][0][0], g_seg_ca); }
PSGA(x_pwoas4, 1, 4, 2, 1, 1)
PSGA(x_pwoas8, 2, 4, 2, 1, 0)
PSGA152(x_pwoas8w, 2, 3, 1, 2, 2)
#define PSGO(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint16_t* x, unsigned long long xs, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) {  sg::prun<false, 8192, 320, 16, CH, 7, 46, DEEP, PRE, HV, ORD>((const uint8_t*)x, 0, xs * 2, nullptr, nullptr, W, S, out, os, rows, &g_seg_o[0][0][0][0][0], g_seg_co); }
PSGO(x_pos4, 1, 5, 2, 1, 1)
PSGO(x_pos8, 2, 5, 2, 1, 0)
PSGO(x_pos4w, 1, 5, 2, 2, 0)
PSGO(x_pos8w, 2, 5, 2, 2, 2)
#define PSGE(NAME, CH, DEEP, PRE, HV, ORD) extern "C" __global__ void NAME(const uint16_t* x, unsigned long long xs, const uint8_t* W, const uint8_t* S, uint16_t* out, unsigned long long os, int rows) {  sg::prun<false, 5120, 288, 10, CH, 7, 42, DEEP, PRE, HV, ORD>((const uint8_t*)x, 0, xs * 2, nullptr, nullptr, W, S, out, os, rows, &g_seg_s[0][0][0][0][0], g_seg_cs); }
PSGE(x_pss8, 2, 5, 2, 1, 0)
PSGE(x_pss8w, 2, 5, 2, 2, 2)
