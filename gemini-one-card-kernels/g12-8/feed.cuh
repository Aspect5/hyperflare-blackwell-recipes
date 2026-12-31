// Feed: what one warp reads of a packed matrix: NBK blocks (one row group of 16 outputs x one or two segments) with DEEP stages in flight, PRE of them before the kernel waits for its inputs. Needs pkf.cuh and gemm_q.cu (namespace gq)
namespace gq {
static __device__ __forceinline__ void ldw8(uint32_t* v, const uint8_t* p) { asm volatile("ld.global.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(p)); }
static __device__ __forceinline__ void ldw4(uint32_t* v, const uint8_t* p) { asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p)); }
static __device__ __forceinline__ void ldw2(uint32_t* v, const uint8_t* p) { asm volatile("ld.global.v2.b32 {%0,%1},[%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(p)); }
static __device__ __forceinline__ void ldw1(uint32_t* v, const uint8_t* p) { asm volatile("ld.global.b32 %0,[%1];" : "=r"(v[0]) : "l"(p)); }
static __device__ __forceinline__ void stg256(uint8_t* p, const W8& r) { asm volatile("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};" :: "l"(p), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7]) : "memory"); }
}
namespace pkf {
static __device__ __forceinline__ void unpack7(uint32_t (&w)[8], const uint32_t* t, uint32_t xm) {      // 7 stored words and the mask of the exceptions -> 8 words
#pragma unroll
    for (int i = 0; i < 7; i++) w[i] = (t[i] & ~B6) | (B6 & ~(xm << (6 - i)));
    uint32_t g = t[0] & B6;
#pragma unroll
    for (int i = 1; i < 6; i++) g = (g >> 1) | (t[i] & B6);
    w[7] = (g >> 1) | ((t[6] << 1) & 0x80808080u) | (B6 & ~(xm >> 1)); }
template <class F, int NBK, int DEEP, int PRE> struct Feed {
    static constexpr int STU = NBK * F::ST, NVB = F::NV + (F::R > 0 ? 1 : 0), LW = F::LB / 4, SW = F::ROW ? (F::ST <= 8 ? 4 : 5) : (F::ST + 3) / 4, MB = STU * 64;      // MB: mask words of the unit in shared memory
    static __device__ __forceinline__ constexpr int nv(int s) { return s >= STU ? NBK * NVB : (s / F::ST) * NVB + (14 * (s % F::ST) + 7) / 8; }      // vectors that hold the first s stages
    const uint8_t *m[NBK], *l[NBK], *c[NBK]; int lane; uint32_t v[NBK * NVB * 8], ls[NBK][LW], sc[NBK][SW];
    __device__ __forceinline__ void init(const uint8_t* P, int rg, int s0, int s1, int lane_) { lane = lane_;
#pragma unroll
        for (int b = 0; b < NBK; b++) { const u64 bl = (u64)rg * F::NSEG + (b ? s1 : s0); m[b] = P + bl * F::MAIN; l[b] = P + F::OL + bl * F::LIST; c[b] = P + F::OS + bl * F::SCAL; } }
    __device__ __forceinline__ void load(int j) { const int b = j / NVB, i = j % NVB; if (i < F::NV) gq::ldw8(v + 8 * j, m[b] + i * 1024 + lane * 32); else { gq::ldw4(v + 8 * j, m[b] + F::NV * 1024 + lane * 16); if (F::R == 6) gq::ldw2(v + 8 * j + 4, m[b] + F::NV * 1024 + 512 + lane * 8); } }
    __device__ __forceinline__ void head() {
#pragma unroll
        for (int j = 0; j < nv(PRE); j++) load(j);
#pragma unroll
        for (int b = 0; b < NBK; b++) { gq::ldw2(ls[b], l[b] + lane * 8); if (LW == 3) gq::ldw1(ls[b] + LW - 1, l[b] + 256 + lane * 4);
            if (F::ROW) { const int r16 = (lane >> 2) + (lane & 1) * 8; gq::ldw4(sc[b], c[b] + r16 * 16); if (F::ST > 8) gq::ldw1(sc[b] + SW - 1, c[b] + 256 + r16 * 4); }
            else if (F::ST == 4 || F::ST == 5) { gq::ldw1(sc[b], c[b] + lane * 4); if (F::ST == 5) { uint32_t r; asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(c[b] + 128 + lane)); sc[b][SW - 1] = r; } }
            else { gq::ldw2(sc[b], c[b] + lane * 8); if (F::ST == 9) { uint32_t r; asm volatile("ld.global.u8 %0,[%1];" : "=r"(r) : "l"(c[b] + 256 + lane)); sc[b][SW - 1] = r; } } } }
    __device__ __forceinline__ void more() {
#pragma unroll
        for (int j = nv(PRE); j < nv(DEEP); j++) load(j); }
    __device__ __forceinline__ void next(int s) {      // after the words of stage s are used
#pragma unroll
        for (int j = 0; j < 2; j++) if (nv(s + DEEP) + j < nv(s + DEEP + 1)) load(nv(s + DEEP) + j); }
    __device__ __forceinline__ void masks(uint32_t xpb) {      // lists -> one mask word per group of 32 weights at xpb (STU * 256 bytes)
#pragma unroll
        for (int i = 0; i < STU / 2; i++) asm volatile("st.shared.v4.b32 [%0],{0,0,0,0};" :: "r"(xpb + i * 512 + lane * 16));
        if (STU & 1) asm volatile("st.shared.v2.b32 [%0],{0,0};" :: "r"(xpb + (STU / 2) * 512 + lane * 8));
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#pragma unroll
        for (int b = 0; b < NBK; b++) { uint32_t p = 0;
#pragma unroll
            for (int i = 0; i < LW; i++) { const uint32_t y = (ls[b][i] & 0x00ff00ffu) + ((ls[b][i] >> 8) & 0x00ff00ffu); p += (y & 0xffffu) + (y >> 16); }
            const uint32_t own_ = p;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) { const uint32_t y = __shfl_up_sync(0xffffffffu, p, d); if (lane >= d) p += y; }
            p -= own_;
#pragma unroll
            for (int i = 0; i < F::LB; i++) { const uint32_t y = (ls[b][i >> 2] >> (8 * (i & 3))) & 255u; p += y; if (y != 255u) asm volatile("red.shared.xor.b32 [%0],%1;" :: "r"(xpb + b * F::ST * 256 + ((p >> 3) & ~3u)), "r"(1u << (p & 31u)) : "memory"); } } }
    __device__ __forceinline__ void get(int s, uint32_t xpb, gq::W8& a, gq::W8& b) { uint32_t m0, m1; asm volatile("ld.shared.v2.b32 {%0,%1},[%2];" : "=r"(m0), "=r"(m1) : "r"(xpb + s * 256 + lane * 8)); const uint32_t* u = v + (s / F::ST) * NVB * 8 + (s % F::ST) * 14; unpack7(a.v, u, m0); unpack7(b.v, u + 7, m1); }
    __device__ __forceinline__ uint32_t e8(int s, int h) const { const int b = s / F::ST, i = s % F::ST; return ((sc[b][i >> 2] >> (8 * (i & 3) + 4 * h)) & 15u) + SB; }      // not ROW: scale of the lane's group of half h
    __device__ __forceinline__ uint32_t four(int s) const { uint32_t x = (sc[0][s >> 1] >> (16 * (s & 1))) & 0xffffu; x = (x | x << 8) & 0x00ff00ffu; x = (x | x << 4) & 0x0f0f0f0fu; return x + SB * 0x01010101u; }      // ROW: the four scales of row (lane / 4) + 8 (lane & 1)
    __device__ __forceinline__ uint32_t own(int s, int h) const {      // scale of the lane's own group of half h, for both layouts
        if (!F::ROW) return e8(s, h); const uint32_t x = four(s), y = __shfl_xor_sync(0xffffffffu, x, 1); return ((((lane & 1) == h) ? x : y) >> (8 * (lane & 3))) & 255u; }
};
}
