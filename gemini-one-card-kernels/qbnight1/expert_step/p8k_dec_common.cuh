// Shared SM120a (Blackwell) PTX primitives & PAIR8K (BVT v3.3) decode helpers
// for replacement fn[3457] (module-3402, FC1) and fn[3458] (module-3403, FC2).
//
// Features:
//   - SM120a L1::no_allocate + L2::evict_first streaming weight loads (0 L1 pollution)
//   - 8 KiB PAIR8K E4M3xE4M3 pair-LUT loaded via cp.async.cg (128 threads x 4 x 16B)
//   - Native Blackwell cvt.rn.f16x2.e4m3x2 + half2 FMA dot -> FP32
//   - Exact stock SwiGLU cap10, H128, and k32_perm matching fn[3457]/fn[3458] SASS

#pragma once
#include <stdint.h>

static constexpr int P8K_RATE_200 = 1;
static constexpr int P8K_RATE_250 = 3;
static constexpr int P8K_RATE_300 = 5;
static constexpr int P8K_RATE_350 = 6;
static constexpr int P8K_RATE_400 = 7;

template <int RATE> struct P8kRateTraits;
template <> struct P8kRateTraits<P8K_RATE_200> { static constexpr int SB_BYTES = 512;  static constexpr int KSTEP = 4; static constexpr int LBITS = 12; };
template <> struct P8kRateTraits<P8K_RATE_250> { static constexpr int SB_BYTES = 640;  static constexpr int KSTEP = 5; static constexpr int LBITS = 13; };
template <> struct P8kRateTraits<P8K_RATE_300> { static constexpr int SB_BYTES = 768;  static constexpr int KSTEP = 6; static constexpr int LBITS = 14; };
template <> struct P8kRateTraits<P8K_RATE_350> { static constexpr int SB_BYTES = 896;  static constexpr int KSTEP = 7; static constexpr int LBITS = 14; };
template <> struct P8kRateTraits<P8K_RATE_400> { static constexpr int SB_BYTES = 1024; static constexpr int KSTEP = 8; static constexpr int LBITS = 14; };

template <int RATE> struct P8kRaw;
template <> struct P8kRaw<P8K_RATE_200> { uint32_t a0, a1, b0, b1; };
template <> struct P8kRaw<P8K_RATE_250> { uint32_t a0, a1, b0, b1, e16; };
template <> struct P8kRaw<P8K_RATE_300> { uint32_t a0, a1, b0, b1, a2, b2; };
template <> struct P8kRaw<P8K_RATE_350> { uint32_t a0, a1, b0, b1, a2, b2, h16; };
template <> struct P8kRaw<P8K_RATE_400> { uint32_t a0, a1, b0, b1, a2, a3, b2, b3; };

struct P8kExtracted2 {
    uint32_t w0_lo, w0_s3, w1_lo, w1_s3;
};

struct P8kW4 {
    uint32_t w0, w1, w2, w3;
};

#ifdef __CUDACC__

__device__ __forceinline__ uint32_t p8k_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t p8k_l2_evict_first_policy() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

template <int64_t CONST_OFF>
__device__ __forceinline__ void p8k_ld_na_ef_v4_off(
    const uint8_t* base_u, uint32_t lane_off, uint64_t pol,
    uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    asm volatile(
        "{ .reg .u64 p; cvt.u64.u32 p, %5; add.u64 p, %4, p; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [p + %7], %6; }"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
        : "l"(base_u), "r"(lane_off), "l"(pol), "n"(CONST_OFF));
}

template <int64_t CONST_OFF>
__device__ __forceinline__ void p8k_ld_na_ef_v2_off(
    const uint8_t* base_u, uint32_t lane_off, uint64_t pol,
    uint32_t& x, uint32_t& y) {
    asm volatile(
        "{ .reg .u64 p; cvt.u64.u32 p, %3; add.u64 p, %2, p; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [p + %5], %4; }"
        : "=r"(x), "=r"(y)
        : "l"(base_u), "r"(lane_off), "l"(pol), "n"(CONST_OFF));
}

template <int64_t CONST_OFF>
__device__ __forceinline__ uint32_t p8k_ld_na_ef_u32_off(
    const uint8_t* base_u, uint32_t lane_off, uint64_t pol) {
    uint32_t x;
    asm volatile(
        "{ .reg .u64 p; cvt.u64.u32 p, %2; add.u64 p, %1, p; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [p + %4], %3; }"
        : "=r"(x)
        : "l"(base_u), "r"(lane_off), "l"(pol), "n"(CONST_OFF));
    return x;
}

template <int RATE, int64_t CONST_OFF = 0>
__device__ __forceinline__ P8kRaw<RATE> p8k_load_raw_na(
    const uint8_t* sbp_u, int lane, uint64_t pol) {
    P8kRaw<RATE> r;
    const uint32_t l16 = static_cast<uint32_t>(lane << 4);
    if constexpr (RATE == P8K_RATE_200) {
        p8k_ld_na_ef_v4_off<CONST_OFF>(sbp_u, l16, pol, r.a0, r.a1, r.b0, r.b1);
    } else if constexpr (RATE == P8K_RATE_250) {
        p8k_ld_na_ef_v4_off<CONST_OFF>(sbp_u, l16, pol, r.a0, r.a1, r.b0, r.b1);
        r.e16 = p8k_ld_na_ef_u32_off<CONST_OFF + 512>(sbp_u, static_cast<uint32_t>(lane << 2), pol);
    } else if constexpr (RATE == P8K_RATE_300) {
        p8k_ld_na_ef_v4_off<CONST_OFF>(sbp_u, l16, pol, r.a0, r.a1, r.b0, r.b1);
        p8k_ld_na_ef_v2_off<CONST_OFF + 512>(sbp_u, static_cast<uint32_t>(lane << 3), pol, r.a2, r.b2);
    } else if constexpr (RATE == P8K_RATE_350) {
        p8k_ld_na_ef_v4_off<CONST_OFF>(sbp_u, l16, pol, r.a0, r.a1, r.b0, r.b1);
        p8k_ld_na_ef_v2_off<CONST_OFF + 512>(sbp_u, static_cast<uint32_t>(lane << 3), pol, r.a2, r.b2);
        r.h16 = p8k_ld_na_ef_u32_off<CONST_OFF + 768>(sbp_u, static_cast<uint32_t>(lane << 2), pol);
    } else {
        p8k_ld_na_ef_v4_off<CONST_OFF>(sbp_u, l16, pol, r.a0, r.a1, r.b0, r.b1);
        p8k_ld_na_ef_v4_off<CONST_OFF + 512>(sbp_u, l16, pol, r.a2, r.a3, r.b2, r.b3);
    }
    return r;
}

template <int SH>
__device__ __forceinline__ uint32_t p8k_shf_r(uint32_t lo, uint32_t hi) {
    return __funnelshift_r(lo, hi, SH);
}

__device__ __forceinline__ uint32_t p8k_ld_s16(uint32_t s_pair_u32, uint32_t w) {
    uint32_t addr = s_pair_u32 + ((w & 0xFFFu) << 1);
    uint32_t val;
    asm volatile("{ .reg .u16 t; ld.shared.u16 t, [%1]; cvt.u32.u16 %0, t; }"
                 : "=r"(val) : "r"(addr));
    return val;
}

__device__ __forceinline__ uint32_t p8k_xor_sign13(uint32_t p, uint32_t w) {
    uint32_t out;
    asm("{ .reg .s32 sh, m; shl.b32 sh, %2, 19; shr.s32 m, sh, 31; lop3.b32 %0, %1, m, 0x8080, 0x78; }"
        : "=r"(out) : "r"(p), "r"(w));
    return out;
}

__device__ __forceinline__ uint32_t p8k_xor_sign14(uint32_t p, uint32_t w) {
    uint32_t out;
    asm("{ .reg .u32 t, m; bfe.u32 t, %2, 12, 2; mul.lo.u32 m, t, 0x4080; lop3.b32 %0, %1, m, 0x8080, 0x78; }"
        : "=r"(out) : "r"(p), "r"(w));
    return out;
}

template <int RATE, int KS>
__device__ __forceinline__ void p8k_extract_one_row(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t& w_lo, uint32_t& w_s3) {
    if constexpr (RATE == P8K_RATE_200) {
        if constexpr (KS == 0)      w_lo = a0;
        else if constexpr (KS == 1) w_lo = p8k_shf_r<16>(a0, a1);
        else if constexpr (KS == 2) w_lo = a1;
        else                        w_lo = p8k_shf_r<16>(a1, a0);
        w_s3 = w_lo >> 12;
    } else if constexpr (RATE == P8K_RATE_250) {
        if constexpr (KS == 0)      w_lo = a0;
        else if constexpr (KS == 1) w_lo = p8k_shf_r<20>(a0, a1);
        else if constexpr (KS == 2) w_lo = p8k_shf_r<8>(a1, a2);
        else                        w_lo = (a1 >> 28) | (a2 << 4) | (a0 << 20);
        w_s3 = w_lo >> 15;
    } else if constexpr (RATE == P8K_RATE_300) {
        if constexpr (KS == 0)      w_lo = a0;
        else if constexpr (KS == 1) w_lo = p8k_shf_r<24>(a0, a1);
        else if constexpr (KS == 2) w_lo = p8k_shf_r<16>(a1, a2);
        else                        w_lo = p8k_shf_r<8>(a2, a0);
        w_s3 = w_lo >> 18;
    } else if constexpr (RATE == P8K_RATE_350) {
        if constexpr (KS == 0) {
            w_lo = a0;
            w_s3 = p8k_shf_r<21>(a0, a1);
        } else if constexpr (KS == 1) {
            w_lo = p8k_shf_r<28>(a0, a1);
            w_s3 = p8k_shf_r<17>(a1, a2);
        } else if constexpr (KS == 2) {
            w_lo = p8k_shf_r<24>(a1, a2);
            w_s3 = a2 >> 13;
        } else {
            w_lo = (a2 >> 20) | (a3 << 12);
            w_s3 = ((a3 >> 9) & 0x7Fu) | ((a0 & 0x7Fu) << 7);
        }
    } else {
        if constexpr (KS == 0) {
            w_lo = a0; w_s3 = p8k_shf_r<24>(a0, a1);
        } else if constexpr (KS == 1) {
            w_lo = a1; w_s3 = p8k_shf_r<24>(a1, a2);
        } else if constexpr (KS == 2) {
            w_lo = a2; w_s3 = p8k_shf_r<24>(a2, a3);
        } else {
            w_lo = a3; w_s3 = p8k_shf_r<24>(a3, a0);
        }
    }
}

template <int RATE, int KS>
__device__ __forceinline__ P8kExtracted2 p8k_extract_ks(const P8kRaw<RATE>& raw) {
    P8kExtracted2 e;
    if constexpr (RATE == P8K_RATE_200) {
        p8k_extract_one_row<RATE, KS>(raw.a0, raw.a1, 0u, 0u, e.w0_lo, e.w0_s3);
        p8k_extract_one_row<RATE, KS>(raw.b0, raw.b1, 0u, 0u, e.w1_lo, e.w1_s3);
    } else if constexpr (RATE == P8K_RATE_250) {
        uint32_t a2 = raw.e16 & 0xFFFFu;
        uint32_t b2 = raw.e16 >> 16;
        p8k_extract_one_row<RATE, KS>(raw.a0, raw.a1, a2, 0u, e.w0_lo, e.w0_s3);
        p8k_extract_one_row<RATE, KS>(raw.b0, raw.b1, b2, 0u, e.w1_lo, e.w1_s3);
    } else if constexpr (RATE == P8K_RATE_300) {
        p8k_extract_one_row<RATE, KS>(raw.a0, raw.a1, raw.a2, 0u, e.w0_lo, e.w0_s3);
        p8k_extract_one_row<RATE, KS>(raw.b0, raw.b1, raw.b2, 0u, e.w1_lo, e.w1_s3);
    } else if constexpr (RATE == P8K_RATE_350) {
        uint32_t a3 = raw.h16 & 0xFFFFu;
        uint32_t b3 = raw.h16 >> 16;
        p8k_extract_one_row<RATE, KS>(raw.a0, raw.a1, raw.a2, a3, e.w0_lo, e.w0_s3);
        p8k_extract_one_row<RATE, KS>(raw.b0, raw.b1, raw.b2, b3, e.w1_lo, e.w1_s3);
    } else {
        p8k_extract_one_row<RATE, KS>(raw.a0, raw.a1, raw.a2, raw.a3, e.w0_lo, e.w0_s3);
        p8k_extract_one_row<RATE, KS>(raw.b0, raw.b1, raw.b2, raw.b3, e.w1_lo, e.w1_s3);
    }
    return e;
}

template <int RATE>
__device__ __forceinline__ P8kW4 p8k_unpack_4h2(
    uint32_t w_lo, uint32_t w_s3, uint32_t s_pair_u32) {
    constexpr int KSTEP = P8kRateTraits<RATE>::KSTEP;
    constexpr int LBITS = P8kRateTraits<RATE>::LBITS;
    uint32_t w0 = w_lo;
    uint32_t w1 = w_lo >> KSTEP;
    uint32_t w2 = w_lo >> (KSTEP * 2);
    uint32_t w3 = w_s3;
    uint32_t p0 = p8k_ld_s16(s_pair_u32, w0);
    uint32_t p1 = p8k_ld_s16(s_pair_u32, w1);
    uint32_t p2 = p8k_ld_s16(s_pair_u32, w2);
    uint32_t p3 = p8k_ld_s16(s_pair_u32, w3);
    if constexpr (LBITS == 13) {
        p0 = p8k_xor_sign13(p0, w0);
        p1 = p8k_xor_sign13(p1, w1);
        p2 = p8k_xor_sign13(p2, w2);
        p3 = p8k_xor_sign13(p3, w3);
    } else if constexpr (LBITS == 14) {
        p0 = p8k_xor_sign14(p0, w0);
        p1 = p8k_xor_sign14(p1, w1);
        p2 = p8k_xor_sign14(p2, w2);
        p3 = p8k_xor_sign14(p3, w3);
    }
    P8kW4 out;
    asm(
        "{\n\t"
        ".reg .b16 q0, q1, q2, q3;\n\t"
        "cvt.u16.u32 q0, %4;\n\t"
        "cvt.u16.u32 q1, %5;\n\t"
        "cvt.u16.u32 q2, %6;\n\t"
        "cvt.u16.u32 q3, %7;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, q0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, q1;\n\t"
        "cvt.rn.f16x2.e4m3x2 %2, q2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %3, q3;\n\t"
        "}"
        : "=r"(out.w0), "=r"(out.w1), "=r"(out.w2), "=r"(out.w3)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3));
    return out;
}

__device__ __forceinline__ float p8k_h2x4_dot_f32(
    const P8kW4& w, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    float out;
    asm(
        "{\n\t"
        ".reg .b32 acc;\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .f32 f0, f1;\n\t"
        "mul.rn.f16x2 acc, %1, %5;\n\t"
        "fma.rn.f16x2 acc, %2, %6, acc;\n\t"
        "fma.rn.f16x2 acc, %3, %7, acc;\n\t"
        "fma.rn.f16x2 acc, %4, %8, acc;\n\t"
        "mov.b32 {h0, h1}, acc;\n\t"
        "cvt.f32.f16 f0, h0;\n\t"
        "cvt.f32.f16 f1, h1;\n\t"
        "add.f32 %0, f0, f1;\n\t"
        "}"
        : "=f"(out)
        : "r"(w.w0), "r"(w.w1), "r"(w.w2), "r"(w.w3),
          "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    return out;
}

__device__ __forceinline__ void p8k_e4m3x8_to_h2x4(
    uint32_t u4_lo, uint32_t u4_hi,
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
    asm(
        "{\n\t"
        ".reg .b16 a0, a1, a2, a3;\n\t"
        "mov.b32 {a0, a1}, %4;\n\t"
        "mov.b32 {a2, a3}, %5;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, a0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, a1;\n\t"
        "cvt.rn.f16x2.e4m3x2 %2, a2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %3, a3;\n\t"
        "}"
        : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
        : "r"(u4_lo), "r"(u4_hi));
}

__device__ __forceinline__ float p8k_ue8m0_to_f32(uint32_t ue) {
    float out;
    asm("{ .reg .u32 b; shl.b32 b, %1, 23; mov.b32 %0, b; }" : "=f"(out) : "r"(ue));
    return out;
}

__device__ __forceinline__ float p8k_fma_f32(float a, float b, float c) {
    float out;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(out) : "f"(a), "f"(b), "f"(c));
    return out;
}

__device__ __forceinline__ void p8k_cp_async_16b(uint32_t dst_u32, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_u32), "l"(src));
}

__device__ __forceinline__ void p8k_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void p8k_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

__device__ __forceinline__ void p8k_load_lut_128_async(
    uint32_t s_pair_u32, const uint16_t* lut, int tid) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(lut) + (tid << 4);
    const uint32_t dst = s_pair_u32 + static_cast<uint32_t>(tid << 4);
    p8k_cp_async_16b(dst,         src);
    p8k_cp_async_16b(dst + 2048u, src + 2048);
    p8k_cp_async_16b(dst + 4096u, src + 4096);
    p8k_cp_async_16b(dst + 6144u, src + 6144);
    p8k_cp_async_commit();
}

__device__ __forceinline__ float p8k_ld_f16_as_f32(const uint16_t* addr) {
    float out;
    asm("{ .reg .b16 h; ld.global.nc.b16 h, [%1]; cvt.f32.f16 %0, h; }" : "=f"(out) : "l"(addr));
    return out;
}

__device__ __forceinline__ void p8k_st_f16_from_f32(uint16_t* addr, float v) {
    asm volatile("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; st.global.b16 [%0], h; }"
                 :: "l"(addr), "f"(v));
}

__device__ __forceinline__ void p8k_unpack_h2_to_f32x2(uint32_t h2, float& a, float& b) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
        : "=f"(a), "=f"(b) : "r"(h2));
}

__device__ __forceinline__ uint32_t p8k_pack_f32x2_to_h2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

// Exact stock fn[3457] SwiGLU cap10 (fn3457_module-3402.sass 4c00..4cc0).
__device__ __forceinline__ float p8k_silu_cap10(float g) {
    float out;
    asm(
        "{\n\t"
        ".reg .f32 gc, neg_g, ex, den, sig;\n\t"
        "min.f32 gc, %1, 0f41200000;\n\t"
        "mul.f32 neg_g, gc, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 ex, neg_g;\n\t"
        "add.f32 den, ex, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 sig, den;\n\t"
        "mul.f32 %0, gc, sig;\n\t"
        "}"
        : "=f"(out) : "f"(g));
    return out;
}

__device__ __forceinline__ float p8k_clamp10(float u) {
    float out;
    asm("{ .reg .f32 t; min.f32 t, %1, 0f41200000; max.f32 %0, t, 0fC1200000; }"
        : "=f"(out) : "f"(u));
    return out;
}

__device__ __forceinline__ void p8k_had128_warp4(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int sh = 0; sh < 5; ++sh) {
        const int m = 1 << sh;
        float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, m);
        if ((lane & m) != 0) {
            v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
        } else {
            v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
        }
    }
    const float inv = 0.08838834613561630249f;  // exact 0x3db504f3 in stock fn[3458] SASS
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
}

__device__ __forceinline__ void p8k_k32_perm_warp4(
    float& p0, float& p1, float& p2, float& p3, int lane) {
    const int block = lane >> 3;
    const int word = lane & 7;
    const int src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1));
    const int src_hi = src_lo | 2;
    float u0 = __shfl_sync(0xffffffffu, p0, src_lo);
    float u1 = __shfl_sync(0xffffffffu, p1, src_lo);
    float u2 = __shfl_sync(0xffffffffu, p2, src_lo);
    float u3 = __shfl_sync(0xffffffffu, p3, src_lo);
    float v0 = __shfl_sync(0xffffffffu, p0, src_hi);
    float v1 = __shfl_sync(0xffffffffu, p1, src_hi);
    float v2 = __shfl_sync(0xffffffffu, p2, src_hi);
    float v3 = __shfl_sync(0xffffffffu, p3, src_hi);
    if ((word & 2) != 0) {
        p0 = u2; p1 = u3; p2 = v2; p3 = v3;
    } else {
        p0 = u0; p1 = u1; p2 = v0; p3 = v1;
    }
}

#endif  // __CUDACC__
