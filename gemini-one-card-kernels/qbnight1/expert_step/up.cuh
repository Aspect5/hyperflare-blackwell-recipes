// Inner products adapted from dec_w1_fast.cu
namespace few::up {
static constexpr int kExperts = 384;
static constexpr int kTopk = 6;
static constexpr int kHidden = 5120;
static constexpr int kInter = 1152;
static constexpr int kNK128 = kHidden / 128;      // 40
static constexpr int kNK32 = kHidden / 32;        // 160
static constexpr int kNN16Half = kInter / 16;     // 72

template <int RATE, int KS, bool PREFETCH_NEXT>
__device__ __forceinline__ void dec_w1_step_c1(
    float& acc0,
    float& acc1,
    P8kRaw<RATE>& raw,
    const uint8_t* ptr_nxt,
    const uint8_t* a_k128,
    uint32_t sf4,
    uint32_t s_pair_u32,
    int lane,
    int t_in_4,
    uint64_t pol) {
    const P8kExtracted2 e = p8k_extract_ks<RATE, KS>(raw);
    if constexpr (KS == 3 && PREFETCH_NEXT) {
        raw = p8k_load_raw_na<RATE, 0>(ptr_nxt, lane, pol);
    }
    const int x_off = (KS << 5) + (t_in_4 << 2);
    const uint32_t u4_lo = __ldg(reinterpret_cast<const uint32_t*>(a_k128 + x_off));
    const uint32_t u4_hi = __ldg(reinterpret_cast<const uint32_t*>(a_k128 + x_off + 16));
    uint32_t x0, x1, x2, x3;
    p8k_e4m3x8_to_h2x4(u4_lo, u4_hi, x0, x1, x2, x3);
    const float sa = p8k_ue8m0_to_f32((sf4 >> (KS * 8)) & 0xFFu);
    acc0 = p8k_fma_f32(
        p8k_h2x4_dot_f32(few::pair::decode<RATE>(e.w0_lo, e.w0_s3, s_pair_u32), x0, x1, x2, x3),
        sa, acc0);
    acc1 = p8k_fma_f32(
        p8k_h2x4_dot_f32(few::pair::decode<RATE>(e.w1_lo, e.w1_s3, s_pair_u32), x0, x1, x2, x3),
        sa, acc1);
}

template <int RATE>
__device__ __forceinline__ void dec_w1_kloop_c1(
    float& acc0,
    float& acc1,
    const uint8_t* base_sb,
    const uint8_t* a_tok,
    const uint8_t* sf_tok,
    uint32_t s_pair_u32,
    int k_half,
    int lane,
    int t_in_4,
    uint64_t pol,
    bool lut_already_synced) {
    constexpr int64_t SB = P8kRateTraits<RATE>::SB_BYTES;
    const uint8_t* ptr = base_sb + static_cast<int64_t>(k_half) * SB;
    // Prefetch k128=k_half BEFORE LUT barrier so DRAM latency overlaps cp.async!
    P8kRaw<RATE> raw = p8k_load_raw_na<RATE, 0>(ptr, lane, pol);
    if (!lut_already_synced) {
        /* ordinary stores ordered by the following barrier */
        __syncthreads();
    }

    const uint8_t* a_cur = a_tok + (k_half << 7);
    const uint8_t* sf_cur = sf_tok + (k_half << 2);

    #pragma unroll 1
    for (int it = 0; it < (kNK128 / 2) - 1; ++it) {
        ptr += 2 * SB;
        const uint32_t sf4 = __ldg(reinterpret_cast<const uint32_t*>(sf_cur));
        dec_w1_step_c1<RATE, 0, true>(acc0, acc1, raw, ptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
        dec_w1_step_c1<RATE, 1, true>(acc0, acc1, raw, ptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
        dec_w1_step_c1<RATE, 2, true>(acc0, acc1, raw, ptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
        dec_w1_step_c1<RATE, 3, true>(acc0, acc1, raw, ptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
        a_cur += 256;
        sf_cur += 8;
    }

    const uint32_t sf4 = __ldg(reinterpret_cast<const uint32_t*>(sf_cur));
    dec_w1_step_c1<RATE, 0, false>(acc0, acc1, raw, nullptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
    dec_w1_step_c1<RATE, 1, false>(acc0, acc1, raw, nullptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
    dec_w1_step_c1<RATE, 2, false>(acc0, acc1, raw, nullptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
    dec_w1_step_c1<RATE, 3, false>(acc0, acc1, raw, nullptr, a_cur, sf4, s_pair_u32, lane, t_in_4, pol);
}

__device__ __forceinline__ void dec_w1_dot_tok(
    float& a0,
    float& a1,
    const P8kW4& w0,
    const P8kW4& w1,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    int tok,
    int k32,
    int t4_off) {
    const uint8_t* ap = packed_a + static_cast<int64_t>(tok) * kHidden + (k32 << 5) + t4_off;
    uint32_t x0, x1, x2, x3;
    p8k_e4m3x8_to_h2x4(
        __ldg(reinterpret_cast<const uint32_t*>(ap)),
        __ldg(reinterpret_cast<const uint32_t*>(ap + 16)),
        x0, x1, x2, x3);
    const float sa = p8k_ue8m0_to_f32(
        static_cast<uint32_t>(__ldg(scale_flat + static_cast<int64_t>(tok) * kNK32 + k32)));
    a0 = p8k_fma_f32(p8k_h2x4_dot_f32(w0, x0, x1, x2, x3), sa, a0);
    a1 = p8k_fma_f32(p8k_h2x4_dot_f32(w1, x0, x1, x2, x3), sa, a1);
}

template <int RATE, int KS>
__device__ __forceinline__ void dec_w1_step_multi(
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13,
    P8kRaw<RATE>& raw,
    const uint8_t* ptr_nxt,
    bool do_prefetch,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* s_tchunk,
    int c,
    int k128,
    uint32_t s_pair_u32,
    int lane,
    int t4_off,
    uint64_t pol) {
    const P8kExtracted2 e = p8k_extract_ks<RATE, KS>(raw);
    if constexpr (KS == 3) {
        if (do_prefetch) {
            raw = p8k_load_raw_na<RATE, 0>(ptr_nxt, lane, pol);
        }
    }
    const P8kW4 w0 = few::pair::decode<RATE>(e.w0_lo, e.w0_s3, s_pair_u32);
    const P8kW4 w1 = few::pair::decode<RATE>(e.w1_lo, e.w1_s3, s_pair_u32);
    const int k32 = (k128 << 2) + KS;

    dec_w1_dot_tok(a00, a10, w0, w1, packed_a, scale_flat, s_tchunk[0], k32, t4_off);
    dec_w1_dot_tok(a01, a11, w0, w1, packed_a, scale_flat, s_tchunk[1], k32, t4_off);
    if (c > 2) dec_w1_dot_tok(a02, a12, w0, w1, packed_a, scale_flat, s_tchunk[2], k32, t4_off);
    if (c > 3) dec_w1_dot_tok(a03, a13, w0, w1, packed_a, scale_flat, s_tchunk[3], k32, t4_off);
}

template <int RATE>
__device__ __forceinline__ void dec_w1_kloop_multi(
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13,
    const uint8_t* base_sb,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* s_tchunk,
    int c,
    uint32_t s_pair_u32,
    int k_half,
    int lane,
    int t_in_4,
    uint64_t pol,
    bool lut_already_synced) {
    constexpr int64_t SB = P8kRateTraits<RATE>::SB_BYTES;
    const uint8_t* ptr = base_sb + static_cast<int64_t>(k_half) * SB;
    P8kRaw<RATE> raw = p8k_load_raw_na<RATE, 0>(ptr, lane, pol);
    if (!lut_already_synced) {
        /* ordinary stores ordered by the following barrier */
        __syncthreads();
    }

    const int t4_off = t_in_4 << 2;
    int k128 = k_half;
    #pragma unroll 1
    for (int it = 0; it < (kNK128 / 2); ++it) {
        const bool do_pf = (it + 1 < (kNK128 / 2));
        ptr += 2 * SB;
        dec_w1_step_multi<RATE, 0>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, packed_a, scale_flat, s_tchunk, c, k128, s_pair_u32, lane, t4_off, pol);
        dec_w1_step_multi<RATE, 1>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, packed_a, scale_flat, s_tchunk, c, k128, s_pair_u32, lane, t4_off, pol);
        dec_w1_step_multi<RATE, 2>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, packed_a, scale_flat, s_tchunk, c, k128, s_pair_u32, lane, t4_off, pol);
        dec_w1_step_multi<RATE, 3>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, packed_a, scale_flat, s_tchunk, c, k128, s_pair_u32, lane, t4_off, pol);
        k128 += 2;
    }
}

__device__ __forceinline__ void dec_w1_reduce_store(
    float (&s_part)[4][64], int slot, int warp, int r_in_8, int t_in_4, float acc0, float acc1) {
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (t_in_4 == 0) {
        s_part[slot][warp * 16 + r_in_8] = acc0;
        s_part[slot][warp * 16 + r_in_8 + 8] = acc1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) few_up(
    const uint8_t* codes,
    const int64_t* offs_a,
    const uint8_t* rates_a,
    const uint16_t* scales_a,
    const uint16_t* lut_a,
    const int64_t* offs_b,
    const uint8_t* rates_b,
    const uint16_t* scales_b,
    const uint16_t* lut_b,
    const uint8_t* __restrict__ packed_a, const uint8_t* __restrict__ scale_flat,
    int phase) {
    __shared__ alignas(16) uint32_t s_pair[4096];
    __shared__ alignas(16) float s_part[4][64];
    __shared__ alignas(16) int32_t s_rchunk[4];
    __shared__ alignas(16) int32_t s_tchunk[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int n_rep = kNN16Half / static_cast<int>(gridDim.x);

    const int total = int(gridDim.y);
    const bool adjacent = total <= 24 && (total & 1) == 0;
    const int serial = int(blockIdx.y) + total * int(blockIdx.z);
    const int route = few::gate_route(adjacent ? serial >> 1 : int(blockIdx.y),phase);
    if (route < 0) return;
    const Job job = work[route];
    if (!job.members || job.phase != phase) return;
    const int eid = job.expert;
    const bool right = adjacent ? (serial & 1) != 0 : blockIdx.z != 0;
    const uint16_t* lut = right ? lut_b : lut_a;
    auto* d_act_raw = intermediate[int(right)];
    const uint8_t* w1_codes = codes;
    const auto* w1_offs = right ? offs_b : offs_a;
    const auto* w1_rates = right ? rates_b : rates_a;
    const auto* w1_scales = right ? scales_b : scales_a;
    const uint32_t s_pair_u32 = p8k_smem_u32(s_pair);
    few::pair::expand(s_pair, lut, tid);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_8 = lane >> 2;
    const int t_in_4 = lane & 3;
    const int is_up = warp >> 1;
    const int k_half = warp & 1;
    const uint64_t pol = p8k_l2_evict_first_policy();

    const int rate = static_cast<int>(__ldg(&w1_rates[eid]));
    const uint8_t* w1_base_e = w1_codes + __ldg(&w1_offs[eid]);
    const int64_t sb_bytes =
        (rate == P8K_RATE_200) ? 512 :
        (rate == P8K_RATE_250) ? 640 :
        (rate == P8K_RATE_300) ? 768 :
        (rate == P8K_RATE_350) ? 896 :
        (rate == P8K_RATE_400) ? 1024 : 0;
    const int64_t sb_stride = static_cast<int64_t>(kNK128) * sb_bytes;

    bool lut_synced = false;
    if (!sb_bytes) __trap();
    Mask remaining = job.members;
    while (remaining) {
        int r0, r1 = 0, r2 = 0, r3 = 0;
        const int c = chunk(remaining, r0, r1, r2, r3);


        if (tid == 0) {
            s_rchunk[0] = r0; s_tchunk[0] = r0 / kTopk;
            if (c > 1) {
                s_rchunk[1] = r1; s_tchunk[1] = r1 / kTopk;
                s_rchunk[2] = r2; s_tchunk[2] = r2 / kTopk;
                s_rchunk[3] = r3; s_tchunk[3] = r3 / kTopk;
            }
        }
        if (lut_synced) {
            __syncthreads();
        }

        for (int rep = 0; rep < n_rep; ++rep) {
            const int n16_idx = bidx * n_rep + rep;
            const int n16_tot = is_up ? (kNN16Half + n16_idx) : n16_idx;
            const uint8_t* base_sb = w1_base_e + static_cast<int64_t>(n16_tot) * sb_stride;

            if (c == 1) {
                float acc0 = 0.0f, acc1 = 0.0f;
                const int rr = (!lut_synced) ? route : s_rchunk[0];
                const int tok0 = rr / kTopk;
                const uint8_t* a_tok = packed_a + static_cast<int64_t>(tok0) * kHidden;
                const uint8_t* sf_tok = scale_flat + static_cast<int64_t>(tok0) * kNK32;
                if (rate == P8K_RATE_200) {
                    dec_w1_kloop_c1<P8K_RATE_200>(acc0, acc1, base_sb, a_tok, sf_tok, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_250) {
                    dec_w1_kloop_c1<P8K_RATE_250>(acc0, acc1, base_sb, a_tok, sf_tok, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_300) {
                    dec_w1_kloop_c1<P8K_RATE_300>(acc0, acc1, base_sb, a_tok, sf_tok, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_350) {
                    dec_w1_kloop_c1<P8K_RATE_350>(acc0, acc1, base_sb, a_tok, sf_tok, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_400) {
                    dec_w1_kloop_c1<P8K_RATE_400>(acc0, acc1, base_sb, a_tok, sf_tok, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (!lut_synced) {
                    /* ordinary stores ordered by the following barrier */
                    __syncthreads();
                }
                lut_synced = true;

                dec_w1_reduce_store(s_part, 0, warp, r_in_8, t_in_4, acc0, acc1);
                __syncthreads();
                if (tid < 16) {
                    const uint16_t* rs_base = w1_scales + static_cast<int64_t>(eid) * (2 * kInter);
                    const int col = (n16_idx << 4) + tid;
                    const float rsg = p8k_ld_f16_as_f32(rs_base + col);
                    const float rsu = p8k_ld_f16_as_f32(rs_base + kInter + col);
                    const float g = (s_part[0][tid] + s_part[0][16 + tid]) * rsg;
                    const float u = (s_part[0][32 + tid] + s_part[0][48 + tid]) * rsu;
                    const float y = p8k_clamp10(u) * p8k_silu_cap10(g);
                    p8k_st_f16_from_f32(
                        d_act_raw + static_cast<int64_t>(s_rchunk[0]) * kInter + col, y);
                }
                __syncthreads();
            } else {
                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                if (rate == P8K_RATE_200) {
                    dec_w1_kloop_multi<P8K_RATE_200>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, packed_a, scale_flat, s_tchunk, c, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_250) {
                    dec_w1_kloop_multi<P8K_RATE_250>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, packed_a, scale_flat, s_tchunk, c, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_300) {
                    dec_w1_kloop_multi<P8K_RATE_300>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, packed_a, scale_flat, s_tchunk, c, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_350) {
                    dec_w1_kloop_multi<P8K_RATE_350>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, packed_a, scale_flat, s_tchunk, c, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (rate == P8K_RATE_400) {
                    dec_w1_kloop_multi<P8K_RATE_400>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, packed_a, scale_flat, s_tchunk, c, s_pair_u32, k_half, lane, t_in_4, pol, lut_synced);
                } else if (!lut_synced) {
                    /* ordinary stores ordered by the following barrier */
                    __syncthreads();
                }
                lut_synced = true;

                dec_w1_reduce_store(s_part, 0, warp, r_in_8, t_in_4, a00, a10);
                dec_w1_reduce_store(s_part, 1, warp, r_in_8, t_in_4, a01, a11);
                if (c > 2) dec_w1_reduce_store(s_part, 2, warp, r_in_8, t_in_4, a02, a12);
                if (c > 3) dec_w1_reduce_store(s_part, 3, warp, r_in_8, t_in_4, a03, a13);
                __syncthreads();

                if (tid < (c << 4)) {
                    const uint16_t* rs_base = w1_scales + static_cast<int64_t>(eid) * (2 * kInter);
                    const int i = tid >> 4;
                    const int loc = tid & 15;
                    const int col = (n16_idx << 4) + loc;
                    const float rsg = p8k_ld_f16_as_f32(rs_base + col);
                    const float rsu = p8k_ld_f16_as_f32(rs_base + kInter + col);
                    const float g = (s_part[i][loc] + s_part[i][16 + loc]) * rsg;
                    const float u = (s_part[i][32 + loc] + s_part[i][48 + loc]) * rsu;
                    const float y = p8k_clamp10(u) * p8k_silu_cap10(g);
                    p8k_st_f16_from_f32(
                        d_act_raw + static_cast<int64_t>(s_rchunk[i]) * kInter + col, y);
                }
                __syncthreads();
            }
        }
    }

}
} // namespace few::up
