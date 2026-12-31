
// For 40-column launches, a masked or duplicate route leaves 40 whole CTAs free
// per shard. Assign those CTAs to the largest leaders. Each of the two halves
// gets one of the two original 64-column tiles for every x. No extra writer.
namespace few {
__device__ __forceinline__ int down_route(int rank, int phase, int& repetitions, int& offset) {
    if (gridDim.y > 24u) return rank;
    const unsigned lane = threadIdx.x & 31u;
    Mask active = 0;
    if (lane < gridDim.y) {
        const Job j = work[lane];
        if (j.phase == phase) active = j.members;
    }
    const int size = __popcll(active);
    const unsigned wide = __ballot_sync(0xffffffffu, size > 2);
    const unsigned pair = __ballot_sync(0xffffffffu, size == 2);
    const unsigned one = __ballot_sync(0xffffffffu, size == 1);
    const int n = __popc(wide);
    const int m = __popc(pair);
    const int jobs = n + m + __popc(one);
    const int spare = int(gridDim.y) - jobs;
    const int split = gridDim.x == 40u ? min(jobs,spare) : 0;
    if (rank >= jobs + split) return -1;
    if (rank < 2 * split) {
        repetitions = 1;
        offset = rank & 1;
        rank >>= 1;
    } else {
        rank -= split;
    }
    const int pos = rank < n ? rank : rank < n + m ? rank - n : rank - n - m;
    const unsigned bits = rank < n ? wide : rank < n + m ? pair : one;
    return static_cast<int>(__fns(bits,0,pos+1));
}
}
// Inner products adapted from dec_w2_fast.cu
namespace few::down {
static constexpr int kExperts = 384;
static constexpr int kInter = 1152;
static constexpr int kHidden = 5120;
static constexpr int kNK128 = kInter / 128;      // 9
static constexpr int kNN64 = kHidden / 64;       // 80

template <int RATE, int KS, bool PREFETCH_NEXT>
__device__ __forceinline__ void dec_w2_step_c1(
    float& acc0,
    float& acc1,
    P8kRaw<RATE>& raw,
    const uint8_t* ptr_nxt,
    uint32_t sx_k128_u32,
    uint32_t s_pair_u32,
    int lane,
    uint64_t pol) {
    const P8kExtracted2 e = p8k_extract_ks<RATE, KS>(raw);
    if constexpr (KS == 3 && PREFETCH_NEXT) {
        raw = p8k_load_raw_na<RATE, 0>(ptr_nxt, lane, pol);
    }
    uint32_t x0, x1, x2, x3;
    const uint32_t xb0 = sx_k128_u32 + static_cast<uint32_t>(KS << 6);
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(x0), "=r"(x1) : "r"(xb0));
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(x2), "=r"(x3) : "r"(xb0 + 32u));
    const P8kW4 w0 = p8k_unpack_4h2<RATE>(e.w0_lo, e.w0_s3, s_pair_u32);
    acc0 += p8k_h2x4_dot_f32(w0, x0, x1, x2, x3);
    const P8kW4 w1 = p8k_unpack_4h2<RATE>(e.w1_lo, e.w1_s3, s_pair_u32);
    acc1 += p8k_h2x4_dot_f32(w1, x0, x1, x2, x3);
}

template <int RATE>
__device__ __forceinline__ void dec_w2_kloop_c1(
    float& acc0,
    float& acc1,
    const uint8_t* base_sb,
    uint32_t sx0_lane_u32,
    uint32_t s_pair_u32,
    int lane,
    uint64_t pol,
    bool chunk_synced) {
    constexpr int64_t SB = P8kRateTraits<RATE>::SB_BYTES;
    const uint8_t* ptr = base_sb;
    P8kRaw<RATE> raw = p8k_load_raw_na<RATE, 0>(ptr, lane, pol);
    if (!chunk_synced) {
        p8k_cp_async_wait<0>();
        __syncthreads();
    }

    uint32_t sx_cur = sx0_lane_u32;
    #pragma unroll 1
    for (int k128 = 0; k128 < kNK128 - 1; ++k128) {
        ptr += SB;
        dec_w2_step_c1<RATE, 0, true>(acc0, acc1, raw, ptr, sx_cur, s_pair_u32, lane, pol);
        dec_w2_step_c1<RATE, 1, true>(acc0, acc1, raw, ptr, sx_cur, s_pair_u32, lane, pol);
        dec_w2_step_c1<RATE, 2, true>(acc0, acc1, raw, ptr, sx_cur, s_pair_u32, lane, pol);
        dec_w2_step_c1<RATE, 3, true>(acc0, acc1, raw, ptr, sx_cur, s_pair_u32, lane, pol);
        sx_cur += 256u;
    }

    dec_w2_step_c1<RATE, 0, false>(acc0, acc1, raw, nullptr, sx_cur, s_pair_u32, lane, pol);
    dec_w2_step_c1<RATE, 1, false>(acc0, acc1, raw, nullptr, sx_cur, s_pair_u32, lane, pol);
    dec_w2_step_c1<RATE, 2, false>(acc0, acc1, raw, nullptr, sx_cur, s_pair_u32, lane, pol);
    dec_w2_step_c1<RATE, 3, false>(acc0, acc1, raw, nullptr, sx_cur, s_pair_u32, lane, pol);
}

__device__ __forceinline__ void dec_w2_dot_one_slot(
    float& a0, float& a1, const P8kW4& w0, const P8kW4& w1, uint32_t addr) {
    uint32_t x0, x1, x2, x3;
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(x0), "=r"(x1) : "r"(addr));
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(x2), "=r"(x3) : "r"(addr + 32u));
    a0 += p8k_h2x4_dot_f32(w0, x0, x1, x2, x3);
    a1 += p8k_h2x4_dot_f32(w1, x0, x1, x2, x3);
}

template <int RATE, int KS>
__device__ __forceinline__ void dec_w2_step_multi(
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13,
    P8kRaw<RATE>& raw,
    const uint8_t* ptr_nxt,
    bool do_prefetch,
    uint32_t sx_k128_u32,
    int c,
    uint32_t s_pair_u32,
    int lane,
    uint64_t pol) {
    const P8kExtracted2 e = p8k_extract_ks<RATE, KS>(raw);
    if constexpr (KS == 3) {
        if (do_prefetch) {
            raw = p8k_load_raw_na<RATE, 0>(ptr_nxt, lane, pol);
        }
    }
    const P8kW4 w0 = p8k_unpack_4h2<RATE>(e.w0_lo, e.w0_s3, s_pair_u32);
    const P8kW4 w1 = p8k_unpack_4h2<RATE>(e.w1_lo, e.w1_s3, s_pair_u32);
    const uint32_t xb0 = sx_k128_u32 + static_cast<uint32_t>(KS << 6);

    dec_w2_dot_one_slot(a00, a10, w0, w1, xb0);
    dec_w2_dot_one_slot(a01, a11, w0, w1, xb0 + 2304u);
    if (c > 2) dec_w2_dot_one_slot(a02, a12, w0, w1, xb0 + 4608u);
    if (c > 3) dec_w2_dot_one_slot(a03, a13, w0, w1, xb0 + 6912u);
}

template <int RATE>
__device__ __forceinline__ void dec_w2_kloop_multi(
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13,
    const uint8_t* base_sb,
    uint32_t sx0_lane_u32,
    int c,
    uint32_t s_pair_u32,
    int lane,
    uint64_t pol,
    bool chunk_synced) {
    constexpr int64_t SB = P8kRateTraits<RATE>::SB_BYTES;
    const uint8_t* ptr = base_sb;
    P8kRaw<RATE> raw = p8k_load_raw_na<RATE, 0>(ptr, lane, pol);
    if (!chunk_synced) {
        p8k_cp_async_wait<0>();
        __syncthreads();
    }

    uint32_t sx_cur = sx0_lane_u32;
    #pragma unroll 1
    for (int k128 = 0; k128 < kNK128; ++k128) {
        const bool do_pf = (k128 + 1 < kNK128);
        ptr += SB;
        dec_w2_step_multi<RATE, 0>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, sx_cur, c, s_pair_u32, lane, pol);
        dec_w2_step_multi<RATE, 1>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, sx_cur, c, s_pair_u32, lane, pol);
        dec_w2_step_multi<RATE, 2>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, sx_cur, c, s_pair_u32, lane, pol);
        dec_w2_step_multi<RATE, 3>(a00, a01, a02, a03, a10, a11, a12, a13, raw, ptr, do_pf, sx_cur, c, s_pair_u32, lane, pol);
        sx_cur += 256u;
    }
}

__device__ __forceinline__ void dec_w2_reduce_write(
    uint16_t* __restrict__ routes_out, int route_id, int c0, int c1, int t_in_4,
    float acc0, float acc1, float rs0, float rs1) {
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (t_in_4 == 0) {
        uint16_t* ob = routes_out + static_cast<int64_t>(route_id) * kHidden;
        p8k_st_f16_from_f32(ob + c0, acc0 * rs0);
        p8k_st_f16_from_f32(ob + c1, acc1 * rs1);
    }
}

#ifndef DEC_W2_MIN_CTAS
#define DEC_W2_MIN_CTAS 8
#endif

extern "C" __global__ void __launch_bounds__(128, 8) few_down(
    const uint8_t* codes,
    const int64_t* offs_a,
    const uint8_t* rates_a,
    const uint16_t* scales_a,
    const uint16_t* lut_a,
    const int64_t* offs_b,
    const uint8_t* rates_b,
    const uint16_t* scales_b,
    const uint16_t* lut_b,
    uint16_t* __restrict__ first_output,
    int phase) {
    __shared__ alignas(16) uint16_t s_pair[4096];
    __shared__ alignas(16) uint32_t s_x_h2[4][576];
    __shared__ alignas(16) int32_t s_rchunk[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int stride = kNN64 / static_cast<int>(gridDim.x);
    int n_rep = stride;
    int offset = 0;

    const int total = int(gridDim.y);
    const bool adjacent = total <= 24 && (total & 1) == 0;
    const int serial = int(blockIdx.y) + total * int(blockIdx.z);
    const int route = few::down_route(adjacent ? serial >> 1 : int(blockIdx.y),phase,n_rep,offset);
    if (route < 0) return;
    const Job job = work[route];
    if (!job.members || job.phase != phase) return;
    const int eid = job.expert;
    const bool right = adjacent ? (serial & 1) != 0 : blockIdx.z != 0;
    const uint16_t* lut = right ? lut_b : lut_a;
    auto* d_act_raw = intermediate[int(right)];
    uint16_t* routes_out = right ? second : first_output;
    const uint8_t* w2_codes = codes;
    const auto* w2_offs = right ? offs_b : offs_a;
    const auto* w2_rates = right ? rates_b : rates_a;
    const auto* w2_scales = right ? scales_b : scales_a;
    const uint32_t s_pair_u32 = p8k_smem_u32(s_pair);
    const uint32_t s_x_base_u32 = p8k_smem_u32(s_x_h2);
    p8k_load_lut_128_async(s_pair_u32, lut, tid);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_8 = lane >> 2;
    const int t_in_4 = lane & 3;
    const uint32_t sx0_lane_u32 = s_x_base_u32 + static_cast<uint32_t>(t_in_4 << 3);
    const uint64_t pol = p8k_l2_evict_first_policy();

    const int rate = static_cast<int>(__ldg(&w2_rates[eid]));
    const int64_t e_off = __ldg(&w2_offs[eid]);
    const uint8_t* w2_base_e = w2_codes + e_off;
    const uint16_t* rs_base = w2_scales + static_cast<int64_t>(eid) * kHidden;

    int64_t sb_bytes = 0;
    if (rate == P8K_RATE_200)      sb_bytes = 512;
    else if (rate == P8K_RATE_250) sb_bytes = 640;
    else if (rate == P8K_RATE_300) sb_bytes = 768;
    else if (rate == P8K_RATE_350) sb_bytes = 896;
    else if (rate == P8K_RATE_400) sb_bytes = 1024;
    const int64_t sb_stride = static_cast<int64_t>(kNK128) * sb_bytes;

    if (!sb_bytes) __trap();
    Mask remaining = job.members;
    bool first_chunk = true;
    while (remaining) {
        int r0, r1 = 0, r2 = 0, r3 = 0;
        const int c = chunk(remaining, r0, r1, r2, r3);


        if (!first_chunk) {
            __syncthreads();
        }
        if (c > 1) {
            if (tid == 0) {
                s_rchunk[0] = r0; s_rchunk[1] = r1;
                s_rchunk[2] = r2; s_rchunk[3] = r3;
            }
            __syncthreads();
        }

        // Load-balanced H128 + k32_perm across all 4 warps, OVERLAPPED with s_pair cp.async!
        const int total_blks = c * kNK128;
        for (int bf = warp; bf < total_blks; bf += 4) {
            const int slot = bf / kNK128;
            const int blk = bf - slot * kNK128;
            const int col = (blk << 7) + (lane << 2);
            const int r_id = (c == 1) ? r0 : s_rchunk[slot];
            const uint2 raw_h4 = __ldg(reinterpret_cast<const uint2*>(
                d_act_raw + static_cast<int64_t>(r_id) * kInter + col));
            float v0, v1, v2, v3;
            p8k_unpack_h2_to_f32x2(raw_h4.x, v0, v1);
            p8k_unpack_h2_to_f32x2(raw_h4.y, v2, v3);
            p8k_had128_warp4(v0, v1, v2, v3, lane);
            p8k_k32_perm_warp4(v0, v1, v2, v3, lane);
            const uint32_t p0 = p8k_pack_f32x2_to_h2(v0, v1);
            const uint32_t p1 = p8k_pack_f32x2_to_h2(v2, v3);
            const uint32_t dst = s_x_base_u32 + static_cast<uint32_t>(slot * 2304 + (col << 1));
            asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(dst), "r"(p0), "r"(p1));
        }

        bool chunk_synced = false;

        for (int rep = 0; rep < n_rep; ++rep) {
            const int n64_idx = bidx * stride + offset + rep;
            const int n16_tot = (n64_idx << 2) + warp;
            const uint8_t* base_sb = w2_base_e + static_cast<int64_t>(n16_tot) * sb_stride;
            const int c0 = (n16_tot << 4) + r_in_8;
            const int c1 = c0 + 8;

            if (c == 1) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (rate == P8K_RATE_200) {
                    dec_w2_kloop_c1<P8K_RATE_200>(acc0, acc1, base_sb, sx0_lane_u32, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_250) {
                    dec_w2_kloop_c1<P8K_RATE_250>(acc0, acc1, base_sb, sx0_lane_u32, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_300) {
                    dec_w2_kloop_c1<P8K_RATE_300>(acc0, acc1, base_sb, sx0_lane_u32, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_350) {
                    dec_w2_kloop_c1<P8K_RATE_350>(acc0, acc1, base_sb, sx0_lane_u32, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_400) {
                    dec_w2_kloop_c1<P8K_RATE_400>(acc0, acc1, base_sb, sx0_lane_u32, s_pair_u32, lane, pol, chunk_synced);
                } else if (!chunk_synced) {
                    p8k_cp_async_wait<0>();
                    __syncthreads();
                }
                chunk_synced = true;

                float rs0 = 0.0f, rs1 = 0.0f;
                if (t_in_4 == 0) {
                    rs0 = p8k_ld_f16_as_f32(rs_base + c0);
                    rs1 = p8k_ld_f16_as_f32(rs_base + c1);
                }
                dec_w2_reduce_write(routes_out, r0, c0, c1, t_in_4, acc0, acc1, rs0, rs1);
            } else {
                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                if (rate == P8K_RATE_200) {
                    dec_w2_kloop_multi<P8K_RATE_200>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, sx0_lane_u32, c, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_250) {
                    dec_w2_kloop_multi<P8K_RATE_250>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, sx0_lane_u32, c, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_300) {
                    dec_w2_kloop_multi<P8K_RATE_300>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, sx0_lane_u32, c, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_350) {
                    dec_w2_kloop_multi<P8K_RATE_350>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, sx0_lane_u32, c, s_pair_u32, lane, pol, chunk_synced);
                } else if (rate == P8K_RATE_400) {
                    dec_w2_kloop_multi<P8K_RATE_400>(a00, a01, a02, a03, a10, a11, a12, a13, base_sb, sx0_lane_u32, c, s_pair_u32, lane, pol, chunk_synced);
                } else if (!chunk_synced) {
                    p8k_cp_async_wait<0>();
                    __syncthreads();
                }
                chunk_synced = true;

                float rs0 = 0.0f, rs1 = 0.0f;
                if (t_in_4 == 0) {
                    rs0 = p8k_ld_f16_as_f32(rs_base + c0);
                    rs1 = p8k_ld_f16_as_f32(rs_base + c1);
                }
                dec_w2_reduce_write(routes_out, r0, c0, c1, t_in_4, a00, a10, rs0, rs1);
                dec_w2_reduce_write(routes_out, r1, c0, c1, t_in_4, a01, a11, rs0, rs1);
                if (c > 2) dec_w2_reduce_write(routes_out, r2, c0, c1, t_in_4, a02, a12, rs0, rs1);
                if (c > 3) dec_w2_reduce_write(routes_out, r3, c0, c1, t_in_4, a03, a13, rs0, rs1);
            }
        }
        first_chunk = false;
    }

    __syncthreads();
}
} // namespace few::down
