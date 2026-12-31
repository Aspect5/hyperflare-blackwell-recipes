// x_hcs: the expert sum (package module-1321: weighted sum of a row's six expert outputs, Hadamard transform over 512 columns, bf16) and x_hca (hc8.cu) in one launch.
// A block has 1,024 columns = two transforms of four warps; the threads keep the same columns through both parts, so the sum goes from one part to the other in registers.
// acc, flag (0 in graphs with one wave of experts): the first wave's sum, to which this one is added if *flag != 0 (package kernel tiered_moe_add_bf16_if_active); then the first wave's sum counts alone otherwise.
// Bit for bit the same as module-1321 (and the addition) followed by x_hca. Include behind hc8.cu.
namespace tiered_moe {
static __device__ __forceinline__ Hf4 hs_ld(const float* p) { Hf4 r; asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.v[0]), "=f"(r.v[1]), "=f"(r.v[2]), "=f"(r.v[3]) : "l"(p)); return r; }

extern "C" __global__ __launch_bounds__(256) __cluster_dims__(5) void x_hcs(const float* routes, const float* rw, const uint32_t* ids, const uint16_t* b, const uint16_t* res, const float* post, const float* comb,
                                                                            const float* inc, uint16_t* out, const uint16_t* norm, uint16_t* y, uint8_t* fp8, uint32_t* s2, const uint16_t* acc, const int32_t* flag) {
    static_assert(HC_CL == 5 && HC_COL == 4);
    static __shared__ __align__(16) float hs[1024];
    static __shared__ float ss[160];
    const int row = blockIdx.x / 5, part = blockIdx.x % 5, t = threadIdx.x, l = t & 31, rows = gridDim.x / 5, col = part * 1024 + t * 4;
    const uint16_t* rp = res + static_cast<size_t>(row) * 20480 + col; HcW r[4]; Hf4 c[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { r[i] = hc_lw(rp + i * 5120); c[i] = hc_lf(comb + row * 16 + i * 4); }
    const Hf4 p = hc_lf(post + row * 4), in = hc_lf(inc + row * 4); const HcW w = hc_lw(norm + col);
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    uint32_t x[2];
    {
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        Hf4 e[6]; float g[6]; uint32_t d[6]; const float* q = routes + static_cast<size_t>(row) * 30720 + col;
#pragma unroll
        for (int k = 0; k < 6; k++) { e[k] = hs_ld(q + k * 5120); d[k] = ids[row * 6 + k]; g[k] = rw[row * 6 + k]; }
        const HcW z0 = hc_lw(b + static_cast<size_t>(row) * 5120 + col); HcW ac{}; bool two = true; if (acc) { ac = hc_lw(acc + static_cast<size_t>(row) * 5120 + col); two = *flag != 0; }
#pragma unroll
        for (int k = 0; k < 6; k++) {
            const bool on = d[k] < 384u && g[k] != 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) { const float n = hc_fm(g[k], e[k].v[i], a[i]); a[i] = on ? n : a[i]; }
        }
        const float s0 = hc_ad(a[0], a[1]), d0 = hc_sb(a[0], a[1]), s1 = hc_ad(a[2], a[3]), d1 = hc_sb(a[2], a[3]);
        a[0] = hc_ad(s0, s1); a[1] = hc_ad(d0, d1); a[2] = hc_sb(s0, s1); a[3] = hc_sb(d0, d1);
        auto fly = [&]<int D>() {
#pragma unroll
            for (int i = 0; i < 4; i++) { const float o = hc_bf<D>(a[i]); a[i] = l & D ? hc_sb(o, a[i]) : hc_ad(o, a[i]); }
        };
        fly.template operator()<1>(); fly.template operator()<2>(); fly.template operator()<4>(); fly.template operator()<8>(); fly.template operator()<16>();
        float* h = hs + (t >> 5) * 128 + l * 4; constexpr float n128 = 0.08838834613561630249f;
        *reinterpret_cast<float4*>(h) = make_float4(hc_ml(a[0], n128), hc_ml(a[1], n128), hc_ml(a[2], n128), hc_ml(a[3], n128));
        __syncthreads();
        const float* u = hs + (t >> 7) * 512 + l * 4; const Hf4 x0 = hc_lf(u), x1 = hc_lf(u + 128), x2 = hc_lf(u + 256), x3 = hc_lf(u + 384); const int k4 = (t >> 5) & 3;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = k4 & 1 ? hc_sb(x0.v[i], x1.v[i]) : hc_ad(x0.v[i], x1.v[i]); v = k4 & 2 ? hc_sb(v, x2.v[i]) : hc_ad(v, x2.v[i]);
            v = (k4 == 1 || k4 == 2) ? hc_sb(v, x3.v[i]) : hc_ad(v, x3.v[i]); a[i] = hc_ml(v, 0.5f);
        }
        x[0] = hc_pk(a[1], a[0]); x[1] = hc_pk(a[3], a[2]);
#pragma unroll
        for (int h = 0; h < 2; h++) { if (acc) x[h] = two ? hc_a2(ac.v[h], x[h]) : ac.v[h]; x[h] = hc_a2(x[h], z0.v[h]); }
    }
    HcW o[4], v; float e[4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float lo = hc_ml(hc_lo(r[0].v[h]), c[0].v[j]), hi = hc_ml(hc_hi(r[0].v[h]), c[0].v[j]);
            lo = hc_fm(hc_lo(x[h]), p.v[j], lo); hi = hc_fm(hc_hi(x[h]), p.v[j], hi);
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
    float s = hc_ad(hc_ad(e[0], e[1]), hc_ad(e[2], e[3])); s = hc_split(s, [](float a, float b) { return hc_ad(a, b); });
    { const int u = t & 7; const auto cl = cooperative_groups::this_cluster();
      if (u < 5) cl.map_shared_rank(ss, u)[part * 32 + (t >> 3)] = s;
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; j++) hc_sw(op + j * 5120, o[j]);
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
    const int g = (l & 15) * 10; float q = hc_ad(0.0f, ss[g]);
#pragma unroll
    for (int i = 1; i < 10; i++) q = hc_ad(q, ss[g + i]);
    q = hc_ad(q, hc_bf<1>(q)); q = hc_ad(q, hc_bf<2>(q)); q = hc_ad(q, hc_bf<4>(q)); q = hc_ad(q, hc_bf<8>(q));
    const float inv = hc_rq(hc_ad(hc_dv(q, 5120.0f), 9.999999682655225389e-21f));
#pragma unroll
    for (int h = 0; h < 2; h++) v.v[h] = hc_pk(hc_ml(hc_ml(inv, hc_hi(v.v[h])), hc_hi(w.v[h])), hc_ml(hc_ml(inv, hc_lo(v.v[h])), hc_lo(w.v[h])));
    if (y) hc_sw(y + static_cast<size_t>(row) * 5120 + col, v);
    float m = 0.0f; uint32_t f[2];
#pragma unroll
    for (int h = 0; h < 2; h++) m = hc_mx(m, hc_mx(hc_ab(hc_lo(v.v[h])), hc_ab(hc_hi(v.v[h]))));
    m = hc_split(m, [](float a, float b) { return hc_mx(a, b); }); m = hc_mx(m, 9.9999997473787516356e-05f);
    uint32_t u = __float_as_uint(hc_ml(m, 0.0022321429569274187088f)); if (u & 0x7fffffu) u = (u + 0x800000u) & 0x7f800000u;
    const uint32_t k = (u >> 23) & 0xffu; const float sc = hc_ex(static_cast<float>(127 - static_cast<int>(k)));
#pragma unroll
    for (int h = 0; h < 2; h++) f[h] = hc_e4(hc_ml(sc, hc_hi(v.v[h])), hc_ml(sc, hc_lo(v.v[h])));
    *reinterpret_cast<uint32_t*>(fp8 + static_cast<size_t>(row) * 5120 + col) = f[0] | f[1] << 16;
    constexpr uint32_t pad = 0x7f7f7f7fu;      // a warp has one scale word: four groups of 32 columns, one per 8 lanes
    const uint32_t kw = k | __shfl_sync(0xffffffffu, k, 8) << 8 | __shfl_sync(0xffffffffu, k, 16) << 16 | __shfl_sync(0xffffffffu, k, 24) << 24;
    uint4* sp = reinterpret_cast<uint4*>(s2) + (part * 8 + (t >> 5)) * 32;
    if (!l) sp[row] = make_uint4(kw, pad, pad, pad);
    for (int i = rows + row + rows * l; i < 32; i += rows * 32) sp[i] = make_uint4(pad, pad, pad, pad);
}
}  // namespace tiered_moe
