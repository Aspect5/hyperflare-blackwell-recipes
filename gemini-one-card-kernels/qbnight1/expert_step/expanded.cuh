// SPDX-License-Identifier: Apache-2.0
// Exact half2 expansion of the original finite PAIR8K codebook.
// Sign bits of the 13/14-bit address apply after the FP8 to FP16 conversion.
#pragma once
namespace few::pair {
__device__ __forceinline__ void expand(uint32_t* dst,const uint16_t* src,int tid){
    // Each warp issues consecutive 32-bit loads. Different iterations write
    // disjoint aligned pairs. The existing CTA barrier precedes every lookup.
    #pragma unroll 4
    for(int i=tid;i<2048;i+=128){
        uint32_t x=__ldg(reinterpret_cast<const uint32_t*>(src)+i);
        uint32_t a,b;
        asm("{ .reg .b16 lo, hi; mov.b32 {lo,hi}, %2; "
            "cvt.rn.f16x2.e4m3x2 %0, lo; cvt.rn.f16x2.e4m3x2 %1, hi; }"
            : "=r"(a),"=r"(b):"r"(x));
        reinterpret_cast<uint2*>(dst)[i]=make_uint2(a,b);
    }
}
template<int Bits>
__device__ __forceinline__ uint32_t read(uint32_t addr,uint32_t w){
    uint32_t val;
    asm("ld.shared.b32 %0,[%1];":"=r"(val):"r"(addr+((w&4095u)<<2)):"memory");
    if constexpr(Bits==13)
        val^=((w>>12)&1u)*0x80008000u;
    if constexpr(Bits==14)
        val^=(((w&0x3000u)*0x40008u)&0x80008000u);
    return val;
}
template<int R>
__device__ __forceinline__ P8kW4 decode(uint32_t a,uint32_t b,uint32_t addr){
    constexpr int K=P8kRateTraits<R>::KSTEP,B=P8kRateTraits<R>::LBITS;
    static_assert(B>=12 && B<=14);
    return {read<B>(addr,a),read<B>(addr,a>>K),read<B>(addr,a>>(2*K)),read<B>(addr,b)};
}
}
