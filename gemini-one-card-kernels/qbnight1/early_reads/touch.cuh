// SPDX-License-Identifier: Apache-2.0
// Immutable weight-sector visits only. An early return drops speculative work.
// A warp consumes one KiB per iteration. No transfer tickets or cross-CTA state.
#pragma once
#include "warm.cuh"
#ifdef __CUDACC__
#define FLOW_DEVICE __device__ __forceinline__
#else
#define FLOW_DEVICE inline
#endif
namespace flow {
using fresh::d; using fresh::q; using fresh::a; using fresh::o;
constexpr unsigned blocks=fresh::blocks, lanes=32, sector=32, tile=lanes*sector;
constexpr unsigned dq_ns=106000, ab_ns=32000;
static_assert(blocks==188 && tile==1024);
template<unsigned Bytes,unsigned N, bool Query=false, class Feed>
FLOW_DEVICE bool range(unsigned& cursor,Feed& f,const uint8_t *base) {
    static_assert(Bytes%tile==0 && (N==2 || N==4));
    static_assert(!Query || (N==4 && (Bytes==q || Bytes==q/32)));
    constexpr unsigned count=Bytes/tile;
    unsigned i=cursor;
    // Always advances by >= blocks, even when a timer is unavailable.
    // cursor < blocks at entry, no launch-dependent unbounded wait.
#ifdef __CUDACC__
#pragma unroll 1
#endif
    while(i<count) {
        if(f.expired())return false;
        if(!f.throttled() && i+(N-1)*blocks<count){
            f.template batch<N>(base,i);
            i+=N*blocks;
        }else if(Query && i+blocks<count){
            // Keep two independent sector loads on a slow query group.
            // Both loads complete before the old backoff and expiry check.
            f.template batch<2>(base,i);
            i+=2*blocks;
        }else{
            f.template batch<1>(base,i);
            i+=blocks;
        }
    }
    cursor=i-count;
    return true;
}
template<bool DQ, class Feed>
FLOW_DEVICE bool run(unsigned block,Feed& f,const uint8_t *w0,const uint8_t *s0,
                     const uint8_t *w1,const uint8_t *s1) {
    constexpr unsigned N=DQ?2:4, X=DQ?d:a, Y=DQ?q:o;
    // Keep the four incoming pointers. For the output wave read only B and its scales.
    if constexpr(!DQ)
        return range<Y,N>(block,f,w1)&&range<Y/32,N>(block,f,s1);
    return range<X,N>(block,f,w0)&&range<X/32,N>(block,f,s0)
        && range<Y,4,true>(block,f,w1)&&range<Y/32,4,true>(block,f,s1);
}
FLOW_DEVICE unsigned offset(unsigned i,unsigned lane){return tile*i+sector*lane;}
FLOW_DEVICE bool valid(unsigned bx,unsigned by,unsigned bz,unsigned gx,unsigned gy,unsigned gz){
    return bx==lanes&&by==1&&bz==1&&gx==blocks&&gy==1&&gz==1;
}
} // namespace flow
#undef FLOW_DEVICE
