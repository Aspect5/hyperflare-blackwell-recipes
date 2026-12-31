// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <math_constants.h>

// The packed graph already projects the current FFN input through the
// next router. Retain the original activation and bias. Only a strictly
// positive lead over the local top-6 boundary can make an early request.
namespace forecast {
struct Picks { int pick[40]; };
extern "C" { __device__ Picks forecast_scratch; }
__device__ __forceinline__ uint64_t reduce_max(uint64_t x) {
    #pragma unroll
    for (int i=16;i;i>>=1) {
        uint64_t y=__shfl_down_sync(~0u,x,i);
        if (y>x) x=y;
    }
    return x;
}
__device__ __forceinline__ uint64_t rank_pair(float value, int e) {
    const uint32_t u=__float_as_uint(value);
    const uint32_t key=u^(u&0x80000000u ? ~0u : 0x80000000u);
    return (uint64_t(key)<<32)|~uint32_t(e);
}
extern "C" __global__ void one_pick(
    const int32_t* __restrict__ slots, const float* __restrict__ logits,
    int target, int rows
) {
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    __shared__ uint64_t candidates[8];
    uint64_t item=0;
    if (warp<rows) {
        float scores[12];
        bool bad=false;
        #pragma unroll
        for (int j=0;j<12;++j) {
            float v=logits[warp*384+j*32+lane];
            bad|=!isfinite(v);
            scores[j]=v;
        }
        if (!__any_sync(~0u,bad)) {
            // Seven passes with no block-wide barriers. All lanes retain
            // the identity and value of the best absent member of the six.
            float absent=-CUDART_INF_F, sixth=0, seventh=0;
            int expert=-1;
            #pragma unroll 1
            for (int k=0;k<7;++k) {
                float best=-CUDART_INF_F;
                int which=0;
                #pragma unroll
                for (int j=0;j<12;++j) {
                    if (scores[j]>best) {best=scores[j];which=j;}
                }
                const uint64_t pair=rank_pair(best,which*32+lane);
                const uint64_t winner=__shfl_sync(~0u,reduce_max(pair),0);
                const int e=~uint32_t(winner);
                const float value=__shfl_sync(~0u,best,e&31);
                if (k<6 && expert==-1 && slots[target*384+e]<0) {
                    expert=e;
                    absent=value;
                }
                if (k==5) sixth=value;
                if (k==6) seventh=value;
                #pragma unroll
                for (int j=0;j<12;++j)
                    if (j*32+lane==e) scores[j]=-CUDART_INF_F;
            }
            const float margin=absent-(.5f*sixth+.5f*seventh);
            if (expert>=0 && margin>.250f && isfinite(margin))
                item=rank_pair(margin,expert);
        }
    }
    if (!lane) candidates[warp]=item;
    __syncthreads();
    if (!warp) {
        const uint64_t winner=reduce_max(lane<8 ? candidates[lane] : uint64_t(0));
        if (!lane) forecast_scratch.pick[target]=winner ? int(~uint32_t(winner)) : -1;
    }
}
} // namespace forecast
