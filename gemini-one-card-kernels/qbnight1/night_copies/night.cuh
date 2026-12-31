// Single translation unit. No dependency on the replacement or transfer logic.
#pragma once
#include <cmath>
#include <cstdint>
#include <cfloat>
#if defined(__CUDACC__)
#define NIGHT_FN __device__ __forceinline__
#define NIGHT_CONSTANT static __device__ __constant__ const
#define NIGHT_UNROLL _Pragma("unroll")
#else
#define NIGHT_FN inline
#define NIGHT_CONSTANT static constexpr
#define NIGHT_UNROLL
#endif
namespace night {
constexpr int experts=384, layers=40, count=layers*experts;
#include "night_v2.inc"
struct History {
    float h[5], near16, near64;
    uint32_t age;
};
static_assert(sizeof(History)==32);

NIGHT_FN void observe(unsigned rows,bool near,History& h,float* x) {
    const float seen=rows?1.f:0.f;
    const float almost=near&&!rows?1.f:0.f;
    NIGHT_UNROLL
    for(int k=0;k<5;k++){
        h.h[k]=h.h[k]*decay[k]+seen;
        x[k]=log2f(h.h[k]+.01f);
    }
    h.near16=h.near16*decay[1]+almost;
    h.near64=h.near64*decay[3]+almost;
    // age = t - last + 1. Saturate only after the input is already clipped.
    h.age=rows?1u:(!h.age?201u:(h.age>=65535u?65535u:h.age+1));
    x[5]=log2f(h.near16+.05f);
    x[6]=log2f(h.near64+.05f);
    x[7]=log2f(float(h.age));
    x[8]=log2f(fmaxf(h.h[2],1.f/256));
}
template<int I,int O,bool activate>
NIGHT_FN void dense(const float* x,const float* weight,const float* bias,float* y){
    NIGHT_UNROLL
    for(int j=0;j<O;j++){
        float v=bias[j];
        NIGHT_UNROLL
        for(int i=0;i<I;i++)v=fmaf(x[i],weight[j*I+i],v);
        if(activate)v=(v*.5f)*(1.f+erff(v*.7071067811865475f));
        y[j]=v;
    }
}
NIGHT_FN void infer(int expert,float* x,float* out5){
    (void)expert;
    NIGHT_UNROLL
    for(int k=0;k<9;k++)x[k]=(fminf(hi[k],fmaxf(lo[k],x[k]))-mu[k])/sd[k];
    float a[32],b[32];
    dense<9,32,true>(x,w0,b0,a);
    dense<32,32,true>(a,w1,b1,b);
    dense<32,5,false>(b,w2,b2,out5);
}
NIGHT_FN void predict(int expert,unsigned rows,bool near,History& h,float* out5){
    float x[9];
    observe(rows,near,h,x);
    infer(expert,x,out5);
}
NIGHT_FN float ranking(float x,float bias){
    return sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))))+bias;
}

NIGHT_FN int32_t key(float s2,uint64_t next_step){
    const uint32_t base=uint32_t((next_step-1)/40)*256u;
    const float distance=fmaxf(0.f,fminf((16.f-s2)*2048.f,65535.f));
    return int32_t(base-1u-uint32_t(nearbyintf(distance)));
}

#if defined(__CUDACC__) || defined(NIGHT_EMULATE)
// All three graphs must use one shared instance of this module. Each tap
// overwrites all 384 observations of its layer before the round-end score.
__device__ History history[count];
__device__ uint8_t observation[count];
NIGHT_FN void tap(const float* logits,const float* bias,const int* ids,int cap,int layer){
    if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 ||
       gridDim.x!=1 || gridDim.y!=1 || gridDim.z!=1 ||
       cap<1 || cap>4 || unsigned(layer)>=layers)__trap();
    __shared__ unsigned mask[experts];
    const int t=threadIdx.x,lane=t&31,row=t>>5;
    NIGHT_UNROLL
    for(int i=0;i<3;i++)mask[t+i*128]=0;
    __syncthreads();
    if(row<cap){
        const int* selected=ids+row*6;
        int active=0;
        NIGHT_UNROLL
        for(int k=0;k<6;k++){
            int e=selected[k];
            if(unsigned(e)<experts){
                if(lane==k)atomicOr(mask+e,1u<<row);
                ++active;
            }
        }
        if(active==6){
            float vals[12];
            bool finite=true;
            NIGHT_UNROLL
            for(int k=0;k<12;k++){
                const int e=32*k+lane;
                bool excluded=false;
                NIGHT_UNROLL
                for(int j=0;j<6;j++)excluded|=selected[j]==e;
                const float v=ranking(logits[row*experts+e],bias[e]);
                finite&=isfinite(v);
                vals[k]=excluded?-FLT_MAX:v;
            }
            if(__all_sync(0xffffffffu,finite)){
                NIGHT_UNROLL
                for(int pick=0;pick<4;pick++){
                    float best=-FLT_MAX;int winner=-1;
                    NIGHT_UNROLL
                    for(int k=0;k<12;k++){
                        if(vals[k]>=best){best=vals[k];winner=k*32+lane;}
                    }
                    NIGHT_UNROLL
                    for(int d=16;d;d>>=1){
                        const float b=__shfl_xor_sync(0xffffffffu,best,d);
                        const int e=__shfl_xor_sync(0xffffffffu,winner,d);
                        if(b>best || (b==best && e>winner)){best=b;winner=e;}
                    }
                    if(lane==0 && winner>=0)atomicOr(mask+winner,16u);
                    NIGHT_UNROLL
                    for(int k=0;k<12;k++)if(k*32+lane==winner)vals[k]=-FLT_MAX;
                }
            }
        }
    }
    __syncthreads();
    NIGHT_UNROLL
    for(int k=0;k<3;k++){
        const int e=t+128*k;
        const unsigned v=mask[e];
        observation[layer*experts+e]=uint8_t(v&15u?1u:v&16u);
    }
}
NIGHT_FN void score(int expert,float* out5){
    if(unsigned(expert)>=count)__trap();
    unsigned value=observation[expert];
    predict(expert,value&15u,bool(value&16u),history[expert],out5);
}
#endif
}
#undef NIGHT_FN
#undef NIGHT_CONSTANT
#undef NIGHT_UNROLL
