// End-of-round cache replacement on a complete PAIR8K mirror. Admits only
// after exact completion. No policy state changes in the real router.
#include "ring_device.cuh"
#include "expert_pool.cuh"
#include "night.cuh"
#include "policy.cuh"
#include <stdio.h>
namespace fill {
using namespace tiered_moe;
namespace ep=tiered_moe::expert_pool;
extern "C" {
__device__ U nf_order[N];
__device__ Plan nf_plan;
}
__device__ __forceinline__ uint64_t timer(){
    uint64_t x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x)::"memory");return x;
}
__device__ __forceinline__ void check(const int64_t*m,const uint64_t*dir){
    if(m[0]!=L||m[1]!=E||m[4]!=N||m[5]<=0||m[5]>N||m[6]!=16||m[3]!=m[5]+16||
        !ep::active(m,dir)||m[7]<0)__trap();
}
extern "C" __global__ void nf_tap(const float* x,const float* bias,const int* ids,int rows,int layer){
    night::tap(x,bias,ids,rows,layer);
}
extern "C" __global__ void nf_score(const int64_t*m,const int*slot,int*key){
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(blockDim.x!=128||gridDim.x!=120||t>=N||m[7]<=0)__trap();
    if(!t)nf_plan.score_start=timer();
    float s[5];
    night::score(t,s);
    if(!isfinite(s[0])||!isfinite(s[2]))__trap();
    const int k=night::key(s[2],uint64_t(m[7])+1);
    // Do not issue the special unseen tag, even at a wrap.
    key[t]=k==ep::unseen?k+1:k;
    U q=slot[t]<0?ranked(__float_as_uint(s[0]),t):0;
    // 480 descending, 32-element lists. No truncation at a block boundary.
#pragma unroll
    for(int span=2;span<=32;span*=2){
#pragma unroll
        for(int d=span/2;d;d/=2){
            U b=__shfl_xor_sync(0xffffffffu,q,d);
            const bool down=((t&31)&span)==0;
            q=(((t&d)==0)==down)?(b>q?b:q):(b<q?b:q);
        }
    }
    nf_order[t]=q;
}
__device__ __forceinline__ U maximum(U q){
#pragma unroll
    for(int d=16;d;d/=2){U a=__shfl_xor_sync(0xffffffffu,q,d);if(a>q)q=a;}
    return q;
}
extern "C" __global__ void nf_plan_moves(const int64_t*m,const int*slot,const int*host,
    const int*key,const int*owner,const uint64_t*dir,const int*dc,const int*hc,
    const int*rate,const int64_t*bytes,int budget){
    __shared__ Plan a;
    __shared__ U top[8],best;
    __shared__ int choice[64];
    __shared__ unsigned lane_best;
    const int t=threadIdx.x;
    if(t>=256||blockDim.x!=256||gridDim.x!=1)__trap();
    if(t==0){
        check(m,dir);
        if(nf_plan.pending||nf_plan.n||(budget!=head_bytes&&budget!=cap_bytes))__trap();
        a={};a.step=m[7];a.epoch=m[10];a.score_start=nf_plan.score_start;
    }
    int p=t*32,q=p+256*32;
    U x=nf_order[p],y=q<N?nf_order[q]:0;
    __syncthreads();
    for(int attempt=0;attempt<max_attempts;attempt++){
        U v=maximum(x>y?x:y);
        if(!(t&31))top[t>>5]=v;
        __syncthreads();
        if(t<32){
            v=maximum(t<8?top[t]:0);
            if(!t){best=v;lane_best=0xffffffffu;}
        }
        __syncthreads();
        U z=best;
        if(!z||a.n==capacity)break;
        const int id=identity(z);
        if(unsigned(id)>=N||slot[id]>=0)__trap();
        int r=rate[id];
        if(unsigned(r)>=8||!valid_rate(r,bytes[r]))__trap();
        const int len=int(bytes[r]);
        if(a.charged+len>budget)break;
        const int h=host[id];
        if(unsigned(h)>=N)__trap();
        if(z==x){++p;x=(p&31)?nf_order[p]:0;}
        if(z==y){++q;y=(q&31)?nf_order[q]:0;}
        if(t<64&&hc[h]<0){
            uint64_t bounds=dir[1+r];
            int b=ep::span_first(bounds),n=ep::span_size(bounds);
            if(b<9||n<64||b+n>m[5]+9)__trap();
            int s=int(dir[b+ep::index(n,uint32_t(a.step+2+attempt),t)]);
            if(unsigned(s)>=unsigned(m[5]))__trap();
            choice[t]=s;
            int old=owner[s];
            if(unsigned(old)>=N||slot[old]!=s||rate[old]!=r)__trap();
            int diff=distance(key[old],a.step);
            if(diff>0||diff< -65536)__trap();
            if(dc[s]<0&&!occupied(a,s)&&diff<distance(key[id],a.step))
                atomicMin(&lane_best,(unsigned(diff+65536)<<6)+unsigned(t));
        }
        __syncthreads();
        if(t==0&&lane_best!=0xffffffffu){
            const int s=choice[lane_best&63];
            a.q[a.n++]={id,owner[s],s,h,len,-1,0};
            a.charged+=len;
            if(a.charged<=head_bytes)a.cut=a.n;
        }
        __syncthreads();
    }
    if(!t){a.planned=timer();nf_plan=a;}
}
} // namespace fill
#include "transfer.cuh"
