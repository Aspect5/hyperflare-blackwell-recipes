// SPDX-License-Identifier: Apache-2.0
// L2 reads inspired by the g12 preloader. No mutable device state.
// One word per 32-byte sector. The first shared store waits on the oldest load.
// Each lane writes its own private location only. The 2 KiB static allocation
// also selects the same shared-memory class as the g12 preloader.
#include "touch.cuh"
namespace flow {
static __device__ __forceinline__ unsigned ns() {
    unsigned t;
    asm volatile("mov.u32 %0,%%globaltimer_lo;" : "=r"(t) :: "memory");
    return t;
}
static __device__ __forceinline__ unsigned cycle() {
    unsigned t;
    asm volatile("mov.u32 %0,%%clock;" : "=r"(t) :: "memory");
    return t;
}
template<bool DQ>
struct Feed {
    volatile unsigned *sink;
    unsigned t0;
    bool slow;
    __device__ __forceinline__ bool expired()const {
        return unsigned(ns()-t0)>=(DQ?dq_ns:ab_ns);
    }
    __device__ __forceinline__ bool throttled()const {return DQ && slow;}
    template<unsigned N>
    __device__ __forceinline__ void batch(const uint8_t* base,unsigned i){
        unsigned x[N];
        unsigned start=0;
        if constexpr(DQ) start=cycle();
#pragma unroll
        for(unsigned j=0;j<N;++j){
            auto p=base+offset(i+j*blocks,threadIdx.x);
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(x[j]) : "l"(p) : "memory");
        }
        *sink=x[0];
        if constexpr(DQ)slow=unsigned(cycle()-start)>2048u;
        if constexpr(N>1){
            unsigned v=x[1];
#pragma unroll
            for(unsigned j=2;j<N;++j)v^=x[j];
            *sink=v;
        }
        if constexpr(DQ)if(slow)__nanosleep(192);
    }
};
template<bool DQ>
static __device__ __forceinline__ void kernel(const uint8_t *w0,const uint8_t *s0,
                                             const uint8_t *w1,const uint8_t *s1){
    __shared__ unsigned pad[512];
    if(!valid(blockDim.x,blockDim.y,blockDim.z,gridDim.x,gridDim.y,gridDim.z))return;
    Feed<DQ> f{pad+((blockIdx.x&15)*lanes+threadIdx.x),ns(),false};
    run<DQ>(blockIdx.x,f,w0,s0,w1,s1);
}
}
extern "C" __global__ __launch_bounds__(32)
void warm_dq(const uint8_t *w0,const uint8_t *s0,const uint8_t *w1,const uint8_t *s1){
    flow::kernel<true>(w0,s0,w1,s1);
}
extern "C" __global__ __launch_bounds__(32)
void warm_ab(const uint8_t *w0,const uint8_t *s0,const uint8_t *w1,const uint8_t *s1){
    flow::kernel<false>(w0,s0,w1,s1);
}
