// Host and device share the ordering and classes. One complete batch is
// drained before each graph boundary. Only an unsubmitted plan may persist.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define NH inline __host__ __device__
#else
#define NH inline
#endif
namespace fill {
constexpr int E=384,L=40,N=L*E,capacity=6,classes=8;
constexpr int cap_bytes=60000000,head_bytes=18000000,unit=737280,max_attempts=80;
static_assert(capacity*12*unit<=cap_bytes && (capacity+1)*12*unit>cap_bytes);
using U=unsigned long long;
struct Move {int id,old,slot,host,bytes,cs;uint64_t cookie;};
struct Plan {
    uint64_t step,epoch,staged,score_start,planned;
    int n,cut,charged,pending,first,part;
    Move q[capacity];
};
NH U ranked(unsigned bits,int id){
    // Descending finite scores, exact ties go to the lower expert id.
    if((bits<<1)==0)bits=0;
    unsigned ord=bits ^ ((bits&0x80000000u)?0xffffffffu:0x80000000u);
    return (U(ord)<<32)|unsigned(N-id);
}
NH int identity(U p){return N-int(unsigned(p));}
NH bool valid_rate(int r,int64_t length){
    constexpr int chunks[8]={12,13,15,16,18,19,22,24};
    // The manifest owns the rate numbering. Check membership and
    // size separately from the exact donor/rate equality at adoption.
    if(unsigned(r)>=8)return false;
    for(int n:chunks)if(length==int64_t(unit)*n)return true;
    return false;
}
NH int distance(int key,uint64_t step){
    return int32_t(uint32_t(key)-uint32_t(step/40)*256u);
}
NH bool occupied(const Plan &a,int slot){
    for(int i=0;i<a.n;i++)if(a.q[i].slot==slot)return true;
    return false;
}
NH bool same(const Plan&a,const int64_t*m){
    return a.step>0 && a.step==uint64_t(m[7]) && a.epoch==uint64_t(m[10]);
}
}
#undef NH
