#pragma once
namespace fill {
// All offsets and tables borrowed from the matching few_demand. Tail runs
// after early_finish(39), front after the prologue. Both have exclusive use
// of the engine's directory and H2D ring until their local barrier.
#define NF_ARGS uint8_t* control,uint64_t* dev_comp,int64_t* m,int* slot,const int* host, \
    const int* inflight,const int* host_pending,int* owner,const uint64_t* dir,uint64_t* pin, \
    int* dc,uint64_t* dv,const int* howner,int* hc,uint64_t* hv,uint8_t* dn,uint8_t* hn, \
    const uint8_t* format,uint8_t* unpack,uint64_t* expected,const int64_t* off, \
    const int64_t* hoff,const int* rate,const int64_t* bytes,int part
__device__ __forceinline__ bool eligible(const Move& v,const int64_t*m,const int*slot,const int*host,
    const int* owner,const int* howner,const int* inflight,const int* host_pending,
    const int64_t* off,const int64_t* hoff,const int*rate,const int64_t*bytes) {
    int i=v.id,h=v.host,o=v.old,s=v.slot;
    if(unsigned(i)>=N||unsigned(o)>=N||o==i||unsigned(s)>=unsigned(m[5])||unsigned(h)>=N)__trap();
    if(host[i]!=h||howner[h]!=i%E||slot[i]>=0||owner[s]!=o||slot[o]!=s||
       inflight[i]>=0||inflight[o]>=0||host_pending[i]>=0||host_pending[o]>=0)return false;
    int r=rate[i];
    if(unsigned(r)>=classes||rate[o]!=r||!valid_rate(r,bytes[r])||v.bytes!=bytes[r]||
       off[s]<0||hoff[h]<0||((off[s]|hoff[h])&4095)||off[s+1]-off[s]!=v.bytes||
       (h+1<N&&hoff[h+1]-hoff[h]!=v.bytes))__trap();
    return true;
}
__device__ __forceinline__ void validate(const Plan&a,int part){
    if(unsigned(part)>2||unsigned(a.n)>capacity||unsigned(a.cut)>unsigned(a.n)||
       unsigned(a.charged)>cap_bytes||a.pending<0||a.pending>a.n)__trap();
}
extern "C" __global__ void nf_issue(NF_ARGS){
    if(threadIdx.x||blockIdx.x)return;
    Plan&a=nf_plan;
    validate(a,part);
    if(a.pending)__trap();
    a.part=part;
    a.first=part==1?a.cut:0;
    a.staged=timer();
    if(!a.n)return;
    check(m,dir);
    if(!same(a,m)){
        if(part!=1)__trap();
        a.n=a.cut=a.first=0;return;
    }
    auto*hdr=reinterpret_cast<ControlHeader*>(control);
    uint64_t cap=hdr->ring_capacity;
    unsigned total=hdr->completion_slots;
    if(!cap||(cap&(cap-1))||total<2*capacity||!expected||!dn||!hn||!unpack||
        ld_acquire_sys_u32(&hdr->worker_state)!=STATE_RUNNING)__trap();
    if(m[10]<=0||a.epoch<ld_acquire_sys_u64(&hdr->active_epoch))return;
    bool dev=is_dev_completions(hdr,dev_comp);
    auto *comp=dev?dev_comp:completions_ptr(hdr,dev_comp);
    uint64_t tail=hdr->cmd_tail,read=ld_acquire_sys_u64(&hdr->cmd_head);
    int end=part==1?a.n:a.cut;
    for(int j=a.first;j<end;++j){
        auto& v=a.q[j];int h=v.host,s=v.slot;
        // A stale plan never issues. Do not disturb a busy slot or host.
        if(!eligible(v,m,slot,host,owner,howner,inflight,host_pending,off,hoff,rate,bytes)||
            dc[s]>=0||hc[h]>=0||unpack[s])break;
        for(int k=0;k<j;k++){
            const auto& u=a.q[k];
            if(u.slot==s||u.id==v.id||u.host==h||u.id==v.old||u.old==v.id)__trap();
        }
        uint32_t cs=0;uint64_t cookie=0;uint8_t ncmd=0;
        CanonicalAtomConfig raw{};
        if(!submit_expert_host_to_dev(hdr,cap,comp,total,dev,expected,tail,read,m,raw,
            v.id,h,s,m[2],PRIO_PREFETCH,a.epoch,false,format,unpack,cs,cookie,ncmd,off,hoff,rate,bytes))break;
        if(ncmd!=1||cs<total/2||cs>=total||!cookie||comp_is_error(cookie)||expected[cs]!=cookie||unpack[s])__trap();
        v.cs=cs;v.cookie=cookie;
        dc[s]=hc[h]=int(cs);dv[s]=hv[h]=cookie;dn[s]=hn[h]=1;
        ++a.pending;
    }
    if(a.pending)commit_ring_tail(hdr,cap,tail);
    a.staged=timer();
}
extern "C" __global__ void nf_complete(NF_ARGS){
    if(threadIdx.x||blockIdx.x)return;
    const uint64_t before=timer();
    Plan&a=nf_plan;
    validate(a,part);
    if(a.part!=part||a.first!=(part==1?a.cut:0)||a.first+a.pending>(part==1?a.n:a.cut))__trap();
    int sent=0,late=0;
    if(a.pending){
        check(m,dir);
        if(!same(a,m))__trap();
        auto*hdr=reinterpret_cast<ControlHeader*>(control);
        bool dev=is_dev_completions(hdr,dev_comp);
        auto *comp=dev?dev_comp:completions_ptr(hdr,dev_comp);
        for(int j=a.first;j<a.first+a.pending;++j){
            const auto& v=a.q[j];int s=v.slot,h=v.host,cs=v.cs;
            if(!eligible(v,m,slot,host,owner,howner,inflight,host_pending,off,hoff,rate,bytes)||
                !ep::matches(s,v.slot,m[3],h,m[4],host[v.id],cs,hdr->completion_slots,v.cookie,
                    dc[s],dv[s],hc[h],hv[h])||unsigned(cs)<hdr->completion_slots/2||
                unpack[s]||dn[s]!=1||hn[h]!=1||expected[cs]!=v.cookie)__trap();
            uint64_t value=ld_comp_u64(comp+cs,dev);
            late+=value!=v.cookie;
            while(value!=v.cookie){
                if(comp_is_error(value)||value>v.cookie||timer()-before>2000000000ull||
                    ld_acquire_sys_u32(&hdr->worker_state)!=STATE_RUNNING||
                    ld_acquire_sys_u64(&hdr->active_epoch)>a.epoch)__trap();
                __nanosleep(128);
                value=ld_comp_u64(comp+cs,dev);
            }
            sent+=v.bytes;
        }
        // Batch validated in full. There are no readers of the pool between
        // issue and this point. Never publish a prefix of a failed batch.
        for(int j=a.first;j<a.first+a.pending;++j){
            const auto v=a.q[j];int s=v.slot,h=v.host;
            dc[s]=hc[h]=-1;dn[s]=hn[h]=0;
            slot[v.old]=-1;pin[s]=a.step;owner[s]=v.id;slot[v.id]=s;
        }
    }
    const uint64_t end=timer();
    if(false && (part!=1||a.n))
        printf("NF2 %llu %d %d %d %d %llu %llu %llu %llu\n",U(a.step),part,a.pending,sent,late,
           U(before-a.staged),U(end-before),U(part==1?0:a.planned-a.score_start),U(part==1?0:a.staged-a.planned));
    a.pending=0;
    if(part)a.n=a.cut=a.first=a.charged=0;
}
#undef NF_ARGS
} // namespace fill
