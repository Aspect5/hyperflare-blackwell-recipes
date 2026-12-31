// SPDX-License-Identifier: Apache-2.0
// Include inside tiered_moe::early after the map and Ticket declarations.
// No fragment ever changes ownership. Its address lives in the parity ticket.
constexpr uint64_t piece_bytes=737280;
constexpr unsigned fence_bytes=4096;
static_assert(piece_bytes%4096==0 && max_bytes==24*piece_bytes);
__device__ __forceinline__ unsigned parts(uint64_t bytes) {
    if (bytes<12*piece_bytes || bytes>max_bytes || bytes%piece_bytes) __trap();
    const unsigned n=unsigned(bytes/piece_bytes);
    if (n!=12 && n!=13 && n!=15 && n!=16 && n!=18 && n!=19 && n!=22 && n!=24) __trap();
    return n;
}
__device__ __forceinline__ void count_parts(unsigned k) {
    atomicAdd(reinterpret_cast<unsigned*>(forecast::forecast_scratch.pick),k);
}
__device__ __forceinline__ void start_counts() {
    forecast::forecast_scratch.pick[0]=0;
}
__device__ __forceinline__ void log_counts(uint64_t step) {
    const unsigned u=unsigned(forecast::forecast_scratch.pick[0]);
    const unsigned pieces=u&1023u, dropped=(u>>10)&1023u, issued=(u>>20)&63u, wrong=u>>26;
    if (issued>39 || wrong>issued || pieces<12*issued || pieces>24*issued ||
        dropped>24*wrong || dropped+12*(issued-wrong)>pieces) __trap();
    // Omit output only. All metric bounds still trap.
}
__device__ __forceinline__ unsigned slot_for(unsigned total, int base, unsigned k) {
    if (base<0 || unsigned(base)<(total>>1) || unsigned(base)>=total || k>=24) __trap();
    return comp_group_slot(total,unsigned(base),k);
}
__device__ __forceinline__ bool acquire_exact(
    ControlHeader* hdr,const uint64_t* comp,bool dev,unsigned cs,uint64_t want,bool wait
) {
    if (!comp || cs>=hdr->completion_slots || !want || comp_is_error(want)) __trap();
    const uint64_t t0=clock64();
    for (;;) {
        const uint64_t got=ld_comp_u64(comp+cs,dev);
        if (comp_is_error(got) || got>want) __trap();
        if (got==want) return true;
        if (!wait) return false;
        if (clock64()-t0>3000000000ULL || ld_acquire_sys_u32(&hdr->worker_state)!=STATE_RUNNING) __trap();
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
}
__device__ __forceinline__ void acquire_all(
    const Ticket& a,ControlHeader* hdr,const uint64_t* comp,bool dev,const uint64_t* expected
) {
    if (a.phase!=Claimed || a.fence_cookie || !expected) __trap();
    const unsigned n=parts(a.nbytes);
    for (unsigned k=0;k<n;++k) {
        const unsigned cs=slot_for(hdr->completion_slots,a.completion,k);
        if (expected[cs]!=a.cookie || !acquire_exact(hdr,comp,dev,cs,a.cookie,true)) __trap();
    }
}
__device__ __forceinline__ void command(
    ControlHeader* hdr,uint64_t cap,uint64_t& tail,uint64_t& head,unsigned priority,
    int id,uint64_t host,uint64_t device,uint64_t bytes,uint64_t epoch,unsigned cs,uint64_t cookie
) {
    if (!bytes || !cookie || ((host|device|bytes)&4095) || cs>=hdr->completion_slots) __trap();
    TransferCommand cmd{};
    cmd.opcode=OPCODE_HOST_TO_DEV;
    cmd.priority=priority;
    cmd.extent_id=unsigned(id);
    cmd.completion_slot=cs;
    cmd.host_offset=host;
    cmd.device_offset=device;
    cmd.nbytes=bytes;
    cmd.epoch=epoch;
    cmd.signal_value=cookie;
    if (!stage_cmd(hdr,cap,tail,head,cmd,priority==PRIO_DEMAND)) __trap();
}

// All pieces are booked before the first one can become visible to the host.
// Each slot has its own completion. The generation is shared within a group.
__device__ __forceinline__ bool queue(
    Ticket& a,ControlHeader* hdr,uint64_t* comp,bool dev,int64_t* m,uint64_t* expected,
    int id,int h,int s,uint64_t n,const int64_t* off,const int64_t* hoff,
    uint64_t* pins,int32_t* dc,uint64_t* dv,int32_t* hc,uint64_t* hv,uint8_t* dn,uint8_t* hn,
    uint8_t* unpack
) {
    const unsigned count=parts(n);
    const uint64_t cap=hdr->ring_capacity;
    if (!cap || (cap&(cap-1)) || a.phase!=Empty || !expected || !comp || !dn || !hn ||
        h<0 || h>=m[4] || s<0 || s+1>=m[3] || s!=spare(m,id/experts) ||
        id<experts || id>=layers*experts || m[7]<=0 || dc[s]>=0 || hc[h]>=0 ||
        off[s]<0 || hoff[h]<0 || off[s+1]-off[s]!=max_bytes ||
        (h+1<m[4] && hoff[h+1]-hoff[h]!=int64_t(n)) || ((off[s]|hoff[h])&4095)) __trap();
    const uint64_t step=uint64_t(m[7])+1;
    if (hdr->completion_slots/2<max_commands || ld_acquire_sys_u32(&hdr->worker_state)!=STATE_RUNNING ||
        m[10]<1) return false;
    if (uint64_t(m[10])<ld_acquire_sys_u64(&hdr->active_epoch)) __trap();
    uint64_t tail=hdr->cmd_tail, head=ld_acquire_sys_u64(&hdr->cmd_head);
    const uint64_t old=tail;
    if (!ring_ensure_space(hdr,cap,tail,head,count,false)) return false;
    unsigned base=0;
    uint64_t ck=0;
    if (!acquire_cookie_group(hdr,cap,comp,hdr->completion_slots,dev,tail,m,expected,
            uint8_t(count),PRIO_PREFETCH,false,base,ck)) return false;
    if (!ck || comp_is_error(ck)) __trap();
    for (unsigned k=0;k<count;++k) {
        const unsigned slot=slot_for(hdr->completion_slots,int(base),k);
        const uint64_t delta=piece_bytes*k;
        if (expected[slot]!=ck) __trap();
        command(hdr,cap,tail,head,PRIO_PREFETCH,id,uint64_t(hoff[h])+delta,
            uint64_t(off[s])+delta,piece_bytes,uint64_t(m[10]),slot,ck);
    }
    if (tail!=old+count) __trap();
    a={step,uint64_t(m[10]),ck,n,id,s,h,int(base),-1,Pending,0};
    pins[s]=step;
    dc[s]=hc[h]=int(base);
    dv[s]=hv[h]=ck;
    dn[s]=hn[h]=uint8_t(count);
    if (unpack) unpack[s]=0;
    count_parts((1u<<20)+count);
    commit_ring_tail(hdr,cap,tail);
    return true;
}
