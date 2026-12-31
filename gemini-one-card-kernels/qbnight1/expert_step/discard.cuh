// SPDX-License-Identifier: Apache-2.0
// The host uses one ordered H2D stream for Demand and Prefetch. Advance
// the epoch first, then publish a 4 KiB Demand into the abandoned slot.
// No ordinary command can alias that slot. Never cancel a requested expert.
__device__ __forceinline__ void classify(
    int layer,const int32_t* cold,int n,ControlHeader* hdr,uint64_t* comp,bool dev,
    int64_t* m,uint64_t* expected,const int32_t* slots,const int32_t* hosts,
    const int32_t* owners,const uint64_t* pins,const int32_t* dc,const uint64_t* dv,
    const int32_t* howner,const int32_t* hc,const uint64_t* hv,const uint8_t* dn,const uint8_t* hn,
    const int64_t* off,const int64_t* hoff
) {
    if (layer<0 || layer>=layers || n<0 || n>max_routes) __trap();
    auto& a=early_tickets[layer&1];
    if (a.phase==Empty) return;
    if (a.phase==Draining && a.step<uint64_t(m[7]) && a.fence_cookie) return;
    if (a.phase!=Pending || a.step!=uint64_t(m[7]) || a.reserved!=-1 ||
        a.fence_cookie || a.idx<layer*experts || a.idx>=(layer+1)*experts) __trap();
    const uint32_t total=hdr->completion_slots;
    check_ticket(a,m,layer,a.idx,hosts[a.idx],total,expected,dc,dv,hc,hv,dn,hn);
    if (pins[a.slot]!=a.step || owners[a.slot]!=-1 || slots[a.idx]>=0 ||
        howner[a.host]!=a.idx%experts || off[a.slot]<0 || hoff[a.host]<0 ||
        off[a.slot+1]-off[a.slot]!=max_bytes) __trap();
    unsigned matches=0;
    for (int j=0;j<n;++j) {
        if (cold[j]<0 || cold[j]%SMEM_CAP>=experts) __trap();
        matches+=cold[j]%SMEM_CAP==a.idx%experts;
    }
    if (matches>1) __trap();
    if (matches) return;
    if (ld_acquire_sys_u64(&hdr->active_epoch)>a.epoch || !a.epoch || a.epoch>=0x7fffffffffffffffULL ||
        ld_acquire_sys_u32(&hdr->worker_state)!=STATE_RUNNING) __trap();
    m[10]=int64_t(a.epoch+1);
    st_release_sys_u64(&hdr->active_epoch,a.epoch+1);
    const uint64_t cap=hdr->ring_capacity;
    uint64_t tail=hdr->cmd_tail,head=ld_acquire_sys_u64(&hdr->cmd_head);
    uint32_t mark=0;
    uint64_t ck=0;
    if (!ring_ensure_space(hdr,cap,tail,head,1,true) ||
        !acquire_cookie_group(hdr,cap,comp,total,dev,tail,m,expected,1,PRIO_DEMAND,true,mark,ck) ||
        !ck || comp_is_error(ck) || ck<=a.cookie || mark>=total/2 || expected[mark]!=ck) __trap();
    command(hdr,cap,tail,head,PRIO_DEMAND,a.idx,uint64_t(hoff[a.host]),uint64_t(off[a.slot]),
            fence_bytes,a.epoch+1,mark,ck);
    // Reserved is the marker slot exclusively in Draining. A draining
    // ticket cannot become Claimed or Ready or be used for a bind.
    a.reserved=int(mark);
    a.fence_cookie=ck;
    a.phase=Draining;
    count_parts(1u<<26);
    commit_ring_tail(hdr,cap,tail);
}

__device__ __forceinline__ bool retire(
    Ticket& a,bool drain,ControlHeader* hdr,uint64_t* comp,bool dev,
    const int64_t* m,const int32_t* slots,const int32_t* hosts,const int32_t* owners,
    const uint64_t* pins,int32_t* dc,const uint64_t* dv,
    const int32_t* howner,int32_t* hc,const uint64_t* hv,uint8_t* dn,uint8_t* hn,
    uint64_t* expected
) {
    if (a.phase==Empty) return true;
    const unsigned total=hdr->completion_slots;
    if (a.phase!=Draining || a.idx<experts || a.idx>=layers*experts || !a.step ||
        a.step>uint64_t(m[7]) || a.reserved<0 || unsigned(a.reserved)>=total/2 ||
        a.fence_cookie<=a.cookie || !expected || expected[a.reserved]!=a.fence_cookie) __trap();
    check_ticket(a,m,a.idx/experts,a.idx,hosts[a.idx],total,expected,dc,dv,hc,hv,dn,hn);
    if (howner[a.host]!=a.idx%experts || owners[a.slot]!=-1 || slots[a.idx]>=0 ||
        pins[a.slot]!=a.step) __trap();
    if (!acquire_exact(hdr,comp,dev,unsigned(a.reserved),a.fence_cookie,drain)) return false;
    if (ld_acquire_sys_u64(&hdr->active_epoch)<=a.epoch) __trap();
    const unsigned n=parts(a.nbytes);
    unsigned canceled=0;
    for (unsigned k=0;k<n;++k) {
        const unsigned slot=slot_for(total,a.completion,k);
        const uint64_t got=ld_comp_u64(comp+slot,dev);
        if (expected[slot]!=a.cookie || comp_is_error(got) || got>a.cookie) __trap();
        if (got!=a.cookie) {
            // No abandoned background operation can still signal after
            // this successful marker in the sole H2D stream.
            expected[slot]=0;
            ++canceled;
        }
    }
    count_parts(canceled<<10);
    dc[a.slot]=hc[a.host]=-1;
    dn[a.slot]=hn[a.host]=0;
    a.phase=Empty;
    return true;
}
