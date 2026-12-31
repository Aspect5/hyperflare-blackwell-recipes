#include <stdio.h>
// SPDX-License-Identifier: Apache-2.0
#pragma once

// FEWROOM4. Up to 48 misses. Positions 13 and 14 are exclusive.
// Position 15 supplies the end offset for both spares.
namespace tiered_moe::early {
constexpr int layers=40, experts=384, max_routes=16*6, spare_start=13, bypass=16;
constexpr int max_bytes=17694720;
constexpr int max_commands=layers*max_routes+(layers-1);
enum Phase : int { Empty, Pending, Claimed, Ready, Draining };
struct alignas(64) Ticket {
    uint64_t step, epoch, cookie, nbytes;
    int32_t idx, slot, host, completion, reserved;
    Phase phase;
    uint64_t fence_cookie;
};
static_assert(sizeof(Ticket)==64);
extern "C" { __device__ Ticket early_tickets[2]; }

// Save the claim separately. Validate the layer, completion and *independently*
// selected permanent address both before moving bytes and before publication.
extern "C" { __device__ Ticket handoff[2]; }
__device__ __forceinline__ void same_handoff(const Ticket& a,int layer) {
    const Ticket& b=handoff[layer&1];
    if (b.phase!=Claimed || b.idx!=a.idx || b.slot!=a.slot || b.reserved!=a.reserved ||
        b.completion!=a.completion || b.cookie!=a.cookie || b.epoch!=a.epoch ||
        b.step!=a.step || b.host!=a.host || b.nbytes!=a.nbytes) __trap();
}

__device__ __forceinline__ bool supported(const int64_t* m) {
    return m[0]==layers && m[1]==experts && m[4]==layers*experts &&
        m[5]>0 && m[5]<=m[4] && m[6]==bypass && m[3]==m[5]+bypass && !m[12];
}
__device__ __forceinline__ int spare(const int64_t* m, int target) {
    return int(m[5])+spare_start+(target&1);
}
__device__ __forceinline__ int64_t size(int idx, const int32_t* rates, const int64_t* bytes) {
    int r=rates[idx];
    if (r<0 || r>=8) __trap();
    int64_t n=bytes[r];
    if (n<=0 || n>max_bytes || (n&15)) __trap();
    return n;
}
#include "protocol.cuh"
__device__ __forceinline__ void check_ticket(
    const Ticket& a, const int64_t* m, int layer, int id, int host, uint32_t count,
    const uint64_t* expected, const int32_t* dc, const uint64_t* dv,
    const int32_t* hc, const uint64_t* hv, const uint8_t* dn, const uint8_t* hn
) {
    if (!supported(m) || layer<=0 || layer>=layers || id<layer*experts ||
        id>=(layer+1)*experts || a.idx!=id || a.slot!=spare(m,layer) ||
        (a.phase==Draining ? a.epoch>=uint64_t(m[10]) : a.epoch!=uint64_t(m[10])) || a.completion<0 || uint32_t(a.completion)<count/2 || uint32_t(a.completion)>=count ||
        !a.cookie || !expected || expected[a.completion]!=a.cookie ||
        a.host!=host || host<0 || host>=m[4]) __trap();
    if (!expert_pool::matches(a.slot,spare(m,layer),m[3],a.host,m[4],host,
        a.completion,count,a.cookie,dc[a.slot],dv[a.slot],hc[host],hv[host]) ||
        !dn || !hn || dn[a.slot]!=parts(a.nbytes) || hn[host]!=parts(a.nbytes) ||
        (a.phase==Draining)!=(a.fence_cookie!=0)) __trap();
    for (unsigned k=1;k<parts(a.nbytes);++k)
        if (expected[slot_for(count,a.completion,k)]!=a.cookie) __trap();
}

#include "discard.cuh"

// Plan arguments 0,1,2,3,4,5,9,13,14,15,16,17,18,20,21,22,23,26,27,
// 28,35,41,42,43,44 and the next layer. The captured config has zero atoms.
extern "C" __global__ void early_issue(
    uint8_t* control, uint64_t* dev_comp, int64_t* m, const int32_t* slots,
    const int32_t* hosts, const int32_t* inflight, const int32_t* h_inflight,
    const int32_t* owners, const uint64_t* directory, uint64_t* pins,
    int32_t* dc, uint64_t* dv, const int32_t* howner, int32_t* hc, uint64_t* hv,
    uint8_t* dn, uint8_t* hn, const uint8_t* formats, uint8_t* unpack,
    uint64_t* expected, const int32_t* cold_count,
    const int64_t* off, const int64_t* hoff, const int32_t* rates, const int64_t* bytes,
    int target
) {
    if (threadIdx.x || blockIdx.x) return;
    if (!supported(m) || !expert_pool::active(m,directory)) __trap();
    if (target<=0 || target>=layers) __trap();
    auto* hdr=reinterpret_cast<ControlHeader*>(control);
    if (!expected || hdr->completion_slots/2<max_commands || *cold_count>64) return;
    const int e=forecast::forecast_scratch.pick[target];
    if (e<0 || e>=experts) return;
    const int id=target*experts+e;
    if (slots[id]>=0 || inflight[id]>=0 || h_inflight[id]>=0) return;
    const int h=hosts[id], s=spare(m,target);
    if (h<0 || h>=m[4] || howner[h]!=e || hc[h]>=0) return;
    auto& a=early_tickets[target&1];
    bool dev=is_dev_completions(hdr,dev_comp);
    uint64_t* comp=dev ? dev_comp : completions_ptr(hdr,dev_comp);
    if (!retire(a,false,hdr,comp,dev,m,slots,hosts,owners,pins,dc,dv,howner,hc,hv,dn,hn,expected)) return;
    if (owners[s]!=-1 || dc[s]>=0 || off[s+1]-off[s]!=max_bytes ||
        off[s]<0 || (off[s]&15) || hoff[h]<0 || (hoff[h]&15)) __trap();
    const uint64_t n=size(id,rates,bytes);
    queue(a,hdr,comp,dev,m,expected,id,h,s,n,off,hoff,pins,dc,dv,hc,hv,dn,hn,unpack);
}

__device__ __forceinline__ void check_ready(
    const Ticket& a, int layer, const int64_t* m, const int32_t* slots,
    const int32_t* owners, const uint64_t* pins, const int32_t* dc,
    const int64_t* off, const int32_t* rates, const int64_t* bytes
) {
    same_handoff(a,layer);
    const int r=a.reserved;
    if (a.phase!=Ready || a.fence_cookie || !supported(m) || a.step!=uint64_t(m[7]) || a.epoch!=uint64_t(m[10]) ||
        a.idx<layer*experts || a.idx>=(layer+1)*experts || a.slot!=spare(m,layer) ||
        slots[a.idx]>=0 || owners[a.slot]!=-1 || dc[a.slot]>=0 || pins[a.slot]!=a.step ||
        a.nbytes!=uint64_t(size(a.idx,rates,bytes)) || off[a.slot]<0 || (off[a.slot]&15) ||
        off[a.slot+1]-off[a.slot]!=max_bytes || r < -1 || r>=m[5]) __trap();
    if (r>=0 && (owners[r]!=-1 || pins[r]!=a.step || dc[r]>=0 || off[r]<0 ||
        (off[r]&15) || off[r+1]-off[r]!=int64_t(a.nbytes) || off[r+1]>off[a.slot])) __trap();
}

// Work from the same temporary bytes that feed the original cold wave.
// Only the real planner can choose a persistent destination.
extern "C" __global__ void early_move(
    uint8_t* pool, const int64_t* m, const int32_t* slots,
    const int32_t* owners, const uint64_t* pins, const int32_t* dc,
    const int64_t* off, const int32_t* rates, const int64_t* bytes, int layer
) {
    const auto& a=early_tickets[layer&1];
    if (a.phase==Empty || a.phase==Draining) return;
    check_ready(a,layer,m,slots,owners,pins,dc,off,rates,bytes);
    if (a.reserved<0) return;
    auto* dst=reinterpret_cast<uint4*>(pool+off[a.reserved]);
    const auto* src=reinterpret_cast<const uint4*>(pool+off[a.slot]);
    const unsigned count=unsigned(a.nbytes/sizeof(uint4));
    const unsigned stride=gridDim.x*blockDim.x;
    for (unsigned j=blockIdx.x*blockDim.x+threadIdx.x; j<count; j+=stride)
        dst[j]=src[j];
}

// Publish only after a full edge from all copy blocks and the final consumer.
// A late wrong guess can cross layer boundaries but never a graph boundary.
extern "C" __global__ void early_finish(
    uint8_t* control, uint64_t* dev_comp, const int64_t* m, int32_t* slots,
    const int32_t* hosts, int32_t* owners, const uint64_t* pins,
    int32_t* dc, const uint64_t* dv, const int32_t* howner, int32_t* hc, const uint64_t* hv,
    uint8_t* dn, uint8_t* hn, uint8_t* unpack, uint64_t* expected,
    const int64_t* off, const int32_t* rates, const int64_t* bytes, int layer
) {
    if (blockIdx.x || threadIdx.x) return;
    auto& a=early_tickets[layer&1];
    if (a.phase==Ready) {
        check_ready(a,layer,m,slots,owners,pins,dc,off,rates,bytes);
        if (a.host<0 || a.host>=m[4] || hosts[a.idx]!=a.host ||
            howner[a.host]!=a.idx%experts || hc[a.host]>=0 || (unpack && unpack[a.slot])) __trap();
        if (a.reserved>=0) {
            if (unpack) unpack[a.reserved]=0;
            owners[a.reserved]=a.idx;
            slots[a.idx]=a.reserved;
        }
        a.phase=Empty;
    }
    const bool last=layer==layers-1;
    for (int i=0;i<(last ? 2 : 1);++i) {
        auto& t=early_tickets[(layer+i)&1];
        if (t.phase==Empty) continue;
        auto* hdr=reinterpret_cast<ControlHeader*>(control);
        const bool dev=is_dev_completions(hdr,dev_comp);
        uint64_t* comp=dev ? dev_comp : completions_ptr(hdr,dev_comp);
        retire(t,last,hdr,comp,dev,m,slots,hosts,owners,pins,dc,dv,howner,hc,hv,dn,hn,expected);
        if (last && t.phase!=Empty) __trap();
    }
    if (last) log_counts(uint64_t(m[7]));
}
} // namespace tiered_moe::early
