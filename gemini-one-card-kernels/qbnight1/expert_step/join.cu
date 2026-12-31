// SPDX-License-Identifier: Apache-2.0
// Experiment on K64a's complete mirror. The retained list can run on both
// PAIR8K shards while the late list waits. Each list owns disjoint route rows.
#include "ring_device.cuh"
#include "expert_pool.cuh"
#include "schedule.cuh"
#include "p8k_dec_common.cuh"
#include "signature.cuh"
#include "one_pick.cuh"
#include "landing.cuh"
#include "overflow.cuh"

namespace few {
__device__ __align__(256) Job work[routes];
__device__ __align__(256) Copy issued[routes];
__device__ __align__(256) uint16_t intermediate[2][routes * inter];
__device__ __align__(256) uint16_t second[routes * hidden];
__device__ int ncopy;
__device__ int current_layer;
__device__ uint64_t current_step;
__device__ uint64_t* completion_buffer;
__device__ uint32_t ntickets;
__device__ int device_tickets;

using namespace tiered_moe;

__device__ __forceinline__ void bind(int e, int idx, int s, int64_t slab,
                                      const int64_t* offsets, const int32_t* rates,
                                      const int64_t* sizes, int64_t* w13, int64_t* w2) {
    const uint64_t begin = slot_byte_off(s, slab, offsets);
    const uint64_t length = expert_extent_bytes(idx, slab, rates, sizes);
    if ((begin & 4095) || !length || length % 12 || length > 17694720) __trap();
    const int64_t base = int64_t(begin >> 2), stride = int64_t(length / 12);
    w13[2 * e] = base;
    w13[2 * e + 1] = base + stride;
    w2[e] = base + 2 * stride;
}

// Arguments 0..54 are the parent demand ABI. Last two are taken from bind.
// Host calls and launch dimensions are fixed by the signed graph builder.
extern "C" __global__ __launch_bounds__(128, 4) void few_demand(
    FEW_ARGS, int64_t* layer_w13_base_upload, int64_t* layer_w2_base
) {
    const int t = threadIdx.x;
    if (dir_meta[6]!=early::bypass || dir_meta[5]<=0 || dir_meta[5]>dir_meta[4]) __trap();
    if (!t && !layer && (early::early_tickets[0].phase!=early::Empty ||
                           early::early_tickets[1].phase!=early::Empty)) __trap();
    const int first_idx = layer * E;
    const int count = T_cap * per_row;
    if (blockDim.x != 128 || T_cap < 1 || T_cap > routes / per_row ||
        num_valid_tokens_ptr != nullptr || top_k != per_row || E != experts ||
        tile_start != -1 || tile_end != -1 || wait_inline || !direct_p8_mode ||
        num_rates != 8 || S_active != 128 || atom_cfg.atoms_per_expert ||
        dir_meta[0] != 40 || dir_meta[1] != E || layer < 0 || layer >= dir_meta[0] ||
        dir_meta[4] != dir_meta[0] * E || dir_meta[5] + dir_meta[6] != dir_meta[3] ||
        !expert_pool::active(dir_meta, vram_last_use)) __trap();

    __shared__ Mask members[experts];
    __shared__ int32_t miss[routes], local[routes], leaders[2], pending[2];
    __shared__ uint64_t step;
    for (int i = t; i < experts; i += 128) members[i] = 0;
    if (t == 0) {
        step = uint64_t(++dir_meta[7]);
        current_layer = layer;
        current_step = step;
    }
    __syncthreads();
    const int e = t < count ? route_ids[t] : -1;
    const bool valid = uint32_t(e) < experts;
    if (t < count) {
        // -1 is the masked top-k sentinel. Any other corrupt id is fatal.
        if (!valid && e != -1) __trap();
        if (valid) atomicOr(&members[e], Mask(1) << t);
        out_local_ids[t] = e;
        out_weights[t] = valid ? route_weights[t] : 0.f;
    }
    __syncthreads();

    const int warp = t >> 5;
    const Mask mask = valid ? members[e] : 0;
    const bool leader = valid && first(mask) == t;
    const int idx = first_idx + e;
    const int hit = leader ? vram_slot[idx] : -1;
    const bool cold = leader && hit < 0;
    const unsigned uniq = __ballot_sync(0xffffffffu, leader);
    const unsigned missing = __ballot_sync(0xffffffffu, cold);
    if (t == 0 || t == 32) {
        leaders[warp] = __popc(uniq);
        pending[warp] = __popc(missing);
    }
    if (t < count) work[t] = Job{leader ? mask : 0, e, int(cold)};
    __syncthreads();
    const int U = leaders[0] + leaders[1], M = pending[0] + pending[1];
    if (M < 0 || M > routes || M > U || U > count) __trap();
    const unsigned lower = (1u << (t & 31)) - 1u;
    const int u = (warp ? leaders[0] : 0) + __popc(uniq & lower);
    if (t == 0) {
        *active_count_out = U;
        ncopy = M;
        dir_meta[13] += U - M;
    }
    if (t >= U) active_expert_ids[t] = -1;
    if (leader) {
        if (inflight_slot[idx] >= 0 || ram_inflight_slot[idx] >= 0 ||
            uint32_t(expert_rate_all[idx]) >= uint32_t(num_rates)) __trap();
        active_expert_ids[u] = e;
        gather_src_slots[u] = hit;
        wait_comp_slots[u] = -1;
        wait_cookies[u] = 0;
        wait_n_cmds[u] = 0;
        admit_score[idx] = expert_pool::touch(admit_score[idx], expert_pool::round_at(step, dir_meta));
        if (cold) {
            const int m = (warp ? pending[0] : 0) + __popc(missing & lower);
            miss[m] = e;
            local[m] = u;
        } else {
            const int rate = expert_rate_all[idx];
            if (hit >= dir_meta[5] || vram_owner[hit] != idx || vram_slot_comp[hit] >= 0 ||
                vram_slot_needs_unpack[hit] ||
                vram_slot_byte_off[hit + 1] - vram_slot_byte_off[hit] != rate_bytes[rate]) __trap();
            vram_pin_step[hit] = step;
            bind(e, idx, hit, dir_meta[2], vram_slot_byte_off, expert_rate_all, rate_bytes,
                 layer_w13_base_upload, layer_w2_base);
        }
    }
    __syncthreads();
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    if (!t) {
        if (!layer) early::start_counts();
        const bool dev=is_dev_completions(hdr,dev_comp);
        early::classify(layer,miss,M,hdr,completions_ptr(hdr,dev_comp),dev,
               dir_meta,comp_slot_expected,vram_slot,ram_slot,
               vram_owner,vram_pin_step,vram_slot_comp,vram_slot_cookie,
               ram_owner,ram_slot_comp,ram_slot_cookie,vram_slot_n_cmds,ram_slot_n_cmds,
               vram_slot_byte_off,ram_slot_byte_off);
    }
    if (!M) return;
    // No warp may cache the old tail from before the cancellation marker.
    __syncthreads();
    __shared__ uint64_t cap, head, tail;
    __shared__ uint64_t* comp;
    __shared__ uint32_t tickets;
    __shared__ int is_device;
    // Begin the control header reads alongside the eviction warp.
    if (t == 32) {
        const bool is_dev = is_dev_completions(hdr, dev_comp);
        device_tickets = is_device = is_dev;
        completion_buffer = comp = is_dev ? dev_comp : completions_ptr(hdr, dev_comp);
        ntickets = tickets = hdr->completion_slots;
        cap = hdr->ring_capacity;
        tail = hdr->cmd_tail;
        head = ld_acquire_sys_u64(&hdr->cmd_head);
    }
    expert_pool::reserve(miss, M, first_idx, dir_meta, step, vram_last_use,
                         vram_owner, vram_slot, vram_pin_step, vram_slot_comp, admit_score,
                         expert_rate_all, rate_bytes, vram_slot_byte_off);
    __syncthreads();
    // The allocation has 16 transient positions regardless of the 128-row ABI.
    // Complete the normal retain pass before assigning any forced destination.
    if (M>early::spare_start) {
        if (!t) {
            const auto& q=early::early_tickets[layer&1];
            const int predicted=q.phase==early::Pending ? q.idx : -1;
            expert_pool::fill_overflow(miss,M,first_idx,64,predicted,dir_meta,step,
                vram_last_use,vram_owner,vram_slot,vram_pin_step,vram_slot_comp,
                expert_rate_all,rate_bytes,vram_slot_byte_off);
        }
        __syncthreads();
    }
    if (uint32_t(M) > tickets / 2 || !comp_slot_expected || !cap || !comp) __trap();

    // Prepare offsets for all missing rows. Only resident work may read weights
    // until the graph edge from few_wait. No persistent owner is installed here.
    if (t < M) {
        const int entry = miss[t], exp = entry % SMEM_CAP;
        const int uid = local[t], id = first_idx + exp, host = ram_slot[id];
        const int reserved = expert_pool::reserved(entry, SMEM_CAP);
        // A guess has no ownership. It can replace one submission only after
        // the ordinary placement pass has selected that row's destination.
        const auto& pending=early::early_tickets[layer&1];
        const bool claim=pending.phase==early::Pending && pending.idx==id;
        if (!claim && reserved<0 && t>=early::spare_start) __trap();
        const int dest=claim ? early::spare(dir_meta,layer) :
                       reserved>=0 ? reserved : int(dir_meta[5])+t;
        if (uid<0 || uid>=U || active_expert_ids[uid]!=exp || host<0 || host>=dir_meta[4] ||
            ram_owner[host]!=exp || vram_slot[id]>=0 || dest<0 || dest>=dir_meta[3] ||
            vram_owner[dest]!=-1 || reserved < -1 || reserved>=dir_meta[5]) __trap();
        if (reserved>=0 && (vram_owner[reserved]!=-1 || vram_pin_step[reserved]!=step ||
            vram_slot_comp[reserved]>=0 ||
            vram_slot_byte_off[reserved+1]-vram_slot_byte_off[reserved]!=rate_bytes[expert_rate_all[id]])) __trap();
        if (claim) {
            early::check_ticket(pending,dir_meta,layer,id,host,tickets,comp_slot_expected,
                vram_slot_comp,vram_slot_cookie,ram_slot_comp,ram_slot_cookie,vram_slot_n_cmds,ram_slot_n_cmds);
            if (pending.reserved!=-1 || pending.step!=step || pending.slot!=dest ||
                vram_pin_step[dest]!=step || vram_slot_needs_unpack[dest] ||
                pending.nbytes!=uint64_t(early::size(id,expert_rate_all,rate_bytes))) __trap();
        } else if (vram_slot_comp[dest]>=0 || ram_slot_comp[host]>=0) __trap();
        const int64_t size = rate_bytes[expert_rate_all[id]];
        if ((ram_slot_byte_off[host] & 4095) ||
            (host + 1 < dir_meta[4] && ram_slot_byte_off[host + 1] - ram_slot_byte_off[host] != size) ||
            (dest + 1 < dir_meta[3] && vram_slot_byte_off[dest + 1] - vram_slot_byte_off[dest] < size)) __trap();
        gather_src_slots[uid] = dest;
        bind(exp, id, dest, dir_meta[2], vram_slot_byte_off, expert_rate_all, rate_bytes,
             layer_w13_base_upload, layer_w2_base);
    }
    __syncthreads();
    if (t == 0) {
        uint64_t write = tail, read = head;
        for (int m = 0; m < M; ++m) {
            const int exp = miss[m] % SMEM_CAP, id = first_idx + exp, uid = local[m];
            const int host = ram_slot[id], dest = gather_src_slots[uid];
            if (dest>=dir_meta[5]+early::spare_start) {
                auto& a=early::early_tickets[layer&1];
                if (a.phase!=early::Pending || a.idx!=id || a.slot!=dest ||
                    a.host!=host || a.step!=step || a.reserved!=-1) __trap();
                a.reserved=expert_pool::reserved(miss[m],SMEM_CAP);
                a.phase=early::Claimed;
                early::handoff[layer&1]=a;
                wait_comp_slots[uid]=a.completion;
                wait_cookies[uid]=a.cookie;
                wait_n_cmds[uid]=uint8_t(early::parts(a.nbytes));
                issued[m]=Copy{a.cookie,a.completion,uid,exp,dest,host,2};
                continue;
            }
            uint32_t ticket = 0;
            uint64_t cookie = 0;
            uint8_t commands = 0;
            if (!submit_expert_host_to_dev(hdr, cap, comp, tickets, is_device, comp_slot_expected,
                    write, read, dir_meta, atom_cfg, id, host, dest, dir_meta[2], PRIO_DEMAND,
                    dir_meta[10], true, ram_slot_format, vram_slot_needs_unpack, ticket, cookie, commands,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes) ||
                commands != 1 || ticket >= tickets / 2 || !cookie) __trap();
            wait_comp_slots[uid] = vram_slot_comp[dest] = ram_slot_comp[host] = ticket;
            wait_cookies[uid] = vram_slot_cookie[dest] = ram_slot_cookie[host] = cookie;
            wait_n_cmds[uid] = vram_slot_n_cmds[dest] = ram_slot_n_cmds[host] = commands;
            issued[m] = Copy{cookie, int(ticket), uid, exp, dest, host, int(dest < dir_meta[5])};
        }
        dir_meta[14] += M;
        if (write!=tail) commit_ring_tail(hdr, cap, write);
    }
}

// One CTA runs beside resident FC1 and FC2. Exact per-command identity, full
// completion with acquire semantics, then commit the owner or leave bypass free.
extern "C" __global__ __launch_bounds__(64) void few_wait(FEW_ARGS) {
    const int m = threadIdx.x;
    const int M = ncopy;
    if (M < 0 || M > routes || current_step != uint64_t(dir_meta[7]) || current_layer != layer) __trap();
    if (m >= M) return;
    const Copy p = issued[m];
    const bool predicted=p.persistent==2;
    const int spare=early::spare(dir_meta,layer);
    if (!valid_copy(p,*active_count_out,m,int(dir_meta[5]),int(dir_meta[3]),int(dir_meta[4]),ntickets,spare)) __trap();
    const int uid = p.local, id = layer * E + p.expert, dest = p.device, host = p.host, ticket = p.ticket;
    const unsigned piece_count=predicted ? early::parts(early::early_tickets[layer&1].nbytes) : 1;
    if (gather_src_slots[uid] != dest || active_expert_ids[uid] != p.expert ||
        ram_owner[host] != p.expert || vram_slot[id] >= 0 || vram_owner[dest] != -1 ||
        vram_slot_needs_unpack[dest] || vram_slot_n_cmds[dest] != piece_count || ram_slot_n_cmds[host] != piece_count ||
        wait_n_cmds[uid] != piece_count || wait_comp_slots[uid] != ticket || wait_cookies[uid] != p.cookie ||
        comp_slot_expected[ticket] != p.cookie ||
        !expert_pool::matches(dest, p.device, dir_meta[3], host, dir_meta[4], ram_slot[id],
            ticket, ntickets, p.cookie, vram_slot_comp[dest], vram_slot_cookie[dest],
            ram_slot_comp[host], ram_slot_cookie[host])) __trap();
    if (predicted) {
        const auto& a=early::early_tickets[layer&1];
        early::same_handoff(a,layer);
        early::check_ticket(a,dir_meta,layer,id,host,ntickets,comp_slot_expected,
             vram_slot_comp,vram_slot_cookie,ram_slot_comp,ram_slot_cookie,vram_slot_n_cmds,ram_slot_n_cmds);
        if (a.phase!=early::Claimed || a.step!=current_step || a.completion!=ticket ||
            a.cookie!=p.cookie || a.slot!=dest || vram_pin_step[dest]!=current_step ||
            a.nbytes!=uint64_t(early::size(id,expert_rate_all,rate_bytes))) __trap();
    }
    auto* hdr = reinterpret_cast<ControlHeader*>(control_raw);
    uint64_t* comp = completion_buffer;
    const bool dev = device_tickets;
    if (predicted) {
        early::acquire_all(early::early_tickets[layer&1],hdr,comp,dev,comp_slot_expected);
    } else if (!wait_cookie_group(hdr, comp, ntickets, uint32_t(ticket), 1, p.cookie, dev) ||
        ld_comp_u64(comp + ticket, dev) != p.cookie) __trap();
    vram_slot_comp[dest] = ram_slot_comp[host] = wait_comp_slots[uid] = -1;
    vram_slot_n_cmds[dest] = ram_slot_n_cmds[host] = wait_n_cmds[uid] = 0;
    wait_cookies[uid] = 0;
    if (predicted) {
        early::early_tickets[layer&1].phase=early::Ready;
    } else if (p.persistent) {
        vram_owner[dest] = id;
        vram_slot[id] = dest;
    }
}

// The original reductions and their final BF16 sum stay intact. Copy only the
// valid second-shard rows into the parent's route scratch after the first sum.
extern "C" __global__ __launch_bounds__(128) void few_restore(
        uint16_t* __restrict__ output, const int32_t* __restrict__ ids) {
    const unsigned r = blockIdx.y;
    if (uint32_t(ids[r]) >= experts) return;
    const unsigned j = (r * (hidden / 8)) + blockIdx.x * 128 + threadIdx.x;
    reinterpret_cast<uint4*>(output)[j] = reinterpret_cast<const uint4*>(second)[j];
}
} // namespace few

#include "expanded.cuh"
#include "order.cuh"
#include "up.cuh"
#include "down.cuh"
