// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#include "abi_ring.cuh"
#include "expert_pool.cuh"
#include "kernels_decl.cuh"

namespace tiered_moe {
namespace draft_lease {

constexpr int page_bytes = 16384;

struct State {
    int streak;
    int enabled;
    int error;
    int checked;
};

struct Pool {
    ControlHeader* hdr;
    uint64_t* completions;
    uint64_t* expected;
    int64_t* meta;
    int32_t* slots;
    int32_t* owners;
    uint64_t* directory;
    uint64_t* pins;
    int32_t* tickets;
    uint64_t* cookies;
    uint8_t* commands;
    int64_t* offsets;
    const int64_t* sizes;
    int capacity;
    int rates;
    uint64_t target_bytes;
    uint64_t bytes;
};

struct Batch {
    uint32_t ticket[max_batch];
    uint64_t cookie[max_batch];
};

// The directory producer owns both cursors. Publish a bounded batch, then
// retire every exact receipt before acquiring another completion slot.
__device__ bool transfer(const Pool& p, uint32_t opcode, Batch& batch) {
    auto* hdr = p.hdr;
    const uint32_t ring = hdr->ring_capacity;
    const uint32_t count = hdr->completion_slots;
    const int limit = batch_limit(ring, count);
    if (!limit || hdr->device_pool_bytes < p.bytes ||
        (opcode != OPCODE_DISK_TO_DEV && (hdr->host_pool_bytes < p.target_bytes ||
         hdr->host_pool_bytes - p.target_bytes < p.bytes))) return false;
    const bool dev = is_dev_completions(hdr, p.completions);
    uint64_t* comp = completions_ptr(hdr, p.completions);
    uint64_t head = ld_acquire_sys_u64(&hdr->cmd_head);
    uint64_t tail = hdr->cmd_tail;
    for (uint64_t off = 0; off < p.bytes;) {
        int issued = 0;
        while (issued < limit && off < p.bytes) {
            TransferCommand cmd{};
            if (!acquire_cookie_group(hdr, ring, comp, count, dev, tail, p.meta, p.expected,
                                      1, PRIO_DEMAND, true, batch.ticket[issued], batch.cookie[issued])) return false;
            cmd.opcode = opcode;
            cmd.priority = PRIO_DEMAND;
            cmd.extent_id = uint32_t(p.meta[0] * p.meta[1] + off / chunk_bytes);
            cmd.completion_slot = batch.ticket[issued];
            cmd.host_offset = opcode == OPCODE_DISK_TO_DEV ? BOUNCE_HOST_OFFSET : p.target_bytes + off;
            cmd.device_offset = off;
            cmd.nbytes = p.bytes - off < chunk_bytes ? p.bytes - off : chunk_bytes;
            cmd.epoch = p.meta[10];
            cmd.signal_value = batch.cookie[issued++];
            if (!stage_cmd(hdr, ring, tail, head, cmd, true)) return false;
            off += cmd.nbytes;
        }
        commit_ring_tail(hdr, ring, tail);
        for (int i = 0; i < issued; ++i) {
            const auto slot = batch.ticket[i];
            if (!wait_cookie(hdr, comp, slot, batch.cookie[i], dev) ||
                !received(batch.cookie[i], ld_comp_u64(comp + slot, dev))) return false;
        }
    }
    return true;
}

__global__ void draft_lease_init(Pool p, State* state, int* status) {
    __shared__ Batch batch;
    *state = {disabled, 0, 0, 0};
    if (*status != 0 || ld_acquire_sys_u32(&p.hdr->abi_version) == 0) return;
    const int64_t experts = p.meta[0] * p.meta[1];
    const uint64_t parts = (p.bytes + chunk_bytes - 1) / chunk_bytes;
    if (p.hdr->extent_count != experts + parts || p.offsets[0] != p.bytes ||
        p.meta[3] <= 0 || p.meta[3] > p.capacity || p.meta[3] != expert_pool::extra_base(p.meta)) {
        *status = 20;
        return;
    }
    // Wake discards the entire directory, including unused indices that
    // might have been live on the previous channel generation.
    for (int i = int(p.meta[3]); i < p.capacity; ++i) {
        p.owners[i] = -1;
        p.tickets[i] = -1;
        p.commands[i] = 0;
        p.pins[i] = p.cookies[i] = 0;
    }
    state->enabled = expert_pool::active(p.meta, p.directory) && p.meta[4] == experts &&
                     p.hdr->host_pool_bytes >= p.target_bytes + p.bytes;
    state->streak = restoring;
    const bool ok = state->enabled
        ? transfer(p, OPCODE_DISK_TO_HOST, batch) && transfer(p, OPCODE_HOST_TO_DEV, batch)
        : transfer(p, OPCODE_DISK_TO_DEV, batch);
    if (!ok) *status = 21;
}

__global__ void draft_lease_enter(Pool p, State* state, Step step) {
    __shared__ Batch batch;
    const int old = state->streak;
    const int action = next(old, step);
    if (action == invalid) __trap();
    if (action == open && old != open) {
        if (!state->enabled || !expert_pool::lend(p.meta, p.directory, p.owners, p.offsets,
                                                 p.capacity, p.sizes, p.rates, p.bytes)) {
            state->streak = disabled;
            return;
        }
    }
    state->streak = action;
    if (action == restoring) {
        state->error = state->checked = 0;
        if (!expert_pool::reclaim(p.meta, p.owners, p.slots, p.pins, p.tickets, p.cookies, p.commands) ||
            !transfer(p, OPCODE_HOST_TO_DEV, batch)) __trap();
    }
}

// The export records a position-dependent 64-bit checksum per page. Check
// the actual destination even after every transfer reported success.
__global__ void draft_lease_check(State* state, const uint64_t* dst, const uint64_t* checks, int pages) {
    if (state->streak != restoring) return;
    constexpr int words = page_bytes / sizeof(uint64_t);
    const int lane = threadIdx.x % 32;
    int done = 0;
    for (int page = (blockIdx.x * blockDim.x + threadIdx.x) / 32; page < pages;
         page += gridDim.x * blockDim.x / 32) {
        uint64_t sum = 0;
        for (int j = lane; j < words; j += 32) {
            uint64_t x = dst[int64_t(page) * words + j] + (j + 1) * 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            sum += x ^ (x >> 31);
        }
        for (int d = 16; d; d >>= 1) sum += shfl_down_u64(sum, d);
        if (!lane && sum != checks[page]) atomicExch(&state->error, 1);
        ++done;
    }
    if (!lane) atomicAdd(&state->checked, done);
}

__global__ void draft_lease_finish(State* state, int pages, int* status) {
    if (state->streak != restoring || (status && *status)) return;
    if (state->error || state->checked != pages) {
        if (status) *status = 22;
        else __trap();
        return;
    }
    state->streak = state->enabled ? 0 : disabled;
}

}  // namespace draft_lease

void tiered_moe_draft_lease(
    torch::Tensor meta, std::vector<torch::Tensor> state, torch::Tensor lease,
    torch::Tensor pool, torch::Tensor offsets, torch::Tensor sizes, torch::Tensor checks,
    int64_t target_bytes, int step, c10::optional<torch::Tensor> status
) {
    using namespace draft_lease;
    TORCH_CHECK(state.size() == 28 && meta.numel() >= META_HEADER, "incomplete shared directory");
    const int64_t bytes = checks.numel() * page_bytes;
    TORCH_CHECK(checks.numel() > 0 && checks.numel() < INT32_MAX / 2 &&
                pool.numel() >= bytes && target_bytes > 0 && target_bytes % 4096 == 0 &&
                target_bytes <= INT64_MAX - bytes && sizes.numel() > 0 && sizes.numel() <= MAX_RATES &&
                lease.numel() == 4 && step >= 0 && step <= int(Step::reader),
                "invalid draft expert storage");
    const auto cap = state[12].numel();
    TORCH_CHECK(cap > 0 && cap <= (INT32_MAX - SMEM_CAP) / SMEM_CAP && offsets.numel() >= cap &&
                state[2].numel() >= cap && state[13].numel() >= cap && state[14].numel() >= cap &&
                state[15].numel() >= cap && state[16].numel() >= cap && state[21].numel() >= cap &&
                state[27].numel() >= state[1].numel(), "incomplete draft lease buffers");
    static std::atomic<uint64_t> loaded{0};
    prematerialize_kernels_once(loaded, draft_lease_init, draft_lease_enter, draft_lease_check, draft_lease_finish);
    auto u64 = [](torch::Tensor t) { return reinterpret_cast<uint64_t*>(t.data_ptr<int64_t>()); };
    auto* st = reinterpret_cast<State*>(lease.data_ptr<int32_t>());
    Pool p{reinterpret_cast<ControlHeader*>(state[0].data_ptr<uint8_t>()),
           u64(state[1]), u64(state[27]), meta.data_ptr<int64_t>(), state[2].data_ptr<int32_t>(),
           state[12].data_ptr<int32_t>(), u64(state[13]), u64(state[14]), state[15].data_ptr<int32_t>(),
           u64(state[16]), state[21].data_ptr<uint8_t>(), offsets.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(),
           int(cap), int(sizes.numel()), uint64_t(target_bytes), uint64_t(bytes)};
    auto stream = c10::cuda::getCurrentCUDAStream();
    int* result = status ? status->data_ptr<int32_t>() : nullptr;
    if (result) draft_lease_init<<<1, 1, 0, stream>>>(p, st, result);
    else draft_lease_enter<<<1, 1, 0, stream>>>(p, st, Step(step));
    if (result || step == int(Step::reader)) {
        const auto* prefix = reinterpret_cast<const uint64_t*>(pool.data_ptr<uint8_t>());
        draft_lease_check<<<1024, 256, 0, stream>>>(st, prefix, u64(checks), int(checks.numel()));
        draft_lease_finish<<<1, 1, 0, stream>>>(st, int(checks.numel()), result);
    }
}
}  // namespace tiered_moe
