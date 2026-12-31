// SPDX-License-Identifier: Apache-2.0
#pragma once
// K64a, one card, full host copy. The warp reservation pass has finished
// and all of the current layer's hits (and winners) are pinned. A small
// physical bypass spans only the first meta[6] positions of each wave.
// For a later miss that has no destination, claim an unpinned same-size
// slot. The normal completion path still verifies both tickets and publishes
// the new owner. Never replace a hit or an in-flight copy.
#include "expert_pool.cuh"
namespace tiered_moe::expert_pool {

__device__ __forceinline__ void fill_overflow(
    int32_t* cold, int n, int base, int width, int pending, const int64_t* meta,
    uint64_t step, const uint64_t* directory, int32_t* owners,
    int32_t* slots, uint64_t* pin, const int32_t* tickets,
    const int32_t* rates, const int64_t* lengths, const int64_t* offsets
) {
    // Single producer in thread zero. Each class's cursor advances only
    // within this layer, so a prefix of the class list is repeatedly used
    // on long prompts. Reusing these entries protects unrelated hot slots.
    // Decode only. Retain the 16-slot physical ABI and metadata. Positions
    // 13 and 14 are exclusive spares, and 15 is their end offset. A pending
    // copy already has a destination, even if its claim occurs in wave 1.
    constexpr int bypass = early::spare_start;
    static_assert(bypass==13 && early::bypass==16);
    if (!step || width!=64 || n<0 || n>early::max_routes || base<0 || base%384 ||
        base>=40*384 || meta[0]!=40 || meta[1]!=384 || meta[4]!=40*384 ||
        meta[5]<=0 || meta[5]>meta[4] || meta[6]!=16 || meta[3]!=meta[5]+16 ||
        !active(meta,directory)) __trap();
    int cursor[8] = {};
    for (int m = bypass; m < n; ++m) {
        if (m % width < bypass) continue;
        const int entry = cold[m];
        if (entry < 0) __trap();
        const int e = entry % SMEM_CAP;
        if (e >= meta[1] || slots[base+e]!=-1) __trap();
        if (entry>=SMEM_CAP || base+e==pending) continue;
        const int rate = rates[base + e];
        if (rate < 0 || rate >= 8) __trap();
        const uint64_t span = directory[1 + rate];
        const int start = span_first(span);
        const int end = int(uint32_t(span));
        if (start < 9 || end <= start || end > 9 + meta[5]) __trap();
        const int count = end - start;
        int found = -1;
        while (cursor[rate] < count) {
            const uint64_t word = directory[start + cursor[rate]++];
            if (word >= uint64_t(meta[5])) __trap();
            const int s = int(word);
            if (pin[s] == step) continue;
            const int old = owners[s];
            if (old < 0 || old >= meta[4] || slots[old] != s || tickets[s] >= 0 ||
                rates[old] != rate || lengths[rate]<=0 || lengths[rate]>17694720 ||
                offsets[s]<0 || (offsets[s]&4095) || offsets[s+1]<offsets[s] ||
                offsets[s + 1] - offsets[s] != lengths[rate]) __trap();
            found = s;
            break;
        }
        if (found < 0) __trap();
        pin[found] = step;
        slots[owners[found]] = -1;
        owners[found] = -1;
        cold[m] = pack(e, found, SMEM_CAP);
    }
}
} // namespace tiered_moe::expert_pool
