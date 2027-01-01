// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace tiered_moe::draft_lease {

#if defined(__CUDACC__)
#define LEASE_INLINE __host__ __device__ __forceinline__
#else
#define LEASE_INLINE inline
#endif

// States below open count consecutive eligible graphs. States from open count
// consecutive drafted graphs that ran without the drafter's experts. A return
// remains pending until the last transfer and the destination checks finish.
constexpr int open = 32;
constexpr int stray = 8;
constexpr int disabled = -1;
constexpr int restoring = -2;
constexpr int invalid = -3;
constexpr int chunk_bytes = 4 << 20;
constexpr int max_batch = 256;
enum class Step : int { other, wide, reader };

LEASE_INLINE int next(int state, Step step) {
    if (state == disabled) return disabled;
    if (state < 0 || state >= open + stray) return invalid;
    if (state >= open) {
        if (step == Step::other) return state;
        if (step == Step::wide) return open;
        return state + 1 < open + stray ? state + 1 : restoring;
    }
    return step == Step::wide ? state + 1 : 0;
}

LEASE_INLINE int batch_limit(uint32_t ring, uint32_t completions) {
    const uint32_t half = (ring < completions ? ring : completions) / 2;
    return half < max_batch ? int(half) : max_batch;
}

LEASE_INLINE bool received(uint64_t wanted, uint64_t observed) {
    return wanted != 0 && (wanted >> 63) == 0 && wanted == observed;
}

// Divide bytes equally between the available sizes. Spend the remainder on
// one more slot per size, smallest first. A partial slot stays inaccessible.
LEASE_INLINE int split(int64_t bytes, const int64_t* sizes, int rates, int* counts) {
    if (rates <= 0 || rates > 8 || bytes <= 0) return 0;
    int64_t spare = bytes;
    int64_t slots = 0;
    for (int r = 0; r < rates; ++r) {
        if (sizes[r] <= 0 || sizes[r] % 4096 != 0) return 0;
        const int64_t n = bytes / rates / sizes[r];
        if (n >= INT32_MAX) return 0;
        counts[r] = int(n);
        spare -= n * sizes[r];
        slots += n;
    }
    unsigned used = 0;
    for (int i = 0; i < rates; ++i) {
        int best = -1;
        for (int r = 0; r < rates; ++r) {
            if (!(used & (1u << r)) && (best < 0 || sizes[r] < sizes[best])) best = r;
        }
        if (sizes[best] > spare) break;
        used |= 1u << best;
        ++counts[best];
        spare -= sizes[best];
        ++slots;
    }
    return slots < INT32_MAX ? int(slots) : 0;
}

#undef LEASE_INLINE
}  // namespace tiered_moe::draft_lease
