// SPDX-License-Identifier: Apache-2.0
// Input sizes are the signed PAIR8K 1x8 target matrices. These are hints,
// never ticketed DMA or reads from a routed expert slot.
#pragma once
#include <stdint.h>
namespace fresh {
#ifdef __CUDACC__
#define FRESH_BOTH __host__ __device__ __forceinline__
#else
#define FRESH_BOTH constexpr inline
#endif
constexpr unsigned stripe = 16384, blocks = 188;
constexpr unsigned d = 5120 * 1792, q = 1280 * 32768;
constexpr unsigned a = 8 * 4096 * 1024, o = 8192 * 5120;
constexpr unsigned early_bytes = (d + q + a) / 32 * 33;
constexpr unsigned late_bytes = o / 32 * 33;
static_assert(early_bytes == 87318528 && late_bytes == 43253760);

// One issuing lane per warp. Rotate the first CTA of each slice to spread
// the tails (including the non-16-KiB tail of the D scales). No target is
// rounded up to another matrix or another allocation.
template<unsigned extent, unsigned phase, class Send>
FRESH_BOTH void each(unsigned block, Send emit) {
    static_assert(extent > 0 && extent % 16 == 0 && phase < blocks);
    const unsigned start = block + phase < blocks ? block + phase : block + phase - blocks;
    for (unsigned i = start * stripe; i < extent; i += blocks * stripe) {
        emit(i, extent - i < stripe ? extent - i : stripe);
    }
}
#undef FRESH_BOTH
#ifdef __CUDACC__
struct Issue {
    const uint8_t *base;
    __device__ __forceinline__ void operator()(unsigned byte, unsigned n) const {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(base + byte), "r"(n) : "memory");
    }
};
#endif
} // namespace fresh
