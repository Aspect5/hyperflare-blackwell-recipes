// SPDX-License-Identifier: Apache-2.0
#pragma once

// Trellis and zero-unpack BVT33 experts with a complete host copy can
// trade device slots without a writeback. The directory has one producer.
// All offers and reservations are temporary until the matching copy retires.
#include <cstdint>
#include <cmath>
#include <limits>

namespace tiered_moe::expert_pool {

#if defined(__CUDACC__)
#define POOL_INLINE __host__ __device__ __forceinline__
#else
#define POOL_INLINE inline
#endif

// In this mode no ages are needed for device replacement. Use that array
// for an immutable directory, in place of an extra captured allocation.
// Word zero tags the representation. The next words hold [begin,end) per
// rate, then one physical slot per persistent entry in rate-major order.
// The bypass part of the array pays for the header.
constexpr uint64_t pooled = UINT64_MAX;
constexpr int sample_count = 64;
constexpr int max_decode_rows = 64;
constexpr int count_scale = 256;
constexpr int32_t unseen = INT32_MIN;
constexpr int32_t seed = -32 * count_scale;

// Legacy single-extent Trellis passes atoms=0 even when its default
// needs_unpack argument is set. BVT33 stores both atoms in one RAM extent.
POOL_INLINE bool supported_layout(int atoms, int needs_unpack) {
    return atoms == 0 || ((atoms == 1 || atoms == 2) && needs_unpack == 0);
}

POOL_INLINE bool active(const int64_t* meta, const uint64_t* directory) {
    return meta[5] > 0 && meta[6] > 0 && meta[12] == 0 &&
           directory && directory[0] == pooled;
}

POOL_INLINE uint64_t span(int first, int end) {
    return (uint64_t(uint32_t(first)) << 32) | uint32_t(end);
}

POOL_INLINE int span_first(uint64_t bounds) { return int(bounds >> 32); }
POOL_INLINE int span_size(uint64_t bounds) { return int(uint32_t(bounds)) - span_first(bounds); }

// A key is 32*log2(sum of age-weighted requests) plus the current round.
// Keep timestamps relative to an epoch, independent of the monotonic
// directory clock used for pins and completion fences. One shift per
// million rounds bounds both the key and the signed difference forever.
constexpr uint32_t epoch_rounds = 1u << 20;
constexpr int32_t epoch_units = int32_t(epoch_rounds) * count_scale;
constexpr int32_t expired = -513 * count_scale;

POOL_INLINE bool epoch_start(uint64_t step, uint64_t layers) {
    const uint64_t offset = step - 1;
    return (offset & (epoch_rounds - 1)) == 0 && offset != 0 &&
           (offset / epoch_rounds) % layers == 0;
}

POOL_INLINE uint32_t round_at(uint64_t step, const int64_t* meta) {
    return uint32_t((step - 1) / uint64_t(meta[0])) & (epoch_rounds - 1);
}

POOL_INLINE int32_t shift_key(int32_t key) {
    if (key == unseen) return unseen;
    return key < epoch_units + expired ? expired : key - epoch_units;
}

POOL_INLINE int32_t relative(int32_t key, uint32_t round) {
    if (key == unseen) return unseen;
    return key - int32_t(round & (epoch_rounds - 1)) * count_scale;
}

POOL_INLINE int32_t touch(int32_t key, uint32_t round) {
    const int32_t base = int32_t(round & (epoch_rounds - 1)) * count_scale;
    const int32_t diff = relative(key, round);
    if (diff < -512 * count_scale) return base;
    const float rounds = float(diff) / (32 * count_scale);
    const float increment = log2f(1.0f + exp2f(rounds));
    return base + int32_t(increment * (32 * count_scale) + 0.5f);
}

POOL_INLINE int index(int count, uint32_t step, int lane) {
    const uint32_t n = uint32_t(count);
    const uint32_t k = n < sample_count ? n : sample_count;
    const uint32_t first = ((step * 2654435769u) >> 1) % n;
    const uint32_t offset = first + uint32_t(lane) * n / k;
    return int(offset >= n ? offset - n : offset);
}

POOL_INLINE int32_t pack(int expert, int slot, int stride) {
    return expert + (slot + 1) * stride;
}

POOL_INLINE int reserved(int value, int stride) { return value / stride - 1; }

// Each miss needs one demand ticket except the expert claimed from
// prediction. Its existing ticket belongs to the background partition.
// The caller bounds misses by the size of the demand partition.
struct DemandBatch {
    uint64_t cursors;
    uint32_t capacity;
    int claim;  // Miss index, or the miss count when no prediction matched.

    POOL_INLINE int rank(int miss) const { return miss - (miss > claim); }

    POOL_INLINE uint32_t ticket(int miss) const {
        const uint32_t start = uint32_t(cursors);
        const uint32_t index = (start < capacity ? start : 0) + rank(miss);
        return index < capacity ? index : index - capacity;
    }

    POOL_INLINE uint64_t advance(int misses) const {
        return (cursors & 0xffffffff00000000ULL) | ticket(misses);
    }
};

// Lane i holds samples i and i + 32. Ties go to the earlier sample
// across the entire warp, even when the later one has a lower lane ID.
struct Candidate {
    int32_t key = INT32_MAX;
    int slot = -1;
    int owner = -1;
};

struct CandidatePair {
    Candidate low, high;

    POOL_INLINE int32_t minimum() const { return low.key < high.key ? low.key : high.key; }

    POOL_INLINE int rank(int lane, int32_t best) const {
        if (low.key == best) return lane;
        if (high.key == best) return lane + 32;
        return sample_count;
    }

    POOL_INLINE Candidate take(int rank) {
        Candidate winner = rank < 32 ? low : high;
        if (rank < 32) low.key = INT32_MAX;
        else high.key = INT32_MAX;
        return winner;
    }
};

POOL_INLINE bool matches(int slot, int64_t expected, int64_t slots, int host, int64_t hosts,
                         int mapped, int ticket, uint32_t tickets, uint64_t cookie,
                         int device_ticket, uint64_t device_cookie,
                         int host_ticket, uint64_t host_cookie) {
    return slot >= 0 && slot == expected && slot < slots && host >= 0 && host < hosts &&
           mapped == host && ticket >= 0 && uint32_t(ticket) < tickets && cookie &&
           device_ticket == ticket && host_ticket == ticket &&
           device_cookie == cookie && host_cookie == cookie;
}

#undef POOL_INLINE

#if defined(__CUDACC__)
// Called by the single initialization thread after it has waited for all
// preloads. Every rate has the same stride across layers. The existing
// allocation and the host table remain unchanged.
__device__ __forceinline__ void initialize(
    int64_t* meta, int rates, int active_max, int atoms,
    const int32_t* slots, const int32_t* hosts, int32_t* owners,
    const int32_t* host_owners, int32_t* scores, uint64_t* directory
) {
    const int layers = int(meta[0]), experts = int(meta[1]);
    const int64_t persistent = meta[5];
    if (!supported_layout(atoms, 0) || meta[12] || meta[4] != meta[0] * experts ||
        meta[6] < rates + 1 || meta[6] < active_max || !persistent ||
        persistent > (INT32_MAX - experts) / SMEM_CAP || meta[4] > INT32_MAX) return;
    for (int i = 0; i < meta[4]; ++i) {
        const int host = hosts[i];
        const int slot = slots[i];
        if (host < 0 || host >= meta[4] || host_owners[host] != i % experts ||
            (slot >= 0 && (slot >= persistent || owners[slot] != i % experts))) return;
    }
    int cursor = 1 + rates;
    for (int r = 0; r < rates; ++r) {
        const int first = cursor;
        for (int l = 0; l < layers; ++l) {
            const int from = int(m_r_vram_base(meta, layers, rates, l, r));
            const int count = int(m_r_vram_cap(meta, layers, rates, l, r));
            for (int s = from; s < from + count; ++s) {
                const int e = owners[s];
                if (e < 0 || e >= experts || slots[l * experts + e] != s) __trap();
                directory[cursor++] = s;
                owners[s] = l * experts + e;
            }
        }
        directory[1 + r] = span(first, cursor);
    }
    if (cursor != 1 + rates + persistent) __trap();
    for (int i = 0; i < meta[4]; ++i) scores[i] = slots[i] < 0 ? unseen : seed;
    directory[0] = pooled;
}

// Called by every thread of the sole directory producer, including on
// empty demand and on prompt steps that leave the resident set alone.
__device__ __forceinline__ void begin_step(uint64_t step, const int64_t* meta, int32_t* scores) {
    if (!epoch_start(step, uint64_t(meta[0]))) return;
    for (int i = int(threadIdx.x); i < meta[4]; i += int(blockDim.x)) {
        scores[i] = shift_key(scores[i]);
    }
    __syncthreads();
}

// All hits are pinned. Size classes have disjoint slots, so each warp
// can reserve its classes independently. Within a class, visit misses
// in list order and remove each winner from the step's fixed sample.
__device__ __forceinline__ void reserve(
    int32_t* cold, int misses, int first, const int64_t* meta, uint64_t step,
    const uint64_t* directory, int32_t* owners, int32_t* slots,
    uint64_t* pin, const int32_t* tickets, const int32_t* scores,
    const int32_t* rates, const int64_t* sizes, const int64_t* offsets
) {
    static_assert(sample_count == 2 * 32);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const uint32_t round = round_at(step, meta);
    for (int base = 0; base < misses; base += 32) {
        const int m = base + lane;
        const int e = m < misses ? cold[m] : -1;
        const int requested = m < misses ? rates[first + e] : -1;
        const int32_t key = m < misses ? relative(scores[first + e], round) : unseen;
        // Finish reading the plain IDs before any warp packs slot numbers
        // into them. Pins from earlier groups exclude their winners.
        __syncthreads();
        for (int rate = warp; rate < MAX_RATES; rate += int(blockDim.x) / 32) {
            unsigned group = __ballot_sync(0xffffffffu, requested == rate);
            if (!group) continue;
            const auto bounds = directory[1 + rate];
            const int count = span_size(bounds);
            auto sample = [&](int j) -> Candidate {
                if (j >= count) return {};
                const int offset = index(count, uint32_t(step), j);
                const int s = int(directory[span_first(bounds) + offset]);
                if (s < 0 || s >= meta[5]) __trap();
                if (pin[s] == step) return {};
                const int owner = owners[s];
                if (owner < 0 || owner >= meta[4] || slots[owner] != s || tickets[s] >= 0 ||
                    rates[owner] != rate || offsets[s + 1] - offsets[s] != sizes[rate]) __trap();
                return {relative(scores[owner], round), s, owner};
            };
            CandidatePair candidates{sample(lane), sample(lane + 32)};
            while (group) {
                const int src = __ffs(group) - 1;
                group &= group - 1;
                const int32_t incoming = __shfl_sync(0xffffffffu, key, src);
                const int32_t best = __reduce_min_sync(0xffffffffu, candidates.minimum());
                if (best >= incoming) continue;
                const int rank = __reduce_min_sync(0xffffffffu, candidates.rank(lane, best));
                const int expert = __shfl_sync(0xffffffffu, e, src);
                if (lane == (rank & 31)) {
                    const auto winner = candidates.take(rank);
                    pin[winner.slot] = step;
                    slots[winner.owner] = -1;
                    owners[winner.slot] = -1;
                    cold[base + src] = pack(expert, winner.slot, SMEM_CAP);
                }
            }
        }
    }
}
#endif
}  // namespace tiered_moe::expert_pool
