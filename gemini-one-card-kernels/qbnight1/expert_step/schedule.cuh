// SPDX-License-Identifier: Apache-2.0
// TP1, complete single-extent mirror, K64a replacement order. One graph execution
// at a time, as for the original directory and its single transfer producer.
#pragma once
#include <stdint.h>

namespace few {
constexpr int routes = 48;
constexpr int hidden = 5120;
constexpr int inter = 1152;
constexpr int experts = 384;
constexpr int per_row = 6;
using Mask = unsigned long long;

struct alignas(16) Job {
    Mask members;
    int expert;
    int phase;
};

struct Copy {
    uint64_t cookie;
    int ticket;
    int local;
    int expert;
    int device;
    int host;
    int persistent;
};

#if defined(__CUDACC__)
#define FEW_HD __host__ __device__ __forceinline__
#else
#define FEW_HD inline
#endif

FEW_HD int first(Mask members) {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(members)) - 1;
#else
    return __builtin_ffsll(static_cast<long long>(members)) - 1;
#endif
}

FEW_HD int take(Mask& members) {
    const int r = first(members);
    members &= members - 1;
    return r;
}

FEW_HD int chunk(Mask& members, int& r0, int& r1, int& r2, int& r3) {
    r0 = take(members);
    if (!members) return 1;
    r1 = take(members);
    if (!members) return 2;
    r2 = take(members);
    if (!members) return 3;
    r3 = take(members);
    return 4;
}

FEW_HD bool valid_copy(const Copy& p, int U, int m, int retained,
                       int device_count, int host_count, uint32_t tickets, int spare) {
    return p.local >= 0 && p.local < U && p.expert >= 0 && p.expert < experts &&
           p.device >= 0 && p.device < device_count &&
           (p.persistent == 1 ? p.device < retained :
            (p.persistent == 2 ? p.device==spare : (p.persistent == 0 && m >= 0 && m < 13 && p.device == retained + m))) &&
           p.host >= 0 && p.host < host_count && p.ticket >= 0 &&
           uint32_t(p.ticket)<tickets && (p.persistent==2 ? uint32_t(p.ticket)>=(tickets>>1)
                  : uint32_t(p.ticket)<(tickets>>1)) && p.cookie!=0;
}
#undef FEW_HD
} // namespace few
