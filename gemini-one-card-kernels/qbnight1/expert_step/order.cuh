// SPDX-License-Identifier: Apache-2.0
// Assign whole CTAs to leaders, while retaining the original row mask and offsets.
// A phase owns either the ready or late leaders. Empty CTAs do no lookup or write.
#pragma once
namespace few {
__device__ __forceinline__ int gate_route(int rank, int phase) {
    // Keep every larger graph at its original full route order.
    if (gridDim.y > 24u) return rank;
    const unsigned lane = threadIdx.x & 31u;
    Mask active = 0;
    if (lane < gridDim.y) {
        const Job j = work[lane];
        if (j.phase == phase) active = j.members;
    }
    // Each warp in the CTA has exactly the same ordered list of leaders.
    // Jobs with three or four activations are the longest. Complete both
    // shards of these before filling the trailing wave with one-row jobs.
    const int size = __popcll(active);
    const unsigned wide = __ballot_sync(0xffffffffu, size > 2);
    const unsigned pair = __ballot_sync(0xffffffffu, size == 2);
    const unsigned one  = __ballot_sync(0xffffffffu, size == 1);
    const int n = __popc(wide);
    const int m = __popc(pair);
    if (rank >= n + m + __popc(one)) return -1;
    const int offset = rank < n ? rank : rank < n + m ? rank - n : rank - n - m;
    const unsigned bits = rank < n ? wide : rank < n + m ? pair : one;
    return static_cast<int>(__fns(bits,0,offset+1));
}
}
