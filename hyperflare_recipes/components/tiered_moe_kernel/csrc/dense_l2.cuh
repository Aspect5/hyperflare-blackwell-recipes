// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tiered_moe::dense_l2 {

constexpr unsigned tile_bytes = 16 * 1024;
constexpr unsigned blocks = 188;

// Rotate the first CTA between ranges to spread the partial final passes.
// Keep the last transfer entirely within this tensor, including for scale planes.
template <class Issue>
#ifdef __CUDACC__
__device__ __forceinline__
#endif
void visit(unsigned size, unsigned phase, unsigned block, unsigned workers, Issue issue) {
    const unsigned first = (block + phase) % workers;
    for (unsigned offset = first * tile_bytes; offset < size; offset += workers * tile_bytes) {
        const unsigned left = size - offset;
        issue(offset, left < tile_bytes ? left : tile_bytes);
    }
}

}  // namespace tiered_moe::dense_l2
