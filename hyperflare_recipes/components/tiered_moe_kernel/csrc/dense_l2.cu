// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "dense_l2.cuh"
#include "kernels_decl.cuh"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace tiered_moe {
namespace dense_l2 {

struct Hint {
    const uint8_t* base;

    __device__ __forceinline__ void operator()(unsigned offset, unsigned count) const {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(base + offset), "r"(count) : "memory");
    }
};

// Pass each tensor as a separate pointer argument for graph relocation.
// Only the issue kernels participate in the dependency graph. A cache miss
// or eviction never changes which data a projection reads.
__global__ __launch_bounds__(32) void warm_projections(
    const uint8_t* d, const uint8_t* ds, const uint8_t* q, const uint8_t* qs,
    const uint8_t* a, const uint8_t* as, unsigned d_size, unsigned q_size, unsigned a_size
) {
    if (threadIdx.x != 0) return;
    visit(d_size,       0, blockIdx.x, gridDim.x, Hint{d});
    visit(d_size / 32, 17, blockIdx.x, gridDim.x, Hint{ds});
    visit(q_size,      34, blockIdx.x, gridDim.x, Hint{q});
    visit(q_size / 32, 86, blockIdx.x, gridDim.x, Hint{qs});
    visit(a_size,     109, blockIdx.x, gridDim.x, Hint{a});
    visit(a_size / 32, 132, blockIdx.x, gridDim.x, Hint{as});
}

__global__ __launch_bounds__(32) void warm_output(
    const uint8_t* b, const uint8_t* bs, unsigned size
) {
    if (threadIdx.x != 0) return;
    visit(size,       0, blockIdx.x, gridDim.x, Hint{b});
    visit(size / 32, 74, blockIdx.x, gridDim.x, Hint{bs});
}

bool valid_layout(const std::vector<torch::Tensor>& ranges) {
    if (ranges.size() != 2 && ranges.size() != 6) return false;
    const auto device = c10::cuda::current_device();
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto& t = ranges[i];
        if (!t.is_cuda() || t.get_device() != device || !t.is_contiguous()
            || !t.nbytes() || t.nbytes() > (1u << 30) || t.nbytes() % 16
            || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) return false;
        if (i % 2 && t.nbytes() * 32 != ranges[i - 1].nbytes()) return false;
    }
    return true;
}

}  // namespace dense_l2

bool prepare_dense_l2(const std::vector<torch::Tensor>& ranges) {
    if (!dense_l2::valid_layout(ranges)) return false;
    for (const auto& t : ranges) {
        cudaPointerAttributes attr{};
        C10_CUDA_CHECK(cudaPointerGetAttributes(&attr, t.data_ptr()));
        if (attr.type != cudaMemoryTypeDevice || attr.device != t.get_device()) return false;
    }
    static std::atomic<uint64_t> loaded{0};
    prematerialize_kernels_once(loaded, dense_l2::warm_projections, dense_l2::warm_output);
    return true;
}

void prefetch_dense_l2(const std::vector<torch::Tensor>& ranges) {
    TORCH_CHECK(dense_l2::valid_layout(ranges), "invalid dense L2 projection ranges");
    const auto ptr = [&](int i) { return static_cast<const uint8_t*>(ranges[i].data_ptr()); };
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (ranges.size() == 6) {
        dense_l2::warm_projections<<<dense_l2::blocks, 32, 0, stream>>>(
            ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5),
            ranges[0].nbytes(), ranges[2].nbytes(), ranges[4].nbytes());
    } else {
        dense_l2::warm_output<<<dense_l2::blocks, 32, 0, stream>>>(ptr(0), ptr(1), ranges[0].nbytes());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tiered_moe
