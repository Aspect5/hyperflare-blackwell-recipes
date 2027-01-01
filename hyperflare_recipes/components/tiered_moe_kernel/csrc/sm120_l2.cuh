// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#ifndef FLARE_SM120_L2_HINTS
#define FLARE_SM120_L2_HINTS 1
#endif

namespace sm120_l2 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && FLARE_SM120_L2_HINTS
constexpr bool enabled = true;
#else
constexpr bool enabled = false;
#endif

// PTX 9.5 restricts direct L2 eviction qualifiers to 256-bit vectors.
// Full-fraction policies preserve the original access widths and alignment.
// Construct once outside the tile loop to reuse the descriptor.
class EvictFirst {
    uint64_t policy = 0;

public:
    __device__ __forceinline__ EvictFirst() {
        if constexpr (enabled) {
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        }
    }

    // One 16-byte aligned, read-only vector from a streamed GEMM or expert slab.
    __device__ __forceinline__ uint4 load(const uint4* ptr) const {
        if constexpr (!enabled) return __ldg(ptr);
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy) : "memory");
        return v;
    }

    __device__ __forceinline__ uint32_t load(const uint32_t* ptr) const {
        if constexpr (!enabled) return __ldg(ptr);
        uint32_t v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(v) : "l"(ptr), "l"(policy) : "memory");
        return v;
    }

    __device__ __forceinline__ void store(uint4* ptr, uint4 v) const {
        if constexpr (enabled) {
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
        } else {
            *ptr = v;
        }
    }
};

// Packed predictor rows, embeddings and their FP32 scales are immutable.
class EvictLast {
    uint64_t policy = 0;

public:
    __device__ __forceinline__ EvictLast() {
        if constexpr (enabled) {
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        }
    }

    template <typename T>
    __device__ __forceinline__ T load(const T* ptr) const {
        if constexpr (!enabled) {
            if constexpr (std::is_same_v<T, uint32_t>) return __ldg(ptr);
            return *ptr;
        }
        T v;
        if constexpr (std::is_same_v<T, uint32_t>) {
            asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(policy));
        } else if constexpr (std::is_same_v<T, float>) {
            asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(ptr), "l"(policy));
        } else if constexpr (std::is_same_v<T, int8_t>) {
            int32_t x;
            asm volatile("ld.global.L2::cache_hint.s8 %0, [%1], %2;" : "=r"(x) : "l"(ptr), "l"(policy));
            v = static_cast<int8_t>(x);
        } else if constexpr (std::is_same_v<T, uint2>) {
            asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(policy));
        } else {
            static_assert(std::is_same_v<T, int4> || std::is_same_v<T, uint4>);
            asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy));
        }
        return v;
    }
};

}  // namespace sm120_l2
