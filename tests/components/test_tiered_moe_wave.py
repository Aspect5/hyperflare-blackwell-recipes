# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check bypass retirement and wave destinations without a CUDA device."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_first_wave_reuse(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    abi = (csrc / "abi_ring.cuh").read_text()
    planner = (csrc / "prefill_planner.cu").read_text()
    start = abi.index("__device__ __forceinline__ uint8_t read_n_cmds(")
    counts = abi[start:abi.index("\n}", start) + 2]
    limits = abi[abi.index("constexpr int SMEM_CAP"):abi.index("constexpr int MAX_DEPTH_SLOTS")]
    policy = planner[planner.index("struct FirstWaveCopy"):planner.index("// Enqueue one wave")]
    source = r"""
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
using std::min;
#define __device__
#define __forceinline__ inline
void atomicMin(int* dest, int value) { *dest = min(*dest, value); }
""" + limits + counts + "\n" + policy + r"""
int main() {
    int64_t meta[7]{};
    meta[5] = 2;
    meta[6] = 4;
    int pick = NO_WAVE_COPY;
    // Two competing experts in a nonzero layer. The lower ID wins either order.
    enum Fault {
        Valid, Resident, WrongLayer, NoTicket, OtherTicket, NoCookie, OtherCookie,
        ShortGroup, Packed, NoInflightCount, NoUnpackState, NoSlotCount
    };
    auto retire = [&](int e, int slot, Fault fault) {
        int idx = 8 + e;
        int32_t resident[16]{}, owner[7]{}, in_comp[16]{}, comp[7]{};
        uint64_t in_cookie[16]{}, cookie[7]{};
        uint8_t in_count[16]{}, count[7]{}, unpack[7]{};
        resident[idx] = fault == Resident ? 0 : -1;
        owner[slot] = fault == WrongLayer ? e : idx;
        in_comp[idx] = fault == NoTicket ? -1 : 17;
        comp[slot] = fault == OtherTicket ? 18 : 17;
        in_cookie[idx] = fault == NoCookie ? 0 : 100;
        cookie[slot] = fault == OtherCookie ? 101 : 100;
        in_count[idx] = count[slot] = 2;
        if (fault == ShortGroup) in_count[idx] = 1;
        if (fault == NoInflightCount) { in_count[idx] = 0; count[slot] = 1; }
        if (fault == NoSlotCount) { in_count[idx] = 1; count[slot] = 0; }
        unpack[slot] = fault == Packed;
        int old_owner = owner[slot], old_comp = comp[slot], old_count = count[slot];
        retire_bypass_copy(&pick, meta, e, idx, slot, resident, owner, in_comp, in_cookie,
                           comp, cookie, in_count, count, fault == NoUnpackState ? nullptr : unpack, true);
        bool match = fault == Valid || fault == Resident || fault == Packed || fault == NoUnpackState;
        if (match && slot >= 2 && slot < 6) {
            assert(owner[slot] == -1 && comp[slot] == -1 && count[slot] == 0);
        } else {
            assert(owner[slot] == old_owner && comp[slot] == old_comp && count[slot] == old_count);
        }
    };
    for (auto fault : {Resident, WrongLayer, NoTicket, OtherTicket, NoCookie, OtherCookie,
                       ShortGroup, Packed, NoInflightCount, NoUnpackState, NoSlotCount}) retire(1, 2, fault);
    retire(1, 1, Valid);
    retire(1, 6, Valid);
    assert(pick == NO_WAVE_COPY);
    retire(5, 3, Valid);
    retire(1, 2, Valid);
    retire(5, 3, Valid);
    assert(pick == MAX_STAGING_SLOTS);

    int32_t cold[32];
    for (int i = 0; i < 32; ++i) cold[i] = 2 * i + 1;
    int cases = 0, saved = 0;
    for (int width = 1; width <= 8; ++width)
    for (int size : {width, 2 * width, 2 * width + 1})
    for (int n = 0; n <= min(31, 5 * width); ++n)
    for (int rank = 0; rank <= n; ++rank)
    for (int offset = 0; offset < size; ++offset) {
        meta[6] = size;
        int key = cold[rank] * MAX_STAGING_SLOTS + offset;
        auto reuse = first_wave_copy(key, meta, cold, n, width);
        bool eligible = rank < min(width, n);
        ++cases;
        saved += reuse.index >= 0;
        assert(reuse.index == (eligible ? rank : -1));
        assert(reuse.slot == (eligible ? 2 + offset : -1));
        int32_t slots[32]{};
        for (int start = 0; start < n; start += width) {
            int count = min(width, n - start);
            int buf = size >= 2 * width ? (start / width) % 2 : 0;
            auto swap = wave_exchange(slots, 2, size, start, count, buf, width, reuse);
            bool taken[32]{};
            if (size >= 2 * width && start > 0) {
                for (int i = 0; i < width; ++i) taken[slots[(buf ^ 1) * width + i]] = true;
            }
            for (int i = 0; i < count; ++i) {
                int dst = i == reuse.index ? reuse.slot : swap.destination(2 + buf * width + i);
                assert(dst >= 2 && dst < 2 + size && !taken[dst]);
                slots[buf * width + i] = dst;
                taken[dst] = true;
            }
            reuse = {-1, -1};
        }
    }
    std::printf("First wave retained %d of %d candidate copies including late and inactive experts.\n", saved, cases);
}
"""
    path = tmp_path / "wave.cpp"
    path.write_text(source)
    binary = tmp_path / "wave"
    subprocess.run([cxx, "-std=c++17", "-O2", str(path), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
