# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the tiled TrellisMX kernels with shared slots on the host, with a simulated copy worker.

With early copies, a step also asks for one expert of the next layer, as ``direct-one`` does. The
code that sends, keeps and publishes that copy is the production code as well. Steps of up to eight rows
use the demand kernel instead of the tiled ones, and follow the same rules.
"""

from pathlib import Path
import re
import shutil
import subprocess

import pytest

PREAMBLE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <thread>
#include <vector>
#define __CUDACC__
using std::max;
using std::min;
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
constexpr int THREADS = 32;         // stands in for the block's 256 threads
constexpr int SMEM_CAP = 1024, MAX_STAGING_SLOTS = 256;
constexpr uint32_t PRIO_DEMAND = 0, PRIO_PREFETCH = 1;
struct Id { int x; };
thread_local Id threadIdx, blockIdx;
constexpr struct { int x; } blockDim{THREADS}, gridDim{1};
struct alignas(16) uint4 { uint32_t x, y, z, w; };
std::barrier<> block(THREADS);
void __syncthreads() { block.arrive_and_wait(); }
void __syncwarp() { block.arrive_and_wait(); }
int __shfl_down_sync(uint32_t, int value, int distance) {
    static int lanes[THREADS];
    lanes[threadIdx.x] = value;
    block.arrive_and_wait();
    const int taken = threadIdx.x + distance < THREADS ? lanes[threadIdx.x + distance] : value;
    block.arrive_and_wait();
    return taken;
}
int __shfl_sync(uint32_t, int value, int lane) {
    static int chosen;
    if (threadIdx.x == lane) chosen = value;
    block.arrive_and_wait();
    const int taken = chosen;
    block.arrive_and_wait();
    return taken;
}
void __trap() { std::puts("trap"); std::exit(3); }
int atomicOr(int* p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
struct ControlHeader { uint64_t ring_capacity, completion_slots, cmd_tail, cmd_head, host_pool_bytes, device_pool_bytes; };
uint64_t ld_acquire_sys_u64(const uint64_t* p) { return *p; }
bool is_dev_completions(const ControlHeader*, const uint64_t*) { return true; }
uint64_t* completions_ptr(ControlHeader*, uint64_t* p) { return p; }
void commit_ring_tail(ControlHeader*, uint64_t, uint64_t) {}
uint64_t ld_comp_u64(const uint64_t* p, bool) { return *p; }
bool comp_is_error(uint64_t) { return false; }
bool slot_group_done(const uint64_t* done, uint32_t, int32_t base, uint8_t, uint64_t cookie, bool) {
    return base < 0 || done[base] >= cookie;
}
bool wait_cookie(ControlHeader*, uint64_t*, uint32_t, uint64_t, bool);
"""

WORLD = r"""
constexpr int L = LAYERS, E = 32, RATES = 2, TOP_K = 3, WAVE = WAVE_CAP, KEPT = 6, BYPASS = 16;
constexpr int SLOTS = L * RATES * KEPT + BYPASS, GARBAGE = -7;
// With a loan, slots behind the bypass ring point into a prefix of the pool, where the drafter's weights were.
constexpr int LENT_BYTES = LENT ? 576 : 0, CAP = SLOTS + 24;
int64_t dir_meta[16 + 4 * L + 4 * L * RATES];
int32_t vram_slot[L * E], ram_slot[L * E], inflight_slot[L * E], inflight_is_bypass[L * E], inflight_comp[L * E];
int32_t ram_inflight_slot[L * E], ram_inflight_comp[L * E], admit_score[L * E];
uint64_t inflight_cookie[L * E], ram_inflight_cookie[L * E];
int32_t vram_owner[CAP], vram_slot_comp[CAP], ram_owner[L * E], ram_slot_comp[L * E];
uint64_t vram_last_use[CAP], vram_pin_step[CAP], vram_slot_cookie[CAP], ram_last_use[L * E], ram_slot_cookie[L * E];
int64_t vram_slot_byte_off[CAP], ram_slot_byte_off[L * E], rate_bytes[RATES] = {48, 96};
int32_t expert_rate_all[L * E], cold_experts[E], cold_count, wave_slots[2 * WAVE], wave_comp[2 * WAVE], wave_rslots[2 * WAVE];
uint64_t wave_cookies[2 * WAVE], comp[4096], comp_slot_expected[4096];
int64_t layer_w13_base_upload[2 * E], layer_w2_base[E];
ControlHeader control{64, 4096, 0, 0, 1u << 30, 1u << 30};
early::Record early_state[2];
alignas(16) uint8_t pool[CAP * 96];

int content[CAP];                 // which expert's bytes each device slot holds
struct Copy { int slot, idx, comp_slot; uint64_t cookie; };
std::vector<Copy> copies;           // sent, not landed
std::set<int> reading;              // slots read by the step in progress
uint64_t next_cookie = 1;
int sent = 0;

Copy send(int idx, int slot, bool background) {
    CHECK(slot >= 0 && slot < dir_meta[3]);
    CHECK(!reading.count(slot));                                          // no kernel of this step reads it
    for (const Copy& c : copies) CHECK(c.slot != slot);                   // no other copy still writes it
    for (int x = 0; x < L * E; ++x) CHECK(vram_slot[x] != slot);          // the old expert is unmapped
    Copy c{slot, idx, int(next_cookie % 2048) + (background ? 2048 : 0), next_cookie};
    comp_slot_expected[c.comp_slot] = dir_meta[9] = next_cookie++;
    content[slot] = GARBAGE;
    copies.push_back(c);
    return c;
}
bool land(int comp_slot, uint64_t cookie) {
    for (size_t i = 0; i < copies.size(); ++i) if (copies[i].comp_slot == comp_slot && copies[i].cookie == cookie) {
        const Copy c = copies[i];
        copies.erase(copies.begin() + i);
        content[c.slot] = c.idx;
        std::fill_n(reinterpret_cast<int32_t*>(pool + vram_slot_byte_off[c.slot]), rate_bytes[expert_rate_all[c.idx]] / 4, c.idx);
        comp[comp_slot] = cookie;
        return true;
    }
    return comp[comp_slot] >= cookie;
}
std::atomic_flag worker = ATOMIC_FLAG_INIT;
bool wait_cookie_group(ControlHeader*, uint64_t*, uint32_t, uint32_t base, uint8_t, uint64_t cookie, bool) {
    while (worker.test_and_set()) {}
    const bool ok = land(int(base), cookie);
    worker.clear();
    return ok;
}
bool wait_cookie(ControlHeader* h, uint64_t* c, uint32_t slot, uint64_t cookie, bool d) { return wait_cookie_group(h, c, 0, slot, 1, cookie, d); }
template <class... A> bool submit_expert_disk_to_dev(A&&...) { CHECK(!"every expert has a host copy"); return false; }
bool submit_expert_host_to_dev(ControlHeader*, uint64_t, uint64_t*, uint32_t, bool, uint64_t*, uint64_t&, uint64_t&, int64_t*,
                               CanonicalAtomConfig, int idx, int32_t rslot, int32_t slot, int64_t, uint32_t priority, uint64_t, bool,
                               uint8_t*, uint8_t*, uint32_t& cslot, uint64_t& cookie, uint8_t& n_cmds,
                               const int64_t*, const int64_t*, const int32_t*, const int64_t*) {
    CHECK(rslot == ram_slot[idx]);
    const Copy c = send(idx, slot, priority == PRIO_PREFETCH);
    cslot = uint32_t(c.comp_slot); cookie = c.cookie; n_cmds = 1;
    ++sent;
    return true;
}
"""

# The part of issue_prefetch_kernel that sends one copy into an early slot.
GUESS = r"""
void send_guess_kernel(ControlHeader* hdr, uint64_t* comp, int target_layer, int expert, CanonicalAtomConfig atom_cfg) {
    const uint32_t comp_slots_u32 = hdr->completion_slots;
    const uint64_t s_ring_cap = hdr->ring_capacity;
    const bool is_dev = true;
    const int num_rates = RATES;
    const int s_top_ids[1] = {expert};
    uint8_t *vram_slot_n_cmds = nullptr, *ram_slot_n_cmds = nullptr, *ram_slot_format = nullptr, *vram_slot_needs_unpack = nullptr;
    {
BODY
}
"""

DRIVER = r"""
int kept_on_loan = 0;                 // early copies kept in a lent slot
int in_first_pass = 0;                // early copies that had landed when their layer started
template <class F> void launch(F kernel) {
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; ++t) threads.emplace_back([&, t] { threadIdx.x = t; blockIdx.x = 0; kernel(); });
    for (auto& t : threads) t.join();
}
// No expert may be findable in a slot that doesn't hold all of its bytes.
void check_directory() {
    for (int x = 0; x < L * E; ++x) if (vram_slot[x] >= 0) {
        CHECK(content[vram_slot[x]] == x);
        CHECK(vram_owner[vram_slot[x]] == x);
    }
}
void reset() {
    for (int x = 0; x < L * E; ++x) {
        vram_slot[x] = inflight_slot[x] = ram_inflight_slot[x] = ram_slot_comp[x] = -1;
        inflight_is_bypass[x] = admit_score[x] = 0;
        ram_slot[x] = x; ram_owner[x] = x % E; ram_last_use[x] = 0;
        expert_rate_all[x] = (x % E) >= E / 2;
    }
    std::fill(std::begin(comp), std::end(comp), 0);
    copies.clear(); reading.clear();
    early_state[0] = early_state[1] = {};
    dir_meta[9] = next_cookie - 1;
    sent = 0;
    dir_meta[0] = L; dir_meta[1] = E; dir_meta[3] = SLOTS; dir_meta[4] = L * E;
    dir_meta[5] = SLOTS - BYPASS; dir_meta[6] = BYPASS; dir_meta[7] = E + 3; dir_meta[12] = 0;
    int64_t bytes = LENT_BYTES;
    for (int s = SLOTS; s < CAP; ++s) { vram_slot_comp[s] = -1; content[s] = GARBAGE; vram_pin_step[s] = 0; }
    for (int s = 0; s < SLOTS; ++s) {
        vram_owner[s] = vram_slot_comp[s] = -1; vram_last_use[s] = vram_pin_step[s] = 0; content[s] = GARBAGE;
        vram_slot_byte_off[s] = bytes;
        bytes += (s < SLOTS - BYPASS) ? rate_bytes[(s / KEPT) % RATES] : rate_bytes[1];
    }
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = l * RATES * KEPT; m_vram_cap(dir_meta, l) = RATES * KEPT;
        for (int r = 0; r < RATES; ++r) {
            m_r_vram_base(dir_meta, L, RATES, l, r) = (l * RATES + r) * KEPT; m_r_vram_cap(dir_meta, L, RATES, l, r) = KEPT;
            for (int k = 0; k < KEPT; ++k) {
                const int s = (l * RATES + r) * KEPT + k, e = r * E / 2 + k;
                vram_slot[l * E + e] = s; content[s] = l * E + e;
                vram_owner[s] = e; vram_last_use[s] = 2; admit_score[l * E + e] = ADMIT_THRESHOLD;
            }
        }
    }
    expert_pool::initialize(dir_meta, RATES, WAVE, 0, vram_slot, ram_slot, vram_owner, ram_owner, admit_score, vram_last_use);
    CHECK(expert_pool::active(dir_meta, vram_last_use));
}
// The memory changes hands between two rounds, in the order of draft_lease_enter.
void set_loan(bool on) {
    CHECK(copies.empty() && !early_state[0].phase && !early_state[1].phase);
    if (on) {
        CHECK(expert_pool::lend(dir_meta, vram_last_use, vram_owner, vram_slot_byte_off, CAP, rate_bytes, RATES, LENT_BYTES));
        CHECK(dir_meta[3] > SLOTS);
        return;
    }
    uint8_t commands[CAP] = {};
    CHECK(expert_pool::reclaim(dir_meta, vram_owner, vram_slot, vram_pin_step, vram_slot_comp, vram_slot_cookie, commands));
    CHECK(dir_meta[3] == SLOTS);
    std::fill(content + SLOTS, content + CAP, GARBAGE);
    for (int x = 0; x < L * E; ++x) CHECK(vram_slot[x] < SLOTS);
}
// The join: copy an early expert to its resident slot, then make it visible.
void keep_and_publish(int layer) {
    const early::Record rec = early_state[layer & 1];
    const bool kept = rec.phase == early::consumed && rec.reserved >= 0;
    if (kept) {
        CHECK(!reading.count(rec.reserved) && vram_owner[rec.reserved] == -1);
        content[rec.reserved] = GARBAGE;
    }
    launch([&] { early_keep_kernel(dir_meta, pool, early_state, vram_slot_byte_off, CAP, layer, E); });
    if (kept) {
        const auto* bytes = reinterpret_cast<const int32_t*>(pool + rec.destination);
        CHECK(std::all_of(bytes, bytes + rec.bytes / 4, [&](int32_t x) { return x == rec.index; }));
        content[rec.reserved] = int(rec.index);
        if (rec.reserved >= SLOTS) ++kept_on_loan;
    }
    const early::Directory directory{dir_meta, vram_slot, ram_slot, vram_owner, ram_owner, vram_slot_comp, ram_slot_comp,
        vram_slot_cookie, ram_slot_cookie, nullptr, nullptr, comp_slot_expected};
    early_publish_kernel(&control, comp, directory, vram_pin_step, early_state, layer, E, layer == L - 1);
    check_directory();
    if (layer == L - 1) CHECK(!early_state[0].phase && !early_state[1].phase && copies.empty());
}
void ask(int layer, int guess, CanonicalAtomConfig atoms) {
    if (guess < 0) return;
    const int idx = (layer + 1) * E + guess, host = ram_slot[idx];
    // The two conditions of the kernel's filter that this world can break.
    if (vram_slot[idx] < 0 && (ram_slot_comp[host] < 0 || comp[ram_slot_comp[host]] >= ram_slot_cookie[host]))
        send_guess_kernel(&control, comp, layer + 1, guess, atoms);
}
// One step of up to eight rows: every copy lands before any expert runs.
int narrow_step(int layer, const std::vector<int>& routes, int guess) {
    const int rows = int(routes.size()) / TOP_K, before = sent;
    CHECK(rows <= 8);
    std::vector<float> weights(routes.size(), 1.f), w(routes.size());
    std::vector<int32_t> ids(routes.size());
    CanonicalAtomConfig atoms{0, 0, 0};
    const auto& rec = early_state[layer & 1];
    if (rec.phase && comp[rec.ticket] >= uint64_t(rec.cookie) && std::count(routes.begin(), routes.end(), int(rec.index % E))) ++in_first_pass;
    for (int e : routes) if (e >= 0 && vram_slot[layer * E + e] >= 0) reading.insert(vram_slot[layer * E + e]);
    int32_t active_count, active[BYPASS], gather[BYPASS], wait[BYPASS];
    uint64_t cookies[BYPASS];
    launch([&] { tiered_moe_demand_and_remap_kernel(
        reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass, inflight_comp,
        inflight_cookie, ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie, admit_score, vram_owner, vram_last_use,
        vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
        ids.data(), w.data(), &active_count, active, gather, wait, cookies, nullptr, layer, E, rows, TOP_K, BYPASS, -1, 0, 1,
        atoms, vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, RATES, 1, early_state); });
    check_directory();
    CHECK(ids == routes);
    CHECK(std::set<int>(active, active + active_count).size() == size_t(active_count));
    for (int u = 0; u < active_count; ++u) {
        CHECK(content[gather[u]] == layer * E + active[u] && wait[u] == -1);
        reading.insert(gather[u]);
    }
    for (int e : routes) CHECK(e < 0 || std::count(active, active + active_count, e));
    ask(layer, guess, atoms);
    keep_and_publish(layer);
    reading.clear();
    return sent - before;
}
// One tiled step. Returns the number of copies it sent.
// With early copies, `guess` is the expert asked for from the next layer.
int step(int layer, const std::vector<int>& routes, int guess = -1) {
    if (NARROW) return narrow_step(layer, routes, guess);
    const int rows = int(routes.size()) / TOP_K, before = sent;
    std::vector<float> weights(routes.size(), 1.f), w0(routes.size()), ww(routes.size());
    std::vector<int32_t> p0(routes.size()), wi(routes.size());
    std::vector<int> seen(routes.size());
    CanonicalAtomConfig atoms{0, 0, 0};
    for (int e : routes) if (e >= 0 && vram_slot[layer * E + e] >= 0) reading.insert(vram_slot[layer * E + e]);
    auto use = [&](const std::vector<int32_t>& ids) {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] >= 0) {
            const int e = ids[i];
            CHECK(e == routes[i]);
            ++seen[i];
            int slot = -1;
            for (int s = 0; s < dir_meta[3]; ++s) if (vram_slot_byte_off[s] == layer_w13_base_upload[2 * e] * 4) slot = s;
            CHECK(slot >= 0 && content[slot] == layer * E + e);
            reading.insert(slot);
        }
    };
    launch([&] { tiered_moe_trellis_tiled_plan_kernel(
        reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass, inflight_comp,
        inflight_cookie, ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie, admit_score, vram_owner, vram_last_use,
        vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
        p0.data(), w0.data(), cold_experts, &cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base,
        layer, E, rows, TOP_K, WAVE, atoms, RATES, EARLY ? early_state : nullptr); });
    check_directory();
    ask(layer, guess, atoms);
    if (EARLY && early_state[layer & 1].phase == early::consumed) ++in_first_pass;
    use(p0);
    int32_t active_flag, active_count, active_ids[WAVE], gather[WAVE];
    for (int w = 0; EARLY ? w < 1 : w * WAVE < E; ++w) {
        launch([&] { tiered_moe_trellis_tiled_wave_prepare_kernel(
            reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
            vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_last_use, ram_slot_comp,
            ram_slot_cookie, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
            wi.data(), ww.data(), &active_flag, &active_count, active_ids, gather, cold_experts, &cold_count,
            wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr, vram_slot_byte_off, ram_slot_byte_off,
            expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base, layer, E, rows, TOP_K, w, WAVE, atoms, EARLY ? early_state : nullptr); });
        check_directory();
        // Bypass slots of the previous wave may be written again. Kept slots may not.
        for (auto it = reading.begin(); it != reading.end();) it = *it >= SLOTS - BYPASS && *it < SLOTS ? reading.erase(it) : std::next(it);
        use(wi);
    }
    if (EARLY) keep_and_publish(layer);
    for (size_t i = 0; i < routes.size(); ++i) CHECK(seen[i] == (routes[i] >= 0));
    reading.clear();
    return sent - before;
}

int main() {
    std::mt19937 rng(7);
    auto pick = [&](int n) { return int(rng() % n); };

    // A missing expert becomes resident with its one copy.
    reset();
    const std::vector<int> missing{10, 11, 12};
    CHECK(step(0, missing) == 3);
    CHECK(step(0, missing) == 0);

    // When the step itself uses every slot of a size, misses go through the bypass ring.
    if (L == 1) {
        reset();
        const std::vector<int> all{0, 1, 2, 3, 4, 5, 6, 7, 8};
        for (int i = 0; i < 4; ++i) CHECK(step(0, all) == 3);
        for (int e = 0; e < KEPT; ++e) CHECK(vram_slot[e] >= 0);
    }

    // Long prompt steps leave the resident set alone.
    if (WAVE * 2 <= BYPASS) {
        reset();
        std::vector<int> before(vram_slot, vram_slot + L * E), routes;
        for (int i = 0; i < 65 * TOP_K; ++i) routes.push_back(8 + i % 6);
        for (int i = 0; i < 3; ++i) CHECK(step(L - 1, routes) == 6);
        CHECK(std::equal(before.begin(), before.end(), vram_slot));
    }

    if (EARLY && LENT) {
        // An early copy may be kept in a lent slot. When the memory goes back, the expert is missing again.
        reset();
        set_loan(true);
        for (int l = 0; l < L; ++l) step(l, {0, 1, 2}, l == 0 ? 10 : -1);
        CHECK(vram_slot[E + 10] < 0);  // nobody needed it
        CHECK(step(0, {0, 1, 2}, 10) == 1);
        CHECK(step(1, {10, 0, 1}) == 0);
        CHECK(vram_slot[E + 10] >= SLOTS && kept_on_loan == 1);
        for (int l = 2; l < L; ++l) step(l, {0, 1, 2});
        set_loan(false);
        CHECK(vram_slot[E + 10] < 0);
        CHECK(step(0, {0, 1, 2}) == 0 && step(1, {10, 0, 1}) == 1);
    }

    if (EARLY) {
        // A right guess crosses the link once and stays. It runs in the first pass if it has landed.
        for (const bool landed : {true, false}) {
            reset();
            in_first_pass = 0;
            CHECK(step(0, {0, 1, 2}, 10) == 1);
            if (landed) CHECK(land(early_state[1].ticket, early_state[1].cookie));
            CHECK(step(1, {10, 0, 1}) == 0);
            CHECK(in_first_pass == landed);
            CHECK(vram_slot[E + 10] >= 0 && vram_slot[E + 10] < SLOTS - BYPASS);
        }
        // A wrong guess leaves every resident expert where it was.
        reset();
        std::vector<int> before(vram_slot, vram_slot + L * E);
        CHECK(step(0, {0, 1, 2}, 10) == 1);
        for (int l = 1; l < L; ++l) CHECK(step(l, {0, 1, 2}) == 0);
        CHECK(std::equal(before.begin(), before.end(), vram_slot));
    }

    // Random steps. Every check above runs on each copy and each launch.
    reset();
    for (int i = 0; i < 400; ++i) {
        if (LENT && i % (12 * L) == 0) set_loan(dir_meta[3] == SLOTS);
        std::vector<int> routes;
        for (int n = (1 + pick(EARLY ? 4 : 5)) * TOP_K; n > 0; --n) routes.push_back(pick(10) == 0 ? -1 : (pick(4) ? pick(E / 4) * 2 + (i / 100) % 2 : pick(E)));
        // Half of the guesses are likely experts of the next layer. Some copies land between two steps.
        const int next = pick(2) ? pick(E / 4) * 2 + ((i + 1) / 100) % 2 : pick(E);
        step(i % L, routes, EARLY && i % L < L - 1 ? next : -1);
        for (const Copy c : std::vector<Copy>(copies)) if (pick(2)) land(c.comp_slot, c.cookie);
    }
    if (EARLY) CHECK(in_first_pass > 10);
    if (EARLY && LENT) CHECK(kept_on_loan > 2);
    std::puts("ok");
}
"""


def _between(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


@pytest.mark.parametrize("layers,wave_cap,early,lent,narrow", [
    (3, 8, 0, 0, 0), (3, 16, 0, 0, 0), (1, 8, 0, 0, 0), (1, 16, 0, 0, 0), (3, 12, 1, 0, 0), (4, 12, 1, 0, 0),
    (3, 8, 0, 1, 0), (3, 12, 1, 1, 0), (4, 12, 1, 1, 0),
    (3, 12, 1, 0, 1), (3, 12, 1, 1, 1), (4, 12, 1, 1, 1),
])
def test_shared_slots_are_never_read_or_reused_before_their_copy_lands(tmp_path, layers, wave_cap, early, lent, narrow):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    abi, planner = (csrc / "abi_ring.cuh").read_text(), (csrc / "prefill_planner.cu").read_text()
    # The strings below locate the production code. If a declaration is reworded there, update it here.
    directory = _between(abi, "constexpr int META_HEADER", "// Partition completion_slots")
    atoms = _between(abi, "constexpr uint8_t RAM_FMT_RAW", "__device__ __forceinline__ bool comp_group_ready(")
    kernels = _between(planner, "// ==================== TrellisMX P8 Resident-First",
                       "__global__ void tiered_moe_add_bf16_if_active_kernel(")
    demand, predictor = (csrc / "demand_and_wait.cu").read_text(), (csrc / "predictor_int8.cu").read_text()
    # Shared slots return before the per-layer replacement code. The all-resident shortcut doesn't apply either.
    start = _between(demand, "__global__ void tiered_moe_demand_and_remap_kernel(", "    // Phase 2: Parallel Pass 1")
    shortcut = _between(start, "    // Zero-SMEM, single-warp fast path", "    __shared__ int16_t s_exp_to_loc[")
    kernels += start.replace(shortcut, "") + "}\n"
    kernels += _between(demand, "__global__ void early_keep_kernel(", "void tiered_moe_early_keep(")
    guess = _between(predictor, "        const int parity = target_layer & 1;", "    const int64_t slab_bytes = dir_meta[2];\n    const uint64_t epoch")
    kernels += GUESS.replace("BODY", guess)
    kernels = re.sub(r"\b256\b", "THREADS", kernels)
    pool = (csrc / "expert_pool.cuh").read_text().replace("#pragma once", "").replace("tiered_moe::expert_pool", "expert_pool")
    # Slots are a few words long here, not whole pages.
    lease = (csrc / "draft_lease.cuh").read_text().replace("#pragma once", "").replace("tiered_moe::draft_lease", "draft_lease")
    pool = lease.replace("% 4096", "% 48") + pool
    records = (csrc / "early_copy.cuh").read_text()
    records = records.replace(_between(records, "inline Record* records(", "__device__ __forceinline__ void check_layout("), "")
    pool += records.replace("#pragma once", "").replace("tiered_moe::early", "early")
    pool = "\n".join(line for line in pool.splitlines() if not line.startswith("#include"))
    program = tmp_path / "shared_overlap.cpp"
    program.write_text(PREAMBLE + directory + atoms + pool + WORLD + kernels + DRIVER)
    binary = tmp_path / "shared_overlap"
    subprocess.run([cxx, "-std=c++20", "-O1", "-pthread", "-w", f"-DLAYERS={layers}", f"-DWAVE_CAP={wave_cap}", f"-DEARLY={early}", f"-DLENT={lent}", f"-DNARROW={narrow}", str(program), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
