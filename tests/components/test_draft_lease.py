# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Draft expert packing, transfer alignment and independent destination checks."""

from pathlib import Path
import pickle
import shutil
import struct
import subprocess

import pytest
import torch

from hyperflare_recipes.components.tiered_moe.draft_lease import (
    CHUNK_BYTES, LEASE_OPEN, PAGE_BYTES, append_draft_extents, page_checks,
)


def _reference(page):
    mask = (1 << 64) - 1
    total = 0
    for i, (word,) in enumerate(struct.iter_unpack("<Q", page), 1):
        word = (word + i * 0x9E3779B97F4A7C15) & mask
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
        total += word ^ (word >> 31)
    return total & mask


def test_append_preserves_targets_and_covers_all_draft_pages(tmp_path: Path):
    rng = torch.Generator().manual_seed(3107)
    draft = torch.randint(256, (2 * CHUNK_BYTES + PAGE_BYTES,), dtype=torch.uint8, generator=rng)
    directory, source = tmp_path / "directory.bin", tmp_path / "target.bin"
    source.write_bytes(bytes(8192))
    initial = b"".join(struct.pack("<IIQQ", 0, 0, i * 4096, 4096) for i in range(2))
    directory.write_bytes(initial)
    result, segments, checks = append_draft_extents(draft, directory, (source,), 2)
    assert directory.read_bytes() == initial and segments[0] == source
    combined = result.read_bytes()
    assert combined[:len(initial)] == initial
    assert list(struct.iter_unpack("<IIQQ", combined[len(initial):])) == [
        (1, 0, 0, CHUNK_BYTES), (1, 0, CHUNK_BYTES, CHUNK_BYTES), (1, 0, 2 * CHUNK_BYTES, PAGE_BYTES),
    ]
    packed = segments[1].read_bytes()
    assert packed == draft.numpy().tobytes()
    assert checks.numel() == len(packed) // PAGE_BYTES
    assert checks.numpy().view("uint64").tolist() == [
        _reference(packed[i:i + PAGE_BYTES]) for i in range(0, len(packed), PAGE_BYTES)
    ]
    corrupt = bytearray(packed)
    corrupt[-1] ^= 1
    assert (checks.numpy() != page_checks(memoryview(corrupt))).nonzero()[0].tolist() == [checks.numel() - 1]
    with pytest.raises(ValueError, match="whole verification pages"):
        append_draft_extents(draft[:-1], directory, (source,), 2)
    with pytest.raises(ValueError, match="one extent"):
        append_draft_extents(draft, directory, (source,), 1)


def test_fixed_expert_addresses_and_allocation_bounds():
    from types import SimpleNamespace

    from hyperflare_recipes.components.tiered_moe.draft_lease import DraftLease
    from hyperflare_recipes.components.tiered_moe.packer import TrellisSlabLayout

    unit = 2 << 20
    calls = []

    def allocate(name, shape, dtype, **kwargs):
        calls.append((name, shape, kwargs))
        return torch.empty(shape, dtype=dtype)

    storage = SimpleNamespace(RESERVATION_BYTES=1024 << 30, device_allocate=allocate)
    layout = TrellisSlabLayout((unit,), unit, 384 * unit)
    config = SimpleNamespace(num_experts=384, hidden_size=5120, intermediate_size=2304, startup_slots=(128, 128))
    packer = SimpleNamespace(config=config, finalize=lambda: (None, (), layout))
    with pytest.raises(ValueError, match="complete pool units"):
        DraftLease(storage, packer, unit - 1, 6)
    lease = DraftLease(storage, packer, 3 * unit, 6)
    assert lease.target_bytes == layout.total_model_bytes
    assert calls == [("tiered_moe_device_pool", (131, unit), {
        "group": "DEVICE_POOL", "maximum": 387, "units": 131, "minimum": 131,
    })]
    kwargs = {"dtype": torch.uint8, "device": torch.device("cpu")}
    a = lease.matrix((2, 1024, 2048), **kwargs).fill_(12)
    b = lease.matrix((1024, 2048), **kwargs).fill_(85)
    lease.validate((a, b))
    assert a.storage_offset() == b.storage_offset() == 0
    assert a.data_ptr() == lease.pool.data_ptr()
    assert b.data_ptr() == lease.pool[2].data_ptr()
    assert torch.all(lease.pool[:2] == 12) and torch.all(lease.pool[2] == 85)
    with pytest.raises(ValueError, match="outside"):
        lease.matrix((2,), **kwargs)
    with pytest.raises(ValueError, match="packing changed"):
        lease.validate((a, b.clone()))
    with pytest.raises(ValueError, match="do not cover"):
        lease.validate((a,))


def test_compiled_lease_preserves_token_dependency(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.components.tiered_moe import ops

    steps = []

    def transition(meta, reads, lease, pool, offsets, sizes, checks, target_bytes, step, status):
        assert status is None
        meta.add_(1)
        lease[0] = step
        steps.append(step)

    monkeypatch.setattr(ops, "_kernel_mod", lambda _: SimpleNamespace(tiered_moe_draft_lease=transition))
    empty = torch.empty(0, dtype=torch.int64)

    def run(meta, lease, ids):
        out = torch.empty_like(ids)
        held = torch.empty(1, dtype=torch.bool)
        ops._op_draft_lease(meta, [], lease, empty, empty, empty, empty, 4096, 2, "", ids, out, held)
        return out + lease[0] + meta[0]

    compiled = torch.compile(run, fullgraph=True, backend="aot_eager")
    meta = torch.zeros(12, dtype=torch.int64)
    lease = torch.zeros(4, dtype=torch.int32)
    ids = torch.arange(8)
    assert torch.equal(compiled(meta, lease, ids), ids + 3)
    assert torch.equal(compiled(meta, lease, ids), ids + 4)
    assert steps == [2, 2]


class _LeaseEntry:
    def __init__(self, batch, reader):
        from types import SimpleNamespace

        from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

        rt = TieredMoeRuntime.__new__(TieredMoeRuntime)
        rt.draft_lease = SimpleNamespace(max_users=6, target_bytes=4096)
        rt.layout = SimpleNamespace(total_model_bytes=4096)
        rt.cache_dir = ""
        rt.dir_meta = torch.zeros(16, dtype=torch.int64)
        rt.draft_state = torch.zeros(4, dtype=torch.int32)
        rt.device_pool = torch.zeros(4096, dtype=torch.uint8)
        rt.vram_slot_byte_off = torch.arange(256, dtype=torch.int64)
        rt.rate_bytes = torch.arange(8, dtype=torch.int64)
        rt.draft_checks = torch.arange(4, dtype=torch.int64)
        rt._state_reads = [torch.zeros(32, dtype=torch.int32) for _ in range(28)]
        self.runtime = rt
        self.ids = torch.arange(batch)
        self.reader = reader

    def __call__(self):
        return self.runtime.enter_draft_lease(self.ids, reader=self.reader)


@pytest.mark.parametrize("batch,reader,state", [(6, False, 0), (16, False, 1), (1, True, 2), (1, True, 33)])
def test_exporter_lowers_lease_to_storage_call(monkeypatch, tmp_path, batch, reader, state):
    """Compile the worker's serialized entry and call it with the original runtime."""
    from types import SimpleNamespace

    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components.tiered_moe import ops

    def transition(meta, reads, lease, pool, offsets, sizes, checks, target_bytes, action, status):
        assert status is None and target_bytes == 4096
        meta[0] += 1
        assert action == min(state, 2)
        lease[0] = state

    monkeypatch.setattr(ops, "_kernel_mod", lambda _: SimpleNamespace(tiered_moe_draft_lease=transition))
    entry = _LeaseEntry(batch, reader)
    worker = pickle.loads(pickle.dumps(entry))
    assert worker.runtime.layout is None
    compiled = aot_forward(worker, options={"compile_threads": 1})
    compiled.save_compiled_function(str(tmp_path / "entry.bin"))
    for call in (worker, entry, _LeaseEntry(batch, reader)):
        ids, held = compiled(call)
        assert held.tolist() == [state == 33]
        assert torch.equal(ids, call.ids)
        assert ids.data_ptr() != call.ids.data_ptr()
        assert call.runtime.dir_meta[0].item() == 1
        assert call.runtime.draft_state[0].item() == state


def test_mxfp4_reader_fills_only_the_two_fixed_matrices(monkeypatch):
    """Exercise the real checkpoint copies up to the b12x packing boundary."""
    from types import SimpleNamespace

    from hyperflare_recipes.components import weights
    from hyperflare_recipes.components.tiered_moe.draft_lease import DraftLease

    class Copy:
        def __call__(self, dst, src):
            dst.copy_(src)
            return True

        def flush(self):
            pass

    device = torch.device("cpu")
    size = 1024
    count = 4
    lease = DraftLease.__new__(DraftLease)
    lease.prefix = torch.empty(count * 3 * size * size // 2, dtype=torch.uint8, device=device)
    lease.cursor = 0
    loader = weights.DirectWeightLoader.__new__(weights.DirectWeightLoader)
    loader.manifest = SimpleNamespace()
    loader.device = device
    loader._session = Copy()
    loader._display = None
    loader._sources = {}
    prefixes = tuple(f"expert_{i}" for i in range(count))
    for e, prefix in enumerate(prefixes):
        for i, projection in enumerate(("w3", "w1", "w2")):
            k = f"{prefix}.{projection}"
            loader._sources[k + ".weight"] = torch.full((size, size // 2), 10 * e + i, dtype=torch.uint8)
            loader._sources[k + ".scale"] = torch.full((size, size // 32), 120 + i, dtype=torch.uint8)

    class ReachedPacker(Exception):
        pass

    def prepare(*, weights, **kwargs):
        lease.validate((weights.w13, weights.w2))
        assert weights.w13.storage_offset() == weights.w2.storage_offset() == 0
        for e in range(count):
            assert torch.all(weights.w13[e, :size] == 10 * e)
            assert torch.all(weights.w13[e, size:] == 10 * e + 1)
            assert torch.all(weights.w2[e] == 10 * e + 2)
            assert torch.all(weights.w13_block_scales[e, :size] == 120)
            assert torch.all(weights.w13_block_scales[e, size:] == 121)
            assert torch.all(weights.w2_block_scales[e] == 122)
        raise ReachedPacker

    monkeypatch.setattr(weights, "prepare_experts_weights", prepare)
    with pytest.raises(ReachedPacker):
        loader.load_mxfp4_experts(
            prefixes, hidden_size=size, intermediate_size=size, projection_names=("w3", "w1", "w2"),
            scale_name="scale", scale_scratch={}, matrix_allocator=lease.matrix,
        )


def test_stray_drafted_rounds_keep_the_loan_and_a_real_drop_ends_it(tmp_path):
    """Replay graph sequences through the state rule shared with the kernel."""
    import hyperflare_recipes.components.tiered_moe_kernel as kernel

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    (tmp_path / "main.cpp").write_text("""
#include <iostream>
#include <string>
#include "draft_lease.cuh"
using namespace tiered_moe::draft_lease;
int main() {
    std::string steps; std::cin >> steps;
    int state = 0;
    for (char c : steps) {
        state = next(state, Step(c - '0'));
        std::cout << state << ' ';
        if (state == restoring) state = 0;
    }
}""")
    source = Path(kernel.__file__).parent / "csrc"
    subprocess.run([compiler, "-std=c++17", f"-I{source}", "-o", tmp_path / "rule", tmp_path / "main.cpp"], check=True)

    def run(steps):
        out = subprocess.run([tmp_path / "rule"], input=steps, capture_output=True, text=True, check=True)
        return [int(v) for v in out.stdout.split()]

    other, wide, reader = "012"
    loan = wide * LEASE_OPEN
    # The four stray patterns recorded at 16 users, none of which should end the loan.
    for stray in (reader, reader * 2, (reader + wide * 2) * 6, (reader + other) * 7 + wide):
        states = run(loan + (stray + wide * 40) * 3)
        assert min(states[LEASE_OPEN - 1:]) >= LEASE_OPEN and states[-1] == LEASE_OPEN
    # A plain decode of the same few users neither ends the loan nor resets the count.
    assert run(loan + (reader + other) * 8)[-2:] == [-2, 0]
    assert run(loan + reader * 8)[LEASE_OPEN - 1:] == [*range(LEASE_OPEN, LEASE_OPEN + 8), -2]
    # A reader before the loan opens never sees held memory.
    for step in (reader, other):
        assert run(wide * (LEASE_OPEN - 1) + step + wide)[-2:] == [0, 1]
