# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for running one GPU's DeepSeek-V4.1 prompt attention in row tiles."""

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm import wo_projection
from b12x.quantization import mxfp8

from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


@pytest.mark.parametrize(
    ("tokens", "overrides", "expected"),
    [
        (4096, {}, 4096),
        (8192, {}, 8192),
        (12288, {}, 12288),  # not a whole number of tiles, and already smaller than a 16K step
        (16384, {}, 8192),
        (32768, {}, 8192),
        (16384, {"mode": "verify"}, 16384),
        (16384, {"world": 2}, 16384),
        (16384, {"pipelined_mode": "full"}, 16384),
        (16384, {"tileable": False}, 16384),
    ],
)
def test_prefill_attention_tile_rows(tokens, overrides, expected):
    options = {"mode": "prefill", "world": 1, "tokens": tokens, "pipelined_mode": None, "tileable": True} | overrides
    assert ds_attention._prefill_attention_tile_rows(**options) == expected


def test_dense_rows_slice_views_match_a_tile_sized_allocation():
    bases = tuple(torch.zeros(shape, dtype=torch.uint8) for shape in mxfp8.dense_rows_storage_shapes(512, 1280))
    for index, base in enumerate(bases):
        base.view(-1).copy_(torch.arange(base.numel()) % (251 - index))
    parts = [ds_attention._dense_rows_slice(bases, slice(first, first + 256)) for first in (0, 256)]
    for part in parts:
        assert [tuple(view.shape) for view in part] == list(mxfp8.dense_rows_storage_shapes(256, 1280))
        assert all(view.is_contiguous() for view in part)
    for axis, base, low, high in zip((0, 1, 1), bases, *parts, strict=True):
        assert torch.equal(torch.cat((low, high), dim=axis), base)
    assert ds_attention._dense_rows_slice((bases[0], None, bases[2]), slice(0, 256))[1] is None
    with pytest.raises(ValueError, match="128-row"):
        ds_attention._dense_rows_slice(bases, slice(0, 192))


@pytest.mark.parametrize("tiled", [False, True])
def test_prepared_attention_declares_tile_rows_for_query_mla_and_output(monkeypatch, tiled):
    from hyperflare_recipes.components.paged_batch import Metadata

    class Component(SimpleNamespace):
        def functional(self, **_kwargs):
            return self

    rows = {}

    def projection(values, _weight, out, *, name, **_kwargs):
        rows[name.rsplit(".", 1)[-1]] = (values.shape[0], out.shape[0])
        return Component(plan=object())

    def mla(query, _window, indices, lengths, *_args, **_kwargs):
        rows["mla"] = (query.shape[0], indices.shape[0], lengths.shape[0])
        return Component(plan=object(), uses_q_rope=lambda: False)

    def output(attended, _weight, out, **_kwargs):
        rows["output"] = (attended.shape[0], out.shape[0])
        return Component(plan=object())

    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(ds_attention, "QuantizedProjection", projection)
    monkeypatch.setattr(ds_attention, "PreparedCompressedCacheWriter", lambda *_a, **_k: Component(plan=object()))
    monkeypatch.setattr(ds_attention, "PreparedCompressedMLA", mla)
    monkeypatch.setattr(ds_attention, "PreparedGroupedOutputProjection", output)
    monkeypatch.setattr(ds_attention, "_supports_fused_mxfp8_wo", lambda **_kwargs: False)
    monkeypatch.setattr(ds_attention, "PREFILL_ATTENTION_TILE_ROWS", 128 if tiled else 256)

    tokens = 256
    config = SimpleNamespace(
        text={"compress_ratios": [0], "rms_norm_eps": 1e-20, "candidate_source_layer_id": 0},
        source=lambda _layer: None,
    )
    pool = SimpleNamespace(
        config=config,
        window=lambda _layer, draft=False: torch.zeros((2, (128 + tokens) * 528), dtype=torch.uint8),
    )
    rotary = SimpleNamespace(frequencies={False: torch.zeros((128, 64)), True: torch.zeros((128, 64))})
    empty = mxfp8.MXFP8Rows(
        torch.empty((1, 32), dtype=torch.float8_e4m3fn), *(torch.empty((1, 1), dtype=torch.uint8) for _ in range(2))
    )
    weights = {
        "qkv_a": SimpleNamespace(out_features=1792),
        "q_b": SimpleNamespace(out_features=64 * 512),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": wo_projection.Weights(wo_a=empty, wo_b=empty, groups=8, group_width=4096, rank=1024, hidden=5120),
        "sink": torch.zeros(64, dtype=torch.float32),
    }
    attention = ds_attention.PreparedAttention(
        0, weights, torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        ds_attention.AttentionScratch.allocate(tokens, 1, "cpu"),
        Metadata.allocate(tokens, 1, 4, "cpu", max_query_tokens=tokens), pool, rotary,
        mode="prefill", world=1, session=None, name="layer0", workspace=None,
    )
    tile = 128 if tiled else tokens
    assert attention.attention_tiles == (2 if tiled else 1)
    assert attention.query_shape == (tile, 64, 512)
    assert rows == {"qkv_a": (tokens, tokens), "q_b": (tile, tile), "mla": (tile,) * 3, "output": (tile, tile)}


@pytest.mark.parametrize("ratio", [0, 2])
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("route", ["bf16", "mxfp8"])
def test_tiled_run_matches_untiled_rows(monkeypatch, ratio, encoded, route):
    tokens, tile = 512, 128
    row_ids = torch.arange(tokens, dtype=torch.int32)
    angles = row_ids[:, None].float().expand(tokens, 64).contiguous()
    lengths = row_ids + 3
    geometry = SimpleNamespace(lengths=lengths, index_lengths=lengths, active_width=torch.tensor(8))
    indices = SimpleNamespace(
        angles={(bool(ratio), 0): angles}, window_indices=row_ids[:, None].expand(tokens, 4) * 2,
        window_lengths=row_ids * 5, window_slots=row_ids, compressed=lambda _ratio: geometry,
    )
    metadata = SimpleNamespace(
        token_page_table=row_ids[:, None].expand(tokens, 4) * 7, state_rows=torch.zeros(1, dtype=torch.int64),
        starts=torch.zeros(1), lengths=torch.ones(1),
    )
    selected = row_ids[:, None].expand(tokens, 8) * 11
    source = row_ids[:, None].float().expand(tokens, 1792).contiguous()
    monkeypatch.setattr(ds_attention, "gather_rows", lambda *_args: None)

    def run(tiles):
        events = []
        attention = object.__new__(ds_attention.PreparedAttention)
        vars(attention).update(
            attention_tiles=tiles, query_shape=(tokens // tiles, 1, 1), mode="prefill", ratio=ratio,
            use_compressed_rope=bool(ratio), window=torch.zeros((1, 128 * 528), dtype=torch.uint8),
            window_page_size=128, owns_window_metadata=False, split_k_norm=False, fused_qkv_norm_rope=False,
            concurrent_query=None, index_side=None, global_kv=None, selectors=(), external_tail=False,
            dfly_indexed=False, split_swa_h24=False, fused_mxfp8_wo=False, mla_fuses_mxfp8_wo=route == "mxfp8",
            mla_fused_q_rope=False, token_offsets=row_ids, query_norm=lambda x: x, window_norm=lambda x: x,
            angles=SimpleNamespace(apply=lambda *_args: None), projections={"qkv_a": lambda x: x},
            commit=lambda *_args: events.append("commit"),
            window_writer=lambda *_args, **_kwargs: events.append("write"),
        )
        attention.norm_quant = None
        if encoded:
            shapes = mxfp8.dense_rows_storage_shapes(tokens, 1280)
            values = row_ids[:, None].float().expand(shapes[0]).contiguous()
            bases = values, torch.zeros(shapes[1]), torch.zeros(shapes[2])
            attention.norm_quant = lambda x: (x[:, :1280], x[:, 1280:], bases)

        def project(query_low, layer_angles, *, encoded_bases=None):
            events.append(("query", query_low.shape[0]))
            assert (encoded_bases is not None) is encoded
            low = query_low if encoded_bases is None else encoded_bases[0]
            return (low[:, :1] + layer_angles[:, :1])[:, :, None]

        def attend(query, window_indices, window_lengths, *, indexed_indices, indexed_lengths, page_table,
                   wo_scratch=None, **_kwargs):
            value = query[:, 0] + window_indices[:, :1] + window_lengths[:, None]
            if ratio:
                value = value + indexed_indices[:, :1] + indexed_lengths[:, None] + page_table[:, :1]
            else:
                assert indexed_indices is None and page_table is None
            return value if wo_scratch is None else wo_scratch.copy_(value)

        class Output:
            plan = SimpleNamespace(handle=0)

            def allocate_scratch(self, _device):
                return torch.empty((tokens // tiles, 1))

            def run_prequantized(self, scratch, pad_rows=None):
                return scratch.expand(-1, 8).contiguous()

            def __call__(self, attended, *, positions, cos_sin_cache, pad_rows=None):
                assert positions.shape[0] == cos_sin_cache.shape[0] == attended.shape[0]
                return attended.expand(-1, 8).contiguous()

        attention._project_q_b_with_rope = project
        attention.attention = attend
        attention.output_projection = Output()
        output = attention._run(source, metadata, (selected, None, None), indices=indices)[0]
        return output, events

    expected, _ = run(1)
    actual, events = run(tokens // tile)
    assert torch.equal(actual, expected)
    assert expected[:, 0].unique().numel() == tokens
    # Every key is in the window before the first tile reads it.
    assert events == ["write", *[("query", tile)] * (tokens // tile), "commit"]
