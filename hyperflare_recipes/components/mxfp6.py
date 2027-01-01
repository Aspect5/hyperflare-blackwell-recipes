# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E2M3 projections with MXFP8 activations."""

from dataclasses import dataclass
from functools import partial

import torch

from ignition.preparation.rebuild_manifest import weight_container


@weight_container(("values", "scale_mma"))
@dataclass(frozen=True)
class MXFP6LinearWeight:
    """Group-major E2M3 rows and physical UE8M0 scale tiles."""

    values: torch.Tensor
    scale_mma: torch.Tensor

    @property
    def groups(self):
        return self.scale_mma.shape[0]

    @property
    def in_features(self):
        return self.values.shape[1] * 4 // 3

    @property
    def out_features(self):
        return self.values.shape[0]

    def query(self, rows):
        from b12x import gemm

        return gemm.DenseGemmQuery(
            recipe="w6a8_e2m3", entry_point="gemm.mm", weight_storage="packed",
            output_dtype="bfloat16", output_mode="provided", alpha_mode="unit",
            batch=self.groups, max_rows=rows, expected_m=rows,
            in_features=self.in_features, out_features=self.out_features // self.groups,
        )


def _scale_view(tiles):
    return tiles.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)


def _operands(values, tiles, weight, scales, output, *, trial=False):
    """Present group-major storage to b12x as [rows, columns, batch] views."""
    groups, rows = scales.shape[0], values.shape[0]
    k = values.shape[1] // groups
    n = weight.shape[0] // groups
    row_tiles = tiles.shape[1]
    if trial:
        # Candidate timing uses private operands already in native batch order.
        a, sa, output = torch.empty_like(values), torch.empty_like(tiles), torch.empty_like(output)
    else:
        # A single row quantizer covers all groups. Only the grouped attention
        # output needs to transpose the token and group axes before the GEMM.
        a = values.view(rows, groups, k).transpose(0, 1).contiguous()
        sa = tiles.view(row_tiles, groups, k // 128, 32, 4, 4).transpose(0, 1).contiguous()
    return (
        a.view(-1).view(groups, rows, k).permute(1, 2, 0),
        _scale_view(sa.view(-1).view(groups, row_tiles, k // 128, 32, 4, 4)),
        weight.view(groups, n, -1).permute(1, 2, 0),
        _scale_view(scales),
        output.view(groups, rows, n).permute(1, 2, 0),
    )


def run_mxfp6(values, tiles, weight, scales, output, *, plan):
    from b12x import gemm

    a, sa, b, sb, out = _operands(values, tiles, weight, scales, output)
    gemm.mm((a, sa), (b, sb), out=out, plan=plan)
    if scales.shape[0] == 1:
        return output
    return out.transpose(1, 2).reshape(output.shape).contiguous()


class PreparedMXFP6Projection:
    """Quantize BF16 rows to MXFP8 and multiply by packed E2M3 weights."""

    bias = None

    def __init__(self, source, weight, output, *, session, name, examples=None, example_role="mxfp6"):
        from b12x import gemm
        from b12x.preparation import PreparedCall
        from b12x.quantization import mxfp8
        from ignition.preparation.examples import declaration_tensor
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        from ignition.preparation.tuning import benchmark_resource, declare

        rows, columns = source.shape
        groups = weight.groups
        if (
            columns != weight.in_features * groups or output.shape != (rows, weight.out_features)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (source, output))
            or any(t.device != source.device for t in (output, weight.values, weight.scale_mma))
        ):
            raise ValueError(f"{name} requires contiguous BF16 input and output matching the E2M3 weight")
        self.parts = weight.values, weight.scale_mma
        for tensor in self.parts:
            record_numeric_tensor(tensor)
        self.output = output
        self.output_shape = tuple(output.shape)
        self.encoded_layout = tuple(zip(
            mxfp8.dense_rows_storage_shapes(rows, columns),
            (torch.float8_e4m3fn, torch.uint8, torch.uint8),
        ))
        self.encoded_bases = tuple(
            declaration_tensor(examples, f"{example_role}.activation.{i}", shape, dtype, source.device)
            for i, (shape, dtype) in enumerate(self.encoded_layout)
        )
        encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
        self.quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
            source, encoded.values, encoded.scale_rows, encoded.scale_mma, min_amax=1e-4,
        ))
        self.plan = gemm.plan(weight.query(rows))
        bases = self.encoded_bases

        operands = partial(_operands, bases[0], bases[2], *self.parts, output)

        def run_projection(state, views):
            a, sa, b, sb, out = views
            return state.run(a, sa, b, sb, None, out, None, torch.bfloat16, None)

        def prepare_projection(state):
            # Declaration storage can be unmapped during binding. Grouping the
            # activations and scales reads both buffers, so defer it to execution.
            return PreparedCall(run=lambda: run_projection(state, operands()))

        def benchmark_projection(state):
            views = benchmark_resource(session, ("mxfp6", name), partial(operands, trial=True))
            a, sa, _, _, out = views

            def produce():
                # E4M3FN 1.0 with unit UE8M0 scales, using the actual packed weights.
                a.view(torch.uint8).fill_(0x38)
                sa.view(torch.uint8).fill_(127)

            return PreparedCall(
                run=partial(run_projection, state, views), produce=produce, output=out, priming_owners=views,
            )

        declare(session, (
            self.quantizer_plan.request(name=name + ".activation", prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, encoded.values, encoded.scale_rows, encoded.scale_mma),
            )),
            self.plan.request(name=name, prepare_call=prepare_projection, benchmark_call=benchmark_projection),
        ))

    def functional(self, *, session):
        self.output = self.encoded_bases = None
        return self

    def __call__(self, source, *, encoded_bases=None):
        from b12x.quantization import mxfp8
        from hyperflare_recipes.components.linear import mxfp8_dense_bases

        output = self.output if self.output is not None else source.new_empty(self.output_shape)
        # Pipelined prefill supplies separate MXFP8 buffers for each half.
        bases = self.encoded_bases if encoded_bases is None else encoded_bases
        if bases is None:
            bases = mxfp8_dense_bases(self.encoded_layout, source.device)
        mxfp8.quantize_dense_rows(source, *bases, plan=self.quantizer_plan)
        return run_mxfp6(bases[0], bases[2], *self.parts, output, plan=self.plan)
