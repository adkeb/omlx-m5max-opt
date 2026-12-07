# SPDX-License-Identifier: Apache-2.0
"""Correctness, fallback, and edge-case tests for Split-K direct-register NAX MoE."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import omlx.patches.qwen35_moe_routed_decode as routed
import omlx.patches.qwen35_moe_splitk_nax as sk_nax
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import m5_gather_qmm, qwen35_moe_gate_up, qwen35_moe_router, qwen35_verify_qmm

pytestmark = pytest.mark.skipif(
    not (mx.metal.is_available() and is_nax_available()),
    reason="requires Metal NAX GPU",
)


class _FakeQwen4Model:
    pass


_FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"


def _make_q8_block(hidden=2048, inter=512, experts=128, top_k=8, dtype=mx.bfloat16, seed=0):
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    mx.random.seed(seed)
    args = SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        num_experts=experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
    )
    block = Qwen3_5MoeSparseMoeBlock(args)
    block.set_dtype(dtype)
    sm = block.switch_mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        layer = getattr(sm, name).to_quantized(64, 8)
        parts = []
        scale = layer.input_dims ** -0.5
        for _ in range(0, experts, 32):
            w = mx.random.uniform(-scale, scale, (32, layer.output_dims, layer.input_dims)).astype(dtype)
            parts.append(mx.quantize(w, 64, 8))
            mx.eval(parts[-1])
        layer.weight, layer.scales, layer.biases = tuple(mx.concatenate(p) for p in zip(*parts))
        setattr(sm, name, layer)
    shared = block.shared_expert
    sh_gs = 128 if (hidden % 128 == 0 and inter % 128 == 0) else 64
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(shared, name, nn.QuantizedLinear.from_linear(getattr(shared, name), sh_gs, 8))
    block.shared_expert_gate = nn.QuantizedLinear.from_linear(block.shared_expert_gate, 64, 8)
    block.eval()
    model = _FakeQwen4Model()
    model.named_modules = lambda: [("mlp.switch_mlp", sm)]
    assert qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model) == 1
    mx.eval(block.parameters())
    return block


@pytest.fixture(autouse=True)
def _reset_flags(monkeypatch):
    monkeypatch.setattr(sk_nax, "_DISABLED", False)
    monkeypatch.setattr(sk_nax, "_PROVEN", False)
    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    routed.apply_qwen35_moe_routed_decode_patch()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 10, 2048),
        (2, 5, 2048),
        (1, 13, 2048),
        (1, 16, 2048),
        (1, 23, 2048),
        (1, 32, 2048),
        (1, 37, 2048),
        (1, 64, 2048),
        (1, 128, 2048),
    ],
)
def test_splitk_nax_matches_composed_bf16(shape):
    block = _make_q8_block(2048, 512, 128, 8, mx.bfloat16, seed=10)
    x = (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    sk_nax._DISABLED = True
    ref = block(x)
    mx.eval(ref)
    sk_nax._DISABLED = False
    got = sk_nax.routed_splitk_nax(block, x)
    assert got is not None and got.shape == shape and got.dtype == mx.bfloat16
    mx.eval(got)
    diff = got.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = (mx.sqrt(mx.sum(diff * diff)) / mx.maximum(mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)), 1e-12)).item()
    assert rel_l2 < 8e-3, f"shape={shape} rel_l2={rel_l2}"


def test_splitk_nax_fp16_and_top10():
    blk16 = _make_q8_block(2048, 512, 128, 8, mx.float16, seed=20)
    for M in (10, 64):
        x = (mx.random.normal((1, M, 2048)) * 0.5).astype(mx.float16)
        sk_nax._DISABLED = True
        ref = blk16(x)
        mx.eval(ref)
        sk_nax._DISABLED = False
        got = sk_nax.routed_splitk_nax(blk16, x)
        mx.eval(got)
        diff = got.astype(mx.float32) - ref.astype(mx.float32)
        rel_l2 = (mx.sqrt(mx.sum(diff * diff)) / mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2))).item()
        assert rel_l2 < 5e-3

    blk10 = _make_q8_block(2560, 640, 128, 10, mx.bfloat16, seed=21)
    for M in (10, 64):
        x = (mx.random.normal((1, M, 2560)) * 0.5).astype(mx.bfloat16)
        sk_nax._DISABLED = True
        ref = blk10(x)
        mx.eval(ref)
        sk_nax._DISABLED = False
        got = sk_nax.routed_splitk_nax(blk10, x)
        mx.eval(got)
        diff = got.astype(mx.float32) - ref.astype(mx.float32)
        rel_l2 = (mx.sqrt(mx.sum(diff * diff)) / mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2))).item()
        assert rel_l2 < 8e-3


def test_splitk_nax_below_min_rows_and_no_jit_storm():
    import time

    block = _make_q8_block(2048, 512, 128, 8, mx.bfloat16, seed=25)
    for M in (1, 4, 8, 9):
        x = (mx.random.normal((1, M, 2048)) * 0.5).astype(mx.bfloat16)
        assert sk_nax.routed_splitk_nax(block, x) is None
    # Warm the two split-K shader buckets (<=32 and 33..128), then verify
    # unseen ContextCopy widths reuse the compiled shaders with no JIT storm.
    for M in (10, 33):
        mx.eval(sk_nax.routed_splitk_nax(block, mx.zeros((1, M, 2048), dtype=mx.bfloat16)))
    for M in (11, 17, 29, 37, 53):
        x = (mx.random.normal((1, M, 2048)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        t0 = time.perf_counter()
        got = sk_nax.routed_splitk_nax(block, x)
        mx.eval(got)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert got is not None and got.shape == (1, M, 2048)
        assert elapsed_ms < 250.0, f"Unexpected JIT stall on M={M}: {elapsed_ms:.1f} ms"


def test_splitk_nax_high_experts_and_single_expert_saturation():
    block = _make_q8_block(2048, 512, 128, 8, mx.bfloat16, seed=30)
    dir_v = mx.random.normal((2048,))
    last8 = (mx.arange(128) >= 120)[:, None]
    block.gate.weight = (block.gate.weight + mx.where(last8, 2.0 * dir_v, 0.0)).astype(mx.bfloat16)
    mx.eval(block.gate.weight)
    x = mx.broadcast_to((dir_v * 0.5).astype(mx.bfloat16).reshape(1, 1, 2048), (1, 64, 2048))
    sk_nax._DISABLED = True
    ref = block(x)
    mx.eval(ref)
    sk_nax._DISABLED = False
    got = sk_nax.routed_splitk_nax(block, x)
    mx.eval(got)
    diff = got.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = (mx.sqrt(mx.sum(diff * diff)) / mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2))).item()
    assert rel_l2 < 8e-3


def test_row_exact_verify_stays_bit_identical_to_decode():
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    block = _make_q8_block(2048, 512, 128, 8, mx.bfloat16, seed=40)
    x = (mx.random.normal((1, 4, 2048)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    ref = mx.concatenate([block(x[:, i : i + 1, :]) for i in range(4)], axis=1)
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    try:
        got = Qwen3_5BatchInvariantForward()._feed_forward(block, x)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
    mx.eval(ref, got)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
