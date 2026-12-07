# SPDX-License-Identifier: Apache-2.0
"""Correctness, bit-exactness, fallback, and zero-JIT tests for Split-K NAX & grouped MoE."""

from __future__ import annotations

import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

import omlx.patches.qwen35_moe_routed_decode as routed
import omlx.patches.qwen35_moe_splitk_nax as sk_nax
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import m5_gather_qmm, qwen35_moe_gate_up, qwen35_moe_router, qwen35_verify_qmm

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="requires Metal GPU",
)


class _FakeQwen4Model:
    pass


_FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"


from functools import cache


@cache
def _make_q8_block(hidden=2048, inter=512, experts=256, top_k=8, dtype=mx.bfloat16, seed=0):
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
    monkeypatch.setattr(sk_nax, "_GROUPED_DISABLED", False)
    monkeypatch.setattr(sk_nax, "_GROUPED_PROVEN", False)
    monkeypatch.setattr(routed, "_DISABLED", False)
    monkeypatch.setattr(routed, "_WINDOW_DISABLED", False)
    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    routed.apply_qwen35_moe_routed_decode_patch()


@pytest.mark.parametrize("rows", [5, 6, 7, 8, 9, 10, 11, 12, 16])
def test_grouped_window_bit_exact_bf16(rows):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    block = _make_q8_block(2048, 512, 256, 8, mx.bfloat16, seed=100)
    mx.random.seed(100 + rows)
    x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    ref = mx.concatenate([block(x[:, i : i + 1, :]) for i in range(rows)], axis=1)
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    try:
        got = Qwen3_5BatchInvariantForward()._feed_forward(block, x)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
    mx.eval(ref, got)
    assert sk_nax._GROUPED_PROVEN and not sk_nax._GROUPED_DISABLED
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_grouped_window_bit_exact_fp16_top10_batched_and_saturation():
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    # FP16
    blk16 = _make_q8_block(2048, 512, 256, 8, mx.float16, seed=120)
    for rows in (5, 8, 16):
        x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.float16)
        mx.eval(x)
        ref = mx.concatenate([blk16(x[:, i : i + 1, :]) for i in range(rows)], axis=1)
        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
        try:
            got = Qwen3_5BatchInvariantForward()._feed_forward(blk16, x)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        mx.eval(ref, got)
        assert sk_nax._GROUPED_PROVEN and not sk_nax._GROUPED_DISABLED
        assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()

    # top_k=10 with non-256-multiple inter (K=2560, H=640, E=256 — Qwen3.8-Flash-Next shape)
    blk10 = _make_q8_block(2560, 640, 256, 10, mx.bfloat16, seed=121)
    x10 = (mx.random.normal((1, 7, 2560)) * 0.5).astype(mx.bfloat16)
    mx.eval(x10)
    ref10 = mx.concatenate([blk10(x10[:, i : i + 1, :]) for i in range(7)], axis=1)
    sk_nax._GROUPED_PROVEN = False
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    try:
        got10 = Qwen3_5BatchInvariantForward()._feed_forward(blk10, x10)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
    mx.eval(ref10, got10)
    assert sk_nax._GROUPED_PROVEN and not sk_nax._GROUPED_DISABLED
    assert mx.array_equal(got10.view(mx.uint16), ref10.view(mx.uint16)).item()

    # Batched [B, 1, K] decode + 100% single-expert saturation (cnt=16 -> 8+8 chunks) + high experts (248..255)
    blk_sat = _make_q8_block(2048, 512, 256, 8, mx.bfloat16, seed=122)
    orig_gw = blk_sat.gate.weight
    try:
        dir_v = mx.random.normal((2048,))
        last8 = (mx.arange(256) >= 248)[:, None]
        blk_sat.gate.weight = (orig_gw + mx.where(last8, 2.0 * dir_v, 0.0)).astype(mx.bfloat16)
        mx.eval(blk_sat.gate.weight)
        x_sat = mx.broadcast_to((dir_v * 0.5).astype(mx.bfloat16).reshape(1, 1, 2048), (16, 1, 2048))
        mx.eval(x_sat)
        ref_sat = mx.concatenate([blk_sat(x_sat[i : i + 1, :, :]) for i in range(16)], axis=0)
        got_sat = blk_sat(x_sat)
        mx.eval(ref_sat, got_sat)
        assert mx.array_equal(got_sat.view(mx.uint16), ref_sat.view(mx.uint16)).item()
    finally:
        blk_sat.gate.weight = orig_gw


def test_grouped_window_bounds_fallback_and_no_jit_storm():
    block = _make_q8_block(2048, 512, 256, 8, mx.bfloat16, seed=130)
    for rows in (1, 2, 3, 4, 17):
        x = mx.zeros((rows, 2048), dtype=mx.bfloat16)
        lg = mx.zeros((rows, 256), dtype=mx.bfloat16)
        assert sk_nax.routed_grouped_gate_up_logits(block, x, lg) is None

    # Warm M=5 once (both grouped gate+up and runtime-M _window_down), then
    # verify unseen M=6, 7, 9, 11, 13, 15 reuse the compiled shaders (zero JIT storm).
    plan = routed.routed_decode_plan(block, mx.zeros((1, 1, 2048), dtype=mx.bfloat16))
    assert plan is not None and plan.fold
    x5 = (mx.random.normal((5, 2048)) * 0.5).astype(mx.bfloat16)
    lg5 = block.gate(x5)
    h5, i5, s5 = sk_nax.routed_grouped_gate_up_logits(block, x5, lg5)
    mx.eval(routed._window_down(plan, h5, i5, s5))
    for rows in (6, 7, 9, 11, 13, 15):
        xm = (mx.random.normal((rows, 2048)) * 0.5).astype(mx.bfloat16)
        lgm = block.gate(xm)
        mx.eval(xm, lgm)
        t0 = time.perf_counter()
        grouped = sk_nax.routed_grouped_gate_up_logits(block, xm, lgm)
        assert grouped is not None
        hm, im, sm = grouped
        got = routed._window_down(plan, hm, im, sm)
        mx.eval(got)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert got.shape == (rows, 2048)
        assert elapsed_ms < 250.0, f"Unexpected JIT stall on grouped M={rows}: {elapsed_ms:.1f} ms"

    # Disabled grouped window falls back bit-identically to routed_window.
    x8 = (mx.random.normal((1, 8, 2048)) * 0.5).astype(mx.bfloat16)
    mx.eval(x8)
    y_on = routed.routed_verify_window(block, x8)
    assert y_on is not None
    sk_nax._GROUPED_DISABLED = True
    y_off = routed.routed_verify_window(block, x8)
    assert y_off is not None
    mx.eval(y_on, y_off)
    assert mx.array_equal(y_on.view(mx.uint16), y_off.view(mx.uint16)).item()


@pytest.mark.skipif(not is_nax_available(), reason="requires Metal NAX GPU")
@pytest.mark.parametrize(
    "shape",
    [
        (1, 12, 2048),
        (2, 6, 2048),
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


@pytest.mark.skipif(not is_nax_available(), reason="requires Metal NAX GPU")
def test_splitk_nax_fp16_and_top10():
    blk16 = _make_q8_block(2048, 512, 128, 8, mx.float16, seed=20)
    for M in (12, 64):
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
    for M in (12, 64):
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


@pytest.mark.skipif(not is_nax_available(), reason="requires Metal NAX GPU")
def test_splitk_nax_below_min_rows_and_no_jit_storm():
    block = _make_q8_block(2048, 512, 128, 8, mx.bfloat16, seed=25)
    for M in (1, 4, 8, 10):
        x = (mx.random.normal((1, M, 2048)) * 0.5).astype(mx.bfloat16)
        assert sk_nax.routed_splitk_nax(block, x) is None
    # Warm the two split-K shader buckets (<=32 and 33..128), then verify
    # unseen ContextCopy widths reuse the compiled shaders with no JIT storm.
    for M in (11, 33):
        mx.eval(sk_nax.routed_splitk_nax(block, mx.zeros((1, M, 2048), dtype=mx.bfloat16)))
    for M in (12, 17, 29, 37, 53):
        x = (mx.random.normal((1, M, 2048)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        t0 = time.perf_counter()
        got = sk_nax.routed_splitk_nax(block, x)
        mx.eval(got)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert got is not None and got.shape == (1, M, 2048)
        assert elapsed_ms < 250.0, f"Unexpected JIT stall on M={M}: {elapsed_ms:.1f} ms"


@pytest.mark.skipif(not is_nax_available(), reason="requires Metal NAX GPU")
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

    block = _make_q8_block(2048, 512, 256, 8, mx.bfloat16, seed=40)
    for rows in (4, 5, 8):
        x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        ref = mx.concatenate([block(x[:, i : i + 1, :]) for i in range(rows)], axis=1)
        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
        try:
            got = Qwen3_5BatchInvariantForward()._feed_forward(block, x)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        mx.eval(ref, got)
        assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_non_verify_multi_row_takes_bit_exact_routed_window():
    """Non-verify multi-row MoE (M=2..10, e.g. short prompt chunks / capture without
    drafter) routes through bit-exact routed_verify_window instead of stock gather_qmm."""
    block = _make_q8_block(2048, 512, 256, 8, mx.bfloat16, seed=41)
    for rows in (4, 8, 9, 10):
        x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        ref = mx.concatenate([block(x[:, i : i + 1, :]) for i in range(rows)], axis=1)
        got = block(x)
        mx.eval(ref, got)
        assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
