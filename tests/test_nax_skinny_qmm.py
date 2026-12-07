# SPDX-License-Identifier: Apache-2.0
"""Tests for the skinny (9..48 row) kernel on MLX-layout weights and its verify route."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels import nax_skinny_qmm as nsq
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import qwen35_verify_qmm as vq

needs_nax = pytest.mark.skipif(not is_nax_available(), reason="needs an M5 (NAX) GPU")


def _weights(K: int, N: int, bits: int, dtype, seed: int, group_size: int = 64):
    w = (mx.random.normal((N, K), key=mx.random.key(seed)) * 0.02).astype(dtype)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    return wq, scales.astype(dtype), biases.astype(dtype)


def _rows(M: int, K: int, dtype, seed: int) -> mx.array:
    return (mx.random.normal((M, K), key=mx.random.key(seed)) * 0.1).astype(dtype)


def _max_rel(y: mx.array, ref: mx.array) -> float:
    return (mx.abs(y.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()


@needs_nax
@pytest.mark.parametrize("bits", nsq.BITS)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_matches_reference_at_every_row_count(bits, dtype):
    K, N = 1024, 384
    wq, s, b = _weights(K, N, bits, dtype, seed=bits)
    x = _rows(nsq.MAX_ROWS, K, dtype, seed=4)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=64, bits=bits).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=bits)
    full = nsq.skinny_qmm(x, wq, s, b, K, N, bits=bits)
    assert full.shape == (nsq.MAX_ROWS, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    # Rows keep their bits at every row count, across 16-row fragment edges.
    for M in (9, 16, 17, 33):
        part = nsq.skinny_qmm(x[:M], wq, s, b, K, N, bits=bits)
        assert mx.array_equal(part, full[:M]).item(), M


@needs_nax
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_q8_group_128_matches_reference_at_verify_rows(dtype):
    K, N = 1024, 384
    wq, s, b = _weights(K, N, 8, dtype, seed=128, group_size=128)
    x = _rows(nsq.MAX_ROWS, K, dtype, seed=5)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=128, bits=8).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=128, bits=8)
    full = nsq.skinny_qmm(x, wq, s, b, K, N, bits=8, group_size=128)
    assert full.shape == (nsq.MAX_ROWS, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    for M in (4, 6, 8, 16, 33):
        part = nsq.skinny_qmm(x[:M], wq, s, b, K, N, bits=8, group_size=128)
        assert mx.array_equal(part, full[:M]).item(), M


def test_route_takes_only_supported_9_to_48_row_calls(monkeypatch):
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    bf16 = mx.bfloat16
    for bits in (4, 5, 6):
        for M in (9, 48):
            assert vq._verify_route(M, 6144, 5120, bits, 64, bf16) == "skinny"
        for M in (8, 49):
            assert vq._verify_route(M, 6144, 5120, bits, 64, bf16) != "skinny"
    # 8-bit routes M=7..16 on gs=64 (stock NAX wins >16), M=9..16 on gs=128
    # (M=7..8 and M=17..32 on wide lm_head), and never falls back to legacy mma on NAX.
    for M in (7, 8, 16):
        assert vq._verify_route(M, 2048, 8192, 8, 64, bf16) == "skinny"
    assert vq._verify_route(6, 2048, 8192, 8, 64, bf16) != "skinny"
    assert vq._verify_route(17, 6144, 5120, 8, 64, bf16) is None
    assert vq._verify_route(48, 6144, 5120, 8, 64, bf16) is None
    assert vq._verify_route(49, 6144, 5120, 8, 64, bf16) != "skinny"
    assert vq._verify_route(4, 2048, 248320, 8, 128, bf16) == "vk"
    assert vq._verify_route(6, 2048, 248320, 8, 128, bf16) == "vk"
    for M in (7, 8, 17, 32):
        assert vq._verify_route(M, 2048, 248320, 8, 128, bf16) == "skinny"
    for M in (9, 16, 33):
        assert vq._verify_route(M, 2048, 248320, 8, 128, bf16) is None
    # 8-bit gs=128 at M=7..8 stays on stock MLX NAX (never legacy vk_qmm_mma).
    assert vq._verify_route(8, 2048, 6144, 8, 128, bf16) is None
    for M in (9, 16):
        assert vq._verify_route(M, 2048, 6144, 8, 128, bf16) == "skinny"
    # Narrow-N, wide-K 8-bit out_proj/o_proj takes wasa_sk at M=17..128.
    for gs in (64, 128):
        for M in (17, 32, 64, 128):
            assert vq._verify_route(M, 4096, 2048, 8, gs, bf16) == "wasa_sk"
        assert vq._verify_route(16, 4096, 2048, 8, gs, bf16) != "wasa_sk"
        assert vq._verify_route(256, 4096, 2048, 8, gs, bf16) is None
    # Narrow-K shared_expert.down_proj (512->2048 gs128) takes wasa_sk at M=8..128.
    for M in (8, 16, 32, 64, 128):
        assert vq._verify_route(M, 512, 2048, 8, 128, bf16) == "wasa_sk"
    assert vq._verify_route(256, 512, 2048, 8, 128, bf16) is None
    assert nsq.split(248320, 8, True) == 8
    assert nsq.split(248320, 8, False) == 4
    # 9..16 rows replace mma only; narrower outputs keep stock's exact-code path.
    assert not vq.skinny_eligible(16, 4096, 1024, 4, 64, bf16)
    assert vq.skinny_eligible(17, 4096, 1024, 4, 64, bf16)
    for args in (
        (17, 4096, 512, 4, 64, bf16),
        (17, 6144, 5120, 3, 64, bf16),
        (17, 6144, 5120, 5, 128, bf16),
        (17, 6144, 5120, 5, 64, mx.float32),
        (8, 2112, 8192, 8, 128, bf16),
    ):
        assert not vq.skinny_eligible(*args), args
    monkeypatch.setattr(vq, "is_nax_available", lambda: False)
    assert not vq.skinny_eligible(17, 6144, 5120, 5, 64, bf16)
    assert not vq.wasa_sk_eligible(32, 4096, 2048, 8, 128, bf16)


@needs_nax
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_wasa_sk_q8_matches_reference_across_row_counts(group_size, dtype):
    K, N = 4096, 2048
    wq, s, b = _weights(K, N, 8, dtype, seed=group_size + (0 if dtype == mx.bfloat16 else 1), group_size=group_size)
    x = _rows(96, K, dtype, seed=9)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=group_size, bits=8).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=group_size, bits=8)
    full = nsq.wasa_sk_qmm(x, wq, s, b, K, N, group_size=group_size)
    assert full.shape == (96, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    for M in (17, 24, 32, 48, 64, 96):
        part = nsq.wasa_sk_qmm(x[:M], wq, s, b, K, N, group_size=group_size)
        assert mx.array_equal(part, full[:M]).item(), M


@needs_nax
def test_armed_quantized_linear_takes_the_skinny_route(monkeypatch):
    assert vq.apply_verify_qmm_patch()
    K, N = 1024, 1024
    linear = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=5)
    linear.weight, linear.scales, linear.biases = _weights(K, N, 5, mx.bfloat16, seed=7)
    x = _rows(34, K, mx.bfloat16, seed=8).reshape(2, 17, K)
    stock = linear(x)
    calls = []
    real = nsq.skinny_qmm

    def spy(x2, *args, **kwargs):
        calls.append(int(x2.shape[0]))
        return real(x2, *args, **kwargs)

    monkeypatch.setattr(nsq, "skinny_qmm", spy)
    vq.set_verify_qmm_armed(True)
    try:
        routed = linear(x)
        linear(x.astype(mx.float16))  # scales in another dtype: the route declines
    finally:
        vq.set_verify_qmm_armed(False)
    assert calls == [34]
    assert mx.allclose(routed, stock, atol=2e-2, rtol=2e-2).item()


@needs_nax
@pytest.mark.parametrize("rows", [16, 32, 64, 128])
def test_stacked_8bit_shared_expert_gate_up_and_down_matches_stock(rows):
    from types import SimpleNamespace
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    assert vq.apply_verify_qmm_patch()
    gate = nn.QuantizedLinear(2048, 512, bias=False, group_size=64, bits=8)
    gate.weight, gate.scales, gate.biases = _weights(2048, 512, 8, mx.bfloat16, seed=21, group_size=64)
    up = nn.QuantizedLinear(2048, 512, bias=False, group_size=128, bits=8)
    up.weight, up.scales, up.biases = _weights(2048, 512, 8, mx.bfloat16, seed=22, group_size=128)
    down = nn.QuantizedLinear(512, 2048, bias=False, group_size=128, bits=8)
    down.weight, down.scales, down.biases = _weights(512, 2048, 8, mx.bfloat16, seed=23, group_size=128)
    ff = SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)
    x = _rows(rows, 2048, mx.bfloat16, seed=24).reshape(1, rows, 2048)

    ref = down(nn.silu(gate(x)) * up(x))
    verifier = Qwen3_5BatchInvariantForward()
    vq.set_verify_qmm_armed(True, row_exact=False)
    try:
        got = verifier._feed_forward(ff, x)
        mx.eval(got, ref)
    finally:
        vq.set_verify_qmm_armed(False)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got, ref, atol=2e-2, rtol=2e-2).item()
    # Mixed group_size kept individual scales intact.
    assert up.scales.shape[-1] == 2048 // 128
