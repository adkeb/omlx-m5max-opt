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


@needs_nax
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("rows", [33, 48, 64, 96, 129, 256])
def test_q8a8_nax_32_matches_reference_gs64_and_gs128(group_size, rows):
    K, N = 2048, 2048
    w, sc, bi = _weights(K, N, 8, mx.bfloat16, seed=40 + group_size, group_size=group_size)
    x = _rows(rows, K, mx.bfloat16, seed=50 + rows)
    ref = mx.quantized_matmul(
        x, w, scales=sc, biases=bi, transpose=True, group_size=group_size, bits=8, mode="affine"
    )
    got = nsq.q8a8_nax_32_linear(x, w, sc, bi, K, N, group_size=group_size)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    cos = float(
        (
            mx.sum(got.astype(mx.float32) * ref.astype(mx.float32))
            / (mx.linalg.norm(got.astype(mx.float32)) * mx.linalg.norm(ref.astype(mx.float32)))
        ).item()
    )
    assert cos >= 0.9999, (group_size, rows, cos)


@needs_nax
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("rows", [32, 65, 128])
def test_fused_stage_a_epilogues_match_unfused_stage_a(group_size, rows):
    mx.random.seed(77 + rows + group_size)
    # 1a) QSA sigmoid-gate StageA (2D flat contiguous)
    out = (mx.random.normal((rows, 4096)) * 0.5).astype(mx.bfloat16)
    gate = (mx.random.normal((rows, 4096)) * 0.8).astype(mx.bfloat16)
    qa1, sa1, ra1 = nsq.qsa_sigmoid_gate_stage_a(out, gate, group_size=group_size)
    qa0, sa0, ra0 = nsq.stage_a_natural(
        (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(mx.bfloat16),
        group_size=group_size,
    )
    mx.eval(qa1, sa1, ra1, qa0, sa0, ra0)
    assert mx.max(mx.abs(qa1.astype(mx.int32) - qa0.astype(mx.int32))).item() <= 1
    assert mx.allclose(sa1, sa0, atol=1e-4, rtol=1e-3).item()

    # 1b) QSA zero-copy 4D [B, H, L, D] + strided interleaved q_proj_output [B, L, 2*H*D]
    b, h, d = 2, 16, 256
    l = rows // b if rows % b == 0 else rows
    b = 1 if rows % b != 0 else b
    sdpa_out = (mx.random.normal((b, h, l, d)) * 0.5).astype(mx.bfloat16)
    big_proj = (mx.random.normal((b, l, 2 * h * d + 1280)) * 0.8).astype(mx.bfloat16)
    q_proj_strided = big_proj[:, :, : 2 * h * d]
    qa_s, sa_s, ra_s = nsq.qsa_sigmoid_gate_stage_a(
        sdpa_out, q_proj_strided, gate_interleaved=True, group_size=group_size
    )
    _, gate_ref = mx.split(q_proj_strided.reshape(b, l, h, 2 * d), 2, axis=-1)
    gated_ref = (
        sdpa_out.transpose(0, 2, 1, 3).reshape(b * l, h * d).astype(mx.float32)
        * mx.sigmoid(gate_ref.reshape(b * l, h * d).astype(mx.float32))
    ).astype(mx.bfloat16)
    qa_sr, sa_sr, ra_sr = nsq.stage_a_natural(gated_ref, group_size=group_size)
    mx.eval(qa_s, sa_s, ra_s, qa_sr, sa_sr, ra_sr)
    assert mx.max(mx.abs(qa_s.astype(mx.int32) - qa_sr.astype(mx.int32))).item() <= 1
    assert mx.allclose(sa_s, sa_sr, atol=1e-4, rtol=1e-3).item()

    # 2) GDN RMSNorm-sigmoid StageA with strided z slice (zero-copy!)
    hv = 32
    y = (mx.random.normal((b, l, hv, 128)) * 0.5).astype(mx.bfloat16)
    stacked = (mx.random.normal((b, l, hv * 128 + 8256)) * 0.8).astype(mx.bfloat16)
    z_strided = stacked[:, :, 4096 : 4096 + hv * 128]
    nw = (1.0 + mx.random.normal((128,)) * 0.1).astype(mx.bfloat16)
    qa2, sa2, ra2 = nsq.gdn_norm_gate_stage_a(
        y, z_strided, nw, 1e-6, hv, group_size=group_size
    )
    ref_norm = (
        mx.fast.rms_norm(y, nw, 1e-6).astype(mx.float32)
        * mx.sigmoid(z_strided.reshape(b, l, hv, 128).astype(mx.float32))
    ).astype(mx.bfloat16).reshape(b * l, hv * 128)
    qa_r, sa_r, ra_r = nsq.stage_a_natural(ref_norm, group_size=group_size)
    mx.eval(qa2, sa2, ra2, qa_r, sa_r, ra_r)
    assert mx.max(mx.abs(qa2.astype(mx.int32) - qa_r.astype(mx.int32))).item() <= 2
    assert mx.allclose(sa2, sa_r, atol=1e-3, rtol=2e-3).item()


@needs_nax
@pytest.mark.parametrize("coal_store", [False, True])
@pytest.mark.parametrize("act_gs", [64, 128])
def test_q8a8_nax_32_gs128_act_modes_and_coal_store(coal_store, act_gs):
    mx.random.seed(91 + act_gs + int(coal_store))
    m, k, n = 133, 2048, 2048
    x = (mx.random.normal((m, k)) * 0.25).astype(mx.bfloat16)
    w_f = (mx.random.normal((n, k)) * 0.04).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_f, group_size=128, bits=8, mode="affine")
    ref = mx.quantized_matmul(
        x, wq, scales=sc, biases=bi, transpose=True, group_size=128, bits=8, mode="affine"
    )
    got = nsq.q8a8_nax_32_linear(
        x, wq, sc, bi, k, n, group_size=128, act_group_size=act_gs, coal_store=coal_store
    )
    mx.eval(ref, got)
    cos = float(
        (
            mx.sum(got.astype(mx.float32) * ref.astype(mx.float32))
            / (mx.linalg.norm(got.astype(mx.float32)) * mx.linalg.norm(ref.astype(mx.float32)))
        ).item()
    )
    assert cos >= 0.9999, (coal_store, act_gs, cos)


@needs_nax
def test_lm_head_exact_margin_rescore_preserves_argmax_and_degenerate_fallback():
    mx.random.seed(123)
    m, k, n = 512, 256, 4096
    x = (mx.random.normal((m, k)) * 0.35).astype(mx.bfloat16)
    w_f = (mx.random.normal((n, k)) * 0.08).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_f, group_size=128, bits=8, mode="affine")
    ref = mx.quantized_matmul(
        x, wq, scales=sc, biases=bi, transpose=True, group_size=128, bits=8, mode="affine"
    )
    got = nsq.q8a8_lm_head_exact_rescore(x, wq, sc, bi, k, n, group_size=128, margin=0.50)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.array_equal(mx.argmax(got, axis=-1), mx.argmax(ref, axis=-1)).item()
    # Degenerate zero-input fallback: > M/4 rows ambiguous -> exact BF16 match.
    xz = mx.zeros((64, k), dtype=mx.bfloat16)
    ref_z = mx.quantized_matmul(
        xz, wq, scales=sc, biases=bi, transpose=True, group_size=128, bits=8, mode="affine"
    )
    got_z = nsq.q8a8_lm_head_exact_rescore(xz, wq, sc, bi, k, n, group_size=128, margin=0.50)
    mx.eval(ref_z, got_z)
    assert mx.array_equal(got_z, ref_z).item()
