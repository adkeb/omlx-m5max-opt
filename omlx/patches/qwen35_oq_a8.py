# ruff: noqa: N806
"""Model-local routing for Qwen INT8-activation prefill.

Eligible Q4/Q5/Q8 projections cache a dispatch plan and share activation
quantization where possible. Class wrappers are installed once, but only
modules tagged by an enabled model are routed. Importing this module installs
no patches.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .m5_gather_qmm_a8 import _mtp_module_ids, tag_routed_a8_modules
from .qwen35_packed_linear import PackedLinear

logger = logging.getLogger(__name__)

# Q4/Q5 support GS64 affine; Q8 supports both GS64 and GS128 affine.
_SUPPORTED_BITS = frozenset((4, 5, 8))
_GROUP_SIZE = 64
_Q8_GROUP_SIZES = frozenset((64, 128))

_PLAN_ATTR = "_omlx_oq_a8_plan"
_PREPARED_ATTR = "_omlx_oq_a8_prepared"

# Packed weights and Q8 metadata are reused; Q4/Q5 metadata is transposed once.
# Rowwise and GS64 activation scaling are supported independently per bit width.
_ACT_MODE_ROW = 0
_ACT_MODE_G64 = 1


# Prefill shorter than this stays on the existing path, where Stage A costs
# more than the faster matmul saves.
_MIN_TOKENS_DEFAULT = 128

# Attached by apply_qwen35_oq_a8_patch() to the modules of one loaded model.
# Its presence is the opt-in.
_CONFIG_ATTR = "_omlx_oq_a8_config"


@dataclass(frozen=True)
class OqA8Config:
    """One model's oQ A8 settings, as the engine passed them in."""

    min_tokens: int = _MIN_TOKENS_DEFAULT


def _config_for(module: Any) -> OqA8Config | None:
    """The configuration of the model that tagged ``module``, if any."""
    config = getattr(module, _CONFIG_ATTR, None)
    return config if config is not None and _kernels_available() else None


def _tag_modules(model: Any, config: OqA8Config) -> int:
    """Opt every module of one loaded model in. Returns how many were tagged.

    Tags the whole tree rather than just the MLPs: the standalone projections
    the linear backend gets first refusal on (``linear_attn.out_proj``) are
    reached as themselves, not through a parent.
    """
    # An 8-bit MTP draft head keeps its existing path: Q8A8 covers the target
    # model's prefill only.
    mtp_ids = _mtp_module_ids(model)
    tagged = 0
    for _, module in model.named_modules():
        if id(module) in mtp_ids and any(_is_q8_linear(m) for m in module.modules()):
            continue
        setattr(module, _CONFIG_ATTR, config)
        tagged += 1
    return tagged


def _is_q8_linear(module: Any) -> bool:
    return isinstance(module, nn.QuantizedLinear) and module.bits == 8


def _kernels_available() -> bool:
    try:
        from omlx.custom_kernels.quant_matmul import fast
    except ImportError:
        return False
    return fast.oq_a8_available()


@dataclass(frozen=True)
class OqA8Plan:
    """Frozen per-projection dispatch decision.

    Built once at classification time so the hot forward path never inspects
    quantization configuration.
    """

    bits: int
    group_size: int
    act_mode: int
    variant: int
    packed: bool = False

    @property
    def kernel(self) -> str:
        return f"q{self.bits}a8_g{self.group_size}"

    @property
    def layout(self) -> int:
        return _layout_for_bits(self.bits)


def _act_mode_for_bits(bits: int) -> int:
    if bits == 8:
        # GS64 scaling keeps activation outliers from setting the scale of a
        # whole row.
        return _ACT_MODE_G64
    return _ACT_MODE_ROW


# Q4/Q5 read Qa in Stage A v8's permuted K order. A Q8 byte is a whole code, so
# the Q8 kernel reads Qa in checkpoint order and no permuting copy is needed.
_LAYOUT_V8 = 0
_LAYOUT_NATURAL = 1


def _layout_for_bits(bits: int) -> int:
    return _LAYOUT_NATURAL if bits == 8 else _LAYOUT_V8


# 800-806 are the same kernel over different simdgroup grids. The field is
# flat -- within ~3% at M=2048 -- so these are the best of a flat field rather
# than a sharp optimum, and they differ by bit width because Q5 reads a wider
# window per row and prefers a smaller tile.
_DEFAULT_VARIANT_Q4 = 806
_DEFAULT_VARIANT_Q5 = 800

_VARIANT_MIN = 800

# Native C++ Q8 GS64 tiles by 64 cols; the Metal Q8 kernel tiles by 32 cols
# (covering N=32 GDN gate projections as well as GS128 projections).
_Q8_TILE_N = 64
_Q8_TILE_N_MIN = 32


# --------------------------------------------------------------------------
# Fast 1-launch Q8 Stage A and zero-spill GS64/GS128 INT8 NAX GEMM
# --------------------------------------------------------------------------

_Q8_A8_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

inline short2 oq_q8_frag_coord(ushort lane) {
    const short qid = lane >> 2;
    const short y = (qid & 4) | ((lane >> 1) & 3);
    const short x = ((qid & 2) | (lane & 1)) * 4;
    return short2(x, y);
}
"""

# Single-launch per-group INT8 activation quantization (bit-exact to the
# 3-launch oq_a8_stage_a_natural for GS=64, and natively supports GS=128).
# Emits Qa [M, K] int8, Sa [K/GS, M] float32, Ra [K/GS, M] int16.
_STAGE_A_Q8_1L_SOURCE = r"""
    constexpr int VEC = GS / 32;  // 2 for GS=64, 4 for GS=128
    const int M = int(x_shape[0]);
    const int K = int(x_shape[1]);
    const int NG = K / GS;
    const int row = int(threadgroup_position_in_grid.x);
    if (row >= M) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const device T* xr = x + size_t(row) * size_t(K);
    device int8_t* qr = qa + size_t(row) * size_t(K);

    for (int g = int(sg); g < NG; g += 8) {
        const auto xv = *(const device vec<T, VEC>*)(xr + g * GS + int(lane) * VEC);
        float fv[VEC];
        float amax = 0.0f;
        UNROLL for (int i = 0; i < VEC; ++i) {
            fv[i] = float(xv[i]);
            amax = max(amax, fabs(fv[i]));
        }
        amax = simd_max(amax);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            sa[size_t(g) * size_t(M) + size_t(row)] = scale;
        }
        vec<int8_t, VEC> qv;
        int lsum = 0;
        UNROLL for (int i = 0; i < VEC; ++i) {
            const int qi = int(clamp(rint(fv[i] * inv_scale), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, VEC>*)(qr + g * GS + int(lane) * VEC) = qv;
        const int gsum = simd_sum(lsum);
        if (lane == 0) {
            ra[size_t(g) * size_t(M) + size_t(row)] = short(gsum);
        }
    }
"""

# Zero-spill 16x32xFK (nacc=2, 0 B TG, 128-bit uint4 W + 64-bit uint2 Qa)
# Q8 A8 NAX GEMM supporting:
#   - (ACT_GS=64, W_GS=64), (ACT_GS=128, W_GS=128), and mixed (ACT_GS=64, W_GS=128)
#   - N % 32 == 0 (WN=1 for N=32, WN=2/4 for wider N)
#   - Split-K (SK=1 writes T[M, N] directly; SK>1 writes float[SK, M, N] partials)
#   - SWZ_M=1 (swaps grid.x/grid.y for huge-N projections like lm_head)
_Q8_A8_GEMM_SOURCE = r"""
    constexpr int kFragM = 16;
    constexpr int kFragN = 32;
    constexpr int kSubGroups = ACT_GS / 64;   // 1 for ACT_GS=64, 2 for ACT_GS=128
    constexpr int kWords64 = 16;
    constexpr int kWordsG = ACT_GS / 4;
    constexpr uint32_t kCenter = 0x80808080u;
    constexpr int BM = kFragN * WM;           // 32 * WM
    constexpr int BN = 2 * kFragM * WN;       // 32 * WN

    const int M = int(qa_shape[0]);
    const int K = int(qa_shape[1]);
    const int N = int(w_shape[0]);
    const int groups = K / ACT_GS;
    const int w_groups = K / W_GS;

    const int n_tiles = N / BN;
    const int tg_x = int(threadgroup_position_in_grid.x);
    const int tg_y = int(threadgroup_position_in_grid.y);
    int tile_n, tile_m, sk_id;
    if constexpr (SWZ_M == 0) {
        if constexpr (SK == 1) {
            tile_n = tg_x;
            tile_m = tg_y;
            sk_id = 0;
        } else {
            sk_id = tg_x / n_tiles;
            tile_n = tg_x - sk_id * n_tiles;
            tile_m = tg_y;
        }
    } else {
        const int m_tiles = (M + BM - 1) / BM;
        if constexpr (SK == 1) {
            tile_m = tg_x;
            tile_n = tg_y;
            sk_id = 0;
        } else {
            sk_id = tg_x / m_tiles;
            tile_m = tg_x - sk_id * m_tiles;
            tile_n = tg_y;
        }
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg % WM;
    const int sg_n = sg / WM;
    const int tok_base = tile_m * BM + sg_m * kFragN;
    const int n_base = tile_n * BN + sg_n * (2 * kFragM);
    if (tok_base >= M || n_base >= N) return;

    const int g_start = (SK == 1) ? 0 : ((groups * sk_id) / SK);
    const int g_end = (SK == 1) ? groups : ((groups * (sk_id + 1)) / SK);

    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 coord = oq_q8_frag_coord(lane);
    const int y = int(coord.y);
    const int x = int(coord.x);
    const int cx = x >> 2;

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, FK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, FK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ta_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using tb_t = metal::remove_addrspace_t<decltype(ct_b)>;

    auto acc0 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float Cf[2][16];
    UNROLL for (int i = 0; i < 2; ++i)
      UNROLL for (int e = 0; e < 16; ++e) Cf[i][e] = 0.0f;

    const int n_lane = n_base + y;
    const int w_row = K >> 2;
    const device uint32_t* wbase = w + size_t(n_lane) * size_t(w_row);
    const size_t w_s8 = size_t(8) * size_t(w_row);
    const size_t w_s16 = size_t(16) * size_t(w_row);

    const device T* srow = scales + size_t(n_lane) * size_t(w_groups);
    const device T* brow = biases + size_t(n_lane) * size_t(w_groups);
    const size_t m_s8 = size_t(8) * size_t(w_groups);
    const size_t m_s16 = size_t(16) * size_t(w_groups);

    const bool vec_ok = (M & 3) == 0;

    for (int g = g_start; g < g_end; ++g) {
        UNROLL for (int sub = 0; sub < kSubGroups; ++sub) {
            const size_t w_off = size_t(g) * kWordsG + size_t(sub) * kWords64;
            const size_t k_off = size_t(g) * ACT_GS + size_t(sub) * 64 + size_t(cx) * 16;

            uint4 wg[4];
            UNROLL for (int q = 0; q < 4; ++q) {
                const device uint32_t* wr = wbase + (q & 1) * w_s8 + (q >> 1) * w_s16 + w_off;
                wg[q] = reinterpret_cast<const device uint4*>(wr)[cx];
            }

            if constexpr (FK == 16) {
                UNROLL for (int t = 0; t < 4; ++t) {
                    UNROLL for (int q = 0; q < 4; ++q) {
                        const int base = (q >> 1) * 8 + (q & 1) * 4;
                        const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
                        const char4 quad = as_type<char4>(
                            *reinterpret_cast<const device uint32_t*>(qa + size_t(m) * size_t(K) + k_off + size_t(t) * 4));
                        ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y;
                        ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                    }
                    UNROLL for (int i = 0; i < 2; ++i) {
                        UNROLL for (int r = 0; r < 2; ++r) {
                            const char4 quad = as_type<char4>(wg[i * 2 + r][t] ^ kCenter);
                            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y;
                            ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                        }
                        if (sub == 0 && t == 0) {
                            if (i == 0) op_set.run(ct_a, ct_b, acc0);
                            else op_set.run(ct_a, ct_b, acc1);
                        } else {
                            if (i == 0) op_acc.run(ct_a, ct_b, acc0);
                            else op_acc.run(ct_a, ct_b, acc1);
                        }
                    }
                }
            } else {
                UNROLL for (int s = 0; s < 2; ++s) {
                    UNROLL for (int q = 0; q < 4; ++q) {
                        const int base = (q >> 1) * 8 + (q & 1) * 4;
                        const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
                        const uint2 pair = *reinterpret_cast<const device uint2*>(
                            qa + size_t(m) * size_t(K) + k_off + size_t(s) * 8);
                        const char4 q0 = as_type<char4>(pair.x);
                        const char4 q1 = as_type<char4>(pair.y);
                        ct_b[base + 0] = q0.x; ct_b[base + 1] = q0.y;
                        ct_b[base + 2] = q0.z; ct_b[base + 3] = q0.w;
                        ct_b[16 + base + 0] = q1.x; ct_b[16 + base + 1] = q1.y;
                        ct_b[16 + base + 2] = q1.z; ct_b[16 + base + 3] = q1.w;
                    }
                    UNROLL for (int i = 0; i < 2; ++i) {
                        UNROLL for (int r = 0; r < 2; ++r) {
                            const char4 q0 = as_type<char4>(wg[i * 2 + r][s * 2 + 0] ^ kCenter);
                            const char4 q1 = as_type<char4>(wg[i * 2 + r][s * 2 + 1] ^ kCenter);
                            ct_a[r * 4 + 0] = q0.x; ct_a[r * 4 + 1] = q0.y;
                            ct_a[r * 4 + 2] = q0.z; ct_a[r * 4 + 3] = q0.w;
                            ct_a[8 + r * 4 + 0] = q1.x; ct_a[8 + r * 4 + 1] = q1.y;
                            ct_a[8 + r * 4 + 2] = q1.z; ct_a[8 + r * 4 + 3] = q1.w;
                        }
                        if (sub == 0 && s == 0) {
                            if (i == 0) op_set.run(ct_a, ct_b, acc0);
                            else op_set.run(ct_a, ct_b, acc1);
                        } else {
                            if (i == 0) op_acc.run(ct_a, ct_b, acc0);
                            else op_acc.run(ct_a, ct_b, acc1);
                        }
                    }
                }
            }
        }

        const size_t rbase = size_t(g) * size_t(M);
        float r_g[2][4], r_c[2][4], s_g[2][4];
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t0 = tok_base + h * kFragM + x;
            if constexpr (VEC_META != 0) {
                const int tm4 = min(t0, M - 4);
                const short4 rv = *reinterpret_cast<const device short4*>(ra + rbase + size_t(tm4));
                const float4 sv = *reinterpret_cast<const device float4*>(sa + rbase + size_t(tm4));
                UNROLL for (int c = 0; c < 4; ++c) {
                    r_g[h][c] = float(rv[c]);
                    r_c[h][c] = 128.0f * r_g[h][c];
                    s_g[h][c] = sv[c];
                }
            } else {
                UNROLL for (int c = 0; c < 4; ++c) {
                    const int tm = min(t0 + c, M - 1);
                    r_g[h][c] = float(ra[rbase + size_t(tm)]);
                    r_c[h][c] = 128.0f * r_g[h][c];
                    s_g[h][c] = sa[rbase + size_t(tm)];
                }
            }
        }
        const int wg_idx = (ACT_GS == W_GS) ? g : (g >> 1);
        float swv[2][2], bwv[2][2];
        UNROLL for (int i = 0; i < 2; ++i)
          UNROLL for (int r = 0; r < 2; ++r) {
            const size_t off = size_t(r) * m_s8 + size_t(i) * m_s16;
            swv[i][r] = float(srow[off + wg_idx]);
            bwv[i][r] = float(brow[off + wg_idx]);
          }
        UNROLL for (int e = 0; e < 16; ++e) {
            const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
            Cf[0][e] = metal::fma(s_g[h][c], metal::fma(swv[0][r], float(acc0[e]) + r_c[h][c], bwv[0][r] * r_g[h][c]), Cf[0][e]);
            Cf[1][e] = metal::fma(s_g[h][c], metal::fma(swv[1][r], float(acc1[e]) + r_c[h][c], bwv[1][r] * r_g[h][c]), Cf[1][e]);
        }
    }

    const size_t sk_base = (SK == 1) ? 0 : (size_t(sk_id) * size_t(M) * size_t(N));
    UNROLL for (int i = 0; i < 2; ++i) {
        UNROLL for (int e = 0; e < 16; ++e) {
            const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
            const int m = tok_base + h * kFragM + x + c;
            if (m < M) {
                const int n = n_base + i * kFragM + y + r * 8;
                out[sk_base + size_t(m) * size_t(N) + size_t(n)] = static_cast<OUT_T>(Cf[i][e]);
            }
        }
    }
"""

_SPLITK_REDUCE_SOURCE = r"""
    const size_t idx = size_t(thread_position_in_grid.x);
    const size_t total = size_t(parts_shape[1]) * size_t(parts_shape[2]);
    if (idx >= total) return;
    float acc = 0.0f;
    UNROLL for (int s = 0; s < SK; ++s) {
        acc += parts[size_t(s) * total + idx];
    }
    out[idx] = static_cast<T>(acc);
"""


_SWIGLU_STAGE_A_Q8_SOURCE = r"""
    constexpr int VEC = GS / 32;  // 2 for GS=64, 4 for GS=128
    const int M = int(g_in_shape[0]);
    const int K = int(g_in_shape[1]);
    const int NG = K / GS;
    const int row = int(threadgroup_position_in_grid.x);
    if (row >= M) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const device T* gr = g_in + size_t(row) * size_t(K);
    const device T* ur = u_in + size_t(row) * size_t(K);
    device int8_t* qr = qa + size_t(row) * size_t(K);

    for (int g = int(sg); g < NG; g += 8) {
        const auto gv = *(const device vec<T, VEC>*)(gr + g * GS + int(lane) * VEC);
        const auto uv = *(const device vec<T, VEC>*)(ur + g * GS + int(lane) * VEC);
        float fv[VEC];
        float amax = 0.0f;
        UNROLL for (int i = 0; i < VEC; ++i) {
            const float gf = float(gv[i]);
            const float silu_g = gf / (1.0f + metal::fast::exp(-gf));
            const float hv = float(T(silu_g * float(uv[i])));
            fv[i] = hv;
            amax = max(amax, fabs(hv));
        }
        amax = simd_max(amax);
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            sa[size_t(g) * size_t(M) + size_t(row)] = scale;
        }
        vec<int8_t, VEC> qv;
        int lsum = 0;
        UNROLL for (int i = 0; i < VEC; ++i) {
            const int qi = int(clamp(rint(fv[i] * inv_scale), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, VEC>*)(qr + g * GS + int(lane) * VEC) = qv;
        const int gsum = simd_sum(lsum);
        if (lane == 0) {
            ra[size_t(g) * size_t(M) + size_t(row)] = short(gsum);
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _swiglu_stage_a_q8_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_swiglu_stage_a_1l",
        input_names=["g_in", "u_in"],
        output_names=["qa", "sa", "ra"],
        header=_Q8_A8_HEADER,
        source=_SWIGLU_STAGE_A_Q8_SOURCE,
    )


def oq_a8_swiglu_stage_a_fast(
    g: mx.array, u: mx.array, *, group_size: int = 64
) -> StageA:
    """Fused SwiGLU(g, u) + 1-launch INT8 Stage A (GS=64 or GS=128)."""
    lead = g.shape[:-1]
    k = int(g.shape[-1])
    m = 1
    for d in lead:
        m *= int(d)
    g2 = mx.contiguous(g).reshape(m, k)
    u2 = mx.contiguous(u).reshape(m, k)
    ng = k // group_size
    qa, sa, ra = _swiglu_stage_a_q8_kernel()(
        inputs=[g2, u2],
        template=[("T", g.dtype), ("GS", group_size)],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (ng, m), (ng, m)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )
    return StageA(
        qa=qa.reshape(*lead, k),
        sa=sa,
        ra=ra,
        act_mode=_ACT_MODE_G64,
        layout=_LAYOUT_NATURAL,
        group_size=group_size,
    )


@functools.lru_cache(maxsize=None)
def _stage_a_q8_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_stage_a_1l",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        header=_Q8_A8_HEADER,
        source=_STAGE_A_Q8_1L_SOURCE,
    )


@functools.lru_cache(maxsize=None)
def _q8_a8_gemm_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_q8_nax",
        input_names=["qa", "sa", "ra", "w", "scales", "biases"],
        output_names=["out"],
        header=_Q8_A8_HEADER,
        source=_Q8_A8_GEMM_SOURCE,
    )


@functools.lru_cache(maxsize=None)
def _splitk_reduce_kernel():
    return mx.fast.metal_kernel(
        name="omlx_oq_a8_splitk_reduce",
        input_names=["parts"],
        output_names=["out"],
        header=_Q8_A8_HEADER,
        source=_SPLITK_REDUCE_SOURCE,
    )


def oq_a8_stage_a_fast(
    x: mx.array, *, group_size: int = 64
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-launch per-group INT8 Stage A for Q8 A8 (GS=64 or GS=128).

    Returns ``(qa, sa, ra)`` with ``qa`` matching ``x.shape`` (int8),
    ``sa`` ``[K // group_size, M]`` (float32), and ``ra`` ``[K // group_size, M]``
    (int16). Bit-exact to the 3-launch ``fast.oq_a8_stage_a_natural(x, 1)`` for GS=64.
    """
    if group_size not in _Q8_GROUP_SIZES:
        raise ValueError(f"Unsupported Q8 Stage-A group_size={group_size}")
    lead = x.shape[:-1]
    k = int(x.shape[-1])
    if k % group_size != 0:
        raise ValueError(f"K={k} is not a multiple of group_size={group_size}")
    m = 1
    for d in lead:
        m *= int(d)
    x2 = mx.contiguous(x).reshape(m, k)
    ng = k // group_size
    qa, sa, ra = _stage_a_q8_kernel()(
        inputs=[x2],
        template=[("T", x.dtype), ("GS", group_size)],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (ng, m), (ng, m)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )
    return qa.reshape(*lead, k), sa, ra


def _select_q8_tile(m: int, n: int, act_gs: int, w_gs: int) -> tuple[int, int, int]:
    """Pick zero-spill (FK, WM, WN) for Q8 A8 NAX."""
    if n % 64 != 0:
        # N=32 (e.g. GDN in_proj_a/b): single 32-col simdgroup across N.
        return (16 if m < 512 else 32, 1 if m <= 32 else 2, 1)
    if m <= 64:
        return (16, 1, 2)
    fk = 32 if (w_gs == 128 or act_gs == 128) else 16
    if m < 1024:
        return (fk, 2, 2)
    if n >= 4096 and m >= 4096 and n % 128 == 0:
        return (fk, 2, 4)
    if n >= 1024:
        return (fk, 4, 2)
    return (fk, 2, 2)


# Empirically measured crossover where zero-spill 32x32x32 uint4 INT8 NAX
# (nax_skinny_qmm.q8a8_nax_32) beats both C++ fast.oq_a8_qmm_t (GS64) and
# the 16x32x32 Metal kernel (GS128/mixed) across prefill chunks:
# - K < 1024 (e.g. SharedExpert down_proj K=512) stays on 16x32x32 (BM=128).
# - N < 512 (e.g. GDN in_proj_a/b N=32, small test shapes) stays on existing paths.
# - Wide-K GS128 (K > N, e.g. GDN out_proj 4096->2048) engages from M >= 1024.
_Q8_NAX32_MIN_M = 128
_Q8_NAX32_MIN_K = 1024
_Q8_NAX32_MIN_N = 512


def _use_q8_nax32(
    m: int,
    k: int,
    n: int,
    act_gs: int,
    w_gs: int,
    split_k: int,
    swz_m: bool,
    out_dtype: mx.Dtype,
    scales_dtype: mx.Dtype,
    biases_dtype: mx.Dtype,
) -> bool:
    if (
        split_k != 1
        or swz_m
        or m < _Q8_NAX32_MIN_M
        or k < _Q8_NAX32_MIN_K
        or n < _Q8_NAX32_MIN_N
        or n % _Q8_TILE_N_MIN != 0
        or k % w_gs != 0
        or act_gs not in _Q8_GROUP_SIZES
        or w_gs not in _Q8_GROUP_SIZES
        or act_gs > w_gs
        or out_dtype != scales_dtype
        or biases_dtype != scales_dtype
        or out_dtype not in (mx.float16, mx.bfloat16)
    ):
        return False
    if k >= 4096 and w_gs == 128 and m < 1024:
        return False
    from omlx.custom_kernels.nax import is_nax_available

    return is_nax_available()


def oq_a8_qmm_staged(
    qa: mx.array,
    sa: mx.array,
    ra: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
    act_group_size: int | None = None,
    dtype: mx.Dtype | None = None,
    split_k: int = 1,
    swz_m: bool = False,
) -> mx.array:
    """Run zero-spill Q8 A8 NAX GEMM on pre-quantized ``(qa, sa, ra)``.

    Supports ``group_size`` in ``(64, 128)``, mixed ``act_group_size=64`` with
    ``group_size=128`` weights, ``N % 32 == 0``, Split-K (``split_k in (1, 2, 4)``),
    and ``swz_m=True`` (M-outer grid for huge N such as ``lm_head``).
    """
    act_gs = group_size if act_group_size is None else int(act_group_size)
    w_gs = int(group_size)
    if act_gs not in _Q8_GROUP_SIZES or w_gs not in _Q8_GROUP_SIZES or act_gs > w_gs:
        raise ValueError(f"Unsupported Q8 group sizes act={act_gs} w={w_gs}")
    out_dtype = scales.dtype if dtype is None else dtype
    lead = qa.shape[:-1]
    k = int(qa.shape[-1])
    n = int(weight.shape[0])
    if n % _Q8_TILE_N_MIN != 0 or k % w_gs != 0:
        raise ValueError(f"Incompatible Q8 A8 shape N={n} K={k} w_gs={w_gs}")
    m = 1
    for d in lead:
        m *= int(d)

    if (
        sa.ndim == 2
        and ra.ndim == 2
        and _use_q8_nax32(
            m, k, n, act_gs, w_gs, split_k, swz_m, out_dtype, scales.dtype, biases.dtype
        )
    ):
        from omlx.custom_kernels import nax_skinny_qmm

        return nax_skinny_qmm.q8a8_nax_32(
            qa.reshape(m, k),
            sa,
            ra,
            weight,
            scales,
            biases,
            k,
            n,
            group_size=w_gs,
            act_group_size=act_gs,
        ).reshape(*lead, n)

    # Fast pre-compiled native C++ path for standard GS64 N%64==0 SK=1 non-swizzled.
    if (
        act_gs == 64
        and w_gs == 64
        and n % _Q8_TILE_N == 0
        and split_k == 1
        and not swz_m
    ):
        from omlx.custom_kernels.quant_matmul import fast

        return fast.oq_a8_qmm_t(
            qa, sa, ra, weight, scales, biases, 8, _ACT_MODE_G64, _DEFAULT_VARIANT_Q4, packed=False
        )

    qa2 = qa.reshape(m, k)
    sk = int(split_k)
    if sk not in (1, 2, 4):
        raise ValueError(f"split_k must be 1, 2, or 4 (got {sk})")
    if sk > 1 and (k // act_gs) < sk:
        sk = 1
    fk, wm, wn = _select_q8_tile(m, n, act_gs, w_gs)
    bm = 32 * wm
    bn = 32 * wn
    n_tiles = n // bn
    m_tiles = (m + bm - 1) // bm
    swz = 1 if swz_m else 0
    if swz == 0:
        gx = n_tiles * sk
        gy = m_tiles
    else:
        gx = m_tiles * sk
        gy = n_tiles

    vec_meta = 1 if (m >= 4 and (m & 3) == 0 and (k // act_gs) * m >= 8) else 0
    if sk == 1:
        (out,) = _q8_a8_gemm_kernel()(
            inputs=[qa2, sa, ra, weight, scales, biases],
            template=[
                ("T", out_dtype),
                ("OUT_T", out_dtype),
                ("ACT_GS", act_gs),
                ("W_GS", w_gs),
                ("FK", fk),
                ("WM", wm),
                ("WN", wn),
                ("SK", 1),
                ("SWZ_M", swz),
                ("VEC_META", vec_meta),
            ],
            grid=(gx * 32, gy * wn, wm),
            threadgroup=(32, wn, wm),
            output_shapes=[(m, n)],
            output_dtypes=[out_dtype],
        )
        return out.reshape(*lead, n)

    (parts,) = _q8_a8_gemm_kernel()(
        inputs=[qa2, sa, ra, weight, scales, biases],
        template=[
            ("T", out_dtype),
            ("OUT_T", mx.float32),
            ("ACT_GS", act_gs),
            ("W_GS", w_gs),
            ("FK", fk),
            ("WM", wm),
            ("WN", wn),
            ("SK", sk),
            ("SWZ_M", swz),
            ("VEC_META", vec_meta),
        ],
        grid=(gx * 32, gy * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(sk, m, n)],
        output_dtypes=[mx.float32],
    )
    total = m * n
    (out,) = _splitk_reduce_kernel()(
        inputs=[parts],
        template=[("T", out_dtype), ("SK", sk)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )
    return out.reshape(*lead, n)


def _variant_for_bits(bits: int) -> int:
    # Q4 and Q5 are autotuned independently: Q5 reads a second plane per
    # weight row and costs more registers, so the best tile need not match.
    # Q6 reads the same three-word window as Q5.
    return _DEFAULT_VARIANT_Q5 if bits in (5, 6) else _DEFAULT_VARIANT_Q4


def classify_linear(linear: Any) -> OqA8Plan | None:
    """Return the dispatch plan for ``linear``, or None if it is not eligible.

    The result is memoized on the module, so this runs once per projection
    per process however often the forward path asks for it.
    """
    cached = getattr(linear, _PLAN_ATTR, False)
    if cached is not False:
        return cached

    plan = _classify_uncached(linear)
    object.__setattr__(linear, _PLAN_ATTR, plan)
    return plan


def _classify_uncached(linear: Any) -> OqA8Plan | None:
    if isinstance(linear, PackedLinear):
        # Always Q4 GS64 with bfloat16 metadata; the kernel reads its tiles.
        return _plan_for(4, linear.output_dims, packed=True)
    if not isinstance(linear, nn.QuantizedLinear):
        return None
    if getattr(linear, "mode", None) != "affine":
        return None
    bits = getattr(linear, "bits", None)
    group_size = getattr(linear, "group_size", None)
    if bits not in _SUPPORTED_BITS:
        return None
    if bits == 8:
        if group_size not in _Q8_GROUP_SIZES:
            return None
    elif group_size != _GROUP_SIZE:
        return None
    if "bias" in linear:
        return None

    weight = getattr(linear, "weight", None)
    scales = getattr(linear, "scales", None)
    biases = getattr(linear, "biases", None)
    if weight is None or scales is None or biases is None:
        return None
    if weight.dtype != mx.uint32 or weight.ndim != 2:
        return None
    if scales.dtype not in (mx.float16, mx.bfloat16):
        return None
    if biases.dtype != scales.dtype or scales.shape != biases.shape:
        return None
    if scales.ndim != 2 or scales.shape[0] != weight.shape[0]:
        return None

    # The packed layout is the one MLX already stores and oMLX already
    # validates; no checkpoint conversion is required.
    gs = int(group_size)
    input_dim = scales.shape[1] * gs
    if weight.shape[1] * 32 != input_dim * int(bits):
        return None
    return _plan_for(int(bits), weight.shape[0], group_size=gs)


def _plan_for(
    bits: int, n: int, packed: bool = False, group_size: int = _GROUP_SIZE
) -> OqA8Plan | None:
    plan = OqA8Plan(
        bits=bits,
        group_size=group_size,
        act_mode=_act_mode_for_bits(bits),
        variant=_variant_for_bits(bits),
        packed=packed,
    )

    from omlx.custom_kernels.quant_matmul import fast

    # N must tile exactly; Q8 supports N % 32 == 0 via the Metal NAX kernel
    # (N % 64 == 0 for GS64 still takes the pre-compiled C++ fast path).
    tile_bn = _Q8_TILE_N_MIN if bits == 8 else _variant_bn(plan.variant)
    if n % tile_bn != 0:
        logger.debug(
            "oq_a8: N=%d is not a multiple of BN=%d; leaving this projection "
            "on the existing path",
            n,
            tile_bn,
        )
        return None
    if not fast.oq_a8_available():
        return None
    return plan


# Must match oq_a8_nax_variant() in C++: (BM, BN, WM, WN), indexed from 800.
_VARIANT_TILES = {
    0: (64, 64, 2, 2),
    1: (128, 64, 4, 2),
    2: (64, 128, 2, 4),
    3: (128, 128, 4, 4),
    4: (32, 128, 1, 4),
    5: (256, 64, 8, 2),
    6: (32, 64, 1, 2),
}


def _variant_tile(variant: int) -> tuple[int, int, int, int]:
    try:
        return _VARIANT_TILES[variant - _VARIANT_MIN]
    except KeyError as exc:
        raise ValueError(f"Unknown oQ A8 tile variant {variant}") from exc


def _variant_bn(variant: int) -> int:
    return _variant_tile(variant)[1]


def _prepared_weights(linear: Any):
    """Cache transposed Q4/Q5 metadata; Q8 and PackedLinear are read as stored."""
    if not isinstance(linear, PackedLinear) and linear.bits == 8:
        return (linear.weight, linear.scales, linear.biases)
    cached = getattr(linear, _PREPARED_ATTR, None)
    if cached is not None:
        return cached

    if isinstance(linear, PackedLinear):
        prepared = (
            linear.packed_weight.view(mx.uint32).reshape(linear.output_dims, -1),
            linear.packed_scales,
            linear.packed_biases,
        )
    else:
        prepared = (
            linear.weight,
            mx.contiguous(linear.scales.T),
            mx.contiguous(linear.biases.T),
        )
    mx.eval(*prepared)
    object.__setattr__(linear, _PREPARED_ATTR, prepared)
    return prepared


@dataclass(frozen=True)
class StageA:
    """Quantized activation shared across projections of one input.

    Stage A runs once per activation. The MLP feeds it to gate and up, and a
    linear-attention block feeds it to qkv/z/a/b, whose bit widths may differ
    -- mixed bit widths need no separate activation quantization.
    """

    qa: mx.array
    sa: mx.array
    ra: mx.array
    act_mode: int
    layout: int = _LAYOUT_V8
    group_size: int = _GROUP_SIZE


def stage_a(
    x: mx.array,
    act_mode: int = _ACT_MODE_ROW,
    layout: int = _LAYOUT_V8,
    group_size: int = _GROUP_SIZE,
) -> StageA:
    """Quantize one activation into the layout the kernel reads.

    For Q4/Q5, Qa carries the schedule's within-group K order, and Ra (and Sa
    in per-group mode) come back group-major to match the weight metadata. Q8
    keeps Qa in checkpoint order via a single-launch Metal Stage A (GS64 or
    GS128). Qa is rebuilt on every prefill, which uses temporary activation
    memory without changing the checkpoint.
    """
    if layout == _LAYOUT_NATURAL and act_mode == _ACT_MODE_G64:
        qa, sa, ra = oq_a8_stage_a_fast(x, group_size=group_size)
        return StageA(
            qa=qa, sa=sa, ra=ra, act_mode=act_mode, layout=layout, group_size=group_size
        )
    from omlx.custom_kernels.quant_matmul import fast

    if layout == _LAYOUT_NATURAL:
        qa, sa, ra = fast.oq_a8_stage_a_natural(x, act_mode)
    else:
        qa, sa, ra = fast.oq_a8_stage_a_v8(x, act_mode)
    return StageA(
        qa=qa, sa=sa, ra=ra, act_mode=act_mode, layout=layout, group_size=_GROUP_SIZE
    )


def apply_plan(
    linear: Any,
    stage: StageA,
    plan: OqA8Plan,
    *,
    split_k: int = 1,
    swz_m: bool = False,
) -> mx.array:
    """Run one projection against an already-quantized activation."""
    if stage.act_mode != plan.act_mode:
        raise ValueError(
            "Stage-A activation mode "
            f"{stage.act_mode} does not match the projection's plan "
            f"({plan.act_mode}); quantize once per activation policy."
        )
    if stage.layout != plan.layout:
        raise ValueError(
            f"Stage-A layout {stage.layout} does not match the projection's "
            f"plan ({plan.layout}); quantize once per kernel layout."
        )
    weight, scales, biases = _prepared_weights(linear)
    if plan.bits == 8:
        n_out = int(weight.shape[0])
        k_in = int(stage.qa.shape[-1])
        m_rows = 1
        for dim in stage.qa.shape[:-1]:
            m_rows *= int(dim)
        if (
            plan.group_size != _GROUP_SIZE
            or stage.group_size != _GROUP_SIZE
            or n_out % _Q8_TILE_N != 0
            or split_k != 1
            or swz_m
            or (
                stage.sa.ndim == 2
                and stage.ra.ndim == 2
                and _use_q8_nax32(
                    m_rows,
                    k_in,
                    n_out,
                    stage.group_size,
                    plan.group_size,
                    split_k,
                    swz_m,
                    scales.dtype,
                    scales.dtype,
                    biases.dtype,
                )
            )
        ):
            return oq_a8_qmm_staged(
                stage.qa,
                stage.sa,
                stage.ra,
                weight,
                scales,
                biases,
                group_size=plan.group_size,
                act_group_size=stage.group_size,
                dtype=scales.dtype,
                split_k=split_k,
                swz_m=swz_m,
            )
    from omlx.custom_kernels.quant_matmul import fast

    return fast.oq_a8_qmm_t(
        stage.qa,
        stage.sa,
        stage.ra,
        weight,
        scales,
        biases,
        plan.bits,
        plan.act_mode,
        plan.variant,
        packed=plan.packed,
    )


def _call_stage_a(
    x: mx.array, act_mode: int, layout: int, group_size: int = _GROUP_SIZE
) -> StageA:
    """Keep the 3-arg call signature for GS64 so test spies keep working."""
    if group_size == _GROUP_SIZE:
        return stage_a(x, act_mode, layout)
    return stage_a(x, act_mode, layout, group_size=group_size)


def oq_a8_linear(
    linear: Any,
    x: mx.array,
    *,
    min_tokens: int | None = None,
    split_k: int = 1,
    swz_m: bool = False,
) -> mx.array:
    """Single projection with no shared activation; falls back transparently."""
    config = _config_for(linear)
    if config is None:
        return linear(x)
    if min_tokens is not None:
        config = OqA8Config(min_tokens=int(min_tokens))
    plan = classify_linear(linear)
    if plan is None or not _shape_eligible(x, config, group_size=plan.group_size):
        return linear(x)
    return apply_plan(
        linear,
        _call_stage_a(x, plan.act_mode, plan.layout, plan.group_size),
        plan,
        split_k=split_k,
        swz_m=swz_m,
    )


def _shape_eligible(
    x: mx.array, config: OqA8Config, *, group_size: int = _GROUP_SIZE
) -> bool:
    # Decode is out of scope for version 1; the kernel is built for
    # prefill and the tiles start at 32 rows.
    if x.ndim < 2 or x.dtype not in (mx.float16, mx.bfloat16):
        return False
    if x.shape[-2] <= 1 or x.shape[-2] < config.min_tokens:
        return False
    return x.shape[-1] % group_size == 0


def _shared_stage_group_size(plans: Sequence[OqA8Plan]) -> int:
    """Use GS128 Stage A when all Q8 projections are GS128; otherwise GS64
    (which cleanly feeds both GS64 and GS128 Q8 projections)."""
    if all(p.bits == 8 and p.group_size == 128 for p in plans):
        return 128
    return _GROUP_SIZE


def oq_a8_shared_projections(
    linears: Sequence[Any],
    x: mx.array,
    *,
    min_tokens: int | None = None,
    split_k: int = 1,
) -> list[mx.array] | None:
    """Run multiple projections of the same ``x`` sharing ONE Stage A.

    Returns ``None`` if the modules are not opted in, ``x`` is below the token
    floor, or no projection can share Stage A cleanly. Mixed Q8 GS64 + GS128
    projections share a single GS64 Stage A automatically.
    """
    if not linears:
        return None
    config = None
    for lin in linears:
        config = _config_for(lin)
        if config is not None:
            break
    if config is None:
        return None
    if min_tokens is not None:
        config = OqA8Config(min_tokens=int(min_tokens))

    plans: list[OqA8Plan | None] = [classify_linear(lin) for lin in linears]
    if any(p is None for p in plans):
        return None
    valid_plans: list[OqA8Plan] = [p for p in plans if p is not None]
    policies = {(p.act_mode, p.layout) for p in valid_plans}
    if len(policies) != 1:
        return None
    act_gs = _shared_stage_group_size(valid_plans)
    req_gs = max(p.group_size for p in valid_plans)
    if not _shape_eligible(x, config, group_size=req_gs):
        return None

    act_mode, layout = policies.pop()
    shared = _call_stage_a(x, act_mode, layout, act_gs)
    return [
        apply_plan(lin, shared, plan, split_k=split_k)
        for lin, plan in zip(linears, valid_plans)
    ]


def oq_a8_mlp(mlp: Any, x: mx.array, activation) -> mx.array | None:
    """SwiGLU MLP with Stage A shared between gate and up.

    Gate and up share Stage A when their activation scaling policies match.
    Returns None when any of the three projections is not eligible, leaving
    the caller on its existing path.
    """
    config = _config_for(mlp)
    if config is None:
        return None

    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    gate_plan = classify_linear(gate)
    up_plan = classify_linear(up)
    down_plan = classify_linear(down)
    if gate_plan is None or up_plan is None or down_plan is None:
        return None
    if (gate_plan.act_mode, gate_plan.layout) != (up_plan.act_mode, up_plan.layout):
        return None
    req_gs = max(gate_plan.group_size, up_plan.group_size)
    if not _shape_eligible(x, config, group_size=req_gs):
        return None

    act_gs = _shared_stage_group_size((gate_plan, up_plan))
    shared = _call_stage_a(x, gate_plan.act_mode, gate_plan.layout, act_gs)
    g = apply_plan(gate, shared, gate_plan)
    u = apply_plan(up, shared, up_plan)
    # For Q8 GS128 MLPs (e.g. Qwen4 shared_expert), fuse SwiGLU + StageA directly
    # to eliminate the intermediate BF16 activation round-trip and StageA launch.
    if (
        down_plan.bits == 8
        and down_plan.group_size == 128
        and g.dtype == u.dtype
        and _shape_eligible(g, config, group_size=128)
        and activation is _SWIGLU
    ):
        h_stage = oq_a8_swiglu_stage_a_fast(g, u, group_size=128)
        return apply_plan(down, h_stage, down_plan)
    h = activation(g, u)

    if not _shape_eligible(h, config, group_size=down_plan.group_size):
        return down(h)
    return apply_plan(
        down,
        _call_stage_a(h, down_plan.act_mode, down_plan.layout, down_plan.group_size),
        down_plan,
    )


def oq_a8_gdn_projections(
    gdn: Any,
    x: mx.array,
    names: tuple[str, ...] = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
) -> dict[str, mx.array] | None:
    """Linear-attention input projections sharing one Stage A.

    Supports mixed bit widths (Q4+Q5) as well as mixed Q8 GS64+GS128 blocks
    (sharing one GS64 Stage A across qkv/z/a/b, or GS128 when all are GS128).
    Returns None unless every requested projection is eligible under one
    activation policy.
    """
    config = _config_for(gdn)
    if config is None:
        return None

    plans: dict[str, OqA8Plan] = {}
    for name in names:
        linear = getattr(gdn, name, None)
        if linear is None:
            return None
        plan = classify_linear(linear)
        if plan is None:
            return None
        plans[name] = plan

    policies = {(plan.act_mode, plan.layout) for plan in plans.values()}
    if len(policies) != 1:
        return None

    plan_list = list(plans.values())
    req_gs = max(p.group_size for p in plan_list)
    if not _shape_eligible(x, config, group_size=req_gs):
        return None

    act_gs = _shared_stage_group_size(plan_list)
    act_mode, layout = policies.pop()
    shared = _call_stage_a(x, act_mode, layout, act_gs)
    return {
        name: apply_plan(getattr(gdn, name), shared, plan)
        for name, plan in plans.items()
    }


# --------------------------------------------------------------------------
# Model-side routing
# --------------------------------------------------------------------------
#
# Routed only for a model whose ``a8_prefill_enabled`` setting says so. Two
# entry points carry essentially all of the routable work in this checkpoint:
# the SwiGLU MLP, and the linear-attention input projections.
#
# The MLP is patched directly because its three projections share one Stage A.
# The GDN projections go through the first-refusal hook that the q4 prefill
# patch already exposes, rather than a second wrapper around
# ``GatedDeltaNet.__call__`` -- that keeps the recurrent implementation and
# the Lightning MTP call signature in one place.

_MLP_PATCHED = False
_GDN_REGISTERED = False
_MLP_TARGETS = (
    ("mlx_vlm.models.qwen3_5.language", "Qwen3_5MLP"),
    ("mlx_vlm.models.qwen3_5_moe.language", "Qwen3_5MoeMLP"),
    ("mlx_lm.models.qwen3_5", "MLP"),
)


def _swiglu():
    """mlx-lm's SwiGLU, resolved on first routed call.

    Deferred rather than resolved at patch time so the wrapper can be built
    and tested without mlx-lm present; in production the class being patched
    comes from mlx-lm anyway, so the import always succeeds by the time a
    routed call reaches it.
    """
    global _SWIGLU
    if _SWIGLU is None:
        from mlx_lm.models.activations import swiglu

        _SWIGLU = swiglu
    return _SWIGLU


_SWIGLU = None


def _make_patched_mlp(orig_call):
    def patched(self, x, *args, **kwargs):
        # Skip single-token decoding before probing kernels or importing SwiGLU.
        config = getattr(self, _CONFIG_ATTR, None)
        if (
            config is None
            or x.ndim < 3
            or x.shape[-2] <= 1
            or x.shape[-2] < config.min_tokens
        ):
            return orig_call(self, x, *args, **kwargs)
        target_verify = bool(kwargs.get("target_verify", False))
        if args and isinstance(args[0], bool):
            target_verify = target_verify or bool(args[0])
        if target_verify:
            return orig_call(self, x, *args, **kwargs)
        out = oq_a8_mlp(self, x, _swiglu())
        if out is None:
            return orig_call(self, x, *args, **kwargs)
        return out

    return patched


def _gdn_prefill_backend(gdn: Any, inputs: mx.array, target_verify: bool):
    """First-refusal backend for the mlx-lm GDN input projections.

    Returns ``(qkv, z, b, a)`` -- the order the caller unpacks -- or None to
    leave the projections on their existing path.
    """
    if target_verify:
        return None
    projections = oq_a8_gdn_projections(gdn, inputs)
    if projections is None:
        return None
    return (
        projections["in_proj_qkv"],
        projections["in_proj_z"],
        projections["in_proj_b"],
        projections["in_proj_a"],
    )


def _prefill_linear_backend(linear: Any, x: mx.array) -> mx.array | None:
    """First refusal on one standalone prefill projection, or None to decline.

    The MLP and the GDN input projections are intercepted upstream, where a
    single Stage A is shared between several matmuls. What reaches here is the
    projections that stand alone -- ``linear_attn.out_proj`` above all, which
    is Q5 or Q8 GS128 and per layer, and which otherwise runs on A16.
    """
    config = _config_for(linear)
    plan = classify_linear(linear) if config is not None else None
    if plan is None or not _shape_eligible(x, config, group_size=plan.group_size):
        return None
    return apply_plan(
        linear,
        _call_stage_a(x, plan.act_mode, plan.layout, plan.group_size),
        plan,
    )


def _patch_mlp_class(module_name: str, class_name: str) -> bool:
    import importlib

    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return False
    cls = getattr(module, class_name, None)
    if cls is None:
        return False
    if getattr(cls, "_omlx_oq_a8_patched", False):
        return True
    orig = cls.__call__
    cls.__call__ = _make_patched_mlp(orig)
    cls._omlx_oq_a8_patched = True
    cls._omlx_oq_a8_original_call = orig
    return True


def apply_qwen35_oq_a8_patch(
    model: Any = None,
    min_tokens: int | None = None,
) -> bool:
    """Install shared wrappers and tag only this model with its configuration.

    Reloading with the setting off creates untagged modules, so existing
    wrappers fall through. Returns False when native kernels are unavailable.
    """
    global _MLP_PATCHED, _GDN_REGISTERED

    if not _kernels_available():
        logger.debug("oq_a8: kernels unavailable; patch skipped")
        return False

    floor = _MIN_TOKENS_DEFAULT
    if min_tokens is not None and int(min_tokens) >= 1:
        floor = int(min_tokens)
    config = OqA8Config(min_tokens=floor)

    tagged = _tag_modules(model, config) if model is not None else 0
    if model is not None:
        # The routed-expert Gate+Up follows the same per-model opt-in.
        tag_routed_a8_modules(model, floor)

    if not _MLP_PATCHED:
        patched = False
        for module_name, class_name in _MLP_TARGETS:
            patched |= _patch_mlp_class(module_name, class_name)
        _MLP_PATCHED = patched

    if not _GDN_REGISTERED:
        try:
            from omlx.patches.qwen35_q4_mlp import (
                register_qwen35_lm_gdn_prefill_backend,
                register_qwen35_prefill_linear_backend,
            )

            register_qwen35_lm_gdn_prefill_backend(_gdn_prefill_backend)
            register_qwen35_prefill_linear_backend(_prefill_linear_backend)
            _GDN_REGISTERED = True
        except Exception:
            logger.debug("oq_a8: GDN backend not registered", exc_info=True)

    if _MLP_PATCHED or _GDN_REGISTERED:
        logger.info(
            "oQ A8 prefill kernels enabled (mlp=%s, gdn=%s, modules=%d, "
            "min_tokens=%d)",
            _MLP_PATCHED,
            _GDN_REGISTERED,
            tagged,
            config.min_tokens,
        )
    return _MLP_PATCHED or _GDN_REGISTERED
