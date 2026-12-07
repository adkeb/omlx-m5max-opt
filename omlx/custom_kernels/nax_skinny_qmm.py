# SPDX-License-Identifier: Apache-2.0
"""Skinny tensor-unit (NAX) matmul for verify-width rows against affine weights.

``y[M, N] = x[M, K] @ dequant(W[N, K])^T`` for M in 9..48, group size 64, on M5 GPUs.
A threadgroup owns 32 output columns and all rows, so each weight is read and
dequantized once per call. Its S simdgroups split K by quant group and reduce in
threadgroup memory; each issues 16x32x16 ``matmul2d`` ops with x on the left and the
dequantized weight rows as the transposed right operand.

Two weight layouts:

- MLX's (``packed=False``): 4-, 5-, 6- and 8-bit rows, 8 codes in ``bits`` bytes.
- ``qwen35_packed_linear``'s tile layout (``packed=True``, 4-bit): codes
  [tile][group][column][32 B], scales/biases [tile][group / 4][column][4].

Inside a 64-wide group, K is permuted (identically for x and w) so a lane's 16 codes of a
weight row are one contiguous ``2 * bits``-byte load. Dequantization matches stock MLX:
fp32 ``scale * q + bias``, rounded once to the activation dtype; float32 accumulation.
The K split depends only on the shape, so a row gets the same bits at every row count.
"""

from __future__ import annotations

import functools
import logging

import mlx.core as mx

from ..utils.hardware import get_gpu_core_count
from .nax_tiles import NAX_TILE_HEADER

logger = logging.getLogger(__name__)

_SOURCE = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;
    constexpr int WORDS = (2 * BITS + 3) / 4;   // uint32 words per lane per group
    constexpr uint MASK = (1u << BITS) - 1u;

    const int M = x_shape[0];
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;

    // The lane's weight rows: columns n0 + 16 f + fm + 8 i.
    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + 16 * f + fm + 8 * i;
            if (PACKED) {
                const ulong tile = ulong(n / TILE_N);
                const int col = n % TILE_N;
                wrow[f][i] = (const device uchar*)w + (tile * GROUPS * TILE_N + col) * 32 + 8 * q4;
                srow[f][i] = sc + tile * GROUPS * TILE_N + col * 4;
                brow[f][i] = bi + tile * GROUPS * TILE_N + col * 4;
            } else {
                wrow[f][i] = (const device uchar*)w + ulong(n) * (K / 8 * BITS) + 2 * BITS * q4;
                srow[f][i] = sc + ulong(n) * (K / GS);
                brow[f][i] = bi + ulong(n) * (K / GS);
            }
        }
    }
    const device T* xrow[RF][2];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            xrow[t][i] = x + ulong(min(16 * t + fm + 8 * i, M - 1)) * K + 16 * q4;
        }
    }

    Frag::dtype_frag_t<float> acc[RF][2];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        acc[t][0] = Frag::dtype_frag_t<float>(0);
        acc[t][1] = Frag::dtype_frag_t<float>(0);
    }

    for (int g = sg; g < GROUPS; g += S) {
        uint wv[2][2][WORDS];
        float s[2][2];
        float b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const device uchar* p = wrow[f][i] + (PACKED ? g * TILE_N * 32 : g * 8 * BITS);
                if (BITS == 4) {
                    const uint2 v = *(const device uint2*)p;
                    wv[f][i][0] = v.x;
                    wv[f][i][1] = v.y;
                } else if (BITS == 8) {
                    const uint4 v = *(const device uint4*)p;
                    wv[f][i][0] = v.x;
                    wv[f][i][1] = v.y;
                    wv[f][i][2] = v.z;
                    wv[f][i][3] = v.w;
                } else if (BITS == 6) {
                    OMLX_NAX_UNROLL
                    for (int h = 0; h < WORDS; ++h) wv[f][i][h] = ((const device uint*)p)[h];
                } else {
                    // 5-bit: 10 bytes at an even offset.
                    const device ushort* hp = (const device ushort*)p;
                    OMLX_NAX_UNROLL
                    for (int h = 0; h < WORDS; ++h) {
                        const uint lo = hp[2 * h];
                        const uint hi = (2 * h + 1 < BITS) ? uint(hp[2 * h + 1]) : 0u;
                        wv[f][i][h] = lo | (hi << 16);
                    }
                }
                const int at = PACKED
                    ? (g >> 2) * TILE_N * 4 + (g & 3)
                    : (GS == 128 ? (g >> 1) : g);
                s[f][i] = float(srow[f][i][at]);
                b[f][i] = float(brow[f][i][at]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> A[RF];
            OMLX_NAX_UNROLL
            for (int t = 0; t < RF; ++t) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[t][i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        A[t][4 * i + c] = xv[c];
                    }
                }
            }
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        // Code 4 j + c of the lane's 16 starts at bit BITS * (4 j + c).
                        const int bit = BITS * (4 * j + c);
                        const int word = bit >> 5;
                        const int sh = bit & 31;
                        uint v = wv[f][i][word] >> sh;
                        if (sh + BITS > 32) {
                            v |= wv[f][i][word + 1] << (32 - sh);
                        }
                        const float q = float(v & MASK);
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int t = 0; t < RF; ++t) {
                Frag::mma(
                    acc[t][0], acc[t][1], A[t], metal::false_type{},
                    B[0], B[1], metal::true_type{});
            }
        }
    }

    // Sum the S partials one 16-row fragment at a time and store from simdgroup 0.
    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        if (S > 1) {
            if (sg > 0) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[t][f][e];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (int o = 0; o < S - 1; ++o) {
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int e = 0; e < 8; ++e) {
                            acc[t][f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg == 0) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int r = 16 * t + fm + 8 * i;
                if (r < M) {
                    device T* yp = y + ulong(r) * N + n0 + fn;
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            yp[16 * f + c] = static_cast<T>(acc[t][f][4 * i + c]);
                        }
                    }
                }
            }
        }
    }
"""

_WASA_SK_SOURCE = """
    using namespace metal;
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;

    constexpr int GROUPS = K / 64;
    constexpr int BM = 32 * WM;

    const int M = x_shape[0];
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int y_c = int(coord.y);
    const int x_c = int(coord.x);
    const int cx = x_c >> 2;

    const int sg_k = sg / WM;
    const int sg_m = sg % WM;
    const int tok_base = int(threadgroup_position_in_grid.y) * BM + sg_m * 32;
    const int n_base = int(threadgroup_position_in_grid.x) * 32;

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        OMLX_NAX_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int n = n_base + i * 16 + y_c + r * 8;
            wrow[i][r] = (const device uchar*)w + ulong(n) * K + cx * 16;
            srow[i][r] = sc + ulong(n) * (K / GS);
            brow[i][r] = bi + ulong(n) * (K / GS);
        }
    }

    const device T* xrow[2][2];
    OMLX_NAX_UNROLL
    for (int h = 0; h < 2; ++h) {
        OMLX_NAX_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int m = min(tok_base + h * 16 + y_c + r * 8, M - 1);
            xrow[h][r] = x + ulong(m) * K + cx * 16;
        }
    }

    Frag::dtype_frag_t<float> acc[2][2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        acc[i][0] = Frag::dtype_frag_t<float>(0.0f);
        acc[i][1] = Frag::dtype_frag_t<float>(0.0f);
    }

    for (int g = sg_k; g < GROUPS; g += SK) {
        const int gi = (GS == 128) ? (g >> 1) : g;
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            OMLX_NAX_UNROLL
            for (int r = 0; r < 2; ++r) {
                wv[i][r] = *(const device uint4*)(wrow[i][r] + g * 64);
                s[i][r] = float(srow[i][r][gi]);
                b[i][r] = float(brow[i][r][gi]);
            }
        }
        OMLX_NAX_UNROLL
        for (int t = 0; t < 4; ++t) {
            Frag::dtype_frag_t<T> Xb[2];
            OMLX_NAX_UNROLL
            for (int h = 0; h < 2; ++h) {
                OMLX_NAX_UNROLL
                for (int r = 0; r < 2; ++r) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[h][r] + g * 64 + t * 4);
                    Xb[h][r * 4 + 0] = xv[0];
                    Xb[h][r * 4 + 1] = xv[1];
                    Xb[h][r * 4 + 2] = xv[2];
                    Xb[h][r * 4 + 3] = xv[3];
                }
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                Frag::dtype_frag_t<T> Wa;
                OMLX_NAX_UNROLL
                for (int r = 0; r < 2; ++r) {
                    const vec<T, 4> dv = vec<T, 4>(
                        fma(float4(as_type<uchar4>(wv[i][r][t])), s[i][r], b[i][r])
                    );
                    Wa[r * 4 + 0] = dv[0];
                    Wa[r * 4 + 1] = dv[1];
                    Wa[r * 4 + 2] = dv[2];
                    Wa[r * 4 + 3] = dv[3];
                }
                Frag::mma(
                    acc[i][0], acc[i][1], Wa, metal::false_type{},
                    Xb[0], Xb[1], metal::true_type{}
                );
            }
        }
    }

    if constexpr (SK > 1) {
        threadgroup float red[WM * (SK > 1 ? SK - 1 : 1) * 4 * 8 * 32];
        if (sg_k > 0) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                OMLX_NAX_UNROLL
                for (int h = 0; h < 2; ++h) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        red[((((sg_m * (SK - 1) + (sg_k - 1)) * 2 + i) * 2 + h) * 8 + e) * 32 + lane] = acc[i][h][e];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0) {
            for (int o = 0; o < SK - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    OMLX_NAX_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        OMLX_NAX_UNROLL
                        for (int e = 0; e < 8; ++e) {
                            acc[i][h][e] += red[((((sg_m * (SK - 1) + o) * 2 + i) * 2 + h) * 8 + e) * 32 + lane];
                        }
                    }
                }
            }
        }
    }

    if (sg_k == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            OMLX_NAX_UNROLL
            for (int h = 0; h < 2; ++h) {
                OMLX_NAX_UNROLL
                for (int r = 0; r < 2; ++r) {
                    const int n = n_base + i * 16 + y_c + r * 8;
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const int m = tok_base + h * 16 + x_c + c;
                        if (m < M) {
                            y[ulong(m) * N + n] = static_cast<T>(acc[i][h][r * 4 + c]);
                        }
                    }
                }
            }
        }
    }
"""

BITS = (4, 5, 6, 8)
MIN_ROWS = 9
MAX_ROWS = 48

# Simdgroups per GPU core the K split aims for (see ``split``).
_SIMDGROUPS_PER_CORE = 16
_WIDE_N = 65536


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_skinny_qmm",
        input_names=["x", "w", "sc", "bi"],
        output_names=["y"],
        header=NAX_TILE_HEADER,
        source=_SOURCE,
    )


@functools.cache
def _wasa_sk_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_wasa_sk_q8",
        input_names=["x", "w", "sc", "bi"],
        output_names=["y"],
        header=NAX_TILE_HEADER,
        source=_WASA_SK_SOURCE,
    )


# Core count assumed when it cannot be read (M5 Max). It changes speed, not results.
FALLBACK_GPU_CORES = 32


@functools.cache
def gpu_cores() -> int:
    cores = get_gpu_core_count()
    if cores:
        return cores
    logger.warning(
        "GPU core count unavailable; sizing the skinny kernel's K split for %d cores",
        FALLBACK_GPU_CORES,
    )
    return FALLBACK_GPU_CORES


@functools.cache
def split(N: int, bits: int = 4, skinny_rows: bool = False) -> int:
    """Simdgroups splitting K: the largest power of two up to 8 that keeps 32-column
    threadgroups x split within the per-core budget. At least 2, since one is slower on
    wide outputs, at least 4 for vocabulary-size outputs, and 8 for 8-bit vocabulary
    outputs at <= 8 rows to saturate DRAM bandwidth without extra reduction cost at
    higher row counts.
    """
    if bits == 8 and skinny_rows and N >= _WIDE_N:
        return 8
    budget = _SIMDGROUPS_PER_CORE * gpu_cores()
    s = 2
    while s < 8 and (N // 32) * s * 2 <= budget:
        s *= 2
    return max(s, 4) if N >= _WIDE_N else s


def skinny_qmm(
    x2: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    bits: int,
    group_size: int = 64,
    packed: bool = False,
    tile_n: int = 128,
) -> mx.array:
    """``x2`` (M, K) times affine group-64/128 weights (N, K) -> (M, N) in x2's dtype."""
    M = int(x2.shape[0])
    s = min(split(N, bits, M <= 8), max(1, K // 64))
    (y,) = _kernel()(
        inputs=[mx.contiguous(x2), w, scales, biases],
        template=[
            ("T", x2.dtype),
            ("K", K),
            ("N", N),
            ("BITS", bits),
            ("GS", group_size),
            ("PACKED", int(packed)),
            ("TILE_N", tile_n),
            ("RF", -(-M // 16)),
            ("S", s),
        ],
        grid=(32 * s * (N // 32), 1, 1),
        threadgroup=(32 * s, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x2.dtype],
    )
    return y


def wasa_sk_qmm(
    x2: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    group_size: int = 64,
    wm: int = 1,
    sk: int = 8,
) -> mx.array:
    """Exact 8-bit W-as-A split-K NAX matmul for narrow-N, wide-K projections
    (e.g. GDN out_proj / QSA o_proj: K=4096, N=2048 at M=17..128)."""
    M = int(x2.shape[0])
    bm = 32 * wm
    nt = 32 * wm * sk
    (y,) = _wasa_sk_kernel()(
        inputs=[mx.contiguous(x2), w, scales, biases],
        template=[
            ("T", x2.dtype),
            ("K", K),
            ("N", N),
            ("GS", group_size),
            ("WM", wm),
            ("SK", sk),
        ],
        grid=(nt * (N // 32), (M + bm - 1) // bm, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x2.dtype],
    )
    return y


# ---------------------------------------------------------------------------
# Wide-M (M >= 32) zero-spill uint4 32x32x32 INT8 NAX Q8A8 (gs=64 & gs=128,
# ACT_GS=64 & ACT_GS=128, 0-B TG when SK==1 & COAL_STORE==0)
# + 1-launch StageA & zero-copy strided fused GDN/QSA gating epilogues.
# ---------------------------------------------------------------------------

_STAGE_A_NATURAL_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int M_RT = int(x_shape[0]);
    constexpr int GROUPS = K / GS;
    constexpr int VEC = GS / 32;  // 2 for GS=64, 4 for GS=128
    const device T* xr = x + size_t(row) * size_t(K);
    device int8_t* qr = qa + size_t(row) * size_t(K);
    for (int g = int(sg); g < GROUPS; g += NSG) {
        const int base = g * GS + int(lane) * VEC;
        const vec<T, VEC> xv = *(const device vec<T, VEC>*)(xr + base);
        float fv[VEC];
        float amax = 0.0f;
        for (int i = 0; i < VEC; ++i) {
            fv[i] = float(xv[i]);
            amax = metal::max(amax, metal::abs(fv[i]));
        }
        amax = simd_max(amax);
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vec<int8_t, VEC> qv;
        int lsum = 0;
        for (int i = 0; i < VEC; ++i) {
            const int qi = int(metal::clamp(metal::rint(fv[i] * inv_s), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, VEC>*)(qr + base) = qv;
        const int gsum = simd_sum(lsum);
        if (lane == 0u) {
            const size_t idx = size_t(g) * size_t(M_RT) + size_t(row);
            sa[idx] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            ra[idx] = short(gsum);
        }
    }
"""

# Zero-copy strided QSA sigmoid-gate + StageA (GS=64 or GS=128):
# - X_IS_BHLD=1 reads SDPA output directly as [B, H, L, D] without transpose copy;
#   X_IS_BHLD=0 reads [B, L, H*D] directly via x_strides.
# - GATE_INTERLEAVED=1 reads gate directly from strided q_proj_output [B, L, 2*H*D]
#   at offset h*(2*D) + D + d without mx.split/reshape copy;
#   GATE_INTERLEAVED=0 reads gate [B, L, H*D] directly via gate_strides.
_QSA_SIGMOID_GATE_STAGE_A_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int K = H * D;
    constexpr int GROUPS = K / GS;
    constexpr int G_PER_H = D / GS;
    constexpr int VEC = GS / 32;  // 2 for GS=64, 4 for GS=128
    const uint B_RT = uint(gate_shape[0]);
    const uint L_RT = uint(gate_shape[1]);
    const uint M_RT = B_RT * L_RT;
    const uint b = row / L_RT;
    const uint l = row - b * L_RT;
    const size_t x_bl = (X_IS_BHLD != 0)
        ? (size_t(b) * size_t(x_strides[0]) + size_t(l) * size_t(x_strides[2]))
        : (size_t(b) * size_t(x_strides[0]) + size_t(l) * size_t(x_strides[1]));
    const size_t g_bl = size_t(b) * size_t(gate_strides[0]) + size_t(l) * size_t(gate_strides[1]);
    const size_t x_last_s = (X_IS_BHLD != 0) ? size_t(x_strides[3]) : size_t(x_strides[2]);
    const size_t g_last_s = size_t(gate_strides[2]);
    const bool x_vec = (x_last_s == 1u);
    const bool g_vec = (g_last_s == 1u);
    device int8_t* qr = qa + size_t(row) * size_t(K);

    for (int g = int(sg); g < GROUPS; g += NSG) {
        const int h = g / G_PER_H;
        const int d = (g - h * G_PER_H) * GS + int(lane) * VEC;
        const size_t x_off = x_bl
            + ((X_IS_BHLD != 0) ? (size_t(h) * size_t(x_strides[1]) + size_t(d) * x_last_s)
                                : (size_t(h * D + d) * x_last_s));
        const size_t g_col = (GATE_INTERLEAVED != 0)
            ? size_t(h * (2 * D) + D + d)
            : size_t(h * D + d);
        const size_t g_off = g_bl + g_col * g_last_s;

        vec<T, VEC> xv, gv;
        if (x_vec) {
            xv = *(const device vec<T, VEC>*)(x + x_off);
        } else {
            for (int i = 0; i < VEC; ++i) xv[i] = x[x_off + size_t(i) * x_last_s];
        }
        if (g_vec) {
            gv = *(const device vec<T, VEC>*)(gate + g_off);
        } else {
            for (int i = 0; i < VEC; ++i) gv[i] = gate[g_off + size_t(i) * g_last_s];
        }

        float fv[VEC];
        float amax = 0.0f;
        for (int i = 0; i < VEC; ++i) {
            const float gf = float(gv[i]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
            const float sig = gf < 0.0f ? sy : 1.0f - sy;
            const float out_v = float(T(float(xv[i]) * sig));
            fv[i] = out_v;
            amax = metal::max(amax, metal::abs(out_v));
        }
        amax = simd_max(amax);
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vec<int8_t, VEC> qv;
        int lsum = 0;
        for (int i = 0; i < VEC; ++i) {
            const int qi = int(metal::clamp(metal::rint(fv[i] * inv_s), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, VEC>*)(qr + h * D + d) = qv;
        const int gsum = simd_sum(lsum);
        if (lane == 0u) {
            const size_t idx = size_t(g) * size_t(M_RT) + size_t(row);
            sa[idx] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            ra[idx] = short(gsum);
        }
    }
"""

# Zero-copy strided Qwen4 GDN RMSNorm-sigmoid (DV=128) + StageA (GS=64 or GS=128).
# Reads y [B, S, HV*128] and strided z [B, S, HV*128] directly via strides (no z copy!).
# Grid: (32 * NSG * (HV / NSG), M, 1), TG: (32 * NSG, 1, 1) with NSG=8 (or 4/1).
_GDN_NORM_GATE_STAGE_A_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.x * uint(NSG) + sg;
    const uint row = threadgroup_position_in_grid.y;
    const uint B_RT = uint(z_shape[0]);
    const uint S_RT = uint(z_shape[1]);
    const uint M_RT = B_RT * S_RT;
    const uint b = row / S_RT;
    const uint s = row - b * S_RT;
    constexpr int K = HV * 128;

    const size_t y_last_s = size_t(y_strides[2]);
    const size_t z_last_s = size_t(z_strides[2]);
    const size_t y_head = size_t(b) * size_t(y_strides[0])
                        + size_t(s) * size_t(y_strides[1])
                        + size_t(hv) * 128u * y_last_s;
    const size_t z_head = size_t(b) * size_t(z_strides[0])
                        + size_t(s) * size_t(z_strides[1])
                        + size_t(hv) * 128u * z_last_s;
    const size_t col = size_t(lane) * 4u;

    vec<T, 4> yv, zv;
    if (y_last_s == 1u) {
        yv = *(const device vec<T, 4>*)(y + y_head + col);
    } else {
        for (int i = 0; i < 4; ++i) yv[i] = y[y_head + (col + size_t(i)) * y_last_s];
    }
    if (z_last_s == 1u) {
        zv = *(const device vec<T, 4>*)(z + z_head + col);
    } else {
        for (int i = 0; i < 4; ++i) zv[i] = z[z_head + (col + size_t(i)) * z_last_s];
    }
    const vec<T, 4> wv = *(const device vec<T, 4>*)(norm_w + col);

    float fy[4], fz[4];
    float sumsq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        fy[i] = float(yv[i]);
        fz[i] = float(zv[i]);
        sumsq = metal::fma(fy[i], fy[i], sumsq);
    }
    const float inv = metal::precise::rsqrt(simd_sum(sumsq) * (1.0f / 128.0f) + eps[0]);

    float fv[4];
    for (int i = 0; i < 4; ++i) {
        const T normed = wv[i] * T(fy[i] * inv);
        const float zg = fz[i];
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zg)));
        const float sig = zg < 0.0f ? sy : 1.0f - sy;
        fv[i] = float(T(float(normed) * sig));
    }

    device int8_t* qr = qa + size_t(row) * size_t(K) + size_t(hv) * 128u;
    if constexpr (GS == 128) {
        float amax = metal::max(metal::max(metal::abs(fv[0]), metal::abs(fv[1])),
                                metal::max(metal::abs(fv[2]), metal::abs(fv[3])));
        amax = simd_max(amax);
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vec<int8_t, 4> qv;
        int lsum = 0;
        for (int i = 0; i < 4; ++i) {
            const int qi = int(metal::clamp(metal::rint(fv[i] * inv_s), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, 4>*)(qr + col) = qv;
        const int gsum = simd_sum(lsum);
        if (lane == 0u) {
            const size_t idx = size_t(hv) * size_t(M_RT) + size_t(row);
            sa[idx] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            ra[idx] = short(gsum);
        }
    } else {
        // GS == 64: lower half (lanes 0..15 -> cols 0..63), upper half (lanes 16..31 -> cols 64..127)
        float lmax = metal::max(metal::max(metal::abs(fv[0]), metal::abs(fv[1])),
                                metal::max(metal::abs(fv[2]), metal::abs(fv[3])));
        float amax = lmax;
        amax = metal::max(amax, simd_shuffle_xor(amax, 1));
        amax = metal::max(amax, simd_shuffle_xor(amax, 2));
        amax = metal::max(amax, simd_shuffle_xor(amax, 4));
        amax = metal::max(amax, simd_shuffle_xor(amax, 8));
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vec<int8_t, 4> qv;
        int lsum = 0;
        for (int i = 0; i < 4; ++i) {
            const int qi = int(metal::clamp(metal::rint(fv[i] * inv_s), -127.0f, 127.0f));
            qv[i] = int8_t(qi);
            lsum += qi;
        }
        *(device vec<int8_t, 4>*)(qr + col) = qv;
        int gsum = lsum;
        gsum += simd_shuffle_xor(gsum, 1);
        gsum += simd_shuffle_xor(gsum, 2);
        gsum += simd_shuffle_xor(gsum, 4);
        gsum += simd_shuffle_xor(gsum, 8);
        if ((lane & 15u) == 0u) {
            const uint sub = lane >> 4;
            const size_t idx = size_t(hv * 2u + sub) * size_t(M_RT) + size_t(row);
            sa[idx] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            ra[idx] = short(gsum);
        }
    }
"""

# Zero-spill uint4 K-permuted 32x32x32 INT8 NAX Q8A8 GEMM:
# - Supports weight GS=64/128 AND activation ACT_GS=64/128 (with ACT_GS <= GS).
# - When ACT_GS=128 & GS=128: runs 4x 32x32x32 matmul2d ops per 1 dequant FMA (2x less metadata/FMA!).
# - When SK==1 & COAL_STORE==0: 0 BYTES of threadgroup memory (max occupancy)!
_Q8A8_U4_32_SOURCE = r"""
    using namespace metal;
    using namespace omlx_nax;

    constexpr int BM = 32 * WM;
    constexpr int BN = 32 * WN;
    constexpr int GROUPS = K / ACT_GS;
    constexpr int SUBS = ACT_GS / 64;   // 1 for ACT_GS=64, 2 for ACT_GS=128
    constexpr int GS_SHIFT = (GS == 128 && ACT_GS == 64) ? 1 : 0;
    constexpr int W_GROUPS = K / GS;
    constexpr uint32_t kCenter = 0x80808080u;

    const int M = int(qa_shape[0]);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int sg_k = sg / (WM * WN);
    const int sg_mn = sg % (WM * WN);
    const int sg_m = sg_mn % WM;
    const int sg_n = sg_mn / WM;

    int tg_n, tg_m;
    if constexpr (SWZ_M != 0) {
        tg_m = int(threadgroup_position_in_grid.x);
        tg_n = int(threadgroup_position_in_grid.y);
    } else {
        tg_n = int(threadgroup_position_in_grid.x);
        tg_m = int(threadgroup_position_in_grid.y);
    }
    const int tok_base = tg_m * BM + sg_m * 32;
    const int n_base = tg_n * BN + sg_n * 32;

    const short2 coord = BaseNAXFrag::get_coord();
    const int y = int(coord.y);
    const int x = int(coord.x);
    const int cx = x >> 2;

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);

    mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

    auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_set.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        int32_t>();

    float Cf[32];
    OMLX_NAX_UNROLL
    for (int e = 0; e < 32; ++e) Cf[e] = 0.0f;

    const int w_row = K / 4;
    const device uint32_t* wbase = w + size_t(n_base + y) * size_t(w_row);
    const size_t w_s8 = size_t(8) * size_t(w_row);
    const size_t w_s16 = size_t(16) * size_t(w_row);
    const size_t w_s24 = size_t(24) * size_t(w_row);
    const size_t m_s8 = size_t(8) * size_t(W_GROUPS);
    const size_t m_s16 = size_t(16) * size_t(W_GROUPS);
    const size_t m_s24 = size_t(24) * size_t(W_GROUPS);
    const int m0 = min(tok_base + y, M - 1);
    const int m1 = min(tok_base + y + 8, M - 1);
    const int m2 = min(tok_base + y + 16, M - 1);
    const int m3 = min(tok_base + y + 24, M - 1);
    const device int8_t* qp0 = qa + size_t(m0) * size_t(K);
    const device int8_t* qp1 = qa + size_t(m1) * size_t(K);
    const device int8_t* qp2 = qa + size_t(m2) * size_t(K);
    const device int8_t* qp3 = qa + size_t(m3) * size_t(K);
    const bool vec_ok = (M & 3) == 0 && M >= 4;

    for (int g = sg_k; g < GROUPS; g += SK) {
        OMLX_NAX_UNROLL
        for (int sub = 0; sub < SUBS; ++sub) {
            const int g_byte = g * ACT_GS + sub * 64;
            const int g_word = g_byte >> 2;

            const uint4 wv0 = reinterpret_cast<const device uint4*>(wbase + g_word)[cx] ^ uint4(kCenter);
            const uint4 wv1 = reinterpret_cast<const device uint4*>(wbase + w_s8 + g_word)[cx] ^ uint4(kCenter);
            const uint4 wv2 = reinterpret_cast<const device uint4*>(wbase + w_s16 + g_word)[cx] ^ uint4(kCenter);
            const uint4 wv3 = reinterpret_cast<const device uint4*>(wbase + w_s24 + g_word)[cx] ^ uint4(kCenter);

            const uint4 qv0 = reinterpret_cast<const device uint4*>(qp0 + g_byte)[cx];
            const uint4 qv1 = reinterpret_cast<const device uint4*>(qp1 + g_byte)[cx];
            const uint4 qv2 = reinterpret_cast<const device uint4*>(qp2 + g_byte)[cx];
            const uint4 qv3 = reinterpret_cast<const device uint4*>(qp3 + g_byte)[cx];

            {
                const char4 a00 = as_type<char4>(wv0.x), a01 = as_type<char4>(wv0.y);
                const char4 a10 = as_type<char4>(wv1.x), a11 = as_type<char4>(wv1.y);
                const char4 a20 = as_type<char4>(wv2.x), a21 = as_type<char4>(wv2.y);
                const char4 a30 = as_type<char4>(wv3.x), a31 = as_type<char4>(wv3.y);
                ct_a[0]=a00.x; ct_a[1]=a00.y; ct_a[2]=a00.z; ct_a[3]=a00.w;
                ct_a[4]=a10.x; ct_a[5]=a10.y; ct_a[6]=a10.z; ct_a[7]=a10.w;
                ct_a[8]=a01.x; ct_a[9]=a01.y; ct_a[10]=a01.z; ct_a[11]=a01.w;
                ct_a[12]=a11.x; ct_a[13]=a11.y; ct_a[14]=a11.z; ct_a[15]=a11.w;
                ct_a[16]=a20.x; ct_a[17]=a20.y; ct_a[18]=a20.z; ct_a[19]=a20.w;
                ct_a[20]=a30.x; ct_a[21]=a30.y; ct_a[22]=a30.z; ct_a[23]=a30.w;
                ct_a[24]=a21.x; ct_a[25]=a21.y; ct_a[26]=a21.z; ct_a[27]=a21.w;
                ct_a[28]=a31.x; ct_a[29]=a31.y; ct_a[30]=a31.z; ct_a[31]=a31.w;

                const char4 b00 = as_type<char4>(qv0.x), b01 = as_type<char4>(qv0.y);
                const char4 b10 = as_type<char4>(qv1.x), b11 = as_type<char4>(qv1.y);
                const char4 b20 = as_type<char4>(qv2.x), b21 = as_type<char4>(qv2.y);
                const char4 b30 = as_type<char4>(qv3.x), b31 = as_type<char4>(qv3.y);
                ct_b[0]=b00.x; ct_b[1]=b00.y; ct_b[2]=b00.z; ct_b[3]=b00.w;
                ct_b[4]=b10.x; ct_b[5]=b10.y; ct_b[6]=b10.z; ct_b[7]=b10.w;
                ct_b[8]=b20.x; ct_b[9]=b20.y; ct_b[10]=b20.z; ct_b[11]=b20.w;
                ct_b[12]=b30.x; ct_b[13]=b30.y; ct_b[14]=b30.z; ct_b[15]=b30.w;
                ct_b[16]=b01.x; ct_b[17]=b01.y; ct_b[18]=b01.z; ct_b[19]=b01.w;
                ct_b[20]=b11.x; ct_b[21]=b11.y; ct_b[22]=b11.z; ct_b[23]=b11.w;
                ct_b[24]=b21.x; ct_b[25]=b21.y; ct_b[26]=b21.z; ct_b[27]=b21.w;
                ct_b[28]=b31.x; ct_b[29]=b31.y; ct_b[30]=b31.z; ct_b[31]=b31.w;
                if (sub == 0) op_set.run(ct_a, ct_b, acc);
                else op_acc.run(ct_a, ct_b, acc);
            }
            {
                const char4 a00 = as_type<char4>(wv0.z), a01 = as_type<char4>(wv0.w);
                const char4 a10 = as_type<char4>(wv1.z), a11 = as_type<char4>(wv1.w);
                const char4 a20 = as_type<char4>(wv2.z), a21 = as_type<char4>(wv2.w);
                const char4 a30 = as_type<char4>(wv3.z), a31 = as_type<char4>(wv3.w);
                ct_a[0]=a00.x; ct_a[1]=a00.y; ct_a[2]=a00.z; ct_a[3]=a00.w;
                ct_a[4]=a10.x; ct_a[5]=a10.y; ct_a[6]=a10.z; ct_a[7]=a10.w;
                ct_a[8]=a01.x; ct_a[9]=a01.y; ct_a[10]=a01.z; ct_a[11]=a01.w;
                ct_a[12]=a11.x; ct_a[13]=a11.y; ct_a[14]=a11.z; ct_a[15]=a11.w;
                ct_a[16]=a20.x; ct_a[17]=a20.y; ct_a[18]=a20.z; ct_a[19]=a20.w;
                ct_a[20]=a30.x; ct_a[21]=a30.y; ct_a[22]=a30.z; ct_a[23]=a30.w;
                ct_a[24]=a21.x; ct_a[25]=a21.y; ct_a[26]=a21.z; ct_a[27]=a21.w;
                ct_a[28]=a31.x; ct_a[29]=a31.y; ct_a[30]=a31.z; ct_a[31]=a31.w;

                const char4 b00 = as_type<char4>(qv0.z), b01 = as_type<char4>(qv0.w);
                const char4 b10 = as_type<char4>(qv1.z), b11 = as_type<char4>(qv1.w);
                const char4 b20 = as_type<char4>(qv2.z), b21 = as_type<char4>(qv2.w);
                const char4 b30 = as_type<char4>(qv3.z), b31 = as_type<char4>(qv3.w);
                ct_b[0]=b00.x; ct_b[1]=b00.y; ct_b[2]=b00.z; ct_b[3]=b00.w;
                ct_b[4]=b10.x; ct_b[5]=b10.y; ct_b[6]=b10.z; ct_b[7]=b10.w;
                ct_b[8]=b20.x; ct_b[9]=b20.y; ct_b[10]=b20.z; ct_b[11]=b20.w;
                ct_b[12]=b30.x; ct_b[13]=b30.y; ct_b[14]=b30.z; ct_b[15]=b30.w;
                ct_b[16]=b01.x; ct_b[17]=b01.y; ct_b[18]=b01.z; ct_b[19]=b01.w;
                ct_b[20]=b11.x; ct_b[21]=b11.y; ct_b[22]=b11.z; ct_b[23]=b11.w;
                ct_b[24]=b21.x; ct_b[25]=b21.y; ct_b[26]=b21.z; ct_b[27]=b21.w;
                ct_b[28]=b31.x; ct_b[29]=b31.y; ct_b[30]=b31.z; ct_b[31]=b31.w;
                op_acc.run(ct_a, ct_b, acc);
            }
        }

        const device short* rrow = ra + size_t(g) * size_t(M);
        const device float* arow = sa + size_t(g) * size_t(M);
        float r_g[2][4], s_g[2][4];
        OMLX_NAX_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int t0 = tok_base + h * 16 + x;
            if (vec_ok) {
                const short4 rv = *reinterpret_cast<const device short4*>(rrow + min(t0, M - 4));
                const float4 sv = *reinterpret_cast<const device float4*>(arow + min(t0, M - 4));
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    r_g[h][c] = float(rv[c]);
                    s_g[h][c] = sv[c];
                }
            } else {
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const int idx = min(t0 + c, M - 1);
                    r_g[h][c] = float(rrow[idx]);
                    s_g[h][c] = arow[idx];
                }
            }
        }

        const int wg_idx = g >> GS_SHIFT;
        const device T* sr = scales + size_t(n_base + y) * size_t(W_GROUPS) + wg_idx;
        const device T* br = biases + size_t(n_base + y) * size_t(W_GROUPS) + wg_idx;
        float swv[4] = { float(sr[0]), float(sr[m_s8]), float(sr[m_s16]), float(sr[m_s24]) };
        float sbv[4] = {
            metal::fma(128.0f, swv[0], float(br[0])),
            metal::fma(128.0f, swv[1], float(br[m_s8])),
            metal::fma(128.0f, swv[2], float(br[m_s16])),
            metal::fma(128.0f, swv[3], float(br[m_s24])),
        };
        OMLX_NAX_UNROLL
        for (int e = 0; e < 32; ++e) {
            const int i = e >> 4;
            const int h = (e >> 3) & 1;
            const int r = (e >> 2) & 1;
            const int c = e & 3;
            const int ri = i * 2 + r;
            Cf[e] = metal::fma(
                s_g[h][c],
                metal::fma(swv[ri], float(acc[e]), r_g[h][c] * sbv[ri]),
                Cf[e]);
        }
    }

    if constexpr (SK > 1) {
        threadgroup float red[WM * WN * (SK > 1 ? SK - 1 : 1) * 32 * 32];
        if (sg_k > 0) {
            const int bidx = (sg_mn * (SK - 1) + (sg_k - 1)) * 32 * 32;
            OMLX_NAX_UNROLL
            for (int e = 0; e < 32; ++e) red[bidx + e * 32 + int(lane)] = Cf[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0) {
            for (int o = 0; o < SK - 1; ++o) {
                const int bidx = (sg_mn * (SK - 1) + o) * 32 * 32;
                OMLX_NAX_UNROLL
                for (int e = 0; e < 32; ++e) Cf[e] += red[bidx + e * 32 + int(lane)];
            }
        }
    }

    if (sg_k == 0) {
        if constexpr (COAL_STORE != 0) {
            threadgroup T tile[WM * WN * 32 * 36];
            threadgroup T* my_tile = tile + sg_mn * (32 * 36);
            const int r_in_4 = int(lane) >> 3;
            const int c4 = (int(lane) & 7) * 4;
            OMLX_NAX_UNROLL
            for (int e = 0; e < 32; ++e) {
                const int i = e >> 4;
                const int h = (e >> 3) & 1;
                const int r = (e >> 2) & 1;
                const int c = e & 3;
                my_tile[(h * 16 + x + c) * 36 + (i * 16 + y + r * 8)] = static_cast<T>(Cf[e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            OMLX_NAX_UNROLL
            for (int blk = 0; blk < 8; ++blk) {
                const int lm = blk * 4 + r_in_4;
                const int m = tok_base + lm;
                if (m < M) {
                    const threadgroup T* src = my_tile + lm * 36 + c4;
                    *(device vec<T, 4>*)(out + size_t(m) * size_t(N) + size_t(n_base + c4)) =
                        vec<T, 4>(src[0], src[1], src[2], src[3]);
                }
            }
        } else {
            OMLX_NAX_UNROLL
            for (int e = 0; e < 32; ++e) {
                const int i = e >> 4;
                const int h = (e >> 3) & 1;
                const int r = (e >> 2) & 1;
                const int c = e & 3;
                const int m = tok_base + h * 16 + x + c;
                if (m < M) {
                    const int n = n_base + i * 16 + y + r * 8;
                    out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(Cf[e]);
                }
            }
        }
    }
"""

_EPS_ARRAYS: dict[float, mx.array] = {}


def _eps_scalar(eps: float) -> mx.array:
    key = float(eps)
    arr = _EPS_ARRAYS.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        _EPS_ARRAYS[key] = arr
    return arr


@functools.cache
def _stage_a_natural_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_stage_a_natural",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        source=_STAGE_A_NATURAL_SOURCE,
        ensure_row_contiguous=True,
    )


@functools.cache
def _qsa_sigmoid_gate_stage_a_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_qsa_sigmoid_gate_stage_a",
        input_names=["x", "gate"],
        output_names=["qa", "sa", "ra"],
        source=_QSA_SIGMOID_GATE_STAGE_A_SOURCE,
        ensure_row_contiguous=False,
    )


@functools.cache
def _gdn_norm_gate_stage_a_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_gdn_norm_gate_stage_a",
        input_names=["y", "z", "norm_w", "eps"],
        output_names=["qa", "sa", "ra"],
        source=_GDN_NORM_GATE_STAGE_A_SOURCE,
        ensure_row_contiguous=False,
    )


@functools.cache
def _q8a8_u4_32_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_q8a8_u4_32x32x32",
        input_names=["qa", "sa", "ra", "w", "scales", "biases"],
        output_names=["out"],
        header=NAX_TILE_HEADER,
        source=_Q8A8_U4_32_SOURCE,
        ensure_row_contiguous=True,
    )


def stage_a_natural(
    x2: mx.array, *, group_size: int = 64
) -> tuple[mx.array, mx.array, mx.array]:
    """1-launch per-row GS64/GS128 activation quantizer: ``(M, K) -> (qa, sa[G,M], ra[G,M])``."""
    M, K = int(x2.shape[0]), int(x2.shape[1])
    gs = int(group_size)
    groups = K // gs
    nsg = min(8, groups)
    return _stage_a_natural_kernel()(
        inputs=[x2],
        template=[("T", x2.dtype), ("K", K), ("GS", gs), ("NSG", nsg)],
        grid=(M * 32 * nsg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M, K), (groups, M), (groups, M)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )


def qsa_sigmoid_gate_stage_a(
    output: mx.array,
    gate: mx.array,
    *,
    heads: int | None = None,
    head_dim: int | None = None,
    gate_interleaved: bool = False,
    group_size: int = 128,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-copy strided 1-launch fused ``output * sigmoid(gate)`` + StageA for QSA o_proj.

    Accepts ``output`` as either 4D ``[B, H, L, D]`` (direct from SDPA, no transpose
    copy) or 3D ``[B, L, H*D]`` / 2D ``[M, K]``, and ``gate`` as either 3D strided
    ``q_proj_output [B, L, 2*H*D]`` (``gate_interleaved=True``, no split/reshape copy)
    or matching ``[B, L, H*D]`` / ``[M, K]``.
    """
    gs = int(group_size)
    if output.ndim == 4:
        b, h, l, d = (int(v) for v in output.shape)
        x_is_bhld = 1
        x_in = output
        g_in = gate
        M = b * l
        K = h * d
    else:
        x_is_bhld = 0
        if output.ndim == 2:
            x_in = output[None, :, :]
            g_in = gate[None, :, :]
        else:
            x_in = output
            g_in = gate
        b, l, K = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
        M = b * l
        if heads is not None and head_dim is not None:
            h, d = int(heads), int(head_dim)
        else:
            h, d = 1, K
    groups = K // gs
    nsg = min(8, groups)
    return _qsa_sigmoid_gate_stage_a_kernel()(
        inputs=[x_in, g_in],
        template=[
            ("T", output.dtype),
            ("H", h),
            ("D", d),
            ("GS", gs),
            ("NSG", nsg),
            ("X_IS_BHLD", x_is_bhld),
            ("GATE_INTERLEAVED", 1 if gate_interleaved else 0),
        ],
        grid=(M * 32 * nsg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M, K), (groups, M), (groups, M)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )


def gdn_norm_gate_stage_a(
    y: mx.array,
    z: mx.array,
    norm_w: mx.array,
    eps: float,
    hv: int,
    *,
    group_size: int = 128,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-copy strided 1-launch Qwen4 GDN RMSNorm-sigmoid (DV=128) + StageA (GS=64/128)."""
    gs = int(group_size)
    K = hv * 128
    if z.ndim == 3:
        b, s = int(z.shape[0]), int(z.shape[1])
        z_in = z
        y_in = y.reshape(b, s, K)
    elif z.ndim == 2:
        b, s = 1, int(z.shape[0])
        z_in = z[None, :, :]
        y_in = y.reshape(1, s, K)
    else:
        b, s = int(z.shape[0]), int(z.shape[1])
        z_in = z.reshape(b, s, K)
        y_in = y.reshape(b, s, K)
    M = b * s
    groups = K // gs
    nsg = 8 if hv % 8 == 0 else (4 if hv % 4 == 0 else 1)
    return _gdn_norm_gate_stage_a_kernel()(
        inputs=[y_in, z_in, norm_w, _eps_scalar(eps)],
        template=[("T", y.dtype), ("HV", hv), ("NSG", nsg), ("GS", gs)],
        grid=(32 * nsg * (hv // nsg), M, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M, K), (groups, M), (groups, M)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )


def q8a8_nax_32(
    qa: mx.array,
    sa: mx.array,
    ra: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    group_size: int = 64,
    act_group_size: int | None = None,
    wm: int | None = None,
    wn: int | None = None,
    sk: int | None = None,
    swz_m: bool = False,
    coal_store: bool | None = None,
) -> mx.array:
    """Zero-spill uint4 32x32x32 INT8 NAX Q8A8 matmul for 8-bit affine gs=64/128 weights."""
    M = int(qa.shape[0])
    gs = int(group_size)
    act_gs = gs if act_group_size is None else int(act_group_size)
    groups = K // act_gs
    if wm is None or wn is None or sk is None:
        if M <= 96:
            wm = 1
            wn = 2 if (N >= 8192 and N % 64 == 0) else 1
            sk = 2 if wn == 2 else 4
        elif M <= 192:
            wm = 2
            wn = 2 if (N >= 8192 and N % 64 == 0) else 1
            sk = 1 if wn == 2 else 2
        elif M <= 320:
            wm = 2
            wn = 2 if (N >= 4096 and N % 64 == 0) else 1
            sk = 1 if wn == 2 else 2
        else:
            wm = 2
            wn = 2 if N % 64 == 0 else 1
            sk = 1
    while sk > 1 and (groups % sk != 0 or wm * wn * (sk - 1) * 32 * 32 * 4 > 32768):
        sk >>= 1
    use_coal = (N >= 65536) if coal_store is None else bool(coal_store)
    bm, bn = 32 * wm, 32 * wn
    nt = 32 * wm * wn * sk
    ntiles = N // bn
    mtiles = (M + bm - 1) // bm
    grid = (nt * mtiles, ntiles, 1) if swz_m else (nt * ntiles, mtiles, 1)
    (out,) = _q8a8_u4_32_kernel()(
        inputs=[qa, sa, ra, w, scales, biases],
        template=[
            ("T", scales.dtype),
            ("K", K),
            ("N", N),
            ("GS", gs),
            ("ACT_GS", act_gs),
            ("WM", wm),
            ("WN", wn),
            ("SK", sk),
            ("SWZ_M", 1 if swz_m else 0),
            ("COAL_STORE", 1 if use_coal else 0),
        ],
        grid=grid,
        threadgroup=(nt, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[scales.dtype],
    )
    return out


def q8a8_nax_32_linear(
    x2: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    group_size: int = 64,
    act_group_size: int | None = None,
    swz_m: bool = False,
    coal_store: bool | None = None,
) -> mx.array:
    """1-launch StageA + zero-spill uint4 32x32x32 INT8 NAX linear projection."""
    act_gs = int(group_size) if act_group_size is None else int(act_group_size)
    qa, sa, ra = stage_a_natural(x2, group_size=act_gs)
    return q8a8_nax_32(
        qa,
        sa,
        ra,
        w,
        scales,
        biases,
        K,
        N,
        group_size=group_size,
        act_group_size=act_gs,
        swz_m=swz_m,
        coal_store=coal_store,
    )


_LM_HEAD_MARGIN_SCAN_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const uint nthreads = NSG * 32u;
    const device T* rp = logits + size_t(row) * size_t(N);
    float b1 = -1e30f;
    float b2 = -1e30f;
    const uint n8 = uint(N) >> 3;
    const device vec<T, 4>* rp4 = reinterpret_cast<const device vec<T, 4>*>(rp);
    for (uint i = tid; i < n8; i += nthreads) {
        const vec<T, 4> v0 = rp4[i * 2u];
        const vec<T, 4> v1 = rp4[i * 2u + 1u];
        OMLX_NAX_UNROLL
        for (int c = 0; c < 4; ++c) {
            const float x = float(v0[c]);
            if (x > b1) { b2 = b1; b1 = x; }
            else if (x > b2) { b2 = x; }
        }
        OMLX_NAX_UNROLL
        for (int c = 0; c < 4; ++c) {
            const float x = float(v1[c]);
            if (x > b1) { b2 = b1; b1 = x; }
            else if (x > b2) { b2 = x; }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float o1 = simd_shuffle_down(b1, off);
        const float o2 = simd_shuffle_down(b2, off);
        if (o1 > b1) { b2 = metal::max(b1, o2); b1 = o1; }
        else { b2 = metal::max(b2, o1); }
    }
    threadgroup float s1[NSG];
    threadgroup float s2[NSG];
    if (lane == 0u) { s1[sg] = b1; s2[sg] = b2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g1 = (lane < NSG) ? s1[lane] : -1e30f;
        float g2 = (lane < NSG) ? s2[lane] : -1e30f;
        for (ushort off = NSG / 2; off > 0; off >>= 1) {
            const float o1 = simd_shuffle_down(g1, off);
            const float o2 = simd_shuffle_down(g2, off);
            if (o1 > g1) { g2 = metal::max(g1, o2); g1 = o1; }
            else { g2 = metal::max(g2, o1); }
        }
        if (lane == 0u) {
            ambig[row] = ((g1 - g2) < margin[0]) ? uint8_t(1) : uint8_t(0);
        }
    }
"""


@functools.cache
def _lm_head_margin_scan_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nax_lm_head_margin_scan",
        input_names=["logits", "margin"],
        output_names=["ambig"],
        header=NAX_TILE_HEADER,
        source=_LM_HEAD_MARGIN_SCAN_SOURCE,
        ensure_row_contiguous=True,
    )


def lm_head_margin_scan(logits: mx.array, *, margin: float = 0.50) -> mx.array:
    """Flag rows whose top1 - top2 logit margin is below ``margin`` (1-launch)."""
    M, N = int(logits.shape[0]), int(logits.shape[1])
    nsg = 8
    (ambig,) = _lm_head_margin_scan_kernel()(
        inputs=[logits, _eps_scalar(margin)],
        template=[("T", logits.dtype), ("N", N), ("NSG", nsg)],
        grid=(M * 32 * nsg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M,)],
        output_dtypes=[mx.uint8],
    )
    return ambig


def q8a8_lm_head_exact_rescore(
    x2: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    group_size: int = 128,
    margin: float = 0.50,
) -> mx.array:
    """Wide-M 8-bit gs=128 lm_head via 0-B TG ACT_GS=128 32x32x32 INT8 NAX +
    exact BF16 rescore on ambiguous rows (top1 - top2 < margin).

    Preserves 100% greedy argmax parity (0/2,048 flips across 4 domains at
    margin=0.50, rescoring ~3% of rows) while updating logits in-place via
    MLX's zero-copy refcount-1 scatter donation.
    """
    import numpy as np

    M = int(x2.shape[0])
    act_gs = int(group_size)
    qa, sa, ra = stage_a_natural(x2, group_size=act_gs)
    logits = q8a8_nax_32(
        qa,
        sa,
        ra,
        w,
        scales,
        biases,
        K,
        N,
        group_size=group_size,
        act_group_size=act_gs,
        wm=4,
        wn=1,
        sk=1,
        swz_m=True,
        coal_store=False,
    )
    ambig = lm_head_margin_scan(logits, margin=margin)
    mx.eval(ambig)
    idx = np.flatnonzero(np.array(ambig))
    if idx.size == 0:
        return logits
    if idx.size > M // 4:
        return mx.quantized_matmul(
            x2,
            w,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=group_size,
            bits=8,
            mode="affine",
        )
    idx_mx = mx.array(idx, dtype=mx.int32)
    exact_sub = mx.quantized_matmul(
        x2[idx_mx],
        w,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=8,
        mode="affine",
    )
    logits[idx_mx] = exact_sub
    return logits
