# SPDX-License-Identifier: Apache-2.0
"""Split-K direct-register NAX fused MoE for 8-bit affine Qwen3.5/Qwen4 models.

For 10..512 non-row-exact tokens (MTP/DFlash/ContextCopy verify windows and
medium prefill chunks) on M5+ GPUs, both existing paths leave 30-45% of DRAM
bandwidth on the table on 8-bit affine experts:

- ``routed_verify_window`` (M <= 16) spawns M independent 1-row matvecs,
  re-reading shared experts M times and repeated routed experts once per token
  (up to 1.95x duplicate DRAM weight traffic at M = 16).
- ``m5_gather_qmm_nax`` (M >= 32) stages 64x64 dequantized weight tiles into
  18 KB double-buffered threadgroup memory with 2 barriers per K step and
  BM = 64 tiles, stalling at ~55-60% STREAM when 55-74% of active experts
  receive <= 4 rows.

This module replaces the full MoE block after the router linear with 4-5
launches (down from ~25):

1. Fused ``softmax_topk_group`` (M <= 32, 1 threadgroup) or
   ``softmax_topk_rows_any`` + ``group_experts`` (M > 32): reproduces MLX's
   precise softmax + top-k tie-breaking and packs active experts into
   <= 16-row tiles (``uint4(expert, pair_start, count, 0)``) and ``pair_list``
   with zero host syncs and no ``argsort`` / ``tile_scan``.
2. ``sk_gate_up``: Split-K (S = 4 or 8 simdgroups) direct-register 128-bit
   ``uint4`` A16 NAX ``16x32x16`` matmul with paired Gate+Up SwiGLU epilogue,
   folding ``shared_expert`` (gate+up+SwiGLU) and ``shared_expert_gate``.
   All S simdgroups read contiguous ``S * 64``-byte DRAM slices along K in
   lockstep with zero threadgroup weight staging and a binary-tree reduction
   using only ``(S / 2) * 16 * 32`` floats of threadgroup memory.
3. ``sk_down``: same Split-K direct-register ``uint4`` A16 NAX kernel for
   routed ``down_proj`` and folded ``shared_expert.down_proj``.
4. ``combine_v4``: vectorized ``vec<T, 4>`` score-weighted routed reduction
   plus ``sigmoid(shared_gate) * shared_down``.

Stacked expert weights are bound via offset-0 one-expert views (``_expert_view``)
while pinning the backing arrays in the cached per-module plan, avoiding MLX's
50 MB command-buffer size-cap commits.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.custom_kernels.nax import is_nax_available

from . import m5_gather_qmm_nax as _nax
from .module_cache import cached_per_module
from .qwen35_moe_router import TOPK_HEADER

logger = logging.getLogger(__name__)

# Row count window where Split-K BM=16 NAX strictly beats both per-row verify
# windows (M <= 5 stays row-exact bit-identical; M = 6..9 keeps routed_window)
# and BM=64-128 prefill NAX (M > 512).
MIN_ROWS = 10
MAX_ROWS = 512
_TOP_KS = (8, 10)
_GROUP_SIZES = (64, 128)
_MAX_EXPERTS = 512
_BM = 16

_DISABLED = False
_PROVEN = False


# ---------------------------------------------------------------------------
# Metal kernel sources
# ---------------------------------------------------------------------------

# General softmax + top-k helper that writes indices into threadgroup memory
# and scores into device memory for both bfloat16_t (packed key fast path)
# and half / float (generic select path).
_TOPK_GROUP_HEADER = (
    "using namespace metal;\n"
    + TOPK_HEADER
    + r"""
template <typename T, int NE, int TOPK>
struct omlx_sk_topk_helper {
  static METAL_FUNC void run(
      const device T* logits,
      uint lane,
      threadgroup uint* tg_exps,
      device T* scores,
      threadgroup atomic_uint* counts) {
    float vals[NE / 32];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[NE / 32];
    for (uint k = 0; k < uint(NE / 32); ++k) {
      taken[k] = false;
    }
    float sel_p[TOPK];
    uint sel_i[TOPK];
    for (int j = 0; j < TOPK; ++j) {
      omlx_router_topk<T, NE>::select(vals, taken, lane, sel_p[j], sel_i[j]);
    }
    if (lane == 0u) {
      float total = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        total += sel_p[j];
      }
      const float inv = 1.0f / total;
      for (int j = 0; j < TOPK; ++j) {
        const uint e = sel_i[j];
        scores[j] = static_cast<T>(sel_p[j] * inv);
        tg_exps[j] = e;
        if (e < uint(NE)) {
          atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
      }
    }
  }
};

template <int NE, int TOPK>
struct omlx_sk_topk_helper<bfloat16_t, NE, TOPK> {
  static METAL_FUNC void run(
      const device bfloat16_t* logits,
      uint lane,
      threadgroup uint* tg_exps,
      device bfloat16_t* scores,
      threadgroup atomic_uint* counts) {
    uint key[NE / 32];
    omlx_router_topk<bfloat16_t, NE>::keys(logits, lane, key);
    uint head[3];
    omlx_router_topk<bfloat16_t, NE>::top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[TOPK];
    uint sel_i[TOPK];
    for (int j = 0; j < TOPK; ++j) {
      const uint sel = omlx_router_topk<bfloat16_t, NE>::step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    if (lane == 0u) {
      float total = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        total += sel_p[j];
      }
      const float inv = 1.0f / total;
      for (int j = 0; j < TOPK; ++j) {
        const uint e = sel_i[j];
        scores[j] = static_cast<bfloat16_t>(sel_p[j] * inv);
        tg_exps[j] = e;
        if (e < uint(NE)) {
          atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
      }
    }
  }
};
"""
)

# Fused single-TG softmax + top-k + expert grouping for M <= 32, NE <= 512.
# M, MAX_TILES are runtime values from logits_shape[0] so the shader compiles
# once for all M <= 32 (zero live JIT storms on arbitrary ContextCopy widths).
_TOPK_GROUP_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NE_U = uint(NE);
    constexpr uint E_SG = NE_U / 32u;
    const uint M_U = uint(logits_shape[0]);
    const uint n_pairs = M_U * uint(TOPK);
    const uint max_tiles = min(NE_U, n_pairs) + (n_pairs / uint(RMAX));

    threadgroup atomic_uint counts[NE];
    threadgroup uint sel_exps[32 * TOPK];
    threadgroup uint simd_tot[16];
    threadgroup uint simd_tiles[16];

    if (tid < NE_U) {
      atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = sg; row < M_U; row += uint(N_SG)) {
      omlx_sk_topk_helper<T, NE, TOPK>::run(
          logits + row * NE_U,
          lane,
          sel_exps + row * uint(TOPK),
          scores + row * uint(TOPK),
          counts);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < NE_U) {
      const uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
      const uint nt = (cnt + uint(RMAX) - 1u) / uint(RMAX);
      const uint tot_p = simd_sum(cnt);
      const uint tot_t = simd_sum(nt);
      if (lane == 0u) {
        simd_tot[sg] = tot_p;
        simd_tiles[sg] = tot_t;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < NE_U) {
      const uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
      const uint nt = (cnt + uint(RMAX) - 1u) / uint(RMAX);
      const uint loc_p = simd_prefix_exclusive_sum(cnt);
      const uint loc_t = simd_prefix_exclusive_sum(nt);
      uint pref_p = 0u;
      uint pref_t = 0u;
      uint all_t = 0u;
      for (uint s = 0u; s < E_SG; ++s) {
        if (s < sg) {
          pref_p += simd_tot[s];
          pref_t += simd_tiles[s];
        }
        all_t += simd_tiles[s];
      }
      const uint p_start = pref_p + loc_p;
      const uint t_start = pref_t + loc_t;
      atomic_store_explicit(&counts[tid], p_start, memory_order_relaxed);
      for (uint j = 0u; j < nt; ++j) {
        const uint off = t_start + j;
        if (off < max_tiles) {
          const uint c = min(uint(RMAX), cnt - j * uint(RMAX));
          *((device uint4*)tiles + off) = uint4(tid, p_start + j * uint(RMAX), c, 0u);
        }
      }
      if (tid == 0u) {
        tile_count[0] = min(all_t, max_tiles);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg_sz = uint(N_SG * 32);
    for (uint p = tid; p < n_pairs; p += tg_sz) {
      const uint e = sel_exps[p];
      if (e < NE_U) {
        const uint pos = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        pair_list[pos] = p;
      }
    }
"""

# Any-M softmax + top-k kernel (one simdgroup per row, grid=(32, M, 1)).
_SOFTMAX_TOPK_ANY_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    omlx_router_topk<T, NE>::template write<TOPK>(
        logits + row * uint(NE),
        lane,
        indices + row * uint(TOPK),
        scores + row * uint(TOPK));
"""

# Single-TG expert grouping kernel for M > 32 (grid=(NE, 1, 1), tg=(NE, 1, 1)).
# N_PAIRS and MAX_TILES are runtime values from rhs_shape[0] -> compiles once.
_GROUP_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NE_U = uint(NE);
    constexpr uint E_SG = NE_U / 32u;
    const uint n_pairs = uint(rhs_shape[0]);
    const uint max_tiles = min(NE_U, n_pairs) + (n_pairs / uint(RMAX));

    threadgroup atomic_uint counts[NE];
    threadgroup uint simd_tot[16];
    threadgroup uint simd_tiles[16];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < n_pairs; p += NE_U) {
      const uint e = rhs[p];
      if (e < NE_U) {
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint nt = (cnt + uint(RMAX) - 1u) / uint(RMAX);
    const uint loc_p = simd_prefix_exclusive_sum(cnt);
    const uint tot_p = simd_sum(cnt);
    const uint loc_t = simd_prefix_exclusive_sum(nt);
    const uint tot_t = simd_sum(nt);
    if (lane == 0u) {
      simd_tot[sg] = tot_p;
      simd_tiles[sg] = tot_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pref_p = 0u;
    uint pref_t = 0u;
    uint all_t = 0u;
    for (uint s = 0u; s < E_SG; ++s) {
      if (s < sg) {
        pref_p += simd_tot[s];
        pref_t += simd_tiles[s];
      }
      all_t += simd_tiles[s];
    }
    const uint p_start = pref_p + loc_p;
    const uint t_start = pref_t + loc_t;
    atomic_store_explicit(&counts[tid], p_start, memory_order_relaxed);

    for (uint j = 0u; j < nt; ++j) {
      const uint off = t_start + j;
      if (off < max_tiles) {
        const uint c = min(uint(RMAX), cnt - j * uint(RMAX));
        *((device uint4*)tiles + off) = uint4(tid, p_start + j * uint(RMAX), c, 0u);
      }
    }
    if (tid == 0u) {
      tile_count[0] = min(all_t, max_tiles);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < n_pairs; p += NE_U) {
      const uint e = rhs[p];
      if (e < NE_U) {
        const uint pos = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        pair_list[pos] = p;
      }
    }
"""

_SK_TILE_HEADER_BODY = r"""
using namespace metal;
using namespace mlx::steel;

template <typename T>
inline T omlx_sk_swiglu(float gf, float uf) {
  const T g = static_cast<T>(gf);
  const T u = static_cast<T>(uf);
  return Multiply()(Multiply()(g, Sigmoid()(g)), u);
}

// Split-K direct-register 128-bit uint4 A16 NAX 16x32x16 tile for 8-bit affine
// weights (GS in {64, 128}). S simdgroups (S in {2, 4, 8}) stride K by S groups
// so every K iteration reads S * 64 contiguous weight bytes per row across the
// threadgroup with zero threadgroup weight staging and a binary-tree reduction
// using only (S / 2) * 16 * 32 floats of threadgroup memory.
template <
    typename T,
    int K_DIM,
    int N_OUT,
    int GS,
    int S,
    bool PAIR,
    bool IS_SHARED>
METAL_FUNC void omlx_sk_nax_tile(
    const device T* x,
    const device uint32_t* w_g,
    const device T* s_g,
    const device T* b_g,
    const device uint32_t* w_u,
    const device T* s_u,
    const device T* b_u,
    const threadgroup uint* tg_pairs,
    const threadgroup int* tg_toks,
    threadgroup float* red,
    const int tile_rows,
    const int col_base,
    const int frag_n_w,
    const int sg,
    const uint lane,
    device T* out) {
  constexpr int GROUPS = K_DIM / 64;
  constexpr int W_ROW_U4 = K_DIM / 16;
  constexpr int G_ROW = K_DIM / GS;
  constexpr int GS_SHIFT = (GS == 128) ? 1 : 0;

  const short2 sc = BaseNAXFrag::get_coord();
  const int cy = int(sc.y);
  const int cx = int(sc.x) >> 2;

  const int r0 = col_base + cy;
  const int r2 = col_base + cy + frag_n_w;
  const device uint4* wg4 = (const device uint4*)w_g + cx;
  const device uint4* wu4 = (const device uint4*)w_u + cx;

  const uint w_off0 = uint(r0) * W_ROW_U4;
  const uint w_off1 = uint(r0 + 8) * W_ROW_U4;
  const uint w_off2 = uint(r2) * W_ROW_U4;
  const uint w_off3 = uint(r2 + 8) * W_ROW_U4;

  const uint m_off0 = uint(r0) * G_ROW;
  const uint m_off1 = uint(r0 + 8) * G_ROW;
  const uint m_off2 = uint(r2) * G_ROW;
  const uint m_off3 = uint(r2 + 8) * G_ROW;

  const uint x_off0 =
      uint(tg_toks[cy < tile_rows ? cy : 0]) * uint(K_DIM) + uint(cx * 16);
  const uint x_off1 =
      uint(tg_toks[(cy + 8) < tile_rows ? (cy + 8) : 0]) * uint(K_DIM) +
      uint(cx * 16);

  BaseNAXFrag::dtype_frag_t<float> acc0 = BaseNAXFrag::dtype_frag_t<float>(0.0f);
  BaseNAXFrag::dtype_frag_t<float> acc1 = BaseNAXFrag::dtype_frag_t<float>(0.0f);

  for (int g = sg; g < GROUPS; g += S) {
    const uint g4 = uint(g * 4);
    const uint4 w0 = wg4[w_off0 + g4];
    const uint4 w1 = wg4[w_off1 + g4];
    const uint4 w2 = wu4[w_off2 + g4];
    const uint4 w3 = wu4[w_off3 + g4];

    const uint gi = uint(g >> GS_SHIFT);
    const float sf0 = float(s_g[m_off0 + gi]), bf0 = float(b_g[m_off0 + gi]);
    const float sf1 = float(s_g[m_off1 + gi]), bf1 = float(b_g[m_off1 + gi]);
    const float sf2 = float(s_u[m_off2 + gi]), bf2 = float(b_u[m_off2 + gi]);
    const float sf3 = float(s_u[m_off3 + gi]), bf3 = float(b_u[m_off3 + gi]);

    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const uint32_t u0 = (j == 0) ? w0.x : ((j == 1) ? w0.y : ((j == 2) ? w0.z : w0.w));
      const uint32_t u1 = (j == 0) ? w1.x : ((j == 1) ? w1.y : ((j == 2) ? w1.z : w1.w));
      const uint32_t u2 = (j == 0) ? w2.x : ((j == 1) ? w2.y : ((j == 2) ? w2.z : w2.w));
      const uint32_t u3 = (j == 0) ? w3.x : ((j == 1) ? w3.y : ((j == 2) ? w3.z : w3.w));

      const float4 d0 = metal::fma(float4(as_type<uchar4>(u0)), sf0, bf0);
      const float4 d1 = metal::fma(float4(as_type<uchar4>(u1)), sf1, bf1);
      const float4 d2 = metal::fma(float4(as_type<uchar4>(u2)), sf2, bf2);
      const float4 d3 = metal::fma(float4(as_type<uchar4>(u3)), sf3, bf3);

      BaseNAXFrag::dtype_frag_t<T> B0, B1, A;
      B0[0] = static_cast<T>(d0.x); B0[1] = static_cast<T>(d0.y);
      B0[2] = static_cast<T>(d0.z); B0[3] = static_cast<T>(d0.w);
      B0[4] = static_cast<T>(d1.x); B0[5] = static_cast<T>(d1.y);
      B0[6] = static_cast<T>(d1.z); B0[7] = static_cast<T>(d1.w);

      B1[0] = static_cast<T>(d2.x); B1[1] = static_cast<T>(d2.y);
      B1[2] = static_cast<T>(d2.z); B1[3] = static_cast<T>(d2.w);
      B1[4] = static_cast<T>(d3.x); B1[5] = static_cast<T>(d3.y);
      B1[6] = static_cast<T>(d3.z); B1[7] = static_cast<T>(d3.w);

      const uint koff = uint(64 * g + 4 * j);
      const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + x_off0 + koff);
      const vec<T, 4> a1 = *(const device vec<T, 4>*)(x + x_off1 + koff);
      A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
      A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];

      BaseNAXFrag::mma(
          acc0, acc1, A,
          metal::bool_constant<false>{},
          B0, B1,
          metal::bool_constant<true>{});
    }
  }

  STEEL_PRAGMA_UNROLL
  for (int stride = S >> 1; stride >= 1; stride >>= 1) {
    if (sg >= stride && sg < (stride << 1)) {
      const int slot = sg - stride;
      STEEL_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) {
        red[((slot * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
        red[((slot * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < stride) {
      STEEL_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) {
        acc0[e] += red[((sg * 2 + 0) * 8 + e) * 32 + lane];
        acc1[e] += red[((sg * 2 + 1) * 8 + e) * 32 + lane];
      }
    }
    if (stride > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sg == 0) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const int mr = 8 * r + cy;
      if (mr < tile_rows) {
        const size_t dst_row = IS_SHARED ? size_t(tg_toks[mr]) : size_t(tg_pairs[mr]);
        device T* yp = out + dst_row * N_OUT + col_base + int(sc.x);
        if constexpr (PAIR) {
          vec<T, 4> v;
          STEEL_PRAGMA_UNROLL
          for (int c = 0; c < 4; ++c) {
            v[c] = omlx_sk_swiglu<T>(acc0[4 * r + c], acc1[4 * r + c]);
          }
          *(device vec<T, 4>*)yp = v;
        } else {
          vec<T, 4> v0, v1;
          STEEL_PRAGMA_UNROLL
          for (int c = 0; c < 4; ++c) {
            v0[c] = static_cast<T>(acc0[4 * r + c]);
            v1[c] = static_cast<T>(acc1[4 * r + c]);
          }
          *(device vec<T, 4>*)(yp) = v0;
          *(device vec<T, 4>*)(yp + 16) = v1;
        }
      }
    }
  }
}
"""

_SK_GU_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lid = thread_index_in_threadgroup;
    const uint3 tg = threadgroup_position_in_grid;
    const int col_tile = int(tg.x);
    const int tidx = int(tg.y);
    const int col_base = col_tile * 16;
    const int M_RT = int(x_shape[0]);
    const int n_sh_tiles = (M_RT + 15) >> 4;

    threadgroup uint tg_pairs[16];
    threadgroup int tg_toks[16];
    threadgroup float red[(S > 1 ? (S >> 1) : 1) * 2 * 8 * 32];

    if (tidx < n_sh_tiles) {
      const int m0 = tidx * 16;
      const int cnt = min(16, M_RT - m0);
      if (cnt <= 0) return;

      if (int(lid) < cnt) {
        tg_pairs[lid] = uint(m0 + int(lid));
        tg_toks[lid] = m0 + int(lid);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (col_tile == 0 && sg == 0) {
        constexpr int K_STEPS = K / 512;
        constexpr int G_STEP = 512 / GS_GATE;
        const int lane_g = int(lane) / (GS_GATE / 16);
        const device uint4* gw = (const device uint4*)g_w + lane;
        const device T* gs = g_s + lane_g;
        const device T* gb = g_b + lane_g;
        for (int r = 0; r < cnt; ++r) {
          float acc = 0.0f;
          const device T* xr = x + size_t(m0 + r) * K + int(lane) * 16;
          for (int ks = 0; ks < K_STEPS; ++ks) {
            const uint4 wv = gw[ks * 32];
            const float sf = float(gs[ks * G_STEP]);
            const float bf = float(gb[ks * G_STEP]);
            const device T* xp = xr + ks * 512;
            const float4 x0 = float4(*(const device vec<T, 4>*)(xp + 0));
            const float4 x1 = float4(*(const device vec<T, 4>*)(xp + 4));
            const float4 x2 = float4(*(const device vec<T, 4>*)(xp + 8));
            const float4 x3 = float4(*(const device vec<T, 4>*)(xp + 12));
            acc += metal::dot(metal::fma(float4(as_type<uchar4>(wv.x)), sf, bf), x0)
                 + metal::dot(metal::fma(float4(as_type<uchar4>(wv.y)), sf, bf), x1)
                 + metal::dot(metal::fma(float4(as_type<uchar4>(wv.z)), sf, bf), x2)
                 + metal::dot(metal::fma(float4(as_type<uchar4>(wv.w)), sf, bf), x3);
          }
          const float v = simd_sum(acc);
          if (lane == 0u) {
            sh_gate[m0 + r] = static_cast<T>(v);
          }
        }
      }

      omlx_sk_nax_tile<T, K, NI, GS_SH, S, true, true>(
          x, sg_w, sg_s, sg_b, su_w, su_s, su_b,
          tg_pairs, tg_toks, red, cnt, col_base, 0, sg, lane, h_sh);
      return;
    }

    const uint rt_idx = uint(tidx - n_sh_tiles);
    if (rt_idx >= tile_count[0]) return;
    const uint4 desc = *((const device uint4*)tiles + rt_idx);
    const size_t expert = size_t(desc.x);
    const uint p_start = desc.y;
    const int cnt = int(desc.z);

    if (int(lid) < cnt) {
      const uint p = pair_list[p_start + lid];
      tg_pairs[lid] = p;
      tg_toks[lid] = int(p / uint(TOPK));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t w_exp = expert * size_t(2 * NI) * size_t(K / 4);
    const size_t m_exp = expert * size_t(2 * NI) * size_t(K / GS_ROU);
    omlx_sk_nax_tile<T, K, NI, GS_ROU, S, true, false>(
        x, w + w_exp, scales + m_exp, biases + m_exp,
        w + w_exp, scales + m_exp, biases + m_exp,
        tg_pairs, tg_toks, red, cnt, col_base, NI, sg, lane, h_rou);
"""

_SK_DN_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lid = thread_index_in_threadgroup;
    const uint3 tg = threadgroup_position_in_grid;
    const int col_tile = int(tg.x);
    const int tidx = int(tg.y);
    const int col_base = col_tile * 32;
    const int M_RT = int(h_sh_shape[0]);
    const int n_sh_tiles = (M_RT + 15) >> 4;

    threadgroup uint tg_pairs[16];
    threadgroup int tg_toks[16];
    threadgroup float red[(S > 1 ? (S >> 1) : 1) * 2 * 8 * 32];

    if (tidx < n_sh_tiles) {
      const int m0 = tidx * 16;
      const int cnt = min(16, M_RT - m0);
      if (cnt <= 0) return;

      if (int(lid) < cnt) {
        tg_pairs[lid] = uint(m0 + int(lid));
        tg_toks[lid] = m0 + int(lid);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      omlx_sk_nax_tile<T, K_IN, N_OUT, GS_SH, S, false, true>(
          h_sh, sd_w, sd_s, sd_b, sd_w, sd_s, sd_b,
          tg_pairs, tg_toks, red, cnt, col_base, 16, sg, lane, d_sh);
      return;
    }

    const uint rt_idx = uint(tidx - n_sh_tiles);
    if (rt_idx >= tile_count[0]) return;
    const uint4 desc = *((const device uint4*)tiles + rt_idx);
    const size_t expert = size_t(desc.x);
    const uint p_start = desc.y;
    const int cnt = int(desc.z);

    if (int(lid) < cnt) {
      const uint p = pair_list[p_start + lid];
      tg_pairs[lid] = p;
      tg_toks[lid] = int(p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t w_exp = expert * size_t(N_OUT) * size_t(K_IN / 4);
    const size_t m_exp = expert * size_t(N_OUT) * size_t(K_IN / GS_ROU);
    omlx_sk_nax_tile<T, K_IN, N_OUT, GS_ROU, S, false, false>(
        h_rou, w + w_exp, scales + m_exp, biases + m_exp,
        w + w_exp, scales + m_exp, biases + m_exp,
        tg_pairs, tg_toks, red, cnt, col_base, 16, sg, lane, d_rou);
"""

_COMB_V4_SRC = r"""
    const uint h4 = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    const uint M_RT = uint(d_sh_shape[0]);
    if (h4 >= uint(N_OUT / 4) || m >= M_RT) return;

    const device T* sc = scores + m * uint(TOPK);
    const device vec<T, 4>* dr =
        (const device vec<T, 4>*)(d_rou + size_t(m * uint(TOPK)) * N_OUT) + h4;
    const size_t stride4 = size_t(N_OUT / 4);

    float4 acc = float4(0.0f);
    #pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      acc = metal::fma(float4(dr[size_t(j) * stride4]), float(sc[j]), acc);
    }
    const float g = float(sh_gate[m]);
    const float sg = g >= 0.0f
        ? (1.0f / (1.0f + metal::precise::exp(-g)))
        : (metal::precise::exp(g) / (1.0f + metal::precise::exp(g)));
    const vec<T, 4> shv = *((const device vec<T, 4>*)(d_sh + size_t(m) * N_OUT) + h4);
    const float4 out4 = metal::fma(float4(shv), sg, acc);
    *((device vec<T, 4>*)(y + size_t(m) * N_OUT) + h4) = vec<T, 4>(out4);
"""


# ---------------------------------------------------------------------------
# Cached kernel builders
# ---------------------------------------------------------------------------


@cache
def _sk_header() -> str | None:
    hdr = _nax._read_mlx_headers(_nax._MLX_MM_HEADERS + _nax._MLX_OPS_HEADERS)
    if hdr is None:
        return None
    return hdr + _SK_TILE_HEADER_BODY


@cache
def _topk_group_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_topk_group",
        input_names=["logits"],
        output_names=["scores", "tiles", "tile_count", "pair_list"],
        header=_TOPK_GROUP_HEADER,
        source=_TOPK_GROUP_SRC,
    )


@cache
def _softmax_topk_any_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_softmax_topk_any",
        input_names=["logits"],
        output_names=["indices", "scores"],
        header="using namespace metal;\n" + TOPK_HEADER,
        source=_SOFTMAX_TOPK_ANY_SRC,
    )


@cache
def _group_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_group",
        input_names=["rhs"],
        output_names=["tiles", "tile_count", "pair_list"],
        source=_GROUP_SRC,
    )


@cache
def _sk_gu_kernel():
    hdr = _sk_header()
    if hdr is None:
        return None
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_gate_up",
        input_names=[
            "x", "w", "scales", "biases",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b",
            "tiles", "tile_count", "pair_list",
        ],
        output_names=["h_rou", "h_sh", "sh_gate"],
        header=hdr,
        source=_SK_GU_SRC,
    )


@cache
def _sk_dn_kernel():
    hdr = _sk_header()
    if hdr is None:
        return None
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_down",
        input_names=[
            "h_rou", "h_sh", "w", "scales", "biases",
            "sd_w", "sd_s", "sd_b",
            "tiles", "tile_count", "pair_list",
        ],
        output_names=["d_rou", "d_sh"],
        header=hdr,
        source=_SK_DN_SRC,
    )


@cache
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_sk_combine_v4",
        input_names=["d_rou", "d_sh", "scores", "sh_gate"],
        output_names=["y"],
        source=_COMB_V4_SRC,
    )


# ---------------------------------------------------------------------------
# Per-module plan & dispatch
# ---------------------------------------------------------------------------


def _address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _expert_view(a: mx.array) -> mx.array:
    """``a[:1]`` when it shares ``a``'s buffer at offset 0, else ``a``."""
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    if whole.c_contiguous and first.c_contiguous and _address(view) == _address(a):
        return view
    return a


def _q8_ok(layer, cls, dtype: mx.Dtype) -> bool:
    return (
        type(layer) is cls
        and layer.bits == 8
        and layer.group_size in _GROUP_SIZES
        and layer.mode == "affine"
        and "biases" in layer
        and "bias" not in layer
        and "global_scale" not in layer
        and layer["scales"].dtype == dtype
        and layer["biases"].dtype == dtype
    )


class _SKPlan(NamedTuple):
    hidden: int
    inter: int
    num_experts: int
    top_k: int
    dtype: mx.Dtype
    gs_rou_gu: int
    gs_rou_dn: int
    gs_sh_gu: int
    gs_sh_dn: int
    gs_gate: int
    gu_views: tuple
    dn_views: tuple
    sh_gu_operands: tuple
    sh_dn_operands: tuple
    pinned_weights: tuple  # keeps full backing stacked arrays alive


def _build_sk_plan(block) -> _SKPlan | None:
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

    if block.training or not is_nax_available():
        return None
    if not getattr(block, "norm_topk_prob", True):
        return None
    if getattr(block, "sharding_group", None) is not None:
        return None
    top_k = getattr(block, "top_k", None)
    ne = getattr(block, "num_experts", None)
    if top_k not in _TOP_KS or not isinstance(ne, int):
        return None
    if ne < 128 or ne > _MAX_EXPERTS or ne % 128 != 0:
        return None

    switch_mlp = block.get("switch_mlp")
    shared = block.get("shared_expert")
    sh_gate = block.get("shared_expert_gate")
    if (
        switch_mlp is None
        or type(switch_mlp.get("activation")) is not SwiGLU
        or type(shared) is not Qwen3_5MLP
        or sh_gate is None
    ):
        return None

    gate_up = switch_mlp.get("gate_up_proj")
    down = switch_mlp.get("down_proj")
    if gate_up is None or down is None or "scales" not in gate_up:
        return None
    dtype = gate_up["scales"].dtype
    if dtype not in (mx.bfloat16, mx.float16):
        return None
    if not (_q8_ok(gate_up, QuantizedSwitchLinear, dtype) and _q8_ok(down, QuantizedSwitchLinear, dtype)):
        return None

    sg = shared.get("gate_proj")
    su = shared.get("up_proj")
    sd = shared.get("down_proj")
    if not all(_q8_ok(layer, nn.QuantizedLinear, dtype) for layer in (sg, su, sd, sh_gate)):
        return None
    if sg.group_size != su.group_size:
        return None

    if gate_up["weight"].shape[0] != ne or down["weight"].shape[0] != ne:
        return None
    hidden = int(down["weight"].shape[1])
    inter = int(down["weight"].shape[-1]) * 4  # 8-bit: 4 codes per uint32
    if (
        hidden < 512
        or hidden % 512 != 0
        or inter < 128
        or inter % 64 != 0
        or gate_up["weight"].shape != (ne, 2 * inter, hidden // 4)
        or down["weight"].shape != (ne, hidden, inter // 4)
        or sg["weight"].shape != (inter, hidden // 4)
        or su["weight"].shape != (inter, hidden // 4)
        or sd["weight"].shape != (hidden, inter // 4)
        or sh_gate["weight"].shape != (1, hidden // 4)
    ):
        return None

    if _sk_gu_kernel() is None or _sk_dn_kernel() is None:
        return None

    full_gu = tuple(gate_up[k] for k in ("weight", "scales", "biases"))
    full_dn = tuple(down[k] for k in ("weight", "scales", "biases"))
    gu_views = tuple(_expert_view(a) for a in full_gu)
    dn_views = tuple(_expert_view(a) for a in full_dn)
    ops = lambda layer: tuple(layer[k] for k in ("weight", "scales", "biases"))
    return _SKPlan(
        hidden=hidden,
        inter=inter,
        num_experts=ne,
        top_k=top_k,
        dtype=dtype,
        gs_rou_gu=int(gate_up.group_size),
        gs_rou_dn=int(down.group_size),
        gs_sh_gu=int(sg.group_size),
        gs_sh_dn=int(sd.group_size),
        gs_gate=int(sh_gate.group_size),
        gu_views=gu_views,
        dn_views=dn_views,
        sh_gu_operands=ops(sg) + ops(su) + ops(sh_gate),
        sh_dn_operands=ops(sd),
        pinned_weights=full_gu + full_dn,
    )


def _split_k_factors(rows: int, hidden: int, inter: int) -> tuple[int, int]:
    """Tuned (s_gu, s_dn) Split-K simdgroup counts for M5 Max."""
    g_gu = hidden // 64
    g_dn = inter // 64
    if rows <= 32:
        s_gu, s_dn = 8, 8
    elif rows <= 128:
        s_gu, s_dn = 8, 4
    elif rows <= 256:
        s_gu, s_dn = 4, 4
    else:
        s_gu, s_dn = 4, 2
    while s_gu > 1 and g_gu < s_gu:
        s_gu >>= 1
    while s_dn > 1 and g_dn < s_dn:
        s_dn >>= 1
    return s_gu, s_dn


def _run_plan(plan: _SKPlan, x_flat: mx.array, logits_flat: mx.array) -> mx.array:
    rows = int(x_flat.shape[0])
    ne = plan.num_experts
    top_k = plan.top_k
    n_pairs = rows * top_k
    max_tiles = min(ne, n_pairs) + (n_pairs // _BM)
    n_sh_tiles = (rows + _BM - 1) // _BM
    tot_tiles = n_sh_tiles + max_tiles

    if rows <= 32:
        # Fixed per-NE threadgroup size (16 simdgroups = 512 threads for NE<=512)
        # so the fused top-k+group shader compiles once for all M <= 32.
        n_sg_tg = max(ne // 32, 16)
        scores, tiles, tile_count, pair_list = _topk_group_kernel()(
            inputs=[logits_flat],
            template=[
                ("T", plan.dtype),
                ("NE", ne),
                ("TOPK", top_k),
                ("RMAX", _BM),
                ("N_SG", n_sg_tg),
            ],
            grid=(n_sg_tg * 32, 1, 1),
            threadgroup=(n_sg_tg * 32, 1, 1),
            output_shapes=[(rows, top_k), (max_tiles * 4,), (1,), (n_pairs,)],
            output_dtypes=[plan.dtype, mx.uint32, mx.uint32, mx.uint32],
        )
    else:
        indices, scores = _softmax_topk_any_kernel()(
            inputs=[logits_flat],
            template=[("T", plan.dtype), ("NE", ne), ("TOPK", top_k)],
            grid=(32, rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, top_k), (rows, top_k)],
            output_dtypes=[mx.uint32, plan.dtype],
        )
        tiles, tile_count, pair_list = _group_kernel()(
            inputs=[indices.reshape(n_pairs)],
            template=[
                ("NE", ne),
                ("RMAX", _BM),
            ],
            grid=(ne, 1, 1),
            threadgroup=(ne, 1, 1),
            output_shapes=[(max_tiles * 4,), (1,), (n_pairs,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        )

    s_gu, s_dn = _split_k_factors(rows, plan.hidden, plan.inter)

    h_rou, h_sh, sh_gate = _sk_gu_kernel()(
        inputs=[
            x_flat,
            *plan.gu_views,
            *plan.sh_gu_operands,
            tiles,
            tile_count,
            pair_list,
        ],
        template=[
            ("T", plan.dtype),
            ("K", plan.hidden),
            ("NI", plan.inter),
            ("TOPK", top_k),
            ("GS_ROU", plan.gs_rou_gu),
            ("GS_SH", plan.gs_sh_gu),
            ("GS_GATE", plan.gs_gate),
            ("S", s_gu),
        ],
        grid=((plan.inter // 16) * 32 * s_gu, tot_tiles, 1),
        threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(n_pairs, plan.inter), (rows, plan.inter), (rows,)],
        output_dtypes=[plan.dtype, plan.dtype, plan.dtype],
    )

    d_rou, d_sh = _sk_dn_kernel()(
        inputs=[
            h_rou,
            h_sh,
            *plan.dn_views,
            *plan.sh_dn_operands,
            tiles,
            tile_count,
            pair_list,
        ],
        template=[
            ("T", plan.dtype),
            ("K_IN", plan.inter),
            ("N_OUT", plan.hidden),
            ("TOPK", top_k),
            ("GS_ROU", plan.gs_rou_dn),
            ("GS_SH", plan.gs_sh_dn),
            ("S", s_dn),
        ],
        grid=((plan.hidden // 32) * 32 * s_dn, tot_tiles, 1),
        threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(n_pairs, plan.hidden), (rows, plan.hidden)],
        output_dtypes=[plan.dtype, plan.dtype],
    )

    return _combine_kernel()(
        inputs=[d_rou, d_sh, scores, sh_gate],
        template=[
            ("T", plan.dtype),
            ("N_OUT", plan.hidden),
            ("TOPK", top_k),
        ],
        grid=(plan.hidden // 4, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]


def routed_splitk_nax(block, x: mx.array) -> mx.array | None:
    """Run an 8-bit affine Qwen MoE block for ``MIN_ROWS..MAX_ROWS`` rows via
    Split-K direct-register NAX, or return ``None`` to keep the caller's path.
    """
    global _DISABLED, _PROVEN
    if _DISABLED or x.ndim != 3 or x.dtype not in (mx.bfloat16, mx.float16):
        return None
    hidden = int(x.shape[-1])
    rows = x.size // hidden
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return None
    plan = cached_per_module(block, "_omlx_routed_splitk_nax_plan", _build_sk_plan, depth=2)
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype:
        return None

    x_flat = mx.contiguous(x.reshape(rows, hidden))
    logits_flat = mx.contiguous(block["gate"](x_flat))
    if logits_flat.dtype != plan.dtype or logits_flat.shape != (rows, plan.num_experts):
        return None
    try:
        y = _run_plan(plan, x_flat, logits_flat)
        if not _PROVEN:
            mx.eval(y)
            _PROVEN = True
            logger.info("Qwen MoE Split-K direct-register NAX engaged")
    except Exception:
        _DISABLED = True
        logger.warning(
            "Qwen MoE Split-K direct-register NAX failed; falling back",
            exc_info=True,
        )
        return None
    return y.reshape(x.shape)


__all__ = ["MAX_ROWS", "MIN_ROWS", "routed_splitk_nax"]
