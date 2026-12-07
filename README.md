<h1 align="center">oMLX — Apple M5 Max 8-bit Optimization Fork</h1>
<p align="center">
  <b>Pushing full 8-bit <code>Qwen4-35B-A3B</code> (58 GB) to Apple M5 Max silicon limits</b><br>
  <b>2,119–2,229 tok/s</b> agentic decode · <b>6,574–7,429 tok/s</b> 8-bit prefill · <b>50–157 ms</b> prefix-cache TTFT · <b>3.7–3.9 s</b> cold load
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/upstream-jundot%2Fomlx%407ddbe4b-lightgrey" alt="Upstream Base">
  <img src="https://img.shields.io/badge/platform-Apple%20M5%20Max%20NAX-black?logo=apple" alt="Apple M5 Max">
  <img src="https://img.shields.io/badge/pytest-2%2C109%20passed-brightgreen" alt="Pytest">
  <img src="https://img.shields.io/badge/parity-100%25%20greedy%20%26%20rollback-brightgreen" alt="Parity">
</p>

<p align="center">
  <a href="#m5-max-8-bit-optimization-highlights">Optimization Results</a> ·
  <a href="#technical-breakdown">Technical Breakdown</a> ·
  <a href="#fork-quickstart">Fork Quickstart</a> ·
  <a href="docs/m5-max-8bit-opt-report.md">Full X-Ray Report</a> ·
  <a href="https://github.com/adkeb/omlx-m5max-opt/compare/upstream-main...main">Full Diff vs Upstream</a> ·
  <a href="#install">Upstream oMLX Docs</a>
</p>

---

## M5 Max 8-bit Optimization Highlights

This repository is an independent Apple M5 Max performance-engineering fork of [`jundot/omlx`](https://github.com/jundot/omlx), branched from exact upstream commit [`upstream-main`](https://github.com/adkeb/omlx-m5max-opt/tree/upstream-main) (`jundot/omlx@7ddbe4b`, including PR [`#6026`](https://github.com/jundot/omlx/pull/6026)). Across **26 gated commits** (`+15.8k / -1.1k` LOC across 45 files), every optimization was validated by **2,109/2,109** unit/integration tests and **100% lossless greedy & speculative rollback parity**.

All headline tables below compare **stock upstream `jundot/omlx@7ddbe4b`** (with identical native compiled `.so/.metallib` Metal kernels) directly against **this fork (`main`)** using the exact same 3-pillar + `per-m` benchmark harness on an **Apple M5 Max (40-core GPU, 128 GiB LPDDR5X-9600, `578.0 GB/s` idle Metal STREAM)** running full 8-bit **`Qwen4-35B-A3B-oQ8e-mtp` (58 GB) + `DFlash2`**.

### Headline Benchmarks: Stock Upstream `jundot/omlx@7ddbe4b` → This Fork (`main`)

| Dimension | Benchmark / Metric | Upstream `jundot/omlx@7ddbe4b` | **This Fork (`main`)** | Speedup vs Upstream |
|---|---|---:|---:|---:|
| **Verify Bandwidth (`M=128`)** | Armed verify latency & DRAM %STREAM | `1,527.8 ms` (`2.0%` STR) | **`57.83 ms`** (**`53.7%` STR**) | **`26.42×` faster** |
| **Verify Bandwidth (`M=64`)** | Armed verify latency & DRAM %STREAM | `534.4 ms` (`4.5%` STR) | **`41.81 ms`** (**`57.9%` STR**) | **`12.78×` faster** |
| **Verify Bandwidth (`M=32`)** | Armed verify latency & DRAM %STREAM | `245.9 ms` (`7.4%` STR) | **`29.61 ms`** (**`61.0%` STR**) | **`8.30×` faster** |
| **Wide Verify (`M=512/1024`)** | Deferred-state wide verify ceiling | OOM / unusable (`>3 s`) | **`133.2 ms` (`3,843 tok/s`) / `216–238 ms` (`4,734 tok/s`)** | **Unlocked OOM-free** |
| **Agentic Big Edit (E2E)** | 3,502-tok 440-line Python edit (HTTP Server, AST+edit OK) | `247.2 tok/s` (`14.17 s`) | **`2,118.8 tok/s`** (`1.65 s`; dir **`2,228.9`**) | **`8.57×` HTTP (`9.02×` dir)** |
| **Agentic Edit (E2E)** | 1,906-tok targeted edit (HTTP Server, AST+edit OK) | `225.4 tok/s` (`8.45 s`) | **`815.1 tok/s`** | **`3.62×` faster** |
| **Batched `c=4` Agentic** | 4 concurrent 1,024-tok edits (HTTP Server) | `211.7 tok/s` (`19.35 s`) | **`825.4 tok/s`** (`4.96 s`) | **`3.90×` faster** |
| **5-Workload Geomean** | `prose_zh` / `code` / `json` / `edit` / `big` (Pass-2 HTTP) | `158.66 tok/s` | **`366.95 tok/s`** | **`2.31×` (+131.3%)** |
| **Batched `c=4` Mixed** | 4 mixed concurrent tasks (HTTP Server) | `151.3 tok/s` (`med 45.4`) | **`246.7 tok/s`** (`med 89.4`) | **`1.63×` (+63.1%)** |
| **Single-Tok Decode (`M=1`)** | Armed decode forward & %STREAM | `13.13 ms` (`48.2%` STR) | **`9.17 ms`** (**`69.1%` STR**, `399 GB/s`) | **`1.43×` faster** |
| **Cold Model Load** | 58 GB model + DFlash2 server boot (idle) | `8.19 s` (`7.85–8.00 s` A/B) | **`3.72 s`** (direct `3.91 s`) | **`2.20×` faster** |
| **1st-Req Metal JIT** | Cold first-request TTFT (HTTP Server) | `680 ms` | **`190 ms`** (direct `126.8 ms`) | **`3.58×` faster** |
| **Shared System Prefix** | `L=2048` Turn-1 shared system (`HOT_SYS`, HTTP Server) | `0.0%` hit / `450 ms` | **`98.9%` hit / `110 ms`** | **`4.09×` faster** |
| **Partial Prefix Hit** | `L=8192` 75%-shared (`HOT_P75`, HTTP Server) | `0.0%` hit / `1,390 ms` | **`74.6%` hit / `450 ms`** (dir `157 ms`) | **`3.09×` HTTP (`15.4×` dir)** |
| **Hot & SSD Cache Restore** | `L=8192` `HOT_MT` / 5-req SSD `reconstruct_cache` / `SSD_MT` TTFT | `22.3 ms` / `145.2 ms` / `80 ms` | **`6.2 ms` / `77.8 ms` / `50 ms`** (`30.4×` vs cold) | **`3.60×` Hot / `1.87×` SSD** |
| **HTTP Server Prefill** | `L=512..16384` geomean (`L=4096` / `8192` / `16384`) | `4,606` (`5,495` / `4,985` / `4,558 tok/s`) | **`5,389`** (**`6,574` / `5,882` / `5,575 tok/s`**) | **`1.17×–1.22×`** (w/ `block=2048`) |
| **Sparse QSA Attention** | `M=16, kv_len=3584` (above 2048 sparse budget) | `80.36 ms` | **`30.80 ms`** | **`2.61×` faster** |

### End-to-End 5-Workload & Concurrent `c=4` Decode Progression (HTTP Server, `all_valid=True`)

| Workload | Upstream `7ddbe4b` | Phase-1 (`ff06a2a`) | **Phase-2 (`main`)** | Gain vs Upstream `7ddbe4b` |
|---|---:|---:|---:|---:|
| `prose_zh` (Pass-2) | `98.4 tok/s` | `124.8 tok/s` | **`129.7 tok/s`** | **`1.32×`** (`+31.8%`) |
| `code_scratch` (Pass-2 / Pass-1) | `118.1` / `143.1 tok/s` | `139.4` / `152.1 tok/s` | **`139.9` / `152.8 tok/s`** | **`1.18×`** (`+18.5%`) |
| `json_struct` (Pass-2 / Pass-1) | `155.3` / `181.1 tok/s` | `192.3` / `204.2 tok/s` | **`212.3` / `233.1 tok/s`** | **`1.37×`** (`+36.7%`) |
| `agentic_edit` (1,906 tok, AST+edit OK) | `225.4 tok/s` | `699.8 tok/s` | **`815.1 tok/s`** | **`3.62×`** (`+261.6%`) |
| `agentic_big` (3,502 tok, AST+edit OK) | `247.2 tok/s` | `1,193.6 tok/s` | **`2,118.8 tok/s`** (dir `2,228.9`) | **`8.57×`** (`14.17 s → 1.65 s`) |
| **5-Workload Pass-2 Geomean** | **`158.66 tok/s`** | **`308.47 tok/s`** | **`366.95 tok/s`** | **`2.31×`** (`+131.3%`) |
| `c=4` Batched Mixed (`4×256` tok) | `151.3 tok/s` | — | **`246.7 tok/s`** (`med 89.4`) | **`1.63×`** (`+63.1%`) |
| `c=4` Batched Agentic (`4×1,024` tok) | `211.7 tok/s` | — | **`825.4 tok/s`** (`4.96 s`) | **`3.90×`** (`19.35 s → 4.96 s`) |

### Per-`M` Armed Verify Latency & Hardware DRAM Bandwidth (`578.0 GB/s` Idle STREAM)

| `M` | Upstream `7ddbe4b` (`%STREAM`) | **This Fork (`main`, `%STREAM`)** | Speedup vs Upstream | `ms/tok` (Ceiling) |
|---:|---:|---:|---:|---:|
| **`1`** | `13.13 ms` (`278.8 GB/s`, `48.2%`) | **`9.17 ms`** (`399.4 GB/s`, **`69.1%`**) | **`1.43×`** | `9.17` (`109 tok/s`) |
| **`4`** | `24.22 ms` (`212.0 GB/s`, `36.7%`) | **`13.58 ms`** (`378.5 GB/s`, **`65.5%`**) | **`1.78×`** | `3.40` (`295 tok/s`) |
| **`8`** | `36.67 ms` (`179.6 GB/s`, `31.1%`) | **`17.82 ms`** (`368.8 GB/s`, **`63.8%`**) | **`2.06×`** | `2.23` (`449 tok/s`) |
| **`16`** | `62.85 ms` (`124.8 GB/s`, `21.6%`) | **`22.57 ms`** (`346.2 GB/s`, **`59.9%`**) | **`2.78×`** | `1.41` (`709 tok/s`) |
| **`32`** | `245.89 ms` (`42.5 GB/s`, `7.4%`) | **`29.61 ms`** (`352.5 GB/s`, **`61.0%`**) | **`8.30×`** | `0.93` (`1,081 tok/s`) |
| **`64`** | `534.43 ms` (`26.2 GB/s`, `4.5%`) | **`41.81 ms`** (`334.9 GB/s`, **`57.9%`**) | **`12.78×`** | `0.65` (`1,531 tok/s`) |
| **`128`** | `1,527.81 ms` (`11.7 GB/s`, `2.0%`) | **`57.83 ms`** (`310.5 GB/s`, **`53.7%`**) | **`26.42×`** | `0.45` (`2,213 tok/s`) |
| **`256`** | *(OOM / unusable)* | **`86.02 ms`** (`262.1 GB/s`, `45.3%`) | **Unlocked** | `0.34` (`2,976 tok/s`) |
| **`512`** | *(OOM / unusable)* | **`133.23 ms`** (`min 128.94 ms`) | **Unlocked** | `0.26` (**`3,843 tok/s`**) |
| **`1024`** | *(OOM / unusable)* | **`238.34 ms`** (`min 216.32 ms`) | **Unlocked** | `0.23` (**`4,296–4,734 tok/s`**) |
| **Sparse QSA** (`M=16, kv=3584`) | `80.36 ms` | **`30.80 ms`** | **`2.61×`** | — |

---

## Technical Breakdown

### 1. Cold Load, Metal Pre-Wiring & Prefix/SSD Cache Engine
- **Fixed 0% Partial-Prefix Cache Miss (`632cdb8`)**: Decoupled resident NAX Qwen4 hosts from `paged_cache_block_size = 8192` (kept only for `moe_offload_active=True`) to a `2048`-token grid, lifting `L=8192` 75%-shared prefix hits from `0% → 74.6–99%` (`2,423 → 157 ms` direct, `2,250 → 450 ms` server) with zero prefill throughput loss. Enabled Turn-1 substantial system-prefix capture (`>= 512` chars) to fix `L=2048 HOT_SYS` (`0% → 98.9%`).
- **Direct-Scatter Presized Restore & Parallel SSD I/O (`923c8d2`, `3224fad`)**: Replaced serial per-tensor `mx.eval` loops with batched `mx.eval` + 8-thread GIL-releasing NumPy scatter straight into final pre-sized `QSAKVCache`/`KVCache` Metal buffers (eliminating `mx.concatenate` and `_reserve_prefill_capacity` double-copy), added header-only parallel SSD scanning (`4.6×`), non-blocking macOS `F_RDADVISE` warming, split-GDN placeholder skipping, and a bounded Hot-RAM GDN sidecar LRU. Cut `L=8192` SSD restore `34.9 → 12.9 ms` (`2.71×`), Hot store `65.3 → 14.3 ms` (`4.55×`), and server `SSD_MT` TTFT to **`50 ms`**.
- **2.2×–2.4× Faster Cold Load & 6× Faster 1st-Token JIT (`1557db2`)**: Pre-wired Metal wired limit before weight allocation (eliminating retroactive 58 GB wiring on Request 1), deduplicated lazy weight materialization in 4 GiB / 512-array batches (`5.72 → 2.80 s`), overlapped CPU `load_processor` + background `F_RDADVISE`, and shared immutable `tiktoken` vocab tables while still deep-copying Rust HF `RefCell` tokenizers (`copy.deepcopy`: `511 → 2.3 ms`, **221×**).

### 2. M5 Max INT8 NAX Prefill Stack (`98/520 → 510+/520` A8 Coverage)
- **Zero-Spill `32×32×32` & `16×32×32` INT8 NAX GEMMs for `gs=64` & `gs=128` (`ebe19e8`, `90a5289`, `c1dd9ff`)**: Unblocked all `gs=128` projections (`30× GDN out_proj`, `30× GDN in_proj_z`, `9× GDN in_proj_qkv`, `40× shared_expert`, `QSA o_proj/index_qk`) that previously fell back to BF16 (~58 TFLOP/s ceiling). Added 1-launch natural Stage A (`oq_a8_stage_a_fast`), shared Stage A across multi-output blocks, zero-copy strided GDN `norm_gate + SA128` and QSA `sigmoid_gate + SA` (`X_IS_BHLD=1` skipping Chunk-0 transposes).
- **Fused Routed MoE INT8 NAX Pair (`11cf5f7`)**: Fused `gate_up + SwiGLU + GS64 Stage A` directly into quantized sorted activations feeding `16×32×32` INT8 NAX `down_proj` (reusing `(tiles, tile_count)` scan, adaptive `BM=64` at `L>=3072`), eliminating ~5.4 GB of intermediate BF16 buffers per 8k prefill (`40× MoE @ 8k`: `706 → 442 ms`, **1.60×**).
- **3-Stage Register-Resident-`S` NAX Chunked WY GDN Prefill (`c61251c`)**: Keeps FP32 recurrence state `S` permanently in cooperative tensor registers across `C=64` chunks, eliminating the 134 MB/layer `S_all` buffer with bit-exact chunk-boundary splits (`30× GDN recurrence @ 8k`: `283 → 99.6 ms`, **2.84×**; full `30× GDN`: `907 → 421 ms`, **2.16×**).
- **2-Query Packed QSA Sparse NAX (`bff675b`) & 81× HC INT8 NAX (`f92c472`)**: Packed adjacent query pairs `(2p, 2p+1)` into rows `0..7` and `8..15` of the `16×32×32` NAX tile for `GQA<=8` (`worst_ulp <= 1.0`, `99.92%+` bit-identical; `10× QSA sparse @ 8k`: `335 → 198 ms`, **1.70×**); added runtime-`M` zero-JIT INT8 NAX prefill across all 81 Hyper-Connection blocks (`373 → 257 ms`, **1.45×**).

### 3. Bandwidth-Roofline Decode & Wide-`M` Kernel Fusion (`M=1..1024`)
- **Per-Op DRAM Bandwidth Saturation (`a585ef2..ff06a2a`)**: Extended `nax_skinny_qmm` to 8-bit `gs=128` & `M=7..8` (PR `#6026`), built 4–5 launch/layer Split-K direct-register `uint4` NAX MoE (`qwen35_moe_splitk_nax.py`) + 0-ULP grouped verify `gate+up` (`M=5..10`), unified `30/30` mixed-GS GDN verify plans with single-launch fused verify & pending partial-accept replay, fixed sparse QSA rank-3/rank-2 dispatch (`3.45×` faster `10× QSA @ kv=3584`), added Split-K NAX 81× HC (`M>=8`), and fused Metal PLE (`2.0–2.4×`, bit-exact). Individual memory-bound ops hit **94–99.7% STREAM** (`lm_head`), **78–89% idle / ~85–94% live STREAM** (`40× MoE`), and **86% STREAM** (`30× GDN`), pushing whole-model `M=1` down to **`9.17 ms` (69.1% of 578 GB/s STREAM)**.
- **Wide-`M` (`M=512 / 1024`) Verify Unblock & Exact-Argmax `lm_head` Margin-Rescore (`5a9f43c`, `90a5289`, `fb33a1f`)**: Raised `_VERIFY_PREWORK_MAX_ROWS` & `_EAGER_DISPATCH_VERIFY_MAX_ROWS` to `1024` with runtime `S_rt` (eliminating the 32 GB `1,919 ms` cliff at `M=512` → **`133.2 ms` = `3,843 tok/s` ceiling**, **`14.4×` faster**; `M=1024` **`216–238 ms` = `4,296–4,734 tok/s`**), added `B>1` uneven-accept batched deferred rollback, and implemented **100%-exact-argmax `lm_head` A8 Margin-Rescore** (`32×32×32` INT8 NAX + 4×-unrolled top-2 margin scan `<0.50` + zero-copy in-place exact BF16 rescore on ~3% ambiguous rows: **`0 / 2,048` argmax flips across 4 domains**, `1.28× @ M=512`, `1.49× @ M=1024`).

### 4. Lossless Speculative Decoding, `ContextCopy` Turbo & Zero-Bubble Host Pipeline
- **Zero-Bubble Host & Singleton Ragged Emit (`89590c2`, `2dd6678`, `504aa4f`)**: Eliminated lazy-slice `drafts[k].item()` GPU stalls behind async `_predraft` (`1.63 ms → 0.0085 ms`), added single-pass GDN `"window"` speculation commits, compiled uniform batched DFlash2 (`4.20 → 3.17 ms`), skipped `(B, L, V)` `logsumexp` on greedy `M>=6` verify, and added opt-in singleton ragged emit + O(N) `RequestOutputCollector` drain (compressing host GAP to **1.2%–3.1%** of wall time).
- **`ContextCopy` Continuation Cursor, `M=512` Ladder & `B>1` Batched Unlock (`d40d3a2`, `1c2585b`, `4e5b889`)**: Added continuation cursor + `_DEEP_MATCH=512` tie-break (fixing 19× verbatim resets on multi-copy files), `15 → 63 → 255 → 511` ladder, `--no-cache` boundary-alignment guard, proven-verbatim fast re-entry, poor-copy backoff, and concave-floor `BatchPolicy` sweep pruning. Re-enabled `ContextCopy` for `B>1` block drafters with `BatchPolicy.inherit_shrunk` and batched uneven rollback up to `B4_d127`, driving `agentic_big` to **`2,119–2,229 tok/s`** and `c4_agentic` to **`825.4 tok/s`**.

> **Verification & Hardware Discipline**: Every patch passed full unit suites (**2,109 passed, 6 skipped, 0 failed** across 23 suites), canonical `per-m` `M=4` 0-ULP row-exact + `4/4` rollback parity, and `all_valid=True` end-to-end AST/edit checks. Approaches that lost on live M5 Max silicon were empirically rejected and never merged (elastic `b=12/16` DFlash2 `-0.91%`, 4-bit drafter `lm_head` `-0.6..1.6%` accept, `M=512` HC A8 verify `1.17%` argmax flips, built-in MTP head `0.70×` vs DFlash2, pos-0 micro-trees on 256-expert MoE, and 2/3-launch `uint4` HC at `M<=7`).

---

## Fork Quickstart

```bash
git clone https://github.com/adkeb/omlx-m5max-opt.git
cd omlx-m5max-opt

# Option A: Launch headless server using bundled oMLX.app Python runtime (no Xcode needed)
./scripts/start-qwen4-8bit-opt.sh

# Option B: Standard editable source install (requires full Xcode for native Metal kernels)
make install
omlx serve --model-dir ~/.omlx/models --port 8000
```

- **Full Engineering Report & Per-Op X-Ray Tables**: [`docs/m5-max-8bit-opt-report.md`](docs/m5-max-8bit-opt-report.md)
- **8-bit Uncensored Rank-2 APFS CoW Editor** (zero weight duplication, ~9.3 s on M5 Max GPU): [`scripts/edit_oq8e.py`](scripts/edit_oq8e.py)
- **Complete Commit & Diff View vs Upstream `jundot/omlx@7ddbe4b`**: [`upstream-main...main`](https://github.com/adkeb/omlx-m5max-opt/compare/upstream-main...main)

---

<!-- Upstream oMLX README preserved below -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 and Inkling 2). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2 |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
