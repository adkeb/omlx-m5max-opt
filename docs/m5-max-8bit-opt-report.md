# M5 Max 8-bit Bandwidth, Prefill, Cache & Speculative Decode Report

- **Base Upstream**: `jundot/omlx@7ddbe4b` (includes `#6050`/`#6051`/`#6052`/`#6059`/`#6074`/`#6081`/`#6091`)
- **Optimization Stack**: **26 gated commits** across Phase 1 (Bandwidth Roofline Push: `a585ef2..ff06a2a`) and Phase 2 (Prefill, Cache & Speculative Decode Push: `5a9f43c..fb33a1f`), 45 files changed (`+15.8k / -1.1k` LOC)
- **Target Hardware**: Apple M5 Max (`applegpu_g17s`, 40-core GPU, 128 GiB LPDDR5X-9600)
- **Measured Silicon Roofs**: Idle cold-DRAM Metal STREAM read **`578.0 GB/s`** (`94.1%` of `614.4 GB/s` spec); BF16 NAX **`~58–60 TFLOP/s`**; INT8 NAX **`106+ TOPS`** (`32×32×32`) / **`121.5 TOPS`** peak memory-backed
- **Target Workload**: `Qwen4-35B-A3B-oQ8e-mtp` (58 GB 8-bit) + `DFlash2` (`block_size=8`, `verify_mode="adaptive"`, `a8_prefill_enabled=True`)
- **Regression & Parity Gate**: **2,109 passed, 6 skipped, 0 failed** across 23 pytest suites; `M=4` 0-ULP row-exact + `4/4` canonical rollback parity; **`0 / 2,048`** greedy argmax flips on wide-`M` `lm_head` rescore; `all_valid=True` across all 3 pillars.

---

## 1. Executive Summary: Stock Upstream `jundot/omlx@7ddbe4b` → Final (`fb33a1f`)

All comparisons below use **stock upstream `jundot/omlx@7ddbe4b`** (with identical native compiled `.so/.metallib` Metal kernels) as the primary apples-to-apples baseline on the exact same 3-pillar + `per-m` harness.

| Pillar / Front | Key Metric | Upstream `jundot/omlx@7ddbe4b` | Phase-1 (`ff06a2a`) | **Final (`fb33a1f`)** | Speedup vs Upstream |
|---|---|---:|---:|---:|---:|
| **Per-`M` Verify (`M=128`)** | Armed verify latency (`%STREAM`) | `1,527.8 ms` (`2.0%`) | `65.33 ms` (`47.5%`) | **`57.83 ms` (`53.7%`)** | **`26.42×`** |
| **Per-`M` Verify (`M=64`)** | Armed verify latency (`%STREAM`) | `534.4 ms` (`4.5%`) | `47.62 ms` (`50.9%`) | **`41.81 ms` (`57.9%`)** | **`12.78×`** |
| **Per-`M` Verify (`M=32`)** | Armed verify latency (`%STREAM`) | `245.9 ms` (`7.4%`) | `34.54 ms` (`52.2%`) | **`29.61 ms` (`61.0%`)** | **`8.30×`** |
| **Per-`M` Verify (`M=16/8/1`)** | Armed verify latency | `62.9` / `36.7` / `13.1 ms` | `25.1` / `19.6` / `10.1 ms` | **`22.6` / `17.8` / `9.17 ms`** | **`2.78×` / `2.06×` / `1.43×`** |
| **Wide Verify (`M=512/1024`)** | Deferred-state wide verify | OOM / unusable | `1,919 ms` / OOM | **`133.2 ms` / `216–238 ms`** | **Unlocked (`3,843–4,734 tok/s`)** |
| **Pillar C: `agentic_big`** | 3,502-tok HTTP edit (`all_valid=True`) | `247.2 tok/s` (`14.17 s`) | `1,193.6 tok/s` | **`2,118.8 tok/s`** (`1.65 s`, dir `2,229`) | **`8.57×` HTTP (`9.02×` dir)** |
| **Pillar C: `agentic_edit`** | 1,906-tok HTTP edit (`all_valid=True`) | `225.4 tok/s` (`8.45 s`) | `699.8 tok/s` | **`815.1 tok/s`** | **`3.62×`** |
| **Pillar C: 5-Task Geomean** | HTTP Pass-2 geomean (`all_valid=True`) | `158.66 tok/s` | `308.47 tok/s` | **`366.95 tok/s`** | **`2.31×`** (`+131.3%`) |
| **Pillar C: Batched `c=4`** | `c4_agentic` / `c4_mixed` (HTTP) | `211.7` / `151.3 tok/s` | — | **`825.4` / `246.7 tok/s`** | **`3.90×` / `1.63×`** |
| **Pillar A: Cold Load & JIT** | Server cold load / 1st-req TTFT | `8.19 s` / `680 ms` | `8.51–9.08 s` / `806–1,110 ms` | **`3.72 s` / `190 ms`** (dir `3.91 s` / `127 ms`) | **`2.20×` / `3.58×`** |
| **Pillar A: Prefix Hit Fix** | `L=2048 HOT_SYS` / `L=8192 HOT_P75` | `0%` `450 ms` / `0%` `1,390 ms` | `0%` `470 ms` / `0%` `2,250 ms` | **`98.9%` `110 ms` / `74.6%` `450 ms`** | **`4.09×` / `3.09×` HTTP (`15.4×` dir)** |
| **Pillar A: Cache Restore** | `L=8192 HOT_MT` / 5-req SSD `reconstruct` / `SSD_MT` | `22.3 ms` / `145.2 ms` / `80 ms` | `19.3 ms` / `150.9 ms` / `90 ms` | **`6.2 ms` / `77.8 ms` / `50 ms`** | **`3.60×` Hot / `1.87×` SSD** |
| **Pillar B: Server Prefill** | HTTP 5-len geomean (`L=4096` / `8192` / `16384`) | `4,606` (`5,495` / `4,985` / `4,558`) | `4,131` (4-len cont.) | **`5,389`** (**`6,574` / `5,882` / `5,575`**) | **`1.17×–1.22×`** (w/ `block=2048`) |
| **Sparse QSA (`M=16@3.5k`)** | Above 2048 sparse budget | `80.36 ms` | `~35 ms` | **`30.80 ms`** | **`2.61×`** |

---

## 2. Full Commit Stack (26 Commits over `jundot/omlx@7ddbe4b`)

### Phase 1: Bandwidth Roofline & Host Pipeline (10 Commits)
1. `a585ef2` — PR `#6026`: extend `nax_skinny_qmm` to 8-bit `group_size=128` and `M=7..8` verify rows.
2. `9ae4766` — Unlock NAX non-row-exact verify (`M>=6`), sorted MoE (`M>16`), `_nax_rows_ok` (`rows>=E`), deferred GDN states (`M>32`), single-launch wide SDPA (`q_len>8`), and escalating `ContextCopy` (`15 -> 63 -> 127 -> 255`).
3. `89590c2` — Eager verify dispatch (`M<=512`), flush cadence tuning, fused Metal PLE (`_ngram_hash_kernel` + in-register 8-bit dequant, bit-exact), fast greedy argmax/rollback, shape-keyed compiled DFlash2, `DraftDepthController` cliff fix.
4. `1eaabd2` — `qsa_fast` `_NATIVE_MAIN_MIN_ROWS=2`, unified mixed `gs=64/128` GDN verify plan (`30/30` layers) + armed single-launch fused verify (`M=6..16`), `wasa_sk_qmm`, stacked QSA projections (`M>=17`), split-K NAX 81× HC (`M>=8`), `uint2` `row_exact_qmv`.
5. `8bdeea2` — Split-K direct-register `uint4` A16 NAX routed+shared MoE (`omlx/patches/qwen35_moe_splitk_nax.py`, runtime shapes, zero live JIT stalls).
6. `2dd6678` — Single-pass GDN `"window"` commit (`commit_speculation`), bit-exact `conv_finish_res` (runtime `L`), batched `context+x` DFlash2 `project_kv`.
7. `504aa4f` — Eliminate `depth.py` lazy-slice `.item()` GPU stall behind async `_predraft` (`1.63 ms -> 0.0085 ms`), opt-in singleton ragged emit in `Scheduler.step()`, and O(N) `RequestOutputCollector` drain (host GAP `1.2%–3.1%`).
8. `3676a9c` — 0-ULP bit-exact expert-grouped verify `gate+up` (`M=5..10`), runtime-`M` `_window_down`, tuned `SK_NAX` `MIN_ROWS=11`.
9. `5a8ab94` — Sparse QSA rank-3/rank-2 fix (`3.45×` faster `10× QSA @ kv=3584`), bit-exact fused pending GDN partial-accept replay, tuned `wasa_sk` (`M<=128`) + stacked 8-bit `shared_expert`.
10. `ff06a2a` — Wide-M native `oq_a8` hidden projections (`GDN>=96`, `QSA>=112`, armed non-row-exact hidden-only, never `lm_head`).

### Phase 2: Cold Load, Prefix/SSD Cache, INT8 NAX Prefill & Speculative Turbo (16 Commits)
11. `5a9f43c` — Unlock deferred-state wide verify up to `M=1024` (`_VERIFY_PREWORK_MAX_ROWS=1024`, `_EAGER_DISPATCH_VERIFY_MAX_ROWS=1024`, runtime `S_rt`, `record_window` for `S>32`).
12. `923c8d2` — Batched `mx.eval` + 8-thread GIL-releasing NumPy cache extract/restore, header-only parallel SSD scan (`4.6×`), split-GDN placeholder skip, non-blocking `F_RDADVISE` SSD warming, 1 MB coalesced writes.
13. `632cdb8` — Resident Qwen4 `2048`-token block grid (curing `<8192` 0% partial-prefix miss; `8192` kept only for MoE offload), Turn-1 substantial system-prefix capture (`>=512` chars), batched QSA `_reserve_prefill_capacity`.
14. `bff675b` — 2-query packed QSA sparse NAX attention for `GQA<=8` (`qsa_nax.py`, `worst_ulp <= 1.0`, `99.92%+` bit-exact).
15. `1557db2` — Pre-wired Metal limit (`_prewire_metal_limit`), deduplicated 4 GiB / 512-array `_fast_materialize_lazy_state`, overlapped CPU `load_processor` + background `F_RDADVISE`, immutable-vocab `_clone_tokenizer_for_thread` (`511 -> 2.3 ms`).
16. `ebe19e8` — Q8 A8 `gs=128` NAX GEMM (`oq_a8_qmm_staged`), 1-launch Stage A (`oq_a8_stage_a_fast`), fused GDN `norm_gate + SA128`, shared QSA/GDN Stage A, `gs=128` `shared_expert` MLP.
17. `d40d3a2` — `ContextCopy` continuation cursor (`_cursor`/`_last_proposed_end`), `_DEEP_MATCH=512` tie-break, `M=512` ladder (`15->63->255->511`), boundary-aware clamping preserving `_wide_streak`, `--no-cache` `_omlx_mtp_commit_align` guard.
18. `1c2585b` — Re-enable `B>1` `ContextCopy` for block drafters, skip greedy `(B,L,V)` `_logprobs` at `M>=6`, `BatchPolicy.inherit_shrunk` warm cohort shrink, compiled batched `DFlashDrafter._body`.
19. `3224fad` — Direct-scatter raw-to-presized `QSAKVCache`/`KVCache` restore, parallel pure-CPU zero-copy `_read_safetensors_raw`, bounded Hot-RAM GDN sidecar LRU.
20. `11cf5f7` — 1-launch natural Stage A (`omlx_a8_stage_a_nat`), `uint4` Q8 loads, fused `16×32×32` INT8 NAX MoE pair (`gate_up + SwiGLU + GS64 StageA` → contiguous `down_proj` reusing `(tiles, tile_count)` scan + adaptive `BM=64`).
21. `90a5289` — Zero-spill `uint4` K-permuted `32×32×32` INT8 NAX Q8A8 GEMM (`q8a8_nax_32`), zero-copy strided GDN/QSA fused Stage A, single-launch chunked GDN verify, and `B>1` uneven-accept batched deferred rollback (`_GATHERED_BATCH_MAX_QUERY=64`).
22. `4e5b889` — Lift `B>1` `ContextCopy` cap via batched uneven rollback (`B=4 -> 127` / `M=512`), proven-verbatim fast re-entry (`_proven_wide`), poor-copy backoff, concave-floor `BatchPolicy` sweep pruning.
23. `c61251c` — M5 NAX 3-stage register-resident-`S` chunked WY GDN prefill (`gated_delta_nax_chunked`, `C=64`, eliminating 134 MB/layer `S_all`, bit-exact chunk splits).
24. `f92c472` — Opt-in Q8 INT8-activation NAX hyper-connection prefill (`hc_prefill_nax.prefill_a8`, runtime `M` = 0 JIT storms, fail-closed fallback) across 81× HC blocks.
25. `c1dd9ff` — Zero-new-kernel routing of eligible dense Q8 prefill GEMMs (`K>=1024, N>=512`) to `q8a8_nax_32` + zero-copy fused QSA prefill `o_proj` (`X_IS_BHLD=1` on Chunk 0).
26. `fb33a1f` — 100%-exact-argmax wide-`M` (`M>=512`) `lm_head` A8 margin-rescore (`0/2,048` flips) + 3-line bit-exact non-verify multi-row `routed_verify_window` fallback (`M=2..10`).

---

## 3. Detailed Pillar-by-Pillar Benchmarks

### 3.1 Pillar A — Cold Load & Prefix/SSD Cache (Upstream `7ddbe4b` → `fb33a1f`)

| Scenario (HTTP Server Pillar A) | Upstream `7ddbe4b` | **Final (`fb33a1f`)** | Speedup vs Upstream |
|---|---:|---:|---:|
| Idle Server Cold Load (Pillar C) | `8.19 s` (`7.85–8.00 s` A/B) | **`3.72 s`** (direct `3.91 s`) | **`2.20×`** |
| 1st-Request Cold Metal JIT TTFT | `680 ms` (`first_req_wall 9.09 s`) | **`190 ms`** (`6.27 s`; dir `126.8 ms`) | **`3.58×`** |
| `L=2048` `HOT_SYS` (Turn-1 shared system) | `0.0%` hit / `450 ms` | **`98.9%` hit / `110 ms`** | **`4.09×`** |
| `L=2048` `HOT_MT` / `SSD_MT` | `140 ms` / `70 ms` | **`120 ms` / `50 ms`** | **`1.17×` / `1.40×`** |
| `L=8192` `HOT_P75` (75%-shared partial prefix) | `0.0%` hit / `1,390 ms` | **`74.6%` hit / `450 ms`** (dir `157 ms`) | **`3.09×` HTTP (`15.4×` dir)** |
| `L=8192` `HOT_SYS` / `HOT_MT` TTFT (`reconstruct`) | `200 ms` (`20.9`) / `180 ms` (`22.3 ms`) | **`100 ms` (`12.1`) / `120 ms` (`6.2 ms`)** | **`2.00×` / `1.50×` (`3.60×` restore)** |
| `L=8192` `SSD_SYS` / `SSD_MT` TTFT (5-req SSD `reconstruct`) | `110 ms` / `80 ms` (`145.2 ms` sum) | **`70 ms` / `50 ms` (`77.8 ms` sum)** | **`1.57×` / `1.60×` (`1.87×` restore, `30.4×` vs cold)** |

### 3.2 Pillar B — Prefill & Per-Component GPU Breakdown (`L=512..16384`)

| Prompt `L` | HTTP Server Upstream `7ddbe4b` (`step=8192`) | **HTTP Server `fb33a1f` (`block=2048`)** | Speedup vs Upstream | Direct Backbone (`fb33a1f`, peak) |
|---:|---:|---:|---:|---:|
| `512` | `2,992 tok/s` (`180 ms` TTFT) | **`3,443 tok/s`** (`150 ms` TTFT) | **`1.15×`** | `4,851 tok/s` (`105.5 ms`) |
| `2048` | `5,551 tok/s` (`370 ms` TTFT) | **`6,123 tok/s`** (`340 ms` TTFT) | **`1.10×`** | **`7,308 tok/s`** (pk `7,429`) |
| `4096` | `5,495 tok/s` (`750 ms` TTFT) | **`6,574 tok/s`** (`630 ms` TTFT) | **`1.20×`** | **`6,690 tok/s`** (pk `7,245`) |
| `8192` | `4,985 tok/s` (`1,650 ms` TTFT) | **`5,882 tok/s`** (`1,400 ms`, min `1,330`) | **`1.18×`** | **`6,133 tok/s`** (`1,336 ms`) |
| `16384` | `4,558 tok/s` (`3,600 ms` TTFT) | **`5,575 tok/s`** (`2,940 ms`, min `2,900`) | **`1.22×`** | **`5,947 tok/s`** (`2,755 ms`) |
| **5-Len Geomean** | **`4,606.1 tok/s`** | **`5,388.9 tok/s`** | **`1.17×`** | — |

`L=8192` Per-Component GPU Breakdown (`0b2fde3 → fb33a1f`, INT8 NAX coverage `98/520 → 510+/520`):
- **30× GDN**: `906.7 → 420.7 ms` (**2.16×**; recurrence `282.6 → 99.6 ms` **2.84×**, `norm_gate+out` `201.6 → 83.8 ms` **2.41×**)
- **40× MoE**: `705.6 → 442.1 ms` (**1.60×**; routed `559.8 → 345.9 ms` **1.62×**, `shared_expert` `109.6 → 52.1 ms` **2.10×**)
- **10× QSA**: `455.3 → 299.9 ms` (**1.52×**; `sdpa+sparse` `335.3 → 197.8 ms` **1.70×**)
- **81× HC**: `373.2 → 257.4 ms` (**1.45×**)

### 3.3 Pillar C — Per-`M` Armed Verify & DRAM Bandwidth (`578 GB/s` Idle STREAM)

| `M` | Upstream `7ddbe4b` (`%STR`) | Phase-1 `ff06a2a` (`%STR`) | **`fb33a1f` `med_ms` (`min`)** | **`eff_GB/s` (`%STR`)** | Speedup vs Upstream |
|---:|---:|---:|---:|---:|---:|
| **`1`** | `13.13` (`48.2%`) | `10.12` (`62.6%`) | **`9.17` (`9.06`)** | **`399.4` (`69.1%`)** | **`1.43×`** |
| **`4`** | `24.22` (`36.7%`) | `15.21` (`58.4%`) | **`13.58` (`13.51`)** | **`378.5` (`65.5%`)** | **`1.78×`** |
| **`8`** | `36.67` (`31.1%`) | `19.55` (`58.3%`) | **`17.82` (`17.76`)** | **`368.8` (`63.8%`)** | **`2.06×`** |
| **`16`** | `62.85` (`21.6%`) | `25.13` (`53.8%`) | **`22.57` (`22.30`)** | **`346.2` (`59.9%`)** | **`2.78×`** |
| **`32`** | `245.89` (`7.4%`) | `34.54` (`52.2%`) | **`29.61` (`28.71`)** | **`352.5` (`61.0%`)** | **`8.30×`** |
| **`64`** | `534.43` (`4.5%`) | `47.62` (`50.9%`) | **`41.81` (`39.97`)** | **`334.9` (`57.9%`)** | **`12.78×`** |
| **`128`** | `1,527.81` (`2.0%`) | `65.33` (`47.5%`) | **`57.83` (`57.06`)** | **`310.5` (`53.7%`)** | **`26.42×`** |
| **`256`** | OOM / unusable | `103.28` (`37.7%`) | **`86.02` (`84.13`)** | **`262.1` (`45.3%`)** | **Unlocked** |
| **`512`** | OOM / unusable | `1,919` *(32 GB)* | **`133.23` (`128.94`)** | **`203.1` (`35.1%`)** | **Unlocked (`3,843 tok/s`)** |
| **`1024`** | OOM / unusable | OOM | **`238.34` (`216.32`)** | **`134.6` (`23.3%`)** | **Unlocked (`4,734 tok/s`)** |
| **Sparse QSA** (`M=16@3.5k`) | `80.36 ms` | `~35 ms` | **`30.80 ms` (`30.54`)** | — | **`2.61×`** |

---

## 4. Helper Scripts

- [`scripts/start-qwen4-8bit-opt.sh`](../scripts/start-qwen4-8bit-opt.sh) — Launches headless `omlx.cli serve` using this repo over the bundled `oMLX.app` Python runtime.
- [`scripts/edit_oq8e.py`](../scripts/edit_oq8e.py) — Applies `OpenUncensored/Qwen4-35B-A3B-Uncensored` rank-2 `edit.safetensors` onto an APFS CoW copy of `Qwen4-35B-A3B-oQ8e-mtp` with BF16-native requantization (~9.3 s on M5 Max GPU, ~7 GB physical delta, original untouched).
