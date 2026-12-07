# M5 Max 8-bit Bandwidth, Prefill, Cache & Speculative Decode Report

- **Base Upstream**: `jundot/omlx@7ddbe4b` (includes `#6050`/`#6051`/`#6052`/`#6059`/`#6074`/`#6081`/`#6091`)
- **Optimization Stack**: **26 gated commits** across Phase 1 (Bandwidth Roofline Push: `a585ef2..ff06a2a`) and Phase 2 (Prefill, Cache & Speculative Decode Push: `5a9f43c..fb33a1f`), 45 files changed (`+15.8k / -1.1k` LOC)
- **Target Hardware**: Apple M5 Max (`applegpu_g17s`, 40-core GPU, 128 GiB LPDDR5X-9600)
- **Measured Silicon Roofs**: Idle cold-DRAM Metal STREAM read **`578.0 GB/s`** (`94.1%` of `614.4 GB/s` spec); BF16 NAX **`~58–60 TFLOP/s`**; INT8 NAX **`106+ TOPS`** (`32×32×32`) / **`121.5 TOPS`** peak memory-backed
- **Target Workload**: `Qwen4-35B-A3B-oQ8e-mtp` (58 GB 8-bit) + `DFlash2` (`block_size=8`, `verify_mode="adaptive"`, `a8_prefill_enabled=True`)
- **Regression & Parity Gate**: **2,109 passed, 6 skipped, 0 failed** across 23 pytest suites; `M=4` 0-ULP row-exact + `4/4` canonical rollback parity; **`0 / 2,048`** greedy argmax flips on wide-`M` `lm_head` rescore; `all_valid=True` across all 3 pillars.

---

## 1. Executive Summary (`9ae4766` → `ff06a2a` → `fb33a1f`)

| Pillar / Front | Key Metric | Baseline (`0b2fde3` / `ff06a2a`) | **Final (`fb33a1f`)** | Improvement |
|---|---|---:|---:|---:|
| **Pillar A: Cold Load** | Direct engine + DFlash2 cold load | `8,514.7 ms` (srv `9,080 ms`) | **`3,905.1 ms`** (srv **`3,720 ms`** idle) | **`2.18×–2.44×`** |
| **Pillar A: Metal JIT** | 1st-request cold TTFT (`short`) | `806.0 ms` (srv `1,110 ms`) | **`126.8 ms`** (srv **`190 ms`**) | **`5.84×–6.36×`** |
| **Pillar A: Partial Prefix** | `L=8192` 75%-shared (`6,144/8,192`) | `0%` / `2,423 ms` (srv `2,250 ms`) | **`99%` / `157.1 ms`** (srv `74.6%` / **`450 ms`**) | **`15.4×` direct / `5.0×` srv** |
| **Pillar A: Prefix I/O** | `L=8192` SSD `reconstruct` / `SSD_MT` TTFT | `34.9 ms` / `90–151 ms` (`1,740+ ms` cold) | **`12.9 ms`** / **`50 ms`** srv | **`2.71×` restore (`34.8×` vs cold)** |
| **Pillar B: A8 Coverage** | Live INT8 NAX matmul hits @ `L=2048` | `98 / 520` (`387` dense + `40` down BF16) | **`510+ / 520`** (`0` routed down BF16) | **`98%+` INT8 NAX** |
| **Pillar B: Direct PP** | `L=2048` / `4096` / `8192` / `16384` | `3,681` / `3,577` / `3,355` / `3,208 tok/s` | **`7,308` / `6,690` / `6,133` / `5,947 tok/s`** | **`1.83×–1.99×`** (pk **`7,429`**) |
| **Pillar B: Server PP** | HTTP 4-len (`512..8192`) / 5-len geomean | `4,131.2 tok/s` (`step=8192`) | **`5,343.0`** / **`5,388.9 tok/s`** (`step=2048`) | **`+29.3%`** (`+54.9%` @ 4k) |
| **Pillar C: 5-Task Decode** | HTTP Pass-2 5-workload geomean | `308.47` P1 (`250.45` @ `9ae4766`) | **`366.95 tok/s`** | **`+19.0%` vs P1 (`+46.5%` vs `9ae`)** |
| **Pillar C: Long Edit** | `agentic_big` (3,502 tok, AST+edit OK) | `1,193.6` srv / `784.6` dir (`53–79` cyc) | **`2,118.8–2,143.3` srv / `2,228.9` dir (`12–20` cyc)** | **`1.78×–2.84×`** (`~20×` single-tok) |
| **Pillar C: Batched `c=4`** | `c4_agentic` / `c4_mixed` aggregate | `384.6` dir (CC off) / `166.3` srv | **`825.4` srv (`726.0` dir) / `246.7` srv** | **`1.89×–2.15×` / `+48.3%`** |
| **Per-`M` Armed Verify** | `M=1` / `M=8` / `M=128` / `M=512` / `M=1024` | `10.12` / `19.55` / `65.33` / `1,919` / OOM | **`9.17` / `17.82` / `57.83` / `133.23` / `238.34 ms`** | **`69.1% STR` @ M=1; `14.4×` @ M=512** |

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

### 3.1 Pillar A — Cold Load & Prefix/SSD Cache (`0b2fde3` → `fb33a1f`)

| Scenario | Baseline (`0b2fde3`) | **Final (`fb33a1f`)** | Speedup |
|---|---:|---:|---:|
| Direct Cold Load (`materialize` / `moe_fusion` / `deepcopy`) | `8,515 ms` (`5.72s` / `1.18s` / `511 ms`) | **`3,905 ms`** (`2.80s` / `0.62s` / **`2.3 ms`**) | **`2.18×`** (`deepcopy 221×`) |
| 1st-Forward Cold JIT TTFT (direct / HTTP server) | `806 ms` / `1,110 ms` | **`126.8 ms` / `190 ms`** | **`6.36×` / `5.84×`** |
| `L=2048` Server `HOT_SYS` / `HOT_MT` | `0.0%` `470 ms` / `97.0%` `170 ms` | **`98.9%` `110 ms` / `97.0%` `120 ms`** | **`4.27×` / `1.42×`** |
| `L=8192` Direct 75%-Shared Prefix (`6,144/8,192`) | `0%` / `2,423.3 ms` | **`99.0%` / `157.1 ms`** | **`15.43×`** |
| `L=8192` Server `HOT_P75` / `HOT_SYS` / `HOT_MT` | `0%` `2,250` / `170` / `150 ms` | **`74.6%` `450` / `100` / `120 ms`** | **`5.0×` / `1.70×` / `1.25×`** |
| `L=8192` Direct Hot `reconstruct` / `store` / `ssd_flush` | `19.3` / `65.3` / `93.2 ms` | **`8.2` / `14.3` / `30.4 ms`** | **`2.37×` / `4.55×` / `3.07×`** |
| `L=8192` Direct SSD `reconstruct` / Server `SSD_MT` TTFT | `34.9 ms` / `90 ms` (`1,740+ ms` cold) | **`12.9 ms` / `50 ms`** | **`2.71×` (`34.8×` vs cold)** |

### 3.2 Pillar B — Prefill & Per-Component GPU Breakdown (`L=512..16384`)

| Prompt `L` | Direct Backbone (`0b2fde3 → fb33a1f`, peak) | HTTP Server Idle (`fb33a1f`, `block=2048`) |
|---:|---:|---:|
| `512` | `4,217 → 4,851 tok/s` (`1.15×`, `105.5 ms`) | **`3,443 tok/s`** (`150 ms` TTFT, `+20.3%`) |
| `2048` | `3,681 → 7,308 tok/s` (pk **`7,429`**, `1.99×`) | **`6,123 tok/s`** (`340 ms` TTFT, `+12.3%`) |
| `4096` | `3,577 → 6,690 tok/s` (pk **`7,245`**, `1.87×`) | **`6,574 tok/s`** (`630 ms` TTFT, **`+54.9%`**) |
| `8192` | `3,355 → 6,133 tok/s` (`1.83×`, `1,336 ms`) | **`5,882 tok/s`** (pk `6,300`, `1,330–1,400 ms`, `+33.7%`) |
| `16384` | `3,208 → 5,947 tok/s` (`1.85×`, `2,755 ms`) | **`5,575 tok/s`** (`2,900–2,940 ms`; 5-len geomean **`5,388.9`**) |

`L=8192` Per-Component GPU Breakdown (`0b2fde3 → fb33a1f`):
- **30× GDN**: `906.7 → 420.7 ms` (**2.16×**; recurrence `282.6 → 99.6 ms` **2.84×**, `norm_gate+out` `201.6 → 83.8 ms` **2.41×**)
- **40× MoE**: `705.6 → 442.1 ms` (**1.60×**; routed `559.8 → 345.9 ms` **1.62×**, `shared_expert` `109.6 → 52.1 ms` **2.10×**)
- **10× QSA**: `455.3 → 299.9 ms` (**1.52×**; `sdpa+sparse` `335.3 → 197.8 ms` **1.70×**)
- **81× HC**: `373.2 → 257.4 ms` (**1.45×**)

### 3.3 Pillar C — Per-`M` Armed Verify & DRAM Bandwidth (`578 GB/s` Idle STREAM)

| `M` | `9ae4766` `med_ms` (`%STR`) | `ff06a2a` `med_ms` (`%STR`) | **`fb33a1f` `med_ms` (`min`)** | **`eff_GB/s` (`%STR`)** | **`ms/tok` (ceiling)** |
|---:|---:|---:|---:|---:|---:|
| **`1`** | `12.31` (`51.5%`) | `10.12` (`62.6%`) | **`9.17` (`9.06`)** | **`399.4` (`69.1%`)** | `9.17` (`109 tok/s`) |
| **`4`** | `16.71` (`53.2%`) | `15.21` (`58.4%`) | **`13.58` (`13.51`)** | **`378.5` (`65.5%`)** | `3.40` (`295 tok/s`) |
| **`8`** | `22.55` (`50.8%`) | `19.55` (`58.3%`) | **`17.82` (`17.76`)** | **`368.8` (`63.8%`)** | `2.23` (`449 tok/s`) |
| **`16`** | `31.94` (`42.6%`) | `25.13` (`53.8%`) | **`22.57` (`22.30`)** | **`346.2` (`59.9%`)** | `1.41` (`709 tok/s`) |
| **`32`** | `43.18` (`42.0%`) | `34.54` (`52.2%`) | **`29.61` (`28.71`)** | **`352.5` (`61.0%`)** | `0.93` (`1,081 tok/s`) |
| **`64`** | `58.96` (`40.9%`) | `47.62` (`50.9%`) | **`41.81` (`39.97`)** | **`334.9` (`57.9%`)** | `0.65` (`1,531 tok/s`) |
| **`128`** | `92.08` (`33.4%`) | `65.33` (`47.5%`) | **`57.83` (`57.06`)** | **`310.5` (`53.7%`)** | `0.45` (`2,213 tok/s`) |
| **`256`** | — | `103.28` (`37.7%`) | **`86.02` (`84.13`)** | **`262.1` (`45.3%`)** | `0.34` (`2,976 tok/s`) |
| **`512`** | OOM | `1,919` *(32 GB)* | **`133.23` (`128.94`)** | **`203.1` (`35.1%`)** | `0.26` (**`3,843 tok/s`**) |
| **`1024`** | OOM | OOM | **`238.34` (`216.32`)** | **`134.6` (`23.3%`)** | `0.23` (**`4,296–4,734 tok/s`**) |

---

## 4. Helper Scripts

- [`scripts/start-qwen4-8bit-opt.sh`](../scripts/start-qwen4-8bit-opt.sh) — Launches headless `omlx.cli serve` using this repo over the bundled `oMLX.app` Python runtime.
- [`scripts/edit_oq8e.py`](../scripts/edit_oq8e.py) — Applies `OpenUncensored/Qwen4-35B-A3B-Uncensored` rank-2 `edit.safetensors` onto an APFS CoW copy of `Qwen4-35B-A3B-oQ8e-mtp` with BF16-native requantization (~9.3 s on M5 Max GPU, ~7 GB physical delta, original untouched).
