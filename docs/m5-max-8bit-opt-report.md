# M5 Max 8-bit Bandwidth & Kernel Optimization Summary

- **Base Upstream**: `jundot/omlx@7ddbe4b` (includes `#6050`/`#6051`/`#6052`/`#6059`/`#6074`/`#6081`/`#6091`)
- **Optimized Head**: `ff06a2a` (10 commits over `7ddbe4b`, including PR `#6026` at `a585ef2`)
- **Target Hardware**: Apple M5 Max (`applegpu_g17s`, 40-core GPU, 128 GiB LPDDR5X-9600)
- **Measured Metal STREAM Peak**: **578.0 GB/s** idle cold-DRAM read (`94.1%` of 614.4 GB/s spec); BF16 NAX compute ceiling **~60 TFLOP/s**
- **Target Workload**: `Qwen4-35B-A3B-oQ8e-mtp` (58 GB 8-bit) + `DFlash2` (`block_size=8`, `verify_mode="adaptive"`, `a8_prefill_enabled=True`)

## 1. Commit Stack (`7ddbe4b..ff06a2a`)

1. `a585ef2` — PR `#6026`: extend `nax_skinny_qmm` to 8-bit `group_size=128` and `M=7..8` verify rows.
2. `9ae4766` — Unlock NAX non-row-exact verify (`M>=6`), sorted MoE (`M>16`), `_nax_rows_ok` (`rows>=E`), deferred GDN states (`M>32`), single-launch wide SDPA (`q_len>8`), and escalating `ContextCopy` (`15 -> 63 -> 127 -> 255`).
3. `89590c2` — Host/pipeline Wave 1: eager verify dispatch (`M<=512`), flush cadence tuning, fused Metal PLE (`_ngram_hash_kernel` + in-register 8-bit dequant, bit-exact), fast greedy argmax/rollback, shape-keyed compiled DFlash2, `DraftDepthController` cliff fix.
4. `1eaabd2` — Dense/GDN/QSA/HC Wave 1: `qsa_fast` `_NATIVE_MAIN_MIN_ROWS=2`, unified mixed `gs=64/128` GDN verify plan (`30/30` layers) + armed single-launch fused verify (`M=6..16`), `wasa_sk_qmm`, stacked QSA projections (`M>=17`), split-K NAX 81× HC (`M>=8`), `uint2` `row_exact_qmv`.
5. `8bdeea2` — MoE Wave 1: Split-K direct-register `uint4` A16 NAX routed+shared MoE (`omlx/patches/qwen35_moe_splitk_nax.py`, runtime shapes, zero live JIT stalls).
6. `2dd6678` — Host/pipeline Wave 2: single-pass GDN `"window"` commit (`commit_speculation`), bit-exact `conv_finish_res` (runtime `L`), batched `context+x` DFlash2 `project_kv`.
7. `504aa4f` — Host/pipeline Wave 3: eliminate `depth.py` lazy-slice `.item()` GPU stall behind async `_predraft`, opt-in singleton ragged emit in `Scheduler.step()`, and O(N) `RequestOutputCollector` drain (host GAP compressed to `1.2%–3.1%`).
8. `3676a9c` — MoE Wave 2: 0-ULP bit-exact expert-grouped verify `gate+up` (`M=5..10`), runtime-`M` `_window_down`, tuned `SK_NAX` `MIN_ROWS=11`.
9. `5a8ab94` — Dense Wave 2 (exact): sparse QSA rank-3/rank-2 fix in `VLMModelAdapter` + `language.py` (`3.45×` faster `10× QSA @ kv=3584`), bit-exact fused pending GDN partial-accept replay, tuned `wasa_sk` (`M<=128`) + stacked 8-bit `shared_expert`.
10. `ff06a2a` — Dense Wave 2 (`oq_a8`): wide-M native `oq_a8` hidden projections (`GDN>=96`, `QSA>=112`, armed non-row-exact hidden-only, never `lm_head`; 592/592 argmax match).

## 2. End-to-End 5-Workload Results (`9ae4766` → `ff06a2a`, Warm Pass-2)

All 5 workloads passed output/AST/edit validation (`all_valid=True`), with host GAP reduced to `1.5%–3.1%` of wall time:

| Workload | `9ae4766` | **`ff06a2a`** | Peak Observed | Gain |
|---|---:|---:|---:|---:|
| `prose_zh` | 103.5 tok/s | **124.8 tok/s** | 124.8 tok/s | **+20.6%** |
| `code_scratch` | 122.1 tok/s | **139.4 tok/s** | 152.1 tok/s (p1) | **+14.1%** |
| `json_struct` | 180.5 tok/s | **192.2 tok/s** | 204.2 tok/s (p1) | **+6.5%** |
| `agentic_edit` | 571.4 tok/s | **699.8 tok/s** | 795.4 tok/s | **+22.5%** |
| `agentic_big` (3,502 tok) | 756.4 tok/s | **1,193.6 tok/s** | **1,281.3 tok/s** | **+57.8%** |
| **5-Workload Geomean** | **250.45 tok/s** | **308.47 tok/s** | **312.04 tok/s** | **+23.2% (+24.6%)** |

## 3. Full-Model & Per-Component Bandwidth X-Ray (`kv_len = 1024`)

> Baseline `9ae4766` ran on an idle GPU (`578.0 GB/s` STREAM). Final `ff06a2a` ran under ~6–10% background GPU contention (live STREAM `518.4–542.0 GB/s`), so idle `ff06a2a` latencies are even lower. Normalized to live `542 GB/s` STREAM, `M=1..32` reaches **~68–72% of available hardware STREAM** end-to-end.

| M | `9ae4766` Idle | **`ff06a2a` Med (Min)** | Delta | %STRM (578 GB/s, Min) | Py Build | Rollback (old → full / part) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.30 ms | **10.20 (9.79) ms** | -1.0% | **62.2% (64.8%)** | 2.8 → 2.5 ms | 0.00 → 0.00 / 0.00 ms |
| 4 | 16.33 ms | **15.61 (15.22) ms** | **-4.5%** | **64.7% (66.3%)** | 4.0 → 3.1 ms | 1.10 → **0.38** / 0.92 ms |
| 8 | 22.09 ms | **21.08 (20.85) ms** | **-4.6%** | **63.2% (63.9%)** | 6.4 → 4.5 ms | 1.03 → **0.38** / 1.04 ms |
| 16 | 33.70 ms | **30.00 (29.62) ms** | **-11.0%** | **65.9% (66.7%)** | 5.1 → 5.2 ms | 1.13 → **0.37** / 0.90 ms |
| 32 | 46.43 ms | **38.29 (37.79) ms** | **-17.5%** | **66.4% (67.3%)** | 6.8 → 5.1 ms | 1.30 → **0.49** / 1.45 ms |
| 64 | 62.38 ms | **50.42 (49.95) ms** | **-19.2%** | **61.7% (62.3%)** | 11.3 → 7.2 ms | 2.33 → **0.48** / 2.18 ms |
| 128 | 92.40 ms | **72.96 (70.38) ms** | **-21.0%** | **52.3% (54.2%)** | 8.3 → 7.1 ms | 2.61 → **0.50** / 2.79 ms |
| 256 | — | **106.36 (104.90) ms** | `0.415 ms/tok` | **40.2% (40.8%)** | 6.0 ms | **0.44** / 5.24 ms |

### Pure GPU Component Breakdown (`ms`, % of 578 GB/s idle STREAM)

| M | 40× MoE (`9ae→ff0`, %STRM) | 30× GDN (`9ae→ff0`, %STRM) | 10× QSA @1k | 10× QSA @3.5k (sparse) | 81× HC | `lm_head` | 1× PLE (gpu/py) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.52→2.55 (84%, min 87%) | 2.44→**2.37 (86%)** | 0.85→0.88 | 1.97→2.04 | 1.29→**1.11** | 1.07→1.05 | .49/.31→**.35/.10** |
| 4 | 6.69→6.94 (85%, min 89%) | 3.19→**2.38 (86%)** | 1.23→**1.16** | 4.39→**3.29** (`r3=2.28`) | 1.78→**1.65** | 0.95→0.99 | .44/.26→**.30/.09** |
| 8 | 11.69→**10.49 (87%, min 88%)** | 3.54→**2.64 (78%)** | 1.00→0.99 | 6.58→**3.79** (`r3=3.44`) | 2.19→**1.97** (`min 1.62`) | 0.98→1.01 | .44/.26→**.33/.12** |
| 16 | 22.15→**18.35 (85%, min 86%)** | 3.56→**2.93 (70%)** | 1.35→1.38 | **11.56→3.35 (-8.21ms!)** | **3.90→2.08** (`min 1.80`) | 0.98→1.08 | .55/.30→**.37/.14** |
| 32 | 32.66→**25.48 (83%, min 84%)** | 5.29→**4.64 (44%)** | 1.94→2.06 | →**4.25** (`r3=4.20`) | **3.64→2.64** (`min 2.29`) | 1.10→1.12 | .49/.27→.50/**.17** |
| 64 | 44.59→**34.42 (78%, min 80%)** | 8.69→**7.18 (29%)** | **4.45→3.28** | 6.38→6.57 (`r3=5.99`) | **5.26→3.86** (`min 3.56`) | 1.54→1.77 | .71/.34→.71/**.16** |
| 128 | 55.87→**43.73 (77%, min 79%)** | 13.63→**11.20 (18%)** | **4.01→3.52** | 9.74→**9.19** (`min 8.13`) | **8.38→5.91** (`min 5.58`) | **4.22→3.51** | .97/.46→**.78/.14** |
| 256 | →**54.91 (70%, min 71%)** | →24.04 (compute) | →6.67 | — | →10.60 (compute) | →7.23 (compute) | →.89/.14 |

- `lm_head` hits **94–99.7% STREAM (542–576 GB/s)** at `M=4..16`.
- `40× MoE` hits **78–89% idle / ~85–94% live STREAM** (`sk_gate_up` hits 100–107% of linear gathered-expert STREAM, 520 GB/s @ `M=128`).
- `10× QSA @ kv=3584` drops **3.45×** at `M=16` (`-25.8%` full-model wall) and cuts `M=128` full wall by **-20.6%**.

## 4. Helper Scripts

- `scripts/start-qwen4-8bit-opt.sh` — Launches headless `omlx.cli serve` using this repo over the bundled `oMLX.app` Python runtime.
- `scripts/edit_oq8e.py` — Applies `OpenUncensored/Qwen4-35B-A3B-Uncensored` rank-2 `edit.safetensors` onto an APFS CoW copy of `Qwen4-35B-A3B-oQ8e-mtp` with BF16-native requantization (~9.3s on M5 Max GPU, ~7 GB physical delta, original untouched).
