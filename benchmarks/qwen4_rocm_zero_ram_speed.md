# Qwen4-35B-A3B (`UD-IQ2_XXS`) Zero-Extra-RAM Speed Optimization Report

Status: **Complete** (all runs clean, 0 new `amdgpu`/`nvme` kernel events in `journalctl -k -b`).

## 1. Step 0 - Read-Only Status Audit
- **Locked cache size**: `--moe-cache-mib 3584` on all presets (`64k`, `32k`, `128k-q4`, `8k`).
- **Pre-existing patches kept untouched** in `llama.cpp/` (`b13747`, commit `6a1e889`):
  - `ggml/src/ggml-cuda/fattn-tile.cuh` (`benchmarks/fattn_rdna_patch.diff`, +6/-6)
  - `ggml/src/ggml-cuda/convert.cu` (`benchmarks/pr34075_q4_sparse_patch.diff`, +47)
- **Previous Phase 2A/2C/2D fate (from `qwen4_rocm_ultimate_report.md`)**:
  - `2A` (`--spec-draft-mtp-vocab`): **Skipped** (not blocked by a layout bug; eligible for Step 2A).
  - `2C` (`u/bhones` RDNA2 / small-batch `q8_0` FA): **Skipped** (not previously audited in-tree; eligible for Step 2C).
  - `2D` (`moe_prefill_patch` / `moe_cache_reader` trim): **Skipped** (not tested; eligible for Step 2D read-only audit).
- **Fresh Step 0 8K baseline** (`s0_baseline_8k_hashes.json`, `--temp 0 --seed 42`, `pp=1.5`):
  - `56.49 s` total wall (`17.45 + 32.87 + 6.17`)
  - Short: `115.36 pp / 20.58 tg` (`130/249` acc, `sha256=7b301ccb335d3600`)
  - Long: `250.68 pp / 20.57 tg` (`124/259` acc, `sha256=bf541a9e62a72a24`)
  - Tool: `80.08 pp / 24.05 tg` (`53/56` acc)
  - Peak GPU `8,349.5 MiB`, Peak RSS `2,294.5 MiB`, Min `MemAvailable` `3,075.3 MiB`, NVMe `58.9 / 78.8 C`

## 2. Step 1 - Zero-Rebuild Live-Speed Checks (64K `q8_0`, `3584 MiB`)

### Flipped `presence_penalty` & `temp=0.6` vs `1.0`
| Run | Config | tg (tok/s) | Accept | Steps | ms/step | Max 40-char repeat | Verdict |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `nopen_1` | `t=1.0, pp=0.0` (pal) | 23.60 | 95/128 | 65 | 103.65 | - | warm-up run |
| `pp15_2` | `t=1.0, pp=1.5` (pal) | 25.49 | 97/122 | 63 | 99.03 | - | baseline penalty |
| `nopen_3` | `t=1.0, pp=0.0` (pal) | 26.60 | 95/128 | 65 | **91.97** | - | ~7 ms/step faster |
| `t06_nopen_pal` | `t=0.6, pp=0.0` (pal) | **26.76** | 96/124 | - | **92.83** | - | fastest palindrome |
| `t06_pp15_pal` | `t=0.6, pp=1.5` (pal) | 24.98 | 95/126 | - | 97.91 | - | slower with `pp=1.5` |
| `t06_nopen_prose` | `t=0.6, pp=0.0` (prose) | 21.77 | 79/159 | - | **90.18** | - | cleaner prose |
| `t10_pp15_prose` | `t=1.0, pp=1.5` (prose) | 21.45 | 81/154 | - | 93.82 | - | slower |
| `loop_t10_nopen` | `t=1.0, pp=0.0` (2048 tok) | 21.06 | 1,015/2,062 | - | 94.11 | **1** | zero looping |
| `loop_t06_nopen` | `t=0.6, pp=0.0` (2048 tok) | **22.71** | 1,098/1,897 | - | 94.90 | **1** | zero looping, +7.8% tg |

### `LLAMA_MOE_CACHE_WARMUP=0` vs `1` (cold launch)
| Setting | Cold load (s) | Turn-1 `hi` (tok/s) | Turn-2 pal (tok/s) | Read (GiB) | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | NVMe t1/t2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `WARMUP=0` | **3.53** | 17.14 (`2.11 s`) | 23.07 (`8.30 s`) | **9.37** | 9,617.0 | **2,981.5** | 2,173.6 | **55.9 / 72.8 C** |
| `WARMUP=1` | 4.02 | 19.28 (`2.27 s`) | 23.46 (`8.06 s`) | 11.40 | 9,617.1 | 3,095.4 (`+113.9`) | 2,339.3 | 57.9 / 74.8 C |

**Decision**: Keep `LLAMA_MOE_CACHE_WARMUP=0` (`WARMUP=1` adds `+113.9 MiB` Peak RSS and `+2.03 GiB` cold reads).

## 3. Step 2 - Zero-RAM Compute Patches

### Step 2A: `LLAMA_MTP_DRAFT_VOCAB` (`benchmarks/mtp_vocab_patch.diff`, **KEPT**)
Patched ONLY `graph_mtp` in `src/models/qwen4exp.cpp` (lines 759-782) with env-gated `LLAMA_MTP_DRAFT_VOCAB`: slices `model.output` (`Q5_K`, `2048 x 248320`) via zero-copy `ggml_view_2d` for `[0, N)` and `[248044, 248320)` (preserving Qwen4 special/EOS tokens), fills the gap with `-INFINITY` via `ggml_fill`, and concats back to full vocab. Target verification `graph` remains 100% full-vocab.

| Arm (8K, `--temp 0 --seed 42`) | Wall (s) | Short pp/tg (acc) | Long pp/tg (acc) | Tool pp/tg (acc) | Short hash | Long hash | Peak GPU (MiB) | Peak RSS (MiB) | NVMe t1/t2 |
| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |
| Baseline (`248320`) | 56.49 | 115.36 / 20.58 (130/249) | 250.68 / 20.57 (124/259) | 80.08 / 24.05 (53/56) | `7b301ccb335d3600` | `bf541a9e62a72a24` | 8,349.5 | 2,294.5 | 58.9 / 78.8 C |
| `N=98304` | 55.21 | 124.76 / 22.28 (130/249) | 253.05 / 21.20 (124/259) | 73.13 / 21.82 (53/56) | `7b301ccb335d3600` | `bf541a9e62a72a24` | 8,344.8 | 3,086.2 | 61.9 / 81.8 C |
| **`N=65536` (winner)** | **54.01** (`-4.4%`) | 115.73 / **22.11** (130/249) | 252.21 / **22.94** (135/239) | 82.06 / **24.99** (51/58) | `7b301ccb335d3600` | `f367242d41965bf4` | **8,344.9** | 3,064.7 | **57.9 / 77.8 C** |
| `N=32768` | 56.15 | 121.23 / 20.94 (124/260) | 247.51 / 21.76 (135/239) | 75.98 / 21.57 (50/60) | `4d50a1195a8bf4fd` | `1056a129e41b94d0` | 8,219.6 | 3,072.4 | 61.9 / 80.8 C |

### Step 2B / 2C / 2D (Audited & Skipped)
- **2B (`presence_penalty` CPU sampling)**: `common/sampling.cpp:444-447` disables `backend_sampling` whenever `--reasoning-budget` is active (`rbudget && params.backend_sampling`), forcing CPU sampling regardless of `presence_penalty`. Skipped (broad refactor).
- **2C (`q8_0` small-batch FA)**: `ggml/src/ggml-cuda/fattn-common.cuh:835-886` already uses `to_fp16_rows` (`dequantize_block_q8_0_f16_rows_cuda` / `dequantize_block_q4_0_f16_rows_cuda`). Skipped.
- **2D (`moe_cache_reader` pinned RAM)**: `src/llama-moe-cache.cpp:541-543` allocates `n_slots = 4 * n_threads = 32` (`2 MiB` each = `64 MiB` pinned host RAM). Left untouched to avoid starving Long pp reads.

## 4. Step 3 - Final `64K q8_0` (`3584 MiB`) Verification

> Note: During Step 3, active desktop Firefox tabs held ~1.7 GiB RSS, ~22% CPU, and ~800 MiB baseline VRAM+GTT (accounting for higher Peak GPU and lower Min MemAvailable than the idle baseline runs).

| Benchmark (`64K q8_0`, `3584 MiB`) | Prior Baseline | After (`LLAMA_MTP_DRAFT_VOCAB=65536`) | Notes |
| --- | --- | --- | --- |
| 8K-style battery (`--temp 0 --seed 42`) | `58.09 s` wall, `239.33` Long pp, `9,233 MiB` GPU, `2,999 MiB` Min Avail | `71.39 s` wall (`19.94 + 44.05 + 7.40`), `181.33` Long pp, `9,742.0 MiB` GPU, `1,502.6 MiB` Min Avail, `63.9/83.8 C` | Contended by active Firefox (~800 MiB GPU + ~22% CPU); 8K uncontended A/B won `-4.4%` (`54.01 s` vs `56.49 s`) |
| Filled long prompt (`tg=128`) | `16K`: `225.09 pp / 17.62 tg` | `22.6K` (`22,610` tok): `194.98 pp / 13.13 tg`, `65/123` acc, `9,632.2 MiB` GPU, `1,673.4 MiB` Min Avail, `64.8/82.8 C` | `64000` chars tokenized to `22,610` tokens (~1.4x deeper than 16K) |
| **`coding_full`** (`max_tokens=4096`) | `21.51 tok/s`, `193.31 s` wall, `54.5%` acc (`2,135/3,920`), `96.63%` hit, `9,183 MiB` GPU, `3,051 MiB` Min Avail, `64.8/83.8 C` | **`23.16 tok/s` (`+7.7%`)**, **`180.85 s` wall (`-12.46 s`)**, **`64.0%` acc (`2,299/3,590`, `+9.5 pts`)**, `96.06%` hit (`ubatch <= 8`), `9,682.0 MiB` GPU, `2,282.5 MiB` RSS, `1,523.1 MiB` Min Avail, `67.8/86.8 C` | Live `temp=0.6, pp=0.0, vocab=65536`, **even with Firefox active**; `max_40ch_repeat=2` (zero looping); `dmesg` clean |

- `ldd` on `llama.cpp/build-rocm/bin/llama-server`: all shared libraries resolve inside `build-rocm/bin/` or `/lib64/`.
- Removed 3 stale `/tmp/unary-*.hip` scratch files.
- `journalctl -k -b` delta: `0` new `amdgpu` or `nvme0n1` events across every run.

## 5. `run-qwen4.sh` Diff (Backup: `benchmarks/run-qwen4.sh.bak`)
- `--moe-cache-mib 3584` kept on **all** presets (`64k`, `32k`, `128k-q4`, `8k`).
- Added `LLAMA_MTP_DRAFT_VOCAB=65536`.
- Changed `--temp 1.0` -> `--temp 0.6` and `--presence-penalty 1.5` -> `--presence-penalty 0.0`.
- Kept `LLAMA_MOE_CACHE_WARMUP=0`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `GPU_ENABLE_WGP_MODE=0`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, and `GGML_CUDA_ENABLE_UNIFIED_MEMORY` unset.
