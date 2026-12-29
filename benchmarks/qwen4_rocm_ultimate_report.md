# Qwen4-35B-A3B (`UD-IQ2_XXS`) Ultimate ROCm Optimization Report

## Overall Winner & Daily Driver
- **Engine (`OVERALL_WIN`)**: `llama.cpp/build-rocm/bin/llama-server` (`b13747` / `6a1e889` + `fattn_rdna_patch.diff` + `pr34075_q4_sparse_patch.diff`)
- **Daily Context (`DAILY_CTX`)**: **`64K q8_0`** (`-c 65536 -ctk q8_0 -ctv q8_0`) with `--moe-cache-mib 3584`, `-b 2048 -ub 2048`, `GPU_ENABLE_WGP_MODE=0`, `-fa on`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `blk.40` on `ROCm0`, `--spec-type draft-mtp --spec-draft-n-max 2`
- **Launcher**: [run-qwen4.sh](file:///home/triadwoozie/Documents/LLM/run-qwen4.sh) (`./run-qwen4.sh [64k|32k|128k-q4|8k]`)
- **Kernel Health**: **0 new `amdgpu` or `nvme0n1` timeout/reset/fence events** across all runs in Phases 0–6.

## 1. Master Side-by-Side Table (Phases 1–5, `--temp 0 --seed 42` except `coding_full` live sampling)
| Run / Arm | Wall | Load | Short `tg` | Long `pp` / `tg` | Tool `tg` | `dio` / `rb` (GiB) | Peak GPU / RSS | Min `MemAvail` | Peak NVMe (`t1`/`t2`) | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `p1_1b` (`3584, ub=2048, f16 8K`) | `57.32 s` | `2.51 s` | `20.59` | `250.71` / `19.55` | `23.13` | `31.9` / `32.8` | `8,209` / `3,064` | `2,611` | `59.9 / 78.8 C` | Prior baseline |
| `p1_ub4096_3584` (`-b/ub 4096`) | ABORT | `4.53 s` | - | - | - | `-` / `1.7` | `8,601` / `2,895` | `3,755` | `45.9 / 52.9 C` | `SwapUsed +136.0 MiB` |
| `p1_ub4096_3072` (`-b/ub 4096`) | ABORT | `4.02 s` | - | - | - | `-` / `0.7` | `7,899` / `2,390` | `4,855` | `44.9 / 52.9 C` | `SwapUsed +135.3 MiB` |
| `upstream_win_hashes` (`8K f16`) | `57.06 s` | `2.51 s` | `20.44` | `249.14` / `20.36` | `23.99` | `32.0` / `32.8` | `7,960` / `3,057` | `4,393` | `54.9 / 74.8 C` | Hashes: `7b30...` / `bf54...` / `daf9...` |
| `p2b_pr34075_q4_8k` (`8K q4_0`) | `58.23 s` | `2.51 s` | `21.17` | `240.15` / `19.34` | `21.48` | `32.0` / `32.8` | **`7,815`** / `3,064` | **`4,432`** | `59.9 / 79.8 C` | PR `#34075` OK on HIP |
| `r1_cold` (`rdna-boosts`, `3584`) | ABORT | `9.54 s` | - | - | - | `-` / `11.8` | **`12,449`** / `432` | **`727`** | `58.9 / 76.8 C` | INCOMPATIBLE (see §2) |
| **`ctx_32k_f16`** (`32K f16`) | **`56.46 s`** | `3.02 s` | `20.47` | **`254.01`** / `20.07` | `23.20` | `-` / `34.5` | `8,706` / `3,129` | `3,623` | `59.9 / 79.8 C` | Exact hash match (`short`+`long`) |
| **`ctx_64k_q8`** (`64K q8_0`, **DAILY**) | `58.09 s` | `3.01 s` | `20.17` | `239.33` / **`20.45`** | `21.90` | `-` / `32.5` | `9,233` / `2,983` | `2,999` | `59.9 / 79.8 C` | Sweet spot for desktop headroom |
| `ctx_64k_f16` (`64K f16`) | `57.39 s` | `3.52 s` | `20.49` | `247.17` / `19.81` | `23.00` | `-` / `32.9` | `9,782` / `3,078` | `2,420` | `60.9 / 79.8 C` | Exact hash match (`short`+`long`) |
| `ctx_128k_q8` (`128K q8_0, 3584`) | ABORT | `5.20 s` | - | - | - | `-` / `1.2` | `11,148` / `2,565` | `1,494` | `55.9 / 67.8 C` | `MemAvailable < 1,500 MiB` |
| `ctx_128k_q4` (`128K q4_0`, PR `#34075`) | `59.69 s` | `3.52 s` | `21.06` | `219.37` / `20.54` | `23.84` | `-` / `32.9` | `10,545` / `2,813` | `1,715` | `59.9 / 79.8 C` | Usable tight max context |
| `ctx_256k_q4_smoke` (`256K q4_0`) | ABORT | `4.02 s` | - | - | - | `-` / `1.6` | `11,360` / `2,345` | `1,468` | `54.9 / 61.9 C` | `MemAvailable < 1,500 MiB` |
| `deep16k_32k_f16` (`16,950` tok) | `81.03 s` | `3.02 s` | - | `228.75` / `18.34` | - | `-` / `50.3` | `8,714` / `3,095` | `3,582` | `60.9 / 76.8 C` | Filled-prompt check |
| `deep16k_64k_q8` (`16,950` tok) | `82.52 s` | `2.52 s` | - | `225.09` / `17.62` | - | `-` / `50.2` | `9,243` / `3,141` | `2,970` | `60.9 / 77.8 C` | Only `-1.6%` pp / `-3.9%` tg vs `f16` |
| **`final_coding_64q8`** (`max=4096`, live) | **`193.31 s`** | `2.51 s` | - | `39.63` / **`21.51`** | - | `42.1` / `43.1` | `9,183` / `3,342` | `3,051` | `64.8 / 83.8 C` | **`96.63%` hit rate**, `54.5%` MTP accept |

## 2. Explicit Verdict: `rdna-boosts` vs Patched Upstream `b13747` on `gfx1035`
- **Verdict**: **`stew675/llama-cpp-rdna-boosts` (`v20-96585a55b-r679`) is FAIL / INCOMPATIBLE** for streaming `Qwen4-35B-A3B` on this `14.5 GiB` RAM `gfx1035` APU.
- **Exact reasons**:
  1. Build failed initially under Clang 20.0.0 `gfx1030` on `unary.cu` (`op_step`: `bf16 = uint_to_fp(i1)`), fixed via [rdna_boosts_unary_opstep.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/rdna_boosts_unary_opstep.diff).
  2. At runtime, `set_host_experts_umem` **hard-refuses `-cmoe` / `-ncmoe` / host-resident MoE experts on integrated GPUs**, ignoring `--moe-cache-mib 3584` and forcing all `8.67 GiB` of experts into GTT (`12,118.4 MiB` GTT / `12,449.4 MiB` total GPU), crashing `MemAvailable` to **`726.6 MiB`** before `/health`.
  3. Its alternative GTT expert store (`-lme`) requires raising `RLIMIT_MEMLOCK` (currently `8.0 MiB`).
- **Winner**: **`ROCM_PATCHED_WIN` (`llama.cpp/build-rocm/`)** wins by default and delivers `20–25 tok/s` decode, `225–254 tok/s` prefill, and `96.6%` MoE cache hit rate strictly inside safe RAM/thermal margins.

## 3. Ported Diffs / Commits Manifest
- **Kept**:
  - [fattn_rdna_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_rdna_patch.diff): `fattn-tile.cuh` `DKQ=256, DV=256` `nthreads: 256 -> 128` (fixed `fattn-common.cuh:953` assert, `+43.8%` long-ctx decode, `-319 MiB` peak GPU).
  - [pr34075_q4_sparse_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/pr34075_q4_sparse_patch.diff): upstream PR `#34075` `dequantize_block_q4_0_f16_rows_cuda` in `convert.cu` (compiled cleanly on first try, unlocked `CTX-128Q4` at `10.5 GiB` GPU / `219 tok/s` pp).
- **Saved / Reverted / Skipped**:
  - [fattn_nbatchk_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_nbatchk_patch.diff): reverted (`+5.89 s` wall regression).
  - [rdna_boosts_unary_opstep.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/rdna_boosts_unary_opstep.diff): saved for reference (only needed for the deleted `rdna-boosts` tree).
  - `--spec-draft-mtp-vocab` (2A), `u/bhones` patches (2C), and `moe_prefill_patch` (2D): skipped after `pr34075` + `rdna-boosts` bake-off since `build-rocm` already hits `20–25 tok/s` / `96.6%` hit rate cleanly without altering greedy outputs.

## 4. Phase 0 Diagnosis (Summary)
- `powerprofilesctl`: `performance` | DPM: `auto` | BIOS UMA: `512 MiB` VRAM, `12,288 MiB` GTT, `14,477 MiB` OS RAM.
- Long `pp` dip (`250.71 -> 240.51 -> 229.36`) from `3584 -> 4096 -> 4608 MiB`: growing the cache pushed peak GPU (`8.2 -> 9.3 GiB`) and `SwapUsed` (`1.3 -> 2.3 GiB`), adding shared LPDDR5 / GTT page-table contention alongside `copy_experts()` traffic.
- `llama_moe_cache` prefill re-read mechanism: `copy_experts()` only reads cache hits on `ubatch > 8`; cold misses are streamed via `reader->upload()` and discarded every ubatch. Raising `-ub` from `512 -> 2048` cut `direct I/O` by `43.7%`.

## 5. Final `coding_full` Verification (`64K q8_0`, `3584 MiB`, live sampling, `max_tokens=4096`)
- **Throughput**: **`21.51 tok/s`** sustained (`193.31 s` wall, vs `14.02 tok/s` / `294.97 s` on earlier `2048 MiB / -fa off` — **`+53.4%` faster**, **`-101.66 s`**).
- **MoE Cache**: **`96.63%` hit rate** (`1,217,409` hits / `42,439` misses; `6` layers / `832` slots borrowed).
- **MTP Accept**: `2,135 / 3,920` (**`54.5%`**, `~2.09` tok/step).
- **Thermals & Memory**: `9,183.3 MiB` GPU | `3,051.3 MiB` Min `MemAvailable` | **`64.8 / 83.8 C`** NVMe (`-3.0 C` cooler than earlier `86.8 C`).
- **`rustc --edition 2021` check**: Zero looping; truncated inside `#[cfg(test)]` due to `max_tokens=4096` (`unclosed delimiter`). Library body had 2-bit quant compile slips (`Slot` missing `prev`/`next` fields, `evicted` double-`Option`, `capacity_bound()` typo). Saved full output to [qwen4_rocm_final_coding.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_final_coding.json).

## 6. Cleanup Manifest & Launch Script
- **Deleted** (`~2.04 GiB` freed):
  - `build-rdna-boosts/` (`868M`)
  - `llama.cpp-rdna-boosts/` (`330M`)
  - `rdna-boosts-patches/` (`452M`)
  - `llama.cpp/build/` (`434M`, old unused Vulkan build)
  - `/tmp/pr34075.diff` (copied to `benchmarks/pr34075_q4_sparse_patch.diff`)
- **`df -h /home`**: `338G used / 74G avail (83%)` -> **`337G used / 75G avail (82%)`**
- **Preserved**: `~/models/qwen4/*.gguf`, `run-qwen4.sh`, `llama.cpp/build-rocm/bin/llama-server` (verified via `ldd`), `benchmarks/*.md`, `benchmarks/*.diff`, `benchmarks/*coding*.json`.
- **Usage**:
  - `./run-qwen4.sh` (defaults to `64k` `q8_0` KV)
  - `./run-qwen4.sh 32k` (`f16` KV)
  - `./run-qwen4.sh 128k-q4` (`q4_0` KV via PR `#34075`)
  - `./run-qwen4.sh 8k` (`f16` KV)
- **Untested future ideas**:
  1. Port `--spec-draft-mtp-vocab` cleanly to `b13747` for faster MTP draft head matmul on `248K` vocab.
  2. Test `UD-IQ3_XXS` or higher quant if disk/RAM permits (to eliminate 2-bit Rust syntax slips).
