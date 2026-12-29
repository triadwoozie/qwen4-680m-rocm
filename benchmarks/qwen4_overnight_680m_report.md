# Qwen4-35B-A3B Overnight 680M + SN5000S Optimization Report

Status: Phase 0-1 complete, starting Phase 2 (Qwen4 self-authoring benchmark at MAX reasoning).

## Phase 0 - Setup, Backups & Baseline
- **Branch**: `exp/680m-ssd-overnight` off `6a1e889f728c662bff50916d71152465b059c69f` (with baseline patches `convert.cu`, `fattn-tile.cuh`, `qwen4exp.cpp` preserved).
- **Backups**: `benchmarks/overnight/run-qwen4.sh.bak`, `benchmarks/overnight/llama-server.baseline.bak`, `benchmarks/overnight/baseline_git_state.txt`, `benchmarks/overnight/baseline_combined.diff`.
- **Disk free**: `/` (`MODEL=`): `16G` free; `/home`: **`86G` free** (`>= 35 GB` -> eligible for Phase 4E contiguous expert pack).
- **Desktop baseline**: `MemAvailable = 10,779 MiB`, `SwapUsed = 776 MiB`, `VRAM = 411.4 MiB`, `GTT = 245.1 MiB`, `TotalGPU = 656.5 MiB`, NVMe `44.9 / 46.9 C`, `journalctl -k -b`: `0` `amdgpu`/`nvme0n1` events.
- **Skill audit** (`~/.agents/skills/qwen4-local-worker/SKILL.md`): OpenCode (`opencode-local`) provider `qwen4-local/qwen4-35b-a3b`, stateless fresh context per task, parallel with cloud agents OK / no heavy local builds, mandatory endpoint stop, `timeout 300`, `--reasoning-budget 2000` in default `run-qwen4.sh` (Phase 2 overrides to **no `--reasoning-budget`** per user instruction so Qwen4 runs at MAX reasoning with `max_tokens=8192`).

## Phase 1 - Read-Only Architecture & Kernel Audit
- **CMakeCache (`build-rocm`)**: `Release`, `CMAKE_HIP_COMPILER=/usr/lib64/rocm/llvm/bin/clang` (ROCm `7.1.52802`), `GPU_TARGETS=gfx1030`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_ROCWMMA_FATTN=OFF`, `GGML_CUDA_FA_ALL_QUANTS=OFF`, `GGML_HIP_UMA` unset.
- **`io_uring`**: `liburing` pkg-config absent, **`/usr/include/linux/io_uring.h` present** (28 KB) — raw Linux syscall wrapper feasible without packages/sudo.
- **VGPR spills (`llvm-readobj --notes`)**: scanned 59 key `fattn`/`mmvq`/`mmid`/`convert` HIP objects -> **`0` kernels with `private_segment_fixed_size > 0`**.
- **`src/llama-moe-cache.cpp`**:
  - **ClassLRU** (lines 49-115) is **already active** (CRF frequency + recency decay). Keep it!
  - **PR #33473 compute-buffer borrow** is **already active** (`moved 5 layers to the compute buffer, 687 slots` on 8K).
  - **`moe_cache_reader`** (lines 541-732): `n_threads = 8`, `slot_size = 2 MiB`, `n_slots = 32` (**`64 MiB` pinned host RAM**), `pread()` -> staging -> GPU upload (DDR5 -> DDR5 double-copy on APU).
  - **GGUF shard 1 `blk.0` layout**: `123` expert tensors; `blk.0.ffn_gate_exps` at `348.85 MB`, `up` at `418.06 MB`, `down` offset span **`138.41 MB`** per layer -> 3 scattered O_DIRECT reads per missed expert!

## Phase 2 - Qwen4 Self-Authoring Benchmark (MAX Reasoning via OpenCode, `64K q8_0`, `3584 MiB`)
- **Configuration**: `opencode run --standalone --auto -m qwen4-local/qwen4-35b-a3b` against live `64K q8_0` server (**no `--reasoning-budget`**, `temp=0.6`, `pp=0.0`, `backend_sampling=1`, `limit.output=8192`).
- **Results**:
  - `Q1_gpu_bw`: **`EXIT=124` (timeout at `480 s`)**, `0` files written. Server hit full `8,192`-token output cap (`prompt_n=9,656` at `233.03 tok/s`, `predicted_n=8,192` at **`25.10 tok/s`**, **`75.7%` draft acceptance**, mean len **`2.51`**).
  - `Q2_expert_pack`: **`EXIT=124` (timeout at `480 s`)**, `0` files written.
  - `Q3_uring_reader`: canceled after Q1/Q2 both hit the uncapped-reasoning stall (NVMe reached `61.9 / 80.9 C`, `dmesg` clean `0/0`).
- **Key finding (corrected root cause)**: Local Qwen4 throughput on `64K q8_0` is rock-solid (`25.10 tok/s` sustained over 8,192 tokens, `75.7%` acceptance). Q1/Q2 were **not** looping — OpenCode's live high-effort trace reasoned cleanly (even catching stale `AGENTS.md` contradictions and exact VRAM+GTT math), **but** `limit.output=8192` + `480 s` timeout was simply too small for Qwen4 at high effort (`~41 s` prefill on `9,656` tokens + `~326 s` decode at `25.10 tok/s` = `~367 s` just to reach `8,192` tokens). Stale `AGENTS.md` rules also wasted reasoning tokens. Updated `AGENTS.md`, `opencode.jsonc` (`timeout: false`, `limit.output: 16384`), and `SKILL.md`, and left `--reasoning-budget` **unset** in `run-qwen4.sh`.

## Phase 3 - Zero-Rebuild Config A/B Checks (`64K`, `3584 MiB`, `backend_sampling=1`)
| Arm | `short` pp/tg | `long` pp/tg | `pal_2 / pal_3` tg (ms/step) | `prose` tg | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | NVMe t1/t2 | dmesg |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Baseline (`q8_0, ub=2048, pp=0.0, pmin=0.0`) | `111.09 / 24.09` | **`254.90 / 24.20`** | **`28.85 / 29.45`** (`83.50/81.81`) | **`22.31`** | `9,332.5` | `2,580.4` | `2,456.3` | `68.8/88.8` | Clean |
| `p3_q4kv_64k` (`q4_0` KV) | `120.31 / 22.38` | timed out | - | - | `8,759.2` | `3,439.7` | `2,750.0` | `66.8/85.8` | Clean |
| **`p3_ub1024_64k`** (`q8_0, ub=1024`) | **`113.19 / 24.49`** | `230.58 / `**`24.68`** | `28.28 / 28.58` (`85.18/84.30`) | `21.04` | **`8,415.4` (`-917 MiB`)** | `2,680.9` | **`3,593.9` (`+1,138 MiB`)** | `62.9/82.8` | Clean |
| `p3_pmin05_64k` (`p-min 0.5`) | `113.66 / 22.28` | `258.32 / 22.34` | `27.50 / 27.58` (`85.04/84.79`) | `19.87` | `9,167.7` | `3,208.2` | `2,672.4` | **`61.9/80.8`** | Clean |
| `p3_pp15_64k` (`pp=1.5`) | `123.01 / 22.00` | `255.05 / 22.01` | `24.50 / 24.59` (`92.69/92.35`) | `20.83` | `9,152.8` | `3,438.2` | `2,690.9` | `64.8/83.8` | Clean |

- **`p3_pp15_64k` `rust_lru`**: **`rep=2`** (completely cured the `rep=54` loop at `pp=0.0`!), `errs=0`, `192.66 s`, `21.42 tok/s`, `finish=length` (`max_tokens=4096` hit inside reasoning/code).
- **Phase 3 Silicon Microbenches**:
  - `gpu_bw_bench.cpp` (`gfx1035`): `hipMalloc` = `79.58 GB/s` vs `hipHostMallocMapped` = **`79.46 GB/s`** (`99.85%`); `O_DIRECT -> stage + H2D` = `2.32 GB/s` (`57.8 ms`) vs **`O_DIRECT -> hipHostMallocMapped` zero-copy** = **`3.05 GB/s` (`44.0 ms`, `+31.5%` faster!)**.
  - `uring_bench.cpp`: 8-thread `pread` = `2.88 GB/s` (`46.7 ms`) vs **raw Linux `io_uring` QD=32 (0 threads)** = **`3.13 GB/s` (`42.9 ms`, `+8.7%` faster!)**.

## Phase 4 Source Patch Ledger (in progress)

### Phase 4D - Raw Linux `io_uring` O_DIRECT Reader (`LLAMA_MOE_CACHE_IO_URING=1`) — **KEPT**
- Diff: `benchmarks/overnight/patch_4d_io_uring.diff` (206 lines, `src/llama-moe-cache.cpp`, 0 external deps, 0 `IORING_REGISTER_BUFFERS`, clean `pread` fallback).
- Paired A/B (`64K q8_0`, `3584 MiB`, `ub=2048`, **7/7 identical `sha256`**, `dmesg` clean `0/0`):
  - Total wall (7 cases): `79.44 s` (`pread`, 8 threads) -> **`78.74 s`** (`io_uring`, **0 threads**) (`-0.70 s`)
  - `short`: `24.22 tg` (`91.57 ms/step`) -> **`25.21 tg`** (`87.96 ms/step`, **`+4.1%` tg**)
  - `pal_1`: `25.11 tg` -> **`26.69 tg`** (`+6.3%` tg); `pal_3`: `28.67` -> **`28.78 tg`**; `prose`: `21.30` -> **`21.68 tg`** (`+1.8%` tg)
  - Peak GPU: `9,151.2` -> **`9,150.7 MiB`**; Peak RSS: `3,202.1` -> **`3,184.0 MiB` (`-18.1 MiB`)**; Min Avail: `2,640.9` -> **`2,665.2 MiB`**; NVMe: `62.9 / 82.8 C` -> **`61.9 / 81.8 C` (`-1.0 C`)**.

### Phase 4A - Zero-Copy `O_DIRECT -> hipHostMallocMapped` (`LLAMA_MOE_CACHE_ZERO_COPY=1`) — **REVERTED**
- Diff saved for reference: `benchmarks/overnight/patch_4a_zero_copy_hip.diff` (and `patch_4a_4d_combined.diff`).
- Result (`64K q8_0`, `3584 MiB`, `ub=2048`, `io_uring` on, greedy `short`/`long`/`tool_call` `sha256` identical, `dmesg` clean `0/0`):
  - Total wall (7 cases): `89.20 s` vs **`78.74 s`** (`p4d_io_uring`, **`+10.46 s` slower!**)
  - `short`: `20.97 tg` (vs `25.21`); `long`: `21.57 tg` (vs `24.39`); `pal_3`: `25.30 tg` (vs `28.78`); `prose`: `18.83 tg` (vs `21.68`)
  - NVMe `temp1/temp2`: `60.9 / 79.8 C` (cooler, since I/O stalled GPU pipeline).
- **Root cause**: Calling `ggml_backend_synchronize(backend)` before each zero-copy `upload()` serialized GPU compute against every layer's `O_DIRECT` reads, erasing the `+31.5%` microbench win. Also moved `5.7 GiB` from GTT accounting to host RSS (`8,925.8 MiB` RSS / `3,401.8 MiB` GPU, same `2,655.9 MiB` Min Avail). **Reverted cleanly**; Phase 4D (`patch_4d_io_uring.diff`) remains applied.

### Phase 4E - Contiguous `gate|up|down` Expert Pack (`LLAMA_MOE_CACHE_PACK`) — **KEPT (pending Phase 5 intel verification)**
- Discovery: in shard 1, `blk.0.ffn_down_exps.weight` sits at **`6.30 GB`**, **`5.94 GB` away** from `gate` (`0.36 GB`) and `up` (`0.43 GB`). Contiguous 1-shot `O_DIRECT` microbench: **`2.09x` faster** (`58.0 ms` vs `121.1 ms` for `162.2 MB`).
- Repacker: `benchmarks/overnight/repack_qwen4_experts.py` -> `/home/triadwoozie/models/qwen4_experts.cpack` (`8.67 GiB`, `+C`, verified **360/360 slices bit-for-bit identical** in `6.1 s`) + `.cidx` (`120` entries, `5.7 KiB`).
- Patch: `benchmarks/overnight/patch_4d_4e_combined.diff` (includes Phase 4D `io_uring` + Phase 4E pack remap).
- Paired A/B (`64K q8_0`, `3584 MiB`, `ub=2048`, `io_uring` + pack, `dmesg` clean `0/0`):
  - `pal_1`: `25.11` -> **`27.83 tg`** (`86.58 ms/step`, **`+10.8%`!**)
  - `pal_2`: `28.36` -> **`29.46 tg`** (`81.78 ms/step`, **`+3.9%`!**)
  - `pal_3`: `28.67` -> **`29.64 tg`** (`81.27 ms/step`, **`+3.4%` — fastest 64K `q8_0` decode yet!**)
  - `tool_call`: `25.64` -> **`26.03 tg`** (`102.44 ms/step`)
  - `short`: `87.72 ms/step` (`-4.2%` vs `pread`'s `91.57 ms/step`, `23.63 tg`, `acc=133/242`)
  - `long`: `89.78 ms/step` (`254.28 pp`, `22.72 tg`, `acc=131/247`)
  - Peak GPU: **`9,148.4 MiB`**; Peak RSS: **`2,822.1 MiB` (`-380 MiB` vs `pread`!)**; Min Avail: **`2,760.7 MiB` (`+120 MiB`)**; NVMe: **`59.9 / 79.8 C` (`-3.0 C` cooler than `pread`!)**.

### Phase 4E + `ub=1024` + `niah_20k` (`p4e_pack_uring_ub1024`)
- `niah_20k`: **PASS `3/3` needles** (`115.39 s`, `203.06 pp`, `24.14 tg`, `172/186` = `92.5%` acc).
- `Peak GPU = 8,420.1 MiB` (`-728 MiB` vs `ub=2048`), `Min Avail = 3,285.5 MiB` (`+525 MiB`), `max_swap_delta = +4.8 MiB`, NVMe `64.8 / 83.8 C`, `dmesg`: Clean (`0/0`).
- Trade-off: `ub=1024` borrows only `3` layers (`397` slots) vs `6` layers (`832` slots) at `ub=2048`, so `pal_3` drops `29.64 -> 27.79 tg` and `long pp` `254.28 -> 212.51`. **Default kept at `-b 2048 -ub 2048`**; document `-b 1024 -ub 1024` as the `-728 MiB` browser-friendly option.

### Skipped / Not Started (Paced Cleanly Before `sleep-poweroff.timer`)
- **4B/4C/4F/4G/4H**: Skipped to keep the promoted build minimal, bit-exact, and fully verified cleanly before `05:56 AM IST`. (`ClassLRU` and PR #33473 borrow were already active in Phase 1; Phase 1 found `0` VGPR spills across 59 HIP objects.)

## Phase 5 - Stacked Build Verification & Promotion
- **Promoted binary**: `/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server` (branch `exp/680m-ssd-overnight`, baseline 3 diffs + `benchmarks/overnight/patch_4d_4e_combined.diff`). `ldd` verified clean (all libs resolve inside `build-rocm/bin/` or `/lib64/`).
- **Promoted launcher**: `/home/triadwoozie/Documents/LLM/run-qwen4.sh` (`bash -n` OK), adding:
  - `LLAMA_MOE_CACHE_IO_URING=1`
  - `LLAMA_MOE_CACHE_PACK=/home/triadwoozie/models/qwen4_experts`
  - Leaving `--reasoning-budget` **unset**, `--moe-cache-mib 3584`, `LLAMA_MTP_DRAFT_VOCAB=65536`, `-b 2048 -ub 2048`, `-c 65536 -ctk q8_0 -ctv q8_0`.
- **Final Verification (`p5_final_20k`, `64K q8_0`, `3584 MiB`, `ub=2048`)**:
  - **7/7 greedy `sha256` matched `p4d_pread_ctrl` byte-for-byte** (`c448f319`, `5da02411`, `cc466b51`, `24f6331a`, `c9233ad8`).
  - `short`: `15.72 s` (`115.11 pp / 23.95 tg`, `92.59 ms/step`)
  - `long`: `31.64 s` (`245.10 pp / 23.84 tg`, `92.23 ms/step`)
  - `tool_call`: `6.12 s` (`78.44 pp / 25.27 tg`, `105.52 ms/step`)
  - `pal_1 / pal_2 / pal_3`: `26.36 / 28.17 / 28.83 tg` (`91.39 / 85.51 / 83.57 ms/step`)
  - `prose`: `21.61 tg` (`85.56 ms/step`)
  - `niah_20k`: **PASS `3/3` needles** (`110.44 s`, **`229.21 pp`**, `22.74 tg`, `249/318` acc)
  - Peak GPU: **`9,150.0 MiB`** (`-182.5 MiB` vs Phase 0's `9,332.5 MiB`); Peak RSS: `3,192.8 MiB`; Min Avail: `2,538.1 MiB`; `max_swap_delta = +1.5 MiB`; NVMe: **`63.9 / 81.8 C`**; `dmesg`: Clean (`0/0`).
- **Note on `p5_opencode_verify`**: timed out at `360 s` (`OPENCODE_RC=124`) because `limit.output=16384` with no `--reasoning-budget` allows up to ~`655 s` of high-effort thinking before emitting the first edit. Endpoint stopped cleanly afterwards.

## Phase 6 - Rollback & Cleanup Commands
- **Backups preserved**:
  - `benchmarks/overnight/llama-server.baseline.bak`
  - `benchmarks/overnight/run-qwen4.sh.bak`
  - `benchmarks/overnight/AGENTS.md.bak`
  - `benchmarks/overnight/opencode.jsonc.overnight.bak`
  - `benchmarks/overnight/SKILL.md.bak`
- **To roll back** to pre-overnight baseline:
  ```bash
  cp ~/Documents/LLM/benchmarks/overnight/llama-server.baseline.bak ~/Documents/LLM/llama.cpp/build-rocm/bin/llama-server
  cp ~/Documents/LLM/benchmarks/overnight/run-qwen4.sh.bak ~/Documents/LLM/run-qwen4.sh
  ```
- **To reclaim `8.67 GiB`** if you ever disable `LLAMA_MOE_CACHE_PACK`:
  ```bash
  rm -f /home/triadwoozie/models/qwen4_experts.cpack /home/triadwoozie/models/qwen4_experts.cidx
  ```
