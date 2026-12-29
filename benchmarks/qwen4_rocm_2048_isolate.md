# Qwen4-35B-A3B (`UD-IQ2_XXS`) ROCm/HIP 2048 MiB Isolation Report

## Root Cause Confirmed
- Unsetting **`GGML_CUDA_ENABLE_UNIFIED_MEMORY`** fixed the `llama-moe-cache.cpp:264` (`GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert)`) assertion completely.
- Both `LLAMA_MOE_CACHE_IN_GRAPH=0` and `LLAMA_MOE_CACHE_IN_GRAPH=1` passed `/health`, `short`, `long`, and `tool_call` cleanly with **zero new `amdgpu`/`nvme` kernel events** and **peak total GPU well under the `6,144 MiB` hard cap**.
- Note on cache allocation: the full `2,046.56 MiB` MoE cache was allocated (`24` `iq2_xs` layers `1,415` slots, `8` `iq2_s` layers `471` slots, `8` `iq3_xxs` layers `471` slots = `23.0%` of `8,880.00 MiB`). The `5 layers (iq2_xs), 378 slots` line is bonus slots borrowed from the `330.95 MiB` compute buffer during small ubatches (`<= 31` tokens).

## Side-by-Side Comparison (`2048 MiB`, `cpu_share=0`, `-fa off`, `-ub 512`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY`)
| Metric | `IN_GRAPH=0` (`qwen4_rocm_noum_ig0`) | `IN_GRAPH=1` (`qwen4_rocm_noum_ig1`) |
| --- | --- | --- |
| Cold load to `/health` | `2.51 s` | **`2.01 s`** |
| Short (`pp=584`, `tg=256`) | `102.43` pp / **`16.58`** tg (`21.08 s`) | `93.23` pp / `13.74` tg (`24.82 s`) |
| Long (`pp=5157`, `cached=26`, `tg=256`) | `136.23` pp / `9.98` tg (`63.22 s`) | **`137.22`** pp / **`11.29`** tg (`59.99 s`) |
| Tool call (`pp=227`, `--jinja`, thinking ON) | `63.26` pp / `11.56` tg (`tg=89`, `11.23 s`) | **`67.18`** pp / **`12.02`** tg (`tg=97`, `11.37 s`) |
| `tool_calls` result | Valid `read_file` call | Valid `read_file` call |
| `ubatch <= 8` hits / misses / hit rate | `172,461 / 23,448` (**`88.03%`**) | `172,940 / 25,529` (`87.14%`) |
| `ubatch <= 8` uploaded | `20,369.50 MiB` | `22,225.46 MiB` |
| `ubatch > 8` hits / misses / hit rate | `1,046 / 3,944` (`20.96%`) | `928 / 4,062` (`18.60%`) |
| Large batches copied from cache | `58,446` (`17,057.02 MiB`) | `58,836` (`17,139.25 MiB`) |
| `llama_moe_cache` direct I/O | `77,179.83 MiB` | `79,051.95 MiB` |
| `/proc/PID/io` `rchar` / `syscr` | `77,904.3 MiB` / `197,879` | `79,804.4 MiB` / `205,014` |
| `/proc/PID/io` `read_bytes` / `write_bytes` | `78,801.7 MiB` / `26.87 MiB` | `80,693.4 MiB` / `0.06 MiB` |
| Peak VRAM / GTT / **Total GPU** | `743.7` / `5,023.7` / **`5,767.4 MiB`** | `600.2` / `5,059.7` / **`5,643.7 MiB`** |
| Peak RSS / Min `MemAvailable` | `2,290.3` / `3,704.6 MiB` | `2,274.7` / **`3,907.3 MiB`** |
| `Cached` delta | **`+448.6 MiB`** (`4,692.7` -> `5,141.3`) | `+973.2 MiB` (`3,622.6` -> `4,595.8`) |
| Peak NVMe `hwmon3` temps (`temp1` / `temp2`) | **`59.9 C` / `79.8 C`** | `63.9 C` / `84.8 C` |
| `journalctl -k -b` (new events) | **Clean** (0 events) | **Clean** (0 events) |

- Artifacts:
  - [qwen4_rocm_noum_ig0.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_noum_ig0.json), [qwen4_rocm_noum_ig0.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_noum_ig0.log)
  - [qwen4_rocm_noum_ig1.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_noum_ig1.json), [qwen4_rocm_noum_ig1.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_noum_ig1.log)
  - [qwen4_rocm_isolate_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_isolate_mem.csv)

## Key Comparison vs Retired Cascade-3 Vulkan Baseline (`m1_2048_cs0`)
- **Cold load**: `2.01–2.51 s` (vs `5.02 s`)
- **Short prompt**: `102.43 pp / 16.58 tg` (vs `45.25 pp / 5.34 tg` — **`3.1x` faster decode**, `2.3x` faster prefill)
- **Long prompt**: `137.22 pp / 11.29 tg` (vs `89.31 pp / 5.82 tg` — **`1.94x` faster decode**)
- **MoE cache hit rate (`ubatch <= 8`)**: **`88.03%`** (vs `45.90%`)
- **Peak Total GPU**: **`5,643.7–5,767.4 MiB`** (strictly under the `6,144 MiB` hard cap)
- **NVMe reads (entire benchmark)**: **`77–81 GiB`** (vs `312 GiB` — **`4x` less SSD read**)
