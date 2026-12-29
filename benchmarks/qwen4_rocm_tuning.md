# Qwen4-35B-A3B (`UD-IQ2_XXS`) ROCm/HIP Tuning Report

## Winning Configuration
- **Binary**: `llama.cpp/build-rocm/bin/llama-server` (`b13747` + Discussion #23310 `fattn-tile.cuh` patch saved in [fattn_rdna_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_rdna_patch.diff))
- **Env**: `env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `LLAMA_MOE_CACHE_WARMUP=0`, `LLAMA_MOE_CACHE_IN_GRAPH=0`
- **Flags**: `--moe-cache-mib 3072 --moe-cache-cpu-share 0 -fa on -ub 512 --lazy-mode on -ot per_layer_token_embd=CPU -ngl 99 -cmoe --no-repack --load-mode mmap --parallel 1 -c 8192 --cache-ram 0 --fit off --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5 --reasoning-budget 2500`
- **Patch kept**: **YES** — fixed the `fattn-common.cuh:953` assert (`max_blocks_per_sm > 0`), boosted long-context decode by **`+43.8%`**, and lowered peak GPU memory by **`318.6 MiB`**.

## Side-by-Side Tuning Table (`env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `IG=0`, `cpu_share=0`, `-ub 512`)
| Metric | `2048 MiB`, `-fa off` | `3072 MiB`, `-fa off` | `3072 MiB`, `-fa on` (patched) |
| --- | --- | --- | --- |
| Cold load to `/health` | `2.51 s` | `2.52 s` | **`2.51 s`** |
| Short (`pp=584`, `tg=256`) | `102.43` pp / `16.58` tg (`21.08 s`) | `101.96` pp / `17.09` tg (`20.65 s`) | **`108.07` pp / `17.24` tg** (`20.20 s`) |
| Long (`pp=5157`, `tg=256`) | `136.23` pp / `9.98` tg (`63.22 s`) | `156.78` pp / `11.91` tg (`54.14 s`) | **`158.57` pp / `17.13` tg** (`47.25 s`) |
| Tool call (`pp=227`, thinking ON) | `63.26` pp / `11.56` tg (`tg=89`, valid) | `68.36` pp / **`14.48` tg** (`tg=82`, valid) | **`75.71` pp** / `13.64` tg (`tg=79`, valid) |
| `ubatch <= 8` hit rate / uploaded | `88.03%` / `20,369.50 MiB` | `91.61%` / `14,157.22 MiB` | **`91.95%`** / **`13,476.27 MiB`** |
| `ubatch > 8` hit rate / uploaded | `20.96%` / `3,427.19 MiB` | `26.47%` / `3,189.24 MiB` | **`26.51%`** / `3,189.41 MiB` |
| Large batches copied from cache | `58,446` (`17,057.02 MiB`) | `87,201` (`25,384.23 MiB`) | `87,348` (`25,412.94 MiB`) |
| `direct I/O` / `rchar` / `read_bytes` | `77.2` / `77.9` / `78.8 GiB` | `60.9` / `61.6` / `62.4 GiB` | **`60.2` / `60.8` / `61.3 GiB`** |
| Peak VRAM / GTT / **Total GPU** | `743.7` / `5,023.7` / **`5,767.4 MiB`** | `624.1` / `6,038.8` / `6,621.2 MiB` | `622.7` / `5,701.3` / `6,302.6 MiB` |
| Peak RSS / Min `MemAvailable` | `2,290.3` / `3,704.6 MiB` | `2,320.7` / `3,503.8 MiB` | `2,265.7` / **`3,784.3 MiB`** |
| `Cached` delta | `+448.6 MiB` | `+813.8 MiB` | `+450.8 MiB` |
| Peak NVMe `hwmon3` (`temp1` / `temp2`) | **`59.9 C` / `79.8 C`** | `64.8 C` / `83.8 C` | `65.8 C` / `84.8 C` |
| `journalctl -k -b` (new events) | **Clean** (0 events) | **Clean** (0 events) | **Clean** (0 events) |

- **`4096 MiB` skipped**: `3072 MiB` hit `temp2 = 83.8 C` (above the `< 82 C` gate).

## `coding_full` Quality Check (`2048 MiB`, `-fa off`, `IG=0`, `max_tokens=4096`)
- **Throughput**: `41.78` pp / **`14.02 tok/s` tg** sustained across all `4,096` tokens (`294.97 s` wall), **`90.63%` MoE cache hit rate** (`1,189,190` hits / `122,963` misses, `112.9 GiB` direct I/O).
- **Memory & Thermals**: Peak GPU **`5,491.4 MiB`**, Min `MemAvailable = 3,661.9 MiB`, `temp1 = 67.8 C`, `temp2 = 86.8 C`, zero kernel resets.
- **Output quality**: Zero looping; produced a clean, idiomatic `std`-only arena `LruCache<K, V>` with 3 unit tests (`finish_reason=length` trimmed the end of test 3). Two minor 2-bit quant compile bugs in `put()`: called `self.alloc()` twice instead of once, and called `.clone()` on `K` without a `K: Clone` trait bound.
- Saved full text in [qwen4_rocm_2048_coding.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_2048_coding.json).

## Patch Diff (`fattn-tile.cuh`, Discussion #23310)
Changed `nthreads` from `256` to `128` on the `DKQ=256, DV=256` (`ncols=16` and `32`) rows in `ggml_cuda_fattn_tile_get_config_amd_rdna_impl` for `F16`, `Q4_0`, and `Q8_0`. Saved to [fattn_rdna_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_rdna_patch.diff).
