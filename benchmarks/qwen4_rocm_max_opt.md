# Qwen4-35B-A3B (`UD-IQ2_XXS`) Max Zero-Rebuild Optimization Report

## Phase 0 Diagnosis
- **`powerprofilesctl`**: `performance` (`amd_pstate` / `platform_profile`, degraded: `no`)
- **`power_dpm_force_performance_level`**: `auto`
- **CMake flags (`build-rocm/CMakeCache.txt`)**: `Release` (`-O3 -DNDEBUG`), `GGML_HIP=ON`, `GGML_CUDA=OFF`, `GGML_CUDA_FA=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_ROCWMMA_FATTN=OFF`
- **`LLAMA_MOE_CACHE_` env vars**: `LLAMA_MOE_CACHE_DIRECT_IO`, `LLAMA_MOE_CACHE_WARMUP`, `LLAMA_MOE_CACHE_IN_GRAPH`, `LLAMA_MOE_CACHE_TRACE`
- **Why `direct I/O` was `3.7–4.5x` larger than logged cache uploads (`-ub 512`)**:
  1. `copy_experts()` (`llama-moe-cache.cpp:2405-2448`) **only reads** cache-hit experts on `ubatch > 8` so decode experts stay resident — prefill misses are not inserted into the cache.
  2. Every prefill miss in `ubatch > 8` is streamed directly from NVMe via `reader->upload()` into temporary compute buffers and discarded after that ubatch, never counted in `stats_small`/`stats_large` uploads.
  3. On the `5,131`-token long prompt (~10 ubatches at `-ub 512`), the same cold experts were re-read from NVMe up to ~10x.
  4. Raising `-ub` (`512 -> 1024 -> 2048`) slashed `direct I/O` from `56.7 GiB` to **`31.9 GiB`** (`-43.7%`) and long-prompt `read_bytes` from `39.2 GB` to **`15.5 GB`** (`-60.4%`)!
  5. `reader->bytes` counts all `pread(O_DIRECT)` payloads (both cache fills and uncached prompt uploads), matching `/proc/PID/io` `read_bytes`.

## Phase 1 Isolated Zero-Rebuild Sweep (`--temp 0 --seed 42`, Pass B MTP, `-fa on` patched, `IG=0`, `cpu_share=0`, `-c 8192`)
| Run | Total Wall | Load | Short `tg` (accept / ~t/step) | Long `pp` / `tg` (accept / ~t/step) | Tool `tg` (accept / ~t/step) | `<=8` Hit / Up | `>8` Hit / Up | `dio` / `rb` (GiB) | Peak GPU / RSS | `Cached` d / Min Avail | Start -> Peak NVMe (`t1`/`t2`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arm_c_3584_wgp0` (`ub=512, n=2`) | `65.67 s` | `2.01 s` | **`22.64`** (`145/220`, ~`2.32`) | `176.40` / `19.75` (`129/250`, ~`2.03`) | `20.82` (`53/56`, ~`2.89`) | `91.65%` / `12.7G` | `26.45%` / `3.2G` | `56.7` / `57.6` | `7,533` / `2,921` | `+259` / `3,430` | `53.9/54.9` -> `61.9/80.8 C` |
| `p1_0_3584_wgpdef` (`mpc=6`) | `68.84 s` | `4.02 s` | `20.21` (`130/247`, ~`2.05`) | `166.83` / `19.55` (`132/244`, ~`2.08`) | `23.11` (`53/56`, ~`2.89`) | `92.58%` / `11.8G` | `26.06%` / `3.2G` | `56.3` / `57.5` | `7,536` / `2,893` | `+388` / `3,297` | `45.9/46.9` -> `59.9/79.8 C` |
| `p1_1_3584_wgp0_ub1024` | `60.19 s` | `3.01 s` | `20.63` (`130/249`, ~`2.04`) | `217.37` / `19.73` (`127/254`, ~`2.00`) | `22.89` (`53/56`, ~`2.89`) | `92.95%` / `11.4G` | `28.18%` / `3.2G` | `39.8` / `40.5` | `7,699` / `2,993` | `+283` / `3,142` | `54.9/56.9` -> `61.9/81.8 C` |
| **`p1_1b_3584_wgp0_ub2048` (WINNER)** | **`57.32 s`** | **`2.51 s`** | `20.59` (`130/249`, ~`2.04`) | **`250.71`** / `19.55` (`124/259`, ~`1.96`) | `23.13` (`53/56`, ~`2.89`) | `94.00%` / `9.9G` | `27.97%` / `3.2G` | `31.9` / `32.8` | `8,209` / `3,064` | `+423` / `2,611` | `53.9/54.9` -> `59.9/78.8 C` |
| `p1_2a_4096_wgp0_ub2048` | `58.27 s` | `4.03 s` | `20.86` (`130/249`, ~`2.04`) | `240.51` / **`19.97`** (`124/259`, ~`1.96`) | **`24.50`** (`53/56`, ~`2.89`) | `95.01%` / `8.2G` | `33.45%` / `2.9G` | `28.5` / `29.3` | `8,720` / `3,014` | `+637` / `2,846` | `54.9/57.9` -> **`59.9/77.8 C`** |
| `p1_2b_4608_wgp0_ub2048` | `61.66 s` | `3.01 s` | `18.03` (`130/249`, ~`2.04`) | `229.36` / `18.81` (`124/259`, ~`1.96`) | `22.39` (`53/56`, ~`2.89`) | **`95.66%`** / **`7.1G`** | **`38.56%`** / **`2.7G`** | **`25.6` / `26.6`** | `9,296` / `2,930` | `+201` / `1,823` | `54.9/55.9` -> `59.9/79.8 C` |
| `p1_3_3584_wgp0_ub2048_n3` | `59.90 s` | `2.51 s` | `21.24` (`157/292`, ~`2.61`) | `232.94` / `17.52` (`142/339`, ~`2.26`) | `23.16` (`58/66`, ~`3.64`) | `92.69%` / `11.8G` | `27.07%` / `3.2G` | `33.8` / `35.6` | `8,256` / `2,938` | `+1,347` / `2,819` | `54.9/55.9` -> `60.9/79.8 C` |
| `p1_4_3584_wgp0_ub2048_dio0` | ABORT | `6.52 s` | - | - | - | - | - | `-` / `10.1` | `7,986` / `3,734` | `+979` / `3,437` | `53.9/55.9` -> `57.9/73.8 C` (`SwapUsed +225.9 MiB`) |

- **`journalctl -k -b`**: **Clean** (0 new `amdgpu` or `nvme0n1` timeout/reset/fence events across all 8 runs).
- **Skipped per gates**: `5120 MiB` (`4608 MiB` regressed wall time and dropped `Min MemAvailable` to `1,822.9 MiB`), `n-max 4` (`n-max 3` regressed wall time vs `n-max 2`), and `-t 4` (no CPU wait observed).

## Winning Launch Command (Zero-Rebuild Ceiling)
For live interactive use, keep default sampling (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5`):
```bash
env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY \
  HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  GPU_ENABLE_WGP_MODE=0 \
  LLAMA_MOE_CACHE_DIRECT_IO=1 \
  LLAMA_MOE_CACHE_WARMUP=0 \
  LLAMA_MOE_CACHE_IN_GRAPH=0 \
  ./llama.cpp/build-rocm/bin/llama-server \
    -m ~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -ngl 99 -ot 'blk\.40\.ffn_.*_exps=ROCm0' \
    -cmoe --no-repack --load-mode mmap \
    --lazy-mode on -ot per_layer_token_embd=CPU \
    --moe-cache-mib 3584 --moe-cache-cpu-share 0 \
    --parallel 1 -c 8192 -ub 2048 --cache-ram 0 \
    -fa on --fit off \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --host 127.0.0.1 --port 8080 --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 \
    --min-p 0.01 --presence-penalty 1.5 \
    --reasoning-budget 2500
```
*(Optional alternative: `--moe-cache-mib 4096` gives `95.01%` hit rate, `24.50 tok/s` tool calls, and `29.3 GiB` total reads at `+0.95 s` wall time.)*
