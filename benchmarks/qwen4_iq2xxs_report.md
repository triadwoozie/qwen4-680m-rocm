# Qwen4-35B-A3B (`UD-IQ2_XXS`) Gate 1 Baseline Report

> [!CAUTION]
> **STOPPED (Safety Rule 5)**: First run (`qwen4_2048_dio1`) triggered an `amdgpu` compute ring timeout (`comp_1.3.0`) and `MODE2` GPU reset (`ggml_vulkan: device lost on Vulkan0`) during the first large prompt ubatch (`pos 68 -> 584`). No retry was performed.

## Staged Model & Verification
- **Repo / Revision**: `unsloth/Qwen4-35B-A3B-GGUF` (`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, arch `qwen4exp`, `IQ2_XXS` 2.0625 bpw)
- **Shard 1**: [Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf](file:///home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) (`11,876,524,128` B, SHA256 `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`, `+C`)
- **Shard 2**: [Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf](file:///home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) (`11,520,258,240` B, SHA256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, `+C`)
- **Artifacts**: [qwen4_2048_dio1.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_2048_dio1.log), [qwen4_2048_dio1.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_2048_dio1.json), [qwen4_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_mem.csv)

## Baseline Run Telemetry (`qwen4_2048_dio1`)
| Metric | Value |
| --- | --- |
| `llama.cpp` build | `b13747` (`6a1e889`, Vulkan + `GGML_NATIVE=ON`) |
| `radv_enable_unified_heap_on_apu` | Active (env override, 13.00 GiB unified heap) |
| Cold load to `/health` | **`5.52 s`** |
| Host experts (`mmap`, `O_DIRECT`) | **`8.67 GiB`** (`per_layer_token_embd.weight` `10,986 MiB` lazy-read on CPU) |
| MoE cache slots (`2048 MiB`) | `24 layers iq2_xs: 1415 slots (23.0%)`, `8 layers iq2_s: 471 slots (23.0%)` |
| Peak VRAM + GTT | `987.0 + 4,159.1` = **`5,146.1 MiB`** (Vulkan self `4,227 MiB`: `1,698` model + `2,309` ctx/cache + `218` compute) |
| Peak RSS / Min `MemAvailable` | `1,769.8 MiB` / **`5,838.1 MiB`** |
| `Cached` start / max / delta | `6,947.9` / `6,947.9` / **`0.0 MiB`** (`O_DIRECT` bypassed page cache) |
| `llama_moe_cache` before reset | `ubatch <= 8`: `257/754` (`25.42%`, `651.20 MiB`); `ubatch > 8`: `453/1723` (`20.82%`, `1,482.63 MiB`); `direct I/O`: `3,705.55 MiB` |
| `/proc/PID/io` `rchar` / `syscr` / `read_bytes` / `write_bytes` | `3,764.4 MiB` / `16,686` / `6,105.5 MiB` / `8.53 MiB` |
| Peak NVMe `hwmon3` temps | `temp1 = 47.9 C`, `temp2 = 59.9 C`, `temp3 = 47.9 C` |
| Outcome | **FAILED at `t=13.81 s`**: `HTTP 500` after `amdgpu` `comp_1.3.0` ring timeout & `MODE2` GPU reset |
| `4096 MiB` comparison | **Skipped** (Rule 5 stop after first GPU reset) |

## Kernel Log (`journalctl -k -b`)
```
Dec 28 17:51:10 compooter kernel: amdgpu 0000:04:00.0: ring comp_1.3.0 timeout, signaled seq=374865, emitted seq=374867
Dec 28 17:51:10 compooter kernel: amdgpu 0000:04:00.0: Starting comp_1.3.0 ring reset
Dec 28 17:51:11 compooter kernel: amdgpu 0000:04:00.0: Ring comp_1.3.0 reset failed
Dec 28 17:51:11 compooter kernel: amdgpu 0000:04:00.0: GPU reset begin!. Source:  1
Dec 28 17:51:11 compooter kernel: amdgpu 0000:04:00.0: MODE2 reset
Dec 28 17:51:11 compooter kernel: amdgpu 0000:04:00.0: GPU reset succeeded, trying to resume
Dec 28 17:51:11 compooter kernel: amdgpu 0000:04:00.0: GPU reset(1) succeeded!
```

## Diagnosis & Suggested Next Step (Not Run Yet)
- Memory, `O_DIRECT`, `--lazy-mode on`, and NVMe thermals all behaved cleanly (`5,146 MiB` peak GPU, `0.0 MiB` `Cached` delta, `47.9 C` NVMe).
- Prompt processing completed tokens `0 -> 68` (`14.13 tok/s`), then hung for `~3.45 s` (`0.10.36 s -> 0.13.81 s`) on the next large ubatch (`pos 68 -> 584`, `6,457` nodes, `121` splits, `iq2_xxs`/`iq2_xs`/`iq2_s` Vulkan shaders with fused depthwise conv enabled), tripping the `amdgpu` `comp_1.3.0` ring watchdog.
- **Candidates to test (only after user approval)**:
  1. Smaller physical micro-batch (`-ub 128` or `-ub 64`) to keep each Vulkan submit well under the `comp_1.3.0` watchdog.
  2. Disable flash attention (`-fa off`) or test `GGML_VK_DISABLE_FUSION=1` / `RADV_DEBUG` if `-ub 128` still times out.
