# Qwen4-35B-A3B (`UD-IQ2_XXS`) ROCm/HIP 2048 MiB Report

## Build Info
- **ROCm toolchain**: `7.1.52802` (`HIP_PATH=/usr`, `HIPCXX=/usr/lib64/rocm/llvm/bin/clang`, Clang `20.0.0`)
- **Detected hardware**: `gfx1035` (`amdgcn-amd-amdhsa--gfx10-3-generic`, AMD Radeon 680M)
- **Build target**: `llama.cpp/build-rocm/bin/llama-server` (`b13747`, `-DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DGGML_HIP_ROCWMMA_FATTN=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release`)
- **Build time**: `6m17s` (`build/` Vulkan build left untouched)

## Run Comparison (`2048 MiB` MoE Cache, `cpu_share=0`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`)
| Metric | `qwen4_rocm_2048` (`-fa on`) | `qwen4_rocm_2048_faoff` (`-fa off`) |
| --- | --- | --- |
| Outcome | **Aborted before `/health`** (`t=23.45 s`) | **Aborted before `/health`** (`t=17.32 s`) |
| Failure point | `fattn-common.cuh:953` (`common_init_from_params` empty warmup) | `src/llama-moe-cache.cpp:264` (`common_context_can_seq_rm` probe, **passed warmup**) |
| Assertion | `GGML_ASSERT(max_blocks_per_sm > 0) failed` in `ggml_cuda_flash_attn_ext_tile_case<256, 256, f16, f16>` | `GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert) failed` in `llama_moe_cache::impl::copy` |
| Compute-buffer borrow | `4` layers (`iq2_xs`, `259` slots) | `5` layers (`iq2_xs`, `378` slots) |
| Peak VRAM + GTT | `553.6 + 252.7` = `806.3 MiB` | `569.6 + 252.0` = `821.7 MiB` |
| Peak RSS | `5,797.6 MiB` | `6,204.6 MiB` |
| Min `MemAvailable` | `6,511.8 MiB` | `5,703.5 MiB` |
| `Cached` delta | `+5,489.8 MiB` (`1,267.6` -> `6,757.4`) | `+2,433.4 MiB` (`4,102.3` -> `6,535.7`) |
| `/proc/PID/io` `rchar` / `read_bytes` | `47.6 MiB` / `1,947.1 MiB` | `457.5 MiB` / `475.7 MiB` |
| Peak NVMe `hwmon3` temps | `temp1 = 62.9 C`, `temp2 = 80.8 C` | `temp1 = 56.9 C`, `temp2 = 72.8 C` |
| `journalctl -k -b` (new events) | **Clean** (0 new `amdgpu`/`nvme` events) | **Clean** (0 new `amdgpu`/`nvme` events) |

- Artifacts: [qwen4_rocm_2048.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_2048.log), [qwen4_rocm_2048_faoff.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_2048_faoff.log), [qwen4_rocm_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_mem.csv)

## Next Diagnostic Candidates (STOPPED here as requested)
1. **Native `gfx1035` target**: `rocminfo` reports native `gfx1035` (`gfx10-3-generic`); rebuilding without `HSA_OVERRIDE_GFX_VERSION=10.3.0` avoids any ABI/warp/occupancy mismatch.
2. **Isolate `llama_moe_cache` assertion (`ids[i] >= 0 && ids[i] < n_expert`)**: Test `-fa off` with `LLAMA_MOE_CACHE_DIRECT_IO=0` or without `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (and check `src/llama-moe-cache.cpp:264` for whether GPU-computed router IDs are read back before sync or corrupted by fused top-k / `iq2_*` matmul on HIP).
