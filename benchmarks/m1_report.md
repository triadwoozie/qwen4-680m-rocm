# Milestone 1 - Gate 1 Baseline Report (`m1_2048_cs0`)

## Run Configuration
- **llama.cpp build**: tag `b13747` (commit `6a1e889`, Release, Vulkan + `GGML_NATIVE=ON`, `LLAMA_CURL=OFF`)
- **Model**: `/home/triadwoozie/models/cascade-3-Q4_0-experts-Q8_0.gguf` (`18,898,091,424` bytes, SHA256 `7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48` verified, `+C` inherited)
- **GPU card**: `/sys/class/drm/card1/device` (Radeon 680M, RADV REMBRANDT, Mesa 26.3.3)
- **Unified heap**: `radv_enable_unified_heap_on_apu=true` (env var verified; single 13.00 GiB device-local heap, no `~/.drirc` needed)
- **Idle GPU before run**: `659.7 MiB` VRAM + `97.5 MiB` GTT = `757.3 MiB` (`runtime_cap = 5,130 MiB`)
- **Env**: `LLAMA_MOE_CACHE_DIRECT_IO=1`, `LLAMA_MOE_CACHE_WARMUP=0`, `radv_enable_unified_heap_on_apu=true`
- **Flags**:
  `-ngl 99 -cmoe --no-repack --load-mode mmap --moe-cache-mib 2048 --parallel 1 -c 8192 --cache-ram 0 --host 127.0.0.1 --port 8080 --jinja --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --reasoning-budget 4000 --override-kv tokenizer.ggml.add_bos_token=bool:false -lv 4`
- **CPU share**: `0` (kept at 0; sweep of `cpu_share=0.25` and `cache=2560` cancelled per Gate 1 directive)
- **Artifacts**: [m1_2048_cs0.json](file:///home/triadwoozie/Documents/LLM/benchmarks/m1_2048_cs0.json), [m1_2048_cs0.log](file:///home/triadwoozie/Documents/LLM/benchmarks/m1_2048_cs0.log), [m1_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/m1_mem.csv)

## Throughput & Load Summary
| Metric | Value |
| --- | --- |
| Cold load to `/health` | `5.02 s` |
| Short coding prompt (`pp=538`, `tg=256`) | `45.25 tok/s` pp (`11.89 s`), `5.34 tok/s` tg (`47.77 s`), wall `59.67 s`, `finish_reason=length` (all 256 in reasoning) |
| Long coding prompt (`pp=4763`, `cached=13`, `tg=256`) | `89.31 tok/s` pp (`53.18 s`), `5.82 tok/s` tg (`43.81 s`), wall `97.01 s`, `finish_reason=length` (all 256 in reasoning) |
| Tool call (`--jinja`, thinking ON, `pp=344`, `tg=85`) | `36.78 tok/s` pp (`9.35 s`), `6.16 tok/s` tg (`13.63 s`), wall `23.03 s`, `finish_reason=tool_calls` (valid `read_file` call) |

## `llama_moe_cache` Statistics
| Category | Hits | Misses | Hit Rate | Uploaded / Read |
| --- | --- | --- | --- | --- |
| `ubatch <= 8` (decode) | 38,353 | 45,203 (0 CPU) | `45.90%` | `241,950.82 MiB` uploaded |
| `ubatch > 8` (prompt) | 139 | 2,846 (0 CPU) | `4.66%` | `15,233.33 MiB` uploaded |
| Large batches copied from cache | 7,708 experts | - | - | `20,628.69 MiB` |
| `llama_moe_cache` direct I/O | - | - | - | `403,467.01 MiB` read |

- Direct I/O reader config: `8 threads, 32 pinned slots of 2 MiB per device` (alignment: 4096 bytes).
- Total uploaded to GPU cache: `257,184.15 MiB` (`251.16 GiB`).

## Memory, Page Cache & NVMe I/O
| Metric | Value | Notes |
| --- | --- | --- |
| Peak VRAM | `923.8 MiB` | Card1 sysfs |
| Peak GTT | `4,611.6 MiB` | Card1 sysfs |
| **Peak Total GPU (VRAM + GTT)** | **`5,530.6 MiB`** | `613.4 MiB` below `6,144 MiB` hard cap |
| `llama.cpp` Vulkan breakdown | `4,477 MiB` self | `1,900` model + `2,140` context/cache + `437` compute (+ `991` unaccounted/desktop) |
| Peak RSS | `1,921.0 MiB` | Dropped to ~52 MiB during long prompt under reclaim |
| Min `MemAvailable` | `6,349.6 MiB` | Steady at ~6.3–6.6 GiB |
| Peak swap used (`zram0`) | `2,842.5 MiB` | Started at `2,497.6 MiB` (+344.9 MiB) |
| `Cached` start -> end of cold load | `1,343.1` -> `6,073.0 MiB` | Initial `+4,729.9 MiB` (unified heap/shmem + mmap trunk) |
| `Cached` post-load range / delta | `6,219.2`..`6,795.6 MiB` (`+722.6 MiB`) | Flat while streaming `~312 GiB` (`O_DIRECT` bypassed page cache) |
| `/proc/PID/io` `read_bytes` | `335,451,152,384` B (`319,911.15 MiB` / `312.41 GiB`) | `1.24x` vs `257,184.15 MiB` uploaded |
| `llama_moe_cache` direct I/O reported | `403,467.01 MiB` (`394.01 GiB`) | `1.57x` vs `257,184.15 MiB` uploaded |
| `/proc/PID/io` `write_bytes` | `7,249,920` B (`6.91 MiB`) | No SSD write thrashing |
| NVMe `hwmon` temp | Not logged | Add `hwmon` polling before any future runs |

### Per-Phase Read Bandwidth (from `m1_mem.csv`)
| Phase | Duration | `read_bytes` Delta | Avg Read BW | Peak GPU |
| --- | --- | --- | --- | --- |
| `cold_load` | `5.0 s` | `4,706.8 MiB` | `939.5 MiB/s` | `5,344.0 MiB` |
| `short_prompt` | `59.1 s` | `108,314.0 MiB` | `1,833.3 MiB/s` | `5,416.6 MiB` |
| `long_prompt` | `96.2 s` | `167,949.7 MiB` | `1,746.7 MiB/s` | `5,530.6 MiB` |
| `tool_call` | `22.5 s` | `36,589.9 MiB` | `1,624.1 MiB/s` | `5,507.4 MiB` |

## Kernel Health Check
- `journalctl -k -b --no-pager | grep -iE "amdgpu.*(timeout|reset|fence)|nvme0n1.*reset"`: **Clean** (zero `amdgpu` timeout/reset/fence events and zero `nvme0n1` reset events).

## Gate 1 Observations
- **Stability & Memory**: Passed. Peak total GPU stayed at `5,530.6 MiB` (`613.4 MiB` below the `6,144 MiB` cap), zero kernel errors, and `O_DIRECT` bypassed the page cache during streaming (`Cached` stayed flat while reading `~312 GiB`).
- **Bottleneck**: Decode is heavily NVMe-stream bound (`~5.3–6.2 tok/s` at `45.90%` cache hit rate, averaging `~1.75–1.83 GiB/s` sustained read bandwidth, well below the SN5000S's sequential ceiling).
- **Read Amplification**: `/proc/PID/io` `read_bytes` was `1.24x` the uploaded expert bytes (`319,911 MiB` vs `257,184 MiB`), and `llama_moe_cache` logged `403,467 MiB` direct I/O read (`1.57x`).
- **Next Decision (STOPPED at Gate 1)**: Awaiting user review before running an untruncated coding quality test or deciding on Milestone 2 (`crates/repack` + custom Rust runtime).
