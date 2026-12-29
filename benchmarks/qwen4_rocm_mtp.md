# Qwen4-35B-A3B (`UD-IQ2_XXS`) ROCm/HIP MTP Speculative A/B Report

## Hardware & Pre-Run Checks
- `mem_info_vram_total`: `1,073,741,824` B (`1,024 MiB`)
- `mem_info_gtt_total`: `12,884,901,888` B (`12,288 MiB`)
- `uma` sysfs: none present (`/sys/class/drm/card*/device/uma/` not found)
- HIP device: **`ROCm0`** (`AMD Radeon 680M`, `12288 MiB, 12212 MiB free`)
- MTP metadata in shard 1: `qwen4exp.nextn_predict_layers: 1`, `30` `blk.40.*` tensors (`blk.40.ffn_{down,gate,up}_exps.weight`, attention, and HC tensors)

## Side-by-Side Comparison (`3072 MiB`, `-fa on` patched, `IG=0`, `cpu_share=0`, `env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `-ub 512`, `-c 8192`)
| Metric | No MTP (`qwen4_rocm_3072_faon`) | MTP Pass A (plain `-cmoe`, `n-max 2`) | **MTP Pass B (`blk.40` on `ROCm0`, `n-max 2`)** |
| --- | --- | --- | --- |
| Cold load to `/health` | **`2.51 s`** | `2.53 s` | `2.54 s` |
| Short (`pp=584`, `tg=256`) | **`108.07` pp** / `17.24` tg (`20.20 s`) | `93.53` pp / `15.84` tg (`22.34 s`) | `100.08` pp / **`19.79` tg** (`18.72 s`, **`+14.8%`**) |
| Short accept rate | - | `108 / 291` (`37.1%`) | **`134 / 239` (`56.1%`)** |
| Long (`pp=5157`, `tg=256`) | `158.57` pp / `17.13` tg (`47.25 s`) | `157.86` pp / `16.61` tg (`47.86 s`) | **`167.67` pp / `17.16` tg** (`45.47 s`) |
| Long accept rate | - | **`121 / 266` (`45.5%`)** | `118 / 272` (`43.4%`) |
| Tool call (`pp=227`, thinking ON) | `75.71` pp / `13.64` tg (`8.72 s`, valid) | `71.32` pp / `19.76` tg (`7.24 s`, valid) | **`75.88` pp / `20.95` tg** (`6.77 s`, valid, **`+53.6%`**) |
| Tool call accept rate | - | **`53 / 56` (`94.6%`)** | `52 / 56` (`92.9%`) |
| `ubatch <= 8` hit rate / uploaded | **`91.95%`** / `13,476.27 MiB` | `91.41%` / `15,578.48 MiB` | `90.33%` / `16,285.53 MiB` |
| `direct I/O` / `read_bytes` | **`60.2` / `61.3 GiB`** | `65.3` / `67.1 GiB` | `64.7` / `65.9 GiB` |
| Peak VRAM / GTT / **Total GPU** | `622.7` / `5,701.3` / **`6,302.6 MiB`** | `569.3` / `6,079.9` / `6,647.7 MiB` | `552.0` / `6,397.2` / `6,947.8 MiB` |
| GTT headroom vs `mem_info_gtt_total` (`12,288 MiB`) | `6,586.7 MiB` | `6,208.1 MiB` | `5,890.8 MiB` |
| Peak RSS / Min `MemAvailable` | **`2,265.7` / `3,784.3 MiB`** | `2,909.2` / `3,372.3 MiB` | `2,936.5` / `3,100.9 MiB` |
| Start NVMe `hwmon3` (`temp1` / `temp2`) | - | `49.9 C` / `50.9 C` | `54.9 C` / `55.9 C` |
| Peak NVMe `hwmon3` (`temp1` / `temp2`) | `65.8 C` / `84.8 C` | **`62.9 C` / `82.8 C`** | `63.9 C` / `83.8 C` |
| `journalctl -k -b` (new events) | **Clean** (0 events) | **Clean** (0 events) | **Clean** (0 events) |

- Artifacts:
  - [qwen4_rocm_3072_mtp_a.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_3072_mtp_a.json), [qwen4_rocm_3072_mtp_a.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_3072_mtp_a.log)
  - [qwen4_rocm_3072_mtp_b.json](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_3072_mtp_b.json), [qwen4_rocm_3072_mtp_b.log](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_3072_mtp_b.log)
  - [qwen4_rocm_mtp_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_rocm_mtp_mem.csv)

## Verdict
- **Pass B (`-ot 'blk\.40\.ffn_.*_exps=ROCm0'` before `-cmoe` + `--spec-type draft-mtp --spec-draft-n-max 2`) is the clear winner**:
  - Beats the `17.1–17.2 tok/s` no-MTP baseline on **every** workload: **`19.79 tok/s`** short (`+14.8%`), **`17.16 tok/s`** long (faster wall time `45.47 s` vs `47.25 s`, `167.67 tok/s` pp), and **`20.95 tok/s`** tool call (`+53.6%`, `92.9%` acceptance).
  - Keeps NVMe **`temp2` at `83.8 C`** (under `85 C` and cooler than no-MTP's `84.8 C`), `Min MemAvailable = 3,100.9 MiB`, `5,891 MiB` GTT headroom, and zero kernel resets.
  - Trade-off: `~+645 MiB` GPU memory (`6,947.8` vs `6,302.6 MiB`) and `~+670 MiB` RSS (`2,936.5` vs `2,265.7 MiB`).
