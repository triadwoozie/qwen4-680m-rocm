# Milestone 1 - DFlash2 (`n-max 5`, `4096 MiB` MoE Cache) & Thermal Abort

> [!WARNING]
> **Thermal Abort**: `dflash2_4096_n5` was manually stopped during `coding_full` (token ~302) because NVMe `hwmon3` `temp1` (`Composite`) reached **`78.8 °C`** (`temp1_max = 83.85 °C`, `temp1_crit = 87.85 °C`) and `temp2` (`Sensor 1` / controller) reached **`97.8 °C`**. `short`, `long`, and `tool_call` completed fully before the abort.

## Configuration
- **Target**: `~/models/cascade-3-Q4_0-experts-Q8_0.gguf` (`--moe-cache-mib 4096 --moe-cache-cpu-share 0`)
- **Draft**: `~/models/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q4_K_M.gguf` (`354,568,768` bytes, `+C`)
- **Spec flags**: `-md ... -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-sampling probabilistic -fa on --reasoning-budget 2500`
- **Cold load to `/health`**: `9.03 s`
- **Artifacts**: [m1_dflash2_4096_n5.log](file:///home/triadwoozie/Documents/LLM/benchmarks/m1_dflash2_4096_n5.log), [m1_dflash2_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/m1_dflash2_mem.csv)

## Throughput & Speculative Acceptance (`n-max 5` vs Baseline `m1_4096_cs0`)
| Phase | Baseline `m1_4096_cs0` | DFlash2 `n-max 5` | Draft Accepted / Proposed | Accept Rate | Read Bytes Delta |
| --- | --- | --- | --- | --- | --- |
| `short` (`pp=538`, `tg=256`) | `46.14` pp / `5.69` tg (`56.46 s`) | `53.29` pp / **`3.17` tg** (`90.45 s`) | `130 / 625` | `20.8%` | `167.39 GiB` (vs `78.80 GiB`, **`2.12x`**) |
| `long` (`pp=4763`, `tg=256`) | `88.69` pp / `5.79` tg (`97.64 s`) | `87.62` pp / **`3.77` tg** (`121.91 s`) | `145 / 542` | `26.8%` | `225.29 GiB` (vs `148.26 GiB`, **`1.52x`**) |
| `tool_call` (`pp=344`) | `41.31` pp / `6.44` tg (`tg=104`, `24.35 s`) | `41.62` pp / **`6.08` tg** (`tg=88`, `22.59 s`) | `65 / 115` | **`56.5%`** | `44.96 GiB` (vs `37.93 GiB`, `1.19x`) |
| `coding_full` (`max_tokens=4096`) | - | Stopped at `n_gen=302` (`4.56` tg) | - | - | Stopped on NVMe `97.8 °C` |

## Peak Memory & Thermal Telemetry (up to abort at `t=319.06 s`)
| Metric | Value | Notes |
| --- | --- | --- |
| Peak Total GPU (VRAM + GTT) | `8,210.4 MiB` | `951.6` VRAM + `7,258.8` GTT |
| `MemAvailable` floor | `3,279.8 MiB` | Above `1,500 MiB` abort guard |
| `read_bytes` cumulative at abort | `584.69 GiB` (`627.81 GB`) | `rchar = 614.73 GiB`, `syscr = 460,422` |
| **NVMe `temp1` (`Composite`)** | **`78.8 °C`** | `max = 83.85 °C`, `crit = 87.85 °C` |
| **NVMe `temp2` (`Sensor 1`)** | **`97.8 °C`** | Cooled to `89.9 °C` within 1 s after kill |
| `journalctl -k -b` (`amdgpu` / `nvme0n1`) | **Clean** | 0 timeout/reset/fence events |

## Why DFlash2 `n-max 5` Was Slower Than Plain Decode
- On an NVMe-streamed MoE model, verifying `1 + n_max = 6` draft tokens in a single target pass activates **far more unique experts per layer** than decoding 1 token.
- With only `20.8–26.8%` acceptance on free-form reasoning (`short`/`long`), the extra expert reads (`1.52–2.12x`) outweighed the saved forward passes.
- On structured JSON (`tool_call`), acceptance jumped to **`56.5%`** and decode nearly matched baseline (`6.08` vs `6.44 tok/s`).
