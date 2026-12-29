# Qwen4-35B-A3B (`UD-IQ2_XXS`) 512 MiB UMA ROCm Tuning Report

## Hardware Check (`hipGetDeviceProperties()`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`)
- Default WGP mode: `name=AMD Radeon 680M gcnArch=gfx1030 mpc=6 warp=32 shmem=65536`
- `GPU_ENABLE_WGP_MODE=0`: `name=AMD Radeon 680M gcnArch=gfx1030 mpc=12 warp=32 shmem=65536`
- BIOS UMA carveout: `512 MiB` VRAM (`536,870,912` B), `12,288 MiB` GTT, `14,477 MiB` OS-visible `MemTotal`.

## Side-by-Side Table (`--temp 0 --seed 42`, Pass B MTP `n-max 2`, `-fa on`, `IG=0`, `cpu_share=0`, `-ub 512`, `-c 8192`)
| Metric | Arm A (`3072`, default WGP `mpc=6`) | Arm B (`3072`, `WGP=0` `mpc=12`) | **Arm C (`3584`, `WGP=0` `mpc=12`, WINNER)** | Arm D (`3584`, `WGP=0`, `nbatch_K=128`, REVERTED) |
| --- | --- | --- | --- | --- |
| Cold load to `/health` | `2.52 s` | **`2.01 s`** | **`2.01 s`** | `3.01 s` |
| **Total wall (`short+long+tool`)** | `72.17 s` | `70.82 s` | **`65.67 s`** | `71.56 s` (`+5.89 s` slower) |
| Short (`pp=584`, `tg=256`) | `100.56` pp / `18.01` tg (`19.97 s`) | **`105.22` pp** / `20.30` tg (`18.12 s`) | `104.49` pp / **`22.64` tg** (`16.86 s`) | `100.61` pp / `19.91` tg (`18.62 s`) |
| Short accept rate (~tok/step) | `121/268` (`45.1%`, ~`1.90`) | `145/220` (`65.9%`, ~`2.32`) | **`145/220` (`65.9%`, ~`2.32`)** | `145/220` (`65.9%`, ~`2.32`) |
| Long (`pp=5157`, `tg=256`) | `156.37` pp / **`20.13` tg** (`45.48 s`) | `161.38` pp / `18.05` tg (`45.92 s`) | **`176.40` pp** / `19.75` tg (`42.00 s`) | `152.70` pp / `19.77` tg (`46.51 s`) |
| Long accept rate (~tok/step) | **`132/244` (`54.1%`, ~`2.08`)** | `129/250` (`51.6%`, ~`2.03`) | `129/250` (`51.6%`, ~`2.03`) | `129/250` (`51.6%`, ~`2.03`) |
| Tool call (`pp=227`, `tg=81`) | `73.74` pp / `22.00` tg (`6.72 s`, valid) | `74.18` pp / `21.53` tg (`6.78 s`, valid) | `76.60` pp / `20.82` tg (`6.81 s`, valid) | **`77.48` pp / `22.92` tg** (`6.43 s`, valid) |
| Tool call accept rate (~tok/step) | `53/56` (`94.6%`, ~`2.89`) | `53/56` (`94.6%`, ~`2.89`) | `53/56` (`94.6%`, ~`2.89`) | `53/56` (`94.6%`, ~`2.89`) |
| `ubatch <= 8` hit rate / uploaded | `91.32%` / `14,523.1 MiB` | `89.69%` / `15,995.3 MiB` | **`91.65%`** / **`12,968.8 MiB`** | `91.64%` / `12,973.8 MiB` |
| `direct I/O` / `read_bytes` | `63.3` / `64.5 GiB` | `64.1` / `65.1 GiB` | **`56.7` / `57.6 GiB`** | `56.7` / `57.6 GiB` |
| Peak VRAM / GTT / Total GPU | `460.1` / `6,543.5` / `7,003.6 MiB` | `478.8` / `6,550.3` / `7,010.0 MiB` | `459.1` / `7,074.3` / `7,533.3 MiB` | `454.1` / `7,052.7` / `7,506.9 MiB` |
| Peak RSS / Min `MemAvailable` | `2,947.7` / `3,513.3 MiB` | `2,958.3` / **`3,725.8 MiB`** | `2,920.9` / `3,430.3 MiB` | `2,920.3` / `2,898.2 MiB` |
| Start NVMe `hwmon3` (`t1` / `t2`) | `40.9` / `41.9 C` | `54.9` / `61.9 C` | `53.9` / `54.9 C` | `52.9` / `55.9 C` |
| Peak NVMe `hwmon3` (`t1` / `t2`) | **`56.9` / `75.8 C`** | `61.9` / `81.8 C` | `61.9` / `80.8 C` | `62.9` / `82.8 C` |
| `journalctl -k -b` (new events) | **Clean** (0 events) | **Clean** (0 events) | **Clean** (0 events) | **Clean** (0 events) |

- Note on `~tok/step`: computed from `1 + n_max * (draft_n_accepted / draft_n)` with `n_max = 2` (exact `draft_n_accepted / draft_n` ratios shown beside it).
- Note on live sampling: keep default sampling (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5`) for interactive/live use; `--temp 0 --seed 42` was used solely for deterministic paired deltas.

## Patch Decisions
- **Kept**: [fattn_rdna_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_rdna_patch.diff) (`DKQ=256, DV=256` `nthreads: 256 -> 128`).
- **Reverted**: [fattn_nbatchk_patch.diff](file:///home/triadwoozie/Documents/LLM/benchmarks/fattn_nbatchk_patch.diff) (`F16, F16, 256, 256` `nbatch_K: 256 -> 128` for `ncols=4, 8, 16`) — it regressed total wall time by `+5.89 s` (`71.56 s` vs `65.67 s`, mostly long-prompt prefill `176.40 -> 152.70 tok/s`). Diff retained for reference; `llama.cpp` reverted to `fattn_rdna_patch.diff` only and rebuilt.

## Artifacts
- [arm_a_3072_wgpdef.json](file:///home/triadwoozie/Documents/LLM/benchmarks/arm_a_3072_wgpdef.json), [arm_b_3072_wgp0.json](file:///home/triadwoozie/Documents/LLM/benchmarks/arm_b_3072_wgp0.json), [arm_c_3584_wgp0.json](file:///home/triadwoozie/Documents/LLM/benchmarks/arm_c_3584_wgp0.json), [arm_d_3584_wgp0_nbk128.json](file:///home/triadwoozie/Documents/LLM/benchmarks/arm_d_3584_wgp0_nbk128.json)
- [qwen4_512uma_mem.csv](file:///home/triadwoozie/Documents/LLM/benchmarks/qwen4_512uma_mem.csv)
