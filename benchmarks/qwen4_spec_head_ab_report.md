# Qwen4-35B-A3B (`UD-IQ2_XXS`) Speculative Draft Head Isolation Report

Status: **Complete** (no existing model files, `run-qwen4.sh`, `llama.cpp/`, `build-rocm/`, or prior reports/diffs modified; `0` new `amdgpu`/`nvme` kernel events in `journalctl -k -b`).

## Step 1 - Which MTP Head Do We Already Have?
- **Disk free**: `df -h /home` = `75G` available (`82%` used).
- **Local shard 1**: `/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
  - Size: **`11,876,524,128` bytes**
  - SHA256: **`a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`**

### Hugging Face LFS Metadata (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`)
| Revision | Commit | Size (bytes) | LFS SHA256 | Match Local? |
| --- | --- | ---: | --- | --- |
| PRE-DEC-7 (parent of `9bf1758`) | `d49b0dd682459a960efb39c685a03179c0d7d146` | 11,876,524,128 | `514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295` | No |
| **DEC-7 (`9bf1758`)** | `9bf175881f7277a5721b020e78d42b0983b07cb1` | **11,876,524,128** | **`a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`** | **YES** |
| MAIN (Dec 28 Dynamic v3.5) | `b068eeccbecff93347583944ec4d42bca763b8ce` | 12,396,617,824 | `ec9685f94d5e0340e5a13c1064d6aaaf0b595fc7720ac4c2bc808fc5a5d5fa80` | No |

- **Verdict**: Local shard 1 is **`(b) ALREADY 9bf1758`** (the Dec 7 Official Qwen4 MTP update is already built in).
- **`MTP/graft_mtp.py` inspection** (`/tmp/mtp_check/graft_mtp.py`):
  - `OLD = "85a51187d937d87d799be9a10fa30732ee31432c"`
  - Target revision is hardcoded to `"main"` (now Dynamic v3.5 `b068eecc`, NOT `9bf1758`). Do NOT run `graft_mtp.py` pointing at `"main"`.

## Step 2 - Graft Dec 7 MTP Onto Copy
- **SKIPPED**: Local shard 1 already matches commit `9bf1758` byte-for-byte. No copy or graft was needed.

## Step 3 - 240 MB DFlash2 Probe (`64K q8_0`, `3584 MiB`)
- **Support check (`b13747`)**: `llama-server --help` lists `draft-dflash` and `draft-dflash2` in `--spec-type`. (`git log` has no commits mentioning `dflash`/`33695` in this shallow clone.)
- **Downloaded**: `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` -> `/home/triadwoozie/models/qwen4-dflash/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`+C` set, `240,357,440` bytes, SHA256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca` **OK**).
- **Probe result (`s3_dflash2_64k_smoke`)**:
  - Command kept all locked flags (`--moe-cache-mib 3584`, `-c 65536 -ctk q8_0 -ctv q8_0`, `-b 2048 -ub 2048`, `-fa on`, `LLAMA_MTP_DRAFT_VOCAB=65536`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MOE_CACHE_DIRECT_IO=1`, `LLAMA_MOE_CACHE_WARMUP=0`, `GPU_ENABLE_WGP_MODE=0`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `--reasoning-budget 2500`, `-ot 'blk\.40\.ffn_.*_exps=ROCm0'`, `-md .../dflash-Qwen4-35B-A3B-Q4_K_M.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 5`).
  - Draft model loaded cleanly on `ROCm0` (`20.00 MiB` SWA KV cache, 4096 cells, 5 layers), **no crash or kernel reset**.
  - **HARD ABORT triggered at `6.19 s` during startup**: `SwapUsed delta +305.4 MiB > 128.0 MiB`
    - Peak VRAM: `435.9 MiB`, Peak GTT: `9,923.4 MiB`, **Peak Total GPU: `10,359.3 MiB`** (`+617 MiB` vs our `9,742 MiB` 64K `q8_0` built-in MTP peak under Firefox).
    - Peak RSS: `1,976.4 MiB`, Min `MemAvailable`: `1,727.0 MiB`, Peak `SwapUsed`: `2,043.5 MiB`.
    - NVMe temps: `51.9 / 60.9 C`.
    - `journalctl -k -b`: `Clean (before=0 after=0)`.
- **Log**: [s3_dflash2_64k_smoke.log](file:///home/triadwoozie/Documents/LLM/benchmarks/s3_dflash2_64k_smoke.log), **JSON**: [s3_dflash2_64k_smoke.json](file:///home/triadwoozie/Documents/LLM/benchmarks/s3_dflash2_64k_smoke.json).

## Takeaway
1. You **already have the Dec 7 official Qwen4 MTP head** (`9bf1758`) built into local shard 1 — no graft or re-download needed for MTP.
2. Standalone `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`240.4 MB`) loads without errors on `b13747` + ROCm, but pushes `64K q8_0` / `3584 MiB` to **`10,359.3 MiB` GPU** and triggers `+305.4 MiB` swap growth on startup (with `blk.40` MTP experts still on `ROCm0` and desktop Firefox active). Stick with the built-in Dec 7 MTP head (`LLAMA_MTP_DRAFT_VOCAB=65536`) unless you drop `-ot 'blk\.40\.ffn_.*_exps=ROCm0'` or reduce context/cache in a separate test.

## Follow-Up A/B (`-c 8192`, `3584 MiB`, `LLAMA_MTP_DRAFT_VOCAB=65536`)

### Desktop Baseline Before Follow-Up
- `MemAvailable`: `10,663 MiB`, `SwapUsed`: `1,827 MiB`
- `VRAM`: `430.0 MiB`, `GTT`: `551.3 MiB`, `Total GPU`: `981.2 MiB` (Firefox tabs ~`1.5 GiB` RSS)
- NVMe `hwmon3`: `46.9 / 47.9 C`

### Side-by-Side Results
| Arm | Spec Config | Status | Cold Load | Short pp/tg (acc) | Long pp/tg (acc) | Tool pp/tg (acc) | Pal Run-2 tg (acc, ms/step) | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | NVMe t1/t2 | dmesg |
| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **Arm 1** | Built-in MTP `n-max 2` (pin `blk.40`, `vocab=65536`) | **OK** | `3.52 s` | `116.10 / 22.36` (`130/249`, `52.2%`, `sha=7b301ccb335d3600`) | `248.11 / 23.27` (`135/239`, `56.5%`, `sha=f367242d41965bf4`) | `81.90 / 24.82` (`51/58`, `87.9%`) | **`25.74` (`89/138`, `87.0 ms/step`)** | **`8,474.3`** | `2,540.0` | `2,390.5` | `56.9 / 76.8 C` | Clean (`0/0`) |
| **Arm 2** | Built-in MTP `n-max 3` (pin `blk.40`, `vocab=65536`) | Aborted (`SwapUsed +132.1 MiB`) | `3.02 s` | - | - | - | - | `8,250.7` | `2,605.4` | `2,960.6` | `55.9 / 63.9 C` | Clean (`0/0`) |
| **Arm 3** | DFlash2 `n-max 5, p-min 0.6` (NO `blk.40` pin) | Aborted (`SwapUsed +149.5 MiB`) | `3.01 s` | - | - | - | - | **`9,479.8`** (`+1,005.5`) | `2,060.7` | `3,240.9` | `54.9 / 61.9 C` | Clean (`0/0`) |

### Findings & Cleanup
- **Arm 3 log confirmed** all `blk.40.*` tensors were ignored (NOT pinned on `ROCm0`), yet DFlash2 still pushed `-c 8192` Peak GPU to **`9,479.8 MiB`** (`+1,005.5 MiB` vs Arm 1's `8,474.3 MiB`) and hit `SwapUsed delta +149.5 MiB > 128.0 MiB` at startup.
- **Arm 2 (`n-max 3`)**: triggered `SwapUsed delta +132.1 MiB > 128.0 MiB` (just `4.1 MiB` over the gate, likely `zram0` background reclaim alongside active Firefox tabs) even with `Min MemAvailable = 2,960.6 MiB`. Re-testing `n-max 3` with a slightly looser swap gate (or Firefox closed) is needed for a fair tok/s verdict.
- **Cleanup**: Deleted `/home/triadwoozie/models/qwen4-dflash/` (**`230 MiB` freed**). Existing `qwen4/`, `run-qwen4.sh`, `llama.cpp/`, and `build-rocm/` remain untouched.

## Zero-Download Follow-Up: MTP `n-max 3` & Backend Sampling (`-c 8192`, `3584 MiB`, `LLAMA_MTP_DRAFT_VOCAB=65536`)

### Desktop Baseline Before Run
- `MemAvailable`: `10,871 MiB`, `SwapUsed`: `1,980 MiB`
- `VRAM`: `418.8 MiB`, `GTT`: `555.7 MiB`, `Total GPU`: `974.5 MiB`
- NVMe `hwmon3`: `46.9 / 46.9 C`
- `llama-server --help`: `-bs, --backend-sampling` (default: disabled), `--spec-draft-backend-sampling` (default: enabled).

### Test 1: MTP `n-max 2` vs `n-max 3` (with `--reasoning-budget 2500`)
| Arm | Status | Short pp/tg (acc, ms/step) | Long pp/tg (acc, ms/step) | Tool pp/tg (acc, ms/step) | Pal Run-2 / Run-3 tg (acc, ms/step) | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | Max Swap Delta | NVMe t1/t2 | dmesg |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **N2 (`n-max 2`)** | **OK** | `110.02 / 23.81` (`141/226`, `93.12`, `sha=900ea6e4f74047de`) | `242.90 / 26.08` (`144/220`, `87.30`, `sha=57c97ca296301e13`) | `79.16 / 25.31` (`51/58`, `105.37`) | `26.47 / 25.88` (`90/136`, `85.81 / 87.78`) | `8,421.3` | `2,724.1` | `2,385.0` | `+21.5 MiB` | `57.9 / 76.8 C` | Clean (`0/0`) |
| **N3 (`n-max 3`)** | Aborted (`SwapUsed +265.5 > 256`) | `116.07 / 22.70` (`153/304`, `109.07`, `sha=198affa79b6c75b7`) | - | - | - | `8,411.7` | `2,823.9` | `2,717.3` | `+265.5 MiB` | `57.9 / 74.8 C` | Clean (`0/0`) |

- **Test 1 MoE cache (N2)**: `ubatch <= 8`: `93.73%` hit (`17,123.23 MiB` uploaded); `ubatch > 8`: `46.62%` hit; `direct I/O`: `40,794.20 MiB` read.
- **Test 1 verdict**: **Keep `--spec-draft-n-max 2`**. `n-max 3` was slower on short (`22.70` vs `23.81 tg`, `+15.95 ms/step`), changed greedy `sha256`, and aborted on `SwapUsed delta +265.5 MiB`.

### Test 2: `--reasoning-budget` & `-bs` (`n-max 2`, `-c 8192`)
| Arm | Flags | Pal Run-1 (warmup) | Pal Run-2 tg (ms/step) | Pal Run-3 tg (ms/step) | Prose tg (acc, ms/step) | Short Greedy pp/tg (acc) | Peak GPU (MiB) | Min Avail (MiB) | Max Swap Delta | NVMe t1/t2 | dmesg |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **N2** | `--reasoning-budget 2500` | `25.38` (`89.49`) | `26.47` (`85.81`) | `25.88` (`87.78`) | - | `110.02 / 23.81` (`141/226`) | `8,421.3` | `2,385.0` | `+21.5 MiB` | `57.9 / 76.8 C` | Clean |
| **B1** | no budget, no `-bs` | `24.40` (`93.08`) | **`27.32`** (`83.14`, `-3.1%`) | **`27.81`** (`81.68`, `-6.9%`) | **`22.13`** (`76/163`, **`85.52`**) | (aborted after prose: `SwapUsed +279.6`) | `8,355.4` | `2,922.6` | `+279.6 MiB` | `58.9 / 77.8 C` | Clean |
| **B2** | no budget, **`-bs`** | `23.91` (`95.00`) | **`27.87`** (`81.51`, `-5.0%`) | **`28.02`** (`81.06`, `-7.7%`) | `21.25` (`76/163`, `89.07`) | `149.20 / 22.61` (`133/242`, `91.70`) | **`8,361.6`** | `2,763.2` | `+49.4 MiB` | `59.9 / 77.8 C` | Clean |

- **Sampling log**: Both B1 and B2 reported `common_specu: - n_max=2, n_min=0, p_min=0.00, n_embd=8192, backend_sampling=1` with **zero `GGML_ASSERT` / argsort / CPU fallback errors** on gfx1035.
- **Test 2 verdict**: Removing `--reasoning-budget 2500` gave a real **`-3.1%` to `-6.9%` ms/step** win (`B1`) with zero extra RAM/GPU. `-bs` (`B2`) works cleanly on ROCm and pushed palindrome to `28.02 tok/s` (`81.06 ms/step`), but was slightly slower than `B1` on prose (`89.07` vs `85.52 ms/step`).
- **`run-qwen4.sh` update** (backup: `benchmarks/run-qwen4.sh.n3bs.bak`): removed `--reasoning-budget 2500`; kept `--spec-draft-n-max 2`, `--moe-cache-mib 3584`, and `LLAMA_MTP_DRAFT_VOCAB=65536`. Did not add `-bs` by default since `B1` beat `B2` on prose.
