# Qwen4-35B-A3B: Unsloth Dynamic v3.5 `UD-IQ1_M` vs Installed `UD-IQ2_XXS` (`9bf1758`)

Status: Step 0 complete, running Step 1 (`UD-IQ2_XXS` baseline).

## Step 0 - Read-Only Preflight & HF Size Audit
- **Installed `MODEL=`** (from `run-qwen4.sh`): `/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
  - Shard 1: `11,876,524,128` bytes, `mtime 2026-12-28 17:34:32`
  - Shard 2 (symlink -> `/home/triadwoozie/models/qwen4/`): `11,520,258,240` bytes, `mtime 2026-12-28 17:50:40`
- **Disk free**: `/` (`/models/qwen4`): `16G` (`73%` used); `/home`: **`86G` (`80%` used)**.
- **Baseline desktop**: `MemAvailable = 11,278 MiB`, `SwapUsed = 737 MiB`, `VRAM = 420.0 MiB`, `GTT = 255.4 MiB`, `TotalGPU = 675.5 MiB`, NVMe `41.9 / 41.9 C`, no `llama-server` running, `rustc 1.100.0`.
- **HF API (`unsloth/Qwen4-35B-A3B-GGUF` at `main` = `b068eeccbecff93347583944ec4d42bca763b8ce`)**:
  - `UD-IQ1_M` shard 1: **`11,463,876,704` bytes** (**`-412,647,424` bytes / `-0.38 GiB`** vs installed `UD-IQ2_XXS` shard 1)
    - LFS SHA256: `f531de246bfa3f7d1a5b4a3c8e5782a6637ca29b50d2cdef93287eb86ca8e83e`
  - `UD-IQ1_M` shard 2: `11,520,258,240` bytes
    - LFS SHA256: `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (**EXACT MATCH** with installed shard 2; symlink reusable!)
  - `UD-IQ2_XXS` v3.5 shard 1 (reference only, not downloaded): `12,396,617,824` bytes, `sha256 = ec9685f94d5e0340e5a13c1064d6aaaf0b595fc7720ac4c2bc808fc5a5d5fa80`
- **Eligibility**: `UD-IQ1_M` v3.5 shard 1 is `0.38 GiB` **smaller** than installed `UD-IQ2_XXS`, and `/home` has `86G` free (`~75G` left after download). Eligible for Step 2.

## Step 1 - `UD-IQ2_XXS` (`9bf1758`) Baseline (64K `q8_0`, `3584 MiB`, `backend_sampling=1`)
- **Frozen script**: `benchmarks/qwen4_intel_suite.py` (`sha256 = 261dd7c8a71eb7df254fe423c33e42949414d787d0815de7da65d8ec17a09403`)
- **Speed battery**: cold load `6.02 s`, `short`: `15.85 s` (`111.09 pp / 24.09 tg`, `141/226`, `92.04 ms/step`), `long`: `30.67 s` (`254.90 pp / 24.20 tg`, `140/230`, `90.83 ms/step`), `tool_call`: `6.25 s` (`75.53 pp / 25.52 tg`, `51/58`), `pal_2 / pal_3`: **`28.85 / 29.45 tg`** (`83.50 / 81.81 ms/step`), `prose`: `22.31 tg` (`82.88 ms/step`).
- **Intelligence (first 10 tasks before NVMe thermal abort)**: **`9 / 10 passed`**
  - `rust_lru`: FAIL (`errs=39`, `26.6 tg`, `232.35 s`, **`max_40ch_repeat=54`** — looping at `pp=0.0` / `max_tokens=6144`!)
  - `py_merge_intervals`: PASS (`35.52 s`, `rep=1`)
  - `py_bugfix`: PASS (`27.69 s`, `rep=2`)
  - `rust_borrow_fix`: PASS (`21.47 s`, `rep=2`)
  - `math_mod`: PASS (`9`, `21.02 s`)
  - `math_bayes`: PASS (`19/217`, `19.61 s`)
  - `logic_sched`: PASS (`10.76 s`)
  - `math_rate`: PASS (`48`, `11.10 s`)
  - `if_json_schema`: PASS (`exact=True`)
  - `if_neg_constraint`: PASS (`wc=[10, 11, 11]`, `bad=[]`)
- **Telemetry**: Peak GPU `9,332.5 MiB`, Peak RSS `2,580.4 MiB`, Min `MemAvailable = 2,456.3 MiB`, NVMe **`68.8 / 88.8 C` (thermal abort triggered cleanly after `if_neg_constraint`**, concurrent with `task-778` downloading to the same NVMe). `journalctl -k -b`: Clean (`0/0`).
- **Tail 4 tasks (`qwen4_intel_tail_iq2xxs.json`)**:
  - `tool_select_nested`: **PASS** (`8.42 s`)
  - `tool_abstention`: **PASS** (`4.11 s`)
  - `niah_20k` (`21,213` tok): **PASS (`3/3` needles!)**, `226.7 pp`, `113.05 s`
  - `claude_code_edit`: **PASS** (`12.76 s`)
  - Tail telemetry: Peak GPU `9,285.9 MiB`, Peak RSS `2,688.3 MiB`, Min Avail `2,326.7 MiB`, NVMe `63.9 / 83.8 C`, `dmesg`: Clean (`0/0`).
- **Complete `UD-IQ2_XXS` Baseline Total**: **`13 / 14 PASSED`** (only failure: `rust_lru` looping at `pp=0.0`, `rep=54`).

## Step 2 - Staged `UD-IQ1_M` v3.5 (`b068eecc`)
- Directory: `/home/triadwoozie/models/qwen4-iq1m-v35/` (`+C` set).
- Shard 1: `11,463,876,704` bytes (`-0.38 GiB` vs installed `UD-IQ2_XXS`), SHA256 `f531de246bfa3f7d1a5b4a3c8e5782a6637ca29b50d2cdef93287eb86ca8e83e` **OK**, `+C`.
- Shard 2: symlinked to `/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (exact LFS SHA256 match).
- Header check: `nt=911`, `blk40_tensors=30` (MTP head present). Dynamic v3.5 raised `Q8_0` (type 8) from `232 -> 332` and `Q5_K` (type 13) from `1 -> 32`.

## Step 3 - Speed & Intelligence Side-by-Side (`64K q8_0`, `3584 MiB`, `backend_sampling=1`)
Frozen script: `benchmarks/qwen4_intel_suite.py` (`sha256 = 261dd7c8a71eb7df254fe423c33e42949414d787d0815de7da65d8ec17a09403`).

### Speed & Hardware
| Metric | `UD-IQ2_XXS` (`9bf1758`) | `UD-IQ1_M` v3.5 | Winner |
| --- | ---: | ---: | --- |
| Cold load | `6.02 s` | **`4.52 s`** | `IQ1_M` |
| `short` (wall / pp / tg / ms/step) | **`15.85 s` / `111.09` / `24.09` / `92.04`** | `17.25 s` / `103.95` / `21.92` / `93.05` | **`IQ2_XXS` (`+9.9%` tg)** |
| `long` (wall / pp / tg / ms/step) | **`30.67 s` / `254.90` / `24.20` / `90.83`** | `31.97 s` / `252.01` / `21.98` / `96.70` | **`IQ2_XXS` (`+10.1%` tg)** |
| `tool_call` (wall / pp / tg / ms/step) | **`6.25 s` / `75.53` / `25.52` / `104.50`** | `6.68 s` / `68.23` / `24.78` / `111.34` | **`IQ2_XXS` (`+3.0%` tg)** |
| `pal_2 / pal_3` tg (ms/step) | **`28.85 / 29.45`** (`83.50 / 81.81`) | `26.02 / 27.18` (`91.20 / 87.33`) | **`IQ2_XXS` (`+8.4-10.9%` tg)** |
| `prose` tg (ms/step) | **`22.31`** (`82.88`) | `20.41` (`89.56`) | **`IQ2_XXS` (`+9.3%` tg)** |
| Peak GPU (MiB) | **`9,332.5`** | `9,517.7` (`+185.2`) | **`IQ2_XXS`** |
| Peak RSS (MiB) | `2,580.4` | **`2,494.0`** | `IQ1_M` |
| Min `MemAvailable` (MiB) | **`2,456.3`** | `2,029.7` (`-426.6`) | **`IQ2_XXS`** |
| NVMe peak t1 / t2 | `68.8 / 88.8 C` (abort at task 11) | `67.8 / 88.8 C` (abort at task 4) | `IQ2_XXS` (completed 10 vs 3 tasks) |
| `journalctl -k -b` | Clean (`0/0`) | Clean (`0/0`) | Tie |

### Intelligence (Pass/Fail & Reasoning Token Explosion)
| Task | `UD-IQ2_XXS` (`9bf1758`) | `UD-IQ1_M` v3.5 |
| --- | --- | --- |
| `rust_lru` (`pp=0.0`, `max=6144`) | FAIL (`errs=39`, `232.35 s`, `reas~2,858 / cont~2,327`, `finish=length`, `rep=54`) | FAIL (`errs=0`, `250.99 s`, **`reas~5,438 / cont~0`**, `finish=length`, `rep=16`) |
| `py_merge_intervals` | **PASS** (`35.52 s`, `reas~380 / cont~494`, `stop`, `rep=1`) | **FAIL** (`83.09 s`, **`reas~2,030 / cont~0` (+434%!)**, `finish=length`, `rep=4`) |
| `py_bugfix` | **PASS** (`27.69 s`, `reas~552 / cont~102`, `stop`, `rep=2`) | PASS (`59.23 s`, **`reas~1,246 / cont~202` (+126%!)**, `stop`, `rep=1`) |
| `rust_borrow_fix` | **PASS** (`21.47 s`, `reas~322 / cont~122`) | (aborted on NVMe `temp2=88.8 C`) |
| `math_mod` / `math_bayes` / `logic_sched` / `math_rate` | **4 / 4 PASS** (`9`, `19/217`, exact JSON, `48`) | (aborted) |
| `if_json_schema` / `if_neg_constraint` | **2 / 2 PASS** (`exact=True`, `wc=[10,11,11]`) | (aborted) |
| `tool_select_nested` / `tool_abstention` | **2 / 2 PASS** (`8.42 s`, `4.11 s`) | (aborted) |
| `niah_20k` (`21,213` tok) | **PASS (`3/3` needles, `226.7 pp`, `113.05 s`)** | (aborted) |
| `claude_code_edit` | **PASS** (`12.76 s`) | (aborted) |
| **TOTAL** | **`13 / 14 PASSED`** | **`1 / 3` completed before thermal abort** |

## Step 4 - Verdict & Side Bonus (Claude Code vs OpenCode)
- **Model verdict: STAY on `UD-IQ2_XXS` (`9bf1758`)**. `UD-IQ1_M` v3.5 is **8-11% slower per token**, uses **`+185 MiB` more Peak GPU**, and suffers severe **reasoning-token bloat** (`+126%` to `+434%` thinking tokens, emitting **0 content tokens** on both `rust_lru` and `py_merge_intervals`). Do NOT switch.
- **No files deleted yet**. Pending your approval, delete the staged `UD-IQ1_M` v3.5 shard (`10.67 GiB` freed):
  ```bash
  rm -rf /home/triadwoozie/models/qwen4-iq1m-v35
  ```
- **Claude Code vs OpenCode verdict**: OpenCode (`opencode-local`, `qwen4-local/qwen4-35b-a3b`) **beat** Claude Code on the 4-bug `TTLCache` task (**PASS `4/4` in `163.88 s`** vs Claude Code timeout **`FAIL 1/4` at `240.02 s`**). Replaced `claude-local` with `opencode-local` in `~/.zshrc` and updated `~/.agents/skills/qwen4-local-worker/SKILL.md`.
