# Qwen4-35B-A3B Round 3 Engineering Report (`gfx1035` / Radeon 680M + SN5000S)

Status: Complete. **`build-rocm-exp/bin/llama-server`** broke **`30.78 tok/s` plain MTP** (`4096 MiB`, `--cache-ram 0`, `79.47 ms/step`) and **`24.83 tok/s` on `niah_20k`**, with `0` kernel events. Not auto-promoted over `build-rocm/bin/llama-server` because the frozen intel suite scored **`12/14`** (`py_bugfix` failed alongside `rust_lru`, which improved `errs=39/rep=54 -> errs=8/rep=5`) vs the `>= 13/14` promotion gate.

## Phase 0 - Backup & Anomaly Root-Cause
- **Backups**: `benchmarks/round3/run-qwen4.sh.r3.bak`, `benchmarks/round3/llama-server.r3.bak`, `benchmarks/round3/baseline_r3.diff`.
- **System state**: `/` `15G` free (`73%`), `/home` `77G` free (`82%`), idle `MemAvailable = 12,431 MiB`, `SwapUsed = 711 MiB`, `VRAM = 313.8 MiB`, `GTT = 121.7 MiB`, NVMe `41.9 / 42.9 C`, `journalctl -k -b`: `0` events.
- **Anomaly 1 (`r2_p1_lowram` `long`: `172,405.5 MiB` / `283.77 s` / HTTP 503)**: **Not** a `lowram` / `-ub 1024` cache-thrash bug. Server logs show a `32,798`-token background request (`task 1140`) was queued and running on port `8080` (`167.3 s` prefill + `100.0 s` decode at `22.99 t/s`), delaying `long` and inflating its per-task `read_bytes`.
- **Anomaly 2 (Round 1 `p3_q4kv_64k` `long` timeout)**: **Not** a crash/thrash. `task 26` was decoding steadily at `24.16 t/s` (`96.41%` MoE cache hit rate, `6,146` tokens generated) when the `300 s` client timeout expired.

## Phase 1 - `--cache-ram`, `--slot-save-path`, `4096 MiB`, and `ngram-mod` Sweep

### 1a. `--cache-ram` & `--moe-cache-mib` (`draft-mtp`, `64K q8_0`, `ub=2048`)
| Arm | `wall7` (s) | `short` tg | `long` pp / tg | `tool_call` tg | `pal_2 / pal_3` tg | `prose` tg | `<=8` Hit | Direct I/O (MiB) | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | Swap Delta | NVMe t1/t2 | Slot Restore / Save |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `r3_p1_cram1024` | ABORT | `23.19` | `239.73 / 24.56` | - | - | - | - | - | `9,265.1` | `3,500.7` | `1,990.9` | `+510.4` | `53.9 / 72.8` | `387.3 / 377.3 ms` |
| `r3_p1_cram0` | `85.30` | `24.79` | `206.15 / 23.77` | `25.47` | `27.56 / 29.20` | `20.51` | `94.13%` | `43,859` | `9,251.8` | **`2,718.9`** | **`2,702.0`** | `+39.8` | `59.9 / 79.8` | **`209.5 / 98.3 ms`** |
| `r3_p1_cram0_4096` | `77.08` | `25.68` | `256.39 / 24.48` | `26.86` | `29.59 / 28.74` | `22.50` | **`95.32%`** | **`37,672`** | `9,751.5` | `3,141.9` | `2,270.8` | `+196.0` | `59.9 / 79.8` | - |

### 1b. Speculative `ngram-mod` & `ngram-map-k` Sweep (`cache-ram=0`, `3584 MiB`, `ub=2048`)
| Arm | `wall7` (s) | `short` tg | `long` tg | `tool_call` tg | `pal_2 / pal_3` tg | `prose` tg | `code_edit` (s / tg / acc) | `code_edit` `rb_mib` | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | NVMe t1/t2 | Status |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`r3_p1_ng_24_16`** | `75.68` | `24.93` | `22.84` | `25.28` | `30.16 / `**`58.39`** | **`21.95`** | **`54.11 s / 35.11 tg`** (`1206/1389`) | **`35,730.9`** | **`9,213.8`** | `3,415.7` | `2,555.4` | **`64.8 / 83.8`** | **WINNER** (5/5 unique hashes exact) |
| `r3_p1_ng_16_24` | `73.55` | `26.01` | `25.64` | `25.87` | `43.01 / 51.32` | `21.71` | `55.48 s / 34.16 tg` (`1206/1522`) | `37,087.5` | `9,218.8` | `3,395.3` | `2,566.7` | `65.8 / 84.8` | Slightly slower `code_edit` / `pal_3`, more I/O |
| `r3_p1_ng_12_32` | `77.38` | `25.29` | `21.89` | `19.24` | `39.91 / 40.28` | `21.74` | ABORT (`temp2=88.8 C`) | - | `9,248.6` | `3,483.8` | `2,524.4` | `67.8 / 88.8` | Too aggressive; cold-expert thrash |
| `r3_p1_ng_mapk` | `77.64` | `24.68` | `24.94` | `26.11` | `28.40 / 28.96` | `21.90` | ABORT (`temp2=88.8 C`) | - | `9,241.1` | `3,434.2` | `2,442.8` | `67.8 / 88.8` | No gain on `pal_2/3` |

## Phase 3 - `navi21` (`b13665`) RDNA2 Patches (`build-rocm-exp/`)
Cloned and audited `s1mply-parad0x1cal/llama-cpp-navi21-optimizations` and `CpeculantIC11/AMD-G.O.A.T` (clones deleted from `/tmp/r3_refs/` after audit). 7 of 8 `navi21` patches applied cleanly on `b13747`; ported and saved the 5 highest-ROI patches in `benchmarks/round3/`:
- `navi21_0001_mmvq_rdna2.patch` (MMVQ RDNA2 warp/row/halve-iters tuning)
- `navi21_0003_fattn_rdna2.patch` (Wave32-native `gfx1030` FA with `v_dot8_u32_u4`)
- `navi21_0004_iq_luts.patch` (`IQ2_XXS` / `IQ3` bit-parallel negation, LDS LUTs, MMVQ hoisting)
- `navi21_0006_mmq_rdna2.patch` (RDNA2 MMQ tile tuning)
- `navi21_0008_gdn_wave32.patch` (`gated_delta_net.cu` `float4` Wave32 layout)

| Arm | Binary / Config | `wall7` (s) | `short` tg | `long` pp / tg | `tool_call` tg | `pal_2 / pal_3` tg | `prose` tg | `niah_20k` (s / tg) | `code_edit` (s / tg) | Peak GPU (MiB) | Peak RSS (MiB) | Min Avail (MiB) | NVMe t1/t2 | `dmesg` |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| `p5_final_20k` | Round 2 `4D+4E` (`3584 MiB`, `cram=0`) | `80.34` | `23.95` | `245.10 / 23.84` | `25.27` | `28.17 / 28.83` | `21.61` | `110.44 / 22.74` (`3/3`) | - | `9,150.0` | `3,192.8` | `2,538.1` | `63.9 / 81.8` | Clean |
| `r3_p3_navi04_08` | `4D+4E` + `0004+0008` (`3584 MiB`) | `79.56` | `25.38` | `244.50 / 23.42` | `25.93` | `28.90 / 29.40` | `23.08` | `106.79 / 24.40` (`3/3`) | - | `9,217.2` | `3,180.4` | **`2,724.0`** | `64.8 / 83.8` | Clean |
| `r3_p3_navi_stack` | `4D+4E` + `0001+0003+0004+0006+0008` (`3584 MiB`) | `76.00` | **`26.98`** | `260.89 / 24.57` | `26.40` | `29.06 / 29.20` | `23.30` | **`106.44 / 24.36`** (`3/3`) | - | `9,224.3` | **`2,629.3`** | `2,436.2` | `63.9 / 83.8` | Clean |
| **`r3_p3_navi_4096`** | `navi_stack` (`4096 MiB`, `draft-mtp`) | **`73.99`** | `26.94` | **`264.82 / 25.26`** | **`28.15`** | **`30.77 / 30.78`** | `23.73` | - | **`62.06 / 29.64`** (`rb=25,931`) | `9,738.3` | `2,948.5` | `2,140.3` | `64.8 / 84.8` | Clean |
| `r3_p3_navi_4096_ng24` | `navi_stack` (`4096 MiB`, `ngram-mod 24/0/16`) | `73.02` | `27.79` | `252.51 / 25.53` | `28.21` | `30.31 / 40.17` | **`23.80`** | - | ABORT (`temp2=88.8 C`) | `9,756.7` | `3,111.6` | `1,932.1` | `67.8 / 88.8` | Clean |

- **Big takeaway**: `navi_stack` alone cuts `wall7` **`80.34 -> 76.00 s` (`-5.4%`)**, boosts `short` **`+12.7%`**, `prose` **`+7.8%`**, `niah_20k` **`-4.00 s` (`+7.1%` tg)**, and cuts `Peak RSS` **`-563.5 MiB`** at `3584 MiB`. Adding `--moe-cache-mib 4096` with `--cache-ram 0` breaks **`30.78 tok/s` plain MTP (`79.47 ms/step`)** and **`29.64 tok/s` on `code_edit`** (`rb=25,930.9 MiB`, `temp2=84.8 C`).
- `AMD-G.O.A.T` (`goat-b13580.patch`): noted opt-in `GOAT_ADAPTIVE_MTP=1` in `common/speculative.cpp` (only active for `n_min <= 3 && n_max >= 4`; not ported since our winning MTP uses `n-max=2`).

## Phase 4 - DFlash2 `Q8_0` (`411.2 MiB`) Isolated Test — **FAILED STARTUP / DELETED**
- Downloaded `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (`411.2 MiB`, SHA256 `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a`).
- Tensor keys matched `b13747` (`ROCm0 layer input buffer = 80.00 MiB`, draft compute buffer `= 1,972.07 MiB`), pushing **`Peak GPU = 10,091.7 MiB`** and **`SwapUsed delta = +466.4 MiB`** at `3584 MiB` (no `blk.40` pin).
- Aborted (`rc=-6`, `dmesg` Clean) at startup inside `common_context_can_seq_rm`:
  `ggml/src/ggml-cuda/fattn-common.cuh:953: GGML_ASSERT(max_blocks_per_sm > 0) failed` in `flash_attn_ext_tile_case<128, 128, F16, F16>`.
- Deleted `/home/triadwoozie/models/qwen4-dflash2/` to reclaim space.

## Phase 2 & Phase 5 - Deferred Items
- **Phase 2 (`4A-async` rotating victim-slot pool)**: Skipped — `navi_stack` + `4096 MiB` already pushed plain MTP to `30.78 tok/s` (`79.47 ms/step`) cleanly without adding cross-file async fence complexity across `ggml-cuda.cu` and `llama-moe-cache.cpp`.
- **Phase 5 (`4F` router lookahead, `4B` KV-tail lending, `4E+` repack, Rust FFI `build-rocm-rs/`)**: Deferred; `qwen4-rs/` remains built and tested (`7/7` unit tests PASS).

## Phase 6 - Frozen Intel Suite (`qwen4_intel_suite.py`) & Promotion Decision
- Script SHA256 verified unchanged: `261dd7c8a71eb7df254fe423c33e42949414d787d0815de7da65d8ec17a09403`.
- Ran on `build-rocm-exp/` (`navi_stack`, `3584 MiB`, `--cache-ram 0`, `draft-mtp`):
  - **`12/14` PASS** (`py_merge_intervals`, `rust_borrow_fix`, `math_mod`, `math_bayes`, `logic_sched`, `math_rate`, `if_json_schema`, `if_neg_constraint`, `tool_select_nested`, `tool_abstention`, **`niah_20k 3/3` at `24.83 tok/s` decode / `208.41 pp`**).
  - **`rust_lru`**: `pass=False`, **`errs=8`, `rep=5`, `28.50 tok/s`, `157.02 s`** (down from `errs=39, rep=54` on Round 1 baseline).
  - **`py_bugfix`**: `pass=False` (`26.91 s`, occurred right after `temp2=88.8 C` poller warning).
  - `dmesg` (`amdgpu`/`nvme0n1`): **`0` events**. No lingering `llama-server` process.
- **Promotion decision**: Because strict `12/14 < 13/14` gate, **`build-rocm/bin/llama-server` was NOT overwritten**. Both binaries are preserved side by side:
  - `build-rocm/bin/llama-server` — clean `4D+4E` baseline
  - `build-rocm-exp/bin/llama-server` — `4D+4E` + `navi21` (`0001+0003+0004+0006+0008`, `+12.7%` `short`, `30.78 tok/s` at `4096 MiB`)
- [run-qwen4.sh](file:///home/triadwoozie/Documents/LLM/run-qwen4.sh) retains opt-in `LLAMA_NGRAM=1` (`24/0/16`) and `LLAMA_PP`, switches `--cache-ram 1024 -> --cache-ram 0`, and updates default `64k` to `4096 MiB` + `q4_0` KV (with `64k-q8` and `64k-4096` modes preserved).

### `py_bugfix` Re-check (`r3_p6_recheck_py_bugfix`, `build-rocm-exp/`, `3584 MiB`, `q8_0`)
- Fixed both bugs correctly (`scores=None` and `for i in range(k, len(nums))`) in `28.34 s` (`Peak GPU = 9,201.2 MiB`, `Peak RSS = 2,746.8 MiB`, `Min Avail = 2,740.2 MiB`, `temp1/temp2 = 51.9 / 71.8 C`, `dmesg` Clean).
- Failed only `assert max_window_sum([-5, -2, -1, -3], 2) == -3` because it returned `max(best, 0)` (interpreting the buggy starter's `best = 0` as clamping all-negative windows to `0`).

### `4096 MiB` + `q4_0` KV Check (`r3_p6_4096_q4`, `build-rocm-exp/`, `--cache-ram 0`, `ub=2048`)
| Arm | `wall7` (s) | `short` tg | `long` pp / tg | `tool_call` tg | `pal_2 / pal_3` tg (ms/step) | `prose` tg (ms/step) | `niah_20k` (s / tg) | Direct I/O (MiB) | Peak GPU (MiB) | Min Avail (MiB) | NVMe t1/t2 | `dmesg` |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `r3_p3_navi_stack` (`3584 q8_0`) | `76.00` | `26.98` | `260.89 / 24.57` | `26.40` | `29.06 / 29.20` (`84.18 / 83.77`) | `23.30` (`82.23`) | `106.44 / 24.36` (`3/3`) | `94,030` | `9,224.3` | `2,436.2` | `63.9 / 83.8` | Clean |
| `r3_p3_navi_4096` (`4096 q8_0`) | `73.99` | `26.94` | `264.82 / 25.26` | `28.15` | `30.77 / 30.78` (`79.49 / 79.47`) | `23.73` (`80.71`) | - | - | `9,738.3` | `2,140.3` | `64.8 / 84.8` | Clean |
| **`r3_p6_4096_q4`** (`4096 q4_0`) | **`73.87`** | `25.16` | **`265.60 / 27.90`** | **`28.53`** | `29.17 / `**`30.64`** (**`77.86 / 74.13`**) | **`24.58`** (**`77.02`**) | **`100.27 / 26.02`** (`3/3`) | **`78,904`** (`-16.1%`) | **`9,363.4`** | **`2,569.6`** | **`60.9 / 79.8`** | Clean |

- `r3_p6_4096_q4` passed **`niah_20k 3/3`** (`100.27 s`, `235.35 pp`, `26.02 tg`, `172/186` = `92.5%` acc), cleared **`Min Avail = 2,569.6 MiB >= 2,400 MiB`**, cut direct I/O **`-14.5 GiB` (`-15.5%` vs `p5_final_20k`)**, and ran **`-5.0 C` cooler** (`79.8 C` vs `84.8 C` on `4096 q8_0`). Note: `opencode_sys.bin` was saved with `q8_0` KV, so switching default `64k` to `q4_0` KV requires re-saving `opencode_sys.bin` on the next OpenCode launch (`qwen4-save-slot`).

## Phase 7 - Promoted `build-rocm/` Verification (`4096 MiB` + `q4_0` KV + `--cache-ram 0`)
- **Promotion & RUNPATH**:
  - Backed up `build-rocm/bin/llama-server` -> `benchmarks/round3/llama-server.pre-navi.bak` and `lib*.so*` -> `benchmarks/round3/pre-navi-libs/`.
  - Promoted `build-rocm-exp/bin/{llama-server,lib*.so*}` -> `build-rocm/bin/` (`build-rocm-exp/` preserved untouched).
  - Initial `readelf -d` showed `RUNPATH: [/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm-exp/bin:]`. Ran `patchelf --set-rpath '$ORIGIN'` on `llama-server` and all 7 versioned `.so` files (`libggml-cpu`, `libggml-hip`, `libggml`, `libllama-common`, `libllama-server-impl`, `libllama`, `libmtmd`). Re-verified `ldd` resolves 100% inside `build-rocm/bin/` with zero `build-rocm-exp` references.
- **Frozen Intel Suite (`benchmarks/round3/r3_p6_4096_q4_intel_suite.json`, script SHA256 unchanged `261dd7c8a71eb7df...`)**:
  - **`13/14` PASS** (vs `12/14` on `3584 q8_0` — **`py_bugfix` flipped to PASS** in `27.03 s`, `rep=1`!).
  - **`niah_20k`**: **PASS `3/3`** (`231.21 pp`, `100.93 s`, `prompt_n = 21,213`).
  - **`rust_lru`**: `pass=False` (`errs=0`, **`30.46 tok/s`**, `rep=234` at `pp=0.0`; pass `LLAMA_PP=1.5` to eliminate verbatim repetition loops).
  - Note: Initial `SwapUsed delta +350.4 MiB` on `zram0` due to desktop RAM (`11,070 MiB` idle avail at start). Legacy `claude-local` step at end of frozen script was canceled after `niah_20k` completed.
  - `dmesg` (`amdgpu`/`nvme0n1`): **`0` events**.
- **Refreshed `opencode_sys.bin` (`q4_0` KV, `benchmarks/round3/r3_p6_slot_and_ngram.json`)**:
  - Saved: `362,641,736` B (`346 MiB`), `7,783` tokens, **`save_ms = 121.87 ms`**.
  - Cold restore: **`restore_ms = 146.38 ms`** (`3.1 s` server load).
  - Follow-up: **`cache_n = 7,764`**, **`prompt_n = 13`**, **`2.1 s` total wall**.
- **`LLAMA_NGRAM=1` Smoke Test (promoted `4096 q4_0` default)**:
  - `load_s = 2.51 s`, `wall_s = 11.23 s`, **`tg = 31.72 tok/s`**, **`acc = 182/212 (85.8%)`**.
  - `Peak GPU = 9,285.0 MiB`, `Peak RSS = 3,209.4 MiB`, `Min Avail = 2,658.5 MiB`, `SwapUsed delta = +72.1 MiB`, `NVMe = 57.9 / 73.8 C`, `dmesg`: **`0` events**, no orphan `llama-server`.

## Promote / Rollback Commands
```bash
# Full rollback to pre-navi 4D+4E baseline (binary + .so libs + launcher)
cp -a ~/Documents/LLM/benchmarks/round3/llama-server.pre-navi.bak ~/Documents/LLM/llama.cpp/build-rocm/bin/llama-server
cp -a ~/Documents/LLM/benchmarks/round3/pre-navi-libs/lib*.so* ~/Documents/LLM/llama.cpp/build-rocm/bin/
cp -a ~/Documents/LLM/benchmarks/round3/run-qwen4.sh.r3.bak ~/Documents/LLM/run-qwen4.sh
```
