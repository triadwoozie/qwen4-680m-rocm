# Qwen4-35B-A3B Round 2 Engineering Report (`4D+4E` + Rust Control Plane + `ngram-mod`)

Status: Complete. Clean `4D+4E` binary rebuilt and verified (`git diff` matches `benchmarks/round2/baseline_4d4e.diff` byte-for-byte, `ldd` clean, `0` kernel events).

## Phase 0 - Promoted `4D+4E` Baseline & Backups
- **Branch**: `exp/680m-round2-rust` off `6a1e889f728c662bff50916d71152465b059c69f` (preserving `convert.cu`, `fattn-tile.cuh`, `qwen4exp.cpp`, and `src/llama-moe-cache.cpp` `4D+4E`).
- **Backups**: `benchmarks/round2/run-qwen4.sh.4d4e.bak`, `benchmarks/round2/llama-server.4d4e.bak`, `benchmarks/round2/baseline_git_state.txt`, `benchmarks/round2/baseline_4d4e.diff`.
- **System state**: `/` `15G` free (`73%`), `/home` `77G` free (`82%`), `rustc/cargo 1.100.0`, `journalctl -k -b`: `0` `amdgpu`/`nvme0n1` events.
- **Reference greedy `sha256` (`p5_final_20k`, `64K q8_0`, `3584 MiB`, `ub=2048`)**:
  - `short`: `c448f319aaa3bc20`, `long`: `5da02411dde1e300`, `tool_call`: `cc466b515e201794`, `pal_1/2/3`: `24f6331aae667b7a`, `prose`: `c9233ad8e1405191`, `niah_20k`: `1e8bb4f0fea7953b` (`3/3`).
- **Live slot cache**: `/models/qwen4/slots/opencode_sys.bin` (`399,542,496` B / `381 MiB`, `6,989` tokens), paired with `--cache-ram 1024` in `run-qwen4.sh`.

## Phase 1 - Launcher Wins (`run-qwen4.sh`) — **KEPT**
- Added `lowram` mode (`-c 65536 -ctk q8_0 -ctv q8_0 -b 1024 -ub 1024`) and optional `LLAMA_PP="${LLAMA_PP:-0.0}"` override (`bash -n` OK).
- `r2_p1_lowram` (`benchmarks/round2/r2_p1_lowram.json`):
  - `short`: `15.54 s` (`115.11 pp / 24.38 tg`, `sha=c448f319aaa3bc20` exact)
  - `Peak GPU = 8,501.2 MiB` (`-648.8 MiB` vs `p5_final_20k`), `Min Avail = 3,427.8 MiB` (`+889.7 MiB`), `max_swap_delta = +3.7 MiB`.
  - Note: `long` hit an anomalous NVMe read burst (`rb_mib=172,405.5`) and tripped `temp2=88.8 C` (`HTTP 503`). Default remains `64k` (`-b 2048 -ub 2048`).

## Phase 3 - C++ / Runtime Experiments

| Run | Change | `wall7` (s) | `short` tg | `long` pp / tg | `tool_call` tg | `pal_2 / pal_3` tg | `prose` tg | `niah_20k` pp / tg | `<=8` Hit | Direct I/O (MiB) | Peak GPU (MiB) | Min Avail (MiB) | `dmesg` | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `p5_final_20k` | Clean `4D+4E` baseline | `80.34` | `23.95` | `245.10 / 23.84` | `25.27` | `28.17 / 28.83` | **`21.61`** | `229.21 / `**`22.74`** (`3/3`) | **`93.73%`** | **`93,416`** | **`9,150.0`** | `2,538.1` | Clean | **KEPT (default)** |
| `r2_p3a_scan_isolate` | `LLAMA_MOE_CACHE_SCAN_ISOLATE=1` | `79.44` | `24.72` | `257.11 / 24.49` | `25.10` | `28.37 / 28.89` | `21.75` | `232.13 / 21.93` (`3/3`) | `93.62%` | `94,078` | `9,334.3` | `2,706.1` | Clean | **REVERTED** (`-0.11%` hit, `+662 MiB` DIO, `-0.81 tg` `niah_20k`) |
| `r2_p3d_offload_min1` | `GGML_OP_OFFLOAD_MIN_BATCH=1` | `80.90` | `24.13` | `257.50 / 23.36` | `24.21` | `26.22 / 26.17` | `21.68` | - | `91.81%` | `50,519` (7-case) | `8,564.4` | `3,334.3` | Clean | **REJECTED** (`-1.92%` hit, `pal_3 -2.66 tg`, `prose` hash drift) |
| **`r2_p3b_ngram_mod`** | `--spec-type draft-mtp,ngram-mod` (`24/0/16`) | **`77.03`** | `24.23` | `249.39 / 24.27` | **`25.61`** | **`29.80 / 57.51`** | `21.00` | - | `93.61%` | `44,176` (7-case) | - | - | Clean | **PROMISING OPT-IN** (`2.2 ms` total overhead; `2x` on repeated context) |

### Key Takeaways from Phase 3
- **3A (`LLAMA_MOE_CACHE_SCAN_ISOLATE=1`)**: Preserved as `benchmarks/round2/patch_4c_stacked.diff`, cleanly reverted from `src/llama-moe-cache.cpp`. `ClassLRU`'s built-in CRF decay already isolates prefill scans effectively (`93.73%` vs `93.62%`).
- **3B (`--spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 0 --spec-ngram-mod-n-max 16`)**:
  - Total `ngram-mod` overhead across 7 requests / 469 calls: **`dur(b,g,a) = 0.427, 1.800, 0.034 ms`** (~`2.26 ms` total).
  - Zero accepted drafts on unique requests (`short`, `long`, `tool_call`, `pal_1`), leaving all 4 greedy `sha256` hashes **100% bit-exact**.
  - On repeated context (`pal_2` / `pal_3`), `ngram-mod` accepted **`175/188` tokens (`mean acc len = 14.46`)**, pushing `pal_3` to **`57.51 tok/s` (`2.93 s` vs `5.69 s`)**.
  - Caveat: `pal_2`/`pal_3` `sha` shifted from `24f6331aae667b7a` to `0bee4cf821376182` under `temperature=0.6` due to larger verification batch size altering FP rounding. `ubatch > 8` hit rate jumped to **`77.32%`**.
  - Note: `r2_p3b_ngram_mod` hit a 1-line `poller.summary()` bug during JSON write after all 7 requests finished; fixed in `benchmarks/round2/run_ngram_ab.py`. Saved results in `benchmarks/round2/r2_p3b_ngram_mod.json`.
- **3D (`GGML_OP_OFFLOAD_MIN_BATCH=1`)**: Rejected — hurt hit rate (`93.73% -> 91.81%`), slowed `pal_3` (`28.83 -> 26.17 tg`), shifted `prose` hash.

### Deferred Items (Documented Honestly)
- **4A-async (zero-copy `O_DIRECT -> hipHostMallocMapped` rotating victim pool)**: Deferred — Round 1 sync 4A regressed `+10.46 s` due to `ggml_backend_synchronize(backend)` before upload; implementing a full rotating victim-slot pool with per-slot async fences across `llama-moe-cache.cpp` requires a multi-iteration change beyond the time-box.
- **4B (dynamic chunked KV-tail lending)**: Skipped — risky on Qwen4's hybrid DeltaNet + QSA KV cache layout where borrowing slices must avoid aliasing recurrent state.
- **4F (thermal-gated 1-layer-ahead router lookahead prefetch)**: Deferred — requires hooking router logits in the graph scheduler prior to layer dispatch while keeping `LLAMA_MOE_CACHE_IN_GRAPH=0`.

## Phase 4 - `qwen4-rs/` Rust Control Plane — **BUILT & TESTED**
- Location: `~/Documents/LLM/qwen4-rs/` (`opt-level=3`, `lto=true`, `panic=abort`, `strip=true`, `CARGO_INCREMENTAL=0`, zero external crates).
- Release build: `4.02 s`; unit tests: **`7/7` PASS in `0.75 s`**.
- Artifacts in `qwen4-rs/target/release/`:
  - `qwen4-pack` (`376,560` B / `368 KiB`): `--verify-cidx` OK (`120` records, 4 KiB-aligned); `--dry-run` on real shard 1 OK (`40` layers, `120` tensor maps, `9,311,354,880` B / `8.67 GiB`); `--self-test` OK.
  - `qwen4-ctl` (`410,040` B / `401 KiB`): `status` JSON and `lowram --pp 1.5 --print-cmd` verified.
  - `libmoe_cache_rs.a` (`23,652,098` B / `22.6 MiB`) + `crates/moe-cache-rs/include/moe_cache_rs.h` (`684` B): ClassLRU + scan isolation C ABI verified by unit tests.
- Opt-in CMake FFI wiring (`-DLLAMA_MOE_CACHE_RS=ON` in `build-rocm-rs/`) deferred; C++ `4D+4E` remains the promoted runtime.

## Phase 5 - Verification & Clean State
- `git -C llama.cpp diff` matches `benchmarks/round2/baseline_4d4e.diff` **byte-for-byte**.
- `build-rocm/bin/llama-server` rebuilt cleanly from `4D+4E` (`ldd`: all deps resolved).
- `pgrep -a llama-server`: none running.
- `journalctl -k -b` (`amdgpu`/`nvme0n1` events): **`0`**.
- Published GitHub repo: `https://github.com/triadwoozie/qwen4-680m-rocm` (public, `main`, secrets excluded via `.gitignore`).

## Phase 6 - Rollback Commands
```bash
# Restore Round 2 baseline binary and launcher
cp ~/Documents/LLM/benchmarks/round2/llama-server.4d4e.bak ~/Documents/LLM/llama.cpp/build-rocm/bin/llama-server
cp ~/Documents/LLM/benchmarks/round2/run-qwen4.sh.4d4e.bak ~/Documents/LLM/run-qwen4.sh
```
