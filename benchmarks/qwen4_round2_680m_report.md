# Qwen4-35B-A3B Round 2 Engineering Report (`4D+4E` + Async Zero-Copy + Rust Control Plane)

Status: Phase 0 complete, running Phase 1.

## Phase 0 - Promoted `4D+4E` Baseline & Backups
- **Branch**: `exp/680m-round2-rust` off `6a1e889f728c662bff50916d71152465b059c69f` (preserving `convert.cu`, `fattn-tile.cuh`, `qwen4exp.cpp`, and `src/llama-moe-cache.cpp` `4D+4E`).
- **Backups**: `benchmarks/round2/run-qwen4.sh.4d4e.bak`, `benchmarks/round2/llama-server.4d4e.bak`, `benchmarks/round2/baseline_git_state.txt`, `benchmarks/round2/baseline_4d4e.diff`.
- **System state**: `/` `15G` free (`73%`), `/home` **`77G` free (`82%`)**, `MemAvailable = 12,411 MiB`, `SwapUsed = 772 MiB`, `TotalGPU = 396.5 MiB` (`296.8` VRAM + `99.7` GTT), NVMe `62.9 / 69.9 C` (cooling before benchmarks), `rustc/cargo 1.100.0`, `journalctl -k -b`: `0` `amdgpu`/`nvme0n1` events.
- **Reference greedy `sha256` (`4D+4E`, `64K q8_0`, `3584 MiB`, `ub=2048`)**:
  - `short`: `c448f319aaa3bc20`, `long`: `5da02411dde1e300`, `tool_call`: `cc466b515e201794`, `pal_1/2/3`: `24f6331aae667b7a`, `prose`: `c9233ad8e1405191`.
- **Confirmed untested from Round 1**: `GGML_OP_OFFLOAD_MIN_BATCH=1`, `--spec-type draft-mtp,ngram-mod`, `4A-async`, `4C`, `4B`, `4F`, and `qwen4-rs/`.
