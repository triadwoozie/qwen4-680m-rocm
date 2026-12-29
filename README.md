# qwen4-680m-rocm

Running **`Qwen4-35B-A3B` (`UD-IQ2_XXS`, Dec 7 MTP `9bf1758`)** at **`64K q8_0` context** and **`~28–29.6 tok/s`** on an **AMD Radeon 680M iGPU (`gfx1035`, 512 MiB BIOS UMA, 14.5 GiB OS RAM, 12 GiB GTT, ROCm 7.1)** streaming MoE experts over `O_DIRECT` from a WD PC SN5000S NVMe.

Includes standalone `llama.cpp` (`b13747`) patches, microbenchmarks, evaluation reports, the launcher script, and the `qwen4-rs` Rust control-plane workspace.

## Highlights (`64K q8_0`, `--moe-cache-mib 3584`)

| Metric | Value |
| --- | --- |
| Peak decode (`pal_3`) | **29.64 tok/s** (81.27 ms/step) |
| Cold decode (`pal_1`) | **27.83 tok/s** (+10.8% vs 8-thread `pread`) |
| Sustained 8,192-tok turn | **25.10 tok/s** (75.7% draft acceptance, mean len 2.51) |
| 20K-token NIAH (`niah_20k`) | **3/3 needles**, **229.21 pp / 22.74 tg** (110.44 s) |
| Frozen intelligence suite | **13 / 14 passed** (coding, math/logic, JSON/IF, tools, 20K NIAH) |
| Peak GPU (VRAM + GTT) | **9,150.0 MiB** (`ub=2048`) / **8,420.1 MiB** (`lowram` `ub=1024`) |
| Reader threads | **0** (raw Linux `io_uring` `O_DIRECT`, no `liburing`) |
| NVMe peak (`hwmon3` t1/t2) | **59.9 / 79.8 C** (battery) / **63.9 / 81.8 C** (incl. 20K NIAH) |
| Greedy parity | **7/7 bit-exact `sha256`** vs `pread` control |

## Key Patches (`patches/`)

Base commit: `ggml-org/llama.cpp` `6a1e889f728c662bff50916d71152465b059c69f` (`b13747`).

- **`fattn_rdna_patch.diff`** — RDNA2 tile FlashAttention fix (`DKQ=256, DV=256` 256 -> 128 threads).
- **`pr34075_q4_sparse_patch.diff`** — sparse `q4_0` FlashAttention row path (enables `128k-q4`).
- **`mtp_vocab_patch.diff`** — env-gated `LLAMA_MTP_DRAFT_VOCAB=65536` draft-head vocab slice (preserves Qwen4 special/EOS tokens `248044..248320`, target verification stays full-vocab).
- **`patch_4d_io_uring.diff`** — raw Linux `io_uring` `O_DIRECT` MoE cache reader (`LLAMA_MOE_CACHE_IO_URING=1`, zero external deps, zero `IORING_REGISTER_BUFFERS`, 0 worker threads, clean `pread` fallback).
- **`patch_4d_4e_combined.diff`** — adds `LLAMA_MOE_CACHE_PACK` contiguous `gate|up|down` expert pack remapping (`blk.0.ffn_down_exps` sits `5.94 GB` away from `gate`/`up` in shard 1; contiguous 1-shot `O_DIRECT` microbench measured **2.09x faster** at `2,795 MB/s` vs `1,339 MB/s`).
- **`patch_4a_zero_copy_hip.diff`** (reverted experiment, kept for reference) — zero-copy `O_DIRECT -> hipHostMallocMapped` (`h==d`, `79.46` vs `79.58 GB/s` GPU read, `+31.5%` microbench I/O, but regressed end-to-end `+10.46 s` due to pre-upload stream sync).

## Silicon Microbenchmarks (`benchmarks/overnight/`)

- `gpu_bw_bench.cpp` (`gfx1035`): `hipMalloc` = `79.58 GB/s`, `hipHostMallocMapped` = `79.46 GB/s` (`99.85%`); `O_DIRECT -> stage + H2D` = `2.32 GB/s` vs zero-copy = `3.05 GB/s` (`+31.5%`).
- `uring_bench.cpp`: 8-thread `pread` = `2.88 GB/s` (`46.7 ms`) vs raw Linux `io_uring` QD=32 = `3.13 GB/s` (`42.9 ms`, `+8.7%`).
- `repack_qwen4_experts.py`: packs `blk.0..39` `ffn_{gate,up,down}_exps` into a 4 KiB-aligned `8.67 GiB` `.cpack` + `5.7 KiB` `.cidx` (360/360 slices bit-for-bit verified in `6.1 s`).

## Rust Control-Plane Workspace (`qwen4-rs/`)

Zero-dependency `std`-only Rust workspace (`opt-level=3`, `lto=true`, `panic=abort`, `strip=true`, 7/7 unit tests passing):

- **`qwen4-pack`** (`368 KiB`) — GGUF v3 parser, 4 KiB-aligned `.cpack`/`.cidx` planner & verifier, synthetic FNV-1a round-trip self-test.
- **`qwen4-ctl`** (`401 KiB`) — native launcher/supervisor CLI with `64k`, `lowram`, `32k`, `128k-q4`, `8k`, `--pp`, and JSON `status` telemetry.
- **`moe-cache-rs`** (`staticlib` + `include/moe_cache_rs.h`) — ClassLRU + scan-isolation eviction state machine with `extern "C"` ABI (tested standalone; compute stays strictly in C++/HIP).

```bash
cd qwen4-rs
CARGO_INCREMENTAL=0 cargo test --workspace
CARGO_INCREMENTAL=0 cargo build --release --workspace
./target/release/qwen4-ctl status
```

## Quick Start

```bash
# Default: 64K q8_0, ub=2048, cache=3584 MiB, io_uring + contiguous pack
./run-qwen4.sh

# Browser-friendly: 64K q8_0, ub=1024 (-728 MiB Peak GPU, +525 MiB Min Avail)
./run-qwen4.sh lowram

# Optional presence penalty override (e.g., to prevent loops on long generations)
LLAMA_PP=1.5 ./run-qwen4.sh

# Other context presets
./run-qwen4.sh 8k
./run-qwen4.sh 32k
./run-qwen4.sh 128k-q4
```

OpenAI API is served at `http://127.0.0.1:8080/v1` (alias `qwen4-35b-a3b`). `--cache-ram 1024` + `--slot-save-path /models/qwen4/slots` enables fast OpenCode system-prompt restore (`6,989` tokens restored in `434 ms`).

## Hardware & Environment

- CPU: AMD Ryzen 7 7735HS (16t, `avx2 fma f16c`)
- GPU: AMD Radeon 680M (`gfx1035`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `GPU_ENABLE_WGP_MODE=0`, ROCm `7.1.52802`)
- RAM: 14,477 MiB OS-visible + 8 GiB `zram0` swap
- Storage: WD PC SN5000S NVMe (Btrfs `+C` NOCOW on model/pack/slot directories)
- OS: Nobara Linux 44

## License

MIT — see [LICENSE](LICENSE).
