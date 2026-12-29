# AGENTS.md - Qwen4-35B-A3B Local Worker (ROCm/HIP)

## Active Stack
- **Server binary**: `/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server` (b13747 + `fattn_rdna_patch.diff`, `pr34075_q4_sparse_patch.diff`, `mtp_vocab_patch.diff`).
- **Launcher**: `/home/triadwoozie/Documents/LLM/run-qwen4.sh` (`64k` default; also `8k`, `32k`, `128k-q4`).
- **Endpoint**: `http://127.0.0.1:8080` (OpenAI `/v1`, Anthropic `/v1/messages`), alias `qwen4-35b-a3b`.
- **Active model**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_XXS` (Dec 7 MTP revision `9bf1758`):
  - Shard 1: `/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (`11,876,524,128` B, SHA256 `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`, `+C`)
  - Shard 2 (symlinked into `/models/qwen4/`): `/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (`11,520,258,240` B, SHA256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, `+C`)
- **Winning runtime flags**:
  - `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `GPU_ENABLE_WGP_MODE=0`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY` **unset**
  - `LLAMA_MOE_CACHE_DIRECT_IO=1`, `LLAMA_MOE_CACHE_WARMUP=0`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MTP_DRAFT_VOCAB=65536`
  - `-ngl 99 -ot 'blk\.40\.ffn_.*_exps=ROCm0' -cmoe --no-repack --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`
  - `--moe-cache-mib 3584 --moe-cache-cpu-share 0 --parallel 1 -c 65536 -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --cache-ram 0 -fa on --fit off`
  - `--spec-type draft-mtp --spec-draft-n-max 2 --jinja --alias qwen4-35b-a3b --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 0.0`
  - **No `--reasoning-budget`** (`backend_sampling=1` active).

## Machine & Baseline Footprint (Nobara Linux 44)
- CPU: Ryzen 7 7735HS (16t, `avx2 fma f16c`).
- RAM: 14,477 MiB OS-visible; `zram0` (8 GiB zstd) swap.
- GPU: Radeon 680M (`gfx1035`, ROCm `7.1.52802`, 512 MiB BIOS UMA, 12,288 MiB GTT).
- Baseline `64K q8_0` / `3584 MiB`: Peak GPU **`~9.3 GiB`** VRAM+GTT, Peak RSS `~2.6 GiB`, `Min MemAvailable ~2.5 GiB`.
- Storage: `/` (`/dev/nvme0n1p4`, `58G`, holds shard 1 in `/models/qwen4/`); `/home` (`/dev/nvme0n1p2`, `414G`, holds shard 2 in `~/models/qwen4/`); NVMe `nvme0n1` (`hwmon3`, WD PC SN5000S).

## Safety Rules
1. No `sudo`. No emojis in code, logs, or docs.
2. Cool down to `hwmon3` `temp1 < 55 C` and `temp2 < 60 C` before heavy benchmark passes.
3. Hard aborts: `temp1 >= 75 C`, `temp2 >= 88 C`, `MemAvailable < 1,500 MiB`, `SwapUsed delta > 256 MiB` (or `> 128 MiB` when `MemAvailable < 2,000 MiB`), or any new `amdgpu`/`nvme0n1` event in `journalctl -k -b`.
4. Never delete original `.gguf` shards or overwrite `build-rocm/bin/llama-server` without a backup.
5. Local OpenCode worker (`opencode-local`) uses `qwen4-local/qwen4-35b-a3b` (`~/.config/opencode/opencode.jsonc`). Do not pass `"reasoning_effort": "off"`.
