#!/usr/bin/env python3
"""Phase 2: Drive local Qwen4 (MAX reasoning, no --reasoning-budget) to author Q1-Q3."""

import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks")
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json, read_int, read_meminfo, read_nvme_temps_c, read_proc_io, read_proc_status_rss_mib
from qwen4_intel_suite import max_40ch_repeat
import threading


class OvernightPoller:
    def __init__(self, card_dir, hwmon_dir, pid, proc):
        self.card_dir, self.hwmon_dir, self.pid, self.proc = card_dir, hwmon_dir, pid, proc
        self.stop_event = threading.Event()
        self.abort_reason = None
        self.start_swap = None
        self.peak_gpu = self.peak_rss = self.peak_t1 = self.peak_t2 = self.max_swap_delta = 0.0
        self.min_avail = 1e9
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self): self.thread.start()
    def stop(self): self.stop_event.set(); self.thread.join(timeout=5.0)

    def _run(self):
        while not self.stop_event.is_set():
            v = read_int(os.path.join(self.card_dir, "mem_info_vram_used")) / 1048576.0
            g = read_int(os.path.join(self.card_dir, "mem_info_gtt_used")) / 1048576.0
            gpu = v + g if v >= 0 and g >= 0 else 0.0
            rss = read_proc_status_rss_mib(self.pid)
            mi = read_meminfo()
            avail = mi.get("MemAvailable", 0) / 1024.0
            swap = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
            t1, t2, _ = read_nvme_temps_c(self.hwmon_dir)
            if self.start_swap is None: self.start_swap = swap
            sd = swap - self.start_swap
            self.peak_gpu = max(self.peak_gpu, gpu)
            self.peak_rss = max(self.peak_rss, rss)
            if avail > 0: self.min_avail = min(self.min_avail, avail)
            self.max_swap_delta = max(self.max_swap_delta, sd)
            self.peak_t1 = max(self.peak_t1, t1)
            self.peak_t2 = max(self.peak_t2, t2)
            r = None
            if t1 >= 75.0: r = f"temp1={t1} >= 75 C"
            elif t2 >= 88.0: r = f"temp2={t2} >= 88 C"
            elif avail > 0 and avail < 1500.0: r = f"MemAvailable={avail:.1f} < 1500 MiB"
            elif sd > 128.0 and avail > 0 and avail < 2000.0: r = f"SwapUsed +{sd:.1f} > 128 MiB AND Avail={avail:.1f} < 2000 MiB"
            if r:
                self.abort_reason = r
                print("ABORT:", r, flush=True)
                try: self.proc.terminate()
                except Exception: pass
                break
            time.sleep(0.5)

OUT_DIR = "/home/triadwoozie/Documents/LLM/benchmarks/overnight"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_code(text):
    m = re.search(r"```(?:cpp|c\+\+|hpp|h|hip)?\s*\n(.*?)```", text or "", re.S | re.I)
    return m.group(1) if m else (text or "")


def wait_cool():
    while True:
        t1 = int(open("/sys/class/hwmon/hwmon3/temp1_input").read()) / 1000.0
        t2 = int(open("/sys/class/hwmon/hwmon3/temp2_input").read()) / 1000.0
        if t1 < 55.0 and t2 < 60.0:
            return t1, t2
        time.sleep(4)


def main():
    model = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    log_path = os.path.join(OUT_DIR, "phase2_qwen4_author.log")
    # MAX reasoning: NO --reasoning-budget flag!
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", model, "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--host", "127.0.0.1", "--port", "8080",
        "--jinja", "--alias", "qwen4-35b-a3b",
        "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "0.0",
        "-lv", "4",
    ]
    env = os.environ.copy()
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["GPU_ENABLE_WGP_MODE"] = "0"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_WARMUP"] = "0"
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
    env["LLAMA_MTP_DRAFT_VOCAB"] = "65536"

    t1_0, t2_0 = wait_cool()
    print(f"Start cool: temp1={t1_0:.1f}C temp2={t2_0:.1f}C", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = OvernightPoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = "http://127.0.0.1:8080"
    summary = {"tasks": {}}

    tasks = [
        (
            "q1_gpu_bw",
            "qwen4_authored_q1_gpu_bw_raw.cpp",
            "Write a single complete C++/HIP file compiling cleanly with `hipcc -O3 --offload-arch=gfx1030`. "
            "It must benchmark 3 things on AMD Radeon 680M (gfx1035 APU): "
            "(a) GPU read bandwidth from a 128 MiB `hipMalloc` device buffer via a simple vectorized uint4 sum kernel; "
            "(b) GPU read bandwidth from a 128 MiB `hipHostMalloc(&p, N, hipHostMallocMapped)` host-mapped GTT buffer using the exact same kernel; "
            "(c) O_DIRECT `pread()` of 128 MiB (in 2 MiB chunks, 4096-byte aligned) read-only from argv[1] (default `/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`, NO writes!) into a 4 KiB-aligned staging buffer + `hipMemcpy` H2D vs O_DIRECT `pread()` directly into a 4 KiB-aligned `hipHostMallocMapped` buffer (zero-copy). "
            "Print GB/s for each case and a checksum so nothing is optimized away. Include proper HIP error checks. Output ONLY one ```cpp code block.",
        ),
        (
            "q2_expert_pack",
            "qwen4_authored_q2_expert_pack_raw.cpp",
            "Write a single complete C++20 file compiling cleanly with `g++ -std=c++20 -O2` (zero external deps, POSIX only). "
            "It must implement a `--dry-run` GGUF v3 header parser that finds `blk.<L>.ffn_{gate,up,down}_exps.weight` tensors, "
            "computes 4096-byte-aligned contiguous per-expert pack offsets (`gate|up|down` back-to-back per expert), "
            "prints summary (layer count, expert count, total packed bytes, alignment check), "
            "and includes a `--self-test` flag that packs a small synthetic in-memory buffer of 2 layers x 4 experts and verifies byte-for-byte round-trip integrity using a simple FNV-1a 64-bit hash (or SHA-256). "
            "Handle standard GGUF metadata value types (uint8..uint64, int8..int64, float32, float64, bool, string, array). Output ONLY one ```cpp code block.",
        ),
        (
            "q3_uring_reader",
            "qwen4_authored_q3_uring_reader_raw.hpp",
            "Write a single complete header-only C++20 file compiling cleanly with `g++ -std=c++20 -O2 -pthread` using raw Linux `<linux/io_uring.h>` + `<sys/syscall.h>` (`__NR_io_uring_setup`, `__NR_io_uring_enter`, NO liburing dependency) "
            "providing a class `UringDirectReader` that performs batched 4096-byte-aligned `O_DIRECT` reads with `mmap` rings (no `IORING_REGISTER_BUFFERS`) and clean fallback to `pread()` if setup fails. "
            "Include a `#ifdef TEST_MAIN` self-test that reads 128 MiB read-only from argv[1] in 256 KiB aligned chunks (at scattered offsets) and prints GB/s + checksum for both `UringDirectReader` and an 8-thread `pread` baseline. Output ONLY one ```cpp code block.",
        ),
    ]

    try:
        t0 = time.monotonic()
        healthy = False
        while time.monotonic() - t0 < 120:
            if proc.poll() is not None or poller.abort_reason:
                break
            code, _ = http_get_health(f"{base}/health")
            if code == 200:
                healthy = True
                break
            time.sleep(0.5)
        if not healthy or poller.abort_reason:
            print("Server failed health", flush=True)
            return

        for tid, raw_name, prompt in tasks:
            if poller.abort_reason:
                break
            io_b = read_proc_io(proc.pid)
            t1_s = int(open("/sys/class/hwmon/hwmon3/temp1_input").read()) / 1000.0
            t2_s = int(open("/sys/class/hwmon/hwmon3/temp2_input").read()) / 1000.0
            print(f"\n=== Delegating {tid} (start t1={t1_s:.1f}C t2={t2_s:.1f}C, max_tokens=8192, MAX reasoning) ===", flush=True)
            resp, wall = http_post_json(f"{base}/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8192,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                "min_p": 0.01, "presence_penalty": 0.0,
                "seed": 42, "stream": False,
            }, timeout=480)
            io_a = read_proc_io(proc.pid)
            ch = resp.get("choices", [{}])[0]
            msg = ch.get("message", {})
            t = resp.get("timings", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            raw_path = os.path.join(OUT_DIR, raw_name)
            code = extract_code(content)
            with open(raw_path, "w") as f:
                f.write(code)
            rec = {
                "raw_file": raw_path,
                "wall_s": round(wall, 2),
                "pp": round(t.get("prompt_per_second", 0.0), 2),
                "tg": round(t.get("predicted_per_second", 0.0), 2),
                "predicted_n": t.get("predicted_n", 0),
                "reasoning_tok_est": round(len(reasoning) / 4.0),
                "content_tok_est": round(len(content) / 4.0),
                "code_bytes": len(code),
                "finish_reason": ch.get("finish_reason"),
                "max_40ch_repeat": max(max_40ch_repeat(reasoning), max_40ch_repeat(content)),
                "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"],
                "start_t1_c": t1_s, "start_t2_c": t2_s,
            }
            summary["tasks"][tid] = rec
            print("DONE:", json.dumps(rec), flush=True)
    except Exception as e:
        print("ERROR:", e, flush=True)
        summary["error"] = str(e)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        poller.stop()
        log_f.close()
        summary["mem"] = {
            "peak_total_gpu_mib": round(poller.peak_gpu, 1),
            "peak_rss_mib": round(poller.peak_rss, 1),
            "min_mem_avail_mib": round(poller.min_avail, 1),
            "peak_nvme_temp1_c": poller.peak_t1,
            "peak_nvme_temp2_c": poller.peak_t2,
            "abort_reason": poller.abort_reason,
        }
        with open(os.path.join(OUT_DIR, "phase2_qwen4_author_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("MEM:", json.dumps(summary["mem"]), flush=True)


if __name__ == "__main__":
    main()
