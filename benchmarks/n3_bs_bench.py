#!/usr/bin/env python3
"""Zero-download Test 1 (MTP n-max 2 vs 3) and Test 2 (backend sampling) runner."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_bench import (
    find_amdgpu_card,
    find_nvme_hwmon,
    http_get_health,
    http_post_json,
    make_code_filler,
    read_int,
    read_meminfo,
    read_nvme_temps_c,
    read_proc_io,
    read_proc_status_rss_mib,
)

PAL_PROMPT = (
    "Write a concise Python function to check if a string is a palindrome "
    "ignoring case and non-alphanumeric characters."
)
PROSE_PROMPT = (
    "Explain in a short friendly paragraph why coastal towns often have milder "
    "winters and cooler summers than inland cities at the same latitude."
)


def sha16(msg):
    raw = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    if msg.get("tool_calls"):
        tc = [{"type": x.get("type"), "function": x.get("function")} for x in msg["tool_calls"]]
        raw += "\n---\n" + json.dumps(tc, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class SmartPoller:
    def __init__(self, card_dir, hwmon_dir, pid, proc):
        self.card_dir = card_dir
        self.hwmon_dir = hwmon_dir
        self.pid = pid
        self.proc = proc
        self.stop_event = threading.Event()
        self.abort_reason = None
        self.start_swap_mib = None
        self.peak_vram = 0.0
        self.peak_gtt = 0.0
        self.peak_gpu = 0.0
        self.peak_rss = 0.0
        self.min_avail = 1e9
        self.peak_swap = 0.0
        self.max_swap_delta = 0.0
        self.peak_t1 = 0.0
        self.peak_t2 = 0.0
        self.last_io = {"rchar": 0, "syscr": 0, "read_bytes": 0, "write_bytes": 0}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)

    def _run(self):
        while not self.stop_event.is_set():
            vram = read_int(os.path.join(self.card_dir, "mem_info_vram_used")) / 1048576.0
            gtt = read_int(os.path.join(self.card_dir, "mem_info_gtt_used")) / 1048576.0
            gpu = vram + gtt if vram >= 0 and gtt >= 0 else -1.0
            rss = read_proc_status_rss_mib(self.pid)
            io_d = read_proc_io(self.pid)
            mi = read_meminfo()
            avail = mi.get("MemAvailable", 0) / 1024.0
            swap = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
            t1, t2, _ = read_nvme_temps_c(self.hwmon_dir)
            if self.start_swap_mib is None:
                self.start_swap_mib = swap
            swap_delta = swap - self.start_swap_mib
            self.peak_vram = max(self.peak_vram, vram)
            self.peak_gtt = max(self.peak_gtt, gtt)
            self.peak_gpu = max(self.peak_gpu, gpu)
            self.peak_rss = max(self.peak_rss, rss)
            if avail > 0:
                self.min_avail = min(self.min_avail, avail)
            self.peak_swap = max(self.peak_swap, swap)
            self.max_swap_delta = max(self.max_swap_delta, swap_delta)
            self.peak_t1 = max(self.peak_t1, t1)
            self.peak_t2 = max(self.peak_t2, t2)
            for k, v in io_d.items():
                if v >= 0:
                    self.last_io[k] = v

            reason = None
            if t1 >= 75.0:
                reason = f"temp1={t1} >= 75 C"
            elif t2 >= 88.0:
                reason = f"temp2={t2} >= 88 C"
            elif avail > 0 and avail < 1500.0:
                reason = f"MemAvailable={avail:.1f} < 1500 MiB"
            elif swap_delta > 256.0:
                reason = f"SwapUsed delta +{swap_delta:.1f} > 256 MiB"
            elif swap_delta > 128.0 and avail > 0 and avail < 2000.0:
                reason = f"SwapUsed delta +{swap_delta:.1f} > 128 MiB AND MemAvailable={avail:.1f} < 2000 MiB"
            if reason and not self.abort_reason:
                self.abort_reason = reason
                print("ABORT:", reason, flush=True)
                try:
                    self.proc.terminate()
                except Exception:
                    pass
                break
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["t1", "t2"], required=True)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ctk", default="")
    ap.add_argument("--ctv", default="")
    ap.add_argument("--n-max", type=int, default=2)
    ap.add_argument("--reasoning-budget", type=int, default=2500)
    ap.add_argument("--backend-sampling", action="store_true")
    ap.add_argument("--no-draft-bs", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    out_dir = "/home/triadwoozie/Documents/LLM/benchmarks"
    log_path = os.path.join(out_dir, f"{args.label}.log")
    json_path = os.path.join(out_dir, f"{args.label}.json")

    card = find_amdgpu_card()
    hwmon = find_nvme_hwmon()
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", "/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", str(args.ctx),
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--jinja", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "0.0",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(args.n_max),
        "-lv", "4", "--seed", "42",
    ]
    if args.reasoning_budget >= 0:
        cmd += ["--reasoning-budget", str(args.reasoning_budget)]
    if args.backend_sampling:
        cmd += ["-bs"]
    if args.no_draft_bs:
        cmd += ["--no-spec-draft-backend-sampling"]
    if args.ctk:
        cmd += ["-ctk", args.ctk]
    if args.ctv:
        cmd += ["-ctv", args.ctv]

    env = os.environ.copy()
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["GPU_ENABLE_WGP_MODE"] = "0"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_WARMUP"] = "0"
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
    env["LLAMA_MTP_DRAFT_VOCAB"] = "65536"

    print(f"=== {args.label} ===", flush=True)
    res = {"label": args.label, "cmd": " ".join(cmd), "status": "starting"}
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = SmartPoller(card, hwmon, proc.pid, proc)
    poller.start()
    base = f"http://127.0.0.1:{args.port}"

    def run_case(name, payload):
        io_b = read_proc_io(proc.pid)
        resp, wall = http_post_json(f"{base}/v1/chat/completions", payload)
        io_a = read_proc_io(proc.pid)
        choice = resp.get("choices", [{}])[0]
        msg = choice.get("message", {})
        t = resp.get("timings", {})
        pred_n = t.get("predicted_n", 0)
        acc = t.get("draft_n_accepted", 0)
        dn = t.get("draft_n", 0)
        steps = max(1, pred_n - acc)
        rec = {
            "wall_s": round(wall, 2),
            "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"],
            "timings": t,
            "steps": steps,
            "tok_per_step": round(pred_n / steps, 3) if pred_n else 0.0,
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "accept_pct": round(100.0 * acc / dn, 1) if dn else 0.0,
            "sha256": sha16(msg),
            "finish_reason": choice.get("finish_reason"),
        }
        res[name] = rec
        print(
            f"{name.upper()}: wall={rec['wall_s']}s pp={t.get('prompt_per_second',0):.2f} "
            f"tg={t.get('predicted_per_second',0):.2f} acc={acc}/{dn} ({rec['accept_pct']}%) "
            f"tok/step={rec['tok_per_step']} ms/step={rec['ms_per_step']} sha={rec['sha256']}",
            flush=True,
        )

    try:
        healthy = False
        while time.monotonic() - t0 < 120:
            if proc.poll() is not None:
                res["status"] = f"server_exited_{proc.returncode}"
                break
            if poller.abort_reason:
                res["status"] = "aborted"
                break
            code, _ = http_get_health(f"{base}/health")
            if code == 200:
                healthy = True
                break
            time.sleep(0.5)
        res["cold_load_s"] = round(time.monotonic() - t0, 2)
        print(f"COLD_LOAD_S={res['cold_load_s']} HEALTHY={healthy} STATUS={res['status']}", flush=True)
        if not healthy or poller.abort_reason:
            return

        if args.mode == "t1":
            run_case("short", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)},
                ],
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            })
            run_case("long", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(14500)},
                ],
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            })
            run_case("tool_call", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "Use tools when asked to inspect files."},
                    {"role": "user", "content": "Please read /home/triadwoozie/Documents/LLM/AGENTS.md lines 1 to 20."},
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a range of lines from a local file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"},
                            },
                            "required": ["path", "start_line", "end_line"],
                        },
                    },
                }],
                "tool_choice": "auto",
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            })
            for i in (1, 2, 3):
                run_case(f"pal_{i}", {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": PAL_PROMPT}],
                    "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0,
                    "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False,
                })
        else:
            for i in (1, 2, 3):
                run_case(f"pal_{i}", {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": PAL_PROMPT}],
                    "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0,
                    "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False,
                })
            run_case("prose", {
                "model": "qwen4",
                "messages": [{"role": "user", "content": PROSE_PROMPT}],
                "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0,
                "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False,
            })
            run_case("short_greedy", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)},
                ],
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            })
        res["status"] = "aborted" if poller.abort_reason else "ok"
    except Exception as e:
        res["status"] = f"error: {e}"
        print("ERROR:", e, flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        poller.stop()
        log_f.close()

        # Extract cache & sampling log lines
        try:
            txt = open(log_path, errors="replace").read()
            cache_lines = [l for l in txt.splitlines() if "llama_moe_cache:" in l or "direct I/O:" in l]
            samp_lines = [l for l in txt.splitlines() if re.search(r"backend_sampling|llama_sampler_backend_support|TOP_K|argsort|GGML_ASSERT|CPU fallback", l, re.I)]
            res["cache_lines"] = cache_lines[-8:]
            res["sampling_lines"] = samp_lines[-12:]
        except Exception:
            pass

        res["mem"] = {
            "peak_vram_mib": round(poller.peak_vram, 1),
            "peak_gtt_mib": round(poller.peak_gtt, 1),
            "peak_total_gpu_mib": round(poller.peak_gpu, 1),
            "peak_rss_mib": round(poller.peak_rss, 1),
            "min_mem_avail_mib": round(poller.min_avail, 1),
            "peak_swap_used_mib": round(poller.peak_swap, 1),
            "max_swap_delta_mib": round(poller.max_swap_delta, 1),
            "peak_nvme_temp1_c": poller.peak_t1,
            "peak_nvme_temp2_c": poller.peak_t2,
            "abort_reason": poller.abort_reason,
            "total_read_bytes": poller.last_io["read_bytes"],
        }
        print("MEM:", json.dumps(res["mem"]), flush=True)
        for l in res.get("cache_lines", []):
            print("CACHE:", l, flush=True)
        for l in res.get("sampling_lines", []):
            print("SAMP:", l, flush=True)
        with open(json_path, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
