#!/usr/bin/env python3
"""Follow-up speculative-head A/B runner (MTP n-max 2 vs 3 vs DFlash2)."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_bench import (
    Poller,
    find_amdgpu_card,
    find_nvme_hwmon,
    http_get_health,
    http_post_json,
    make_code_filler,
    read_proc_io,
)

PAL_PROMPT = (
    "Write a concise Python function to check if a string is a palindrome "
    "ignoring case and non-alphanumeric characters."
)


def sha16(msg):
    raw = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    if msg.get("tool_calls"):
        # Exclude random call id so identical tool calls match
        tc = [{"type": x.get("type"), "function": x.get("function")} for x in msg["tool_calls"]]
        raw += "\n---\n" + json.dumps(tc, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ctk", default="")
    ap.add_argument("--ctv", default="")
    ap.add_argument("--pin-blk40", action="store_true")
    ap.add_argument("--spec-type", required=True)
    ap.add_argument("--spec-draft-n-max", type=int, required=True)
    ap.add_argument("--spec-draft-p-min", type=float, default=-1.0)
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--mtp-vocab", type=int, default=65536)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--coding-full", action="store_true")
    args = ap.parse_args()

    out_dir = "/home/triadwoozie/Documents/LLM/benchmarks"
    log_path = os.path.join(out_dir, f"{args.label}.log")
    json_path = os.path.join(out_dir, f"{args.label}.json")
    csv_path = os.path.join(out_dir, "qwen4_spec_head_followup_mem.csv")

    card = find_amdgpu_card()
    hwmon = find_nvme_hwmon()
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", "/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "-ngl", "99",
    ]
    if args.pin_blk40:
        cmd += ["-ot", r"blk\.40\.ffn_.*_exps=ROCm0"]
    cmd += [
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", str(args.ctx),
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--jinja", "--temp", "0.0", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "1.5",
        "--reasoning-budget", "2500", "-lv", "4", "--seed", "42",
        "--spec-type", args.spec_type,
        "--spec-draft-n-max", str(args.spec_draft_n_max),
    ]
    if args.spec_draft_p_min >= 0:
        cmd += ["--spec-draft-p-min", str(args.spec_draft_p_min)]
    if args.draft_model:
        cmd += ["-md", args.draft_model, "-ngld", "99"]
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
    if args.mtp_vocab > 0:
        env["LLAMA_MTP_DRAFT_VOCAB"] = str(args.mtp_vocab)
    else:
        env.pop("LLAMA_MTP_DRAFT_VOCAB", None)

    print(f"=== {args.label} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    res = {"label": args.label, "cmd": " ".join(cmd), "status": "starting"}
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = Poller(
        card, hwmon, proc.pid, csv_path, args.label, proc,
        swap_delta_abort_mib=128.0, min_mem_avail_abort_mib=1500.0,
    )
    poller.start()
    base = f"http://127.0.0.1:{args.port}"

    def run_case(name, payload, keep_text=False):
        poller.phase = name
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
            "usage": resp.get("usage", {}),
            "timings": t,
            "steps": steps,
            "tok_per_step": round(pred_n / steps, 3) if pred_n else 0.0,
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "accept_pct": round(100.0 * acc / dn, 1) if dn else 0.0,
            "finish_reason": choice.get("finish_reason"),
            "sha256": sha16(msg),
            "reasoning_len": len(msg.get("reasoning_content") or ""),
            "content_len": len(msg.get("content") or ""),
        }
        if keep_text:
            rec["reasoning_text"] = msg.get("reasoning_content") or ""
            rec["content_text"] = msg.get("content") or ""
        res[name] = rec
        print(
            f"{name.upper()}: wall={rec['wall_s']}s pp={t.get('prompt_per_second',0):.2f} "
            f"tg={t.get('predicted_per_second',0):.2f} acc={acc}/{dn} ({rec['accept_pct']}%) "
            f"tok/step={rec['tok_per_step']} ms/step={rec['ms_per_step']} sha={rec['sha256']}",
            flush=True,
        )

    try:
        poller.phase = "cold_load"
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
        print(f"COLD_LOAD_S={res['cold_load_s']} HEALTHY={healthy} ABORT={poller.abort_reason}", flush=True)
        if not healthy or poller.abort_reason:
            return

        if args.coding_full:
            run_case("coding_full", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are an expert Rust systems programmer."},
                    {"role": "user", "content": "Implement a std-only Rust arena-backed LruCache<K, V> with get, put, len, capacity, and unit tests in a single code block."},
                ],
                "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                "min_p": 0.01, "presence_penalty": 0.0, "seed": 42, "stream": False,
            }, keep_text=True)
        else:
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
            run_case("pal_warmup", {
                "model": "qwen4",
                "messages": [{"role": "user", "content": PAL_PROMPT}],
                "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0,
                "seed": 42, "stream": False,
            })
            run_case("pal_run2", {
                "model": "qwen4",
                "messages": [{"role": "user", "content": PAL_PROMPT}],
                "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0,
                "seed": 42, "stream": False,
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
        res["mem"] = {
            "peak_vram_mib": round(poller.peak_vram_mib, 1),
            "peak_gtt_mib": round(poller.peak_gtt_mib, 1),
            "peak_total_gpu_mib": round(poller.peak_gpu_mib, 1),
            "peak_rss_mib": round(poller.peak_rss_mib, 1),
            "min_mem_avail_mib": round(poller.min_mem_avail_mib, 1),
            "peak_swap_used_mib": round(poller.peak_swap_used_mib, 1),
            "peak_nvme_temp1_c": poller.peak_nvme_temp1_c,
            "peak_nvme_temp2_c": poller.peak_nvme_temp2_c,
            "abort_reason": poller.abort_reason,
            "total_read_bytes": poller.last_io["read_bytes"],
        }
        print("MEM:", json.dumps(res["mem"]), flush=True)
        with open(json_path, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
