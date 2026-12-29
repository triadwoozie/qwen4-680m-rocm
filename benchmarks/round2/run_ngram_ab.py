#!/usr/bin/env python3
"""Round 2 A/B runner with configurable --spec-type and extra CLI flags."""
import argparse, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks")
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json, make_code_filler, read_proc_io
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks/overnight")
from run_phase2_qwen4_author import OvernightPoller, wait_cool

OUT = "/home/triadwoozie/Documents/LLM/benchmarks/round2"
MODEL = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN = "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server"
PAL = "Write a concise Python function to check if a string is a palindrome ignoring case and non-alphanumeric characters."
PROSE = "Explain in a short friendly paragraph why coastal towns often have milder winters and cooler summers than inland cities at the same latitude."


def sha16(msg):
    raw = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    if msg.get("tool_calls"):
        tc = [{"type": x.get("type"), "function": x.get("function")} for x in msg["tool_calls"]]
        raw += "\n---\n" + json.dumps(tc, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--spec-type", default="draft-mtp,ngram-mod")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--extra-env", action="append", default=[])
    args = ap.parse_args()

    t1_0, t2_0 = wait_cool()
    print(f"=== {args.label} (cool t1={t1_0:.1f} t2={t2_0:.1f}) ===", flush=True)
    cmd = [
        BIN, "-m", MODEL, "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--spec-type", args.spec_type, "--spec-draft-n-max", "2",
        *args.extra_arg,
        "--host", "127.0.0.1", "--port", "8080",
        "--jinja", "--alias", "qwen4-35b-a3b",
        "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "0.0", "-lv", "4",
    ]
    env = os.environ.copy()
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["GPU_ENABLE_WGP_MODE"] = "0"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_WARMUP"] = "0"
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
    env["LLAMA_MOE_CACHE_IO_URING"] = "1"
    env["LLAMA_MOE_CACHE_PACK"] = "/home/triadwoozie/models/qwen4_experts"
    env["LLAMA_MTP_DRAFT_VOCAB"] = "65536"
    for kv in args.extra_env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_path = os.path.join(OUT, f"{args.label}.log")
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = OvernightPoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = "http://127.0.0.1:8080"
    res = {"label": args.label, "spec_type": args.spec_type, "extra_arg": args.extra_arg, "cases": {}}

    def call(name, payload, timeout=300):
        io_b = read_proc_io(proc.pid)
        resp, wall = http_post_json(f"{base}/v1/chat/completions", payload, timeout=timeout)
        io_a = read_proc_io(proc.pid)
        ch = resp.get("choices", [{}])[0]
        msg = ch.get("message", {})
        t = resp.get("timings", {})
        pred_n = t.get("predicted_n", 0)
        acc = t.get("draft_n_accepted", 0)
        dn = t.get("draft_n", 0)
        steps = max(1, pred_n - acc)
        rec = {
            "wall_s": round(wall, 2),
            "pp": round(t.get("prompt_per_second", 0.0), 2),
            "tg": round(t.get("predicted_per_second", 0.0), 2),
            "acc": f"{acc}/{dn}",
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "sha": sha16(msg),
            "rb_mib": round((io_a["read_bytes"] - io_b["read_bytes"]) / 1048576.0, 1),
        }
        res["cases"][name] = rec
        print(f"  {name}: wall={rec['wall_s']}s pp={rec['pp']} tg={rec['tg']} acc={rec['acc']} ms/step={rec['ms_per_step']} sha={rec['sha']}", flush=True)

    try:
        healthy = False
        while time.monotonic() - t0 < 120:
            if proc.poll() is not None or poller.abort_reason:
                break
            code, _ = http_get_health(f"{base}/health")
            if code == 200:
                healthy = True
                break
            time.sleep(0.5)
        res["load_s"] = round(time.monotonic() - t0, 2)
        if not healthy or poller.abort_reason:
            res["status"] = f"failed_health (abort={poller.abort_reason})"
            return

        call("short", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "You are a concise Rust coding assistant."}, {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)}], "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
        call("long", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "You are a concise Rust coding assistant."}, {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(14500)}], "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
        call("tool_call", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "Use tools when asked to inspect files."}, {"role": "user", "content": "Please read /home/triadwoozie/Documents/LLM/AGENTS.md lines 1 to 20."}], "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a range of lines.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path", "start_line", "end_line"]}}}], "tool_choice": "auto", "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
        for i in (1, 2, 3):
            call(f"pal_{i}", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})
        call("prose", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROSE}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})
        res["status"] = "ok"
    except Exception as e:
        res["status"] = f"error: {e}"
    finally:
        poller.stop()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()
        res["mem"] = {
            "peak_gpu_mib": round(poller.peak_gpu, 1),
            "peak_rss_mib": round(poller.peak_rss, 1),
            "min_avail_mib": round(poller.min_avail, 1),
            "peak_t1": poller.peak_t1,
            "peak_t2": poller.peak_t2,
            "max_swap_delta": round(poller.max_swap_delta, 1),
            "abort": poller.abort_reason,
        }
        cache_lines = []
        try:
            with open(log_path) as lf:
                for line in lf:
                    if "llama_moe_cache:" in line or "moe_cache_reader:" in line or "spec" in line.lower() and "ngram" in line.lower():
                        cache_lines.append(line.strip())
        except Exception:
            pass
        res["cache_lines"] = cache_lines
        out_json = os.path.join(OUT, f"{args.label}.json")
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"  MEM: {json.dumps(res['mem'])}", flush=True)
        for c in cache_lines:
            print(f"  CACHE: {c}", flush=True)


if __name__ == "__main__":
    main()
