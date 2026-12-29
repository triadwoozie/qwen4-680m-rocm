#!/usr/bin/env python3
"""Phase 4 isolated DFlash2 Q8_0 (411.2 MiB) A/B runner."""
import hashlib, json, os, subprocess, sys, time
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks")
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json, make_code_filler, read_proc_io
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks/overnight")
from run_phase2_qwen4_author import OvernightPoller, wait_cool

OUT = "/home/triadwoozie/Documents/LLM/benchmarks/round3"
MODEL = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
DRAFT = "/home/triadwoozie/models/qwen4-dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
BIN = "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm-exp/bin/llama-server"
PAL = "Write a concise Python function to check if a string is a palindrome ignoring case and non-alphanumeric characters."
PROSE = "Explain in a short friendly paragraph why coastal towns often have milder winters and cooler summers than inland cities at the same latitude."


def make_code_edit_prompt():
    src = open("/home/triadwoozie/Documents/LLM/benchmarks/overnight/uring_bench.cpp").read()
    return (
        "Update the C++ code below by keeping all existing code unchanged except: "
        "(1) change the default queue depth comment/constant from 32 to 64, and "
        "(2) add a single line printing the alignment requirement (4096 bytes) before the benchmark loop. "
        "Return the complete updated file inside one ```cpp block.\n\n```cpp\n" + src + "\n```"
    )


def sha16(msg):
    raw = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    if msg.get("tool_calls"):
        tc = [{"type": x.get("type"), "function": x.get("function")} for x in msg["tool_calls"]]
        raw += "\n---\n" + json.dumps(tc, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def run_arm(label, n_max, p_min=None, moe_cache=3584):
    t1_0, t2_0 = wait_cool()
    print(f"=== {label} (cool t1={t1_0:.1f} t2={t2_0:.1f}, n_max={n_max}, p_min={p_min}) ===", flush=True)
    cmd = [
        BIN, "-m", MODEL, "-ngl", "99",
        # Remove blk.40 pin so DFlash2 replaces built-in MTP
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", str(moe_cache), "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "-md", DRAFT, "-ngld", "99",
        "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(n_max),
        *(["--spec-draft-p-min", str(p_min)] if p_min is not None else []),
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

    log_path = os.path.join(OUT, f"{label}.log")
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = OvernightPoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = "http://127.0.0.1:8080"
    res = {"label": label, "n_max": n_max, "p_min": p_min, "cases": {}}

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
        rb = (io_a["read_bytes"] - io_b["read_bytes"]) / 1048576.0
        rec = {
            "wall_s": round(wall, 2),
            "pred_n": pred_n,
            "pp": round(t.get("prompt_per_second", 0.0), 2),
            "tg": round(t.get("predicted_per_second", 0.0), 2),
            "acc": f"{acc}/{dn}",
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "rb_mib": round(rb, 1),
            "rb_mib_per_tok": round(rb / max(1, pred_n), 2),
            "sha": sha16(msg),
        }
        res["cases"][name] = rec
        print(f"  {name}: wall={rec['wall_s']}s pp={rec['pp']} tg={rec['tg']} acc={rec['acc']} ms={rec['ms_per_step']} rb={rec['rb_mib']} ({rec['rb_mib_per_tok']}/tok) sha={rec['sha']}", flush=True)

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
            res["status"] = f"failed_health (rc={proc.poll()}, abort={poller.abort_reason})"
            print("  FAILED HEALTH:", res["status"], flush=True)
            return res

        call("prose", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROSE}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})
        call("tool_call", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "Use tools when asked to inspect files."}, {"role": "user", "content": "Please read /home/triadwoozie/Documents/LLM/AGENTS.md lines 1 to 20."}], "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a range of lines.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path", "start_line", "end_line"]}}}], "tool_choice": "auto", "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
        for i in (1, 2, 3):
            call(f"pal_{i}", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})
        call("code_edit", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": make_code_edit_prompt()}], "max_tokens": 1536, "temperature": 0.0, "seed": 42, "stream": False}, timeout=300)
        res["status"] = "aborted" if poller.abort_reason else "ok"
    except Exception as e:
        res["status"] = f"error: {e}"
        print("  ERROR:", e, flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        poller.stop()
        log_f.close()
        txt = open(log_path, errors="replace").read()
        res["cache_lines"] = [l.strip() for l in txt.splitlines() if "llama_moe_cache:" in l or "dflash" in l.lower()][-10:]
        res["mem"] = {
            "peak_gpu_mib": round(poller.peak_gpu, 1),
            "peak_rss_mib": round(poller.peak_rss, 1),
            "min_avail_mib": round(poller.min_avail, 1),
            "peak_t1": poller.peak_t1,
            "peak_t2": poller.peak_t2,
            "max_swap_delta": round(poller.max_swap_delta, 1),
            "abort": poller.abort_reason,
        }
        print("  MEM:", json.dumps(res["mem"]), flush=True)
        for l in res["cache_lines"]:
            if "llama_moe_cache:" in l:
                print("  CACHE:", l, flush=True)
        with open(os.path.join(OUT, f"{label}.json"), "w") as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    r = run_arm("r3_p4_dflash2_n5", n_max=5, p_min=0.6)
    if r.get("status") == "ok":
        run_arm("r3_p4_dflash2_n3", n_max=3, p_min=0.5)
