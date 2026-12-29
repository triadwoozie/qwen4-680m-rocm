#!/usr/bin/env python3
"""Re-run frozen py_bugfix from qwen4_intel_suite.py against build-rocm-exp/."""
import json, os, subprocess, sys, time
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks")
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json
from qwen4_intel_suite import grade_py_bugfix
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks/overnight")
from run_phase2_qwen4_author import OvernightPoller, wait_cool

OUT = "/home/triadwoozie/Documents/LLM/benchmarks/round3"
BIN = "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm-exp/bin/llama-server"
MODEL = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PROMPT = (
    "Fix all bugs in these two Python functions and output only a single ```python code block:\n"
    "```python\n"
    "def append_score(score, scores=[]):\n"
    "    scores.append(score)\n"
    "    return scores\n\n"
    "def max_window_sum(nums, k):\n"
    "    if k <= 0 or k > len(nums):\n"
    "        return 0\n"
    "    best = 0\n"
    "    for i in range(len(nums) - k):\n"
    "        s = sum(nums[i:i+k])\n"
    "        if s > best:\n"
    "            best = s\n"
    "    return best\n"
    "```"
)

def main():
    t1_0, t2_0 = wait_cool()
    print(f"=== r3_p6_recheck_py_bugfix (cool t1={t1_0:.1f} t2={t2_0:.1f}) ===", flush=True)
    cmd = [
        BIN, "-m", MODEL, "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "--slot-save-path", "/models/qwen4/slots",
        "-fa", "on", "--fit", "off",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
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

    log_path = os.path.join(OUT, "r3_p6_recheck_py_bugfix.log")
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = OvernightPoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = "http://127.0.0.1:8080"
    res = {"label": "r3_p6_recheck_py_bugfix"}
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
            res["status"] = f"failed_health ({poller.abort_reason})"
            return
        resp, wall = http_post_json(f"{base}/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 2048, "temperature": 0.0, "seed": 42, "stream": False,
        }, timeout=180)
        msg = resp.get("choices", [{}])[0].get("message", {})
        content = msg.get("content") or ""
        grade = grade_py_bugfix(content)
        res["wall_s"] = round(wall, 2)
        res["grade"] = grade
        res["timings"] = resp.get("timings", {})
        res["content"] = content
        res["status"] = "ok"
        print(f"INTEL py_bugfix: pass={grade.get('pass')} wall={wall:.2f}s grade={grade}", flush=True)
        print("CONTENT:\n" + content, flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        poller.stop()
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
        print("MEM:", json.dumps(res["mem"]), flush=True)
        with open(os.path.join(OUT, "r3_p6_recheck_py_bugfix.json"), "w") as f:
            json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
