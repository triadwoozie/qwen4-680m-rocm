#!/usr/bin/env python3
"""Run remaining tail tasks (tool_select_nested, tool_abstention, niah_20k, claude_code_edit)."""
import argparse, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json, make_code_filler, read_proc_io
from qwen4_intel_suite import SafePoller, max_40ch_repeat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    log_path = f"/home/triadwoozie/Documents/LLM/benchmarks/{args.label}.log"
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", args.model, "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--host", "127.0.0.1", "--port", str(args.port),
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
    env["LLAMA_MTP_DRAFT_VOCAB"] = "65536"

    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = SafePoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = f"http://127.0.0.1:{args.port}"
    res = {"label": args.label, "model": args.model, "intel": {}, "status": "starting"}

    def call_chat(name, payload, timeout=360):
        io_b = read_proc_io(proc.pid)
        resp, wall = http_post_json(f"{base}/v1/chat/completions", payload, timeout=timeout)
        io_a = read_proc_io(proc.pid)
        ch = resp.get("choices", [{}])[0]
        msg = ch.get("message", {})
        t = resp.get("timings", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        return {
            "wall_s": round(wall, 2),
            "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"],
            "prompt_n": t.get("prompt_n", 0),
            "prompt_per_second": round(t.get("prompt_per_second", 0.0), 2),
            "predicted_n": t.get("predicted_n", 0),
            "predicted_per_second": round(t.get("predicted_per_second", 0.0), 2),
            "reasoning_tok_est": round(len(reasoning) / 4.0),
            "content_tok_est": round(len(content) / 4.0),
            "max_40ch_repeat": max(max_40ch_repeat(reasoning), max_40ch_repeat(content)),
            "tool_calls": msg.get("tool_calls"),
            "content": content,
        }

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
            return

        tools_def = [
            {
                "type": "function",
                "function": {
                    "name": "query_metrics",
                    "description": "Query service metrics over a time window.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "metric": {"type": "string", "enum": ["latency_p99", "error_rate", "cpu_pct"]},
                            "window": {"type": "object", "properties": {"minutes": {"type": "integer"}}, "required": ["minutes"]},
                        },
                        "required": ["service", "metric", "window"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "restart_service",
                    "description": "Restart a running service.",
                    "parameters": {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]},
                },
            },
        ]
        r_t1 = call_chat("tool_select_nested", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Check the p99 latency metric for the auth service over the last 30 minutes."}],
            "tools": tools_def, "tool_choice": "auto", "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False,
        })
        tc = r_t1.get("tool_calls") or []
        t1_ok = False
        if len(tc) == 1 and tc[0].get("function", {}).get("name") == "query_metrics":
            try:
                args_d = json.loads(tc[0]["function"]["arguments"])
                t1_ok = args_d.get("service") == "auth" and args_d.get("metric") == "latency_p99" and args_d.get("window", {}).get("minutes") == 30
            except Exception:
                pass
        r_t1["grade"] = {"pass": t1_ok}
        res["intel"]["tool_select_nested"] = {k: v for k, v in r_t1.items() if k != "content"}
        print(f"INTEL tool_select_nested: pass={t1_ok} wall={r_t1['wall_s']}s", flush=True)

        r_t2 = call_chat("tool_abstention", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
            "tools": tools_def, "tool_choice": "auto", "max_tokens": 128, "temperature": 0.0, "seed": 42, "stream": False,
        })
        t2_ok = (not r_t2.get("tool_calls")) and ("tokyo" in r_t2["content"].lower())
        r_t2["grade"] = {"pass": t2_ok}
        res["intel"]["tool_abstention"] = {k: v for k, v in r_t2.items() if k != "content"}
        print(f"INTEL tool_abstention: pass={t2_ok} wall={r_t2['wall_s']}s", flush=True)

        chunk = make_code_filler(9000)
        n1 = "\n// AUDIT_NOTE: Service alpha_gate was renamed to cobalt_relay_47.\n"
        n2 = "\n// AUDIT_NOTE: Backup retention token is BRK-9421-SIGMA.\n"
        n3 = "\n// AUDIT_NOTE: Failover region port was changed to 18443.\n"
        hay = chunk + n1 + make_code_filler(21000) + n2 + make_code_filler(21000) + n3 + chunk
        r_niah = call_chat("niah_20k", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Read the code log below and answer with the three exact AUDIT_NOTE values: (1) new name of alpha_gate, (2) backup retention token, (3) failover region port.\n\n" + hay}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42, "stream": False,
        }, timeout=360)
        hits = ["cobalt_relay_47" in r_niah["content"], "BRK-9421-SIGMA" in r_niah["content"], "18443" in r_niah["content"]]
        r_niah["grade"] = {"pass": all(hits), "hits": sum(hits), "detail": hits}
        res["intel"]["niah_20k"] = {k: v for k, v in r_niah.items() if k != "content"}
        print(f"INTEL niah_20k: pass={all(hits)} hits={sum(hits)}/3 pp={r_niah['prompt_per_second']} prompt_n={r_niah['prompt_n']} wall={r_niah['wall_s']}s", flush=True)

        cc_dir = "/tmp/cc-quant-test"
        shutil.rmtree(cc_dir, ignore_errors=True)
        os.makedirs(cc_dir, exist_ok=True)
        with open(os.path.join(cc_dir, "hello.txt"), "w") as f:
            f.write("old\n")
        t_cc = time.monotonic()
        try:
            cp = subprocess.run(
                ["zsh", "-ic", 'claude-local --permission-mode bypassPermissions -p "Read hello.txt and replace old with new."'],
                cwd=cc_dir, capture_output=True, text=True, timeout=180,
            )
            after = open(os.path.join(cc_dir, "hello.txt")).read()
            cc_ok = (after.strip() == "new")
            res["intel"]["claude_code_edit"] = {"pass": cc_ok, "rc": cp.returncode, "wall_s": round(time.monotonic() - t_cc, 2), "after": repr(after)}
        except subprocess.TimeoutExpired:
            res["intel"]["claude_code_edit"] = {"pass": False, "rc": -1, "wall_s": 180.0, "after": "timeout"}
        finally:
            shutil.rmtree(cc_dir, ignore_errors=True)
        print(f"INTEL claude_code_edit: pass={res['intel']['claude_code_edit']['pass']} wall={res['intel']['claude_code_edit']['wall_s']}s", flush=True)
        res["status"] = "aborted" if poller.abort_reason else "ok"
    except Exception as e:
        res["status"] = f"error: {e}"
        print("ERROR:", e, flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        poller.stop()
        log_f.close()
        res["mem"] = {
            "peak_total_gpu_mib": round(poller.peak_gpu, 1),
            "peak_rss_mib": round(poller.peak_rss, 1),
            "min_mem_avail_mib": round(poller.min_avail, 1),
            "peak_nvme_temp1_c": poller.peak_t1,
            "peak_nvme_temp2_c": poller.peak_t2,
            "abort_reason": poller.abort_reason,
        }
        print("MEM:", json.dumps(res["mem"]), flush=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
