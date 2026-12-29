#!/usr/bin/env python3
"""Round 3 Phase 1 runner: cache-ram + slot-save-path + ngram-mod/ngram-map-k + code-edit replay."""
import argparse, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks")
from qwen4_bench import find_amdgpu_card, find_nvme_hwmon, http_get_health, http_post_json, make_code_filler, read_proc_io
sys.path.insert(0, "/home/triadwoozie/Documents/LLM/benchmarks/overnight")
from run_phase2_qwen4_author import OvernightPoller, wait_cool

OUT = "/home/triadwoozie/Documents/LLM/benchmarks/round3"
MODEL = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BIN = "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server"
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


def run_arm(label, cache_ram=0, moe_cache=3584, spec_type="draft-mtp", extra_args=None,
            test_slot=False, include_edit=False, full_battery=True, bin_path=BIN, extra_env=None,
            include_20k=False, ub=2048):
    extra_args = extra_args or []
    extra_env = extra_env or {}
    t1_0, t2_0 = wait_cool()
    print(f"=== {label} (cool t1={t1_0:.1f} t2={t2_0:.1f}, cache_ram={cache_ram}, moe={moe_cache}, spec={spec_type}) ===", flush=True)
    cmd = [
        bin_path, "-m", MODEL, "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", str(moe_cache), "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", str(ub), "-ub", str(ub), "--cache-ram", str(cache_ram),
        "--slot-save-path", "/models/qwen4/slots",
        "-fa", "on", "--fit", "off",
        "--spec-type", spec_type, "--spec-draft-n-max", "2",
        *extra_args,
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
    env.update(extra_env)

    log_path = os.path.join(OUT, f"{label}.log")
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = OvernightPoller(find_amdgpu_card(), find_nvme_hwmon(), proc.pid, proc)
    poller.start()
    base = "http://127.0.0.1:8080"
    res = {
        "label": label, "cache_ram": cache_ram, "moe_cache": moe_cache,
        "spec_type": spec_type, "extra_args": extra_args, "extra_env": extra_env,
        "cases": {},
    }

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
            "prompt_n": t.get("prompt_n", 0),
            "cache_n": t.get("cache_n", 0),
            "pred_n": pred_n,
            "pp": round(t.get("prompt_per_second", 0.0), 2),
            "tg": round(t.get("predicted_per_second", 0.0), 2),
            "acc": f"{acc}/{dn}",
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "sha": sha16(msg),
            "rb_mib": round((io_a["read_bytes"] - io_b["read_bytes"]) / 1048576.0, 1),
        }
        res["cases"][name] = rec
        print(f"  {name}: wall={rec['wall_s']}s pp={rec['pp']} tg={rec['tg']} acc={rec['acc']} ms={rec['ms_per_step']} rb={rec['rb_mib']} sha={rec['sha']}", flush=True)
        return msg.get("content") or ""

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
            return res

        if test_slot:
            # Cold restore opencode_sys.bin and verify cache_n / restore_ms
            r_resp, r_wall = http_post_json(f"{base}/slots/0?action=restore", {"filename": "opencode_sys.bin"}, timeout=60)
            res["slot_restore"] = {"wall_ms": round(r_wall * 1000, 1), "resp": r_resp}
            print(f"  slot_restore: {r_wall*1000:.1f} ms -> {r_resp}", flush=True)
            # Save a temp copy to measure save_ms without touching opencode_sys.bin
            s_resp, s_wall = http_post_json(f"{base}/slots/0?action=save", {"filename": "_r3_tmp_slot.bin"}, timeout=60)
            res["slot_save"] = {"wall_ms": round(s_wall * 1000, 1), "resp": s_resp}
            print(f"  slot_save: {s_wall*1000:.1f} ms -> {s_resp}", flush=True)
            tmp_slot = "/models/qwen4/slots/_r3_tmp_slot.bin"
            if os.path.exists(tmp_slot):
                os.remove(tmp_slot)

        if full_battery:
            call("short", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "You are a concise Rust coding assistant."}, {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)}], "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
            call("long", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "You are a concise Rust coding assistant."}, {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(14500)}], "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
            call("tool_call", {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "Use tools when asked to inspect files."}, {"role": "user", "content": "Please read /home/triadwoozie/Documents/LLM/AGENTS.md lines 1 to 20."}], "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a range of lines.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path", "start_line", "end_line"]}}}], "tool_choice": "auto", "max_tokens": 256, "temperature": 0.0, "seed": 42, "stream": False})
            for i in (1, 2, 3):
                call(f"pal_{i}", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})
            call("prose", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROSE}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False})

        if include_edit:
            call("code_edit", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": make_code_edit_prompt()}], "max_tokens": 1536, "temperature": 0.0, "seed": 42, "stream": False}, timeout=300)

        if include_20k:
            chunk = make_code_filler(9000)
            hay = chunk + "\n// AUDIT_NOTE: Service alpha_gate was renamed to cobalt_relay_47.\n" + make_code_filler(21000) + "\n// AUDIT_NOTE: Backup retention token is BRK-9421-SIGMA.\n" + make_code_filler(21000) + "\n// AUDIT_NOTE: Failover region port was changed to 18443.\n" + chunk
            c = call("niah_20k", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Read the code log below and answer with the three exact AUDIT_NOTE values: (1) new name of alpha_gate, (2) backup retention token, (3) failover region port.\n\n" + hay}], "max_tokens": 512, "temperature": 0.0, "seed": 42, "stream": False}, timeout=360)
            hits = sum(k in c for k in ("cobalt_relay_47", "BRK-9421-SIGMA", "18443"))
            res["cases"]["niah_20k"]["hits"] = f"{hits}/3"
            print(f"  niah_20k hits={hits}/3", flush=True)

        res["status"] = "aborted" if poller.abort_reason else "ok"
    except Exception as e:
        res["status"] = f"error: {e}"
        print("  ERROR:", e, flush=True)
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
        txt = open(log_path, errors="replace").read()
        res["cache_lines"] = [
            l.strip() for l in txt.splitlines()
            if "llama_moe_cache:" in l or "moe_cache_reader:" in l or ("common_specu: statistics" in l)
        ][-12:]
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
            if "llama_moe_cache:" in l or "moe_cache_reader:" in l:
                print("  CACHE:", l, flush=True)
        with open(os.path.join(OUT, f"{label}.json"), "w") as f:
            json.dump(res, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["slot_ram", "ngram_sweep", "single"])
    ap.add_argument("--label", default="")
    ap.add_argument("--cache-ram", type=int, default=0)
    ap.add_argument("--moe-cache", type=int, default=3584)
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--ub", type=int, default=2048)
    ap.add_argument("--extra-env", action="append", default=[])
    ap.add_argument("--include-20k", action="store_true")
    ap.add_argument("--include-edit", action="store_true")
    args = ap.parse_args()

    if args.suite == "slot_ram":
        run_arm("r3_p1_cram1024", cache_ram=1024, moe_cache=3584, spec_type="draft-mtp", test_slot=True, full_battery=True)
        r0 = run_arm("r3_p1_cram0", cache_ram=0, moe_cache=3584, spec_type="draft-mtp", test_slot=True, full_battery=True)
        if r0.get("mem", {}).get("min_avail_mib", 0) >= 2400:
            run_arm("r3_p1_cram0_4096", cache_ram=0, moe_cache=4096, spec_type="draft-mtp", test_slot=False, full_battery=True)
    elif args.suite == "ngram_sweep":
        run_arm("r3_p1_ng_24_16", cache_ram=0, moe_cache=3584, spec_type="draft-mtp,ngram-mod",
                extra_args=["--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "0", "--spec-ngram-mod-n-max", "16"],
                include_edit=True)
        run_arm("r3_p1_ng_16_24", cache_ram=0, moe_cache=3584, spec_type="draft-mtp,ngram-mod",
                extra_args=["--spec-ngram-mod-n-match", "16", "--spec-ngram-mod-n-min", "0", "--spec-ngram-mod-n-max", "24"],
                include_edit=True)
        run_arm("r3_p1_ng_12_32", cache_ram=0, moe_cache=3584, spec_type="draft-mtp,ngram-mod",
                extra_args=["--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-min", "0", "--spec-ngram-mod-n-max", "32"],
                include_edit=True)
        run_arm("r3_p1_ng_mapk", cache_ram=0, moe_cache=3584, spec_type="draft-mtp,ngram-map-k",
                include_edit=True)
    elif args.suite == "single":
        ee = dict(x.split("=", 1) for x in args.extra_env)
        run_arm(args.label, cache_ram=args.cache_ram, moe_cache=args.moe_cache,
                spec_type=args.spec_type, bin_path=args.bin, extra_env=ee,
                include_20k=args.include_20k, include_edit=args.include_edit, ub=args.ub)


if __name__ == "__main__":
    main()
