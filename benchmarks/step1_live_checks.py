#!/usr/bin/env python3
"""Step 1 zero-rebuild live-speed checks for Qwen4-35B-A3B (64K q8_0, 3584 MiB)."""

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request


def find_card():
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        if os.path.isfile(os.path.join(d, "mem_info_vram_used")):
            return d
    return None


def find_nvme_hwmon():
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(d, "name")) as f:
                if "nvme" in f.read().lower():
                    return d
        except Exception:
            pass
    return None


def read_int(p):
    try:
        with open(p) as f:
            return int(f.read().strip())
    except Exception:
        return -1


def read_temps(hwmon):
    t1 = read_int(os.path.join(hwmon, "temp1_input")) / 1000.0
    t2 = read_int(os.path.join(hwmon, "temp2_input")) / 1000.0
    return round(t1, 1), round(t2, 1)


def read_meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                try:
                    d[parts[0].strip()] = int(parts[1].strip().split()[0])
                except ValueError:
                    pass
    return d


def read_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def read_io(pid):
    out = {"rchar": -1, "read_bytes": -1}
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                for k in out:
                    if line.startswith(k + ":"):
                        out[k] = int(line.split()[1])
    except Exception:
        pass
    return out


class Monitor:
    def __init__(self, card, hwmon, proc):
        self.card = card
        self.hwmon = hwmon
        self.proc = proc
        self.stop_ev = threading.Event()
        self.peak_gpu = 0.0
        self.peak_rss = 0.0
        self.min_avail = 1e9
        self.peak_t1 = 0.0
        self.peak_t2 = 0.0
        self.start_t1, self.start_t2 = read_temps(hwmon)
        self.last_io = {"rchar": 0, "read_bytes": 0}
        self.abort = None
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.th.start()

    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=5)

    def _loop(self):
        while not self.stop_ev.is_set():
            v = read_int(os.path.join(self.card, "mem_info_vram_used")) / 1048576.0
            g = read_int(os.path.join(self.card, "mem_info_gtt_used")) / 1048576.0
            rss = read_rss_mib(self.proc.pid)
            mi = read_meminfo()
            avail = mi.get("MemAvailable", 0) / 1024.0
            t1, t2 = read_temps(self.hwmon)
            io = read_io(self.proc.pid)
            self.peak_gpu = max(self.peak_gpu, v + g)
            self.peak_rss = max(self.peak_rss, rss)
            if avail > 0:
                self.min_avail = min(self.min_avail, avail)
            self.peak_t1 = max(self.peak_t1, t1)
            self.peak_t2 = max(self.peak_t2, t2)
            for k in self.last_io:
                if io[k] >= 0:
                    self.last_io[k] = io[k]
            if (t1 >= 75.0 or t2 >= 88.0 or (avail > 0 and avail < 1500.0)) and self.proc.poll() is None:
                self.abort = f"t1={t1} t2={t2} avail={avail:.1f}"
                self.proc.kill()
                return
            self.stop_ev.wait(0.5)


def post_chat(payload, port=8080, timeout=300):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8", errors="replace"))
    wall = time.monotonic() - t0
    tm = body.get("timings", {})
    pred_n = tm.get("predicted_n", 0)
    pred_ms = tm.get("predicted_ms", 0.0)
    acc = tm.get("draft_n_accepted", 0)
    dft = tm.get("draft_n", 0)
    steps = max(1, pred_n - acc)
    msg = body.get("choices", [{}])[0].get("message", {})
    return {
        "wall_s": round(wall, 2),
        "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
        "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
        "pred_n": pred_n,
        "draft_n": dft,
        "accepted": acc,
        "steps": steps,
        "ms_per_step": round(pred_ms / steps, 2) if steps else 0.0,
        "finish_reason": body.get("choices", [{}])[0].get("finish_reason"),
        "reasoning_len": len(msg.get("reasoning_content") or ""),
        "content_len": len(msg.get("content") or ""),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
    }


def start_server(warmup, ctx=65536, ctk="q8_0", ctv="q8_0", log_path="/tmp/s1.log", port=8080):
    env = os.environ.copy()
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["GPU_ENABLE_WGP_MODE"] = "0"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_WARMUP"] = str(warmup)
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", "/home/triadwoozie/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "-ngl", "99",
        "-ot", r"blk\.40\.ffn_.*_exps=ROCm0",
        "-cmoe", "--no-repack", "--load-mode", "mmap",
        "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0",
        "--parallel", "1", "-c", str(ctx), "-ctk", ctk, "-ctv", ctv,
        "-b", "2048", "-ub", "2048", "--cache-ram", "0",
        "-fa", "on", "--fit", "off",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "1.5",
        "--reasoning-budget", "2500", "-lv", "4",
    ]
    lf = open(log_path, "w")
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    healthy = False
    while time.monotonic() - t0 < 120:
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    healthy = True
                    break
        except Exception:
            pass
        time.sleep(0.25)
    return p, lf, round(time.monotonic() - t0, 2), healthy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pp_temp", "warmup"], required=True)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    card = find_card()
    hwmon = find_nvme_hwmon()
    log_path = args.out.replace(".json", ".log")
    p, lf, load_s, healthy = start_server(args.warmup, log_path=log_path)
    mon = Monitor(card, hwmon, p)
    mon.start()
    res = {"mode": args.mode, "warmup": args.warmup, "load_s": load_s, "healthy": healthy, "cases": {}}
    if not healthy:
        mon.stop()
        lf.close()
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        return

    pal_prompt = "Write a concise Python function is_palindrome(s: str) -> bool ignoring case and non-alphanumerics, with 2 quick examples."
    prose_prompt = "In 3 short sentences, explain why mechanical keyboards feel different from laptop scissor switches."
    loop_prompt = (
        "Design and write a complete Python implementation of a thread-safe token bucket rate limiter "
        "with burst support, monotonic clock, per-key buckets, and cleanup of idle keys. "
        "Include a brief explanation of edge cases and 3 unittest test methods."
    )

    try:
        if args.mode == "pp_temp":
            # Throwaway warmup call
            post_chat({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "temperature": 0.0, "seed": 42})
            for name, temp, pp, prompt, maxt in [
                ("nopen_1", 1.0, 0.0, pal_prompt, 160),
                ("pp15_2",  1.0, 1.5, pal_prompt, 160),
                ("nopen_3", 1.0, 0.0, pal_prompt, 160),
                ("t06_nopen_pal", 0.6, 0.0, pal_prompt, 160),
                ("t06_pp15_pal",  0.6, 1.5, pal_prompt, 160),
                ("t06_nopen_prose", 0.6, 0.0, prose_prompt, 160),
                ("t10_pp15_prose",  1.0, 1.5, prose_prompt, 160),
                ("loop_t10_nopen", 1.0, 0.0, loop_prompt, 2048),
                ("loop_t06_nopen", 0.6, 0.0, loop_prompt, 2048),
            ]:
                r = post_chat({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": maxt,
                    "temperature": temp,
                    "top_p": 0.95, "top_k": 20, "min_p": 0.01,
                    "presence_penalty": pp, "seed": 42,
                })
                if not name.startswith("loop_"):
                    r.pop("content", None)
                    r.pop("reasoning", None)
                else:
                    # Simple repetition detector (repeated 40-char chunk >= 4 times)
                    full = (r.get("reasoning", "") + "\n" + r.get("content", ""))
                    counts = {}
                    for i in range(0, max(0, len(full) - 40), 20):
                        chk = full[i:i+40]
                        counts[chk] = counts.get(chk, 0) + 1
                    r["max_40ch_repeat"] = max(counts.values()) if counts else 0
                    r["content_tail"] = r["content"][-250:]
                    r.pop("reasoning", None)
                    r.pop("content", None)
                res["cases"][name] = r
                print(name, json.dumps({k: v for k, v in r.items() if k != "content_tail"}), flush=True)
        else:
            # Cold launch turn-1 "hi" (no thinking), then default, then palindrome
            r1 = post_chat({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "min_p": 0.01, "presence_penalty": 1.5, "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            r1.pop("content", None); r1.pop("reasoning", None)
            res["cases"]["t1_hi_nothink"] = r1
            print("t1_hi_nothink", json.dumps(r1), flush=True)

            r2 = post_chat({
                "model": "qwen4",
                "messages": [{"role": "user", "content": pal_prompt}],
                "max_tokens": 160, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "min_p": 0.01, "presence_penalty": 1.5, "seed": 42,
            })
            r2.pop("content", None); r2.pop("reasoning", None)
            res["cases"]["t2_pal"] = r2
            print("t2_pal", json.dumps(r2), flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
        mon.stop()
        lf.close()
        res["mem"] = {
            "peak_gpu_mib": round(mon.peak_gpu, 1),
            "peak_rss_mib": round(mon.peak_rss, 1),
            "min_avail_mib": round(mon.min_avail, 1),
            "start_t1_c": mon.start_t1, "start_t2_c": mon.start_t2,
            "peak_t1_c": mon.peak_t1, "peak_t2_c": mon.peak_t2,
            "rchar_gib": round(mon.last_io["rchar"] / 1073741824.0, 2),
            "read_bytes_gib": round(mon.last_io["read_bytes"] / 1073741824.0, 2),
            "abort": mon.abort,
        }
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("MEM", json.dumps(res["mem"]), flush=True)


if __name__ == "__main__":
    main()
