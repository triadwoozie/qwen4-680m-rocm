#!/usr/bin/env python3
"""Memory/IO poller and Gate 1 benchmark harness for Cascade-3 llama-server."""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def find_amdgpu_card():
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        if os.path.isfile(os.path.join(d, "mem_info_vram_used")) and os.path.isfile(
            os.path.join(d, "mem_info_gtt_used")
        ):
            return d
    return None


def read_int(path):
    try:
        with open(path, "r") as f:
            return int(f.read().strip())
    except Exception:
        return -1


def read_meminfo():
    vals = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    num = parts[1].strip().split()[0]
                    try:
                        vals[key] = int(num)  # KiB
                    except ValueError:
                        pass
    except Exception:
        pass
    return vals


def read_proc_status_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kib = int(line.split()[1])
                    return kib / 1024.0
    except Exception:
        pass
    return -1.0


def find_nvme_hwmon():
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(d, "name"), "r") as f:
                if "nvme" in f.read().lower():
                    return d
        except Exception:
            pass
    return None


def read_nvme_temps_c(hwmon_dir):
    if not hwmon_dir:
        return []
    temps = []
    for p in sorted(glob.glob(os.path.join(hwmon_dir, "temp*_input"))):
        val = read_int(p)
        if val >= 0:
            temps.append(round(val / 1000.0, 1))
    return temps


def read_proc_io(pid):
    out = {"rchar": -1, "syscr": -1, "read_bytes": -1, "write_bytes": -1}
    try:
        with open(f"/proc/{pid}/io", "r") as f:
            for line in f:
                for k in out:
                    if line.startswith(k + ":"):
                        out[k] = int(line.split()[1])
    except Exception:
        pass
    return out


class Poller:
    def __init__(self, card_dir, pid, csv_path, interval_s=0.5, label="run", hwmon_dir=None, min_mem_avail_abort_mib=1500.0, proc=None):
        self.card_dir = card_dir
        self.pid = pid
        self.csv_path = csv_path
        self.interval_s = interval_s
        self.label = label
        self.hwmon_dir = hwmon_dir
        self.min_mem_avail_abort_mib = min_mem_avail_abort_mib
        self.proc = proc
        self.abort_reason = None
        self.phase = "startup"
        self.stop_event = threading.Event()
        self.t0 = time.monotonic()
        self.peak_vram_mib = 0.0
        self.peak_gtt_mib = 0.0
        self.peak_gpu_mib = 0.0
        self.peak_rss_mib = 0.0
        self.min_mem_avail_mib = 1e9
        self.max_cached_mib = 0.0
        self.start_cached_mib = None
        self.last_io = {"rchar": 0, "syscr": 0, "read_bytes": 0, "write_bytes": 0}
        self.peak_swap_used_mib = 0.0
        self.peak_nvme_temp_c = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)

    def _run(self):
        file_exists = os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(
                    [
                        "run",
                        "ts",
                        "elapsed_s",
                        "phase",
                        "vram_used_mib",
                        "gtt_used_mib",
                        "total_gpu_mib",
                        "rss_mib",
                        "rchar",
                        "syscr",
                        "read_bytes",
                        "write_bytes",
                        "cached_mib",
                        "mem_avail_mib",
                        "swap_used_mib",
                        "nvme_temp1_c",
                        "nvme_temp2_c",
                        "nvme_temp3_c",
                    ]
                )
            while not self.stop_event.is_set():
                now = time.time()
                elapsed = time.monotonic() - self.t0
                vram_b = read_int(os.path.join(self.card_dir, "mem_info_vram_used"))
                gtt_b = read_int(os.path.join(self.card_dir, "mem_info_gtt_used"))
                vram_mib = vram_b / 1048576.0 if vram_b >= 0 else -1.0
                gtt_mib = gtt_b / 1048576.0 if gtt_b >= 0 else -1.0
                tot_gpu_mib = vram_mib + gtt_mib if vram_mib >= 0 and gtt_mib >= 0 else -1.0
                rss_mib = read_proc_status_rss_mib(self.pid)
                io_d = read_proc_io(self.pid)
                mi = read_meminfo()
                cached_mib = mi.get("Cached", 0) / 1024.0
                mem_avail_mib = mi.get("MemAvailable", 0) / 1024.0
                swap_total = mi.get("SwapTotal", 0)
                swap_free = mi.get("SwapFree", 0)
                swap_used_mib = (swap_total - swap_free) / 1024.0
                temps = read_nvme_temps_c(self.hwmon_dir)
                while len(temps) < 3:
                    temps.append(-1.0)

                if self.start_cached_mib is None:
                    self.start_cached_mib = cached_mib
                if vram_mib > self.peak_vram_mib:
                    self.peak_vram_mib = vram_mib
                if gtt_mib > self.peak_gtt_mib:
                    self.peak_gtt_mib = gtt_mib
                if tot_gpu_mib > self.peak_gpu_mib:
                    self.peak_gpu_mib = tot_gpu_mib
                if rss_mib > self.peak_rss_mib:
                    self.peak_rss_mib = rss_mib
                if mem_avail_mib < self.min_mem_avail_mib:
                    self.min_mem_avail_mib = mem_avail_mib
                if cached_mib > self.max_cached_mib:
                    self.max_cached_mib = cached_mib
                if swap_used_mib > self.peak_swap_used_mib:
                    self.peak_swap_used_mib = swap_used_mib
                for k, v in io_d.items():
                    if v >= 0:
                        self.last_io[k] = v
                if temps[0] > self.peak_nvme_temp_c:
                    self.peak_nvme_temp_c = temps[0]

                w.writerow(
                    [
                        self.label,
                        f"{now:.3f}",
                        f"{elapsed:.2f}",
                        self.phase,
                        f"{vram_mib:.1f}",
                        f"{gtt_mib:.1f}",
                        f"{tot_gpu_mib:.1f}",
                        f"{rss_mib:.1f}",
                        io_d["rchar"],
                        io_d["syscr"],
                        io_d["read_bytes"],
                        io_d["write_bytes"],
                        f"{cached_mib:.1f}",
                        f"{mem_avail_mib:.1f}",
                        f"{swap_used_mib:.1f}",
                        f"{temps[0]:.1f}",
                        f"{temps[1]:.1f}",
                        f"{temps[2]:.1f}",
                    ]
                )
                f.flush()
                if mem_avail_mib > 0 and mem_avail_mib < self.min_mem_avail_abort_mib and self.proc and self.proc.poll() is None:
                    self.abort_reason = f"MemAvailable {mem_avail_mib:.1f} MiB < {self.min_mem_avail_abort_mib:.1f} MiB"
                    print(f"ABORT: {self.abort_reason}", file=sys.stderr, flush=True)
                    self.proc.terminate()
                    return
                self.stop_event.wait(self.interval_s)


def http_get_health(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception:
        return 0, ""


def http_post_json(url, payload, timeout=600.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    dt = time.monotonic() - t0
    return json.loads(body), dt


def make_code_filler(target_chars):
    block = (
        "fn merge_sorted<T: Ord + Copy>(a: &[T], b: &[T]) -> Vec<T> {\n"
        "    let mut out = Vec::with_capacity(a.len() + b.len());\n"
        "    let (mut i, mut j) = (0, 0);\n"
        "    while i < a.len() && j < b.len() {\n"
        "        if a[i] <= b[j] {\n"
        "            out.push(a[i]);\n"
        "            i += 1;\n"
        "        } else {\n"
        "            out.push(b[j]);\n"
        "            j += 1;\n"
        "        }\n"
        "    }\n"
        "    out.extend_from_slice(&a[i..]);\n"
        "    out.extend_from_slice(&b[j..]);\n"
        "    out\n"
        "}\n\n"
    )
    chunks = []
    n = 0
    idx = 0
    while n < target_chars:
        header = f"// Module helper #{idx}\n"
        s = header + block
        chunks.append(s)
        n += len(s)
        idx += 1
    return "".join(chunks)[:target_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--moe-cache-mib", type=int, default=2048)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--reasoning-budget", type=int, default=4000)
    ap.add_argument("--token-embd-cpu", action="store_true")
    ap.add_argument("--direct-io", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--health-timeout", type=int, default=180)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--skip-tool", action="store_true")
    ap.add_argument("--max-tokens-short", type=int, default=256)
    ap.add_argument("--max-tokens-long", type=int, default=256)
    args = ap.parse_args()

    card = find_amdgpu_card()
    if not card:
        print("ERROR: amdgpu sysfs card not found", file=sys.stderr)
        sys.exit(1)

    idle_vram = read_int(os.path.join(card, "mem_info_vram_used")) / 1048576.0
    idle_gtt = read_int(os.path.join(card, "mem_info_gtt_used")) / 1048576.0
    other_gpu_mib = idle_vram + idle_gtt
    runtime_cap = min(5376, int(6144 - other_gpu_mib - 256))
    print(f"CARD={card}")
    print(f"IDLE_VRAM_MIB={idle_vram:.1f} IDLE_GTT_MIB={idle_gtt:.1f} OTHER_GPU_MIB={other_gpu_mib:.1f}")
    print(f"RUNTIME_CAP_MIB={runtime_cap}")

    cmd = [
        args.server_bin,
        "-m", args.model,
        "--override-kv", "tokenizer.ggml.add_bos_token=bool:false",
        "-ngl", "99",
        "-cmoe",
        "--no-repack",
        "--load-mode", "mmap",
        "--moe-cache-mib", str(args.moe_cache_mib),
        "--parallel", "1",
        "-c", str(args.ctx),
        "--cache-ram", "0",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--jinja",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "0",
        "--min-p", "0",
        "--reasoning-budget", str(args.reasoning_budget),
        "-lv", "4",
    ]
    if args.moe_cache_cpu_share > 0:
        cmd += ["--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
    if args.token_embd_cpu:
        cmd += ["-ot", "token_embd.weight=CPU"]

    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = str(args.direct_io)
    env["LLAMA_MOE_CACHE_WARMUP"] = str(args.warmup)
    env["radv_enable_unified_heap_on_apu"] = "true"

    print("CMD:", " ".join(cmd))
    hwmon = find_nvme_hwmon()
    print(f"NVME_HWMON={hwmon}")
    log_f = open(args.log, "w")
    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = Poller(card, proc.pid, args.csv, interval_s=0.5, label=args.label, hwmon_dir=hwmon, min_mem_avail_abort_mib=1500.0, proc=proc)
    poller.start()

    results = {
        "label": args.label,
        "card": card,
        "idle_vram_mib": round(idle_vram, 1),
        "idle_gtt_mib": round(idle_gtt, 1),
        "other_gpu_mib": round(other_gpu_mib, 1),
        "runtime_cap_mib": runtime_cap,
        "moe_cache_mib": args.moe_cache_mib,
        "moe_cache_cpu_share": args.moe_cache_cpu_share,
        "token_embd_cpu": args.token_embd_cpu,
        "direct_io": args.direct_io,
        "cmd": " ".join(cmd),
        "status": "starting",
    }

    base = f"http://127.0.0.1:{args.port}"
    try:
        # 1. Wait for /health
        poller.phase = "cold_load"
        healthy = False
        while time.monotonic() - t_start < args.health_timeout:
            if proc.poll() is not None:
                results["status"] = f"server_exited_{proc.returncode}"
                break
            code, body = http_get_health(f"{base}/health")
            if code == 200:
                healthy = True
                break
            time.sleep(0.5)
        cold_load_s = time.monotonic() - t_start
        results["cold_load_s"] = round(cold_load_s, 2)
        print(f"COLD_LOAD_S={cold_load_s:.2f} HEALTHY={healthy}")
        if not healthy:
            if results["status"] == "starting":
                results["status"] = "health_timeout"
            return

        # 2. Short coding prompt (pp~512, tg~256)
        poller.phase = "short_prompt"
        short_code = make_code_filler(1500)
        short_payload = {
            "model": "cascade-3",
            "messages": [
                {"role": "system", "content": "You are a concise Rust coding assistant."},
                {
                    "role": "user",
                    "content": (
                        "Review the code below and write a generic, zero-allocation iterator "
                        "version of merge_sorted along with unit tests.\n\n"
                        + short_code
                    ),
                },
            ],
            "max_tokens": args.max_tokens_short,
            "temperature": 1.0,
            "top_p": 0.95,
            "stream": False,
        }
        io_b = read_proc_io(proc.pid)
        resp_s, wall_s = http_post_json(f"{base}/v1/chat/completions", short_payload)
        io_a = read_proc_io(proc.pid)
        results["short"] = {
            "wall_s": round(wall_s, 2),
            "rchar_delta": io_a["rchar"] - io_b["rchar"] if io_b["rchar"] >= 0 and io_a["rchar"] >= 0 else -1,
            "syscr_delta": io_a["syscr"] - io_b["syscr"] if io_b["syscr"] >= 0 and io_a["syscr"] >= 0 else -1,
            "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"] if io_b["read_bytes"] >= 0 and io_a["read_bytes"] >= 0 else -1,
            "usage": resp_s.get("usage", {}),
            "timings": resp_s.get("timings", {}),
            "finish_reason": resp_s.get("choices", [{}])[0].get("finish_reason"),
            "has_reasoning": bool(resp_s.get("choices", [{}])[0].get("message", {}).get("reasoning_content")),
            "content_preview": (resp_s.get("choices", [{}])[0].get("message", {}).get("content") or "")[:200],
        }
        print("SHORT:", json.dumps(results["short"]))

        # 3. Long prompt (pp~4096, tg~256)
        if not args.skip_long:
            poller.phase = "long_prompt"
            long_code = make_code_filler(14500)
            long_payload = {
                "model": "cascade-3",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {
                        "role": "user",
                        "content": (
                            "Analyze the repeated helper modules below, note the duplication pattern, "
                            "and write a compact refactoring plan with a macro example.\n\n"
                            + long_code
                        ),
                    },
                ],
                "max_tokens": args.max_tokens_long,
                "temperature": 1.0,
                "top_p": 0.95,
                "stream": False,
            }
            io_b = read_proc_io(proc.pid)
            resp_l, wall_l = http_post_json(f"{base}/v1/chat/completions", long_payload)
            io_a = read_proc_io(proc.pid)
            results["long"] = {
                "wall_s": round(wall_l, 2),
                "rchar_delta": io_a["rchar"] - io_b["rchar"] if io_b["rchar"] >= 0 and io_a["rchar"] >= 0 else -1,
                "syscr_delta": io_a["syscr"] - io_b["syscr"] if io_b["syscr"] >= 0 and io_a["syscr"] >= 0 else -1,
                "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"] if io_b["read_bytes"] >= 0 and io_a["read_bytes"] >= 0 else -1,
                "usage": resp_l.get("usage", {}),
                "timings": resp_l.get("timings", {}),
                "finish_reason": resp_l.get("choices", [{}])[0].get("finish_reason"),
                "has_reasoning": bool(resp_l.get("choices", [{}])[0].get("message", {}).get("reasoning_content")),
                "content_preview": (resp_l.get("choices", [{}])[0].get("message", {}).get("content") or "")[:200],
            }
            print("LONG:", json.dumps(results["long"]))

        # 4. Tool-call test with --jinja
        if not args.skip_tool:
            poller.phase = "tool_call"
            tool_payload = {
                "model": "cascade-3",
                "messages": [
                    {"role": "system", "content": "Use tools when asked to inspect files."},
                    {"role": "user", "content": "Please read /home/triadwoozie/Documents/LLM/AGENTS.md lines 1 to 20."},
                ],
                "tools": [
                    {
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
                                "required": ["path"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 1.0,
                "top_p": 0.95,
                "stream": False,
            }
            io_b = read_proc_io(proc.pid)
            resp_t, wall_t = http_post_json(f"{base}/v1/chat/completions", tool_payload)
            io_a = read_proc_io(proc.pid)
            msg_t = resp_t.get("choices", [{}])[0].get("message", {})
            results["tool_call"] = {
                "wall_s": round(wall_t, 2),
                "rchar_delta": io_a["rchar"] - io_b["rchar"] if io_b["rchar"] >= 0 and io_a["rchar"] >= 0 else -1,
                "syscr_delta": io_a["syscr"] - io_b["syscr"] if io_b["syscr"] >= 0 and io_a["syscr"] >= 0 else -1,
                "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"] if io_b["read_bytes"] >= 0 and io_a["read_bytes"] >= 0 else -1,
                "usage": resp_t.get("usage", {}),
                "timings": resp_t.get("timings", {}),
                "finish_reason": resp_t.get("choices", [{}])[0].get("finish_reason"),
                "tool_calls": msg_t.get("tool_calls"),
                "has_reasoning": bool(msg_t.get("reasoning_content")),
                "content_preview": (msg_t.get("content") or "")[:200],
            }
            print("TOOL:", json.dumps(results["tool_call"]))

        results["status"] = "ok"
    except Exception as e:
        results["status"] = f"error: {e}"
        print(f"ERROR: {e}", file=sys.stderr)
    finally:
        poller.phase = "shutdown"
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        poller.stop()
        log_f.close()

        cached_delta = (
            poller.max_cached_mib - poller.start_cached_mib
            if poller.start_cached_mib is not None
            else 0.0
        )
        results["mem"] = {
            "peak_vram_mib": round(poller.peak_vram_mib, 1),
            "peak_gtt_mib": round(poller.peak_gtt_mib, 1),
            "peak_total_gpu_mib": round(poller.peak_gpu_mib, 1),
            "peak_rss_mib": round(poller.peak_rss_mib, 1),
            "min_mem_avail_mib": round(poller.min_mem_avail_mib, 1),
            "start_cached_mib": round(poller.start_cached_mib or 0.0, 1),
            "max_cached_mib": round(poller.max_cached_mib, 1),
            "cached_delta_mib": round(cached_delta, 1),
            "peak_swap_used_mib": round(poller.peak_swap_used_mib, 1),
            "peak_nvme_temp_c": round(poller.peak_nvme_temp_c, 1),
            "abort_reason": poller.abort_reason,
            "total_rchar": poller.last_io["rchar"],
            "total_syscr": poller.last_io["syscr"],
            "total_read_bytes": poller.last_io["read_bytes"],
            "total_write_bytes": poller.last_io["write_bytes"],
        }
        with open(args.summary, "w") as sf:
            json.dump(results, sf, indent=2)
        print("MEM:", json.dumps(results["mem"]))


if __name__ == "__main__":
    main()
