#!/usr/bin/env python3
"""Benchmark and thermal/memory safety harness for Qwen4-35B-A3B UD-IQ2_XXS."""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request


def find_amdgpu_card():
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        if os.path.isfile(os.path.join(d, "mem_info_vram_used")) and os.path.isfile(
            os.path.join(d, "mem_info_gtt_used")
        ):
            return d
    return None


def find_nvme_hwmon():
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(d, "name"), "r") as f:
                if "nvme" in f.read().lower():
                    return d
        except Exception:
            pass
    return None


def read_int(path):
    try:
        with open(path, "r") as f:
            return int(f.read().strip())
    except Exception:
        return -1


def read_nvme_temps_c(hwmon_dir):
    if not hwmon_dir:
        return [-1.0, -1.0, -1.0]
    temps = []
    for p in sorted(glob.glob(os.path.join(hwmon_dir, "temp*_input"))):
        val = read_int(p)
        if val >= 0:
            temps.append(round(val / 1000.0, 1))
    while len(temps) < 3:
        temps.append(-1.0)
    return temps[:3]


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
                        vals[key] = int(num)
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
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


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
    def __init__(self, card_dir, hwmon_dir, pid, csv_path, label, proc, swap_delta_abort_mib=0.0, min_mem_avail_abort_mib=1500.0):
        self.card_dir = card_dir
        self.hwmon_dir = hwmon_dir
        self.pid = pid
        self.csv_path = csv_path
        self.label = label
        self.proc = proc
        self.swap_delta_abort_mib = swap_delta_abort_mib
        self.min_mem_avail_abort_mib = min_mem_avail_abort_mib
        self.start_swap_used_mib = None
        self.abort_reason = None
        self.phase = "startup"
        self.stop_event = threading.Event()
        self.t0 = time.monotonic()
        self.peak_vram_mib = 0.0
        self.peak_gtt_mib = 0.0
        self.peak_gpu_mib = 0.0
        self.peak_rss_mib = 0.0
        self.min_mem_avail_mib = 1e9
        self.start_cached_mib = None
        self.max_cached_mib = 0.0
        self.peak_swap_used_mib = 0.0
        self.peak_nvme_temp1_c = 0.0
        self.peak_nvme_temp2_c = 0.0
        self.peak_nvme_temp3_c = 0.0
        self.last_io = {"rchar": 0, "syscr": 0, "read_bytes": 0, "write_bytes": 0}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)

    def _run(self):
        exists = os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow([
                    "run", "ts", "elapsed_s", "phase",
                    "vram_used_mib", "gtt_used_mib", "total_gpu_mib",
                    "rss_mib", "rchar", "syscr", "read_bytes", "write_bytes",
                    "cached_mib", "mem_avail_mib", "swap_used_mib",
                    "nvme_temp1_c", "nvme_temp2_c", "nvme_temp3_c",
                ])
            while not self.stop_event.is_set():
                now = time.time()
                elapsed = time.monotonic() - self.t0
                vram_mib = read_int(os.path.join(self.card_dir, "mem_info_vram_used")) / 1048576.0
                gtt_mib = read_int(os.path.join(self.card_dir, "mem_info_gtt_used")) / 1048576.0
                tot_gpu_mib = vram_mib + gtt_mib if vram_mib >= 0 and gtt_mib >= 0 else -1.0
                rss_mib = read_proc_status_rss_mib(self.pid)
                io_d = read_proc_io(self.pid)
                mi = read_meminfo()
                cached_mib = mi.get("Cached", 0) / 1024.0
                mem_avail_mib = mi.get("MemAvailable", 0) / 1024.0
                swap_used_mib = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
                temps = read_nvme_temps_c(self.hwmon_dir)

                if self.start_cached_mib is None:
                    self.start_cached_mib = cached_mib
                if self.start_swap_used_mib is None:
                    self.start_swap_used_mib = swap_used_mib
                self.peak_vram_mib = max(self.peak_vram_mib, vram_mib)
                self.peak_gtt_mib = max(self.peak_gtt_mib, gtt_mib)
                self.peak_gpu_mib = max(self.peak_gpu_mib, tot_gpu_mib)
                self.peak_rss_mib = max(self.peak_rss_mib, rss_mib)
                if mem_avail_mib > 0:
                    self.min_mem_avail_mib = min(self.min_mem_avail_mib, mem_avail_mib)
                self.max_cached_mib = max(self.max_cached_mib, cached_mib)
                self.peak_swap_used_mib = max(self.peak_swap_used_mib, swap_used_mib)
                self.peak_nvme_temp1_c = max(self.peak_nvme_temp1_c, temps[0])
                self.peak_nvme_temp2_c = max(self.peak_nvme_temp2_c, temps[1])
                self.peak_nvme_temp3_c = max(self.peak_nvme_temp3_c, temps[2])
                for k, v in io_d.items():
                    if v >= 0:
                        self.last_io[k] = v

                w.writerow([
                    self.label, f"{now:.3f}", f"{elapsed:.2f}", self.phase,
                    f"{vram_mib:.1f}", f"{gtt_mib:.1f}", f"{tot_gpu_mib:.1f}",
                    f"{rss_mib:.1f}", io_d["rchar"], io_d["syscr"],
                    io_d["read_bytes"], io_d["write_bytes"],
                    f"{cached_mib:.1f}", f"{mem_avail_mib:.1f}", f"{swap_used_mib:.1f}",
                    f"{temps[0]:.1f}", f"{temps[1]:.1f}", f"{temps[2]:.1f}",
                ])
                f.flush()

                # Hard aborts
                abort = None
                if temps[0] >= 75.0:
                    abort = f"nvme temp1 {temps[0]:.1f} C >= 75.0 C"
                elif temps[1] >= 88.0:
                    abort = f"nvme temp2 {temps[1]:.1f} C >= 88.0 C"
                elif mem_avail_mib > 0 and mem_avail_mib < self.min_mem_avail_abort_mib:
                    abort = f"MemAvailable {mem_avail_mib:.1f} MiB < {self.min_mem_avail_abort_mib:.1f} MiB"
                elif self.swap_delta_abort_mib > 0 and (swap_used_mib - self.start_swap_used_mib) > self.swap_delta_abort_mib:
                    abort = f"SwapUsed delta +{swap_used_mib - self.start_swap_used_mib:.1f} MiB > {self.swap_delta_abort_mib:.1f} MiB"
                if abort and self.proc.poll() is None:
                    self.abort_reason = abort
                    print(f"ABORT: {abort}", file=sys.stderr, flush=True)
                    self.proc.kill()
                    return

                self.stop_event.wait(0.5)


def http_get_health(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception:
        return 0, ""


def http_post_json(url, payload, timeout=900.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body), time.monotonic() - t0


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
    chunks, n, idx = [], 0, 0
    while n < target_chars:
        s = f"// Module helper #{idx}\n" + block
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
    ap.add_argument("--direct-io", type=int, default=1)
    ap.add_argument("--reasoning-budget", type=int, default=2500)
    ap.add_argument("--ub", type=int, default=0)
    ap.add_argument("--b", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ctk", default="")
    ap.add_argument("--ctv", default="")
    ap.add_argument("--vk-max-nodes-per-submit", type=int, default=0)
    ap.add_argument("--rocm", action="store_true")
    ap.add_argument("--rocm-um", type=int, default=1)
    ap.add_argument("--moe-cache-in-graph", type=int, default=-1)
    ap.add_argument("--fa", default="on")
    ap.add_argument("--spec-type", default="")
    ap.add_argument("--spec-draft-n-max", type=int, default=0)
    ap.add_argument("--ot-before-cmoe", default="")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--wgp-mode", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--swap-delta-abort-mib", type=float, default=0.0)
    ap.add_argument("--min-mem-avail-abort-mib", type=float, default=1500.0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--skip-coding-full", action="store_true")
    ap.add_argument("--only-coding-full", action="store_true")
    ap.add_argument("--save-hashes", action="store_true")
    ap.add_argument("--custom-prompt-chars", type=int, default=0)
    ap.add_argument("--custom-max-tokens", type=int, default=128)
    ap.add_argument("--only-custom", action="store_true")
    ap.add_argument("--smoke-64", action="store_true")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--extra-env", action="append", default=[])
    args = ap.parse_args()

    card = find_amdgpu_card()
    hwmon = find_nvme_hwmon()
    if not card:
        print("ERROR: amdgpu sysfs card not found", file=sys.stderr)
        sys.exit(1)

    cmd = [
        args.server_bin,
        "-m", args.model,
        "-ngl", "99",
    ]
    if args.ot_before_cmoe:
        cmd += ["-ot", args.ot_before_cmoe]
    cmd += [
        "-cmoe",
        "--no-repack",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--moe-cache-mib", str(args.moe_cache_mib),
        "--moe-cache-cpu-share", "0",
        "--parallel", "1",
        "-c", str(args.ctx),
        "--cache-ram", "0",
        "-fa", args.fa,
        "--fit", "off",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--jinja",
        "--temp", str(args.temp),
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.01",
        "--presence-penalty", "1.5",
        "--reasoning-budget", str(args.reasoning_budget),
        "-lv", "4",
    ]
    if args.seed >= 0:
        cmd += ["--seed", str(args.seed)]
    if args.threads > 0:
        cmd += ["-t", str(args.threads)]
    if args.spec_type:
        cmd += ["--spec-type", args.spec_type]
    if args.spec_draft_n_max > 0:
        cmd += ["--spec-draft-n-max", str(args.spec_draft_n_max)]
    if args.b > 0:
        cmd += ["-b", str(args.b)]
    if args.ub > 0:
        cmd += ["-ub", str(args.ub)]
    if args.ctk:
        cmd += ["-ctk", args.ctk]
    if args.ctv:
        cmd += ["-ctv", args.ctv]
    for ea in args.extra_arg:
        cmd += [ea]

    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = str(args.direct_io)
    env["LLAMA_MOE_CACHE_WARMUP"] = "0"
    if args.rocm:
        env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
        if args.rocm_um == 1:
            env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"
        else:
            env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
        if args.wgp_mode >= 0:
            env["GPU_ENABLE_WGP_MODE"] = str(args.wgp_mode)
    else:
        env["radv_enable_unified_heap_on_apu"] = "true"
        if args.vk_max_nodes_per_submit > 0:
            env["GGML_VK_MAX_NODES_PER_SUBMIT"] = str(args.vk_max_nodes_per_submit)
    if args.moe_cache_in_graph >= 0:
        env["LLAMA_MOE_CACHE_IN_GRAPH"] = str(args.moe_cache_in_graph)
    for ee in args.extra_env:
        if "=" in ee:
            k, v = ee.split("=", 1)
            env[k] = v

    print(f"CARD={card} NVME_HWMON={hwmon} DIRECT_IO={args.direct_io} CACHE_MIB={args.moe_cache_mib}", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    log_f = open(args.log, "w")
    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = Poller(card, hwmon, proc.pid, args.csv, args.label, proc, swap_delta_abort_mib=args.swap_delta_abort_mib, min_mem_avail_abort_mib=args.min_mem_avail_abort_mib)
    poller.start()

    results = {
        "label": args.label,
        "moe_cache_mib": args.moe_cache_mib,
        "direct_io": args.direct_io,
        "cmd": " ".join(cmd),
        "status": "starting",
    }
    base = f"http://127.0.0.1:{args.port}"

    def run_case(name, payload):
        poller.phase = name
        io_b = read_proc_io(proc.pid)
        resp, wall = http_post_json(f"{base}/v1/chat/completions", payload)
        io_a = read_proc_io(proc.pid)
        choice = resp.get("choices", [{}])[0]
        msg = choice.get("message", {})
        rec = {
            "wall_s": round(wall, 2),
            "rchar_delta": io_a["rchar"] - io_b["rchar"],
            "syscr_delta": io_a["syscr"] - io_b["syscr"],
            "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"],
            "usage": resp.get("usage", {}),
            "timings": resp.get("timings", {}),
            "finish_reason": choice.get("finish_reason"),
            "tool_calls": msg.get("tool_calls"),
            "reasoning_len": len(msg.get("reasoning_content") or ""),
            "content_len": len(msg.get("content") or ""),
        }
        if args.save_hashes:
            import hashlib
            raw = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            if msg.get("tool_calls"):
                raw += "\n---\n" + json.dumps(msg.get("tool_calls"), sort_keys=True)
            rec["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        if name == "coding_full":
            rec["reasoning_text"] = msg.get("reasoning_content") or ""
            rec["content_text"] = msg.get("content") or ""
        else:
            rec["content_preview"] = (msg.get("content") or "")[:200]
        results[name] = rec
        summary_line = {k: v for k, v in rec.items() if k not in ("reasoning_text", "content_text")}
        print(f"{name.upper()}:", json.dumps(summary_line), flush=True)

    try:
        poller.phase = "cold_load"
        healthy = False
        while time.monotonic() - t_start < 180:
            if proc.poll() is not None:
                results["status"] = f"server_exited_{proc.returncode}"
                break
            code, _ = http_get_health(f"{base}/health")
            if code == 200:
                healthy = True
                break
            time.sleep(0.5)
        results["cold_load_s"] = round(time.monotonic() - t_start, 2)
        print(f"COLD_LOAD_S={results['cold_load_s']} HEALTHY={healthy}", flush=True)
        if not healthy:
            if results["status"] == "starting":
                results["status"] = "health_timeout"
            return

        if args.smoke_64:
            run_case("smoke", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Write a 3-line Rust function that reverses a string slice."},
                ],
                "max_tokens": 64, "temperature": args.temp, "top_p": 0.95, "stream": False,
            })
        elif args.only_custom:
            run_case("custom", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(args.custom_prompt_chars)},
                ],
                "max_tokens": args.custom_max_tokens, "temperature": args.temp, "top_p": 0.95, "stream": False,
            })
        elif not args.only_coding_full:
            run_case("short", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)},
                ],
                "max_tokens": 256, "temperature": args.temp, "top_p": 0.95, "stream": False,
            })

            run_case("long", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(14500)},
                ],
                "max_tokens": 256, "temperature": args.temp, "top_p": 0.95, "stream": False,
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
                            "required": ["path"],
                        },
                    },
                }],
                "tool_choice": "auto", "max_tokens": 512, "temperature": args.temp, "top_p": 0.95, "stream": False,
            })

        if not args.skip_coding_full and not args.only_custom and not args.smoke_64:
            run_case("coding_full", {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a concise, precise Rust systems engineer."},
                    {"role": "user", "content": (
                        "Write a complete, single-file Rust implementation of a bounded LRU cache "
                        "using only std (no external crates) supporting get(&mut self, k: &K), "
                        "put(&mut self, k: K, v: V), and len(&self) with O(1) operations, plus "
                        "3 concise #[test] unit tests covering eviction order, update-in-place, "
                        "and capacity=1."
                    )},
                ],
                "max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "stream": False,
            })

        results["status"] = "ok"
    except Exception as e:
        results["status"] = f"aborted_or_error: {poller.abort_reason or e}"
        print(f"ERROR: {results['status']}", file=sys.stderr, flush=True)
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
        results["mem"] = {
            "peak_vram_mib": round(poller.peak_vram_mib, 1),
            "peak_gtt_mib": round(poller.peak_gtt_mib, 1),
            "peak_total_gpu_mib": round(poller.peak_gpu_mib, 1),
            "peak_rss_mib": round(poller.peak_rss_mib, 1),
            "min_mem_avail_mib": round(poller.min_mem_avail_mib, 1),
            "start_cached_mib": round(poller.start_cached_mib or 0.0, 1),
            "max_cached_mib": round(poller.max_cached_mib, 1),
            "cached_delta_mib": round(poller.max_cached_mib - (poller.start_cached_mib or 0.0), 1),
            "peak_swap_used_mib": round(poller.peak_swap_used_mib, 1),
            "peak_nvme_temp1_c": round(poller.peak_nvme_temp1_c, 1),
            "peak_nvme_temp2_c": round(poller.peak_nvme_temp2_c, 1),
            "peak_nvme_temp3_c": round(poller.peak_nvme_temp3_c, 1),
            "abort_reason": poller.abort_reason,
            "total_rchar": poller.last_io["rchar"],
            "total_syscr": poller.last_io["syscr"],
            "total_read_bytes": poller.last_io["read_bytes"],
            "total_write_bytes": poller.last_io["write_bytes"],
        }
        with open(args.summary, "w") as sf:
            json.dump(results, sf, indent=2)
        print("MEM:", json.dumps(results["mem"]), flush=True)


if __name__ == "__main__":
    main()
