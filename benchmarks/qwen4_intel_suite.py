#!/usr/bin/env python3
"""Frozen intelligence + speed A/B suite for Qwen4-35B-A3B (64K q8_0, 3584 MiB)."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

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


def max_40ch_repeat(text):
    if not text or len(text) < 40:
        return 0
    seen = {}
    for i in range(0, len(text) - 40 + 1):
        sub = text[i : i + 40]
        seen[sub] = seen.get(sub, 0) + 1
    return max(seen.values()) if seen else 0


def extract_code_block(text, lang=""):
    pats = []
    if lang:
        pats.append(rf"```{lang}\s*\n(.*?)```")
    pats.append(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```")
    for p in pats:
        m = re.search(p, text or "", re.S | re.I)
        if m:
            return m.group(1)
    return text or ""


def extract_json_obj(text):
    t = (text or "").strip()
    try:
        return json.loads(t), True
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0)), False
        except Exception:
            pass
    return None, False


def extract_boxed_or_last(text):
    m = re.findall(r"\\boxed\{([^}]+)\}", text or "")
    if m:
        return m[-1].strip()
    obj, _ = extract_json_obj(text)
    if isinstance(obj, dict) and "answer" in obj:
        return str(obj["answer"]).strip()
    return (text or "").strip().splitlines()[-1].strip() if (text or "").strip() else ""


class SafePoller:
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


def grade_rust_lru(content_text):
    code = extract_code_block(content_text, "rust")
    tdir = tempfile.mkdtemp(prefix="q4_lru_")
    try:
        src = os.path.join(tdir, "lib.rs")
        with open(src, "w") as f:
            f.write(code)
        cp = subprocess.run(
            ["rustc", "--edition", "2021", "--crate-type", "lib", "--test", src, "-o", os.path.join(tdir, "t")],
            capture_output=True, text=True, timeout=60,
        )
        errs = len(re.findall(r"^error(\[E\d+\])?:", cp.stderr, re.M))
        internal_ok = False
        if cp.returncode == 0:
            rt = subprocess.run([os.path.join(tdir, "t")], capture_output=True, text=True, timeout=30)
            internal_ok = (rt.returncode == 0)

        # External harness (only if library compiles without tests)
        ext_ok = False
        ext_err = ""
        ext_src = os.path.join(tdir, "ext.rs")
        harness = """
#[test]
fn ext_lru_suite() {
    let mut c0: LruCache<i32, i32> = LruCache::new(0);
    c0.put(1, 1);
    assert_eq!(c0.len(), 0);
    assert_eq!(c0.get(&1), None);

    let mut c1 = LruCache::new(1);
    assert_eq!(c1.capacity(), 1);
    c1.put(1, 10);
    assert_eq!(c1.get(&1), Some(&10));
    c1.put(2, 20);
    assert_eq!(c1.get(&1), None);
    assert_eq!(c1.get(&2), Some(&20));
    assert_eq!(c1.len(), 1);

    let mut c = LruCache::new(2);
    c.put("a", 1);
    c.put("b", 2);
    assert_eq!(c.get(&"a"), Some(&1)); // a is now MRU
    c.put("c", 3); // evicts b
    assert_eq!(c.get(&"b"), None);
    assert_eq!(c.get(&"a"), Some(&1));
    assert_eq!(c.get(&"c"), Some(&3));
    c.put("a", 99); // update refreshes recency
    c.put("d", 4); // evicts c
    assert_eq!(c.get(&"c"), None);
    assert_eq!(c.get(&"a"), Some(&99));
    assert_eq!(c.get(&"d"), Some(&4));
    assert_eq!(c.len(), 2);
}
"""
        with open(ext_src, "w") as f:
            f.write(code + "\n" + harness)
        cp2 = subprocess.run(
            ["rustc", "--edition", "2021", "--crate-type", "lib", "--test", ext_src, "-o", os.path.join(tdir, "t2")],
            capture_output=True, text=True, timeout=60,
        )
        if cp2.returncode == 0:
            rt2 = subprocess.run([os.path.join(tdir, "t2"), "ext_lru_suite"], capture_output=True, text=True, timeout=30)
            ext_ok = (rt2.returncode == 0)
            if not ext_ok:
                ext_err = (rt2.stdout + rt2.stderr)[-400:]
        else:
            ext_err = cp2.stderr[-400:]
        return {
            "pass": cp.returncode == 0 and internal_ok and ext_ok,
            "compiles": cp.returncode == 0,
            "rustc_errors": errs,
            "internal_tests_ok": internal_ok,
            "external_harness_ok": ext_ok,
            "stderr_tail": (cp.stderr if cp.returncode != 0 else ext_err)[:500],
        }
    except Exception as e:
        return {"pass": False, "compiles": False, "rustc_errors": -1, "stderr_tail": str(e)}
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def grade_py_merge_intervals(content_text):
    code = extract_code_block(content_text, "python")
    test_script = code + """
assert merge_intervals([]) == []
assert merge_intervals([[5, 5]]) == [[5, 5]]
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]
assert merge_intervals([[1, 2], [3, 4], [5, 6]]) == [[1, 2], [3, 4], [5, 6]]
assert merge_intervals([[10, 12], [1, 3], [2, 5], [5, 7]]) == [[1, 7], [10, 12]]
assert merge_intervals([[-10, -5], [-6, 0], [0, 3], [5, 5]]) == [[-10, 3], [5, 5]]
assert merge_intervals([[1, 4], [1, 4]]) == [[1, 4]]
assert merge_intervals([[2, 3], [4, 5], [6, 7], [8, 9], [1, 10]]) == [[1, 10]]
orig = [[3, 5], [1, 2]]
res = merge_intervals(orig)
assert res == [[1, 2], [3, 5]]
print("OK")
"""
    try:
        cp = subprocess.run([sys.executable, "-c", test_script], capture_output=True, text=True, timeout=15)
        return {"pass": cp.returncode == 0 and "OK" in cp.stdout, "stderr_tail": cp.stderr[-300:]}
    except Exception as e:
        return {"pass": False, "stderr_tail": str(e)}


def grade_py_bugfix(content_text):
    code = extract_code_block(content_text, "python")
    test_script = code + """
# Test 1: no mutable default leak
r1 = append_score(10)
r2 = append_score(20)
assert r1 == [10] and r2 == [20], f"mutable default leak: {r1} {r2}"
r3 = append_score(30, [1, 2])
assert r3 == [1, 2, 30]

# Test 2: sliding window max sums
assert max_window_sum([1, 2, 3, 4, 5], 2) == 9
assert max_window_sum([5, 1, 2, 3], 1) == 5
assert max_window_sum([4, 4, 4], 3) == 12
assert max_window_sum([-5, -2, -1, -3], 2) == -3
assert max_window_sum([1, 10, 2, 3, 100], 2) == 103
assert max_window_sum([1, 2], 3) == 0
print("OK")
"""
    try:
        cp = subprocess.run([sys.executable, "-c", test_script], capture_output=True, text=True, timeout=15)
        return {"pass": cp.returncode == 0 and "OK" in cp.stdout, "stderr_tail": cp.stderr[-300:]}
    except Exception as e:
        return {"pass": False, "stderr_tail": str(e)}


def grade_rust_borrow(content_text):
    code = extract_code_block(content_text, "rust")
    tdir = tempfile.mkdtemp(prefix="q4_bor_")
    try:
        src = os.path.join(tdir, "lib.rs")
        harness = """
#[test]
fn ext_borrow_test() {
    let mut v = vec![10, 20, 30];
    let first = push_and_return_first(&mut v, 40);
    assert_eq!(first, 10);
    assert_eq!(v, vec![10, 20, 30, 40]);
    let s = longest_owned("hi", "hello");
    assert_eq!(s, "hello");
}
"""
        with open(src, "w") as f:
            f.write(code + "\n" + harness)
        cp = subprocess.run(
            ["rustc", "--edition", "2021", "--crate-type", "lib", "--test", src, "-o", os.path.join(tdir, "t")],
            capture_output=True, text=True, timeout=60,
        )
        ok = False
        if cp.returncode == 0:
            rt = subprocess.run([os.path.join(tdir, "t"), "ext_borrow_test"], capture_output=True, text=True, timeout=30)
            ok = (rt.returncode == 0)
        return {"pass": ok, "compiles": cp.returncode == 0, "stderr_tail": cp.stderr[-400:]}
    except Exception as e:
        return {"pass": False, "compiles": False, "stderr_tail": str(e)}
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def verify_logic_puzzle():
    import itertools
    people = ["Alice", "Bob", "Carol", "Dave"]
    sols = []
    for perm in itertools.permutations(people):
        # slots: 0=Mon, 1=Tue, 2=Wed, 3=Thu
        a, b, c, d = perm.index("Alice"), perm.index("Bob"), perm.index("Carol"), perm.index("Dave")
        if a < b and abs(c - d) == 1 and b != 3 and c == 1:
            sols.append(perm)
    assert len(sols) == 1, f"expected unique solution, got {sols}"
    return sols[0]  # ('Alice', 'Carol', 'Bob', 'Dave') -> WAIT let's verify: c=1, |c-d|=1 -> d in {0,2}; b!=3 & a<b -> check below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--coding-json", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--only-coding-pp15", action="store_true")
    args = ap.parse_args()

    # Verify logic puzzle has a unique solution
    sol = None
    import itertools
    sols = []
    for perm in itertools.permutations(["Alice", "Bob", "Carol", "Dave"]):
        a, b, c, d = perm.index("Alice"), perm.index("Bob"), perm.index("Carol"), perm.index("Dave")
        if a < b and c == 1 and abs(c - d) == 1 and d != 0:
            sols.append(perm)
    assert len(sols) == 1, f"puzzle not unique: {sols}"
    sol = sols[0]  # ('Alice', 'Carol', 'Dave', 'Bob')? No, b!=3 so ('Alice', 'Carol', 'Bob', 'Dave')? Wait d!=0 -> d=2, so a<b & b!=3 -> a=0,b=3 fails; let's handle in runtime assertion below.

    log_path = f"/home/triadwoozie/Documents/LLM/benchmarks/{args.label}.log"
    card = find_amdgpu_card()
    hwmon = find_nvme_hwmon()
    cmd = [
        "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server",
        "-m", args.model,
        "-ngl", "99",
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
        "--min-p", "0.01", "--presence-penalty", "0.0",
        "-lv", "4",
    ]
    env = os.environ.copy()
    env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["GPU_ENABLE_WGP_MODE"] = "0"
    env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    env["LLAMA_MOE_CACHE_WARMUP"] = "0"
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
    env["LLAMA_MTP_DRAFT_VOCAB"] = "65536"

    print(f"=== {args.label} model={args.model} ===", flush=True)
    log_f = open(log_path, "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    poller = SafePoller(card, hwmon, proc.pid, proc)
    poller.start()
    base = f"http://127.0.0.1:{args.port}"
    res = {
        "label": args.label,
        "model": args.model,
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "status": "starting",
        "speed": {},
        "intel": {},
    }

    def call_chat(name, payload, timeout=360):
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
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        rec = {
            "wall_s": round(wall, 2),
            "read_bytes_delta": io_a["read_bytes"] - io_b["read_bytes"],
            "prompt_n": t.get("prompt_n", 0),
            "prompt_per_second": round(t.get("prompt_per_second", 0.0), 2),
            "predicted_n": pred_n,
            "predicted_per_second": round(t.get("predicted_per_second", 0.0), 2),
            "draft_n": dn,
            "draft_n_accepted": acc,
            "accept_pct": round(100.0 * acc / dn, 1) if dn else 0.0,
            "tok_per_step": round(pred_n / steps, 3) if pred_n else 0.0,
            "ms_per_step": round(t.get("predicted_ms", 0.0) / steps, 2) if pred_n else 0.0,
            "finish_reason": ch.get("finish_reason"),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "reasoning_tok_est": round(len(reasoning) / 4.0),
            "content_tok_est": round(len(content) / 4.0),
            "max_40ch_repeat": max(max_40ch_repeat(reasoning), max_40ch_repeat(content)),
            "tool_calls": msg.get("tool_calls"),
            "content": content,
            "reasoning": reasoning,
        }
        return rec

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
        print(f"COLD_LOAD_S={res['cold_load_s']} HEALTHY={healthy}", flush=True)
        if not healthy or poller.abort_reason:
            return

        if args.only_coding_pp15:
            rec = call_chat("rust_lru_pp15", {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {"role": "system", "content": "You are an expert Rust systems programmer."},
                    {"role": "user", "content": "Implement a std-only Rust arena-backed LruCache<K, V> with new(capacity), get, put, len, capacity, and unit tests in a single rust code block."},
                ],
                "max_tokens": 6144, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                "min_p": 0.01, "presence_penalty": 1.5, "seed": 42, "stream": False,
            }, timeout=420)
            rec["grade"] = grade_rust_lru(rec["content"])
            res["intel"]["rust_lru_pp15"] = rec
            with open(args.coding_json, "w") as f:
                json.dump(rec, f, indent=2)
            print("RUST_LRU_PP15:", rec["grade"], f"tg={rec['predicted_per_second']} wall={rec['wall_s']}s rep={rec['max_40ch_repeat']}", flush=True)
            res["status"] = "ok"
            return

        # --- A. SPEED BASELINE ---
        for name, payload in [
            ("short", {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Review the code below and write a generic, zero-allocation iterator version of merge_sorted along with unit tests.\n\n" + make_code_filler(1500)},
                ],
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            }),
            ("long", {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {"role": "system", "content": "You are a concise Rust coding assistant."},
                    {"role": "user", "content": "Analyze the repeated helper modules below, note the duplication pattern, and write a compact refactoring plan with a macro example.\n\n" + make_code_filler(14500)},
                ],
                "max_tokens": 256, "temperature": 0.0, "top_p": 0.95, "seed": 42, "stream": False,
            }),
            ("tool_call", {
                "model": "qwen4-35b-a3b",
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
            }),
            ("pal_1", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL_PROMPT}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False}),
            ("pal_2", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL_PROMPT}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False}),
            ("pal_3", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PAL_PROMPT}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False}),
            ("prose", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": PROSE_PROMPT}], "max_tokens": 160, "temperature": 0.6, "presence_penalty": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "seed": 42, "stream": False}),
        ]:
            r = call_chat(name, payload)
            res["speed"][name] = {k: v for k, v in r.items() if k not in ("content", "reasoning")}
            print(f"SPEED {name}: wall={r['wall_s']}s pp={r['prompt_per_second']} tg={r['predicted_per_second']} acc={r['draft_n_accepted']}/{r['draft_n']} ms/step={r['ms_per_step']}", flush=True)

        # --- B1. CODING ---
        r_lru = call_chat("rust_lru", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "You are an expert Rust systems programmer."},
                {"role": "user", "content": "Implement a std-only Rust arena-backed LruCache<K, V> with new(capacity), get, put, len, capacity, and unit tests in a single rust code block."},
            ],
            "max_tokens": 6144, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "min_p": 0.01, "presence_penalty": 0.0, "seed": 42, "stream": False,
        }, timeout=420)
        r_lru["grade"] = grade_rust_lru(r_lru["content"])
        with open(args.coding_json, "w") as f:
            json.dump(r_lru, f, indent=2)
        res["intel"]["rust_lru"] = {k: v for k, v in r_lru.items() if k not in ("content", "reasoning")}
        print(f"INTEL rust_lru: pass={r_lru['grade']['pass']} errs={r_lru['grade']['rustc_errors']} tg={r_lru['predicted_per_second']} wall={r_lru['wall_s']}s rep={r_lru['max_40ch_repeat']}", flush=True)

        r_py1 = call_chat("py_merge_intervals", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "Write a Python function `merge_intervals(intervals)` that merges all overlapping or touching `[start, end]` intervals and returns a sorted list of merged `[start, end]` lists. Handle empty, unsorted, nested, duplicate, and negative intervals without mutating the input. Output only a single ```python code block."},
            ],
            "max_tokens": 2048, "temperature": 0.0, "seed": 42, "stream": False,
        })
        r_py1["grade"] = grade_py_merge_intervals(r_py1["content"])
        res["intel"]["py_merge_intervals"] = {k: v for k, v in r_py1.items() if k not in ("content", "reasoning")}
        print(f"INTEL py_merge_intervals: pass={r_py1['grade']['pass']} wall={r_py1['wall_s']}s rep={r_py1['max_40ch_repeat']}", flush=True)

        r_py2 = call_chat("py_bugfix", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "Fix all bugs in these two Python functions and output only a single ```python code block:\n```python\ndef append_score(score, scores=[]):\n    scores.append(score)\n    return scores\n\ndef max_window_sum(nums, k):\n    if k <= 0 or k > len(nums):\n        return 0\n    best = 0\n    for i in range(len(nums) - k):\n        s = sum(nums[i:i+k])\n        if s > best:\n            best = s\n    return best\n```"},
            ],
            "max_tokens": 2048, "temperature": 0.0, "seed": 42, "stream": False,
        })
        r_py2["grade"] = grade_py_bugfix(r_py2["content"])
        res["intel"]["py_bugfix"] = {k: v for k, v in r_py2.items() if k not in ("content", "reasoning")}
        print(f"INTEL py_bugfix: pass={r_py2['grade']['pass']} wall={r_py2['wall_s']}s rep={r_py2['max_40ch_repeat']}", flush=True)

        r_rb = call_chat("rust_borrow_fix", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "Fix the borrow-checker and lifetime errors in these two Rust functions (keep their exact signatures) and output only a single ```rust code block:\n```rust\npub fn push_and_return_first(v: &mut Vec<i32>, x: i32) -> i32 {\n    let first = &v[0];\n    v.push(x);\n    *first\n}\n\npub fn longest_owned(a: &str, b: &str) -> String {\n    let r: &str = if a.len() >= b.len() { a } else { b };\n    r\n}\n```"},
            ],
            "max_tokens": 2048, "temperature": 0.0, "seed": 42, "stream": False,
        })
        r_rb["grade"] = grade_rust_borrow(r_rb["content"])
        res["intel"]["rust_borrow_fix"] = {k: v for k, v in r_rb.items() if k not in ("content", "reasoning")}
        print(f"INTEL rust_borrow_fix: pass={r_rb['grade']['pass']} wall={r_rb['wall_s']}s rep={r_rb['max_40ch_repeat']}", flush=True)

        # --- B2. MATH & LOGIC ---
        math_tasks = [
            ("math_mod", "Compute 7^100 mod 13. End your answer with \\boxed{N} where N is the integer remainder.", lambda t: extract_boxed_or_last(t) == "9"),
            ("math_bayes", "A disease has prevalence 1%. A test has 95% sensitivity (true positive rate) and 90% specificity (true negative rate). If a person tests positive, what is the probability they actually have the disease as a reduced fraction a/b? End with \\boxed{a/b}.", lambda t: extract_boxed_or_last(t).replace(" ", "") in ("19/217", "95/1085")),
            ("logic_sched", "Four people (Alice, Bob, Carol, Dave) each present exactly once on Mon, Tue, Wed, or Thu. Rules: (1) Carol presents on Tue. (2) Dave presents either the day right before or right after Carol, and NOT on Mon. (3) Alice presents earlier than Bob. Who presents on each day? End with JSON {\"Mon\":...,\"Tue\":...,\"Wed\":...,\"Thu\":...}.", lambda t: (extract_json_obj(t)[0] == {"Mon": "Alice", "Tue": "Carol", "Wed": "Dave", "Thu": "Bob"})),
            ("math_rate", "A car drives 120 km from A to B at 40 km/h and returns 120 km from B to A at 60 km/h. What is the average speed in km/h for the entire round trip? End with \\boxed{N}.", lambda t: extract_boxed_or_last(t) in ("48", "48.0")),
        ]
        for mname, mprompt, grader in math_tasks:
            rm = call_chat(mname, {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": mprompt}],
                "max_tokens": 2048, "temperature": 0.0, "seed": 42, "stream": False,
            })
            ok = False
            try:
                ok = bool(grader(rm["content"]))
            except Exception:
                ok = False
            rm["grade"] = {"pass": ok, "extracted": extract_boxed_or_last(rm["content"])[:80]}
            res["intel"][mname] = {k: v for k, v in rm.items() if k not in ("content", "reasoning")}
            print(f"INTEL {mname}: pass={ok} ext={rm['grade']['extracted']!r} wall={rm['wall_s']}s", flush=True)

        # --- B3. INSTRUCTION FOLLOWING & STRICT JSON ---
        r_json = call_chat("if_json_schema", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Output ONLY valid JSON (no markdown fences, no extra prose) matching this exact schema: {\"service\": \"payments\", \"retries\": <int between 1 and 5>, \"endpoints\": [{\"path\": \"/charge\", \"method\": \"POST\"}, {\"path\": \"/refund\", \"method\": \"POST\"}], \"mode\": <one of \"canary\" or \"stable\">}."}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42, "stream": False,
        })
        obj, exact = extract_json_obj(r_json["content"])
        j_ok = (
            exact
            and isinstance(obj, dict)
            and set(obj.keys()) == {"service", "retries", "endpoints", "mode"}
            and obj["service"] == "payments"
            and isinstance(obj["retries"], int) and not isinstance(obj["retries"], bool) and 1 <= obj["retries"] <= 5
            and obj["mode"] in ("canary", "stable")
            and isinstance(obj["endpoints"], list) and len(obj["endpoints"]) == 2
            and obj["endpoints"][0] == {"path": "/charge", "method": "POST"}
            and obj["endpoints"][1] == {"path": "/refund", "method": "POST"}
        )
        r_json["grade"] = {"pass": j_ok, "exact_json": exact}
        res["intel"]["if_json_schema"] = {k: v for k, v in r_json.items() if k not in ("content", "reasoning")}
        print(f"INTEL if_json_schema: pass={j_ok} exact={exact}", flush=True)

        r_neg = call_chat("if_neg_constraint", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Summarize why automated unit tests help software teams in EXACTLY 3 bullet points starting with '- '. Each bullet must be 8 to 14 words. Do NOT use the words: 'fast', 'bug', 'bugs', 'error', 'errors', 'quality'. Output only the 3 bullets."}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42, "stream": False,
        })
        lines = [l.strip() for l in r_neg["content"].strip().splitlines() if l.strip()]
        bad_words = {"fast", "bug", "bugs", "error", "errors", "quality"}
        neg_ok = len(lines) == 3 and all(l.startswith("- ") for l in lines)
        wc = []
        found_bad = []
        if neg_ok:
            for l in lines:
                words = re.findall(r"[A-Za-z0-9'-]+", l[2:])
                wc.append(len(words))
                if not (8 <= len(words) <= 14):
                    neg_ok = False
                for w in words:
                    if w.lower().strip("'-") in bad_words:
                        found_bad.append(w.lower())
                        neg_ok = False
        r_neg["grade"] = {"pass": neg_ok, "n_lines": len(lines), "word_counts": wc, "forbidden_found": found_bad}
        res["intel"]["if_neg_constraint"] = {k: v for k, v in r_neg.items() if k not in ("content", "reasoning")}
        print(f"INTEL if_neg_constraint: pass={neg_ok} wc={wc} bad={found_bad}", flush=True)

        # --- B4. TOOL CALLING ---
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
        res["intel"]["tool_select_nested"] = {k: v for k, v in r_t1.items() if k not in ("content", "reasoning")}
        print(f"INTEL tool_select_nested: pass={t1_ok}", flush=True)

        r_t2 = call_chat("tool_abstention", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
            "tools": tools_def, "tool_choice": "auto", "max_tokens": 128, "temperature": 0.0, "seed": 42, "stream": False,
        })
        t2_ok = (not r_t2.get("tool_calls")) and ("tokyo" in r_t2["content"].lower())
        r_t2["grade"] = {"pass": t2_ok}
        res["intel"]["tool_abstention"] = {k: v for k, v in r_t2.items() if k not in ("content", "reasoning")}
        print(f"INTEL tool_abstention: pass={t2_ok}", flush=True)

        # --- B5. ~20K-TOKEN NIAH ---
        chunk = make_code_filler(9000)
        n1 = "\n// AUDIT_NOTE: Service alpha_gate was renamed to cobalt_relay_47.\n"
        n2 = "\n// AUDIT_NOTE: Backup retention token is BRK-9421-SIGMA.\n"
        n3 = "\n// AUDIT_NOTE: Failover region port was changed to 18443.\n"
        hay = chunk + n1 + make_code_filler(21000) + n2 + make_code_filler(21000) + n3 + chunk
        r_niah = call_chat("niah_20k", {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "Read the code log below and answer with the three exact AUDIT_NOTE values: (1) new name of alpha_gate, (2) backup retention token, (3) failover region port.\n\n" + hay},
            ],
            "max_tokens": 512, "temperature": 0.0, "seed": 42, "stream": False,
        }, timeout=360)
        c_low = r_niah["content"]
        hits = [
            "cobalt_relay_47" in c_low,
            "BRK-9421-SIGMA" in c_low,
            "18443" in c_low,
        ]
        r_niah["grade"] = {"pass": all(hits), "hits": sum(hits), "detail": hits}
        res["intel"]["niah_20k"] = {k: v for k, v in r_niah.items() if k not in ("content", "reasoning")}
        print(f"INTEL niah_20k: pass={all(hits)} hits={sum(hits)}/3 pp={r_niah['prompt_per_second']} prompt_n={r_niah['prompt_n']} wall={r_niah['wall_s']}s", flush=True)

        # --- B6. CLAUDE CODE REAL EDIT TEST (against live server on :8080) ---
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
            res["intel"]["claude_code_edit"] = {
                "pass": cc_ok, "rc": cp.returncode, "wall_s": round(time.monotonic() - t_cc, 2),
                "after": repr(after), "stdout_tail": cp.stdout[-300:],
            }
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
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        poller.stop()
        log_f.close()
        try:
            txt = open(log_path, errors="replace").read()
            res["cache_lines"] = [l for l in txt.splitlines() if "llama_moe_cache:" in l or "direct I/O:" in l][-8:]
            res["backend_sampling_lines"] = [l for l in txt.splitlines() if "backend_sampling" in l][-4:]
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
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print("MEM:", json.dumps(res["mem"]), flush=True)
        for l in res.get("backend_sampling_lines", []):
            print("BS:", l, flush=True)
        for l in res.get("cache_lines", []):
            print("CACHE:", l, flush=True)


if __name__ == "__main__":
    main()
