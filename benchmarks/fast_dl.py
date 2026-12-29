#!/usr/bin/env python3
"""Multi-connection HTTP Range downloader using os.pwrite (zero temp copies)."""

import concurrent.futures
import hashlib
import os
import sys
import threading
import time
import urllib.request


def read_hwmon_temp1():
    try:
        with open("/sys/class/hwmon/hwmon3/temp1_input", "r") as f:
            return int(f.read().strip()) / 1000.0
    except Exception:
        return -1.0


def download_file(url, dest, expected_size, expected_sha256, n_conns=16, chunk_size=16 * 1024 * 1024):
    # Resolve redirect once so all Range threads hit the CDN directly
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        final_url = resp.geturl()
        cl = resp.headers.get("Content-Length")
        if cl and int(cl) != expected_size:
            raise RuntimeError(f"Content-Length {cl} != expected {expected_size}")

    start_off = 0
    if os.path.exists(dest):
        cur = os.path.getsize(dest)
        if cur > expected_size:
            raise RuntimeError(f"Existing file {cur} > expected {expected_size}")
        start_off = cur
        print(f"Resuming {dest} from {start_off / 1048576:.1f} MiB / {expected_size / 1048576:.1f} MiB", flush=True)
    else:
        print(f"Starting {dest} ({expected_size / 1048576:.1f} MiB)", flush=True)

    if start_off < expected_size:
        fd = os.open(dest, os.O_CREAT | os.O_WRONLY, 0o644)
        chunks = []
        off = start_off
        while off < expected_size:
            end = min(off + chunk_size - 1, expected_size - 1)
            chunks.append((off, end))
            off = end + 1

        lock = threading.Lock()
        done_bytes = [0]
        t0 = time.monotonic()
        last_print = [t0]

        def fetch_chunk(pair):
            nonlocal final_url
            s, e = pair
            need = e - s + 1
            for attempt in range(8):
                try:
                    if read_hwmon_temp1() >= 72.0:
                        time.sleep(5)
                    cur_s = s
                    written = 0
                    while written < need:
                        r = urllib.request.Request(
                            final_url,
                            headers={
                                "Range": f"bytes={cur_s}-{e}",
                                "User-Agent": "curl/8.0",
                            },
                        )
                        with urllib.request.urlopen(r, timeout=60) as resp:
                            while True:
                                buf = resp.read(256 * 1024)
                                if not buf:
                                    break
                                os.pwrite(fd, buf, cur_s)
                                cur_s += len(buf)
                                written += len(buf)
                                with lock:
                                    done_bytes[0] += len(buf)
                                    now = time.monotonic()
                                    if now - last_print[0] >= 5.0:
                                        last_print[0] = now
                                        rate = done_bytes[0] / (now - t0) / 1048576.0
                                        pct = (start_off + done_bytes[0]) / expected_size * 100.0
                                        print(f"  {pct:5.1f}%  {(start_off + done_bytes[0])/1048576:7.1f}/{expected_size/1048576:.1f} MiB  {rate:5.1f} MiB/s  temp1={read_hwmon_temp1():.1f}C", flush=True)
                    return written
                except Exception as exc:
                    if attempt == 7:
                        raise
                    # Refresh final_url in case signed CDN URL expired
                    if attempt >= 2:
                        try:
                            hreq = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
                            with urllib.request.urlopen(hreq, timeout=20) as hresp:
                                final_url = hresp.geturl()
                        except Exception:
                            pass
                    time.sleep(1.5 * (attempt + 1))

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_conns) as ex:
                futs = [ex.submit(fetch_chunk, c) for c in chunks]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        finally:
            os.close(fd)

        dt = time.monotonic() - t0
        rate = done_bytes[0] / dt / 1048576.0 if dt > 0 else 0
        print(f"Download finished in {dt:.1f}s ({rate:.1f} MiB/s)", flush=True)

    actual_size = os.path.getsize(dest)
    if actual_size != expected_size:
        raise RuntimeError(f"Size mismatch: {actual_size} != {expected_size}")
    print(f"Verifying SHA256 for {dest}...", flush=True)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    digest = h.hexdigest()
    print(f"SHA256={digest}", flush=True)
    if digest != expected_sha256:
        raise RuntimeError(f"SHA256 mismatch: {digest} != {expected_sha256}")
    print("OK", flush=True)


if __name__ == "__main__":
    download_file(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], n_conns=int(sys.argv[5]) if len(sys.argv) > 5 else 16)
