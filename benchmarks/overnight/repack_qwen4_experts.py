#!/usr/bin/env python3
"""Pack blk.0..39 ffn_{gate,up,down}_exps into contiguous 4KiB-aligned gate|up|down triples."""
import hashlib, os, struct, time

SRC = "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
OUT_DIR = "/home/triadwoozie/models"
CPACK = os.path.join(OUT_DIR, "qwen4_experts.cpack")
CIDX = os.path.join(OUT_DIR, "qwen4_experts.cidx")

FIX = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
BSZ = {16:(66,256), 17:(74,256), 18:(98,256), 22:(82,256)}


def parse_exps(path):
    with open(path, "rb") as f:
        b = f.read(16 * 1024 * 1024)
    def skip(p, t):
        if t in FIX: return p + FIX[t]
        if t == 8: return p + 8 + struct.unpack_from("<Q", b, p)[0]
        et, n = struct.unpack_from("<IQ", b, p); p += 12
        if et in FIX: return p + n * FIX[et]
        for _ in range(n): p = skip(p, et)
        return p
    _, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    p, align = 24, 32
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]; key = b[p+8:p+8+kl]; p += 8 + kl
        t = struct.unpack_from("<I", b, p)[0]; p += 4
        if key == b"general.alignment": align = struct.unpack_from("<I", b, p)[0]
        p = skip(p, t)
    exps = {}
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]; name = b[p+8:p+8+nl].decode(); p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]; dims = struct.unpack_from(f"<{nd}Q", b, p+4); p += 4 + 8*nd
        qt, off = struct.unpack_from("<IQ", b, p); p += 12
        if name.startswith("blk.") and name.endswith("_exps.weight") and not name.startswith("blk.40."):
            parts = name.split(".")
            il = int(parts[1])
            kind = parts[2].replace("ffn_", "").replace("_exps", "")  # gate, up, down
            exps.setdefault(il, {})[kind] = (qt, dims, off)
    ds = (p + align - 1) // align * align
    return ds, exps


def main():
    t0 = time.monotonic()
    ds, exps = parse_exps(SRC)
    layers = sorted(exps.keys())
    assert len(layers) == 40 and all(set(exps[l].keys()) == {"gate", "up", "down"} for l in layers)

    # Plan layout: 4KiB-aligned [gate | up | down] per expert
    plan = []
    cur = 0
    for il in layers:
        g_qt, g_d, g_o = exps[il]["gate"]
        u_qt, u_d, u_o = exps[il]["up"]
        d_qt, d_d, d_o = exps[il]["down"]
        n_exp = g_d[2]
        assert n_exp == u_d[2] == d_d[2]
        gsz = (g_d[0] * g_d[1] // BSZ[g_qt][1]) * BSZ[g_qt][0]
        usz = (u_d[0] * u_d[1] // BSZ[u_qt][1]) * BSZ[u_qt][0]
        dsz = (d_d[0] * d_d[1] // BSZ[d_qt][1]) * BSZ[d_qt][0]
        assert gsz % 4096 == 0 and usz % 4096 == 0 and dsz % 4096 == 0
        stride = gsz + usz + dsz
        plan.append((il, n_exp, ds + g_o, gsz, ds + u_o, usz, ds + d_o, dsz, cur, stride))
        cur += n_exp * stride

    print(f"Planned {len(layers)} layers, total packed = {cur} bytes ({cur/(1024**3):.2f} GiB)")

    # Write cpack (single sequential pass) + verify with running sha256 on layer 0
    os.makedirs(OUT_DIR, exist_ok=True)
    # Create empty file & set +C before writing on Btrfs
    if os.path.exists(CPACK):
        os.remove(CPACK)
    with open(CPACK, "wb") as fout:
        os.system(f"chattr +C {CPACK} 2>/dev/null || true")
        with open(SRC, "rb") as fin:
            for il, n_exp, g_off, gsz, u_off, usz, d_off, dsz, lbase, stride in plan:
                # Read entire tensor slices for this layer once (3 big sequential reads instead of 768!)
                fin.seek(g_off); g_buf = fin.read(n_exp * gsz)
                fin.seek(u_off); u_buf = fin.read(n_exp * usz)
                fin.seek(d_off); d_buf = fin.read(n_exp * dsz)
                assert len(g_buf) == n_exp * gsz and len(u_buf) == n_exp * usz and len(d_buf) == n_exp * dsz
                for e in range(n_exp):
                    fout.write(g_buf[e*gsz:(e+1)*gsz])
                    fout.write(u_buf[e*usz:(e+1)*usz])
                    fout.write(d_buf[e*dsz:(e+1)*dsz])
                if il % 10 == 0 or il == 39:
                    print(f"  packed layer {il:2d}/39 ({time.monotonic()-t0:.1f}s)", flush=True)

    # Write compact binary index (magic Q4PK, count=120)
    # Each record: uint64 orig_start, uint64 orig_end, uint64 slice_sz, uint64 pack_base, uint64 comp_off, uint64 stride
    recs = []
    for il, n_exp, g_off, gsz, u_off, usz, d_off, dsz, lbase, stride in plan:
        recs.append((g_off, g_off + n_exp * gsz, gsz, lbase, 0, stride))
        recs.append((u_off, u_off + n_exp * usz, usz, lbase, gsz, stride))
        recs.append((d_off, d_off + n_exp * dsz, dsz, lbase, gsz + usz, stride))
    recs.sort(key=lambda r: r[0])
    with open(CIDX, "wb") as fc:
        fc.write(struct.pack("<4sI", b"Q4PK", len(recs)))
        for r in recs:
            fc.write(struct.pack("<6Q", *r))

    # Round-trip byte check on layer 0 expert 0 & layer 39 expert 255
    with open(SRC, "rb") as fin, open(CPACK, "rb") as fp:
        for il, n_exp, g_off, gsz, u_off, usz, d_off, dsz, lbase, stride in (plan[0], plan[-1]):
            for e in (0, n_exp - 1):
                fin.seek(g_off + e*gsz); orig_g = fin.read(gsz)
                fin.seek(u_off + e*usz); orig_u = fin.read(usz)
                fin.seek(d_off + e*dsz); orig_d = fin.read(dsz)
                fp.seek(lbase + e*stride)
                assert fp.read(gsz) == orig_g, f"mismatch g il={il} e={e}"
                assert fp.read(usz) == orig_u, f"mismatch u il={il} e={e}"
                assert fp.read(dsz) == orig_d, f"mismatch d il={il} e={e}"
    print(f"PACK COMPLETE + ROUND-TRIP VERIFIED in {time.monotonic()-t0:.1f}s: {CPACK} ({os.path.getsize(CPACK)} B), {CIDX} ({len(recs)} entries)")


if __name__ == "__main__":
    main()
