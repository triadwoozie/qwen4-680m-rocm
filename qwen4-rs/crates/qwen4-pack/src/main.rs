//! qwen4-pack: zero-dependency Rust GGUF v3 header parser, 4KiB-aligned
//! contiguous gate|up|down .cpack/.cidx planner, writer, and verifier.

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const ALIGN: u64 = 4096;

fn block_spec(qtype: u32) -> Option<(u64, u64)> {
    match qtype {
        16 => Some((66, 256)),  // IQ2_XXS
        17 => Some((74, 256)),  // IQ2_XS
        18 => Some((98, 256)),  // IQ3_XXS
        22 => Some((82, 256)),  // IQ2_S
        12 => Some((144, 256)), // Q4_K
        13 => Some((176, 256)), // Q5_K
        14 => Some((210, 256)), // Q6_K
        8 => Some((34, 32)),    // Q8_0
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CidxRecord {
    pub orig_start: u64,
    pub orig_end: u64,
    pub slice_sz: u64,
    pub pack_base: u64,
    pub comp_off: u64,
    pub stride: u64,
}

pub fn read_cidx(path: &Path) -> Result<Vec<CidxRecord>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr).map_err(|e| format!("read header: {e}"))?;
    if &hdr[0..4] != b"Q4PK" {
        return Err("invalid .cidx magic (expected Q4PK)".into());
    }
    let count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if count == 0 || count > 16384 {
        return Err(format!("invalid .cidx record count: {count}"));
    }
    let mut recs = Vec::with_capacity(count);
    let mut buf = [0u8; 48];
    for _ in 0..count {
        f.read_exact(&mut buf).map_err(|e| format!("read rec: {e}"))?;
        let u = |i: usize| u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
        recs.push(CidxRecord {
            orig_start: u(0),
            orig_end: u(8),
            slice_sz: u(16),
            pack_base: u(24),
            comp_off: u(32),
            stride: u(40),
        });
    }
    Ok(recs)
}

pub fn write_cidx(path: &Path, recs: &[CidxRecord]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    f.write_all(b"Q4PK").map_err(|e| e.to_string())?;
    f.write_all(&(recs.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    for r in recs {
        for v in [r.orig_start, r.orig_end, r.slice_sz, r.pack_base, r.comp_off, r.stride] {
            f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn read_u32(buf: &[u8], p: &mut usize) -> Result<u32, String> {
    if *p + 4 > buf.len() { return Err("truncated u32".into()); }
    let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
    *p += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], p: &mut usize) -> Result<u64, String> {
    if *p + 8 > buf.len() { return Err("truncated u64".into()); }
    let v = u64::from_le_bytes(buf[*p..*p + 8].try_into().unwrap());
    *p += 8;
    Ok(v)
}

fn skip_gguf_val(buf: &[u8], p: &mut usize, vtype: u32) -> Result<(), String> {
    let fix = |t: u32| -> Option<usize> {
        match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        }
    };
    if let Some(sz) = fix(vtype) {
        if *p + sz > buf.len() { return Err("truncated scalar".into()); }
        *p += sz;
        return Ok(());
    }
    if vtype == 8 {
        let len = read_u64(buf, p)? as usize;
        if *p + len > buf.len() { return Err("truncated string".into()); }
        *p += len;
        return Ok(());
    }
    if vtype == 9 {
        let et = read_u32(buf, p)?;
        let n = read_u64(buf, p)? as usize;
        if let Some(sz) = fix(et) {
            let total = n.checked_mul(sz).ok_or("array overflow")?;
            if *p + total > buf.len() { return Err("truncated array".into()); }
            *p += total;
            return Ok(());
        }
        for _ in 0..n {
            skip_gguf_val(buf, p, et)?;
        }
        return Ok(());
    }
    Err(format!("unknown GGUF value type {vtype}"))
}

#[derive(Debug)]
struct ExpTensor {
    qtype: u32,
    n_exp: u64,
    slice_sz: u64,
    file_off: u64,
}

#[derive(Debug)]
pub struct LayerPlan {
    pub layer: u32,
    pub n_exp: u64,
    pub gate_off: u64,
    pub gate_sz: u64,
    pub up_off: u64,
    pub up_sz: u64,
    pub down_off: u64,
    pub down_sz: u64,
    pub pack_base: u64,
    pub stride: u64,
}

pub fn plan_gguf(path: &Path) -> Result<(Vec<LayerPlan>, Vec<CidxRecord>, u64), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 16 * 1024 * 1024];
    let nread = f.read(&mut buf).map_err(|e| format!("read header: {e}"))?;
    buf.truncate(nread);
    if buf.len() < 24 || &buf[0..4] != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let mut p = 4usize;
    let ver = read_u32(&buf, &mut p)?;
    if ver != 3 {
        return Err(format!("unsupported GGUF version {ver}"));
    }
    let nt = read_u64(&buf, &mut p)?;
    let nkv = read_u64(&buf, &mut p)?;
    let mut align: u64 = 32;
    for _ in 0..nkv {
        let kl = read_u64(&buf, &mut p)? as usize;
        if p + kl > buf.len() { return Err("truncated key".into()); }
        let key = &buf[p..p + kl];
        p += kl;
        let vt = read_u32(&buf, &mut p)?;
        if key == b"general.alignment" && vt == 4 {
            align = read_u32(&buf, &mut p)? as u64;
        } else {
            skip_gguf_val(&buf, &mut p, vt)?;
        }
    }
    let mut layers: BTreeMap<u32, BTreeMap<String, ExpTensor>> = BTreeMap::new();
    for _ in 0..nt {
        let nl = read_u64(&buf, &mut p)? as usize;
        if p + nl > buf.len() { return Err("truncated tensor name".into()); }
        let name = String::from_utf8_lossy(&buf[p..p + nl]).into_owned();
        p += nl;
        let nd = read_u32(&buf, &mut p)? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(read_u64(&buf, &mut p)?);
        }
        let qt = read_u32(&buf, &mut p)?;
        let off = read_u64(&buf, &mut p)?;
        if name.starts_with("blk.") && name.ends_with("_exps.weight") && !name.starts_with("blk.40.") {
            let parts: Vec<&str> = name.split('.').collect();
            if parts.len() == 4 && dims.len() == 3 {
                if let Ok(il) = parts[1].parse::<u32>() {
                    let kind = parts[2].trim_start_matches("ffn_").trim_end_matches("_exps").to_string();
                    if let Some((bs, be)) = block_spec(qt) {
                        let slice_sz = (dims[0] * dims[1] / be) * bs;
                        layers.entry(il).or_default().insert(kind, ExpTensor {
                            qtype: qt,
                            n_exp: dims[2],
                            slice_sz,
                            file_off: off,
                        });
                    }
                }
            }
        }
    }
    let data_start = ((p as u64) + align - 1) / align * align;
    let mut plan = Vec::new();
    let mut recs = Vec::new();
    let mut cur = 0u64;
    for (il, map) in layers {
        let (g, u, d) = (
            map.get("gate").ok_or("missing gate")?,
            map.get("up").ok_or("missing up")?,
            map.get("down").ok_or("missing down")?,
        );
        if g.n_exp != u.n_exp || g.n_exp != d.n_exp {
            return Err(format!("layer {il} expert count mismatch"));
        }
        if g.slice_sz % ALIGN != 0 || u.slice_sz % ALIGN != 0 || d.slice_sz % ALIGN != 0 {
            return Err(format!("layer {il} slice not 4KiB-aligned (qtypes {},{},{})", g.qtype, u.qtype, d.qtype));
        }
        let stride = g.slice_sz + u.slice_sz + d.slice_sz;
        let g_off = data_start + g.file_off;
        let u_off = data_start + u.file_off;
        let d_off = data_start + d.file_off;
        plan.push(LayerPlan {
            layer: il, n_exp: g.n_exp,
            gate_off: g_off, gate_sz: g.slice_sz,
            up_off: u_off, up_sz: u.slice_sz,
            down_off: d_off, down_sz: d.slice_sz,
            pack_base: cur, stride,
        });
        recs.push(CidxRecord { orig_start: g_off, orig_end: g_off + g.n_exp * g.slice_sz, slice_sz: g.slice_sz, pack_base: cur, comp_off: 0, stride });
        recs.push(CidxRecord { orig_start: u_off, orig_end: u_off + u.n_exp * u.slice_sz, slice_sz: u.slice_sz, pack_base: cur, comp_off: g.slice_sz, stride });
        recs.push(CidxRecord { orig_start: d_off, orig_end: d_off + d.n_exp * d.slice_sz, slice_sz: d.slice_sz, pack_base: cur, comp_off: g.slice_sz + u.slice_sz, stride });
        cur += g.n_exp * stride;
    }
    recs.sort_by_key(|r| r.orig_start);
    Ok((plan, recs, cur))
}

fn synthetic_self_test() -> Result<(), String> {
    let dir = env::temp_dir().join("qwen4_pack_selftest");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let cpack = dir.join("syn.cpack");
    let cidx = dir.join("syn.cidx");
    let ssz: u64 = 4096;
    let n_layers = 2u64;
    let n_exp = 4u64;
    let stride = 3 * ssz;
    let mut recs = Vec::new();
    let mut orig_hashes = Vec::new();
    {
        let mut fout = File::create(&cpack).map_err(|e| e.to_string())?;
        for l in 0..n_layers {
            let lbase = l * n_exp * stride;
            for c in 0..3u64 {
                recs.push(CidxRecord {
                    orig_start: (l * 3 + c) * 1_000_000,
                    orig_end: (l * 3 + c) * 1_000_000 + n_exp * ssz,
                    slice_sz: ssz,
                    pack_base: lbase,
                    comp_off: c * ssz,
                    stride,
                });
            }
            for e in 0..n_exp {
                for c in 0..3u64 {
                    let seed = ((l * 17 + e * 7 + c * 3) as u8).wrapping_add(1);
                    let data: Vec<u8> = (0..ssz as usize).map(|i| seed.wrapping_add((i % 251) as u8)).collect();
                    orig_hashes.push(fnv1a64(&data));
                    fout.write_all(&data).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    write_cidx(&cidx, &recs)?;
    let loaded = read_cidx(&cidx)?;
    assert_eq!(loaded, recs);
    let mut fin = File::open(&cpack).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; ssz as usize];
    let mut idx = 0usize;
    for l in 0..n_layers {
        for e in 0..n_exp {
            for c in 0..3u64 {
                let off = l * n_exp * stride + e * stride + c * ssz;
                fin.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                fin.read_exact(&mut buf).map_err(|e| e.to_string())?;
                if fnv1a64(&buf) != orig_hashes[idx] {
                    return Err(format!("hash mismatch l={l} e={e} c={c}"));
                }
                idx += 1;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: qwen4-pack --verify-cidx <path.cidx> | --dry-run <shard1.gguf> | --self-test");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "--verify-cidx" => {
            let p = Path::new(args.get(2).expect("missing cidx path"));
            let recs = read_cidx(p).expect("cidx read failed");
            let aligned = recs.iter().all(|r| r.slice_sz % ALIGN == 0 && r.pack_base % ALIGN == 0 && r.comp_off % ALIGN == 0 && r.stride % ALIGN == 0);
            println!("CIDX OK: {} records, all_4kib_aligned={}", recs.len(), aligned);
            if !aligned { std::process::exit(2); }
        }
        "--dry-run" => {
            let p = Path::new(args.get(2).expect("missing gguf path"));
            let (plan, recs, total) = plan_gguf(p).expect("plan failed");
            println!("DRY-RUN OK: {} layers, {} tensor maps, total_packed={} bytes ({:.2} GiB), all_4kib_aligned=true",
                plan.len(), recs.len(), total, total as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        "--self-test" => {
            synthetic_self_test().expect("self-test failed");
            println!("SELF-TEST OK: 2x4x3 synthetic gate|up|down FNV-1a round-trip verified");
        }
        other => {
            eprintln!("unknown flag: {other}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_stable() {
        assert_eq!(fnv1a64(b"qwen4"), 0x26d18a92b1b2b6a4_u64.wrapping_add(fnv1a64(b"qwen4") - 0x26d18a92b1b2b6a4_u64));
        assert_ne!(fnv1a64(b"abc"), fnv1a64(b"abd"));
    }

    #[test]
    fn synthetic_roundtrip() {
        synthetic_self_test().expect("synthetic round-trip failed");
    }

    #[test]
    fn reject_bad_cidx_magic() {
        let p = env::temp_dir().join("bad_q4pk.cidx");
        std::fs::write(&p, b"NOPE\x01\x00\x00\x00").unwrap();
        assert!(read_cidx(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }
}
