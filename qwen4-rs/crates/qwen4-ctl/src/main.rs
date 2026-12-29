//! qwen4-ctl: lightweight native supervisor/launcher CLI for llama-server.

use std::env;
use std::fs;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchConfig {
    pub mode: String,
    pub model: String,
    pub bin: String,
    pub pack_prefix: String,
    pub slot_dir: String,
    pub pp: String,
    pub cache_mib: u32,
    pub ctx: u32,
    pub kv_type: Option<String>,
    pub batch: u32,
    pub cache_ram_mib: u32,
}

impl LaunchConfig {
    pub fn from_mode(mode: &str, pp: &str) -> Result<Self, String> {
        let (ctx, kv_type, batch) = match mode {
            "8k" => (8192, None, 2048),
            "32k" => (32768, None, 2048),
            "64k" | "default" => (65536, Some("q8_0".to_string()), 2048),
            "lowram" => (65536, Some("q8_0".to_string()), 1024),
            "128k-q4" => (131072, Some("q4_0".to_string()), 2048),
            _ => return Err(format!("unknown mode: {mode} (expected 64k|lowram|32k|128k-q4|8k)")),
        };
        Ok(Self {
            mode: mode.to_string(),
            model: "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf".into(),
            bin: "/home/triadwoozie/Documents/LLM/llama.cpp/build-rocm/bin/llama-server".into(),
            pack_prefix: "/home/triadwoozie/models/qwen4_experts".into(),
            slot_dir: "/models/qwen4/slots".into(),
            pp: pp.to_string(),
            cache_mib: 3584,
            ctx,
            kv_type,
            batch,
            cache_ram_mib: 1024,
        })
    }

    pub fn build_args(&self) -> Vec<String> {
        let mut a = vec![
            "-m".into(), self.model.clone(),
            "-ngl".into(), "99".into(),
            "-ot".into(), r"blk\.40\.ffn_.*_exps=ROCm0".into(),
            "-cmoe".into(), "--no-repack".into(), "--load-mode".into(), "mmap".into(),
            "--lazy-mode".into(), "on".into(), "-ot".into(), "per_layer_token_embd=CPU".into(),
            "--moe-cache-mib".into(), self.cache_mib.to_string(),
            "--moe-cache-cpu-share".into(), "0".into(),
            "--parallel".into(), "1".into(),
            "-c".into(), self.ctx.to_string(),
        ];
        if let Some(kv) = &self.kv_type {
            a.extend(["-ctk".into(), kv.clone(), "-ctv".into(), kv.clone()]);
        }
        a.extend([
            "-b".into(), self.batch.to_string(),
            "-ub".into(), self.batch.to_string(),
            "--cache-ram".into(), self.cache_ram_mib.to_string(),
            "--slot-save-path".into(), self.slot_dir.clone(),
            "-fa".into(), "on".into(), "--fit".into(), "off".into(),
            "--spec-type".into(), "draft-mtp".into(), "--spec-draft-n-max".into(), "2".into(),
            "--host".into(), "127.0.0.1".into(), "--port".into(), "8080".into(),
            "--jinja".into(), "--alias".into(), "qwen4-35b-a3b".into(),
            "--temp".into(), "0.6".into(), "--top-p".into(), "0.95".into(),
            "--top-k".into(), "20".into(), "--min-p".into(), "0.01".into(),
            "--presence-penalty".into(), self.pp.clone(),
        ]);
        a
    }
}

pub fn check_safety(temp1_c: f64, temp2_c: f64, mem_avail_mib: f64, swap_delta_mib: f64) -> Option<String> {
    if temp1_c >= 75.0 { return Some(format!("temp1 {temp1_c:.1}C >= 75C")); }
    if temp2_c >= 88.0 { return Some(format!("temp2 {temp2_c:.1}C >= 88C")); }
    if mem_avail_mib > 0.0 && mem_avail_mib < 1500.0 {
        return Some(format!("MemAvailable {mem_avail_mib:.1} MiB < 1500 MiB"));
    }
    if swap_delta_mib > 128.0 && mem_avail_mib > 0.0 && mem_avail_mib < 2000.0 {
        return Some(format!("SwapUsed +{swap_delta_mib:.1} MiB AND MemAvailable {mem_avail_mib:.1} < 2000 MiB"));
    }
    if swap_delta_mib > 256.0 {
        return Some(format!("SwapUsed +{swap_delta_mib:.1} MiB > 256 MiB"));
    }
    None
}

fn read_int_file(path: &str) -> i64 {
    fs::read_to_string(path).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(-1)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("64k");
    if mode == "--help" || mode == "-h" {
        println!("Usage: qwen4-ctl [64k|lowram|32k|128k-q4|8k|status] [--print-cmd] [--pp VAL]");
        return;
    }
    if mode == "status" {
        let v = read_int_file("/sys/class/drm/card1/device/mem_info_vram_used") as f64 / 1048576.0;
        let g = read_int_file("/sys/class/drm/card1/device/mem_info_gtt_used") as f64 / 1048576.0;
        let t1 = read_int_file("/sys/class/hwmon/hwmon3/temp1_input") as f64 / 1000.0;
        let t2 = read_int_file("/sys/class/hwmon/hwmon3/temp2_input") as f64 / 1000.0;
        let avail = fs::read_to_string("/proc/meminfo").ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<f64>().ok()))
            .map(|kb| kb / 1024.0).unwrap_or(-1.0);
        println!("{{\"vram_mib\":{v:.1},\"gtt_mib\":{g:.1},\"total_gpu_mib\":{:.1},\"mem_avail_mib\":{avail:.1},\"nvme_t1_c\":{t1:.1},\"nvme_t2_c\":{t2:.1}}}", v + g);
        return;
    }

    let mut pp = env::var("LLAMA_PP").unwrap_or_else(|_| "0.0".into());
    let mut print_only = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--print-cmd" => print_only = true,
            "--pp" => { if let Some(v) = args.get(i + 1) { pp = v.clone(); i += 1; } }
            other => { eprintln!("unknown arg: {other}"); std::process::exit(1); }
        }
        i += 1;
    }

    let cfg = LaunchConfig::from_mode(mode, &pp).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
    let cmd_args = cfg.build_args();
    if print_only {
        println!("{} {}", cfg.bin, cmd_args.join(" "));
        return;
    }

    let status = Command::new(&cfg.bin)
        .args(&cmd_args)
        .env_remove("GGML_CUDA_ENABLE_UNIFIED_MEMORY")
        .env("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
        .env("GPU_ENABLE_WGP_MODE", "0")
        .env("LLAMA_MOE_CACHE_DIRECT_IO", "1")
        .env("LLAMA_MOE_CACHE_WARMUP", "0")
        .env("LLAMA_MOE_CACHE_IN_GRAPH", "0")
        .env("LLAMA_MOE_CACHE_IO_URING", "1")
        .env("LLAMA_MOE_CACHE_PACK", &cfg.pack_prefix)
        .env("LLAMA_MTP_DRAFT_VOCAB", "65536")
        .stdin(Stdio::null())
        .status()
        .expect("failed to launch llama-server");
    std::process::exit(status.code().unwrap_or(1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_flags() {
        let c64 = LaunchConfig::from_mode("64k", "0.0").unwrap();
        assert_eq!(c64.batch, 2048);
        assert_eq!(c64.ctx, 65536);
        assert_eq!(c64.kv_type.as_deref(), Some("q8_0"));
        let clow = LaunchConfig::from_mode("lowram", "1.5").unwrap();
        assert_eq!(clow.batch, 1024);
        assert_eq!(clow.pp, "1.5");
        assert!(LaunchConfig::from_mode("bogus", "0.0").is_err());
    }

    #[test]
    fn safety_thresholds() {
        assert!(check_safety(50.0, 60.0, 3000.0, 20.0).is_none());
        assert!(check_safety(75.0, 60.0, 3000.0, 0.0).is_some());
        assert!(check_safety(50.0, 88.0, 3000.0, 0.0).is_some());
        assert!(check_safety(50.0, 60.0, 1499.0, 0.0).is_some());
        assert!(check_safety(50.0, 60.0, 1900.0, 130.0).is_some());
        assert!(check_safety(50.0, 60.0, 3000.0, 260.0).is_some());
    }
}
