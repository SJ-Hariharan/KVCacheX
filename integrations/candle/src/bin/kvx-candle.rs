//! `kvx-candle`: run Candle's llama2.c model with its native KV cache or with KVCacheX.
//!
//!   kvx-candle generate --engine kvcachex-prefix --prompt "Once upon a time" --steps 64
//!   kvx-candle bench --workload shared-prefix --concurrency 4 --json out.json
//!
//! Everything runs on the CPU (Candle CPU backend, f32), one sequence per forward pass.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use candle_core::{Device, Result};
use candle_nn::VarBuilder;
use candle_transformers::models::llama2_c::Config;
use kvcachex::{CacheConfig, KvStorage, StorageFormat};
use kvcachex_candle::weights::load_checkpoint_on;
use kvcachex_candle::{argmax, Engine, KvxEngine, NativeEngine, Tokenizer};
use peak_alloc::PeakAlloc;

#[global_allocator]
static HEAP: PeakAlloc = PeakAlloc;

const ARMS: [&str; 3] = ["candle-native", "kvcachex", "kvcachex-prefix"];

struct Args(Vec<String>);

impl Args {
    fn get(&self, key: &str) -> Option<&str> {
        let flag = format!("--{key}");
        self.0
            .iter()
            .position(|a| *a == flag)
            .and_then(|i| self.0.get(i + 1))
            .map(|s| s.as_str())
    }
    fn str(&self, key: &str, default: &str) -> String {
        self.get(key).unwrap_or(default).to_string()
    }
    fn num(&self, key: &str, default: usize) -> std::result::Result<usize, String> {
        self.get(key).map_or(Ok(default), |v| {
            v.parse().map_err(|_| format!("--{key}: not a number: {v}"))
        })
    }
}

const COMMON: [&str; 7] = [
    "model",
    "tokenizer",
    "device",
    "attention",
    "kv-format",
    "host-tier",
    "flash-prefill",
];
const QUALITY: [&str; 3] = ["gen", "json", "block-size"];
const GENERATE: [&str; 3] = ["engine", "prompt", "steps"];
const BENCH: [&str; 9] = [
    "kv-blocks",
    "workload",
    "requests",
    "concurrency",
    "gen",
    "warmup",
    "reps",
    "block-size",
    "json",
];
const GGUF_BENCH: [&str; 6] = ["gen", "block-size", "kv-blocks", "threads", "skip-native", "json"];

/// Rejects unknown `--flags`, a flag without a value and stray words (typos must not silently
/// fall back to defaults). `--help`/`-h` is handled by the caller.
fn validate(argv: &[String], known: &[&str]) -> std::result::Result<(), String> {
    let mut i = 1;
    while i < argv.len() {
        let a = &argv[i];
        let key = a
            .strip_prefix("--")
            .ok_or_else(|| format!("unexpected argument '{a}'"))?;
        if !known.contains(&key) && !COMMON.contains(&key) {
            return Err(format!("unknown option '--{key}'\n{USAGE}"));
        }
        if argv.get(i + 1).is_none_or(|v| v.starts_with("--")) {
            return Err(format!("--{key} needs a value"));
        }
        i += 2;
    }
    Ok(())
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    if argv.iter().any(|a| a == "--help" || a == "-h") || matches!(cmd.as_str(), "help" | "") {
        println!("{USAGE}");
        return;
    }
    let known: &[&str] = match cmd.as_str() {
        "generate" => &GENERATE,
        "bench" => &BENCH,
        "quality" => &QUALITY,
        "gguf-bench" => &GGUF_BENCH,
        _ => &[],
    };
    if let Err(e) = validate(&argv, known) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
    let args = Args(argv);
    let r = match cmd.as_str() {
        "generate" => generate(&args),
        "bench" => bench(&args),
        "quality" => quality(&args),
        "gguf-bench" => gguf_bench(&args),
        other => Err(format!("unknown command '{other}'\n{USAGE}")),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

const USAGE: &str = "usage:
  kvx-candle generate [--engine candle-native|kvcachex|kvcachex-prefix] [--prompt TEXT] [--steps N]
  kvx-candle bench [--workload shared-prefix|unique|revisit] [--requests N] [--concurrency C] [--gen N]
                   [--warmup N] [--reps N] [--block-size N] [--kv-blocks N|min] [--json PATH]
  kvx-candle quality [--gen N] [--block-size N] [--json PATH]
  kvx-candle gguf-bench --model PATH [--device cpu|cuda] [--kv-format f32|f16|bf16|fp8-e4m3|int8|int4|turbo-int4]
                        [--attention paged|gather] [--threads N] [--gen N] [--block-size N] [--kv-blocks N]
                        [--flash-prefill true|false] [--skip-native true|false] [--json PATH]
common: [--model PATH] [--tokenizer PATH] [--device cpu|cuda] [--attention paged|gather]
        [--kv-format f32|f16|bf16|fp8-e4m3|int8|int4|turbo-int4] [--host-tier BLOCKS] [--flash-prefill true|false]
  defaults: models/stories15M.bin, models/tokenizer.bin, cpu, f32, no host tier; cuda needs
  --features cuda. --attention: how KVCacheX's engine reads K/V: in place through the block
  table (paged: the CUDA kernel, or KVCacheX's CPU reference) or gathered into a dense buffer
  for Candle's attention (gather). Default: paged on CUDA, gather on CPU. --kv-format other
  than f32 is CPU only.
  quality: teacher-forced logit error, greedy agreement and perplexity of every KV variant
  against Candle's native cache on fixed TinyStories-style prompts (CPU).";

/// `--attention`: `true` for paged attention, `false` for gather + dense attention. The default
/// is paged on CUDA and gather on the CPU (the CPU default predates the CPU paged path, and the
/// recorded CPU benchmarks used gather).
fn parse_attention(args: &Args) -> std::result::Result<bool, String> {
    let default = if args.str("device", "cpu") == "cuda" {
        "paged"
    } else {
        "gather"
    };
    match args.str("attention", default).as_str() {
        "paged" => Ok(true),
        "gather" => Ok(false),
        other => Err(format!("unknown --attention {other} (paged|gather)")),
    }
}

/// KV storage options shared by every KVCacheX engine a command builds.
#[derive(Debug, Clone)]
struct KvOpts {
    paged: bool,
    format: StorageFormat,
    host_tier: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    flash_prefill: bool,
}

impl KvOpts {
    fn parse(args: &Args) -> std::result::Result<Self, String> {
        let format = args.str("kv-format", "f32");
        let format = StorageFormat::parse(&format).ok_or_else(|| {
            format!("unknown --kv-format {format} (f32|f16|bf16|fp8-e4m3|int8|int4|turbo-int4)")
        })?;
        let flash_prefill = match args.str("flash-prefill", "false").as_str() {
            "true" | "1" | "yes" => true,
            "false" | "0" | "no" => false,
            other => return Err(format!("unknown --flash-prefill {other} (true|false)")),
        };
        Ok(KvOpts {
            paged: parse_attention(args)?,
            format,
            host_tier: args.num("host-tier", 0)?,
            flash_prefill,
        })
    }

    /// Label for reports, e.g. `f32/gather` or `int8/paged/host=64`.
    fn label(&self) -> String {
        let mut l = self.format.to_string();
        l += if self.paged { "/paged" } else { "/gather" };
        if self.host_tier > 0 {
            l += &format!("/host={}", self.host_tier);
        }
        l
    }
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn parse_device(args: &Args) -> std::result::Result<Device, String> {
    match args.str("device", "cpu").as_str() {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::new_cuda(0).map_err(|e| format!("CUDA device 0 is not usable: {e}")),
        #[cfg(not(feature = "cuda"))]
        "cuda" => Err("this binary was built without --features cuda".into()),
        other => Err(format!("unknown device {other}")),
    }
}

/// Device description for the JSON record.
fn device_json(dev: &Device) -> String {
    match dev {
        Device::Cpu => "{\"kind\": \"cpu\"}".into(),
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (name, (ma, mi)) = kvcachex_candle::cuda::device_name(dev).unwrap_or(("?".into(), (0, 0)));
            let total = kvcachex_candle::cuda::device_memory(dev).map_or(0, |(_, t)| t);
            format!(
                "{{\"kind\": \"cuda\", \"name\": {}, \"compute_capability\": \"{ma}.{mi}\", \"total_mem_bytes\": {total}}}",
                js(&name)
            )
        }
        #[allow(unreachable_patterns)]
        _ => "{\"kind\": \"other\"}".into(),
    }
}

/// Driver-reported device memory in use (CUDA only).
fn device_used(dev: &Device) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if dev.is_cuda() {
        return kvcachex_candle::cuda::device_memory(dev).ok().map(|(u, _)| u);
    }
    let _ = dev;
    None
}

fn load(args: &Args) -> std::result::Result<(Config, VarBuilder<'static>, Tokenizer, PathBuf), String> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let model = args
        .get("model")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("stories15M.bin"));
    let tok = args
        .get("tokenizer")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("tokenizer.bin"));
    if !model.exists() || !tok.exists() {
        return Err(format!(
            "model files not found ({} / {}); run ./scripts/fetch_tiny_models.sh from the repository root",
            model.display(),
            tok.display()
        ));
    }
    let dev = parse_device(args)?;
    let (cfg, vb) = load_checkpoint_on(&model, &dev).map_err(err)?;
    let tokenizer =
        Tokenizer::from_reader(&mut std::fs::File::open(&tok).map_err(err)?, cfg.vocab_size).map_err(err)?;
    Ok((cfg, vb, tokenizer, model))
}

fn make_engine(
    arm: &str,
    vb: &VarBuilder<'static>,
    cfg: &Config,
    blocks: u32,
    bs: u32,
    opts: &KvOpts,
) -> Result<Box<dyn Engine>> {
    Ok(match arm {
        "candle-native" => Box::new(NativeEngine::new(vb.clone(), cfg.clone())?),
        "kvcachex" | "kvcachex-prefix" => {
            let kv = CacheConfig {
                block_size: bs,
                num_blocks: blocks,
                enable_prefix_caching: arm == "kvcachex-prefix",
            };
            kvx_engine(vb, cfg, kv, opts)?
        }
        _ => return Err(candle_core::Error::Msg(format!("unknown engine {arm}"))),
    })
}

fn msg(m: String) -> candle_core::Error {
    candle_core::Error::Msg(m)
}

fn configure<S: KvStorage>(mut e: KvxEngine<S>, opts: &KvOpts) -> Result<KvxEngine<S>> {
    e.set_paged_attention(opts.paged);
    if opts.host_tier > 0 {
        e.cache_mut()
            .enable_host_tier(opts.host_tier)
            .map_err(|x| msg(x.to_string()))?;
    }
    Ok(e)
}

/// A KVCacheX engine on the device of `vb` (host storage on the CPU, device storage on CUDA),
/// passed to `f`. Generic so callers can read engine-specific counters afterwards.
fn with_kvx_engine<R>(
    vb: &VarBuilder<'static>,
    cfg: &Config,
    kv: CacheConfig,
    opts: &KvOpts,
    f: &mut dyn FnMut(&mut dyn KvxDyn) -> Result<R>,
) -> Result<R> {
    #[cfg(feature = "cuda")]
    if vb.device().is_cuda() {
        let mut e = configure(
            KvxEngine::new_cuda_with_format(vb.clone(), cfg.clone(), kv, opts.format)?,
            opts,
        )?;
        if opts.flash_prefill {
            e.set_flash_prefill(true)?;
        }
        return f(&mut e);
    }
    let (vb, cfg) = (vb.clone(), cfg.clone());
    f(&mut configure(
        KvxEngine::with_format(vb, cfg, kv, opts.format)?,
        opts,
    )?)
}

/// A KVCacheX engine behind `dyn`, with the cache-level views the commands report.
trait KvxDyn: Engine {
    fn stats_dyn(&self) -> kvcachex::CacheStats;
    fn check(&self) -> std::result::Result<(), String>;
    fn tier_dyn(&self) -> Option<kvcachex::offload::TierStats>;
    fn storage_bytes_dyn(&self) -> usize;
    fn slots_dyn(&self) -> usize;
}

impl<S: KvStorage> KvxDyn for KvxEngine<S>
where
    kvcachex_candle::KvState<S>: kvcachex_candle::KvTensors,
{
    fn stats_dyn(&self) -> kvcachex::CacheStats {
        self.stats()
    }
    fn check(&self) -> std::result::Result<(), String> {
        self.cache().manager().check_invariants()?;
        if let Some(t) = self.cache().host_tier() {
            t.check_invariants()?;
        }
        Ok(())
    }
    fn tier_dyn(&self) -> Option<kvcachex::offload::TierStats> {
        self.cache().host_tier().map(|t| t.stats())
    }
    fn storage_bytes_dyn(&self) -> usize {
        self.cache().storage().storage_bytes()
    }
    fn slots_dyn(&self) -> usize {
        let l = self.cache().storage().layout();
        l.num_blocks * l.block_size
    }
}

/// A boxed KVCacheX engine (for the timed loops, which only need [`Engine`]).
fn kvx_engine(
    vb: &VarBuilder<'static>,
    cfg: &Config,
    kv: CacheConfig,
    opts: &KvOpts,
) -> Result<Box<dyn Engine>> {
    #[cfg(feature = "cuda")]
    if vb.device().is_cuda() {
        let mut e = configure(
            KvxEngine::new_cuda_with_format(vb.clone(), cfg.clone(), kv, opts.format)?,
            opts,
        )?;
        if opts.flash_prefill {
            e.set_flash_prefill(true)?;
        }
        return Ok(Box::new(e));
    }
    let (vb, cfg) = (vb.clone(), cfg.clone());
    Ok(Box::new(configure(
        KvxEngine::with_format(vb, cfg, kv, opts.format)?,
        opts,
    )?))
}

/// Untimed run that returns the KVCacheX counters (cache metadata; same on every device).
fn counters_run(
    vb: &VarBuilder<'static>,
    cfg: &Config,
    kv: CacheConfig,
    prompts: &[Vec<u32>],
    conc: usize,
    gen: usize,
    opts: &KvOpts,
) -> std::result::Result<(kvcachex::CacheStats, Option<kvcachex::offload::TierStats>), String> {
    with_kvx_engine(vb, cfg, kv, opts, &mut |e| {
        run(e, prompts, conc, gen)?;
        e.check().map_err(msg)?;
        Ok((e.stats_dyn(), e.tier_dyn()))
    })
    .map_err(err)
}

fn generate(args: &Args) -> std::result::Result<(), String> {
    let (cfg, vb, tok, _) = load(args)?;
    let arm = args.str("engine", "kvcachex-prefix");
    let steps = args.num("steps", 64)?;
    let prompt = tok.encode(&args.str("prompt", "Once upon a time"), true);
    if prompt.len() + steps > cfg.seq_len {
        return Err(format!(
            "prompt + steps must be <= {} (the model's context)",
            cfg.seq_len
        ));
    }
    let blocks = (cfg.seq_len as u32).div_ceil(16) + 1;
    let opts = KvOpts::parse(args)?;
    let mut e = make_engine(&arm, &vb, &cfg, blocks, 16, &opts).map_err(err)?;
    let t0 = Instant::now();
    let (mut logits, _) = e.prefill(0, &prompt).map_err(err)?;
    let ttft = t0.elapsed();
    let mut out = prompt.clone();
    for _ in 0..steps {
        let t = argmax(&logits);
        out.push(t);
        logits = e.decode(0, t).map_err(err)?;
    }
    let total = t0.elapsed();
    println!("{}", tok.decode(&out));
    eprintln!(
        "[{arm}] prompt {} tokens, {steps} generated; TTFT {:.2} ms, {:.1} tok/s overall",
        prompt.len(),
        ttft.as_secs_f64() * 1e3,
        steps as f64 / total.as_secs_f64()
    );
    Ok(())
}

// ---------------------------------------------------------------- benchmark

const SYSTEM: &str = "Once upon a time, in a small village near a big forest, there lived a kind old \
    woman named Rose. Every morning she baked warm bread and shared it with the children who \
    lived nearby. The children loved her very much, and they often came to her house to hear \
    her stories. One sunny day, a little child knocked on her door and asked her a question.";
const NAMES: [&str; 8] = ["Tim", "Lily", "Ben", "Mia", "Sam", "Anna", "Max", "Zoe"];
const THINGS: [&str; 8] = [
    "a red ball",
    "a blue bird",
    "a shiny key",
    "a small boat",
    "a big tree",
    "a lost dog",
    "a funny hat",
    "a yellow kite",
];

/// Prompt trace. `shared-prefix`: one long shared opening plus a short request-specific line
/// (like a shared system prompt). `unique`: every prompt starts differently, so a prefix cache
/// can only match by accident. `revisit`: six `unique` prompts repeated round-robin.
fn trace(workload: &str, n: usize, tok: &Tokenizer) -> std::result::Result<Vec<Vec<u32>>, String> {
    (0..n)
        .map(|i| {
            // `revisit`: six distinct `unique` prompts, requested round-robin (returning users /
            // multi-turn reuse after other traffic): reuse is possible only if the cache kept them.
            let (workload, i) = match workload {
                "revisit" => ("unique", i % 6),
                w => (w, i),
            };
            let (name, thing) = (NAMES[i % 8], THINGS[(i / 8 + i) % 8]);
            let text = match workload {
                "shared-prefix" => format!("{SYSTEM} {name} asked about {thing}."),
                "unique" => format!(
                    "{name} had {thing} and went outside to play. {SYSTEM} The question was about {thing}."
                ),
                _ => return Err(format!("unknown workload {workload}")),
            };
            Ok(tok.encode(&text, true))
        })
        .collect()
}

#[derive(Debug, Default)]
struct RunResult {
    wall: Duration,
    ttft: Vec<f64>,
    prefill: Vec<f64>,
    itl: Vec<f64>,
    outputs: Vec<Vec<u32>>,
    computed_prompt_tokens: usize,
    cached_prompt_tokens: usize,
    peak_kv_in_use: usize,
    kv_allocated: usize,
    peak_heap_growth: usize,
    /// CUDA only: the largest **device-wide** used memory (`cuMemGetInfo`: total - free) seen
    /// after any step. Includes the preallocated KV pool, Candle's/cudarc's allocator caches and
    /// other processes on the GPU, so it is context, not a per-arm KV-memory measurement.
    /// (It replaces `peak_device_mem_growth`, which read 0.0 MiB for every arm: the pool and
    /// allocator pools exist before the baseline sample and transient buffers are released by
    /// the time a step's sample is taken.)
    device_used_max: Option<usize>,
}

/// Closed-loop run: all requests arrive at t=0; up to `conc` are in flight; each step decodes
/// one token for every in-flight request, round-robin, one sequence per forward pass.
fn run(e: &mut dyn Engine, prompts: &[Vec<u32>], conc: usize, gen: usize) -> Result<RunResult> {
    struct Live {
        id: usize,
        logits: Vec<f32>,
        out: Vec<u32>,
        last: Instant,
    }
    let mut r = RunResult {
        outputs: vec![Vec::new(); prompts.len()],
        ..RunResult::default()
    };
    let base = HEAP.current_usage();
    let dev_base = device_used(e.device());
    let mut dev_peak = dev_base;
    HEAP.reset_peak_usage();
    let mut pending: VecDeque<usize> = (0..prompts.len()).collect();
    let mut live: Vec<Live> = Vec::new();
    let t0 = Instant::now();
    while !pending.is_empty() || !live.is_empty() {
        while live.len() < conc {
            let Some(id) = pending.pop_front() else { break };
            let ts = Instant::now();
            let (logits, pre) = e.prefill(id, &prompts[id])?;
            let now = Instant::now();
            r.prefill.push((now - ts).as_secs_f64() * 1e3);
            r.ttft.push((now - t0).as_secs_f64() * 1e3);
            r.computed_prompt_tokens += pre.computed_tokens;
            r.cached_prompt_tokens += pre.cached_tokens;
            let first = argmax(&logits);
            live.push(Live {
                id,
                logits,
                out: vec![first],
                last: now,
            });
        }
        r.peak_kv_in_use = r.peak_kv_in_use.max(e.kv_bytes_in_use());
        let mut i = 0;
        while i < live.len() {
            if live[i].out.len() >= gen {
                let l = live.swap_remove(i);
                e.finish(l.id)?;
                r.outputs[l.id] = l.out;
                continue;
            }
            let l = &mut live[i];
            l.logits = e.decode(l.id, *l.out.last().unwrap())?;
            l.out.push(argmax(&l.logits));
            let now = Instant::now();
            r.itl.push((now - l.last).as_secs_f64() * 1e3);
            l.last = now;
            i += 1;
        }
        r.peak_kv_in_use = r.peak_kv_in_use.max(e.kv_bytes_in_use());
        if let (Some(p), Some(u)) = (dev_peak, device_used(e.device())) {
            dev_peak = Some(p.max(u));
        }
    }
    r.wall = t0.elapsed();
    r.device_used_max = dev_peak;
    // Candle's native cache allocates on demand (its peak allocation is its peak use);
    // KVCacheX preallocates its whole block pool.
    r.kv_allocated = e.kv_bytes_allocated().max(r.peak_kv_in_use);
    r.peak_heap_growth = HEAP.peak_usage().saturating_sub(base);
    Ok(r)
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return f64::NAN;
    }
    s[((p / 100.0) * (s.len() - 1) as f64).round() as usize]
}

/// Interquartile range (linear interpolation) across repetitions.
fn iqr(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| {
        let x = p * (s.len() - 1) as f64;
        let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
        s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
    };
    q(0.75) - q(0.25)
}

fn median(v: &[f64]) -> f64 {
    pct(v, 50.0)
}

// Minimal JSON writer (no serde dependency).
fn js(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}
fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.4}")
    } else {
        "null".into()
    }
}
fn jarr(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| jf(*x)).collect::<Vec<_>>().join(","))
}

fn bench(args: &Args) -> std::result::Result<(), String> {
    if let Some(path) = args.get("json") {
        if std::path::Path::new(path).exists() {
            return Err(format!("{path} exists; refusing to overwrite an earlier result"));
        }
    }
    let (cfg, vb, tok, model_path) = load(args)?;
    let workload = args.str("workload", "shared-prefix");
    let n = args.num("requests", 16)?;
    let conc = args.num("concurrency", 1)?.max(1);
    let gen = args.num("gen", 48)?.max(1);
    let warmup = args.num("warmup", 1)?;
    let reps = args.num("reps", 5)?.max(1);
    let bs = args.num("block-size", 16)? as u32;
    let opts = KvOpts::parse(args)?;
    let attention = if opts.paged { "paged" } else { "gather" };
    let prompts = trace(&workload, n, &tok)?;
    let max_prompt = prompts.iter().map(Vec::len).max().unwrap_or(0);
    if max_prompt + gen > cfg.seq_len {
        return Err(format!(
            "prompt ({max_prompt}) + gen ({gen}) exceeds the model context {}",
            cfg.seq_len
        ));
    }
    // Pool: room for `conc` sequences at full length, plus one sequence's worth of cached blocks.
    let per_seq = ((max_prompt + gen) as u32).div_ceil(bs);
    // Default: room for `conc` full sequences plus one sequence of cached blocks. `min`: exactly
    // `conc` full sequences, so no released block stays cached for long (memory pressure).
    let blocks = match args.get("kv-blocks") {
        Some("min") => per_seq * conc as u32,
        Some(_) => args.num("kv-blocks", 0)? as u32,
        None => per_seq * (conc as u32 + 1),
    };
    if blocks < per_seq * conc as u32 {
        return Err(format!(
            "--kv-blocks {blocks} cannot hold {conc} sequences of {per_seq} blocks"
        ));
    }

    eprintln!(
        "bench: {workload}, {n} requests (prompt {}..{} tokens), gen {gen}, concurrency {conc}, \
         {warmup} warmup + {reps} reps per arm, interleaved; KVCacheX {blocks} blocks x {bs} tokens, \
         {attention} attention",
        prompts.iter().map(Vec::len).min().unwrap_or(0),
        max_prompt
    );
    let mut results: Vec<(String, usize, RunResult)> = Vec::new();
    for rep in 0..warmup + reps {
        // Rotate the arm order every repetition so no arm always runs first.
        for k in 0..ARMS.len() {
            let arm = ARMS[(rep + k) % ARMS.len()];
            let mut e = make_engine(arm, &vb, &cfg, blocks, bs, &opts).map_err(err)?;
            let r = run(e.as_mut(), &prompts, conc, gen).map_err(err)?;
            drop(e);
            if rep >= warmup {
                eprintln!(
                    "  rep {} {arm:16} wall {:7.1} ms  TTFT p50 {:6.2} ms  ITL p50 {:5.3} ms",
                    rep - warmup + 1,
                    r.wall.as_secs_f64() * 1e3,
                    median(&r.ttft),
                    median(&r.itl)
                );
                results.push((arm.to_string(), rep - warmup, r));
            }
        }
    }
    // Cache counters: one extra, untimed run per KVCacheX arm (counters are deterministic).
    let mut counters = Vec::new();
    for arm in ["kvcachex", "kvcachex-prefix"] {
        let kv = CacheConfig {
            block_size: bs,
            num_blocks: blocks,
            enable_prefix_caching: arm == "kvcachex-prefix",
        };
        counters.push((arm, counters_run(&vb, &cfg, kv, &prompts, conc, gen, &opts)?));
    }

    // Correctness: every arm's greedy outputs vs the native arm's, per repetition.
    let native_out: Vec<&Vec<Vec<u32>>> = results
        .iter()
        .filter(|(a, _, _)| a == "candle-native")
        .map(|(_, _, r)| &r.outputs)
        .collect();
    let mut identical = Vec::new();
    for arm in ARMS {
        let same = results
            .iter()
            .filter(|(a, _, _)| a == arm)
            .all(|(_, rep, r)| r.outputs == *native_out[*rep]);
        identical.push((arm, same));
    }

    // Summary.
    let summary = |arm: &str| {
        let rs: Vec<&RunResult> = results
            .iter()
            .filter(|(a, _, _)| a == arm)
            .map(|(_, _, r)| r)
            .collect();
        let m = |f: &dyn Fn(&RunResult) -> f64| median(&rs.iter().map(|r| f(r)).collect::<Vec<_>>());
        let gen_tokens = (n * gen) as f64;
        vec![
            ("wall_ms", m(&|r| r.wall.as_secs_f64() * 1e3)),
            ("throughput_tok_s", m(&|r| gen_tokens / r.wall.as_secs_f64())),
            ("ttft_queue_incl_p50_ms", m(&|r| pct(&r.ttft, 50.0))),
            ("ttft_queue_incl_p95_ms", m(&|r| pct(&r.ttft, 95.0))),
            ("ttft_queue_incl_p99_ms", m(&|r| pct(&r.ttft, 99.0))),
            ("prefill_latency_p50_ms", m(&|r| pct(&r.prefill, 50.0))),
            ("prefill_latency_p95_ms", m(&|r| pct(&r.prefill, 95.0))),
            ("itl_p50_ms", m(&|r| pct(&r.itl, 50.0))),
            ("itl_p95_ms", m(&|r| pct(&r.itl, 95.0))),
            ("itl_p99_ms", m(&|r| pct(&r.itl, 99.0))),
            ("computed_prompt_tokens", m(&|r| r.computed_prompt_tokens as f64)),
            ("cached_prompt_tokens", m(&|r| r.cached_prompt_tokens as f64)),
            ("peak_kv_in_use_bytes", m(&|r| r.peak_kv_in_use as f64)),
            ("kv_allocated_bytes", m(&|r| r.kv_allocated as f64)),
            ("peak_rust_heap_growth_bytes", m(&|r| r.peak_heap_growth as f64)),
            (
                "device_wide_used_max_bytes",
                m(&|r| r.device_used_max.map_or(f64::NAN, |b| b as f64)),
            ),
            (
                "wall_ms_iqr",
                iqr(&rs.iter().map(|r| r.wall.as_secs_f64() * 1e3).collect::<Vec<_>>()),
            ),
            (
                "throughput_tok_s_iqr",
                iqr(&rs
                    .iter()
                    .map(|r| gen_tokens / r.wall.as_secs_f64())
                    .collect::<Vec<_>>()),
            ),
            (
                "itl_p50_ms_iqr",
                iqr(&rs.iter().map(|r| pct(&r.itl, 50.0)).collect::<Vec<_>>()),
            ),
        ]
    };
    eprintln!("\nmedian over {reps} reps:");
    for arm in ARMS {
        let s = summary(arm);
        let g = |k: &str| s.iter().find(|(n, _)| *n == k).unwrap().1;
        eprintln!(
            "  {arm:16} {:7.1} tok/s  TTFT(queue-incl) p50 {:6.2} p95 {:6.2} ms  prefill p50 {:6.2} ms  \
             ITL p50 {:5.3} p99 {:5.3} ms  prompt computed/cached {:.0}/{:.0}  KV peak {:.2} MiB \
             (alloc {:.2})  Rust heap peak +{:.1} MiB  same-as-native {}",
            g("throughput_tok_s"),
            g("ttft_queue_incl_p50_ms"),
            g("ttft_queue_incl_p95_ms"),
            g("prefill_latency_p50_ms"),
            g("itl_p50_ms"),
            g("itl_p99_ms"),
            g("computed_prompt_tokens"),
            g("cached_prompt_tokens"),
            g("peak_kv_in_use_bytes") / 1048576.0,
            g("kv_allocated_bytes") / 1048576.0,
            g("peak_rust_heap_growth_bytes") / 1048576.0,
            identical.iter().find(|(a, _)| *a == arm).unwrap().1
        );
    }

    if let Some(path) = args.get("json") {
        let mut o = String::from("{\n");
        o += "  \"schema\": \"kvx-candle-bench/2\",\n";
        o += "  \"method\": \"Reference integration (device: see model.device). Closed-loop interleaved workload in one process: all requests arrive at t=0, up to `concurrency` are in flight, and each step runs one model forward per in-flight request (batch size 1, round-robin). Not batched execution and not an inference server. throughput_tok_s = generated tokens / wall time of this workload. ttft_queue_incl = time from t=0 to a request's first token, including waiting behind earlier prompts; prefill_latency = duration of that request's own prefill forward. peak_rust_heap_growth = peak Rust heap bytes above the pre-run level (global allocator), not process RSS. KV bytes: native = sum of Candle cache tensors; KVCacheX = whole blocks in use (16-token granularity) and its preallocated pool. device_wide_used_max (CUDA only) = largest device-wide used memory (cuMemGetInfo total - free) sampled after each step: it includes the preallocated KV pool, allocator caches and other processes, so it is context only and NOT a KV-memory comparison between arms (schema 1's peak_device_mem_growth read 0 for every arm and was removed). *_iqr = interquartile range across repetitions.\",\n";
        o += &format!(
            "  \"environment\": {{\"os\": {}, \"arch\": {}, \"available_parallelism\": {}, \"hardware\": {}, \"rustc\": {}, \"rayon_num_threads\": {}}},\n",
            js(std::env::consts::OS),
            js(std::env::consts::ARCH),
            std::thread::available_parallelism().map_or(0, |n| n.get()),
            std::env::var("KVX_HW").map_or("null".into(), |s| js(&s)),
            std::env::var("KVX_RUSTC").map_or("null".into(), |s| js(&s)),
            std::env::var("RAYON_NUM_THREADS").map_or("null".into(), |s| js(&s)),
        );
        o += &format!(
            "  \"model\": {{\"file\": {}, \"dim\": {}, \"n_layers\": {}, \"n_heads\": {}, \"n_kv_heads\": {}, \"vocab\": {}, \"context\": {}, \"dtype\": \"f32\", \"device\": {}, \"runtime\": \"candle 0.11.1\"}},\n",
            js(&model_path.file_name().unwrap_or_default().to_string_lossy()),
            cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.seq_len,
            device_json(vb.device())
        );
        o += &format!(
            "  \"config\": {{\"workload\": {}, \"requests\": {n}, \"concurrency\": {conc}, \"gen_tokens\": {gen}, \"warmup\": {warmup}, \"reps\": {reps}, \"block_size\": {bs}, \"kv_blocks\": {blocks}, \"kvcachex_attention\": \"{attention}\", \"kvcachex_kv\": {}, \"prompt_tokens\": [{}], \"decoding\": \"greedy\", \"batch_per_forward\": 1}},\n",
            js(&workload),
            js(&opts.label()),
            prompts.iter().map(|p| p.len().to_string()).collect::<Vec<_>>().join(",")
        );
        o += "  \"summary_median\": {\n";
        let arms: Vec<String> = ARMS
            .iter()
            .map(|arm| {
                let s = summary(arm);
                let same = identical.iter().find(|(a, _)| a == arm).unwrap().1;
                format!(
                    "    {}: {{{}, \"outputs_identical_to_native\": {same}}}",
                    js(arm),
                    s.iter()
                        .map(|(k, v)| format!("{}: {}", js(k), jf(*v)))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        o += &arms.join(",\n");
        o += "\n  },\n  \"kvcachex_counters\": {\n";
        let cs: Vec<String> = counters
            .iter()
            .map(|(arm, (s, tier))| {
                let c = &s.counters;
                let tier = tier.map_or("null".to_string(), |t| {
                    format!(
                        "{{\"capacity_blocks\": {}, \"offloaded_blocks\": {}, \"offload_bytes\": {}, \"offload_ns\": {}, \"restored_blocks\": {}, \"restored_tokens\": {}, \"restore_bytes\": {}, \"restore_ns\": {}, \"host_evictions\": {}, \"offload_failures\": {}, \"restore_failures\": {}}}",
                        t.capacity_blocks, t.offloaded_blocks, t.offload_bytes, t.offload_ns, t.restored_blocks,
                        t.restored_tokens, t.restore_bytes, t.restore_ns, t.host_evictions, t.offload_failures,
                        t.restore_failures
                    )
                });
                format!(
                    "    {}: {{\"prefix_query_blocks\": {}, \"prefix_hit_blocks\": {}, \"prefix_hit_tokens\": {}, \"prefix_revived_blocks\": {}, \"evictions\": {}, \"cow_copies\": {}, \"blocks_allocated\": {}, \"peak_used_blocks\": {}, \"total_blocks\": {}, \"host_tier\": {tier}}}",
                    js(arm), c.prefix_query_blocks, c.prefix_hit_blocks, c.prefix_hit_tokens, c.prefix_revived_blocks,
                    c.evictions, c.cow_copies, c.blocks_allocated, s.peak_used_blocks, s.total_blocks
                )
            })
            .collect();
        o += &cs.join(",\n");
        o += "\n  },\n  \"runs\": [\n";
        let runs: Vec<String> = results
            .iter()
            .map(|(arm, rep, r)| {
                format!(
                    "    {{\"arm\": {}, \"rep\": {rep}, \"wall_ms\": {}, \"ttft_queue_incl_ms\": {}, \"prefill_latency_ms\": {}, \"itl_ms\": {}, \"computed_prompt_tokens\": {}, \"cached_prompt_tokens\": {}, \"peak_kv_in_use_bytes\": {}, \"kv_allocated_bytes\": {}, \"peak_rust_heap_growth_bytes\": {}, \"device_wide_used_max_bytes\": {}}}",
                    js(arm),
                    jf(r.wall.as_secs_f64() * 1e3),
                    jarr(&r.ttft),
                    jarr(&r.prefill),
                    jarr(&r.itl),
                    r.computed_prompt_tokens,
                    r.cached_prompt_tokens,
                    r.peak_kv_in_use,
                    r.kv_allocated,
                    r.peak_heap_growth,
                    r.device_used_max.map_or("null".into(), |b| b.to_string())
                )
            })
            .collect();
        o += &runs.join(",\n");
        o += "\n  ],\n";
        let native = &native_out[0];
        o += &format!(
            "  \"outputs_native_rep0\": [{}]\n}}\n",
            native
                .iter()
                .map(|t| format!(
                    "[{}]",
                    t.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        std::fs::write(path, o).map_err(|e| format!("{path}: {e}"))?;
        eprintln!("wrote {path}");
    }
    if identical.iter().any(|(_, same)| !same) {
        return Err("an arm's outputs differ from the native cache's outputs".into());
    }
    Ok(())
}

// ---------------------------------------------------------------- quality

/// Held-out text for teacher-forced perplexity (written for this benchmark, TinyStories style).
const EVAL_TEXT: &str = "Once upon a time, there was a little girl named Lucy. She had a small red \
    wagon that she loved very much. Every day, Lucy pulled her wagon to the park and filled it with \
    leaves, sticks and pretty stones. One day, she saw a sad puppy sitting under a tree. The puppy \
    was cold and hungry. Lucy put the puppy in her wagon and took it home. Her mom gave the puppy \
    some warm milk and a soft blanket. The puppy wagged its tail and licked Lucy's face. Lucy was \
    very happy. She named the puppy Max, and they played together every day after that.";

#[derive(Debug, Default, Clone)]
struct Quality {
    label: String,
    max_abs: f64,
    sum_abs: f64,
    n_logits: usize,
    kl_sum: f64,
    top1_agree: usize,
    steps: usize,
    greedy_match_prefix: usize,
    greedy_match_total: usize,
    greedy_tokens: usize,
    nll: f64,
    nll_tokens: usize,
    bytes_per_slot: f64,
    wall_s: f64,
    prefix_hit_tokens: u64,
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    x.iter().map(|&v| v as f64 - z).collect()
}

fn compare(q: &mut Quality, want: &[f32], got: &[f32]) {
    for (a, b) in want.iter().zip(got) {
        let d = (*a as f64 - *b as f64).abs();
        q.max_abs = q.max_abs.max(d);
        q.sum_abs += d;
    }
    q.n_logits += want.len();
    let (lp, lq) = (log_softmax(want), log_softmax(got));
    q.kl_sum += lp.iter().zip(&lq).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
    q.top1_agree += (argmax(want) == argmax(got)) as usize;
    q.steps += 1;
}

/// Teacher-forced NLL of `text` (token by token through decode, so every step reads the cache).
fn nll(e: &mut dyn Engine, id: usize, text: &[u32]) -> Result<(f64, usize)> {
    let (mut logits, _) = e.prefill(id, &text[..1])?;
    let mut total = 0.0;
    for &t in &text[1..] {
        total -= log_softmax(&logits)[t as usize];
        logits = e.decode(id, t)?;
    }
    e.finish(id)?;
    Ok((total, text.len() - 1))
}

fn quality(args: &Args) -> std::result::Result<(), String> {
    if let Some(path) = args.get("json") {
        if std::path::Path::new(path).exists() {
            return Err(format!("{path} exists; refusing to overwrite an earlier result"));
        }
    }
    let (cfg, vb, tok, model_path) = load(args)?;
    if vb.device().is_cuda() {
        return Err("quality runs on the CPU only (this tool uses f32 K/V on CUDA)".into());
    }
    let gen = args.num("gen", 64)?.max(1);
    let bs = args.num("block-size", 16)? as u32;
    let mut prompts = trace("shared-prefix", 4, &tok)?;
    prompts.extend(trace("unique", 4, &tok)?);
    let eval = tok.encode(EVAL_TEXT, true);
    let max_len = prompts.iter().map(Vec::len).max().unwrap_or(0).max(eval.len());
    if max_len + gen > cfg.seq_len {
        return Err(format!("prompt + gen exceeds the model context {}", cfg.seq_len));
    }
    let blocks = ((max_len + gen) as u32).div_ceil(bs) * 4;
    let kv = CacheConfig {
        block_size: bs,
        num_blocks: blocks,
        enable_prefix_caching: true,
    };

    // Reference: Candle's native cache. Greedy tokens and every step's logits.
    let mut native = NativeEngine::new(vb.clone(), cfg.clone()).map_err(err)?;
    let mut reference: Vec<(Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let (mut l, _) = native.prefill(i, p).map_err(err)?;
        let (mut toks, mut logits) = (Vec::new(), vec![l.clone()]);
        for _ in 0..gen {
            let t = argmax(&l);
            toks.push(t);
            l = native.decode(i, t).map_err(err)?;
            logits.push(l.clone());
        }
        native.finish(i).map_err(err)?;
        reference.push((toks, logits));
    }
    let (native_nll, nt) = nll(&mut native, 1000, &eval).map_err(err)?;
    let native_ppl = (native_nll / nt as f64).exp();

    let variant = |format: StorageFormat, paged: bool| KvOpts {
        paged,
        format,
        host_tier: 0,
        flash_prefill: false,
    };
    let variants = [
        variant(StorageFormat::F32, false),
        variant(StorageFormat::F32, true),
        variant(StorageFormat::F16, true),
        variant(StorageFormat::BF16, true),
        variant(StorageFormat::Fp8E4M3, true),
        variant(StorageFormat::Int8, true),
        variant(StorageFormat::Int4, true),
        variant(StorageFormat::TurboInt4, true),
    ];
    let mut out = Vec::new();
    for opts in &variants {
        let t0 = Instant::now();
        let q = with_kvx_engine(&vb, &cfg, kv, opts, &mut |e| {
            let mut q = Quality {
                label: opts.label(),
                ..Quality::default()
            };
            for (i, p) in prompts.iter().enumerate() {
                let (toks, logits) = &reference[i];
                // Teacher-forced: feed the native greedy tokens, compare every step's logits.
                let (l, _) = e.prefill(i, p)?;
                compare(&mut q, &logits[0], &l);
                for (k, &t) in toks.iter().enumerate() {
                    let l = e.decode(i, t)?;
                    compare(&mut q, &logits[k + 1], &l);
                }
                e.finish(i)?;
                // Free-running greedy: how long the variant's own output stays identical.
                let id = 100 + i;
                let (mut l, _) = e.prefill(id, p)?;
                let mut diverged = false;
                for &t in toks.iter() {
                    let mine = argmax(&l);
                    if mine == t {
                        q.greedy_match_total += 1;
                        if !diverged {
                            q.greedy_match_prefix += 1;
                        }
                    } else {
                        diverged = true;
                    }
                    l = e.decode(id, mine)?;
                }
                q.greedy_tokens += toks.len();
                e.finish(id)?;
            }
            let (s, n) = nll(e, 1000, &eval)?;
            q.nll = s;
            q.nll_tokens = n;
            q.bytes_per_slot = e.storage_bytes_dyn() as f64 / e.slots_dyn() as f64;
            q.prefix_hit_tokens = e.stats_dyn().counters.prefix_hit_tokens;
            e.check().map_err(msg)?;
            Ok(q)
        })
        .map_err(err)?;
        let mut q = q;
        q.wall_s = t0.elapsed().as_secs_f64();
        out.push(q);
    }

    // Report.
    let f32_bytes = out[0].bytes_per_slot;
    println!(
        "## KV format quality vs Candle's native cache ({}, {} prompts, {gen} greedy tokens each)\n",
        model_path
            .file_name()
            .map_or("?".into(), |f| f.to_string_lossy().into_owned()),
        prompts.len()
    );
    println!(
        "Native eval perplexity: {native_ppl:.4} ({nt} tokens). Teacher-forced metrics compare each \
         step's logits on the native greedy tokens; greedy = the variant's own free-running output.\n"
    );
    println!("| KV variant | bytes/slot | vs f32 | max abs logit err | mean abs err | mean KL | top-1 agree | greedy identical prefix | greedy match | eval ppl | Δppl |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for q in &out {
        let ppl = (q.nll / q.nll_tokens as f64).exp();
        println!(
            "| {} | {:.0} | {:.3}x | {:.3e} | {:.3e} | {:.3e} | {}/{} | {}/{} | {}/{} | {:.4} | {:+.4} |",
            q.label,
            q.bytes_per_slot,
            q.bytes_per_slot / f32_bytes,
            q.max_abs,
            q.sum_abs / q.n_logits as f64,
            q.kl_sum / q.steps as f64,
            q.top1_agree,
            q.steps,
            q.greedy_match_prefix,
            q.greedy_tokens,
            q.greedy_match_total,
            q.greedy_tokens,
            ppl,
            ppl - native_ppl
        );
    }
    if let Some(path) = args.get("json") {
        let mut o = String::from("{\n");
        o += &format!(
            "  \"command\": \"quality\",\n  \"model\": {},\n  \"device\": {},\n  \"gen_tokens\": {gen},\n  \"block_size\": {bs},\n  \"kv_blocks\": {blocks},\n  \"prompts\": {},\n  \"eval_tokens\": {nt},\n  \"native_eval_ppl\": {},\n  \"variants\": [\n",
            js(&model_path.display().to_string()),
            device_json(vb.device()),
            prompts.len(),
            jf(native_ppl)
        );
        let rows: Vec<String> = out
            .iter()
            .map(|q| {
                format!(
                    "    {{\"kv\": {}, \"bytes_per_slot\": {}, \"max_abs_logit_err\": {}, \"mean_abs_logit_err\": {}, \"mean_kl\": {}, \"top1_agree\": {}, \"steps\": {}, \"greedy_identical_prefix\": {}, \"greedy_match\": {}, \"greedy_tokens\": {}, \"eval_nll\": {}, \"eval_tokens\": {}, \"prefix_hit_tokens\": {}, \"wall_s_indicative\": {}}}",
                    js(&q.label),
                    jf(q.bytes_per_slot),
                    jf(q.max_abs),
                    jf(q.sum_abs / q.n_logits as f64),
                    jf(q.kl_sum / q.steps as f64),
                    q.top1_agree,
                    q.steps,
                    q.greedy_match_prefix,
                    q.greedy_match_total,
                    q.greedy_tokens,
                    jf(q.nll),
                    q.nll_tokens,
                    q.prefix_hit_tokens,
                    jf(q.wall_s)
                )
            })
            .collect();
        o += &rows.join(",\n");
        o += "\n  ]\n}\n";
        std::fs::write(path, o).map_err(err)?;
        eprintln!("wrote {path}");
    }
    Ok(())
}

/// Matched GGUF Llama/Mistral/Qwen2 benchmark: compares `candle-native`, `kvcachex` (paged),
/// and `kvcachex-prefix` (paged + prefix reuse) across Cold 512, Cold 1,024, and Warm 1,024
/// (960-token shared prefix) on real quantized GGUF checkpoints.
fn gguf_bench(args: &Args) -> std::result::Result<(), String> {
    use kvcachex_candle::{NativeGgufEngine, PagedGgufEngine};

    let model_path = args
        .get("model")
        .map(PathBuf::from)
        .ok_or_else(|| "gguf-bench requires --model PATH".to_string())?;
    if !model_path.exists() {
        return Err(format!("GGUF model not found: {}", model_path.display()));
    }
    let dev = parse_device(args)?;
    let opts = KvOpts::parse(args)?;
    let paged = match args.get("attention") {
        Some("paged") => true,
        Some("gather") => false,
        Some(other) => return Err(format!("unknown --attention {other} (paged|gather)")),
        None => true,
    };
    let gen = args.num("gen", 16)?;
    let bs = args.num("block-size", 16)? as u32;
    let blocks = args.num("kv-blocks", 256)? as u32;
    let threads = args.num("threads", 1)?;
    let skip_native = matches!(args.str("skip-native", "false").as_str(), "true" | "1" | "yes");

    struct GgufRun {
        ttft_s: f64,
        dec_tok_s: f64,
        comp: usize,
        cached: usize,
        out: Vec<u32>,
        kv_alloc: usize,
    }

    let run_engine =
        |e: &mut dyn Engine, seed: Option<&[u32]>, prompt: &[u32]| -> std::result::Result<GgufRun, String> {
            if let Some(s) = seed {
                let _ = e.prefill(9000, s).map_err(err)?;
                e.finish(9000).map_err(err)?;
            }
            HEAP.reset_peak_usage();
            let t0 = Instant::now();
            let (mut logits, pre) = e.prefill(1, prompt).map_err(err)?;
            let ttft_s = t0.elapsed().as_secs_f64();
            let mut out = Vec::with_capacity(gen);
            let t_dec = Instant::now();
            for _ in 0..gen {
                let tok = argmax(&logits);
                out.push(tok);
                logits = e.decode(1, tok).map_err(err)?;
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let dec_tok_s = gen as f64 / dec_s.max(1e-9);
            let kv_alloc = e.kv_bytes_allocated();
            e.finish(1).map_err(err)?;
            Ok(GgufRun {
                ttft_s,
                dec_tok_s,
                comp: pre.computed_tokens,
                cached: pre.cached_tokens,
                out,
                kv_alloc,
            })
        };

    let make_kvx = |prefix: bool| -> std::result::Result<Box<dyn Engine>, String> {
        let kv = CacheConfig {
            block_size: bs,
            num_blocks: blocks,
            enable_prefix_caching: prefix,
        };
        #[cfg(feature = "cuda")]
        if dev.is_cuda() {
            return Ok(Box::new(
                PagedGgufEngine::new_cuda(&model_path, &dev, kv, opts.format, paged, opts.flash_prefill)
                    .map_err(err)?,
            ));
        }
        Ok(Box::new(
            PagedGgufEngine::new_cpu(&model_path, kv, opts.format, paged, threads).map_err(err)?,
        ))
    };

    let meta = {
        let mut f = std::fs::File::open(&model_path).map_err(err)?;
        let ct = candle_core::quantized::gguf_file::Content::read(&mut f).map_err(err)?;
        kvcachex_candle::GgufMeta::from_content(&ct).map_err(err)?
    };
    let make_prompt = |len: usize, salt: u32| -> Vec<u32> {
        let vocab = (meta.vocab_size.max(2048) - 256) as u32;
        let mut p = Vec::with_capacity(len);
        p.push(meta.bos_token_id);
        for i in 1..len {
            p.push(128 + ((i as u32 * 31 + salt * 97) % vocab));
        }
        p
    };

    let p512 = make_prompt(512, 1);
    let p1024 = make_prompt(1024, 2);
    let mut p_warm = p1024[..960].to_vec();
    for i in 0..64u32 {
        p_warm.push(512 + i * 7);
    }

    type GgufWorkload<'a> = (&'static str, Option<&'a [u32]>, &'a [u32]);
    let workloads: [GgufWorkload<'_>; 3] = [
        ("Cold 512", None, &p512),
        ("Cold 1024", None, &p1024),
        ("Warm 1024", Some(&p1024[..960]), &p_warm),
    ];

    println!(
        "## GGUF Benchmark: {} ({}, {}L {}q/{}kv hd={}, device={}, kv={}/{}, threads={})\n",
        model_path
            .file_name()
            .map_or("?".into(), |f| f.to_string_lossy().into_owned()),
        meta.architecture,
        meta.num_layers,
        meta.num_heads,
        meta.num_kv_heads,
        meta.head_dim,
        if dev.is_cuda() { "cuda" } else { "cpu" },
        opts.format,
        if paged { "paged" } else { "gather" },
        threads
    );
    println!("| Workload | Engine | TTFT (s) | Decode (tok/s) | Prefill comp/cached | KV alloc (MiB) | Agreement |");
    println!("|---|---|---:|---:|---|---:|---:|");

    let mut native_tokens: Vec<Option<Vec<u32>>> = vec![None; workloads.len()];
    if !skip_native {
        let mut native = NativeGgufEngine::load(&model_path, &dev).map_err(err)?;
        for (wi, &(wname, _seed, prompt)) in workloads.iter().enumerate() {
            let t0 = Instant::now();
            let mut logits = native.prefill(prompt).map_err(err)?;
            let ttft_s = t0.elapsed().as_secs_f64();
            let mut out = Vec::with_capacity(gen);
            let t_dec = Instant::now();
            for _ in 0..gen {
                let tok = argmax(&logits);
                out.push(tok);
                logits = native.decode(tok).map_err(err)?;
            }
            let dec_tok_s = gen as f64 / t_dec.elapsed().as_secs_f64().max(1e-9);
            println!(
                "| {wname} | candle-native | {ttft_s:>8.3} | {dec_tok_s:>14.2} | {}/0 | {:>14.2} | 100.0% |",
                prompt.len(),
                (prompt.len() + gen) as f64
                    * (2 * meta.num_layers * meta.num_kv_heads * meta.head_dim * 4) as f64
                    / (1024.0 * 1024.0)
            );
            native_tokens[wi] = Some(out);
        }
        drop(native);
    }

    for (prefix, label) in [(false, "kvcachex"), (true, "kvcachex-prefix")] {
        let mut eng = make_kvx(prefix)?;
        for (wi, &(wname, seed, prompt)) in workloads.iter().enumerate() {
            let r = run_engine(eng.as_mut(), seed, prompt)?;
            let agree = match &native_tokens[wi] {
                Some(ref_toks) => {
                    let m = r.out.iter().zip(ref_toks).filter(|(a, b)| a == b).count();
                    format!("{:.1}%", 100.0 * m as f64 / gen.max(1) as f64)
                }
                None => "—".to_string(),
            };
            println!(
                "| {wname} | {label} | {:>8.3} | {:>14.2} | {}/{} | {:>14.2} | {agree:>9} |",
                r.ttft_s,
                r.dec_tok_s,
                r.comp,
                r.cached,
                r.kv_alloc as f64 / (1024.0 * 1024.0)
            );
        }
    }
    Ok(())
}
