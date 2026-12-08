//! Attention-kernel microbenchmark (Benchmark B in `GPU_VALIDATION.md`).
//!
//! Times the paged-attention kernel with CUDA events on one stream, for the same queries and the
//! same logical K/V laid out three ways:
//!
//! * `paged_scattered`: blocks of `--block-size` tokens in shuffled order (as after eviction and
//!   copy-on-write): the realistic paged case;
//! * `paged_sequential`: the same block size, blocks in order (`0, 1, 2, ..`);
//! * `contiguous`: one block holding the whole context, so the kernel never crosses a block:
//!   the **same kernel on a dense layout**, which isolates the cost of block-table traversal.
//!
//! Each layout is timed with every selected kernel (`--algos reference,splitk`): the reference
//! kernel (`kernel.cu`) and the experimental split-K kernel (`kernel_splitk.cu`). Within one
//! kernel the layouts measure paging overhead; across kernels, the same layout measures the
//! kernel design. Contexts above the reference kernel's ceiling are timed for split-K only.
//! It does not compare against an optimised dense library kernel (cuBLAS/cuDNN/FlashAttention):
//! `scripts/attn_baseline_torch.py` times PyTorch SDPA at the same shapes on the same GPU, and
//! `kvx-candle attn-bench` times Candle's unfused dense attention.
//!
//! Every (shape, arm) is checked against the CPU reference before it is timed.
//!
//! Usage (from `integrations/candle`):
//!   cargo run --release -p kvx-paged-attention --features standalone --bin kvx-attn-bench -- \
//!     [--quick] [--rounds 7] [--iters 50] [--warmup 10] [--block-size 16] [--device 0]
//!     [--algos reference,splitk] [--chunk N] [--json out.json]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kvx_paged_attention::reference::{
    compare, dense_attention, pool_elems, pseudo, scatter_into_pool, scattered_table, Shape,
};
use kvx_paged_attention::{Algorithm, PagedAttention, PoolLayout, Query, MAX_CONTEXT};

const USAGE: &str = "kvx-attn-bench [--quick] [--rounds N] [--iters N] [--warmup N] [--block-size N] \
[--device N] [--algos reference,splitk] [--chunk N] [--json PATH]";
const KNOWN: [&str; 9] = [
    "algos",
    "chunk",
    "quick",
    "rounds",
    "iters",
    "warmup",
    "block-size",
    "device",
    "json",
];
const ARMS: [&str; 3] = ["paged_scattered", "paged_sequential", "contiguous"];

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> Result<Args, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut m = HashMap::new();
        let mut i = 0;
        while i < raw.len() {
            if raw[i] == "-h" || raw[i] == "--help" {
                return Err(String::new());
            }
            let k = raw[i]
                .strip_prefix("--")
                .filter(|k| KNOWN.contains(k))
                .ok_or_else(|| format!("unknown argument '{}'", raw[i]))?;
            if k == "quick" {
                m.insert(k.to_string(), "true".into());
                i += 1;
            } else {
                let v = raw.get(i + 1).ok_or_else(|| format!("--{k} needs a value"))?;
                m.insert(k.to_string(), v.clone());
                i += 2;
            }
        }
        Ok(Args(m))
    }
    fn num(&self, k: &str, d: usize) -> Result<usize, String> {
        self.0.get(k).map_or(Ok(d), |v| {
            v.parse().map_err(|_| format!("--{k}: not a number: {v}"))
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct BenchShape {
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    positions: usize,
    n: usize,
}

fn shapes(quick: bool) -> Vec<BenchShape> {
    let lens: &[usize] = if quick {
        &[128, 1024, 4096, MAX_CONTEXT]
    } else {
        &[128, 512, 1024, 2048, 4096, 8192, MAX_CONTEXT, 32_768]
    };
    let heads: &[(usize, usize)] = if quick {
        &[(32, 8)]
    } else {
        &[(32, 32), (32, 8), (32, 1)]
    };
    let dims: &[usize] = if quick { &[128] } else { &[64, 128] };
    let mut v = Vec::new();
    for &(n_heads, kv_heads) in heads {
        for &head_dim in dims {
            for &positions in lens {
                v.push(BenchShape {
                    n_heads,
                    kv_heads,
                    head_dim,
                    positions,
                    n: 1,
                });
            }
        }
    }
    // The two models MiniInfer runs: SmolLM2-360M (15/5 heads) and Llama-3.2-1B (32/8), d 64.
    for &(n_heads, kv_heads) in &[(15usize, 5usize), (32, 8)] {
        for &positions in if quick {
            &[513usize, 1985][..]
        } else {
            &[513usize, 1025, 1985, 4096, 8192, 16_384][..]
        } {
            v.push(BenchShape {
                n_heads,
                kv_heads,
                head_dim: 64,
                positions,
                n: 1,
            });
        }
    }
    // Multi-query chunks (prefill-like: 16 queries at the end of the context).
    for &positions in if quick {
        &[1024usize][..]
    } else {
        &[512usize, 2048][..]
    } {
        v.push(BenchShape {
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            positions,
            n: 16,
        });
    }
    v
}

struct Arm {
    name: &'static str,
    layout: PoolLayout,
    table: Vec<u32>,
    pool: CudaSlice<f32>,
}

fn build_arms(
    stream: &Arc<CudaStream>,
    s: &BenchShape,
    bs: usize,
    k: &[f32],
    v: &[f32],
) -> Result<Vec<Arm>, String> {
    let mut arms = Vec::new();
    for name in ARMS {
        let (block_size, blocks, num_blocks) = match name {
            "contiguous" => (s.positions, 1, 1),
            _ => {
                let b = s.positions.div_ceil(bs);
                (bs, b, b + b / 4 + 1)
            }
        };
        let layout = PoolLayout {
            num_blocks,
            layers: 1,
            block_size,
            kv_heads: s.kv_heads,
            head_dim: s.head_dim,
        };
        let table = match name {
            "paged_scattered" => scattered_table(11, blocks, num_blocks),
            _ => (0..blocks as u32).collect(),
        };
        let mut host = vec![0f32; pool_elems(&layout)];
        scatter_into_pool(&mut host, &layout, &table, 0, s.positions, k, v);
        let pool = stream
            .clone_htod(&host)
            .map_err(|e| format!("upload pool: {e}"))?;
        arms.push(Arm {
            name,
            layout,
            table,
            pool,
        });
    }
    Ok(arms)
}

fn median(v: &[f64]) -> f64 {
    quantile(v, 0.5)
}

/// Linear-interpolation quantile of a non-empty sample.
fn quantile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = p * (s.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
}

fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".into()
    }
}

fn run() -> Result<(), String> {
    let args = match Args::parse() {
        Ok(a) => a,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return Ok(());
        }
        Err(e) => return Err(format!("{e}\n{USAGE}")),
    };
    let quick = args.0.contains_key("quick");
    let rounds = args.num("rounds", if quick { 5 } else { 7 })?.max(1);
    let iters = args.num("iters", 50)?.max(1);
    let warmup = args.num("warmup", 10)?;
    let bs = args.num("block-size", 16)?.max(1);
    let ordinal = args.num("device", 0)?;

    let ctx = catch_unwind(AssertUnwindSafe(|| CudaContext::new(ordinal)))
        .map_err(|_| "the CUDA driver library could not be loaded".to_string())?
        .map_err(|e| format!("CUDA device {ordinal}: {e}"))?;
    let stream = ctx.default_stream();
    let algos = args
        .0
        .get("algos")
        .map_or("reference,splitk", String::as_str)
        .split(',')
        .map(|a| Algorithm::parse(a.trim()).ok_or_else(|| format!("--algos: unknown algorithm '{a}'")))
        .collect::<Result<Vec<_>, _>>()?;
    let chunk = args.0.get("chunk").map(|_| args.num("chunk", 0)).transpose()?;
    let mut kernels = Vec::new();
    for &a in &algos {
        let mut k = PagedAttention::with_algorithm(stream.clone(), a).map_err(|e| e.to_string())?;
        k.set_split_chunk(chunk);
        kernels.push(k);
    }
    let kernel = &kernels[0];
    let name = ctx.name().map_err(|e| e.to_string())?;
    let (ma, mi) = ctx.compute_capability().map_err(|e| e.to_string())?;
    eprintln!(
        "device {ordinal}: {name} (cc {ma}.{mi}), kernel arch {}; {rounds} rounds x {iters} launches after {warmup} warm-up, block size {bs}",
        kernel.ptx_arch()
    );

    let mut rows = Vec::new();
    let mut table_md = String::from(
        "| heads/kv | head_dim | positions | queries | kernel | layout | median µs | IQR µs | logical K/V GB/s | max abs err | split plan |\n|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|\n",
    );
    for (si, s) in shapes(quick).iter().enumerate() {
        let shape = Shape {
            n_heads: s.n_heads,
            kv_heads: s.kv_heads,
            head_dim: s.head_dim,
            index_pos: s.positions - s.n,
            n: s.n,
        };
        let (k, v) = (
            pseudo(1 + si as u32, shape.kv_elems()),
            pseudo(2 + si as u32, shape.kv_elems()),
        );
        let q_host = pseudo(3 + si as u32, shape.q_elems());
        let scale = 1.0 / (s.head_dim as f32).sqrt();
        let want = dense_attention(&shape, &q_host, &k, &v, scale);
        let arms = build_arms(&stream, s, bs, &k, &v)?;
        // (kernel, layout) pairs; the reference kernel cannot run past MAX_CONTEXT.
        let combos: Vec<(usize, usize)> = (0..kernels.len())
            .filter(|&ki| kernels[ki].algorithm() != Algorithm::Reference || s.positions <= MAX_CONTEXT)
            .flat_map(|ki| (0..arms.len()).map(move |ai| (ki, ai)))
            .collect();
        if combos.is_empty() {
            continue;
        }
        let mut plans = vec![String::new(); combos.len()];
        let q = stream.clone_htod(&q_host).map_err(|e| e.to_string())?;
        let mut out = stream
            .alloc_zeros::<f32>(q_host.len())
            .map_err(|e| e.to_string())?;
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); combos.len()];
        let mut errs = vec![0f64; combos.len()];
        // Correctness before timing.
        for (ci, &(ki, ai)) in combos.iter().enumerate() {
            let a = &arms[ai];
            let kernel = &mut kernels[ki];
            let query = Query {
                layer: 0,
                n_heads: s.n_heads,
                index_pos: shape.index_pos,
                block_table: &a.table,
                scale,
            };
            kernel
                .forward(&a.pool, &a.layout, &query, &q.as_view(), &mut out.as_view_mut())
                .map_err(|e| format!("{}: {e}", a.name))?;
            let got = stream.clone_dtoh(&out).map_err(|e| e.to_string())?;
            let e = compare(
                &got,
                &want,
                1e-4 * (s.positions as f64 / 256.0).sqrt().max(1.0),
                1e-3,
            );
            if !e.ok() {
                return Err(format!(
                    "{}/{} {s:?}: output does not match the reference: {e:?}",
                    kernel.algorithm().name(),
                    a.name
                ));
            }
            errs[ci] = e.max_abs;
            plans[ci] = kernel
                .last_plan()
                .map(|p| format!("hpb {} chunk {} splits {}", p.hpb, p.chunk, p.splits))
                .unwrap_or_default();
        }
        for round in 0..rounds {
            // Rotate the (kernel, layout) order every round.
            for j in 0..combos.len() {
                let ci = (round + j) % combos.len();
                let (ki, ai) = combos[ci];
                let a = &arms[ai];
                let kernel = &mut kernels[ki];
                let query = Query {
                    layer: 0,
                    n_heads: s.n_heads,
                    index_pos: shape.index_pos,
                    block_table: &a.table,
                    scale,
                };
                for _ in 0..warmup {
                    kernel
                        .forward(&a.pool, &a.layout, &query, &q.as_view(), &mut out.as_view_mut())
                        .map_err(|e| e.to_string())?;
                }
                let start = stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(|e| e.to_string())?;
                for _ in 0..iters {
                    kernel
                        .forward(&a.pool, &a.layout, &query, &q.as_view(), &mut out.as_view_mut())
                        .map_err(|e| e.to_string())?;
                }
                let end = stream
                    .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(|e| e.to_string())?;
                let ms = start.elapsed_ms(&end).map_err(|e| e.to_string())? as f64;
                times[ci].push(ms * 1e3 / iters as f64);
            }
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let kv_bytes = (s.positions * s.kv_heads * s.head_dim * 2 * 4) as f64;
        for (ci, &(ki, ai)) in combos.iter().enumerate() {
            let a = &arms[ai];
            let algo = kernels[ki].algorithm().name();
            let t = &times[ci];
            let (med, q1, q3) = (median(t), quantile(t, 0.25), quantile(t, 0.75));
            let gbs = kv_bytes / (med * 1e3);
            let _ = writeln!(
                table_md,
                "| {}/{} | {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.1e} | {} |",
                s.n_heads,
                s.kv_heads,
                s.head_dim,
                s.positions,
                s.n,
                algo,
                a.name,
                med,
                q3 - q1,
                gbs,
                errs[ci],
                plans[ci]
            );
            rows.push(format!(
                "    {{\"n_heads\": {}, \"kv_heads\": {}, \"head_dim\": {}, \"positions\": {}, \"queries\": {}, \"kernel\": \"{}\", \"arm\": \"{}\", \"block_size\": {}, \"split_plan\": \"{}\", \"median_us\": {}, \"q1_us\": {}, \"q3_us\": {}, \"logical_kv_bytes\": {}, \"max_abs_err\": {}, \"per_round_us\": [{}]}}",
                s.n_heads, s.kv_heads, s.head_dim, s.positions, s.n, algo, a.name, a.layout.block_size,
                plans[ci], jf(med), jf(q1), jf(q3), kv_bytes, jf(errs[ci]),
                t.iter().map(|x| jf(*x)).collect::<Vec<_>>().join(", ")
            ));
        }
        eprintln!(
            "  {}/{} d{} L{} n{}: {}",
            s.n_heads,
            s.kv_heads,
            s.head_dim,
            s.positions,
            s.n,
            combos
                .iter()
                .enumerate()
                .map(|(i, &(ki, ai))| format!(
                    "{}/{} {:.1} µs",
                    kernels[ki].algorithm().name(),
                    arms[ai].name,
                    median(&times[i])
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!("{table_md}");
    if let Some(path) = args.0.get("json") {
        let j = format!(
            "{{\n  \"kind\": \"attention-kernel microbenchmark (Benchmark B)\",\n  \"device\": {{\"ordinal\": {ordinal}, \"name\": \"{}\", \"compute_capability\": \"{ma}.{mi}\"}},\n  \"kernel_arch\": \"{}\",\n  \"kernels\": \"{}\",\n  \"chunk_override\": \"{:?}\",\n  \"sm_count\": {},\n  \"precision\": \"f32\",\n  \"timing\": \"CUDA events around `iters` back-to-back launches on one stream; per-launch mean per round; median and quartiles across rounds; arm order rotated per round\",\n  \"rounds\": {rounds},\n  \"iters\": {iters},\n  \"warmup\": {warmup},\n  \"block_size\": {bs},\n  \"arms\": {{\"paged_scattered\": \"block_size tokens per block, shuffled table\", \"paged_sequential\": \"block_size tokens per block, table in order\", \"contiguous\": \"one block holding the whole context (same kernel, dense layout)\"}},\n  \"note\": \"Within one kernel, layouts differ only in block-table traversal; kernels are compared on the same layout. Each launch is one sequence (no cross-sequence batching). Includes the wrapper's host-side validation per launch.\",\n  \"results\": [\n{}\n  ]\n}}\n",
            name.replace('"', "'"),
            kernels[0].ptx_arch(),
            algos.iter().map(|a| a.name()).collect::<Vec<_>>().join(","),
            chunk,
            kernels[0].sm_count(),
            rows.join(",\n")
        );
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        if std::path::Path::new(path).exists() {
            return Err(format!("{path} exists; refusing to overwrite an earlier result"));
        }
        std::fs::write(path, j).map_err(|e| format!("{path}: {e}"))?;
        eprintln!("wrote {path}");
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
