//! Batched vs per-sequence paged decode (KERNEL + HOST LAUNCH COST of the attention part only;
//! not end-to-end: no projections, MLP or sampling). One simulated decode STEP = `layers` layers,
//! each writing one new K/V row per sequence and attending one query row per sequence:
//!
//! * `per-seq`: what MiniInfer's batch path does today: per layer, per sequence,
//!   `PagedAttention::write_kv` + `forward_pool` (one shared object, so the cached block table is
//!   re-uploaded whenever consecutive calls belong to different sequences; f32 pools skip the
//!   write, which the runtime does with KVCacheX device copies).
//! * `batched`: `BatchDecoder::set_plan` once per step, then per layer one `write` + one `decode`.
//!
//! Timing: wall clock from the first launch of a step to the end of a stream synchronize (so host
//! launch overhead and H2D uploads count), `rounds` rounds of `steps` steps, arms alternated every
//! round; median and IQR per step. Counters: table uploads (per-seq) and plan uploads (batched).
//! Correctness: the last step's outputs of both arms are compared (1e-4 abs + 1e-4 rel) and the
//! run fails on a mismatch.
//!
//!   cargo run --release -p kvx-paged-attention --features standalone --bin kvx-batch-bench -- \
//!     [--quick] [--rounds 5] [--steps 8] [--layers 32] [--device 0] [--json out.json]
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kvx_paged_attention::batch::{BatchDecoder, BatchSeq};
use kvx_paged_attention::reference::pseudo;
use kvx_paged_attention::{Algorithm, KvPool, KvPoolMut, PagedAttention, PoolLayout, Query};

const BS: usize = 16;

fn q(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = p * (s.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fmt {
    F32,
    F16,
    I8,
}

struct Pools {
    f32: CudaSlice<f32>,
    f16: CudaSlice<u16>,
    q: CudaSlice<i8>,
    s: CudaSlice<f32>,
}

impl Pools {
    fn view(&self, f: Fmt) -> KvPool<'_> {
        match f {
            Fmt::F32 => KvPool::F32(&self.f32),
            Fmt::F16 => KvPool::F16(&self.f16),
            Fmt::I8 => KvPool::Int8 {
                q: &self.q,
                scales: &self.s,
            },
        }
    }
    fn view_mut(&mut self, f: Fmt) -> KvPoolMut<'_> {
        match f {
            Fmt::F32 => KvPoolMut::F32(&mut self.f32),
            Fmt::F16 => KvPoolMut::F16(&mut self.f16),
            Fmt::I8 => KvPoolMut::Int8 {
                q: &mut self.q,
                scales: &mut self.s,
            },
        }
    }
}

struct Args {
    quick: bool,
    rounds: usize,
    steps: usize,
    layers: usize,
    device: usize,
    json: Option<String>,
}

fn args() -> Result<Args, String> {
    let mut a = Args {
        quick: false,
        rounds: 5,
        steps: 8,
        layers: 32,
        device: 0,
        json: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = |n: &str| it.next().ok_or_else(|| format!("{n} needs a value"));
        match x.as_str() {
            "--quick" => a.quick = true,
            "--rounds" => a.rounds = val("--rounds")?.parse().map_err(|e| format!("{e}"))?,
            "--steps" => a.steps = val("--steps")?.parse().map_err(|e| format!("{e}"))?,
            "--layers" => a.layers = val("--layers")?.parse().map_err(|e| format!("{e}"))?,
            "--device" => a.device = val("--device")?.parse().map_err(|e| format!("{e}"))?,
            "--json" => a.json = Some(val("--json")?),
            o => return Err(format!("unknown argument {o}")),
        }
    }
    Ok(a)
}

struct Workload {
    name: &'static str,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sessions: usize,
    shared: usize,
    own: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    stream: &Arc<CudaStream>,
    a: &Args,
    w: &Workload,
    fmt: Fmt,
    out_json: &mut String,
) -> Result<(), String> {
    let e = |x: cudarc::driver::DriverError| x.to_string();
    let pe = |x: kvx_paged_attention::Error| x.to_string();
    let layers = a.layers;
    // The pool holds at most 8 layers (memory); layer i reads/writes pool layer i % 8, which keeps
    // the per-layer access pattern while 32 simulated layers fit the T4 at f32.
    let pool_layers = layers.min(8);
    let width = w.kv_heads * w.head_dim;
    let shared_pages = w.shared / BS;
    let lens: Vec<usize> = (0..w.sessions).map(|i| w.shared + w.own + (i % 5)).collect();
    let need: Vec<usize> = lens
        .iter()
        .map(|&l| (l + a.steps * 2 * a.rounds + 8).div_ceil(BS))
        .collect();
    let num_blocks = shared_pages + need.iter().map(|n| n - shared_pages).sum::<usize>() + 1;
    let l = PoolLayout {
        num_blocks,
        layers: pool_layers,
        block_size: BS,
        kv_heads: w.kv_heads,
        head_dim: w.head_dim,
    };
    let total = num_blocks * pool_layers * 2 * BS * width;
    let mut ids: Vec<u32> = (0..num_blocks as u32).collect();
    // Scatter: interleave page ids so tables are not contiguous.
    ids.sort_by_key(|&x| (x % 7, x));
    let shared_ids: Vec<u32> = ids.drain(..shared_pages).collect();
    let tables: Vec<Vec<u32>> = need
        .iter()
        .map(|&n| {
            let mut t = shared_ids.clone();
            t.extend(ids.drain(..n - shared_pages));
            t
        })
        .collect();
    // Pool contents: a repeated pseudo-random chunk (timing does not depend on the values; the
    // check compares the two arms with each other).
    let chunk = pseudo(7, 1 << 22);
    let mut pools = Pools {
        f32: stream
            .alloc_zeros(if fmt == Fmt::F32 { total } else { 1 })
            .map_err(e)?,
        f16: stream
            .alloc_zeros(if fmt == Fmt::F16 { total } else { 1 })
            .map_err(e)?,
        q: stream
            .alloc_zeros(if fmt == Fmt::I8 { total } else { 1 })
            .map_err(e)?,
        s: stream
            .alloc_zeros(if fmt == Fmt::I8 { total / w.head_dim } else { 1 })
            .map_err(e)?,
    };
    let c16: Vec<u16> = chunk.iter().map(|x| half_bits(*x)).collect();
    let c8: Vec<i8> = chunk.iter().map(|x| (x * 100.0) as i8).collect();
    let cs = vec![0.01f32; chunk.len()];
    let mut off = 0;
    while off < total {
        let n = chunk.len().min(total - off);
        match fmt {
            Fmt::F32 => stream
                .memcpy_htod(&chunk[..n], &mut pools.f32.slice_mut(off..off + n))
                .map_err(e)?,
            Fmt::F16 => stream
                .memcpy_htod(&c16[..n], &mut pools.f16.slice_mut(off..off + n))
                .map_err(e)?,
            Fmt::I8 => stream
                .memcpy_htod(&c8[..n], &mut pools.q.slice_mut(off..off + n))
                .map_err(e)?,
        }
        off += n;
    }
    if fmt == Fmt::I8 {
        let ns = total / w.head_dim;
        let mut off = 0;
        while off < ns {
            let n = cs.len().min(ns - off);
            stream
                .memcpy_htod(&cs[..n], &mut pools.s.slice_mut(off..off + n))
                .map_err(e)?;
            off += n;
        }
    }
    let b = w.sessions;
    let qh = pseudo(11, b * w.n_heads * w.head_dim);
    let qd = stream.clone_htod(&qh).map_err(e)?;
    let kd = stream.clone_htod(&pseudo(12, b * width)).map_err(e)?;
    let vd = stream.clone_htod(&pseudo(13, b * width)).map_err(e)?;
    let row = w.n_heads * w.head_dim;
    let scale = 1.0 / (w.head_dim as f32).sqrt();
    let mut single = PagedAttention::with_algorithm(stream.clone(), Algorithm::SplitK).map_err(pe)?;
    let mut bd = BatchDecoder::new(stream.clone()).map_err(pe)?;
    let mut out_s = stream.alloc_zeros::<f32>(b * row).map_err(e)?;
    let mut out_b = stream.alloc_zeros::<f32>(b * row).map_err(e)?;
    let mut t_s = Vec::new();
    let mut t_b = Vec::new();
    let mut t_f = Vec::new();
    let mut pos: Vec<usize> = lens.clone();
    for round in 0..a.rounds + 1 {
        for arm in [round % 3, (round + 1) % 3, (round + 2) % 3] {
            for _ in 0..a.steps {
                stream.synchronize().map_err(e)?;
                let t0 = Instant::now();
                if arm == 0 {
                    for layer in 0..layers {
                        for i in 0..b {
                            if fmt != Fmt::F32 {
                                let kv = kd.slice(i * width..(i + 1) * width);
                                let vv = vd.slice(i * width..(i + 1) * width);
                                single
                                    .write_kv(
                                        pools.view_mut(fmt),
                                        &l,
                                        layer % pool_layers,
                                        pos[i],
                                        &tables[i],
                                        &kv,
                                        &vv,
                                    )
                                    .map_err(pe)?;
                            }
                            let qi = qd.slice(i * row..(i + 1) * row);
                            let mut oi = out_s.slice_mut(i * row..(i + 1) * row);
                            let query = Query {
                                layer: layer % pool_layers,
                                n_heads: w.n_heads,
                                index_pos: pos[i],
                                block_table: &tables[i],
                                scale,
                            };
                            single
                                .forward_pool(pools.view(fmt), &l, &query, &qi, &mut oi)
                                .map_err(pe)?;
                        }
                    }
                } else {
                    let seqs: Vec<BatchSeq> = (0..b)
                        .map(|i| BatchSeq {
                            pages: &tables[i],
                            len: pos[i] + 1,
                            write_pos: Some(pos[i]),
                        })
                        .collect();
                    bd.set_plan(&l, &seqs).map_err(pe)?;
                    bd.set_seq_fastest(arm == 2);
                    for layer in 0..layers {
                        if fmt != Fmt::F32 {
                            bd.write(
                                pools.view_mut(fmt),
                                &l,
                                layer % pool_layers,
                                &kd.as_view(),
                                &vd.as_view(),
                            )
                            .map_err(pe)?;
                        }
                        bd.decode(
                            pools.view(fmt),
                            &l,
                            layer % pool_layers,
                            w.n_heads,
                            scale,
                            &qd.as_view(),
                            &mut out_b.as_view_mut(),
                        )
                        .map_err(pe)?;
                    }
                }
                stream.synchronize().map_err(e)?;
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if round > 0 {
                    match arm {
                        0 => t_s.push(dt),
                        1 => t_b.push(dt),
                        _ => t_f.push(dt),
                    }
                }
            }
        }
        // Both arms attended the same positions this round; compare, then advance.
        let (hs, hb): (Vec<f32>, Vec<f32>) = (
            stream.clone_dtoh(&out_s).map_err(e)?,
            stream.clone_dtoh(&out_b).map_err(e)?,
        );
        for (j, (x, y)) in hs.iter().zip(&hb).enumerate() {
            if !(x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-4 + 1e-4 * x.abs()) {
                return Err(format!(
                    "{} {fmt:?}: arms disagree at {j}: per-seq {x} batched {y}",
                    w.name
                ));
            }
        }
        for p in pos.iter_mut() {
            *p += 1;
        }
    }
    let (ms, mb, mf) = (q(&t_s, 0.5), q(&t_b, 0.5), q(&t_f, 0.5));
    println!(
        "{:<24} {:?} B {:2}: batched sequence-fastest order {:8.3} ms/step [IQR {:.3}-{:.3}] (x{:.2} vs sequence-major)",
        w.name, fmt, b, mf, q(&t_f, 0.25), q(&t_f, 0.75), mb / mf
    );
    println!(
        "{:<24} {:?} B {:2} ctx ~{:6}: per-seq {:8.3} ms/step [IQR {:.3}-{:.3}], batched {:8.3} ms/step [IQR {:.3}-{:.3}], speedup x{:.2}; table uploads {} vs plan uploads {}",
        w.name, fmt, b, lens[0], ms, q(&t_s, 0.25), q(&t_s, 0.75), mb, q(&t_b, 0.25), q(&t_b, 0.75), ms / mb,
        single.table_uploads(), bd.counters().plan_uploads
    );
    let _ = write!(
        out_json,
        "{}{{\"workload\":\"{}\",\"format\":\"{:?}\",\"sessions\":{},\"shared\":{},\"own\":{},\"layers\":{},\"n_heads\":{},\"kv_heads\":{},\"head_dim\":{},\
         \"per_seq_ms\":{{\"median\":{:.4},\"q1\":{:.4},\"q3\":{:.4},\"n\":{}}}, \"batched_ms\":{{\"median\":{:.4},\"q1\":{:.4},\"q3\":{:.4},\"n\":{}}},\"batched_seqfast_ms\":{{\"median\":{:.4},\"q1\":{:.4},\"q3\":{:.4},\"n\":{}}},\
         \"table_uploads\":{},\"plan_uploads\":{},\"decode_launches\":{},\"combine_launches\":{},\"write_launches\":{}}}",
        if out_json.ends_with('[') { "" } else { "," },
        w.name, fmt, b, w.shared, w.own, layers, w.n_heads, w.kv_heads, w.head_dim,
        ms, q(&t_s, 0.25), q(&t_s, 0.75), t_s.len(), mb, q(&t_b, 0.25), q(&t_b, 0.75), t_b.len(),
        mf, q(&t_f, 0.25), q(&t_f, 0.75), t_f.len(),
        single.table_uploads(), bd.counters().plan_uploads, bd.counters().decode_launches, bd.counters().combine_launches, bd.counters().write_launches
    );
    Ok(())
}

/// f32 -> binary16 bits (truncating mantissa; values only feed timing and the arms' agreement).
fn half_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn run() -> Result<(), String> {
    let a = args()?;
    let ctx = CudaContext::new(a.device).map_err(|e| e.to_string())?;
    let stream = ctx.default_stream();
    println!(
        "device {} cc {:?}",
        ctx.name().unwrap_or_default(),
        ctx.compute_capability().map_err(|e| e.to_string())?
    );
    let mut work = vec![
        Workload {
            name: "8b_shared8k_own256",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 4,
            shared: 8192,
            own: 256,
        },
        Workload {
            name: "8b_shared8k_own256",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 8,
            shared: 8192,
            own: 256,
        },
        Workload {
            name: "8b_shared8k_own256",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 16,
            shared: 8192,
            own: 256,
        },
        Workload {
            name: "8b_distinct_8448",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 8,
            shared: 0,
            own: 8448,
        },
        Workload {
            name: "8b_short_512",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 8,
            shared: 0,
            own: 512,
        },
        Workload {
            name: "8b_single_8448",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            sessions: 1,
            shared: 0,
            own: 8448,
        },
        Workload {
            name: "1b_shared2k_own128",
            n_heads: 32,
            kv_heads: 8,
            head_dim: 64,
            sessions: 8,
            shared: 2048,
            own: 128,
        },
    ];
    if a.quick {
        work.truncate(2);
    }
    let mut json = String::from("[");
    for w in &work {
        for fmt in [Fmt::F16, Fmt::I8, Fmt::F32] {
            run_one(&stream, &a, w, fmt, &mut json)?;
        }
    }
    json.push(']');
    if let Some(p) = &a.json {
        std::fs::write(p, &json).map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
