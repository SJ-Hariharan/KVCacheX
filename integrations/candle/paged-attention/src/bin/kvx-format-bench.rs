//! KV-format kernel benchmark (KERNEL TIME ONLY; not end-to-end): split-K decode over f32, f16 and
//! int8 pools at long contexts, and a 512-row prefill chunk through split-K vs the paged flash
//! kernel, for the attention shapes of Llama-3.2-1B (32/8, d 64), Llama-3.2-3B (24/8, d 128) and
//! Llama-3.1-8B (32/8, d 128). Pools are scattered (shuffled block table, block size 16) and the
//! f16/int8 pools are written by the device write kernels. Each arm is checked against the dense
//! reference before it is timed (split-K: atol 1e-4·sqrt(L/256) + rtol 1e-3 over the decoded
//! values; flash: 2e-3 × max|V| over the decoded values rounded to f16) and the run fails on a
//! mismatch. Decode calls are checked in full; 512-row chunks on 64 spread rows (first and last
//! included), since the CPU reference for all 512 rows at 32K-64K took hours. Timing: CUDA events around `iters` launches, `rounds` rounds, arms rotated each round;
//! median and IQR per launch.
//!
//!   cargo run --release -p kvx-paged-attention --features standalone --bin kvx-format-bench -- \
//!     [--quick] [--rounds 5] [--iters 20] [--device 0] [--json out.json]
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kvx_paged_attention::reference::{
    compare, dense_attention, pool_elems, pseudo, scatter_into_pool, Shape,
};
use kvx_paged_attention::{Algorithm, KvPool, KvPoolMut, PagedAttention, PoolLayout, Query, FLASH_HEAD_DIMS};

const BS: usize = 16;

/// IEEE binary16 bits -> f32 (exact).
fn f16_bits_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = match (e, m) {
        (0, 0) => 0.0,
        (0, _) => m as f32 * 2f32.powi(-24),
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

/// f32 -> IEEE binary16 bits, round to nearest even (finite inputs within range; enough for the
/// reference values here, which are bounded by a few units).
fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = f32::from_bits(b & 0x7fff_ffff);
    if a < 6.103_515_6e-5 {
        // Subnormal range: multiples of 2^-24, round half to even.
        let q = a * 16_777_216.0;
        let r = q.round_ties_even() as u16;
        return sign | r;
    }
    let ab = a.to_bits();
    let e = ((ab >> 23) as i32) - 127 + 15;
    let m = ab & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn shuffled(seed: u32, blocks: usize, num_blocks: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..num_blocks as u32).collect();
    let r = pseudo(seed, num_blocks);
    for i in (1..num_blocks).rev() {
        let j = (((r[i] + 1.0) * 0.5) * (i as f32 + 1.0)) as usize % (i + 1);
        ids.swap(i, j);
    }
    ids.truncate(blocks);
    ids
}

fn median(v: &[f64]) -> f64 {
    q(v, 0.5)
}
fn q(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = p * (s.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
}

struct Pools {
    f32: CudaSlice<f32>,
    f16: CudaSlice<u16>,
    q: CudaSlice<i8>,
    s: CudaSlice<f32>,
    /// Decoded logical K/V per format: [f32, f16, int8].
    dec: [(Vec<f32>, Vec<f32>); 3],
}

fn build(
    k: &mut PagedAttention,
    stream: &Arc<CudaStream>,
    layout: &PoolLayout,
    table: &[u32],
    kk: &[f32],
    vv: &[f32],
    positions: usize,
) -> Result<Pools, String> {
    let e = |x: cudarc::driver::DriverError| x.to_string();
    let total = pool_elems(layout);
    let mut host = vec![0f32; total];
    scatter_into_pool(&mut host, layout, table, 0, positions, kk, vv);
    let f32p = stream.clone_htod(&host).map_err(e)?;
    let mut f16 = stream.alloc_zeros::<u16>(total).map_err(e)?;
    let mut qp = stream.alloc_zeros::<i8>(total).map_err(e)?;
    let mut sp = stream.alloc_zeros::<f32>(total / layout.head_dim).map_err(e)?;
    let (kd, vd) = (
        stream.clone_htod(kk).map_err(e)?,
        stream.clone_htod(vv).map_err(e)?,
    );
    k.write_kv(
        KvPoolMut::F16(&mut f16),
        layout,
        0,
        0,
        table,
        &kd.as_view(),
        &vd.as_view(),
    )
    .map_err(|x| x.to_string())?;
    k.write_kv(
        KvPoolMut::Int8 {
            q: &mut qp,
            scales: &mut sp,
        },
        layout,
        0,
        0,
        table,
        &kd.as_view(),
        &vd.as_view(),
    )
    .map_err(|x| x.to_string())?;
    // Decode the device pools back to logical order for the references.
    let (hh, hq, hs) = (
        stream.clone_dtoh(&f16).map_err(e)?,
        stream.clone_dtoh(&qp).map_err(e)?,
        stream.clone_dtoh(&sp).map_err(e)?,
    );
    let width = layout.kv_heads * layout.head_dim;
    let plane = layout.block_size * width;
    let block_elems = 2 * layout.layers * plane;
    let mut d16 = (vec![0f32; kk.len()], vec![0f32; vv.len()]);
    let mut d8 = (vec![0f32; kk.len()], vec![0f32; vv.len()]);
    for t in 0..positions {
        let base = table[t / layout.block_size] as usize * block_elems + (t % layout.block_size) * width;
        for e2 in 0..width {
            for (pl, (a, b)) in [(&mut d16.0, &mut d8.0), (&mut d16.1, &mut d8.1)]
                .into_iter()
                .enumerate()
            {
                let i = base + pl * plane + e2;
                a[t * width + e2] = f16_bits_to_f32(hh[i]);
                b[t * width + e2] = hq[i] as f32 * hs[i / layout.head_dim];
            }
        }
    }
    Ok(Pools {
        f32: f32p,
        f16,
        q: qp,
        s: sp,
        dec: [(kk.to_vec(), vv.to_vec()), d16, d8],
    })
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 0;
    while i < raw.len() {
        let key = raw[i].trim_start_matches("--").to_string();
        if key == "quick" {
            a.insert(key, String::new());
            i += 1;
        } else {
            a.insert(key, raw.get(i + 1).cloned().ok_or("missing value")?);
            i += 2;
        }
    }
    let num = |k: &str, d: usize| {
        a.get(k)
            .map_or(Ok(d), |v| v.parse().map_err(|_| format!("--{k}")))
    };
    let quick = a.contains_key("quick");
    let (rounds, iters, dev) = (
        num("rounds", 5)?.max(1),
        num("iters", 20)?.max(1),
        num("device", 0)?,
    );
    let ctx = CudaContext::new(dev).map_err(|e| e.to_string())?;
    let stream = ctx.default_stream();
    let mut k =
        PagedAttention::with_algorithm(stream.clone(), Algorithm::SplitK).map_err(|e| e.to_string())?;
    let mut kf =
        PagedAttention::with_algorithm(stream.clone(), Algorithm::SplitK).map_err(|e| e.to_string())?;
    kf.set_flash_prefill(true).map_err(|e| e.to_string())?;
    eprintln!(
        "device {dev}: {} (kernel arch {})",
        ctx.name().map_err(|e| e.to_string())?,
        k.ptx_arch()
    );

    let shapes: &[(&str, usize, usize, usize)] = &[
        ("llama-3.2-1b", 32, 8, 64),
        ("llama-3.2-3b", 24, 8, 128),
        ("llama-3.1-8b", 32, 8, 128),
    ];
    let lens: &[usize] = if quick {
        &[4096, 32_768]
    } else {
        &[4096, 16_384, 32_768, 65_536]
    };
    let mut md = String::from(
        "| model shape | positions | queries | kernel | format | median µs | IQR µs | stored K/V GB/s | max abs err |\n|---|---:|---:|---|---|---:|---:|---:|---:|\n",
    );
    let mut json = Vec::new();
    for (si, &(name, nh, kvh, d)) in shapes.iter().enumerate() {
        for &len in lens {
            let blocks = len.div_ceil(BS);
            let layout = PoolLayout {
                num_blocks: blocks + blocks / 8 + 1,
                layers: 1,
                block_size: BS,
                kv_heads: kvh,
                head_dim: d,
            };
            let table = shuffled(7 + si as u32, blocks, layout.num_blocks);
            let elems = len * kvh * d;
            let (kk, vv) = (pseudo(11 + si as u32, elems), pseudo(12 + si as u32, elems));
            let pools = build(&mut k, &stream, &layout, &table, &kk, &vv, len)?;
            for &nq in &[1usize, 512] {
                let shape = Shape {
                    n_heads: nh,
                    kv_heads: kvh,
                    head_dim: d,
                    index_pos: len - nq,
                    n: nq,
                };
                let qh: Vec<f32> = pseudo(13 + si as u32, shape.q_elems())
                    .iter()
                    .map(|x| x * 2.0)
                    .collect();
                let scale = 1.0 / (d as f32).sqrt();
                let qd = stream.clone_htod(&qh).map_err(|e| e.to_string())?;
                let mut out = stream.alloc_zeros::<f32>(qh.len()).map_err(|e| e.to_string())?;
                let query = Query {
                    layer: 0,
                    n_heads: nh,
                    index_pos: len - nq,
                    block_table: &table,
                    scale,
                };
                let mut arms: Vec<(&str, usize, bool)> = (0..3).map(|f| ("splitk", f, false)).collect();
                if nq > 1 && FLASH_HEAD_DIMS.contains(&d) {
                    arms.extend((0..3).map(|f| ("flash", f, true)));
                }
                let fname = ["f32", "f16", "int8"];
                let stored = [4.0, 2.0, 1.0 + 4.0 / d as f64];
                let mut times = vec![Vec::new(); arms.len()];
                let mut errs = vec![0f64; arms.len()];
                let launch =
                    |kern: &mut PagedAttention, f: usize, out: &mut CudaSlice<f32>| -> Result<(), String> {
                        let pool = match f {
                            0 => KvPool::F32(&pools.f32),
                            1 => KvPool::F16(&pools.f16),
                            _ => KvPool::Int8 {
                                q: &pools.q,
                                scales: &pools.s,
                            },
                        };
                        kern.forward_pool(pool, &layout, &query, &qd.as_view(), &mut out.as_view_mut())
                            .map_err(|e| e.to_string())
                    };
                // Rows checked against the CPU reference: all of a decode call, 64 spread rows
                // (first and last included) of a 512-row chunk. The full-row CPU reference for
                // 512 rows at 32K-64K positions took hours (s21/s22); the kernel GPU tests check
                // every row of their cases.
                let check_rows: Vec<usize> = if nq <= 64 {
                    (0..nq).collect()
                } else {
                    (0..64).map(|j| j * (nq - 1) / 63).collect()
                };
                let row_elems = nh * d;
                let reference = |kd: &[f32], vd: &[f32]| -> Vec<f32> {
                    let mut want = Vec::with_capacity(check_rows.len() * row_elems);
                    for &r in &check_rows {
                        let s1 = Shape {
                            n: 1,
                            index_pos: len - nq + r,
                            ..shape
                        };
                        want.extend(dense_attention(
                            &s1,
                            &qh[r * row_elems..(r + 1) * row_elems],
                            kd,
                            vd,
                            scale,
                        ));
                    }
                    want
                };
                for (ai, &(kn, f, flash)) in arms.iter().enumerate() {
                    let kern = if flash { &mut kf } else { &mut k };
                    launch(kern, f, &mut out)?;
                    let got_all = stream.clone_dtoh(&out).map_err(|e| e.to_string())?;
                    let got: Vec<f32> = check_rows
                        .iter()
                        .flat_map(|&r| got_all[r * row_elems..(r + 1) * row_elems].iter().copied())
                        .collect();
                    let (dk, dv) = &pools.dec[f];
                    let e = if flash {
                        let r = |x: &f32| f16_bits_to_f32(f32_to_f16_bits(*x));
                        let (rk, rv): (Vec<f32>, Vec<f32>) =
                            (dk.iter().map(r).collect(), dv.iter().map(r).collect());
                        let vmax = rv.iter().fold(0f32, |m, x| m.max(x.abs())) as f64;
                        compare(&got, &reference(&rk, &rv), 2e-3 * vmax, 0.0)
                    } else {
                        compare(&got, &reference(dk, dv), 1e-4 * (len as f64 / 256.0).sqrt(), 1e-3)
                    };
                    if !e.ok() {
                        return Err(format!("{name} L{len} n{nq} {kn}/{}: mismatch {e:?}", fname[f]));
                    }
                    errs[ai] = e.max_abs;
                }
                for round in 0..rounds {
                    for j in 0..arms.len() {
                        let ai = (round + j) % arms.len();
                        let (_, f, flash) = arms[ai];
                        let kern = if flash { &mut kf } else { &mut k };
                        launch(kern, f, &mut out)?;
                        let t0 = stream
                            .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                            .map_err(|e| e.to_string())?;
                        for _ in 0..iters {
                            launch(kern, f, &mut out)?;
                        }
                        let t1 = stream
                            .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                            .map_err(|e| e.to_string())?;
                        times[ai]
                            .push(t0.elapsed_ms(&t1).map_err(|e| e.to_string())? as f64 * 1e3 / iters as f64);
                    }
                }
                for (ai, &(kn, f, _)) in arms.iter().enumerate() {
                    let t = &times[ai];
                    let (m, q1, q3) = (median(t), q(t, 0.25), q(t, 0.75));
                    let bytes = (len * kvh * d * 2) as f64 * stored[f];
                    let _ = writeln!(
                        md,
                        "| {name} {nh}/{kvh} d{d} | {len} | {nq} | {kn} | {} | {m:.1} | {:.1} | {:.1} | {:.1e} |",
                        fname[f],
                        q3 - q1,
                        bytes / (m * 1e3),
                        errs[ai]
                    );
                    json.push(format!(
                        "{{\"shape\":\"{name}\",\"n_heads\":{nh},\"kv_heads\":{kvh},\"head_dim\":{d},\"positions\":{len},\"queries\":{nq},\"kernel\":\"{kn}\",\"format\":\"{}\",\"median_us\":{m},\"q1_us\":{q1},\"q3_us\":{q3},\"max_abs_err\":{}}}",
                        fname[f], errs[ai]
                    ));
                }
                eprintln!("  {name} L{len} n{nq}: done");
                // Rewrite the JSON after every case, so a run stopped by a step time limit keeps
                // the cases it finished (s23 timed out with nothing written).
                if let Some(p) = a.get("json") {
                    std::fs::write(p, format!("[\n{}\n]\n", json.join(",\n"))).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    println!("{md}");
    if let Some(p) = a.get("json") {
        std::fs::write(p, format!("[\n{}\n]\n", json.join(",\n"))).map_err(|e| e.to_string())?;
        eprintln!("wrote {p}");
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    /// The local conversions agree with kvcachex's codec (the one the write kernel is checked
    /// against) on a sweep of normal, subnormal and tie values.
    #[test]
    fn f16_helpers_match_kvcachex() {
        use kvcachex::storage::format::{f16_bits_to_f32 as kd, f32_to_f16_bits as ke};
        let mut x = -70_000.0f32;
        let mut n = 0;
        while x < 70_000.0 {
            for v in [x, x * 1e-6, x * 1e-9] {
                if v.abs() < 65_504.0 {
                    assert_eq!(super::f32_to_f16_bits(v), ke(v), "{v:e}");
                    n += 1;
                }
            }
            x += 0.37;
        }
        for h in 0..=u16::MAX {
            let (a, b) = (super::f16_bits_to_f32(h), kd(h));
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:#x}");
        }
        assert!(n > 300_000);
    }
}
