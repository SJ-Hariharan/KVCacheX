//! Paged-attention kernel correctness on a real GPU, against the independent CPU reference in
//! `kvx_paged_attention::reference` (dense attention over logical K/V; see that module).
//!
//! Build/run: `cargo test --release -p kvx-paged-attention --features gpu-tests -- --test-threads=1`
//! from `integrations/candle`. These tests FAIL when no CUDA device is usable; they never skip.
//! Select a device with `KVX_CUDA_DEVICE`. If `KVX_RESULTS_DIR` is set, per-case error
//! statistics are appended to `$KVX_RESULTS_DIR/kernel-accuracy.jsonl`.
//!
//! Every pool element the kernel must not read is NaN, so an out-of-sequence read (wrong block,
//! slot past the causal boundary, wrong layer) shows up as a non-finite output.
#![cfg(feature = "gpu-tests")]

use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kvx_paged_attention::reference::suite::{
    atol_for, full_prefill_cases, head_config_sweep, inputs, long_context_cases, Case, Inputs, LAYER, LAYERS,
};
use kvx_paged_attention::reference::{
    compare, dense_attention, pool_elems, pseudo, scatter_into_pool, ErrorStats, Shape, ATOL, RTOL,
};
use kvx_paged_attention::{Algorithm, Error, PagedAttention, PoolLayout, Query, MAX_CONTEXT};

fn ordinal() -> usize {
    std::env::var("KVX_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

/// A stream on the selected device, or a panic with an explicit message (tests fail, not skip).
fn gpu() -> Arc<CudaStream> {
    let r = catch_unwind(AssertUnwindSafe(|| {
        CudaContext::new(ordinal()).map(|ctx| ctx.default_stream())
    }));
    match r {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => panic!(
            "GPU tests were requested (--features gpu-tests) but CUDA device {} is unusable: {e}",
            ordinal()
        ),
        Err(_) => panic!(
            "GPU tests were requested (--features gpu-tests) but the CUDA driver library could not be loaded"
        ),
    }
}

fn kernel(stream: &Arc<CudaStream>) -> PagedAttention {
    PagedAttention::new(stream.clone())
        .unwrap_or_else(|e| panic!("compiling/loading the kernel (NVRTC): {e}"))
}

/// The split-K kernel, with a fixed chunk (positions per split) or the automatic plan.
fn splitk(stream: &Arc<CudaStream>, chunk: Option<usize>) -> PagedAttention {
    let mut k = PagedAttention::with_algorithm(stream.clone(), Algorithm::SplitK)
        .unwrap_or_else(|e| panic!("compiling/loading the split-K kernels (NVRTC): {e}"));
    k.set_split_chunk(chunk);
    k
}

fn record(test: &str, label: &str, positions: usize, e: &ErrorStats) {
    let Some(dir) = std::env::var_os("KVX_RESULTS_DIR") else {
        return;
    };
    let path = std::path::Path::new(&dir).join("kernel-accuracy.jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open kernel-accuracy.jsonl");
    writeln!(
        f,
        "{{\"test\":\"{test}\",\"case\":\"{label}\",\"positions\":{positions},\"max_abs\":{:e},\"max_rel\":{:e},\"non_finite\":{},\"violations\":{},\"elems\":{},\"pass\":{}}}",
        e.max_abs, e.max_rel, e.non_finite, e.violations, e.elems, e.ok()
    )
    .expect("write kernel-accuracy.jsonl");
}

fn launch(
    kernel: &mut PagedAttention,
    stream: &Arc<CudaStream>,
    pool: &CudaSlice<f32>,
    x: &Inputs,
    table: &[u32],
    scale: f32,
) -> Result<Vec<f32>, Error> {
    let q = stream.clone_htod(&x.q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(x.q.len()).unwrap();
    let query = Query {
        layer: LAYER,
        n_heads: x.shape.n_heads,
        index_pos: x.shape.index_pos,
        block_table: table,
        scale,
    };
    kernel.forward(pool, &x.layout, &query, &q.as_view(), &mut out.as_view_mut())?;
    Ok(stream.clone_dtoh(&out).unwrap())
}

fn check(kernel: &mut PagedAttention, stream: &Arc<CudaStream>, test: &str, c: &Case) -> ErrorStats {
    let x = inputs(c);
    let pool = stream.clone_htod(&x.host_pool).unwrap();
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let got =
        launch(kernel, stream, &pool, &x, &x.table, scale).unwrap_or_else(|e| panic!("{}: {e}", c.label()));
    let want = dense_attention(&x.shape, &x.q, &x.k, &x.v, scale);
    let e = compare(&got, &want, atol_for(x.shape.positions()), RTOL);
    record(test, &c.label(), x.shape.positions(), &e);
    e
}

fn assert_all(kernel: &mut PagedAttention, stream: &Arc<CudaStream>, test: &str, cases: &[Case]) {
    let mut worst = (0f64, String::new());
    let mut failures = Vec::new();
    for c in cases {
        let e = check(kernel, stream, test, c);
        if e.max_abs > worst.0 {
            worst = (e.max_abs, c.label());
        }
        if !e.ok() {
            failures.push(format!("{}: {e:?}", c.label()));
        }
    }
    println!(
        "{test}: {} cases, {} failed; worst max |diff| {:e} ({})",
        cases.len(),
        failures.len(),
        worst.0,
        worst.1
    );
    assert!(
        failures.is_empty(),
        "{test}: {} failing cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn device_and_kernel_architecture_are_reported() {
    let stream = gpu();
    let ctx = stream.context();
    let (ma, mi) = ctx.compute_capability().unwrap();
    let k = kernel(&stream);
    println!(
        "device {}: {} (cc {ma}.{mi}); kernel compiled for {}",
        ordinal(),
        ctx.name().unwrap(),
        k.ptx_arch()
    );
    assert!(k.ptx_arch().starts_with("compute_"));
}

#[test]
fn mha_gqa_mqa_across_head_dims_block_sizes_and_boundaries() {
    let stream = gpu();
    let mut k = kernel(&stream);
    assert_all(&mut k, &stream, "mha_gqa_mqa", &head_config_sweep());
}

#[test]
fn full_prefill_from_position_zero() {
    let stream = gpu();
    let mut k = kernel(&stream);
    assert_all(&mut k, &stream, "full_prefill", &full_prefill_cases());
}

#[test]
fn long_contexts_up_to_the_supported_maximum() {
    let stream = gpu();
    let mut k = kernel(&stream);
    assert_all(&mut k, &stream, "long_context", &long_context_cases());
}

#[test]
fn context_beyond_the_maximum_is_rejected_before_launch() {
    let stream = gpu();
    let mut k = kernel(&stream);
    for (index_pos, n) in [(MAX_CONTEXT, 1usize), (MAX_CONTEXT - 1, 2)] {
        let c = Case {
            n_heads: 2,
            kv_heads: 1,
            head_dim: 8,
            block_size: 16,
            index_pos,
            n,
            q_scale: 1.0,
            seed: 300,
        };
        let x = inputs(&c);
        let pool = stream.clone_htod(&x.host_pool).unwrap();
        let r = launch(&mut k, &stream, &pool, &x, &x.table, 0.3);
        assert!(
            matches!(r, Err(Error::Invalid(ref m)) if m.contains("exceed")),
            "{} positions must be rejected, got {r:?}",
            index_pos + n
        );
    }
    // The stream and kernel remain usable.
    let ok = Case {
        n_heads: 2,
        kv_heads: 1,
        head_dim: 8,
        block_size: 16,
        index_pos: 9,
        n: 1,
        q_scale: 1.0,
        seed: 301,
    };
    assert!(check(&mut k, &stream, "beyond_max", &ok).ok());
    stream.synchronize().unwrap();
}

#[test]
fn shared_prefix_blocks_and_divergent_tails() {
    // Two sequences share their first three blocks (as after a prefix-cache hit or a fork) and
    // have different tail blocks. Each output must match the reference over its own K/V.
    let stream = gpu();
    let mut k = kernel(&stream);
    let (n_heads, kv_heads, hd, bs) = (8usize, 2usize, 32usize, 8usize);
    let (shared, len) = (3 * bs, 3 * bs + 5);
    let layout = PoolLayout {
        num_blocks: 12,
        layers: LAYERS,
        block_size: bs,
        kv_heads,
        head_dim: hd,
    };
    let shape = Shape {
        n_heads,
        kv_heads,
        head_dim: hd,
        index_pos: len - 2,
        n: 2,
    };
    let base_k = pseudo(400, len * kv_heads * hd);
    let base_v = pseudo(401, len * kv_heads * hd);
    let tail = |seed| {
        let mut x = base_k[..shared * kv_heads * hd].to_vec();
        x.extend(pseudo(seed, (len - shared) * kv_heads * hd));
        x
    };
    let (ka, kb) = (base_k.clone(), tail(402));
    let (va, vb) = (base_v.clone(), {
        let mut x = base_v[..shared * kv_heads * hd].to_vec();
        x.extend(pseudo(403, (len - shared) * kv_heads * hd));
        x
    });
    let (ta, tb) = (vec![9u32, 2, 6, 4], vec![9u32, 2, 6, 11]);
    let mut host = vec![f32::NAN; pool_elems(&layout)];
    scatter_into_pool(&mut host, &layout, &ta, LAYER, len, &ka, &va);
    scatter_into_pool(&mut host, &layout, &tb, LAYER, len, &kb, &vb);
    let pool = stream.clone_htod(&host).unwrap();
    let q = pseudo(404, shape.q_elems());
    let scale = 1.0 / (hd as f32).sqrt();
    for (name, table, kk, vv) in [
        ("a", &ta, &ka, &va),
        ("b", &tb, &kb, &vb),
        ("a again", &ta, &ka, &va),
    ] {
        let x = Inputs {
            layout,
            shape,
            table: table.clone(),
            host_pool: Vec::new(),
            q: q.clone(),
            k: kk.clone(),
            v: vv.clone(),
        };
        let got = launch(&mut k, &stream, &pool, &x, table, scale).unwrap();
        let want = dense_attention(&shape, &q, kk, vv, scale);
        let e = compare(&got, &want, ATOL, RTOL);
        record("shared_prefix", name, len, &e);
        assert!(e.ok(), "sequence {name}: {e:?}");
    }
}

#[test]
fn alternating_block_tables_are_never_served_from_a_stale_cache() {
    // The wrapper skips re-uploading an unchanged table. Alternating tables of equal length
    // (and a shorter table that is a prefix of a longer one) must still give correct results.
    let stream = gpu();
    let mut k = kernel(&stream);
    let c = Case {
        n_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        block_size: 4,
        index_pos: 13,
        n: 1,
        q_scale: 2.0,
        seed: 500,
    };
    let x = inputs(&c);
    // A second copy of the same logical data under a different table in a larger pool.
    let layout2 = PoolLayout {
        num_blocks: 2 * x.layout.num_blocks,
        ..x.layout
    };
    let blocks = x.shape.positions().div_ceil(c.block_size);
    let t2: Vec<u32> = (0..blocks as u32)
        .map(|b| layout2.num_blocks as u32 - 1 - b)
        .collect();
    let mut host2 = vec![f32::NAN; pool_elems(&layout2)];
    scatter_into_pool(
        &mut host2,
        &layout2,
        &x.table,
        LAYER,
        x.shape.positions(),
        &x.k,
        &x.v,
    );
    scatter_into_pool(&mut host2, &layout2, &t2, LAYER, x.shape.positions(), &x.k, &x.v);
    let pool = stream.clone_htod(&host2).unwrap();
    let x2 = Inputs { layout: layout2, ..x };
    let scale = 0.4;
    let want = dense_attention(&x2.shape, &x2.q, &x2.k, &x2.v, scale);
    for round in 0..6 {
        let table = if round % 2 == 0 { &x2.table } else { &t2 };
        let got = launch(&mut k, &stream, &pool, &x2, table, scale).unwrap();
        let e = compare(&got, &want, ATOL, RTOL);
        assert!(e.ok(), "round {round}: {e:?}");
    }
    // Shorter query over a prefix of the table, then the full one again.
    let short = Inputs {
        shape: Shape {
            index_pos: 5,
            ..x2.shape
        },
        ..Inputs {
            host_pool: Vec::new(),
            table: x2.table.clone(),
            q: x2.q.clone(),
            k: x2.k.clone(),
            v: x2.v.clone(),
            ..x2
        }
    };
    let got = launch(&mut k, &stream, &pool, &short, &t2, scale).unwrap();
    let e = compare(
        &got,
        &dense_attention(&short.shape, &short.q, &short.k, &short.v, scale),
        ATOL,
        RTOL,
    );
    assert!(e.ok(), "short prefix: {e:?}");
    let got = launch(&mut k, &stream, &pool, &x2, &x2.table, scale).unwrap();
    assert!(compare(&got, &want, ATOL, RTOL).ok(), "full table after short");
}

#[test]
fn numerical_edge_cases() {
    let stream = gpu();
    let mut k = kernel(&stream);
    edge_cases(&mut k, &stream);
}

fn edge_cases(k: &mut PagedAttention, stream: &Arc<CudaStream>) {
    let stream = stream.clone();
    let base = Case {
        n_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        block_size: 16,
        index_pos: 40,
        n: 2,
        q_scale: 1.0,
        seed: 600,
    };
    // Zero queries: uniform weights, the output is the mean of V.
    let e = check(k, &stream, "edge", &Case { q_scale: 0.0, ..base });
    assert!(e.ok(), "q = 0: {e:?}");
    // Very large logits (|score| up to ~1e3): softmax must stay finite (max subtraction).
    let x = inputs(&Case {
        q_scale: 120.0,
        ..base
    });
    let pool = stream.clone_htod(&x.host_pool).unwrap();
    let got = launch(k, &stream, &pool, &x, &x.table, 1.0 / 8.0).unwrap();
    let want = dense_attention(&x.shape, &x.q, &x.k, &x.v, 1.0 / 8.0);
    let e = compare(&got, &want, 1e-4, 1e-3);
    record("edge", "large logits", x.shape.positions(), &e);
    assert_eq!(e.non_finite, 0, "large logits produced non-finite output");
    assert!(e.ok(), "large logits: {e:?}");
    // Scale 0: uniform weights regardless of q.
    let got = launch(k, &stream, &pool, &x, &x.table, 0.0).unwrap();
    let e = compare(
        &got,
        &dense_attention(&x.shape, &x.q, &x.k, &x.v, 0.0),
        ATOL,
        RTOL,
    );
    assert!(e.ok(), "scale 0: {e:?}");
    // Large-magnitude V (1e20): averaging must not overflow.
    let mut big = inputs(&base);
    for x in big.k.iter_mut().chain(big.v.iter_mut()) {
        *x *= 1e20;
    }
    big.q.iter_mut().for_each(|x| *x *= 1e-20);
    let mut host = vec![f32::NAN; pool_elems(&big.layout)];
    scatter_into_pool(
        &mut host,
        &big.layout,
        &big.table,
        LAYER,
        big.shape.positions(),
        &big.k,
        &big.v,
    );
    let pool = stream.clone_htod(&host).unwrap();
    let got = launch(k, &stream, &pool, &big, &big.table, 0.125).unwrap();
    let want = dense_attention(&big.shape, &big.q, &big.k, &big.v, 0.125);
    let e = compare(&got, &want, 0.0, 1e-4);
    assert_eq!(e.non_finite, 0, "large V produced non-finite output");
    assert!(e.max_rel < 1e-3, "large V: {e:?}");
    // A non-finite scale is rejected before launch.
    assert!(matches!(
        launch(k, &stream, &pool, &big, &big.table, f32::NAN),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn invalid_arguments_are_rejected_before_launch() {
    let stream = gpu();
    let mut k = kernel(&stream);
    let c = Case {
        n_heads: 4,
        kv_heads: 2,
        head_dim: 8,
        block_size: 4,
        index_pos: 6,
        n: 2,
        q_scale: 1.0,
        seed: 700,
    };
    let x = inputs(&c);
    let pool = stream.clone_htod(&x.host_pool).unwrap();
    let short_pool = stream.alloc_zeros::<f32>(x.host_pool.len() - 1).unwrap();
    let q = stream.clone_htod(&x.q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(x.q.len()).unwrap();
    let ok = Query {
        layer: LAYER,
        n_heads: 4,
        index_pos: 6,
        block_table: &x.table,
        scale: 0.5,
    };
    k.forward(&pool, &x.layout, &ok, &q.as_view(), &mut out.as_view_mut())
        .unwrap();
    let out_of_pool = [x.layout.num_blocks as u32, 0];
    let bad: Vec<(&str, Query)> = vec![
        ("layer out of range", Query { layer: LAYERS, ..ok }),
        ("n_heads not a multiple of kv_heads", Query { n_heads: 3, ..ok }),
        ("n_heads zero", Query { n_heads: 0, ..ok }),
        (
            "table too short",
            Query {
                block_table: &x.table[..1],
                ..ok
            },
        ),
        (
            "block id outside the pool",
            Query {
                block_table: &out_of_pool,
                ..ok
            },
        ),
        (
            "infinite scale",
            Query {
                scale: f32::INFINITY,
                ..ok
            },
        ),
    ];
    for (what, query) in bad {
        let r = k.forward(&pool, &x.layout, &query, &q.as_view(), &mut out.as_view_mut());
        assert!(matches!(r, Err(Error::Invalid(_))), "{what}: got {r:?}");
    }
    let r = k.forward(&short_pool, &x.layout, &ok, &q.as_view(), &mut out.as_view_mut());
    assert!(matches!(r, Err(Error::Invalid(_))), "pool length mismatch: {r:?}");
    let mut short_out = stream.alloc_zeros::<f32>(x.q.len() - 1).unwrap();
    let r = k.forward(&pool, &x.layout, &ok, &q.as_view(), &mut short_out.as_view_mut());
    assert!(matches!(r, Err(Error::Invalid(_))), "out length mismatch: {r:?}");
    let zero_dim = PoolLayout {
        head_dim: 0,
        ..x.layout
    };
    let r = k.forward(&pool, &zero_dim, &ok, &q.as_view(), &mut out.as_view_mut());
    assert!(matches!(r, Err(Error::Invalid(_))), "zero head_dim: {r:?}");
    // Still usable.
    k.forward(&pool, &x.layout, &ok, &q.as_view(), &mut out.as_view_mut())
        .unwrap();
    stream.synchronize().unwrap();
}

// ---- Split-K kernel (Algorithm::SplitK): the same suites, forced chunkings, beyond the
// reference kernel's context ceiling, and agreement with the reference kernel. ----

#[test]
fn splitk_mha_gqa_mqa_and_prefill_for_several_chunkings() {
    let stream = gpu();
    for chunk in [None, Some(1), Some(7), Some(64)] {
        let mut k = splitk(&stream, chunk);
        let t = format!("splitk_{chunk:?}");
        assert_all(&mut k, &stream, &format!("{t}_mha_gqa_mqa"), &head_config_sweep());
        assert_all(
            &mut k,
            &stream,
            &format!("{t}_full_prefill"),
            &full_prefill_cases(),
        );
    }
}

#[test]
fn splitk_long_contexts_including_beyond_the_reference_limit() {
    let stream = gpu();
    for chunk in [None, Some(512)] {
        let mut k = splitk(&stream, chunk);
        assert_all(
            &mut k,
            &stream,
            &format!("splitk_{chunk:?}_long"),
            &long_context_cases(),
        );
    }
    let mut cases = Vec::new();
    for (i, len) in [MAX_CONTEXT + 1, 20_000, 65_537].into_iter().enumerate() {
        for (n_heads, kv_heads, n) in [(15, 5, 1), (8, 2, 2), (32, 8, 1)] {
            cases.push(Case {
                n_heads,
                kv_heads,
                head_dim: 64,
                block_size: 16,
                index_pos: len - n,
                n,
                q_scale: 2.0,
                seed: 700 + i as u32,
            });
        }
    }
    let mut k = splitk(&stream, None);
    assert_all(&mut k, &stream, "splitk_beyond_reference_limit", &cases);
}

#[test]
fn splitk_numerical_edge_cases() {
    let stream = gpu();
    for chunk in [None, Some(5)] {
        let mut k = splitk(&stream, chunk);
        edge_cases(&mut k, &stream);
    }
}

#[test]
fn splitk_agrees_with_the_reference_kernel() {
    // The reference kernel is the oracle: both run on the same inputs and must agree within the
    // same tolerance used against the CPU reference.
    let stream = gpu();
    let mut r = kernel(&stream);
    let mut s = splitk(&stream, None);
    let mut worst = 0f64;
    for c in head_config_sweep().iter().chain(long_context_cases().iter()) {
        let x = inputs(c);
        let pool = stream.clone_htod(&x.host_pool).unwrap();
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let a = launch(&mut r, &stream, &pool, &x, &x.table, scale).unwrap();
        let b = launch(&mut s, &stream, &pool, &x, &x.table, scale).unwrap();
        let e = compare(&b, &a, atol_for(x.shape.positions()), RTOL);
        record("splitk_vs_reference", &c.label(), x.shape.positions(), &e);
        worst = worst.max(e.max_abs);
        assert!(e.ok(), "{}: split-K vs reference kernel {e:?}", c.label());
    }
    println!("splitk_vs_reference: worst max |diff| {worst:e}");
}

#[test]
fn splitk_rejects_head_dims_above_its_limit() {
    let stream = gpu();
    let mut k = splitk(&stream, None);
    let c = Case {
        n_heads: 2,
        kv_heads: 1,
        head_dim: kvx_paged_attention::SPLITK_MAX_HEAD_DIM + 8,
        block_size: 16,
        index_pos: 3,
        n: 1,
        q_scale: 1.0,
        seed: 800,
    };
    let x = inputs(&c);
    let pool = stream.clone_htod(&x.host_pool).unwrap();
    let r = launch(&mut k, &stream, &pool, &x, &x.table, 0.1);
    assert!(
        matches!(r, Err(Error::Invalid(ref m)) if m.contains("head_dim")),
        "{r:?}"
    );
}

// ---- f16 / int8 pools (2026-12-16): device write kernels + fused-dequantization split-K ----

use kvcachex::storage::format::{encode_int8, f16_bits_to_f32, f32_to_f16_bits};
use kvx_paged_attention::{KvPool, KvPoolMut, FLASH_HEAD_DIMS};

/// Decoded logical K and V, then the f16 payload, the int8 payload and the int8 scales (the
/// buffers of the other format are one-element placeholders).
type BuiltPool = (Vec<f32>, Vec<f32>, CudaSlice<u16>, CudaSlice<i8>, CudaSlice<f32>);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fmt {
    F16,
    I8,
}

/// Builds an f16 or int8 pool for case `x` by writing its logical K/V with `write_kv` from the
/// device (two calls: a prefix, then the rest), checks every written element bit for bit against
/// KVCacheX's host codec and every other element for the poison value, and returns the decoded
/// logical K/V (what attention must see) plus the device buffers.
fn build_pool(k: &mut PagedAttention, stream: &Arc<CudaStream>, x: &Inputs, fmt: Fmt) -> BuiltPool {
    let l = x.layout;
    let total = pool_elems(&l);
    let (hd, width) = (l.head_dim, l.kv_heads * l.head_dim);
    let positions = x.shape.positions();
    let mut ph = stream
        .clone_htod(&vec![0x7e00u16; if fmt == Fmt::F16 { total } else { 1 }])
        .unwrap();
    let mut pq = stream
        .clone_htod(&vec![-128i8; if fmt == Fmt::I8 { total } else { 1 }])
        .unwrap();
    let mut ps = stream
        .clone_htod(&vec![f32::NAN; if fmt == Fmt::I8 { total / hd } else { 1 }])
        .unwrap();
    let cut = positions / 2;
    for (p0, cnt) in [(0, cut), (cut, positions - cut)] {
        if cnt == 0 {
            continue;
        }
        let kd = stream.clone_htod(&x.k[p0 * width..(p0 + cnt) * width]).unwrap();
        let vd = stream.clone_htod(&x.v[p0 * width..(p0 + cnt) * width]).unwrap();
        let pool = match fmt {
            Fmt::F16 => KvPoolMut::F16(&mut ph),
            Fmt::I8 => KvPoolMut::Int8 {
                q: &mut pq,
                scales: &mut ps,
            },
        };
        k.write_kv(pool, &l, LAYER, p0, &x.table, &kd.as_view(), &vd.as_view())
            .unwrap_or_else(|e| panic!("write_kv: {e}"));
    }
    let (h_ph, h_pq, h_ps) = (
        stream.clone_dtoh(&ph).unwrap(),
        stream.clone_dtoh(&pq).unwrap(),
        stream.clone_dtoh(&ps).unwrap(),
    );
    let plane = l.block_size * width;
    let block_elems = 2 * l.layers * plane;
    let mut written = vec![false; total];
    let (mut kd, mut vd) = (vec![0f32; positions * width], vec![0f32; positions * width]);
    for t in 0..positions {
        let base = x.table[t / l.block_size] as usize * block_elems + (t % l.block_size) * width;
        for (which, (src, dec)) in [(&x.k, &mut kd), (&x.v, &mut vd)].into_iter().enumerate() {
            let pb = base + (2 * LAYER + which) * plane;
            let s = &src[t * width..(t + 1) * width];
            match fmt {
                Fmt::F16 => {
                    for e in 0..width {
                        assert_eq!(h_ph[pb + e], f32_to_f16_bits(s[e]), "f16 bits t {t} e {e}");
                        dec[t * width + e] = f16_bits_to_f32(h_ph[pb + e]);
                        written[pb + e] = true;
                    }
                }
                Fmt::I8 => {
                    let mut wq = vec![0i8; width];
                    let mut ws = vec![0f32; l.kv_heads];
                    encode_int8(s, &mut wq, &mut ws, hd);
                    for h in 0..l.kv_heads {
                        let sv = (pb + h * hd) / hd;
                        assert_eq!(h_ps[sv].to_bits(), ws[h].to_bits(), "int8 scale t {t} head {h}");
                        for e in 0..hd {
                            assert_eq!(
                                h_pq[pb + h * hd + e],
                                wq[h * hd + e],
                                "int8 q t {t} head {h} e {e}"
                            );
                            dec[t * width + h * hd + e] = h_pq[pb + h * hd + e] as f32 * h_ps[sv];
                            written[pb + h * hd + e] = true;
                        }
                    }
                }
            }
        }
    }
    for (i, w) in written.iter().enumerate() {
        if *w {
            continue;
        }
        match fmt {
            Fmt::F16 => assert_eq!(
                h_ph[i], 0x7e00,
                "f16 element {i} outside the written slots changed"
            ),
            Fmt::I8 => {
                assert_eq!(
                    h_pq[i], -128,
                    "int8 element {i} outside the written slots changed"
                );
                if i % hd == 0 {
                    assert!(
                        h_ps[i / hd].is_nan(),
                        "int8 scale {} outside the written slots changed",
                        i / hd
                    );
                }
            }
        }
    }
    (kd, vd, ph, pq, ps)
}

fn check_format(
    k: &mut PagedAttention,
    stream: &Arc<CudaStream>,
    test: &str,
    c: &Case,
    fmt: Fmt,
) -> ErrorStats {
    let mut x = inputs(c);
    // One head vector so small that both formats store zeros.
    x.k[..c.head_dim].iter_mut().for_each(|k| *k *= 1e-37);
    let (kd, vd, ph, pq, ps) = build_pool(k, stream, &x, fmt);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let q = stream.clone_htod(&x.q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(x.q.len()).unwrap();
    let query = Query {
        layer: LAYER,
        n_heads: x.shape.n_heads,
        index_pos: x.shape.index_pos,
        block_table: &x.table,
        scale,
    };
    let pool = match fmt {
        Fmt::F16 => KvPool::F16(&ph),
        Fmt::I8 => KvPool::Int8 { q: &pq, scales: &ps },
    };
    k.forward_pool(pool, &x.layout, &query, &q.as_view(), &mut out.as_view_mut())
        .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
    let got = stream.clone_dtoh(&out).unwrap();
    // The reference attends over the DECODED values, so only the kernel's arithmetic is judged,
    // with the same tolerance as the f32 tests; the format's own error is reported separately.
    let want = dense_attention(&x.shape, &x.q, &kd, &vd, scale);
    let e = compare(&got, &want, atol_for(x.shape.positions()), RTOL);
    record(test, &format!("{}_{fmt:?}", c.label()), x.shape.positions(), &e);
    e
}

fn assert_all_format(k: &mut PagedAttention, stream: &Arc<CudaStream>, test: &str, cases: &[Case], fmt: Fmt) {
    let mut failures = Vec::new();
    let mut worst = 0f64;
    for c in cases {
        let e = check_format(k, stream, test, c, fmt);
        worst = worst.max(e.max_abs);
        if !e.ok() {
            failures.push(format!("{}: {e:?}", c.label()));
        }
    }
    println!(
        "{test} {fmt:?}: {} cases, {} failed; worst max |diff| {worst:e}",
        cases.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{test} {fmt:?}: failing cases:\n{}",
        failures.join("\n")
    );
}

#[test]
fn f16_and_int8_pools_write_bit_exact_and_attend_like_the_reference() {
    let stream = gpu();
    for fmt in [Fmt::F16, Fmt::I8] {
        for chunk in [None, Some(7)] {
            let mut k = splitk(&stream, chunk);
            let t = format!("splitk_{chunk:?}");
            assert_all_format(
                &mut k,
                &stream,
                &format!("{t}_mha_gqa_mqa"),
                &head_config_sweep(),
                fmt,
            );
            assert_all_format(
                &mut k,
                &stream,
                &format!("{t}_full_prefill"),
                &full_prefill_cases(),
                fmt,
            );
        }
    }
}

#[test]
fn f16_and_int8_pools_at_long_contexts() {
    let stream = gpu();
    let mut cases = Vec::new();
    for (i, len) in [4096, 32_769, 65_537].into_iter().enumerate() {
        for (n_heads, kv_heads, head_dim) in [(32, 8, 64), (24, 8, 128), (32, 8, 128)] {
            cases.push(Case {
                n_heads,
                kv_heads,
                head_dim,
                block_size: 16,
                index_pos: len - 1,
                n: 1,
                q_scale: 2.0,
                seed: 900 + i as u32,
            });
        }
    }
    let mut k = splitk(&stream, None);
    for fmt in [Fmt::F16, Fmt::I8] {
        assert_all_format(&mut k, &stream, "formats_long", &cases, fmt);
    }
}

#[test]
fn format_pools_are_rejected_by_the_reference_kernel_and_checked_for_size() {
    let stream = gpu();
    let c = head_config_sweep()[0];
    let x = inputs(&c);
    let total = pool_elems(&x.layout);
    let ph = stream.alloc_zeros::<u16>(total).unwrap();
    let short = stream.alloc_zeros::<u16>(total - 1).unwrap();
    let q = stream.clone_htod(&x.q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(x.q.len()).unwrap();
    let query = Query {
        layer: LAYER,
        n_heads: x.shape.n_heads,
        index_pos: x.shape.index_pos,
        block_table: &x.table,
        scale: 1.0,
    };
    let mut reference = kernel(&stream);
    assert!(matches!(
        reference.forward_pool(
            KvPool::F16(&ph),
            &x.layout,
            &query,
            &q.as_view(),
            &mut out.as_view_mut()
        ),
        Err(Error::Invalid(_))
    ));
    let mut sk = splitk(&stream, None);
    assert!(matches!(
        sk.forward_pool(
            KvPool::F16(&short),
            &x.layout,
            &query,
            &q.as_view(),
            &mut out.as_view_mut()
        ),
        Err(Error::Invalid(_))
    ));
    let pq = stream.alloc_zeros::<i8>(total).unwrap();
    let few = stream.alloc_zeros::<f32>(total / x.layout.head_dim - 1).unwrap();
    assert!(matches!(
        sk.forward_pool(
            KvPool::Int8 { q: &pq, scales: &few },
            &x.layout,
            &query,
            &q.as_view(),
            &mut out.as_view_mut()
        ),
        Err(Error::Invalid(_))
    ));
}

// ---- Paged flash prefill (kernel_flash.cu; opt-in via set_flash_prefill) ----

fn h16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// Flash prefill vs the dense reference over the K/V values its tiles hold (the stored values
/// decoded and rounded to f16). Bound fixed before any GPU run: 2e-3 x max|V| absolute, the bound
/// MiniInfer's flash prefill uses (f16 rounding of Q and of the probabilities is not modelled by
/// the reference and is covered by it), no relative term.
fn check_flash(
    k: &mut PagedAttention,
    stream: &Arc<CudaStream>,
    test: &str,
    c: &Case,
    fmt: Option<Fmt>,
) -> ErrorStats {
    let x = inputs(c);
    let (kd, vd, f32_pool, ph, pq, ps) = match fmt {
        None => {
            let p = stream.clone_htod(&x.host_pool).unwrap();
            let one_h = stream.alloc_zeros::<u16>(1).unwrap();
            let one_q = stream.alloc_zeros::<i8>(1).unwrap();
            let one_s = stream.alloc_zeros::<f32>(1).unwrap();
            (x.k.clone(), x.v.clone(), Some(p), one_h, one_q, one_s)
        }
        Some(f) => {
            let (kd, vd, ph, pq, ps) = build_pool(k, stream, &x, f);
            (kd, vd, None, ph, pq, ps)
        }
    };
    let (kr, vr): (Vec<f32>, Vec<f32>) = (
        kd.iter().map(|&a| h16(a)).collect(),
        vd.iter().map(|&a| h16(a)).collect(),
    );
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let q = stream.clone_htod(&x.q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(x.q.len()).unwrap();
    let query = Query {
        layer: LAYER,
        n_heads: x.shape.n_heads,
        index_pos: x.shape.index_pos,
        block_table: &x.table,
        scale,
    };
    let pool = match (fmt, &f32_pool) {
        (None, Some(p)) => KvPool::F32(p),
        (Some(Fmt::F16), _) => KvPool::F16(&ph),
        (Some(Fmt::I8), _) => KvPool::Int8 { q: &pq, scales: &ps },
        _ => unreachable!(),
    };
    let before = k.flash_calls();
    k.forward_pool(pool, &x.layout, &query, &q.as_view(), &mut out.as_view_mut())
        .unwrap_or_else(|e| panic!("{}: {e}", c.label()));
    assert_eq!(
        k.flash_calls(),
        before + 1,
        "{}: the flash kernel did not run",
        c.label()
    );
    let got = stream.clone_dtoh(&out).unwrap();
    let want = dense_attention(&x.shape, &x.q, &kr, &vr, scale);
    let vmax = vr.iter().fold(0f32, |m, a| m.max(a.abs())) as f64;
    let e = compare(&got, &want, 2e-3 * vmax, 0.0);
    record(test, &format!("{}_{fmt:?}", c.label()), x.shape.positions(), &e);
    e
}

#[test]
fn flash_prefill_over_f32_f16_int8_pools_matches_the_reference() {
    let stream = gpu();
    let mut k = splitk(&stream, None);
    k.set_flash_prefill(true).expect("flash prefill (sm_75+)");
    let mut cases: Vec<Case> = head_config_sweep()
        .into_iter()
        .chain(full_prefill_cases())
        .filter(|c| FLASH_HEAD_DIMS.contains(&c.head_dim) && c.n > 1)
        .collect();
    for (i, (n_heads, kv_heads, head_dim, index_pos, n)) in [
        (32, 8, 64, 4000, 512),
        (24, 8, 128, 0, 1024),
        (32, 8, 128, 2047, 129),
        (32, 8, 128, 16_000, 64),
    ]
    .into_iter()
    .enumerate()
    {
        cases.push(Case {
            n_heads,
            kv_heads,
            head_dim,
            block_size: 16,
            index_pos,
            n,
            q_scale: 2.0,
            seed: 1200 + i as u32,
        });
    }
    assert!(cases.len() > 20, "too few flash cases selected");
    for fmt in [None, Some(Fmt::F16), Some(Fmt::I8)] {
        let mut failures = Vec::new();
        let mut worst = 0f64;
        for c in &cases {
            let e = check_flash(&mut k, &stream, "flash_prefill", c, fmt);
            worst = worst.max(e.max_abs);
            if !e.ok() {
                failures.push(format!("{}: {e:?}", c.label()));
            }
        }
        println!(
            "flash_prefill {fmt:?}: {} cases, {} failed; worst max |diff| {worst:e}",
            cases.len(),
            failures.len()
        );
        assert!(
            failures.is_empty(),
            "flash {fmt:?}: failing cases:\n{}",
            failures.join("\n")
        );
    }
    // Decode-sized calls keep using split-K.
    let c = Case { n: 1, ..cases[0] };
    let before = k.flash_calls();
    let e = check_format(&mut k, &stream, "flash_off_for_decode", &c, Fmt::F16);
    assert!(e.ok(), "{e:?}");
    assert_eq!(k.flash_calls(), before, "a one-row call ran the flash kernel");
}
