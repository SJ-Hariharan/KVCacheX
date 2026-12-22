//! Batched paged decode (`BatchDecoder`) on a real GPU, differentially against the single-sequence
//! kernels it replaces (`PagedAttention` split-K + `write_kv`), for f32, f16 and int8 pools.
//!
//! For each case: a pool is filled with every sequence's past positions (per sequence, through the
//! single-sequence write path, so shared prefix pages are written once), then
//!   1. the new rows are written by BOTH paths into two copies of the pool, which must be
//!      bit-identical afterwards (f32 copies; f16 / int8 via the single-sequence `write_kv`);
//!   2. every sequence's row is attended by the batched kernel and by the single-sequence split-K
//!      kernel; they must agree to 1e-4 · max|V| + 1e-4 · |x| (different summation order only).
//!
//! Build/run (from `integrations/candle`):
//!   cargo test --release -p kvx-paged-attention --features gpu-tests --test batch_gpu -- --test-threads=1
//! FAILS (never skips) without a usable CUDA device.
#![cfg(feature = "gpu-tests")]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kvx_paged_attention::batch::{BatchDecoder, BatchSeq};
use kvx_paged_attention::reference::pseudo;
use kvx_paged_attention::{Algorithm, KvPool, KvPoolMut, PagedAttention, PoolLayout, Query};

fn gpu() -> Arc<CudaStream> {
    let ord = std::env::var("KVX_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    match catch_unwind(AssertUnwindSafe(|| {
        CudaContext::new(ord).map(|c| c.default_stream())
    })) {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => panic!("GPU tests requested but CUDA device {ord} is unusable: {e}"),
        Err(_) => panic!("GPU tests requested but the CUDA driver library could not be loaded"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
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
    fn new(stream: &Arc<CudaStream>, total: usize, hd: usize) -> Self {
        Self {
            f32: stream.alloc_zeros(total).unwrap(),
            f16: stream.alloc_zeros(total).unwrap(),
            q: stream.alloc_zeros(total).unwrap(),
            s: stream.alloc_zeros(total / hd).unwrap(),
        }
    }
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
    fn snapshot(&self, stream: &Arc<CudaStream>) -> (Vec<u32>, Vec<u16>, Vec<i8>, Vec<u32>) {
        let f: Vec<f32> = stream.clone_dtoh(&self.f32).unwrap();
        let s: Vec<f32> = stream.clone_dtoh(&self.s).unwrap();
        (
            f.iter().map(|x| x.to_bits()).collect(),
            stream.clone_dtoh(&self.f16).unwrap(),
            stream.clone_dtoh(&self.q).unwrap(),
            s.iter().map(|x| x.to_bits()).collect(),
        )
    }
}

/// Single-sequence write of `n` rows at `pos0` (f32 by a host round trip into the pool copy: the
/// f32 pool is written by KVCacheX device copies in the runtime, which this crate does not have).
#[allow(clippy::too_many_arguments)]
fn write_single(
    stream: &Arc<CudaStream>,
    k1: &mut PagedAttention,
    pools: &mut Pools,
    fmt: Fmt,
    l: &PoolLayout,
    layer: usize,
    table: &[u32],
    pos0: usize,
    k: &[f32],
    v: &[f32],
) {
    let width = l.kv_heads * l.head_dim;
    if fmt == Fmt::F32 {
        let mut host: Vec<f32> = stream.clone_dtoh(&pools.f32).unwrap();
        let plane = l.block_size * width;
        let block = 2 * l.layers * plane;
        for i in 0..k.len() / width {
            let t = pos0 + i;
            let base =
                table[t / l.block_size] as usize * block + (t % l.block_size) * width + 2 * layer * plane;
            host[base..base + width].copy_from_slice(&k[i * width..(i + 1) * width]);
            host[base + plane..base + plane + width].copy_from_slice(&v[i * width..(i + 1) * width]);
        }
        pools.f32 = stream.clone_htod(&host).unwrap();
        return;
    }
    let kd = stream.clone_htod(k).unwrap();
    let vd = stream.clone_htod(v).unwrap();
    k1.write_kv(
        pools.view_mut(fmt),
        l,
        layer,
        pos0,
        table,
        &kd.as_view(),
        &vd.as_view(),
    )
    .unwrap_or_else(|e| panic!("write_kv: {e}"));
}

struct Case {
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    lens: Vec<usize>,
    shared_pages: usize,
    chunk: Option<usize>,
}

fn run_case(stream: &Arc<CudaStream>, c: &Case, fmt: Fmt, seed: u32) {
    let bs = 16;
    let (layers, layer) = (2, 1);
    let b = c.lens.len();
    let need: Vec<usize> = c.lens.iter().map(|l| l.div_ceil(bs)).collect();
    let num_blocks = c.shared_pages + need.iter().map(|n| n - c.shared_pages).sum::<usize>() + 2;
    let l = PoolLayout {
        num_blocks,
        layers,
        block_size: bs,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
    };
    let width = c.kv_heads * c.head_dim;
    let total = num_blocks * layers * 2 * bs * width;
    // Page ids: reversed order so tables are not the identity.
    let mut ids: Vec<u32> = (0..num_blocks as u32).rev().collect();
    let shared: Vec<u32> = ids.drain(..c.shared_pages).collect();
    let tables: Vec<Vec<u32>> = need
        .iter()
        .map(|&n| {
            let mut t = shared.clone();
            t.extend(ids.drain(..n - c.shared_pages));
            t
        })
        .collect();
    let mut k1 = PagedAttention::with_algorithm(stream.clone(), Algorithm::SplitK).unwrap();
    k1.set_split_chunk(c.chunk);
    let mut pools = Pools::new(stream, total, c.head_dim);
    // Past positions (shared prefix written by sequence 0 only).
    for (i, t) in tables.iter().enumerate() {
        let from = if i == 0 { 0 } else { c.shared_pages * bs };
        let past = c.lens[i] - 1;
        if past > from {
            let n = past - from;
            let kk = pseudo(seed + 17 * i as u32, n * width);
            let vv = pseudo(seed + 17 * i as u32 + 7, n * width);
            write_single(stream, &mut k1, &mut pools, fmt, &l, layer, t, from, &kk, &vv);
        }
    }
    let mut kn = pseudo(seed + 1000, b * width);
    // So small that int8 and f16 store zeros.
    kn[..c.head_dim].iter_mut().for_each(|k| *k *= 1e-37);
    let vn = pseudo(seed + 2000, b * width);
    let q = pseudo(seed + 3000, b * c.n_heads * c.head_dim);
    // ---- writes: batched into `pools`, single-sequence into a copy ----
    let mut copy = Pools {
        f32: stream
            .clone_htod(&stream.clone_dtoh(&pools.f32).unwrap())
            .unwrap(),
        f16: stream
            .clone_htod(&stream.clone_dtoh(&pools.f16).unwrap())
            .unwrap(),
        q: stream.clone_htod(&stream.clone_dtoh(&pools.q).unwrap()).unwrap(),
        s: stream.clone_htod(&stream.clone_dtoh(&pools.s).unwrap()).unwrap(),
    };
    for (i, t) in tables.iter().enumerate() {
        write_single(
            stream,
            &mut k1,
            &mut copy,
            fmt,
            &l,
            layer,
            t,
            c.lens[i] - 1,
            &kn[i * width..(i + 1) * width],
            &vn[i * width..(i + 1) * width],
        );
    }
    let seqs: Vec<BatchSeq> = tables
        .iter()
        .zip(&c.lens)
        .map(|(t, &len)| BatchSeq {
            pages: t,
            len,
            write_pos: Some(len - 1),
        })
        .collect();
    let mut bd = BatchDecoder::new(stream.clone()).unwrap_or_else(|e| panic!("BatchDecoder::new: {e}"));
    bd.set_split_chunk(c.chunk);
    bd.set_plan(&l, &seqs).unwrap();
    let (kd, vd) = (stream.clone_htod(&kn).unwrap(), stream.clone_htod(&vn).unwrap());
    bd.write(pools.view_mut(fmt), &l, layer, &kd.as_view(), &vd.as_view())
        .unwrap();
    assert!(
        pools.snapshot(stream) == copy.snapshot(stream),
        "{fmt:?} batched write differs from single-sequence writes"
    );
    // ---- attention ----
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let qd = stream.clone_htod(&q).unwrap();
    let mut out = stream.alloc_zeros::<f32>(q.len()).unwrap();
    bd.decode(
        pools.view(fmt),
        &l,
        layer,
        c.n_heads,
        scale,
        &qd.as_view(),
        &mut out.as_view_mut(),
    )
    .unwrap();
    let got: Vec<f32> = stream.clone_dtoh(&out).unwrap();
    let row = c.n_heads * c.head_dim;
    let mut worst = 0f32;
    for (i, t) in tables.iter().enumerate() {
        let qi = stream.clone_htod(&q[i * row..(i + 1) * row]).unwrap();
        let mut oi = stream.alloc_zeros::<f32>(row).unwrap();
        let query = Query {
            layer,
            n_heads: c.n_heads,
            index_pos: c.lens[i] - 1,
            block_table: t,
            scale,
        };
        k1.forward_pool(pools.view(fmt), &l, &query, &qi.as_view(), &mut oi.as_view_mut())
            .unwrap();
        let want: Vec<f32> = stream.clone_dtoh(&oi).unwrap();
        for (e, (&g, &w)) in got[i * row..(i + 1) * row].iter().zip(&want).enumerate() {
            let d = (g - w).abs();
            worst = worst.max(d);
            assert!(
                g.is_finite() && d <= 1e-4 + 1e-4 * w.abs(),
                "{fmt:?} seq {i} elem {e}: batched {g} single {w}"
            );
        }
    }
    println!(
        "ok {fmt:?} B {b} heads {}/{} hd {} lens {:?} shared {} chunk {:?}: max |batched - single| {worst:.3e}, counters {:?}",
        c.n_heads, c.kv_heads, c.head_dim, c.lens, c.shared_pages, c.chunk, bd.counters()
    );
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (h, kvh, d) in [
        (32, 8, 128),
        (32, 8, 64),
        (24, 8, 128),
        (8, 1, 128),
        (4, 4, 64),
        (4, 2, 256),
    ] {
        v.push(Case {
            n_heads: h,
            kv_heads: kvh,
            head_dim: d,
            lens: vec![17],
            shared_pages: 0,
            chunk: None,
        });
        v.push(Case {
            n_heads: h,
            kv_heads: kvh,
            head_dim: d,
            lens: vec![15, 16, 17, 1],
            shared_pages: 0,
            chunk: None,
        });
        v.push(Case {
            n_heads: h,
            kv_heads: kvh,
            head_dim: d,
            lens: vec![33, 48, 49, 100, 17, 64, 65, 2],
            shared_pages: 0,
            chunk: Some(16),
        });
        v.push(Case {
            n_heads: h,
            kv_heads: kvh,
            head_dim: d,
            lens: (0..16).map(|i| 40 + 7 * i).collect(),
            shared_pages: 2,
            chunk: Some(64),
        });
    }
    // Long, ragged, shared 8K prefix (the concurrent benchmark's shape), automatic split.
    v.push(Case {
        n_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        lens: vec![8449, 8460, 8200, 8705],
        shared_pages: 512,
        chunk: None,
    });
    v.push(Case {
        n_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        lens: vec![33_000, 17],
        shared_pages: 0,
        chunk: None,
    });
    v
}

#[test]
fn batched_decode_and_writes_match_single_sequence_kernels_f32() {
    let s = gpu();
    for (i, c) in cases().iter().enumerate() {
        run_case(&s, c, Fmt::F32, 11 + i as u32);
    }
}

#[test]
fn batched_decode_and_writes_match_single_sequence_kernels_f16() {
    let s = gpu();
    for (i, c) in cases().iter().enumerate() {
        run_case(&s, c, Fmt::F16, 101 + i as u32);
    }
}

#[test]
fn batched_decode_and_writes_match_single_sequence_kernels_int8() {
    let s = gpu();
    for (i, c) in cases().iter().enumerate() {
        run_case(&s, c, Fmt::I8, 1001 + i as u32);
    }
}

#[test]
fn launch_without_or_against_a_stale_layout_plan_is_rejected() {
    let s = gpu();
    let l = PoolLayout {
        num_blocks: 4,
        layers: 1,
        block_size: 16,
        kv_heads: 1,
        head_dim: 64,
    };
    let mut bd = BatchDecoder::new(s.clone()).unwrap();
    let pool = s.alloc_zeros::<f32>(4 * 2 * 16 * 64).unwrap();
    let q = s.alloc_zeros::<f32>(64).unwrap();
    let mut out = s.alloc_zeros::<f32>(64).unwrap();
    assert!(bd
        .decode(
            KvPool::F32(&pool),
            &l,
            0,
            1,
            0.1,
            &q.as_view(),
            &mut out.as_view_mut()
        )
        .is_err());
    bd.set_plan(
        &l,
        &[BatchSeq {
            pages: &[2],
            len: 3,
            write_pos: None,
        }],
    )
    .unwrap();
    bd.decode(
        KvPool::F32(&pool),
        &l,
        0,
        1,
        0.1,
        &q.as_view(),
        &mut out.as_view_mut(),
    )
    .unwrap();
    let other = PoolLayout { num_blocks: 3, ..l };
    let pool3 = s.alloc_zeros::<f32>(3 * 2 * 16 * 64).unwrap();
    assert!(bd
        .decode(
            KvPool::F32(&pool3),
            &other,
            0,
            1,
            0.1,
            &q.as_view(),
            &mut out.as_view_mut()
        )
        .is_err());
    // q length must match the plan's sequence count.
    let q2 = s.alloc_zeros::<f32>(128).unwrap();
    let mut out2 = s.alloc_zeros::<f32>(128).unwrap();
    assert!(bd
        .decode(
            KvPool::F32(&pool),
            &l,
            0,
            1,
            0.1,
            &q2.as_view(),
            &mut out2.as_view_mut()
        )
        .is_err());
}
