//! CPU paged attention: reference path (`attend`) plus high-throughput zero-copy
//! SIMD-friendly (`attend_fast`), multi-threaded Split-K Flash-Decoding (`attend_parallel`),
//! and batched decode (`attend_batch`) paths.
//!
//! All paths are 100% safe Rust (`unsafe_code = "forbid"`) and support:
//! * MHA, GQA, and MQA
//! * Sliding-window attention and StreamingLLM attention sinks (`sink_tokens`)
//! * Gemma-2/3 logit softcapping (`logit_softcap`)
//! * All 6 storage formats (`F32`, `F16`, `BF16`, `Fp8E4M3`, `Int8`, `Int4`)
//! * Both `BlockOrder::Nhd` and `BlockOrder::Hnd`
//!
//! The fast paths iterate **KV-head outer** so every query head in a GQA group reuses the
//! same cached K/V block while it sits hot in L1 cache, compute directly on borrowed
//! [`SlotsRef`] slices with zero decoding buffers, apply `int8`/`int4` scales once per head
//! vector, and use 4-way unrolled accumulators that LLVM auto-vectorizes to NEON/AVX2 FMAs.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::CacheError;
use crate::geometry::ModelGeometry;
use crate::manager::SeqId;
use crate::pool::BlockId;
use crate::storage::{format, BlockOrder, CpuKvStorage, KvStorage, PagedKvCache, SlotsRef, StorageError};

/// Shape and options of one attention call (backwards-compatible with v0.x).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionParams {
    /// Number of query heads.
    pub num_heads: usize,
    /// Number of stored key/value heads; divides `num_heads`.
    pub num_kv_heads: usize,
    /// Elements per head vector.
    pub head_dim: usize,
    /// Score scale, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Sliding window (attend at most the last `window` positions, including the query's own).
    /// `None` is full causal attention.
    pub window: Option<usize>,
}

impl AttentionParams {
    /// Full causal attention for `geom` with scale `1/sqrt(head_dim)`.
    pub fn for_geometry(geom: &ModelGeometry) -> Self {
        AttentionParams {
            num_heads: geom.num_query_heads as usize,
            num_kv_heads: geom.num_kv_heads as usize,
            head_dim: geom.head_dim as usize,
            scale: 1.0 / (geom.head_dim as f32).sqrt(),
            window: None,
        }
    }

    pub(crate) fn validate(&self, width: usize) -> Result<(), StorageError> {
        let bad = |m: String| Err(StorageError::Unsupported(m));
        if self.num_heads == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return bad(format!("attention dims must be > 0: {self:?}"));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return bad(format!(
                "num_heads {} is not a multiple of num_kv_heads {}",
                self.num_heads, self.num_kv_heads
            ));
        }
        if self.num_kv_heads * self.head_dim != width {
            return bad(format!(
                "num_kv_heads * head_dim = {} but storage token width is {width}",
                self.num_kv_heads * self.head_dim
            ));
        }
        if self.window == Some(0) {
            return bad("window must be >= 1".into());
        }
        Ok(())
    }

    #[inline]
    fn lowest_key(&self, pos: usize) -> usize {
        self.window.map_or(0, |w| (pos + 1).saturating_sub(w))
    }
}

/// Extended attention options adding StreamingLLM sinks and Gemma-style logit softcapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionOptions {
    /// Base head/scale/window parameters.
    pub params: AttentionParams,
    /// Number of initial sink tokens (`0..sink_tokens`) always attended even outside the window.
    pub sink_tokens: usize,
    /// Optional logit softcap (`cap * (score / cap).tanh()`). Must be positive when `Some`.
    pub logit_softcap: Option<f32>,
}

impl AttentionOptions {
    /// Wraps [`AttentionParams`] with no sinks and no softcapping.
    pub fn from_params(params: AttentionParams) -> Self {
        AttentionOptions {
            params,
            sink_tokens: 0,
            logit_softcap: None,
        }
    }

    pub(crate) fn validate(&self, width: usize) -> Result<(), StorageError> {
        self.params.validate(width)?;
        if let Some(cap) = self.logit_softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(StorageError::Unsupported(format!(
                    "logit_softcap must be finite and > 0, got {cap}"
                )));
            }
        }
        Ok(())
    }
}

/// Reusable scratch buffers for zero-allocation repeated calls to [`attend_fast`](PagedKvCache::attend_fast).
#[derive(Debug, Default)]
pub struct AttendScratch {
    m: Vec<f32>,
    l: Vec<f32>,
    scores: Vec<f32>,
    scores_4: Vec<[f32; 4]>,
    k_tile: Vec<f32>,
    v_tile: Vec<f32>,
    q_rot: Vec<f32>,
}

impl AttendScratch {
    /// Creates empty scratch buffers (grown on demand and reused across calls).
    pub fn new() -> Self {
        Self::default()
    }
}

/// What one call read from storage (proves the call walked the block table instead of gathering).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttentionStats {
    /// Storage reads issued (one per block run of one layer).
    pub block_reads: usize,
    /// Key positions read (each read once per call, shared by all queries and heads).
    pub positions_read: usize,
}

#[inline]
fn softcap(score: f32, cap: Option<f32>) -> f32 {
    match cap {
        Some(c) => c * (score / c).tanh(),
        None => score,
    }
}

/// Branchless, auto-vectorizable `exp(x)` for softmax domain `x <= 0.0`.
/// Max absolute error over `[-100, 0]` is `< 3e-7` (degree-6 polynomial after Cody-Waite
/// `ln(2)` range reduction).
#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MIN_X: f32 = -87.336_54;
    if x <= MIN_X {
        return 0.0;
    }
    let kf = (x * LOG2_E).round();
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // Horner evaluation of exp(r) ≈ 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720.
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let pow2k = f32::from_bits(((kf as i32 + 127) as u32) << 23);
    p * pow2k
}

/// 4-wide branchless `fast_exp` matching 4-head GQA softmax updates (compiles to pure SIMD).
#[inline(always)]
fn fast_exp4(x: [f32; 4]) -> [f32; 4] {
    [fast_exp(x[0]), fast_exp(x[1]), fast_exp(x[2]), fast_exp(x[3])]
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---- 8-way unrolled & 4-head GQA register-tiled FMA kernels (100% safe Rust) ---------

#[inline]
fn dot_f32_8(q: &[f32], k: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<8>();
    let (kc, kr) = k.as_chunks::<8>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * b[0];
        s1 += a[1] * b[1];
        s2 += a[2] * b[2];
        s3 += a[3] * b[3];
        s4 += a[4] * b[4];
        s5 += a[5] * b[5];
        s6 += a[6] * b[6];
        s7 += a[7] * b[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * b;
    }
    sum
}

#[inline]
fn axpy_f32_8(acc: &mut [f32], v: &[f32], w: f32) {
    let (ac, ar) = acc.as_chunks_mut::<8>();
    let (vc, vr) = v.as_chunks::<8>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += w * b[0];
        a[1] += w * b[1];
        a[2] += w * b[2];
        a[3] += w * b[3];
        a[4] += w * b[4];
        a[5] += w * b[5];
        a[6] += w * b[6];
        a[7] += w * b[7];
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += w * b;
    }
}

/// Fused 4-query-head GQA dot product: loads each `k` element once into registers.
/// Uses `as_chunks::<4>()` with zero bounds checks in safe builds, or explicit NEON/AVX2
/// intrinsics with `--features simd`.
#[inline]
fn dot4_f32(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
    #[cfg(feature = "simd")]
    {
        crate::simd::dot4_f32(q0, q1, q2, q3, k)
    }
    #[cfg(not(feature = "simd"))]
    {
        let (q0c, q0r) = q0.as_chunks::<4>();
        let (q1c, q1r) = q1.as_chunks::<4>();
        let (q2c, q2r) = q2.as_chunks::<4>();
        let (q3c, q3r) = q3.as_chunks::<4>();
        let (kc, kr) = k.as_chunks::<4>();
        let mut a = [0.0f32; 4];
        let mut b = [0.0f32; 4];
        let mut c = [0.0f32; 4];
        let mut d = [0.0f32; 4];
        for ((((x0, x1), x2), x3), kv) in q0c.iter().zip(q1c).zip(q2c).zip(q3c).zip(kc) {
            for j in 0..4 {
                let kj = kv[j];
                a[j] += x0[j] * kj;
                b[j] += x1[j] * kj;
                c[j] += x2[j] * kj;
                d[j] += x3[j] * kj;
            }
        }
        let mut r = [
            (a[0] + a[1]) + (a[2] + a[3]),
            (b[0] + b[1]) + (b[2] + b[3]),
            (c[0] + c[1]) + (c[2] + c[3]),
            (d[0] + d[1]) + (d[2] + d[3]),
        ];
        for ((((x0, x1), x2), x3), &kj) in q0r.iter().zip(q1r).zip(q2r).zip(q3r).zip(kr) {
            r[0] += x0 * kj;
            r[1] += x1 * kj;
            r[2] += x2 * kj;
            r[3] += x3 * kj;
        }
        r
    }
}

/// Fused 4-query-head GQA axpy: loads each `v` element once into registers.
/// Uses `as_chunks::<4>()` with zero bounds checks in safe builds, or explicit NEON/AVX2
/// intrinsics with `--features simd`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy4_f32(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    v: &[f32],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
) {
    #[cfg(feature = "simd")]
    {
        crate::simd::axpy4_f32(o0, o1, o2, o3, v, w0, w1, w2, w3);
    }
    #[cfg(not(feature = "simd"))]
    {
        let (o0c, o0r) = o0.as_chunks_mut::<4>();
        let (o1c, o1r) = o1.as_chunks_mut::<4>();
        let (o2c, o2r) = o2.as_chunks_mut::<4>();
        let (o3c, o3r) = o3.as_chunks_mut::<4>();
        let (vc, vr) = v.as_chunks::<4>();
        for ((((y0, y1), y2), y3), vv) in o0c
            .iter_mut()
            .zip(o1c.iter_mut())
            .zip(o2c.iter_mut())
            .zip(o3c.iter_mut())
            .zip(vc)
        {
            for j in 0..4 {
                let x = vv[j];
                y0[j] += w0 * x;
                y1[j] += w1 * x;
                y2[j] += w2 * x;
                y3[j] += w3 * x;
            }
        }
        for ((((y0, y1), y2), y3), &x) in o0r
            .iter_mut()
            .zip(o1r.iter_mut())
            .zip(o2r.iter_mut())
            .zip(o3r.iter_mut())
            .zip(vr)
        {
            *y0 += w0 * x;
            *y1 += w1 * x;
            *y2 += w2 * x;
            *y3 += w3 * x;
        }
    }
}

#[inline]
fn fwht_heads(buf: &mut [f32], hd: usize) {
    for v in buf.chunks_exact_mut(hd) {
        format::fwht_inplace(v);
    }
}

/// Decodes one KV-head's `run` contiguous vectors from `src` into `dst` (`run * hd` floats).
///
/// For `TurboInt4`, decodes raw Hadamard-space nibbles without inverse FWHT so attention
/// executes directly in Hadamard space (`(H q)·(H k) == q·k`).
#[inline]
fn decode_head_tile(
    src: SlotsRef<'_>,
    dst: &mut [f32],
    run: usize,
    hd: usize,
    stride: usize,
    head_off: usize,
    f16_table: Option<&[f32; 65536]>,
) {
    if stride == 1 && head_off == 0 {
        match src {
            SlotsRef::TurboInt4 { packed, scales, .. } => {
                format::decode_int4(packed, scales, &mut dst[..run * hd], hd);
            }
            _ => src.decode_into(&mut dst[..run * hd]),
        }
        return;
    }
    match src {
        SlotsRef::F32(x) => {
            for t in 0..run {
                let s = (t * stride + head_off) * hd;
                dst[t * hd..(t + 1) * hd].copy_from_slice(&x[s..s + hd]);
            }
        }
        SlotsRef::F16(x) => {
            let lut = f16_table.unwrap();
            for t in 0..run {
                let s = (t * stride + head_off) * hd;
                let d = &mut dst[t * hd..(t + 1) * hd];
                for (o, &b) in d.iter_mut().zip(&x[s..s + hd]) {
                    *o = lut[b as usize];
                }
            }
        }
        SlotsRef::BF16(x) => {
            for t in 0..run {
                let s = (t * stride + head_off) * hd;
                let d = &mut dst[t * hd..(t + 1) * hd];
                for (o, &b) in d.iter_mut().zip(&x[s..s + hd]) {
                    *o = f32::from_bits((b as u32) << 16);
                }
            }
        }
        SlotsRef::Fp8E4M3(x) => {
            let lut = &format::FP8_E4M3_LUT;
            for t in 0..run {
                let s = (t * stride + head_off) * hd;
                let d = &mut dst[t * hd..(t + 1) * hd];
                for (o, &b) in d.iter_mut().zip(&x[s..s + hd]) {
                    *o = lut[b as usize];
                }
            }
        }
        SlotsRef::Int8 { q, scales } => {
            for t in 0..run {
                let vi = t * stride + head_off;
                let s = vi * hd;
                let sc = scales[vi];
                let d = &mut dst[t * hd..(t + 1) * hd];
                for (o, &b) in d.iter_mut().zip(&q[s..s + hd]) {
                    *o = b as f32 * sc;
                }
            }
        }
        SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
            let phd = hd / 2;
            for t in 0..run {
                let vi = t * stride + head_off;
                let s = vi * phd;
                let sc = scales[vi];
                let d = &mut dst[t * hd..(t + 1) * hd];
                for (pair, &byte) in d.as_chunks_mut::<2>().0.iter_mut().zip(&packed[s..s + phd]) {
                    pair[0] = ((byte & 0x0f) as i8 - 7) as f32 * sc;
                    pair[1] = ((byte >> 4) as i8 - 7) as f32 * sc;
                }
            }
        }
    }
}

/// Core fast attention inner loop over contiguous `k_slice` and `v_slice` (`run * hd` floats each)
/// using 4-head GQA register tiling when `group >= 4`, with `logit_softcap` hoisted via const generic.
#[inline]
#[allow(clippy::too_many_arguments)]
fn attend_f32_tile_impl<const HAS_CAP: bool>(
    k_slice: &[f32],
    v_slice: &[f32],
    run_lo: usize,
    run_hi: usize,
    start: usize,
    n: usize,
    h0: usize,
    group: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    cap: f32,
    p: &AttentionParams,
    sink_tokens: usize,
    q: &[f32],
    out: &mut [f32],
    m: &mut [f32],
    l: &mut [f32],
    scores: &mut [f32],
    scores_4: &mut [[f32; 4]],
) {
    let cap_opt = if HAS_CAP { Some(cap) } else { None };
    let bs_cap = scores.len().min(scores_4.len());
    for i in 0..n {
        let qpos = start + i;
        let intervals = query_intervals(qpos, p, sink_tokens);
        for (iv_lo, iv_hi) in intervals {
            let lo = iv_lo.max(run_lo);
            let hi = iv_hi.min(run_hi);
            if lo >= hi {
                continue;
            }
            let count = hi - lo;
            let t_off = lo - run_lo;
            let mut h_off = 0usize;

            // Fast 4-head GQA fused register-tiled path (zero stack zero-init!).
            while h_off + 4 <= group && count <= bs_cap {
                let st0 = i * nh + h0 + h_off;
                let st1 = st0 + 1;
                let st2 = st0 + 2;
                let st3 = st0 + 3;
                let q0 = &q[st0 * hd..(st0 + 1) * hd];
                let q1 = &q[st1 * hd..(st1 + 1) * hd];
                let q2 = &q[st2 * hd..(st2 + 1) * hd];
                let q3 = &q[st3 * hd..(st3 + 1) * hd];

                let mut rmax = [f32::NEG_INFINITY; 4];
                for (t, sslot) in scores_4.iter_mut().enumerate().take(count) {
                    let ko = (t_off + t) * hd;
                    let ds = dot4_f32(q0, q1, q2, q3, &k_slice[ko..ko + hd]);
                    let (s0, s1, s2, s3) = if HAS_CAP {
                        let inv = 1.0 / cap;
                        (
                            cap * (ds[0] * scale * inv).tanh(),
                            cap * (ds[1] * scale * inv).tanh(),
                            cap * (ds[2] * scale * inv).tanh(),
                            cap * (ds[3] * scale * inv).tanh(),
                        )
                    } else {
                        (ds[0] * scale, ds[1] * scale, ds[2] * scale, ds[3] * scale)
                    };
                    *sslot = [s0, s1, s2, s3];
                    rmax[0] = rmax[0].max(s0);
                    rmax[1] = rmax[1].max(s1);
                    rmax[2] = rmax[2].max(s2);
                    rmax[3] = rmax[3].max(s3);
                }
                let base = st0 * hd;
                let (a0, rest) = out[base..base + 4 * hd].split_at_mut(hd);
                let (a1, rest) = rest.split_at_mut(hd);
                let (a2, a3) = rest.split_at_mut(hd);
                let mut nm = [0.0f32; 4];
                for (g_i, acc) in [(0usize, &mut *a0), (1, &mut *a1), (2, &mut *a2), (3, &mut *a3)] {
                    let st = st0 + g_i;
                    let new_m = m[st].max(rmax[g_i]);
                    nm[g_i] = new_m;
                    if m[st] != f32::NEG_INFINITY && new_m != m[st] {
                        let c = fast_exp(m[st] - new_m);
                        l[st] *= c;
                        acc.iter_mut().for_each(|a| *a *= c);
                    }
                    m[st] = new_m;
                }
                let (mut l0, mut l1, mut l2, mut l3) = (l[st0], l[st1], l[st2], l[st3]);
                for (t, sb) in scores_4.iter().enumerate().take(count) {
                    let e = fast_exp4([sb[0] - nm[0], sb[1] - nm[1], sb[2] - nm[2], sb[3] - nm[3]]);
                    l0 += e[0];
                    l1 += e[1];
                    l2 += e[2];
                    l3 += e[3];
                    let vo = (t_off + t) * hd;
                    axpy4_f32(a0, a1, a2, a3, &v_slice[vo..vo + hd], e[0], e[1], e[2], e[3]);
                }
                l[st0] = l0;
                l[st1] = l1;
                l[st2] = l2;
                l[st3] = l3;
                h_off += 4;
            }

            // Remainder heads (1..3 or when count > bs_cap): 8-way unrolled FMA.
            while h_off < group {
                let st = i * nh + h0 + h_off;
                let qv = &q[st * hd..(st + 1) * hd];
                let mut run_max = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate().take(count) {
                    let ko = (t_off + t) * hd;
                    let s = if HAS_CAP {
                        softcap(dot_f32_8(qv, &k_slice[ko..ko + hd]) * scale, cap_opt)
                    } else {
                        dot_f32_8(qv, &k_slice[ko..ko + hd]) * scale
                    };
                    *sc = s;
                    run_max = run_max.max(s);
                }
                let new_m = m[st].max(run_max);
                let acc = &mut out[st * hd..(st + 1) * hd];
                if m[st] != f32::NEG_INFINITY && new_m != m[st] {
                    let c = fast_exp(m[st] - new_m);
                    l[st] *= c;
                    acc.iter_mut().for_each(|a| *a *= c);
                }
                m[st] = new_m;
                let mut lsum = l[st];
                for (t, &sc) in scores.iter().enumerate().take(count) {
                    let e = fast_exp(sc - new_m);
                    lsum += e;
                    let vo = (t_off + t) * hd;
                    axpy_f32_8(acc, &v_slice[vo..vo + hd], e);
                }
                l[st] = lsum;
                h_off += 1;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn attend_f32_tile(
    k_slice: &[f32],
    v_slice: &[f32],
    run_lo: usize,
    run_hi: usize,
    start: usize,
    n: usize,
    h0: usize,
    group: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    cap: Option<f32>,
    p: &AttentionParams,
    sink_tokens: usize,
    q: &[f32],
    out: &mut [f32],
    m: &mut [f32],
    l: &mut [f32],
    scores: &mut [f32],
    scores_4: &mut [[f32; 4]],
) {
    match cap {
        Some(c) => attend_f32_tile_impl::<true>(
            k_slice,
            v_slice,
            run_lo,
            run_hi,
            start,
            n,
            h0,
            group,
            nh,
            hd,
            scale,
            c,
            p,
            sink_tokens,
            q,
            out,
            m,
            l,
            scores,
            scores_4,
        ),
        None => attend_f32_tile_impl::<false>(
            k_slice,
            v_slice,
            run_lo,
            run_hi,
            start,
            n,
            h0,
            group,
            nh,
            hd,
            scale,
            1.0,
            p,
            sink_tokens,
            q,
            out,
            m,
            l,
            scores,
            scores_4,
        ),
    }
}

/// Direct zero-tile fused 4-head GQA attention for quantized/half HND blocks (`--features simd`).
#[cfg(feature = "simd")]
#[allow(clippy::too_many_arguments)]
fn attend_fused_hnd_tile<F, G>(
    run_lo: usize,
    run_hi: usize,
    start: usize,
    n: usize,
    h0: usize,
    group: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    cap: Option<f32>,
    p: &AttentionParams,
    sink_tokens: usize,
    q: &[f32],
    out: &mut [f32],
    m: &mut [f32],
    l: &mut [f32],
    scores_4: &mut [[f32; 4]],
    dot4_fn: F,
    axpy4_fn: G,
) where
    F: Fn(&[f32], &[f32], &[f32], &[f32], usize) -> [f32; 4],
    G: Fn(&mut [f32], &mut [f32], &mut [f32], &mut [f32], usize, f32, f32, f32, f32),
{
    let bs_cap = scores_4.len();
    for i in 0..n {
        let qpos = start + i;
        let intervals = query_intervals(qpos, p, sink_tokens);
        for (iv_lo, iv_hi) in intervals {
            let lo = iv_lo.max(run_lo);
            let hi = iv_hi.min(run_hi);
            if lo >= hi {
                continue;
            }
            let count = hi - lo;
            if count > bs_cap {
                continue;
            }
            let t_off = lo - run_lo;
            let mut h_off = 0usize;
            while h_off + 4 <= group {
                let st0 = i * nh + h0 + h_off;
                let st1 = st0 + 1;
                let st2 = st0 + 2;
                let st3 = st0 + 3;
                let q0 = &q[st0 * hd..(st0 + 1) * hd];
                let q1 = &q[st1 * hd..(st1 + 1) * hd];
                let q2 = &q[st2 * hd..(st2 + 1) * hd];
                let q3 = &q[st3 * hd..(st3 + 1) * hd];
                let mut rmax = [f32::NEG_INFINITY; 4];
                for (t, sslot) in scores_4.iter_mut().enumerate().take(count) {
                    let ds = dot4_fn(q0, q1, q2, q3, t_off + t);
                    let (s0, s1, s2, s3) = match cap {
                        Some(c) => (
                            c * (ds[0] * scale / c).tanh(),
                            c * (ds[1] * scale / c).tanh(),
                            c * (ds[2] * scale / c).tanh(),
                            c * (ds[3] * scale / c).tanh(),
                        ),
                        None => (ds[0] * scale, ds[1] * scale, ds[2] * scale, ds[3] * scale),
                    };
                    *sslot = [s0, s1, s2, s3];
                    rmax[0] = rmax[0].max(s0);
                    rmax[1] = rmax[1].max(s1);
                    rmax[2] = rmax[2].max(s2);
                    rmax[3] = rmax[3].max(s3);
                }
                let base = st0 * hd;
                let (a0, rest) = out[base..base + 4 * hd].split_at_mut(hd);
                let (a1, rest) = rest.split_at_mut(hd);
                let (a2, a3) = rest.split_at_mut(hd);
                let mut nm = [0.0f32; 4];
                for (g_i, acc) in [(0usize, &mut *a0), (1, &mut *a1), (2, &mut *a2), (3, &mut *a3)] {
                    let st = st0 + g_i;
                    let new_m = m[st].max(rmax[g_i]);
                    nm[g_i] = new_m;
                    if m[st] != f32::NEG_INFINITY && new_m != m[st] {
                        let c = fast_exp(m[st] - new_m);
                        l[st] *= c;
                        acc.iter_mut().for_each(|a| *a *= c);
                    }
                    m[st] = new_m;
                }
                let (mut l0, mut l1, mut l2, mut l3) = (l[st0], l[st1], l[st2], l[st3]);
                for (t, sb) in scores_4.iter().enumerate().take(count) {
                    let e = fast_exp4([sb[0] - nm[0], sb[1] - nm[1], sb[2] - nm[2], sb[3] - nm[3]]);
                    l0 += e[0];
                    l1 += e[1];
                    l2 += e[2];
                    l3 += e[3];
                    axpy4_fn(a0, a1, a2, a3, t_off + t, e[0], e[1], e[2], e[3]);
                }
                l[st0] = l0;
                l[st1] = l1;
                l[st2] = l2;
                l[st3] = l3;
                h_off += 4;
            }
        }
    }
}

// ---- 4-way unrolled auto-vectorizable kernels (100% safe Rust) ------------------------

#[inline]
fn dot_f32_fast(q: &[f32], k: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<4>();
    let (kc, kr) = k.as_chunks::<4>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * b[0];
        s1 += a[1] * b[1];
        s2 += a[2] * b[2];
        s3 += a[3] * b[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * b;
    }
    sum
}

#[inline]
fn axpy_f32_fast(acc: &mut [f32], v: &[f32], w: f32) {
    let (ac, ar) = acc.as_chunks_mut::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += w * b[0];
        a[1] += w * b[1];
        a[2] += w * b[2];
        a[3] += w * b[3];
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += w * b;
    }
}

#[inline]
fn dot_f16_lut(q: &[f32], k: &[u16], lut: &[f32; 65536]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<4>();
    let (kc, kr) = k.as_chunks::<4>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * lut[b[0] as usize];
        s1 += a[1] * lut[b[1] as usize];
        s2 += a[2] * lut[b[2] as usize];
        s3 += a[3] * lut[b[3] as usize];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * lut[b as usize];
    }
    sum
}

#[inline]
fn axpy_f16_lut(acc: &mut [f32], v: &[u16], w: f32, lut: &[f32; 65536]) {
    let (ac, ar) = acc.as_chunks_mut::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += w * lut[b[0] as usize];
        a[1] += w * lut[b[1] as usize];
        a[2] += w * lut[b[2] as usize];
        a[3] += w * lut[b[3] as usize];
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += w * lut[b as usize];
    }
}

#[inline]
fn dot_bf16_fast(q: &[f32], k: &[u16]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<4>();
    let (kc, kr) = k.as_chunks::<4>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * f32::from_bits((b[0] as u32) << 16);
        s1 += a[1] * f32::from_bits((b[1] as u32) << 16);
        s2 += a[2] * f32::from_bits((b[2] as u32) << 16);
        s3 += a[3] * f32::from_bits((b[3] as u32) << 16);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * f32::from_bits((b as u32) << 16);
    }
    sum
}

#[inline]
fn axpy_bf16_fast(acc: &mut [f32], v: &[u16], w: f32) {
    let (ac, ar) = acc.as_chunks_mut::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += w * f32::from_bits((b[0] as u32) << 16);
        a[1] += w * f32::from_bits((b[1] as u32) << 16);
        a[2] += w * f32::from_bits((b[2] as u32) << 16);
        a[3] += w * f32::from_bits((b[3] as u32) << 16);
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += w * f32::from_bits((b as u32) << 16);
    }
}

#[inline]
fn dot_fp8_lut(q: &[f32], k: &[u8]) -> f32 {
    let lut = &format::FP8_E4M3_LUT;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<4>();
    let (kc, kr) = k.as_chunks::<4>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * lut[b[0] as usize];
        s1 += a[1] * lut[b[1] as usize];
        s2 += a[2] * lut[b[2] as usize];
        s3 += a[3] * lut[b[3] as usize];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * lut[b as usize];
    }
    sum
}

#[inline]
fn axpy_fp8_lut(acc: &mut [f32], v: &[u8], w: f32) {
    let lut = &format::FP8_E4M3_LUT;
    let (ac, ar) = acc.as_chunks_mut::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += w * lut[b[0] as usize];
        a[1] += w * lut[b[1] as usize];
        a[2] += w * lut[b[2] as usize];
        a[3] += w * lut[b[3] as usize];
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += w * lut[b as usize];
    }
}

/// Fused int8 dot product: applies `scale` ONCE per head vector.
#[inline]
fn dot_int8_fused(q: &[f32], k_codes: &[i8], scale: f32) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (qc, qr) = q.as_chunks::<4>();
    let (kc, kr) = k_codes.as_chunks::<4>();
    for (a, b) in qc.iter().zip(kc) {
        s0 += a[0] * (b[0] as f32);
        s1 += a[1] * (b[1] as f32);
        s2 += a[2] * (b[2] as f32);
        s3 += a[3] * (b[3] as f32);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&a, &b) in qr.iter().zip(kr) {
        sum += a * (b as f32);
    }
    sum * scale
}

/// Fused int8 axpy: caller passes `w = exp_weight * scale` so scale is applied once.
#[inline]
fn axpy_int8_fused(acc: &mut [f32], v_codes: &[i8], weight_times_scale: f32) {
    let (ac, ar) = acc.as_chunks_mut::<4>();
    let (vc, vr) = v_codes.as_chunks::<4>();
    for (a, b) in ac.iter_mut().zip(vc) {
        a[0] += weight_times_scale * (b[0] as f32);
        a[1] += weight_times_scale * (b[1] as f32);
        a[2] += weight_times_scale * (b[2] as f32);
        a[3] += weight_times_scale * (b[3] as f32);
    }
    for (a, &b) in ar.iter_mut().zip(vr) {
        *a += weight_times_scale * (b as f32);
    }
}

/// Fused int4 dot product: unpacks 2 nibbles/byte, applies `scale` ONCE per head vector.
#[inline]
fn dot_int4_fused(q: &[f32], k_packed: &[u8], scale: f32) -> f32 {
    let (mut s0, mut s1) = (0.0f32, 0.0f32);
    for (qp, &byte) in q.as_chunks::<2>().0.iter().zip(k_packed) {
        let q0 = ((byte & 0x0f) as i8 - 7) as f32;
        let q1 = ((byte >> 4) as i8 - 7) as f32;
        s0 += qp[0] * q0;
        s1 += qp[1] * q1;
    }
    (s0 + s1) * scale
}

/// Fused int4 axpy: caller passes `w = exp_weight * scale`.
#[inline]
fn axpy_int4_fused(acc: &mut [f32], v_packed: &[u8], weight_times_scale: f32) {
    for (ap, &byte) in acc.as_chunks_mut::<2>().0.iter_mut().zip(v_packed) {
        let q0 = ((byte & 0x0f) as i8 - 7) as f32;
        let q1 = ((byte >> 4) as i8 - 7) as f32;
        ap[0] += weight_times_scale * q0;
        ap[1] += weight_times_scale * q1;
    }
}

#[inline]
fn dot_slots_ref(
    q: &[f32],
    ref_: SlotsRef<'_>,
    vec_idx: usize,
    hd: usize,
    f16_table: Option<&[f32; 65536]>,
) -> f32 {
    let off = vec_idx * hd;
    match ref_ {
        SlotsRef::F32(x) => dot_f32_fast(q, &x[off..off + hd]),
        SlotsRef::F16(x) => dot_f16_lut(q, &x[off..off + hd], f16_table.unwrap()),
        SlotsRef::BF16(x) => dot_bf16_fast(q, &x[off..off + hd]),
        SlotsRef::Fp8E4M3(x) => dot_fp8_lut(q, &x[off..off + hd]),
        SlotsRef::Int8 { q: codes, scales } => dot_int8_fused(q, &codes[off..off + hd], scales[vec_idx]),
        SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
            let phd = hd / 2;
            dot_int4_fused(q, &packed[vec_idx * phd..(vec_idx + 1) * phd], scales[vec_idx])
        }
    }
}

#[inline]
fn axpy_slots_ref(
    acc: &mut [f32],
    ref_: SlotsRef<'_>,
    vec_idx: usize,
    hd: usize,
    w: f32,
    f16_table: Option<&[f32; 65536]>,
) {
    let off = vec_idx * hd;
    match ref_ {
        SlotsRef::F32(x) => axpy_f32_fast(acc, &x[off..off + hd], w),
        SlotsRef::F16(x) => axpy_f16_lut(acc, &x[off..off + hd], w, f16_table.unwrap()),
        SlotsRef::BF16(x) => axpy_bf16_fast(acc, &x[off..off + hd], w),
        SlotsRef::Fp8E4M3(x) => axpy_fp8_lut(acc, &x[off..off + hd], w),
        SlotsRef::Int8 { q: codes, scales } => {
            axpy_int8_fused(acc, &codes[off..off + hd], w * scales[vec_idx])
        }
        SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
            let phd = hd / 2;
            axpy_int4_fused(
                acc,
                &packed[vec_idx * phd..(vec_idx + 1) * phd],
                w * scales[vec_idx],
            )
        }
    }
}

/// Computes the disjoint key intervals `[start..end)` that query at `qpos` attends.
#[inline]
fn query_intervals(qpos: usize, p: &AttentionParams, sink_tokens: usize) -> [(usize, usize); 2] {
    let lo = p.lowest_key(qpos);
    let hi = qpos + 1;
    let sink_end = sink_tokens.min(lo);
    if sink_end > 0 {
        [(0, sink_end), (lo, hi)]
    } else {
        [(0, 0), (lo, hi)]
    }
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Reference causal paged attention for queries `q` (`n * num_heads * head_dim`, row-major
    /// `[query][head][dim]`) at positions `start..start + n` of `seq` in `layer`.
    pub fn attend(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        out: &mut [f32],
        p: &AttentionParams,
    ) -> Result<AttentionStats, CacheError> {
        self.check_poison()?;
        let w = self.storage().token_width();
        self.storage_result(p.validate(w))?;
        let (hd, nh) = (p.head_dim, p.num_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) || out.len() != q.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q/out (must be a non-zero multiple of num_heads * head_dim, equal lengths)",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager().len(seq).unwrap_or(0),
        })?;
        self.manager().slot(seq, end - 1)?;
        let group = nh / p.num_kv_heads;
        let bs = self.manager().config().block_size as usize;

        let mut m = vec![f32::NEG_INFINITY; n * nh];
        let mut l = vec![0f32; n * nh];
        out.fill(0.0);
        let mut kb = vec![0f32; bs * w];
        let mut vb = vec![0f32; bs * w];
        let mut scores = vec![0f32; bs];
        let mut stats = AttentionStats::default();

        let mut pos = p.lowest_key(start);
        while pos < end {
            let (block, slot) = self.manager().slot(seq, pos)?;
            let run = (bs - slot as usize).min(end - pos);
            let (kr, vr) = (&mut kb[..run * w], &mut vb[..run * w]);
            let r = self.storage().read_slots_into(block, slot, layer, kr, vr);
            self.storage_result(r)?;
            stats.block_reads += 1;
            stats.positions_read += run;
            let (run_lo, run_hi) = (pos, pos + run);

            for i in 0..n {
                let qpos = start + i;
                let lo = p.lowest_key(qpos).max(run_lo);
                let hi = (qpos + 1).min(run_hi);
                if lo >= hi {
                    continue;
                }
                for h in 0..nh {
                    let kvh = h / group;
                    let qv = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                    let mut run_max = f32::NEG_INFINITY;
                    for j in lo..hi {
                        let kv = &kr[(j - run_lo) * w + kvh * hd..(j - run_lo) * w + (kvh + 1) * hd];
                        let s = dot(qv, kv) * p.scale;
                        scores[j - lo] = s;
                        run_max = run_max.max(s);
                    }
                    let st = i * nh + h;
                    let new_m = m[st].max(run_max);
                    let acc = &mut out[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                    if m[st] != f32::NEG_INFINITY && new_m != m[st] {
                        let c = (m[st] - new_m).exp();
                        l[st] *= c;
                        acc.iter_mut().for_each(|a| *a *= c);
                    }
                    m[st] = new_m;
                    for j in lo..hi {
                        let e = (scores[j - lo] - new_m).exp();
                        l[st] += e;
                        let vv = &vr[(j - run_lo) * w + kvh * hd..(j - run_lo) * w + (kvh + 1) * hd];
                        for (a, &x) in acc.iter_mut().zip(vv) {
                            *a += e * x;
                        }
                    }
                }
            }
            pos += run;
        }
        for (st, chunk) in out.chunks_exact_mut(hd).enumerate() {
            let inv = 1.0 / l[st];
            chunk.iter_mut().for_each(|a| *a *= inv);
        }
        Ok(stats)
    }
}

/// Evaluates one single-block `CpuKvStorage` unit at logical sequence offset `run_lo..run_lo+run`
/// for `ConcurrentPagedKvCache::attend_fast`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_fast_single_unit(
    storage: &CpuKvStorage,
    layer: u32,
    run_lo: usize,
    run: usize,
    start: usize,
    n: usize,
    q: &[f32],
    out: &mut [f32],
    m: &mut [f32],
    l: &mut [f32],
    scores: &mut [f32],
    opts: &AttentionOptions,
) -> Result<AttentionStats, StorageError> {
    let p = &opts.params;
    let hd = p.head_dim;
    let nh = p.num_heads;
    let nkv = p.num_kv_heads;
    let group = nh / nkv;
    let order = storage.order();
    let f16_table = (storage.format() == crate::StorageFormat::F16).then(format::f16_lut);
    let run_hi = run_lo + run;
    let b0 = crate::pool::BlockId::physical(0);

    m.fill(f32::NEG_INFINITY);
    l.fill(0.0);
    out.fill(0.0);

    for kvh in 0..nkv {
        let h0 = kvh * group;
        let (k_ref, v_ref) = match order {
            BlockOrder::Nhd => storage.read_slots_ref(b0, 0, layer, run)?,
            BlockOrder::Hnd => storage.read_head_slots_ref(b0, 0, layer, kvh, run)?,
        };
        let stride = match order {
            BlockOrder::Nhd => nkv,
            BlockOrder::Hnd => 1,
        };
        let head_off = match order {
            BlockOrder::Nhd => kvh,
            BlockOrder::Hnd => 0,
        };
        for i in 0..n {
            let qpos = start + i;
            let intervals = query_intervals(qpos, p, opts.sink_tokens);
            for (iv_lo, iv_hi) in intervals {
                let lo = iv_lo.max(run_lo);
                let hi = iv_hi.min(run_hi);
                if lo >= hi {
                    continue;
                }
                let count = hi - lo;
                for h in h0..h0 + group {
                    let st = i * nh + h;
                    let qv = &q[st * hd..(st + 1) * hd];
                    let mut run_max = f32::NEG_INFINITY;
                    for (t, sc) in scores.iter_mut().enumerate().take(count) {
                        let j = lo + t;
                        let vec_idx = (j - run_lo) * stride + head_off;
                        let raw = dot_slots_ref(qv, k_ref, vec_idx, hd, f16_table) * p.scale;
                        let s = softcap(raw, opts.logit_softcap);
                        *sc = s;
                        run_max = run_max.max(s);
                    }
                    let new_m = m[st].max(run_max);
                    let acc = &mut out[st * hd..(st + 1) * hd];
                    if m[st] != f32::NEG_INFINITY && new_m != m[st] {
                        let c = (m[st] - new_m).exp();
                        l[st] *= c;
                        acc.iter_mut().for_each(|a| *a *= c);
                    }
                    m[st] = new_m;
                    for (t, &sc) in scores.iter().enumerate().take(count) {
                        let j = lo + t;
                        let e = (sc - new_m).exp();
                        l[st] += e;
                        let vec_idx = (j - run_lo) * stride + head_off;
                        axpy_slots_ref(acc, v_ref, vec_idx, hd, e, f16_table);
                    }
                }
            }
        }
    }
    Ok(AttentionStats {
        block_reads: 1,
        positions_read: run,
    })
}

/// Core zero-copy fast attention over a block slice for a single `(kv_head_range, block_range)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_fast_slice(
    storage: &CpuKvStorage,
    table: &[crate::pool::BlockId],
    bs: usize,
    layer: u32,
    start: usize,
    n: usize,
    q: &[f32],
    out: &mut [f32],
    m: &mut [f32],
    l: &mut [f32],
    scores: &mut [f32],
    scores_4: &mut [[f32; 4]],
    k_tile: &mut [f32],
    v_tile: &mut [f32],
    opts: &AttentionOptions,
    kvh_range: std::ops::Range<usize>,
    block_range: std::ops::Range<usize>,
) -> Result<AttentionStats, StorageError> {
    let p = &opts.params;
    let hd = p.head_dim;
    let nh = p.num_heads;
    let nkv = p.num_kv_heads;
    let group = nh / nkv;
    let end = start + n;
    let order = storage.order();
    let f16_table = (storage.format() == crate::StorageFormat::F16).then(format::f16_lut);
    let mut stats = AttentionStats::default();

    // Zero accumulators for this KV-head range.
    for i in 0..n {
        for kvh in kvh_range.clone() {
            let h0 = kvh * group;
            for h in h0..h0 + group {
                let st = i * nh + h;
                m[st] = f32::NEG_INFINITY;
                l[st] = 0.0;
                out[st * hd..(st + 1) * hd].fill(0.0);
            }
        }
    }

    let min_lo = p.lowest_key(start);
    let sink_end_global = opts.sink_tokens.min(min_lo);

    for kvh in kvh_range {
        let h0 = kvh * group;
        for b in block_range.clone() {
            let run_lo = b * bs;
            let run_hi = ((b + 1) * bs).min(end);
            if run_lo >= end {
                break;
            }
            // Skip blocks wholly between sink region and lowest window position.
            if run_hi <= min_lo && run_lo >= sink_end_global {
                continue;
            }
            let run = run_hi - run_lo;
            let (k_ref, v_ref) = match order {
                BlockOrder::Nhd => storage.read_slots_ref(table[b], 0, layer, run)?,
                BlockOrder::Hnd => storage.read_head_slots_ref(table[b], 0, layer, kvh, run)?,
            };
            let stride = match order {
                BlockOrder::Nhd => nkv,
                BlockOrder::Hnd => 1,
            };
            let head_off = match order {
                BlockOrder::Nhd => kvh,
                BlockOrder::Hnd => 0,
            };
            stats.block_reads += 1;
            stats.positions_read += run;

            // Zero-copy direct HND paths!
            if stride == 1 && head_off == 0 {
                if let (SlotsRef::F32(kf), SlotsRef::F32(vf)) = (k_ref, v_ref) {
                    attend_f32_tile(
                        kf,
                        vf,
                        run_lo,
                        run_hi,
                        start,
                        n,
                        h0,
                        group,
                        nh,
                        hd,
                        p.scale,
                        opts.logit_softcap,
                        p,
                        opts.sink_tokens,
                        q,
                        out,
                        m,
                        l,
                        scores,
                        scores_4,
                    );
                    continue;
                }
                #[cfg(feature = "simd")]
                if group >= 4 && group.is_multiple_of(4) {
                    match (k_ref, v_ref) {
                        (SlotsRef::F16(kh), SlotsRef::F16(vh)) => {
                            attend_fused_hnd_tile(
                                run_lo,
                                run_hi,
                                start,
                                n,
                                h0,
                                group,
                                nh,
                                hd,
                                p.scale,
                                opts.logit_softcap,
                                p,
                                opts.sink_tokens,
                                q,
                                out,
                                m,
                                l,
                                scores_4,
                                |q0, q1, q2, q3, t| {
                                    crate::simd::dot4_f16(q0, q1, q2, q3, &kh[t * hd..(t + 1) * hd])
                                },
                                |o0, o1, o2, o3, t, w0, w1, w2, w3| {
                                    crate::simd::axpy4_f16(
                                        o0,
                                        o1,
                                        o2,
                                        o3,
                                        &vh[t * hd..(t + 1) * hd],
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                    );
                                },
                            );
                            continue;
                        }
                        (SlotsRef::BF16(kb), SlotsRef::BF16(vb)) => {
                            attend_fused_hnd_tile(
                                run_lo,
                                run_hi,
                                start,
                                n,
                                h0,
                                group,
                                nh,
                                hd,
                                p.scale,
                                opts.logit_softcap,
                                p,
                                opts.sink_tokens,
                                q,
                                out,
                                m,
                                l,
                                scores_4,
                                |q0, q1, q2, q3, t| {
                                    crate::simd::dot4_bf16(q0, q1, q2, q3, &kb[t * hd..(t + 1) * hd])
                                },
                                |o0, o1, o2, o3, t, w0, w1, w2, w3| {
                                    crate::simd::axpy4_bf16(
                                        o0,
                                        o1,
                                        o2,
                                        o3,
                                        &vb[t * hd..(t + 1) * hd],
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                    );
                                },
                            );
                            continue;
                        }
                        (SlotsRef::Int8 { q: kq, scales: ks }, SlotsRef::Int8 { q: vq, scales: vs }) => {
                            attend_fused_hnd_tile(
                                run_lo,
                                run_hi,
                                start,
                                n,
                                h0,
                                group,
                                nh,
                                hd,
                                p.scale,
                                opts.logit_softcap,
                                p,
                                opts.sink_tokens,
                                q,
                                out,
                                m,
                                l,
                                scores_4,
                                |q0, q1, q2, q3, t| {
                                    let d = crate::simd::dot4_int8(q0, q1, q2, q3, &kq[t * hd..(t + 1) * hd]);
                                    let s = ks[t];
                                    [d[0] * s, d[1] * s, d[2] * s, d[3] * s]
                                },
                                |o0, o1, o2, o3, t, w0, w1, w2, w3| {
                                    let s = vs[t];
                                    crate::simd::axpy4_int8(
                                        o0,
                                        o1,
                                        o2,
                                        o3,
                                        &vq[t * hd..(t + 1) * hd],
                                        w0 * s,
                                        w1 * s,
                                        w2 * s,
                                        w3 * s,
                                    );
                                },
                            );
                            continue;
                        }
                        (
                            SlotsRef::Int4 {
                                packed: kp,
                                scales: ks,
                                ..
                            },
                            SlotsRef::Int4 {
                                packed: vp,
                                scales: vs,
                                ..
                            },
                        )
                        | (
                            SlotsRef::TurboInt4 {
                                packed: kp,
                                scales: ks,
                                ..
                            },
                            SlotsRef::TurboInt4 {
                                packed: vp,
                                scales: vs,
                                ..
                            },
                        ) => {
                            let phd = hd / 2;
                            attend_fused_hnd_tile(
                                run_lo,
                                run_hi,
                                start,
                                n,
                                h0,
                                group,
                                nh,
                                hd,
                                p.scale,
                                opts.logit_softcap,
                                p,
                                opts.sink_tokens,
                                q,
                                out,
                                m,
                                l,
                                scores_4,
                                |q0, q1, q2, q3, t| {
                                    let d =
                                        crate::simd::dot4_int4(q0, q1, q2, q3, &kp[t * phd..(t + 1) * phd]);
                                    let s = ks[t];
                                    [d[0] * s, d[1] * s, d[2] * s, d[3] * s]
                                },
                                |o0, o1, o2, o3, t, w0, w1, w2, w3| {
                                    let s = vs[t];
                                    crate::simd::axpy4_int4(
                                        o0,
                                        o1,
                                        o2,
                                        o3,
                                        &vp[t * phd..(t + 1) * phd],
                                        w0 * s,
                                        w1 * s,
                                        w2 * s,
                                        w3 * s,
                                    );
                                },
                            );
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            let tile_len = run * hd;
            let kt = &mut k_tile[..tile_len];
            let vt = &mut v_tile[..tile_len];
            decode_head_tile(k_ref, kt, run, hd, stride, head_off, f16_table);
            decode_head_tile(v_ref, vt, run, hd, stride, head_off, f16_table);
            attend_f32_tile(
                kt,
                vt,
                run_lo,
                run_hi,
                start,
                n,
                h0,
                group,
                nh,
                hd,
                p.scale,
                opts.logit_softcap,
                p,
                opts.sink_tokens,
                q,
                out,
                m,
                l,
                scores,
                scores_4,
            );
        }
    }
    Ok(stats)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn normalize_heads(
    out: &mut [f32],
    l: &[f32],
    hd: usize,
    nh: usize,
    n: usize,
    kvh_range: std::ops::Range<usize>,
    group: usize,
) {
    for i in 0..n {
        for kvh in kvh_range.clone() {
            let h0 = kvh * group;
            for h in h0..h0 + group {
                let st = i * nh + h;
                if l[st] > 0.0 {
                    let inv = 1.0 / l[st];
                    out[st * hd..(st + 1) * hd].iter_mut().for_each(|a| *a *= inv);
                }
            }
        }
    }
}

impl PagedKvCache<CpuKvStorage> {
    /// Zero-copy, SIMD-friendly paged attention with reusable [`AttendScratch`] buffers.
    ///
    /// Works directly on borrowed [`SlotsRef`] slices across all 6 storage formats and both
    /// `BlockOrder::Nhd` and `BlockOrder::Hnd`, outer-looping by KV head for optimal L1 reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_fast(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        out: &mut [f32],
        opts: &AttentionOptions,
        scratch: &mut AttendScratch,
    ) -> Result<AttentionStats, CacheError> {
        self.check_poison()?;
        let p = &opts.params;
        let w = self.storage().token_width();
        self.storage_result(opts.validate(w))?;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) || out.len() != q.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q/out (must be a non-zero multiple of num_heads * head_dim, equal lengths)",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager().len(seq).unwrap_or(0),
        })?;
        self.manager().slot(seq, end - 1)?;
        let bs = self.manager().config().block_size as usize;
        let table = self.manager().block_table(seq)?;
        let num_blocks = end.div_ceil(bs);

        scratch.m.resize(n * nh, f32::NEG_INFINITY);
        scratch.l.resize(n * nh, 0.0);
        scratch.scores.resize(bs, 0.0);
        scratch.scores_4.resize(bs, [0.0; 4]);
        scratch.k_tile.resize(bs * hd, 0.0);
        scratch.v_tile.resize(bs * hd, 0.0);

        let is_turbo = self.storage().format() == crate::StorageFormat::TurboInt4;
        let q_use: &[f32] = if is_turbo {
            scratch.q_rot.clear();
            scratch.q_rot.extend_from_slice(q);
            fwht_heads(&mut scratch.q_rot, hd);
            &scratch.q_rot
        } else {
            q
        };

        let stats = attend_fast_slice(
            self.storage(),
            table,
            bs,
            layer,
            start,
            n,
            q_use,
            out,
            &mut scratch.m,
            &mut scratch.l,
            &mut scratch.scores,
            &mut scratch.scores_4,
            &mut scratch.k_tile,
            &mut scratch.v_tile,
            opts,
            0..nkv,
            0..num_blocks,
        );
        let stats = self.storage_result(stats)?;
        normalize_heads(out, &scratch.l, hd, nh, n, 0..nkv, nh / nkv);
        if is_turbo {
            fwht_heads(out, hd);
        }
        Ok(stats)
    }

    /// Multi-threaded CPU paged attention via `std::thread::scope`.
    ///
    /// * Parallelizes across KV heads when `num_kv_heads >= num_threads` or prefill `n > 1`.
    /// * Uses **CPU Flash-Decoding Split-K** (block partitioning + exact online-softmax
    ///   log-sum-exp merge) for single-token long-context decode when `num_kv_heads < num_threads`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_parallel(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        out: &mut [f32],
        opts: &AttentionOptions,
        num_threads: usize,
    ) -> Result<AttentionStats, CacheError> {
        let threads = num_threads.max(1);
        if threads == 1 {
            let mut scratch = AttendScratch::new();
            return self.attend_fast(seq, layer, start, q, out, opts, &mut scratch);
        }
        self.check_poison()?;
        let p = &opts.params;
        let w = self.storage().token_width();
        self.storage_result(opts.validate(w))?;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) || out.len() != q.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q/out",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager().len(seq).unwrap_or(0),
        })?;
        self.manager().slot(seq, end - 1)?;
        let bs = self.manager().config().block_size as usize;
        let table = self.manager().block_table(seq)?;
        let num_blocks = end.div_ceil(bs);
        let group = nh / nkv;
        let is_turbo = self.storage().format() == crate::StorageFormat::TurboInt4;
        let mut q_rot_buf = Vec::new();
        let q: &[f32] = if is_turbo {
            q_rot_buf.extend_from_slice(q);
            fwht_heads(&mut q_rot_buf, hd);
            &q_rot_buf
        } else {
            q
        };

        // Split-K mode for single-token long-context decode.
        if n == 1 && num_blocks >= 8 && (nkv < threads || num_blocks >= threads * 4) {
            let splits = threads.min(num_blocks);
            let blocks_per = num_blocks.div_ceil(splits);
            type SplitOut = (Vec<f32>, Vec<f32>, Vec<f32>, AttentionStats);
            let partials: Vec<Result<SplitOut, StorageError>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..splits)
                    .filter_map(|sp| {
                        let lo = sp * blocks_per;
                        let hi = ((sp + 1) * blocks_per).min(num_blocks);
                        if lo >= hi {
                            return None;
                        }
                        let storage = self.storage();
                        Some(s.spawn(move || {
                            let mut pout = vec![0.0f32; row];
                            let mut pm = vec![f32::NEG_INFINITY; nh];
                            let mut pl = vec![0.0f32; nh];
                            let mut pscores = vec![0.0f32; bs];
                            let mut pscores_4 = vec![[0.0f32; 4]; bs];
                            let mut pkt = vec![0.0f32; bs * hd];
                            let mut pvt = vec![0.0f32; bs * hd];
                            let st = attend_fast_slice(
                                storage,
                                table,
                                bs,
                                layer,
                                start,
                                1,
                                q,
                                &mut pout,
                                &mut pm,
                                &mut pl,
                                &mut pscores,
                                &mut pscores_4,
                                &mut pkt,
                                &mut pvt,
                                opts,
                                0..nkv,
                                lo..hi,
                            )?;
                            Ok((pout, pm, pl, st))
                        }))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // Exact online-softmax log-sum-exp reduction across splits.
            let mut m = vec![f32::NEG_INFINITY; nh];
            let mut l = vec![0.0f32; nh];
            out.fill(0.0);
            let mut total_stats = AttentionStats::default();
            for part in partials {
                let (pout, pm, pl, st) = self.storage_result(part)?;
                total_stats.block_reads += st.block_reads;
                total_stats.positions_read += st.positions_read;
                for h in 0..nh {
                    if pl[h] == 0.0 {
                        continue;
                    }
                    let new_m = m[h].max(pm[h]);
                    let scale_prev = if m[h] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[h] - new_m).exp()
                    };
                    let scale_cur = (pm[h] - new_m).exp();
                    l[h] = l[h] * scale_prev + pl[h] * scale_cur;
                    m[h] = new_m;
                    let dst = &mut out[h * hd..(h + 1) * hd];
                    let src = &pout[h * hd..(h + 1) * hd];
                    for (a, &b) in dst.iter_mut().zip(src) {
                        *a = *a * scale_prev + b * scale_cur;
                    }
                }
            }
            normalize_heads(out, &l, hd, nh, 1, 0..nkv, group);
            if is_turbo {
                fwht_heads(out, hd);
            }
            return Ok(total_stats);
        }

        // Head-parallel path.
        let out_len = out.len();
        let workers = threads.min(nkv);
        let heads_per = nkv.div_ceil(workers);
        type HeadPart = (Vec<f32>, Vec<f32>, AttentionStats);
        let parts: Vec<Result<HeadPart, StorageError>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .filter_map(|wi| {
                    let lo = wi * heads_per;
                    let hi = ((wi + 1) * heads_per).min(nkv);
                    if lo >= hi {
                        return None;
                    }
                    let storage = self.storage();
                    Some(s.spawn(move || {
                        let mut pout = vec![0.0f32; out_len];
                        let mut pm = vec![f32::NEG_INFINITY; n * nh];
                        let mut pl = vec![0.0f32; n * nh];
                        let mut pscores = vec![0.0f32; bs];
                        let mut pscores_4 = vec![[0.0f32; 4]; bs];
                        let mut pkt = vec![0.0f32; bs * hd];
                        let mut pvt = vec![0.0f32; bs * hd];
                        let st = attend_fast_slice(
                            storage,
                            table,
                            bs,
                            layer,
                            start,
                            n,
                            q,
                            &mut pout,
                            &mut pm,
                            &mut pl,
                            &mut pscores,
                            &mut pscores_4,
                            &mut pkt,
                            &mut pvt,
                            opts,
                            lo..hi,
                            0..num_blocks,
                        )?;
                        normalize_heads(&mut pout, &pl, hd, nh, n, lo..hi, group);
                        Ok((pout, vec![lo as f32, hi as f32], st))
                    }))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut total_stats = AttentionStats::default();
        for part in parts {
            let (pout, bounds, st) = self.storage_result(part)?;
            let (lo, hi) = (bounds[0] as usize, bounds[1] as usize);
            total_stats.block_reads += st.block_reads;
            total_stats.positions_read += st.positions_read;
            for i in 0..n {
                for kvh in lo..hi {
                    let h0 = kvh * group;
                    let off = (i * nh + h0) * hd;
                    let len = group * hd;
                    out[off..off + len].copy_from_slice(&pout[off..off + len]);
                }
            }
        }
        if is_turbo {
            fwht_heads(out, hd);
        }
        Ok(total_stats)
    }

    /// Runs [`Self::attend_fast`] in parallel across a batch of sequences sharing the same layer.
    pub fn attend_batch(
        &self,
        layer: u32,
        requests: &[(SeqId, usize, &[f32])],
        outs: &mut [&mut [f32]],
        opts: &AttentionOptions,
        num_threads: usize,
    ) -> Result<Vec<AttentionStats>, CacheError> {
        self.check_poison()?;
        if requests.len() != outs.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "batch requests vs outs",
                expected: requests.len(),
                got: outs.len(),
            }));
        }
        if num_threads <= 1 || requests.len() <= 1 {
            let mut scratch = AttendScratch::new();
            let mut stats = Vec::with_capacity(requests.len());
            for (&(seq, start, q), out) in requests.iter().zip(outs.iter_mut()) {
                stats.push(self.attend_fast(seq, layer, start, q, out, opts, &mut scratch)?);
            }
            return Ok(stats);
        }
        std::thread::scope(|s| {
            let handles: Vec<_> = requests
                .iter()
                .zip(outs.iter_mut())
                .map(|(&(seq, start, q), out)| {
                    s.spawn(move || {
                        let mut scratch = AttendScratch::new();
                        self.attend_fast(seq, layer, start, q, out, opts, &mut scratch)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    /// Runs multi-threaded CPU paged attention using a persistent [`AttendPool`].
    ///
    /// Avoids per-call OS thread creation (`std::thread::scope`) and reuses per-worker scratch
    /// buffers, cutting dispatch overhead from ~150 us to ~2-5 us while keeping 100% safe Rust.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_with_pool(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        out: &mut [f32],
        opts: &AttentionOptions,
        pool: &AttendPool,
    ) -> Result<AttentionStats, CacheError> {
        let threads = pool.num_threads();
        if threads <= 1 {
            let mut scratch = AttendScratch::new();
            return self.attend_fast(seq, layer, start, q, out, opts, &mut scratch);
        }
        self.check_poison()?;
        let p = &opts.params;
        let w = self.storage().token_width();
        self.storage_result(opts.validate(w))?;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) || out.len() != q.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q/out",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager().len(seq).unwrap_or(0),
        })?;
        self.manager().slot(seq, end - 1)?;
        let bs = self.manager().config().block_size as usize;
        let table = self.manager().block_table(seq)?;
        let num_blocks = end.div_ceil(bs);
        let group = nh / nkv;

        let split_k = n == 1 && num_blocks >= 8 && (nkv < threads || num_blocks >= threads * 4);
        let workers = if split_k {
            threads.min(num_blocks)
        } else {
            threads.min(nkv)
        };
        if workers <= 1 {
            let mut scratch = AttendScratch::new();
            return self.attend_fast(seq, layer, start, q, out, opts, &mut scratch);
        }

        let storage_arc = Arc::clone(&self.storage);
        let is_turbo = self.storage().format() == crate::StorageFormat::TurboInt4;
        let mut q_rot_buf = Vec::new();
        let q_use: &[f32] = if is_turbo {
            q_rot_buf.extend_from_slice(q);
            fwht_heads(&mut q_rot_buf, hd);
            &q_rot_buf
        } else {
            q
        };
        let results = pool.dispatch(
            storage_arc,
            table,
            bs,
            layer,
            start,
            n,
            q_use,
            *opts,
            split_k,
            workers,
            num_blocks,
            nkv,
        );
        // All workers dropped their `Arc<CpuKvStorage>` before `dispatch` returned.
        let mut total_stats = AttentionStats::default();
        if split_k {
            let mut m = vec![f32::NEG_INFINITY; nh];
            let mut l = vec![0.0f32; nh];
            out.fill(0.0);
            for slot in results {
                let res = slot.expect("worker produced result");
                let (pout, pm, pl, _, _, st) = self.storage_result(res)?;
                total_stats.block_reads += st.block_reads;
                total_stats.positions_read += st.positions_read;
                for h in 0..nh {
                    if pl[h] == 0.0 {
                        continue;
                    }
                    let new_m = m[h].max(pm[h]);
                    let scale_prev = if m[h] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        fast_exp(m[h] - new_m)
                    };
                    let scale_cur = fast_exp(pm[h] - new_m);
                    l[h] = l[h] * scale_prev + pl[h] * scale_cur;
                    m[h] = new_m;
                    let dst = &mut out[h * hd..(h + 1) * hd];
                    let src = &pout[h * hd..(h + 1) * hd];
                    for (a, &b) in dst.iter_mut().zip(src) {
                        *a = *a * scale_prev + b * scale_cur;
                    }
                }
            }
            normalize_heads(out, &l, hd, nh, 1, 0..nkv, group);
        } else {
            for slot in results {
                let res = slot.expect("worker produced result");
                let (pout, _, _, lo, hi, st) = self.storage_result(res)?;
                total_stats.block_reads += st.block_reads;
                total_stats.positions_read += st.positions_read;
                for i in 0..n {
                    for kvh in lo..hi {
                        let h0 = kvh * group;
                        let off = (i * nh + h0) * hd;
                        let len = group * hd;
                        out[off..off + len].copy_from_slice(&pout[off..off + len]);
                    }
                }
            }
        }
        if is_turbo {
            fwht_heads(out, hd);
        }
        Ok(total_stats)
    }

    /// Computes per-block cumulative attention probability mass for H2O (NeurIPS 2023) /
    /// SnapKV (NeurIPS 2024) heavy-hitter compaction ([`PagedKvCache::compact_heavy_hitter`]).
    ///
    /// Evaluates the observation queries `q` at positions `start..start + n` against `seq` in
    /// `layer` and returns a `Vec<f32>` of length `block_table(seq).len()` where entry `b` is
    /// the mean attention probability mass received by logical block `b` across all `(query, head)`
    /// pairs (`sum ≈ 1.0`). Works across all 7 formats (including Hadamard-space `TurboInt4`).
    pub fn score_blocks(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        opts: &AttentionOptions,
    ) -> Result<Vec<f32>, CacheError> {
        self.check_poison()?;
        let p = &opts.params;
        let w = self.storage().token_width();
        self.storage_result(opts.validate(w))?;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q (must be a non-zero multiple of num_heads * head_dim)",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager().len(seq).unwrap_or(0),
        })?;
        self.manager().slot(seq, end - 1)?;
        let bs = self.manager().config().block_size as usize;
        let table = self.manager().block_table(seq)?;
        let total_blocks = table.len();
        let active_blocks = end.div_ceil(bs);
        let group = nh / nkv;
        let order = self.storage().order();
        let is_turbo = self.storage().format() == crate::StorageFormat::TurboInt4;
        let f16_table = (self.storage().format() == crate::StorageFormat::F16).then(format::f16_lut);

        let mut q_rot_buf = Vec::new();
        let q_use: &[f32] = if is_turbo {
            q_rot_buf.extend_from_slice(q);
            fwht_heads(&mut q_rot_buf, hd);
            &q_rot_buf
        } else {
            q
        };

        let mut block_scores = vec![0.0f32; total_blocks];
        let mut k_tile = vec![0.0f32; bs * hd];
        // Per-(query, head) softmax logits across all attended positions `0..end`.
        let mut logits = vec![f32::NEG_INFINITY; end];
        let norm = 1.0 / (n * nh) as f32;

        for kvh in 0..nkv {
            let h0 = kvh * group;
            for i in 0..n {
                let qpos = start + i;
                let intervals = query_intervals(qpos, p, opts.sink_tokens);
                for h in h0..h0 + group {
                    let qv = &q_use[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                    logits[..end].fill(f32::NEG_INFINITY);
                    let mut rmax = f32::NEG_INFINITY;
                    for (b, &bid) in table.iter().enumerate().take(active_blocks) {
                        let run_lo = b * bs;
                        let run_hi = ((b + 1) * bs).min(end);
                        let run = run_hi - run_lo;
                        let mut any_iv = false;
                        for &(iv_lo, iv_hi) in &intervals {
                            if iv_lo.max(run_lo) < iv_hi.min(run_hi) {
                                any_iv = true;
                                break;
                            }
                        }
                        if !any_iv {
                            continue;
                        }
                        let (k_ref, _) = match order {
                            BlockOrder::Nhd => {
                                self.storage_result(self.storage().read_slots_ref(bid, 0, layer, run))?
                            }
                            BlockOrder::Hnd => self.storage_result(
                                self.storage().read_head_slots_ref(bid, 0, layer, kvh, run),
                            )?,
                        };
                        let stride = match order {
                            BlockOrder::Nhd => nkv,
                            BlockOrder::Hnd => 1,
                        };
                        let head_off = match order {
                            BlockOrder::Nhd => kvh,
                            BlockOrder::Hnd => 0,
                        };
                        decode_head_tile(
                            k_ref,
                            &mut k_tile[..run * hd],
                            run,
                            hd,
                            stride,
                            head_off,
                            f16_table,
                        );
                        for &(iv_lo, iv_hi) in &intervals {
                            let lo = iv_lo.max(run_lo);
                            let hi = iv_hi.min(run_hi);
                            for (pos, logit) in logits.iter_mut().enumerate().take(hi).skip(lo) {
                                let t = pos - run_lo;
                                let raw = dot_f32_8(qv, &k_tile[t * hd..(t + 1) * hd]) * p.scale;
                                let s = softcap(raw, opts.logit_softcap);
                                *logit = s;
                                rmax = rmax.max(s);
                            }
                        }
                    }
                    if rmax == f32::NEG_INFINITY {
                        continue;
                    }
                    let mut denom = 0.0f32;
                    for &s in &logits[..end] {
                        if s != f32::NEG_INFINITY {
                            denom += fast_exp(s - rmax);
                        }
                    }
                    if denom > 0.0 {
                        let scale = norm / denom;
                        for (b, chunk) in logits[..end].chunks(bs).enumerate() {
                            let mut mass = 0.0f32;
                            for &s in chunk {
                                if s != f32::NEG_INFINITY {
                                    mass += fast_exp(s - rmax);
                                }
                            }
                            block_scores[b] += mass * scale;
                        }
                    }
                }
            }
        }
        Ok(block_scores)
    }
}

// ---- Persistent zero-unsafe worker thread pool (`AttendPool`) -------------------------

#[derive(Default)]
struct WorkerBufs {
    out: Vec<f32>,
    m: Vec<f32>,
    l: Vec<f32>,
    scores: Vec<f32>,
    scores_4: Vec<[f32; 4]>,
    k_tile: Vec<f32>,
    v_tile: Vec<f32>,
}

struct PoolJob {
    storage: Arc<CpuKvStorage>,
    table: Vec<BlockId>,
    q: Vec<f32>,
    bs: usize,
    layer: u32,
    start: usize,
    n: usize,
    opts: AttentionOptions,
    split_k: bool,
    active_workers: usize,
    num_blocks: usize,
    nkv: usize,
}

type WorkerOut = (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, AttentionStats);

struct PoolShared {
    epoch: AtomicU64,
    remaining: AtomicUsize,
    shutdown: AtomicBool,
    job: Mutex<Option<Arc<PoolJob>>>,
    results: Vec<Mutex<Option<Result<WorkerOut, StorageError>>>>,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

impl PoolShared {
    fn execute_slice(&self, worker_idx: usize, job: &PoolJob, bufs: &mut WorkerBufs) {
        if worker_idx >= job.active_workers {
            return;
        }
        let p = &job.opts.params;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let out_len = job.n * nh * hd;
        bufs.out.resize(out_len, 0.0);
        bufs.m.resize(job.n * nh, f32::NEG_INFINITY);
        bufs.l.resize(job.n * nh, 0.0);
        bufs.scores.resize(job.bs, 0.0);
        bufs.scores_4.resize(job.bs, [0.0; 4]);
        bufs.k_tile.resize(job.bs * hd, 0.0);
        bufs.v_tile.resize(job.bs * hd, 0.0);

        let (kvh_range, block_range) = if job.split_k {
            let per = job.num_blocks.div_ceil(job.active_workers);
            let lo = worker_idx * per;
            let hi = ((worker_idx + 1) * per).min(job.num_blocks);
            (0..nkv, lo..hi)
        } else {
            let per = job.nkv.div_ceil(job.active_workers);
            let lo = worker_idx * per;
            let hi = ((worker_idx + 1) * per).min(job.nkv);
            (lo..hi, 0..job.num_blocks)
        };
        let res = attend_fast_slice(
            &job.storage,
            &job.table,
            job.bs,
            job.layer,
            job.start,
            job.n,
            &job.q,
            &mut bufs.out,
            &mut bufs.m,
            &mut bufs.l,
            &mut bufs.scores,
            &mut bufs.scores_4,
            &mut bufs.k_tile,
            &mut bufs.v_tile,
            &job.opts,
            kvh_range.clone(),
            block_range,
        )
        .map(|st| {
            if !job.split_k {
                normalize_heads(&mut bufs.out, &bufs.l, hd, nh, job.n, kvh_range.clone(), nh / nkv);
            }
            (
                bufs.out.clone(),
                bufs.m.clone(),
                bufs.l.clone(),
                kvh_range.start,
                kvh_range.end,
                st,
            )
        });
        *self.results[worker_idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    }
}

/// Persistent thread pool for low-latency CPU paged attention ([`PagedKvCache::attend_with_pool`]).
///
/// Spawns `num_threads.saturating_sub(1)` background workers (the caller thread executes slice 0)
/// with spin-then-park wakeup and reusable per-worker scratch buffers. 100% safe Rust.
pub struct AttendPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    caller_bufs: Mutex<WorkerBufs>,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Serializes calls to `dispatch` so concurrent callers cannot clobber `job`.
    dispatch_lock: Mutex<()>,
}

impl std::fmt::Debug for AttendPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttendPool")
            .field("num_threads", &self.num_threads)
            .finish()
    }
}

impl AttendPool {
    /// Creates a pool using `num_threads` total threads (at least 1).
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let results = (0..num_threads).map(|_| Mutex::new(None)).collect();
        let shared = Arc::new(PoolShared {
            epoch: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: Mutex::new(None),
            results,
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_idx in 1..num_threads {
            let shared = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut seen_epoch = 0u64;
                let mut bufs = WorkerBufs::default();
                loop {
                    // Brief spin before parking to avoid OS wake latency on tight decode loops.
                    let mut cur = shared.epoch.load(Ordering::Acquire);
                    if cur == seen_epoch {
                        for _ in 0..2000 {
                            std::hint::spin_loop();
                            cur = shared.epoch.load(Ordering::Acquire);
                            if cur != seen_epoch || shared.shutdown.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                    if cur == seen_epoch {
                        if shared.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        let guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                        if shared.epoch.load(Ordering::Acquire) == seen_epoch
                            && !shared.shutdown.load(Ordering::Acquire)
                        {
                            drop(shared.wake_cv.wait(guard));
                        }
                        cur = shared.epoch.load(Ordering::Acquire);
                        if cur == seen_epoch {
                            if shared.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        }
                    }
                    seen_epoch = cur;
                    let job = shared.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    if let Some(job) = job {
                        shared.execute_slice(worker_idx, &job, &mut bufs);
                        drop(job);
                        if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let _g = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                            shared.done_cv.notify_one();
                        }
                    }
                }
            }));
        }
        AttendPool {
            num_threads,
            shared,
            caller_bufs: Mutex::new(WorkerBufs::default()),
            handles,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Total threads participating in each dispatch (including the calling thread).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        storage: Arc<CpuKvStorage>,
        table: &[BlockId],
        bs: usize,
        layer: u32,
        start: usize,
        n: usize,
        q: &[f32],
        opts: AttentionOptions,
        split_k: bool,
        active_workers: usize,
        num_blocks: usize,
        nkv: usize,
    ) -> Vec<Option<Result<WorkerOut, StorageError>>> {
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let bg_workers = self.num_threads.saturating_sub(1);
        let job = Arc::new(PoolJob {
            storage,
            table: table.to_vec(),
            q: q.to_vec(),
            bs,
            layer,
            start,
            n,
            opts,
            split_k,
            active_workers,
            num_blocks,
            nkv,
        });
        *self.shared.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&job));
        self.shared.remaining.store(bg_workers, Ordering::Release);
        {
            let _g = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }

        // Caller runs slice 0.
        {
            let mut bufs = self.caller_bufs.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.execute_slice(0, &job, &mut bufs);
        }
        drop(job);

        // Wait for all background workers to release their Arc<CpuKvStorage> clones.
        if bg_workers > 0 {
            let mut rem = self.shared.remaining.load(Ordering::Acquire);
            if rem > 0 {
                for _ in 0..4000 {
                    std::hint::spin_loop();
                    rem = self.shared.remaining.load(Ordering::Acquire);
                    if rem == 0 {
                        break;
                    }
                }
            }
            if rem > 0 {
                let mut guard = self.shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.shared.remaining.load(Ordering::Acquire) > 0 {
                    guard = self.shared.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        // Clear job so no `Arc<CpuKvStorage>` reference lingers in pool state.
        *self.shared.job.lock().unwrap_or_else(|e| e.into_inner()) = None;

        (0..active_workers)
            .map(|i| {
                self.shared.results[i]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
            })
            .collect()
    }
}

impl Drop for AttendPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Dense reference attention (obviously correct, `f64` accumulation) with default options.
pub fn dense_reference(p: &AttentionParams, start: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    dense_reference_with_options(&AttentionOptions::from_params(*p), start, q, k, v)
}

/// Dense reference attention supporting StreamingLLM sinks and Gemma logit softcapping.
pub fn dense_reference_with_options(
    opts: &AttentionOptions,
    start: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Vec<f32> {
    let p = &opts.params;
    let (hd, nh) = (p.head_dim, p.num_heads);
    let w = p.num_kv_heads * hd;
    let n = q.len() / (nh * hd);
    let group = nh / p.num_kv_heads;
    let mut out = vec![0f32; q.len()];
    for i in 0..n {
        let qpos = start + i;
        let intervals = query_intervals(qpos, p, opts.sink_tokens);
        let positions: Vec<usize> = (intervals[0].0..intervals[0].1)
            .chain(intervals[1].0..intervals[1].1)
            .collect();
        for h in 0..nh {
            let kvh = h / group;
            let qv = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
            let scores: Vec<f64> = positions
                .iter()
                .map(|&j| {
                    let kv = &k[j * w + kvh * hd..j * w + (kvh + 1) * hd];
                    let raw =
                        qv.iter().zip(kv).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * p.scale as f64;
                    match opts.logit_softcap {
                        Some(c) => (c as f64) * (raw / c as f64).tanh(),
                        None => raw,
                    }
                })
                .collect();
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                let acc: f64 = positions
                    .iter()
                    .zip(&e)
                    .map(|(&j, &ej)| ej * v[j * w + kvh * hd + d] as f64)
                    .sum();
                out[(i * nh + h) * hd + d] = (acc / z) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::StorageFormat;
    use crate::{CacheConfig, DType};

    fn geom(nh: u32, nkv: u32, hd: u32, layers: u32) -> ModelGeometry {
        ModelGeometry {
            name: "t".into(),
            num_layers: layers,
            num_query_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            dtype: DType::F32,
        }
    }

    fn pseudo(seed: u64, n: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn check<S: KvStorage>(
        mut c: PagedKvCache<S>,
        g: &ModelGeometry,
        len: usize,
        window: Option<usize>,
        tol: f32,
    ) {
        let w = (g.num_kv_heads * g.head_dim) as usize;
        let prompt: Vec<u32> = (0..len as u32).collect();
        let a = c.create_sequence(0, &prompt).unwrap();
        let mut p = AttentionParams::for_geometry(g);
        p.window = window;
        for layer in 0..g.num_layers {
            let k = pseudo(layer as u64 * 2 + 1, len * w);
            let v = pseudo(layer as u64 * 2 + 2, len * w);
            c.write_range(a.seq, 0, layer, &k, &v).unwrap();
            let (mut ks, mut vs) = (vec![0f32; len * w], vec![0f32; len * w]);
            c.read_range_into(a.seq, 0, layer, &mut ks, &mut vs).unwrap();
            for start in [0, len / 2, len - 1] {
                let n = len - start;
                let q = pseudo(100 + start as u64 + layer as u64, n * p.num_heads * p.head_dim);
                let want = dense_reference(&p, start, &q, &ks, &vs);
                let mut got = vec![0f32; q.len()];
                let st = c.attend(a.seq, layer, start, &q, &mut got, &p).unwrap();
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(err <= tol, "len {len} start {start} window {window:?}: err {err}");
                let lo = p.lowest_key(start);
                assert_eq!(st.positions_read, len - lo);
                assert!(st.block_reads <= (len - lo).div_ceil(c.manager().config().block_size as usize) + 1);
            }
        }
    }

    #[test]
    fn matches_dense_reference_for_mha_gqa_mqa_and_block_boundaries() {
        for (nh, nkv) in [(4, 4), (8, 2), (4, 1)] {
            let g = geom(nh, nkv, 16, 2);
            for len in [1, 7, 8, 9, 16, 17, 33] {
                let cfg = CacheConfig {
                    block_size: 8,
                    num_blocks: 8,
                    enable_prefix_caching: true,
                };
                check(PagedKvCache::new_cpu(&g, cfg), &g, len, None, 2e-6);
            }
        }
    }

    #[test]
    fn sliding_window_matches_reference() {
        let g = geom(4, 2, 8, 1);
        for win in [1, 3, 8, 9, 100] {
            let cfg = CacheConfig {
                block_size: 4,
                num_blocks: 16,
                enable_prefix_caching: false,
            };
            check(PagedKvCache::new_cpu(&g, cfg), &g, 23, Some(win), 2e-6);
        }
    }

    #[test]
    fn fast_exp_matches_std_exp_across_softmax_domain() {
        let mut max_err = 0.0f32;
        for i in 0..=10000 {
            let x = -(i as f32) * 0.01;
            let got = fast_exp(x);
            let want = x.exp();
            max_err = max_err.max((got - want).abs());
        }
        assert!(max_err <= 3e-7, "fast_exp max_err={max_err}");
        assert_eq!(fast_exp(0.0), 1.0);
        assert_eq!(fast_exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(fast_exp(-100.0), 0.0);
    }

    #[test]
    fn attend_with_pool_matches_reference_all_formats_and_allows_mutation() {
        let g = geom(16, 4, 32, 1);
        let cfg = CacheConfig {
            block_size: 8,
            num_blocks: 32,
            enable_prefix_caching: true,
        };
        let w = (g.num_kv_heads * g.head_dim) as usize;
        let len = 132;
        let p = AttentionParams::for_geometry(&g);
        let mut opts = AttentionOptions::from_params(p);
        opts.sink_tokens = 2;
        opts.logit_softcap = Some(30.0);
        let k = pseudo(71, len * w);
        let v = pseudo(72, len * w);
        let q = pseudo(73, p.num_heads * p.head_dim);
        let pool = AttendPool::new(4);

        for f in StorageFormat::ALL {
            for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
                let mut c = PagedKvCache::new_cpu_with_options(&g, cfg, f, order).unwrap();
                let a = c
                    .create_sequence(0, &(0..len as u32).collect::<Vec<_>>())
                    .unwrap();
                c.write_range(a.seq, 0, 0, &k, &v).unwrap();
                c.mark_computed(a.seq, len).unwrap();
                let (mut ks, mut vs) = (vec![0f32; len * w], vec![0f32; len * w]);
                c.read_range_into(a.seq, 0, 0, &mut ks, &mut vs).unwrap();
                let want = dense_reference_with_options(&opts, len - 1, &q, &ks, &vs);
                let mut got = vec![0f32; q.len()];
                c.attend_with_pool(a.seq, 0, len - 1, &q, &mut got, &opts, &pool)
                    .unwrap();
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(err <= 6e-6, "pool {f} {order:?}: err {err}");
                // Must allow subsequent mutation (`Arc::get_mut` succeeds because workers released clones).
                c.append_tokens(a.seq, &[999]).unwrap();
                c.release(a.seq).unwrap();
            }
        }
    }

    #[test]
    fn works_on_all_six_formats_for_attend_and_attend_fast() {
        let g = geom(8, 2, 16, 1);
        let cfg = CacheConfig {
            block_size: 8,
            num_blocks: 8,
            enable_prefix_caching: true,
        };
        let w = (g.num_kv_heads * g.head_dim) as usize;
        let len = 29;
        let p = AttentionParams::for_geometry(&g);
        let opts = AttentionOptions::from_params(p);
        let k = pseudo(11, len * w);
        let v = pseudo(22, len * w);
        let q = pseudo(33, 4 * p.num_heads * p.head_dim);
        for f in StorageFormat::ALL {
            for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
                let mut c = PagedKvCache::new_cpu_with_options(&g, cfg, f, order).unwrap();
                let a = c
                    .create_sequence(0, &(0..len as u32).collect::<Vec<_>>())
                    .unwrap();
                c.write_range(a.seq, 0, 0, &k, &v).unwrap();
                let (mut ks, mut vs) = (vec![0f32; len * w], vec![0f32; len * w]);
                c.read_range_into(a.seq, 0, 0, &mut ks, &mut vs).unwrap();
                let want = dense_reference(&p, len - 4, &q, &ks, &vs);
                let mut got = vec![0f32; q.len()];
                let mut scratch = AttendScratch::new();
                c.attend_fast(a.seq, 0, len - 4, &q, &mut got, &opts, &mut scratch)
                    .unwrap();
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(err <= 6e-6, "{f} {order:?}: err {err}");
            }
        }
    }

    #[test]
    fn shared_prefix_and_cow_fork_attend_their_own_tokens() {
        let g = geom(4, 2, 8, 1);
        let w = 16;
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 16,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&g, cfg);
        let p = AttentionParams::for_geometry(&g);
        let prompt: Vec<u32> = (0..10).collect();
        let a = c.create_sequence(0, &prompt).unwrap();
        let (k, v) = (pseudo(1, 10 * w), pseudo(2, 10 * w));
        c.write_range(a.seq, 0, 0, &k, &v).unwrap();
        c.mark_computed(a.seq, 10).unwrap();
        let b = c.fork(a.seq).unwrap();
        c.append_tokens(a.seq, &[100]).unwrap();
        c.append_tokens(b, &[200]).unwrap();
        let (ka, va) = (pseudo(3, w), pseudo(4, w));
        let (kb, vb) = (pseudo(5, w), pseudo(6, w));
        c.write(a.seq, 10, 0, &ka, &va).unwrap();
        c.write(b, 10, 0, &kb, &vb).unwrap();
        let q = pseudo(9, 4 * 8);
        for (s, kn, vn) in [(a.seq, &ka, &va), (b, &kb, &vb)] {
            let kf: Vec<f32> = k.iter().chain(kn.iter()).copied().collect();
            let vf: Vec<f32> = v.iter().chain(vn.iter()).copied().collect();
            let want = dense_reference(&p, 10, &q, &kf, &vf);
            let mut got = vec![0f32; q.len()];
            c.attend(s, 0, 10, &q, &mut got, &p).unwrap();
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 2e-6, "{err}");
        }
    }

    #[test]
    fn rejects_bad_arguments() {
        let g = geom(4, 2, 8, 1);
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 4,
            enable_prefix_caching: false,
        };
        let mut c = PagedKvCache::with_storage(cfg, CpuKvStorage::new(&g, 4, 4)).unwrap();
        let a = c.create_sequence(0, &[1, 2, 3]).unwrap();
        let p = AttentionParams::for_geometry(&g);
        let mut out = vec![0f32; 32];
        assert!(matches!(
            c.attend(a.seq, 0, 3, &[0.0; 32], &mut out, &p),
            Err(CacheError::PositionOutOfRange { .. })
        ));
        assert!(c.attend(a.seq, 0, 0, &[0.0; 31], &mut out[..31], &p).is_err());
        let bad = AttentionParams { num_kv_heads: 3, ..p };
        assert!(c.attend(a.seq, 0, 0, &[0.0; 32], &mut out, &bad).is_err());
        let bad = AttentionParams { window: Some(0), ..p };
        assert!(c.attend(a.seq, 0, 0, &[0.0; 32], &mut out, &bad).is_err());
        assert!(c.attend(a.seq, 0, usize::MAX, &[0.0; 32], &mut out, &p).is_err());
    }
}
