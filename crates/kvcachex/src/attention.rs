//! CPU reference **paged** attention: causal softmax attention that reads K/V through a
//! sequence's block table, one storage read per block run, without gathering the sequence into
//! a dense buffer.
//!
//! For `n` queries at absolute positions `start..start + n` and every query head `h`, query `i`
//! attends key positions `lo_i ..= start + i`, where `lo_i = 0` (full causal) or, with a sliding
//! `window`, `lo_i = (start + i + 1).saturating_sub(window)`. Grouped-query heads map to
//! `kv_head = h / (num_heads / num_kv_heads)` (MHA, GQA and MQA are the same code).
//!
//! The softmax is computed blockwise ("online softmax": a running max, sum and rescaled
//! accumulator per (query, head)), so memory is `O(block_size * width)` scratch plus the output,
//! whatever the context length. It works on every [`KvStorage`] (f32, f16/bf16, quantized), because
//! it reads through [`KvStorage::read_slots_into`]. It is written for clarity and correctness, as
//! the reference that GPU kernels and other backends are checked against; it is not tuned.
//!
//! Prefill and decode are the same call: write the new positions' K/V first
//! ([`PagedKvCache::write_range`]), then attend with `n` = the number of new positions.

use crate::error::CacheError;
use crate::geometry::ModelGeometry;
use crate::manager::SeqId;
use crate::storage::{KvStorage, PagedKvCache, StorageError};

/// Shape and options of one attention call.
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

    fn validate(&self, width: usize) -> Result<(), StorageError> {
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

    fn lowest_key(&self, pos: usize) -> usize {
        self.window.map_or(0, |w| (pos + 1).saturating_sub(w))
    }
}

/// What one call read from storage (for tests and benchmarks: proves the call walked the block
/// table instead of gathering).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttentionStats {
    /// Storage reads issued (one per block run of one layer).
    pub block_reads: usize,
    /// Key positions read (each read once per call, shared by all queries and heads).
    pub positions_read: usize,
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Causal paged attention for queries `q` (`n * num_heads * head_dim`, row-major
    /// `[query][head][dim]`) at positions `start..start + n` of `seq` in `layer`. Writes
    /// `[query][head][dim]` into `out` (same length as `q`).
    ///
    /// Every attended position must be below the sequence length, and its K/V must have been
    /// written; reading a slot that was never written returns stale contents (as
    /// [`PagedKvCache::read_range_into`] does).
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
        self.manager().slot(seq, end - 1)?; // checks the sequence and the last position
        let group = nh / p.num_kv_heads;
        let bs = self.manager().config().block_size as usize;

        // Running softmax state per (query, head); `out` holds the unnormalized accumulator.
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
            let (run_lo, run_hi) = (pos, pos + run); // key positions [run_lo, run_hi)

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
            // Every query attends at least its own position, so l > 0 unless scores were NaN.
            let inv = 1.0 / l[st];
            chunk.iter_mut().for_each(|a| *a *= inv);
        }
        Ok(stats)
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Dense reference attention (obviously correct, `O(n * len)` memory-free loops, f64
/// accumulation): `k`, `v` are `[len][num_kv_heads][head_dim]` for positions `0..len`, queries
/// are at positions `start..start + n`. For tests and benchmarks.
pub fn dense_reference(p: &AttentionParams, start: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let (hd, nh) = (p.head_dim, p.num_heads);
    let w = p.num_kv_heads * hd;
    let n = q.len() / (nh * hd);
    let group = nh / p.num_kv_heads;
    let mut out = vec![0f32; q.len()];
    for i in 0..n {
        let qpos = start + i;
        let lo = p.lowest_key(qpos);
        for h in 0..nh {
            let kvh = h / group;
            let qv = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
            let scores: Vec<f64> = (lo..=qpos)
                .map(|j| {
                    let kv = &k[j * w + kvh * hd..j * w + (kvh + 1) * hd];
                    qv.iter().zip(kv).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * p.scale as f64
                })
                .collect();
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                let acc: f64 = (lo..=qpos)
                    .zip(&e)
                    .map(|(j, &ej)| ej * v[j * w + kvh * hd + d] as f64)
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
    use crate::storage::quant::QuantizedKvStorage;
    use crate::storage::{CpuKvStorage, StorageFormat};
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

    /// Fills `len` positions of a fresh sequence with known K/V and checks paged attention
    /// against the dense reference for every split of the queries into "already cached" and
    /// "new" (prefill = all new; decode = last one new).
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
            // What the storage actually holds (rounded for f16/bf16/int8).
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
                // Each key position is read once per call, never gathered per query.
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
    fn works_on_half_and_quantized_storage() {
        let g = geom(8, 2, 16, 2);
        let cfg = CacheConfig {
            block_size: 8,
            num_blocks: 8,
            enable_prefix_caching: true,
        };
        for f in [StorageFormat::F16, StorageFormat::BF16] {
            check(
                PagedKvCache::new_cpu_with_format(&g, cfg, f).unwrap(),
                &g,
                29,
                None,
                2e-6,
            );
        }
        let qs = QuantizedKvStorage::new(&g, 8, 8, 1).unwrap();
        check(PagedKvCache::with_storage(cfg, qs).unwrap(), &g, 29, None, 2e-6);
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
        c.append_tokens(b, &[200]).unwrap(); // COW of the shared partial tail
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
        // Query past the sequence end.
        assert!(matches!(
            c.attend(a.seq, 0, 3, &[0.0; 32], &mut out, &p),
            Err(CacheError::PositionOutOfRange { .. })
        ));
        // Wrong q length, wrong head config, zero window.
        assert!(c.attend(a.seq, 0, 0, &[0.0; 31], &mut out[..31], &p).is_err());
        let bad = AttentionParams { num_kv_heads: 3, ..p };
        assert!(c.attend(a.seq, 0, 0, &[0.0; 32], &mut out, &bad).is_err());
        let bad = AttentionParams { window: Some(0), ..p };
        assert!(c.attend(a.seq, 0, 0, &[0.0; 32], &mut out, &bad).is_err());
        assert!(c.attend(a.seq, 0, usize::MAX, &[0.0; 32], &mut out, &p).is_err());
    }
}
