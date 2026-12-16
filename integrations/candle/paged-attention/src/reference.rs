//! CPU references and test-data helpers for the paged-attention kernel. Pure Rust: no CUDA, no
//! `unsafe`, so everything here runs (and is unit-tested) on machines without a GPU.
//!
//! The GPU tests check the kernel against [`dense_attention`], which works on **logical** K/V
//! (`[position][kv_head][head_dim]`) and never sees a block table or the pool layout. The data
//! reaches the kernel through [`scatter_into_pool`]. A kernel that reads the wrong block, slot,
//! layer, head or plane, attends one position too many or too few, or maps grouped-query heads
//! wrongly therefore disagrees with the reference; the unit tests below show that the comparison
//! detects each of those mistakes.

use crate::PoolLayout;

/// Shape of one attention call, as the kernel sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Absolute position of the first query.
    pub index_pos: usize,
    /// Number of queries (consecutive positions).
    pub n: usize,
}

impl Shape {
    /// Positions attended by the last query (`index_pos + n`): the sequence length.
    pub fn positions(&self) -> usize {
        self.index_pos + self.n
    }
    /// Elements of `q` / `out` (`[n][n_heads][head_dim]`).
    pub fn q_elems(&self) -> usize {
        self.n * self.n_heads * self.head_dim
    }
    /// Elements of logical K (or V) for all positions (`[positions][kv_heads][head_dim]`).
    pub fn kv_elems(&self) -> usize {
        self.positions() * self.kv_heads * self.head_dim
    }
}

/// Causal softmax attention on dense, logical K/V, accumulated in `f64`.
///
/// `q`: `[n][n_heads][head_dim]`; `k`, `v`: `[t][kv_heads][head_dim]` for `t < index_pos + n`.
/// Query `i` attends positions `0 ..= index_pos + i`; head `h` reads KV head
/// `h / (n_heads / kv_heads)`.
///
/// Every output element is the same f64 expression as before 2026-12-16 (scores, max, exp, sum
/// over `t` in ascending order), so the values are identical (a unit test keeps the old
/// formulation and compares bit patterns up to the sign of zero). Two changes made it fast enough for
/// 512-row checks at 64K positions: V is read row by row (each `t` adds to all `head_dim`
/// accumulators) instead of one strided column per output element, and the independent
/// (query, head) rows are spread over threads.
pub fn dense_attention(s: &Shape, q: &[f32], k: &[f32], v: &[f32], scale: f32) -> Vec<f32> {
    assert_eq!(q.len(), s.q_elems(), "q length");
    assert!(k.len() >= s.kv_elems() && v.len() >= s.kv_elems(), "k/v length");
    assert!(s.kv_heads > 0 && s.n_heads.is_multiple_of(s.kv_heads));
    let (hd, group) = (s.head_dim, s.n_heads / s.kv_heads);
    let mut out = vec![0f32; q.len()];
    let rows = s.n * s.n_heads;
    if rows == 0 || hd == 0 {
        return out;
    }
    // One (query, head) row: writes its head_dim outputs.
    let row = |r: usize, dst: &mut [f32]| {
        let (i, h) = (r / s.n_heads, r % s.n_heads);
        let len = s.index_pos + i + 1;
        let kvh = h / group;
        let qv = &q[r * hd..][..hd];
        let scores: Vec<f64> = (0..len)
            .map(|t| {
                let kr = &k[(t * s.kv_heads + kvh) * hd..][..hd];
                (0..hd).map(|d| qv[d] as f64 * kr[d] as f64).sum::<f64>() * scale as f64
            })
            .collect();
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = scores.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let mut acc = vec![0f64; hd];
        for (t, &et) in e.iter().enumerate() {
            let vr = &v[(t * s.kv_heads + kvh) * hd..][..hd];
            for (a, &x) in acc.iter_mut().zip(vr) {
                *a += et * x as f64;
            }
        }
        for (o, a) in dst.iter_mut().zip(&acc) {
            *o = (a / z) as f32;
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(rows);
    // Small calls stay on this thread.
    if threads <= 1 || rows * (s.index_pos + s.n) * hd < (1 << 22) {
        for (r, dst) in out.chunks_mut(hd).enumerate() {
            row(r, dst);
        }
        return out;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (c, part) in out.chunks_mut(per * hd).enumerate() {
            let row = &row;
            sc.spawn(move || {
                for (j, dst) in part.chunks_mut(hd).enumerate() {
                    row(c * per + j, dst);
                }
            });
        }
    });
    out
}

/// Element offset of K (`kv = 0`) or V (`kv = 1`) of `(block, layer, slot, kv_head, d)` in a
/// KVCacheX pool, written out from the layout contract (`kvcachex::storage`, ADR-0005):
/// `[block][layer][K|V][slot][kv_head * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn pool_offset(
    l: &PoolLayout,
    block: usize,
    layer: usize,
    kv: usize,
    slot: usize,
    kv_head: usize,
    d: usize,
) -> usize {
    let width = l.kv_heads * l.head_dim;
    let plane = l.block_size * width;
    ((block * l.layers + layer) * 2 + kv) * plane + slot * width + kv_head * l.head_dim + d
}

/// Total elements of a pool with layout `l`.
pub fn pool_elems(l: &PoolLayout) -> usize {
    l.num_blocks * l.layers * 2 * l.block_size * l.kv_heads * l.head_dim
}

/// Writes logical K/V of positions `0..positions` of one layer into `pool` through `table`
/// (position `t` goes to block `table[t / block_size]`, slot `t % block_size`).
pub fn scatter_into_pool(
    pool: &mut [f32],
    l: &PoolLayout,
    table: &[u32],
    layer: usize,
    positions: usize,
    k: &[f32],
    v: &[f32],
) {
    assert_eq!(pool.len(), pool_elems(l));
    for t in 0..positions {
        let b = table[t / l.block_size] as usize;
        for kvh in 0..l.kv_heads {
            for d in 0..l.head_dim {
                let src = (t * l.kv_heads + kvh) * l.head_dim + d;
                pool[pool_offset(l, b, layer, 0, t % l.block_size, kvh, d)] = k[src];
                pool[pool_offset(l, b, layer, 1, t % l.block_size, kvh, d)] = v[src];
            }
        }
    }
}

/// Deliberate kernel mistakes, used to show that the comparison against [`dense_attention`]
/// detects them (see the unit tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutation {
    None,
    /// Query `i` attends `0 ..= index_pos + i + 1` (one position past the causal boundary).
    CausalOffByOne,
    /// Every query attends all `index_pos + n` positions (no causal mask inside a prefill chunk).
    NoCausalMask,
    /// Grouped-query heads mapped as `h % kv_heads` instead of `h / group`.
    WrongGqaMapping,
    /// The sequence length is one shorter than it is (`index_pos - 1`).
    ShortSequence,
    /// Block-table entries 0 and 1 swapped.
    SwappedTableEntries,
    /// K read from the V plane.
    WrongPlane,
}

/// CPU emulation of what the kernel computes from the pool (paged traversal, `f32` sums in the
/// kernel's order), with an optional deliberate [`Mutation`].
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_cpu(
    pool: &[f32],
    l: &PoolLayout,
    table: &[u32],
    layer: usize,
    s: &Shape,
    q: &[f32],
    scale: f32,
    mutation: Mutation,
) -> Vec<f32> {
    let hd = l.head_dim;
    let group = s.n_heads / l.kv_heads;
    let mut table = table.to_vec();
    if mutation == Mutation::SwappedTableEntries && table.len() > 1 {
        table.swap(0, 1);
    }
    // A position past the end of the table reads as NaN (on the GPU it would be an arbitrary
    // block); only mutated runs get there.
    let read = |t: usize, kv: usize, kvh: usize, d: usize| match table.get(t / l.block_size) {
        Some(&b) => {
            let kv = if mutation == Mutation::WrongPlane { 1 } else { kv };
            pool[pool_offset(l, b as usize, layer, kv, t % l.block_size, kvh, d)]
        }
        None => f32::NAN,
    };
    let mut out = vec![0f32; q.len()];
    for i in 0..s.n {
        let index_pos = match mutation {
            Mutation::ShortSequence => s.index_pos.saturating_sub(1),
            _ => s.index_pos,
        };
        let len = match mutation {
            Mutation::CausalOffByOne => index_pos + i + 2,
            Mutation::NoCausalMask => s.positions(),
            _ => index_pos + i + 1,
        };
        for h in 0..s.n_heads {
            let kvh = match mutation {
                Mutation::WrongGqaMapping => h % l.kv_heads,
                _ => h / group,
            };
            let qv = &q[(i * s.n_heads + h) * hd..][..hd];
            let mut scores: Vec<f32> = (0..len)
                .map(|t| (0..hd).map(|d| qv[d] * read(t, 0, kvh, d)).sum::<f32>() * scale)
                .collect();
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0f32;
            for x in scores.iter_mut() {
                *x = (*x - m).exp();
                z += *x;
            }
            for d in 0..hd {
                let acc: f32 = (0..len).map(|t| scores[t] * read(t, 1, kvh, d)).sum();
                out[(i * s.n_heads + h) * hd + d] = acc / z;
            }
        }
    }
    out
}

/// Deterministic pseudo-random values in `[-1, 1]` (xorshift32; identical on every platform).
pub fn pseudo(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 20_001) as f32 / 10_000.0 - 1.0
        })
        .collect()
}

/// A shuffled block table of `blocks` distinct ids drawn from `0..num_blocks` (out of order,
/// as after eviction and copy-on-write).
pub fn scattered_table(seed: u32, blocks: usize, num_blocks: usize) -> Vec<u32> {
    assert!(blocks <= num_blocks);
    let mut ids: Vec<u32> = (0..num_blocks as u32).collect();
    let r = pseudo(seed, num_blocks);
    // Fisher-Yates driven by the pseudo-random stream.
    for i in (1..ids.len()).rev() {
        let j = (((r[i] + 1.0) / 2.0) * (i as f32 + 1.0)) as usize;
        ids.swap(i, j.min(i));
    }
    ids.truncate(blocks);
    ids
}

/// Error statistics of `got` against `want`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ErrorStats {
    pub max_abs: f64,
    /// Largest `|got - want| / max(|want|, 1e-6)`.
    pub max_rel: f64,
    /// Elements of `got` that are NaN or infinite.
    pub non_finite: usize,
    /// Elements outside `atol + rtol * |want|`.
    pub violations: usize,
    pub elems: usize,
}

impl ErrorStats {
    pub fn ok(&self) -> bool {
        self.non_finite == 0 && self.violations == 0 && self.elems > 0
    }
}

/// Default tolerances for the `f32` kernel against the `f64` reference with inputs in
/// `[-1, 1]` (see `GPU_VALIDATION.md`). Indexing mistakes produce errors of the order of the
/// output values themselves (1e-3 .. 1), far above these.
pub const ATOL: f64 = 1e-5;
pub const RTOL: f64 = 1e-4;

/// Compares element-wise: an element passes when `|got - want| <= atol + rtol * |want|`.
pub fn compare(got: &[f32], want: &[f32], atol: f64, rtol: f64) -> ErrorStats {
    assert_eq!(got.len(), want.len());
    let mut s = ErrorStats {
        elems: got.len(),
        ..ErrorStats::default()
    };
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() {
            s.non_finite += 1;
            continue;
        }
        let (g, w) = (g as f64, w as f64);
        let d = (g - w).abs();
        s.max_abs = s.max_abs.max(d);
        s.max_rel = s.max_rel.max(d / w.abs().max(1e-6));
        if d > atol + rtol * w.abs() {
            s.violations += 1;
        }
    }
    s
}

/// The case lists shared by the GPU tests (`tests/kernel_gpu.rs`) and the CPU harness check
/// (`tests` below, which runs every case through [`paged_attention_cpu`] so tolerance or harness
/// mistakes show up on machines without a GPU).
pub mod suite {
    use super::{pool_elems, pseudo, scatter_into_pool, scattered_table, Shape, ATOL};
    use crate::{PoolLayout, MAX_CONTEXT};

    /// Length-dependent absolute tolerance: f32 sums over `positions` terms (see GPU_VALIDATION.md).
    pub fn atol_for(positions: usize) -> f64 {
        ATOL * (positions as f64 / 256.0).sqrt().max(1.0)
    }

    /// One kernel call against the dense reference.
    #[derive(Debug, Clone, Copy)]
    pub struct Case {
        pub n_heads: usize,
        pub kv_heads: usize,
        pub head_dim: usize,
        pub block_size: usize,
        pub index_pos: usize,
        pub n: usize,
        /// Multiplies q (larger values = peakier softmax).
        pub q_scale: f32,
        pub seed: u32,
    }

    impl Case {
        pub fn label(&self) -> String {
            format!(
                "h{}/kv{} d{} bs{} pos{}+{} qx{}",
                self.n_heads,
                self.kv_heads,
                self.head_dim,
                self.block_size,
                self.index_pos,
                self.n,
                self.q_scale
            )
        }
    }

    pub struct Inputs {
        pub layout: PoolLayout,
        pub shape: Shape,
        pub table: Vec<u32>,
        pub host_pool: Vec<f32>,
        pub q: Vec<f32>,
        pub k: Vec<f32>,
        pub v: Vec<f32>,
    }

    pub const LAYERS: usize = 2;
    pub const LAYER: usize = 1;

    pub fn inputs(c: &Case) -> Inputs {
        let shape = Shape {
            n_heads: c.n_heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            index_pos: c.index_pos,
            n: c.n,
        };
        let blocks = shape.positions().div_ceil(c.block_size);
        let layout = PoolLayout {
            num_blocks: blocks + 2,
            layers: LAYERS,
            block_size: c.block_size,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
        };
        let table = scattered_table(c.seed, blocks, layout.num_blocks);
        let (k, v) = (
            pseudo(c.seed + 1, shape.kv_elems()),
            pseudo(c.seed + 2, shape.kv_elems()),
        );
        let mut host_pool = vec![f32::NAN; pool_elems(&layout)];
        scatter_into_pool(&mut host_pool, &layout, &table, LAYER, shape.positions(), &k, &v);
        let q = pseudo(c.seed + 3, shape.q_elems())
            .into_iter()
            .map(|x| x * c.q_scale)
            .collect();
        Inputs {
            layout,
            shape,
            table,
            host_pool,
            q,
            k,
            v,
        }
    }

    /// Lengths around block boundaries for block size `bs`.
    pub fn boundary_lengths(bs: usize) -> Vec<usize> {
        let mut v: Vec<usize> = [
            1,
            bs.saturating_sub(1),
            bs,
            bs + 1,
            2 * bs - 1,
            2 * bs + 1,
            3 * bs + 5,
        ]
        .into_iter()
        .filter(|&l| l > 0)
        .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// MHA / GQA / MQA x head dims x block sizes x lengths around block boundaries, each as a
    /// decode step and as a multi-query chunk.
    pub fn head_config_sweep() -> Vec<Case> {
        let mut cases = Vec::new();
        let mut seed = 1;
        for (n_heads, kv_heads) in [(4, 4), (8, 2), (8, 1), (6, 3)] {
            for head_dim in [1, 16, 48, 64, 100, 128, 160, 256] {
                for bs in [1, 4, 16, 32] {
                    for len in boundary_lengths(bs) {
                        seed += 1;
                        for n in [1, len.min(5)] {
                            cases.push(Case {
                                n_heads,
                                kv_heads,
                                head_dim,
                                block_size: bs,
                                index_pos: len - n,
                                n,
                                q_scale: 1.0,
                                seed,
                            });
                        }
                    }
                }
            }
        }
        cases
    }

    /// Prefill of whole prompts from position 0.
    pub fn full_prefill_cases() -> Vec<Case> {
        [
            (4, 2, 48, 16, 1),
            (4, 2, 48, 16, 17),
            (8, 8, 64, 16, 64),
            (8, 1, 128, 32, 100),
            (32, 8, 128, 16, 130),
            (6, 3, 64, 128, 300),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (n_heads, kv_heads, head_dim, block_size, len))| Case {
            n_heads,
            kv_heads,
            head_dim,
            block_size,
            index_pos: 0,
            n: len,
            q_scale: 2.0,
            seed: 100 + i as u32,
        })
        .collect()
    }

    /// Long contexts up to [`MAX_CONTEXT`].
    pub fn long_context_cases() -> Vec<Case> {
        let mut cases = Vec::new();
        for (i, &len) in [1000usize, 4096, 8191, 8192, MAX_CONTEXT - 1, MAX_CONTEXT]
            .iter()
            .enumerate()
        {
            for (n, bs, q_scale) in [(1, 16, 1.0), (3, 16, 4.0), (1, 128, 4.0)] {
                cases.push(Case {
                    n_heads: 8,
                    kv_heads: 2,
                    head_dim: 64,
                    block_size: bs,
                    index_pos: len - n,
                    n,
                    q_scale,
                    seed: 200 + i as u32,
                });
            }
        }
        cases
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case {
        l: PoolLayout,
        s: Shape,
        layer: usize,
        table: Vec<u32>,
        pool: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }

    fn case(n_heads: usize, kv_heads: usize, head_dim: usize, bs: usize, index_pos: usize, n: usize) -> Case {
        let s = Shape {
            n_heads,
            kv_heads,
            head_dim,
            index_pos,
            n,
        };
        let blocks = s.positions().div_ceil(bs);
        let l = PoolLayout {
            num_blocks: blocks + 3,
            layers: 2,
            block_size: bs,
            kv_heads,
            head_dim,
        };
        let table = scattered_table(7, blocks, l.num_blocks);
        // Everything the kernel must not read is NaN.
        let mut pool = vec![f32::NAN; pool_elems(&l)];
        let (k, v) = (pseudo(1, s.kv_elems()), pseudo(2, s.kv_elems()));
        scatter_into_pool(&mut pool, &l, &table, 1, s.positions(), &k, &v);
        let q: Vec<f32> = pseudo(3, s.q_elems()).iter().map(|x| 3.0 * x).collect();
        Case {
            l,
            s,
            layer: 1,
            table,
            pool,
            q,
            k,
            v,
        }
    }

    fn run(c: &Case, m: Mutation) -> ErrorStats {
        let scale = 1.0 / (c.s.head_dim as f32).sqrt();
        let want = dense_attention(&c.s, &c.q, &c.k, &c.v, scale);
        let got = paged_attention_cpu(&c.pool, &c.l, &c.table, c.layer, &c.s, &c.q, scale, m);
        compare(&got, &want, ATOL, RTOL)
    }

    #[test]
    fn paged_emulation_matches_dense_reference() {
        for (h, kvh, d, bs, ip, n) in [
            (4, 4, 8, 4, 0, 1),
            (4, 4, 8, 4, 0, 9),
            (8, 2, 16, 4, 5, 3),
            (8, 1, 16, 16, 31, 2),
            (6, 3, 12, 1, 7, 4),
            (4, 2, 48, 32, 100, 1),
        ] {
            let c = case(h, kvh, d, bs, ip, n);
            let e = run(&c, Mutation::None);
            assert!(e.ok(), "{h}/{kvh} d{d} bs{bs} ip{ip} n{n}: {e:?}");
        }
    }

    #[test]
    fn comparison_detects_each_kernel_mistake() {
        // GQA with a multi-query prefill chunk spanning several scattered blocks.
        let c = case(8, 2, 16, 4, 6, 5);
        for m in [
            Mutation::CausalOffByOne,
            Mutation::NoCausalMask,
            Mutation::WrongGqaMapping,
            Mutation::ShortSequence,
            Mutation::SwappedTableEntries,
            Mutation::WrongPlane,
        ] {
            let e = run(&c, m);
            assert!(!e.ok(), "{m:?} was not detected: {e:?}");
        }
    }

    #[test]
    fn reading_outside_the_sequence_produces_non_finite_output() {
        // Reading past the last position hits NaN-filled slots; `compare` reports it.
        let c = case(4, 4, 8, 4, 2, 1); // 3 positions in a block of 4: slot 3 is NaN
        let e = run(&c, Mutation::CausalOffByOne);
        assert!(e.non_finite > 0 || e.violations > 0, "{e:?}");
    }

    /// Every case of the GPU suite passes against the CPU emulation of the kernel with the
    /// tolerances the GPU tests use. (Release build recommended: the long contexts are heavy.)
    #[test]
    fn gpu_suite_cases_pass_on_the_cpu_emulation() {
        use suite::*;
        let all: Vec<Case> = head_config_sweep()
            .into_iter()
            .chain(full_prefill_cases())
            .chain(long_context_cases())
            .collect();
        assert!(all.len() > 500, "suite unexpectedly small: {}", all.len());
        let mut failures = Vec::new();
        for c in &all {
            let x = inputs(c);
            let scale = 1.0 / (c.head_dim as f32).sqrt();
            let want = dense_attention(&x.shape, &x.q, &x.k, &x.v, scale);
            let got = paged_attention_cpu(
                &x.host_pool,
                &x.layout,
                &x.table,
                LAYER,
                &x.shape,
                &x.q,
                scale,
                Mutation::None,
            );
            let e = compare(&got, &want, atol_for(x.shape.positions()), RTOL);
            if !e.ok() {
                failures.push(format!("{}: {e:?}", c.label()));
            }
        }
        assert!(
            failures.is_empty(),
            "{} cases fail on the emulation:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// The pre-2026-12-16 formulation (one strided V column per output element), kept as the
    /// oracle for the row-order, threaded `dense_attention`.
    fn dense_attention_column_order(s: &Shape, q: &[f32], k: &[f32], v: &[f32], scale: f32) -> Vec<f32> {
        let (hd, group) = (s.head_dim, s.n_heads / s.kv_heads);
        let at = |x: &[f32], t: usize, kvh: usize, d: usize| x[(t * s.kv_heads + kvh) * hd + d] as f64;
        let mut out = vec![0f32; q.len()];
        for i in 0..s.n {
            let len = s.index_pos + i + 1;
            for h in 0..s.n_heads {
                let kvh = h / group;
                let qv = &q[(i * s.n_heads + h) * hd..][..hd];
                let scores: Vec<f64> = (0..len)
                    .map(|t| (0..hd).map(|d| qv[d] as f64 * at(k, t, kvh, d)).sum::<f64>() * scale as f64)
                    .collect();
                let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    let acc: f64 = (0..len).map(|t| e[t] * at(v, t, kvh, d)).sum();
                    out[(i * s.n_heads + h) * hd + d] = (acc / z) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn dense_attention_equals_the_column_order_formulation() {
        // Small (single-thread path) and large enough for the threaded path.
        for (n_heads, kv_heads, hd, index_pos, n) in [(4, 2, 16, 5, 3), (8, 2, 64, 1024, 64)] {
            let s = Shape {
                n_heads,
                kv_heads,
                head_dim: hd,
                index_pos,
                n,
            };
            let q: Vec<f32> = (0..s.q_elems())
                .map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0)
                .collect();
            let k: Vec<f32> = (0..s.kv_elems())
                .map(|i| ((i * 104729 % 997) as f32 / 498.5) - 1.0)
                .collect();
            let v: Vec<f32> = (0..s.kv_elems())
                .map(|i| ((i * 1299709 % 991) as f32 / 495.5) - 1.0)
                .collect();
            let a = dense_attention(&s, &q, &k, &v, 0.125);
            let b = dense_attention_column_order(&s, &q, &k, &v, 0.125);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(x == y && x.is_finite(), "element {i}: {x:e} vs {y:e}");
            }
        }
    }

    #[test]
    fn pool_offset_matches_block_major_layout() {
        let l = PoolLayout {
            num_blocks: 3,
            layers: 2,
            block_size: 4,
            kv_heads: 2,
            head_dim: 3,
        };
        let (width, plane) = (6, 24);
        let block = 2 * 2 * plane;
        assert_eq!(
            pool_offset(&l, 2, 1, 1, 3, 1, 2),
            2 * block + 3 * plane + 3 * width + 3 + 2
        );
        assert_eq!(pool_offset(&l, 0, 0, 0, 0, 0, 0), 0);
        assert_eq!(pool_elems(&l), 3 * block);
    }

    #[test]
    fn scattered_table_is_a_permutation_prefix() {
        let t = scattered_table(3, 10, 12);
        let mut u = t.clone();
        u.sort_unstable();
        u.dedup();
        assert_eq!(u.len(), 10);
        assert!(t.iter().all(|&b| b < 12));
        assert_ne!(t, (0..10).collect::<Vec<u32>>(), "expected an out-of-order table");
    }
}
