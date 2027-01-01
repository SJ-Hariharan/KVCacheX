//! Storage converts a value once, when it is written. After random creates, appends, forks,
//! copy-on-write, evictions to a host tier and restores, every position still holds exactly the bytes
//! that encoding the K/V of one particular write gives: in every format, int8 scales included.

mod common;

use std::cell::Cell;

use common::{op, run_with_scale};
use kvcachex::geometry::ModelGeometry;
use kvcachex::offload::TierStats;
use kvcachex::storage::{format, BlockLayout, Residency, StorageError};
use kvcachex::{BlockCopy, BlockId, BlockOrder, CacheConfig, CpuKvStorage, KvStorage, PagedKvCache, SeqId};
use kvcachex::{SlotsRef, StorageFormat};
use proptest::prelude::*;
use proptest::test_runner::TestRunner;

/// The stored bits, scales after codes.
fn bits(x: SlotsRef) -> Vec<u32> {
    match x {
        SlotsRef::F32(x) => x.iter().map(|x| x.to_bits()).collect(),
        SlotsRef::F16(x) | SlotsRef::BF16(x) => x.iter().map(|&x| x as u32).collect(),
        SlotsRef::Fp8E4M3(x) => x.iter().map(|&x| x as u32).collect(),
        SlotsRef::Int8 { q, scales } => {
            let q = q.iter().map(|&q| q as u8 as u32);
            q.chain(scales.iter().map(|s| s.to_bits())).collect()
        }
        SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
            let p = packed.iter().map(|&b| b as u32);
            p.chain(scales.iter().map(|s| s.to_bits())).collect()
        }
    }
}

fn encoded(f: StorageFormat, x: &[f32], head_dim: usize) -> Vec<u32> {
    let mut half = vec![0u16; x.len()];
    match f {
        StorageFormat::F32 => bits(SlotsRef::F32(x)),
        StorageFormat::F16 => {
            format::encode_f16(x, &mut half);
            bits(SlotsRef::F16(&half))
        }
        StorageFormat::BF16 => {
            format::encode_bf16(x, &mut half);
            bits(SlotsRef::BF16(&half))
        }
        StorageFormat::Fp8E4M3 => {
            let mut bytes = vec![0u8; x.len()];
            format::encode_fp8_e4m3(x, &mut bytes);
            bits(SlotsRef::Fp8E4M3(&bytes))
        }
        StorageFormat::Int8 => {
            let (mut q, mut scales) = (vec![0i8; x.len()], vec![0f32; x.len() / head_dim]);
            format::encode_int8(x, &mut q, &mut scales, head_dim);
            bits(SlotsRef::Int8 {
                q: &q,
                scales: &scales,
            })
        }
        StorageFormat::Int4 => {
            let (mut packed, mut scales) = (vec![0u8; x.len() / 2], vec![0f32; x.len() / head_dim]);
            format::encode_int4(x, &mut packed, &mut scales, head_dim);
            bits(SlotsRef::Int4 {
                packed: &packed,
                scales: &scales,
                head_dim,
            })
        }
        StorageFormat::TurboInt4 => {
            let (mut packed, mut scales) = (vec![0u8; x.len() / 2], vec![0f32; x.len() / head_dim]);
            format::encode_turbo_int4(x, &mut packed, &mut scales, head_dim);
            bits(SlotsRef::TurboInt4 {
                packed: &packed,
                scales: &scales,
                head_dim,
            })
        }
    }
}

/// Host storage as a backend outside this crate would build it: it moves blocks to and from the tier through
/// `f32`, as the default methods do. Every `period`-th move fails, half done.
struct ViaF32 {
    inner: CpuKvStorage,
    moves: Cell<u32>,
    period: Cell<u32>,
}

impl ViaF32 {
    fn fails(&self) -> bool {
        self.moves.set(self.moves.get() + 1);
        self.moves.get().is_multiple_of(self.period.get())
    }
}

fn injected() -> StorageError {
    StorageError::Unsupported("injected".into())
}

impl KvStorage for ViaF32 {
    fn layout(&self) -> &BlockLayout {
        self.inner.layout()
    }
    fn residency(&self) -> Residency {
        self.inner.residency()
    }
    fn format(&self) -> StorageFormat {
        self.inner.format()
    }
    fn write_slots(&mut self, b: BlockId, s: u32, l: u32, k: &[f32], v: &[f32]) -> Result<(), StorageError> {
        self.inner.write_slots(b, s, l, k, v)
    }
    fn read_slots_into(
        &self,
        b: BlockId,
        s: u32,
        l: u32,
        k: &mut [f32],
        v: &mut [f32],
    ) -> Result<(), StorageError> {
        // Only moves to the tier read whole blocks here: the test looks at the stored form.
        if l == 0 && self.fails() {
            return Err(injected());
        }
        self.inner.read_slots_into(b, s, l, k, v)
    }
    fn import_block(
        &mut self,
        block: BlockId,
        tier: &CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        let (l, fails) = (*self.layout(), self.fails());
        let (mut k, mut v) = (vec![0f32; l.plane_elems()], vec![0f32; l.plane_elems()]);
        for layer in 0..l.layers as u32 {
            if fails && layer > 0 {
                return Err(injected());
            }
            tier.read_slots_into(slot, 0, layer, &mut k, &mut v)?;
            if fails {
                k.fill(77.0); // what a transfer that broke off may leave behind
            }
            self.write_slots(block, 0, layer, &k, &v)?;
        }
        Ok(())
    }
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        self.inner.copy_block(copy)
    }
}

/// Runs random operations with pools of 5 to 9 blocks and tiers of 1 to 8, and checks the stored bits.
fn check_format<S: KvStorage>(
    f: StorageFormat,
    order: BlockOrder,
    storage: impl Fn(CpuKvStorage) -> S,
    host: impl Fn(&S) -> &CpuKvStorage,
) -> TierStats {
    let total = Cell::new(TierStats::default());
    let (copied, shared) = (Cell::new(0), Cell::new(0));
    let ops = (prop::collection::vec(op(), 1..200), 5u32..10, 1usize..9);
    let large_scale = if f == StorageFormat::Fp8E4M3 { 100.0 } else { 1e4 };
    let mut runner = TestRunner::new(ProptestConfig::with_cases(256));
    let cases = runner.run(&ops, |(ops, pool, tier)| {
        let make = |g: &_, cfg: CacheConfig| {
            let st = CpuKvStorage::try_with_options(g, cfg.block_size, cfg.num_blocks, f, order).unwrap();
            let mut c = PagedKvCache::with_storage(cfg, storage(st)).unwrap();
            c.enable_host_tier(tier).unwrap();
            c
        };
        let check = |c: &PagedKvCache<S>, seq: SeqId, p: usize, l: u32, k: &[f32], v: &[f32]| {
            let (block, slot) = c.manager().slot(seq, p).unwrap();
            let st = host(c.storage());
            let (mut ek, mut ev) = (vec![0f32; k.len()], vec![0f32; v.len()]);
            if order == BlockOrder::Nhd {
                let (sk, sv) = st.read_slots_ref(block, slot, l, 1).unwrap();
                bits(sk) == encoded(f, k, 8) && bits(sv) == encoded(f, v, 8)
            } else {
                // Hnd: verify per-head raw stored bits directly!
                let hd = st.head_dim();
                let mut ok = true;
                for h in 0..st.num_kv_heads() {
                    let (sk, sv) = st.read_head_slots_ref(block, slot, l, h, 1).unwrap();
                    ok &= bits(sk) == encoded(f, &k[h * hd..(h + 1) * hd], hd)
                        && bits(sv) == encoded(f, &v[h * hd..(h + 1) * hd], hd);
                }
                let _ = (&mut ek, &mut ev);
                ok
            }
        };
        let c = run_with_scale(ops, pool, true, large_scale, make, check);
        let (t, mut sum) = (c.host_tier().unwrap().stats(), total.get());
        sum.restored_blocks += t.restored_blocks;
        sum.host_evictions += t.host_evictions;
        sum.offload_failures += t.offload_failures;
        sum.restore_failures += t.restore_failures;
        total.set(sum);
        let s = c.manager().stats().counters;
        copied.set(copied.get() + s.cow_copies);
        shared.set(shared.get() + s.prefix_hit_tokens);
        Ok(())
    });
    cases.unwrap();
    let t = total.get();
    let counts = [copied.get(), shared.get(), t.restored_blocks, t.host_evictions];
    eprintln!("{f} ({order:?}): [copied, shared, restored, dropped from the tier] = {counts:?}");
    assert!(
        counts.iter().all(|&n| n >= 100),
        "{f} ({order:?}): a path hardly ran: {counts:?}"
    );
    t
}

#[test]
fn stored_bits_never_change() {
    for f in StorageFormat::ALL {
        for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
            let t = check_format(f, order, |s| s, |s| s);
            assert_eq!(t.restore_failures, 0);
        }
    }
}

#[test]
fn stored_bits_survive_a_tier_of_f32_that_sometimes_fails() {
    for f in StorageFormat::F32_IDEMPOTENT {
        let wrap = |inner| ViaF32 {
            inner,
            moves: Cell::new(0),
            period: Cell::new(5),
        };
        let t = check_format(f, BlockOrder::Nhd, wrap, |s| &s.inner);
        assert!(
            t.offload_failures > 50 && t.restore_failures > 20,
            "{f}: hardly a move failed: {t:?}"
        );
    }
}

/// Two blocks can hold the same content under one content id, with K/V from different writes, after one was restored
/// from the tier and the other computed again. Either may serve a later prompt, but never a mix within a block.
#[test]
fn a_restored_block_may_duplicate_a_computed_one() {
    let g = ModelGeometry::preset("tiny").unwrap();
    let w = (g.num_kv_heads * g.head_dim) as usize;
    let cfg = CacheConfig {
        block_size: 2,
        num_blocks: 12,
        enable_prefix_caching: true,
    };
    let storage = ViaF32 {
        inner: CpuKvStorage::new(&g, 2, 12),
        moves: Cell::new(0),
        period: Cell::new(u32::MAX),
    };
    let mut c = PagedKvCache::with_storage(cfg, storage).unwrap();
    c.enable_host_tier(16).unwrap();
    type Cache = PagedKvCache<ViaF32>;
    // Computes the rest of a sequence with K/V that name the writer.
    let fill = |c: &mut Cache, seq, writer: f32| {
        let (from, n) = (c.manager().computed(seq).unwrap(), c.manager().len(seq).unwrap());
        for (pos, layer) in (from..n).flat_map(|p| (0..g.num_layers).map(move |l| (p, l))) {
            c.write(seq, pos, layer, &vec![writer; w], &vec![writer; w])
                .unwrap();
        }
        c.mark_computed(seq, n).unwrap();
    };
    // Evicts every block that no sequence uses.
    let mut fresh = 100;
    let mut flush = |c: &mut Cache| {
        let n = c.manager().num_free_blocks() * 2;
        let t: Vec<u32> = (fresh..fresh + n).collect();
        fresh += n;
        let seq = c.create_sequence(0, &t).unwrap().seq;
        c.release(seq).unwrap();
    };
    // Admits the prompt and returns the writer of each cached block; checks that no block mixes two.
    let writers = |c: &mut Cache, prompt: &[u32]| {
        let a = c.create_sequence(0, prompt).unwrap();
        c.manager().check_invariants().unwrap();
        c.host_tier().unwrap().check_invariants().unwrap();
        let mut read = Vec::new();
        for pos in 0..a.cached_tokens {
            let (mut k, mut v) = (vec![0f32; w], vec![0f32; w]);
            for l in 0..g.num_layers {
                c.read_into(a.seq, pos, l, &mut k, &mut v).unwrap();
                read.extend(k.iter().chain(&v));
            }
        }
        let blocks = read.chunks(read.len().max(1) * 2 / a.cached_tokens.max(1));
        let by: Vec<f32> = blocks
            .map(|b| {
                assert!(b.iter().all(|x| x == &b[0]), "a block mixes writers");
                b[0]
            })
            .collect();
        (a.seq, by)
    };

    let prompt = [1u32, 1, 2, 2, 3, 3, 4, 4];
    let first = c.create_sequence(0, &prompt).unwrap().seq;
    fill(&mut c, first, 1.0);
    c.release(first).unwrap();
    flush(&mut c); // all four blocks are in the tier
    let held = c.create_sequence(0, &prompt[..4]).unwrap().seq;
    let again = c.create_sequence(0, &prompt[..2]).unwrap().seq;
    for part in [2..4, 4..6] {
        c.append_tokens(again, &prompt[part]).unwrap();
        fill(&mut c, again, 2.0); // computed again, although the tier has them
    }
    c.release(held).unwrap();
    flush(&mut c);
    let (one, by) = writers(&mut c, &prompt);
    assert!(!by.is_empty());
    c.release(again).unwrap();
    c.storage().period.set(1); // the recomputed block is dropped: the tier keeps the first version
    flush(&mut c);
    c.storage().period.set(u32::MAX);
    let (two, _) = writers(&mut c, &prompt);

    let pool = c.manager().pool();
    let mut cached: Vec<_> = (0..12).filter_map(|i| pool.cached_tokens(i)).collect();
    cached.sort();
    let twice = cached.windows(2).any(|w| w[0] == w[1]);
    assert!(
        twice,
        "the test no longer reaches two blocks with one content: {cached:?}"
    );

    c.release(one).unwrap();
    flush(&mut c);
    c.release(two).unwrap();
    flush(&mut c);
    writers(&mut c, &prompt);
}

/// An uncomputed sequence of four positions in two blocks of zeroed storage.
fn four_slots(f: StorageFormat) -> (PagedKvCache, SeqId, usize) {
    let g = ModelGeometry::preset("tiny").unwrap();
    let cfg = CacheConfig {
        block_size: 2,
        num_blocks: 4,
        enable_prefix_caching: true,
    };
    let mut c = PagedKvCache::new_cpu_with_format(&g, cfg, f).unwrap();
    let seq = c.create_sequence(0, &[1, 2, 3, 4]).unwrap().seq;
    let w = c.storage().token_width();
    (c, seq, w)
}

/// A write that is refused stores nothing, also when it spans blocks and only the last value is bad.
#[test]
fn a_refused_write_changes_nothing() {
    for (f, bad) in [
        (StorageFormat::F16, 7e4),
        (StorageFormat::BF16, f32::MAX),
        (StorageFormat::Fp8E4M3, 500.0),
        (StorageFormat::Fp8E4M3, f32::INFINITY),
        (StorageFormat::Int8, f32::NAN),
        (StorageFormat::Int8, f32::MAX),
        (StorageFormat::Int4, f32::NAN),
        (StorageFormat::Int4, f32::MAX),
    ] {
        let (mut c, seq, w) = four_slots(f);
        let good = vec![1.0; 4 * w];
        let mut v = good.clone();
        v[4 * w - 1] = bad;
        assert!(c.write_range(seq, 0, 0, &good, &v).is_err(), "{f} {bad}");
        assert!(c.write_range(seq, 0, 99, &good, &good).is_err());
        for run in c.read_runs(seq, 0, 0..4).unwrap() {
            let mut decoded = vec![0.0f32; run.k.len()];
            run.k.decode_into(&mut decoded);
            assert!(decoded.iter().all(|&x| x == 0.0), "{f} {bad} k");
            run.v.decode_into(&mut decoded);
            assert!(decoded.iter().all(|&x| x == 0.0), "{f} {bad} v");
        }
        c.write_range(seq, 0, 0, &good, &good).unwrap();
    }
}

#[test]
fn impossible_sizes_are_errors() {
    let g = ModelGeometry::preset("tiny").unwrap();
    for (block_size, num_blocks) in [(0, 4), (4, u32::MAX), (u32::MAX, u32::MAX - 1)] {
        let cfg = CacheConfig {
            block_size,
            num_blocks,
            enable_prefix_caching: true,
        };
        let r = PagedKvCache::new_cpu_with_format(&g, cfg, StorageFormat::F32);
        assert!(r.is_err(), "{block_size} x {num_blocks}");
    }
    // Fits `usize`, but not a `Vec`.
    for (num_layers, num_blocks) in [(80, 1 << 13), (0, 1 << 31)] {
        let g = ModelGeometry {
            num_layers,
            num_kv_heads: 8,
            head_dim: 128,
            ..g.clone()
        };
        let cfg = CacheConfig {
            block_size: 1 << 31,
            num_blocks,
            enable_prefix_caching: true,
        };
        assert!(PagedKvCache::new_cpu_with_format(&g, cfg, StorageFormat::F32).is_err());
    }
}
