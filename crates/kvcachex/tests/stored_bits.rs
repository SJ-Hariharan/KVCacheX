//! Storage converts a value once, when it is written. After random creates, appends, forks,
//! copy-on-write, evictions to a host tier and restores, every position still holds exactly the bytes
//! that encoding the K/V of one particular write gives: in every format, int8 scales included.

mod common;

use std::cell::Cell;

use common::{op, run_with};
use kvcachex::geometry::ModelGeometry;
use kvcachex::offload::TierStats;
use kvcachex::storage::{format, BlockLayout, Residency, StorageError};
use kvcachex::{BlockCopy, BlockId, CacheConfig, CpuKvStorage, KvStorage, PagedKvCache, SeqId};
use kvcachex::{SlotsRef, StorageFormat};
use proptest::prelude::*;
use proptest::test_runner::TestRunner;

/// The stored bits, scales after codes.
fn bits(x: SlotsRef) -> Vec<u32> {
    match x {
        SlotsRef::F32(x) => x.iter().map(|x| x.to_bits()).collect(),
        SlotsRef::F16(x) | SlotsRef::BF16(x) => x.iter().map(|&x| x as u32).collect(),
        SlotsRef::Int8 { q, scales } => {
            let q = q.iter().map(|&q| q as u8 as u32);
            q.chain(scales.iter().map(|s| s.to_bits())).collect()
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
        StorageFormat::Int8 => {
            let (mut q, mut scales) = (vec![0i8; x.len()], vec![0f32; x.len() / head_dim]);
            format::encode_int8(x, &mut q, &mut scales, head_dim);
            bits(SlotsRef::Int8 {
                q: &q,
                scales: &scales,
            })
        }
    }
}

/// Host storage as a backend outside this crate would build it: it moves blocks to and from the tier through
/// `f32`, the default. Every fifth move out fails without harm.
struct ViaF32 {
    inner: CpuKvStorage,
    moves: Cell<u32>,
}

impl ViaF32 {
    fn may_fail(&self) -> Result<(), StorageError> {
        self.moves.set(self.moves.get() + 1);
        if self.moves.get().is_multiple_of(5) {
            return Err(StorageError::Unsupported("injected".into()));
        }
        Ok(())
    }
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
        if l == 0 {
            self.may_fail()?;
        }
        self.inner.read_slots_into(b, s, l, k, v)
    }
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        self.inner.copy_block(copy)
    }
}

/// Runs random operations with pools of 5 to 9 blocks and tiers of 1 to 8, and checks the stored bits.
fn check_format<S: KvStorage>(
    f: StorageFormat,
    storage: impl Fn(CpuKvStorage) -> S,
    host: impl Fn(&S) -> &CpuKvStorage,
) -> TierStats {
    let total = Cell::new(TierStats::default());
    let (copied, shared) = (Cell::new(0), Cell::new(0));
    let ops = (prop::collection::vec(op(), 1..200), 5u32..10, 1usize..9);
    let mut runner = TestRunner::new(ProptestConfig::with_cases(256));
    let cases = runner.run(&ops, |(ops, pool, tier)| {
        let make = |g: &_, cfg: CacheConfig| {
            let st = CpuKvStorage::try_with_format(g, cfg.block_size, cfg.num_blocks, f).unwrap();
            let mut c = PagedKvCache::with_storage(cfg, storage(st)).unwrap();
            c.enable_host_tier(tier).unwrap();
            c
        };
        let check = |c: &PagedKvCache<S>, seq: SeqId, p: usize, l: u32, k: &[f32], v: &[f32]| {
            let (block, slot) = c.manager().slot(seq, p).unwrap();
            let (sk, sv) = host(c.storage()).read_slots_ref(block, slot, l, 1).unwrap();
            // The harness geometry is `tiny`: head_dim 8.
            bits(sk) == encoded(f, k, 8) && bits(sv) == encoded(f, v, 8)
        };
        let c = run_with(ops, pool, true, make, check);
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
    eprintln!("{f}: [copied, shared, restored, dropped from the tier] = {counts:?}");
    assert!(
        counts.iter().all(|&n| n >= 100),
        "{f}: a path hardly ran: {counts:?}"
    );
    t
}

#[test]
fn stored_bits_never_change() {
    for f in StorageFormat::ALL {
        let t = check_format(f, |s| s, |s| s);
        assert_eq!(t.restore_failures, 0);
    }
}

#[test]
fn stored_bits_survive_a_tier_of_f32_that_sometimes_fails() {
    for f in StorageFormat::ALL {
        let wrap = |inner| ViaF32 {
            inner,
            moves: Cell::new(0),
        };
        let t = check_format(f, wrap, |s| &s.inner);
        assert!(t.offload_failures > 0, "{f}: no move failed");
    }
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
        (StorageFormat::Int8, f32::NAN),
        (StorageFormat::Int8, f32::MAX),
    ] {
        let (mut c, seq, w) = four_slots(f);
        let good = vec![1.0; 4 * w];
        let mut v = good.clone();
        v[4 * w - 1] = bad;
        assert!(c.write_range(seq, 0, 0, &good, &v).is_err(), "{f} {bad}");
        assert!(c.write_range(seq, 0, 99, &good, &good).is_err());
        for run in c.read_runs(seq, 0, 0..4).unwrap() {
            assert!(
                bits(run.k).iter().chain(&bits(run.v)).all(|&b| b == 0),
                "{f} {bad}"
            );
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
}
