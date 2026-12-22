//! Storage converts a value once, when it is written. After random creates, appends, forks,
//! copy-on-write, evictions to a host tier and restores, every position still holds exactly the bytes
//! that encoding its K/V directly gives: in every format, int8 scales included.

mod common;

use std::cell::Cell;

use common::{op, run_with};
use kvcachex::storage::format;
use kvcachex::{CpuKvStorage, PagedKvCache, SeqId, SlotsRef, StorageFormat};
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

#[test]
fn stored_bits_never_change() {
    for f in StorageFormat::ALL {
        let (restored, copied, shared) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let mut runner = TestRunner::new(ProptestConfig::with_cases(256));
        let cases = runner.run(&prop::collection::vec(op(), 1..100), |ops| {
            let make = |g: &_, cfg| {
                let mut c = PagedKvCache::new_cpu_with_format(g, cfg, f).unwrap();
                c.enable_host_tier(12).unwrap();
                c
            };
            let check =
                |c: &PagedKvCache<CpuKvStorage>, seq: SeqId, p: usize, l: u32, k: &[f32], v: &[f32]| {
                    let runs = c.read_runs(seq, l, p..p + 1).unwrap();
                    // The harness geometry is `tiny`: head_dim 8.
                    bits(runs[0].k) == encoded(f, k, 8) && bits(runs[0].v) == encoded(f, v, 8)
                };
            let c = run_with(ops, 10, true, make, check);
            restored.set(restored.get() + c.host_tier().unwrap().stats().restored_blocks);
            let s = c.manager().stats().counters;
            copied.set(copied.get() + s.cow_copies);
            shared.set(shared.get() + s.prefix_hit_tokens);
            Ok(())
        });
        cases.unwrap();
        eprintln!("{f}: {restored:?} restored, {copied:?} copied, {shared:?} shared");
        assert!(
            restored.get() > 0 && copied.get() > 0 && shared.get() > 0,
            "{f}: a path never ran"
        );
    }
}
