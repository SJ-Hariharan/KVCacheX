//! `PagedKvCache::read_runs` (borrowed, block-granular reads) against the copying reference
//! `read_range_into`, in every host format, across block boundaries, partial blocks, forks
//! with copy-on-write, and invalid arguments.

use kvcachex::{
    CacheConfig, CacheError, CpuKvStorage, KvRun, KvStorage, ModelGeometry, PagedKvCache, SlotsRef,
    StorageFormat,
};

const BS: u32 = 4;

fn geom() -> ModelGeometry {
    ModelGeometry::preset("tiny").unwrap()
}

fn cache(format: StorageFormat) -> PagedKvCache<CpuKvStorage> {
    let cfg = CacheConfig {
        block_size: BS,
        num_blocks: 16,
        enable_prefix_caching: true,
    };
    PagedKvCache::new_cpu_with_format(&geom(), cfg, format).unwrap()
}

/// Distinct, format-representable values per (layer, position, element, K/V).
fn row(layer: u32, pos: usize, w: usize, v: bool) -> Vec<f32> {
    (0..w)
        .map(|e| {
            let x = (layer as usize * 1000 + pos * 10 + e) as f32 / 64.0;
            if v {
                -x - 0.5
            } else {
                x + 0.25
            }
        })
        .collect()
}

fn decoded(r: &SlotsRef) -> Vec<f32> {
    let mut out = vec![0f32; r.len()];
    r.decode_into(&mut out);
    out
}

/// Checks `read_runs(range)` against `read_range_into` for every layer.
fn check(c: &PagedKvCache<CpuKvStorage>, seq: kvcachex::SeqId, range: std::ops::Range<usize>) {
    let g = geom();
    let w = c.storage().layout().width;
    for layer in 0..g.num_layers {
        let runs: Vec<KvRun> = c.read_runs(seq, layer, range.clone()).unwrap();
        // contiguous, in order, inside one block each, covering exactly the range
        let mut pos = range.start;
        for r in &runs {
            assert_eq!(r.start, pos, "runs must be in position order without gaps");
            assert!(r.len >= 1 && r.len <= BS as usize);
            assert_eq!(
                r.start / BS as usize,
                (r.start + r.len - 1) / BS as usize,
                "run crosses a block"
            );
            assert_eq!(r.k.len(), r.len * w);
            assert_eq!(r.v.len(), r.len * w);
            assert_eq!(r.k.format(), KvStorage::format(c.storage()));
            pos += r.len;
        }
        assert_eq!(pos, range.end);
        if range.is_empty() {
            assert!(runs.is_empty());
            continue;
        }
        let n = range.len();
        let (mut kw, mut vw) = (vec![0f32; n * w], vec![0f32; n * w]);
        c.read_range_into(seq, range.start, layer, &mut kw, &mut vw)
            .unwrap();
        let kg: Vec<f32> = runs.iter().flat_map(|r| decoded(&r.k)).collect();
        let vg: Vec<f32> = runs.iter().flat_map(|r| decoded(&r.v)).collect();
        assert_eq!(kg, kw, "K differs, layer {layer}, range {range:?}");
        assert_eq!(vg, vw, "V differs, layer {layer}, range {range:?}");
    }
}

fn write(c: &mut PagedKvCache<CpuKvStorage>, seq: kvcachex::SeqId, start: usize, n: usize) {
    let w = c.storage().layout().width;
    for layer in 0..geom().num_layers {
        let k: Vec<f32> = (start..start + n).flat_map(|p| row(layer, p, w, false)).collect();
        let v: Vec<f32> = (start..start + n).flat_map(|p| row(layer, p, w, true)).collect();
        c.write_range(seq, start, layer, &k, &v).unwrap();
    }
}

#[test]
fn runs_equal_the_copying_read_in_every_format() {
    for f in StorageFormat::ALL {
        let mut c = cache(f);
        let prompt: Vec<u32> = (0..11).collect(); // 2 full blocks + 3
        let a = c.create_sequence(0, &prompt).unwrap();
        write(&mut c, a.seq, 0, 11);
        c.mark_computed(a.seq, 11).unwrap();
        for r in [0..11, 0..1, 3..5, 4..8, 5..11, 10..11, 7..7, 0..0, 11..11] {
            check(&c, a.seq, r);
        }
        // the values are the ones written (not only equal to the other read path)
        let w = c.storage().layout().width;
        let runs = c.read_runs(a.seq, 1, 5..6).unwrap();
        let want = row(1, 5, w, false);
        let got = decoded(&runs[0].k);
        let max_abs = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let rel = match f {
            StorageFormat::F32 => 0.0,
            StorageFormat::F16 => 1e-3,
            StorageFormat::BF16 => 4e-3,
            StorageFormat::Int8 => 8e-3,
            StorageFormat::Fp8E4M3 => 7e-2,
            StorageFormat::Int4 => 0.16,
            StorageFormat::TurboInt4 => 0.25,
        };
        let tol = max_abs * rel;
        for (g, x) in got.iter().zip(&want) {
            assert!(
                (g - x).abs() <= tol.max(x.abs() * rel),
                "{f:?}: {g} vs {x} (tol {tol})"
            );
        }
    }
}

#[test]
fn forked_sequences_see_shared_blocks_and_their_own_copy_on_write_tail() {
    for f in StorageFormat::ALL {
        let mut c = cache(f);
        let a = c.create_sequence(0, &(0..6).collect::<Vec<_>>()).unwrap();
        write(&mut c, a.seq, 0, 6);
        c.mark_computed(a.seq, 6).unwrap();
        let b = c.fork(a.seq).unwrap();
        c.append_tokens(b, &[100, 101, 102]).unwrap(); // CoW of the partial block, then a new one
        let w = c.storage().layout().width;
        for layer in 0..geom().num_layers {
            let k: Vec<f32> = (6..9).flat_map(|p| row(layer + 7, p, w, false)).collect();
            let v: Vec<f32> = (6..9).flat_map(|p| row(layer + 7, p, w, true)).collect();
            c.write_range(b, 6, layer, &k, &v).unwrap();
        }
        c.mark_computed(b, 9).unwrap();
        check(&c, a.seq, 0..6);
        check(&c, b, 0..9);
        check(&c, b, 3..9);
        // the parent is unchanged by the child's writes
        let pa = c.read_runs(a.seq, 0, 4..6).unwrap();
        let pb = c.read_runs(b, 0, 4..6).unwrap();
        assert_eq!(
            decoded(&pa[0].k),
            decoded(&pb[0].k),
            "{f:?}: shared prefix differs"
        );
        assert_eq!(c.read_runs(a.seq, 0, 0..6).unwrap().len(), 2);
    }
}

#[test]
fn invalid_reads_are_errors_and_do_not_poison() {
    let mut c = cache(StorageFormat::F32);
    let a = c.create_sequence(0, &[1, 2, 3, 4, 5]).unwrap();
    write(&mut c, a.seq, 0, 5);
    assert!(matches!(
        c.read_runs(a.seq, 0, 0..6),
        Err(CacheError::PositionOutOfRange { .. })
    ));
    #[allow(clippy::reversed_empty_ranges)]
    let backwards = 4..2;
    assert!(c.read_runs(a.seq, 0, backwards).is_err());
    assert!(c.read_runs(a.seq, geom().num_layers, 0..2).is_err()); // bad layer
    c.release(a.seq).unwrap();
    assert!(c.read_runs(a.seq, 0, 0..1).is_err()); // released sequence
                                                   // none of these poisoned the cache
    let b = c.create_sequence(0, &[9, 9]).unwrap();
    write(&mut c, b.seq, 0, 2);
    check(&c, b.seq, 0..2);
}
