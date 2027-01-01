//! The disk tier: what a process wrote, a later one finds, with the same bits; and what must not be found is not.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use kvcachex::disk::{DiskConfig, DiskStats};
use kvcachex::identity::{ModelIdentity, PositionEncoding, RequestIdentity};
use kvcachex::{
    CacheConfig, CacheError, KvStorage, ModelGeometry, PagedKvCache, SeqId, SlotsRef, StorageFormat,
};

const BS: usize = 4;
const FORMATS: [StorageFormat; 7] = StorageFormat::ALL;

/// A directory of its own for each test, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "kvx-disk-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        );
        let d = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&d);
        Dir(d)
    }

    fn files(&self, ext: &str) -> Vec<PathBuf> {
        let homes = fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().path());
        let all = homes.flat_map(|h| fs::read_dir(h).unwrap().map(|e| e.unwrap().path()));
        let mut v: Vec<_> = all.filter(|p| p.extension().is_some_and(|e| e == ext)).collect();
        v.sort();
        v
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn geom() -> ModelGeometry {
    ModelGeometry::preset("tiny").unwrap()
}

fn model(revision: &str, f: StorageFormat) -> ModelIdentity {
    let g = geom();
    ModelIdentity {
        model: "tiny".into(),
        weights_revision: revision.into(),
        num_layers: g.num_layers,
        num_query_heads: g.num_query_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
        kv_format: f.to_string(),
        position: PositionEncoding::rope(10_000.0, g.head_dim),
        attention_window: None,
        tokenizer: "t".into(),
    }
}

fn config(dir: &Path) -> DiskConfig {
    DiskConfig::new(dir, "test kernels 1")
}

fn open_as(cfg: DiskConfig, f: StorageFormat, blocks: u32, revision: &str) -> PagedKvCache {
    let cc = CacheConfig {
        block_size: BS as u32,
        num_blocks: blocks,
        enable_prefix_caching: true,
    };
    let mut c = PagedKvCache::new_cpu_with_format(&geom(), cc, f).unwrap();
    c.set_identity(model(revision, f)).unwrap();
    c.enable_disk_tier(cfg).unwrap();
    c
}

fn open(dir: &Dir, f: StorageFormat) -> PagedKvCache {
    open_as(config(&dir.0), f, 64, "r1")
}

/// K/V that depend on the whole prefix, as in a model.
fn kv(prefix: &[u32], layer: u32) -> (Vec<f32>, Vec<f32>) {
    let w = geom().kv_elems_per_token_per_layer() as usize;
    let h = prefix
        .iter()
        .fold(layer + 1, |h, &t| h.wrapping_mul(31).wrapping_add(t));
    let x = |i: usize| ((h.wrapping_mul(i as u32 + 7) % 2001) as f32 - 1000.0) / 64.0;
    ((0..w).map(x).collect(), (w..2 * w).map(x).collect())
}

/// Admits and computes what is missing. Returns the sequence and the cached tokens.
fn run_in(c: &mut PagedKvCache, ns: u64, prompt: &[u32]) -> (SeqId, usize) {
    let a = c.create_sequence(ns, prompt).unwrap();
    compute(c, a.seq, a.cached_tokens, prompt);
    (a.seq, a.cached_tokens)
}

fn compute(c: &mut PagedKvCache, seq: SeqId, from: usize, prompt: &[u32]) {
    for p in from..prompt.len() {
        for l in 0..geom().num_layers {
            let (k, v) = kv(&prompt[..=p], l);
            c.write(seq, p, l, &k, &v).unwrap();
        }
    }
    c.mark_computed(seq, prompt.len()).unwrap();
    c.manager().check_invariants().unwrap();
    c.disk_tier().unwrap().check_invariants().unwrap();
}

fn bits(c: &PagedKvCache, seq: SeqId, n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for l in 0..geom().num_layers {
        for p in 0..n {
            let (b, s) = c.manager().slot(seq, p).unwrap();
            let (k, v) = c.storage().read_slots_ref(b, s, l, 1).unwrap();
            for x in [k, v] {
                match x {
                    SlotsRef::F32(x) => out.extend(x.iter().map(|x| x.to_bits())),
                    SlotsRef::F16(x) | SlotsRef::BF16(x) => out.extend(x.iter().map(|&x| x as u32)),
                    SlotsRef::Fp8E4M3(x) => out.extend(x.iter().map(|&x| x as u32)),
                    SlotsRef::Int8 { q, scales } => {
                        out.extend(q.iter().map(|&q| q as u32));
                        out.extend(scales.iter().map(|s| s.to_bits()));
                    }
                    SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
                        out.extend(packed.iter().map(|&b| b as u32));
                        out.extend(scales.iter().map(|s| s.to_bits()));
                    }
                }
            }
        }
    }
    out
}

fn prompt(n: usize, last: u32) -> Vec<u32> {
    let mut p: Vec<u32> = (100..100 + n as u32).collect();
    *p.last_mut().unwrap() = last;
    p
}

/// Writes one prompt with a cache that is closed afterwards, and returns its bits.
fn write_one(dir: &Dir, f: StorageFormat, p: &[u32]) -> Vec<u32> {
    let mut c = open(dir, f);
    let (seq, cached) = run_in(&mut c, 0, p);
    assert_eq!(cached, 0);
    c.persist_all(seq).unwrap();
    bits(&c, seq, p.len())
}

fn stats(c: &PagedKvCache) -> DiskStats {
    c.disk_tier().unwrap().stats()
}

#[test]
fn a_later_cache_finds_the_same_bits_in_every_format() {
    for f in FORMATS {
        let (dir, p) = (Dir::new(), prompt(23, 7));
        let want = write_one(&dir, f, &p);
        let mut c = open(&dir, f);
        assert_eq!(stats(&c).loaded_blocks, 5);
        // The last three tokens are not a full block.
        let (seq, cached) = run_in(&mut c, 0, &p);
        assert_eq!(cached, 20, "{f}");
        assert_eq!(bits(&c, seq, p.len()), want, "{f}");
        // It is in primary storage now.
        assert_eq!(run_in(&mut c, 0, &p).1, 20);
        assert_eq!(stats(&c).restored_blocks, 5);
    }
}

#[test]
fn a_prompt_that_leaves_a_stored_one_gets_the_common_blocks() {
    let (dir, p) = (Dir::new(), prompt(24, 7));
    let want = write_one(&dir, StorageFormat::F16, &p);
    let mut other = p.clone();
    other[9] = 1;
    let mut c = open(&dir, StorageFormat::F16);
    let (seq, cached) = run_in(&mut c, 0, &other);
    assert_eq!(cached, 8);
    let n = want.len() / 24 * 8;
    // Layer by layer, so compare the first positions of the first layer only.
    let first = n / geom().num_layers as usize;
    assert_eq!(bits(&c, seq, 24)[..first], want[..first]);
}

#[test]
fn common_blocks_are_written_once() {
    let dir = Dir::new();
    let mut c = open(&dir, StorageFormat::F16);
    for last in 0..10 {
        let (seq, _) = run_in(&mut c, 0, &prompt(24, last));
        c.persist_all(seq).unwrap();
        c.release(seq).unwrap();
    }
    c.flush_disk();
    // Five common blocks and ten last ones.
    assert_eq!((stats(&c).stored_blocks, stats(&c).blocks), (15, 15));
    // Another process that computes the same finds that there is nothing to write.
    let mut d = open(&dir, StorageFormat::F16);
    let (seq, cached) = run_in(&mut d, 0, &prompt(24, 3));
    d.persist_all(seq).unwrap();
    d.flush_disk();
    assert_eq!((cached, stats(&d).stored_blocks), (24, 0));
}

#[test]
fn persisting_goes_on_where_it_stopped() {
    let dir = Dir::new();
    let mut c = open(&dir, StorageFormat::F32);
    let mut p = prompt(6, 9);
    let (seq, _) = run_in(&mut c, 0, &p);
    c.persist_all(seq).unwrap();
    for t in 0..11 {
        c.append_tokens(seq, &[t]).unwrap();
        p.push(t);
        compute(&mut c, seq, p.len() - 1, &p);
        c.persist_all(seq).unwrap();
    }
    c.release(seq).unwrap();
    drop(c);
    let mut c = open(&dir, StorageFormat::F32);
    assert_eq!(run_in(&mut c, 0, &p).1, 16);
}

/// The queue takes one block at a time here. Nothing is lost, and the caller is told what is left.
#[test]
fn a_full_queue_leaves_the_rest_for_later() {
    let (dir, p) = (Dir::new(), prompt(64, 1));
    let mut cfg = config(&dir.0);
    cfg.queue_bytes = 1;
    let mut c = open_as(cfg, StorageFormat::F16, 64, "r1");
    let (seq, _) = run_in(&mut c, 0, &p);
    let first = c.persist(seq, usize::MAX).unwrap();
    assert_eq!((first.copied, first.left), (1, 15));
    while c.persist(seq, usize::MAX).unwrap().left > 0 {}
    drop(c);
    assert_eq!(stats(&open(&dir, StorageFormat::F16)).loaded_blocks, 16);
}

#[test]
fn a_step_copies_no_more_than_it_may() {
    let (dir, p) = (Dir::new(), prompt(64, 1));
    let mut c = open(&dir, StorageFormat::F16);
    let (seq, _) = run_in(&mut c, 0, &p);
    let mut step = |n| c.persist(seq, n).map(|h| (h.copied, h.left)).unwrap();
    assert_eq!(
        [step(0), step(5), step(5), step(9), step(9)],
        [(0, 16), (5, 11), (5, 6), (6, 0), (0, 0)]
    );
}

/// The bytes of a block, written out by hand. Whoever changes them must change [`KvStorage::bytes_format`] too, or old files
/// are read in the wrong order.
#[test]
fn the_order_of_the_bytes_is_the_one_in_the_name() {
    let g = geom();
    let (h, d) = (g.num_kv_heads as usize, g.head_dim as usize);
    // Seven bits of mantissa, so that every format but int8 holds them as they are.
    let value = |layer: usize, v: usize, slot: usize, head: usize, dim: usize| {
        let i = (((layer * 2 + v) * 2 + slot) * h + head) * d + dim;
        (1.0 + (i % 128) as f32 / 128.0) * 2f32.powi((i / 128 % 16) as i32 - 8)
    };
    let half = |x: f32| ((x.to_bits() >> 13) - (112 << 10)) as u16;
    for f in [
        StorageFormat::F32,
        StorageFormat::F16,
        StorageFormat::BF16,
        StorageFormat::Int8,
    ] {
        let cc = CacheConfig {
            block_size: 2,
            num_blocks: 2,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu_with_format(&g, cc, f).unwrap();
        let seq = c.create_sequence(0, &[1, 2]).unwrap().seq;
        let (mut scales, mut values) = (Vec::new(), Vec::new());
        for layer in 0..g.num_layers as usize {
            let plane = |v| {
                let at = move |i: usize| value(layer, v, i / (h * d), i / d % h, i % d);
                (0..2 * h * d).map(at).collect::<Vec<_>>()
            };
            let (k, v) = (plane(0), plane(1));
            c.write_range(seq, 0, layer as u32, &k, &v).unwrap();
            for x in k.iter().chain(&v).copied().collect::<Vec<_>>().chunks(d) {
                let scale = x.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                scales.extend(scale.to_le_bytes());
                for x in x {
                    match f {
                        StorageFormat::F32 => values.extend(x.to_le_bytes()),
                        StorageFormat::F16 => values.extend(half(*x).to_le_bytes()),
                        StorageFormat::BF16 => values.extend(((x.to_bits() >> 16) as u16).to_le_bytes()),
                        StorageFormat::Int8 => values.push((x / scale).round() as i8 as u8),
                        StorageFormat::Fp8E4M3 | StorageFormat::Int4 | StorageFormat::TurboInt4 => {
                            unreachable!("subset checked in loop")
                        }
                    }
                }
            }
        }
        let want = if f == StorageFormat::Int8 {
            [scales, values].concat()
        } else {
            values
        };
        let mut got = Vec::new();
        let block = c.manager().block_table(seq).unwrap()[0];
        c.storage().block_to_bytes(block, &mut got).unwrap();
        assert_eq!(got.len(), c.storage().block_bytes());
        assert!(got == want, "{f}");
    }
}

#[test]
fn other_models_arithmetic_and_formats_find_nothing() {
    let (dir, p) = (Dir::new(), prompt(24, 7));
    write_one(&dir, StorageFormat::F16, &p);
    let mut other_kernels = config(&dir.0);
    other_kernels.arithmetic = "test kernels 2".into();
    let caches = [
        open_as(config(&dir.0), StorageFormat::F16, 64, "r2"),
        open_as(other_kernels, StorageFormat::F16, 64, "r1"),
        open_as(config(&dir.0), StorageFormat::BF16, 64, "r1"),
    ];
    for mut c in caches {
        assert_eq!(run_in(&mut c, 0, &p).1, 0);
    }
    assert_eq!(run_in(&mut open(&dir, StorageFormat::F16), 0, &p).1, 24);
}

/// Namespaces of a registry are numbered in the order in which identities come, so the same number is somebody else
/// after a restart.
#[test]
fn a_tenant_does_not_find_the_blocks_of_the_one_who_had_its_number() {
    let who = |t: &str, adapter: Option<&str>, salt: &[u8]| RequestIdentity {
        tenant: t.into(),
        adapter: adapter.map(Into::into),
        salt: salt.to_vec(),
    };
    let (dir, p) = (Dir::new(), prompt(24, 7));
    let alice = who("alice", None, b"");
    let mut c = open(&dir, StorageFormat::F16);
    let a = c.create_sequence_as(&alice, &p).unwrap();
    compute(&mut c, a.seq, 0, &p);
    c.persist_all(a.seq).unwrap();
    let want = bits(&c, a.seq, 24);
    drop(c);
    for other in [
        who("bob", None, b""),
        who("alice", Some(""), b""),
        who("alice", Some("lora"), b""),
        who("alice", None, b"s"),
        who("", None, b"alice"),
    ] {
        let mut c = open(&dir, StorageFormat::F16);
        assert_eq!(
            c.create_sequence_as(&other, &p).unwrap().cached_tokens,
            0,
            "{other:?}"
        );
        assert_eq!(c.create_sequence(0, &p).unwrap().cached_tokens, 0);
        let again = c.create_sequence_as(&alice, &p).unwrap();
        assert_eq!(again.cached_tokens, 24);
        assert_eq!(bits(&c, again.seq, 24), want);
    }
}

#[test]
fn only_what_was_persisted_is_found() {
    let (dir, p) = (Dir::new(), prompt(24, 7));
    let mut c = open(&dir, StorageFormat::F16);
    let (seq, _) = run_in(&mut c, 5, &p);
    c.release(seq).unwrap();
    drop(c);
    assert_eq!(run_in(&mut open(&dir, StorageFormat::F16), 5, &p).1, 0);
}

/// Every single damaged byte is noticed: the blocks before it are used, it and those after it are computed again.
#[test]
fn damaged_kv_is_computed_again() {
    let p = prompt(24, 7);
    for f in [StorageFormat::F16, StorageFormat::Int8] {
        let dir = Dir::new();
        let want = write_one(&dir, f, &p);
        let file = dir.files("kv").pop().unwrap();
        let (good, records) = (
            fs::read(&file).unwrap(),
            fs::read(file.with_extension("idx")).unwrap(),
        );
        let restore = |kv: &[u8]| {
            dir.files("idx")
                .iter()
                .chain(&dir.files("kv"))
                .for_each(|p| fs::remove_file(p).unwrap());
            fs::write(&file, kv).unwrap();
            fs::write(file.with_extension("idx"), &records).unwrap();
        };
        let block = good.len() / 6;
        for at in (0..good.len()).step_by(good.len() / 97) {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            restore(&bad);
            let mut c = open(&dir, f);
            let (seq, cached) = run_in(&mut c, 0, &p);
            assert_eq!(cached, at / block * BS, "byte {at}");
            assert_eq!(bits(&c, seq, 24), want, "byte {at}");
            assert_eq!(stats(&c).bad_blocks, 1);
            // What was computed instead takes the place of the damaged file.
            c.persist_all(seq).unwrap();
            drop(c);
            let mut c = open(&dir, f);
            let (seq, cached) = run_in(&mut c, 0, &p);
            assert_eq!((cached, stats(&c).bad_blocks), (24, 0), "byte {at}");
            assert_eq!(bits(&c, seq, 24), want, "byte {at}");
        }
        // Two blocks that changed places are whole, but not where they belong.
        let mut bad = good.clone();
        let (a, b) = bad.split_at_mut(block);
        a.swap_with_slice(&mut b[..block]);
        restore(&bad);
        assert_eq!(run_in(&mut open(&dir, f), 0, &p).1, 0);
    }
}

/// A process can die at any byte. What is whole is used, and never more than that.
#[test]
fn files_cut_off_anywhere_give_the_blocks_that_are_whole() {
    let (dir, p) = (Dir::new(), prompt(24, 7));
    let want = write_one(&dir, StorageFormat::F16, &p);
    let (idx, kv) = (dir.files("idx").pop().unwrap(), dir.files("kv").pop().unwrap());
    let (records, values) = (fs::read(&idx).unwrap(), fs::read(&kv).unwrap());
    let mut seen = Vec::new();
    for n in 0..=records.len() {
        fs::write(&idx, &records[..n]).unwrap();
        let mut c = open(&dir, StorageFormat::F16);
        let (seq, cached) = run_in(&mut c, 0, &p);
        assert_eq!(bits(&c, seq, 24), want);
        seen.push(cached);
    }
    assert!(seen.is_sorted() && seen[0] == 0 && seen[records.len()] == 24);
    assert!(seen[..records.len()].iter().all(|&c| c < 24));
    for n in (0..=values.len()).step_by(values.len() / 60) {
        fs::write(&kv, &values[..n]).unwrap();
        let mut c = open(&dir, StorageFormat::F16);
        assert_eq!(run_in(&mut c, 0, &p).1, n / (values.len() / 6) * BS);
    }
    // Damaged records end the list, wherever the damage is.
    fs::write(&kv, &values).unwrap();
    for at in 0..records.len() {
        let mut bad = records.clone();
        bad[at] ^= 1;
        fs::write(&idx, &bad).unwrap();
        let mut c = open(&dir, StorageFormat::F16);
        let (seq, _) = run_in(&mut c, 0, &p);
        assert_eq!(bits(&c, seq, 24), want, "byte {at}");
    }
}

#[test]
fn the_directory_stays_under_its_limit_and_keeps_what_is_used() {
    let dir = Dir::new();
    let bytes = {
        write_one(&dir, StorageFormat::F16, &prompt(4, 1));
        fs::metadata(dir.files("kv").pop().unwrap()).unwrap().len()
    };
    let _ = fs::remove_dir_all(&dir.0);
    let mut cfg = config(&dir.0);
    (cfg.max_bytes, cfg.segment_bytes) = (bytes * 40, bytes * 4);
    let mut c = open_as(cfg.clone(), StorageFormat::F16, 16, "r1");
    let system: Vec<u32> = (1..=8).collect();
    let mut hits = 0;
    // The common beginning is asked for again and again, the rest never.
    let one = |i: u32| -> Vec<u32> {
        let own = 1000 * (i + 1)..1000 * (i + 1) + 8;
        system.iter().copied().chain(own).collect()
    };
    for i in 0..60 {
        let p = one(i);
        let (seq, cached) = run_in(&mut c, 0, &p);
        hits += (cached >= 8) as u32;
        c.persist_all(seq).unwrap();
        c.release(seq).unwrap();
        c.disk_tier().unwrap().check_invariants().unwrap();
        // The common beginning is always found in memory, never read from disk. If its file were deleted for that, the last
        // prompts would be lost with it.
        c.flush_disk();
        let mut later = open_as(cfg.clone(), StorageFormat::F16, 64, "r1");
        for i in i.saturating_sub(4)..=i {
            assert_eq!(run_in(&mut later, 0, &one(i)).1, 16, "prompt {i}");
        }
    }
    c.flush_disk();
    let s = stats(&c);
    assert!(
        s.evicted_segments > 0 && c.disk_tier().unwrap().stopped().is_none(),
        "{s:?}"
    );
    assert_eq!(hits, 59);
    let size: u64 = (dir.files("kv").iter().chain(&dir.files("idx")))
        .map(|p| fs::metadata(p).unwrap().len())
        .sum();
    assert!(size <= cfg.max_bytes, "{size} bytes, limit {}", cfg.max_bytes);
    drop(c);
    // Other identities count too, and their old segments make room.
    let mut c = open_as(cfg.clone(), StorageFormat::F16, 16, "r2");
    for i in 0..40u32 {
        let (seq, _) = run_in(&mut c, 0, &(1000 * i..1000 * i + 8).collect::<Vec<_>>());
        c.persist_all(seq).unwrap();
        c.release(seq).unwrap();
    }
    c.flush_disk();
    let size: u64 = dir
        .files("kv")
        .iter()
        .map(|p| fs::metadata(p).unwrap().len())
        .sum();
    assert!(size <= cfg.max_bytes, "{size} bytes, limit {}", cfg.max_bytes);
}

/// Two caches at the same time: neither disturbs the other, and a third one finds what both wrote.
#[test]
fn several_processes_can_share_a_directory() {
    let dir = Dir::new();
    let (mut a, mut b) = (open(&dir, StorageFormat::F16), open(&dir, StorageFormat::F16));
    let (p, mut q) = (prompt(24, 7), prompt(24, 7));
    q[20] = 0;
    for (c, p) in [(&mut a, &p), (&mut b, &q)] {
        let (seq, cached) = run_in(c, 0, p);
        assert_eq!(cached, 0);
        c.persist_all(seq).unwrap();
        c.flush_disk();
    }
    let mut c = open(&dir, StorageFormat::F16);
    // Five blocks are the same in both files.
    assert_eq!(stats(&c).loaded_blocks, 7);
    assert_eq!((run_in(&mut c, 0, &p).1, run_in(&mut c, 0, &q).1), (24, 24));
    // The files go away under a cache that has them in its list.
    let mut d = open(&dir, StorageFormat::F16);
    c.clear_prefix_cache();
    assert!(dir.files("kv").is_empty());
    assert_eq!(run_in(&mut d, 0, &p).1, 0);
    d.disk_tier().unwrap().check_invariants().unwrap();
}

#[test]
fn a_tier_needs_to_know_what_it_stores() {
    let dir = Dir::new();
    let cc = CacheConfig {
        block_size: 4,
        num_blocks: 8,
        enable_prefix_caching: true,
    };
    let mut c = PagedKvCache::new_cpu(&geom(), cc);
    assert!(matches!(
        c.enable_disk_tier(config(&dir.0)),
        Err(CacheError::Disk(_))
    ));
    c.set_identity(model("r1", StorageFormat::F32)).unwrap();
    assert!(matches!(
        c.enable_disk_tier(DiskConfig::new(&dir.0, "")),
        Err(CacheError::Disk(_))
    ));
    c.enable_disk_tier(config(&dir.0)).unwrap();
}

/// A disk that takes no more: the cache goes on without it.
#[test]
fn a_write_error_ends_the_writing_only() {
    let (dir, p) = (Dir::new(), prompt(24, 7));
    let mut c = open(&dir, StorageFormat::F16);
    let home = c.disk_tier().unwrap().home().to_path_buf();
    fs::remove_dir_all(&home).unwrap();
    let (seq, _) = run_in(&mut c, 0, &p);
    c.persist_all(seq).unwrap();
    c.flush_disk();
    assert!(c.disk_tier().unwrap().stopped().is_some());
    c.disk_tier().unwrap().check_invariants().unwrap();
    assert_eq!(stats(&c).blocks, 0);
    c.release(seq).unwrap();
    assert_eq!(run_in(&mut c, 0, &p).1, 24);
}

#[cfg(unix)]
#[test]
fn only_the_owner_can_read_the_files() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new();
    write_one(&dir, StorageFormat::F16, &prompt(24, 7));
    for f in dir.files("kv").into_iter().chain(dir.files("idx")) {
        assert_eq!(fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(
            fs::metadata(f.parent().unwrap()).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
}
