//! Shared model-based harness: random operation sequences against a storage-backed cache.
//!
//! The KV value written for position `p` is a function of the namespace, *all* tokens `0..=p` (as real
//! attention KV depends on the whole prefix) and **which write it was**: two requests that compute the same
//! prefix store different values, so a mix-up between copies of the same content is visible. The model
//! records the write behind every position of every sequence. A prefix hit must return a block some request
//! wrote for exactly that prefix, and from then on the sequence must keep reading that same write.
//!
//! After every operation, every computed position of every live sequence is read back (through
//! `read_into`, so device backends really download it) and compared. Any wrong prefix sharing,
//! use-after-free, missed copy-on-write or eviction of a pinned block shows up as a value mismatch. Manager
//! invariants are checked after every step. Used by `model_based.rs` and `stored_bits.rs` (CPU) and `gpu.rs`
//! (CUDA).
#![allow(dead_code)]

use std::collections::HashMap;

use kvcachex::{geometry::ModelGeometry, CacheConfig, CacheError, KvStorage, PagedKvCache, SeqId};
use proptest::prelude::*;

pub const BS: u32 = 4;

/// K and V (`width` values each) that write number `write` stores for the last token of `prefix`: mostly in
/// [-2, 2), some all (signed) zero, some subnormal, some large (capped at `large_scale`).
fn kv_vectors(
    ns: u64,
    prefix: &[u32],
    write: u64,
    layer: u32,
    width: usize,
    large_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ ns ^ write.wrapping_mul(0xd6e8_feb8_6659_fd93);
    for &t in prefix {
        h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
    }
    h = (h ^ layer as u64).wrapping_mul(0x100_0000_01b3);
    let mut next = || {
        h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z >> 40) as f32 / (1u32 << 22) as f32 - 2.0
    };
    let mut plane = || {
        let scale = match next() {
            x if x < -1.8 => 0.0,
            x if x < -1.6 => 1e-38,
            x if x < -1.4 => large_scale,
            _ => 1.0,
        };
        (0..width).map(|_| next() * scale).collect()
    };
    (plane(), plane())
}

#[derive(Debug, Clone)]
pub enum Op {
    Create {
        ns: u64,
        base: u8,
        suffix: Vec<u32>,
    },
    /// Admits all tokens of an earlier or live sequence again, as the next turn of a conversation does:
    /// prefixes with decoded blocks are hit and restored too.
    Resume {
        who: usize,
    },
    Append {
        who: usize,
        n: usize,
    },
    /// Appends tokens that depend only on the position (like deterministic greedy decoding):
    /// sequences with equal prefixes produce equal blocks, which then get registered,
    /// evicted and offloaded more than once.
    AppendKnown {
        who: usize,
        n: usize,
    },
    Compute {
        who: usize,
    },
    /// Computes what is missing, forks, and appends one token to the fork (copy-on-write if its last block
    /// is partial).
    Fork {
        who: usize,
    },
    /// Truncates a sequence back by `drop` tokens (may land inside a cached full block!).
    Truncate {
        who: usize,
        drop: usize,
    },
    Release {
        who: usize,
    },
    ClearCache,
}

pub fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => (0u64..2, 0u8..3, prop::collection::vec(0u32..3, 0..10))
            .prop_map(|(ns, base, suffix)| Op::Create { ns, base, suffix }),
        12 => any::<usize>().prop_map(|who| Op::Resume { who }),
        3 => (any::<usize>(), 1usize..7).prop_map(|(who, n)| Op::Append { who, n }),
        6 => (any::<usize>(), 1usize..7).prop_map(|(who, n)| Op::AppendKnown { who, n }),
        12 => any::<usize>().prop_map(|who| Op::Compute { who }),
        5 => any::<usize>().prop_map(|who| Op::Fork { who }),
        4 => (any::<usize>(), 1usize..6).prop_map(|(who, drop)| Op::Truncate { who, drop }),
        22 => any::<usize>().prop_map(|who| Op::Release { who }),
        1 => Just(Op::ClearCache),
    ]
}

/// Three shared "system prompts" so prefix hits are frequent.
fn base_prompt(base: u8) -> Vec<u32> {
    let len = [8usize, 6, 12][base as usize];
    (0..len as u32).map(|i| 100 * (base as u32 + 1) + i).collect()
}

#[derive(Clone)]
struct Seq {
    id: SeqId,
    ns: u64,
    /// Number of the write behind each computed position.
    writes: Vec<u64>,
}

struct Model {
    seqs: Vec<Seq>,
    /// (namespace, full-block prefix) -> the writes behind the last block's positions, once per copy.
    blocks: HashMap<(u64, Vec<u32>), Vec<Vec<u64>>>,
    next_write: u64,
    next_token: u32,
    /// Namespace and tokens of every sequence computed so far.
    history: Vec<(u64, Vec<u32>)>,
}

impl Model {
    /// Records the full blocks of `s` as findable.
    fn publish(&mut self, s: &Seq, toks: &[u32]) {
        let bs = BS as usize;
        for (b, writes) in s.writes.chunks_exact(bs).enumerate() {
            let copies = self
                .blocks
                .entry((s.ns, toks[..(b + 1) * bs].to_vec()))
                .or_default();
            if !copies.iter().any(|c| c == writes) {
                copies.push(writes.to_vec());
            }
        }
    }
}

/// Writes all uncomputed positions of sequence `i`, in runs of 1 to 6 positions.
fn compute_all<S: KvStorage>(
    c: &mut PagedKvCache<S>,
    layers: u32,
    i: usize,
    model: &mut Model,
    large_scale: f32,
) {
    let mut s = model.seqs[i].clone();
    let toks = c.manager().tokens(s.id).unwrap().to_vec();
    let from = c.manager().computed(s.id).unwrap();
    assert_eq!(from, s.writes.len());
    let write = model.next_write;
    model.next_write += 1;
    for l in 0..layers {
        let mut p = from;
        while p < toks.len() {
            let n = (1 + (write as usize + p) % 6).min(toks.len() - p);
            let (mut k, mut v) = (Vec::new(), Vec::new());
            for q in p..p + n {
                let (kq, vq) = kv_vectors(
                    s.ns,
                    &toks[..=q],
                    write,
                    l,
                    c.storage().token_width(),
                    large_scale,
                );
                k.extend(kq);
                v.extend(vq);
            }
            c.write_range(s.id, p, l, &k, &v).unwrap();
            p += n;
        }
    }
    c.mark_computed(s.id, toks.len()).unwrap();
    s.writes.resize(toks.len(), write);
    model.publish(&s, &toks);
    model.history.push((s.ns, toks));
    model.seqs[i] = s;
}

/// `check(cache, seq, position, layer, k, v)`: is this position stored as `k` and `v` were written?
pub trait Check<S: KvStorage>: Fn(&PagedKvCache<S>, SeqId, usize, u32, &[f32], &[f32]) -> bool {}
impl<S: KvStorage, F: Fn(&PagedKvCache<S>, SeqId, usize, u32, &[f32], &[f32]) -> bool> Check<S> for F {}

/// For lossless storage: reading returns what was written.
fn reads_back<S: KvStorage>(c: &PagedKvCache<S>, seq: SeqId, p: usize, l: u32, k: &[f32], v: &[f32]) -> bool {
    let (mut k2, mut v2) = (vec![0.0f32; k.len()], vec![0.0f32; v.len()]);
    c.read_into(seq, p, l, &mut k2, &mut v2).unwrap();
    k == k2 && v == v2
}

/// Whether position `p` of `seq` holds what write `write` stored, in every layer.
fn holds<S: KvStorage>(
    c: &PagedKvCache<S>,
    layers: u32,
    (seq, ns): (SeqId, u64),
    p: usize,
    write: u64,
    large_scale: f32,
    check: &impl Check<S>,
) -> bool {
    let toks = &c.manager().tokens(seq).unwrap()[..=p];
    (0..layers).all(|l| {
        let (k, v) = kv_vectors(ns, toks, write, l, c.storage().token_width(), large_scale);
        check(c, seq, p, l, &k, &v)
    })
}

/// The writes behind the `cached` leading positions of a sequence just admitted: each block must be one
/// that a request wrote for exactly this prefix.
fn find_writes<S: KvStorage>(
    c: &PagedKvCache<S>,
    layers: u32,
    at: (SeqId, u64),
    cached: usize,
    model: &Model,
    large_scale: f32,
    check: &impl Check<S>,
) -> Vec<u64> {
    let toks = c.manager().tokens(at.0).unwrap();
    let mut writes = Vec::new();
    for end in (BS as usize..=cached).step_by(BS as usize) {
        let copies = model.blocks.get(&(at.1, toks[..end].to_vec()));
        let copies = copies.expect("hit on never-computed prefix");
        let start = end - BS as usize;
        let is_held = |c2: &&Vec<u64>| {
            (0..)
                .zip(*c2)
                .all(|(i, &w)| holds(c, layers, at, start + i, w, large_scale, check))
        };
        writes.extend(
            copies
                .iter()
                .find(is_held)
                .expect("hit on a block that nobody wrote like this"),
        );
    }
    let (start, n) = (writes.len(), cached % BS as usize);
    if n > 0 {
        let starts_like = |k: &(u64, Vec<u32>)| {
            k.0 == at.1 && k.1.len() == start + BS as usize && k.1[..cached] == toks[..cached]
        };
        let mut copies = (model.blocks.iter())
            .filter(|(k, _)| starts_like(k))
            .flat_map(|(_, c)| c);
        let held = copies.find(|w| (0..n).all(|i| holds(c, layers, at, start + i, w[i], large_scale, check)));
        writes.extend(&held.expect("copied the start of a block that nobody wrote like this")[..n]);
    }
    writes
}

fn verify<S: KvStorage>(
    c: &PagedKvCache<S>,
    layers: u32,
    model: &Model,
    large_scale: f32,
    check: &impl Check<S>,
) {
    c.manager().check_invariants().unwrap();
    if let Some(t) = c.host_tier() {
        t.check_invariants().unwrap();
    }
    for s in &model.seqs {
        assert_eq!(s.writes.len(), c.manager().computed(s.id).unwrap());
        for (p, &w) in s.writes.iter().enumerate() {
            assert!(
                holds(c, layers, (s.id, s.ns), p, w, large_scale, check),
                "corrupt KV: {} pos {p}",
                s.id
            );
        }
    }
}

/// Runs `ops` against a cache built by `make` (any storage backend) and checks every computed
/// position's KV after every operation.
pub fn run<S, F>(ops: Vec<Op>, num_blocks: u32, prefix: bool, make: F)
where
    S: KvStorage,
    F: FnOnce(&ModelGeometry, CacheConfig) -> PagedKvCache<S>,
{
    run_with(ops, num_blocks, prefix, make, reads_back);
}

/// [`run`] with another check of the stored values; returns the cache, for its counters.
pub fn run_with<S, F>(
    ops: Vec<Op>,
    num_blocks: u32,
    prefix: bool,
    make: F,
    check: impl Check<S>,
) -> PagedKvCache<S>
where
    S: KvStorage,
    F: FnOnce(&ModelGeometry, CacheConfig) -> PagedKvCache<S>,
{
    run_with_scale(ops, num_blocks, prefix, 1e4, make, check)
}

/// [`run_with`] with a custom `large_scale` bound (used for `Fp8E4M3` whose max finite is 448).
pub fn run_with_scale<S, F>(
    ops: Vec<Op>,
    num_blocks: u32,
    prefix: bool,
    large_scale: f32,
    make: F,
    check: impl Check<S>,
) -> PagedKvCache<S>
where
    S: KvStorage,
    F: FnOnce(&ModelGeometry, CacheConfig) -> PagedKvCache<S>,
{
    let geom = ModelGeometry::preset("tiny").unwrap();
    let layers = geom.num_layers;
    let mut c = make(
        &geom,
        CacheConfig {
            block_size: BS,
            num_blocks,
            enable_prefix_caching: prefix,
        },
    );
    let mut m = Model {
        seqs: Vec::new(),
        blocks: HashMap::new(),
        next_write: 0,
        next_token: 1000,
        history: Vec::new(),
    };

    let mut partial = 0u64;
    for op in ops {
        let pick = |who: usize, m: &Model| (!m.seqs.is_empty()).then(|| who % m.seqs.len());
        let prompt = match &op {
            Op::Create { ns, base, suffix } => Some((*ns, [base_prompt(*base), suffix.clone()].concat())),
            Op::Resume { who } if !m.history.is_empty() => Some(m.history[who % m.history.len()].clone()),
            _ => None,
        };
        match op {
            Op::Create { .. } | Op::Resume { .. } => {
                let Some((ns, prompt)) = prompt else {
                    continue;
                };
                let free_before = c.manager().num_free_blocks();
                let need = c.manager().blocks_needed(ns, &prompt);
                match c.create_sequence(ns, &prompt) {
                    Ok(a) => {
                        partial += u64::from(a.cached_tokens % BS as usize != 0);
                        assert!(a.cached_tokens <= prompt.len());
                        assert_eq!(free_before - c.manager().num_free_blocks(), need);
                        let writes =
                            find_writes(&c, layers, (a.seq, ns), a.cached_tokens, &m, large_scale, &check);
                        m.seqs.push(Seq {
                            id: a.seq,
                            ns,
                            writes,
                        });
                    }
                    Err(CacheError::OutOfBlocks { needed, available }) => {
                        assert!(needed > available);
                        assert_eq!(needed, need);
                        assert_eq!(c.manager().num_free_blocks(), free_before);
                    }
                    Err(e) => panic!("unexpected {e}"),
                }
            }
            Op::Append { who, n } => {
                if let Some(i) = pick(who, &m) {
                    let seq = m.seqs[i].id;
                    let len = c.manager().len(seq).unwrap();
                    let toks: Vec<u32> = (0..n as u32).map(|k| m.next_token + k).collect();
                    m.next_token += n as u32;
                    match c.append_tokens(seq, &toks) {
                        Ok(()) => assert_eq!(c.manager().len(seq).unwrap(), len + n),
                        Err(CacheError::OutOfBlocks { .. }) => {
                            assert_eq!(c.manager().len(seq).unwrap(), len)
                        }
                        Err(e) => panic!("unexpected {e}"),
                    }
                }
            }
            Op::AppendKnown { who, n } => {
                if let Some(i) = pick(who, &m) {
                    let seq = m.seqs[i].id;
                    let len = c.manager().len(seq).unwrap();
                    let toks: Vec<u32> = (len..len + n).map(|p| 50 + (p as u32 * 7) % 3).collect();
                    match c.append_tokens(seq, &toks) {
                        Ok(()) => assert_eq!(c.manager().len(seq).unwrap(), len + n),
                        Err(CacheError::OutOfBlocks { .. }) => {
                            assert_eq!(c.manager().len(seq).unwrap(), len)
                        }
                        Err(e) => panic!("unexpected {e}"),
                    }
                }
            }
            Op::Compute { who } => {
                if let Some(i) = pick(who, &m) {
                    compute_all(&mut c, layers, i, &mut m, large_scale);
                }
            }
            Op::Fork { who } => {
                if let Some(i) = pick(who, &m) {
                    let seq = m.seqs[i].id;
                    if c.manager().computed(seq).unwrap() < c.manager().len(seq).unwrap() {
                        assert!(matches!(c.fork(seq), Err(CacheError::NotFullyComputed { .. })));
                        compute_all(&mut c, layers, i, &mut m, large_scale);
                    }
                    match c.fork(seq) {
                        Ok(child) => {
                            assert_eq!(
                                c.manager().tokens(child).unwrap(),
                                c.manager().tokens(seq).unwrap()
                            );
                            m.seqs.push(Seq {
                                id: child,
                                ..m.seqs[i].clone()
                            });
                            match c.append_tokens(child, &[7]) {
                                Ok(()) | Err(CacheError::OutOfBlocks { .. }) => {}
                                Err(e) => panic!("unexpected {e}"),
                            }
                        }
                        Err(e) => panic!("unexpected {e}"),
                    }
                }
            }
            Op::Truncate { who, drop } => {
                if let Some(i) = pick(who, &m) {
                    let seq = m.seqs[i].id;
                    let len = c.manager().len(seq).unwrap();
                    let new_len = len.saturating_sub(drop);
                    c.truncate(seq, new_len).unwrap();
                    m.seqs[i].writes.truncate(new_len);
                    assert_eq!(c.manager().len(seq).unwrap(), new_len);
                }
            }
            Op::Release { who } => {
                if let Some(i) = pick(who, &m) {
                    let seq = m.seqs.swap_remove(i).id;
                    c.release(seq).unwrap();
                    assert_eq!(c.release(seq), Err(CacheError::UnknownSequence(seq)));
                }
            }
            Op::ClearCache => {
                let cached_free = c.manager().pool().num_cached_free();
                assert_eq!(c.clear_prefix_cache(), cached_free);
                assert_eq!(c.manager().pool().num_cached_free(), 0);
                // Keep entries that remain live & registered in the pool (including cached full
                // blocks still referenced after a partial truncate).
                let mgr = c.manager();
                m.blocks
                    .retain(|(ns, pref), _| mgr.cached_prefix_len(*ns, pref) == pref.len());
            }
        }
        verify(&c, layers, &m, large_scale, &check);
    }

    for s in m.seqs.drain(..) {
        c.release(s.id).unwrap();
    }
    assert!(partial == 0 || c.manager().counters().partial_hit_tokens > 0);
    let s = c.manager().stats();
    assert_eq!(s.used_blocks, 0, "all blocks returned after releasing everything");
    assert_eq!(s.free_blocks, num_blocks);
    c.manager().check_invariants().unwrap();
    c
}
