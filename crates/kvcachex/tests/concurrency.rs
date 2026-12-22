//! Multi-threaded stress test of [`SharedCacheManager`]: many threads create, compute, append,
//! fork and release sequences that share prefixes, under memory pressure. Invariants are
//! checked periodically under the lock and at the end.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;

use kvcachex::storage::StorageError;
use kvcachex::{BlockId, CacheConfig, CacheError, SeqId, SharedCacheManager};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn concurrent_lifecycle_preserves_invariants() {
    let threads = 8;
    let iters = 4_000;
    let shared = SharedCacheManager::new(CacheConfig {
        block_size: 8,
        num_blocks: 96,
        enable_prefix_caching: true,
    });
    let ooms = AtomicU64::new(0);

    thread::scope(|s| {
        for t in 0..threads {
            let shared = shared.clone();
            let ooms = &ooms;
            s.spawn(move || {
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t as u64 + 1));
                let mut mine = Vec::new();
                for i in 0..iters {
                    match rng.below(10) {
                        0..=3 => {
                            let base = rng.below(4) as u32;
                            let mut p: Vec<u32> = (0..24).map(|k| base * 1000 + k).collect();
                            p.extend((0..rng.below(12)).map(|_| rng.below(50) as u32));
                            match shared.create_sequence(base as u64 % 2, &p) {
                                Ok(a) => {
                                    shared.mark_computed(a.seq, p.len()).unwrap();
                                    mine.push(a.seq);
                                }
                                Err(CacheError::OutOfBlocks { .. }) => {
                                    ooms.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(e) => panic!("{e}"),
                            }
                        }
                        4..=5 if !mine.is_empty() => {
                            let seq = mine[rng.below(mine.len() as u64) as usize];
                            let n = 1 + rng.below(9) as usize;
                            let toks: Vec<u32> = (0..n).map(|_| rng.below(50) as u32).collect();
                            if shared.append_tokens(seq, &toks, |_| Ok(())).is_ok() {
                                let len = shared.lock().len(seq).unwrap();
                                shared.mark_computed(seq, len).unwrap();
                            }
                        }
                        6 if !mine.is_empty() => {
                            let seq = mine[rng.below(mine.len() as u64) as usize];
                            mine.push(shared.fork(seq).unwrap());
                        }
                        _ if !mine.is_empty() => {
                            let k = rng.below(mine.len() as u64) as usize;
                            shared.release(mine.swap_remove(k)).unwrap();
                        }
                        _ => {}
                    }
                    if i % 500 == 0 {
                        shared.lock().check_invariants().unwrap();
                    }
                }
                for seq in mine {
                    shared.release(seq).unwrap();
                }
            });
        }
    });

    let m = shared.lock();
    m.check_invariants().unwrap();
    let s = m.stats();
    assert_eq!(s.used_blocks, 0);
    assert_eq!(s.live_sequences, 0);
    assert!(
        s.counters.prefix_hit_blocks > 0,
        "workload should produce prefix hits"
    );
    assert!(
        ooms.load(Ordering::Relaxed) > 0,
        "workload should hit memory pressure"
    );
}

/// The copy that a fork's append needs reaches the caller, who owns the storage.
#[test]
fn append_after_fork_hands_over_the_copy() {
    let shared = SharedCacheManager::new(CacheConfig {
        block_size: 4,
        num_blocks: 8,
        enable_prefix_caching: true,
    });
    let a = shared.create_sequence(0, &[1, 2, 3, 4, 5, 6]).unwrap().seq;
    shared.mark_computed(a, 6).unwrap();
    let b = shared.fork(a).unwrap();
    let tail = shared.lock().block_table(a).unwrap()[1];
    let mut copies = Vec::new();
    let copy = |c| {
        copies.push(c);
        Ok(())
    };
    shared.append_tokens(b, &[7], copy).unwrap();
    assert_eq!(copies.len(), 1);
    assert_eq!((copies[0].src, copies[0].slots), (tail, 2));
    assert_eq!(shared.lock().block_table(b).unwrap()[1], copies[0].dst);
    shared
        .append_tokens(a, &[7], |c| panic!("not shared any more: {c:?}"))
        .unwrap();
}

/// A copy that fails or panics leaves the new tail block with whatever it held before. Nothing may read it.
#[test]
fn a_failed_copy_releases_the_sequence() {
    for panics in [false, true] {
        let shared = SharedCacheManager::new(CacheConfig {
            block_size: 4,
            num_blocks: 8,
            enable_prefix_caching: true,
        });
        let a = shared.create_sequence(0, &[1, 2, 3]).unwrap().seq;
        shared.mark_computed(a, 3).unwrap();
        let b = shared.fork(a).unwrap();
        let append = || {
            shared.append_tokens(b, &[4], |_| {
                assert!(!panics, "injected");
                Err(StorageError::Device("injected".into()))
            })
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(append));
        assert_eq!(r.is_err(), panics);
        assert!(!matches!(r, Ok(Ok(()))));
        assert_eq!(shared.mark_computed(b, 4), Err(CacheError::UnknownSequence(b)));
        shared.lock().check_invariants().unwrap();
        // The parent is intact, and nothing was published.
        shared
            .append_tokens(a, &[4], |_| panic!("not shared any more"))
            .unwrap();
        shared.mark_computed(a, 4).unwrap();
        shared.release(a).unwrap();
        assert_eq!(shared.stats().used_blocks, 0);
        let next = shared.create_sequence(0, &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(next.cached_tokens, 4);
    }
}

/// Threads of two tenants with one storage: every sequence reads its own values at every step. The value of a
/// position depends on the tenant and on all tokens up to it, so a block reused too early shows.
#[test]
fn threads_never_read_the_blocks_of_others() {
    const BS: usize = 4;
    const BLOCKS: usize = 24;
    let shared = SharedCacheManager::new(CacheConfig {
        block_size: BS as u32,
        num_blocks: BLOCKS as u32,
        enable_prefix_caching: true,
    });
    let slots: Vec<AtomicU64> = (0..BLOCKS * BS).map(|_| AtomicU64::new(0)).collect();
    let at = |b: BlockId, slot: usize| &slots[b.index() as usize * BS + slot];
    let value = |ns: u64, tokens: &[u32]| {
        tokens.iter().fold(ns + 1, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x0100_0000_01b3).rotate_left(23)
        })
    };
    let copies = AtomicU64::new(0);
    // Forks on their way to another thread, so that the owners of a shared block run at the same time.
    let handed_over: Mutex<Vec<(SeqId, u64, Vec<u32>)>> = Mutex::default();

    thread::scope(|s| {
        for t in 0..8u64 {
            let (shared, copies, handed_over) = (shared.clone(), &copies, &handed_over);
            s.spawn(move || {
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1));
                let mut mine: Vec<(SeqId, u64, Vec<u32>)> = Vec::new();
                let write = |seq: SeqId, ns: u64, tokens: &[u32], from: usize| {
                    let table = shared.lock().block_table(seq).unwrap().to_vec();
                    for p in from..tokens.len() {
                        at(table[p / BS], p % BS).store(value(ns, &tokens[..=p]), Ordering::Relaxed);
                    }
                    shared.mark_computed(seq, tokens.len()).unwrap();
                };
                for _ in 0..4_000 {
                    if mine.len() < 3 {
                        mine.extend(handed_over.lock().unwrap().pop());
                    }
                    let pick = rng.below(mine.len().max(1) as u64) as usize;
                    let what = if mine.len() > 2 {
                        5 + rng.below(5)
                    } else {
                        rng.below(10)
                    };
                    match what {
                        0..=2 => {
                            let ns = rng.below(2);
                            let tokens: Vec<u32> = (0..5 + rng.below(6)).map(|i| (i / 5) as u32).collect();
                            if let Ok(a) = shared.create_sequence(ns, &tokens) {
                                write(a.seq, ns, &tokens, a.cached_tokens);
                                mine.push((a.seq, ns, tokens));
                            }
                        }
                        3..=4 if !mine.is_empty() => {
                            let (seq, ns, tokens) = mine[pick].clone();
                            let fork = (shared.fork(seq).unwrap(), ns, tokens);
                            handed_over.lock().unwrap().push(fork);
                        }
                        5..=6 if !mine.is_empty() => {
                            let (seq, ns, tokens) = &mut mine[pick];
                            let more = [rng.below(3) as u32];
                            let copied = shared.append_tokens(*seq, &more, |c| {
                                copies.fetch_add(1, Ordering::Relaxed);
                                // Time for the other threads to reuse the source, if they could.
                                (0..20).for_each(|_| thread::yield_now());
                                for i in 0..c.slots as usize {
                                    at(c.dst, i)
                                        .store(at(c.src, i).load(Ordering::Relaxed), Ordering::Relaxed);
                                }
                                Ok(())
                            });
                            if copied.is_ok() {
                                let from = tokens.len();
                                tokens.extend(more);
                                write(*seq, *ns, tokens, from);
                            }
                        }
                        _ if !mine.is_empty() => shared.release(mine.swap_remove(pick).0).unwrap(),
                        _ => {}
                    }
                    for (seq, ns, tokens) in &mine {
                        let table = shared.lock().block_table(*seq).unwrap().to_vec();
                        for p in 0..tokens.len() {
                            let x = at(table[p / BS], p % BS).load(Ordering::Relaxed);
                            assert_eq!(x, value(*ns, &tokens[..=p]), "tenant {ns}, position {p}");
                        }
                    }
                }
                for (seq, ..) in mine {
                    shared.release(seq).unwrap();
                }
            });
        }
    });
    for (seq, ..) in handed_over.into_inner().unwrap() {
        shared.release(seq).unwrap();
    }
    shared.lock().check_invariants().unwrap();
    assert_eq!(shared.stats().used_blocks, 0);
    assert!(copies.load(Ordering::Relaxed) > 100, "copy-on-write hardly ran");
}
