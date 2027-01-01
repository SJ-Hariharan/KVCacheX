//! Thread-safe handle: one mutex around a [`CacheManager`]. It covers metadata only; there is no such
//! wrapper for [`crate::PagedKvCache`], which holds the K/V too.
//!
//! Each operation is a few hundred nanoseconds of metadata work, so a coarse lock is the
//! simplest correct design. In a real engine, one scheduler thread makes all decisions for a
//! batch, so contention is rare. `kvx bench` measures the lock's throughput under contention.
//! The lock-free route was rejected for now: profiling has not shown a need (see ADR-0004).

use std::sync::{Arc, Mutex, MutexGuard};

use crate::error::CacheError;
use crate::manager::{Admission, BlockCopy, CacheConfig, CacheManager, SeqId};
use crate::stats::CacheStats;
use crate::storage::StorageError;

#[derive(Debug, Clone)]
/// Cloneable thread-safe handle that serializes operations on one cache manager.
pub struct SharedCacheManager {
    inner: Arc<Mutex<CacheManager>>,
}

impl SharedCacheManager {
    /// Creates an empty shared manager with the supplied block configuration.
    pub fn new(cfg: CacheConfig) -> Self {
        SharedCacheManager {
            inner: Arc::new(Mutex::new(CacheManager::new(cfg))),
        }
    }

    /// Locks the manager. A panic while the lock is held poisons it. We recover the guard: every manager
    /// operation checks before it mutates, and [`Self::append_tokens`] cleans up if its caller's function panics.
    pub fn lock(&self) -> MutexGuard<'_, CacheManager> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admits a prompt in a namespace, returning any reusable leading tokens.
    pub fn create_sequence(&self, namespace: u64, prompt: &[u32]) -> Result<Admission, CacheError> {
        self.lock().create_sequence(namespace, prompt)
    }
    /// Appends token ids. Calls `copy` for each block copy that the append needs, in order, for the caller to carry
    /// out in its storage before it returns.
    ///
    /// The manager stays locked during these calls, because the source block is no longer held for this
    /// sequence: once the lock is free, another thread may release it, reuse it and overwrite it. So `copy` must
    /// not call this manager, nor wait for a lock that another thread may hold while it calls this manager
    /// (deadlock).
    ///
    /// **If `copy` fails or panics, the sequence is released**, because its tail block is incomplete.
    pub fn append_tokens(
        &self,
        seq: SeqId,
        tokens: &[u32],
        mut copy: impl FnMut(BlockCopy) -> Result<(), StorageError>,
    ) -> Result<(), CacheError> {
        /// Releases the sequence when dropped, unless the copies were made.
        struct Unfinished<'a>(&'a mut CacheManager, Option<SeqId>);
        impl Drop for Unfinished<'_> {
            fn drop(&mut self) {
                if let Some(seq) = self.1 {
                    let _ = self.0.release(seq);
                }
            }
        }
        let mut manager = self.lock();
        let copies = manager.append_tokens(seq, tokens)?;
        let mut unfinished = Unfinished(&mut manager, Some(seq));
        copies.into_iter().try_for_each(&mut copy)?;
        unfinished.1 = None;
        Ok(())
    }
    /// Records how many leading sequence tokens have had K/V computed.
    pub fn mark_computed(&self, seq: SeqId, computed: usize) -> Result<(), CacheError> {
        self.lock().mark_computed(seq, computed)
    }
    /// Creates a sequence sharing the fully computed blocks of `seq`.
    pub fn fork(&self, seq: SeqId) -> Result<SeqId, CacheError> {
        self.lock().fork(seq)
    }
    /// Releases a sequence and its block references.
    pub fn release(&self, seq: SeqId) -> Result<(), CacheError> {
        self.lock().release(seq)
    }
    /// Returns a point-in-time statistics snapshot.
    pub fn stats(&self) -> CacheStats {
        self.lock().stats()
    }
}

/// Handle to a sequence managed by a [`ShardedCacheManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShardedSeqId {
    shard: u32,
    seq: SeqId,
}

impl ShardedSeqId {
    /// Index of the shard owning this sequence.
    #[inline]
    pub const fn shard(self) -> usize {
        self.shard as usize
    }
    /// Underlying shard-local [`SeqId`].
    #[inline]
    pub const fn seq(self) -> SeqId {
        self.seq
    }
}

/// Admission result returned by [`ShardedCacheManager::create_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedAdmission {
    /// Sharded handle for the admitted sequence.
    pub seq: ShardedSeqId,
    /// Leading prompt tokens served from the shard's prefix cache.
    pub cached_tokens: usize,
}

/// 128-byte cache-line-aligned wrapper preventing false sharing across CPU cores
/// (covers both 64-byte x86_64 and 128-byte Apple Silicon / ARM64 cache lines).
#[derive(Debug)]
#[repr(align(128))]
struct CachePadded<T>(T);

/// Maps a namespace to a shard index. Bijective on sequential namespaces `0..65536`
/// (zero collisions across active worker tenants) while still mixing all 64 bits for
/// high-entropy hashed namespaces.
#[inline]
fn fold_namespace(ns: u64) -> usize {
    (ns ^ (ns >> 16) ^ (ns >> 32) ^ (ns >> 48)) as usize
}

/// Namespace-sharded thread-safe cache manager for linear multi-core metadata scaling.
///
/// Prefix caching is strictly isolated per namespace, so partitioning by `namespace` preserves
/// 100% exact prefix sharing within every tenant while eliminating global mutex contention
/// and cross-core false sharing across tenants.
#[derive(Debug, Clone)]
pub struct ShardedCacheManager {
    shards: Arc<Vec<CachePadded<Mutex<CacheManager>>>>,
    mask: usize,
}

impl ShardedCacheManager {
    /// Creates a sharded manager dividing `cfg.num_blocks` across `num_shards` independent
    /// shards (rounded up to the next power of two, at least 1).
    pub fn new(cfg: CacheConfig, num_shards: usize) -> Self {
        let count = num_shards.max(1).next_power_of_two();
        assert!(
            cfg.num_blocks as usize >= count,
            "num_blocks must be >= num_shards"
        );
        let base = cfg.num_blocks / count as u32;
        let rem = cfg.num_blocks % count as u32;
        let shards: Vec<CachePadded<Mutex<CacheManager>>> = (0..count as u32)
            .map(|i| {
                let blocks = base + u32::from(i < rem);
                CachePadded(Mutex::new(CacheManager::new(CacheConfig {
                    block_size: cfg.block_size,
                    num_blocks: blocks,
                    enable_prefix_caching: cfg.enable_prefix_caching,
                })))
            })
            .collect();
        ShardedCacheManager {
            shards: Arc::new(shards),
            mask: count - 1,
        }
    }

    /// Number of shards.
    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Shard index assigned to `namespace`.
    #[inline]
    pub fn shard_for(&self, namespace: u64) -> usize {
        fold_namespace(namespace) & self.mask
    }

    /// Locks the specified shard manager directly for batched operations.
    #[inline]
    pub fn lock_shard(&self, shard: usize) -> MutexGuard<'_, CacheManager> {
        self.shards[shard].0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admits a prompt in `namespace`, routing deterministically to that namespace's shard.
    pub fn create_sequence(&self, namespace: u64, prompt: &[u32]) -> Result<ShardedAdmission, CacheError> {
        let shard = self.shard_for(namespace);
        let adm = self.lock_shard(shard).create_sequence(namespace, prompt)?;
        Ok(ShardedAdmission {
            seq: ShardedSeqId {
                shard: shard as u32,
                seq: adm.seq,
            },
            cached_tokens: adm.cached_tokens,
        })
    }

    /// Appends token ids, invoking `copy` for any required copy-on-write block copies.
    pub fn append_tokens(
        &self,
        seq: ShardedSeqId,
        tokens: &[u32],
        mut copy: impl FnMut(BlockCopy) -> Result<(), StorageError>,
    ) -> Result<(), CacheError> {
        struct Unfinished<'a>(&'a mut CacheManager, Option<SeqId>);
        impl Drop for Unfinished<'_> {
            fn drop(&mut self) {
                if let Some(seq) = self.1 {
                    let _ = self.0.release(seq);
                }
            }
        }
        let mut manager = self.lock_shard(seq.shard());
        let copies = manager.append_tokens(seq.seq, tokens)?;
        let mut unfinished = Unfinished(&mut manager, Some(seq.seq));
        copies.into_iter().try_for_each(&mut copy)?;
        unfinished.1 = None;
        Ok(())
    }

    /// Records how many leading sequence tokens have had K/V computed.
    pub fn mark_computed(&self, seq: ShardedSeqId, computed: usize) -> Result<(), CacheError> {
        self.lock_shard(seq.shard()).mark_computed(seq.seq, computed)
    }

    /// Creates a sequence sharing the fully computed blocks of `seq`.
    pub fn fork(&self, seq: ShardedSeqId) -> Result<ShardedSeqId, CacheError> {
        let child = self.lock_shard(seq.shard()).fork(seq.seq)?;
        Ok(ShardedSeqId {
            shard: seq.shard,
            seq: child,
        })
    }

    /// Releases a sequence and its block references.
    pub fn release(&self, seq: ShardedSeqId) -> Result<(), CacheError> {
        self.lock_shard(seq.shard()).release(seq.seq)
    }

    /// Aggregates point-in-time statistics across all shards.
    pub fn stats(&self) -> CacheStats {
        let mut acc = self.lock_shard(0).stats();
        for s in 1..self.shards.len() {
            let st = self.lock_shard(s).stats();
            acc.total_blocks += st.total_blocks;
            acc.used_blocks += st.used_blocks;
            acc.free_blocks += st.free_blocks;
            acc.cached_free_blocks += st.cached_free_blocks;
            acc.registered_blocks += st.registered_blocks;
            acc.peak_used_blocks += st.peak_used_blocks;
            acc.live_sequences += st.live_sequences;
            acc.logical_tokens += st.logical_tokens;
            acc.logical_blocks += st.logical_blocks;
            acc.physical_tokens += st.physical_tokens;
            acc.counters.sequences_created += st.counters.sequences_created;
            acc.counters.sequences_released += st.counters.sequences_released;
            acc.counters.forks += st.counters.forks;
            acc.counters.prompt_tokens += st.counters.prompt_tokens;
            acc.counters.prefix_query_blocks += st.counters.prefix_query_blocks;
            acc.counters.prefix_hit_blocks += st.counters.prefix_hit_blocks;
            acc.counters.prefix_hit_tokens += st.counters.prefix_hit_tokens;
            acc.counters.partial_hit_tokens += st.counters.partial_hit_tokens;
            acc.counters.prefix_revived_blocks += st.counters.prefix_revived_blocks;
            acc.counters.blocks_allocated += st.counters.blocks_allocated;
            acc.counters.blocks_registered += st.counters.blocks_registered;
            acc.counters.evictions += st.counters.evictions;
            acc.counters.cow_copies += st.counters.cow_copies;
            acc.counters.allocation_failures += st.counters.allocation_failures;
            acc.counters.truncations += st.counters.truncations;
            acc.counters.pins += st.counters.pins;
            acc.counters.orphans_reclaimed += st.counters.orphans_reclaimed;
            acc.counters.swaps_out += st.counters.swaps_out;
            acc.counters.swaps_in += st.counters.swaps_in;
            acc.counters.speculative_accepted += st.counters.speculative_accepted;
            acc.counters.speculative_rejected += st.counters.speculative_rejected;
        }
        acc
    }

    /// Checks internal invariants on every shard.
    pub fn check_invariants(&self) -> Result<(), String> {
        for s in 0..self.shards.len() {
            self.lock_shard(s).check_invariants()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharded_manager_shares_within_namespace_and_isolates_across() {
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 64,
            enable_prefix_caching: true,
        };
        let sm = ShardedCacheManager::new(cfg, 8);
        assert_eq!(sm.num_shards(), 8);
        let p: Vec<u32> = (0..16).collect();
        let a = sm.create_sequence(42, &p).unwrap();
        sm.mark_computed(a.seq, p.len()).unwrap();
        let b = sm.create_sequence(42, &p).unwrap();
        assert_eq!(b.cached_tokens, 16);
        assert_eq!(a.seq.shard(), b.seq.shard());
        // Find a namespace mapping to a different shard: zero hits.
        let other_ns = (0u64..1000)
            .find(|&ns| sm.shard_for(ns) != sm.shard_for(42))
            .unwrap();
        let c = sm.create_sequence(other_ns, &p).unwrap();
        assert_eq!(c.cached_tokens, 0);
        sm.release(a.seq).unwrap();
        sm.release(b.seq).unwrap();
        sm.release(c.seq).unwrap();
        sm.check_invariants().unwrap();
    }

    #[test]
    fn sharded_manager_multithreaded_stress() {
        let cfg = CacheConfig {
            block_size: 8,
            num_blocks: 4096,
            enable_prefix_caching: true,
        };
        let sm = ShardedCacheManager::new(cfg, 8);
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let sm = sm.clone();
                s.spawn(move || {
                    for c in 0..200u32 {
                        let base = (t as u32 + 1) << 20;
                        let p: Vec<u32> = (0..64).map(|i| base + (c % 16) * 64 + i).collect();
                        let a = sm.create_sequence(t, &p).unwrap();
                        sm.mark_computed(a.seq, 64).unwrap();
                        let f = sm.fork(a.seq).unwrap();
                        sm.append_tokens(f, &[1, 2, 3], |_| Ok(())).unwrap();
                        sm.release(f).unwrap();
                        sm.release(a.seq).unwrap();
                    }
                });
            }
        });
        assert_eq!(sm.stats().live_sequences, 0);
        sm.check_invariants().unwrap();
    }
}
