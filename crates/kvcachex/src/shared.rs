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

    /// Locks the manager. A panic while the lock is held poisons it. We recover the guard
    /// because every manager operation checks before it mutates; a panic means a bug that
    /// the invariant checker will report.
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
    /// sequence: once the lock is free, another thread may release it, reuse it and overwrite it. `copy` must
    /// not call this manager (deadlock). If a copy fails, release the sequence: its tail block is incomplete.
    pub fn append_tokens(
        &self,
        seq: SeqId,
        tokens: &[u32],
        copy: impl FnMut(BlockCopy),
    ) -> Result<(), CacheError> {
        let mut manager = self.lock();
        manager.append_tokens(seq, tokens)?.into_iter().for_each(copy);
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
