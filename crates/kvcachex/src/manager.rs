//! Sequence-level cache lifecycle on top of [`BlockPool`].
//!
//! # Lifecycle
//!
//! 1. [`CacheManager::create_sequence`] reserves blocks for a prompt. Leading full blocks
//!    found in the prefix cache are shared, and their tokens count as already computed.
//! 2. The engine computes KV for positions `computed..len` and writes them through the
//!    block table ([`CacheManager::slot`]).
//! 3. [`CacheManager::mark_computed`] records progress. Only *full, computed* blocks are
//!    published to the prefix cache. The engine vouches that it wrote all of their KV: a skipped layer
//!    would publish whatever the block held before.
//! 4. [`CacheManager::append_tokens`] reserves slots for decoded tokens, copying a shared or
//!    cached partial tail block first (copy-on-write).
//! 5. [`CacheManager::fork`] and [`CacheManager::fork_at`] share blocks with a new sequence
//!    (parallel sampling, beam search, speculative tree branching).
//! 6. [`CacheManager::truncate`] and [`CacheManager::rollback`] rewind a sequence (speculative
//!    rejection, edit/retry).
//! 7. [`CacheManager::release`] drops references. Blocks that reach zero references keep
//!    their cached content until evicted per the active [`EvictionPolicy`].
//!
//! Every fallible operation checks capacity before mutating, so on `Err` nothing changed.
//!
//! # Performance
//!
//! * Sequences are stored in a generational slab (`SeqSlot`) instead of a `HashMap`, making
//!   every handle lookup a single array index with zero hashing.
//! * Sequence token lists are stored in `Arc<Vec<u32>>`, so `fork` shares them with zero copy
//!   and `append_tokens` mutates in place while unshared (`Arc::make_mut`).
//! * Prefix admission uses the pool's epoch-validated radix run cache to match full-block
//!   prefixes with a single exact slice comparison (`memcmp`).
//!
//! # Write safety
//!
//! A position may be written only while it is not yet computed. Uncomputed positions always
//! live in blocks owned by exactly one sequence (`ref_count == 1`) and not in the prefix
//! cache. [`CacheManager::check_invariants`] verifies this.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use crate::error::CacheError;
use crate::pool::{BlockId, BlockPool, EvictionPolicy, DEFAULT_PRIORITY, ROOT_CID};
use crate::stats::{CacheStats, Counters};

const SEQ_NIL: u32 = u32::MAX;

/// Generational sequence handle. Packs `(generation << 32) | slot_index`.
/// Stale handles from released sequences are rejected after slot reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SeqId(u64);

impl SeqId {
    #[inline]
    const fn pack(gen: u32, idx: u32) -> Self {
        SeqId(((gen as u64) << 32) | (idx as u64))
    }
    #[inline]
    const fn gen(self) -> u32 {
        (self.0 >> 32) as u32
    }
    #[inline]
    const fn idx(self) -> usize {
        (self.0 & 0xffff_ffff) as usize
    }
    /// Returns the opaque integer representation of this handle.
    pub const fn raw(self) -> u64 {
        self.0
    }
    pub(crate) const fn from_raw_internal(v: u64) -> Self {
        SeqId(v)
    }
}

impl fmt::Display for SeqId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "seq#{}", self.0)
    }
}

/// Handle to an active prefix pin created by [`CacheManager::pin_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PinId(u64);

impl PinId {
    /// Returns the opaque integer representation of this handle.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PinId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pin#{}", self.0)
    }
}

/// Static configuration of a cache manager.
///
/// A manager serves exactly one model and KV layout, so model compatibility is structural.
/// Anything else that changes KV content for the same token ids (LoRA adapter, multimodal
/// inputs, a different system-level salt) must go into the `namespace` passed to
/// [`CacheManager::create_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Token slots per block.
    pub block_size: u32,
    /// Number of physical blocks in the manager.
    pub num_blocks: u32,
    /// Whether full computed prompt blocks are indexed for reuse.
    pub enable_prefix_caching: bool,
}

/// A block copy the storage layer must perform (copy-on-write) before any other call to the manager: the
/// source block is no longer held for the sequence, so the next allocation may reuse it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockCopy {
    /// Source physical block.
    pub src: BlockId,
    /// Destination physical block.
    pub dst: BlockId,
    /// Number of leading token slots to copy.
    pub slots: u32,
}

/// Content of a cached block that allocation evicted, reported (when
/// `CacheManager::set_record_evictions` is on) so an offload tier can copy it out before the
/// block is overwritten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EvictedBlock {
    /// The block that held the content (its storage still holds it until the new owner writes).
    pub block: BlockId,
    /// Namespace used to index the evicted prefix.
    pub namespace: u64,
    /// Content id of the preceding block in the prefix chain.
    pub parent_cid: u64,
    /// Content id assigned to this block.
    pub cid: u64,
    /// Token ids recorded for exact prefix matching.
    pub tokens: Vec<u32>,
}

/// Snapshot of sequence metadata used by live swap-out.
#[derive(Debug, Clone)]
pub(crate) struct SequenceSnapshot {
    pub namespace: u64,
    pub tokens: Vec<u32>,
    pub blocks: Vec<BlockId>,
    pub computed: usize,
    pub published_cids: Vec<u64>,
    pub priority: u8,
}

/// Result of admitting a new sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    /// Handle for the admitted sequence.
    pub seq: SeqId,
    /// Leading prompt tokens whose KV is already present (prefix-cache hits).
    /// The engine needs to compute only positions `cached_tokens..prompt_len`. If the
    /// engine needs logits for the last prompt token, it must still run that token; doing
    /// so writes nothing into the shared block if the attention kernel skips cached slots.
    pub cached_tokens: usize,
}

const MAX_RECYCLED_BUFS: usize = 256;
const MAX_RECYCLED_CAP: usize = 65_536;

/// Copy-on-write vector avoiding `Arc` heap allocation for unshared sequences while making
/// `fork` zero-copy and zero-allocation across `tokens`, `blocks`, and `published_cids`.
#[derive(Debug, Clone)]
enum CowVec<T: Clone> {
    Owned(Vec<T>),
    Shared(Arc<Vec<T>>),
}

impl<T: Clone> CowVec<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            CowVec::Owned(v) => v.as_slice(),
            CowVec::Shared(a) => a.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    fn make_mut(&mut self) -> &mut Vec<T> {
        match self {
            CowVec::Owned(v) => v,
            CowVec::Shared(a) => {
                if let Some(owned) = Arc::get_mut(a) {
                    let v = std::mem::take(owned);
                    *self = CowVec::Owned(v);
                } else {
                    *self = CowVec::Owned((**a).clone());
                }
                match self {
                    CowVec::Owned(v) => v,
                    CowVec::Shared(_) => unreachable!(),
                }
            }
        }
    }

    #[inline]
    fn share(&mut self) -> Self {
        match self {
            CowVec::Owned(v) => {
                let taken = std::mem::take(v);
                let arc = Arc::new(taken);
                *self = CowVec::Shared(Arc::clone(&arc));
                CowVec::Shared(arc)
            }
            CowVec::Shared(a) => CowVec::Shared(Arc::clone(a)),
        }
    }

    #[inline]
    fn into_owned_if_unique(self) -> Option<Vec<T>> {
        match self {
            CowVec::Owned(v) => Some(v),
            CowVec::Shared(a) => Arc::try_unwrap(a).ok(),
        }
    }
}

#[derive(Debug, Clone)]
struct Sequence {
    namespace: u64,
    tokens: CowVec<u32>,
    blocks: CowVec<BlockId>,
    computed: usize,
    /// Leading blocks already published to (or matched in) the prefix cache.
    published_blocks: usize,
    /// Content ids of the published leading blocks (`len == published_blocks`).
    published_cids: CowVec<u64>,
    /// Content id of the last published block (chain parent for the next one).
    last_cid: u64,
    /// Retention priority (`0..=100`).
    priority: u8,
}

#[derive(Debug)]
enum SeqSlot {
    Occupied { gen: u32, seq: Sequence },
    Vacant { gen: u32, next_free: u32 },
}

/// Paged KV-cache manager: block tables, sharing, prefix caching, eviction policies,
/// pinning, truncation/rollback, and swap metadata.
///
/// Not internally synchronized; wrap it in [`crate::SharedCacheManager`] to share across threads.
#[derive(Debug)]
pub struct CacheManager {
    cfg: CacheConfig,
    pool: BlockPool,
    slots: Vec<SeqSlot>,
    free_seq_head: u32,
    live_seqs: usize,
    pins: HashMap<PinId, Vec<BlockId>>,
    next_pin: u64,
    peak_used: u32,
    counters: Counters,
    record_evictions: bool,
    evicted: Vec<EvictedBlock>,
    recycled_tokens: Vec<Vec<u32>>,
    recycled_blocks: Vec<Vec<BlockId>>,
    recycled_cids: Vec<Vec<u64>>,
}

impl CacheManager {
    /// Creates an empty manager with the given block size and capacity.
    pub fn new(cfg: CacheConfig) -> Self {
        CacheManager {
            cfg,
            pool: BlockPool::new(cfg.num_blocks, cfg.block_size),
            slots: Vec::new(),
            free_seq_head: SEQ_NIL,
            live_seqs: 0,
            pins: HashMap::new(),
            next_pin: 1,
            peak_used: 0,
            counters: Counters::default(),
            record_evictions: false,
            evicted: Vec::new(),
            recycled_tokens: Vec::new(),
            recycled_blocks: Vec::new(),
            recycled_cids: Vec::new(),
        }
    }

    /// Returns this manager's immutable configuration.
    #[inline]
    pub fn config(&self) -> CacheConfig {
        self.cfg
    }
    /// Returns read-only access to physical block metadata.
    #[inline]
    pub fn pool(&self) -> &BlockPool {
        &self.pool
    }
    /// Number of currently unreferenced blocks, including cached blocks.
    #[inline]
    pub fn num_free_blocks(&self) -> u32 {
        self.pool.num_free()
    }
    /// Returns accumulated operation counters.
    #[inline]
    pub fn counters(&self) -> &Counters {
        &self.counters
    }
    /// Number of live sequences.
    #[inline]
    pub fn num_sequences(&self) -> usize {
        self.live_seqs
    }
    /// Number of active prefix pins.
    #[inline]
    pub fn num_pins(&self) -> usize {
        self.pins.len()
    }
    /// Returns the active eviction policy.
    #[inline]
    pub fn eviction_policy(&self) -> EvictionPolicy {
        self.pool.eviction_policy()
    }
    /// Changes the pool's eviction policy.
    pub fn set_eviction_policy(&mut self, policy: EvictionPolicy) {
        self.pool.set_eviction_policy(policy);
    }

    /// Reclaims unreachable cached free blocks whose non-root parent was evicted.
    pub fn reclaim_orphans(&mut self) -> u32 {
        let n = self.pool.reclaim_orphans();
        self.counters.orphans_reclaimed += n as u64;
        n
    }

    #[inline]
    fn bs(&self) -> usize {
        self.cfg.block_size as usize
    }

    #[inline]
    fn seq(&self, id: SeqId) -> Result<&Sequence, CacheError> {
        match self.slots.get(id.idx()) {
            Some(SeqSlot::Occupied { gen, seq }) if *gen == id.gen() => Ok(seq),
            _ => Err(CacheError::UnknownSequence(id)),
        }
    }

    #[inline]
    fn seq_mut(&mut self, id: SeqId) -> Result<&mut Sequence, CacheError> {
        match self.slots.get_mut(id.idx()) {
            Some(SeqSlot::Occupied { gen, seq }) if *gen == id.gen() => Ok(seq),
            _ => Err(CacheError::UnknownSequence(id)),
        }
    }

    fn insert_seq(&mut self, seq: Sequence) -> SeqId {
        self.live_seqs += 1;
        if self.free_seq_head != SEQ_NIL {
            let idx = self.free_seq_head;
            let (gen, next) = match &self.slots[idx as usize] {
                SeqSlot::Vacant { gen, next_free } => (*gen, *next_free),
                SeqSlot::Occupied { .. } => unreachable!("free list points at occupied slot"),
            };
            self.free_seq_head = next;
            self.slots[idx as usize] = SeqSlot::Occupied { gen, seq };
            SeqId::pack(gen, idx)
        } else {
            let idx = self.slots.len() as u32;
            let gen = 1u32;
            self.slots.push(SeqSlot::Occupied { gen, seq });
            SeqId::pack(gen, idx)
        }
    }

    fn remove_seq(&mut self, id: SeqId) -> Result<Sequence, CacheError> {
        let idx = id.idx();
        let next_gen = match self.slots.get(idx) {
            Some(SeqSlot::Occupied { gen, .. }) if *gen == id.gen() => {
                let g = gen.wrapping_add(1);
                if g == 0 {
                    1
                } else {
                    g
                }
            }
            _ => return Err(CacheError::UnknownSequence(id)),
        };
        let prev_free = self.free_seq_head;
        let old = std::mem::replace(
            &mut self.slots[idx],
            SeqSlot::Vacant {
                gen: next_gen,
                next_free: prev_free,
            },
        );
        self.free_seq_head = idx as u32;
        self.live_seqs -= 1;
        match old {
            SeqSlot::Occupied { seq, .. } => Ok(seq),
            SeqSlot::Vacant { .. } => unreachable!("checked occupied"),
        }
    }

    #[inline]
    fn note_peak(&mut self) {
        self.peak_used = self.peak_used.max(self.pool.num_used());
    }

    #[inline]
    fn take_fresh(&mut self) -> BlockId {
        let fresh = self
            .pool
            .alloc_fresh()
            .expect("capacity checked before allocation");
        self.counters.blocks_allocated += 1;
        if fresh.evicted {
            self.counters.evictions += 1;
        }
        if let (true, Some((namespace, parent_cid, cid))) = (self.record_evictions, fresh.evicted_tag) {
            self.evicted.push(EvictedBlock {
                block: fresh.id,
                namespace,
                parent_cid,
                cid,
                tokens: self.pool.stale_tokens(fresh.id.index()).to_vec(),
            });
        }
        fresh.id
    }

    /// Records evicted content for [`Self::take_evictions`] (off by default).
    pub(crate) fn set_record_evictions(&mut self, on: bool) {
        self.record_evictions = on;
        if !on {
            self.evicted.clear();
        }
    }

    /// Evictions since the last call. The storage of each listed block still holds the evicted
    /// content until the block's new owner writes to it, so drain this **right after** the call
    /// that allocated and before any write or copy-on-write copy.
    pub(crate) fn take_evictions(&mut self) -> Vec<EvictedBlock> {
        std::mem::take(&mut self.evicted)
    }

    /// Content id of the last published block of `seq` (the parent for its next full block),
    /// and how many leading blocks are published.
    pub(crate) fn prefix_chain(&self, seq: SeqId) -> Result<(u64, usize), CacheError> {
        let s = self.seq(seq)?;
        Ok((s.last_cid, s.published_blocks))
    }

    /// Published content ids of `seq`.
    #[allow(dead_code)]
    pub(crate) fn published_cids(&self, seq: SeqId) -> Result<&[u64], CacheError> {
        Ok(self.seq(seq)?.published_cids.as_slice())
    }

    /// Namespace of `seq`.
    pub(crate) fn namespace(&self, seq: SeqId) -> Result<u64, CacheError> {
        Ok(self.seq(seq)?.namespace)
    }

    /// Retention priority of `seq`.
    pub fn sequence_priority(&self, seq: SeqId) -> Result<u8, CacheError> {
        Ok(self.seq(seq)?.priority)
    }

    /// Updates retention priority (`0..=100`, clamped) for `seq` and all blocks it holds.
    pub fn set_sequence_priority(&mut self, seq: SeqId, priority: u8) -> Result<(), CacheError> {
        let p = priority.min(100);
        let blocks: Vec<u32> = {
            let s = self.seq_mut(seq)?;
            s.priority = p;
            s.blocks.as_slice().iter().map(|b| b.index()).collect()
        };
        for idx in blocks {
            self.pool.set_block_priority(idx, p);
        }
        Ok(())
    }

    /// Snapshot of `seq` metadata for live swap-out.
    pub(crate) fn sequence_snapshot(&self, seq: SeqId) -> Result<SequenceSnapshot, CacheError> {
        let s = self.seq(seq)?;
        Ok(SequenceSnapshot {
            namespace: s.namespace,
            tokens: s.tokens.as_slice().to_vec(),
            blocks: s.blocks.as_slice().to_vec(),
            computed: s.computed,
            published_cids: s.published_cids.as_slice().to_vec(),
            priority: s.priority,
        })
    }

    /// Marks `swaps_out` counter.
    pub(crate) fn record_swap_out(&mut self) {
        self.counters.swaps_out += 1;
    }

    /// Marks speculative acceptance/rejection counters.
    pub(crate) fn record_speculative(&mut self, accepted: usize, rejected: usize) {
        self.counters.speculative_accepted += accepted as u64;
        self.counters.speculative_rejected += rejected as u64;
    }

    /// Re-admits a swapped-out sequence, relinking only leading primary blocks whose resident
    /// content id matches `published_cids` exactly (preserving strict bit-identity).
    /// Returns `(new_seq_id, blocks_to_import: Vec<(swap_slot, primary_block)>, relinked_count)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn admit_for_swap_in(
        &mut self,
        namespace: u64,
        tokens: Vec<u32>,
        computed: usize,
        published_cids: Vec<u64>,
        priority: u8,
    ) -> Result<(SeqId, Vec<(usize, BlockId)>, usize), CacheError> {
        let bs = self.bs();
        let total = tokens.len().div_ceil(bs);
        let mut matched: Vec<(u32, u64)> = Vec::new();
        if self.cfg.enable_prefix_caching {
            let mut parent_cid = ROOT_CID;
            for (b, &want_cid) in published_cids.iter().enumerate() {
                if (b + 1) * bs > tokens.len() {
                    break;
                }
                let chunk = &tokens[b * bs..(b + 1) * bs];
                match self.pool.lookup(namespace, parent_cid, chunk) {
                    Some((idx, got_cid)) if got_cid == want_cid => {
                        matched.push((idx, got_cid));
                        parent_cid = got_cid;
                    }
                    _ => break,
                }
            }
        }
        let revive = matched
            .iter()
            .filter(|&&(idx, _)| self.pool.ref_count(idx) == 0)
            .count();
        let fresh_needed = total - matched.len();
        let needed = (fresh_needed + revive) as u32;
        if needed > self.pool.num_free() {
            self.counters.allocation_failures += 1;
            return Err(CacheError::OutOfBlocks {
                needed,
                available: self.pool.num_free(),
            });
        }

        let mut blocks = Vec::with_capacity(total);
        let mut kept_cids = Vec::with_capacity(matched.len());
        let mut last_cid = ROOT_CID;
        for &(idx, cid) in &matched {
            if self.pool.incref(idx) {
                self.counters.prefix_revived_blocks += 1;
            }
            blocks.push(self.pool.id_of(idx));
            kept_cids.push(cid);
            last_cid = cid;
        }
        let relinked = matched.len();
        let mut imports = Vec::with_capacity(fresh_needed);
        for b in relinked..total {
            let id = self.take_fresh();
            let filled = (tokens.len() - b * bs).min(bs) as u32;
            self.pool.set_filled(id.index(), filled);
            self.pool.set_block_priority(id.index(), priority);
            blocks.push(id);
            imports.push((b, id));
        }

        // Caller will import KV bytes into `blocks[relinked..total]` before exposing the seq;
        // set computed to `relinked * bs` until `finish_swap_in` restores the full computed/cids.
        let id = self.insert_seq(Sequence {
            namespace,
            tokens: CowVec::Owned(tokens),
            blocks: CowVec::Owned(blocks),
            computed: relinked * bs,
            published_blocks: relinked,
            published_cids: CowVec::Owned(kept_cids),
            last_cid,
            priority: priority.min(100),
        });
        let _ = computed;
        self.counters.sequences_created += 1;
        self.counters.swaps_in += 1;
        self.note_peak();
        Ok((id, imports, relinked))
    }

    /// Finalizes a swap-in after all imported blocks have been written to storage.
    pub(crate) fn finish_swap_in(
        &mut self,
        seq: SeqId,
        computed: usize,
        published_cids: &[u64],
    ) -> Result<(), CacheError> {
        let bs = self.bs();
        let enable_prefix = self.cfg.enable_prefix_caching;
        let idx_slot = self.seq_slot_idx(seq)?;
        let pool = &mut self.pool;
        let counters = &mut self.counters;
        let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let start = s.published_blocks;
        if enable_prefix && start < published_cids.len() {
            let tokens = s.tokens.as_slice();
            let blocks = s.blocks.as_slice();
            let cids = s.published_cids.make_mut();
            let ns = s.namespace;
            for (i, &cid) in published_cids[start..].iter().enumerate() {
                let b = start + i;
                if (b + 1) * bs > tokens.len() || (b + 1) * bs > computed {
                    break;
                }
                let idx = blocks[b].index();
                let toks = &tokens[b * bs..(b + 1) * bs];
                let got = pool.register_with_cid(idx, ns, s.last_cid, toks, cid);
                if pool.is_cached(idx) {
                    counters.blocks_registered += 1;
                }
                s.last_cid = got;
                cids.push(got);
                s.published_blocks += 1;
            }
            if s.published_blocks >= 2 {
                pool.record_prefix_run_from_block_ids(
                    ns,
                    &blocks[..s.published_blocks],
                    cids,
                    &tokens[..s.published_blocks * bs],
                );
            }
        }
        s.computed = computed.min(s.tokens.len());
        Ok(())
    }

    #[inline]
    fn seq_slot_idx(&self, id: SeqId) -> Result<usize, CacheError> {
        match self.slots.get(id.idx()) {
            Some(SeqSlot::Occupied { gen, .. }) if *gen == id.gen() => Ok(id.idx()),
            _ => Err(CacheError::UnknownSequence(id)),
        }
    }

    /// Marks the next `cids.len()` full blocks of `seq` as computed and publishes them with the
    /// given content ids. For restoring blocks whose K/V the caller has just written from an
    /// offload tier entry with that cid, whose parent is the sequence's current chain end.
    ///
    /// Requires `computed == published_blocks * block_size` (nothing computed past the chain)
    /// and the blocks to be full prompt blocks. On `Err` nothing changed.
    pub(crate) fn publish_restored(&mut self, seq: SeqId, cids: &[u64]) -> Result<(), CacheError> {
        let bs = self.bs();
        let enable_prefix = self.cfg.enable_prefix_caching;
        let idx_slot = self.seq_slot_idx(seq)?;
        let s = match &self.slots[idx_slot] {
            SeqSlot::Occupied { seq: s, .. } => s,
            _ => unreachable!("validated"),
        };
        let first = s.published_blocks;
        let end = (first + cids.len()) * bs;
        if !enable_prefix || s.computed != first * bs || end > s.tokens.len() {
            return Err(CacheError::InvalidComputed {
                seq,
                requested: end,
                computed: s.computed,
                len: s.tokens.len(),
            });
        }
        let pool = &mut self.pool;
        let counters = &mut self.counters;
        let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let tokens = s.tokens.as_slice();
        let blocks = s.blocks.as_slice();
        let pub_cids = s.published_cids.make_mut();
        for (i, &cid) in cids.iter().enumerate() {
            let b = first + i;
            let idx = blocks[b].index();
            debug_assert_eq!(pool.ref_count(idx), 1, "restore target must be exclusive");
            let toks = &tokens[b * bs..(b + 1) * bs];
            let got = pool.register_with_cid(idx, s.namespace, s.last_cid, toks, cid);
            if pool.is_cached(idx) {
                counters.blocks_registered += 1;
            }
            s.last_cid = got;
            pub_cids.push(got);
            s.published_blocks += 1;
        }
        s.computed = end;
        if s.published_blocks >= 2 {
            pool.record_prefix_run_from_block_ids(
                s.namespace,
                &blocks[..s.published_blocks],
                pub_cids,
                &tokens[..s.published_blocks * bs],
            );
        }
        Ok(())
    }

    /// Issues a fresh content id from the pool (used when restoring blocks from disk).
    #[inline]
    pub(crate) fn issue_cid(&mut self) -> u64 {
        self.pool.issue_cid()
    }

    /// After admission: finds a cached block whose leading tokens match the next uncomputed
    /// block of `seq`, returning a [`BlockCopy`] into `seq`'s own block (`slots` in `1..bs`).
    /// Call [`Self::adopt_start`] immediately after executing the copy.
    pub(crate) fn start_of_next_block(&mut self, seq: SeqId) -> Result<Option<BlockCopy>, CacheError> {
        let bs = self.bs();
        let idx_slot = self.seq_slot_idx(seq)?;
        let SeqSlot::Occupied { seq: s, .. } = &self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let at = s.published_blocks * bs;
        if !self.cfg.enable_prefix_caching || s.computed != at || at >= s.tokens.len() {
            return Ok(None);
        }
        let tokens = s.tokens.as_slice();
        let next = &tokens[at..tokens.len().min(at + bs)];
        let ns = s.namespace;
        let last_cid = s.last_cid;
        let dst = s.blocks.as_slice()[s.published_blocks];
        debug_assert_eq!(
            self.pool.ref_count(dst.index()),
            1,
            "a newly admitted block has one owner"
        );
        let found = self.pool.longest_start(ns, last_cid, next);
        Ok(found.map(|(src, n)| BlockCopy {
            src,
            dst,
            slots: n as u32,
        }))
    }

    /// Marks the `slots` copied by [`Self::start_of_next_block`] as computed and records the
    /// `partial_hit_tokens` counter.
    pub(crate) fn adopt_start(&mut self, seq: SeqId, slots: u32) -> Result<(), CacheError> {
        let computed = self.seq(seq)?.computed + slots as usize;
        self.mark_computed(seq, computed)?;
        self.counters.partial_hit_tokens += slots as u64;
        Ok(())
    }

    /// Number of blocks a prompt of `prompt` tokens would take from the free queue right now,
    /// accounting for prefix hits. Read-only; useful for admission control.
    pub fn blocks_needed(&self, namespace: u64, prompt: &[u32]) -> u32 {
        let (hits, _) = if self.cfg.enable_prefix_caching {
            self.pool.match_prefix_readonly(namespace, prompt)
        } else {
            (Vec::new(), ROOT_CID)
        };
        let total = prompt.len().div_ceil(self.bs());
        let revive = hits.iter().filter(|&&i| self.pool.ref_count(i) == 0).count();
        (total - hits.len() + revive) as u32
    }

    /// Prompt tokens that would be served from the prefix cache right now. Read-only.
    pub fn cached_prefix_len(&self, namespace: u64, prompt: &[u32]) -> usize {
        if !self.cfg.enable_prefix_caching {
            return 0;
        }
        self.pool.match_prefix_readonly(namespace, prompt).0.len() * self.bs()
    }

    /// Pins the currently cached full-block prefix matching `prompt` so it cannot be evicted
    /// until [`Self::unpin_prefix`] is called. Returns `(PinId, pinned_tokens)`.
    pub fn pin_prefix(&mut self, namespace: u64, prompt: &[u32]) -> Result<(PinId, usize), CacheError> {
        let bs = self.bs();
        let mut pinned = Vec::new();
        let mut cids = Vec::new();
        let revive = if self.cfg.enable_prefix_caching {
            let (_, _, r, _) = self
                .pool
                .match_prefix_into(namespace, prompt, &mut pinned, &mut cids);
            r
        } else {
            0
        };
        if revive as u32 > self.pool.num_free() {
            self.counters.allocation_failures += 1;
            return Err(CacheError::OutOfBlocks {
                needed: revive as u32,
                available: self.pool.num_free(),
            });
        }
        for &b in &pinned {
            if self.pool.incref(b.index()) {
                self.counters.prefix_revived_blocks += 1;
            }
        }
        let tokens = pinned.len() * bs;
        let id = PinId(self.next_pin);
        self.next_pin += 1;
        self.pins.insert(id, pinned);
        self.counters.pins += 1;
        self.note_peak();
        Ok((id, tokens))
    }

    /// Releases a pin created by [`Self::pin_prefix`].
    pub fn unpin_prefix(&mut self, pin: PinId) -> Result<(), CacheError> {
        let blocks = self.pins.remove(&pin).ok_or(CacheError::UnknownPin(pin))?;
        for &b in blocks.iter().rev() {
            self.pool.decref(b);
        }
        Ok(())
    }

    /// Admits a sequence with default retention priority, sharing cached prefix blocks.
    pub fn create_sequence(&mut self, namespace: u64, prompt: &[u32]) -> Result<Admission, CacheError> {
        self.create_sequence_with_priority(namespace, prompt, DEFAULT_PRIORITY)
    }

    /// Admits a sequence with retention `priority` (`0..=100`, clamped), sharing cached prefix blocks.
    pub fn create_sequence_with_priority(
        &mut self,
        namespace: u64,
        prompt: &[u32],
        priority: u8,
    ) -> Result<Admission, CacheError> {
        let bs = self.bs();
        let total = prompt.len().div_ceil(bs);
        let mut blocks = self
            .recycled_blocks
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(total));
        if blocks.capacity() < total {
            blocks.reserve(total);
        }
        let mut cids_buf = self.recycled_cids.pop().unwrap_or_default();
        let (hit_len, last_cid, revive, shared_cids) = if self.cfg.enable_prefix_caching {
            self.pool
                .match_prefix_into(namespace, prompt, &mut blocks, &mut cids_buf)
        } else {
            (0, ROOT_CID, 0, None)
        };
        let needed = (total - hit_len + revive) as u32;
        if needed > self.pool.num_free() {
            blocks.clear();
            cids_buf.clear();
            if self.recycled_blocks.len() < MAX_RECYCLED_BUFS && blocks.capacity() <= MAX_RECYCLED_CAP {
                self.recycled_blocks.push(blocks);
            }
            if self.recycled_cids.len() < MAX_RECYCLED_BUFS && cids_buf.capacity() <= MAX_RECYCLED_CAP {
                self.recycled_cids.push(cids_buf);
            }
            self.counters.allocation_failures += 1;
            return Err(CacheError::OutOfBlocks {
                needed,
                available: self.pool.num_free(),
            });
        }

        // Pin hits first so allocating fresh blocks cannot evict them (hot SoA only!).
        let priority = priority.min(100);
        if hit_len > 0 {
            let revived = self.pool.incref_slice(&blocks[..hit_len]);
            self.counters.prefix_revived_blocks += revived;
        }
        let fresh_count = total - hit_len;
        if fresh_count > 0 {
            if priority == DEFAULT_PRIORITY
                && !self.record_evictions
                && self
                    .pool
                    .alloc_clean_batch(fresh_count, prompt.len(), hit_len, &mut blocks)
            {
                self.counters.blocks_allocated += fresh_count as u64;
            } else {
                blocks.reserve(fresh_count);
                for b in hit_len..total {
                    let id = self.take_fresh();
                    let filled = (prompt.len() - b * bs).min(bs) as u32;
                    self.pool.set_filled(id.index(), filled);
                    if priority != DEFAULT_PRIORITY {
                        self.pool.set_block_priority(id.index(), priority);
                    }
                    blocks.push(id);
                }
            }
        }

        let cached_tokens = hit_len * bs;
        let c = &mut self.counters;
        c.sequences_created += 1;
        c.prompt_tokens += prompt.len() as u64;
        if self.cfg.enable_prefix_caching {
            c.prefix_query_blocks += (prompt.len() / bs) as u64;
            c.prefix_hit_blocks += hit_len as u64;
            c.prefix_hit_tokens += cached_tokens as u64;
        }

        let published_cids = if let Some(arc) = shared_cids {
            if self.recycled_cids.len() < MAX_RECYCLED_BUFS && cids_buf.capacity() <= MAX_RECYCLED_CAP {
                self.recycled_cids.push(cids_buf);
            }
            CowVec::Shared(arc)
        } else {
            CowVec::Owned(cids_buf)
        };

        let mut tokens = self.recycled_tokens.pop().unwrap_or_default();
        tokens.extend_from_slice(prompt);

        let id = self.insert_seq(Sequence {
            namespace,
            tokens: CowVec::Owned(tokens),
            blocks: CowVec::Owned(blocks),
            computed: cached_tokens,
            published_blocks: hit_len,
            published_cids,
            last_cid,
            priority,
        });
        self.note_peak();
        Ok(Admission {
            seq: id,
            cached_tokens,
        })
    }

    /// Reserves slots for `tokens` at the end of the sequence. Returns the block copies the storage must
    /// perform before any other call to this manager (non-empty only when a fork shares the partial tail
    /// block or the tail block is cached after a truncation; see [`BlockCopy`]).
    pub fn append_tokens(&mut self, seq: SeqId, tokens: &[u32]) -> Result<Vec<BlockCopy>, CacheError> {
        let bs = self.bs();
        let idx_slot = self.seq_slot_idx(seq)?;
        // Ultra-fast decode hot path: 1 token appending into an exclusive, uncached partial tail block.
        if tokens.len() == 1 {
            let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                unreachable!("validated");
            };
            let len = s.tokens.len();
            let rem = len % bs;
            if rem != 0 {
                if let Some(&last) = s.blocks.as_slice().last() {
                    let tail_idx = last.index();
                    if self.pool.ref_count(tail_idx) == 1 && !self.pool.is_cached(tail_idx) {
                        s.tokens.make_mut().push(tokens[0]);
                        self.pool.set_filled(tail_idx, (rem + 1) as u32);
                        return Ok(Vec::new());
                    }
                }
            }
        }
        let (len, tail_partial_immutable, new_blocks, priority) = {
            let SeqSlot::Occupied { seq: s, .. } = &self.slots[idx_slot] else {
                unreachable!("validated");
            };
            let len = s.tokens.len();
            let tail_immutable = len % bs != 0
                && s.blocks.as_slice().last().is_some_and(|b| {
                    let i = b.index();
                    self.pool.ref_count(i) > 1 || self.pool.is_cached(i)
                })
                && !tokens.is_empty();
            let new_blocks = (len + tokens.len()).div_ceil(bs) - s.blocks.len();
            (len, tail_immutable, new_blocks, s.priority)
        };
        let needed = (new_blocks + usize::from(tail_partial_immutable)) as u32;
        if needed > self.pool.num_free() {
            self.counters.allocation_failures += 1;
            return Err(CacheError::OutOfBlocks {
                needed,
                available: self.pool.num_free(),
            });
        }

        let mut copies = Vec::new();
        if tail_partial_immutable {
            let dst = self.take_fresh();
            let s = self.seq_mut(seq).expect("checked");
            let blocks = s.blocks.make_mut();
            let src = *blocks.last().expect("partial tail exists");
            let slots = (len % bs) as u32;
            *blocks.last_mut().expect("partial tail exists") = dst;
            self.pool.set_filled(dst.index(), slots);
            if priority != DEFAULT_PRIORITY {
                self.pool.set_block_priority(dst.index(), priority);
            }
            self.pool.decref(src);
            self.counters.cow_copies += 1;
            copies.push(BlockCopy { src, dst, slots });
        }
        if new_blocks > 0 {
            let idx_slot = self.seq_slot_idx(seq).expect("checked");
            if priority == DEFAULT_PRIORITY && !self.record_evictions {
                let start_block = match &self.slots[idx_slot] {
                    SeqSlot::Occupied { seq: s, .. } => s.blocks.len(),
                    SeqSlot::Vacant { .. } => unreachable!(),
                };
                let pool = &mut self.pool;
                let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                    unreachable!();
                };
                let blocks = s.blocks.make_mut();
                if pool.alloc_clean_batch(new_blocks, len + tokens.len(), start_block, blocks) {
                    self.counters.blocks_allocated += new_blocks as u64;
                } else {
                    let mut fresh = Vec::with_capacity(new_blocks);
                    for _ in 0..new_blocks {
                        let id = self.take_fresh();
                        fresh.push(id);
                    }
                    self.seq_mut(seq)
                        .expect("checked")
                        .blocks
                        .make_mut()
                        .extend(fresh);
                }
            } else {
                let mut fresh = Vec::with_capacity(new_blocks);
                for _ in 0..new_blocks {
                    let id = self.take_fresh();
                    if priority != DEFAULT_PRIORITY {
                        self.pool.set_block_priority(id.index(), priority);
                    }
                    fresh.push(id);
                }
                self.seq_mut(seq)
                    .expect("checked")
                    .blocks
                    .make_mut()
                    .extend(fresh);
            }
        }
        let idx_slot = self.seq_slot_idx(seq).expect("checked");
        let (first, new_len, num_blocks) = {
            let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                unreachable!("validated");
            };
            s.tokens.make_mut().extend_from_slice(tokens);
            (len / bs, s.tokens.len(), s.blocks.len())
        };
        // Zero-allocation fill-level update across touched blocks.
        let SeqSlot::Occupied { seq: s, .. } = &self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let bs_slice = s.blocks.as_slice();
        for (b, &bid) in bs_slice.iter().enumerate().take(num_blocks).skip(first) {
            let idx = bid.index();
            let filled = (new_len - b * bs).min(bs) as u32;
            if self.pool.ref_count(idx) == 1 && !self.pool.is_cached(idx) {
                self.pool.set_filled(idx, filled);
            }
        }
        self.note_peak();
        Ok(copies)
    }

    /// Truncates `seq` to `new_len` tokens, releasing trailing blocks tail-first.
    ///
    /// If `new_len` lands inside a previously cached full block, that block stays immutable
    /// and a future `append_tokens` triggers copy-on-write automatically.
    pub fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), CacheError> {
        let bs = self.bs();
        let len = self.seq(seq)?.tokens.len();
        if new_len > len {
            return Err(CacheError::InvalidTruncate {
                seq,
                requested: new_len,
                len,
            });
        }
        if new_len == len {
            return Ok(());
        }
        let keep_blocks = new_len.div_ceil(bs);
        let idx_slot = self.seq_slot_idx(seq).expect("checked");
        {
            let pool = &mut self.pool;
            let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                unreachable!("validated");
            };
            let blocks = s.blocks.make_mut();
            pool.decref_slice_rev(&blocks[keep_blocks..]);
            blocks.truncate(keep_blocks);
            s.tokens.make_mut().truncate(new_len);
            s.computed = s.computed.min(new_len);
            s.published_blocks = s.published_blocks.min(s.computed / bs);
            let pub_cids = s.published_cids.make_mut();
            pub_cids.truncate(s.published_blocks);
            s.last_cid = pub_cids.last().copied().unwrap_or(ROOT_CID);
            if keep_blocks > 0 {
                let tail = blocks[keep_blocks - 1].index();
                if pool.ref_count(tail) == 1 && !pool.is_cached(tail) {
                    let want = (new_len - (keep_blocks - 1) * bs).min(bs) as u32;
                    pool.set_filled(tail, want);
                }
            }
        }
        self.counters.truncations += 1;
        Ok(())
    }

    /// Rewinds `seq` by `drop_tokens` tokens, returning the new sequence length.
    pub fn rollback(&mut self, seq: SeqId, drop_tokens: usize) -> Result<usize, CacheError> {
        let len = self.seq(seq)?.tokens.len();
        let new_len = len.checked_sub(drop_tokens).ok_or(CacheError::InvalidTruncate {
            seq,
            requested: 0,
            len,
        })?;
        self.truncate(seq, new_len)?;
        Ok(new_len)
    }

    /// Records that KV for positions `0..computed` is written, and publishes newly completed
    /// full blocks to the prefix cache. Zero-allocation on the hot path.
    pub fn mark_computed(&mut self, seq: SeqId, computed: usize) -> Result<(), CacheError> {
        let bs = self.bs();
        let idx_slot = self.seq_slot_idx(seq)?;
        let enable_prefix = self.cfg.enable_prefix_caching;
        let pool = &mut self.pool;
        let counters = &mut self.counters;
        let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
            unreachable!("validated");
        };
        if computed < s.computed || computed > s.tokens.len() {
            return Err(CacheError::InvalidComputed {
                seq,
                requested: computed,
                computed: s.computed,
                len: s.tokens.len(),
            });
        }
        s.computed = computed;
        let full = computed / bs;
        if !enable_prefix || full <= s.published_blocks {
            return Ok(());
        }
        let pub_before = s.published_blocks;
        let ns = s.namespace;
        let tokens = s.tokens.as_slice();
        let blocks = s.blocks.as_slice();
        let pub_cids = s.published_cids.make_mut();
        let mut last_cid = s.last_cid;
        let mut reg_delta = 0u64;
        for (b, &bid) in blocks.iter().enumerate().take(full).skip(pub_before) {
            let idx = bid.index();
            let toks = &tokens[b * bs..(b + 1) * bs];
            let was_cached = pool.is_cached(idx);
            let parent_hint = (b > 0).then(|| blocks[b - 1].index());
            last_cid = pool.register_with_parent_hint(idx, ns, last_cid, parent_hint, toks);
            if !was_cached && pool.is_cached(idx) {
                reg_delta += 1;
            }
            pub_cids.push(last_cid);
        }
        counters.blocks_registered += reg_delta;
        s.last_cid = last_cid;
        s.published_blocks = full;
        // Record a fast `memcmp` PrefixRun on multi-block prefill publications (`full - pub_before >= 2`).
        // Single-block decode boundaries stay O(1) with zero PrefixRun reallocations and never overwrite
        // hot shared system-prompt runs with unique decode tails.
        if full >= 2 && full - pub_before >= 2 {
            pool.record_prefix_run_from_block_ids(ns, &blocks[..full], pub_cids, &tokens[..full * bs]);
        }
        Ok(())
    }

    /// Creates a new sequence sharing all of `parent`'s blocks. The parent must be fully computed.
    /// Zero-copy & zero-allocation: shares the parent's `CowVec` buffers until either sequence mutates.
    pub fn fork(&mut self, parent: SeqId) -> Result<SeqId, CacheError> {
        let idx_slot = self.seq_slot_idx(parent)?;
        let child = {
            let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                unreachable!("validated");
            };
            if s.computed != s.tokens.len() {
                return Err(CacheError::NotFullyComputed {
                    seq: parent,
                    computed: s.computed,
                    len: s.tokens.len(),
                });
            }
            Sequence {
                namespace: s.namespace,
                tokens: s.tokens.share(),
                blocks: s.blocks.share(),
                computed: s.computed,
                published_blocks: s.published_blocks,
                published_cids: s.published_cids.share(),
                last_cid: s.last_cid,
                priority: s.priority,
            }
        };
        let _ = self.pool.incref_slice(child.blocks.as_slice());
        let id = self.insert_seq(child);
        self.counters.forks += 1;
        Ok(id)
    }

    /// Creates a new sequence sharing the first `prefix_len` tokens of `parent`.
    /// Requires `prefix_len <= parent.computed`. Zero block copies!
    pub fn fork_at(&mut self, parent: SeqId, prefix_len: usize) -> Result<SeqId, CacheError> {
        let bs = self.bs();
        let idx_slot = self.seq_slot_idx(parent)?;
        let child = {
            let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
                unreachable!("validated");
            };
            if prefix_len > s.computed {
                return Err(CacheError::NotFullyComputed {
                    seq: parent,
                    computed: s.computed,
                    len: prefix_len,
                });
            }
            let keep_blocks = prefix_len.div_ceil(bs);
            let child_pub = (prefix_len / bs).min(s.published_blocks);
            let child_cids = if child_pub == s.published_blocks {
                s.published_cids.share()
            } else {
                CowVec::Owned(s.published_cids.as_slice()[..child_pub].to_vec())
            };
            let last_cid = child_cids.as_slice().last().copied().unwrap_or(ROOT_CID);
            let tokens = if prefix_len == s.tokens.len() {
                s.tokens.share()
            } else {
                CowVec::Owned(s.tokens.as_slice()[..prefix_len].to_vec())
            };
            let blocks = if keep_blocks == s.blocks.len() {
                s.blocks.share()
            } else {
                CowVec::Owned(s.blocks.as_slice()[..keep_blocks].to_vec())
            };
            Sequence {
                namespace: s.namespace,
                tokens,
                blocks,
                computed: prefix_len,
                published_blocks: child_pub,
                published_cids: child_cids,
                last_cid,
                priority: s.priority,
            }
        };
        let _ = self.pool.incref_slice(child.blocks.as_slice());
        let id = self.insert_seq(child);
        self.counters.forks += 1;
        Ok(id)
    }

    /// StreamingLLM / sliding-window compaction: retains `0..sink_blocks` and the trailing
    /// `window_blocks` blocks, releasing all full middle blocks in O(blocks) with zero copies.
    ///
    /// Requires the sequence to be fully computed. Returns the number of dropped middle blocks.
    pub fn compact_sliding_window(
        &mut self,
        seq: SeqId,
        sink_blocks: usize,
        window_blocks: usize,
    ) -> Result<usize, CacheError> {
        let bs = self.bs();
        let (old_blocks, old_len, old_computed) = {
            let s = self.seq(seq)?;
            (s.blocks.len(), s.tokens.len(), s.computed)
        };
        if old_computed != old_len {
            return Err(CacheError::NotFullyComputed {
                seq,
                computed: old_computed,
                len: old_len,
            });
        }
        let keep = sink_blocks.saturating_add(window_blocks);
        if old_blocks <= keep {
            return Ok(0);
        }
        let drop_start = sink_blocks;
        let drop_end = old_blocks - window_blocks;
        let dropped_blocks = drop_end - drop_start;
        let drop_tok_start = drop_start * bs;
        let drop_tok_end = drop_end * bs;
        let idx_slot = self.seq_slot_idx(seq).expect("checked");
        let pool = &mut self.pool;
        let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let blocks = s.blocks.make_mut();
        pool.decref_slice_rev(&blocks[drop_start..drop_end]);
        blocks.drain(drop_start..drop_end);
        let tokens = s.tokens.make_mut();
        tokens.drain(drop_tok_start..drop_tok_end);
        s.computed = tokens.len();
        s.published_blocks = s.published_blocks.min(sink_blocks);
        let pub_cids = s.published_cids.make_mut();
        pub_cids.truncate(s.published_blocks);
        s.last_cid = pub_cids.last().copied().unwrap_or(ROOT_CID);
        Ok(dropped_blocks)
    }

    /// H2O (NeurIPS 2023) / SnapKV (NeurIPS 2024) attention-score-guided heavy-hitter compaction:
    /// retains `0..sink_blocks`, the top `heavy_blocks` highest-importance middle blocks (in exact
    /// original causal order), and the trailing `window_blocks` recent blocks, releasing all
    /// low-importance middle blocks with zero KV copies.
    ///
    /// `block_scores` must contain at least `block_table(seq).len()` importance scores (e.g., from
    /// [`crate::PagedKvCache::score_blocks`]). Requires `seq` to be fully computed.
    pub fn compact_heavy_hitter(
        &mut self,
        seq: SeqId,
        sink_blocks: usize,
        heavy_blocks: usize,
        window_blocks: usize,
        block_scores: &[f32],
    ) -> Result<usize, CacheError> {
        let bs = self.bs();
        let (old_blocks, old_len, old_computed) = {
            let s = self.seq(seq)?;
            (s.blocks.len(), s.tokens.len(), s.computed)
        };
        if old_computed != old_len {
            return Err(CacheError::NotFullyComputed {
                seq,
                computed: old_computed,
                len: old_len,
            });
        }
        if block_scores.len() < old_blocks {
            return Err(CacheError::Storage(crate::storage::StorageError::ShapeMismatch {
                what: "block_scores (must cover every block of seq)",
                expected: old_blocks,
                got: block_scores.len(),
            }));
        }
        let budget = sink_blocks
            .saturating_add(heavy_blocks)
            .saturating_add(window_blocks);
        if old_blocks <= budget {
            return Ok(0);
        }
        let mid_lo = sink_blocks.min(old_blocks);
        let mid_hi = old_blocks.saturating_sub(window_blocks).max(mid_lo);
        let mut keep = vec![false; old_blocks];
        for k in keep.iter_mut().take(mid_lo) {
            *k = true;
        }
        for k in keep.iter_mut().skip(mid_hi) {
            *k = true;
        }
        if heavy_blocks > 0 && mid_hi > mid_lo {
            let mut candidates: Vec<(usize, f32)> = (mid_lo..mid_hi)
                .map(|b| {
                    let s = block_scores[b];
                    (b, if s.is_finite() { s } else { f32::NEG_INFINITY })
                })
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(b, _) in candidates.iter().take(heavy_blocks) {
                keep[b] = true;
            }
        }

        let idx_slot = self.seq_slot_idx(seq).expect("checked");
        let pool = &mut self.pool;
        let SeqSlot::Occupied { seq: s, .. } = &mut self.slots[idx_slot] else {
            unreachable!("validated");
        };
        let blocks = s.blocks.make_mut();
        let tokens = s.tokens.make_mut();
        // Release dropped blocks tail-first.
        let mut dropped = 0usize;
        for b in (0..old_blocks).rev() {
            if !keep[b] {
                pool.decref(blocks[b]);
                dropped += 1;
            }
        }
        // Compact blocks and token slices in causal order.
        let mut new_blocks = Vec::with_capacity(old_blocks - dropped);
        let mut new_tokens = Vec::with_capacity(old_len - dropped * bs);
        for (b, &bid) in blocks.iter().enumerate() {
            if keep[b] {
                new_blocks.push(bid);
                let lo = b * bs;
                let hi = (lo + bs).min(old_len);
                new_tokens.extend_from_slice(&tokens[lo..hi]);
            }
        }
        *blocks = new_blocks;
        *tokens = new_tokens;
        s.computed = tokens.len();
        s.published_blocks = s.published_blocks.min(mid_lo);
        let pub_cids = s.published_cids.make_mut();
        pub_cids.truncate(s.published_blocks);
        s.last_cid = pub_cids.last().copied().unwrap_or(ROOT_CID);
        Ok(dropped)
    }

    /// Releases the sequence. Blocks are released tail-first so that, among blocks of the
    /// same request, the deepest (least reusable) ones are evicted first.
    pub fn release(&mut self, seq: SeqId) -> Result<(), CacheError> {
        let s = self.remove_seq(seq)?;
        self.pool.decref_slice_rev(s.blocks.as_slice());
        if let Some(mut v) = s.blocks.into_owned_if_unique() {
            if self.recycled_blocks.len() < MAX_RECYCLED_BUFS && v.capacity() <= MAX_RECYCLED_CAP {
                v.clear();
                self.recycled_blocks.push(v);
            }
        }
        if let Some(mut v) = s.tokens.into_owned_if_unique() {
            if self.recycled_tokens.len() < MAX_RECYCLED_BUFS && v.capacity() <= MAX_RECYCLED_CAP {
                v.clear();
                self.recycled_tokens.push(v);
            }
        }
        if let Some(mut v) = s.published_cids.into_owned_if_unique() {
            if self.recycled_cids.len() < MAX_RECYCLED_BUFS && v.capacity() <= MAX_RECYCLED_CAP {
                v.clear();
                self.recycled_cids.push(v);
            }
        }
        self.counters.sequences_released += 1;
        Ok(())
    }

    /// Returns the physical blocks mapping sequence token ranges to storage.
    #[inline]
    pub fn block_table(&self, seq: SeqId) -> Result<&[BlockId], CacheError> {
        Ok(self.seq(seq)?.blocks.as_slice())
    }
    /// Returns the sequence length in tokens.
    #[inline]
    pub fn len(&self, seq: SeqId) -> Result<usize, CacheError> {
        Ok(self.seq(seq)?.tokens.len())
    }
    /// Returns the leading token count whose K/V has been computed.
    #[inline]
    pub fn computed(&self, seq: SeqId) -> Result<usize, CacheError> {
        Ok(self.seq(seq)?.computed)
    }
    /// Returns the sequence's token ids in position order.
    #[inline]
    pub fn tokens(&self, seq: SeqId) -> Result<&[u32], CacheError> {
        Ok(self.seq(seq)?.tokens.as_slice())
    }

    /// Physical location `(block, slot)` of position `pos`.
    #[inline]
    pub fn slot(&self, seq: SeqId, pos: usize) -> Result<(BlockId, u32), CacheError> {
        let s = self.seq(seq)?;
        if pos >= s.tokens.len() {
            return Err(CacheError::PositionOutOfRange {
                seq,
                pos,
                len: s.tokens.len(),
            });
        }
        let bs = self.bs();
        Ok((s.blocks.as_slice()[pos / bs], (pos % bs) as u32))
    }

    /// Like [`Self::slot`], but only for positions that may be written (not yet computed).
    #[inline]
    pub fn writable_slot(&self, seq: SeqId, pos: usize) -> Result<(BlockId, u32), CacheError> {
        let s = self.seq(seq)?;
        if pos >= s.tokens.len() {
            return Err(CacheError::PositionOutOfRange {
                seq,
                pos,
                len: s.tokens.len(),
            });
        }
        if pos < s.computed {
            return Err(CacheError::ReadOnlyPosition { seq, pos });
        }
        let bs = self.bs();
        let b = s.blocks.as_slice()[pos / bs];
        debug_assert_eq!(self.pool.ref_count(b.index()), 1);
        Ok((b, (pos % bs) as u32))
    }

    /// [`Self::writable_slot`] with the "not shared" invariant checked in release builds too:
    /// a block referenced by more than one sequence is rejected as read-only (callers that write
    /// many sequences at once, e.g. the batched device write, cannot rely on a debug assertion).
    pub fn exclusive_writable_slot(&self, seq: SeqId, pos: usize) -> Result<(BlockId, u32), CacheError> {
        let (b, off) = self.writable_slot(seq, pos)?;
        if self.pool.ref_count(b.index()) != 1 || self.pool.is_cached(b.index()) {
            return Err(CacheError::ReadOnlyPosition { seq, pos });
        }
        Ok((b, off))
    }

    /// Drops cached content from free blocks (e.g. after a model weight change).
    pub fn clear_prefix_cache(&mut self) -> u32 {
        self.pool.clear_cached_free()
    }

    /// Builds a point-in-time cache statistics snapshot.
    pub fn stats(&self) -> CacheStats {
        let mut logical_tokens = 0u64;
        let mut logical_blocks = 0u64;
        for slot in &self.slots {
            if let SeqSlot::Occupied { seq, .. } = slot {
                logical_tokens += seq.tokens.len() as u64;
                logical_blocks += seq.blocks.len() as u64;
            }
        }
        let physical_tokens = (0..self.pool.num_blocks())
            .filter(|&i| self.pool.ref_count(i) > 0)
            .map(|i| self.pool.filled(i) as u64)
            .sum();
        CacheStats {
            block_size: self.cfg.block_size,
            total_blocks: self.pool.num_blocks(),
            used_blocks: self.pool.num_used(),
            free_blocks: self.pool.num_free(),
            cached_free_blocks: self.pool.num_cached_free(),
            registered_blocks: self.pool.num_registered(),
            peak_used_blocks: self.peak_used,
            live_sequences: self.live_seqs,
            logical_tokens,
            logical_blocks,
            physical_tokens,
            counters: self.counters.clone(),
        }
    }

    /// Verifies all manager and pool invariants. O(total blocks + total tokens); for tests.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.pool.check_invariants()?;
        let bs = self.bs();
        let mut refs = vec![0u32; self.pool.num_blocks() as usize];
        let mut live = 0usize;
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            let SeqSlot::Occupied { gen, seq: s } = slot else {
                continue;
            };
            live += 1;
            let sid = SeqId::pack(*gen, slot_idx as u32);
            if s.blocks.len() != s.tokens.len().div_ceil(bs) {
                return Err(format!(
                    "seq {sid}: {} blocks for {} tokens",
                    s.blocks.len(),
                    s.tokens.len()
                ));
            }
            if s.computed > s.tokens.len()
                || s.published_blocks > s.computed / bs
                || s.published_cids.len() != s.published_blocks
            {
                return Err(format!("seq {sid}: computed/published out of range"));
            }
            let expected_last = s.published_cids.as_slice().last().copied().unwrap_or(ROOT_CID);
            if s.last_cid != expected_last {
                return Err(format!("seq {sid}: last_cid {} != {expected_last}", s.last_cid));
            }
            for (b, &id) in s.blocks.as_slice().iter().enumerate() {
                if !self.pool.is_live(id) {
                    return Err(format!("seq {sid}: block {id:?} is not live (stale or freed)"));
                }
                refs[id.index() as usize] += 1;
                let want = (s.tokens.len() - b * bs).min(bs) as u32;
                let filled = self.pool.filled(id.index());
                if filled < want {
                    return Err(format!("seq {sid}: block {b} filled {filled} < want {want}"));
                }
                // Does any position in [computed, len) fall inside this block?
                let has_uncomputed = (b * bs).max(s.computed) < ((b + 1) * bs).min(s.tokens.len());
                if has_uncomputed && (self.pool.ref_count(id.index()) != 1 || self.pool.is_cached(id.index()))
                {
                    return Err(format!("seq {sid}: writable block {b} is shared or cached"));
                }
            }
            // A block this sequence holds that is in the cache must hold this sequence's tokens.
            for (b, &id) in s.blocks.as_slice().iter().enumerate().take(s.published_blocks) {
                if let Some(cached) = self.pool.cached_tokens(id.index()) {
                    if cached != &s.tokens.as_slice()[b * bs..(b + 1) * bs] {
                        return Err(format!("seq {sid}: shared block {b} holds different tokens"));
                    }
                }
            }
        }
        if live != self.live_seqs {
            return Err(format!("live_seqs {} != actual {live}", self.live_seqs));
        }
        for (pin, blocks) in &self.pins {
            for &id in blocks {
                if !self.pool.is_live(id) {
                    return Err(format!("pin {pin}: block {id:?} is not live"));
                }
                refs[id.index() as usize] += 1;
            }
        }
        for (i, &r) in refs.iter().enumerate() {
            if self.pool.ref_count(i as u32) != r {
                return Err(format!(
                    "block {i}: ref_count {} but {r} references",
                    self.pool.ref_count(i as u32)
                ));
            }
        }
        if self.pool.num_used() > self.pool.num_blocks() {
            return Err("used exceeds capacity".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mgr(blocks: u32, bs: u32, prefix: bool) -> CacheManager {
        CacheManager::new(CacheConfig {
            block_size: bs,
            num_blocks: blocks,
            enable_prefix_caching: prefix,
        })
    }

    fn prompt(n: usize, base: u32) -> Vec<u32> {
        (0..n as u32).map(|i| base + i).collect()
    }

    fn admit_computed(m: &mut CacheManager, ns: u64, p: &[u32]) -> Admission {
        let a = m.create_sequence(ns, p).unwrap();
        m.mark_computed(a.seq, p.len()).unwrap();
        a
    }

    #[test]
    fn allocates_ceil_blocks() {
        let mut m = mgr(10, 4, false);
        let a = m.create_sequence(0, &prompt(9, 0)).unwrap();
        assert_eq!(m.block_table(a.seq).unwrap().len(), 3);
        assert_eq!(m.num_free_blocks(), 7);
        m.check_invariants().unwrap();
    }

    #[test]
    fn out_of_blocks_is_atomic() {
        let mut m = mgr(2, 4, true);
        let before = m.stats();
        assert_eq!(
            m.create_sequence(0, &prompt(9, 0)),
            Err(CacheError::OutOfBlocks {
                needed: 3,
                available: 2
            })
        );
        assert_eq!(m.num_free_blocks(), 2);
        assert_eq!(m.num_sequences(), 0);
        assert_eq!(m.stats().used_blocks, before.used_blocks);
        m.check_invariants().unwrap();
    }

    #[test]
    fn prefix_hit_shares_full_blocks_only() {
        let mut m = mgr(16, 4, true);
        let p = prompt(10, 100); // 2 full blocks + 2 tokens
        let a = admit_computed(&mut m, 0, &p);
        assert_eq!(a.cached_tokens, 0);
        let b = m.create_sequence(0, &p).unwrap();
        assert_eq!(b.cached_tokens, 8);
        let ta = m.block_table(a.seq).unwrap().to_vec();
        let tb = m.block_table(b.seq).unwrap().to_vec();
        assert_eq!(ta[..2], tb[..2]);
        assert_ne!(ta[2], tb[2], "partial tail block is never shared");
        assert_eq!(m.computed(b.seq).unwrap(), 8);
        m.check_invariants().unwrap();
    }

    #[test]
    fn uncomputed_blocks_are_not_visible_to_lookups() {
        let mut m = mgr(16, 4, true);
        let p = prompt(8, 0);
        let a = m.create_sequence(0, &p).unwrap();
        assert_eq!(m.create_sequence(0, &p).unwrap().cached_tokens, 0);
        m.mark_computed(a.seq, 4).unwrap();
        assert_eq!(m.create_sequence(0, &p).unwrap().cached_tokens, 4);
        m.check_invariants().unwrap();
    }

    #[test]
    fn namespaces_isolate_prefixes() {
        let mut m = mgr(16, 4, true);
        let p = prompt(8, 0);
        admit_computed(&mut m, 1, &p);
        assert_eq!(m.create_sequence(2, &p).unwrap().cached_tokens, 0);
        assert_eq!(m.create_sequence(1, &p).unwrap().cached_tokens, 8);
    }

    #[test]
    fn divergent_prompts_share_common_prefix() {
        let mut m = mgr(16, 4, true);
        let mut p1 = prompt(8, 0);
        p1.extend([50, 51, 52, 53]);
        let mut p2 = prompt(8, 0);
        p2.extend([60, 61, 62, 63]);
        admit_computed(&mut m, 0, &p1);
        assert_eq!(m.create_sequence(0, &p2).unwrap().cached_tokens, 8);
    }

    #[test]
    fn same_block_tokens_different_prefix_do_not_match() {
        let mut m = mgr(16, 2, true);
        admit_computed(&mut m, 0, &[1, 2, 9, 9]);
        assert_eq!(m.create_sequence(0, &[3, 4, 9, 9]).unwrap().cached_tokens, 0);
    }

    #[test]
    fn released_blocks_stay_cached_until_evicted() {
        let mut m = mgr(4, 4, true);
        let p = prompt(8, 0);
        let a = admit_computed(&mut m, 0, &p);
        m.release(a.seq).unwrap();
        assert_eq!(m.stats().cached_free_blocks, 2);
        let b = m.create_sequence(0, &p).unwrap();
        assert_eq!(b.cached_tokens, 8);
        assert_eq!(m.counters().prefix_revived_blocks, 2);
        m.release(b.seq).unwrap();
        let c = m.create_sequence(0, &prompt(16, 1000)).unwrap();
        assert_eq!(m.counters().evictions, 2);
        m.release(c.seq).unwrap();
        assert_eq!(m.create_sequence(0, &p).unwrap().cached_tokens, 0);
        m.check_invariants().unwrap();
    }

    #[test]
    fn hits_are_pinned_before_fresh_allocation() {
        let mut m = mgr(3, 2, true);
        let a = admit_computed(&mut m, 0, &[1, 2, 3, 4]);
        m.release(a.seq).unwrap();
        let b = m.create_sequence(0, &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(b.cached_tokens, 4);
        assert_eq!(m.counters().evictions, 0);
        m.check_invariants().unwrap();
    }

    #[test]
    fn revival_counts_against_capacity() {
        let mut m = mgr(3, 2, true);
        let a = admit_computed(&mut m, 0, &[1, 2, 3, 4]);
        m.release(a.seq).unwrap();
        let _x = m.create_sequence(0, &[9]).unwrap();
        assert!(matches!(
            m.create_sequence(0, &[1, 2, 3, 4, 5]),
            Err(CacheError::OutOfBlocks {
                needed: 3,
                available: 2
            })
        ));
        assert_eq!(m.blocks_needed(0, &[1, 2, 3, 4]), 2);
        m.check_invariants().unwrap();
    }

    #[test]
    fn fork_shares_and_cow_on_partial_tail() {
        let mut m = mgr(16, 4, false);
        let a = admit_computed(&mut m, 0, &prompt(6, 0));
        let b = m.fork(a.seq).unwrap();
        assert_eq!(m.stats().used_blocks, 2);
        let copies = m.append_tokens(b, &[99]).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].slots, 2);
        let ta = m.block_table(a.seq).unwrap();
        let tb = m.block_table(b).unwrap();
        assert_eq!(ta[0], tb[0]);
        assert_ne!(ta[1], tb[1]);
        assert_eq!(copies[0].src, ta[1]);
        assert_eq!(copies[0].dst, tb[1]);
        assert!(m.append_tokens(a.seq, &[7]).unwrap().is_empty());
        m.check_invariants().unwrap();
    }

    #[test]
    fn fork_requires_computed() {
        let mut m = mgr(16, 4, false);
        let a = m.create_sequence(0, &prompt(5, 0)).unwrap();
        assert!(matches!(m.fork(a.seq), Err(CacheError::NotFullyComputed { .. })));
    }

    #[test]
    fn append_across_block_boundary() {
        let mut m = mgr(16, 4, true);
        let a = admit_computed(&mut m, 0, &prompt(3, 0));
        m.append_tokens(a.seq, &[10, 11, 12]).unwrap();
        assert_eq!(m.block_table(a.seq).unwrap().len(), 2);
        m.mark_computed(a.seq, 6).unwrap();
        assert_eq!(m.stats().registered_blocks, 1);
        m.check_invariants().unwrap();
    }

    #[test]
    fn append_failure_is_atomic() {
        let mut m = mgr(1, 2, false);
        let a = admit_computed(&mut m, 0, &[1, 2]);
        assert!(m.append_tokens(a.seq, &[3]).is_err());
        assert_eq!(m.len(a.seq).unwrap(), 2);
        m.check_invariants().unwrap();
    }

    #[test]
    fn mark_computed_validation() {
        let mut m = mgr(4, 4, true);
        let a = m.create_sequence(0, &prompt(4, 0)).unwrap();
        m.mark_computed(a.seq, 2).unwrap();
        assert!(m.mark_computed(a.seq, 1).is_err());
        assert!(m.mark_computed(a.seq, 5).is_err());
    }

    #[test]
    fn stale_seq_handle_rejected() {
        let mut m = mgr(4, 4, false);
        let a = m.create_sequence(0, &[1]).unwrap();
        m.release(a.seq).unwrap();
        let b = m.create_sequence(0, &[1]).unwrap();
        assert_ne!(a.seq, b.seq);
        assert_eq!(m.release(a.seq), Err(CacheError::UnknownSequence(a.seq)));
        assert!(m.block_table(a.seq).is_err());
    }

    #[test]
    fn writable_slot_rejects_computed_positions() {
        let mut m = mgr(4, 4, false);
        let a = m.create_sequence(0, &prompt(4, 0)).unwrap();
        m.mark_computed(a.seq, 2).unwrap();
        assert!(m.writable_slot(a.seq, 1).is_err());
        assert!(m.writable_slot(a.seq, 2).is_ok());
        assert!(m.writable_slot(a.seq, 4).is_err());
    }

    #[test]
    fn exclusive_writable_slot_matches_writable_slot_on_unshared_blocks() {
        let mut m = mgr(16, 4, true);
        let a = m.create_sequence(0, &prompt(6, 0)).unwrap();
        m.mark_computed(a.seq, 4).unwrap();
        assert!(m.exclusive_writable_slot(a.seq, 3).is_err());
        assert_eq!(
            m.exclusive_writable_slot(a.seq, 4).unwrap(),
            m.writable_slot(a.seq, 4).unwrap()
        );
    }

    #[test]
    fn truncate_into_cached_block_triggers_cow_on_append() {
        let mut m = mgr(16, 4, true);
        let a = admit_computed(&mut m, 0, &[1, 2, 3, 4]);
        let orig = m.block_table(a.seq).unwrap()[0];
        assert!(m.pool().is_cached(orig.index()));
        m.truncate(a.seq, 2).unwrap();
        m.check_invariants().unwrap();
        let copies = m.append_tokens(a.seq, &[99, 100]).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].src, orig);
        assert_eq!(copies[0].slots, 2);
        m.mark_computed(a.seq, 4).unwrap();
        // Original cached prefix [1, 2, 3, 4] must still hit cleanly.
        assert_eq!(m.cached_prefix_len(0, &[1, 2, 3, 4]), 4);
        assert_eq!(m.cached_prefix_len(0, &[1, 2, 99, 100]), 4);
        m.check_invariants().unwrap();
    }

    #[test]
    fn stats_fragmentation_and_sharing() {
        let mut m = mgr(16, 4, true);
        let p = prompt(8, 0);
        admit_computed(&mut m, 0, &p);
        admit_computed(&mut m, 0, &p);
        let s = m.stats();
        assert_eq!(s.used_blocks, 2);
        assert_eq!(s.logical_blocks, 4);
        assert!((s.sharing_factor() - 2.0).abs() < 1e-12);
        assert_eq!(s.internal_fragmentation(), 0.0);
        let mut m2 = mgr(16, 4, false);
        m2.create_sequence(0, &prompt(5, 0)).unwrap();
        assert!((m2.stats().internal_fragmentation() - 3.0 / 8.0).abs() < 1e-12);
    }
}
