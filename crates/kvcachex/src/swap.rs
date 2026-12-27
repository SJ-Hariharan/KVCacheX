//! Live sequence swap-out / swap-in preemption tier.
//!
//! Unlike the prefix offload tier ([`crate::offload`]), which only holds evicted full prefix
//! blocks with zero references, [`SwapTier`] can preempt an *active* sequence — including its
//! partial tail block and uncomputed positions — move all of its blocks into a format-matched
//! host pool, and free its primary blocks immediately. Swapping back in preserves stored bits
//! verbatim: leading blocks are relinked only when the resident primary block carries the
//! exact same content id, and every other block is imported directly from the swap snapshot.

use std::collections::HashMap;
use std::fmt;

use crate::error::CacheError;
use crate::manager::SeqId;
use crate::pool::BlockId;
use crate::storage::{CpuKvStorage, KvStorage, PagedKvCache};

/// Handle to a sequence currently stored in the live swap tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SwappedSeqId(u64);

impl SwappedSeqId {
    /// Returns the opaque integer representation of this handle.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SwappedSeqId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "swap#{}", self.0)
    }
}

/// Counters and occupancy of the live sequence swap tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwapStats {
    /// Total sequences swapped out to host memory.
    pub sequences_swapped_out: u64,
    /// Total sequences swapped back into primary storage.
    pub sequences_swapped_in: u64,
    /// Total blocks copied out during swap-out.
    pub blocks_swapped_out: u64,
    /// Total blocks copied back during swap-in.
    pub blocks_swapped_in: u64,
    /// Blocks skipped on swap-in because the exact content id was already resident in primary.
    pub primary_dedup_blocks: u64,
    /// Sequences currently held in swap.
    pub current_swapped_sequences: usize,
    /// Physical blocks currently held in swap.
    pub current_swapped_blocks: usize,
    /// Maximum blocks allowed in swap.
    pub capacity_blocks: usize,
}

#[derive(Debug)]
struct SwappedRecord {
    namespace: u64,
    tokens: Vec<u32>,
    computed: usize,
    published_cids: Vec<u64>,
    priority: u8,
    num_blocks: usize,
    store: CpuKvStorage,
}

/// Bounded host-memory store for preempted live sequences.
#[derive(Debug)]
pub struct SwapTier {
    capacity_blocks: usize,
    used_blocks: usize,
    next_id: u64,
    records: HashMap<SwappedSeqId, SwappedRecord>,
    stats: SwapStats,
}

impl SwapTier {
    pub(crate) fn new(capacity_blocks: usize) -> Self {
        SwapTier {
            capacity_blocks,
            used_blocks: 0,
            next_id: 1,
            records: HashMap::new(),
            stats: SwapStats {
                capacity_blocks,
                ..SwapStats::default()
            },
        }
    }

    /// Returns a point-in-time snapshot of swap tier statistics.
    pub fn stats(&self) -> SwapStats {
        SwapStats {
            current_swapped_sequences: self.records.len(),
            current_swapped_blocks: self.used_blocks,
            capacity_blocks: self.capacity_blocks,
            ..self.stats
        }
    }

    /// Total bytes held across all currently swapped sequences.
    pub fn bytes(&self) -> usize {
        self.records.values().map(|r| r.store.bytes()).sum()
    }
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Enables the live sequence swap tier with a budget of `capacity_blocks` blocks.
    pub fn enable_swap_tier(&mut self, capacity_blocks: usize) -> Result<(), CacheError> {
        self.check_poison()?;
        self.swap = Some(SwapTier::new(capacity_blocks));
        Ok(())
    }

    /// Returns current swap tier statistics, if the swap tier is enabled.
    pub fn swap_stats(&self) -> Option<SwapStats> {
        self.swap.as_ref().map(SwapTier::stats)
    }

    /// Swaps a live sequence (including any partial tail and uncomputed slots) out of primary
    /// storage into the host swap tier, freeing its primary blocks immediately.
    ///
    /// Atomic on error: if capacity is exceeded or an export fails, the sequence remains live.
    pub fn swap_out(&mut self, seq: SeqId) -> Result<SwappedSeqId, CacheError> {
        self.check_poison()?;
        let (cap, used) = {
            let tier = self
                .swap
                .as_ref()
                .ok_or_else(|| CacheError::Disk("swap tier is not enabled".into()))?;
            (tier.capacity_blocks, tier.used_blocks)
        };
        let snap = self.manager.sequence_snapshot(seq)?;
        let num_blocks = snap.blocks.len();
        if used + num_blocks > cap {
            return Err(CacheError::SwapCapacityExceeded {
                needed: num_blocks,
                available: cap.saturating_sub(used),
            });
        }
        let mut store = self.storage.new_host_tier(num_blocks as u32)?;
        for (i, &block) in snap.blocks.iter().enumerate() {
            let res = self
                .storage
                .export_block(block, &mut store, BlockId::physical(i as u32));
            if let Err(e) = res {
                return self.storage_result(Err(e));
            }
        }
        // Only after every block is exported safely do we release the live sequence.
        self.manager.release(seq)?;
        self.manager.record_swap_out();
        let tier = self.swap.as_mut().expect("checked");
        let id = SwappedSeqId(tier.next_id);
        tier.next_id += 1;
        tier.used_blocks += num_blocks;
        tier.stats.sequences_swapped_out += 1;
        tier.stats.blocks_swapped_out += num_blocks as u64;
        tier.records.insert(
            id,
            SwappedRecord {
                namespace: snap.namespace,
                tokens: snap.tokens,
                computed: snap.computed,
                published_cids: snap.published_cids,
                priority: snap.priority,
                num_blocks,
                store,
            },
        );
        Ok(id)
    }

    /// Restores a previously swapped-out sequence back into primary storage.
    ///
    /// Relinks leading primary blocks only when the resident block carries the exact same
    /// content id; all other blocks are imported bit-for-bit from the swap snapshot.
    /// Atomic on `OutOfBlocks` (the record stays in swap).
    pub fn swap_in(&mut self, swapped: SwappedSeqId) -> Result<SeqId, CacheError> {
        self.check_poison()?;
        let rec = {
            let tier = self
                .swap
                .as_mut()
                .ok_or(CacheError::UnknownSwappedSequence(swapped))?;
            tier.records
                .remove(&swapped)
                .ok_or(CacheError::UnknownSwappedSequence(swapped))?
        };
        let (seq, imports, relinked) = match self.manager.admit_for_swap_in(
            rec.namespace,
            rec.tokens.clone(),
            rec.computed,
            rec.published_cids.clone(),
            rec.priority,
        ) {
            Ok(v) => v,
            Err(e) => {
                self.swap.as_mut().expect("checked").records.insert(swapped, rec);
                return Err(e);
            }
        };
        // Evicted blocks may be copy/import targets: offload their old contents first.
        self.offload_evicted(None)?;
        let imported = imports.len();
        for (swap_slot, dst_block) in imports {
            let res =
                self.storage_mut()
                    .import_block(dst_block, &rec.store, BlockId::physical(swap_slot as u32));
            if let Err(e) = res {
                let _ = self.manager.release(seq);
                if e.is_fatal() {
                    return self.storage_result(Err(e));
                }
                self.swap.as_mut().expect("checked").records.insert(swapped, rec);
                return Err(CacheError::Storage(e));
            }
        }
        self.manager
            .finish_swap_in(seq, rec.computed, &rec.published_cids)?;
        if let Some(d) = self.disk.as_mut() {
            d.record_sequence_hashes(
                rec.namespace,
                &rec.tokens,
                self.manager.published_cids(seq)?,
                self.manager.config().block_size as usize,
            );
        }
        let tier = self.swap.as_mut().expect("checked");
        tier.used_blocks -= rec.num_blocks;
        tier.stats.sequences_swapped_in += 1;
        tier.stats.blocks_swapped_in += imported as u64;
        tier.stats.primary_dedup_blocks += relinked as u64;
        Ok(seq)
    }

    /// Discards a swapped-out sequence without restoring it, freeing its swap capacity.
    pub fn drop_swapped(&mut self, swapped: SwappedSeqId) -> Result<(), CacheError> {
        let tier = self
            .swap
            .as_mut()
            .ok_or(CacheError::UnknownSwappedSequence(swapped))?;
        let rec = tier
            .records
            .remove(&swapped)
            .ok_or(CacheError::UnknownSwappedSequence(swapped))?;
        tier.used_blocks -= rec.num_blocks;
        Ok(())
    }
}
