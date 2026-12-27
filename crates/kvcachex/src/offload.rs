//! Host-memory offload tier for evicted prefix blocks.
//!
//! Without a tier, evicting a cached block drops its K/V: a later request with that prefix
//! recomputes it. With a [`HostTier`] attached ([`PagedKvCache::enable_host_tier`]):
//!
//! 1. **Offload.** When an allocation evicts a cached block, the block's K/V is copied from the
//!    primary storage into a bounded host pool *before* the call returns, so before its new owner
//!    can write it. Entries keep the evicted block's exact prefix key `(namespace, parent content id,
//!    tokens)` **and** its content id. Only full, computed blocks in the prefix cache are offloaded:
//!    partial tails and live sequences never are.
//! 2. **Restore.** On admission, after the primary prefix match stops, the next full prompt
//!    blocks are looked up in the tier with the same exact key. Hits are copied into the
//!    sequence's freshly allocated blocks and published with their original content id, so cached
//!    descendants that name that id as their parent stay reachable. Restored tokens count as cached
//!    in the returned [`Admission`].
//!
//! A cached block can still be missed, and is then computed again: once restoring has begun, later blocks
//! are looked up in the tier only, and descendants of a prefix that was computed twice may hang on the
//! content id that the tier or the primary index no longer has.
//!
//! # Safety of state transitions
//!
//! * Only blocks with **no references** are ever evicted (the pool never evicts an in-use or
//!   pinned block), and only *registered* blocks, which are full, computed and immutable.
//! * The copy-out happens inside the same `&mut self` call that evicted the block, before any
//!   write or copy-on-write into it; there is no window in which the block is both reassigned
//!   and still needed. Transfers are **synchronous**: nothing is in flight when a call returns.
//! * Restored blocks are exclusively owned, uncomputed blocks of the new sequence; they are
//!   published only after the copy succeeded ("publish after compute").
//! * Lookups compare the full key exactly (no hash-only matches); the tier's entries are
//!   per-namespace like the primary index.
//!
//! # Failure handling and backpressure
//!
//! * Tier full: the least recently used entry is dropped (counted in `host_evictions`), but not what the
//!   prompt being admitted is about to restore. If everything is needed for that, the newly evicted block
//!   is dropped instead (counted in `offload_failures`).
//! * Offload read fails non-fatally: that block is simply not offloaded (`offload_failures`).
//!   A fatal storage error poisons the cache as everywhere else.
//! * Restore write fails non-fatally: restoring stops at that block; earlier restored blocks
//!   stay published, the rest of the prompt is computed normally. Fatal errors poison.
//!
//! # Scope
//!
//! A tier of host storage holds blocks in the primary format and moves their stored bytes. Other backends
//! go through an `f32` tier, which gives every format its bits back but takes more memory.
//! There is no asynchronous prefetch, no pinned-memory path for CUDA and no disk or remote tier;
//! see `docs/design.md`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::error::CacheError;
use crate::manager::{Admission, EvictedBlock, SeqId};
use crate::pool::BlockId;
use crate::storage::{CpuKvStorage, KvStorage, PagedKvCache, StorageError};

/// Counters of the host tier (all monotonic except the occupancy fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    /// Evicted primary blocks copied into the tier.
    pub offloaded_blocks: u64,
    /// Evicted primary blocks already present in the tier (by content id): no copy needed.
    pub offload_dedup: u64,
    /// Entries replaced by a newer copy of the same content under a new content id.
    pub offload_replaced: u64,
    /// Evicted blocks that could not be copied into the tier.
    pub offload_failures: u64,
    /// Bytes copied from primary storage into the tier.
    pub offload_bytes: u64,
    /// Nanoseconds spent copying blocks into the tier.
    pub offload_ns: u64,
    /// Tier lookups during admission.
    pub lookups: u64,
    /// Blocks successfully copied back into primary storage.
    pub restored_blocks: u64,
    /// Token slots represented by restored blocks.
    pub restored_tokens: u64,
    /// Bytes copied from the tier into primary storage.
    pub restore_bytes: u64,
    /// Nanoseconds spent copying blocks back into primary storage.
    pub restore_ns: u64,
    /// Restore writes that failed non-fatally.
    pub restore_failures: u64,
    /// Entries dropped from the tier to make room (LRU).
    pub host_evictions: u64,
    /// Entries currently held.
    pub entries: usize,
    /// Capacity in blocks.
    pub capacity_blocks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    namespace: u64,
    parent_cid: u64,
    tokens: Vec<u32>,
}

#[derive(Debug)]
struct Entry {
    key: Key,
    cid: u64,
    tick: u64,
}

/// Bounded host pool of evicted blocks (see the module docs).
#[derive(Debug)]
pub struct HostTier {
    store: CpuKvStorage,
    slots: Vec<Option<Entry>>,
    free: Vec<usize>,
    index: HashMap<Key, usize>,
    by_cid: HashMap<u64, usize>,
    lru: BTreeMap<u64, usize>,
    tick: u64,
    stats: TierStats,
}

impl HostTier {
    /// A tier keeping its blocks in `store`, one entry per block.
    fn new(store: CpuKvStorage) -> Self {
        let capacity_blocks = store.layout().num_blocks;
        HostTier {
            store,
            slots: (0..capacity_blocks).map(|_| None).collect(),
            free: (0..capacity_blocks).rev().collect(),
            index: HashMap::new(),
            by_cid: HashMap::new(),
            lru: BTreeMap::new(),
            tick: 0,
            stats: TierStats {
                capacity_blocks,
                ..TierStats::default()
            },
        }
    }

    /// Returns tier counters and current occupancy.
    pub fn stats(&self) -> TierStats {
        TierStats {
            entries: self.index.len(),
            ..self.stats
        }
    }

    /// Bytes held by the tier's data pool.
    pub fn bytes(&self) -> usize {
        self.store.bytes()
    }

    fn block_bytes(&self) -> u64 {
        (self.store.bytes() / self.slots.len().max(1)) as u64
    }

    /// Maximum number of blocks held by this tier.
    pub fn capacity_blocks(&self) -> usize {
        self.slots.len()
    }

    /// Whether a tier entry currently has this content id.
    pub fn contains_cid(&self, cid: u64) -> bool {
        self.by_cid.contains_key(&cid)
    }

    pub(crate) fn store_ref(&self) -> &CpuKvStorage {
        &self.store
    }

    pub(crate) fn exportable_entries(&self) -> Vec<(usize, u64, u64, u64, Vec<u32>)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                e.as_ref()
                    .map(|e| (i, e.key.namespace, e.key.parent_cid, e.cid, e.key.tokens.clone()))
            })
            .collect()
    }

    fn touch(&mut self, slot: usize) {
        self.tick += 1;
        let e = self.slots[slot].as_mut().expect("live slot");
        self.lru.remove(&e.tick);
        e.tick = self.tick;
        self.lru.insert(self.tick, slot);
    }

    fn drop_slot(&mut self, slot: usize) {
        let e = self.slots[slot].take().expect("live slot");
        self.index.remove(&e.key);
        self.by_cid.remove(&e.cid);
        self.lru.remove(&e.tick);
        self.free.push(slot);
    }

    /// A free slot, evicting the least recently used entry if needed.
    /// Returns `(slot, evicted_entry)`.
    fn alloc_with_eviction(&mut self) -> Option<(usize, Option<(Key, u64)>)> {
        if let Some(s) = self.free.pop() {
            return Some((s, None));
        }
        let (_, &slot) = self.lru.first_key_value()?;
        let e = self.slots[slot].take().expect("live slot");
        self.index.remove(&e.key);
        self.by_cid.remove(&e.cid);
        self.lru.remove(&e.tick);
        self.stats.host_evictions += 1;
        Some((slot, Some((e.key, e.cid))))
    }

    fn lookup(&mut self, namespace: u64, parent_cid: u64, tokens: &[u32]) -> Option<(usize, u64)> {
        self.stats.lookups += 1;
        let key = Key {
            namespace,
            parent_cid,
            tokens: tokens.to_vec(),
        };
        let slot = *self.index.get(&key)?;
        self.touch(slot);
        Some((slot, self.slots[slot].as_ref().expect("live").cid))
    }

    /// Drops every entry (e.g. after a weight change).
    pub fn clear(&mut self) {
        for s in 0..self.slots.len() {
            if self.slots[s].is_some() {
                self.drop_slot(s);
            }
        }
    }

    /// Checks the tier's internal consistency (tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        let live = self.slots.iter().filter(|s| s.is_some()).count();
        if live != self.index.len() || live != self.by_cid.len() || live != self.lru.len() {
            return Err(format!(
                "tier counts disagree: live {live}, index {}, by_cid {}, lru {}",
                self.index.len(),
                self.by_cid.len(),
                self.lru.len()
            ));
        }
        if live + self.free.len() != self.slots.len() {
            return Err("tier free list does not cover empty slots".into());
        }
        for (k, &s) in &self.index {
            let e = self.slots[s].as_ref().ok_or("index points at empty slot")?;
            if &e.key != k || self.by_cid.get(&e.cid) != Some(&s) || self.lru.get(&e.tick) != Some(&s) {
                return Err(format!("tier entry {s} is inconsistent"));
            }
        }
        Ok(())
    }
}

fn nanos(t: Instant) -> u64 {
    t.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Attaches a host tier of `capacity_blocks` blocks. Evictions from then on are offloaded.
    pub fn enable_host_tier(&mut self, capacity_blocks: usize) -> Result<(), CacheError> {
        let n = u32::try_from(capacity_blocks).map_err(|_| StorageError::SizeOverflow)?;
        let tier = HostTier::new(self.storage.new_host_tier(n)?);
        self.manager.set_record_evictions(true);
        self.host = Some(tier);
        Ok(())
    }

    /// Returns the configured host tier, if enabled.
    pub fn host_tier(&self) -> Option<&HostTier> {
        self.host.as_ref()
    }

    /// Bytes held per tier: `(primary storage, host tier)`.
    pub fn bytes_by_tier(&self) -> (usize, usize) {
        (
            self.storage.storage_bytes(),
            self.host.as_ref().map_or(0, HostTier::bytes),
        )
    }

    /// Bytes held across all three tiers: `(primary storage, host tier, disk tier)`.
    pub fn bytes_by_all_tiers(&self) -> (usize, usize, usize) {
        (
            self.storage.storage_bytes(),
            self.host.as_ref().map_or(0, HostTier::bytes),
            self.disk.as_ref().map_or(0, crate::disk::DiskTier::bytes),
        )
    }

    /// Copies blocks the last manager call evicted into the host tier (cascading evicted host
    /// entries to the disk tier if enabled). Must run before any write or copy into those blocks.
    pub(crate) fn offload_evicted(&mut self, admitted: Option<(SeqId, u64)>) -> Result<(), CacheError> {
        let evicted = self.manager.take_evictions();
        if evicted.is_empty() || (self.host.is_none() && self.disk.is_none()) {
            return Ok(());
        }
        if self.host.is_none() {
            // Direct Primary -> Disk offload when host tier is not enabled.
            for EvictedBlock {
                block,
                namespace,
                parent_cid,
                cid,
                tokens,
            } in evicted
            {
                let copied = self.storage.export_block_raw_for_disk(block);
                if let (Ok((payload, scales)), Some(d)) = (copied, self.disk.as_mut()) {
                    let _ = d.put_by_cid(namespace, parent_cid, cid, &tokens, &payload, &scales);
                }
            }
            return Ok(());
        }
        let keep = match admitted {
            Some((seq, namespace)) => self.restorable(seq, namespace, &evicted)?,
            None => Vec::new(),
        };
        let host = self.host.as_mut().expect("checked");
        for cid in &keep {
            if let Some(&slot) = host.by_cid.get(cid) {
                host.lru
                    .remove(&host.slots[slot].as_ref().expect("live slot").tick);
            }
        }
        let result = self.offload(evicted, &keep.iter().copied().collect());
        let host = self.host.as_mut().expect("checked");
        for cid in &keep {
            if let Some(&slot) = host.by_cid.get(cid) {
                host.touch(slot);
            }
        }
        result
    }

    /// Copies `evicted` into the tier; those in `keep` stay out of the LRU queue.
    fn offload(&mut self, evicted: Vec<EvictedBlock>, keep: &HashSet<u64>) -> Result<(), CacheError> {
        for EvictedBlock {
            block,
            namespace,
            parent_cid,
            cid,
            tokens,
        } in evicted
        {
            let t0 = Instant::now();
            let host = self.host.as_mut().expect("the caller checked");
            if let Some(&slot) = host.by_cid.get(&cid) {
                if !keep.contains(&cid) {
                    host.touch(slot);
                }
                host.stats.offload_dedup += 1;
                continue;
            }
            let Some((slot, victim)) = host.alloc_with_eviction() else {
                host.stats.offload_failures += 1;
                continue;
            };
            // Cascade evicted host entry down to the persistent disk tier before overwriting `slot`.
            if let (Some((vkey, vcid)), Some(d)) = (victim, self.disk.as_mut()) {
                if let Ok((payload, scales)) = host.store.export_block_raw(BlockId::physical(slot as u32)) {
                    let _ = d.put_by_cid(
                        vkey.namespace,
                        vkey.parent_cid,
                        vcid,
                        &vkey.tokens,
                        &payload,
                        &scales,
                    );
                }
            }
            let copied = self
                .storage
                .export_block(block, &mut host.store, BlockId::physical(slot as u32));
            if let Err(e) = copied {
                host.free.push(slot);
                host.stats.offload_failures += 1;
                if e.is_fatal() {
                    self.storage_result::<()>(Err(e))?;
                }
                continue;
            }
            let key = Key {
                namespace,
                parent_cid,
                tokens,
            };
            // The same content can have been registered again under a new cid (it was recomputed
            // while its old copy sat in the tier, e.g. identical decoded tokens). Keep the newer
            // copy: primary blocks computed since then chain from the new cid.
            if let Some(&old) = host.index.get(&key) {
                host.drop_slot(old);
                host.stats.offload_replaced += 1;
            }
            host.tick += 1;
            host.slots[slot] = Some(Entry {
                key: key.clone(),
                cid,
                tick: host.tick,
            });
            host.index.insert(key, slot);
            host.by_cid.insert(cid, slot);
            if !keep.contains(&cid) {
                host.lru.insert(host.tick, slot);
            }
            host.stats.offloaded_blocks += 1;
            host.stats.offload_bytes += host.block_bytes();
            host.stats.offload_ns += nanos(t0);
        }
        Ok(())
    }

    /// Content ids of the full blocks that continue the resident prefix of `seq`, in the tier or among
    /// the blocks `evicted` just now: as many, from the front, as the tier can hold.
    fn restorable(
        &self,
        seq: SeqId,
        namespace: u64,
        evicted: &[EvictedBlock],
    ) -> Result<Vec<u64>, CacheError> {
        let tier = &self.host.as_ref().expect("checked by the caller").index;
        let slots = &self.host.as_ref().expect("checked by the caller").slots;
        let (mut parent_cid, published) = self.manager.prefix_chain(seq)?;
        let bs = self.manager.config().block_size as usize;
        let evicted: HashMap<_, _> = (evicted.iter())
            .map(|e| ((e.namespace, e.parent_cid, &e.tokens[..]), e.cid))
            .collect();
        let mut keep = Vec::new();
        let blocks = self.manager.tokens(seq)?.chunks_exact(bs).skip(published);
        for tokens in blocks.take(slots.len()) {
            let key = Key {
                namespace,
                parent_cid,
                tokens: tokens.to_vec(),
            };
            let in_tier = tier.get(&key).map(|&s| slots[s].as_ref().expect("live slot").cid);
            let Some(cid) = in_tier.or_else(|| evicted.get(&(namespace, parent_cid, tokens)).copied()) else {
                break;
            };
            keep.push(cid);
            parent_cid = cid;
        }
        Ok(keep)
    }

    /// After admission: restores consecutive full prompt blocks from the host tier. Returns the
    /// number of tokens restored.
    pub(crate) fn restore_from_host(&mut self, adm: &Admission, namespace: u64) -> Result<usize, CacheError> {
        if self.host.is_none() || !self.manager.config().enable_prefix_caching {
            return Ok(0);
        }
        let seq: SeqId = adm.seq;
        let bs = self.manager.config().block_size as usize;
        let len = self.manager.len(seq)?;
        let (mut parent, published) = self.manager.prefix_chain(seq)?;
        if published * bs != adm.cached_tokens {
            return Ok(0);
        }
        let mut cids = Vec::new();
        let mut b = published;
        let t0 = Instant::now();
        while (b + 1) * bs <= len {
            let toks = self.manager.tokens(seq)?[b * bs..(b + 1) * bs].to_vec();
            let host = self.host.as_mut().expect("checked");
            let Some((slot, cid)) = host.lookup(namespace, parent, &toks) else {
                break;
            };
            let (block, _) = self.manager.writable_slot(seq, b * bs)?;
            let copied = std::sync::Arc::get_mut(&mut self.storage)
                .expect("no concurrent worker holds storage")
                .import_block(block, &host.store, BlockId::physical(slot as u32));
            if let Err(e) = copied {
                host.stats.restore_failures += 1;
                if e.is_fatal() {
                    self.storage_result::<()>(Err(e))?;
                }
                break;
            }
            cids.push(cid);
            parent = cid;
            b += 1;
        }
        if cids.is_empty() {
            return Ok(0);
        }
        self.manager.publish_restored(seq, &cids)?;
        let host = self.host.as_mut().expect("checked");
        let n = cids.len();
        host.stats.restored_blocks += n as u64;
        host.stats.restored_tokens += (n * bs) as u64;
        host.stats.restore_bytes += n as u64 * host.block_bytes();
        host.stats.restore_ns += nanos(t0);
        Ok(n * bs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::ModelGeometry;
    use crate::{CacheConfig, DType};

    fn geom() -> ModelGeometry {
        ModelGeometry {
            name: "t".into(),
            num_layers: 2,
            num_query_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            dtype: DType::F32,
        }
    }

    /// Deterministic K/V for (token prefix position, layer), so restored data can be checked.
    fn kv(tok: u32, pos: usize, layer: u32) -> Vec<f32> {
        (0..4)
            .map(|i| (tok * 1000 + pos as u32 * 10 + layer) as f32 + i as f32 * 0.25)
            .collect()
    }

    fn admit(c: &mut PagedKvCache, ns: u64, prompt: &[u32]) -> Admission {
        let a = c.create_sequence(ns, prompt).unwrap();
        for (pos, &tok) in prompt.iter().enumerate().skip(a.cached_tokens) {
            for layer in 0..2 {
                let x = kv(tok, pos, layer);
                c.write(a.seq, pos, layer, &x, &x).unwrap();
            }
        }
        c.mark_computed(a.seq, prompt.len()).unwrap();
        a
    }

    fn verify(c: &PagedKvCache, seq: SeqId, prompt: &[u32]) {
        let (mut k, mut v) = (vec![0f32; 4], vec![0f32; 4]);
        for (pos, &t) in prompt.iter().enumerate() {
            for layer in 0..2 {
                c.read_into(seq, pos, layer, &mut k, &mut v).unwrap();
                assert_eq!(k, kv(t, pos, layer), "pos {pos} layer {layer}");
            }
        }
    }

    /// The blocks a returning prompt evicts must not push its own blocks out of a full tier.
    #[test]
    fn admission_keeps_the_entries_it_will_restore() {
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 4,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(4).unwrap();
        let (p1, p2): (Vec<u32>, Vec<u32>) = ((1..=16).collect(), (100..116).collect());
        for round in 0..3 {
            for p in [&p1, &p2] {
                let a = admit(&mut c, 0, p);
                // The tier has room for one prompt; it keeps the one that was offloaded first.
                let restored = round > 0 && p == &p1;
                assert_eq!(a.cached_tokens, if restored { 16 } else { 0 }, "round {round}");
                verify(&c, a.seq, p);
                c.release(a.seq).unwrap();
                c.host_tier().unwrap().check_invariants().unwrap();
            }
        }
    }

    /// A tier too small for a whole prompt keeps its first blocks: later ones are useless without them.
    #[test]
    fn a_small_tier_keeps_the_front_of_the_prompt() {
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 4,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(2).unwrap();
        let p: Vec<u32> = (1..=16).collect();
        let a = admit(&mut c, 0, &p);
        c.release(a.seq).unwrap();
        // Takes all four blocks but computes none, then the prompt returns.
        let b = c.create_sequence(1, &p).unwrap();
        c.release(b.seq).unwrap();
        let st = c.host_tier().unwrap().stats();
        assert_eq!((st.entries, st.host_evictions), (2, 2));
        let r = admit(&mut c, 0, &p);
        assert_eq!(r.cached_tokens, 8);
        verify(&c, r.seq, &p);
        c.host_tier().unwrap().check_invariants().unwrap();
    }

    #[test]
    fn evicted_prefix_is_restored_with_identical_kv() {
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 4,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(8).unwrap();
        let p1: Vec<u32> = (1..=12).collect();
        let a = admit(&mut c, 0, &p1);
        c.release(a.seq).unwrap();
        // A different 16-token prompt evicts all three cached blocks of p1.
        let p2: Vec<u32> = (100..116).collect();
        let b = admit(&mut c, 0, &p2);
        c.release(b.seq).unwrap();
        let st = c.host_tier().unwrap().stats();
        assert_eq!(st.offloaded_blocks, 3);
        // p1 again: no primary hit, all three blocks restored from the host tier.
        let r = c.create_sequence(0, &p1).unwrap();
        assert_eq!(r.cached_tokens, 12);
        verify(&c, r.seq, &p1);
        let st = c.host_tier().unwrap().stats();
        assert_eq!((st.restored_blocks, st.restored_tokens), (3, 12));
        c.manager().check_invariants().unwrap();
        c.host_tier().unwrap().check_invariants().unwrap();
        // The restored blocks are published again: a second request hits them in primary.
        let r2 = c.create_sequence(0, &p1).unwrap();
        assert_eq!(r2.cached_tokens, 12);
        assert_eq!(c.host_tier().unwrap().stats().restored_blocks, 3);
    }

    #[test]
    fn namespaces_and_partial_tails_are_respected() {
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 3,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(8).unwrap();
        let p: Vec<u32> = (1..=10).collect(); // 2 full blocks + a 2-token tail
        let a = admit(&mut c, 7, &p);
        c.release(a.seq).unwrap();
        let other: Vec<u32> = (50..62).collect();
        let b = admit(&mut c, 7, &other);
        c.release(b.seq).unwrap();
        // Same tokens, other namespace: nothing restored.
        let x = c.create_sequence(8, &p).unwrap();
        assert_eq!(x.cached_tokens, 0);
        c.release(x.seq).unwrap();
        // Same namespace, diverging second block: only the first block restored.
        let mut q = p.clone();
        q[5] = 999;
        let y = c.create_sequence(7, &q).unwrap();
        assert_eq!(y.cached_tokens, 4);
        c.release(y.seq).unwrap();
        c.manager().check_invariants().unwrap();
        c.host_tier().unwrap().check_invariants().unwrap();
    }

    #[test]
    fn tier_capacity_is_bounded_lru() {
        let cfg = CacheConfig {
            block_size: 2,
            num_blocks: 2,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(2).unwrap();
        for i in 0..5u32 {
            let p = [10 * i + 1, 10 * i + 2];
            let a = admit(&mut c, 0, &p);
            c.release(a.seq).unwrap();
        }
        let t = c.host_tier().unwrap();
        let st = t.stats();
        assert_eq!(st.entries, 2);
        assert!(st.host_evictions >= 1);
        t.check_invariants().unwrap();
        assert_eq!(c.bytes_by_tier().1, 2 * 2 * 2 * 2 * 4 * 4);
    }

    #[test]
    fn host_block_chains_onto_a_primary_parent() {
        // Child block B is evicted to the host while its parent A stays in primary; a later
        // request hits A in primary and restores B from the host under its original cid.
        let cfg = CacheConfig {
            block_size: 2,
            num_blocks: 3,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(4).unwrap();
        let p = [1u32, 2, 3, 4];
        let a = admit(&mut c, 0, &p);
        c.release(a.seq).unwrap(); // tail-first release: B is older in LRU than A
        let x = admit(&mut c, 0, &[9, 9]); // takes the clean block
        let y = c.create_sequence(0, &[8, 8]).unwrap(); // evicts B (released first)
        let _ = (x, y);
        let st = c.host_tier().unwrap().stats();
        assert_eq!(st.offloaded_blocks, 1);
        c.release(x.seq).unwrap();
        c.release(y.seq).unwrap();
        // Primary hits A, the host restores B under A's cid.
        let r = c.create_sequence(0, &p).unwrap();
        assert_eq!(r.cached_tokens, 4);
        verify(&c, r.seq, &p);
        c.manager().check_invariants().unwrap();
    }

    #[test]
    fn recomputed_content_under_a_new_cid_replaces_the_tier_entry() {
        // A decoded block with the same tokens is computed twice (deterministic generation):
        // the first copy is offloaded under cid C1; the recomputed one is registered as C2 and
        // offloaded later under the same key. The tier must keep one consistent entry.
        let cfg = CacheConfig {
            block_size: 2,
            num_blocks: 3,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&geom(), cfg);
        c.enable_host_tier(8).unwrap();
        let p = [1u32, 2];
        let decode = |c: &mut PagedKvCache, seq: SeqId| {
            c.append_tokens(seq, &[5, 6]).unwrap();
            for (pos, tok) in [(2usize, 5u32), (3, 6)] {
                for layer in 0..2 {
                    let x = kv(tok, pos, layer);
                    c.write(seq, pos, layer, &x, &x).unwrap();
                }
            }
            c.mark_computed(seq, 4).unwrap();
        };
        let a = admit(&mut c, 0, &p);
        decode(&mut c, a.seq);
        c.release(a.seq).unwrap();
        for round in 0..3 {
            let x = admit(&mut c, 0, &[90 + round, 91]);
            let y = admit(&mut c, 0, &[80 + round, 81]);
            let z = admit(&mut c, 0, &[70 + round, 71]); // evicts everything cached
            for s in [x, y, z] {
                c.release(s.seq).unwrap();
            }
            let r = c.create_sequence(0, &p).unwrap(); // prompt block restored; decode block not
            assert_eq!(r.cached_tokens, 2);
            decode(&mut c, r.seq); // recomputes [5, 6]: registered under a new cid
            c.release(r.seq).unwrap();
            c.host_tier().unwrap().check_invariants().unwrap();
            c.manager().check_invariants().unwrap();
        }
        assert!(c.host_tier().unwrap().stats().offload_replaced > 0);
    }
}
