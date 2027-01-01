//! Fixed-capacity pool of KV blocks: SoA metadata, clean free stack, LRU / leaf-first /
//! priority / scan-resistant eviction policies, exact prefix index, and epoch-validated
//! radix run cache.
//!
//! # Block states
//!
//! ```text
//!            alloc_fresh                      register (block full + computed)
//!   FREE ─────────────────▶ OWNED (ref ≥ 1) ───────────────────────────▶ OWNED + CACHED
//!    ▲  (clean_free stack)       │ decref→0                                   │ decref→0
//!    └───────────────────────────┘                                            ▼
//!    ▲                                                           FREE + CACHED (LRU / policy queue)
//!    │  alloc_fresh evicts: unregister = eviction                             │  prefix hit:
//!    └──────────────────────────────────────────────────────────────────────┘  incref revives
//! ```
//!
//! Clean (uncached) free blocks live on a contiguous `Vec<u32>` stack for O(1) allocation
//! with zero pointer chasing. Cached free blocks live in an intrusive doubly linked LRU
//! queue (and, when a non-LRU [`EvictionPolicy`] is active, also in a `BTreeSet` ordered by
//! the policy key). Allocation always consumes clean blocks before evicting cached content.
//!
//! # Exact prefix matching and radix run cache
//!
//! A registered block records `(namespace, parent_cid, tokens)` and gets a fresh, never
//! reused content id (`cid`). The index maps `hash(namespace, parent_cid, tokens)` to a
//! bucket of blocks, and a lookup accepts a block only if all three fields match exactly.
//! Because `parent_cid` identifies one exact registered predecessor, a match at depth `i`
//! implies (by induction from the root, cid 0) that the whole prefix of `i` blocks is
//! identical. Hash collisions cannot cause wrong sharing.
//!
//! Additionally, full-block root chains are cached in an epoch-validated [`PrefixRun`]
//! table keyed by the root block index. On admission, after matching block 0, the run
//! cache compares the prompt slice against `run.tokens` with a single exact byte/slice
//! equality check (`memcmp`), skipping per-block hashing and hash-table probes while
//! preserving 100% exact verification and collision immunity.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::hash::{block_hash, subblock_hash, PassThroughBuild};

const NIL: u32 = u32::MAX;

/// Maximum sibling blocks compared by [`BlockPool::longest_start`] for sub-block prefix reuse.
const MAX_SIBLINGS: usize = 64;

const FLAG_CACHED: u8 = 1 << 0;
const FLAG_IN_FREE: u8 = 1 << 1;
const FLAG_IN_CLEAN: u8 = 1 << 2;

/// Default retention priority assigned to sequences and blocks (`0..=100`).
pub const DEFAULT_PRIORITY: u8 = 50;

/// Content id of the virtual root block that every prefix chain starts from.
pub const ROOT_CID: u64 = 0;

/// Policy controlling which free cached block is evicted when no clean block is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPolicy {
    /// Least recently used free cached block (O(1) doubly linked queue).
    #[default]
    Lru,
    /// Evict prefix-tree leaves (blocks with no resident cached children) before parents;
    /// LRU within each group.
    LeafLru,
    /// Evict lowest retention priority (`0..=100`) first, then leaves before parents, then LRU.
    PriorityLeafLru,
    /// Scan-resistant eviction: one-hit blocks (`access_count <= 1`) are evicted before
    /// multi-hit hot prefixes; leaf-first and LRU within each tier.
    ScanResistant,
}

/// Handle to a physical block. `generation` changes each time the block is handed out
/// fresh, so a handle kept after its block was evicted and reused is detectably stale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId {
    index: u32,
    generation: u32,
}

impl BlockId {
    /// Block `index` of a storage without a pool (the host tier numbers its own slots).
    pub(crate) const fn physical(index: u32) -> Self {
        BlockId { index, generation: 0 }
    }
    /// Physical index, usable as an offset into KV storage.
    pub const fn index(self) -> u32 {
        self.index
    }
    /// Generation value used to detect reuse of this physical index.
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheTag {
    hash: u64,
    namespace: u64,
    parent_cid: u64,
    cid: u64,
}

#[derive(Debug, Clone)]
struct ColdMeta {
    cached: Option<CacheTag>,
    prev: u32,
    next: u32,
    /// Next block in the same prefix-index bucket.
    bucket_next: u32,
    /// Doubly linked list of siblings sharing `(namespace, parent_cid, first_token)`, newest first.
    sibling_prev: u32,
    sibling_next: u32,
    /// Resident parent block index (`NIL` if root or parent not linked).
    parent_block: u32,
    /// Generation of `parent_block` at link time (detects eviction + reuse).
    parent_gen: u32,
    /// Number of currently registered resident child blocks linked to this block.
    child_count: u32,
    /// Retention priority (`0..=100`, higher kept longer under `PriorityLeafLru`).
    priority: u8,
    /// Number of times this block was registered or hit in the prefix cache (saturating).
    access_count: u32,
    /// Monotonic tick recorded when the block entered the free queue.
    free_tick: u64,
    /// Direct index into `BlockPool::runs` when this block anchors a [`PrefixRun`], else `NIL`.
    run_idx: u32,
}

/// Cached full-block prefix chain rooted at block 0 for fast exact `memcmp` matching.
#[derive(Debug, Clone)]
struct PrefixRun {
    namespace: u64,
    blocks: Vec<u32>,
    block_ids: Vec<BlockId>,
    cids: Arc<Vec<u64>>,
    tokens: Vec<u32>,
    verified_epoch: u64,
}

/// Outcome of handing out a fresh block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fresh {
    pub id: BlockId,
    /// The block held cached content that was dropped to make room.
    pub evicted: bool,
    /// The dropped content's tag `(namespace, parent_cid, cid)`, when `evicted`. Its token ids
    /// stay readable through [`BlockPool::stale_tokens`] until the block is registered again.
    pub evicted_tag: Option<(u64, u64, u64)>,
}

/// Fixed pool of `num_blocks` blocks of `block_size` token slots each.
///
/// Hot fields (`ref_count`, `generation`, `filled`, `flags`) are stored in Structure-of-Arrays
/// (SoA) vectors so batch scans stay dense in L1 cache.
#[derive(Debug)]
pub struct BlockPool {
    block_size: u32,
    // Hot SoA arrays:
    ref_count: Vec<u32>,
    generation: Vec<u32>,
    filled: Vec<u32>,
    flags: Vec<u8>,
    // Cold metadata:
    cold: Vec<ColdMeta>,
    /// Token ids of registered blocks, `block_size` per block (used for exact matching).
    tokens: Vec<u32>,
    /// Contiguous stack of clean (uncached, `ref_count == 0`) free blocks.
    clean_free: Vec<u32>,
    /// Doubly linked LRU queue of *cached* free blocks (oldest at `head`, newest at `tail`).
    head: u32,
    tail: u32,
    free_len: u32,
    cached_free: u32,
    index: HashMap<u64, u32, PassThroughBuild>,
    /// Hash of `(namespace, parent_cid, first_token)` to the newest registered sibling block.
    /// Indexing by the first token makes misses O(1) and keeps `MAX_SIBLINGS` focused on real matches.
    children: HashMap<u64, u32, PassThroughBuild>,
    /// Canonical `cid -> block_index` map for O(1) parent-child linking and orphan reclamation.
    cid_to_block: HashMap<u64, u32, PassThroughBuild>,
    registered: u32,
    next_cid: u64,
    // Eviction policy state:
    policy: EvictionPolicy,
    /// Active only when `policy != EvictionPolicy::Lru`; holds cached free blocks.
    policy_queue: BTreeSet<(u8, u8, u64, u32)>,
    tick: u64,
    has_custom_priority: bool,
    // Direct-indexed epoch-validated radix run cache:
    runs: Vec<Option<PrefixRun>>,
    free_runs: Vec<u32>,
    unregister_epoch: u64,
}

impl BlockPool {
    /// Creates `num_blocks` blocks, each holding `block_size` token slots.
    pub fn new(num_blocks: u32, block_size: u32) -> Self {
        assert!(block_size > 0, "block_size must be > 0");
        assert!(num_blocks < NIL, "num_blocks must be < u32::MAX");
        let n = num_blocks as usize;
        let mut clean_free = Vec::with_capacity(n);
        // Push in reverse so index 0 is popped first (matches legacy FIFO clean order).
        for i in (0..num_blocks).rev() {
            clean_free.push(i);
        }
        let cold = (0..n)
            .map(|_| ColdMeta {
                cached: None,
                prev: NIL,
                next: NIL,
                bucket_next: NIL,
                sibling_prev: NIL,
                sibling_next: NIL,
                parent_block: NIL,
                parent_gen: 0,
                child_count: 0,
                priority: DEFAULT_PRIORITY,
                access_count: 0,
                free_tick: 0,
                run_idx: NIL,
            })
            .collect();
        BlockPool {
            block_size,
            ref_count: vec![0; n],
            generation: vec![0; n],
            filled: vec![0; n],
            flags: vec![FLAG_IN_FREE | FLAG_IN_CLEAN; n],
            cold,
            tokens: vec![0; n * block_size as usize],
            clean_free,
            head: NIL,
            tail: NIL,
            free_len: num_blocks,
            cached_free: 0,
            index: HashMap::default(),
            children: HashMap::default(),
            cid_to_block: HashMap::default(),
            registered: 0,
            next_cid: ROOT_CID + 1,
            policy: EvictionPolicy::Lru,
            policy_queue: BTreeSet::new(),
            tick: 0,
            has_custom_priority: false,
            runs: Vec::new(),
            free_runs: Vec::new(),
            unregister_epoch: 0,
        }
    }

    /// Number of token slots in each block.
    #[inline]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }
    /// Physical block capacity.
    #[inline]
    pub fn num_blocks(&self) -> u32 {
        self.ref_count.len() as u32
    }
    /// Blocks with `ref_count == 0` (clean or cached). All of them can be handed out.
    #[inline]
    pub fn num_free(&self) -> u32 {
        self.free_len
    }
    /// Blocks whose reference count is nonzero.
    #[inline]
    pub fn num_used(&self) -> u32 {
        self.num_blocks() - self.free_len
    }
    /// Free blocks that still hold reusable cached content.
    #[inline]
    pub fn num_cached_free(&self) -> u32 {
        self.cached_free
    }
    /// Blocks registered in the prefix index (owned or free).
    #[inline]
    pub fn num_registered(&self) -> u32 {
        self.registered
    }
    /// Returns the active eviction policy.
    #[inline]
    pub fn eviction_policy(&self) -> EvictionPolicy {
        self.policy
    }
    /// Retention priority of physical block `index` (`0..=100`).
    #[inline]
    pub fn block_priority(&self, index: u32) -> u8 {
        self.cold[index as usize].priority
    }
    /// Number of resident registered child blocks linked to `index`.
    #[inline]
    pub fn child_count(&self, index: u32) -> u32 {
        self.cold[index as usize].child_count
    }
    /// Access count recorded for block `index` (registration + hits).
    #[inline]
    pub fn access_count(&self, index: u32) -> u32 {
        self.cold[index as usize].access_count
    }
    /// Content id of a registered block, or `None` if uncached.
    #[inline]
    pub fn cached_cid(&self, index: u32) -> Option<u64> {
        self.cold[index as usize].cached.map(|t| t.cid)
    }

    /// True if `id` refers to a block that is currently owned and has not been reused.
    #[inline]
    pub fn is_live(&self, id: BlockId) -> bool {
        let i = id.index as usize;
        i < self.ref_count.len() && self.generation[i] == id.generation && self.ref_count[i] > 0
    }

    /// Number of sequence references to a physical block index.
    #[inline]
    pub fn ref_count(&self, index: u32) -> u32 {
        self.ref_count[index as usize]
    }
    /// Number of token slots recorded as filled in a physical block.
    #[inline]
    pub fn filled(&self, index: u32) -> u32 {
        self.filled[index as usize]
    }
    #[inline]
    pub(crate) fn set_filled(&mut self, index: u32, filled: u32) {
        debug_assert!(filled <= self.block_size);
        self.filled[index as usize] = filled;
    }
    /// Whether the physical block is registered in the prefix index.
    #[inline]
    pub fn is_cached(&self, index: u32) -> bool {
        self.flags[index as usize] & FLAG_CACHED != 0
    }
    #[inline]
    pub(crate) fn id_of(&self, index: u32) -> BlockId {
        BlockId {
            index,
            generation: self.generation[index as usize],
        }
    }

    // ---- eviction policy helpers ------------------------------------------------------

    #[inline]
    fn policy_key(&self, i: u32) -> (u8, u8, u64, u32) {
        let c = &self.cold[i as usize];
        let has_children = u8::from(c.child_count > 0);
        let tier = match self.policy {
            EvictionPolicy::Lru | EvictionPolicy::LeafLru => 0,
            EvictionPolicy::PriorityLeafLru => c.priority,
            EvictionPolicy::ScanResistant => u8::from(c.access_count > 1),
        };
        (tier, has_children, c.free_tick, i)
    }

    #[inline]
    fn policy_insert(&mut self, i: u32) {
        if self.policy != EvictionPolicy::Lru {
            let key = self.policy_key(i);
            self.policy_queue.insert(key);
        }
    }

    #[inline]
    fn policy_remove(&mut self, i: u32) {
        if self.policy != EvictionPolicy::Lru {
            let key = self.policy_key(i);
            self.policy_queue.remove(&key);
        }
    }

    /// Switches the eviction policy, rebuilding the policy queue if needed.
    pub fn set_eviction_policy(&mut self, policy: EvictionPolicy) {
        if self.policy == policy {
            return;
        }
        self.policy = policy;
        self.policy_queue.clear();
        if policy != EvictionPolicy::Lru {
            let mut cur = self.head;
            while cur != NIL {
                let key = self.policy_key(cur);
                self.policy_queue.insert(key);
                cur = self.cold[cur as usize].next;
            }
        }
    }

    /// Sets the retention priority (`0..=100`, clamped) of block `index`.
    pub fn set_block_priority(&mut self, index: u32, priority: u8) {
        let p = priority.min(100);
        if p != DEFAULT_PRIORITY {
            self.has_custom_priority = true;
        }
        let i = index as usize;
        if self.cold[i].priority == p {
            return;
        }
        let in_policy = self.policy != EvictionPolicy::Lru
            && (self.flags[i] & (FLAG_IN_FREE | FLAG_CACHED) == (FLAG_IN_FREE | FLAG_CACHED));
        if in_policy {
            self.policy_remove(index);
        }
        self.cold[i].priority = p;
        if in_policy {
            self.policy_insert(index);
        }
    }

    // ---- free queue & clean stack -----------------------------------------------------

    #[inline]
    fn push_clean(&mut self, i: u32) {
        debug_assert!(self.flags[i as usize] & (FLAG_IN_FREE | FLAG_CACHED) == 0);
        self.flags[i as usize] |= FLAG_IN_FREE | FLAG_IN_CLEAN;
        self.clean_free.push(i);
        self.free_len += 1;
    }

    #[inline]
    fn push_cached_back(&mut self, i: u32) {
        debug_assert!(self.flags[i as usize] & FLAG_IN_FREE == 0);
        debug_assert!(self.flags[i as usize] & FLAG_CACHED != 0);
        self.tick += 1;
        let tick = self.tick;
        let tail = self.tail;
        let c = &mut self.cold[i as usize];
        c.prev = tail;
        c.next = NIL;
        c.free_tick = tick;
        if tail == NIL {
            self.head = i;
        } else {
            self.cold[tail as usize].next = i;
        }
        self.tail = i;
        self.flags[i as usize] |= FLAG_IN_FREE;
        self.free_len += 1;
        self.cached_free += 1;
        self.policy_insert(i);
    }

    #[inline]
    fn unlink_cached(&mut self, i: u32) {
        debug_assert!(self.flags[i as usize] & FLAG_IN_FREE != 0);
        debug_assert!(self.flags[i as usize] & FLAG_IN_CLEAN == 0);
        self.policy_remove(i);
        let (prev, next) = {
            let c = &self.cold[i as usize];
            (c.prev, c.next)
        };
        if prev == NIL {
            self.head = next;
        } else {
            self.cold[prev as usize].next = next;
        }
        if next == NIL {
            self.tail = prev;
        } else {
            self.cold[next as usize].prev = prev;
        }
        let c = &mut self.cold[i as usize];
        c.prev = NIL;
        c.next = NIL;
        self.flags[i as usize] &= !FLAG_IN_FREE;
        self.free_len -= 1;
        self.cached_free -= 1;
    }

    // ---- ownership --------------------------------------------------------------------

    /// Takes a clean block first, otherwise evicts a cached free block per the active policy.
    #[inline]
    pub(crate) fn alloc_fresh(&mut self) -> Option<Fresh> {
        if let Some(i) = self.clean_free.pop() {
            let iu = i as usize;
            self.flags[iu] &= !(FLAG_IN_FREE | FLAG_IN_CLEAN);
            self.free_len -= 1;
            let gen = self.generation[iu].wrapping_add(1);
            self.generation[iu] = gen;
            self.ref_count[iu] = 1;
            self.filled[iu] = 0;
            if self.has_custom_priority {
                self.cold[iu].priority = DEFAULT_PRIORITY;
            }
            return Some(Fresh {
                id: BlockId {
                    index: i,
                    generation: gen,
                },
                evicted: false,
                evicted_tag: None,
            });
        }
        let victim = if self.policy == EvictionPolicy::Lru {
            if self.head == NIL {
                return None;
            }
            self.head
        } else {
            self.policy_queue.first().map(|&(_, _, _, i)| i)?
        };
        self.unlink_cached(victim);
        let evicted_tag = self.cold[victim as usize]
            .cached
            .map(|t| (t.namespace, t.parent_cid, t.cid));
        debug_assert!(evicted_tag.is_some());
        self.unregister(victim);
        let iu = victim as usize;
        let gen = self.generation[iu].wrapping_add(1);
        self.generation[iu] = gen;
        self.ref_count[iu] = 1;
        self.filled[iu] = 0;
        self.cold[iu].priority = DEFAULT_PRIORITY;
        self.cold[iu].access_count = 0;
        Some(Fresh {
            id: BlockId {
                index: victim,
                generation: gen,
            },
            evicted: true,
            evicted_tag,
        })
    }

    /// Fast-path batch allocation of `count` clean blocks (zero cold cache line writes).
    /// Returns `false` (leaving pool state untouched) if eviction or custom priority is needed.
    #[inline]
    pub(crate) fn alloc_clean_batch(
        &mut self,
        count: usize,
        total_tokens: usize,
        start_block: usize,
        out: &mut Vec<BlockId>,
    ) -> bool {
        if self.clean_free.len() < count || self.has_custom_priority || self.policy != EvictionPolicy::Lru {
            return false;
        }
        let bs = self.block_size as usize;
        let new_len = self.clean_free.len() - count;
        out.reserve(count);
        for offset in 0..count {
            let i = self.clean_free[self.clean_free.len() - 1 - offset];
            let iu = i as usize;
            self.flags[iu] &= !(FLAG_IN_FREE | FLAG_IN_CLEAN);
            let gen = self.generation[iu].wrapping_add(1);
            self.generation[iu] = gen;
            self.ref_count[iu] = 1;
            let b = start_block + offset;
            self.filled[iu] = (total_tokens - b * bs).min(bs) as u32;
            out.push(BlockId {
                index: i,
                generation: gen,
            });
        }
        self.clean_free.truncate(new_len);
        self.free_len -= count as u32;
        true
    }

    /// Adds a reference to every block in `blocks`, returning how many were revived from free.
    #[inline]
    pub(crate) fn incref_slice(&mut self, blocks: &[BlockId]) -> u64 {
        if self.cached_free == 0 && self.policy != EvictionPolicy::ScanResistant {
            for &b in blocks {
                let iu = b.index() as usize;
                self.ref_count[iu] = self.ref_count[iu]
                    .checked_add(1)
                    .expect("block ref_count overflow");
            }
            return 0;
        }
        let mut revived = 0u64;
        for &b in blocks {
            if self.incref_hit(b.index()) {
                revived += 1;
            }
        }
        revived
    }

    /// Drops references for every block in `blocks` in reverse (tail-first) order.
    #[inline]
    pub(crate) fn decref_slice_rev(&mut self, blocks: &[BlockId]) {
        for &b in blocks.iter().rev() {
            let iu = b.index() as usize;
            if self.generation[iu] == b.generation()
                && self.ref_count[iu] == 1
                && self.flags[iu] & FLAG_CACHED == 0
            {
                self.ref_count[iu] = 0;
                self.flags[iu] |= FLAG_IN_FREE | FLAG_IN_CLEAN;
                self.clean_free.push(b.index());
                self.free_len += 1;
            } else {
                self.decref(b);
            }
        }
    }

    /// Adds a reference. Revives the block from the free queue if it had none.
    /// Returns `true` if the block was revived (was free).
    #[inline]
    pub(crate) fn incref(&mut self, index: u32) -> bool {
        let iu = index as usize;
        let revived = self.ref_count[iu] == 0;
        if revived {
            debug_assert!(
                self.flags[iu] & FLAG_CACHED != 0,
                "only cached blocks can be revived"
            );
            self.unlink_cached(index);
        }
        self.ref_count[iu] = self.ref_count[iu]
            .checked_add(1)
            .expect("block ref_count overflow");
        revived
    }

    /// Adds a reference counted as a prefix-cache hit (updates scan-resistant access count
    /// only when `ScanResistant` is active, avoiding cold cache misses on the hot path).
    #[inline]
    pub(crate) fn incref_hit(&mut self, index: u32) -> bool {
        if self.policy == EvictionPolicy::ScanResistant {
            let iu = index as usize;
            self.cold[iu].access_count = self.cold[iu].access_count.saturating_add(1);
        }
        self.incref(index)
    }

    /// Drops a reference held through `id`. Panics on stale handles or underflow: both
    /// are caller bugs that would otherwise corrupt shared state.
    #[inline]
    pub(crate) fn decref(&mut self, id: BlockId) {
        let iu = id.index as usize;
        assert_eq!(
            self.generation[iu], id.generation,
            "decref through stale BlockId {id:?}"
        );
        assert!(self.ref_count[iu] > 0, "ref_count underflow on block {id:?}");
        self.ref_count[iu] -= 1;
        if self.ref_count[iu] == 0 {
            if self.flags[iu] & FLAG_CACHED != 0 {
                self.push_cached_back(id.index); // keep content; evicted per policy
            } else {
                self.push_clean(id.index); // nothing to keep; reuse first
            }
        }
    }

    // ---- prefix index & radix run cache -----------------------------------------------

    #[inline]
    fn block_tokens(&self, index: u32) -> &[u32] {
        let bs = self.block_size as usize;
        let start = index as usize * bs;
        &self.tokens[start..start + bs]
    }

    /// Token ids last registered for block `index`, even after it was evicted (until the next
    /// registration overwrites them). Used to describe evicted content to an offload tier.
    pub(crate) fn stale_tokens(&self, index: u32) -> &[u32] {
        self.block_tokens(index)
    }

    /// Validates a cached [`PrefixRun`] against `unregister_epoch`, truncating at the first
    /// evicted or replaced block. Returns `true` if the run still has at least 2 valid blocks.
    fn validate_run(
        run: &mut PrefixRun,
        flags: &[u8],
        cold: &[ColdMeta],
        block_size: usize,
        epoch: u64,
    ) -> bool {
        if run.verified_epoch == epoch {
            return run.blocks.len() >= 2;
        }
        let mut valid = 0;
        for (&idx, &cid) in run.blocks.iter().zip(run.cids.iter()) {
            let iu = idx as usize;
            if flags[iu] & FLAG_CACHED != 0 && cold[iu].cached.is_some_and(|t| t.cid == cid) {
                valid += 1;
            } else {
                break;
            }
        }
        if valid < run.blocks.len() {
            run.blocks.truncate(valid);
            run.block_ids.truncate(valid);
            Arc::make_mut(&mut run.cids).truncate(valid);
            run.tokens.truncate(valid * block_size);
        }
        run.verified_epoch = epoch;
        valid >= 2
    }

    #[inline]
    fn free_run_for(&mut self, root: u32) {
        let ridx = std::mem::replace(&mut self.cold[root as usize].run_idx, NIL);
        if ridx != NIL {
            self.runs[ridx as usize] = None;
            self.free_runs.push(ridx);
        }
    }

    /// Records a published root-anchored prefix run for fast exact `memcmp` admission,
    /// accepting `&[BlockId]` directly with zero temporary block-index allocation.
    pub(crate) fn record_prefix_run_from_block_ids(
        &mut self,
        namespace: u64,
        blocks: &[BlockId],
        cids: &[u64],
        tokens: &[u32],
    ) {
        let bs = self.block_size as usize;
        if blocks.len() < 2 || blocks.len() != cids.len() || tokens.len() != blocks.len() * bs {
            return;
        }
        let root = blocks[0].index();
        if self.cold[root as usize]
            .cached
            .is_none_or(|t| t.namespace != namespace || t.parent_cid != ROOT_CID)
        {
            return;
        }
        let existing_idx = self.cold[root as usize].run_idx;
        if existing_idx != NIL {
            if let Some(existing) = &self.runs[existing_idx as usize] {
                if existing.verified_epoch == self.unregister_epoch && existing.blocks.len() >= blocks.len() {
                    return;
                }
            }
        }
        let mut canon_blocks = Vec::with_capacity(blocks.len());
        let mut canon_ids = Vec::with_capacity(blocks.len());
        for (&bid, &cid) in blocks.iter().zip(cids) {
            let idx = bid.index();
            let iu = idx as usize;
            let cidx =
                if self.flags[iu] & FLAG_CACHED != 0 && self.cold[iu].cached.is_some_and(|t| t.cid == cid) {
                    idx
                } else if let Some(&found) = self.cid_to_block.get(&cid) {
                    found
                } else {
                    break;
                };
            canon_blocks.push(cidx);
            canon_ids.push(BlockId {
                index: cidx,
                generation: self.generation[cidx as usize],
            });
        }
        if canon_blocks.len() < 2 {
            return;
        }
        let valid_len = canon_blocks.len();
        let run = PrefixRun {
            namespace,
            blocks: canon_blocks,
            block_ids: canon_ids,
            cids: Arc::new(cids[..valid_len].to_vec()),
            tokens: tokens[..valid_len * bs].to_vec(),
            verified_epoch: self.unregister_epoch,
        };
        if existing_idx != NIL {
            self.runs[existing_idx as usize] = Some(run);
        } else if let Some(slot) = self.free_runs.pop() {
            self.runs[slot as usize] = Some(run);
            self.cold[root as usize].run_idx = slot;
        } else {
            let slot = self.runs.len() as u32;
            self.runs.push(Some(run));
            self.cold[root as usize].run_idx = slot;
        }
    }

    /// Matches the longest cached full-block prefix of `prompt` without mutating the pool.
    /// Returns `(hit_block_indices, last_cid)`.
    pub(crate) fn match_prefix_readonly(&self, namespace: u64, prompt: &[u32]) -> (Vec<u32>, u64) {
        let bs = self.block_size as usize;
        let full_blocks = prompt.len() / bs;
        if self.registered == 0 || full_blocks == 0 {
            return (Vec::new(), ROOT_CID);
        }
        let Some((b0, c0)) = self.lookup(namespace, ROOT_CID, &prompt[..bs]) else {
            return (Vec::new(), ROOT_CID);
        };
        let mut hits = Vec::with_capacity(full_blocks);
        hits.push(b0);
        let mut cid = c0;
        let mut b = 1;

        let ridx = self.cold[b0 as usize].run_idx;
        if ridx != NIL {
            if let Some(run) = &self.runs[ridx as usize] {
                if run.namespace == namespace {
                    let max_check = full_blocks.min(run.blocks.len());
                    let epoch_ok = run.verified_epoch == self.unregister_epoch;
                    let mut k = 1;
                    while k < max_check {
                        let idx = run.blocks[k];
                        let rcid = run.cids[k];
                        let ok = if epoch_ok {
                            true
                        } else {
                            let iu = idx as usize;
                            self.flags[iu] & FLAG_CACHED != 0
                                && self.cold[iu].cached.is_some_and(|t| t.cid == rcid)
                        };
                        if !ok || prompt[k * bs..(k + 1) * bs] != run.tokens[k * bs..(k + 1) * bs] {
                            break;
                        }
                        hits.push(idx);
                        cid = rcid;
                        k += 1;
                    }
                    b = k;
                }
            }
        }

        while b < full_blocks {
            let chunk = &prompt[b * bs..(b + 1) * bs];
            match self.lookup(namespace, cid, chunk) {
                Some((idx, c)) => {
                    hits.push(idx);
                    cid = c;
                    b += 1;
                }
                None => break,
            }
        }
        (hits, cid)
    }

    /// Matches the longest cached full-block prefix of `prompt`, appending matched `BlockId`s
    /// into `out_blocks` while counting revived blocks (`ref_count == 0`).
    ///
    /// On a full [`PrefixRun`] hit without further blocks, returns `Some(Arc<Vec<u64>>)` so
    /// the caller shares the run's content ids with zero allocation; otherwise fills `out_cids`
    /// and returns `None`.
    pub(crate) fn match_prefix_into(
        &mut self,
        namespace: u64,
        prompt: &[u32],
        out_blocks: &mut Vec<BlockId>,
        out_cids: &mut Vec<u64>,
    ) -> (usize, u64, usize, Option<Arc<Vec<u64>>>) {
        let bs = self.block_size as usize;
        let full_blocks = prompt.len() / bs;
        if self.registered == 0 || full_blocks == 0 {
            return (0, ROOT_CID, 0, None);
        }
        let Some((b0, c0)) = self.lookup(namespace, ROOT_CID, &prompt[..bs]) else {
            return (0, ROOT_CID, 0, None);
        };
        let check_revive = self.cached_free > 0;
        let mut revive = if check_revive {
            usize::from(self.ref_count[b0 as usize] == 0)
        } else {
            0
        };
        out_blocks.push(self.id_of(b0));
        let mut cid = c0;
        let mut b = 1;
        let mut shared_cids: Option<Arc<Vec<u64>>> = None;

        let mut drop_run = false;
        let ridx = self.cold[b0 as usize].run_idx;
        if ridx != NIL {
            if let Some(run) = self.runs[ridx as usize].as_mut() {
                if run.namespace == namespace {
                    let valid = Self::validate_run(run, &self.flags, &self.cold, bs, self.unregister_epoch);
                    if !valid {
                        drop_run = true;
                    } else if prompt.len() >= run.tokens.len() && prompt[..run.tokens.len()] == run.tokens[..]
                    {
                        // Single SIMD memcmp matched the entire cached run: zero-copy BlockIds & Arc cids!
                        let n = run.blocks.len();
                        out_blocks.extend_from_slice(&run.block_ids[1..n]);
                        if check_revive {
                            for &idx in &run.blocks[1..n] {
                                revive += usize::from(self.ref_count[idx as usize] == 0);
                            }
                        }
                        shared_cids = Some(Arc::clone(&run.cids));
                        cid = run.cids[n - 1];
                        b = n;
                    } else {
                        out_cids.push(c0);
                        let max_check = full_blocks.min(run.blocks.len());
                        let mut k = 1;
                        while k < max_check
                            && prompt[k * bs..(k + 1) * bs] == run.tokens[k * bs..(k + 1) * bs]
                        {
                            let idx = run.blocks[k];
                            if check_revive {
                                revive += usize::from(self.ref_count[idx as usize] == 0);
                            }
                            out_blocks.push(run.block_ids[k]);
                            out_cids.push(run.cids[k]);
                            cid = run.cids[k];
                            k += 1;
                        }
                        b = k;
                    }
                } else {
                    out_cids.push(c0);
                }
            } else {
                out_cids.push(c0);
            }
        } else {
            out_cids.push(c0);
        }
        if drop_run {
            self.free_run_for(b0);
            if shared_cids.is_none() && out_cids.is_empty() {
                out_cids.push(c0);
            }
        }

        while b < full_blocks {
            let chunk = &prompt[b * bs..(b + 1) * bs];
            match self.lookup(namespace, cid, chunk) {
                Some((idx, c)) => {
                    if let Some(arc) = shared_cids.take() {
                        out_cids.extend_from_slice(&arc);
                    }
                    let iu = idx as usize;
                    if check_revive {
                        revive += usize::from(self.ref_count[iu] == 0);
                    }
                    out_blocks.push(BlockId {
                        index: idx,
                        generation: self.generation[iu],
                    });
                    out_cids.push(c);
                    cid = c;
                    b += 1;
                }
                None => break,
            }
        }
        (b, cid, revive, shared_cids)
    }

    /// Registers owned block `index` with a **given** content id `cid`, used when restoring
    /// content that was evicted with that cid (so cached children of it, which name it as their
    /// parent, stay reachable). `cid` must have been issued by this pool for the same namespace and
    /// whole prefix. If identical content is already registered, its cid is returned instead and
    /// `index` stays unregistered (as in [`Self::register`]).
    ///
    /// One prefix can get several cids (it was computed twice), so two blocks can end up with the same
    /// cid under parents with different cids. Both then hold the same tokens of the same prefix.
    pub(crate) fn register_with_cid(
        &mut self,
        index: u32,
        namespace: u64,
        parent_cid: u64,
        tokens: &[u32],
        cid: u64,
    ) -> u64 {
        assert!(cid != ROOT_CID && cid < self.next_cid, "foreign cid {cid}");
        assert!(!self.is_cached(index), "restoring into a cached block");
        if let Some((_, existing)) = self.lookup(namespace, parent_cid, tokens) {
            return existing;
        }
        let saved = self.next_cid;
        self.next_cid = cid;
        let got = self.register(index, namespace, parent_cid, tokens);
        self.next_cid = saved;
        debug_assert_eq!(got, cid);
        got
    }

    /// Token ids of a registered block, or `None` if it is not in the prefix cache.
    pub fn cached_tokens(&self, index: u32) -> Option<&[u32]> {
        self.cold[index as usize].cached.map(|_| self.block_tokens(index))
    }

    /// Issues a fresh content id that has never been used by this pool.
    #[inline]
    pub(crate) fn issue_cid(&mut self) -> u64 {
        let cid = self.next_cid;
        self.next_cid += 1;
        cid
    }

    /// Finds the registered block after prefix `parent_cid` that shares the longest leading
    /// token prefix (`>= 1`) with `tokens`. Checks at most [`MAX_SIBLINGS`] newest siblings
    /// sharing `(namespace, parent_cid, tokens[0])`. Touches a free cached winner in the
    /// active eviction policy queue.
    pub(crate) fn longest_start(
        &mut self,
        namespace: u64,
        parent_cid: u64,
        tokens: &[u32],
    ) -> Option<(BlockId, usize)> {
        if self.registered == 0 || tokens.is_empty() {
            return None;
        }
        let family = subblock_hash(namespace, parent_cid, tokens[0]);
        let mut cur = *self.children.get(&family)?;
        let (mut best, mut seen) = (None, 0usize);
        while cur != NIL && seen < MAX_SIBLINGS {
            let c = &self.cold[cur as usize];
            let tag = c.cached.expect("sibling in children must be registered");
            if tag.namespace == namespace && tag.parent_cid == parent_cid {
                let n = self
                    .block_tokens(cur)
                    .iter()
                    .zip(tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
                if n > 0 {
                    seen += 1;
                    if n > best.map_or(0, |(_, bn)| bn) {
                        best = Some((cur, n));
                        if n == tokens.len() {
                            break;
                        }
                    }
                }
            }
            cur = c.sibling_next;
        }
        let (i, n) = best?;
        let iu = i as usize;
        if self.policy == EvictionPolicy::ScanResistant {
            self.cold[iu].access_count = self.cold[iu].access_count.saturating_add(1);
        }
        if self.flags[iu] & FLAG_IN_FREE != 0 {
            self.unlink_cached(i);
            self.push_cached_back(i);
        }
        Some((self.id_of(i), n))
    }

    /// Finds a registered block whose content is exactly `(namespace, parent_cid, tokens)`.
    /// Returns `(index, cid)`.
    #[inline]
    pub(crate) fn lookup(&self, namespace: u64, parent_cid: u64, tokens: &[u32]) -> Option<(u32, u64)> {
        debug_assert_eq!(tokens.len(), self.block_size as usize);
        let hash = block_hash(namespace, parent_cid, tokens);
        let mut cur = *self.index.get(&hash)?;
        while cur != NIL {
            let c = &self.cold[cur as usize];
            let tag = c.cached.expect("index points at uncached block");
            if tag.hash == hash
                && tag.namespace == namespace
                && tag.parent_cid == parent_cid
                && self.block_tokens(cur) == tokens
            {
                return Some((cur, tag.cid));
            }
            cur = c.bucket_next;
        }
        None
    }

    #[inline]
    fn inc_parent_children(&mut self, parent_idx: u32, parent_gen: u32, parent_cid: u64) {
        let pu = parent_idx as usize;
        if self.generation[pu] != parent_gen || self.cold[pu].cached.is_none_or(|t| t.cid != parent_cid) {
            return;
        }
        let was_leaf = self.cold[pu].child_count == 0;
        let in_policy = self.policy != EvictionPolicy::Lru
            && was_leaf
            && (self.flags[pu] & (FLAG_IN_FREE | FLAG_CACHED) == (FLAG_IN_FREE | FLAG_CACHED));
        if in_policy {
            self.policy_remove(parent_idx);
        }
        self.cold[pu].child_count += 1;
        if in_policy {
            self.policy_insert(parent_idx);
        }
    }

    #[inline]
    fn dec_parent_children(&mut self, parent_idx: u32, parent_gen: u32, parent_cid: u64) {
        let pu = parent_idx as usize;
        if self.generation[pu] != parent_gen
            || self.cold[pu].cached.is_none_or(|t| t.cid != parent_cid)
            || self.cold[pu].child_count == 0
        {
            return;
        }
        let becomes_leaf = self.cold[pu].child_count == 1;
        let in_policy = self.policy != EvictionPolicy::Lru
            && becomes_leaf
            && (self.flags[pu] & (FLAG_IN_FREE | FLAG_CACHED) == (FLAG_IN_FREE | FLAG_CACHED));
        if in_policy {
            self.policy_remove(parent_idx);
        }
        self.cold[pu].child_count -= 1;
        if in_policy {
            self.policy_insert(parent_idx);
        }
    }

    /// Registers owned block `index` as holding `tokens` after prefix `parent_cid`.
    ///
    /// If an identical block is already registered (for example, two requests computed the
    /// same prefix concurrently), `index` stays unregistered and the existing cid is returned,
    /// so the chain continues through the canonical copy.
    pub(crate) fn register(&mut self, index: u32, namespace: u64, parent_cid: u64, tokens: &[u32]) -> u64 {
        self.register_with_parent_hint(index, namespace, parent_cid, None, tokens)
    }

    /// Like [`Self::register`], with an optional `parent_hint` (the caller's preceding block
    /// index) to skip the `cid_to_block` hash lookup on the common hot path.
    pub(crate) fn register_with_parent_hint(
        &mut self,
        index: u32,
        namespace: u64,
        parent_cid: u64,
        parent_hint: Option<u32>,
        tokens: &[u32],
    ) -> u64 {
        assert_eq!(
            tokens.len(),
            self.block_size as usize,
            "only full blocks are cached"
        );
        let iu = index as usize;
        assert!(self.ref_count[iu] > 0, "register on unowned block");
        if let Some(tag) = self.cold[iu].cached {
            assert!(
                tag.namespace == namespace
                    && tag.parent_cid == parent_cid
                    && self.block_tokens(index) == tokens,
                "re-registering block {index} with different content"
            );
            return tag.cid;
        }
        // Single hash + single HashMap probe for both duplicate check and insertion.
        let hash = block_hash(namespace, parent_cid, tokens);
        let bs = self.block_size as usize;
        let prev_head = match self.index.entry(hash) {
            Entry::Occupied(mut occ) => {
                let head = *occ.get();
                let mut cur = head;
                while cur != NIL {
                    let c = &self.cold[cur as usize];
                    let tag = c.cached.expect("index points at uncached block");
                    if tag.hash == hash
                        && tag.namespace == namespace
                        && tag.parent_cid == parent_cid
                        && self.tokens[cur as usize * bs..cur as usize * bs + bs] == *tokens
                    {
                        return tag.cid;
                    }
                    cur = c.bucket_next;
                }
                occ.insert(index)
            }
            Entry::Vacant(vac) => {
                vac.insert(index);
                NIL
            }
        };
        let cid = self.next_cid;
        self.next_cid += 1;
        let start = iu * bs;
        self.tokens[start..start + bs].copy_from_slice(tokens);

        let (parent_block, parent_gen) = if parent_cid != ROOT_CID {
            if let Some(p) = parent_hint {
                let pu = p as usize;
                if self.flags[pu] & FLAG_CACHED != 0
                    && self.cold[pu].cached.is_some_and(|t| t.cid == parent_cid)
                {
                    (p, self.generation[pu])
                } else {
                    match self.cid_to_block.get(&parent_cid).copied() {
                        Some(pb) => (pb, self.generation[pb as usize]),
                        None => (NIL, 0),
                    }
                }
            } else {
                match self.cid_to_block.get(&parent_cid).copied() {
                    Some(p) => (p, self.generation[p as usize]),
                    None => (NIL, 0),
                }
            }
        } else {
            (NIL, 0)
        };

        let c = &mut self.cold[iu];
        c.bucket_next = prev_head;
        c.cached = Some(CacheTag {
            hash,
            namespace,
            parent_cid,
            cid,
        });
        c.parent_block = parent_block;
        c.parent_gen = parent_gen;
        c.child_count = 0;
        c.access_count = c.access_count.saturating_add(1);
        // Link into `(namespace, parent_cid, first_token)` sibling list for O(1) sub-block reuse.
        let family = subblock_hash(namespace, parent_cid, tokens[0]);
        let older = self.children.insert(family, index).unwrap_or(NIL);
        self.cold[iu].sibling_prev = NIL;
        self.cold[iu].sibling_next = older;
        if older != NIL {
            self.cold[older as usize].sibling_prev = index;
        }
        self.flags[iu] |= FLAG_CACHED;
        self.cid_to_block.entry(cid).or_insert(index);
        if parent_block != NIL {
            self.inc_parent_children(parent_block, parent_gen, parent_cid);
        }
        self.registered += 1;
        cid
    }

    fn unregister(&mut self, index: u32) {
        let iu = index as usize;
        let tag = self.cold[iu].cached.take().expect("unregister uncached block");
        let parent_block = std::mem::replace(&mut self.cold[iu].parent_block, NIL);
        let parent_gen = std::mem::replace(&mut self.cold[iu].parent_gen, 0);
        self.cold[iu].child_count = 0;
        self.cold[iu].access_count = 0;
        self.cold[iu].priority = DEFAULT_PRIORITY;
        self.flags[iu] &= !FLAG_CACHED;
        self.unregister_epoch = self.unregister_epoch.wrapping_add(1);
        self.free_run_for(index);

        if self.cid_to_block.get(&tag.cid).copied() == Some(index) {
            self.cid_to_block.remove(&tag.cid);
        }
        if parent_block != NIL {
            self.dec_parent_children(parent_block, parent_gen, tag.parent_cid);
        }

        let next = std::mem::replace(&mut self.cold[iu].bucket_next, NIL);
        let head = *self
            .index
            .get(&tag.hash)
            .expect("cached block missing from index");
        if head == index {
            if next == NIL {
                self.index.remove(&tag.hash);
            } else {
                self.index.insert(tag.hash, next);
            }
        } else {
            let mut cur = head;
            loop {
                let n = self.cold[cur as usize].bucket_next;
                assert!(n != NIL, "cached block missing from its bucket");
                if n == index {
                    self.cold[cur as usize].bucket_next = next;
                    break;
                }
                cur = n;
            }
        }
        // Unlink from `(namespace, parent_cid, first_token)` sibling list.
        let first_tok = self.block_tokens(index)[0];
        let before = std::mem::replace(&mut self.cold[iu].sibling_prev, NIL);
        let after = std::mem::replace(&mut self.cold[iu].sibling_next, NIL);
        if after != NIL {
            self.cold[after as usize].sibling_prev = before;
        }
        if before != NIL {
            self.cold[before as usize].sibling_next = after;
        } else {
            let family = subblock_hash(tag.namespace, tag.parent_cid, first_tok);
            if after == NIL {
                self.children.remove(&family);
            } else {
                self.children.insert(family, after);
            }
        }
        self.registered -= 1;
    }

    /// Reclaims unreachable cached free blocks whose non-root parent is no longer resident,
    /// moving them onto the clean free stack. Runs iteratively to handle deep orphan chains.
    pub fn reclaim_orphans(&mut self) -> u32 {
        let mut total = 0u32;
        loop {
            let mut found = Vec::new();
            let mut cur = self.head;
            while cur != NIL {
                let c = &self.cold[cur as usize];
                if let Some(tag) = c.cached {
                    if tag.parent_cid != ROOT_CID && !self.cid_to_block.contains_key(&tag.parent_cid) {
                        found.push(cur);
                    }
                }
                cur = c.next;
            }
            if found.is_empty() {
                break;
            }
            for idx in found {
                self.unlink_cached(idx);
                self.unregister(idx);
                self.push_clean(idx);
                total += 1;
            }
        }
        total
    }

    /// Drops all cached content held by free blocks. Owned blocks keep their registration.
    pub fn clear_cached_free(&mut self) -> u32 {
        let mut dropped = 0;
        let mut cur = self.head;
        while cur != NIL {
            let next = self.cold[cur as usize].next;
            self.unlink_cached(cur);
            self.unregister(cur);
            self.push_clean(cur);
            dropped += 1;
            cur = next;
        }
        dropped
    }

    /// Verifies the pool's internal invariants. Intended for tests; O(num_blocks).
    pub fn check_invariants(&self) -> Result<(), String> {
        let n = self.ref_count.len();
        let mut seen_clean = vec![false; n];
        let mut seen_cached = vec![false; n];

        for &idx in &self.clean_free {
            let i = idx as usize;
            if i >= n || seen_clean[i] {
                return Err(format!("clean_free duplicate or bad index {idx}"));
            }
            seen_clean[i] = true;
            if self.ref_count[i] != 0
                || self.flags[i] & (FLAG_IN_FREE | FLAG_IN_CLEAN) != (FLAG_IN_FREE | FLAG_IN_CLEAN)
                || self.flags[i] & FLAG_CACHED != 0
                || self.cold[i].cached.is_some()
            {
                return Err(format!("block {idx} in clean_free has bad state"));
            }
        }

        let mut cached_free = 0u32;
        let mut prev = NIL;
        let mut cur = self.head;
        while cur != NIL {
            let i = cur as usize;
            if i >= n || seen_cached[i] || seen_clean[i] {
                return Err(format!("cached free queue cycle or bad index at {cur}"));
            }
            seen_cached[i] = true;
            if self.ref_count[i] != 0
                || self.flags[i] & FLAG_IN_FREE == 0
                || self.flags[i] & FLAG_IN_CLEAN != 0
                || self.flags[i] & FLAG_CACHED == 0
                || self.cold[i].cached.is_none()
            {
                return Err(format!(
                    "block {cur} in cached free queue with ref_count {} flags {:#x}",
                    self.ref_count[i], self.flags[i]
                ));
            }
            if self.cold[i].prev != prev {
                return Err(format!("block {cur} has broken prev link"));
            }
            cached_free += 1;
            prev = cur;
            cur = self.cold[i].next;
        }
        if prev != self.tail {
            return Err("cached free queue tail mismatch".into());
        }
        let total_free = self.clean_free.len() as u32 + cached_free;
        if total_free != self.free_len || cached_free != self.cached_free {
            return Err(format!(
                "free counters wrong: walked {total_free}/{cached_free}, recorded {}/{}",
                self.free_len, self.cached_free
            ));
        }

        if self.policy == EvictionPolicy::Lru {
            if !self.policy_queue.is_empty() {
                return Err("policy_queue must be empty under Lru".into());
            }
        } else {
            if self.policy_queue.len() != cached_free as usize {
                return Err(format!(
                    "policy_queue len {} != cached_free {cached_free}",
                    self.policy_queue.len()
                ));
            }
            for &(tier, hc, tick, idx) in &self.policy_queue {
                if !seen_cached[idx as usize] {
                    return Err(format!("policy_queue holds non-free-cached block {idx}"));
                }
                if self.policy_key(idx) != (tier, hc, tick, idx) {
                    return Err(format!("policy_queue key mismatch for block {idx}"));
                }
            }
        }

        let mut registered = 0u32;
        let mut by_cid = HashMap::new();
        let mut expected_children = vec![0u32; n];
        for i in 0..n {
            let is_free = seen_clean[i] || seen_cached[i];
            if (self.ref_count[i] == 0) != is_free
                || (self.flags[i] & FLAG_IN_FREE != 0) != is_free
                || (self.flags[i] & FLAG_IN_CLEAN != 0) != seen_clean[i]
                || (self.flags[i] & FLAG_CACHED != 0) != self.cold[i].cached.is_some()
            {
                return Err(format!(
                    "block {i}: ref_count {} flags {:#x} mismatch",
                    self.ref_count[i], self.flags[i]
                ));
            }
            if self.filled[i] > self.block_size {
                return Err(format!("block {i} overfilled"));
            }
            if let Some(tag) = self.cold[i].cached {
                registered += 1;
                if tag.cid == ROOT_CID || tag.cid >= self.next_cid {
                    return Err(format!("block {i} has invalid cid"));
                }
                let content = (tag.namespace, self.block_tokens(i as u32));
                if *by_cid.entry(tag.cid).or_insert(content) != content {
                    return Err(format!("cid {} names two different contents", tag.cid));
                }
                if block_hash(tag.namespace, tag.parent_cid, self.block_tokens(i as u32)) != tag.hash {
                    return Err(format!("block {i} hash does not match stored tokens"));
                }
                let pb = self.cold[i].parent_block;
                if pb != NIL {
                    let pu = pb as usize;
                    if self.generation[pu] == self.cold[i].parent_gen
                        && self.cold[pu].cached.is_some_and(|t| t.cid == tag.parent_cid)
                    {
                        expected_children[pu] += 1;
                    }
                }
                let mut b = *self
                    .index
                    .get(&tag.hash)
                    .ok_or(format!("block {i} not indexed"))?;
                let mut found = false;
                while b != NIL {
                    if b as usize == i {
                        found = true;
                        break;
                    }
                    b = self.cold[b as usize].bucket_next;
                }
                if !found {
                    return Err(format!("block {i} not reachable from its bucket"));
                }
            }
        }
        for (i, &exp) in expected_children.iter().enumerate() {
            if self.cold[i].cached.is_some() && self.cold[i].child_count != exp {
                return Err(format!(
                    "block {i}: child_count {} != actual {exp}",
                    self.cold[i].child_count
                ));
            }
        }
        if registered != self.registered {
            return Err(format!(
                "registered count {} != actual {registered}",
                self.registered
            ));
        }
        let mut indexed = 0u32;
        for (&h, &head) in &self.index {
            let mut b = head;
            while b != NIL {
                let tag = self.cold[b as usize]
                    .cached
                    .ok_or(format!("index entry points at uncached block {b}"))?;
                if tag.hash != h {
                    return Err(format!("block {b} in wrong bucket"));
                }
                indexed += 1;
                b = self.cold[b as usize].bucket_next;
            }
        }
        if indexed != registered {
            return Err(format!("index holds {indexed} entries, {registered} registered"));
        }
        let mut sib_count = 0u32;
        for (&fam, &head) in &self.children {
            let mut prev = NIL;
            let mut cur = head;
            while cur != NIL {
                let c = &self.cold[cur as usize];
                let tag = c
                    .cached
                    .ok_or(format!("children entry points at uncached block {cur}"))?;
                let want = subblock_hash(tag.namespace, tag.parent_cid, self.block_tokens(cur)[0]);
                if want != fam {
                    return Err(format!("block {cur} in wrong children bucket"));
                }
                if c.sibling_prev != prev {
                    return Err(format!("block {cur} has broken sibling_prev link"));
                }
                sib_count += 1;
                prev = cur;
                cur = c.sibling_next;
            }
        }
        if sib_count != registered {
            return Err(format!(
                "children holds {sib_count} entries, {registered} registered"
            ));
        }
        for (&cid, &idx) in &self.cid_to_block {
            if self.cold[idx as usize].cached.is_none_or(|t| t.cid != cid) {
                return Err(format!("cid_to_block maps {cid} to block {idx} with wrong tag"));
            }
        }
        for i in 0..n {
            let ridx = self.cold[i].run_idx;
            if ridx != NIL {
                let ru = ridx as usize;
                if ru >= self.runs.len() {
                    return Err(format!("block {i}: run_idx {ridx} out of bounds"));
                }
                let run = self.runs[ru]
                    .as_ref()
                    .ok_or_else(|| format!("block {i}: run_idx {ridx} points at empty slot"))?;
                if run.blocks.first().copied() != Some(i as u32) {
                    return Err(format!("block {i}: run_idx {ridx} root mismatch"));
                }
                if self.cold[i].cached.is_none() {
                    return Err(format!("uncached block {i} holds run_idx {ridx}"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(base: u32, bs: u32) -> Vec<u32> {
        (base..base + bs).collect()
    }

    #[test]
    fn alloc_until_exhausted_then_none() {
        let mut p = BlockPool::new(3, 4);
        let a: Vec<_> = (0..3).map(|_| p.alloc_fresh().unwrap()).collect();
        assert!(p.alloc_fresh().is_none());
        assert_eq!(p.num_free(), 0);
        for f in &a {
            p.decref(f.id);
        }
        assert_eq!(p.num_free(), 3);
        p.check_invariants().unwrap();
    }

    #[test]
    fn generation_detects_stale_handle() {
        let mut p = BlockPool::new(1, 4);
        let a = p.alloc_fresh().unwrap().id;
        p.decref(a);
        let b = p.alloc_fresh().unwrap().id;
        assert_eq!(a.index(), b.index());
        assert!(!p.is_live(a));
        assert!(p.is_live(b));
    }

    #[test]
    #[should_panic(expected = "stale")]
    fn decref_stale_panics() {
        let mut p = BlockPool::new(1, 4);
        let a = p.alloc_fresh().unwrap().id;
        p.decref(a);
        let _b = p.alloc_fresh().unwrap();
        p.decref(a);
    }

    #[test]
    #[should_panic(expected = "underflow")]
    fn double_free_panics() {
        let mut p = BlockPool::new(2, 4);
        let a = p.alloc_fresh().unwrap().id;
        p.decref(a);
        p.decref(a);
    }

    #[test]
    fn clean_blocks_used_before_cached_ones() {
        let mut p = BlockPool::new(2, 4);
        let a = p.alloc_fresh().unwrap().id;
        let cid = p.register(a.index(), 0, ROOT_CID, &toks(0, 4));
        p.decref(a);
        let b = p.alloc_fresh().unwrap();
        assert!(!b.evicted);
        assert_ne!(b.id.index(), a.index());
        assert_eq!(p.lookup(0, ROOT_CID, &toks(0, 4)), Some((a.index(), cid)));
        let c = p.alloc_fresh().unwrap();
        assert!(c.evicted);
        assert_eq!(p.lookup(0, ROOT_CID, &toks(0, 4)), None);
        p.check_invariants().unwrap();
    }

    #[test]
    fn lookup_is_exact() {
        let mut p = BlockPool::new(4, 4);
        let a = p.alloc_fresh().unwrap().id;
        let cid = p.register(a.index(), 7, ROOT_CID, &toks(10, 4));
        assert!(p.lookup(7, ROOT_CID, &toks(10, 4)).is_some());
        assert!(
            p.lookup(8, ROOT_CID, &toks(10, 4)).is_none(),
            "namespace must match"
        );
        assert!(p.lookup(7, cid, &toks(10, 4)).is_none(), "parent must match");
        assert!(p.lookup(7, ROOT_CID, &toks(11, 4)).is_none(), "tokens must match");
    }

    #[test]
    fn duplicate_register_returns_canonical_cid() {
        let mut p = BlockPool::new(4, 2);
        let a = p.alloc_fresh().unwrap().id;
        let b = p.alloc_fresh().unwrap().id;
        let ca = p.register(a.index(), 0, ROOT_CID, &[1, 2]);
        let cb = p.register(b.index(), 0, ROOT_CID, &[1, 2]);
        assert_eq!(ca, cb);
        assert!(!p.is_cached(b.index()));
        assert_eq!(p.num_registered(), 1);
        p.check_invariants().unwrap();
    }

    #[test]
    fn revive_cached_free_block() {
        let mut p = BlockPool::new(2, 2);
        let a = p.alloc_fresh().unwrap().id;
        p.register(a.index(), 0, ROOT_CID, &[1, 2]);
        p.decref(a);
        assert_eq!(p.num_cached_free(), 1);
        let (i, _) = p.lookup(0, ROOT_CID, &[1, 2]).unwrap();
        assert!(p.incref(i));
        assert_eq!(p.num_free(), 1);
        assert_eq!(p.num_cached_free(), 0);
        assert!(p.is_live(a), "revived block keeps its generation: same content");
        p.check_invariants().unwrap();
    }

    #[test]
    fn eviction_is_lru_among_cached() {
        let mut p = BlockPool::new(3, 1);
        let ids: Vec<_> = (0..3).map(|_| p.alloc_fresh().unwrap().id).collect();
        for (k, id) in ids.iter().enumerate() {
            p.register(id.index(), 0, ROOT_CID, &[k as u32]);
        }
        // Free in order 2, 0, 1 → LRU order is 2, 0, 1.
        for &k in &[2usize, 0, 1] {
            p.decref(ids[k]);
        }
        assert_eq!(p.alloc_fresh().unwrap().id.index(), ids[2].index());
        assert_eq!(p.alloc_fresh().unwrap().id.index(), ids[0].index());
        assert!(p.lookup(0, ROOT_CID, &[1]).is_some());
        p.check_invariants().unwrap();
    }

    #[test]
    fn leaf_lru_evicts_child_before_older_parent() {
        let mut p = BlockPool::new(3, 1);
        p.set_eviction_policy(EvictionPolicy::LeafLru);
        let parent = p.alloc_fresh().unwrap().id;
        let child = p.alloc_fresh().unwrap().id;
        let pcid = p.register(parent.index(), 0, ROOT_CID, &[10]);
        let _ccid = p.register(child.index(), 0, pcid, &[20]);
        // Free parent first (older!), then child.
        p.decref(parent);
        p.decref(child);
        p.check_invariants().unwrap();
        let clean = p.alloc_fresh().unwrap();
        assert!(!clean.evicted);
        // Under LeafLru, child (leaf) must be evicted before older parent.
        let v = p.alloc_fresh().unwrap();
        assert!(v.evicted);
        assert_eq!(v.id.index(), child.index());
        assert!(p.lookup(0, ROOT_CID, &[10]).is_some());
        p.check_invariants().unwrap();
    }

    #[test]
    fn clear_cached_free_drops_only_free_blocks() {
        let mut p = BlockPool::new(3, 1);
        let a = p.alloc_fresh().unwrap().id;
        let b = p.alloc_fresh().unwrap().id;
        p.register(a.index(), 0, ROOT_CID, &[1]);
        p.register(b.index(), 0, ROOT_CID, &[2]);
        p.decref(a);
        assert_eq!(p.clear_cached_free(), 1);
        assert!(p.lookup(0, ROOT_CID, &[1]).is_none());
        assert!(p.lookup(0, ROOT_CID, &[2]).is_some());
        p.check_invariants().unwrap();
    }

    #[test]
    fn reclaim_orphans_clears_unreachable_children() {
        let mut p = BlockPool::new(4, 1);
        let a = p.alloc_fresh().unwrap().id;
        let b = p.alloc_fresh().unwrap().id;
        let c = p.alloc_fresh().unwrap().id;
        let ca = p.register(a.index(), 0, ROOT_CID, &[1]);
        let cb = p.register(b.index(), 0, ca, &[2]);
        let _cc = p.register(c.index(), 0, cb, &[3]);
        // Release parent first so LRU evicts parent `a`, leaving `b` -> `c` orphaned.
        p.decref(a);
        p.decref(b);
        p.decref(c);
        let d = p.alloc_fresh().unwrap();
        assert!(!d.evicted);
        let e = p.alloc_fresh().unwrap();
        assert!(e.evicted);
        assert_eq!(e.id.index(), a.index());
        assert_eq!(p.reclaim_orphans(), 2);
        assert_eq!(p.num_cached_free(), 0);
        assert_eq!(p.num_free(), 2);
        p.check_invariants().unwrap();
    }
}
