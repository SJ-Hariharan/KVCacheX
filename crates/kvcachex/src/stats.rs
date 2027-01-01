//! Counters and point-in-time statistics.

/// Monotonic counters, updated by the manager on every operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counters {
    /// Sequences successfully created.
    pub sequences_created: u64,
    /// Sequences released.
    pub sequences_released: u64,
    /// Sequences forked.
    pub forks: u64,
    /// Blocks handed out fresh (includes copy-on-write targets).
    pub blocks_allocated: u64,
    /// Operations rejected for lack of blocks.
    pub allocation_failures: u64,
    /// Cached blocks whose content was dropped to satisfy an allocation.
    pub evictions: u64,
    /// Full prompt blocks looked up in the prefix cache.
    pub prefix_query_blocks: u64,
    /// Of those, blocks served from the cache.
    pub prefix_hit_blocks: u64,
    /// Hits that revived a block from the free queue (ref_count was 0).
    pub prefix_revived_blocks: u64,
    /// Prompt tokens whose KV was found in the cache.
    pub prefix_hit_tokens: u64,
    /// Prompt tokens whose KV were copied from the start of a cached block that diverges mid-block.
    pub partial_hit_tokens: u64,
    /// Prompt tokens submitted.
    pub prompt_tokens: u64,
    /// Copy-on-write block copies performed.
    pub cow_copies: u64,
    /// Full blocks added to the prefix index.
    pub blocks_registered: u64,
    /// Sequence truncations / rollbacks performed.
    pub truncations: u64,
    /// Prefix pins created.
    pub pins: u64,
    /// Unreachable orphan cached blocks reclaimed.
    pub orphans_reclaimed: u64,
    /// Live sequences swapped out to host memory.
    pub swaps_out: u64,
    /// Live sequences swapped back in from host memory.
    pub swaps_in: u64,
    /// Speculative draft tokens accepted.
    pub speculative_accepted: u64,
    /// Speculative draft tokens rejected and rolled back.
    pub speculative_rejected: u64,
}

impl Counters {
    /// Fraction of queried full blocks found in the prefix cache (zero if none queried).
    pub fn prefix_hit_rate(&self) -> f64 {
        ratio(self.prefix_hit_blocks, self.prefix_query_blocks)
    }
    /// Fraction of prompt tokens served from the cache (whole blocks + sub-block starts).
    pub fn token_hit_rate(&self) -> f64 {
        ratio(
            self.prefix_hit_tokens + self.partial_hit_tokens,
            self.prompt_tokens,
        )
    }
    /// Fraction of speculative draft tokens accepted (zero if none evaluated).
    pub fn speculative_acceptance_rate(&self) -> f64 {
        ratio(
            self.speculative_accepted,
            self.speculative_accepted + self.speculative_rejected,
        )
    }
}

/// Snapshot of pool occupancy.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheStats {
    /// Token slots per physical block.
    pub block_size: u32,
    /// Physical block capacity.
    pub total_blocks: u32,
    /// Physical blocks currently referenced by sequences or pins.
    pub used_blocks: u32,
    /// Free blocks (clean + cached).
    pub free_blocks: u32,
    /// Free blocks still holding reusable prefix content.
    pub cached_free_blocks: u32,
    /// Blocks currently in the prefix index, whether used or free.
    pub registered_blocks: u32,
    /// Peak simultaneously used physical blocks.
    pub peak_used_blocks: u32,
    /// Number of live sequences.
    pub live_sequences: usize,
    /// Sum of sequence lengths (shared tokens counted once per sequence).
    pub logical_tokens: u64,
    /// Block-table entries across sequences (shared blocks counted once per sequence).
    pub logical_blocks: u64,
    /// Token slots holding data in used blocks (each physical block counted once).
    pub physical_tokens: u64,
    /// Per-operation counters accumulated by the manager.
    pub counters: Counters,
}

impl CacheStats {
    /// Share of used slots that hold no token: the paged allocator's only waste.
    pub fn internal_fragmentation(&self) -> f64 {
        let cap = self.used_blocks as u64 * self.block_size as u64;
        if cap == 0 {
            0.0
        } else {
            1.0 - ratio(self.physical_tokens, cap)
        }
    }
    /// Logical blocks per physical used block; > 1 means sharing saves memory.
    pub fn sharing_factor(&self) -> f64 {
        if self.used_blocks == 0 {
            1.0
        } else {
            self.logical_blocks as f64 / self.used_blocks as f64
        }
    }
    /// Fraction of physical block capacity currently in use.
    pub fn utilization(&self) -> f64 {
        ratio(self.used_blocks as u64, self.total_blocks as u64)
    }
}

fn ratio(a: u64, b: u64) -> f64 {
    if b == 0 {
        0.0
    } else {
        a as f64 / b as f64
    }
}
