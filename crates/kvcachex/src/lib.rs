//! # KVCacheX
//!
//! Paged storage for the K/V tensors of an LLM inference engine: fixed-size blocks, per-sequence block
//! tables, reference-counted sharing (fork and copy-on-write), exact prefix caching, LRU eviction and a
//! host offload tier. A value is converted to the storage format once, when it is written; sharing,
//! copying, evicting and restoring never change its bits.
//!
//! The crate manages **attention KV-cache memory**: the Key/Value tensors an inference engine
//! keeps per token. It is not API-level prompt caching.
//!
//! * [`geometry`]: per-token and per-block memory sizes for MHA, GQA and MQA models.
//! * [`BlockPool`]: block ownership, the free/LRU queue and the prefix index.
//! * [`CacheManager`]: sequence lifecycle (create, append, mark computed, fork, release).
//! * [`storage`]: tensor storage behind a trait: host memory (`f32`, `f16`, `bf16`, int8) and,
//!   with feature `cuda`, a CUDA device backend (`CudaKvStorage`: `f32`, `f16`, int8).
//! * [`offload`] and [`disk`]: tiers for blocks that left primary storage, in host memory and in files that
//!   survive a restart.
//! * [`attention`]: CPU reference paged attention (causal prefill/decode, GQA/MQA, sliding
//!   window) that reads K/V through the block table.
//! * [`baseline`]: a contiguous reservation allocator used as the comparison baseline.
//!
//! ```
//! use kvcachex::{CacheConfig, CacheManager};
//!
//! let mut m = CacheManager::new(CacheConfig { block_size: 4, num_blocks: 8, enable_prefix_caching: true });
//! let system_prompt: Vec<u32> = (0..8).collect();
//!
//! let a = m.create_sequence(0, &system_prompt).unwrap();
//! assert_eq!(a.cached_tokens, 0);
//! m.mark_computed(a.seq, system_prompt.len()).unwrap(); // engine wrote the KV
//!
//! let b = m.create_sequence(0, &system_prompt).unwrap();
//! assert_eq!(b.cached_tokens, 8);                       // both blocks shared
//! assert_eq!(m.stats().used_blocks, 2);
//! m.check_invariants().unwrap();
//! ```

#![warn(missing_docs)]

// Compile and run the README's Rust examples as doctests (never part of a normal build).
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

pub mod attention;
pub mod baseline;
pub mod disk;
mod error;
pub mod geometry;
mod hash;
pub mod identity;
mod manager;
pub mod offload;
mod pool;
mod shared;
mod stats;
pub mod storage;

pub use attention::{AttentionParams, AttentionStats};
/// The exact `cudarc` (=0.19.10) the CUDA backend is built on, for callers that need its device
/// buffer types (`CudaSlice`, `CudaView`) without adding a second, possibly different, version.
#[cfg(feature = "cuda-api")]
pub use cudarc;
pub use error::CacheError;
pub use geometry::{DType, ModelGeometry};
pub use manager::{Admission, BlockCopy, CacheConfig, CacheManager, SeqId};
pub use pool::{BlockId, BlockPool};
pub use shared::SharedCacheManager;
pub use stats::{CacheStats, Counters};
#[cfg(feature = "cuda-api")]
pub use storage::cuda::{
    CudaBuffers, CudaDeviceInfo, CudaKvFormat, CudaKvStorage, DevicePool, DevicePoolMut,
};
pub use storage::{
    BlockLayout, BlockSource, CpuKvStorage, KvRun, KvStorage, PagedKvCache, Residency, SlotsRef,
    StorageError, StorageFormat,
};
