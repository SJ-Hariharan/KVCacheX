//! # KVCacheX v2
//!
//! High-performance, bit-exact paged storage for the K/V tensors of Rust LLM engines:
//! fixed-size blocks with Structure-of-Arrays (SoA) metadata, generational sequence slab,
//! epoch-validated radix run cache, copy-on-write sharing (`fork`, `fork_at`, `truncate`,
//! `rollback`, speculative draft trees), collision-proof exact prefix caching, leaf-first /
//! priority / scan-resistant eviction, live sequence swap-out/swap-in, a 3-tier
//! Primary → Host → SHA-256 content-addressed persistent Disk hierarchy, six storage formats
//! (`f32`, `f16`, `bf16`, `fp8-e4m3`, `int8`, `int4`) in `Nhd` or `Hnd` order, zero-copy
//! SIMD-friendly & Split-K parallel CPU attention, fine-grained `ConcurrentPagedKvCache`,
//! and FlashInfer/vLLM execution plans.
//!
//! ```
//! use kvcachex::{CacheConfig, CacheManager};
//!
//! let mut m = CacheManager::new(CacheConfig { block_size: 4, num_blocks: 8, enable_prefix_caching: true });
//! let system_prompt: Vec<u32> = (0..8).collect();
//!
//! let a = m.create_sequence(0, &system_prompt).unwrap();
//! assert_eq!(a.cached_tokens, 0);
//! m.mark_computed(a.seq, system_prompt.len()).unwrap();
//!
//! let b = m.create_sequence(0, &system_prompt).unwrap();
//! assert_eq!(b.cached_tokens, 8);
//! assert_eq!(m.stats().used_blocks, 2);
//! m.check_invariants().unwrap();
//! ```

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_code))]
#![warn(missing_docs)]

// Compile and run the README's Rust examples as doctests (never part of a normal build).
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

pub mod attention;
pub mod baseline;
pub mod concurrent;
pub mod disk;
mod error;
pub mod geometry;
mod hash;
pub mod identity;
mod manager;
pub mod offload;
pub mod plan;
mod pool;
pub mod sha256;
mod shared;
#[cfg(feature = "simd")]
#[allow(unsafe_code)]
mod simd;
pub mod speculative;
mod stats;
pub mod storage;
pub mod swap;

pub use attention::{
    dense_reference_with_options, AttendPool, AttendScratch, AttentionOptions, AttentionParams,
    AttentionStats,
};
pub use concurrent::ConcurrentPagedKvCache;
/// The exact `cudarc` (=0.19.10) the CUDA backend is built on, for callers that need its device
/// buffer types (`CudaSlice`, `CudaView`) without adding a second, possibly different, version.
#[cfg(feature = "cuda-api")]
pub use cudarc;
pub use disk::{file_digest, DiskConfig, DiskStats, DiskTier, HandedOver};
pub use error::CacheError;
pub use geometry::{DType, HybridModelGeometry, LayerAttention, ModelGeometry};
pub use manager::{Admission, BlockCopy, CacheConfig, CacheManager, PinId, SeqId};
pub use plan::PagedBatchPlan;
pub use pool::{BlockId, BlockPool, EvictionPolicy, DEFAULT_PRIORITY};
pub use sha256::Sha256;
pub use shared::{ShardedAdmission, ShardedCacheManager, ShardedSeqId, SharedCacheManager};
pub use speculative::SpeculativeOutcome;
pub use stats::{CacheStats, Counters};
#[cfg(feature = "cuda-api")]
pub use storage::cuda::{
    CudaBuffers, CudaDeviceInfo, CudaKvFormat, CudaKvStorage, DevicePool, DevicePoolMut,
};
pub use storage::{
    BlockLayout, BlockOrder, BlockSource, CpuKvStorage, KvRun, KvStorage, PagedKvCache, Residency, SlotsRef,
    StorageError, StorageFormat,
};
pub use swap::{SwapStats, SwapTier, SwappedSeqId};
