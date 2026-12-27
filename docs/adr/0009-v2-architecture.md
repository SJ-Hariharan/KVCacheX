# ADR-0009: KVCacheX v2 Architecture — 10x+ Engine Performance, 3-Tier Persistence, and Next-Gen Serving Primitives

Status: accepted (2026-12-27).

## Context

KVCacheX v0.5 established strict convert-once bit-exactness, zero-`unsafe` CPU storage, and
collision-proof exact prefix matching. However, benchmarks showed four bottlenecks:

1. **Metadata overhead**: `BlockPool` used a 64-byte AoS `Meta` struct and doubly linked list
   even for clean blocks; `CacheManager` hashed `SeqId`s through `HashMap` on every call,
   cloned full `Vec<u32>` token vectors on `fork`, allocated a `touched` `Vec` on every
   `append_tokens`, and ran per-block hashing + hash-table probes on every prefix hit.
2. **CPU attention overhead**: `attend` copied decoded `f32` scratch buffers on every block
   run and processed single-threaded scalar loops.
3. **Coarse concurrency**: `SharedCacheManager` wrapped metadata in a single `Mutex`, causing
   throughput collapse as threads scaled from 1 to 8.
4. **Missing serving-system capabilities**: no FP8 E4M3 / packed Int4 formats, no `Hnd`
   block order, no leaf-first/priority/scan-resistant eviction, no prefix pinning, no
   truncate/rollback/speculative decoding, no live sequence swap, no persistent disk tier,
   and no FlashInfer/vLLM batch plan generation.

## Decision

1. **SoA `BlockPool` + clean free stack + generational `SeqSlot` slab + `Arc<Vec<u32>>` COW
   tokens + epoch-validated radix run cache**: retains 100% exact token verification and
   collision immunity (`degenerate-hash`) while accelerating prefix hits, forks, and decode
   appends dramatically.
2. **Two new convert-once bit-exact formats**:
   - `StorageFormat::Fp8E4M3` (OCP E4M3FN, 1 byte/elem, 1 KiB LUT, checked overflow at `|x| >= 464.0`).
   - `StorageFormat::Int4` (packed symmetric `-7..=7`, 2 values/byte, 1 `f32` scale per head
     vector with bottom 3 mantissa bits masked so `q * s` is exact in IEEE-754 `f32` and
     decode/re-encode is bit-for-bit idempotent across all `2^23` significands).
3. **3-tier hierarchy + live swap**: Primary -> Host RAM -> pure-Rust FIPS 180-4 SHA-256
   content-addressed Disk tier with manifest checking, atomic `.tmp` + `sync_all` + `rename`
   writes, cold-restart index reload, and tamper rejection. Active sequences (including partial
   tails and uncomputed slots) can swap out/in via `SwapTier`.
4. **Prefix-tree-aware eviction & speculative primitives**: `EvictionPolicy::{Lru, LeafLru,
   PriorityLeafLru, ScanResistant}`, `reclaim_orphans`, `pin_prefix`/`unpin_prefix`, `truncate`,
   `rollback`, `fork_at`, `compact_sliding_window`, linear speculative commit, and multi-branch
   draft trees.
5. **Fast zero-copy & Split-K parallel CPU attention**: `attend_fast` (KV-head outer, 4-way
   unrolled auto-vectorizable kernels, LUTs, fused int8/int4 scales, reusable `AttendScratch`),
   `attend_parallel` (head-parallel or Split-K online-softmax reduction), `attend_batch`, plus
   StreamingLLM `sink_tokens` and Gemma `logit_softcap`.
6. **Fine-grained `ConcurrentPagedKvCache`**: `RwLock<CacheManager>` + per-block
   `RwLock<CpuKvStorage>` for lock-free-of-writers concurrent reads and parallel disjoint
   writes, all under `unsafe_code = "forbid"`.
7. **`PagedBatchPlan`**: emits FlashInfer CSR and vLLM dense block tables in one validated call.
