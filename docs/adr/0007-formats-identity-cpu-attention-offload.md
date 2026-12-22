# ADR-0007: storage formats, cache identity, CPU paged attention, int8 KV and a host tier

Status: accepted (2026-12-01). Implemented on branch `kvx/coherent-system`. The int8 parts of decisions 1 and 4 were
replaced by [ADR-0008](0008-convert-once-int8-storage.md).

## Context

After ADR-0006 the system had a tested metadata core, f32 CPU and CUDA storage, and an f32 CUDA paged-attention
kernel. Four things were missing: real low-precision storage (`DType` sized only estimates), an explicit
statement of when two requests may share KV, a CPU reference for paged attention in the library itself, and any
handling of evicted prefixes other than dropping them.

## Decisions

1. **The API stays `f32`; the physical format is per backend.** `KvStorage` gains `format()` and
   `storage_bytes()`, both with defaults, so existing backends compile unchanged. `CpuKvStorage` stores
   F32/F16/BF16 with hand-written round-to-nearest-even conversions, tested exhaustively over all 65,536 half
   patterns. They are *checked*: a finite value that would overflow is rejected and nothing is written.
   Quantized formats are **not** `StorageFormat` variants. They carry scales and a residual policy, so they are a
   separate backend. `BlockLayout` is unchanged (still element-based), so struct-literal users don't break.
   Alternative rejected: making `KvStorage` generic over an element type. That would ripple through every
   caller and the CUDA kernel for no gain on the CPU.
2. **Identity = fixed model part + interned request part.** `ModelIdentity` is checked against the storage
   layout. `RequestIdentity { tenant, adapter, salt }` is interned through an exact map into namespaces at
   or above 2^63, and raw namespaces in that range are refused. Alternative rejected: hashing the identity
   into the namespace, because a 64-bit collision would silently share KV across tenants.
3. **CPU paged attention walks the block table with an online softmax**: one storage read per block run, shared
   by all queries and heads, with O(block) scratch. It goes through `read_slots_into`, so it works on every
   backend and format. It is the reference that other backends are compared against, not a tuned kernel.
4. **Int8 = per (token, head) absmax for K and V, plus an f32 residual of unsealed blocks.** Per-token scales
   let a slot be encoded on write, which matches paging (no cross-token groups that straddle blocks). The
   residual is bounded (`residual_blocks`); when it is full, the least recently written block is sealed early.
   This is *not* KIVI (its per-channel keys are not implemented), and the docs say so.
5. **Host tier keyed exactly, restored under the original content id.** The manager reports evictions,
   and `PagedKvCache` copies them out within the same call, before any write or copy-on-write into the block.
   Restore writes into the new sequence's own blocks and then publishes them with the old cid
   (`publish_restored` → `register_with_cid`), so cached children of that block stay reachable. If the same
   content comes back under a new cid (it was recomputed while its copy sat in the tier), the newer entry
   replaces the older one. A benchmark run found this case: decoding identical tokens twice.

## Consequences

- `StorageError` gained `Unrepresentable` and `Unsupported`; `CacheError` gained `Identity`. Exhaustive
  matches on these enums outside the crate need new arms (see RELEASE_NOTES migration notes).
- (As of 0.2; f16 and int8 came to CUDA later, see the CHANGELOG.) CUDA is unchanged: f32 only, and the CUDA engine rejects other formats. The host tier works over
  `CudaKvStorage` through the generic trait (D2H offload, H2D restore). A randomized GPU test
  exists; it first passed on a T4 on 2026-12-11.
- Not done, by design: f16/bf16/int8 CUDA kernels, asynchronous or pinned-memory transfers, disk/remote tiers,
  priority/LFU eviction (no trace shows LRU losing), and a radix tree.
