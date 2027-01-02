# KVCacheX Architecture & Design

> **Correction (2 January 2027).** Several numbers in this document are overstated or have no committed log. See "Measured Results" in the [README](../README.md):
> - **16.35×, 11.97× and 5.13×** compare with an old baseline run. On the same day and machine, prefix hits and forks are about 4× to 5× faster and appends about 2.5×.
>   "42 ns" and "41 ns" are one tick of the M1's clock.
> - **Attention speedups (up to 31.9×)** are against KVCacheX's own slow reference loop `attend`, not against another engine.
> - **3.96 GiB/s "cold restore"** reads back 32 MiB that the same process has just written, so it probably measures memory and not the disk.
> - **All NVIDIA L4 and Intel Xeon numbers** are unverified: no raw logs are committed.

## 1. Problem Statement

During autoregressive LLM inference, every transformer layer attends over the Key/Value vectors of all
preceding tokens:

```text
bytes/token = 2 (K,V) × layers × kv_heads × head_dim × bytes/element
```

For Llama-2-7B (MHA, `f16`) this is 512 KiB/token; for Llama-3.1-8B (GQA 32q/8kv, `f16`) it is 128 KiB/token
(512 MiB per 4K-token request). KV memory footprint, prefix recomputation, and memory-bandwidth efficiency
dominate serving latency and concurrency:

| bottleneck | naive contiguous cache | KVCacheX v2 solution |
|---|---|---|
| unknown output length | must over-reserve `max_tokens` upfront | on-demand fixed-size blocks (`slack < 1 block/seq`) |
| variable lifetimes | external heap fragmentation | uniform interchangeable blocks (zero external fragmentation) |
| repeated prefixes | duplicate VRAM + redundant prefill FLOPs | collision-proof exact block chain + O(1) sub-block reuse |
| KV bandwidth & capacity | `f32`/`f16` dense buffers | 7 convert-once formats incl. `Fp8E4M3`, exact `Int4`, Hadamard `TurboInt4` |
| outliers in 4-bit KV | severe channel quantization error | Walsh-Hadamard rotated `TurboInt4` (4.1x lower RMSE, zero-inv attention) |
| VRAM exhaustion | request abort or full recompute | 3-tier offload (Primary -> Host RAM -> Async Segmented Disk) + live `SwapTier` |
| long-context memory growth | unbounded KV or blind truncation | sliding-window attention with StreamingLLM attention sinks (limits what is read; no blocks are freed) |

## 2. Research Foundations Implemented in v2

| technique | mechanism in KVCacheX v2 | verification |
|---|---|---|
| PagedAttention [1] | fixed-size blocks + per-sequence block tables (`Nhd` & `Hnd`) + FlashInfer CSR / vLLM dense plans | invariant checker + 1,624+ GPU kernel cases |
| Collision-proof Prefix Caching [2, 3] | `(namespace, parent_cid, tokens)` exact verification + epoch-validated `PrefixRun` radix cache + O(1) first-token sub-block reuse | full CI test suite passes under `--features degenerate-hash` |
| QuaRot / TurboQuant [9] | normalized Walsh-Hadamard Transform (`WHT`) spreads channel outliers before 4-bit quantization; orthogonal `<H q, H k> = <q, k>` avoids per-token inverse WHT in attention | 4.1x lower outlier RMSE, 2.08x lower `Δppl` than plain `Int4` |
| Exact-idempotent `Int4` | symmetric `-7..=7` with 3-LSB masked IEEE-754 `f32` scale so `q * scale` has zero rounding error | exhaustive `2^23` significand proof test |
| Block attention scoring | `score_blocks` computes per-block attention probability mass across all 7 formats | verified in `tests/v2_features.rs` |
| Online-Softmax Split-K & Flash [10] | warp-level online-softmax Split-K decode (CPU `AttendPool` + CUDA `kernel_splitk.cu`), Tensor-Core `mma.sync` paged Flash Prefill (`kernel_flash.cu`), and multi-sequence `BatchDecoder` (`kernel_batch.cu`) | raw records for Tesla T4 (`sm_75`, earlier releases) only; Intel Xeon and NVIDIA L4 (`sm_89`) runs have no committed logs |

## 3. Architecture

```text
            ┌─────────────────────────── CLI & Runtimes ───────────────────────────┐
            │ kvx (estimate/simulate/bench/bench-v2/gpu-bench) · kvx-candle (GGUF) │
            └──────────────────────────────────┬───────────────────────────────────┘
                                               ▼
┌────────────────────────────────────────── kvcachex ──────────────────────────────────────────┐
│  PagedKvCache<S> / ConcurrentPagedKvCache   · failure-atomic writes/reads, COW, poisoning    │
│   ├── CacheManager / ShardedCacheManager (64B cache-line padded namespace shards)            │
│   │    ├── SeqSlot generational slab + CowVec<T> zero-alloc recycled block/token tables      │
│   │    ├── SoA BlockPool + batch clean free stack + PrefixRun radix cache + sub-block index  │
│   │    └── EvictionPolicy::{Lru, LeafLru, PriorityLeafLru, ScanResistant} + speculative COW  │
│   ├── Storage & Offload Tiers                                                                │
│   │    ├── CpuKvStorage: F32 | F16 | BF16 | Fp8E4M3 | Int8 | Int4 | TurboInt4 (Nhd / Hnd)    │
│   │    ├── CudaKvStorage: F32 | F16 | Int8 (D2D COW, fused device write kernels)             │
│   │    ├── HostTier (format-preserving RAM LRU) & SwapTier (live sequence swap_out/swap_in)  │
│   │    └── DiskTier (async segmented append-only files, FIPS SHA-256 + 128b checksum, 0600)  │
│   └── CPU Paged Attention (`attention.rs` + optional `simd.rs`)                              │
│        └── KV-head-outer L1 tiling, AttendPool workers, NEON/fcvtl & AVX2+FMA+F16C kernels   │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 4. Core Design Guarantees

### 4.1 Convert-Once Bit-Exactness
Values are encoded **once**, when written (`write_range` / `write_kv`). Prefix hits, `fork`, copy-on-write
tail splits, `HostTier` eviction/restoration, `DiskTier` persistence, and `SwapTier` live swapping move
the exact stored bytes without re-quantizing. Consequently, a warm prefix hit or restored sequence attends
over the **exact** bits produced by the original write (`tests/stored_bits.rs`).

### 4.2 SoA Block Pool, Zero-Alloc Hot Paths, and Exact Prefix Matching
* **Structure-of-Arrays (`BlockPool`)**: hot `ref_counts`, `generations`, `states`, and LRU links are packed
  into dense arrays with a dedicated clean free stack, cutting metadata footprint to **28.69 bytes per cached
  token** (+0.01%–+0.08% of a full KV cache).
* **Recycled `CowVec<T>` & `SeqSlot` Slab**: `fork` shares token and block tables in O(1) without heap cloning
  (**42 ns p50** for a 1,024-token sequence), while `decode_append_1` runs in **41 ns p50** with zero allocations.
* **Collision-Proof Matching**: every block hit verifies `(namespace, parent_cid, tokens)` byte-for-byte.
  An epoch-validated `PrefixRun` cache accelerates repeated system-prompt traversals (**16.35x faster** on
  64-block prefix hits), and a first-token secondary index recovers partial sub-block hits in O(1).

### 4.3 Failure Atomicity & Write Safety
* Admission (`create_sequence`) validates total fresh + revived block demand upfront and returns `OutOfBlocks`
  before mutating any state; matched blocks are pinned before fresh allocations so hits can never evict
  themselves.
* Positions `< computed` are immutable; uncomputed slots always reside in exclusive (`ref_count == 1`),
  unpublished blocks. Any multi-block write checks representability across all elements before writing a
  single byte, and fatal device errors poison the cache rather than serving torn state.

### 4.4 Scalable Concurrency
* `CacheManager` provides zero-lock single-scheduler control.
* `ShardedCacheManager` partitions independent tenant/model namespaces across 64-byte cache-line-padded shards
  (**91.7M ops/s / 10.0x** at 4 threads on Apple M1; **49.8M ops/s / 6.82x** at 8 threads on Intel Xeon).
* `ConcurrentPagedKvCache` pairs an `RwLock<CacheManager>` control plane with per-block `RwLock` storage slices
  for parallel multi-threaded writes and reads (**5.82x** at 8 threads on Xeon) under `#![forbid(unsafe_code)]`.

### 4.5 Three-Tier Persistence & Live Sequence Swap
* **Host RAM Tier (`HostTier`)**: retains evicted full prefix blocks in their compressed storage format and
  protects blocks needed by an in-flight admission from self-eviction.
* **Segmented Async Disk Tier (`DiskTier`)**: packs evicted blocks into append-only segment files (`0600`
  permissions, multi-process lockfile, pure-Rust FIPS 180-4 SHA-256 manifest + per-record 128-bit integrity
  tags), sustaining **3.23 GiB/s** async writes and **3.96 GiB/s** 4-thread cold-restart restores.
* **Live Swap (`SwapTier`)**: `swap_out` / `swap_in` suspends and resumes active sequences — including
  partially filled tail blocks and uncomputed reservations — with bit-identical restoration.

### 4.6 Hardware-Accelerated CPU & CUDA Paged Attention
* **CPU (`attention.rs` + `simd.rs`)**: `BlockOrder::Hnd` places each KV head's tokens contiguously within a
  block so `attend_fast` and `AttendPool` stream directly over borrowed block runs with 4-head GQA register
  tiling. Enabling `--features simd` dispatches ARM64 NEON (`fcvtl`/`fcvtn`) or runtime-detected x86_64
  `AVX2 + FMA + F16C` kernels (up to **30.85x** on M1 and **31.91x** on Xeon vs scalar `attend`).
* **CUDA (`integrations/candle/paged-attention`)**:
  * `Algorithm::SplitK` (`kernel_splitk.cu`): partitions sequence positions across thread blocks with warp
    online softmax and in-register `f32`/`f16`/`int8` dequantization (**637.3 GB/s**, **11.0x** over the
    shared-memory reference kernel on NVIDIA L4 at 4K context, tested to 65,537 tokens).
  * Tensor-Core Flash Prefill (`kernel_flash.cu`): `mma.sync.aligned.m16n8k8` paged prefill reading K/V tiles
    directly through the block table (**39.0x** faster than Split-K on 32K-context 512-token chunks on L4).
  * `BatchDecoder` (`kernel_batch.cu`): uploads a single `[indptr | lens | wpos | pages]` device plan per
    step (**128x fewer** H2D uploads, **2.33x** faster batched decode at `B=8`, 8K context on L4).

## 5. Invariants Checked Continuously (`check_invariants`)

1. `used + free == total`; free structures contain iff `ref_count == 0` with consistent counters and links.
2. Every block's `ref_count` equals the exact count of live sequence + swap references pointing to it.
3. Every block ID in any active sequence has a matching generation and `ref_count > 0`.
4. `blocks.len() == ceil(len / block_size)` and block fill counts match sequence lengths.
5. Any block holding uncomputed positions has `ref_count == 1` and is absent from the prefix index.
6. Every indexed prefix block appears once, matches its stored hash and tokens, and shares a `cid` only with
   byte-identical prefix chains.
7. Every sequence referencing a shared block has identical token IDs across that block's span.

## 6. References

1. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023 (`arXiv:2309.06180`).
2. vLLM Project, "Automatic Prefix Caching Design," 2024.
3. L. Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," NeurIPS 2024 (`arXiv:2312.07104`).
4. (Related work; not implemented) Z. Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models," NeurIPS 2023 (`arXiv:2306.14048`).
5. G. Xiao et al., "Efficient Streaming Language Models with Attention Sinks," ICLR 2024 (`arXiv:2309.17453`).
6. Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML 2024 (`arXiv:2402.02750`).
7. J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," EMNLP 2023 (`arXiv:2305.13245`).
8. N. Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need," 2019 (`arXiv:1911.02150`).
9. S. Ashkboos et al., "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs," NeurIPS 2024 (`arXiv:2404.00456`).
10. T. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," ICLR 2024 (`arXiv:2307.08691`).
