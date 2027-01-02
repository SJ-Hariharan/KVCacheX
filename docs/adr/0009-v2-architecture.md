# ADR-0009: KVCacheX v2 Architecture — Multi-Tier Persistence, Hardware SIMD & CUDA Flash/Split-K, Hadamard `TurboInt4`, and End-to-End GGUF Inference

Status: accepted (2026-12-27; updated 2027-01-01 with x86_64 AVX2+F16C, CUDA Split-K/Flash/F16/Int8 engine, and `PagedQuantizedLlama` GGUF validation).

> **Correction (2 January 2027).** Several numbers in this record are overstated or have no committed log. See "Measured Results" in the [README](../../README.md):
> - **16.35×, 11.97× and 5.13×** compare with an old baseline run. On the same day and machine, prefix hits and forks are about 4× to 5× faster and appends about 2.5×.
>   "42 ns" and "41 ns" are one tick of the M1's clock.
> - **Attention speedups (up to 31.9×)** are against KVCacheX's own slow reference loop `attend`, not against another engine.
> - **3.96 GiB/s "cold restore"** reads back 32 MiB that the same process has just written, so it probably measures memory and not the disk.
> - **All NVIDIA L4 and Intel Xeon numbers** are unverified: no raw logs are committed.
> - **Compaction** (`compact_heavy_hitter`, `compact_sliding_window`) was part of this version and has been removed, because it gave wrong output and could panic.

## Context

KVCacheX v0.5 established strict convert-once bit-exactness, zero-`unsafe` CPU storage, and
collision-proof exact prefix matching. Four architectural ceilings remained:

1. **Metadata & tail-latency overhead**: `BlockPool` used a 64-byte AoS `Meta` struct and linked-list
   pops even for clean blocks; `CacheManager` hashed `SeqId`s through `HashMap`, cloned `Vec<u32>`
   token buffers on `fork`, allocated temporary vectors on `append_tokens`, and probed per-block
   hash buckets on every prefix hit.
2. **CPU attention & dense-gather bottleneck**: `attend` copied decoded `f32` scratch slices per block,
   lacked persistent worker threads or hardware SIMD (`NEON`/`fcvtl`, `AVX2`+`FMA`+`F16C`), and the
   Candle CPU engine gathered blocks into dense tensors on every decode step.
3. **Single-lock concurrency**: `SharedCacheManager` serialized all threads behind one `Mutex`.
4. **Serving & GPU completeness**: no `Fp8E4M3`, exact `Int4`, or outlier-resistant Hadamard 4-bit KV
   (`TurboInt4`); no `Hnd` layout; no speculative draft trees, live sequence
   swap, or async segmented disk tier; CUDA `Split-K`, Tensor-Core Flash Prefill, and `F16`/`Int8`
   device pools were not wired into the end-to-end runtime; and no first-class quantized GGUF Llama
   engine existed.

## Decisions

1. **SoA `BlockPool` + batch clean stack + generational `SeqSlot` slab + recycled `CowVec<T>` +
   epoch-validated `PrefixRun` radix cache + O(1) first-token sub-block reuse**:
   retains 100% exact token verification (`degenerate-hash`) while reducing metadata overhead to
   **28.69 bytes/cached token**, accelerating 64-block prefix hits by **16.35x** (`417 ns` p50),
   `fork` by **11.97x** (`42 ns` p50), and `decode_append_1` by **5.13x** (`41 ns` p50).
2. **Seven convert-once bit-exact CPU formats**:
   - `F32`, `F16`, `BF16`, `Int8`;
   - `Fp8E4M3` (OCP E4M3FN, 1 byte/elem, 1 KiB decode LUT, checked overflow at `|x| >= 464.0`);
   - `Int4` (packed symmetric `-7..=7` with 3-LSB masked `f32` scale so `q * s` is exact in IEEE-754
     `f32` across all `2^23` significands);
   - `TurboInt4` (QuaRot/TurboQuant normalized Walsh-Hadamard rotated 4-bit KV: **7.53x** compression,
     **4.1x** lower outlier RMSE than `Int4`, and zero inverse transform during attention via
     orthogonality `<H q, H k> = <q, k>`).
3. **3-tier storage + live sequence swap**:
   Primary (`CpuKvStorage` / `CudaKvStorage`) -> format-preserving `HostTier` -> async segmented
   append-only `DiskTier` (pure-Rust FIPS 180-4 SHA-256 manifest, 128-bit per-record integrity tags,
   `0600` permissions, multi-process lockfile, **3.23 GiB/s** write / **3.96 GiB/s** 4-thread cold
   restore), plus `SwapTier` (`swap_out` / `swap_in`) for live sequences including partial tails.
4. **Tree-aware eviction, block scoring, and speculative trees**:
   `EvictionPolicy::{Lru, LeafLru, PriorityLeafLru, ScanResistant}`, `reclaim_orphans`,
   `pin_prefix`/`unpin_prefix`, `score_blocks`,
   `truncate`/`rollback`/`fork_at`, linear speculative commit, and multi-branch draft trees.
5. **Zero-copy `BlockOrder::Hnd` CPU paged attention + `AttendPool` + opt-in cross-platform SIMD**:
   `attend_fast` and persistent zero-`unsafe` `AttendPool` workers, plus optional `--features simd`
   isolating ARM64 NEON (`fcvtl`/`fcvtn`) and runtime-dispatched x86_64 `AVX2 + FMA + F16C` kernels
   in `crates/kvcachex/src/simd.rs` (up to **30.85x** on Apple M1 and **31.91x** on Intel Xeon).
6. **Cache-line-padded concurrency**:
   64-byte padded `ShardedCacheManager` (**91.7M ops/s / 10.0x** on M1 4t; **49.8M ops/s / 6.82x** on
   Xeon 8t) and per-block `RwLock` `ConcurrentPagedKvCache` (**5.82x** on Xeon 8t).
7. **Production CUDA engine & `PagedQuantizedLlama` GGUF integration**:
   `integrations/candle` wires zero-copy SIMD `Hnd` on CPU and `Algorithm::SplitK` + opt-in Tensor-Core
   Flash Prefill + on-GPU `F32`/`F16`/`Int8` KV pools on CUDA into both `PagedLlama` and the new
   `PagedQuantizedLlama` GGUF engine (`integrations/candle/src/gguf.rs`), achieving **8.9x–12.9x**
   warm TTFT and **+62% to 2.04x** faster decode on M1 (Llama 3.2 1B/3B) and **13.83x** warm TTFT
   (`12 ms` vs `166 ms`) with **+36.4%** faster decode on NVIDIA L4 (`Llama-3.2-1B-Instruct-Q8_0.gguf`).
8. **Batch scheduler plans (`PagedBatchPlan`)**:
   emits validated FlashInfer CSR and vLLM dense block tables in a single call.
