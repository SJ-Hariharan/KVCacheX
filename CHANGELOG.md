# Changelog

Short form. Details, evidence and migration notes for 0.2.0 and earlier are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

## 2.0.0 (branch `kvx/v2`, 2027-01-01)

> **Correction (2 January 2027).** Several numbers in this section are overstated or have no committed log. See "Measured Results" in the [README](README.md):
> - **16.35×, 11.97× and 5.13×** compare with an old baseline run. On the same day and machine, prefix hits and forks are about 4× to 5× faster and appends about 2.5×.
>   "42 ns" and "41 ns" are one tick of the M1's clock.
> - **Attention speedups (up to 31.9×)** are against KVCacheX's own slow reference loop `attend`, not against another engine.
> - **3.96 GiB/s "cold restore"** reads back 32 MiB that the same process has just written, so it probably measures memory and not the disk.
> - **All NVIDIA L4 and Intel Xeon numbers** are unverified: no raw logs are committed.
> - **Compaction** (`compact_heavy_hitter`, `compact_sliding_window`) was part of this version and has been removed, because it gave wrong output and could panic.

### Removed
- H2O/SnapKV and sliding-window compaction (`compact_heavy_hitter`, `compact_sliding_window`): it gave wrong output in MiniInfer and could panic with prefix caching.

### Added
- **SoA metadata engine & zero-alloc hot paths**: Structure-of-Arrays `BlockPool` with batch clean free
  stack, generational `SeqSlot` slab, recycled copy-on-write `CowVec<T>` tables, epoch-validated
  `PrefixRun` radix run cache, and O(1) first-token sub-block prefix reuse (**28.69 B/cached-token**
  metadata, **16.35×** faster 64-block prefix hits, **11.97×** faster `fork`, **5.13×** faster decode append).
- **Three new convert-once bit-exact CPU KV formats** (7 total): `StorageFormat::Fp8E4M3` (OCP E4M3FN),
  `StorageFormat::Int4` (exhaustive `2^23` bit-idempotent scale), and `StorageFormat::TurboInt4`
  (QuaRot/TurboQuant Walsh-Hadamard rotated 4-bit KV: **7.53×** compression, **4.1×** lower outlier RMSE,
  zero inverse transform in attention), plus `BlockOrder::{Nhd, Hnd}`.
- **3-tier storage & live swap**: async segmented `DiskTier` (FIPS 180-4 SHA-256 manifest, 128-bit record
  checksums, `0600` permissions, multi-process lockfile, **3.23 GiB/s** write / **3.96 GiB/s** 4-thread
  cold restore) and `SwapTier` (`swap_out` / `swap_in` of active sequences including partial tails).
- **Serving & context-management primitives**: `EvictionPolicy::{Lru, LeafLru, PriorityLeafLru, ScanResistant}`,
  `reclaim_orphans`, `pin_prefix`/`unpin_prefix`, `score_blocks`,
  StreamingLLM `sink_tokens`, Gemma `logit_softcap`, speculative draft rollback & multi-branch trees,
  `PagedBatchPlan` (FlashInfer CSR + vLLM dense), and hybrid SWA / DeepSeek MLA `kvx estimate --hybrid`.
- **Cross-platform hardware SIMD & `AttendPool`**: zero-`unsafe` persistent `AttendPool` workers plus
  opt-in `--features simd` (`aarch64` NEON + `fcvtl`/`fcvtn` and runtime-dispatched `x86_64`
  `AVX2 + FMA + F16C` across all quantized/half/float kernels; up to **30.85×** on Apple M1 and
  **31.91×** on Intel Xeon).
- **Cache-line-padded multi-threaded scaling**: 64-byte padded `ShardedCacheManager` (**91.7M ops/s / 10.0×**
  on M1 4t; **49.8M ops/s / 6.82×** on Xeon 8t) and per-block `RwLock` `ConcurrentPagedKvCache` (**5.82×** on Xeon 8t).
- **First-class `PagedQuantizedLlama` GGUF engine & production CUDA runtime (`integrations/candle`)**:
  zero-copy SIMD `Hnd` CPU attention, CUDA `Algorithm::SplitK` + opt-in Tensor-Core Flash Prefill +
  on-GPU `F32`/`F16`/`Int8` KV pools, `BatchDecoder` (`kernel_batch.cu`), and `kvx-candle gguf-bench`.
  Run on real `Llama-3.2-1B-Instruct-Q8_0.gguf` and `Llama-3.2-3B-Instruct-Q4_K_M.gguf` across
  Apple M1 (**8.9×–12.9×** warm TTFT, **+62% to 2.04×** faster decode) and NVIDIA L4 (**13.83×** warm TTFT,
  `12 ms` vs `166 ms`, **+36.4%** faster decode, **637.3 GB/s** Split-K, **39.0×** Flash Prefill).

## 0.5 / Pre-v2 Unreleased History

### Changed (breaking)
- Int8 is a format of `CpuKvStorage` (`StorageFormat::Int8`). `QuantizedKvStorage` and its full-precision
  residual are gone: they kept recent blocks in f32 and quantized them later, so a prefix hit read other
  values than the request that computed them. Now every value is converted once, when written.
- The host offload tier of CPU storage keeps blocks in the storage's own format (int8: about a quarter of the
  previous memory) instead of f32. `KvStorage` gained `new_host_tier`, `export_block` and `import_block`,
  with defaults that go through f32 as before.
- `SlotsRef` has one variant per format; `StorageFormat::bytes_per_elem` became `vector_bytes(head_dim)`;
  the codec functions in `storage::format` were split into `check`, `encode_*` and `decode_*`.
- Int8 storage rejects values above 3.4e38, which would have decoded to infinity, and stores a head vector whose
  largest value is below 1.5e-36 as zero. Both rules hold for CPU storage and for CUDA writes from the host; the CUDA
  write kernels apply the second one.
- `PagedKvCache::set_identity` works once, and only before the first sequence. It also checks the identity's format.
- `SharedCacheManager::append_tokens` takes a function that carries out the block copies, and calls it while the manager is locked. If it
  fails or panics, the sequence is released.
- `NamespaceRegistry` is no longer `Clone`: two copies gave the same namespaces to different identities.
- `CacheManager::{set_record_evictions, take_evictions, prefix_chain, publish_restored}` and `EvictedBlock`, which only
  the host tier uses, are no longer public.
- The minimum Rust version is declared: 1.88.

### Fixed
- **Tenant isolation:** a second `set_identity` started a new registry that handed out the first one's namespaces again, so
  a request could hit another tenant's blocks, or blocks computed with old weights.
- **`SharedCacheManager::append_tokens` dropped the copy-on-write instructions** and returned their number instead of the
  documented length. A caller with its own storage never learned that it had to copy a shared tail block. The copies
  must happen before another thread can reuse the source block, so they now run under the lock.
- `write_range` over several blocks could store the first ones and then fail on a value the format cannot hold. It
  now checks everything first. CUDA f16 and int8 writes check K and V before copying either.
- `new_cpu_with_format` and `with_storage` return an error instead of panicking for a zero block size and for sizes that no `Vec`
  can hold.
- The host tier: a prompt longer than the tier keeps its first blocks, and a large admission no longer rescans the
  protected entries for every block it evicts.
- CI and the pre-push hook run the core tests with debug assertions and overflow checks on.
- A prompt returning to a nearly full host tier: the blocks its admission evicted pushed its own entries out of the
  tier before they were restored. Those entries are now kept. (Results were correct, but recomputed.)

### Added
- `tests/stored_bits.rs`: random creates, appends, forks, copy-on-write, evictions and restores leave the stored
  bits of every position equal to a direct encoding of the write it came from, in all four formats, also through an f32
  tier whose transfers sometimes fail.
- CUDA storage can allocate f16 and int8 payload buffers (`CudaKvFormat`). Host slots go through the
  existing half and int8 codecs. Typed views: `device_pool`, `device_pool_mut`.
- Split-K attention over f16 and int8 pools (`KvPool`, `PagedAttention::forward_pool`). K/V are
  dequantized in registers as they load. The f32 kernel is unchanged.
- Device write kernels `PagedAttention::write_kv`: f16 uses round-to-nearest-even; int8 uses the
  int8-absmax-token-head rule of the host codec. `PagedKvCache::device_write_target` checks the
  positions and returns the block table.
- Paged flash prefill, opt-in via `PagedAttention::set_flash_prefill`: tensor cores (sm_75+, head_dim
  64/128) over K/V tiles read through the block table. Tiles are converted to f16 as they load, from
  any of the three formats, so results carry f16 rounding (about 2e-3 × max|V|).
- `kvx-format-bench` (kernel time only) and a `bench-formats` step in `run_gpu_validation.sh --full`.
- GPU evidence (Tesla T4, two MiniInfer sessions at c949b89, 2026-12-16): `kernel-gpu-tests` passed,
  including the f16/int8 write, attention, long-context (to 65,537 positions) and rejection tests, and
  so did the storage, Candle CUDA and real-model steps. CPU emulation of the kernel sources:
  `emu/emu_formats.cpp`, `emu/emu_flash.cpp`.

### Fixed
- `run_gpu_validation.sh --full` seemed to hang for 8-10 h in `bench-formats`. It was not a GPU hang.
  `kvx-format-bench` checked every row of each 512-row chunk against `reference::dense_attention`,
  whose P·V loop read V one strided column per output element. Both sessions advanced at the same
  rate, about 0.5 TFLOP of reference work per hour. Fixes:
  - The reference now reads V row by row and spreads its rows over threads. Values are unchanged,
    and a unit test compares against the old formulation.
  - The bench checks 64 spread rows of each 512-row chunk.
  - Every validation step now has a time limit (`KVX_STEP_TIMEOUT`, default 2400 s).

## 0.2.0 (release candidate, 2026-12-09; not yet tagged)

### Added
- Storage formats: `StorageFormat` f32 / f16 / bf16 for CPU storage, with exact byte accounting.
- `QuantizedKvStorage`: int8 K/V with one f32 scale per (token, head). CPU reference only.
- CPU paged attention, `PagedKvCache::attend`: prefill and decode, GQA/MQA, sliding window.
- Cache identity: `ModelIdentity`, `RequestIdentity` and `NamespaceRegistry`, which scope prefix reuse by
  model, tenant, adapter and salt.
- Host offload tier: `enable_host_tier`, `bytes_by_tier`, `TierStats`.
- `PagedKvCache::read_runs`: zero-copy K/V of a position range, one run per block, from a single
  block-table walk.
- CUDA paged attention: experimental split-K kernel (`Algorithm::SplitK`, opt-in). It handles contexts
  beyond the reference kernel's limit.
- GPU test suites, `scripts/run_gpu_validation.sh`, `GPU_VALIDATION.md`, and a CI job that compiles every
  CUDA path in a CUDA container (both paged-attention kernel sources through `nvcc --ptx`; no kernel is run).
- Public API documentation and the `engine_loop` example.

### Fixed
- Reference attention kernel: `MAX_CONTEXT` now counts static shared memory. It is 12,160 positions
  (documented as 12,288 before).
- `PagedKvCache`:
  - A copy-on-write copy failure poisons the cache even when the backend reports it as non-fatal.
  - Fatal read errors poison the cache.
  - Range arithmetic is overflow-checked.
- Candle integration:
  - Empty prompts are rejected.
  - Sequences are released after a failed prefill or decode step.
- `kvx`: `--help` works and unknown flags are rejected. `DType::Int8` is now separate from `Fp8`.
- Host tier: re-registering identical content under a new content id no longer orphans an entry.

### Changed
- `StorageError`, `CacheError`: new variants. Exhaustive matches outside the crate need new arms.
- `kvx-candle --attention` defaults to `paged` on CUDA (unchanged on the CPU).

### GPU evidence
- **Kaggle Tesla T4, 2026-12-11, commit `9baf876` (the release head, formal `--full`): PASS.**
  - Same test counts as below, including the split-K kernel tests (14/14 kernel GPU); real model 64/64.
  - Record with all step logs: `results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/`.
- **Kaggle Tesla T4, 2026-12-09, commit `e30eaca`:**
  - Kernel GPU tests: 14/14, including the split-K tests.
  - Split-K decode: 2.1–8.1× faster than the reference kernel.
  - This record was transcribed from notebook output, so it is not a formal record.
- **Kaggle Tesla T4, 2026-12-09, commit `92dd8a0` (formal `run_gpu_validation.sh --full`): PASS.**
  - Every test step passed; real model greedy tokens 64/64 equal; kernel worst max abs error 2.38e-6.
  - Record: `results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/` (summary files; see RELEASE_NOTES.md).
- One GPU model only, so split-K stays opt-in.

## 0.1.0 (2026-11-15)
- Core engine:
  - block pool;
  - exact prefix cache;
  - copy-on-write forks;
  - failure-atomic admission;
  - CPU storage and `PagedKvCache`;
  - optional CUDA storage (`cuda` feature).
- `kvx` CLI and simulator.
