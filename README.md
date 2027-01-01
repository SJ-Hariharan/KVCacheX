# KVCacheX v2

**Bit-exact, zero-`unsafe` by default (opt-in `--features simd` for ARM64 NEON/`fcvtl` and x86_64 AVX2+FMA+F16C), multi-tier paged KV-cache engine for Rust LLM runtimes — 16.4x faster prefix hits, up to 31.9x faster SIMD CPU paged attention, 13.8x faster warm GPU TTFT on Llama 3.2 GGUF, 3.96 GiB/s segmented disk restore, QuaRot/TurboQuant `TurboInt4`, and H2O/SnapKV heavy-hitter compaction.**

Made by [Hariharan S J](https://hariharansj.com).

Zero runtime dependencies on CPU. Default builds enforce `#![forbid(unsafe_code)]`; optional `--features simd` isolates `core::arch` NEON/`fcvtl`/`fcvtn` (`aarch64`) and runtime-dispatched AVX2+FMA+F16C (`x86_64`) in a single module with zero external dependencies. Every stored bit is converted **once** on write and verified under forced hash collisions (`--features degenerate-hash`).

## Why KVCacheX v2 Stands Out

| capability | vLLM | SGLang | TensorRT-LLM | LMCache | llama.cpp | **KVCacheX v2** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Convert-once bit-exact storage (tested) | no | no | no | no | no | **yes (all 7 formats)** |
| Hash-collision-proof exact prefix + O(1) sub-block reuse | SHA-256 | radix | radix | hash | none | **exact block + first-token sub-block (`degenerate-hash` CI)** |
| QuaRot / TurboQuant Hadamard-space `TurboInt4` | no | no | no | no | no | **yes (7.53x comp., 4.1x lower outlier RMSE, zero-inv attention)** |
| 4-bit exact-idempotent KV (`Int4`) | no | no | FP8/INT8 | no | lossy | **yes (exhaustive `2^23` proof)** |
| OCP FP8 E4M3FN KV | yes | yes | yes | no | no | **yes (1 KiB LUT, checked)** |
| `Nhd` + `Hnd` block orders | yes | yes | yes | yes | flat | **yes** |
| H2O / SnapKV heavy-hitter + StreamingLLM compaction | no | no | no | no | shift | **yes (`score_blocks` + `compact_heavy_hitter`)** |
| Leaf-first / priority / scan-resistant eviction | LRU | LRU | priority | LRU | shift | **all 4 policies + orphan GC** |
| Speculative draft rollback & branch trees | yes | yes | yes | no | limited | **yes (COW-safe)** |
| Live sequence `swap_out` / `swap_in` | yes | yes | no | no | no | **yes (partial tails + dedup)** |
| Async segmented identity-safe disk tier | no | no | yes | yes | file | **yes (3.2-3.9 GiB/s, tenant-safe, `0600`, multi-proc)** |
| Zero-copy SIMD & persistent-pool Split-K CPU attention | GPU only | GPU only | GPU only | no | GGML | **yes (`AttendPool` + opt-in NEON/`fcvtl`/AVX2)** |
| Fine-grained concurrent cache + sharded manager | Python | Python | C++ | Python | single | **yes (`ConcurrentPagedKvCache` + `ShardedCacheManager`)** |
| FlashInfer CSR + vLLM dense batch plans | vLLM | custom | TRT | no | no | **yes (`PagedBatchPlan`)** |
| Rust zero-dep, `forbid(unsafe_code)` default | no | no | no | no | no | **yes** |

## Architecture Overview

```text
┌─────────────────────────────────────── Serving & Model Layer ───────────────────────────────────────┐
│  integrations/candle (`kvcachex-candle`)                     Batch Export (`PagedBatchPlan`)        │
│   · PagedQuantizedLlama (GGUF Q8_0 / Q4_K_M Llama 3.x)        · FlashInfer CSR (`kv_indptr`, ...)   │
│   · PagedLlama (llama2.c / TinyStories checkpoints)           · vLLM dense (`block_tables`, ...)    │
└───────────────────────────┬─────────────────────────────────────────────────┬───────────────────────┘
                            ▼                                                 ▼
┌────────────────────────────────────────── Compute Kernels ──────────────────────────────────────────┐
│  CPU Paged Attention (`kvcachex::attention` + `simd`)   CUDA Paged Attention (`kvx-paged-attention`)│
│   · BlockOrder::Hnd zero-copy block-run traversal        · Split-K decode (f32/f16/int8, 637 GB/s)  │
│   · Persistent zero-unsafe AttendPool workers            · Tensor-Core mma.sync Flash Prefill (39x) │
│   · ARM64 NEON + fcvtl/fcvtn | x86_64 AVX2 + FMA + F16C  · BatchDecoder (1 plan upload / step)      │
│   · Zero-inverse Hadamard TurboInt4, sinks, softcap      · Fused device write_kv (f16 RNE, int8)    │
└───────────────────────────┬─────────────────────────────────────────────────┬───────────────────────┘
                            ▼                                                 ▼
┌────────────────────────────── Control Plane & 3-Tier Bit-Exact Storage ─────────────────────────────┐
│  Metadata & Concurrency                                 Convert-Once Multi-Tier Storage             │
│   · SoA BlockPool + batch clean stack + CowVec slab      · Primary: CpuKvStorage (7 formats)        │
│   · Exact hash-chain + PrefixRun radix + O(1) sub-block             CudaKvStorage (F32/F16/Int8)    │
│   · Eviction: Lru | LeafLru | PriorityLeafLru | ScanRes  · Tier 2:  HostTier (format-preserving)    │
│   · H2O/SnapKV compaction + speculative branch trees     · Tier 3:  Async Segmented SHA-256 Disk    │
│   · ShardedCacheManager (64B-padded) & ConcurrentCache   · Live:    SwapTier (swap_out / swap_in)   │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Real Measured Speedups (Apple M1, `--release`)

### 1. Metadata Latency vs v0.5 (`kvx bench --reps 10 --warmup 2`)

Powered by a Structure-of-Arrays (SoA) `BlockPool`, batch clean-stack allocation (zero cold cache misses), generational `SeqSlot` slab, `CowVec<T>` copy-on-write buffers with recycling, zero-alloc `mark_computed` / `append_tokens`, direct-indexed epoch-validated `PrefixRun` radix cache, and O(1) first-token sub-block reuse:

| operation | v0.5 p50 | v2 p50 | v0.5 mean | v2 mean | **speedup (mean)** |
|---|---:|---:|---:|---:|---:|
| `create_1088_hit1024` (64-block prefix hit) | 6,916 ns | **417 ns** | 7,439 ns | **455 ns** | **16.35x** |
| `fork_1024` (64 block refs, zero-copy `CowVec`) | 541 ns | **42 ns** | 718 ns | **60 ns** | **11.97x** |
| `decode_append_1` (append + `mark_computed`) | 209 ns | **41 ns** | 246 ns | **48 ns** | **5.13x** |
| `create_512_miss+prefix` | 750 ns | **292 ns** | 910 ns | **331 ns** | **2.75x** |
| `release_512+prefix` | 542 ns | **208 ns** | 646 ns | **236 ns** | **2.74x** |
| `create_512` (batch clean stack, zero cold misses) | — | **292 ns** | 583 ns | **344 ns** | **1.69x** |
| `SharedCacheManager` 1t batched | — | — | 2.99M ops/s | **32.35M ops/s** | **10.82x** |
| `SharedCacheManager` 1t per-op | — | — | 4.91M ops/s | **27.22M ops/s** | **5.54x** |
| `SharedCacheManager` 8t batched | — | — | 1.43M ops/s | **7.60M ops/s** | **5.31x** |

#### Namespace-Sharded Metadata Scaling (`ShardedCacheManager`, 8 shards, `kvx bench-v2`)

| threads | `SharedCacheManager` (Mutex) ops/s | `ShardedCacheManager` (8 shards) ops/s | **speedup vs Mutex** |
|---:|---:|---:|---:|
| 1 | 29.83M | **31.93M** | 1.07x |
| 2 | 23.21M | **54.14M** | **2.33x** |
| 4 | 6.90M | **37.47M** | **5.43x** |
| 8 | 7.17M | **15.79M** | **2.20x** |

### 2. CPU Paged Attention (`kvx bench-v2`, GQA 32q/8kv, `head_dim=128`, 1-token decode)

Using KV-head-outer L1 tiling, 4-head GQA fused register-tiled dot/axpy, branchless Cody-Waite `fast_exp4`, zero-stack-init scratch buffers, const-generic softcap hoisting, zero-inverse-transform Hadamard-space `TurboInt4`, persistent zero-`unsafe` `AttendPool` workers, and optional `--features simd` hardware NEON/`fcvtl`/`fcvtn` fused kernels:

#### Default Safe Rust (`#![forbid(unsafe_code)]`, ctx=2048)

| format | scalar `attend` | `attend_fast(Hnd)` | `par(4t)` | `pool(4t)` | **speedup (`pool`)** |
|---|---:|---:|---:|---:|---:|
| `turbo-int4` | 11,132.3 us | 3,066.9 us | 919.1 us | **875.0 us** | **12.72x** |
| `bf16` | 5,322.4 us | 2,939.1 us | 869.7 us | **784.4 us** | **6.79x** |
| `int8` | 5,354.2 us | 2,992.6 us | 868.0 us | **863.5 us** | **6.20x** |
| `int4` | 5,441.6 us | 3,076.7 us | 939.1 us | **877.3 us** | **6.20x** |
| `f32` | 5,379.4 us | 2,825.3 us | 860.4 us | **880.5 us** | **6.11x** |
| `fp8-e4m3` | 6,061.2 us | 3,748.2 us | 1,085.8 us | **1,064.2 us** | **5.70x** |
| `f16` | 6,985.2 us | 4,681.3 us | 1,385.4 us | **1,292.1 us** | **5.41x** |

#### With `--features simd` (ARM64 NEON + hardware `fcvtl`/`fcvtn`, zero external deps)

| format | ctx | scalar `attend` | `attend_fast(Hnd)` | `par(4t)` | `pool(4t)` | **speedup (`pool`)** |
|---|---:|---:|---:|---:|---:|---:|
| `turbo-int4` | 512 | 2,806.8 us | **324.2 us** (8.66x) | 174.0 us | **133.9 us** | **20.96x** |
| `f32` | 512 | 1,463.8 us | **298.0 us** (4.91x) | 161.6 us | **86.6 us** | **16.91x** |
| `bf16` | 512 | 1,331.8 us | **273.9 us** (4.86x) | 152.8 us | **83.0 us** | **16.05x** |
| `int8` | 512 | 1,348.0 us | **290.1 us** (4.65x) | 150.7 us | **86.9 us** | **15.51x** |
| `f16` | 512 | 1,328.2 us | **275.3 us** (4.82x) | 150.8 us | **88.1 us** | **15.08x** |
| `int4` | 512 | 1,358.2 us | **312.1 us** (4.35x) | 159.6 us | **99.3 us** | **13.67x** |
| `turbo-int4` | 2048 | 11,240.8 us | **1,259.9 us** (8.92x) | 422.5 us | **364.4 us** | **30.85x** |
| `int8` | 2048 | 5,284.6 us | **1,149.4 us** (4.60x) | 391.8 us | **313.2 us** | **16.87x** |
| `f16` | 2048 | 5,332.4 us | **1,143.8 us** (4.66x) | 382.8 us | **322.7 us** | **16.52x** |
| `bf16` | 2048 | 5,317.2 us | **1,097.5 us** (4.84x) | 371.6 us | **322.7 us** | **16.48x** |
| `int4` | 2048 | 5,436.7 us | **1,253.9 us** (4.34x) | 414.3 us | **350.5 us** | **15.51x** |
| `f32` | 2048 | 5,419.9 us | **1,361.7 us** (3.98x) | 596.5 us | **450.5 us** | **12.03x** |
| `fp8-e4m3` | 2048 | 6,031.9 us | 2,150.3 us (2.81x) | 644.5 us | **600.7 us** | **10.04x** |

### 3. Segmented Async Disk Tier Throughput (Append-Only Segments, Parallel 4t Restore)

Upgraded from `kvx/v0.6-persist` (ADR-0009) with zero-allocation bucket lookups, `Send + Sync` channels, all 7 formats, and `Nhd`/`Hnd` layout isolation:

- Persisted **32 blocks** (32.00 MiB) in **9.91 ms** (**3,227.9 MiB/s**, async segmented + 128-bit checksum)
- Cold restart reloaded **32 blocks** and restored **512 / 512 tokens** in **8.07 ms** (**3,963.5 MiB/s**, parallel 4t verified)

### 4. Outlier-Heavy LLM KV Accuracy (20x Channel Outliers: `Int4` vs QuaRot/TurboQuant `TurboInt4`)

| format | bytes / head-vec | compression vs F32 | max abs err | RMSE | cosine similarity |
|---|---:|---:|---:|---:|---:|
| `fp8-e4m3` | 128 | 4.00x | 0.003164 | 0.000958 | 0.99999977 |
| `int8` | 132 | 3.88x | 0.010286 | 0.002559 | 0.99999836 |
| `int4` | 68 | **7.53x** | 0.130610 | 0.036710 | 0.99966327 |
| **`turbo-int4`** | 68 | **7.53x** | **0.029913 (4.4x better)** | **0.009071 (4.1x better)** | **0.99997946** |

### 5. Uniform KV Compression & Attention Accuracy (`head_dim=128`, vs F32 reference)

| format | bytes / head-vec | compression vs F32 | max abs err | RMSE | cosine similarity | CPU | CUDA |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `f32` | 512 | 1.00x | 0.000000 | 0.000000 | 1.00000000 | yes | yes |
| `f16` | 256 | 2.00x | 0.000022 | 0.000007 | 0.99999998 | yes | yes |
| `bf16` | 256 | 2.00x | 0.000194 | 0.000058 | 0.99999872 | yes | no |
| `fp8-e4m3` | 128 | 4.00x | 0.003097 | 0.001019 | 0.99960785 | yes | no |
| `int8` | 132 | 3.88x | 0.000503 | 0.000159 | 0.99999047 | yes | yes |
| `int4` | 68 | **7.53x** | 0.010640 | 0.003036 | 0.99657594 | yes | no |
| `turbo-int4` | 68 | **7.53x** | 0.014922 | 0.004342 | 0.99299064 | yes | no |

### 6. Real End-to-End LLM Inference: Llama 3.2 1B & 3B GGUF (`kvx-candle gguf-bench`)

First-class `PagedQuantizedLlama` GGUF engine (`integrations/candle/src/gguf.rs`) benchmarked head-to-head against unmodified Native Candle (`candle_transformers::models::quantized_llama::ModelWeights`) on identical prompts (`Cold 512`, `Cold 1024`, `Warm 1024` with 960-token shared prefix, 16 greedy tokens):

#### 6a. NVIDIA L4 (24 GiB, Ada Lovelace `sm_89`) — `Llama-3.2-1B-Instruct-Q8_0.gguf`

| workload | engine / KV | TTFT | decode | KV pool | vs Native Candle |
|---|---|---:|---:|---:|---|
| Cold 512 | `candle-native` (`f32`) | 77 ms | 114.34 tok/s | 33 MiB | 1.00x |
| Cold 1,024 | `candle-native` (`f32`) | 168 ms | 104.14 tok/s | 65 MiB | 1.00x |
| Warm 1,024 | `candle-native` (`f32`) | 166 ms | 104.45 tok/s | 65 MiB | 1.00x |
| Cold 1,024 | **`kvcachex-prefix` (`f16` + Flash)** | **62 ms** | **138.31 tok/s** | **64 MiB** | **2.71x cold TTFT, +32.8% decode** |
| Warm 1,024 | **`kvcachex-prefix` (`f32` Split-K)** | **25 ms** | **141.81 tok/s** | 128 MiB | **6.64x warm TTFT, +35.8% decode, 100.0% agree** |
| Warm 1,024 | **`kvcachex-prefix` (`f16` + Flash)** | **12 ms** | **142.42 tok/s** | **64 MiB (2x)** | **13.83x warm TTFT (-92.8%), +36.4% decode** |
| Warm 1,024 | **`kvcachex-prefix` (`int8` + Flash)** | **12 ms** | **140.39 tok/s** | **34 MiB (3.8x)** | **13.83x warm TTFT (-92.8%), +34.4% decode** |

#### 6b. Apple M1 CPU (4 threads, zero-copy SIMD HND `attend_with_pool`) — `Llama-3.2-1B` (`Q8_0`) & `Llama-3.2-3B` (`Q4_K_M`)

| model | workload | `candle-native` | **`kvcachex-prefix` (`f32` / `f16` / `turbo-int4`)** | gain vs Native Candle |
|---|---|---:|---:|---|
| Llama 3.2 1B (`Q8_0`) | Warm 1,024 | 6.522 s TTFT · 18.32 tok/s | **0.731 s TTFT · 29.69 tok/s** (`f32`, 100% agree) · **31.93 tok/s** (`f16`) · **28.31 tok/s** (`turbo-int4`, 36 MiB KV) | **8.9x TTFT (-88.8%), +62% to +74% decode, 7.1x smaller KV** |
| Llama 3.2 3B (`Q4_K_M`) | Warm 1,024 | 45.378 s TTFT · 7.03 tok/s | **3.523 s TTFT · 14.33 tok/s** (`f32`, 100% agree) · **13.30 tok/s** (`f16`) · **11.25 tok/s** (`turbo-int4`, 59.5 MiB KV) | **12.9x TTFT (-92.2%), 2.04x decode, 7.5x smaller KV** |

### 7. NVIDIA L4 & Tesla T4 CUDA Kernels, x86_64 AVX2+F16C SIMD & Real Weight Quality (Google Colab)

Verified on Google Colab **NVIDIA L4** (24 GiB, `sm_89`, CUDA `13.0`) and **Tesla T4** (15 GiB, `sm_75`, CUDA `13.0`):

- **CUDA Kernel Benchmarks on NVIDIA L4 (`kvx-paged-attention`)**:
  - **Split-K vs Reference (`kvx-attn-bench`)**: Llama-3-8B `32/8 d128` at 4,096 ctx decode drops from `578.4 us` (`58.0 GB/s`) to **`52.65 us` (`637.3 GB/s`, 11.0x faster)**; 12,160 ctx drops from `2,550 us` to **`402.3 us` (6.3x faster)**.
  - **Tensor-Core Flash Prefill vs Split-K (`kvx-format-bench`, 32K ctx, 512q)**: Llama-3.2-1B `f16` `224.6 ms ->` **`5.76 ms` (39.0x)** · Llama-3.2-3B `f16` `244.0 ms ->` **`9.93 ms` (24.6x)** · Llama-3.1-8B `f16` `278.8 ms ->` **`14.10 ms` (19.8x)**; 32K decode `f16` is **1.49x–1.67x faster** than `f32` at half the VRAM.
  - **Batched Multi-Sequence GPU Decode (`kvx-batch-bench`, 8K shared ctx, B=8)**: `F32` `73.18 ->` **`31.47 ms/step` (2.33x)**, `F16` **`28.19 ms/step` (1.47x)**, `Int8` **`29.27 ms/step` (1.50x)** with **128x fewer** page-table uploads (`12,288 -> 96`).
- **End-to-End CUDA `stories15M.bin` (`kvx-candle bench`, 16 reqs, conc 4, gen 32, `shared-prefix`)**:
  - L4 `f16` (`kvcachex-prefix`): **423.9 tok/s** (**1.40x** vs native `302.3`), prefill **2.48 ms** (2.48x), KV peak **2.11 MiB (-66% VRAM)**, `same-as-native = true`.
  - L4 `int8` (`kvcachex-prefix`): **410.3 tok/s** (**1.38x**), KV peak **1.14 MiB (-81.6% VRAM)**.
  - T4 `f32` (`kvcachex-prefix`): **440.1 tok/s** (**1.67x** vs native `263.0`), prefill **2.57 ms** (2.73x), KV peak **4.22 MiB (-32% VRAM)**, `same-as-native = true`.
- **All-7-Format Real Weight Quality (`kvx-candle quality` on `stories15M.bin`, native ppl = `2.9942`)**:
  - `f32/gather` (`Δppl 0.0000`, `264/264` top-1) · `f32/paged` (`Δppl +0.0000`, `264/264`) · `f16/paged` & `bf16/paged` (`Δppl +0.0004`, **`264/264` top-1, `256/256` greedy**) · `int8/paged` (`Δppl -0.0032`, `263/264`) · `fp8-e4m3/paged` (`Δppl +0.0094`, `249/264`) · `int4/paged` (`Δppl +0.0853`) vs **`turbo-int4/paged` (`Δppl +0.0411`, 2.08x lower perplexity degradation than `int4`)**.
- **x86_64 AVX2+FMA+F16C SIMD (`kvx bench-v2 --features simd`, 158/158 tests passing)**:
  - ctx=2048 `pool(4t)` speedups vs scalar: **`turbo-int4` 31.91x (`756.4 us`)**, **`f16` 20.92x (`669.4 us`)**, **`bf16` 19.30x (`681.3 us`)**, **`int8` 19.25x (`678.2 us`)**, **`int4` 18.91x (`720.4 us`)**.
  - Multithreaded scaling: `ConcurrentPagedKvCache` **5.82x** at 8t (`156.7k ops/s`), `ShardedCacheManager` **6.82x** at 8t (`49.8M ops/s`, **91.7M ops/s / 10.0x** on M1 4t).
  - Exact allocator memory audit (`CountingAlloc`): **28.69 actual B/cached token** metadata, **+0.01%–+0.08%** full-cache overhead across all 7 formats, **8.50x** actual heap reduction under 16-way prefix sharing.

Reproduce on any free Kaggle or Google Colab GPU with [`notebooks/kvcachex_v2_kaggle_colab.ipynb`](notebooks/kvcachex_v2_kaggle_colab.ipynb).

### 8. Scheduler Simulation Suite (`kvx report`, 400 reqs x 3 seeds, Llama-3-8B, 2.0 GiB KV)

| workload | contiguous waste | **v2 `paged+prefix+swap` waste** | **drain speedup (steps)** | **prefill computed reduction** |
|---|---:|---:|---:|---:|
| `shared-prefix` | 25.3% | **2.2%** | **6.00x** (0.167x steps) | **-86.9%** (466.2k -> 61.2k tok) |
| `parallel` | 37.1% | **2.2%** | **3.86x** (0.259x steps) | **-74.1%** (252.6k -> 65.3k tok) |
| `speculative` | 35.5% | **5.4%** | **3.80x** (0.263x steps) | **-76.2%** (134.2k -> 32.0k tok, TTFT p50 517 -> 19) |
| `short` | 64.6% | **3.1%** | **2.79x** (0.358x steps) | 0% recompute overhead with swap |
| `mixed` | 37.4% | **0.8%** | **1.84x** (0.543x steps) | 0% recompute overhead with swap |
| `long` | 23.3% | **0.3%** | **1.54x** (0.651x steps) | 0% recompute overhead with swap |

### 9. Hybrid & MLA Model Geometry (`kvx estimate --hybrid`)

- `deepseek-v3` (61 MLA layers, 32k ctx, `f16`): **2.145 GiB** vs 122.000 GiB full MHA (**98.2% saved**)
- `gemma-3-27b` (62 layers, 5:1 SWA-1024:global, 32k ctx, `f16`): **95.2 KiB/tok** avg (**81.2% saved**)
- `llama-4-scout` (48 layers, 3:1 SWA-8192:global, 32k ctx, `f16`): **86.0 KiB/tok** avg (**56.2% saved**)

## Quick Start

Both examples below compile and run as doctests (`cargo test --doc -p kvcachex`).

```rust
use kvcachex::{
    geometry::ModelGeometry, AttendScratch, AttentionOptions, AttentionParams, BlockOrder,
    CacheConfig, CacheError, EvictionPolicy, PagedBatchPlan, PagedKvCache, StorageFormat,
};

fn main() -> Result<(), CacheError> {
    let geom = ModelGeometry::preset("tiny").unwrap();
    let cfg = CacheConfig { block_size: 4, num_blocks: 32, enable_prefix_caching: true };
    let mut cache = PagedKvCache::new_cpu_with_options(
        &geom, cfg, StorageFormat::Fp8E4M3, BlockOrder::Hnd,
    )?;
    cache.set_eviction_policy(EvictionPolicy::PriorityLeafLru);
    cache.enable_host_tier(16)?;
    cache.enable_swap_tier(16)?;

    let w = geom.kv_elems_per_token_per_layer() as usize;
    let prompt: Vec<u32> = (0..16).collect();
    let a = cache.create_sequence(0, &prompt)?;
    for layer in 0..geom.num_layers {
        cache.write_range(a.seq, 0, layer, &vec![0.5; 16 * w], &vec![1.0; 16 * w])?;
    }
    cache.mark_computed(a.seq, 16)?;

    // Speculative draft + partial rollback + bonus token.
    let start = cache.begin_speculative(a.seq, &[100, 101, 102, 103])?;
    for layer in 0..geom.num_layers {
        cache.write_range(a.seq, 16, layer, &vec![0.25; 4 * w], &vec![0.75; 4 * w])?;
    }
    let outcome = cache.commit_speculative(a.seq, start, 2, Some(200))?;
    assert_eq!((outcome.accepted, outcome.rejected), (2, 2));

    // Live swap-out / swap-in with bit-exact restore.
    let sw = cache.swap_out(a.seq)?;
    let restored = cache.swap_in(sw)?;

    // Zero-copy HND fast attention with StreamingLLM sinks + Gemma logit softcapping.
    let p = AttentionParams { window: Some(8), ..AttentionParams::for_geometry(&geom) };
    let opts = AttentionOptions { params: p, sink_tokens: 4, logit_softcap: Some(30.0) };
    let q = vec![0.1f32; p.num_heads * p.head_dim];
    let mut out = vec![0.0f32; q.len()];
    let mut scratch = AttendScratch::new();
    cache.attend_fast(restored, 0, 17, &q, &mut out, &opts, &mut scratch)?;
    assert!(out.iter().all(|x| x.is_finite()));

    // Emit FlashInfer CSR + vLLM dense batch plans in one call.
    let plan = PagedBatchPlan::build(cache.manager(), &[(restored, 1)])?;
    assert_eq!(plan.kv_indptr, vec![0, 5]);
    Ok(())
}
```

### Multi-tenant isolation, `Int4`, and concurrent cache

```rust
use kvcachex::identity::{ModelIdentity, PositionEncoding, RequestIdentity};
use kvcachex::{
    geometry::ModelGeometry, BlockOrder, CacheConfig, ConcurrentPagedKvCache, PagedKvCache,
    StorageFormat,
};

fn main() -> Result<(), kvcachex::CacheError> {
    let geom = ModelGeometry::preset("tiny").unwrap();
    let cfg = CacheConfig { block_size: 4, num_blocks: 32, enable_prefix_caching: true };
    let mut cache = PagedKvCache::new_cpu_with_format(&geom, cfg, StorageFormat::Int4)?;
    cache.set_identity(ModelIdentity {
        model: "tiny".into(),
        weights_revision: "sha256:0123".into(),
        num_layers: geom.num_layers,
        num_query_heads: geom.num_query_heads,
        num_kv_heads: geom.num_kv_heads,
        head_dim: geom.head_dim,
        kv_format: "int4".into(),
        position: PositionEncoding::rope(10_000.0, geom.head_dim),
        attention_window: None,
        tokenizer: "tiny-tok@1".into(),
    })?;
    let alice = RequestIdentity { tenant: "alice".into(), ..Default::default() };
    let bob = RequestIdentity { tenant: "bob".into(), ..Default::default() };

    let a = cache.create_sequence_as(&alice, &[1, 2, 3, 4, 5, 6, 7, 8])?;
    cache.mark_computed(a.seq, 8)?;
    assert_eq!(cache.create_sequence_as(&alice, &[1, 2, 3, 4, 5, 6, 7, 8])?.cached_tokens, 8);
    assert_eq!(cache.create_sequence_as(&bob, &[1, 2, 3, 4, 5, 6, 7, 8])?.cached_tokens, 0);

    // Fine-grained multi-threaded cache.
    let conc = ConcurrentPagedKvCache::with_options(&geom, cfg, StorageFormat::Int4, BlockOrder::Hnd)?;
    let s = conc.create_sequence(0, &[1, 2, 3, 4])?;
    conc.mark_computed(s.seq, 4)?;
    conc.check_invariants().unwrap();
    Ok(())
}
```

## Verify It

```bash
# Core workspace: formatting, lints, unit/property/torture tests, doctests, collision proof
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --features kvcachex/simd,kvx/simd
cargo test --doc -p kvcachex
cargo test --workspace --features kvcachex/degenerate-hash
cargo run --release -p kvcachex --example v2_showcase
cargo run --release --features simd -p kvx -- bench-v2
cargo run --release -p kvx -- estimate --hybrid --model deepseek-v3 --seq-len 32768
cargo run --release -p kvx -- simulate --workload shared-prefix --requests 200

# End-to-end real GGUF LLM benchmark (CPU zero-copy SIMD HND)
cargo run --manifest-path integrations/candle/Cargo.toml --release --features simd \
  --bin kvx-candle -- gguf-bench --model /path/to/Llama-3.2-1B-Instruct-Q8_0.gguf \
  --device cpu --kv-format f32 --threads 4

# End-to-end real GGUF LLM benchmark (NVIDIA CUDA: Split-K decode + Tensor-Core Flash Prefill)
cargo run --manifest-path integrations/candle/Cargo.toml --release --features cuda,simd \
  --bin kvx-candle -- gguf-bench --model /path/to/Llama-3.2-1B-Instruct-Q8_0.gguf \
  --device cuda --kv-format f16 --flash-prefill true
```

## Documentation

* [integrations/candle/README.md](integrations/candle/README.md): Candle CPU & CUDA runtime integration (`PagedQuantizedLlama` GGUF + `PagedLlama`)
* [docs/adr/0009-v2-architecture.md](docs/adr/0009-v2-architecture.md): KVCacheX v2 architectural decision record
* [docs/design.md](docs/design.md): system architecture, storage formats, concurrency, and invariants
* [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): code tour of block-pool invariants and Split-K online-softmax merge
* [docs/security.md](docs/security.md): multi-tenant namespace isolation and prefix-sharing threat model
* [docs/benchmarking.md](docs/benchmarking.md): simulator, SIMD/GPU microbenchmark, and end-to-end LLM methodology
* [GPU_VALIDATION.md](GPU_VALIDATION.md): reproducible CUDA kernel and storage validation runbook
* [CHANGELOG.md](CHANGELOG.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md): version history and validation records

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
