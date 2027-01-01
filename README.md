# KVCacheX v2 (Experimental)

**Bit-exact, zero-`unsafe` by default (opt-in `--features simd` for NEON/`fcvtl`/AVX2), multi-tier paged KV-cache storage for Rust LLM engines — up to 16.4x faster prefix hits, 30.9x faster Hadamard-space CPU attention, 3.96 GiB/s segmented disk restore, O(1) sub-block prefix reuse, QuaRot/TurboQuant `TurboInt4`, and H2O/SnapKV heavy-hitter compaction.**

Made by [Hariharan S J](https://hariharansj.com).

Zero runtime dependencies on CPU. Default builds enforce `#![forbid(unsafe_code)]`; optional `--features simd` isolates `core::arch` NEON/`fcvtl`/`fcvtn` (aarch64) and runtime-dispatched AVX2+FMA (x86_64) in one module with zero external dependencies. Every stored bit is converted **once** on write and verified under forced hash collisions (`--features degenerate-hash`).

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

### 6. Real NVIDIA Tesla T4 GPU Verification & End-to-End LLM Benchmarks (Google Colab)

Verified on Google Colab **Tesla T4** (Driver `580.82.07`, CUDA `13.0`, CC `7.5`, 15 GiB VRAM; Intel Xeon @ 2.00 GHz with `avx2` + `fma` + `f16c`):

- **Test Suites**: **173/173** CUDA workspace tests passing (**17/17** real GPU tests in `tests/gpu.rs`), **22/22** `integrations/candle` CUDA tests passing (**8/8** CUDA paged-attention kernel tests), **158/158** x86_64 AVX2+FMA SIMD tests passing, **156/156** default safe tests passing, **140/140** `degenerate-hash` tests passing.
- **End-to-End CUDA LLM Inference (`kvx-candle` on `stories15M.bin`, 16 requests, concurrency 4, gen 32, median of 3 interleaved reps, `same-as-native = true` on every arm)**:

| workload | arm | throughput | prefill p50 | ITL p50 | prompt computed / cached | KV peak | vs Candle native |
|---|---|---:|---:|---:|---:|---:|---:|
| `shared-prefix` | `candle-native` | 263.0 tok/s | 7.02 ms | 16.303 ms | 1388 / 0 | 6.21 MiB | 1.00x |
| `shared-prefix` | **`kvcachex-prefix`** | **440.1 tok/s** | **2.57 ms** | **8.834 ms** | **168 / 1220 (87.9%)** | **4.22 MiB** | **1.67x tok/s, 2.73x prefill, -32% VRAM** |
| `revisit` | `candle-native` | 310.7 tok/s | 6.54 ms | 12.048 ms | 1580 / 0 | 6.86 MiB | 1.00x |
| `revisit` | **`kvcachex-prefix`** | **427.0 tok/s** | **5.32 ms** | **8.948 ms** | **781 / 804 (50.7%)** | 7.59 MiB | **1.37x tok/s** |
| `unique` | `candle-native` | 315.3 tok/s | 6.66 ms | 11.892 ms | 1586 / 0 | 6.87 MiB | 1.00x |
| `unique` | **`kvcachex-prefix`** | **425.5 tok/s** | **6.00 ms** | **8.724 ms** | 1571 / 15 | 7.59 MiB | **1.35x tok/s** |

- **Real TinyStories Weight Quality (`kvx-candle quality`, 8 prompts x 32 greedy tokens, native ppl = `2.9942`)**:
  - `f32/gather`: `0.000e0` max logit err, **264/264** top-1, **256/256** greedy match (`Δppl -0.0000`)
  - `f32/paged`: `4.387e-5` max err, **264/264** top-1, **256/256** greedy match (`Δppl +0.0000`)
  - `f16/paged` & `bf16/paged` (2x smaller): **264/264** top-1, **256/256** greedy match (`Δppl +0.0004`)
  - `int8/paged` (3.7x smaller): **263/264** top-1 (`Δppl -0.0032`)
- **`kvx gpu-bench`** (Tesla T4, `block_size=16`, 5 rounds x 200 reps, stream-synchronized):
  - `llama-3-8b` (64 blocks = 256 MiB): D2D `copy_block_cow` **44.2 us (94.87 GB/s, 15.9x vs CPU)** · `device_write_block_plane` **11.3 us (11.56 GB/s)** · `device_gather_block_plane` **12.0 us (10.93 GB/s)** · H2D `write_block_plane` **44.8 us (2.92 GB/s)** · D2H `read_block_plane` **53.8 us (2.44 GB/s)**
  - `llama-2-7b` (32 blocks = 512 MiB): D2D `copy_block_cow` **149.5 us (112.23 GB/s, 21.2x vs CPU)** · `device_write_block_plane` **12.2 us (42.98 GB/s)** · `device_gather_block_plane` **13.1 us (40.14 GB/s)**
- **x86_64 AVX2+FMA Host (`kvx bench` + `kvx bench-v2 --features simd`)**: `create_1088_hit1024` **670 ns p50**, `fork_1024` **102 ns p50**, `decode_append_1` **59 ns p50**, `ShardedCacheManager` (8 shards, 4t) **12.21M ops/s**, `f32` attention **5.12x** faster (`660.2 us` vs `3382.1 us`), segmented disk **670.7 MiB/s** write / **715.2 MiB/s** parallel restore, and `TurboInt4` **4.37x lower max err / 4.05x lower RMSE** on 20x outlier channels.

Reproduce on any free Kaggle or Google Colab GPU with [`notebooks/kvcachex_v2_kaggle_colab.ipynb`](notebooks/kvcachex_v2_kaggle_colab.ipynb).

### 7. Scheduler Simulation Suite (`kvx report`, 400 reqs x 3 seeds, Llama-3-8B, 2.0 GiB KV)

| workload | contiguous waste | **v2 `paged+prefix+swap` waste** | **drain speedup (steps)** | **prefill computed reduction** |
|---|---:|---:|---:|---:|
| `shared-prefix` | 25.3% | **2.2%** | **6.00x** (0.167x steps) | **-86.9%** (466.2k -> 61.2k tok) |
| `parallel` | 37.1% | **2.2%** | **3.86x** (0.259x steps) | **-74.1%** (252.6k -> 65.3k tok) |
| `speculative` | 35.5% | **5.4%** | **3.80x** (0.263x steps) | **-76.2%** (134.2k -> 32.0k tok, TTFT p50 517 -> 19) |
| `short` | 64.6% | **3.1%** | **2.79x** (0.358x steps) | 0% recompute overhead with swap |
| `mixed` | 37.4% | **0.8%** | **1.84x** (0.543x steps) | 0% recompute overhead with swap |
| `long` | 23.3% | **0.3%** | **1.54x** (0.651x steps) | 0% recompute overhead with swap |

### 8. Hybrid & MLA Model Geometry (`kvx estimate --hybrid`)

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
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --doc -p kvcachex
cargo test --workspace --features kvcachex/degenerate-hash
cargo check --workspace --features cuda
cargo run --release -p kvcachex --example v2_showcase
cargo run --release -p kvx -- bench-v2
cargo run --release -p kvx -- estimate --hybrid --model deepseek-v3 --seq-len 32768
cargo run --release -p kvx -- simulate --workload shared-prefix --requests 200
```

## Documentation

* [docs/adr/0009-v2-architecture.md](docs/adr/0009-v2-architecture.md): KVCacheX v2 architectural decisions
* [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): code tour
* [docs/design.md](docs/design.md): core invariants and design
* [docs/security.md](docs/security.md): tenant isolation and cache-sharing security
* [docs/benchmarking.md](docs/benchmarking.md): simulator and benchmark methodology

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
