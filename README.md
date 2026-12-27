# KVCacheX v2.1

**Bit-exact, zero-`unsafe` by default (opt-in `--features simd` for NEON/`fcvtl`/AVX2), multi-tier paged KV-cache storage for Rust LLM engines — up to 17.3x faster CPU paged attention, 8.5x faster prefix hits, 59M ops/s sharded metadata, 7.5x KV compression, and SHA-256 cold-restart persistence.**

Zero runtime dependencies on CPU. Default builds enforce `#![forbid(unsafe_code)]`; optional `--features simd` isolates `core::arch` NEON/`fcvtl`/`fcvtn` (aarch64) and runtime-dispatched AVX2+FMA (x86_64) in one module with zero external dependencies. Every stored bit is converted **once** on write and verified under forced hash collisions (`--features degenerate-hash`).

## Why KVCacheX v2 Stands Out

| capability | vLLM | SGLang | TensorRT-LLM | LMCache | llama.cpp | **KVCacheX v2** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Convert-once bit-exact storage (tested) | no | no | no | no | no | **yes (all 6 formats)** |
| Hash-collision-proof exact prefix matching | SHA-256 | radix | radix | hash | none | **exact token + cid (`degenerate-hash` CI)** |
| 4-bit exact-idempotent KV (`Int4`) | no | no | FP8/INT8 | no | lossy | **yes (exhaustive `2^23` proof)** |
| OCP FP8 E4M3FN KV | yes | yes | yes | no | no | **yes (1 KiB LUT, checked)** |
| `Nhd` + `Hnd` block orders | yes | yes | yes | yes | flat | **yes** |
| Leaf-first / priority / scan-resistant eviction | LRU | LRU | priority | LRU | shift | **all 4 policies + orphan GC** |
| Speculative draft rollback & branch trees | yes | yes | yes | no | limited | **yes (COW-safe)** |
| Live sequence `swap_out` / `swap_in` | yes | yes | no | no | no | **yes (partial tails + dedup)** |
| Persistent SHA-256 disk tier w/ cold restart | no | no | yes | yes | file | **yes (manifest + tamper check)** |
| Zero-copy fast & Split-K CPU attention | GPU only | GPU only | GPU only | no | GGML | **yes (safe Rust, sinks + softcap)** |
| Fine-grained concurrent CPU cache | Python | Python | C++ | Python | single | **yes (`RwLock` + per-block)** |
| FlashInfer CSR + vLLM dense batch plans | vLLM | custom | TRT | no | no | **yes (`PagedBatchPlan`)** |
| Rust zero-dep, `unsafe_code = "forbid"` | no | no | no | no | no | **yes** |

## Real Measured Speedups (Apple M1, `--release`)

### 1. Metadata Latency vs v0.5 (`kvx bench --reps 10 --warmup 2`)

Powered by a Structure-of-Arrays (SoA) `BlockPool`, batch clean-stack allocation (zero cold cache misses), generational `SeqSlot` slab, `CowVec<T>` copy-on-write buffers with recycling, zero-alloc `mark_computed` / `append_tokens`, and a direct-indexed epoch-validated `PrefixRun` radix cache:

| operation | v0.5 p50 | v2.1 p50 | v0.5 mean | v2.1 mean | **speedup (mean)** |
|---|---:|---:|---:|---:|---:|
| `create_1088_hit1024` (64-block prefix hit) | 6,916 ns | **792 ns** | 7,439 ns | **877 ns** | **8.48x** |
| `fork_1024` (64 block refs, zero-copy `CowVec`) | 541 ns | **83 ns** | 718 ns | **119 ns** | **6.03x** |
| `decode_append_1` (append + `mark_computed`) | 209 ns | **41 ns** | 246 ns | **49 ns** | **5.02x** |
| `release_512+prefix` | 542 ns | **167 ns** | 646 ns | **187 ns** | **3.45x** |
| `create_512_miss+prefix` | 750 ns | **250 ns** | 910 ns | **389 ns** | **2.34x** |
| `create_512` (recycled slab, no cold misses) | — | **166 ns** | 583 ns | **182 ns** | **3.20x** |
| `release_512` | — | **83 ns** | — | **89 ns** | — |
| `SharedCacheManager` 1t batched | — | — | 2.99M ops/s | **29.32M ops/s** | **9.81x** |
| `SharedCacheManager` 1t per-op | — | — | 4.91M ops/s | **22.41M ops/s** | **4.56x** |
| `SharedCacheManager` 8t batched | — | — | 1.43M ops/s | **5.91M ops/s** | **4.13x** |

#### Namespace-Sharded Metadata Scaling (`ShardedCacheManager`, 8 shards, `kvx bench-v2`)

| threads | `SharedCacheManager` (Mutex) ops/s | `ShardedCacheManager` (8 shards) ops/s | **speedup vs Mutex** |
|---:|---:|---:|---:|
| 1 | 30.25M | **32.37M** | 1.07x |
| 2 | 23.86M | **58.22M** | **2.44x** |
| 4 | 8.48M | **41.63M** | **4.91x** |
| 8 | 8.01M | **16.01M** | **2.00x** |

### 2. CPU Paged Attention (`kvx bench-v2`, GQA 32q/8kv, `head_dim=128`, 1-token decode)

Using KV-head-outer L1 tiling, 4-head GQA fused register-tiled dot/axpy, branchless Cody-Waite `fast_exp4`, zero-stack-init scratch buffers, const-generic softcap hoisting, persistent zero-`unsafe` `AttendPool` workers, and optional `--features simd` hardware NEON/`fcvtl`/`fcvtn` fused kernels:

#### Default Safe Rust (`#![forbid(unsafe_code)]`, ctx=2048)

| format | scalar `attend` | `attend_fast(Hnd)` | `par(4t)` | `pool(4t)` | **speedup (`pool`)** |
|---|---:|---:|---:|---:|---:|
| `f32` | 5,398.5 us | 2,839.4 us | 909.3 us | **867.0 us** | **6.23x** |
| `bf16` | 5,309.4 us | 2,976.3 us | 975.0 us | **857.8 us** | **6.19x** |
| `int8` | 5,288.7 us | 3,049.5 us | 1,520.8 us | **859.2 us** | **6.16x** |
| `int4` | 5,424.5 us | 3,083.8 us | 910.1 us | **896.7 us** | **6.05x** |
| `fp8-e4m3` | 6,036.2 us | 3,853.2 us | 1,088.2 us | **1,098.9 us** | **5.49x** |
| `f16` | 6,969.5 us | 4,655.3 us | 1,357.4 us | **1,378.2 us** | **5.06x** |

#### With `--features simd` (ARM64 NEON + hardware `fcvtl`/`fcvtn`, zero external deps)

| format | ctx | scalar `attend` | `attend_fast(Hnd)` | `par(4t)` | `pool(4t)` | **speedup (`pool`)** |
|---|---:|---:|---:|---:|---:|---:|
| `f32` | 512 | 1,464.4 us | **291.0 us** (5.03x) | 150.4 us | **84.8 us** | **17.26x** |
| `f16` | 512 | 1,326.4 us | **275.6 us** (4.81x) | 140.9 us | **88.9 us** | **14.92x** |
| `int8` | 512 | 1,347.1 us | 511.2 us (2.64x) | 145.0 us | **91.8 us** | **14.68x** |
| `bf16` | 512 | 1,324.2 us | **274.6 us** (4.82x) | 142.1 us | **91.8 us** | **14.43x** |
| `int4` | 512 | 1,360.5 us | **313.0 us** (4.35x) | 159.1 us | **95.5 us** | **14.25x** |
| `fp8-e4m3` | 512 | 1,535.0 us | 535.7 us (2.87x) | 213.3 us | **156.3 us** | **9.82x** |
| `bf16` | 2048 | 5,356.3 us | **1,092.1 us** (4.90x) | 378.1 us | **323.6 us** | **16.55x** |
| `f16` | 2048 | 5,331.9 us | **1,123.6 us** (4.75x) | 381.2 us | **334.7 us** | **15.93x** |
| `int4` | 2048 | 5,414.9 us | **1,249.0 us** (4.34x) | 410.5 us | **356.4 us** | **15.19x** |
| `int8` | 2048 | 5,283.6 us | **1,152.9 us** (4.58x) | 392.1 us | **381.9 us** | **13.83x** |
| `f32` | 2048 | 5,402.6 us | **1,319.4 us** (4.09x) | 574.4 us | **442.2 us** | **12.22x** |
| `fp8-e4m3` | 2048 | 6,142.9 us | 2,141.2 us (2.87x) | 646.1 us | **641.5 us** | **9.58x** |

### 3. Multi-Thread Scaling (`ConcurrentPagedKvCache` vs coarse `Mutex`)

| threads | coarse `Mutex` ops/s | `ConcurrentPagedKvCache` ops/s | **speedup** |
|---:|---:|---:|---:|
| 1 | 34,466 | 30,259 | 0.88x |
| 2 | 35,713 | **59,091** | **1.65x** |
| 4 | 34,900 | **114,659** | **3.29x** |
| 8 | 35,188 | **104,863** | **2.98x** |

### 4. 3-Tier Persistence Throughput (Primary → Host → SHA-256 Disk → Cold Restart)

- Persisted **32 blocks** (4.00 MiB) in **177.21 ms** (**22.6 MiB/s**, atomic `.tmp` → `sync_all` → `rename` + SHA-256)
- Cold restart reloaded **32 blocks** and restored **512 / 512 tokens** in **33.59 ms** (**119.1 MiB/s**, SHA-256 verified)

### 5. Storage Formats, Compression & Attention Accuracy (`head_dim=128`, vs F32 reference)

| format | bytes / head-vec | compression vs F32 | max abs err | RMSE | cosine similarity | CPU | CUDA |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `f32` | 512 | 1.00x | 0.000000 | 0.000000 | 1.00000000 | yes | yes |
| `f16` | 256 | 2.00x | 0.000022 | 0.000007 | 0.99999998 | yes | yes |
| `bf16` | 256 | 2.00x | 0.000194 | 0.000058 | 0.99999872 | yes | no |
| `fp8-e4m3` | 128 | 4.00x | 0.003097 | 0.001019 | 0.99960785 | yes | no |
| `int8` | 132 | 3.88x | 0.000503 | 0.000159 | 0.99999047 | yes | yes |
| `int4` | 68 | **7.53x** | 0.010640 | 0.003036 | 0.99657594 | yes | no |

### 6. Hybrid & MLA Model Geometry (`kvx estimate --hybrid`)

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
