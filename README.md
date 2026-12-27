# KVCacheX v2

**Bit-exact, zero-`unsafe`, multi-tier paged KV-cache storage for Rust LLM engines — up to 9.9x faster prefix hits, 6.7x faster CPU paged attention, 7.5x KV compression, and SHA-256 cold-restart persistence.**

Zero runtime dependencies on CPU. `unsafe_code = "forbid"` across the workspace. Every stored bit is converted **once** on write and verified under forced hash collisions (`--features degenerate-hash`).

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

Powered by a Structure-of-Arrays (SoA) `BlockPool`, contiguous `clean_free` stack, generational `SeqSlot` slab, `Arc<Vec<u32>>` copy-on-write token buffers, zero-alloc `append_tokens`, and an epoch-validated `PrefixRun` radix cache:

| operation | v0.5 p50 | v2 p50 | v0.5 mean | v2 mean | **speedup (mean)** |
|---|---:|---:|---:|---:|---:|
| `create_1088_hit1024` (64-block prefix hit) | 6,916 ns | **709 ns** | 7,439 ns | **749 ns** | **9.93x** |
| `fork_1024` (64 block refs, zero-copy tokens) | 541 ns | **125 ns** | 718 ns | **129 ns** | **5.57x** |
| `decode_append_1` (append + `mark_computed`) | 209 ns | **42 ns** | 246 ns | **56 ns** | **4.39x** |
| `release_512+prefix` | 542 ns | **250 ns** | 646 ns | **258 ns** | **2.50x** |
| `create_512_miss+prefix` | 750 ns | **500 ns** | 910 ns | **548 ns** | **1.66x** |
| `SharedCacheManager` 1t batched | — | — | 2.99M ops/s | **20.72M ops/s** | **6.94x** |
| `SharedCacheManager` 1t per-op | — | — | 4.91M ops/s | **18.39M ops/s** | **3.75x** |
| `SharedCacheManager` 8t batched | — | — | 1.43M ops/s | **5.77M ops/s** | **4.03x** |

### 2. CPU Paged Attention (`kvx bench-v2`, GQA 32q/8kv, `head_dim=128`, ctx=2048, 1-token decode)

Using KV-head-outer L1 tiling, 4-head GQA fused register-tiled dot/axpy, 8-way unrolled FMA, LUT decoding, and `std::thread::scope` Split-K Flash-Decoding (100% safe Rust):

| format | scalar `attend` | `attend_fast(Nhd)` | `attend_fast(Hnd)` | `attend_parallel(4t)` | **speedup (4t)** |
|---|---:|---:|---:|---:|---:|
| `bf16` | 5,352.1 us | 2,744.8 us (1.95x) | 2,752.2 us (1.94x) | **798.2 us** | **6.71x** |
| `int4` | 5,458.3 us | 2,891.6 us (1.89x) | 2,872.9 us (1.90x) | **835.8 us** | **6.53x** |
| `int8` | 5,308.0 us | 2,762.8 us (1.92x) | 2,787.0 us (1.90x) | **817.5 us** | **6.49x** |
| `f32` | 5,400.2 us | 3,878.8 us (1.39x) | 2,643.1 us (2.04x) | **856.8 us** | **6.30x** |
| `fp8-e4m3` | 6,052.6 us | 3,492.0 us (1.73x) | 3,492.0 us (1.73x) | **998.8 us** | **6.06x** |
| `f16` | 6,141.5 us | 4,608.1 us (1.33x) | 3,640.5 us (1.69x) | **1,061.9 us** | **5.78x** |

### 3. Multi-Thread Scaling (`ConcurrentPagedKvCache` vs coarse `Mutex`)

| threads | coarse `Mutex` ops/s | `ConcurrentPagedKvCache` ops/s | **speedup** |
|---:|---:|---:|---:|
| 1 | 40,102 | 30,062 | 0.75x |
| 2 | 38,933 | **58,142** | **1.49x** |
| 4 | 39,047 | **111,926** | **2.87x** |
| 8 | 38,934 | **103,745** | **2.66x** |

### 4. 3-Tier Persistence Throughput (Primary → Host → SHA-256 Disk → Cold Restart)

- Persisted **32 blocks** (4.00 MiB) in **168.03 ms** (**23.8 MiB/s**, atomic `.tmp` → `sync_all` → `rename` + SHA-256)
- Cold restart reloaded **32 blocks** and restored **512 / 512 tokens** in **32.68 ms** (**122.4 MiB/s**, SHA-256 verified)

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
