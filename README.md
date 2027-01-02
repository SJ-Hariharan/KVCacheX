# KVCacheX v2 (Experimental Branch)

> **Experimental branch (`kvx/v2`).** For the stable release, use [`main` (`v0.6.0`)](https://github.com/SJ-Hariharan/KVCacheX/tree/main).

**Experimental multi-tier paged KV-cache library for Rust LLM runtimes**, branched from KVCacheX `main` before `v0.6.0` (at `fcf84a7`) and extended with a Structure-of-Arrays block pool, `BlockOrder::Hnd`, three additional convert-once CPU formats (`Fp8E4M3`, `Int4`, `TurboInt4`), live sequence swap, opt-in SIMD CPU attention (`--features simd`), concurrent/sharded cache wrappers, and FlashInfer/vLLM batch plan builders.

Made by [Hariharan S J](https://hariharansj.com).

Zero runtime dependencies on CPU. Default builds enforce `#![forbid(unsafe_code)]`; optional `--features simd` isolates `core::arch` NEON (`aarch64`) and runtime-dispatched AVX2+FMA+F16C (`x86_64`) in a single module. Stored bits are converted once on write and tested under forced hash collisions (`--features degenerate-hash`).

---

## How `kvx/v2` Differs From `main` (`v0.6.0`)

| Area | `main` (`v0.6.0`) | Experimental `kvx/v2` | Used by MiniInfer `v2`? |
|---|---|---|---|
| Metadata engine | `BlockPool` + hash-chain prefix index | SoA `BlockPool`, batch clean stack, `CowVec` slab, `PrefixRun` radix cache, O(1) sub-block reuse | Yes |
| CPU KV formats | 4 (`f32`, `f16`, `bf16`, `int8`) | 7 (adds `fp8-e4m3`, `int4`, `turbo-int4`) | Yes |
| Block layout | `Nhd` | `Nhd` + `Hnd` | Yes |
| Eviction policies | `Lru` | `Lru`, `LeafLru`, `PriorityLeafLru`, `ScanResistant`, `pin_prefix`, `reclaim_orphans` | `PriorityLeafLru` only |
| Speculative rollback | `truncate` / `fork` | `begin_speculative` / `commit_speculative`, `fork_at`, draft trees | Linear `begin/commit` |
| Disk tier | Segment files (`v0.6`) | Its own segmented disk tier, written separately (all 7 formats, `Nhd`/`Hnd` isolation) | Yes |
| Live sequence swap | No | `SwapTier` (`swap_out` / `swap_in`) | **No** |
| CPU paged attention | Scalar reference `attend` | `attend_fast`, `AttendPool`, `--features simd` (NEON / AVX2) | **No** (MiniInfer uses its own kernels) |
| Concurrency wrappers | `SharedCacheManager` (mutex) | `ShardedCacheManager`, `ConcurrentPagedKvCache` | **No** |
| External batch plans | No | `PagedBatchPlan` (FlashInfer CSR + vLLM dense) | **No** |

*(Note: mid-sequence KV compaction (`compact_heavy_hitter` / `compact_sliding_window`) was removed from `kvx/v2`. In MiniInfer it produced repeated nonsense, and with prefix caching on it panicked with "re-registering block". Probable causes, from reading the code and not proved with a fix: `published_blocks` was rewound on blocks that were already registered, and new tokens took their positions from the shortened sequence.)*

---

## Measured Results (Apple M1, `--release`)

### 1. Metadata Latency vs `v0.6` (`kvx bench`)

Same-day measurements on an Apple M1 (range of the averages of two runs per branch, 2 January 2027; the output of these runs was not kept, the earlier `v2` run is in [results/REPORT.md](results/REPORT.md)):

| Operation | `main` / `v0.6` | `kvx/v2` | Ratio |
|---|---:|---:|---:|
| `create_1088_hit1024` (64-block prefix hit) | 1.85–2.24 µs | **0.45–0.46 µs** | **~4–5× faster** |
| `fork_1024` (64 block refs, `CowVec`) | 0.24–0.25 µs | **~0.06 µs** | **~4× faster** |
| `decode_append_1` (append + `mark_computed`) | 0.07–0.08 µs | **~0.03 µs** | **~2.5× faster** |

> **Measurement notes:**
> - An earlier version of this README reported `16.35×` for `create_1088_hit1024` by comparing `v2` against an older `7,439 ns` baseline (the average saved in [`main`'s `results/raw/bench.json`](https://github.com/SJ-Hariharan/KVCacheX/blob/main/results/raw/bench.json)). Measured on the same machine on the same day, the speedup is **~4–5×**.
> - On Apple M1, `Instant::now()` ticks at 24 MHz (**41.67 ns per tick**). Single-operation p50 readings like `41 ns` or `42 ns` are at the clock's 1-tick quantization floor (`kvx bench` reports timer overhead `p50 0 ns, p99 42 ns`).

> **Sections 2 and 3 have no committed log.** The numbers were read from `kvx bench-v2` on the author's M1; run it to get your own.

### 2. CPU Paged Attention (`kvx bench-v2`, GQA 32q/8kv, `head_dim=128`, 1-token decode)

`attend_fast(Hnd)` + persistent `AttendPool` (4 threads) with optional `--features simd` (ARM64 NEON / `fcvtl`) runs **10×–31×** faster than `PagedKvCache::attend` on Apple M1 (ctx=512–2048).

> **Baseline caveat:** `PagedKvCache::attend` is a slow, simple scalar reference implementation intended for correctness testing (as noted in `main`'s README). These ratios show improvement over KVCacheX's own reference loop, not against production engines like `llama.cpp` or FlashInfer.

### 3. Segmented Disk Tier & Memory Compression

- **Disk tier (`kvx bench-v2`):** Persisting 32 blocks (32 MiB) takes ~10 ms and reloading them in the same process takes ~8 ms (~3.2–3.9 GiB/s). **Caveat:** because the benchmark immediately reads back 32 MiB it just wrote, the restore number mostly measures the OS page cache in RAM rather than cold SSD throughput.
- **Format compression (`head_dim=128` vs `f32`):** `f16`/`bf16` **2.00×**, `int8` **3.88×**, `fp8-e4m3` **4.00×**, `int4`/`turbo-int4` **7.53×**.
- **Outlier-heavy synthetic attention (`20×` channel outliers):** `turbo-int4` reduces RMSE ~4.1× vs plain `int4` (`0.0091` vs `0.0367`). On uniform synthetic inputs without outliers, `int4` and `turbo-int4` are comparable (`0.0030` vs `0.0043` RMSE).

### 4. GPU & x86_64 Validation Status

- CUDA kernels and Candle GGUF integration code exist in `integrations/candle` and `notebooks/kvcachex_v2_kaggle_colab.ipynb`, but **no raw NVIDIA L4 or v2 Colab benchmark logs are committed in this branch** and the notebook contains no saved outputs. The same holds for the x86_64 (Intel Xeon) speeds in the older documents of this branch. Treat GPU numbers outside `results/gpu-validation/` (Tesla T4 records from `v0.3`–`v0.5`) as unverified until raw logs are added.

---

## Quick Start

Both examples compile and run as doctests (`cargo test --doc -p kvcachex`).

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

---

## Costs and Limits

- **Experimental branch:** `kvx/v2` diverged before the work on `v0.6.0` and is about twice as large (~17.5k lines in the core library vs ~8.7k on `main`). Prefer `main` (`v0.6.0`) unless you specifically want to experiment with the new formats or layouts.
- **Several v2 features have no downstream consumer yet:** MiniInfer does not use `ShardedCacheManager`, `ConcurrentPagedKvCache`, `PagedBatchPlan`, `attend_fast`/`AttendPool`, or `SwapTier`.
- **Single-sequence CPU overhead:** As measured on `main`, reading paged blocks on CPU is slower than a flat contiguous buffer for a single sequence without shared prefixes (`0.941×` at 512 tokens, `0.872×` at 2048 tokens on Apple M1).
- **Quantized formats are approximate:** `f16`, `fp8`, `int8`, `int4`, and `turbo-int4` all introduce rounding error compared with `f32`; bit-exactness means stored values do not change *after* they are written, not that quantized formats equal `f32`.
- **GPU evidence:** Committed GPU validation records in `results/gpu-validation/` cover Tesla T4 runs from earlier releases; v2 L4/Colab runs do not have committed raw logs.

---

## Verify It

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features kvcachex/simd,kvx/simd -- -D warnings
cargo test --workspace
cargo test --workspace --features kvcachex/simd,kvx/simd
cargo test --workspace --features kvcachex/degenerate-hash
cargo test --doc -p kvcachex
RUSTDOCFLAGS="-D warnings" cargo doc -p kvcachex --no-deps
```

---

## Documentation

- [docs/adr/0009-v2-architecture.md](docs/adr/0009-v2-architecture.md): KVCacheX v2 architectural notes
- [docs/design.md](docs/design.md): system architecture, storage formats, concurrency, and invariants
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): code tour of block-pool invariants and Split-K online-softmax merge
- [docs/security.md](docs/security.md): multi-tenant namespace isolation and prefix-sharing threat model
- [docs/benchmarking.md](docs/benchmarking.md): simulator and microbenchmark methodology
- [integrations/candle/README.md](integrations/candle/README.md): Candle CPU & CUDA reference integration
- [GPU_VALIDATION.md](GPU_VALIDATION.md): CUDA kernel and storage validation runbook
- [CHANGELOG.md](CHANGELOG.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md): version history

## How This Was Built

This project was developed with AI coding agents (Claude Code and OpenAI Codex) under my direction. CI runs formatting, Clippy (`-D warnings`), and the CPU test suites in normal and forced-hash-collision (`degenerate-hash`) modes. The agents' working notes are kept in [archive/agent-notes/](archive/agent-notes/).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
