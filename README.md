# KVCacheX

**Storage for the K/V cache of Rust LLM engines that is built to never change a stored bit**, whatever is shared, forked, evicted or restored. Tested, not proven.

Made by [Hariharan S J](https://hariharansj.com).

- **Why it matters:** if a cache converts or moves K/V later, a cached prompt can give another answer than a fresh one. Here K/V is converted once, when it is written.
- **Check it:** `cargo test -p kvcachex --test stored_bits` runs random forks, evictions and restores and compares every position with the write it came from.
- **In use:** [MiniInfer](https://github.com/SJ-Hariharan/MiniInfer) asked 100 questions cold and again after a cache hit on these blocks: 0 of 100 answers changed (Apple M1). With llama.cpp's defaults,
  52 did ([data](https://github.com/SJ-Hariharan/MiniInfer/tree/main/results/raw/llama-cpp-reuse-2026-12-24)).
- **Bad at:** speed for one long sequence on a CPU (decoding at [0.941x](https://github.com/SJ-Hariharan/MiniInfer/blob/29d38ab2309eb762fad7dfe32bf0b9abd64921ae/results/raw/m1-clean-base-2026-12-26/README.md) of a flat buffer after 512 tokens, 0.872x after 2048), several threads, and GPUs other than the Tesla T4, which are untested.

An inference engine keeps the attention keys and values of every token it has processed. KVCacheX stores them in fixed-size blocks. Each sequence has a block table, equal
prompt prefixes point at the same blocks, a block is copied only when a sequence writes to a shared one, and unused blocks move to host memory or are evicted, least recently used first.

It is a library for engine authors, not an engine: it has no model code, scheduler or server.
[MiniInfer](https://github.com/SJ-Hariharan/MiniInfer) is the engine that uses it.

## What it is built to guarantee

The tests below check these properties; they are not proven.

- **Stored bits never change after the write.** K/V is converted to the storage format once, when it is written.
  Sharing, forks, copy-on-write, eviction and restore keep the bits of every block. `tests/stored_bits.rs` gives
  every write its own values, runs random sequences of these operations, and compares each position with a direct
  encoding of the write it came from, in every CPU format.
- **A cached prefix is made of blocks that requests wrote for that exact prefix.** If two requests compute the same prefix
  at the same time, a later hit can combine blocks of both. That matters only if your engine gives the same prefix
  different bits depending on batching or chunking.
- **A prefix hit is a real match.** Tokens are compared, not only hashes. CI also runs the tests in a mode where
  every block has the same hash.
- **Tenants can be kept apart.** If you give the cache a model identity, each request's tenant, adapter and salt decide
  which prefixes it can share ([docs/security.md](docs/security.md)). Blocks are not zeroed when they are reused, so
  the engine must not read positions it has not written.
- **Failures leave the cache intact or closed.** Running out of blocks changes nothing. A failed copy poisons the
  cache instead of serving wrong K/V.

Whether your *results* are also bit-identical depends on your engine's arithmetic. KVCacheX covers the storage half.

## What it stores

| format | bytes per value | CPU | CUDA |
|---|---|---|---|
| f32 | 4 | yes | yes |
| f16 | 2 | yes | yes |
| bf16 | 2 | yes | no |
| int8, one f32 scale per head vector | 1 + 4 / head_dim | yes | yes |

The CPU library has no dependencies and no `unsafe` code. With `--features cuda`, K/V stays in device memory and
copy-on-write runs on the device. [`integrations/candle/paged-attention`](integrations/candle/paged-attention)
has CUDA attention kernels that read the blocks in place.

## Use it

```toml
[dependencies]
kvcachex = { git = "https://github.com/SJ-Hariharan/KVCacheX", rev = "<commit>" }
```

It is not on crates.io, and the API still changes between versions, so pin a commit. This release is
0.6.0 ([CHANGELOG.md](CHANGELOG.md)). It needs Rust 1.88; `rust-toolchain.toml` names the
version it is tested with.

This example is compiled and run as a doctest (`cargo test --doc -p kvcachex`), so it stays in sync with the API.

```rust
use kvcachex::{geometry::ModelGeometry, CacheConfig, CacheError, PagedKvCache};

// Stand-in for your model: K and V for one token in one layer.
fn run_layer(width: usize, pos: usize, layer: u32) -> (Vec<f32>, Vec<f32>) {
    let x = (pos * 100 + layer as usize) as f32;
    (vec![x; width], vec![-x; width])
}

fn main() -> Result<(), CacheError> {
    let geom = ModelGeometry::preset("tiny").unwrap();
    let width = (geom.num_kv_heads * geom.head_dim) as usize; // floats per token per layer
    let cfg = CacheConfig { block_size: 16, num_blocks: 1024, enable_prefix_caching: true };
    let mut cache = PagedKvCache::new_cpu(&geom, cfg);

    let prompt: Vec<u32> = (0..40).collect();
    let a = cache.create_sequence(/* namespace, e.g. a LoRA id */ 0, &prompt)?;
    for pos in a.cached_tokens..prompt.len() {        // compute only what isn't cached
        for layer in 0..geom.num_layers {
            let (k, v) = run_layer(width, pos, layer);
            cache.write(a.seq, pos, layer, &k, &v)?;
        }
    }
    cache.mark_computed(a.seq, prompt.len())?;         // full blocks become shareable

    let b = cache.create_sequence(0, &prompt)?;        // same prompt: 2 full blocks reused
    assert_eq!(b.cached_tokens, 32);

    cache.append_tokens(a.seq, &[40])?;                // decode step; copy-on-write is internal
    cache.release(a.seq)?;                             // blocks stay cached until evicted
    cache.release(b.seq)?;
    Ok(())
}
```

If the whole prompt is cached, that loop writes nothing, but you still need logits: run the last token through the
model with its K/V from the cache, and don't write it (`write` refuses cached positions).

### Formats, identity, attention and the host tier

This example also runs as a doctest:

```rust
use kvcachex::identity::{ModelIdentity, PositionEncoding, RequestIdentity};
use kvcachex::{geometry::ModelGeometry, AttentionParams, CacheConfig, PagedKvCache, StorageFormat};

fn main() -> Result<(), kvcachex::CacheError> {
    let geom = ModelGeometry::preset("tiny").unwrap();
    let cfg = CacheConfig { block_size: 16, num_blocks: 64, enable_prefix_caching: true };
    // Half the bytes of f32; writes are rounded to nearest even and checked for overflow.
    let mut cache = PagedKvCache::new_cpu_with_format(&geom, cfg, StorageFormat::F16)?;
    cache.enable_host_tier(256)?;                       // evicted prefixes go to host memory
    // `enable_disk_tier` and `persist` keep prefixes in files, for the next process (docs/adr/0009-disk-tier.md).
    cache.set_identity(ModelIdentity {
        model: "tiny".into(),
        weights_revision: "sha256:0123".into(),
        num_layers: geom.num_layers,
        num_query_heads: geom.num_query_heads,
        num_kv_heads: geom.num_kv_heads,
        head_dim: geom.head_dim,
        kv_format: "f16".into(),
        position: PositionEncoding::rope(10_000.0, geom.head_dim),
        attention_window: None,
        tokenizer: "tiny-tok@1".into(),
    })?;
    let alice = RequestIdentity { tenant: "alice".into(), ..Default::default() };

    let prompt: Vec<u32> = (0..20).collect();
    let a = cache.create_sequence_as(&alice, &prompt)?;
    let w = (geom.num_kv_heads * geom.head_dim) as usize;
    for layer in 0..geom.num_layers {                   // prefill: write all K/V of one layer at once
        let kv = vec![0.5f32; prompt.len() * w];
        cache.write_range(a.seq, 0, layer, &kv, &kv)?;
    }
    cache.mark_computed(a.seq, prompt.len())?;

    // Paged attention for the last position, reading K/V through the block table.
    let p = AttentionParams::for_geometry(&geom);
    let q = vec![0.1f32; p.num_heads * p.head_dim];
    let mut out = vec![0f32; q.len()];
    cache.attend(a.seq, 0, prompt.len() - 1, &q, &mut out, &p)?;
    assert!((out[0] - 0.5).abs() < 1e-3);               // all V are 0.5 (exact in f16)
    let (primary, host) = cache.bytes_by_tier();
    assert!(primary > 0 && host > 0);
    Ok(())
}
```

An engine with its own attention kernel borrows the stored rows with `PagedKvCache::read_runs`, without a copy.
`PagedKvCache::attend` is a slow, simple reference to test such a kernel against.

## Costs and limits

- **Blocks are slower to read than one flat buffer on a CPU.** In MiniInfer on an idle Apple M1 (SmolLM2-360M, f16 K/V, 200 written
  tokens), decoding from blocks runs at 0.941x of the contiguous cache's speed after 512 tokens (12 paired rounds, 0.938-0.964x) and at
  0.872x after 2048 (10 rounds, 0.865-0.896x). Prefill runs at 0.939x (0.896-0.982x) and 0.952x (0.918-1.018x), and depends on which of the two ran
  first ([data](https://github.com/SJ-Hariharan/MiniInfer/blob/29d38ab2309eb762fad7dfe32bf0b9abd64921ae/results/raw/m1-clean-base-2026-12-26/README.md)). If you have one sequence and nothing to share, use a flat buffer.
  Earlier versions of this page said 0.79x-0.89x and 0.69x for decoding. That came from a benchmark program that is slower than MiniInfer itself.
- **Int8 cost no speed there** (medians 1.00-1.04x of f16 blocks on two models, rounds 0.90-1.06x) at 0.53x of the
  memory. The speeds are from that same older program, for both formats, and have not been measured again. Perplexity differed from f16 by at most
  0.05% on two small models and about 4000 tokens each. Check your own model: a scale per head vector suits outlier channels badly.
- One thread at a time. `SharedCacheManager` is a mutex around the metadata only, and hands you the copy-on-write copies while it is
  locked; a cache with its K/V needs your own lock.
- Only full blocks leave primary memory. The host tier takes prefix blocks that no sequence uses, when they are evicted. The disk tier gets copies
  when the engine calls `persist`, also of a live sequence's full blocks; blocks are not written to disk on eviction
  ([ADR-0009](docs/adr/0009-disk-tier.md)). A live sequence cannot be swapped out, and there is no eviction policy other than LRU.
- GPU code has only run on Tesla T4s, always by the author. All GPU tests pass at
  [commit `16aed11`](results/gpu-validation/tesla-t4-20261222T232835Z-16aed112f050/benchmark-summary.md); the last run with benchmarks is for
  [`6064bdb`](results/gpu-validation/tesla-t4-20261220T174401Z-6064bdb305e7/benchmark-summary.md).
- **One GPU test of batched decode fails in MiniInfer.** With `f32` weights and `f16` K/V, decoding sequences in a batch gives logits up to
  [4.5e-3](https://github.com/SJ-Hariharan/MiniInfer/blob/a256466/results/raw/kaggle-t4-2026-12-22/s35/README.md) away from decoding them one by one, and the test
  allows 1e-3. Both are about 1e-2 away from the result with `f32` K/V, so the evidence points to amplified rounding, not to wrong K/V.

The int8 figures are from [MiniInfer's raw results](https://github.com/SJ-Hariharan/MiniInfer/tree/dfe1123/results/raw/m1-exact-2026-12-22/speed).

## Test it

```bash
cargo test --workspace
cargo run --release -p kvcachex --example engine_loop    # a toy engine around the cache
cargo run --release -p kvx -- estimate --model llama-3-8b --seq-len 4096 --batch 32 --budget-gib 16
```

[`integrations/candle`](integrations/candle/README.md) runs a real 15M-parameter model on these blocks and compares it
with Candle's own cache. GPU tests run with one command on a machine with an NVIDIA GPU, and fail rather than skip
without one: [GPU_VALIDATION.md](GPU_VALIDATION.md).

`./scripts/install-hooks.sh` makes git run the formatting check before a commit and most of CI before a push.

## Documentation

* [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a two-page tour of the code
* [docs/design.md](docs/design.md): architecture and invariants; [docs/adr/](docs/adr): decisions and their reasons
* [docs/security.md](docs/security.md): cache sharing between tenants
* [docs/benchmarking.md](docs/benchmarking.md): what the benchmarks and the scheduler simulator do and don't measure.
  The simulator's numbers ([results/REPORT.md](results/REPORT.md)) are synthetic and are not inference speed
* [docs/research.md](docs/research.md): related systems
* [docs/kaggle.md](docs/kaggle.md), [docs/colab.md](docs/colab.md), [docs/windows-nvidia.md](docs/windows-nvidia.md): GPU setups

## How this was built

This project was developed with AI coding agents (Claude Code and OpenAI Codex) under my direction.
CI checks formatting, Clippy with warnings as errors, the CPU test suites in normal and forced-hash-collision modes, and
CUDA compilation. GPU claims link to raw records from runs on real hardware. The agents' working notes are kept in
[archive/agent-notes/](archive/agent-notes/).

## License

KVCacheX is dual-licensed under either of

* the MIT license ([LICENSE-MIT](LICENSE-MIT)), or
* the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)),

at your option. In plain terms: you may use, copy, modify and redistribute it, including commercially, as long as you
keep the copyright and license notice. Apache-2.0 also includes an explicit patent grant. Unless you explicitly state
otherwise, any contribution you intentionally submit for inclusion in this project is dual-licensed the same way,
without additional terms or conditions.
