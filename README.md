# KVCacheX

A Rust KV-cache manager with paged storage, copy-on-write prefix sharing, and optional CUDA support.

An LLM inference engine keeps the attention keys and values (the "KV cache") of every token it has
processed. KVCacheX manages that memory the way an operating system manages pages: it splits it into
fixed-size blocks, gives each sequence a block table, lets sequences with the same prompt prefix share
blocks (copying a block only when one of them writes to it), and evicts unused cached blocks in LRU order.

What you get:
* a library (`crates/kvcachex`, safe Rust, no dependencies by default) with CPU storage and an optional
  CUDA device backend (`--features cuda`);
* a CLI (`kvx`) to estimate KV memory for a model, simulate a scheduler, and run microbenchmarks;
* a contiguous-allocation baseline, so every result has something to compare against.

> Scope: this is the attention **KV-cache memory manager** of an inference engine, not an inference
> engine. Simulation results are synthetic (time in scheduler steps); see [what is measured](docs/benchmarking.md).

## Status

Evidence levels: **CPU-verified** = covered by tests that run in CI (Linux + macOS) and on the author's M1;
**compiled** = the code builds (CUDA paths are compiled in CI inside NVIDIA's CUDA container, without a GPU);
**GPU, author** = run by the author on a Colab/Kaggle Tesla T4; **GPU, independent** = reproduced by someone
else following [GPU_VALIDATION.md](GPU_VALIDATION.md). Nothing is independently GPU-verified yet.

| component | status | evidence |
|---|---|---|
| memory geometry (MHA / GQA / MQA; dtype sizes) | implemented | CPU-verified. Dtypes size **estimates only**: storage is always f32 |
| block pool: ref counts, generation-checked handles, clean-first free/LRU queue | implemented | CPU-verified (unit + model-based property tests) |
| sequence lifecycle: create / append / mark_computed / fork (COW) / release | implemented | CPU-verified; failure-atomic `OutOfBlocks` |
| exact prefix cache (token-verified, collision-proof), LRU eviction | implemented | CPU-verified, incl. forced-collision (`degenerate-hash`) mode |
| `PagedKvCache` with CPU storage, checked writes, poisoning after storage failures | implemented | CPU-verified (read-back of every position after random ops; injected-failure tests) |
| CUDA device storage (`--features cuda`): H2D/D2H/D2D, device write/gather, D2D copy-on-write | implemented | compiled; GPU, author (T4: 9/9 then 10/10 device tests, [results/gpu/](results/gpu/README.md), [results/candle-gpu/](results/candle-gpu/README.md)); the extended suite (15 tests) awaits a GPU run |
| paged-attention CUDA kernel (`integrations/candle/paged-attention`, f32, ≤ 12,288 positions) | implemented, untuned reference kernel | compiled; CPU reference + harness verified on the CPU; GPU, author (one T4 session); the new GPU suite (MHA/GQA/MQA, boundaries, max context) awaits a GPU run |
| Candle integration, CPU (llama2.c `stories15M`, f32) | implemented | CPU-verified: bit-identical to Candle's cache without hits, tokens identical / logits ≤ 1e-4 with hits |
| Candle integration, CUDA (KVCacheX K/V on Candle's stream, paged attention) | implemented | compiled; GPU, author (T4): tokens identical to Candle's CUDA cache |
| thread-safe wrapper (`Mutex`) | implemented | stress-tested; does **not** scale with threads (single-owner by design) |
| contiguous baseline, scheduler simulator, metadata benchmarks | implemented | CPU-verified; simulator deterministic per seed |
| f16/bf16/fp8 storage, CPU offload, KV quantization, H2O/StreamingLLM, batching across sequences | **not implemented** | — |

KVCacheX is a **KV-cache memory manager**, not an inference engine: it has no scheduler for real compute, no
continuous batching and no server. An external adapter in the separate MiniInfer project uses `PagedKvCache`
(CPU, f32, pinned to an older commit); it is not part of this repository.

**GPU performance.** One Kaggle T4 session measured 1.30–1.34× Candle-native end-to-end throughput with paged
attention on a 15M-parameter model at context 256, batch 1 ([results/candle-gpu-paged/](results/candle-gpu-paged/README.md)).
The baseline is Candle's llama2.c example cache (`Tensor::cat`, unfused attention) on a launch-bound model, so
the gain is mostly kernel fusion, not paging; it is **not** a general GPU speed-up. The same setup with the
dense-gather path was 0.89–0.95×. The benchmark suite in [GPU_VALIDATION.md](GPU_VALIDATION.md) (storage,
kernel paged-vs-contiguous with CUDA events, end-to-end) is prepared to answer where paging wins or loses.

## Results (Apple M1, `results/REPORT.md`)

**Synthetic scheduler simulation, not inference.** Fixed KV budget (2 GiB, Llama-3-8B geometry), identical
requests and scheduler for every backend, mean of seeds 1–3. "Steps" count scheduler iterations with unit cost
regardless of batch size, so fewer steps means more admissible concurrency under the memory budget, **not** a
wall-clock speed-up. The contiguous baseline reserves `prompt + max_tokens` per request (the pessimistic end):

| workload | steps vs. contiguous: paged | paged+prefix | memory waste: contiguous → paged |
|---|---:|---:|---|
| short | 0.36× | 0.36× | 64.6% → 3.1% |
| mixed | 0.54× | 0.54× | 37.4% → 0.8% |
| long | 0.65× | 0.65× | 23.3% → 0.3% |
| shared system prompts | 0.63× | **0.17×** | 25.3% → 0.6% (prefill tokens 492k → 72k with prefix caching) |
| parallel sampling (×4) | 0.54× | **0.26×** | 37.1% → 1.0% |

Wall-clock CPU cost of metadata operations, p50 in `results/REPORT.md`: decode append 0.21 µs,
512-token admission 0.58 µs (0.75 µs with prefix caching on), prefix-hit admission of a
1088-token prompt 6.9 µs (64 verified block lookups). Absolute latencies vary up to about 1.7× between
runs on this M1 (P/E cores); compare within one report only.

## Quick start

```bash
source ./env.sh                       # optional: Homebrew rustup / local CARGO_HOME if present
cargo test --workspace --release
cargo run --release -p kvx -- models
cargo run --release -p kvx -- estimate --model llama-3-8b --seq-len 4096 --batch 32 --budget-gib 16
cargo run --release -p kvx -- simulate --workload shared-prefix --requests 400
cargo run --release -p kvx -- bench
./scripts/reproduce.sh                # full report → results/
```

You need Rust; `rust-toolchain.toml` pins the version (1.99.1) and rustup installs it on first use.

## Development

CI (`.github/workflows/ci.yml`) runs on Linux and macOS: formatting, Clippy with warnings as errors, the
test suite in normal and forced-hash-collision modes, checks that the GPU tests fail clearly on a machine
without a GPU, Colab packaging, a simulator invariant run, and the Candle integration plus the paged-attention
CPU reference tests. A second workflow (`cuda-compile.yml`) compiles every CUDA code path, including Candle's
CUDA kernels and the paged-attention kernel source (`nvcc --ptx`), inside NVIDIA's CUDA devel container. No CI
job has a GPU: CI never executes a kernel.

## GPU validation

GPU tests and benchmarks run on a real NVIDIA GPU with one command; see [GPU_VALIDATION.md](GPU_VALIDATION.md):

```bash
./scripts/run_gpu_validation.sh --quick   # correctness: storage, kernel vs CPU reference, Candle CUDA, real model
./scripts/run_gpu_validation.sh --full    # plus benchmarks A (storage), B (attention kernel), C (end to end)
```

Each run writes a new `results/gpu-validation/<gpu>-<time>-<commit>/` directory (environment, per-step logs and
exit codes, machine-readable summary, raw benchmark data). Results come back through pull requests.

Optional git hooks run the same checks before your changes leave your machine:

```bash
./scripts/install-hooks.sh            # enable for this clone
./scripts/install-hooks.sh --remove   # disable
```

* **pre-commit** checks formatting (`cargo fmt --check`, here and in `integrations/candle`), which takes a second or two.
* **pre-push** runs formatting, Clippy (`-D warnings`, all features) and both test suites, then Clippy and the
  correctness tests of `integrations/candle`. That takes a few minutes on a cold build.

A hook that fails stops the commit or push and prints the command that failed. If `cargo` isn't installed,
the hook fails and says so instead of skipping. To bypass a hook once, use `git commit --no-verify` or
`git push --no-verify`.

## Running a real model: Candle integration (CPU reference; optional CUDA path)

[`integrations/candle`](integrations/candle/README.md) runs Candle 0.11.1's llama2.c model with the public
TinyStories `stories15M` checkpoint (15M parameters, f32, CPU) with its attention K/V stored in KVCacheX
blocks, and compares it against Candle's own KV cache. It is a separate Cargo workspace, so the default build
stays dependency-free. An optional CUDA path (`--features cuda`, needs `nvcc` and an NVIDIA GPU) is described in
the [integration README](integrations/candle/README.md) and [docs/kaggle.md](docs/kaggle.md); the numbers below are CPU results.

```bash
./scripts/fetch_tiny_models.sh        # ~61 MB, pinned revisions, SHA-256 verified
cd integrations/candle && cargo test --release && cargo test --release -- --ignored
cargo run --release --bin kvx-candle -- generate --prompt "Once upon a time" --steps 64
cd ../.. && ./scripts/candle_bench.sh # A/B benchmark → results/candle/
```

**Correctness:** with no prefix hits the KVCacheX path is bit-identical to Candle's cache (every logit, on
synthetic weights and on `stories15M`). With prefix hits, forks (copy-on-write) and evictions, greedy tokens
are identical and logits agree within 1e-4.

**Benchmark** ([results/candle/REPORT.md](results/candle/REPORT.md), Apple M1, 16 requests, 48 tokens each).
It is a closed-loop interleaved workload in one CPU process: one forward pass per request per step, no batching,
not a server. TTFT there includes queueing behind earlier prompts. On 86–88-token prompts that share their opening
sentences, the prefix cache reused 60–68 tokens per request on average. That cut prompt tokens computed by 69–78% and per-request
prefill latency (p50) from 34.0 / 42.4 ms to 15.5 / 17.3 ms at 1 / 4 in flight.
At 4 in flight, sharing also cut peak KV in use from 7.05 to 5.06 MiB. Throughput did **not** improve reliably:
it moved by −8% to +6%, within this setup's ~13% run-to-run noise. Without reuse, KVCacheX ran at 0.85–1.03×
native throughput, because it adds a block-table gather on every step. These are CPU reference-cache results,
not GPU or production-serving speedups.

## GPU storage and Colab

`CudaKvStorage` (feature `cuda`) keeps KV values in one CUDA device allocation and runs copy-on-write
block copies device-to-device. Only explicit writes and reads cross PCIe. It uses `cudarc`'s safe
driver API with run-time loading of `libcuda`, so the default build and CI need no CUDA. The decision
record is [ADR-0005](docs/adr/0005-device-capable-storage-api.md).

To validate on a free Colab GPU: `./scripts/package_colab.sh`, then upload
`notebooks/kvcachex_colab.ipynb` and the ZIP to Colab. See [docs/colab.md](docs/colab.md). The GPU tests
fail rather than skip without a device.

Current recorded run ([results/gpu/](results/gpu/README.md), run 2 on a fresh runtime): Tesla T4, driver 580.82.07 /
CUDA 13.0. Device tests: 9 passed, 0 failed, 0 ignored (integrity, D2D copy and COW, error handling, memory lifecycle,
randomized model check). Storage microbenchmark: a 4 MiB COW block copy takes 45 µs p50 device-to-device, and an 8 KiB
single-slot write takes 13 µs (H2D); run 1 measured 49 µs and 19 µs. These are storage-transfer costs only, not
inference performance.

## Library example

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

## Documentation
* [GPU_VALIDATION.md](GPU_VALIDATION.md): GPU test and benchmark runbook (for whoever has an NVIDIA GPU)
* [KVCacheX_IMPLEMENTATION_REPORT.md](KVCacheX_IMPLEMENTATION_REPORT.md): what the GPU-validation release changed and verified
* [docs/design.md](docs/design.md): problem, research survey with citations, architecture, invariants
* [docs/adr/](docs/adr): architecture decision records
* [docs/benchmarking.md](docs/benchmarking.md): methodology, what is and is not measured
* [integrations/candle](integrations/candle/README.md): Candle reference integration, tests and benchmark
* [progress.md](progress.md): status, decisions, next steps

## License

KVCacheX is dual-licensed under either of

* the MIT license ([LICENSE-MIT](LICENSE-MIT)), or
* the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)),

at your option. In plain terms: you may use, copy, modify and redistribute it, including commercially, as long as you
keep the copyright and license notice. Apache-2.0 also includes an explicit patent grant. Unless you explicitly state
otherwise, any contribution you intentionally submit for inclusion in this project is dual-licensed the same way,
without additional terms or conditions.
