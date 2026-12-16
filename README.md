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

**Version 0.2.0, release candidate (not yet tagged).** Tested on CPU on an Apple M1 (macOS) and in CI
(Linux, macOS); CUDA paths run on a Kaggle Tesla T4 by the author, and through MiniInfer on an RTX 4070
Laptop GPU (Windows). No other GPU has been tested.

Evidence levels: **CPU-verified** = covered by tests that run in CI (Linux + macOS) and on the author's M1;
**compiled** = the code builds (CUDA paths are compiled in CI inside NVIDIA's CUDA container, without a GPU);
**GPU, author** = run by the author on a Colab/Kaggle Tesla T4; **GPU, independent** = reproduced by someone
else following [GPU_VALIDATION.md](GPU_VALIDATION.md). Nothing is independently GPU-verified yet.

| component | status | evidence |
|---|---|---|
| memory geometry (MHA / GQA / MQA; dtype sizes) | implemented | CPU-verified (estimates; real pools report `storage_bytes`) |
| storage formats: f32 / f16 / bf16 on the CPU and f32 / f16 / int8 buffers in CUDA storage | partially implemented | CPU codecs are verified; CUDA F16/int8 host transfer support is implemented, while fused attention reads, device int8 writes, and GPU execution remain pending |
| int8 KV (`QuantizedKvStorage`: per-token-per-head absmax, f32 residual for unsealed blocks) | implemented, CPU reference | CPU-verified; quality vs native on stories15M in [results/candle-kv-variants/](results/candle-kv-variants/QUALITY.md). Not KIVI; no GPU kernel |
| cache identity (`ModelIdentity` + exactly interned `RequestIdentity`: tenant, adapter, salt) | implemented | CPU-verified; see [docs/security.md](docs/security.md) |
| CPU paged attention (`PagedKvCache::attend`: causal prefill/decode, GQA/MQA, sliding window, block-table walk) | implemented, reference (untuned) | CPU-verified vs a dense f64 reference and, end to end, vs Candle's native cache (greedy text identical on stories15M) |
| host offload tier (evicted prefix blocks copied to bounded host memory, restored under their content id) | implemented, synchronous | CPU-verified (model-based tests incl. a mutation check); over CUDA storage: GPU, author (Kaggle T4, formal record: `random_ops_on_device_with_host_tier_match_model` passed in the 16-test CUDA storage suite) |
| block pool: ref counts, generation-checked handles, clean-first free/LRU queue | implemented | CPU-verified (unit + model-based property tests) |
| sequence lifecycle: create / append / mark_computed / fork (COW) / release | implemented | CPU-verified; failure-atomic `OutOfBlocks` |
| exact prefix cache (token-verified, collision-proof), LRU eviction | implemented | CPU-verified, incl. forced-collision (`degenerate-hash`) mode |
| `PagedKvCache` with CPU storage, checked writes, poisoning after storage failures | implemented | CPU-verified (read-back of every position after random ops; injected-failure tests) |
| CUDA device storage (`--features cuda`): H2D/D2H/D2D, device write/gather, D2D copy-on-write | implemented | compiled; GPU, author (formal suite: 16/16 passed on a Kaggle T4 at `92dd8a0` and again at the release head `9baf876`, including the CUDA host-tier property test ([formal record](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/)) |
| paged-attention CUDA kernel (`integrations/candle/paged-attention`, f32, ≤ 12,160 positions) | implemented, untuned reference kernel; library default and test oracle | CPU reference + harness verified on the CPU; GPU suite (MHA/GQA/MQA, boundaries, max context) **14/14 on a Kaggle T4 at the release head** (formal record with logs, [results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/benchmark-summary.md)); worst absolute error 2.38e-6 (large-logit edge cases), at most 2.9e-7 in every other group. The previous T4 run found the 12,288-position launch failure fixed in `e30eaca` |
| split-K paged-attention kernel (`Algorithm::SplitK`: positions split across blocks, online softmax, GQA head grouping, combine kernel; f32, head_dim ≤ 256, no 12,160 ceiling) | implemented, opt-in in the library (MiniInfer's default since 2026-12-09) | `splitk_*` GPU tests pass on a Kaggle T4 (sm_75; one GPU model only; formal record at `9baf876`: every split-K group 0 failures, worst 2.55e-7, up to 65,537 positions); Benchmark B decode 2.1–8.1× faster than the reference kernel at 8k–12k positions, 32,768 positions supported ([record](results/gpu/kaggle-t4-2026-12-09/README.md)); CPU emulation 301 cases (worst 3.1e-6 relative) |
| Candle integration, CPU (llama2.c `stories15M`, f32) | implemented | CPU-verified: on the CPU and with no prefix hits, every logit bit-identical to Candle's cache; with hits, tokens identical / logits ≤ 1e-4 |
| Candle integration, CUDA (KVCacheX K/V on Candle's stream, paged attention) | implemented | compiled; GPU, author (Kaggle T4, formal records at `92dd8a0` and `9baf876`): 8 CUDA tests passed (+1 ignored); real-model test passed, 64/64 greedy tokens equal to Candle's CUDA cache (max logit difference 1.2e-5) |
| thread-safe wrapper (`Mutex`) | implemented | stress-tested; does **not** scale with threads (single-owner by design) |
| contiguous baseline, scheduler simulator, metadata benchmarks | implemented | CPU-verified; simulator deterministic per seed |
| f16/bf16/int8 on CUDA, fp8, async/pinned transfers, disk tier, priority eviction, H2O/StreamingLLM eviction, batching across sequences | **not implemented** | — |

KVCacheX is a **KV-cache memory manager**, not an inference engine: it has no scheduler for real compute, no
continuous batching and no server. An external adapter in the separate MiniInfer project uses `PagedKvCache`
(pinned to `93099f3`, the 0.2.0 code: CPU f32/f16 storage, CUDA f32 storage and the split-K kernel); it is not
part of this repository.

**GPU performance.** One Kaggle T4 session measured 1.30–1.34× Candle-native end-to-end throughput with paged
attention on a 15M-parameter model at context 256, batch 1 ([results/candle-gpu-paged/](results/candle-gpu-paged/README.md)).
The baseline is Candle's llama2.c example cache (`Tensor::cat`, unfused attention) on a launch-bound model, so
the gain is mostly kernel fusion, not paging; it is **not** a general GPU speed-up. The same setup with the
dense-gather path was 0.89–0.95×. The formal T4 runs also completed the storage, kernel paged-vs-contiguous
with CUDA events, and end-to-end benchmarks; the latest single-session results are in the
[record](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/benchmark-summary.md).

## Results (Apple M1, `results/REPORT.md`)

**Synthetic scheduler simulation, not inference.** The memory-waste figures below (23–65% for contiguous)
compare paged blocks against a contiguous allocator that reserves `prompt + max_tokens` per request, on
synthetic workloads; they are not measurements of any real serving system. Fixed KV budget (2 GiB, Llama-3-8B geometry), identical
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

Recorded runs:
- Tesla T4 (Kaggle), 2026-12-11, `9baf876` (the release head), `--full`: **PASS**. Core 103, CUDA storage 16,
  kernel reference 10, kernel GPU 14, Candle CPU 14 (+1 ignored), Candle CUDA 8 (+1 ignored), real model 1.
  All logs and summaries; only the large raw sample files stay on the VM, listed with their sha256 values:
  [`results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/`](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/benchmark-summary.md), [`TRANSFER.md`](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/TRANSFER.md).
- Tesla T4 (Kaggle), 2026-12-09, `92dd8a0`, `--full`: **PASS** (summary files only).
  See [`results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/benchmark-summary.md`](results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/benchmark-summary.md).
  Only the summary files were transferred; see `TRANSFER.md` in that directory.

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

**Correctness (CPU):** with no prefix hits the KVCacheX path is bit-identical to Candle's cache (every logit, on
synthetic weights and on `stories15M`, on the CPU; the CUDA path is compared by tokens and tolerances). With prefix hits, forks (copy-on-write) and evictions, greedy tokens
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

Device-storage test counts and storage-transfer timings are in the formal records under
[GPU validation](#gpu-validation). An earlier Colab run (2026-12-01, [results/gpu/](results/gpu/README.md), 9 device
tests at the time; historical) measured a 4 MiB COW block copy at 45 µs p50 device-to-device and an 8 KiB single-slot
write at 13 µs (H2D). These are storage-transfer costs only, not inference performance.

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

## Formats, identity, paged attention and offload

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

## Documentation
* [GPU_VALIDATION.md](GPU_VALIDATION.md): GPU test and benchmark runbook (for whoever has an NVIDIA GPU)
* [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a two-page tour of the code for newcomers, with questions and an exercise
* [docs/design.md](docs/design.md): problem, research survey with citations, architecture, invariants
* [docs/research.md](docs/research.md): sources checked 2026-12-01 (vLLM, FlashInfer, KIVI, TensorRT-LLM, LMCache) and what was taken from each
* [docs/security.md](docs/security.md): threat note on cache sharing, namespaces and tenants
* [docs/windows-nvidia.md](docs/windows-nvidia.md): Windows + NVIDIA validation in PowerShell (instructions only, never run)
* [results/candle-kv-variants/](results/candle-kv-variants/REPORT.md): KV formats, CPU paged attention and host offload on stories15M (CPU)
* [docs/adr/](docs/adr): architecture decision records
* [docs/benchmarking.md](docs/benchmarking.md): methodology, what is and is not measured
* [integrations/candle](integrations/candle/README.md): Candle reference integration, tests and benchmark
* [archive/agent-notes/](archive/agent-notes/): working notes of the AI agents that built it (historical, not maintained)

## How this was built

<!-- DRAFT: edit before release. Describe your own role in your own words. -->
This project was developed with AI coding agents (Claude Code and OpenAI Codex) under my direction.
[EDIT: describe your role — e.g. what you specified, decided, reviewed, and measured yourself.]
Every change passes the same gates: formatting, Clippy with warnings as errors, the CPU test suites in
normal and forced-hash-collision modes, and CUDA compilation in CI; GPU claims link to raw records from
runs on real hardware. The agents' working notes are kept in [archive/agent-notes/](archive/agent-notes/).

## License

KVCacheX is dual-licensed under either of

* the MIT license ([LICENSE-MIT](LICENSE-MIT)), or
* the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)),

at your option. In plain terms: you may use, copy, modify and redistribute it, including commercially, as long as you
keep the copyright and license notice. Apache-2.0 also includes an explicit patent grant. Unless you explicitly state
otherwise, any contribution you intentionally submit for inclusion in this project is dual-licensed the same way,
without additional terms or conditions.
