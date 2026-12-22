# kvcachex-candle: Candle running on KVCacheX (CPU reference integration + CUDA path)

This crate runs a real language model in the [Candle](https://github.com/huggingface/candle) inference
runtime with its attention K/V state stored and managed by KVCacheX. It compares the result, token for
token, against Candle's own KV cache.

* **Model:** Candle's `llama2_c` implementation with the public TinyStories `stories15M` checkpoint
  (15M parameters, 6 layers, context 256 tokens, MIT license), plus llama2.c's tokenizer.
* **Two engines, same model, weights and Candle ops:**
  * `candle-native`: Candle's unmodified model and cache;
  * `kvcachex` / `kvcachex-prefix`: the same forward pass with K/V in KVCacheX paged blocks, with the
    exact prefix cache off or on. See [ADR-0006](../../docs/adr/0006-candle-reference-integration.md)
    for why the forward pass had to be re-expressed (`src/model.rs`).
* **f32, one sequence per forward pass, CPU by default.** On the CPU, attention gathers the sequence's K/V from
  its blocks into a dense buffer, then runs Candle's attention. An optional CUDA path (`--features cuda`, below)
  keeps K/V in KVCacheX device memory on Candle's own stream and, by default, runs **paged attention**: one kernel
  that reads K/V in place through the block table (`paged-attention/`).

It is a separate Cargo workspace, so Candle never enters the default KVCacheX build.

## Setup and commands

From the repository root:

```bash
source ./env.sh                       # optional: only if the toolchain is installed inside the checkout
./scripts/fetch_tiny_models.sh        # ~61 MB into integrations/candle/models/, SHA-256 verified
cd integrations/candle
cargo test --release                  # correctness vs Candle's native cache (synthetic weights, no download needed)
cargo test --release -- --ignored     # the same against the real stories15M checkpoint
cargo run --release --bin kvx-candle -- generate --engine kvcachex-prefix --prompt "Once upon a time" --steps 64
cargo run --release --bin kvx-candle -- bench --workload shared-prefix --concurrency 4
```

Full benchmark report (4 configurations, writes `results/candle/`): `./scripts/candle_bench.sh` from the
repository root.

## CUDA path (`--features cuda`)

Needs the CUDA toolkit (`nvcc`, to build Candle's kernels) and an NVIDIA GPU. The GPU tests **fail, not
skip**, without one, and the feature does not build on macOS or on CI runners without `nvcc`.

```bash
cargo test --release --features cuda --test gpu -- --test-threads=1                # vs Candle's native CUDA cache
cargo test --release --features cuda --test gpu -- --ignored --test-threads=1      # real stories15M checkpoint
cargo run --release --features cuda --bin kvx-candle -- bench --device cuda --workload shared-prefix --concurrency 4
```

New K/V are copied from Candle's device tensors into the sequence's blocks with device-to-device copies on
Candle's stream (`src/cuda.rs`). Attention then runs one of two ways:

* **paged attention** (default; `--attention paged`): the `kvx-paged-attention` kernel reads K/V in place
  through the sequence's block table (causal, grouped-query aware) and returns the attention output. No K/V is
  copied for attention;
* **gather** (`--attention gather`, `set_paged_attention(false)`): K/V are copied into one dense device buffer per
  layer, reused across steps, and Candle's own attention runs on it.

No K/V crosses PCIe; the only per-step host copy is the logits row for greedy sampling, as in Candle's own path.
This crate enables `kvcachex/cuda-api`, not `kvcachex/cuda`: Candle chooses how cudarc links `libcuda` (see
ADR-0006).

**`unsafe`:** this crate keeps `unsafe_code = "forbid"`. The kernel launch, the integration's only `unsafe`
operation, lives in the separate crate `paged-attention/` (`unsafe_code = "deny"`, one documented `unsafe` call).
Its safe wrapper validates every index the kernel can form before launching. Lint that crate without the CUDA
toolkit with `cargo clippy -p kvx-paged-attention --features kvx-paged-attention/standalone`.

**GPU status (author-run, Kaggle T4, one session each; not independently reproduced — see
[GPU_VALIDATION.md](../../GPU_VALIDATION.md)):**

| run | correctness | `kvcachex-prefix` throughput vs Candle native |
|---|---|---|
| [paged attention, 2026-11-18](../../results/candle-gpu-paged/README.md) | all GPU tests passed; logits within 3.1e-6 of native, same tokens | **1.30–1.34×** (no-reuse arm 1.29–1.31×) |
| gather, reused buffers (same run) | logits within 2.4e-6, same tokens | 0.91–0.95× |
| [gather, new buffers per step, 2026-11-16](../../results/candle-gpu/README.md) | logits within 4.29e-6, same tokens | 0.89–0.90× |

f32 `stories15M`, 16 requests, 48 tokens each, C=1 and C=4, `shared-prefix` and `unique`. Most of the paged gain
comes from one kernel replacing Candle's unfused attention ops on this launch-bound tiny model, not from prefix
reuse. How to rerun: [docs/kaggle.md](../../docs/kaggle.md).

## What the tests check

| test | checks |
|---|---|
| `paged_cache_is_bit_identical_to_native_cache` | 23-token prompt + 40 greedy steps: every logit **bit-identical** to Candle's cache |
| `prefix_hit_skips_cached_positions_and_matches_native` | a prompt sharing 5 cached blocks runs only the 6 uncached positions; logits within 1e-4, same tokens |
| `fully_cached_prompt_reruns_only_last_position` | an entirely cached prompt computes 1 position and still matches |
| `fork_copy_on_write_matches_native_fork` | a fork with a shared partial block, diverging tokens, copy-on-write; bit-identical to native forks |
| `interleaved_requests_and_eviction_match_native` | 12 requests, 2 in flight, a pool small enough to evict; same tokens, invariants hold, no leaks |
| `out_of_blocks_is_an_error_not_a_crash` | pool exhaustion returns an error |
| `kv_byte_accounting` | the bytes reported for both caches |
| `stories15m_paged_matches_native` (opt-in) | real checkpoint: identical greedy text and prefill logits; same text again from the prefix cache |
| `empty_prompt_is_an_error_and_holds_no_blocks` | regression: an empty prompt is rejected (it used to underflow) and pins nothing |
| `failed_forward_passes_release_their_sequence` | a failed prefill or decode (past the context) releases the sequence, publishes nothing, and later requests still match native |

The synthetic config uses grouped-query attention (4 query heads, 2 K/V heads); `stories15M` is MHA.

GPU tests (`tests/gpu.rs`, `--features cuda`, need an NVIDIA GPU) compare the CUDA engine with Candle's native CUDA
cache and the CPU reference. They cover prefix hits, full hits, forks, interleaving with eviction, and a mixed
scenario in both attention modes, plus the real checkpoint (opt-in). The paged-attention kernel is also checked
directly against a CPU reference (GQA, out-of-order block ids, multi-token prefill at an offset) and for rejection
of invalid arguments, and on pools written by `PagedKvCache` itself (prefix-cache hit, copy-on-write fork).
Paged attention matches native within 1e-5, not bit for bit (different summation order).

The kernel crate has its own suites. `cargo test --release -p kvx-paged-attention --features standalone`
(no GPU) checks the CPU reference: a CPU emulation of the kernel matches dense attention on every case of the
GPU suite, deliberate kernel mistakes (causal off-by-one, missing causal mask, wrong GQA mapping, short sequence,
swapped table entries, wrong K/V plane) are detected, and the reference's layout formula equals
`kvcachex::BlockLayout`. `--features gpu-tests --test kernel_gpu` runs 1,624 kernel cases on the GPU (MHA/GQA/MQA,
head dims 1–256, block sizes 1–128, lengths around block boundaries, prefill and decode, up to the
12,160-position maximum, rejection beyond it, shared prefixes, numerical edge cases); unread pool memory is NaN,
so a wrong read cannot go unnoticed.

## What the benchmark is, and is not

`kvx-candle bench` is a **closed-loop, interleaved workload in one process** (CPU, or one GPU with `--device cuda`). All requests arrive at
t=0, up to `--concurrency` are in flight, and each step runs one model forward pass per in-flight request
(batch size 1, round-robin). It is not batched execution and not an inference server.

* *Throughput* is generated tokens divided by the wall time of that workload.
* *TTFT* is **queue-inclusive**: it counts time spent waiting behind earlier prompts. *Prefill latency* is
  each request's own prefill forward pass.
* *Rust heap peak* is peak Rust heap growth (global-allocator count), **not process RSS**.

Prefix caching helps only when prompts share full blocks of tokens: KVCacheX then skips recomputing them.
Candle's native cache has no cross-request reuse. Without reuse (`--workload unique`), KVCacheX does the
same work plus a block-table gather. `results/candle/` holds CPU results only; no number here is a production-serving speedup.
