# kvcachex-candle: Real LLM Inference on KVCacheX (CPU SIMD HND & CUDA Split-K / Flash)

`kvcachex-candle` runs real language models inside the [Candle](https://github.com/huggingface/candle)
runtime with all attention K/V state stored, shared, quantized, and attended in place by **KVCacheX v2**,
benchmarked head-to-head against Candle's unmodified native KV cache on identical weights and prompts.

It lives in a separate Cargo workspace (`integrations/candle`) so Candle's dependency tree never enters the
core zero-dependency `kvcachex` crate or its lockfile.

## Supported Models & Execution Paths

1. **`PagedQuantizedLlama` (`src/gguf.rs`) — Quantized GGUF Llama / Llama 3.x Checkpoints**
   * Loads standard GGUF files (`Q8_0`, `Q4_K_M`, `Q4_0`, `Q6_K`, etc.) directly via `candle_core::quantized::gguf_file` (RMSNorm, RoPE with checkpoint `rope_theta`, grouped-query attention, SwiGLU MLP, tied or untied output heads).
   * Compares `NativeGgufEngine` (`candle_transformers::models::quantized_llama::ModelWeights`) directly against `PagedGgufEngine<CpuKvStorage>` and `PagedGgufEngine<CudaKvStorage>`.
2. **`PagedLlama` (`src/model.rs`) — Full-Precision `llama2.c` Checkpoints**
   * Runs TinyStories `stories15M.bin` (and synthetic GQA test models) across closed-loop concurrent workloads (`generate`, `bench`, `quality`).

### Execution Backends

* **CPU Zero-Copy SIMD `BlockOrder::Hnd` (`--features simd`)**:
  * Stores K/V in `BlockOrder::Hnd` across all 7 convert-once formats (`f32`, `f16`, `bf16`, `fp8-e4m3`, `int8`, `int4`, `turbo-int4`).
  * Runs zero-copy paged attention directly over block runs via `attend_with_pool` / `attend_fast` (`AttendPool` + ARM64 NEON/`fcvtl`/`fcvtn` or runtime-dispatched x86_64 AVX2+FMA+F16C). A dense `--attention gather` baseline remains selectable for A/B comparison.
* **NVIDIA CUDA (`--features cuda`)**:
  * Stores K/V on Candle's CUDA stream in `CudaKvFormat::{F32, F16, Int8}` with fused on-device write kernels (`kvx_write_kv_f16` round-to-nearest-even, `kvx_write_kv_i8` per-head absmax).
  * Runs **`Algorithm::SplitK`** paged decode by default (no 12,160-token shared-memory ceiling, online softmax per warp, in-register `f16`/`int8` dequantization) and opt-in **Tensor-Core Flash Prefill** (`--flash-prefill true`, `mma.sync` `m16n8k8` on `sm_75+` for `head_dim` 64/128).
  * `kvcachex-candle` maintains `unsafe_code = "forbid"`; the NVRTC kernel wrapper lives in `paged-attention/` (`unsafe_code = "deny"`, index-validated before launch).

## Commands

### 1. Synthetic & TinyStories Correctness, Benchmarks, and 7-Format Perplexity

```bash
./scripts/fetch_tiny_models.sh        # downloads & SHA-256 verifies stories15M.bin (~61 MB)
cd integrations/candle

# CPU correctness & all-7-format KV variant tests (no model download needed)
cargo test --release
cargo test --release --features simd

# End-to-end generation, closed-loop benchmark, and 7-format perplexity/top-1 quality audit
cargo run --release --features simd --bin kvx-candle -- generate \
  --engine kvcachex-prefix --prompt "Once upon a time" --steps 64
cargo run --release --features simd --bin kvx-candle -- bench \
  --workload shared-prefix --concurrency 4 --attention paged --kv-format f16
cargo run --release --features simd --bin kvx-candle -- quality
```

### 2. Real Llama 3.2 1B & 3B GGUF Benchmarks (`gguf-bench`)

Runs `Cold 512`, `Cold 1,024`, and `Warm 1,024` (960-token cached system/context prefix + 64-token query suffix) head-to-head against unmodified `candle-native` and reports TTFT, decode tok/s, peak KV bytes, and greedy token agreement:

```bash
cd integrations/candle

# Apple Silicon / x86_64 CPU with zero-copy SIMD HND + persistent 4-thread AttendPool
cargo run --release --features simd --bin kvx-candle -- gguf-bench \
  --model /path/to/Llama-3.2-1B-Instruct-Q8_0.gguf \
  --device cpu --kv-format f32 --threads 4

# Quantized Hadamard-space TurboInt4 KV (7.1x-7.5x smaller KV cache on CPU)
cargo run --release --features simd --bin kvx-candle -- gguf-bench \
  --model /path/to/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  --device cpu --kv-format turbo-int4 --threads 4

# NVIDIA GPU (Split-K decode + Tensor-Core Flash Prefill + F16 or Int8 GPU KV)
cargo run --release --features cuda,simd --bin kvx-candle -- gguf-bench \
  --model /path/to/Llama-3.2-1B-Instruct-Q8_0.gguf \
  --device cuda --kv-format f16 --flash-prefill true
```

### 3. CUDA Kernel & Integration Test Suites

Requires an NVIDIA GPU and the CUDA toolkit (`nvcc` + `libnvrtc`); tests fail explicitly (never skip) if no GPU is present:

```bash
cd integrations/candle
cargo test --release --features cuda --test gpu -- --test-threads=1
cargo test --release -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1
cargo test --release -p kvx-paged-attention --features gpu-tests --test batch_gpu -- --test-threads=1

# Standalone CUDA kernel microbenchmarks
cargo run --release -p kvx-paged-attention --features standalone --bin kvx-attn-bench -- --quick
cargo run --release -p kvx-paged-attention --features standalone --bin kvx-format-bench -- --quick
cargo run --release -p kvx-paged-attention --features standalone --bin kvx-batch-bench -- --quick
```

## Results Summary (Unverified)

> No raw logs of these runs are committed, neither for the NVIDIA L4 nor for the M1. The comparison is with Candle's own native engine, not with `llama.cpp`.
> "Warm" means that the prompt's prefix was already in KVCacheX's cache, while `candle-native` reads the prompt again.

### Real `Llama-3.2-1B-Instruct-Q8_0.gguf` on NVIDIA L4 (24 GiB, `sm_89`, CUDA `13.0`)

| workload | engine / KV | TTFT | decode | KV pool | vs `candle-native` |
|---|---|---:|---:|---:|---|
| Cold 1,024 | `candle-native` (`f32`) | 168 ms | 104.14 tok/s | 65 MiB | 1.00x |
| Warm 1,024 | `candle-native` (`f32`) | 166 ms | 104.45 tok/s | 65 MiB | 1.00x |
| Cold 1,024 | **`kvcachex-prefix` (`f16` + Flash)** | **62 ms** | **138.31 tok/s** | **64 MiB** | **2.71x cold TTFT, +32.8% decode** |
| Warm 1,024 | **`kvcachex-prefix` (`f32` Split-K)** | **25 ms** | **141.81 tok/s** | 128 MiB | **6.64x warm TTFT, +35.8% decode, 100.0% agree** |
| Warm 1,024 | **`kvcachex-prefix` (`f16` + Flash)** | **12 ms** | **142.42 tok/s** | **64 MiB (2x)** | **13.83x warm TTFT (-92.8%), +36.4% decode** |
| Warm 1,024 | **`kvcachex-prefix` (`int8` + Flash)** | **12 ms** | **140.39 tok/s** | **34 MiB (3.8x)** | **13.83x warm TTFT (-92.8%), +34.4% decode** |

### Real `Llama-3.2-1B` (`Q8_0`) & `Llama-3.2-3B` (`Q4_K_M`) on Apple M1 CPU (`--features simd`, 4 threads)

| model | workload | `candle-native` | **`kvcachex-prefix`** | gain vs `candle-native` |
|---|---|---:|---:|---|
| Llama 3.2 1B (`Q8_0`) | Warm 1,024 | 6.522 s · 18.32 tok/s | **0.731 s · 29.69 tok/s** (`f32`, 100% agree) · **31.93 tok/s** (`f16`) · **28.31 tok/s** (`turbo-int4`, 36 MiB) | **8.9x TTFT, +62% to +74% decode, 7.1x smaller KV** |
| Llama 3.2 3B (`Q4_K_M`) | Warm 1,024 | 45.378 s · 7.03 tok/s | **3.523 s · 14.33 tok/s** (`f32`, 100% agree) · **13.30 tok/s** (`f16`) · **11.25 tok/s** (`turbo-int4`, 59.5 MiB) | **12.9x TTFT, 2.04x decode, 7.5x smaller KV** |

## Test Coverage

* `tests/correctness.rs` (9 tests): bit-identical logits vs native cache without prefix hits, multi-block prefix hits, full-prompt hits, COW forks on shared partial blocks, interleaved eviction pressure, OOM atomicity, empty-prompt rejection, failed-step cleanup, and byte accounting.
* `tests/kv_variants.rs` (6 tests): all 7 CPU KV formats (`f32`, `f16`, `bf16`, `fp8-e4m3`, `int8`, `int4`, `turbo-int4`) with zero-copy HND `AttendPool`, host-tier eviction/restoration, and `gather` vs `paged` agreement.
* `tests/gpu.rs` (8 active + 1 real-model test): CUDA `Split-K` + `F32`/`F16`/`Int8` prefix hits, forks, eviction, and device-pool invariants against Candle's native CUDA cache.
* `paged-attention/tests/{kernel_gpu.rs, batch_gpu.rs}`: 1,624+ single-sequence and batched GPU kernel cases across MHA/GQA/MQA, head dims, shuffled block tables, contexts up to 65,537 tokens, `f32`/`f16`/`int8` write bit-exactness, and Tensor-Core Flash Prefill accuracy against an `f64` reference with NaN-poisoned unread pool memory.
