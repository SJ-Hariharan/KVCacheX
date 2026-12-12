# ADR-0006: Candle reference integration (CPU) and the CUDA follow-up

**Status:** accepted for the CPU reference integration. CUDA steps 1–4 below are **built**. On one Kaggle
Tesla T4, the step 1–3 gather path was correct but **slower** than Candle's native cache (2026-11-16,
[results/candle-gpu/](../../results/candle-gpu/README.md)). Step 4, paged attention reading K/V through the block
table, was correct and **1.30–1.34× native throughput** in one run (2026-11-18,
[results/candle-gpu-paged/](../../results/candle-gpu-paged/README.md)), with the limits stated there.

## Context

KVCacheX was a tested cache manager with no inference runtime using it. The goal of this step is the
smallest honest end-to-end proof: a real runtime runs a real model with its K/V state in KVCacheX,
the outputs are checked against that runtime's native cache, and an A/B benchmark compares the two.

Rust runtimes considered (versions as fetched on 2026-11-16):

| runtime | KV-cache extension point | fit |
|---|---|---|
| **Candle 0.11.1** (`candle-core`, `candle-nn`, `candle-transformers`) | None. `models::llama::Cache` keeps `kvs` private; `models::llama2_c::Cache` makes `kvs` public, but both attention layers are private and grow the cache with `Tensor::cat` inside `forward`. | Pure Rust, CPU without system libraries, small public models (llama2.c TinyStories), same `cudarc` (0.19.10) as `CudaKvStorage`. Chosen. |
| mistral.rs | Has its own paged-attention engine and scheduler. | Replacing its cache means working inside a full serving engine; far larger surface. |
| burn / tch-rs / llama.cpp bindings | No KV-cache hook; tch-rs and llama.cpp need native libraries. | Heavier build, less control. |

## Decision

1. **Model:** Candle's `llama2_c` model with the TinyStories `stories15M` checkpoint (60.8 MB,
   6 layers, dim 288, 6 heads, context 256, MIT), pinned by revision and SHA-256
   (`scripts/fetch_tiny_models.sh`). Tokenizer: llama2.c's `tokenizer.bin`, ported in
   `integrations/candle/src/tokenizer.rs` (no `tokenizers` dependency). `stories260K` (GQA) can't be
   used: Candle 0.11.1's `.bin` reader assumes `n_kv_heads == n_heads`.
2. **Baseline:** `candle_transformers::models::llama2_c::Llama` with its native `Cache`, unmodified.
3. **KVCacheX path:** because there is no injection point, `PagedLlama` (`src/model.rs`, about 200 lines)
   re-expresses that model's forward pass. It loads the same weights by name from the same `VarBuilder`
   and applies the same Candle layers and ops in the same order. Only the cache differs: new K/V go into
   the sequence's blocks (`PagedKvCache::write_range`), and attention reads the sequence's K/V back
   in position order (`PagedKvCache::read_range_into`, added for this) and runs Candle's dense attention.
   This port is scoped to this one tiny reference model; it isn't a general model library.
4. **Isolation:** `integrations/candle` is its own Cargo workspace with its own lockfile. The default
   KVCacheX build and lockfile do not change. CI builds and tests it with synthetic weights (no download).
5. **CPU first.** This decision covered the CPU path only. The later CUDA path (below) keeps K/V on the
   device: it never moves GPU K/V through host memory.

## Consequences

- Correctness is checked directly: with no prefix hits the KVCacheX path is **bit-identical** to
  Candle's native cache (same logits, synthetic and real weights). With prefix hits the logits match to
  within 1e-4 and greedy tokens are identical (cached K/V came from a different prefill shape).
  Forks (copy-on-write), eviction, interleaved requests and pool exhaustion are tested.
- The benchmark (`results/candle/`) can show the effect of prefix reuse (fewer prefill tokens) and the
  overhead of the paged gather. It can't show kernel-level gains: the CPU path has no paged-attention kernel
  (the CUDA path's kernel came later, step 4 below).
- Each forward pass copies the sequence's K/V into a contiguous buffer. Candle's native cache does the
  same with `Tensor::cat`, so the two are comparable, but neither is how a production engine reads K/V.

## CUDA follow-up (steps 1–4 built)

Verified facts: `candle-core` 0.11.1 depends on `cudarc` =0.19.10, the same version as `CudaKvStorage`.
`CudaDevice::cuda_stream()` exposes Candle's `Arc<CudaStream>`, `CudaStorage::wrap_cuda_slice` /
`as_cuda_slice` convert between Candle storage and `CudaSlice<f32>`, and `CustomOp1::cuda_fwd` lets
external code return new device storage (`Tensor::from_storage` is crate-private). So a device-resident
path needs **no host round trip and no new kernel** for a first version:

1. `kvcachex` (feature `cuda`): `CudaKvStorage::on_stream(stream: Arc<CudaStream>, ..)` so the cache
   shares Candle's context and stream. Add device-side
   `PagedKvCache<CudaKvStorage>::{write_range_device, gather_range_device}`, which copy between a
   sequence's blocks and caller `CudaView`/`CudaViewMut` buffers with device-to-device `memcpy`, one per
   block run. These are safe cudarc calls, so `unsafe_code = "forbid"` stays.
2. `integrations/candle` (feature `cuda` → `candle-core/cuda`): a `KvBackend` trait in `PagedLlama` with
   CPU and CUDA implementations. The CUDA path writes K/V from Candle's device tensors and gathers into a
   device buffer that becomes a Candle tensor through a `CustomOp1`.
3. Validate on the Colab T4 notebook: extend it to build `integrations/candle --features cuda`. Candle's
   CUDA kernels compile with `nvcc`; whether candle-kernels 0.11.1 builds with Colab's CUDA 13.0 toolkit
   is **unverified**. Run the correctness tests against Candle's native CUDA cache and the same A/B benchmark
   with `cudaEventRecord` timing and `cuMemGetInfo` for device memory.
4. Later, a real paged-attention decode kernel (reads K/V through the block table, no gather) needs
   kernel launches. cudarc's `launch` is `unsafe`, so that step needs a separate crate with a reviewed
   `unsafe` boundary and an amendment to this workspace's `unsafe_code = "forbid"` rule.

### What was built (steps 1–3)

1. `kvcachex`: `CudaKvStorage::on_stream`, `stream`, `write_slots_from_device`, `read_slots_to_device`, and
   `PagedKvCache<CudaKvStorage>::{write_range_device, gather_range_device}` as planned, all safe cudarc calls.
   New GPU test `device_side_write_and_gather_match_host_path` (the storage GPU suite is now 10 tests).
2. `integrations/candle` (feature `cuda`): the trait is `KvTensors` (not `KvBackend`), with CPU and CUDA
   implementations. As first built and measured (2026-11-16), `src/cuda.rs` allocated new gather buffers on
   every step and adopted them as Candle tensors through a `CustomOp1`. It now gathers into one buffer per
   layer, reused across steps and filled in place through an `InplaceOp1`; this gather path remains
   available as `set_paged_attention(false)` / `--attention gather`. `kvx-candle --device cuda`.
3. Validation runs on Kaggle, not Colab (`notebooks/kvcachex_kaggle.ipynb`, generated by
   `scripts/make_kaggle_notebook.py`; [docs/kaggle.md](../kaggle.md)). candle-kernels 0.11.1 **did build** with
   Kaggle's CUDA 13.0 toolkit on a T4. Timing is wall-clock (each step's logits copy synchronizes the
   stream), not `cudaEventRecord`; device memory is sampled with `cuMemGetInfo`.

**Feature split in `kvcachex`.** Candle's own cudarc dependency selects `dynamic-linking` and
`cuda-version-from-build-system`, while the standalone `kvcachex` build selects `dynamic-loading` and
`cuda-12000`. Cargo unifies features, and cudarc 0.19.10's build script panics when `dynamic-loading` and
`dynamic-linking` are both active, so the library now has two features:
`cuda` (standalone: `cuda-api` + `cudarc/dynamic-loading` + `cudarc/cuda-12000`, unchanged behavior) and
`cuda-api` (the same API, leaving those two choices to the embedding runtime). `integrations/candle`
enables `kvcachex/cuda-api`. `cuda-api` alone, without such a runtime, fails in cudarc's build script by
design. A consequence of `dynamic-linking`: the Candle CUDA build links `libcuda` at build time, which is
why the Kaggle notebook sets `LIBRARY_PATH` and `LD_LIBRARY_PATH` (docs/kaggle.md).

**Result of steps 1–3 (one run, [results/candle-gpu/](../../results/candle-gpu/README.md)).** On one Kaggle
T4 (f32 `stories15M`, 16 requests): KVCacheX (gather) vs native CUDA logits identical or within 4.29e-6, same greedy
tokens everywhere. Throughput: `kvcachex-prefix` was **−11.2% (C=1) and −9.9% (C=4)** vs native on
`shared-prefix`, and the KVCacheX arms were 0.88–0.90× native on `unique`, although prefix reuse cut prompt
tokens computed by 69–78%. (The same run's CPU arms showed +17.1% / +21.9% for `kvcachex-prefix`; those are CPU
numbers.) That run measured the gather **with new buffers allocated every step**. Reusing the buffers per layer
was measured in the step-4 run as `cuda-gather`: 0.91–0.95× native, so reuse alone did not remove the slowdown.

### Step 4: paged attention (built 2026-11-16, measured 2026-11-18)

* **Kernel:** `integrations/candle/paged-attention` (crate `kvx-paged-attention`), one CUDA kernel
  (`src/kernel.cu`) compiled at run time with NVRTC (once per process and architecture). For `n` queries at
  positions `index_pos..` it computes causal softmax attention over positions `0 ..= index_pos + i`, with
  grouped-query heads (`kv_head = head / (n_heads / kv_heads)`), reading K and V **in place** from the pool
  through the block table using `BlockLayout`'s addressing. One thread block per (query, head); scores in shared
  memory (at most 12,160 attended positions per launch; 12,288 as first written, corrected 2026-12-08 because
  the static reduction buffer also counts). Untuned.
* **`unsafe` boundary (the amendment step 4 called for):** the workspace-wide `unsafe_code = "forbid"` is
  unchanged for `kvcachex`, `kvx` and `kvcachex-candle`. The kernel crate is separate, with `unsafe_code = "deny"`
  and clippy's `undocumented_unsafe_blocks` / `multiple_unsafe_ops_per_block` denied. It contains exactly one
  `unsafe` operation, the kernel launch, with a SAFETY comment. Its safe wrapper (`PagedAttention::forward`)
  validates every index the kernel can form before launching: pool length against the layout, layer, head
  counts, q/out lengths, table coverage, every used block id `< num_blocks`, shared-memory size and integer
  ranges. It uploads the block table itself, only when it changes. The crate has no dependency on `kvcachex`.
  `kvcachex` gained one read-only accessor, `CudaKvStorage::device_buffer()`; allocator semantics are unchanged.
* **Integration:** `KvTensors::attend` returns attention output directly (`None` → gather + Candle attention).
  The CUDA engine uses it by default; `set_paged_attention(false)` / `kvx-candle --attention gather` selects the
  gather path, and the benchmark JSON records which ran (`kvcachex_attention`).
* **Tests (all passed on the T4):** the existing GPU scenarios now run on paged attention. A mixed scenario
  (partial and full prefix hits, a copy-on-write fork, interleaving, eviction) runs in both modes against
  Candle's native cache. The kernel is checked directly against a CPU reference (GQA, out-of-order block ids,
  multi-token prefill at an offset) and for rejection of each class of invalid argument. The paged path is
  within 3.1e-6 of native logits but no longer bit-identical (different summation order).
* **Result (one run):** paged attention 1.29–1.31× native without prefix reuse, and `kvcachex-prefix` 1.30–1.34×,
  on both workloads at C=1 and C=4; outputs identical to native in every rep. Most of the gain comes from
  replacing Candle's unfused per-layer attention (cat + transposes + matmuls + softmax) with one kernel and no
  K/V copies, which matters most for a tiny, launch-bound model. Prefix reuse adds 0.2–3.4% on top. One GPU, one
  session, f32, batch size 1; not a statement about large models, long contexts or serving.

## Free GPU options for step 3 (researched 2026-11-16)

From official documentation, collected for this project; nothing was signed up for, billed or started.

| option | what it offers | constraint |
|---|---|---|
| Google Colab (free tier) | T4 GPU in notebooks; the existing `notebooks/kvcachex_colab.ipynb` already passed the storage tests there (`results/gpu/`) | availability and usage limits vary ([FAQ](https://research.google.com/colaboratory/faq.html)) |
| Kaggle Notebooks | notebook GPUs; the 2026-11-16 run got a **Tesla T4** (an earlier draft of this table said P100; a P100 is untested here) | weekly quota, queue and session limits ([docs](https://www.kaggle.com/docs/notebooks), [GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)) |
| Google Cloud Free Trial | $300 / 90 days for eligible new accounts | a non-billable trial **cannot attach GPUs** or request quota; GPUs need a billing upgrade, which can incur charges ([free features](https://docs.cloud.google.com/free/docs/free-cloud-features), [GPUs](https://docs.cloud.google.com/compute/docs/gpus/about-gpus)) |
| NVIDIA LaunchPad | free, time-limited guided labs | not general-purpose GPU time ([page](https://www.nvidia.com/en-us/data-center/enterprise-software/)) |
| Modal (Starter) | $30/month of included compute credit | credit-based usage that can bill beyond credits; needs explicit spend controls and approval ([pricing](https://modal.com/pricing)) |

**What was used:** Kaggle, on a T4 (the Colab notebook remains the storage-only path). Colab is the
fallback. Both need the repository owner to start the notebook session; no paid option was used or will be
without explicit approval.
