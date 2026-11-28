# KVCacheX — GPU-validation release: implementation report

_Date: 2026-11-28. Machine: Apple M1 (4P+4E), 8 GB, macOS 15.5, rustc/cargo 1.99.1. No NVIDIA GPU was
available. Scope: KVCacheX only (MiniInfer untouched)._

**Bottom line.** The previously uncommitted CUDA milestone is now committed. Five correctness bugs found
by the 2026-11-27 audit (or while checking its findings) are fixed, each with a regression test that fails
on the old code. A systematic GPU test suite, three benchmark suites and a one-command runbook are ready
for an independent NVIDIA run. Everything that can run on the Mac passes. **Nothing in this release has run
on a GPU.** The GPU suites are compiled. On the Mac they are only shown to fail cleanly, which is what they
should do without a device.

## 1. Initial repository state

| | |
|---|---|
| path / remote | `/Users/hariharan/Desktop/claude/kvcachex`, `origin = https://github.com/SJ-Hariharan/KVCacheX.git` |
| HEAD / branch | `3ad9f1e` "Add Candle CPU benchmark results, ADR-0006 and docs", `main` (only branch) |
| working tree | 25 tracked files modified or intent-to-add (+2,747 / −124), 95 untracked files: `docs/kaggle.md`, `notebooks/kvcachex_kaggle.ipynb`, `results/candle-gpu{,-paged}/**` (reports, raw JSON, Kaggle run records, step logs) |
| ignored | `target/`, `.cargo-home/`, `dist/*.zip` (Colab archives), `integrations/candle/models/` (61 MB checkpoints), `integrations/candle/target/`, `CLAUDE.md`, `.claude/`, `.DS_Store` |
| baseline backup (outside the repo) | `/Users/hariharan/Desktop/claude/kvcachex-baseline-2026-11-28/`: `HEAD.txt`, `status.txt`, `tracked.patch` (binary diff), `untracked.tar.gz` + `untracked.sha256` (95 files), `tracked-worktree.sha256` |

Classification of the uncommitted work: **source** (CUDA device write/gather and `on_stream` in
`crates/kvcachex/src/storage/{mod,cuda}.rs`; `integrations/candle/src/cuda.rs`; the
`integrations/candle/paged-attention/` crate; engine/model/bin changes), **tests** (`crates/kvcachex/tests/gpu.rs`,
`integrations/candle/tests/gpu.rs`), **docs** (README, release notes, progress, ADR-0006, Candle README,
`docs/kaggle.md`), **tooling** (`scripts/make_kaggle_notebook.py`, `scripts/candle_report.py`, generated
notebook), **reproducible results** (`results/candle-gpu*/`: reports, raw JSON, run records and logs, ~2 MB,
no secrets). No large or sensitive files were among them. Everything was kept and committed. Generated build
output, model files and archives stay ignored.

The first commit on the branch restores the original uncommitted work **byte for byte** (staged from the
baseline backup), so a reviewer can see what existed before this release and what changed afterwards.

## 2. Changes implemented

| area | change |
|---|---|
| core library | failure-handling and overflow fixes in `PagedKvCache` (section 4); `DType::Int8`; storage-is-f32 documented on `DType`; `kvcachex::cudarc` re-export (feature `cuda-api`) |
| `kvx` CLI | per-subcommand `--help`/`-h`; unknown flags rejected (exit 2); `estimate` states f32 storage; `gpu-bench` gains `--rounds`, raw samples, device-side write/gather, allocation timing, refuse-to-overwrite |
| CUDA storage tests | +5 tests (15 in total): cross-stream ordering, many queued ops with one final sync, parent+child partial-block COW, device range boundaries / invalid inputs / huge starts, repeated cache create-fill-drop cycles with memory check |
| paged-attention crate | wrapper hardening (finite `scale`, `MAX_CONTEXT` public and checked first, upload cache cleared before upload, NVRTC arch fallback + `ptx_arch()`); new `reference` module (independent dense CPU reference, kernel emulation with deliberate mutations, shared case suite); `tests/layout.rs` (reference layout = `kvcachex::BlockLayout`); `tests/kernel_gpu.rs` (9 GPU tests, 1,624 cases); `kvx-attn-bench` (Benchmark B) |
| Candle integration | empty-prompt rejection; failed prefill/decode releases the sequence; +2 CPU tests; GPU: kernel on pools written by `PagedKvCache` (prefix hit, COW fork), real-model test also vs KVCacheX-CPU with JSON output; `kvx-candle` flag validation, IQRs, non-functional device-memory metric replaced, refuse-to-overwrite |
| handoff | `GPU_VALIDATION.md`, `scripts/run_gpu_validation.sh`, `scripts/gpu_env.py`, `scripts/gpu_summary.py`; Kaggle generator gains a validation-suite cell; `notebooks/kvcachex_gpu_validation.ipynb` pinned to this branch |
| CI | new `cuda-compile.yml` (NVIDIA CUDA 12.4 devel container, no GPU): `nvcc --ptx` of the kernel for 4 architectures, clippy with all features, kernel crate + GPU tests + bench build, Candle `--features cuda` clippy (builds Candle's CUDA kernels). `ci.yml` adds the kernel CPU-reference tests, a fail-clearly check for the kernel GPU tests, and script syntax / refuse-without-GPU checks |
| docs | README status table with evidence levels; the 1.30–1.34× result qualified everywhere it appears; simulator "steps" labelled as non-time; stale "MiniInfer integration: not started" corrected; GPU benchmark methodology; provenance notes on the author's T4 results |

## 3. Important design decisions

* **Independent reference.** The GPU kernel tests compare against `dense_attention`, which works on logical
  `[position][kv_head][d]` K/V and never sees a block table. Data reach the kernel through
  `scatter_into_pool`, whose layout formula is checked against the library's `BlockLayout` on the CPU. A
  second test runs the kernel on pools that `PagedKvCache` itself wrote. A shared misunderstanding of the
  layout between kernel and test therefore cannot pass both.
* **NaN-filled pools.** Every pool element the kernel must not read is NaN, so any out-of-sequence read
  (wrong block, past the causal boundary, wrong layer/plane) produces a non-finite output.
* **Test sensitivity shown on the Mac.** A CPU emulation of the kernel with six deliberate mistakes
  (causal off-by-one, no causal mask in a chunk, wrong GQA map, short sequence, swapped table entries, K read
  from the V plane) is detected by the same comparison. The whole GPU case list also passes on the
  non-mutated emulation with the GPU tolerances, which catches harness or tolerance mistakes before a GPU run.
* **Tolerance.** `|gpu − ref| ≤ atol + 1e-4·|ref|`, `atol = 1e-5·max(1, √(L/256))` (f32 kernel vs f64
  reference, inputs in [−1, 1]), all outputs finite. Max errors are recorded per case in
  `kernel-accuracy.jsonl`.
* **Copy failures poison.** After `CacheManager::append_tokens` re-points the block table, *any*
  `copy_block` failure poisons the cache. The alternative, validating the copy before mutating, would need
  the manager to know storage-specific errors. Poisoning keeps the manager storage-agnostic and is
  conservative.
* **Benchmark B compares the kernel with itself.** The kernel runs on a contiguous single-block layout
  versus paged layouts, which isolates block-table/layout cost. There is no optimised dense kernel to compare
  against, so no fusion or paging benefit is claimed. Benchmark C keeps the existing Candle-native baseline
  and labels it as weak.
* **Kernel crate builds without Candle.** The kernel tests and Benchmark B need only the driver and NVRTC.
  A failing Candle CUDA build therefore does not hide kernel results.
* **Unchanged:** single-owner manager, metadata/storage split, zero default dependencies,
  `unsafe_code = "forbid"` everywhere except the one reviewed kernel launch, f32 storage, the kernel algorithm.
* **Generation on revival (audit L3)** was examined and left as designed. A block revived by a prefix hit
  holds identical, verified content, and an existing unit test asserts this behaviour. `decref` is
  crate-private, so external code cannot misuse a stale-but-equal handle.

## 4. Bugs fixed and regression tests

Each regression test was run against the pre-fix code in a scratch copy and **fails there**. All pass now.

| # | bug (audit ref) | severity | fix | regression test |
|---|---|---|---|---|
| 1 | non-fatal `copy_block` error after the block table moved left the cache unpoisoned, the fork's tail pointing at an uncopied block (L2) | medium (latent; no current backend returns it) | any COW copy error poisons | `storage::tests::non_fatal_copy_error_after_metadata_change_still_poisons` |
| 2 | fatal device errors on read paths (`&self`) never poisoned | medium | poison is a `OnceLock`; reads go through `storage_result` | `storage::tests::fatal_read_error_poisons_cache` |
| 3 | `start + n` unchecked: `read_range_into(seq, usize::MAX, ..)` returned `Ok(())` with untouched buffers in release (debug panic); same pattern in write/device paths | medium | `checked_add` → `PositionOutOfRange` | `storage::tests::huge_start_positions_are_errors_not_overflow`; GPU `device_range_boundaries_and_invalid_inputs` |
| 4 | `KvxEngine::prefill` underflow on an empty prompt (L1) | low | explicit error in both engines | `empty_prompt_is_an_error_and_holds_no_blocks` |
| 5 | a failed prefill leaked its sequence (pinned blocks); a failed decode left an uncomputed reserved slot that the next step would attend over (found while fixing 4) | medium | release on failure; a failed decode ends the request | `failed_forward_passes_release_their_sequence` |
| 6 | `kvx <cmd> --help` ran the command; misspelled flags silently used defaults (L5) | low | `--help`/`-h`, per-command known-flag sets | `kvx` `tests/cli.rs` (3) + 2 unit tests |
| 7 | `DType::parse("int8")` → `Fp8` (L7); f16 estimates vs f32 storage not stated (M2) | low | `DType::Int8`; docs + `kvx estimate` note | `geometry` parse test |
| 8 | device-memory "peak" metric 0.0 MiB for every arm (M5) | reporting | removed; a device-wide sample labelled as context only (schema 2) | report-script and summary changes |
| 9 | wrapper: a failed table upload could leave a stale upload cache; non-finite scale accepted | low | clear cache before upload; reject | GPU `alternating_block_tables_…`, `numerical_edge_cases` |

Also checked and found correct: CUDA drop order (buffer → stream → context, by field order), same-stream
ordering of writes, COW copies and kernel launches, `copy_block` disjoint views, block-generation handling,
publish-after-compute, failure atomicity of `OutOfBlocks`.

## 5. Exact Mac commands and results

All runs used `source ./env.sh`, `--offline --locked` and scratch `CARGO_TARGET_DIR`s outside the
repository.

| command | result |
|---|---|
| `cargo fmt --all -- --check` | pass |
| `cargo test --offline --locked --workspace --release` | **pass: 73** (lib 49, baseline_props 3, concurrency 1, model_based 3 × 512 cases, kvx unit 12, kvx cli 3, doctests 2); `tests/gpu.rs` compiles to 0 tests without `cuda` |
| `cargo test --offline --locked -p kvcachex --release --features degenerate-hash` | pass: 57, 1 ignored (`hash_depends_on_every_input`, by design) |
| `cargo clippy --offline --locked --all-targets --all-features -- -D warnings` | pass (compiles the CUDA storage, `kvx` GPU commands and CUDA tests) |
| `cargo check --offline --locked --features cuda -p kvcachex -p kvx --all-targets` | pass |
| `cargo test --offline --locked --doc -p kvcachex` | pass: 2 |
| `kvx simulate --workload shared-prefix --requests 100 --check-every 10` | pass (invariants) |
| `kvx simulate --workload mixed --seed 1 --requests 400` | **reproduces exactly**: contiguous 7332 / paged 3871 steps, waste 37.6% → 0.8% |
| `cargo test … -p kvcachex --features cuda --test gpu -- --test-threads=1` | 15 failed, each with "GPU tests were requested … no usable CUDA device" (**not hardware-verifiable here**) |
| `integrations/candle`: `cargo fmt -- --check`; `cargo clippy --locked --release --all-targets -- -D warnings` | pass; pass |
| `integrations/candle`: `cargo test --locked --release` | pass: 9 (correctness vs Candle native, incl. 2 new), real-model test ignored |
| `integrations/candle`: `cargo test --locked --release -- --ignored` | pass: 1 (`stories15m_paged_matches_native`, CPU, local fixture) |
| `integrations/candle`: `cargo test --locked --release -p kvx-paged-attention --features standalone` | pass: 7 (reference, mutation detection, GPU case list on the CPU emulation, layout vs `BlockLayout`) |
| `integrations/candle`: `cargo clippy … -p kvx-paged-attention --features gpu-tests --all-targets -- -D warnings` | pass |
| `integrations/candle`: `cargo test … -p kvx-paged-attention --features gpu-tests --test kernel_gpu` | 9 failed: "CUDA driver library could not be loaded" (**not hardware-verifiable here**) |
| `kvx-candle bench` (CPU, local model) | ran; same-as-native true for all arms (smoke check only, not a result) |
| `scripts/run_gpu_validation.sh --quick` | exit 2: "required tools not found: nvidia-smi" (correct refusal) |
| the same with a fake `nvidia-smi` shim (plumbing dry run, scratch output) | CPU steps ok; storage/kernel/Candle-CUDA GPU steps FAILED explicitly; model steps "not run"; `STATUS: FAIL`, exit 1; summary files written |
| `scripts/gpu_summary.py` on a synthetic run dir | correct status, tables, refuses to overwrite |

Not run on the Mac: anything executing CUDA, and timed benchmarks. The M1 numbers would not be evidence for
GPU claims, and the existing reports already hold the M1 results.

## 6. CUDA compilation status

| level | status |
|---|---|
| Rust code of the CUDA storage, `kvx` GPU commands and GPU tests (`kvcachex --features cuda`) | **compiled on the Mac** (clippy `-D warnings`, `cargo check`) |
| `kvx-paged-attention` with `standalone`/`gpu-tests`, its GPU tests and `kvx-attn-bench` | **compiled on the Mac** (clippy `-D warnings`) |
| Candle integration with `--features cuda` (`src/cuda.rs`, `tests/gpu.rs`, `kvx-candle` CUDA paths) | **not compilable on the Mac** (Candle's kernels need `nvcc`); compiled by the new `cuda-compile` CI job (see section 11 for its result) |
| CUDA C source of the paged-attention kernel | `nvcc --ptx` for compute_60/75/80/90 in the `cuda-compile` CI job; NVRTC compiles it at run time on the GPU machine |
| CUDA device initialised / GPU tests executed / GPU benchmarks executed | **no**: needs NVIDIA hardware |

## 7. GPU tests prepared

| suite | command | tests |
|---|---|---|
| CUDA storage | `cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1` | 15: visibility; residency; write/read every slot; D2D copy both directions; invalid args; oversized alloc; memory returned; COW on device; 24-case model-based property test; device write/gather vs host; cross-stream ordering; queued ops; parent+child partial COW; device boundaries; lifecycle cycles |
| kernel (standalone) | `integrations/candle`: `cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1` | 9 tests / 1,624 cases: arch report; MHA/GQA/MQA × head dims {1,16,48,64,100,128,160,256} × block sizes {1,4,16,32} × boundary lengths × {decode, chunk}; full prefill; long contexts to 12,288; rejection beyond; shared-prefix tables; table-cache staleness; numerical edge cases (q = 0, large logits, scale 0, 1e20 values, NaN scale); invalid arguments |
| Candle CUDA | `integrations/candle`: `cargo test --locked --release --features cuda --test gpu -- --test-threads=1` | 8: paged vs native vs CPU; prefix/full hits/fork; interleaving + eviction; gather buffer reuse; mixed scenario both modes; kernel vs reference; kernel rejects; **new** kernel on `PagedKvCache`-written pools |
| real model | the same with `-- --ignored` | stories15M: KVCacheX CUDA vs native CUDA, native CPU, **KVCacheX CPU**; tokens + logit diffs → `real-model.json` |

## 8. GPU tests not yet executed

All of section 7, plus Benchmarks A, B and C. None has run on this code. The author's earlier T4 runs
covered the predecessors of 10 storage tests, 7 Candle GPU tests and the real-model test. They ran from
"commit `3ad9f1e` + patch", one session each. The new tests and the wrapper changes have never run on a GPU.

## 9. Benchmark methodology

Details in `GPU_VALIDATION.md` §8 and `docs/benchmarking.md`. In short:
**A storage**: wall clock per op including a stream sync, 5 rounds × (20 warm-up + 200 reps), CUDA/CPU order
alternating, median/IQR of per-round medians, raw samples.
**B attention**: CUDA events around 50 launches after 10 warm-up launches, 7 rounds, arm order rotated,
median/IQR, every (shape, arm) verified against the CPU reference before timing. Arms: shuffled paged,
in-order paged, contiguous (same kernel). Shapes: MHA/GQA/MQA, d 64/128, L 128…12,288, decode and 16-query
chunks.
**C end to end**: stories15M f32; native vs KVCacheX (± prefix cache), KVCacheX paged and gather;
shared-prefix/unique; concurrency 1/4; 1 warm-up + 5 reps, arms interleaved and rotated; medians + IQR;
output equality with native checked every rep.
All benchmarks: unique run directory, no overwrite, commit + commands + environment recorded, no speed target.
A slower result is reported as is.

## 10. Files and commits

New files: `GPU_VALIDATION.md`, `KVCacheX_IMPLEMENTATION_REPORT.md`, `scripts/{run_gpu_validation.sh,
gpu_env.py, gpu_summary.py}`, `.github/workflows/cuda-compile.yml`, `crates/kvx/tests/cli.rs`,
`integrations/candle/paged-attention/src/{reference.rs, bin/kvx-attn-bench.rs}`,
`integrations/candle/paged-attention/tests/{kernel_gpu.rs, layout.rs}`, `notebooks/kvcachex_gpu_validation.ipynb`,
plus the previously untracked work (section 1).

Commits on `kvx/gpu-validation-release` (on top of `3ad9f1e`), in order:

1. Commit the Candle CUDA path, paged-attention kernel and T4 evidence (the original uncommitted work, unchanged)
2. PagedKvCache: poison on any COW copy failure and on fatal read errors; checked ranges
3. kvx: --help and unknown-flag rejection; DType::Int8; state f32 storage in estimates
4. Candle integration: reject empty prompts; release sequences after failed steps
5. GPU test suites: CUDA storage ordering/COW/boundaries; standalone kernel suite with CPU reference
6. Benchmarks: storage rounds and D2D ops, attention-kernel bench, e2e metric fixes
7. GPU validation runbook, entry script, environment capture and summary; Kaggle validation notebook
8. CI: compile all CUDA paths in the CUDA container; kernel reference tests
9. Docs: evidence-level status, qualified GPU claims, methodology; implementation report

(`git log --oneline 3ad9f1e..kvx/gpu-validation-release` gives the SHAs.)

## 11. Feature branch and push status

* Branch `kvx/gpu-validation-release` pushed to `origin` (`https://github.com/SJ-Hariharan/KVCacheX.git`) without
  force. GitHub confirmed `refs/heads/kvx/gpu-validation-release` at `6511eb3` (the docs commit; this status
  update is the commit after it). The local pre-push gate passed: fmt, clippy `-D warnings` with all features,
  workspace tests, degenerate-hash tests, and the Candle fmt/clippy/tests.
* Pull request: https://github.com/SJ-Hariharan/KVCacheX/pull/1 (base `main`). It is **not merged**.
* CI (`ci`, `cuda-compile`) was still running when this was written; see the PR checks. The `cuda-compile` job
  is the first compile of the Candle `--features cuda` code from this release. A failure there would be a
  compile problem, never a GPU result.

## 12. Exact instructions for the friend

1. `git clone https://github.com/SJ-Hariharan/KVCacheX.git && cd KVCacheX && git checkout kvx/gpu-validation-release`
2. Check `nvidia-smi` and `nvcc --version` (toolkit ≤ driver CUDA version; toolkit ≤ 13.4).
3. `./scripts/run_gpu_validation.sh --quick`, then `./scripts/run_gpu_validation.sh --full`.
4. Open `results/gpu-validation/<run>/benchmark-summary.md`.
5. `git switch -c gpu-results/<run>`, `git add results/gpu-validation/<run>`, commit, push (fork if needed),
   open a PR against `kvx/gpu-validation-release`. Do not change code to make tests pass.

Full runbook: `GPU_VALIDATION.md`.

## 13. Remaining limitations

* No GPU execution of anything in this release. The Candle CUDA code is compiled only in CI.
* f32-only storage and kernel; the kernel is limited to 12,288 positions and is untuned (one block per
  (query, head), no split-K, uncoalesced K, one launch per sequence per layer).
* No comparison against an optimised dense attention kernel. Benchmark C's baseline is weak by construction.
* End-to-end model is 15M parameters at context 256.
* Pageable host memory, single stream, eager pool allocation, no batch API.
* `SharedCacheManager` does not scale (by design).
* The `cuda-compile` container image is pinned by tag, not digest.

## 14. Next recommended milestone

**Independent GPU validation and a second session.** Run `--quick` and `--full` on the friend's GPU and
merge the results via PR. Repeat on another day, or on a second GPU model, to measure session-to-session
spread. Then use Benchmark B to decide whether the kernel needs work. If block-table traversal is a
measurable cost at long contexts, or the 12,288 limit binds, the evidence-backed next step is a split-K /
online-softmax kernel with coalesced K loads. Before any claim, measure it against an optimised dense
baseline (cuBLAS-based or FlashAttention-class). Batching, MiniInfer integration and Metal stay out of
scope until this is done.
