# Progress

_Last updated: 2026-12-08 (branch `kvx/borrowed-runs` on `kvx/coherent-system`: borrowed block-run reads; CPU-verified, no GPU run)_

## Done (2026-12-08, branch `kvx/borrowed-runs`, commit `05fbe49`)
- `PagedKvCache::<CpuKvStorage>::read_runs(seq, layer, range) -> Vec<KvRun>`: zero-copy K/V of a position range,
  one `KvRun` per block, in the stored format (`SlotsRef::F32` or F16/BF16 codes), from one block-table walk.
  Before, the only borrowed read was `read` (one slot lookup per position, f32 storage only).
- Consumer and evidence: MiniInfer's CPU paged decode attention (pinned to `05fbe49`); there, slot-lookup time per
  token fell 12-17x and f16 storage became usable in place (MiniInfer `ENGINEERING_LOG.md`, E25/E26; measured
  inside MiniInfer under background load, not a KVCacheX benchmark).
- Tests: `tests/read_runs.rs` (equality with `read_range_into` in all formats, block boundaries, CoW forks,
  error cases without poisoning); a mutation reading the wrong block fails 2/3. Workspace tests, degenerate-hash
  mode, fmt, clippy `--all-features -D warnings`: pass.

## Done (milestone 1: core engine + measurement)
- Environment: Apple M1 (4P+4E), 8 GB, macOS 15.5, Rust 1.99.1, Python 3.15 (no numpy), **no CUDA** → CPU-first (ADR-0003).
- Research: PagedAttention, vLLM APC, RadixAttention, H2O, StreamingLLM, KIVI, GQA/MQA, cited in `docs/design.md`.
- Library: geometry; block pool (ref counts, generations, intrusive LRU free queue, clean-first allocation);
  exact prefix cache (namespace + parent content id + token verification); lifecycle with publish-after-compute,
  COW fork, tail-first release, atomic failure; CPU storage + `PagedKvCache`; `SharedCacheManager`; contiguous baseline.
- Tests (all green, both hash modes): 39 unit, 3 model-based property suites (512 cases each, KV integrity read-back),
  3 baseline/geometry property tests (written by a Haiku worker, reviewed), 8-thread stress, simulator tests, doctest.
  Mutation checks: skipping the COW copy → caught (corrupt KV); ignoring parent cid → caught only with `degenerate-hash`,
  which is why CI runs that mode.
- Bugs found: invariant checker wrongly flagged fully computed shared partial tails (fixed in the checker, not the manager).
- CLI + simulator + microbenchmarks; `results/REPORT.md` generated (3 seeds × 5 workloads).

## Done (milestone 2: release readiness, 2026-11-15)
- All documented checks green locally on 1.99.1 (fmt, clippy -D warnings, 57 workspace tests, 46 degenerate-hash tests,
  simulator invariants). Full `scripts/reproduce.sh` regenerated `results/`, and an audit of REPORT.md against the raw JSON found 0 mismatches.
- Fixed: TTFT after preemption, mean-waste averaging, silent `max_steps` truncation, stale raw artifacts,
  false MSRV (1.80 → removed; proptest needs 1.88), CI toolchain mismatch, env.sh portability, stale doc claims.
- Details and exact results: `RELEASE_NOTES.md`. Remote CI was not observed at the time (no remote yet).

## Done (milestone 3: device-capable storage + Colab path, 2026-11-15/16) — GPU validated on Colab T4
- Storage API redesigned for device memory (ADR-0005): fallible, transfer-explicit `KvStorage` (`write_slots`,
  `read_slots_into`, `copy_block`, `synchronize`, `layout`, `residency`), shared bounds checks, `PagedKvCache`
  poisoning on fatal device errors, `write_range` across blocks. Borrowed reads are kept only for host storage.
- `CudaKvStorage` behind `--features cuda` (cudarc =0.19.10, driver API, runtime-loaded libcuda, CUDA 12.0 bindings):
  one device allocation, H2D writes, D2H reads plus sync, D2D whole-block COW copies; `unsafe_code = "forbid"` kept
  (missing-driver panic converted to `Unavailable` via `catch_unwind`).
- `tests/gpu.rs` (9 tests incl. randomized model check sharing `tests/common` with the CPU suite): fail, never skip, without a GPU.
  `kvx gpu-info` / `kvx gpu-bench` (storage transfers only, CPU reference, readback check).
- `scripts/package_colab.sh` + `notebooks/kvcachex_colab.ipynb` (+ `docs/colab.md`). The notebook was dry-run locally from the ZIP:
  CPU checks pass, and the GPU cell raises as designed with no GPU.
- **Final validation, run 2 (2026-11-15 19:18–19:26 UTC, fresh runtime, unmodified notebook):** 17 checks, each once,
  all exit 0; CPU 63/0/0 and collision 52/0/1; GPU 9 passed / 0 failed / 0 ignored; benchmark regenerated. Source
  `dist/kvcachex-src-run2.zip`, sha256 `8b826ad2…85fe`. Run all's queue stopped after the upload cell, so the rest ran via
  "Run cell and below" in the same kernel without edits. Runtime deleted afterwards. Run 1 is kept in `results/gpu/history/`.
- **Colab GPU run 1** (user signed in to the built-in browser pane and uploaded the notebook and ZIP): Tesla T4,
  driver 580.82.07 / CUDA 13.0, rustc 1.99.1. CPU checks pass on Colab (63 tests; 52 + 1 ignored in collision mode).
  `tests/gpu.rs` 9/9 passed twice. `results/gpu/` holds the run record and benchmark, with provenance notes.
- The run found and fixed two notebook bugs: libcuda detection ignored `LD_LIBRARY_PATH` (false "no GPU" on Colab),
  and a stale blocker note survived a later successful GPU pass. Both fixes were applied byte-identically in Colab mid-run.

## Done (milestone 4: publication, 2026-11-16)
- Final local checks on the published tree (macOS, rustc 1.99.1): fmt pass; clippy `-D warnings` pass (default and
  `--all-features`); workspace 63/0/0; collision 52/0/1; simulator invariants pass.
- Optional git hooks (`.githooks/`, `scripts/install-hooks.sh`): pre-commit format check; pre-push fmt + clippy +
  both test suites. They fail loudly when `cargo` is missing.
- Machine-local agent configuration (`.claude/`, `CLAUDE.md`) is git-ignored and not published. The Colab archive now
  also leaves `CLAUDE.md` out (it followed `.gitignore`); the run-2 archive included it.
- Pushed to `github.com/SJ-Hariharan/KVCacheX` (`main`). CI results are on the Actions page; they were not known
  when this file was committed, so none are claimed here.

## Done (public-readiness audit, 2026-11-16)
- `LICENSE-MIT` / `LICENSE-APACHE` (2026 SJ-Hariharan) and a README License section, consistent with `MIT OR Apache-2.0`.
- `cargo audit --deny warnings`: 0 vulnerabilities, 0 warnings (54 dependencies, advisory-db `02e2517f`, 2026-11-15).
- History, tracked files, results and archive scanned for secrets, private paths and agent config: clean.
- The README example is now a compiled doctest; CI actions are pinned to commit SHAs with `persist-credentials: false`.
- Local: fmt and clippy pass; workspace 64/0/0; collision 53/0/1; simulator pass; both hooks pass. No new GPU run
  (the CUDA code is unchanged since the T4 validation). Details: `RELEASE_NOTES.md`.

## Done (Candle reference integration, 2026-11-16) — CPU/f32 only
- `integrations/candle` (separate workspace): Candle 0.11.1's llama2.c model with the public TinyStories `stories15M`
  checkpoint, running with K/V in a KVCacheX `PagedKvCache`, against Candle's unmodified native cache (ADR-0006).
  Candle has no KV-cache hook, so `PagedLlama` re-expresses that model's forward pass with the same weights and ops.
- Library: `PagedKvCache::read_range_into` (block-wise, position-ordered gather) plus a unit test.
- Correctness: 7 tests on synthetic GQA weights (bit-identical without prefix hits; within 1e-4 with prefix hits,
  full-prompt hits, COW forks, eviction and interleaving; pool exhaustion; byte accounting) and 1 opt-in
  real-checkpoint test (identical greedy text and prefill logits). A mutation (K stored in V) fails 5 of 7.
- Benchmark (`results/candle/`, M1, closed-loop interleaved, one forward per request, not batched, not a server):
  on shared-prefix prompts, prefix reuse cut prompt tokens computed by 69–78% and prefill p50 from 34.0/42.4 to
  15.5/17.3 ms (C=1/4), and peak KV in use from 7.05 to 5.06 MiB at C=4. Throughput changed by −8% to +6%, within
  ~13% noise. Without reuse, KVCacheX ran at 0.85–1.03× native throughput. Every arm's outputs matched native.
- Found: Candle 0.11.1 can't load the GQA `stories260K` `.bin` (its reader assumes n_kv_heads == n_heads).
- CI: a `candle-integration` job (fmt, clippy, synthetic-weight tests, missing-model error). Hooks cover the crate.

## In progress (Candle CUDA path, 2026-11-16 to 18) — built and GPU-checked, not committed
- Built (ADR-0006 steps 1–3): `CudaKvStorage::on_stream` and device-side `write_range_device` / `gather_range_device`
  in the library; a `KvTensors` CUDA implementation in `integrations/candle` (`src/cuda.rs`, feature `cuda`);
  `tests/gpu.rs` in both crates; `kvx-candle --device cuda`; `scripts/make_kaggle_notebook.py` + `docs/kaggle.md`.
- Feature split: `kvcachex/cuda` (standalone, unchanged) and `kvcachex/cuda-api` (for runtimes such as Candle that
  choose cudarc's linking and CUDA version; cudarc panics on `dynamic-loading` + `dynamic-linking`).
- **GPU evidence, run 1 (`results/candle-gpu/`):** one private Kaggle run (Tesla T4, driver 580.178.04 / CUDA 13.0) of
  commit `3ad9f1e` + patch `395b15bf…`: the gather path **with new buffers allocated every step** (no reuse). Export archive SHA-256 `8e4241ac…1f91ee` verified;
  raw files imported byte-identically, reports regenerated. Storage GPU 10/10; Candle GPU 3 + real model passed;
  logits identical or within 4.29e-6 of Candle's native CUDA cache.
- **Speed on the GPU: slower.** `kvcachex-prefix` −11.2% (C=1) / −9.9% (C=4) vs native on `shared-prefix`; 0.88–0.90×
  on `unique`; despite 69–78% fewer prompt tokens computed. The +17.1% / +21.9% gains in that run are the VM's CPU.
  An earlier draft of the docs wrongly reported +21.9% as a GPU result; corrected after reading the archive.
- Run 1's build and first storage GPU run failed until `libcuda` paths were set by hand (`-lcuda` not found, then
  `CUDA_ERROR_SYSTEM_DRIVER_MISMATCH`); the generator now sets them, and run 2 used that unchanged.
- **Paged attention (ADR-0006 step 4), built 2026-11-16:** crate `integrations/candle/paged-attention`
  (`kvx-paged-attention`): one NVRTC-compiled CUDA kernel reading K/V in place through the block table (causal,
  GQA). The crate's only `unsafe` is the kernel launch (`unsafe_code = "deny"`, documented-unsafe lints); a safe
  wrapper validates every index first. Every other crate keeps `forbid`. `kvcachex` gained only a read-only
  `CudaKvStorage::device_buffer()`. `KvTensors::attend`; the CUDA engine defaults to paged attention, and
  `--attention gather` keeps the (now buffer-reusing) gather path. New GPU tests: a mixed prefix/fork/interleave/eviction
  scenario in both modes vs native, the kernel vs a CPU reference, and argument rejection.
- **GPU evidence, run 2 (`results/candle-gpu-paged/`, 2026-11-18):** same T4 setup and settings; commit `3ad9f1e` +
  patch `b47ce2f8…` + two in-session compile fixes (private `kv` field, missing trait import; first build exit 101),
  code fingerprint `fecf5a21…` = this tree. Archive `c645ebff…` verified; 48 files imported byte-identically;
  reports regenerate byte-identically. All GPU tests passed (storage 10/10, Candle GPU 7/0/1, real model 1/1).
  Logits within 3.1e-6 of native; no longer bit-identical.
- **Speed on the GPU, run 2:** paged attention **1.29–1.34× native** on all four configurations (prefix arm 1.30–1.34×,
  no-reuse arm 1.29–1.31×). Gather with reused buffers: 0.91–0.95×. Most of the gain is the fused kernel replacing
  Candle's unfused attention on a launch-bound 15M model, not prefix reuse (+0.2–3.4%). One session, one GPU.
- Local checks pass (fmt, clippy `-D warnings` incl. all features and the kernel crate standalone, 65/0/0, 54/0/1,
  Candle CPU 7/0/1 + real model 1/0/0). The Candle `cuda` feature compiles only where `nvcc` exists (Kaggle).

## Done (coherent-system pass, 2026-12-01): CPU-verified only, uncommitted on `kvx/coherent-system`
- Research review: `docs/research.md`. Design decisions: ADR-0007.
- Library: `StorageFormat` f32/f16/bf16 (checked RNE, exhaustive tests); `QuantizedKvStorage` int8 + f32 residual;
  `PagedKvCache::attend` (CPU paged attention, online softmax, GQA/MQA, window); `identity` (exact interning);
  `offload` host tier (evictions reported by the manager, restored under the original cid).
- Tests: 73 lib unit tests (both hash modes), 2 new host-tier property suites (mutation check: K/V swap on restore
  is caught), a new `AppendKnown` op in the harness, and a CUDA host-tier property test (written; fails without
  a GPU, as designed).
- Bug found by the benchmark's invariant check, then fixed: duplicate tier keys when identical decoded content is
  re-registered under a new cid. Regression test added. The property harness did not hit it in 512 cases.
- Candle: CPU paged attention, KV formats, host tier, `quality` command, `tests/kv_variants.rs`; the CUDA feature
  type-checks (stand-in nvcc). Results: `results/candle-kv-variants/`.

## 2026-12-08: experimental split-K paged-attention kernel (branch `kvx/splitk-attention`)
- `kernel_splitk.cu` behind `Algorithm::SplitK` (`PagedAttention::with_algorithm`); the reference kernel
  stays the default and the oracle. Design from reading the reference kernel against the T4 evidence (paged
  decode slowed sharply with context): a decode call launches only `n_heads` thread blocks (15 for
  SmolLM2-360M) and its V pass is a serial loop over every position with `head_dim` of 128 threads active,
  so long decode cannot fill a GPU. Split-K: positions split across blocks (`plan_split_k`: about 4 blocks
  per SM, chunks of at least 64), online softmax per warp, coalesced K/V row reads, one block per group of
  up to 4 query heads sharing a kv head (GQA reads each K/V row once), combine kernel when split.
  No context ceiling (capped at 2^31 positions), head_dim <= 256.
- Evidence, all without a GPU: the CUDA source compiled as C++ under an emulation of threads, barriers and
  `__shfl_xor_sync` (`paged-attention/emu/`), 301 cases (MHA/GQA/MQA, head_dim 32-256 incl. 48/80, block
  sizes 1/4/16/32, boundary lengths, causal prefill and chunked prefill with empty splits, layer offsets,
  large logits, 13,000 positions) against a float64 dense reference: worst error 3.1e-6 x input magnitude.
  Codex read-only review (`docs/dev-notes/codex-task-03-*`): no P0/P1; one P2 (u32 wrap of the split end near
  2^32 positions) fixed. `plan_split_k` unit tests. Clippy with `--features gpu-tests` and the Candle `cuda`
  feature (stand-in nvcc). **Not run on any GPU: no correctness or speed claim yet.**
- Benchmark B now times both kernels (`--algos`), adds SmolLM2/Llama-3.2 shapes and 32,768 positions
  (split-K only); `scripts/attn_baseline_torch.py` times PyTorch SDPA at the same shapes.

## Key measurements
- Paged vs contiguous: 0.36–0.65× steps to drain; waste 24–65% → 0.3–3%.
- Prefix caching on shared system prompts: 0.17× steps; prefill 492k → 72k tokens.
- Prefix-hit hash optimization: profiled with `sample`; `BlockPool::lookup` was about 55% of samples
  (a serial multiply chain through the parent). Token hash now independent of the parent, 4 lanes.
  Interleaved A/B, 5 runs each, create+release with a 64-block hit: median 6883 → 5137 ns (about 25%).
- Mutex scaling is negative (3–6 M ops/s on 1 thread across runs → about 0.9 M on 8); batching 11 ops/lock gives about 1.6× at 8 threads. See ADR-0004.

## Next steps (candidates, in priority order)
1. **Independent GPU validation** of branch `kvx/gpu-validation-release` on a non-author NVIDIA GPU
   (`./scripts/run_gpu_validation.sh --quick`, then `--full`; GPU_VALIDATION.md), results via pull request.
   Then a second session on the same GPU for run-to-run spread.
2. Run `--quick` (includes the split-K GPU tests), then Benchmark B with both kernels and
   `scripts/attn_baseline_torch.py` on the same GPU. Keep split-K only if it passes and its CUDA-event time
   beats the reference beyond the IQR at decode shapes; then compare end to end in MiniInfer
   (`MININFER_KVX_ATTN=splitk`) before changing the default.
3. Keep CI green (ci.yml on ubuntu-latest and macos-latest; cuda-compile.yml in the CUDA container).
4. Cascading invalidation of unreachable cached children, and measuring the cache-capacity gain.
5. Eviction policy experiment: LRU vs. depth-aware/frequency-aware (only with a workload where LRU demonstrably loses).
6. ~~CPU offload tier~~ done on the CPU (2026-12-01). Next: run the CUDA host-tier test on a GPU, then pinned
   vs pageable host memory and asynchronous prefetch, measured.
7. GPU kernels for f16/bf16 pages (and int8 with dequantization fused into attention), validated against
   `PagedKvCache::attend`.

An external MiniInfer adapter (in the MiniInfer repository, CPU/f32, pinned to `3ad9f1e`) already uses
`PagedKvCache`; integration work there is out of scope for this repository's current phase.

## Blockers
- No GPU locally: GPU validation depends on Colab and the user's sign-in and uploads. Storage validated on one GPU model (T4) only.
- Two GPU runs, one session each, on one GPU model (T4); no measurement of spread across sessions.
- CI compiles the Candle `cuda` feature only inside the CUDA container job (no GPU); only GPU runs execute it.
