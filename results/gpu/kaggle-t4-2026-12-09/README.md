# Kaggle T4 run, 2026-12-09 (`e30eaca`), transcribed

**Provenance.** `scripts/run_gpu_validation.sh --full` ran on a Kaggle notebook VM, driven by
MiniInfer's `scripts/kaggle/gpu_session.sh --stages kvx` (clone of `kvx/release-v0.2` at
`e30eacac6703`). Run directory on the VM: `/kaggle/working/k4/kvx/tesla-t4-20261209T053511Z-e30eacac6703`.
The numbers below were **transcribed from the notebook output** (screenshots). The raw files
(`steps.jsonl`, `test-summary.json`, `bench/*.json`, logs) were not copied off the VM. Under the
rule in `results/gpu/README.md` this is evidence, not a GPU-validation record: no `colab_run.json`
comes from this run.

Hardware: Tesla T4 (sm_75, 15 GiB), driver 580.178.04, CUDA 13.0, 4 vCPU.

## Steps (all exit 0)

environment, core-cpu-tests, cuda-storage-tests, kvx-gpu-info, kernel-reference-cpu-tests,
**kernel-gpu-tests**, candle-cpu-tests, candle-cuda-tests, fetch-models, candle-cuda-real-model,
bench-storage, bench-attention, build-kvx-candle-cuda, bench-e2e-{paged,gather}-{shared-prefix,unique}-{c1,c4}.

- `kernel_gpu`: **14 passed, 0 failed**. These include `long_contexts_up_to_the_supported_maximum`
  and every `splitk_*` test (split-K against the reference kernel). In the previous T4 run
  (`38fbc1e`, 2026-12-08), 12 of 14 passed: the reference kernel failed to launch at exactly
  12,288 positions (`CUDA_ERROR_INVALID_VALUE`) because the limit ignored the 512-byte static
  reduction buffer. `e30eaca` fixed it (`MAX_CONTEXT` = 12,160).
- A second GPU test binary: 9 passed, 0 failed.

## Benchmark B: attention kernel, decode (1 query), shuffled 16-token blocks (`paged_scattered`)

`kvx-attn-bench --rounds 7`: median µs over 7 rounds of 50 launches. Every shape was first checked
against the CPU reference (the bench step exits non-zero otherwise). The benchmark wrote 348 rows;
these are the long-context decode rows. "—" means the reference kernel cannot run beyond
`MAX_CONTEXT`.

| heads (q/kv) | head dim | positions | reference µs | split-K µs | reference / split-K |
|---|---:|---:|---:|---:|---:|
| 15/5 (SmolLM2-360M) | 64 | 8,192 | 1485.5 | 183.0 | 8.12 |
| 32/1 (MQA) | 64 | 2,048 | 330.1 | 81.5 | 4.05 |
| 32/1 | 64 | 8,192 | 1368.5 | 309.7 | 4.42 |
| 32/1 | 64 | 12,160 | 1997.7 | 469.8 | 4.25 |
| 32/1 | 64 | 32,768 | — | 1423.0 | |
| 32/1 | 128 | 2,048 | 538.4 | 85.5 | 6.29 |
| 32/1 | 128 | 8,192 | 2310.7 | 325.3 | 7.10 |
| 32/1 | 128 | 12,160 | 3513.7 | 502.9 | 6.99 |
| 32/1 | 128 | 32,768 | — | 1516.0 | |
| 32/8 (GQA; Llama-3.2-1B) | 64 | 2,048 | 424.3 | 92.8 | 4.57 |
| 32/8 | 64 | 8,192 | 1761.2 | 335.2 | 5.25 |
| 32/8 | 64 | 12,160 | 2500.7 | 497.7 | 5.02 |
| 32/8 | 64 | 32,768 | — | 1611.9 | |
| 32/8 | 128 | 2,048 | 650.2 | 107.6 | 6.04 |
| 32/8 | 128 | 8,192 | 2475.0 | 369.1 | 6.71 |
| 32/8 | 128 | 12,160 | 3576.8 | 571.8 | 6.26 |
| 32/8 | 128 | 32,768 | — | 1896.1 | |
| 32/32 (MHA) | 64 | 2,048 | 465.6 | 195.3 | 2.38 |
| 32/32 | 64 | 8,192 | 1750.7 | 786.3 | 2.23 |
| 32/32 | 64 | 12,160 | 2551.4 | 1229.2 | 2.08 |
| 32/32 | 64 | 32,768 | — | 3417.2 | |
| 32/32 | 128 | 2,048 | 714.6 | 293.0 | 2.44 |
| 32/32 | 128 | 8,192 | 2642.3 | 1180.0 | 2.24 |
| 32/32 | 128 | 12,160 | 3915.0 | 1771.8 | 2.21 |
| 32/32 | 128 | 32,768 | — | 4839.2 | |

The IQR columns were not transcribed. **Reading.** The acceptance rule set before the run was:
every GPU test passes, and split-K beats the reference beyond the spread at 4k positions or more.
The tests pass, and split-K is 2.1–8.1× faster at 8k–12k positions, far outside any plausible
spread. Grouping query heads per KV head gives the largest gains (GQA/MQA 4–8×, MHA 2.1–2.4×).
The reference kernel stays the library default (`Algorithm::default()`) and test oracle: split-K
has been timed on one GPU (sm_75) only. MiniInfer selects split-K by default from 2026-12-09
(end to end on the same T4: SmolLM2 decode 1.83× the reference kernel at 1024 tokens).

The rows for in-order blocks, contiguous layout, 16-query chunks and the end-to-end benchmarks
(`bench-e2e-*`) were not transcribed.
