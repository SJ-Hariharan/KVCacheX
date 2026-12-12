# Candle + KVCacheX on a Kaggle Tesla T4 (one run, 2026-11-16): the gather baseline

Evidence for the Candle CUDA path (ADR-0006 steps 1–3) **as first built: a dense gather that allocated new
device buffers on every step**. The later paged-attention run (ADR-0006 step 4) is in
[../candle-gpu-paged/](../candle-gpu-paged/README.md) and supersedes this one for speed. One private Kaggle notebook run; one session, one GPU,
f32 `stories15M`, batch size 1 per forward pass. How to rerun: [docs/kaggle.md](../../docs/kaggle.md).

> **Provenance and scope (added 2026-11-28 for the GPU-validation release).** Author-run, one Kaggle T4 session,
> from public commit `3ad9f1e` plus an embedded patch of then-uncommitted work (hashes in `kaggle_run.json`);
> that work is now committed on branch `kvx/gpu-validation-release`. Not independently reproduced. The
> 0.88–0.90× figures compare the gather path with Candle's llama2.c example cache (`Tensor::cat`, unfused
> attention) on a 15M-parameter, launch-bound model at context 256 and batch 1: they are specific to this setup. The "device mem peak" column in the
> reports read 0.0 MiB for every arm and carries no information (the metric has since been removed). Fresh,
> reproducible runs go to `results/gpu-validation/` ([GPU_VALIDATION.md](../../GPU_VALIDATION.md)).

## Result in one paragraph

Correctness held on the GPU: KVCacheX's device-resident K/V gave the same greedy tokens as Candle's native CUDA
cache in every case, with logits identical or within 4.29e-6 (4.01e-5 against the CPU native reference). **Speed
did not:** on the T4, `kvcachex-prefix` was **slower than native in all four configurations (−9.9% to −11.2%)**,
even where prefix reuse cut prompt tokens computed by 69–78%. The code measured here gathered K/V from the
paged pool into **newly allocated** dense device buffers on every step (patch `395b15bf…`; it has no buffer
reuse), and that copy and allocation overhead cost more than the skipped prefill saved for this tiny model.
Reusing the buffers per layer was measured later (`cuda-gather` in ../candle-gpu-paged/): 0.91–0.95× native, so
reuse alone did not remove the slowdown. The prefix-cache
throughput gain in this run (+17.1% at C=1, +21.9% at C=4) was measured on the **same VM's CPU**, not the GPU.

| arm (tok/s, median of 5 reps) | CUDA C=1 | CUDA C=4 | CPU C=1 | CPU C=4 |
|---|---:|---:|---:|---:|
| candle-native | 315.8 | 313.8 | 128.5 | 124.1 |
| kvcachex | 276.8 | 279.9 | 127.4 | 125.9 |
| kvcachex-prefix | 280.4 (−11.2%) | 282.8 (−9.9%) | 150.5 (+17.1%) | 151.3 (+21.9%) |
| prompt tokens computed, native → prefix | 1388 → 428 | 1388 → 300 | 1388 → 428 | 1388 → 300 |

Workload `shared-prefix`, 16 requests (86–88-token prompts), 48 greedy tokens each, 1 warm-up + 5 timed reps,
block size 16. On `unique` (CUDA only), the KVCacheX arms ran at 0.88–0.90× native. Full tables:
[cuda/REPORT.md](cuda/REPORT.md), [cpu/REPORT.md](cpu/REPORT.md). Wall-clock timing; run-to-run spread across
sessions was not measured. Not a serving result and not a statement about larger models or other GPUs.

## Provenance

| item | value |
|---|---|
| notebook | private Kaggle notebook, saved version `370214064` (quick save) |
| source | `github.com/SJ-Hariharan/KVCacheX` commit `3ad9f1eb9e283293b7accb6aa76f155d1f60cfbc` + embedded patch SHA-256 `395b15bf202c554fc637b9e6b9f26e4a9800abfdf4e4a90034209a92eed8d66e` (checked locally: identical to this commit's code under `crates/` and `integrations/` and to `scripts/candle_report.py`) |
| run | 2026-11-16 08:20:40 → 09:12:47 UTC (`kaggle_run.json`) |
| machine | Kaggle VM, Linux 6.18.55 x86_64, 4 vCPUs, 31 GiB RAM; 2× Tesla T4 (cc 7.5, 15360 MiB), device 0 used; driver 580.178.04 (CUDA 13.0); nvcc 13.0; Python 3.13.16; rustc 1.99.1 |
| export archive | `kvx_out` tar.gz, **233121 bytes, SHA-256 `8e4241ac376b9c9b47c69282abec36ec52a7a8d9bbe46dea82d7169d8a1f91ee`** |
| retrieval | the quick-saved version has no Output files, so the archive was taken from the saved notebook's printed `EXPORT-BEGIN … EXPORT-END` base64 block (the notebook's own export format), decoded, and checked against the hash printed by the run before use. Its contents had no absolute paths, `..` or links |
| what is here | `kaggle_run.json`, `logs/` and both `raw/` directories are **byte-identical** to the archive (38 files). Both `REPORT.md` files are regenerated with `scripts/candle_report.py` from `raw/`. The CUDA report differs from the archive's in one generated summary line: the old script always said the no-reuse gap was "comparable to the noise floor"; it now computes this and says "by up to 12%, more than the 1% noise floor". The CPU report differs in that line and in one caveat line, which was edited by hand in the Kaggle session ("Kaggle VM CPU contention and session state") and is now generated from the recorded host ("host scheduling and session variability on a 4-CPU linux/x86_64 host") |

## Checks in the run record (`kaggle_run.json`, `logs/`)

| check | result |
|---|---|
| `kvcachex` storage GPU tests (`--features cuda --test gpu`) | **10 passed, 0 failed** (second attempt; see below) |
| Candle CPU tests on the VM | 7 passed, 1 ignored, 6 suites |
| Candle GPU tests | 3 passed, 1 ignored (the opt-in real-model test, run next) |
| Candle real-model GPU test (`--ignored`) | 1 passed |
| benchmarks: 4 CUDA + 2 CPU; both reports | all exit 0; every arm's outputs identical to native in every rep |

Failed steps that the record keeps, in order:

1. **Internet check** (exit 22): the probe asked for `https://static.crates.io/` (404 at the root). Re-run with
   `index.crates.io/config.json`: passed. The generator now uses that probe.
2. **Second `git apply`** (exit 1): the source cell was run twice and the patch was already applied. The generator's
   source cell is now safe to re-run.
3. **First CUDA build** (exit 101): `rust-lld: error: unable to find library -lcuda`. Rebuilt after setting the CUDA
   library paths by hand in the session ("build retry with Kaggle CUDA driver path"): passed. The retry log
   records the command only, not the paths used.
4. **First storage GPU test run** (0/10): `CUDA_ERROR_SYSTEM_DRIVER_MISMATCH`, i.e. a CUDA compat `libcuda` was
   loaded instead of the host driver's. Re-run with the host driver directory (`/usr/local/nvidia/lib64`) first
   on the library path: 10/10.

Steps 3–4 are why `scripts/make_kaggle_notebook.py` now sets `LIBRARY_PATH` / `LD_LIBRARY_PATH` itself and checks
with `ldd`. That automated version has **not** run on Kaggle yet.
