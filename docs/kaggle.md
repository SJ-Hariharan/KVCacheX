# Running the Candle CUDA integration on a Kaggle GPU

`notebooks/kvcachex_kaggle.ipynb` builds `integrations/candle` with `--features cuda`, checks Candle's
llama2.c model (`stories15M`, f32) with K/V in KVCacheX device storage against Candle's native CUDA cache
and the CPU reference, and benchmarks native vs KVCacheX on the same GPU, with KVCacheX both on paged attention
(the default) and on its gather path. It runs on Kaggle's standard Python
notebook image through shell calls. It uses no secrets, no Drive, no Kaggle datasets and no background
workers.

The notebook is generated: edit `scripts/make_kaggle_notebook.py`, never the `.ipynb`.

> **Secondary environment.** Kaggle is a smoke-test / compatibility environment. The primary validation is a
> local NVIDIA GPU following [GPU_VALIDATION.md](../GPU_VALIDATION.md). `notebooks/kvcachex_gpu_validation.ipynb`
> clones branch `kvx/gpu-validation-release` and, in section 5b, also runs `scripts/run_gpu_validation.sh --quick`
> (results under `/kaggle/working/gpu-validation/`, included in the export). Kaggle's "T4 ×2" is two separate
> 16 GB GPUs (each listed separately in `environment.json`; only device 0 is used). TPU accelerators cannot run
> CUDA code. Regenerate with
> `python3 scripts/make_kaggle_notebook.py --ref kvx/gpu-validation-release --out notebooks/kvcachex_gpu_validation.ipynb`.

> **Evidence.** Two Kaggle T4 runs, both with verified export archives:
> [results/candle-gpu/](../results/candle-gpu/README.md) (2026-11-16, gather with new buffers per step; `8e4241ac…`)
> and [results/candle-gpu-paged/](../results/candle-gpu-paged/README.md) (2026-11-18, paged attention and
> gather with reused buffers; `c645ebff…`). Summaries below.

## 1. Generate the notebook

```bash
python3 scripts/make_kaggle_notebook.py                 # → notebooks/kvcachex_kaggle.ipynb (clones REF=main)
```

To test uncommitted work, embed it as a patch on top of a pushed commit. The notebook checks the patch's
SHA-256 before applying it and records it in the run record:

```bash
git diff HEAD > "$TMPDIR/work.patch"
python3 scripts/make_kaggle_notebook.py --ref "$(git rev-parse HEAD)" --patch "$TMPDIR/work.patch" \
  --out "$TMPDIR/kvcachex_kaggle_run.ipynb"
```

The `--ref` commit must be on GitHub, since the notebook clones the public repository.

## 2. Run it on Kaggle

1. kaggle.com → **Create → New notebook → File → Import notebook**, and pick the generated `.ipynb`.
2. **Settings → Accelerator: GPU T4** and **Internet: on** (Internet needs a phone-verified account).
   Only the T4 has been tried. The P100 is untested: whether Candle 0.11.1's kernels build and run for
   compute capability 6.0 with Kaggle's toolkit is unknown.
3. **Run all.** Every cell fails loudly. Section 1 stops early if there is no GPU, no `nvcc` or no internet.
   The first build compiles Candle's CUDA kernels and takes a while.

| section | what it does |
|---|---|
| 1 | `nvidia-smi`, `nvcc --version`, internet and host checks |
| 2 | clone, check out `REF`, apply and verify the embedded patch (re-running the cell is safe); record a fingerprint of the code built (`code_diff_sha256`: `git diff HEAD -- crates integrations scripts \| sha256sum`, new files included), comparable with the same command on the local tree |
| 3 | pinned Rust toolchain (`rust-toolchain.toml`), `scripts/fetch_tiny_models.sh` |
| 4 | CUDA library paths (below), CUDA build of `kvx-candle` and the tests, `ldd` check of `libcuda` |
| 5 | `kvcachex` storage GPU tests, Candle CPU tests, Candle GPU tests, real-model GPU test |
| 6 | benchmark: 4 CUDA cases (shared-prefix and unique, C=1 and C=4) with `--attention paged`, the same 4 with `--attention gather`, and 2 CPU cases on the same VM; reports |
| 7 | `kaggle_run.json` and a base64 `tar.gz` export of `/kaggle/working/kvx_out` with its SHA-256 |

### CUDA library paths

Candle selects cudarc's `dynamic-linking`, so `libcuda` is linked when the binary is built, not loaded
with `dlopen` as in the standalone `kvcachex --features cuda` build. Kaggle's image puts neither the
link-time nor the run-time library on the default search paths. Section 4 therefore:

* adds the first directory that has an unversioned `libcuda.so` to `LIBRARY_PATH` (link time only),
  trying `/usr/local/cuda/compat` first, then the toolkit's `lib64/stubs`;
* puts the host driver's directory (`/usr/local/nvidia/lib64` on Kaggle) first on `LD_LIBRARY_PATH`,
  so the driver's `libcuda.so.1` is used at run time, not the compat copy;
* fails if `ldd kvx-candle` does not resolve `libcuda` from that driver directory, and records the
  chosen paths in the run record.

In the 2026-11-16 run these paths were set **by hand**. The 2026-11-18 run used this automated setup unchanged:
link `/usr/local/cuda/compat`, run time `/usr/local/nvidia/lib64`, and `ldd` confirmed the host driver's
`libcuda.so.1`.

## 3. Export the results

Section 7 prints `EXPORT sha256 <hash> bytes <n>`, then the archive as base64 between `EXPORT-BEGIN` and
`EXPORT-END`. The same files are under `/kaggle/working/kvx_out/`. Keep the printed hash: the archive is only
usable as evidence if its SHA-256 matches the hash printed in the notebook.

Ways to get the archive out, each checked against the printed hash:

* While the session is still running: write the bytes to a file in a new cell
  (`open('/kaggle/working/kvx_export.tar.gz', 'wb').write(data)`) and download it from the editor's side panel
  (**Output → /kaggle/working → ⋮ → Download**). This is how the 2026-11-18 archive was retrieved.
* From a **quick-saved** version: such a version keeps cell outputs but no Output files, so recover the archive
  from the printed base64 block (how the 2026-11-16 archive was retrieved).
* A "Save & Run All" version keeps `/kaggle/working` as Output files, but re-runs the whole notebook.

An interactive session ends when it sits idle or the browser session goes away, and `/kaggle/working` goes with
it. Export before leaving a finished run unattended.

The archive then goes into `results/<run>/` (raw JSON, generated `REPORT.md`, run record, logs). Regenerate
reports with `scripts/candle_report.py`; never edit them by hand.

### If the build fails partway

A compile error stops the cell at section 4, with the kernel state intact. To keep one session and one record:
fix the source locally, make the same edit in the session with a single recorded cell (it also sets
`RUN["source"]["in_session_fixes"]` and a new `code_diff_sha256_after_fixes`), then continue from section 4 by
executing the rest of the original cell's source from IPython's input history. The fingerprint after the fixes
must equal the local tree's. The 2026-11-18 run did exactly this (see its README).

## Run of 2026-11-18 (verified archive, `results/candle-gpu-paged/`)

Private notebook `notebook2d5b6b9758`; commit `3ad9f1e` + patch `b47ce2f8…` + two in-session compile fixes, code
fingerprint `fecf5a21…` (equal to the local tree). Same T4 model, driver and settings as above. All GPU tests
passed (storage 10/10, Candle GPU 7 passed + 1 opt-in, real checkpoint 1/1). Logits were within 3.1e-6 of
Candle's native CUDA cache; greedy tokens matched everywhere.

| tok/s, median of 5 reps (ratio to native) | shared-prefix C=1 | shared-prefix C=4 | unique C=1 | unique C=4 |
|---|---:|---:|---:|---:|
| candle-native | 312.2 | 311.7 | 312.2 | 306.2 |
| `kvcachex-prefix`, **paged attention** | 416.3 (**1.33×**) | 416.6 (**1.34×**) | 406.6 (**1.30×**) | 406.8 (**1.33×**) |
| `kvcachex-prefix`, gather, reused buffers | 291.9 (0.93×) | 295.9 (0.95×) | 287.0 (0.91×) | 287.6 (0.92×) |

Paged attention without prefix reuse (`kvcachex` arm, and the whole `unique` workload) was 1.29–1.31× native, so
most of the gain is the fused attention kernel replacing Candle's unfused attention ops and per-step K/V copies,
not prefix reuse. For this tiny model, the run is launch-bound. One session, one GPU, f32, batch size 1;
see the run's README for the full reading and limits.

## Run of 2026-11-16 (verified archive, `results/candle-gpu/`)

Private Kaggle notebook, saved version `370214064`; source commit `3ad9f1e` + patch `395b15bf…` (identical to the
committed code). Tesla T4 (device 0 of 2), driver 580.178.04 / CUDA 13.0, 4 vCPUs. Storage GPU tests 10/10;
Candle GPU tests 3 passed + real-model test passed; logits identical or within 4.29e-6 of Candle's native CUDA
cache (4.01e-5 vs CPU native). The build and the first storage test run failed until the library paths were set
by hand; [results/candle-gpu/README.md](../results/candle-gpu/README.md) lists every failed step.

Throughput, `shared-prefix`, f32 `stories15M`, 16 requests, median of 5 reps (tok/s, native → kvcachex-prefix):

| device | C=1 | C=4 | prompt tokens computed (C=1 / C=4) |
|---|---:|---:|---:|
| **CUDA (T4)** | 315.8 → 280.4 (**−11.2%**) | 313.8 → 282.8 (**−9.9%**) | 1388 → 428 / 1388 → 300 |
| CPU (same VM) | 128.5 → 150.5 (+17.1%) | 124.1 → 151.3 (+21.9%) | 1388 → 428 / 1388 → 300 |

How to read this: **on the GPU, KVCacheX was slower than Candle's native cache in all four configurations**
(`unique`: 0.88–0.90× native), even though prefix reuse cut prompt tokens computed by 69–78% and prefill p50
from about 6.0 to 4.7 ms. With a 15M-parameter model on a T4, per-step overhead dominates. The code measured
in this run copied K/V from the paged pool into newly allocated dense device buffers on every step, and that
gather cost more than the skipped prefill saved. The prefix-cache gains in this run (+17.1% / +21.9%) are **CPU**
results on the Kaggle VM.
One session, wall-clock timing, no run-to-run spread measured; not a serving result and not a statement about
larger models.

## Limitations

* One GPU model (T4), one session, one tiny model, f32, batch size 1 per forward pass.
* Wall-clock timing (the logits copy each step synchronizes the stream); no CUDA-event timing yet.
* The gather path (now with reused per-layer buffers) stays slower than native on the T4 (0.91–0.95×); paged
  attention is the default. Neither path's per-kernel cost has been isolated with CUDA events.
* The paged-attention kernel is untuned (one thread block per query and head) and limited to 12,160 attended
  positions per launch (the reference kernel; split-K has no limit).
* CI cannot build the Candle `cuda` feature (no `nvcc` on the runners); only GPU runs exercise it.
* Kaggle quotas, queues and image contents change over time; the library paths above are what this image needed.
