# Candle + KVCacheX on a Kaggle Tesla T4 (one run, 2026-11-18): paged attention vs gather vs native

Evidence for ADR-0006 step 4: attention that reads K/V **in place from the paged pool through the block table**
(`integrations/candle/paged-attention`, one CUDA kernel), compared on the same GPU and session with Candle's
native CUDA cache and with KVCacheX's dense-gather path (per-layer gather buffers reused across steps). Same
workload and settings as the baseline run in [../candle-gpu/](../candle-gpu/README.md). How to rerun:
[docs/kaggle.md](../../docs/kaggle.md).

> **Provenance and scope (added 2026-11-28 for the GPU-validation release).** Author-run, one Kaggle T4 session,
> from public commit `3ad9f1e` plus an embedded patch of then-uncommitted work (hashes in `kaggle_run.json`);
> that work is now committed on branch `kvx/gpu-validation-release`. Not independently reproduced. The
> 1.29–1.34× figures compare a fused paged kernel with Candle's llama2.c example cache (`Tensor::cat`, unfused
> attention) on a 15M-parameter, launch-bound model at context 256 and batch 1: they show the effect of fusion in
> this setup, **not** a general GPU speed-up and not a benefit of paging. The "device mem peak" column in the
> reports read 0.0 MiB for every arm and carries no information (the metric has since been removed). Fresh,
> reproducible runs go to `results/gpu-validation/` ([GPU_VALIDATION.md](../../GPU_VALIDATION.md)).

## Result

**Correctness:** all GPU tests passed (storage 10/10; Candle GPU 7 passed, 1 opt-in ignored; real `stories15M`
checkpoint 1/1). Paged attention's logits stayed within 3.1e-6 of Candle's native CUDA cache across prefix hits,
a full-prompt hit, a copy-on-write fork, interleaving and eviction (gather path: 2.4e-6). On the real checkpoint
the difference was 1.2e-5, and 4.2e-5 against CPU native. Greedy tokens matched everywhere. The paged path is no
longer bit-identical to native (2.98e-6 on the no-hit test, where the gather path had been exact), because the
kernel sums in a different order. In every benchmark rep, every arm's outputs were identical to native.

**Speed (tok/s, median of 5 reps; ratio to `candle-native` in the same configuration):**

| configuration | candle-native | `kvcachex`, paged | `kvcachex-prefix`, paged | `kvcachex-prefix`, gather (reused buffers) | baseline run, `kvcachex-prefix` (gather, new buffers per step) |
|---|---:|---:|---:|---:|---:|
| shared-prefix, C=1 | 312.2 | 408.2 (1.31×) | **416.3 (1.33×)** | 291.9 (0.93×) | 280.4 (0.89×) |
| shared-prefix, C=4 | 311.7 | 402.8 (1.29×) | **416.6 (1.34×)** | 295.9 (0.95×) | 282.8 (0.90×) |
| unique, C=1 | 312.2 | 405.7 (1.30×) | **406.6 (1.30×)** | 287.0 (0.91×) | 278.3 (0.89×) |
| unique, C=4 | 306.2 | 401.2 (1.31×) | **406.8 (1.33×)** | 287.6 (0.92×) | 280.9 (0.90×) |

The gather and native columns of each configuration come from separate benchmark invocations in the same session;
native measured 306–315 tok/s in every invocation here and 311–316 in the baseline run. Per-token decode
latency (ITL p50, shared-prefix C=1): native 3.10 ms, paged 2.35 ms. Prefill p50 (shared-prefix C=1): native 6.02
ms, paged `kvcachex-prefix` 3.35 ms, with 428 instead of 1388 prompt tokens computed.

**How to read it:**

* Most of the gain is **not** prefix reuse. Without any reuse (`unique`, and the `kvcachex` arm), paged attention
  is still about 1.3× native. For a 15M-parameter model on a T4, per-step time is dominated by kernel launches.
  Paged attention replaces Candle's per-layer attention ops (cat, transposes, two matmuls, mask, softmax) with one
  kernel and copies no K/V for attention. Candle's `Tensor::cat` cache, by contrast, copies the growing K/V every
  step. On this workload prefix reuse adds 0.2–3.4% on top: it cuts prefill time, and decode dominates the wall time.
* Reusing gather buffers alone helped a little (0.89–0.90× → 0.91–0.95× native) but did not remove the slowdown.
  Reading K/V in place did.
* Limits: one session on one GPU model (T4), f32, a 15M-parameter model, batch size 1 per forward pass,
  wall-clock timing, no measurement of spread across sessions. The kernel is untuned (one thread block per query
  and head, scores in shared memory, at most 12,288 attended positions). Nothing here says how this behaves for
  large models, long contexts, batched decoding or other GPUs, and it is not a serving benchmark.

Full tables: [cuda/REPORT.md](cuda/REPORT.md) (paged), [cuda-gather/REPORT.md](cuda-gather/REPORT.md),
[cpu/REPORT.md](cpu/REPORT.md) (the same VM's CPU: `kvcachex-prefix` 1.16× / 1.18× native at C=1 / C=4).

## Provenance

| item | value |
|---|---|
| notebook | private Kaggle notebook `notebook2d5b6b9758` (interactive draft session, GPU T4 x2, Internet on) |
| source | `github.com/SJ-Hariharan/KVCacheX` commit `3ad9f1eb9e283293b7accb6aa76f155d1f60cfbc` + embedded patch SHA-256 `b47ce2f8b155fe6b7e77090e6140a0b9fa3b7a7a72e03f92b80a91e8436c4a40` (code fingerprint `a697f06d…`), **plus two in-session compile fixes** (below). Code fingerprint after the fixes: `fecf5a21812ebba9575411cdcae3932d428ccb6dc0dd4d57d152636e0b64c027`, equal to the local tree's `git diff HEAD -- crates integrations scripts \| sha256sum` at the time. Later documentation-only edits to `integrations/candle/README.md` change that fingerprint (to `c5bfca88…`); with those edits reversed it is `fecf5a21…` again, so the code is unchanged since the run |
| run | 2026-11-18 05:57:05 → 06:27:29 UTC (`kaggle_run.json`) |
| machine | Kaggle VM, Linux 6.18.55 x86_64, 4 vCPUs; 2× Tesla T4 (cc 7.5, 15360 MiB), device 0 used; driver 580.178.04 (CUDA 13.0); nvcc 13.0; Python 3.13.16; rustc 1.99.1 |
| CUDA library paths | set automatically by the notebook (first run of that code on Kaggle): link `/usr/local/cuda/compat`, run time `/usr/local/nvidia/lib64`; `ldd` confirmed `libcuda.so.1` from the host driver directory |
| export archive | `kvx_out` tar.gz, **368649 bytes, SHA-256 `c645ebff3f2eab1d38484c2986f683d2d5e27fa8775470a594e1af7691aa1db2`** (hash printed in the session, then checked on the downloaded file); 60 entries, no absolute paths, `..` or links |
| what is here | `kaggle_run.json`, `logs/` and the three `raw/` directories are byte-identical to the archive (48 files). The three `REPORT.md` files are regenerated with `scripts/candle_report.py` from `raw/` and are byte-identical to the archive's |

### What happened during the run (all in `kaggle_run.json`)

1. An earlier attempt on 2026-11-16 stopped partway (the browser session ended) and left no results; this run
   started fresh.
2. **First CUDA build failed** (exit 101 after 530 s, 3 errors in `src/cuda.rs`): `KvxEngine`'s `kv` field was
   private to `engine.rs` (E0616, twice), and the `KvStorage` trait was not imported for `layout()` (E0599). The
   same two edits were made locally and, as one recorded cell, in the session (`in_session_fixes`). The run then
   continued from the build step in the same kernel. The rebuild passed in 4 s, since Candle's kernels were
   already built. The failed build's log file was overwritten by the passing one (same check name). Its error
   output is not in `logs/`; it is summarized here and in `in_session_fixes`.
3. Every later check exited 0. After the export, a cell wrote the archive bytes to a file so it could be
   downloaded. That is how this archive was retrieved; it did not change the results.
