# How this record left the GPU machine

Run: `./scripts/run_gpu_validation.sh --quick` on a Kaggle Tesla T4 (device 0), clean checkout of `16aed112f050ca273f9d10af3ed2c0ebccc542e1`
(`kvx/v0.5-exact`), started 2026-12-22T23:28:35Z. It ran as the `kvx` stage of MiniInfer's `scripts/kaggle/gpu_session.sh`, in Kaggle run 386667342 (session s35).
Final status line printed by the script: `STATUS: PASS (mode quick)`.

`run-info.txt` and `benchmark-summary.md` (the script's own summary) and `kvx.log` (the console output of the stage from the run directory on) were read in the browser through
Kaggle's output viewer. The run has no `manifest.json`, so their hashes could not be checked against the GPU machine. The other logs and the JSON files were not
copied; they remain in that run's output (`s35.tgz`).

No benchmarks: the last full run with benchmarks is `tesla-t4-20261220T174401Z-6064bdb305e7`. A `--full` run at `926ffd7` (session s33, 2026-12-22) passed every test step too, but its
format benchmark hit the 2400 s limit, so it is not a complete run.
