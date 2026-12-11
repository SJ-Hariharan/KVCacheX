# How this record left the GPU machine

Run: `./scripts/run_gpu_validation.sh --full` on a Kaggle Tesla T4 (device 0), clean checkout of
`9baf8767c4cf4de1e44db8599f20e99de7c97a61` (`kvx/release-v0.2`), started 2026-12-11T16:52:52Z, about 1334 s,
as the `kvx` stage of MiniInfer's formal GPU session s18 (`scripts/kaggle/gpu_session.sh` at MiniInfer
`aac1c28`). Final status: `STATUS: PASS (mode full)`. Driver 580.178.04, CUDA 13.0, nvcc 13.0.88.

## What is here

Everything the script wrote except the 12 large raw files listed below: the summaries
(`benchmark-summary.md`, `test-summary.json`, `steps.jsonl`, `environment.json`, `real-model.json`,
`run-info.txt`) and every step log (`logs/`, `test.log`, `benchmark.log`).
`ALLFILES.SHA256SUMS` was computed on the GPU machine and lists every file of the run, including
the ones not transferred; `shasum -a 256 -c ALLFILES.SHA256SUMS` passes for every file present.

Transfer: on the GPU machine the session directory was packed with `tar cJf` (75,580 bytes, sha256
`e574ce2f197b4e4dfd6d17361d78e0fa3b5880e8a15395d6e7cce413e6e119b4`), printed as base64 in the notebook
console, read back as page text and decoded; the digest matched. The same archive, unpacked, is in
MiniInfer `results/raw/kaggle-t4-2026-12-11/s18/kvx/`. Nothing was transcribed by hand.

## What is not here

Raw per-sample files, about 4.9 MB: `benchmark-raw.json`, `kernel-accuracy.jsonl` and the 10 files in
`bench/*.json` (storage, attention, end-to-end). Their sha256 values are in `ALLFILES.SHA256SUMS`;
`benchmark-summary.md` and `test-summary.json` are the script's own summaries of them.
