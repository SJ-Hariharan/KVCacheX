# How this record left the GPU machine

Run: `./scripts/run_gpu_validation.sh --full` on a Kaggle Tesla T4 (device 0), clean checkout of
`92dd8a05bb036a542144ee00d56baf3f9ec308c5` (`kvx/release-v0.2`), started 2026-12-09T18:52:15Z, about 1328 s.
Final status line printed by the script: `STATUS: PASS (mode full)`.

## What is here

The six summary files, byte-for-byte as the script wrote them:

| file | bytes | sha256 (computed on the GPU machine) |
|---|---:|---|
| run-info.txt | 188 | f6b8586d7917c89f2aca90ce41ad4d0426dd2d70e5399744fc53e8c593d120c5 |
| real-model.json | 296 | 5b329317068da4b0824086915bd1a814e708bbf32017a4b7148fa0a77c449134 |
| steps.jsonl | 6799 | 7087d60cef23c6202c4285ff908e02131abcb58c646f0c95e845cf2ae4b9eddd |
| environment.json | 8844 | 9cc0f45c6f7e1864708687143f50bae40c0d3cc9a1c316222090d6c12f2ec3f4 |
| test-summary.json | 13712 | 7c8cc590a02700354ace8354373eb55b3044053e62b568cf411977ccec4fdfc0 |
| benchmark-summary.md | 14186 | e1a28ce40e1fc9ab884bbcab9727938f0f9a044a7927c9fb4a106bd78288694c |

Check with `shasum -a 256 *.txt *.json *.jsonl *.md` (this file excluded).

Transfer: the notebook's file download did not work from the browser used, so the six files were packed
(`tar | xz -9e`, 8292 bytes), printed on the GPU machine as hex in 22-byte lines, each line followed by the
first four hex digits of its own MD5. Every line's check digits were verified on the receiving side, the
archive was rebuilt, and each extracted file matched the sha256 above before commit.

## What is not here

The raw per-sample files were not transferred (about 5 MB):
`benchmark-raw.json`, `kernel-accuracy.jsonl`, `bench/*.json`, `logs/`, `test.log`, `benchmark.log`.
`benchmark-summary.md` and `test-summary.json` are the script's own summaries of them (per-step test counts,
worst-case kernel errors per test group, benchmark medians and IQRs). The whole directory was also packed as
`kvx_record.tgz` (930740 bytes, sha256 `9ee78c4fadf2b03ee6f49e3b3b72f6ce3d6a99cac348d1a751c1201c4c998f49`)
in the notebook's `/kaggle/working`, which is lost when that session ends unless it was downloaded.
