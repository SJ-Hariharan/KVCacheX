# How this record left the GPU machine

Run: `./scripts/run_gpu_validation.sh --full` on a Kaggle Tesla T4 (device 0), clean checkout of
`6064bdb305e76b677f2f4b2046b53eeebced9250` (`kvx/v0.3-kv-formats`), started 2026-12-20T17:44:01Z, 4820 s.
It ran as the `kvx` stage of MiniInfer's `scripts/kaggle/gpu_session.sh`, in Kaggle commit run 385550222 (session
s28). The per-step limit was `KVX_STEP_TIMEOUT=3600`. Final status line printed by the script:
`STATUS: PASS (mode full)`.

## What is here

Three files, byte-for-byte as the script wrote them. Each sha256 below equals the run's own `manifest.json`
entry (computed on the GPU machine) and the file committed here:

| file | bytes | sha256 |
|---|---:|---|
| run-info.txt | 188 | f5d9336c409abd3bff225bd6590df4ff5e70340f9ab96caca675c581a126dce3 |
| benchmark-summary.md | 14485 | 6ab45651bd369e9f87cc76853ad6459f54aed52556c890ad2780430e46c8ab41 |
| logs/bench-formats.log | 11017 | c5bb7759e63307dda5451431042a99a2c859c076464a867c51311b960dff47a4 |

Check with `shasum -a 256 run-info.txt benchmark-summary.md logs/bench-formats.log`.

Transfer: the text of each file was read in the browser through Kaggle's output viewer API, which returns
text files unchanged. Each file was rebuilt locally and its sha256 checked against the manifest before
commit.

## What is not here

The viewer API returns JSON files re-serialized, not as written, so no JSON file could be copied
byte-for-byte: `steps.jsonl`, `test-summary.json`, `environment.json`, `real-model.json`,
`benchmark-raw.json`, `kernel-accuracy.jsonl` and `bench/*.json`. The other logs were not copied either.
`benchmark-summary.md` is the script's own summary of them: per-step test counts, worst kernel errors per
test group, the real-model check and the benchmark medians and IQRs. `logs/bench-formats.log` holds the full
format-benchmark table (108 cases). The whole directory remains in that Kaggle run's output (`s28.tgz`,
export sha256 `592668156004e8a1d288b6f661bf9bde780c6f43c7672d93c76411110eb64136`).

## Reading the format benchmark

At one query (decode), f32 is the fastest format at all 12 shape × length points. f16 and int8 pools save
memory and cost time per step. At 8B shape and 65,536 positions: f32 3794.6 µs, f16 4567.1, int8 4497.7.
The `max abs err` column compares each format with a reference built from its own stored values. It
measures kernel arithmetic, not quantization error.
