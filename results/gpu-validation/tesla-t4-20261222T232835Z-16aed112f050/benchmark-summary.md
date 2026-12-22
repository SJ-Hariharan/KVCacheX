# KVCacheX GPU validation — Tesla T4

**Status: PASS** (mode `quick`). Commit `16aed112f050ca273f9d10af3ed2c0ebccc542e1`.

## Environment

| GPU | cc | memory (MiB) | driver | driver CUDA | toolkit (nvcc) |
|---|---|---:|---|---|---|
| [0] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |
| [1] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |

Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`; OS: `"Ubuntu 24.04.4 LTS"`. Each GPU is listed separately; results below are for the selected device only.


## Steps

| step | kind | exit | time (s) | tests passed / failed / ignored |
|---|---|---:|---:|---|
| environment | setup | 0 | 0 |  |
| core-cpu-tests | test | 0 | 48 | 111 / 0 / 0 |
| cuda-storage-tests | test | 0 | 68 | 17 / 0 / 0 |
| kvx-gpu-info | test | 0 | 9 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 15 | 14 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 119 | 18 / 0 / 0 |
| batch-gpu-tests | test | 0 | 26 | 4 / 0 / 0 |
| candle-cpu-tests | test | 0 | 206 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 495 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 1 |  |
| candle-cuda-real-model | test | 0 | 3 | 1 / 0 / 0 |
| benchmarks | bench | not run | | --quick mode (use --full) |

## Paged-attention numerical agreement (GPU kernel vs f64 CPU reference)

Pass: every element within `atol + rtol·|ref|` (rtol 1e-4; atol 1e-5·max(1, √(L/256))), no NaN/Inf.

| test | cases | failed | longest context | worst max abs err | worst case |
|---|---:|---:|---:|---:|---|
| beyond_max | 1 | 0 | 10 | 2.98e-08 | h2/kv1 d8 bs16 pos9+1 qx1 |
| formats_long | 18 | 0 | 65537 | 1.49e-08 | h32/kv8 d64 bs16 pos4095+1 qx2_F16 |
| splitk_None_mha_gqa_mqa | 4800 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_None_full_prefill | 18 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| splitk_Some(7)_mha_gqa_mqa | 4800 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(7)_full_prefill | 18 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| flash_prefill | 528 | 0 | 16064 | 3.71e-04 | h32/kv8 d128 bs16 pos0+130 qx2_Some(I8) |
| flash_off_for_decode | 1 | 0 | 1 | 0.00e+00 | h4/kv4 d64 bs1 pos0+1 qx1_F16 |
| full_prefill | 6 | 0 | 300 | 2.83e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| long_context | 18 | 0 | 12160 | 2.09e-07 | h8/kv2 d64 bs16 pos12156+3 qx4 |
| mha_gqa_mqa | 1600 | 0 | 101 | 2.53e-07 | h6/kv3 d256 bs1 pos2+1 qx1 |
| edge | 6 | 0 | 42 | 2.38e-06 | large logits |
| shared_prefix | 3 | 0 | 29 | 5.96e-08 | a again |
| splitk_vs_reference | 1618 | 0 | 12160 | 2.55e-07 | h8/kv2 d256 bs4 pos2+5 qx1 |
| splitk_None_long | 18 | 0 | 12160 | 3.73e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_Some(512)_long | 18 | 0 | 12160 | 4.52e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_beyond_reference_limit | 9 | 0 | 65537 | 7.45e-09 | h15/kv5 d64 bs16 pos12160+1 qx2 |
| splitk_Some(1)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d160 bs1 pos3+5 qx1 |
| splitk_Some(1)_full_prefill | 6 | 0 | 300 | 2.09e-07 | h8/kv1 d128 bs32 pos0+100 qx2 |
| splitk_Some(64)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(64)_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |

## Real model (stories15M, f32)

```json
{
 "model": "stories15M",
 "precision": "f32",
 "prompt_tokens": 21,
 "steps": 64,
 "max_abs_logit_diff": {
  "kvx_cuda_vs_native_cuda": 1.21593475e-05,
  "kvx_cuda_vs_native_cpu": 4.196167e-05,
  "kvx_cuda_vs_kvx_cpu": 4.196167e-05
 },
 "greedy_tokens_equal": {
  "native_cuda": 64,
  "native_cpu": 64,
  "kvx_cpu": 64
 }
}
```

_Quick mode: no benchmarks were run (use `--full`)._

Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU is one data point; compare across sessions before drawing conclusions.
