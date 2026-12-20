# KVCacheX GPU validation — Tesla T4

**Status: PASS** (mode `full`). Commit `6064bdb305e76b677f2f4b2046b53eeebced9250`.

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
| core-cpu-tests | test | 0 | 58 | 103 / 0 / 0 |
| cuda-storage-tests | test | 0 | 44 | 16 / 0 / 0 |
| kvx-gpu-info | test | 0 | 8 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 13 | 12 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 111 | 18 / 0 / 0 |
| candle-cpu-tests | test | 0 | 185 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 441 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 1 |  |
| candle-cuda-real-model | test | 0 | 3 | 1 / 0 / 0 |
| bench-storage | bench | 0 | 24 |  |
| bench-attention | bench | 0 | 135 |  |
| bench-formats | bench | 0 | 3430 |  |
| build-kvx-candle-cuda | setup | 0 | 0 |  |
| bench-e2e-paged-shared-prefix-c1 | bench | 0 | 39 |  |
| bench-e2e-paged-shared-prefix-c4 | bench | 0 | 39 |  |
| bench-e2e-paged-unique-c1 | bench | 0 | 40 |  |
| bench-e2e-paged-unique-c4 | bench | 0 | 41 |  |
| bench-e2e-gather-shared-prefix-c1 | bench | 0 | 50 |  |
| bench-e2e-gather-shared-prefix-c4 | bench | 0 | 50 |  |
| bench-e2e-gather-unique-c1 | bench | 0 | 50 |  |
| bench-e2e-gather-unique-c4 | bench | 0 | 50 |  |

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

## Benchmark A — storage transfers (wall clock incl. stream sync)

llama-3-8b f32 layout, block size 16, 64 blocks, 5 rounds × 200 reps. Median / IQR of per-round medians.

| backend | operation | movement | bytes | median µs | IQR µs | GB/s |
|---|---|---|---:|---:|---:|---:|
| cuda | write_1_slot | H2D | 8192 | 9.95 | 0.07 | 0.82 |
| cuda | write_block_plane | H2D | 131072 | 44.52 | 1.09 | 2.94 |
| cuda | read_1_slot | D2H | 8192 | 15.41 | 0.23 | 0.53 |
| cuda | read_block_plane | D2H | 131072 | 49.68 | 6.24 | 2.64 |
| cuda | copy_block_cow | D2D | 4194304 | 43.80 | 0.06 | 95.76 |
| cuda | device_write_1_slot | D2D | 8192 | 10.56 | 0.06 | 0.78 |
| cuda | device_write_block_plane | D2D | 131072 | 10.66 | 0.60 | 12.30 |
| cuda | device_gather_1_slot | D2D | 8192 | 10.56 | 0.01 | 0.78 |
| cuda | device_gather_block_plane | D2D | 131072 | 10.97 | 0.04 | 11.95 |
| cuda | alloc_zeroed_pool_and_free | device alloc | 268435456 | 196670.59 | 1551.91 | 1.36 |
| cpu | write_1_slot | host memcpy | 8192 | 0.40 | 0.03 | 20.63 |
| cpu | write_block_plane | host memcpy | 131072 | 7.29 | 0.42 | 17.97 |
| cpu | read_1_slot | host memcpy | 8192 | 0.23 | 0.02 | 35.01 |
| cpu | read_block_plane | host memcpy | 131072 | 10.50 | 0.11 | 12.48 |
| cpu | copy_block_cow | host memcpy | 4194304 | 718.72 | 3.12 | 5.84 |

## Benchmark B — attention kernel (CUDA events)

Same kernel, same data; `contiguous` = one block holding the whole context (dense layout). Ratio > 1 means the paged layout is slower than the dense layout. This isolates paging overhead; it is **not** a comparison with an optimised dense kernel.

| heads/kv | d | L | q | scattered µs (IQR) | sequential µs (IQR) | contiguous µs (IQR) | scattered / contiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32/32 | 64 | 128 | 1 | 15.80 (0.01) | 15.78 (0.01) | 15.93 (0.01) | 0.992 |
| 32/32 | 64 | 512 | 1 | 56.24 (1.29) | 56.05 (1.29) | 56.65 (0.83) | 0.993 |
| 32/32 | 64 | 1024 | 1 | 106.17 (3.12) | 106.17 (2.00) | 106.96 (1.34) | 0.993 |
| 32/32 | 64 | 2048 | 1 | 197.49 (2.87) | 201.84 (4.46) | 209.72 (4.43) | 0.942 |
| 32/32 | 64 | 4096 | 1 | 388.87 (5.73) | 421.48 (9.18) | 442.27 (13.20) | 0.879 |
| 32/32 | 64 | 8192 | 1 | 822.44 (11.53) | 906.55 (30.22) | 892.64 (5.93) | 0.921 |
| 32/32 | 64 | 12160 | 1 | 1291.29 (21.67) | 1324.25 (10.87) | 1307.91 (15.65) | 0.987 |
| 32/32 | 64 | 32768 | 1 | 3583.02 (20.97) | 3565.59 (11.90) | 3557.22 (27.04) | 1.007 |
| 32/32 | 128 | 128 | 1 | 20.15 (0.02) | 19.65 (0.01) | 20.16 (0.03) | 0.999 |
| 32/32 | 128 | 512 | 1 | 82.98 (1.17) | 82.39 (0.63) | 82.84 (0.86) | 1.002 |
| 32/32 | 128 | 1024 | 1 | 155.19 (1.25) | 155.59 (1.37) | 155.73 (2.36) | 0.997 |
| 32/32 | 128 | 2048 | 1 | 296.86 (0.33) | 303.08 (1.31) | 310.57 (3.18) | 0.956 |
| 32/32 | 128 | 4096 | 1 | 593.90 (2.32) | 613.15 (2.25) | 618.09 (2.23) | 0.961 |
| 32/32 | 128 | 8192 | 1 | 1207.50 (5.27) | 1229.50 (6.56) | 1225.48 (4.38) | 0.985 |
| 32/32 | 128 | 12160 | 1 | 1819.50 (9.22) | 1828.33 (10.37) | 1837.86 (9.13) | 0.990 |
| 32/32 | 128 | 32768 | 1 | 5004.65 (34.47) | 4966.84 (17.30) | 4960.07 (14.94) | 1.009 |
| 32/8 | 64 | 128 | 1 | 26.01 (0.22) | 25.92 (0.14) | 25.79 (0.13) | 1.009 |
| 32/8 | 64 | 512 | 1 | 28.31 (0.23) | 28.47 (0.23) | 28.30 (0.26) | 1.000 |
| 32/8 | 64 | 1024 | 1 | 57.24 (1.03) | 57.74 (1.12) | 58.33 (1.10) | 0.981 |
| 32/8 | 64 | 2048 | 1 | 93.42 (2.94) | 93.38 (1.83) | 93.27 (1.46) | 1.002 |
| 32/8 | 64 | 4096 | 1 | 178.23 (1.91) | 189.93 (18.49) | 200.85 (5.55) | 0.887 |
| 32/8 | 64 | 8192 | 1 | 347.29 (10.90) | 417.76 (21.33) | 485.42 (44.72) | 0.715 |
| 32/8 | 64 | 12160 | 1 | 523.29 (12.59) | 675.23 (16.69) | 670.27 (12.16) | 0.781 |
| 32/8 | 64 | 32768 | 1 | 1711.91 (9.70) | 1716.24 (22.12) | 1716.76 (12.92) | 0.997 |
| 32/8 | 128 | 128 | 1 | 28.84 (1.67) | 28.83 (1.46) | 28.87 (1.11) | 0.999 |
| 32/8 | 128 | 512 | 1 | 36.50 (0.17) | 35.09 (0.33) | 37.06 (0.30) | 0.985 |
| 32/8 | 128 | 1024 | 1 | 72.72 (1.12) | 71.99 (0.66) | 71.87 (0.96) | 1.012 |
| 32/8 | 128 | 2048 | 1 | 111.21 (0.78) | 110.10 (0.74) | 110.12 (4.01) | 1.010 |
| 32/8 | 128 | 4096 | 1 | 199.87 (1.39) | 217.10 (6.12) | 232.15 (18.29) | 0.861 |
| 32/8 | 128 | 8192 | 1 | 387.09 (8.34) | 490.94 (14.35) | 547.51 (32.40) | 0.707 |
| 32/8 | 128 | 12160 | 1 | 607.02 (2.93) | 795.32 (111.83) | 778.08 (39.02) | 0.780 |
| 32/8 | 128 | 32768 | 1 | 2027.10 (29.45) | 2028.49 (15.52) | 2023.30 (11.36) | 1.002 |
| 32/1 | 64 | 128 | 1 | 27.28 (0.94) | 27.35 (0.94) | 26.76 (0.84) | 1.020 |
| 32/1 | 64 | 512 | 1 | 28.75 (0.40) | 28.75 (0.56) | 28.78 (0.40) | 0.999 |
| 32/1 | 64 | 1024 | 1 | 52.50 (1.12) | 53.13 (1.46) | 53.00 (1.33) | 0.990 |
| 32/1 | 64 | 2048 | 1 | 83.98 (2.47) | 83.97 (1.97) | 82.72 (2.40) | 1.015 |
| 32/1 | 64 | 4096 | 1 | 151.80 (2.52) | 152.49 (6.70) | 161.45 (9.96) | 0.940 |
| 32/1 | 64 | 8192 | 1 | 319.88 (2.93) | 342.38 (1.88) | 378.12 (13.91) | 0.846 |
| 32/1 | 64 | 12160 | 1 | 488.58 (12.03) | 572.42 (2.12) | 579.95 (8.65) | 0.842 |
| 32/1 | 64 | 32768 | 1 | 1498.85 (13.88) | 1503.57 (9.91) | 1502.90 (11.29) | 0.997 |
| 32/1 | 128 | 128 | 1 | 31.58 (4.01) | 31.58 (3.82) | 29.68 (3.85) | 1.064 |
| 32/1 | 128 | 512 | 1 | 31.80 (0.49) | 31.76 (0.51) | 31.81 (0.55) | 1.000 |
| 32/1 | 128 | 1024 | 1 | 58.94 (1.30) | 59.14 (1.04) | 59.12 (1.04) | 0.997 |
| 32/1 | 128 | 2048 | 1 | 89.61 (2.43) | 90.97 (2.65) | 91.22 (3.03) | 0.982 |
| 32/1 | 128 | 4096 | 1 | 173.80 (1.05) | 183.66 (10.34) | 197.60 (9.51) | 0.880 |
| 32/1 | 128 | 8192 | 1 | 339.85 (8.21) | 393.38 (8.07) | 433.49 (23.36) | 0.784 |
| 32/1 | 128 | 12160 | 1 | 506.67 (7.47) | 627.35 (7.10) | 627.75 (10.82) | 0.807 |
| 32/1 | 128 | 32768 | 1 | 1589.90 (9.16) | 1604.46 (12.52) | 1589.86 (5.59) | 1.000 |
| 15/5 | 64 | 513 | 1 | 24.25 (1.96) | 24.24 (1.56) | 24.25 (1.54) | 1.000 |
| 15/5 | 64 | 1025 | 1 | 25.92 (0.10) | 25.92 (0.35) | 25.92 (0.29) | 1.000 |
| 15/5 | 64 | 1985 | 1 | 55.87 (1.49) | 56.26 (1.18) | 55.79 (1.53) | 1.001 |
| 15/5 | 64 | 4096 | 1 | 97.48 (1.30) | 98.42 (1.47) | 98.35 (4.98) | 0.991 |
| 15/5 | 64 | 8192 | 1 | 183.37 (1.56) | 185.55 (17.39) | 209.28 (11.40) | 0.876 |
| 15/5 | 64 | 16384 | 1 | 493.01 (7.00) | 491.70 (5.98) | 499.53 (13.72) | 0.987 |
| 32/8 | 64 | 513 | 1 | 30.39 (2.16) | 30.38 (1.68) | 29.93 (1.52) | 1.015 |
| 32/8 | 64 | 1025 | 1 | 60.70 (2.07) | 60.85 (2.39) | 60.52 (1.94) | 1.003 |
| 32/8 | 64 | 1985 | 1 | 93.50 (3.50) | 94.95 (2.89) | 94.95 (2.36) | 0.985 |
| 32/8 | 64 | 16384 | 1 | 889.49 (13.35) | 888.01 (7.03) | 884.61 (5.26) | 1.006 |
| 32/8 | 128 | 512 | 16 | 346.56 (7.53) | 366.35 (4.11) | 380.15 (7.64) | 0.912 |
| 32/8 | 128 | 2048 | 16 | 1525.31 (9.84) | 1496.51 (11.25) | 1496.31 (13.42) | 1.019 |

## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)

Closed-loop interleaved workload; median over repetitions (IQR in parentheses). The baseline `candle-native` is Candle's llama2.c example cache (`Tensor::cat`, unfused attention): a gain here mostly reflects kernel fusion on a launch-bound 15M model, not paging. Memory columns are block bookkeeping, not measured device memory.

| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms (queue-incl.) | prompt computed / cached | KV peak / alloc (MiB) | outputs = native |
|---|---|---:|---:|---:|---|---|:---:|
| gather_shared-prefix_c1 | candle-native | 331.2 (1.9) | 2.894 | 1166.6 | 1388 / 0 | 1.78 / 1.78 | yes |
| gather_shared-prefix_c1 | kvcachex | 305.2 (2.4) | 3.152 | 1262.8 | 1388 / 0 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex-prefix | 307.5 (7.8) | 3.176 | 1261.5 | 428 / 960 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex / native tok/s | 0.921× | | | | | |
| gather_shared-prefix_c4 | candle-native | 332.0 (2.1) | 11.659 | 1164.2 | 1388 / 0 | 7.05 / 7.05 | yes |
| gather_shared-prefix_c4 | kvcachex | 310.8 (8.9) | 12.521 | 1245.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex-prefix | 313.6 (3.6) | 12.515 | 1226.8 | 300 / 1088 | 5.06 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex / native tok/s | 0.936× | | | | | |
| gather_unique_c1 | candle-native | 331.4 (0.6) | 2.898 | 1160.7 | 1586 / 0 | 1.95 / 1.95 | yes |
| gather_unique_c1 | kvcachex | 301.5 (3.6) | 3.186 | 1280.0 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex-prefix | 299.1 (3.9) | 3.182 | 1281.8 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex / native tok/s | 0.910× | | | | | |
| gather_unique_c4 | candle-native | 331.1 (2.8) | 11.705 | 1155.9 | 1586 / 0 | 7.71 / 7.71 | yes |
| gather_unique_c4 | kvcachex | 304.1 (4.6) | 12.667 | 1257.7 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex-prefix | 307.1 (1.3) | 12.616 | 1257.7 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex / native tok/s | 0.918× | | | | | |
| paged_shared-prefix_c1 | candle-native | 333.6 (5.8) | 2.879 | 1155.8 | 1388 / 0 | 1.78 / 1.78 | yes |
| paged_shared-prefix_c1 | kvcachex | 436.1 (2.6) | 2.199 | 885.3 | 1388 / 0 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex-prefix | 445.6 (12.2) | 2.192 | 865.9 | 428 / 960 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex / native tok/s | 1.307× | | | | | |
| paged_shared-prefix_c4 | candle-native | 330.1 (3.0) | 11.802 | 1169.1 | 1388 / 0 | 7.05 / 7.05 | yes |
| paged_shared-prefix_c4 | kvcachex | 429.6 (1.1) | 8.895 | 897.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex-prefix | 441.1 (5.7) | 8.896 | 877.3 | 300 / 1088 | 5.06 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex / native tok/s | 1.301× | | | | | |
| paged_unique_c1 | candle-native | 332.5 (3.1) | 2.875 | 1158.0 | 1586 / 0 | 1.95 / 1.95 | yes |
| paged_unique_c1 | kvcachex | 431.9 (2.1) | 2.196 | 895.3 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex-prefix | 429.4 (6.6) | 2.194 | 896.7 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex / native tok/s | 1.299× | | | | | |
| paged_unique_c4 | candle-native | 325.5 (1.2) | 11.722 | 1198.5 | 1586 / 0 | 7.71 / 7.71 | yes |
| paged_unique_c4 | kvcachex | 427.5 (3.2) | 8.749 | 909.6 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex-prefix | 426.3 (8.3) | 8.748 | 912.0 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex / native tok/s | 1.313× | | | | | |

Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU is one data point; compare across sessions before drawing conclusions.
