# KVCacheX GPU validation — Tesla T4

**Status: PASS** (mode `full`). Commit `9baf8767c4cf4de1e44db8599f20e99de7c97a61`.

## Environment

| GPU | cc | memory (MiB) | driver | driver CUDA | toolkit (nvcc) |
|---|---|---:|---|---|---|
| [0] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |
| [1] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |

Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`; OS: `"Ubuntu 24.04.4 LTS"`. Each GPU is listed separately; results below are for the selected device only.


## Steps

| step | kind | exit | time (s) | tests passed / failed / ignored |
|---|---|---:|---:|---|
| environment | setup | 0 | 1 |  |
| core-cpu-tests | test | 0 | 60 | 103 / 0 / 0 |
| cuda-storage-tests | test | 0 | 44 | 16 / 0 / 0 |
| kvx-gpu-info | test | 0 | 9 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 12 | 10 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 20 | 14 / 0 / 0 |
| candle-cpu-tests | test | 0 | 190 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 449 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 0 |  |
| candle-cuda-real-model | test | 0 | 3 | 1 / 0 / 0 |
| bench-storage | bench | 0 | 24 |  |
| bench-attention | bench | 0 | 143 |  |
| build-kvx-candle-cuda | setup | 0 | 1 |  |
| bench-e2e-paged-shared-prefix-c1 | bench | 0 | 41 |  |
| bench-e2e-paged-shared-prefix-c4 | bench | 0 | 41 |  |
| bench-e2e-paged-unique-c1 | bench | 0 | 42 |  |
| bench-e2e-paged-unique-c4 | bench | 0 | 41 |  |
| bench-e2e-gather-shared-prefix-c1 | bench | 0 | 52 |  |
| bench-e2e-gather-shared-prefix-c4 | bench | 0 | 52 |  |
| bench-e2e-gather-unique-c1 | bench | 0 | 52 |  |
| bench-e2e-gather-unique-c4 | bench | 0 | 52 |  |

## Paged-attention numerical agreement (GPU kernel vs f64 CPU reference)

Pass: every element within `atol + rtol·|ref|` (rtol 1e-4; atol 1e-5·max(1, √(L/256))), no NaN/Inf.

| test | cases | failed | longest context | worst max abs err | worst case |
|---|---:|---:|---:|---:|---|
| beyond_max | 1 | 0 | 10 | 2.98e-08 | h2/kv1 d8 bs16 pos9+1 qx1 |
| full_prefill | 6 | 0 | 300 | 2.83e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| long_context | 18 | 0 | 12160 | 2.09e-07 | h8/kv2 d64 bs16 pos12156+3 qx4 |
| mha_gqa_mqa | 1600 | 0 | 101 | 2.53e-07 | h6/kv3 d256 bs1 pos2+1 qx1 |
| edge | 6 | 0 | 42 | 2.38e-06 | large logits |
| shared_prefix | 3 | 0 | 29 | 5.96e-08 | a again |
| splitk_vs_reference | 1618 | 0 | 12160 | 2.55e-07 | h8/kv2 d256 bs4 pos2+5 qx1 |
| splitk_None_long | 18 | 0 | 12160 | 3.73e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_Some(512)_long | 18 | 0 | 12160 | 4.52e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_beyond_reference_limit | 9 | 0 | 65537 | 7.45e-09 | h15/kv5 d64 bs16 pos12160+1 qx2 |
| splitk_None_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_None_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| splitk_Some(1)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d160 bs1 pos3+5 qx1 |
| splitk_Some(1)_full_prefill | 6 | 0 | 300 | 2.09e-07 | h8/kv1 d128 bs32 pos0+100 qx2 |
| splitk_Some(7)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(7)_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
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
| cuda | write_1_slot | H2D | 8192 | 10.33 | 0.03 | 0.79 |
| cuda | write_block_plane | H2D | 131072 | 44.50 | 0.79 | 2.95 |
| cuda | read_1_slot | D2H | 8192 | 16.79 | 0.39 | 0.49 |
| cuda | read_block_plane | D2H | 131072 | 53.33 | 0.84 | 2.46 |
| cuda | copy_block_cow | D2D | 4194304 | 44.28 | 0.01 | 94.72 |
| cuda | device_write_1_slot | D2D | 8192 | 11.20 | 0.12 | 0.73 |
| cuda | device_write_block_plane | D2D | 131072 | 11.30 | 0.33 | 11.60 |
| cuda | device_gather_1_slot | D2D | 8192 | 11.50 | 0.32 | 0.71 |
| cuda | device_gather_block_plane | D2D | 131072 | 11.59 | 0.49 | 11.31 |
| cuda | alloc_zeroed_pool_and_free | device alloc | 268435456 | 195561.75 | 286.18 | 1.37 |
| cpu | write_1_slot | host memcpy | 8192 | 0.40 | 0.08 | 20.48 |
| cpu | write_block_plane | host memcpy | 131072 | 8.11 | 0.33 | 16.16 |
| cpu | read_1_slot | host memcpy | 8192 | 0.19 | 0.03 | 42.45 |
| cpu | read_block_plane | host memcpy | 131072 | 10.50 | 0.21 | 12.49 |
| cpu | copy_block_cow | host memcpy | 4194304 | 735.36 | 25.28 | 5.70 |

## Benchmark B — attention kernel (CUDA events)

Same kernel, same data; `contiguous` = one block holding the whole context (dense layout). Ratio > 1 means the paged layout is slower than the dense layout. This isolates paging overhead; it is **not** a comparison with an optimised dense kernel.

| heads/kv | d | L | q | scattered µs (IQR) | sequential µs (IQR) | contiguous µs (IQR) | scattered / contiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32/32 | 64 | 128 | 1 | 15.78 (0.02) | 15.77 (0.01) | 15.90 (0.03) | 0.992 |
| 32/32 | 64 | 512 | 1 | 54.81 (0.50) | 54.80 (0.46) | 55.12 (0.48) | 0.994 |
| 32/32 | 64 | 1024 | 1 | 102.90 (1.17) | 102.36 (0.94) | 102.92 (0.61) | 1.000 |
| 32/32 | 64 | 2048 | 1 | 195.99 (2.10) | 196.79 (2.45) | 199.72 (3.51) | 0.981 |
| 32/32 | 64 | 4096 | 1 | 384.41 (1.41) | 404.17 (1.39) | 420.86 (14.79) | 0.913 |
| 32/32 | 64 | 8192 | 1 | 785.82 (4.94) | 850.14 (44.63) | 855.11 (16.54) | 0.919 |
| 32/32 | 64 | 12160 | 1 | 1213.32 (4.51) | 1263.86 (13.95) | 1252.41 (7.50) | 0.969 |
| 32/32 | 64 | 32768 | 1 | 3388.45 (10.85) | 3374.48 (11.17) | 3359.12 (18.87) | 1.009 |
| 32/32 | 128 | 128 | 1 | 20.28 (0.04) | 19.77 (0.02) | 20.36 (0.01) | 0.996 |
| 32/32 | 128 | 512 | 1 | 80.69 (0.52) | 80.27 (0.73) | 80.94 (0.68) | 0.997 |
| 32/32 | 128 | 1024 | 1 | 151.62 (1.58) | 151.57 (1.38) | 151.12 (0.74) | 1.003 |
| 32/32 | 128 | 2048 | 1 | 291.72 (0.64) | 294.84 (1.22) | 302.49 (3.73) | 0.964 |
| 32/32 | 128 | 4096 | 1 | 579.71 (0.86) | 595.61 (1.42) | 600.26 (3.12) | 0.966 |
| 32/32 | 128 | 8192 | 1 | 1174.73 (3.12) | 1191.60 (3.15) | 1190.01 (2.61) | 0.987 |
| 32/32 | 128 | 12160 | 1 | 1760.84 (10.03) | 1765.50 (8.64) | 1777.70 (11.99) | 0.991 |
| 32/32 | 128 | 32768 | 1 | 4803.62 (18.04) | 4785.49 (16.39) | 4783.06 (21.84) | 1.004 |
| 32/8 | 64 | 128 | 1 | 26.14 (0.12) | 26.21 (0.09) | 26.07 (0.05) | 1.002 |
| 32/8 | 64 | 512 | 1 | 28.14 (0.18) | 28.26 (0.18) | 28.22 (0.20) | 0.997 |
| 32/8 | 64 | 1024 | 1 | 56.36 (0.05) | 56.40 (0.21) | 57.51 (0.03) | 0.980 |
| 32/8 | 64 | 2048 | 1 | 91.92 (1.01) | 92.12 (1.12) | 91.59 (1.32) | 1.004 |
| 32/8 | 64 | 4096 | 1 | 173.80 (2.07) | 174.34 (9.54) | 192.01 (8.90) | 0.905 |
| 32/8 | 64 | 8192 | 1 | 332.76 (6.87) | 396.49 (6.41) | 463.47 (31.03) | 0.718 |
| 32/8 | 64 | 12160 | 1 | 476.27 (16.01) | 598.07 (5.14) | 613.14 (8.78) | 0.777 |
| 32/8 | 64 | 32768 | 1 | 1566.97 (13.90) | 1560.73 (10.68) | 1569.79 (8.29) | 0.998 |
| 32/8 | 128 | 128 | 1 | 28.74 (1.24) | 28.75 (1.04) | 28.92 (1.11) | 0.994 |
| 32/8 | 128 | 512 | 1 | 35.06 (0.31) | 33.90 (0.29) | 35.60 (0.18) | 0.985 |
| 32/8 | 128 | 1024 | 1 | 69.61 (0.87) | 69.08 (0.56) | 68.95 (0.32) | 1.010 |
| 32/8 | 128 | 2048 | 1 | 107.75 (0.50) | 107.00 (0.57) | 107.56 (2.12) | 1.002 |
| 32/8 | 128 | 4096 | 1 | 193.16 (1.04) | 200.61 (7.96) | 211.38 (6.85) | 0.914 |
| 32/8 | 128 | 8192 | 1 | 369.69 (4.27) | 428.08 (10.13) | 482.71 (27.65) | 0.766 |
| 32/8 | 128 | 12160 | 1 | 560.91 (7.86) | 722.16 (78.71) | 708.10 (5.56) | 0.792 |
| 32/8 | 128 | 32768 | 1 | 1831.58 (28.75) | 1817.85 (13.31) | 1803.99 (16.85) | 1.015 |
| 32/1 | 64 | 128 | 1 | 26.75 (0.81) | 26.82 (0.59) | 26.76 (0.42) | 0.999 |
| 32/1 | 64 | 512 | 1 | 28.55 (0.11) | 28.52 (0.12) | 28.56 (0.15) | 1.000 |
| 32/1 | 64 | 1024 | 1 | 51.19 (0.02) | 51.19 (0.02) | 51.07 (0.03) | 1.002 |
| 32/1 | 64 | 2048 | 1 | 81.15 (1.02) | 81.76 (1.01) | 81.55 (0.99) | 0.995 |
| 32/1 | 64 | 4096 | 1 | 152.28 (0.59) | 151.74 (0.68) | 151.57 (2.63) | 1.005 |
| 32/1 | 64 | 8192 | 1 | 310.76 (0.44) | 314.62 (5.10) | 334.39 (8.18) | 0.929 |
| 32/1 | 64 | 12160 | 1 | 467.45 (4.90) | 504.04 (3.60) | 515.28 (4.64) | 0.907 |
| 32/1 | 64 | 32768 | 1 | 1369.74 (14.47) | 1364.99 (12.13) | 1366.66 (8.92) | 1.002 |
| 32/1 | 128 | 128 | 1 | 29.52 (2.03) | 28.75 (1.21) | 28.78 (0.94) | 1.026 |
| 32/1 | 128 | 512 | 1 | 30.24 (0.24) | 30.26 (0.29) | 30.27 (0.11) | 0.999 |
| 32/1 | 128 | 1024 | 1 | 55.16 (0.55) | 54.91 (0.30) | 54.76 (0.30) | 1.007 |
| 32/1 | 128 | 2048 | 1 | 85.32 (0.89) | 85.52 (0.63) | 85.28 (0.62) | 1.000 |
| 32/1 | 128 | 4096 | 1 | 167.06 (1.44) | 169.20 (4.27) | 174.15 (6.92) | 0.959 |
| 32/1 | 128 | 8192 | 1 | 322.97 (5.14) | 356.07 (6.59) | 377.73 (17.01) | 0.855 |
| 32/1 | 128 | 12160 | 1 | 491.71 (0.75) | 553.41 (19.72) | 560.44 (13.84) | 0.877 |
| 32/1 | 128 | 32768 | 1 | 1470.58 (14.02) | 1466.78 (7.32) | 1459.98 (8.17) | 1.007 |
| 15/5 | 64 | 513 | 1 | 23.97 (1.33) | 23.89 (1.24) | 23.79 (1.18) | 1.008 |
| 15/5 | 64 | 1025 | 1 | 25.67 (0.08) | 25.60 (0.04) | 25.63 (0.03) | 1.002 |
| 15/5 | 64 | 1985 | 1 | 54.68 (0.96) | 54.71 (1.01) | 54.46 (0.76) | 1.004 |
| 15/5 | 64 | 4096 | 1 | 97.92 (0.10) | 97.48 (0.08) | 97.12 (1.29) | 1.008 |
| 15/5 | 64 | 8192 | 1 | 182.26 (2.17) | 181.62 (4.30) | 196.11 (16.21) | 0.929 |
| 15/5 | 64 | 16384 | 1 | 465.46 (11.28) | 465.61 (3.49) | 463.92 (9.62) | 1.003 |
| 32/8 | 64 | 513 | 1 | 29.60 (1.81) | 29.53 (1.82) | 29.36 (1.77) | 1.008 |
| 32/8 | 64 | 1025 | 1 | 58.82 (0.70) | 57.87 (0.70) | 58.57 (0.38) | 1.004 |
| 32/8 | 64 | 1985 | 1 | 90.38 (1.85) | 90.99 (2.58) | 90.06 (2.48) | 1.004 |
| 32/8 | 64 | 16384 | 1 | 861.79 (10.39) | 875.03 (17.94) | 868.61 (15.86) | 0.992 |
| 32/8 | 128 | 512 | 16 | 333.88 (2.52) | 347.71 (2.05) | 361.44 (9.22) | 0.924 |
| 32/8 | 128 | 2048 | 16 | 1499.75 (7.81) | 1460.91 (4.62) | 1462.17 (8.29) | 1.026 |

## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)

Closed-loop interleaved workload; median over repetitions (IQR in parentheses). The baseline `candle-native` is Candle's llama2.c example cache (`Tensor::cat`, unfused attention): a gain here mostly reflects kernel fusion on a launch-bound 15M model, not paging. Memory columns are block bookkeeping, not measured device memory.

| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms (queue-incl.) | prompt computed / cached | KV peak / alloc (MiB) | outputs = native |
|---|---|---:|---:|---:|---|---|:---:|
| gather_shared-prefix_c1 | candle-native | 319.9 (7.4) | 3.022 | 1202.5 | 1388 / 0 | 1.78 / 1.78 | yes |
| gather_shared-prefix_c1 | kvcachex | 297.1 (4.4) | 3.255 | 1298.9 | 1388 / 0 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex-prefix | 299.7 (1.2) | 3.244 | 1285.6 | 428 / 960 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex / native tok/s | 0.929× | | | | | |
| gather_shared-prefix_c4 | candle-native | 314.2 (5.9) | 12.187 | 1207.5 | 1388 / 0 | 7.05 / 7.05 | yes |
| gather_shared-prefix_c4 | kvcachex | 295.0 (4.2) | 13.102 | 1314.6 | 1388 / 0 | 7.59 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex-prefix | 300.2 (3.0) | 13.076 | 1288.6 | 300 / 1088 | 5.06 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex / native tok/s | 0.939× | | | | | |
| gather_unique_c1 | candle-native | 324.2 (3.2) | 2.946 | 1186.4 | 1586 / 0 | 1.95 / 1.95 | yes |
| gather_unique_c1 | kvcachex | 295.2 (4.7) | 3.271 | 1307.2 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex-prefix | 294.1 (4.9) | 3.279 | 1307.1 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex / native tok/s | 0.910× | | | | | |
| gather_unique_c4 | candle-native | 324.5 (2.8) | 11.954 | 1183.8 | 1586 / 0 | 7.71 / 7.71 | yes |
| gather_unique_c4 | kvcachex | 296.8 (1.7) | 13.022 | 1286.8 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex-prefix | 298.2 (5.5) | 13.035 | 1301.0 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex / native tok/s | 0.914× | | | | | |
| paged_shared-prefix_c1 | candle-native | 321.0 (4.2) | 2.985 | 1201.7 | 1388 / 0 | 1.78 / 1.78 | yes |
| paged_shared-prefix_c1 | kvcachex | 419.2 (2.9) | 2.278 | 922.6 | 1388 / 0 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex-prefix | 427.6 (7.1) | 2.275 | 902.8 | 428 / 960 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex / native tok/s | 1.306× | | | | | |
| paged_shared-prefix_c4 | candle-native | 320.4 (1.1) | 12.090 | 1202.4 | 1388 / 0 | 7.05 / 7.05 | yes |
| paged_shared-prefix_c4 | kvcachex | 414.3 (1.9) | 9.214 | 930.7 | 1388 / 0 | 7.59 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex-prefix | 416.6 (1.0) | 9.386 | 934.3 | 300 / 1088 | 5.06 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex / native tok/s | 1.293× | | | | | |
| paged_unique_c1 | candle-native | 323.3 (1.8) | 2.968 | 1187.3 | 1586 / 0 | 1.95 / 1.95 | yes |
| paged_unique_c1 | kvcachex | 418.2 (9.7) | 2.278 | 919.2 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex-prefix | 413.6 (9.7) | 2.288 | 931.6 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex / native tok/s | 1.293× | | | | | |
| paged_unique_c4 | candle-native | 318.6 (5.4) | 12.088 | 1201.0 | 1586 / 0 | 7.71 / 7.71 | yes |
| paged_unique_c4 | kvcachex | 422.8 (5.4) | 9.068 | 912.8 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex-prefix | 423.2 (2.6) | 9.051 | 908.1 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex / native tok/s | 1.327× | | | | | |

Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU is one data point; compare across sessions before drawing conclusions.
