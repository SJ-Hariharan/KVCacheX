# KVCacheX GPU validation — Tesla T4

**Status: PASS** (mode `full`). Commit `92dd8a05bb036a542144ee00d56baf3f9ec308c5`.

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
| core-cpu-tests | test | 0 | 60 | 103 / 0 / 0 |
| cuda-storage-tests | test | 0 | 44 | 16 / 0 / 0 |
| kvx-gpu-info | test | 0 | 9 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 12 | 10 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 19 | 14 / 0 / 0 |
| candle-cpu-tests | test | 0 | 188 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 444 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 1 |  |
| candle-cuda-real-model | test | 0 | 3 | 1 / 0 / 0 |
| bench-storage | bench | 0 | 24 |  |
| bench-attention | bench | 0 | 144 |  |
| build-kvx-candle-cuda | setup | 0 | 0 |  |
| bench-e2e-paged-shared-prefix-c1 | bench | 0 | 41 |  |
| bench-e2e-paged-shared-prefix-c4 | bench | 0 | 42 |  |
| bench-e2e-paged-unique-c1 | bench | 0 | 42 |  |
| bench-e2e-paged-unique-c4 | bench | 0 | 42 |  |
| bench-e2e-gather-shared-prefix-c1 | bench | 0 | 52 |  |
| bench-e2e-gather-shared-prefix-c4 | bench | 0 | 52 |  |
| bench-e2e-gather-unique-c1 | bench | 0 | 53 |  |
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
| cuda | write_1_slot | H2D | 8192 | 10.26 | 0.45 | 0.80 |
| cuda | write_block_plane | H2D | 131072 | 44.76 | 0.20 | 2.93 |
| cuda | read_1_slot | D2H | 8192 | 16.83 | 0.16 | 0.49 |
| cuda | read_block_plane | D2H | 131072 | 53.39 | 2.09 | 2.45 |
| cuda | copy_block_cow | D2D | 4194304 | 44.14 | 0.07 | 95.02 |
| cuda | device_write_1_slot | D2D | 8192 | 10.96 | 0.25 | 0.75 |
| cuda | device_write_block_plane | D2D | 131072 | 11.01 | 0.07 | 11.90 |
| cuda | device_gather_1_slot | D2D | 8192 | 11.06 | 0.14 | 0.74 |
| cuda | device_gather_block_plane | D2D | 131072 | 11.90 | 0.17 | 11.01 |
| cuda | alloc_zeroed_pool_and_free | device alloc | 268435456 | 195859.76 | 1258.18 | 1.37 |
| cpu | write_1_slot | host memcpy | 8192 | 0.38 | 0.07 | 21.33 |
| cpu | write_block_plane | host memcpy | 131072 | 7.73 | 0.31 | 16.96 |
| cpu | read_1_slot | host memcpy | 8192 | 0.23 | 0.02 | 35.62 |
| cpu | read_block_plane | host memcpy | 131072 | 10.44 | 0.14 | 12.55 |
| cpu | copy_block_cow | host memcpy | 4194304 | 727.75 | 11.44 | 5.76 |

## Benchmark B — attention kernel (CUDA events)

Same kernel, same data; `contiguous` = one block holding the whole context (dense layout). Ratio > 1 means the paged layout is slower than the dense layout. This isolates paging overhead; it is **not** a comparison with an optimised dense kernel.

| heads/kv | d | L | q | scattered µs (IQR) | sequential µs (IQR) | contiguous µs (IQR) | scattered / contiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32/32 | 64 | 128 | 1 | 15.73 (0.02) | 15.72 (0.02) | 15.89 (0.04) | 0.990 |
| 32/32 | 64 | 512 | 1 | 54.93 (0.18) | 54.89 (0.29) | 54.98 (0.21) | 0.999 |
| 32/32 | 64 | 1024 | 1 | 103.38 (1.69) | 103.17 (1.41) | 103.68 (1.13) | 0.997 |
| 32/32 | 64 | 2048 | 1 | 195.34 (2.34) | 199.23 (4.46) | 203.32 (4.22) | 0.961 |
| 32/32 | 64 | 4096 | 1 | 384.64 (1.78) | 404.32 (3.02) | 429.26 (18.94) | 0.896 |
| 32/32 | 64 | 8192 | 1 | 789.59 (3.77) | 855.51 (52.59) | 860.77 (16.03) | 0.917 |
| 32/32 | 64 | 12160 | 1 | 1220.92 (4.03) | 1275.09 (7.85) | 1261.36 (33.37) | 0.968 |
| 32/32 | 64 | 32768 | 1 | 3432.90 (16.62) | 3426.48 (8.67) | 3415.37 (6.93) | 1.005 |
| 32/32 | 128 | 128 | 1 | 20.23 (0.03) | 19.74 (0.02) | 20.28 (0.04) | 0.998 |
| 32/32 | 128 | 512 | 1 | 81.10 (0.62) | 80.51 (0.38) | 81.34 (0.45) | 0.997 |
| 32/32 | 128 | 1024 | 1 | 152.85 (0.79) | 152.93 (0.67) | 151.75 (1.31) | 1.007 |
| 32/32 | 128 | 2048 | 1 | 293.11 (0.88) | 296.65 (1.08) | 304.41 (2.94) | 0.963 |
| 32/32 | 128 | 4096 | 1 | 583.88 (1.52) | 600.83 (1.58) | 604.49 (3.36) | 0.966 |
| 32/32 | 128 | 8192 | 1 | 1182.11 (2.98) | 1201.77 (16.60) | 1199.94 (3.72) | 0.985 |
| 32/32 | 128 | 12160 | 1 | 1775.74 (9.25) | 1788.97 (5.23) | 1787.66 (8.39) | 0.993 |
| 32/32 | 128 | 32768 | 1 | 4870.32 (29.03) | 4844.05 (26.33) | 4837.14 (26.35) | 1.007 |
| 32/8 | 64 | 128 | 1 | 26.00 (0.14) | 26.00 (0.11) | 25.89 (0.13) | 1.004 |
| 32/8 | 64 | 512 | 1 | 28.12 (0.19) | 28.26 (0.12) | 28.17 (0.14) | 0.998 |
| 32/8 | 64 | 1024 | 1 | 56.50 (0.06) | 56.43 (0.12) | 57.55 (0.02) | 0.982 |
| 32/8 | 64 | 2048 | 1 | 92.23 (1.31) | 92.27 (0.99) | 92.38 (0.60) | 0.998 |
| 32/8 | 64 | 4096 | 1 | 175.94 (0.49) | 182.34 (10.94) | 196.94 (7.82) | 0.893 |
| 32/8 | 64 | 8192 | 1 | 335.79 (10.37) | 414.15 (12.79) | 496.72 (45.25) | 0.676 |
| 32/8 | 64 | 12160 | 1 | 498.20 (6.22) | 606.52 (6.73) | 620.73 (14.18) | 0.803 |
| 32/8 | 64 | 32768 | 1 | 1613.43 (29.78) | 1588.31 (36.94) | 1610.18 (19.78) | 1.002 |
| 32/8 | 128 | 128 | 1 | 28.96 (1.39) | 28.93 (1.11) | 29.04 (1.13) | 0.997 |
| 32/8 | 128 | 512 | 1 | 35.47 (0.19) | 33.91 (0.31) | 35.59 (0.40) | 0.997 |
| 32/8 | 128 | 1024 | 1 | 69.87 (0.56) | 68.98 (0.75) | 69.11 (0.62) | 1.011 |
| 32/8 | 128 | 2048 | 1 | 107.56 (0.77) | 106.78 (0.77) | 107.34 (1.59) | 1.002 |
| 32/8 | 128 | 4096 | 1 | 193.67 (0.85) | 203.20 (13.66) | 215.43 (12.17) | 0.899 |
| 32/8 | 128 | 8192 | 1 | 374.65 (6.46) | 438.60 (10.90) | 488.16 (67.72) | 0.767 |
| 32/8 | 128 | 12160 | 1 | 570.12 (7.83) | 742.69 (30.19) | 730.45 (10.84) | 0.781 |
| 32/8 | 128 | 32768 | 1 | 1882.09 (15.15) | 1877.98 (3.10) | 1868.31 (15.76) | 1.007 |
| 32/1 | 64 | 128 | 1 | 26.87 (1.09) | 26.97 (1.00) | 26.87 (1.08) | 1.000 |
| 32/1 | 64 | 512 | 1 | 28.49 (0.21) | 28.51 (0.21) | 28.51 (0.23) | 0.999 |
| 32/1 | 64 | 1024 | 1 | 51.65 (0.35) | 51.65 (0.52) | 51.54 (0.50) | 1.002 |
| 32/1 | 64 | 2048 | 1 | 81.66 (1.05) | 81.72 (0.55) | 81.51 (0.58) | 1.002 |
| 32/1 | 64 | 4096 | 1 | 152.08 (0.73) | 151.62 (0.79) | 151.42 (4.54) | 1.004 |
| 32/1 | 64 | 8192 | 1 | 310.15 (3.28) | 316.57 (2.06) | 342.69 (10.20) | 0.905 |
| 32/1 | 64 | 12160 | 1 | 467.60 (6.26) | 515.73 (5.18) | 529.43 (8.54) | 0.883 |
| 32/1 | 64 | 32768 | 1 | 1386.95 (13.71) | 1396.56 (9.89) | 1393.48 (5.61) | 0.995 |
| 32/1 | 128 | 128 | 1 | 29.37 (1.74) | 29.33 (1.66) | 29.37 (1.52) | 1.000 |
| 32/1 | 128 | 512 | 1 | 30.56 (0.28) | 30.56 (0.19) | 30.52 (0.17) | 1.001 |
| 32/1 | 128 | 1024 | 1 | 56.20 (0.85) | 56.02 (0.77) | 55.87 (0.46) | 1.006 |
| 32/1 | 128 | 2048 | 1 | 85.84 (0.34) | 85.69 (0.38) | 85.48 (1.39) | 1.004 |
| 32/1 | 128 | 4096 | 1 | 167.69 (1.59) | 167.53 (5.25) | 181.25 (4.99) | 0.925 |
| 32/1 | 128 | 8192 | 1 | 327.05 (5.61) | 359.63 (6.57) | 390.63 (24.19) | 0.837 |
| 32/1 | 128 | 12160 | 1 | 486.65 (12.14) | 578.07 (3.54) | 590.64 (12.86) | 0.824 |
| 32/1 | 128 | 32768 | 1 | 1508.80 (7.37) | 1531.48 (3.55) | 1517.32 (11.80) | 0.994 |
| 15/5 | 64 | 513 | 1 | 23.96 (1.66) | 24.08 (1.46) | 23.96 (1.58) | 1.000 |
| 15/5 | 64 | 1025 | 1 | 25.69 (0.24) | 25.65 (0.12) | 25.70 (0.15) | 1.000 |
| 15/5 | 64 | 1985 | 1 | 55.02 (0.40) | 55.18 (0.49) | 54.95 (0.38) | 1.001 |
| 15/5 | 64 | 4096 | 1 | 97.85 (0.76) | 98.10 (0.92) | 97.61 (3.15) | 1.002 |
| 15/5 | 64 | 8192 | 1 | 181.98 (2.15) | 186.49 (12.21) | 206.93 (13.05) | 0.879 |
| 15/5 | 64 | 16384 | 1 | 489.31 (10.31) | 484.97 (12.43) | 496.10 (7.83) | 0.986 |
| 32/8 | 64 | 513 | 1 | 29.71 (2.21) | 29.59 (2.04) | 29.48 (2.06) | 1.008 |
| 32/8 | 64 | 1025 | 1 | 59.22 (1.04) | 58.64 (1.08) | 59.40 (1.21) | 0.997 |
| 32/8 | 64 | 1985 | 1 | 90.56 (3.48) | 91.89 (2.28) | 93.13 (3.82) | 0.972 |
| 32/8 | 64 | 16384 | 1 | 890.54 (8.14) | 894.34 (14.26) | 886.17 (7.27) | 1.005 |
| 32/8 | 128 | 512 | 16 | 341.90 (0.67) | 354.37 (2.32) | 373.15 (9.47) | 0.916 |
| 32/8 | 128 | 2048 | 16 | 1496.47 (8.33) | 1471.77 (14.11) | 1469.48 (9.36) | 1.018 |

## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)

Closed-loop interleaved workload; median over repetitions (IQR in parentheses). The baseline `candle-native` is Candle's llama2.c example cache (`Tensor::cat`, unfused attention): a gain here mostly reflects kernel fusion on a launch-bound 15M model, not paging. Memory columns are block bookkeeping, not measured device memory.

| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms (queue-incl.) | prompt computed / cached | KV peak / alloc (MiB) | outputs = native |
|---|---|---:|---:|---:|---|---|:---:|
| gather_shared-prefix_c1 | candle-native | 317.2 (6.6) | 2.981 | 1195.8 | 1388 / 0 | 1.78 / 1.78 | yes |
| gather_shared-prefix_c1 | kvcachex | 295.1 (3.6) | 3.282 | 1308.2 | 1388 / 0 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex-prefix | 297.6 (2.5) | 3.276 | 1293.7 | 428 / 960 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex / native tok/s | 0.930× | | | | | |
| gather_shared-prefix_c4 | candle-native | 319.9 (17.8) | 12.059 | 1211.3 | 1388 / 0 | 7.05 / 7.05 | yes |
| gather_shared-prefix_c4 | kvcachex | 294.6 (5.0) | 13.027 | 1297.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex-prefix | 298.8 (16.5) | 13.034 | 1277.7 | 300 / 1088 | 5.06 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex / native tok/s | 0.921× | | | | | |
| gather_unique_c1 | candle-native | 322.9 (1.5) | 2.972 | 1191.4 | 1586 / 0 | 1.95 / 1.95 | yes |
| gather_unique_c1 | kvcachex | 292.9 (1.0) | 3.278 | 1318.3 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex-prefix | 293.1 (3.5) | 3.278 | 1310.1 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex / native tok/s | 0.907× | | | | | |
| gather_unique_c4 | candle-native | 316.6 (2.1) | 12.172 | 1212.0 | 1586 / 0 | 7.71 / 7.71 | yes |
| gather_unique_c4 | kvcachex | 294.8 (1.1) | 13.196 | 1307.7 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex-prefix | 294.5 (3.8) | 13.213 | 1315.3 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex / native tok/s | 0.931× | | | | | |
| paged_shared-prefix_c1 | candle-native | 326.6 (3.6) | 2.941 | 1182.8 | 1388 / 0 | 1.78 / 1.78 | yes |
| paged_shared-prefix_c1 | kvcachex | 418.5 (5.1) | 2.258 | 915.6 | 1388 / 0 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex-prefix | 427.6 (5.7) | 2.260 | 900.0 | 428 / 960 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex / native tok/s | 1.281× | | | | | |
| paged_shared-prefix_c4 | candle-native | 313.2 (2.6) | 12.328 | 1232.6 | 1388 / 0 | 7.05 / 7.05 | yes |
| paged_shared-prefix_c4 | kvcachex | 413.2 (1.6) | 9.303 | 934.2 | 1388 / 0 | 7.59 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex-prefix | 421.0 (3.8) | 9.359 | 920.2 | 300 / 1088 | 5.06 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex / native tok/s | 1.319× | | | | | |
| paged_unique_c1 | candle-native | 321.6 (2.3) | 2.976 | 1206.9 | 1586 / 0 | 1.95 / 1.95 | yes |
| paged_unique_c1 | kvcachex | 418.9 (7.2) | 2.277 | 923.4 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex-prefix | 410.3 (4.9) | 2.305 | 946.2 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex / native tok/s | 1.303× | | | | | |
| paged_unique_c4 | candle-native | 315.0 (2.8) | 12.272 | 1224.6 | 1586 / 0 | 7.71 / 7.71 | yes |
| paged_unique_c4 | kvcachex | 409.3 (3.1) | 9.259 | 930.4 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex-prefix | 416.9 (2.9) | 9.216 | 923.3 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex / native tok/s | 1.299× | | | | | |

Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU is one data point; compare across sessions before drawing conclusions.
