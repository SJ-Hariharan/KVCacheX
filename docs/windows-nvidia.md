# Validating KVCacheX on Windows with an NVIDIA GPU (PowerShell)

**Status: instructions only.** None of these commands has been run on Windows, by the author or anyone else.
The author's machine is an Apple M1 without CUDA. What *has* been checked: the CPU suites pass on macOS
and (in CI) Linux, and every CUDA code path type-checks with a stand-in `nvcc` on macOS. One earlier author run
on a Linux Tesla T4 (Kaggle/Colab) covered storage, the f32 paged-attention kernel and the Candle CUDA path.
The host-tier-over-CUDA test added on 2026-12-01 has **never** run on a GPU. Report what you see, including
failures.

The Linux runbook is [GPU_VALIDATION.md](../GPU_VALIDATION.md). A native PowerShell runner is provided at `scripts/run_lab_validation.ps1`; the paired revisit benchmark is `scripts/kv_variants_revisit_bench.ps1`. These scripts have been inspected on macOS but not executed on Windows. The acceptance run on Windows is still pending lab verification.

## 1. Requirements

| item | version | check |
|---|---|---|
| Windows | 10 22H2 or 11, x64 | `winver` |
| NVIDIA GPU | compute capability ≥ 5.0 (Maxwell or newer); tested design target sm_75 (T4) and newer | `nvidia-smi --query-gpu=name,compute_cap --format=csv` |
| NVIDIA driver | R525+ for CUDA 12.x, R580+ for CUDA 13.x; its "CUDA Version" must be ≥ the toolkit release | `nvidia-smi` |
| CUDA toolkit | 12.0 – 13.4 (cudarc 0.19.10 accepts at most 13.4). Needed for `nvcc` (Candle kernels) and NVRTC (paged-attention kernel) | `nvcc --version` |
| Visual Studio 2022 Build Tools | "Desktop development with C++" workload (MSVC + Windows SDK). Rust's MSVC target links with it, and `nvcc` uses `cl.exe` as its host compiler | `where.exe cl` inside a *Developer PowerShell* |
| Rust | rustup, target `x86_64-pc-windows-msvc`; the toolchain in `rust-toolchain.toml` (1.99.1) installs on first use | `rustc -vV` |
| Git, Python 3 | any recent | `git --version`, `py -3 --version` |

## 2. Environment (Developer PowerShell for VS 2022)

```powershell
# The CUDA installer sets CUDA_PATH; make sure its bin is on PATH (nvcc.exe, nvrtc64_*.dll, cudart64_*.dll).
$env:CUDA_PATH
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
nvidia-smi
nvcc --version
where.exe cl                               # must print a path; otherwise open a Developer PowerShell
# Candle builds kernels for one architecture: your GPU's compute capability without the dot.
$cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim().Replace('.', '')
$env:CUDA_COMPUTE_CAP = $cap
# The driver library nvcuda.dll lives in System32 (installed with the driver); cudarc loads it at run time.
Test-Path "$env:SystemRoot\System32\nvcuda.dll"
```

If `nvrtc64_*.dll` cannot be found at run time, the paged-attention kernel tests fail with a load error.
Add `$env:CUDA_PATH\bin` to PATH, as above. On CUDA 13 the DLLs are under `bin\x64`.

## 3. Get the code

```powershell
git clone https://github.com/SJ-Hariharan/KVCacheX.git
cd KVCacheX
git checkout kvx/coherent-system          # or the commit you were asked to test
git rev-parse HEAD
```

## 4. CPU checks (no GPU needed)

```powershell
cargo test --locked --workspace --release
cargo test --locked -p kvcachex --release --features degenerate-hash
cd integrations\candle
cargo test --locked --release
cargo test --locked --release -p kvx-paged-attention --features standalone
cd ..\..
```

## 5. Model files (needed for real-model tests and benchmarks)

`scripts/fetch_tiny_models.ps1` downloads both pinned files and validates their SHA-256 values into
`integrations\candle\models\`.

```powershell
.\scripts\fetch_tiny_models.ps1
```

## 6. GPU correctness

For the short first-hour sequence, run this in Developer PowerShell after fetching model files above. Every step gets its own log and exit code under a new timestamped `results\gpu-validation\` directory, and later steps still run after a failure. The first test is the randomized CUDA host-tier check.

```powershell
$env:CUDA_COMPUTE_CAP = "75"  # replace with your GPU capability (e.g. 86)
$env:KVX_CUDA_DEVICE = "0"
.\scripts\run_lab_validation.ps1 -Device $env:KVX_CUDA_DEVICE
```


Every GPU test **fails, never skips**, when no device is usable.

```powershell
# CUDA storage: integrity, D2D copy-on-write, ordering, randomized model check, host tier over CUDA (new)
cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1
cargo run --locked --release -p kvx --features cuda -- gpu-info

cd integrations\candle
# Paged-attention kernel vs the CPU reference (MHA/GQA/MQA, block boundaries, max context)
cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1
# Candle model on CUDA with KVCacheX storage: paged kernel and gather vs Candle's native CUDA cache
cargo test --locked --release --features cuda --test gpu -- --test-threads=1
cargo test --locked --release --features cuda --test gpu -- --ignored --test-threads=1   # real model
cd ..\..
```

## 7. Benchmarks

```powershell
New-Item -ItemType Directory -Force results\gpu-validation\windows | Out-Null
cargo run --locked --release -p kvx --features cuda -- gpu-bench --rounds 5 --json results\gpu-validation\windows\storage.json
cd integrations\candle
cargo run --locked --release -p kvx-paged-attention --features standalone --bin kvx-attn-bench -- --rounds 7 --json ..\..\results\gpu-validation\windows\attention.json
foreach ($att in 'paged', 'gather') {
  cargo run --locked --release --features cuda --bin kvx-candle -- bench --device cuda --attention $att --workload shared-prefix --concurrency 4 --reps 5 --json "..\..\results\gpu-validation\windows\e2e_$att.json"
}
# Host tier over CUDA under memory pressure (D2H offload / H2D restore), untested so far
cargo run --locked --release --features cuda --bin kvx-candle -- bench --device cuda --workload revisit --concurrency 4 --requests 24 --kv-blocks min --host-tier 64 --reps 5 --json ..\..\results\gpu-validation\windows\offload_tier64.json
cd ..\..
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv > results\gpu-validation\windows\gpu.csv
```

Never overwrite an earlier JSON: the benchmark refuses to. Use a new directory for each run.

## 8. Known gaps on this path

- CUDA storage and the split-K kernels support f32, f16 and int8, but the `kvx-candle` engine used here runs f32 on
  CUDA only: it rejects `--kv-format f16|bf16|int8` with an error.
- The host tier uses pageable host memory and synchronous copies. Pinned memory and asynchronous prefetch
  are not implemented, so there is nothing to compare against pageable memory yet.
- WSL2: CUDA on WSL2 works with the Windows driver (no Linux driver inside WSL). Follow the Linux runbook
  [GPU_VALIDATION.md](../GPU_VALIDATION.md) inside WSL2 Ubuntu, with the CUDA toolkit for WSL
  (`cuda-toolkit-12-x`, **not** the `cuda` meta-package, which would install a Linux driver). Also untested.

## 9. Sending results back

Commit `results\gpu-validation\windows\` plus the full console output of each command (redirect with
`*> log.txt`) on a branch, and open a pull request against the branch you tested. Include `rustc -vV`,
`nvcc --version` and `nvidia-smi` output.
