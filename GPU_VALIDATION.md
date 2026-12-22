# KVCacheX GPU validation runbook

This document is for someone with an **NVIDIA GPU** who wants to validate KVCacheX's CUDA code and send
the results back. You do not need to know the codebase. You need a Linux machine with an NVIDIA GPU, about
an hour (most of it compile time), and a GitHub account.

**Short version**

```bash
git clone https://github.com/SJ-Hariharan/KVCacheX.git && cd KVCacheX
git checkout kvx/v0.5-exact                  # the development branch; main is 0.2
./scripts/run_gpu_validation.sh --quick      # correctness only (~15-30 min, mostly builds)
./scripts/run_gpu_validation.sh --full       # correctness + benchmarks (~30-60 min more)
```

Then follow [section 12](#12-submitting-results-back-to-github) to open a pull request with the new
`results/gpu-validation/<run>/` directory.

---

## 1. Purpose

KVCacheX is developed on an Apple M1 Mac, which has no NVIDIA GPU. Everything that runs on a CPU is tested
there and in CI. The following parts can only be checked on NVIDIA hardware, and this runbook checks them:

| part | what is checked |
|---|---|
| CUDA device storage (`CudaKvStorage`) | host↔device and device↔device copies, device-side writes and gathers, copy-on-write block copies, stream ordering, cleanup, error handling. Every value read back is compared with an independently generated expected value. |
| Paged-attention CUDA kernel (`kvx-paged-attention`) | numerical agreement with an independent CPU reference (f64) for MHA/GQA/MQA, many head sizes, block sizes, sequence lengths around block boundaries, prefill and decode, shared prefixes, up to the maximum supported context (12,160), and rejection beyond it. |
| Candle CUDA integration | a real model (`stories15M`, f32) with KVCacheX paged attention on the GPU vs Candle's native CUDA cache, Candle on the CPU, and KVCacheX on the CPU: logits and greedy tokens. |
| Benchmarks | A: storage transfer latency. B: the attention kernel on paged vs contiguous layouts (CUDA events). C: end-to-end tokens/s, latency, prefill work on the small model. |

The project owner validated an earlier version on Colab/Kaggle T4 GPUs. **Your run is the independent
reproduction.** A prepared test is not a passed test: please report failures exactly as they happen.

## 2. Requirements

**Hardware**

* One NVIDIA GPU with compute capability **7.5 or newer** recommended (T4, RTX 20xx/30xx/40xx/50xx, A10,
  A100, L4, H100, …). Only a T4 (7.5) has been used so far. Older GPUs (6.x) may work for the storage and
  kernel tests; Candle's CUDA build has not been tried on them.
* **≥ 4 GB of free GPU memory** (the attention benchmark holds about 1.4 GB at its largest shape; the storage
  tests allocate up to 256 MiB and deliberately ask for twice the GPU's memory once, expecting a clean
  out-of-memory error).
* ~10 GB free disk for builds, 8 GB+ RAM.

**Software**

| what | version | check with |
|---|---|---|
| Linux x86_64 | Ubuntu 22.04/24.04 or similar (WSL2 and Windows are untested) | `uname -a` |
| NVIDIA driver | ≥ 525 for CUDA 12.x, ≥ 580 for CUDA 13.x, **and its "CUDA Version" ≥ your toolkit version** (see below) | `nvidia-smi` |
| CUDA toolkit with `nvcc` and NVRTC | 12.0 – 12.9 or 13.0 – 13.4 (Candle's CUDA build rejects newer; see troubleshooting) | `nvcc --version` |
| C/C++ build tools | gcc/g++, make, pkg-config | `gcc --version` |
| git, curl, python3 (3.8+) | any recent | `git --version` |
| Rust | installed with [rustup](https://rustup.rs); the exact toolchain (1.99.1) is installed automatically from `rust-toolchain.toml` | `rustup --version` |

Install Rust if needed:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none
. "$HOME/.cargo/env"
```

**Driver and toolkit.** The kernel is compiled *at run time* by NVRTC (part of the CUDA toolkit) into PTX,
which the driver then compiles for your GPU. NVIDIA's compatibility guide says applications that compile
device code to PTX need a driver at least as new as the toolkit
([CUDA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)).
So the **"CUDA Version" in the top right of `nvidia-smi` must be ≥ the `release` printed by `nvcc --version`**.
`scripts/gpu_env.py` checks this and prints a warning if it does not hold. Candle's own kernels are built with
`nvcc` at compile time (`CUDA_COMPUTE_CAP` picks the architecture; it is detected with `nvidia-smi` if unset).

## 3. Known limitations (expected behaviour, not bugs)

* The end-to-end Candle engine runs **f32** K/V on CUDA. f16 and int8 are covered by the storage and kernel tests.
* The reference kernel supports at most **12,160 attended positions** per call (one f32 score per position;
  dynamic plus the 512-byte static reduction buffer must fit in 48 KiB of shared memory; the limit was 12,288
  until 2026-12-08, which overflowed by 512 bytes and failed the launch on a T4). The split-K kernel has no such
  limit. Longer contexts are rejected with an error before launch; a test checks this.
* The kernel is a simple reference design: one thread block per (query, head), one launch per sequence per
  layer, no split-K/online softmax, uncoalesced K reads. It is **not** a tuned production kernel.
* Storage uses pageable host memory and one CUDA stream.
* The end-to-end model is tiny (15M parameters, context 256). Its timings are launch-bound and say little
  about large models.

## 4. Getting the exact source

```bash
git clone https://github.com/SJ-Hariharan/KVCacheX.git
cd KVCacheX
git checkout kvx/v0.5-exact
git log -1 --format='%H %s'          # note this commit SHA; the results record it too
```

If the owner sent you a specific commit or tag, check that out instead (`git checkout <sha>`). Do not edit
tracked files before running: the script refuses to run on a modified tree (so results always belong to a
commit) unless you pass `--allow-dirty`.

## 5. Environment checks

```bash
nvidia-smi                           # driver version, "CUDA Version", GPUs
nvcc --version                       # toolkit release; must be <= nvidia-smi's CUDA Version
python3 scripts/gpu_env.py /tmp/env.json && cat /tmp/env.json | head -40
```

`gpu_env.py` lists **every GPU separately** (a 2×16 GB machine is two 16 GB devices, never one 32 GB device),
the driver, toolkit, NVRTC library, Rust, OS, the commit and relevant environment variables (it never records
variables whose names contain TOKEN/SECRET/PASSWORD). It exits non-zero if no NVIDIA GPU is visible.

If `nvcc` is not on `PATH` but the toolkit is installed:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
```

## 6. Setup

Nothing beyond section 2. The first `cargo` command downloads crates (network needed) and installs the pinned
Rust toolchain. The real-model test downloads `stories15M.bin` and `tokenizer.bin` (~61 MB, from
huggingface.co/karpathy/tinyllamas and the llama2.c GitHub repository, SHA-256 verified) into
`integrations/candle/models/` (git-ignored; never commit these files).

On a machine with several GPUs, pick one with `--device N` (it sets `KVX_CUDA_DEVICE` for the tests).

## 7. Test commands

The single entry point runs everything in order and records each step:

```bash
./scripts/run_gpu_validation.sh --quick              # all correctness tests, no benchmarks
./scripts/run_gpu_validation.sh --quick --device 1   # another GPU
./scripts/run_gpu_validation.sh --quick --skip-model # no download; the run is then marked INCOMPLETE
```

What it runs (you can run any line by hand to debug; the script prints each command):

| step | command (from the repository root unless noted) | needs |
|---|---|---|
| environment | `python3 scripts/gpu_env.py RUN/environment.json` | nvidia-smi |
| core-cpu-tests | `cargo test --locked --workspace` | — |
| cuda-storage-tests | `cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1` | driver |
| kvx-gpu-info | `cargo run --locked --release -p kvx --features cuda -- gpu-info` | driver |
| kernel-reference-cpu-tests | in `integrations/candle`: `cargo test --locked --release -p kvx-paged-attention --features standalone` | — |
| kernel-gpu-tests | in `integrations/candle`: `cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1` | driver, NVRTC |
| batch-gpu-tests | in `integrations/candle`: `cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test batch_gpu -- --test-threads=1` | driver, NVRTC |
| candle-cpu-tests | in `integrations/candle`: `cargo test --locked --release` | — |
| candle-cuda-tests | in `integrations/candle`: `cargo test --locked --release --features cuda --test gpu -- --test-threads=1` | nvcc, driver |
| fetch-models | `./scripts/fetch_tiny_models.sh` | network |
| candle-cuda-real-model | in `integrations/candle`: `cargo test --locked --release --features cuda --test gpu -- --ignored --test-threads=1` | model files |

GPU tests **fail** (they never skip) when no usable GPU, driver or NVRTC is found, so a green run means they
really ran on the GPU. The summary additionally fails a step that exits 0 without running any test.

## 8. Benchmark commands

```bash
./scripts/run_gpu_validation.sh --full
```

`--full` runs everything in `--quick`, then:

| benchmark | command | what it measures | timing |
|---|---|---|---|
| **A. storage** | `cargo run --locked --release -p kvx --features cuda -- gpu-bench --rounds 5 --json …` | H2D write, D2H read, D2D copy-on-write, device-side write/gather (1 slot and 1 block plane), allocation of the whole pool; Llama-3-8B geometry, f32, 64 blocks of 16 tokens (256 MiB) | wall clock per op including a stream synchronize; 20 warm-up + 200 reps per round, 5 rounds, CUDA/CPU order alternating |
| **B. attention kernel** | in `integrations/candle`: `cargo run --locked --release -p kvx-paged-attention --features standalone --bin kvx-attn-bench -- --rounds 7 --json …` (`--algos reference,splitk` is the default; `--chunk N` fixes the split size) | each kernel (the f32 reference kernel and the experimental split-K kernel, `kernel_splitk.cu`) on three layouts: shuffled 16-token blocks (`paged_scattered`), in-order blocks (`paged_sequential`), one contiguous block (`contiguous`); MHA 32/32, GQA 32/8, MQA 32/1; head dim 64/128; context 128 … 12,160 (32,768 split-K only); SmolLM2 15/5 and Llama-3.2-1B 32/8 decode shapes; decode and 16-query chunks. Optional dense baseline on the same GPU: `python3 scripts/attn_baseline_torch.py --json …` (PyTorch SDPA, f32 and f16) | CUDA events around 50 back-to-back launches after 10 warm-up launches; 7 rounds with rotated (kernel, layout) order; median and IQR across rounds; every shape/kernel/layout checked against the CPU reference first |
| **C. end to end** | in `integrations/candle`: `cargo run --locked --release --features cuda --bin kvx-candle -- bench --device cuda --attention paged\|gather --workload shared-prefix\|unique --concurrency 1\|4 --reps 5 --json …` | `candle-native` vs `kvcachex` vs `kvcachex-prefix` on stories15M: tokens/s, TTFT (queue-inclusive), prefill latency, inter-token latency, prompt tokens computed vs served from the prefix cache, KV bytes (block bookkeeping), and whether greedy outputs equal Candle's | 1 warm-up + 5 reps per arm, arms interleaved with rotated order in one process; median and IQR |

Fairness notes the owner will apply when reading the results (please do not "fix" them by changing code):

* Benchmark B compares each kernel with **itself** on a dense layout (the cost of block-table traversal)
  and the two kernels with each other on the same layout. It is not a comparison with
  cuBLAS/cuDNN/FlashAttention; `scripts/attn_baseline_torch.py` gives PyTorch SDPA on dense K/V at the same
  shapes for that context.
* The split-K kernel (`Algorithm::SplitK`) first ran on a GPU on 2026-12-09 (Kaggle T4, sm_75, `e30eaca`):
  its `splitk_*` correctness tests passed (kernel suite 14/14), and Benchmark B decode ran 2.1–8.1×
  faster than the reference kernel at 8k–12k positions. These numbers are transcribed; the raw files stayed
  on the VM ([record](results/gpu/kaggle-t4-2026-12-09/README.md)). The split-K correctness tests passed again in
  the formal record at `9baf876` ([results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/benchmark-summary.md)). One GPU model only, so it stays opt-in in
  the library (`Algorithm::default()` is the reference kernel, which is also the test oracle). It was first
  checked on the CPU by compiling its CUDA source as C++ with an emulation of threads, barriers and warp
  shuffles (`integrations/candle/paged-attention/emu/run_emu.sh`).
* Benchmark C's baseline is Candle's llama2.c example cache (`Tensor::cat` + unfused attention). On a 15M model
  that is launch-bound, so a speed-up there mostly measures kernel fusion. An earlier T4 session measured
  1.30–1.34× in this setup; that number is **not** a general GPU speed-up.
* Memory columns in C are KVCacheX block bookkeeping. They are not measured device memory. The old
  "device mem peak" metric read 0.0 for every arm and has been removed.

## 9. Expected output and success criteria

The script prints one line per step (`ok` or `FAILED` with the last log lines) and ends with one of:

```
STATUS: PASS (mode quick)        # exit code 0
STATUS: FAIL (N step(s) failed)  # exit code 1
STATUS: INCOMPLETE (...)         # exit code 3 (--skip-model)
```

Exit code 2 means a prerequisite is missing (nothing was tested).

A run **passes** when every step exits 0 and:

* `cuda-storage-tests`: all 16 tests pass (including device-side property tests);
* `kernel-gpu-tests`: all 14 tests pass. The `--nocapture` output prints the worst error per test; with inputs in
  [-1, 1] the worst absolute errors are expected around 1e-7…1e-5. An element passes when
  `|gpu − ref| ≤ atol + 1e-4·|ref|` with `atol = 1e-5·max(1, √(L/256))` (L = attended positions), and every
  output must be finite (memory the kernel must not read is filled with NaN, so a wrong read shows up);
* `candle-cuda-tests`: all 8 non-ignored tests pass (the real-model test is counted as ignored here and runs in the next step); greedy tokens identical to Candle's native cache, logits within 1e-4;
* `candle-cuda-real-model`: stories15M greedy tokens identical across native CUDA, native CPU, KVCacheX CPU
  and KVCacheX CUDA (64 steps), max |logit difference| vs native CUDA ≤ 1e-4;
* benchmarks (`--full`): every benchmark step exits 0 and every Benchmark C arm reports
  `outputs = native: yes`. There is **no** speed target: slower is a valid result.

## 10. Troubleshooting

| symptom | likely cause | what to do |
|---|---|---|
| `error: required tools not found: nvidia-smi` / `nvidia-smi cannot talk to an NVIDIA driver` | no driver, or inside a container without GPU access | install the NVIDIA driver; for Docker use `--gpus all` |
| `GPU tests were requested … but no usable CUDA device` / `driver library could not be loaded` | `libcuda.so` not found | check `nvidia-smi`; `ldconfig -p \| grep libcuda` |
| kernel tests: `NVRTC compile failed` or `libnvrtc` not found | toolkit libraries not on the loader path | `export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH` |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, `CUDA_ERROR_INVALID_PTX` or a module-load error | toolkit (NVRTC) newer than the driver | upgrade the driver, or use a toolkit ≤ the driver's CUDA version |
| build: `Unsupported cuda toolkit version: 13.5` (or newer) | cudarc 0.19.10 supports toolkits ≤ 13.4 | use a 12.x/13.0–13.4 toolkit; or try `export CUDARC_CUDA_VERSION=13040` and note it in the PR (untested) |
| build: `nvcc --version failed` / `nvcc: not found` | toolkit not on `PATH` | `export PATH=/usr/local/cuda/bin:$PATH` |
| Candle kernel build picks the wrong architecture | no `nvidia-smi` during build, or several GPUs | `export CUDA_COMPUTE_CAP=86` (your GPU's compute capability without the dot) |
| `CUDA_ERROR_OUT_OF_MEMORY` outside the deliberate oversized-allocation test | other processes use the GPU | free the GPU (`nvidia-smi` lists processes), or use another `--device` |
| `the working tree has uncommitted changes` | tracked files were edited | `git status`; revert, or rerun with `--allow-dirty` (recorded in the results) |
| `fetch-models` fails | no internet / Hugging Face blocked | rerun with `--skip-model` (INCOMPLETE) and say so in the PR |
| a test fails | possibly a real bug | do not change the code to make it pass; submit the run as is (section 12) |

Debugging one test: run its command from the table in section 7, adding `-- <test_name> --nocapture`.

## 11. Collecting results

Every run creates a **new** directory and never overwrites an earlier one:

```
results/gpu-validation/<gpu>-<UTC time>-<commit>/
  environment.json        GPUs, driver, toolkit, NVRTC, Rust, OS, commit, git state, env vars
  run-info.txt            mode, options, commit, branch, git status/diff summary
  steps.jsonl             one line per step: command, exit code, seconds, log file
  test-summary.json       overall status, per-step test counts, failing test names, kernel accuracy, real model
  test.log                all test output;   logs/<step>.log  the same per step
  kernel-accuracy.jsonl   per-case max abs/rel error of every kernel test case
  real-model.json         stories15M logit differences and greedy-token agreement
  benchmark-summary.md    human-readable report (environment, tests, accuracy, benchmarks A/B/C)
  benchmark-raw.json      all benchmark data merged (raw samples included)   [--full]
  bench/*.json            each benchmark's own JSON                           [--full]
  benchmark.log           benchmark output                                    [--full]
  uncommitted.patch       only with --allow-dirty
```

Recorded runs in this repository:

| GPU | date (UTC) | commit | mode | status | directory |
|---|---|---|---|---|---|
| Tesla T4 (Kaggle) | 2026-12-20 | `6064bdb` | full | PASS | [`results/gpu-validation/tesla-t4-20261220T174401Z-6064bdb305e7/`](results/gpu-validation/tesla-t4-20261220T174401Z-6064bdb305e7/benchmark-summary.md) (summary, run info and the `bench-formats` log; see its `TRANSFER.md`) |
| Tesla T4 (Kaggle) | 2026-12-11 | `9baf876` | full | PASS | [`results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/`](results/gpu-validation/tesla-t4-20261211T165252Z-9baf8767c4cf/benchmark-summary.md) (all logs; large raw sample files listed by sha256, see its `TRANSFER.md`) |
| Tesla T4 (Kaggle) | 2026-12-09 | `92dd8a0` | full | PASS | [`results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/`](results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/benchmark-summary.md) (summary files only; see its `TRANSFER.md`) |

Open `benchmark-summary.md` and check the status line and the tables. All of these files are small (logs are
plain cargo output); commit the whole directory. Do **not** commit `target/` or `integrations/candle/models/`.

Running `--quick` and `--full` (or the same mode twice, or on another day) produces separate directories. Several
sessions are welcome: reproducibility across sessions is one of the questions.

## 12. Submitting results back to GitHub

Results go through a pull request that the owner reviews. Never push to `main`.

If you have write access to `SJ-Hariharan/KVCacheX`:

```bash
run=results/gpu-validation/<the directory the script printed>
git switch -c gpu-results/$(basename "$run")
git add "$run"                                      # only the run directory
git status                                          # check: nothing else is staged
git commit -m "GPU validation results: $(basename "$run")"
git push -u origin HEAD
gh pr create --base kvx/v0.5-exact --title "GPU validation: $(basename "$run")" \
  --body-file "$run/benchmark-summary.md"           # or open the PR on github.com
```

Without write access, fork the repository on GitHub, then:

```bash
git remote add fork https://github.com/<your-user>/KVCacheX.git
git switch -c gpu-results/$(basename "$run")
git add "$run" && git commit -m "GPU validation results: $(basename "$run")"
git push -u fork HEAD
# open a PR from <your-user>:gpu-results/... into SJ-Hariharan:kvx/v0.5-exact
```

Use your normal GitHub login (`gh auth login` or the browser). No tokens are needed by any script, and
none should be written into files, logs or the PR.

If you had to change something to make the build or a test work, **put that change in a separate commit**
on the same branch with a message explaining why, keep the unmodified failing run directory too, and say so
in the PR description. Do not change thresholds or delete tests.

### Notes for an AI coding agent running this on the GPU machine

* Run `./scripts/run_gpu_validation.sh --quick`, then `--full`. Report the final `STATUS` lines verbatim.
* Do not modify source files, tests, tolerances or scripts to make anything pass. A failing result is a valid
  result; submit it.
* Stage only the new `results/gpu-validation/<run>/` directory, on a new `gpu-results/...` branch; never push
  to `main`, never force-push, never commit credentials, model files or `target/`.
* Open a pull request against `kvx/v0.5-exact`, the branch you tested, and paste the status lines and the
  `benchmark-summary.md` status section into the description.

## Kaggle (optional, secondary)

A Kaggle T4 notebook exists for smoke tests (`docs/kaggle.md`). Kaggle sessions are short-lived and shared, so
they are a compatibility check, not the primary benchmark. Kaggle's "T4 ×2" is **two separate 16 GB GPUs**;
results are per device. TPU accelerators cannot run this CUDA code.
