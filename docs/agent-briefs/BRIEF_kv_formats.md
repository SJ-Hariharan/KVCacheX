# Brief: f16 and int8 KV storage on CUDA, with fused dequantization in split-K attention

You are working in a git worktree of KVCacheX (Rust paged KV-cache library) on branch
`kvx/v0.3-kv-formats`, based on `main` (f5d4523). Do NOT commit (your sandbox cannot write git
metadata; the lead engineer commits). Do not touch files outside this worktree except build
output under the CARGO_TARGET_DIR given below.

## Why

KVCacheX's CUDA storage (`crates/kvcachex/src/storage/cuda.rs`, `CudaKvStorage`) holds K/V only as
`f32` (one `CudaSlice<f32>`). The downstream runtime (MiniInfer) keeps its own contiguous cache in
f16 on CUDA, so today the paged/prefix-sharing path on a GPU uses **2x the memory** of the
non-paged path, which defeats the point of paging for long contexts. We need f16 (half) and int8
(quarter + scales) device formats, and the split-K paged-attention kernel must read them with
dequantization fused into its loads (no dequantized copy of the pool).

## Existing pieces to reuse (read them first)

- `crates/kvcachex/src/storage/format.rs`: `StorageFormat` (F32/F16/BF16) and the host f16/bf16
  codec (`encode`/`decode`). The CPU storage (`storage/cpu.rs`) already supports F16/BF16.
- `crates/kvcachex/src/storage/quant.rs`: CPU int8 codec `int8-absmax-token-head`: per
  (block, layer, K/V plane, slot, kv head) vector of `head_dim` values -> `head_dim` i8 + one f32
  scale `s = max|x| / 127`, value = q * s; s = 0 and q = 0 for an all-zero vector; non-finite input
  is rejected (`StorageError::Unrepresentable`). Reuse its exact rounding rule (read the code: it
  matters for bit-exact tests). The CUDA int8 format is this codec **without** the f32 residual
  staging (every write quantized immediately, i.e. `residual_blocks = 0` semantics).
- `crates/kvcachex/src/storage/mod.rs`: `KvStorage` trait, `BlockLayout` (element order of the
  pool: block, layer, K/V plane, slot, kv head, head_dim).
- `integrations/candle/paged-attention/`: crate `kvx-paged-attention`. `src/kernel_splitk.cu` is the
  split-K kernel (f32) + `kvx_splitk_combine_f32`; `src/lib.rs` is its validating safe API
  (`PagedAttention`, `PoolLayout`, `Query`, NVRTC compile at run time); `src/kernel.cu` is the
  reference kernel (keep it f32-only, it is the oracle). `emu/` compiles the `.cu` source as C++
  on the CPU with `emu/cuda_emu.hpp` and checks it against a dense reference (`emu/run_emu.sh`).
  `tests/kernel_gpu.rs` are GPU tests (run later on a Kaggle T4; must compile here).
- `crates/kvcachex/tests/gpu.rs`: GPU tests of the CUDA storage (must compile here).

## What to build

1. **`CudaKvStorage` formats.** Internally an enum of buffers: `F32(CudaSlice<f32>)`,
   `F16(CudaSlice<u16>)` (IEEE binary16 codes, same codec as `format.rs`), and
   `Int8 { q: CudaSlice<i8>, scales: CudaSlice<f32> }` with `q` in the f32 element order and one
   scale per `head_dim` elements (scale index = element index / head_dim). Add a device format type
   (e.g. `CudaKvFormat::{F32, F16, Int8}` or extend `StorageFormat` if cleaner; keep existing
   public API working, `new`/`on_stream` stay f32). Constructors `new_with_format` and
   `on_stream_with_format`. `storage_bytes`/`device_bytes` report the real bytes (payload + scales).
   - Host trait methods (`write_slots`, `read_slots_into`, `copy_block`, `synchronize`) work for
     every format: encode on the host before H2D, decode after D2H, so the host-visible semantics
     equal the CPU storage with the same codec. `copy_block` copies payload **and** scales D2D.
     Put the host codec in pure functions with CPU unit tests (no GPU needed).
   - Device-to-device writes: keep `write_slots_from_device` (f32 format only; clear error for other
     formats); add `write_slots_from_device_f16(&CudaView<u16>, &CudaView<u16>)` (F16 format, plain
     D2D copy). Int8 device writes go through the kernel in step 2.
   - Replace raw buffer access for kernels with something like
     `fn device_pool(&self) -> DevicePool<'_>` (`F32(&CudaSlice<f32>)`, `F16(&CudaSlice<u16>)`,
     `Int8 { q, scales }`); keep `device_buffer()` for f32 (document that it errors/returns None for
     other formats; choose the least surprising signature and update all callers in the repo).
2. **Kernels (kvx-paged-attention).**
   - Split-K kernel for each element type with dequantization in registers at load time:
     f32 (existing kernel's numerics must stay bit-identical), f16 (16-bit loads, convert with
     `__half2float`; avoid needing `cuda_fp16.h` if NVRTC include paths are a problem: a manual
     half->float bit conversion is fine), int8 (8-bit loads, multiply by the slot's scale for that
     kv head; load the scale once per position per warp). Use templates or macros so the three
     share one body. The combine kernel is unchanged.
   - Write kernels for device-resident inputs: given f32 K and V rows for `n` consecutive positions
     `[n, kv_heads * head_dim]` starting at absolute position `pos`, the sequence's block table and a
     layer, write them into an F16 pool (round-to-nearest-even, same as the host codec) or an Int8
     pool (absmax per (position, kv head), same rounding as quant.rs; the host-side codec and the
     kernel must agree **bit-exactly** on q and scale for finite inputs). One launch for K and V.
   - Safe Rust API in `src/lib.rs`: a pool reference enum (f32 / f16 / int8 views + `PoolLayout`)
     accepted by the split-K entry point and by the new write entry points, with the same level of
     index validation as the existing f32 path (every index the kernel can form must be checked on
     the host; keep `unsafe` confined to the launch sites with SAFETY comments like the existing
     ones). The reference algorithm stays f32-only: requesting it on a non-f32 pool is an error.
   - Keep `Algorithm::Reference` as the library default; keep all defaults f32.
3. **Tests.**
   - CPU unit tests for the host codecs (f16 round trip incl. subnormals/inf policy as format.rs
     defines; int8 identical to quant.rs for random vectors, zero vectors, and rejection of NaN/inf).
   - Emulation (`emu/`): extend `emu_splitk.cpp` (or add `emu_formats.cpp` + a line in
     `run_emu.sh`) so the f16 and int8 split-K kernels run against a dense reference computed from
     the **decoded** values (the same tolerance the f32 cases use; do not loosen it), across the
     existing case grid (GQA groups, head dims 64/128, splits, block sizes, context lengths up to at
     least 4096 and one case > 32768). Also emulate the write kernels and check them bit-exactly
     against the host codec. Record the run in `emu/emulation-<date>.txt` like the existing file.
   - GPU tests: extend `tests/kernel_gpu.rs` and `crates/kvcachex/tests/gpu.rs` with f16/int8
     cases (they only compile here; they run later on a T4). Model them on the existing f32 tests.
4. **Docs.** Update the crate READMEs / module docs that say "f32-only" to state exactly what is
   implemented and that GPU execution of the new formats is pending (not yet run on a GPU).
   Add an entry to `CHANGELOG.md` under an "Unreleased" heading. No performance claims.

## Commands (all must pass before you finish)

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
export CARGO_HOME=/Users/hariharan/Desktop/claude/kvcachex/.cargo-home
export CARGO_TARGET_DIR=/Users/hariharan/Desktop/claude/kvcachex-v03/target
cargo test --offline --workspace                     # CPU
cargo clippy --offline --workspace --all-targets -- -D warnings
(cd integrations/candle/paged-attention && cargo test --offline --features standalone)
bash integrations/candle/paged-attention/emu/run_emu.sh
# CUDA type-check with the stand-in nvcc (never links or runs anything):
PATH="$PWD/.fake-cuda/bin:$PATH" CUDA_COMPUTE_CAP=75 CUDA_ROOT=$PWD/.fake-cuda/root \
  cargo clippy --offline -p kvcachex --features cuda --all-targets -- -D warnings
(cd integrations/candle && PATH="$PWD/../../.fake-cuda/bin:$PATH" CUDA_COMPUTE_CAP=75 \
  CUDA_ROOT=$PWD/../../.fake-cuda/root cargo clippy --offline --features cuda --all-targets -- -D warnings)
```

Check the workspace layout (`Cargo.toml`, `integrations/candle/Cargo.toml`) for the exact feature
names; in `integrations/` use `--features cuda`, NOT `--all-features` (that enables two cudarc
linking modes at once). If a command above fails on the untouched base already, say so in your
report rather than working around it silently.

## Rules

- Never loosen an existing tolerance or delete/skip an existing test.
- No claims of GPU validation: nothing here can run on a GPU. Say "emulated" or "type-checked".
- If something in this brief is wrong about the code, follow the code and explain in the report.
- Finish with a report in `.agent/REPORT_kv_formats.md`: files changed, design decisions, test
  results (paste the summary lines), anything incomplete or uncertain, and the exact GPU tests
  that must be run on a T4 to validate.
