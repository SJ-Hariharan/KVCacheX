# KV formats implementation report

**Status: partial; the requested f16/int8 fused-attention work is not complete.** No commit was made.

## Files changed

- `crates/kvcachex/src/storage/cuda.rs`: added CUDA buffer and device-pool enums, F32/F16/int8
  constructors, byte accounting, typed pool access, F16 device-to-device slot writes, host F16
  encode/decode, int8 host quantize/dequantize using the CPU codec, and payload/scale D2D block copies.
- `crates/kvcachex/src/storage/format.rs`: exposed pure F16 encode/decode helpers using the existing
  binary16 codec.
- `crates/kvcachex/src/storage/quant.rs`: made the CPU quantize/dequantize helpers crate-visible
  so CUDA host transfers reuse the same rounding behavior.
- `integrations/candle/src/cuda.rs`, `integrations/candle/tests/gpu.rs`: made the existing f32
  `device_buffer()` callers handle its `Option` result.
- `README.md`, `CHANGELOG.md`: describe the partial CUDA storage support and pending fused attention.

## Design decisions and limitations

- `CudaKvFormat` remains separate from `StorageFormat`: int8 needs an auxiliary scale buffer.
- `device_buffer()` returns `None` for F16 and int8. `device_pool()` exposes their typed buffers.
- F16 host writes use the existing checked codec and therefore reject finite values that round to
  infinity. Int8 host writes reject NaN/infinity before transfer and quantize immediately with the
  existing `int8-absmax-token-head` rounding rule.
- `KvStorage::format()` cannot represent CUDA int8 because `StorageFormat` has no int8 variant; for
  CUDA int8 it reports F32. Callers that need the physical CUDA representation must use
  `cuda_format()`.
- **Not implemented:** format-aware split-K launch and fused F16/int8 loads; device-resident int8
  write kernel; format-aware safe pool reference API; matching f16/int8 GPU tests; f16/int8 split-K
  and write-kernel emulation and the requested dated emulation log. The attention kernels remain
  f32-only. The requested user-visible task is therefore incomplete.

## Checks run

- `cargo test --offline --workspace` — passed: `kvcachex` 73 unit tests, 3 baseline property tests,
  1 concurrency test, 5 model-based tests, 3 read-runs tests, `kvx` 12 unit tests and 3 CLI tests;
  doc tests 3 passed. The GPU integration test binary ran 0 tests without the CUDA feature.
- `cargo clippy --offline --workspace --all-targets -- -D warnings` — passed.
- `(cd integrations/candle/paged-attention && cargo test --offline --features standalone)` — passed:
  9 unit tests, 1 layout test, and 0 GPU tests without `gpu-tests`.
- `bash integrations/candle/paged-attention/emu/run_emu.sh` — was still running when this report was
  written. It runs the existing f32-only emulation and does not cover new formats. Final result and
  elapsed time must be added after completion.
- CUDA storage clippy with the brief's stand-in nvcc command — passed after correcting CUDA storage
  types and copy paths.
- Candle CUDA-feature clippy with the brief's stand-in nvcc command — passed before the final
  `copy_block` implementation change; rerun after that change for a final result.
- No GPU execution or GPU validation was performed.

## T4 validation still required

The new-format GPU tests requested by the brief have not been added yet, so they cannot be named or
run. Once implemented, run the complete `crates/kvcachex/tests/gpu.rs` suite (including F16/int8
host transfer, device writes, copy-on-write, and byte-accounting cases), the complete
`integrations/candle/paged-attention/tests/kernel_gpu.rs` suite (including split-K F16/int8 cases),
and the new device int8 write-kernel bit-exact codec tests on a Kaggle T4. The currently existing
test functions are listed by `cargo test -- --list` in those two crates; none currently exercises
the new formats.
