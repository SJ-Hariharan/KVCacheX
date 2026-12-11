# Codex task 03: adversarial review of the split-K paged-attention kernel (read-only)

Assigned by Claude, 2026-12-08. Repository: `/Users/hariharan/Desktop/claude/kvcachex`, branch
`kvx/splitk-attention` (uncommitted working tree). **Read-only: do not edit any file.** Claude
owns and is editing these files; write your report only to stdout.

## Objective
Find correctness bugs in the new experimental split-K kernel before it ever runs on a GPU.
No NVIDIA GPU is available here, so review is the main defence. It was emulated on CPU
(`emu/run_emu.sh` compiles the .cu source as C++ with OS threads), which checks math and
indexing but not CUDA-specific semantics.

## Files to review
- `integrations/candle/paged-attention/src/kernel_splitk.cu` (new kernels)
- `integrations/candle/paged-attention/src/lib.rs` (`Algorithm`, `plan_split_k`,
  `PagedAttention::with_algorithm`, `forward` validation, `launch_split_k`, SAFETY comments)
- `integrations/candle/paged-attention/tests/kernel_gpu.rs` (new `splitk_*` tests at the end)
- `integrations/candle/paged-attention/src/bin/kvx-attn-bench.rs` (kernel selection)
- `integrations/candle/paged-attention/emu/` (emulator; is it a faithful test?)
- Reference/oracle: `src/kernel.cu`, `src/reference.rs`.

## Check specifically
1. Any out-of-bounds read/write the host validation does not exclude (pool, table, q, out,
   part_acc, part_ml, shared arrays), including head_dim not a multiple of 32, hpb < 4,
   empty splits (start >= len for early causal queries), and n > 1.
2. Warp-shuffle correctness: are all 32 lanes always converged at `__shfl_xor_sync(0xffffffff)`?
   (Loop trip counts depend on `warp`, not lane; `g < hpb` is uniform.)
3. Online-softmax merge: -inf handling (`kvx_sk_weight`), NaN propagation, large-logit and
   large-V behaviour vs the reference kernel; division by l = 0 possible?
4. Shared-memory race: is one `__syncthreads()` enough? Any read of `sm_*` for a (warp, g) that
   was never written?
5. Launch: grid.y limit, argument order/types exactly matching the kernel signature, the
   `splits == 1` path passing scratch buffers, mutable reborrows of `out` across two launches.
6. Rust: `plan_split_k` invariants; PTX cache keyed by source pointer (`std::ptr::eq` on
   `&'static str`): could two sources alias or one source get two keys?
7. Test adequacy: what could still be wrong and pass `tests/kernel_gpu.rs`'s new tests?

## Required report (stdout)
Findings ranked P0 (wrong results / UB) .. P3 (nits), each with file:line, a concrete failing
input, and a suggested fix. Then a list of what you checked and found correct. If you find
nothing at P0/P1, say so explicitly.
