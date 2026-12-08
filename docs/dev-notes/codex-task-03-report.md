# Codex task 03 report (read-only review, 2026-12-08), verbatim

Claude verified the P2 finding by reading the kernel and fixed it (64-bit split bounds in
`kernel_splitk.cu` plus `SPLITK_MAX_POSITIONS` = 2^31 on the host); emulation re-run: 301/301.
## Findings

### P2 — Split end can wrap at the `u32` limit

[integrations/candle/paged-attention/src/kernel_splitk.cu](/Users/hariharan/Desktop/claude/kvcachex/integrations/candle/paged-attention/src/kernel_splitk.cu:70)

`start + chunk` is computed as `unsigned int`. A valid call with `positions = UINT32_MAX` and `chunk = 64` makes the final split’s `start + chunk` wrap to zero, so that split processes no positions and attention omits the end of the sequence. This needs a very large pool, but the host accepts `positions` up to the `u32` limit.

**Suggested fix:** compute `start` and `end` in `unsigned long long`, then clamp `end` to `len` before iterating.

No P0 or P1 findings.

## Checked and found correct

- The host checks pool size, layer, head counts, query/output lengths, table coverage and block IDs, and the split kernel’s head-dimension limit. The query range and table prefix cover the positions read, including for `n > 1`.
- For head dimensions not divisible by 32, loads and shared-memory writes are guarded by `d < head_dim`; the merge reads only valid dimensions. With `hpb < 4`, inactive groups are excluded from merge work.
- Empty splits initialize `m` to `-inf`, `l` and accumulators to zero, and write their partials. The merge assigns them zero weight. The split-kernel loop and shuffle are warp-uniform; all 32 lanes reach each full-mask shuffle.
- Shared-memory values read by the merge are written for every active warp and group before the block-wide barrier.
- The host’s split grid checks the CUDA `grid.y` limit. Launch argument order and scalar types match both kernel signatures. Scratch buffers are passed on the one-split path, output is mutably reborrowed for the second launch, and stream ordering sequences the launches.
- `plan_split_k` produces a positive chunk and split count covering the requested positions; its head grouping is a divisor of the GQA group size. The PTX cache keys on source pointer identity and architecture; the two included static sources have distinct storage.
- The emulator runs the kernel source with block and warp barriers and checks math/indexing against a dense oracle. It is useful evidence for those behaviors, but does not validate NVRTC compilation, CUDA memory-model details, or GPU launch semantics.
- GPU tests cover several head/group configurations, head dimensions, chunkings, prefill, long contexts, numerical edge cases, reference agreement, and rejection above the head-dimension limit. They do not exercise near-`u32` positions, so they would not catch the overflow finding.
