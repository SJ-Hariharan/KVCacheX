# KVCacheX: a tour of the code

The two parts worth reading first: the block pool's invariants (`crates/kvcachex/src/pool.rs`, used by `manager.rs`) and the split-K softmax
merge in the CUDA kernel (`integrations/candle/paged-attention/src/kernel_splitk.cu`).

## 1. The block pool

The KV cache is cut into fixed-size **blocks** of `block_size` token slots (a sequence's last
block may be only partly filled; it still takes a whole block). A sequence owns a
**block table**: the list of block ids that hold its positions in order (position `p` lives in
block `table[p / block_size]`, slot `p % block_size`). The pool hands blocks out and takes them
back; the storage layer (CPU or CUDA) only ever sees block indices.

**Reference counts.** Every block has `ref_count` = the number of sequences whose table contains
it. `alloc_fresh` sets it to 1, `incref` adds one (prefix hit or `fork`), `decref` removes one.
`decref` asserts the count is above zero (a double free panics) and that the handle's
`generation` matches (`BlockId` carries a `u32` generation bumped with `wrapping_add` each time
the index is handed out fresh, so a handle kept after its block was reused is detected rather
than silently accepted, short of 2^32 reuses of the same block).

**The free queue.** Every block with `ref_count == 0`, and no other block, is in one intrusive
doubly linked queue (`prev`/`next` stored in the block's metadata, O(1) unlink). When a block's
count drops to zero (`decref`, pool.rs):
- if it holds no cached content it goes to the **head** (reuse first, nothing is lost);
- if it is a cached prefix block it goes to the **tail** (kept as long as possible).
`alloc_fresh` always takes the head, so clean (uncached) blocks are used before cached ones, and
cached blocks are evicted in least-recently-**freed** order (the order they became free, not the
order they were last looked up). Evicting = unregistering from the prefix index.

**Exact prefix matching (hash chain).** When a block is full and its KV is computed
(`mark_computed`), the manager registers it under `(namespace, parent_cid, tokens)`, where
`parent_cid` is the content id of the previous block in the sequence (the root is cid 0) and
`namespace` separates models/tenants. Registration gives it a fresh `cid` from a `u64` counter
that only increases, so cids are not reused in practice.
`lookup` hashes those three fields, walks the bucket, and accepts a block only if the namespace,
the parent cid **and every token** match exactly (pool.rs). A parent cid names one
exact earlier prefix (two blocks share a cid only if both hold the same tokens after the same prefix), so a match at block `i` means (by induction from the root) that all `i` blocks
before it match too. The hash only picks the bucket, so a collision can cost time, never
correctness; the `degenerate-hash` test feature forces every hash equal to prove it.

**Admission is all-or-nothing.** `create_sequence` (manager.rs) first counts how many
free-queue blocks it needs: `total - hits + revive`, i.e. the blocks with no prefix hit plus the
hits whose count is 0 (they sit in the free queue and reviving them takes them out). If that
exceeds `num_free` it returns `OutOfBlocks` before touching any block (only the lookup and
failure counters have moved). Otherwise it increfs the hits **first**, so allocating the fresh blocks cannot evict
the very blocks it just matched.

**Copy-on-write.** Full, computed blocks are never written again, so sharing them is safe.
The only shared block that can be written is a **partial tail** (in practice shared by `fork`).
Before appending a non-empty slice, `append_tokens` checks whether the tail is partial and has
`ref_count > 1` (manager.rs); if
so it takes a fresh block, decrefs the old one, and returns a `BlockCopy { src, dst, slots }`
that the storage must perform before any other call to the manager (manager.rs): the old block may be reused after that.

**Release.** `release` decrefs the table tail-first, so the deepest (least reusable) blocks of a
request are evicted before its shared prefix.

`check_invariants` (pool.rs) is a test hook; the property, concurrency and GPU tests call
it at chosen points (e.g. `tests/baseline_props.rs`) to verify: free queue = exactly the zero-count blocks, links and counters consistent, every cached
block's hash matches its stored tokens and is reachable from its bucket, and no index entry
points at an uncached block.

## 2. The split-K softmax merge

Decode attention for one query: `out = sum_t softmax(s)_t * V_t`, with `s_t = scale * q . K_t`.
One thread block per head leaves most of the GPU idle at decode, so split-K cuts positions
`0..=pos` into `splits` chunks; each chunk is a thread block.

Inside a chunk the block's 4 warps take positions in turn (`t = start + warp`, step 4,
kernel_splitk.cu), and each warp keeps its own **online softmax**: running max `m`, running sum
`l = sum exp(s - m)`, running vector `acc = sum exp(s - m) * V`. For a new score `s`
(kernel_splitk.cu): `m_new = max(m, s)`, `corr = exp(m - m_new)`,
`l = l * corr + exp(s - m_new)`, `acc = acc * corr + exp(s - m_new) * V`.
Rescaling by `corr` keeps every exponent `<= 0`, so nothing overflows and no score array is
stored.

Partials are merged twice the same way, first the 4 warps of a block in shared memory, then
the splits in `kvx_splitk_combine_f32`. Given partials `(m_i, l_i, acc_i)`:
`M = max_i m_i`, `w_i = exp(m_i - M)`, `L = sum_i w_i * l_i`, `out = (sum_i w_i * acc_i) / L`.
The formula is algebraically exact, not an approximation: each partial is a sum of
`exp(s - m_i)` terms and `w_i` re-expresses them relative to the global max. (In floating point
the different summation order still rounds differently, so results match a one-pass softmax to
rounding, not bit for bit.) A partial that saw no positions has
`m_i = -inf`; `kvx_sk_weight` returns weight 0 for it instead of computing `exp(-inf - (-inf))`
= NaN (kernel_splitk.cu).
