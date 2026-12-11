# KVCacheX walkthrough (study notes)

Two pieces to understand well enough to whiteboard: the block pool's invariants
(`crates/kvcachex/src/pool.rs`, used by `manager.rs`) and the split-K softmax merge in the CUDA
kernel (`integrations/candle/paged-attention/src/kernel_splitk.cu`). Line references are to the
`kvx/release-v0.2` branch.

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
count drops to zero (`decref`, pool.rs:315-320):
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
the parent cid **and every token** match exactly (pool.rs:385-389). Because the parent cid names one
exact earlier block, a match at block `i` means (by induction from the root) that all `i` blocks
before it match too. The hash only picks the bucket, so a collision can cost time, never
correctness; the `degenerate-hash` test feature forces every hash equal to prove it.

**Admission is all-or-nothing.** `create_sequence` (manager.rs:294-305) first counts how many
free-queue blocks it needs: `total - hits + revive`, i.e. the blocks with no prefix hit plus the
hits whose count is 0 (they sit in the free queue and reviving them takes them out). If that
exceeds `num_free` it returns `OutOfBlocks` before touching any block (only the lookup and
failure counters have moved). Otherwise it increfs the hits **first**, so allocating the fresh blocks cannot evict
the very blocks it just matched.

**Copy-on-write.** Full, computed blocks are never written again, so sharing them is safe.
The only shared block that can be written is a **partial tail** (in practice shared by `fork`).
Before appending a non-empty slice, `append_tokens` checks whether the tail is partial and has
`ref_count > 1` (manager.rs:359-363); if
so it takes a fresh block, decrefs the old one, and returns a `BlockCopy { src, dst, slots }`
that the storage must perform before writing (manager.rs:364-384).

**Release.** `release` decrefs the table tail-first, so the deepest (least reusable) blocks of a
request are evicted before its shared prefix.

`check_invariants` (pool.rs:492) is a test hook; the property, concurrency and GPU tests call
it at chosen points (e.g. `tests/baseline_props.rs:46`) to verify: free queue = exactly the zero-count blocks, links and counters consistent, every cached
block's hash matches its stored tokens and is reachable from its bucket, and no index entry
points at an uncached block.

## 2. The split-K softmax merge

Decode attention for one query: `out = sum_t softmax(s)_t * V_t`, with `s_t = scale * q . K_t`.
One thread block per head leaves most of the GPU idle at decode, so split-K cuts positions
`0..=pos` into `splits` chunks; each chunk is a thread block.

Inside a chunk the block's 4 warps take positions in turn (`t = start + warp`, step 4,
kernel_splitk.cu:97), and each warp keeps its own **online softmax**: running max `m`, running sum
`l = sum exp(s - m)`, running vector `acc = sum exp(s - m) * V`. For a new score `s`
(kernel_splitk.cu:123-131): `m_new = max(m, s)`, `corr = exp(m - m_new)`,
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
= NaN (kernel_splitk.cu:32-34).

## 3. Probe questions (short answers)

1. *Why can a hash collision never make two requests share the wrong KV?* Lookup compares
   namespace, parent cid and all tokens exactly; the hash only selects the bucket.
2. *Why does matching block `i` imply the whole prefix matches?* `parent_cid` identifies one
   exact registered predecessor, inductively back to the root (cid 0).
3. *Why must cids not be reused?* A reused cid could make a new block look like the parent of
   an old chain; a monotonic `u64` counter keeps every chain unambiguous.
4. *What is the generation in `BlockId` for?* Detecting a stale handle to a block that was freed
   and handed out again (`decref` asserts it).
5. *Why put clean free blocks at the head and cached ones at the tail?* Allocation reuses
   blocks with nothing worth keeping first and evicts cached prefixes least-recently-freed first.
6. *Why incref the prefix hits before allocating fresh blocks?* A free cached hit sits in the
   free queue; allocating first could evict it.
7. *When does copy-on-write happen?* Only when appending tokens to a partial tail block whose
   ref count is above 1 (normally after a fork); full computed blocks are immutable.
8. *In the split-K merge, why multiply by `exp(m_i - M)` and what if a split is empty?* It
   rescales each partial's sums to the global max (exact merge); an empty split has
   `m = -inf` and gets weight 0, avoiding NaN.

## 4. A change you could make yourself

Add a field `cow_copied_slots: u64` to `Counters` (stats.rs) and, in `append_tokens`
(manager.rs), add each returned `BlockCopy`'s `slots` to it; `stats()` already exposes
`Counters` through `CacheStats.counters`. Then extend the fork/COW test (manager.rs:757 or
`tests/read_runs.rs:119`) to assert it equals the partial tail length after one fork + append.
Run `cargo test --workspace --release` and check `check_invariants` still passes.
