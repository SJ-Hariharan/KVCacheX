# KVCacheX walkthrough (study notes)

Two pieces to understand well enough to whiteboard: the block pool's invariants
(`crates/kvcachex/src/pool.rs`, used by `manager.rs`) and the split-K softmax merge in the CUDA
kernel (`integrations/candle/paged-attention/src/kernel_splitk.cu`). Line references are to the
`kvx/release-v0.2` branch.

## 1. The block pool

The KV cache is cut into fixed-size **blocks** of `block_size` token slots. A sequence owns a
**block table**: the list of block ids that hold its positions in order (position `p` lives in
block `table[p / block_size]`, slot `p % block_size`). The pool hands blocks out and takes them
back; the storage layer (CPU or CUDA) only ever sees block indices.

**Reference counts.** Every block has `ref_count` = the number of sequences whose table contains
it. `alloc_fresh` sets it to 1, `incref` adds one (prefix hit or `fork`), `decref` removes one.
`decref` asserts the count is above zero (a double free panics) and that the handle's
`generation` matches (`BlockId` carries a generation that changes each time the index is handed
out fresh, so a handle kept after its block was reused is detected, not silently accepted).

**The free queue.** Every block with `ref_count == 0`, and no other block, is in one intrusive
doubly linked queue (`prev`/`next` stored in the block's metadata, O(1) unlink). When a block's
count drops to zero (`decref`, pool.rs:310):
- if it holds no cached content it goes to the **head** (reuse first, nothing is lost);
- if it is a cached prefix block it goes to the **tail** (kept as long as possible).
`alloc_fresh` always takes the head, so clean blocks are used before cached ones, and cached
blocks are evicted in least-recently-freed order. Evicting = unregistering from the prefix index.

**Exact prefix matching (hash chain).** When a block is full and its KV is computed
(`mark_computed`), the manager registers it under `(namespace, parent_cid, tokens)`, where
`parent_cid` is the content id of the previous block in the sequence (the root is cid 0) and
`namespace` separates models/tenants. Registration gives it a fresh `cid` that is never reused.
`lookup` hashes those three fields, walks the bucket, and accepts a block only if the namespace,
the parent cid **and every token** match exactly (pool.rs:378). Because the parent cid names one
exact earlier block, a match at block `i` means (by induction from the root) that all `i` blocks
before it match too. The hash only picks the bucket, so a collision can cost time, never
correctness; the `degenerate-hash` test feature forces every hash equal to prove it.

**Admission is all-or-nothing.** `create_sequence` (manager.rs:294) first counts how many blocks
it needs: the missing blocks plus the cached hits that are currently free (reviving them takes
them off the free queue). If that exceeds `num_free` it returns `OutOfBlocks` before changing
anything. Otherwise it increfs the hits **first**, so allocating the fresh blocks cannot evict
the very blocks it just matched.

**Copy-on-write.** Full, computed blocks are never written again, so sharing them is safe.
The only shared block that can be written is a **partial tail** shared after `fork`. Before
appending, `append_tokens` checks whether the tail is partial and shared (`ref_count > 1`); if
so it takes a fresh block, decrefs the old one, and returns a `BlockCopy { src, dst, slots }`
that the storage must perform before writing (manager.rs:355).

**Release.** `release` decrefs the table tail-first, so the deepest (least reusable) blocks of a
request are evicted before its shared prefix.

`check_invariants` (pool.rs:492) verifies all of this after every operation in the model-based
tests: free queue = exactly the zero-count blocks, links and counters consistent, every cached
block's hash matches its stored tokens and is reachable from its bucket, and no index entry
points at an uncached block.

## 2. The split-K softmax merge

Decode attention for one query: `out = sum_t softmax(s)_t * V_t`, with `s_t = scale * q . K_t`.
One thread block per head leaves most of the GPU idle at decode, so split-K cuts positions
`0..=pos` into `splits` chunks; each chunk is a thread block.

Each warp walks its positions with an **online softmax**: running max `m`, running sum
`l = sum exp(s - m)`, running vector `acc = sum exp(s - m) * V`. For a new score `s`
(kernel_splitk.cu:120): `m_new = max(m, s)`, `corr = exp(m - m_new)`,
`l = l * corr + exp(s - m_new)`, `acc = acc * corr + exp(s - m_new) * V`.
Rescaling by `corr` keeps every exponent `<= 0`, so nothing overflows and no score array is
stored.

Partials are merged twice the same way, first the 4 warps of a block in shared memory, then
the splits in `kvx_splitk_combine_f32`. Given partials `(m_i, l_i, acc_i)`:
`M = max_i m_i`, `w_i = exp(m_i - M)`, `L = sum_i w_i * l_i`, `out = (sum_i w_i * acc_i) / L`.
This is exact, not an approximation: each partial is a sum of `exp(s - m_i)` terms and `w_i`
re-expresses them relative to the global max. A partial that saw no positions has
`m_i = -inf`; `kvx_sk_weight` returns weight 0 for it instead of computing `exp(-inf - (-inf))`
= NaN (kernel_splitk.cu:31).

## 3. Probe questions (short answers)

1. *Why can a hash collision never make two requests share the wrong KV?* Lookup compares
   namespace, parent cid and all tokens exactly; the hash only selects the bucket.
2. *Why does matching block `i` imply the whole prefix matches?* `parent_cid` identifies one
   exact registered predecessor, inductively back to the root (cid 0).
3. *Why are cids never reused?* A reused cid could make a new block look like the parent of an
   old chain; fresh cids keep every chain unambiguous.
4. *What is the generation in `BlockId` for?* Detecting a stale handle to a block that was freed
   and handed out again (`decref` asserts it).
5. *Why put clean free blocks at the head and cached ones at the tail?* Allocation reuses
   blocks with nothing worth keeping first and evicts cached prefixes in LRU order.
6. *Why incref the prefix hits before allocating fresh blocks?* A free cached hit sits in the
   free queue; allocating first could evict it.
7. *When does copy-on-write happen?* Only when appending to a partial tail block shared after a
   fork; full computed blocks are immutable.
8. *In the split-K merge, why multiply by `exp(m_i - M)` and what if a split is empty?* It
   rescales each partial's sums to the global max (exact merge); an empty split has
   `m = -inf` and gets weight 0, avoiding NaN.

## 4. A change you could make yourself

Add a counter `cow_copied_slots` to `Counters` (manager.rs) that sums `slots` over every
`BlockCopy` that `append_tokens` returns, print it in `stats()`, and extend the fork test in
`crates/kvcachex/tests/` to assert it equals the partial tail length after one fork + append.
Run `cargo test --workspace --release` and check `check_invariants` still passes.
