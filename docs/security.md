# Threat note: cache sharing, namespaces and tenants

A prefix cache shares memory between requests. That is the point, and it is also the risk.

## What can go wrong

1. **Wrong output from wrong sharing.** If two requests share KV that was computed under different
   conditions (a different model revision, LoRA adapter, RoPE scaling, tokenizer, multimodal input or KV
   format), the second request attends over K/V that do not belong to it. The output is silently wrong.
2. **Cross-tenant information leak by timing.** A request whose prompt prefix is cached gets a faster
   first token. An attacker who can time requests can therefore test whether *someone else* recently sent a
   given prefix (a system prompt, a document, a name). This is the known prompt-caching side channel. It
   needs no bug in the cache: correct sharing is exactly what leaks.
3. **Hash collisions.** If a cache matched blocks by hash alone, two different prefixes with equal hashes
   would share KV.

## What KVCacheX guarantees

- **No hash-only matches.** A primary prefix hit and a host-tier hit both compare the namespace, the
  parent content id and the block's token ids *exactly*. CI runs the whole suite with every block forced
  into one hash bucket (`--features degenerate-hash`) to show that collisions cannot cause sharing.
- **No sharing across namespaces.** Blocks are shared only within one `u64` namespace.
- **Exact identity interning.** With `PagedKvCache::set_identity`, `create_sequence_as(&RequestIdentity, ..)`
  maps each distinct `(tenant, adapter, salt)` to its own namespace through an exact map, never a hash.
  Raw namespaces in the interned range are rejected, so a hand-picked namespace cannot alias an interned
  one. The identity can be set only once and before the first sequence, so a namespace is never given out twice.
- **One model identity per cache.** `ModelIdentity` (model, weight revision, layout, KV format, position
  encoding, window, tokenizer) is fixed when the identity is set. `set_identity` checks the layer count, the
  K/V width and the format against the storage; the rest is what you declare.
- **Publish after compute, never evict pinned blocks.** Only full, computed blocks are shared. Blocks
  that a live sequence references are never evicted or offloaded. A poisoned cache (after a device error)
  refuses to serve KV.

## What callers must do

- Put **everything** that changes K/V for identical tokens into the identity. An omitted field is treated as
  equal: serving two LoRA adapters without setting `adapter` lets their requests share KV, which is wrong.
- Choose the **tenant** boundary deliberately. Sharing across tenants saves memory but enables the timing
  leak above. The safe default is one tenant per security principal. Share a system prompt across tenants
  only if that prompt is not secret.
- Build a new cache when weights change. `clear_prefix_cache` is not enough: it drops only *free* cached blocks
  and the host tier, so blocks of live sequences can still be hit.
- Call `mark_computed` only for positions whose K/V you wrote in every layer. Blocks are not zeroed when they are
  reused: a position you did not write still holds an earlier sequence's K/V, possibly another tenant's. Reading
  such a position returns it, and marking it computed publishes it.
- A salt that is different for every request gives each one a namespace that is never freed. Use it for values
  that repeat.
- The host tier holds evicted K/V in plain process memory. It is not encrypted or zeroed on drop. Treat
  process memory dumps as containing prompt-derived data.
- The disk tier writes token ids and K/V to files that only the owner of the process can read. They are not encrypted. Its checksums
  find accidents, not manipulation: whoever can write to the directory can change what a model answers.
- With a disk tier, name everything that changes a bit of K/V in `DiskConfig::arithmetic`, and call `persist` only for request
  identities, or for raw namespaces that mean the same in every process.

## Not covered

- Constant-time behaviour. Hits are faster by design, and nothing here hides that.
- Isolation between processes or machines. KVCacheX is an in-process library.
