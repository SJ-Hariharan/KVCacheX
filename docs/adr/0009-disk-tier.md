# ADR-0009: a disk tier in append-only segments

Status: accepted (2026-12-28).

## Context

A server that restarts computes every prompt again. An earlier experiment (branch `kvx/v2`, not merged) wrote one file per
block with an fsync each: about 120-190 MiB/s, and it identified tenants by the number that the running process had given
them, so after a restart one tenant could get the K/V of another. It also restored K/V that other kernels had computed.

## Decision

- **When blocks are written:** when the engine calls `persist`, between decode steps if it likes. That call copies blocks into a
  bounded queue; one thread computes checksums and writes. Evicted blocks are not written: a killed process would lose what
  was never evicted.
- **Files:** segments that one process appends to, `<id>.kv` with the raw stored bytes and `<id>.idx` with one checksummed record per
  block. The K/V are written before the record. No file is ever changed, so several processes can use a directory.
- **What is compared before K/V are used:** the model identity, `DiskConfig::arithmetic`, the shape and byte order, the whole
  `RequestIdentity`, all tokens of the prefix, and a 128-bit checksum of the K/V that includes their place. Hashes only find
  candidates.
- **No fsync.** Data that the kernel has survives the death of the process. After a power failure the checksums find what is missing,
  and it is computed again. This is a cache.
- **Eviction** removes whole segments, those not used for the longest time first, over all identities in the directory.
- A segment that gave damaged data is deleted, so that the next process does not find the damaged block again.

## Consequences

- The engine must say what else decides the bits of its K/V (`arithmetic`). The tier cannot know: the same model gives other bits
  with other kernels, and with another version of the system's `sin`.
- The files contain token ids and K/V, readable for the owner of the process only (mode 0600), not encrypted.
- `clear_prefix_cache` deletes the files of the cache's identity.
- Works for CPU storage in all formats. Other backends pass through f32 by the default methods of `KvStorage`; that is tested
  with no device yet.
