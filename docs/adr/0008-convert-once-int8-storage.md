# ADR-0008: values are converted once; int8 is a storage format

Status: accepted (2026-12-22). Replaces decisions 1 (int8 as a separate backend) and 4 (f32 residual) of ADR-0007.

## Context

`QuantizedKvStorage` kept the newest blocks in f32 and quantized them when they were full or when its residual
buffer ran out. The request that computed a block could read f32 values from it, while a later request that
shared the block read int8 values. A prefix hit could therefore change logits, and by how much depended on the
size of the residual buffer and on what else was running. An engine cannot promise that reuse is exact on top of that.

## Decision

- Every backend converts K/V once, in the write call. Forks, copy-on-write, eviction to the host tier and restores
  never change the stored bits. CPU storage moves the bytes.
- `StorageFormat::Int8` is a normal format of `CpuKvStorage`: one signed byte per value and one f32 scale per head
  vector. A scale belongs to one token, so a slot can be encoded when it is written.
- The host tier of CPU storage uses the format of the storage it serves (`KvStorage::new_host_tier`). Backends that
  don't override this (CUDA) pass through f32. That gives the same bits too: a half-precision value is exact in f32,
  and encoding a decoded int8 vector gives the same codes and scale. The int8 argument needs a normal scale, so a
  vector whose largest value is below 1.5e-36 is stored as zero.

## Consequences

- A block's bits don't change whether a sequence computed it, hit it as a prefix, forked it or got it back
  from the host tier. `tests/stored_bits.rs` checks this for all four formats. If two requests compute the same
  prefix at once, a later hit may combine blocks of both ([design.md](../design.md), 4.3).
- The residual hid the effect of quantization on recent tokens. That is gone: int8 costs what int8 costs.
- `QuantizedKvStorage`, `QuantStats` and the integration's `--residual-blocks` option are removed. Measurements
  in `results/candle-kv-variants/` that name a residual describe code that no longer exists.
