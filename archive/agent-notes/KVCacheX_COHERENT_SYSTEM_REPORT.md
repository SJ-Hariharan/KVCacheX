# KVCacheX coherent-system pass: implementation report (2026-12-01)

Branch `kvx/coherent-system`, created from `d873ebb` (the unmerged PR #1 branch). **Uncommitted, not pushed.**
Machine: Apple M1 (4P+4E), 8 GB, macOS 15.5, rustc 1.99.1, **no NVIDIA GPU**. Everything below marked "verified"
ran on this machine. Nothing in this pass ran on a GPU.

## 1. Starting point

The brief described `main` at `3ad9f1e`. The local branch was 11 commits further on and already had an f32
CUDA paged-attention kernel with a block-table walk, the Candle CUDA path and the GPU test suites (one author
run on a T4). The implementation therefore targeted the remaining gaps:
real low-precision storage, cache identity, a library-level CPU paged attention, KV quantization, an offload tier,
metrics, and docs.

## 2. What changed

| area | files | summary |
|---|---|---|
| storage formats | `crates/kvcachex/src/storage/format.rs` (new), `storage/cpu.rs`, `storage/mod.rs` | `StorageFormat` f32/f16/bf16, with hand-written round-to-nearest-even conversions that reject overflow and write nothing. `KvStorage::format()` and `storage_bytes()` have defaults. `PagedKvCache::new_cpu_with_format`. A borrowed `read()` on non-f32 storage returns `Unsupported` |
| int8 KV | `storage/quant.rs` (new) | `QuantizedKvStorage`: one int8 per element plus one f32 absmax scale per (token, head), K and V alike, and a bounded f32 residual for unsealed blocks (a block seals when every layer's last slot is written; LRU early seal when the residual is full). Non-finite inputs are rejected. COW stages the destination |
| CPU paged attention | `src/attention.rs` (new) | `PagedKvCache::attend`: causal prefill/decode, GQA/MQA, optional sliding window, online softmax, one storage read per block run (stats prove no per-query gather). `dense_reference` (f64) for tests |
| identity | `src/identity.rs` (new), `storage/mod.rs`, `error.rs` | `ModelIdentity` (model, weight revision, layout, KV format, RoPE, window, tokenizer), `RequestIdentity` (tenant, adapter, salt), and an exact `NamespaceRegistry` (namespaces ≥ 2^63, raw ones refused). `set_identity` checks the identity against the storage layout. `create_sequence_as` |
| host tier | `src/offload.rs` (new), `manager.rs`, `pool.rs`, `storage/mod.rs` | The manager records evictions (`set_record_evictions` / `take_evictions`). `PagedKvCache` offloads them in the same call, before any write or COW. Admission restores further full blocks by the exact key (namespace, parent cid, tokens) and publishes them with their **original** cid (`publish_restored` → `register_with_cid`). A bounded LRU tier tracks `TierStats` (blocks, bytes, ns, failures, evictions, replacements). `bytes_by_tier()` |
| tests | `tests/common/mod.rs`, `tests/model_based.rs`, `tests/gpu.rs`, unit tests in every new module | 2 new host-tier property suites (512 cases each), a new `AppendKnown` op, and a CUDA host-tier property test (GPU only) |
| Candle | `integrations/candle/src/{model,engine,lib}.rs`, `src/bin/kvx-candle.rs`, `tests/kv_variants.rs` (new), `tests/real_model.rs` | `HostKv` trait: the CPU path runs on any host backend; CPU paged attention via `attend`; `KvxEngine::with_format` / `::quantized`; CLI `--kv-format`, `--residual-blocks`, `--host-tier`, `--kv-blocks N|min`; `revisit` workload; `quality` command; host-tier counters in the bench JSON |
| scripts, results | `scripts/kv_variants_bench.sh`, `scripts/kv_variants_report.py`, `results/candle-kv-variants/` | reproducible CPU benchmark: raw JSON, plus generated QUALITY.md and REPORT.md |
| docs | README (status table, a second doctested example), RELEASE_NOTES (incl. migration), progress.md, ADR-0007, `docs/research.md`, `docs/security.md`, `docs/windows-nvidia.md`, the audit | |
| CI | `.github/workflows/ci.yml` | syntax checks for the new scripts. The new tests run in the existing jobs (`cargo test` in both workspaces) |

## 3. Important decisions (ADR-0007)

- **The API stays f32; the physical format is per backend.** `BlockLayout` is unchanged, and the new trait
  methods have defaults, so existing code compiles.
- **Quantized ≠ scalar format.** Int8 is a separate backend because it has scales and a residual policy.
- **Identity is interned exactly, never hashed.** A 64-bit collision must not be able to share KV across tenants.
- **The host tier keeps content ids.** Restoring a parent under its old cid keeps cached children reachable.
  When the same content returns under a new cid, the newer copy wins.
- **Not built, on purpose:** CUDA kernels for f16/bf16/int8, pinned/asynchronous transfers, disk/remote tiers,
  priority/LFU eviction, a radix tree. No measurement here calls for them yet, and GPU work can't be validated
  on this machine.

## 4. Bug found and fixed during the pass

The first `revisit` benchmark run stopped with `tier counts disagree: live 64, index 59`. Two requests decoding
the same tokens register identical blocks. The second copy gets a new cid while the first sits in the tier, and
offloading it overwrote the tier's index entry, orphaning a slot. Fix: the newer copy replaces the entry
(`offload_replaced`). Regression test: `offload::tests::recomputed_content_under_a_new_cid_replaces_the_tier_entry`,
which fails with the fix removed (mutation check run). The randomized harness gained `AppendKnown` for this
pattern, but it did not reproduce the bug in 512 cases, so the unit test is the guard.

## 5. Commands run and results (final state)

```
source ./env.sh
cargo fmt --all -- --check                                                    # pass
cargo clippy --offline --locked --all-targets --all-features -- -D warnings  # pass (incl. kvcachex/cuda)
cargo clippy --offline --locked --all-targets -- -D warnings                 # pass
cargo test --offline --locked --workspace --release                          # pass: 73 lib + 3 + 1 + 5 model-based + 12 + 3 + doctests 3
cargo test --offline --locked -p kvcachex --release --features degenerate-hash   # pass: 72 + 1 ignored (hash test), 3, 1, 5, doctests 3
cargo run --offline --locked --release -p kvx -- simulate --workload shared-prefix --requests 100 --check-every 10   # pass
cargo test -p kvcachex --release --features cuda --test gpu                  # FAILS as designed: 16/16, no GPU
cd integrations/candle
cargo fmt -- --check; cargo clippy --offline --locked --release --all-targets -- -D warnings   # pass
cargo test --offline --locked --release                                      # pass: correctness 9, kv_variants 5
cargo test --offline --locked --release -- --ignored                         # pass: real stories15M (native, KVCacheX gather, prefix hit, CPU paged attention)
cargo clippy/test -p kvx-paged-attention --features standalone               # pass: 6 + 1
PATH=<stand-in nvcc>:$PATH CUDA_COMPUTE_CAP=75 CUDA_ROOT=<dummy> \
  cargo clippy --offline --locked --features cuda --all-targets -- -D warnings   # pass (type-check only; nothing linked or run)
```

Mutation checks: swapping K and V on host restore makes both host-tier property suites fail. Removing the
duplicate-key fix makes its regression test fail.

## 6. Benchmarks (CPU, stories15M, `results/candle-kv-variants/`)

Methodology: `scripts/kv_variants_bench.sh` on the M1, RAYON_NUM_THREADS=4, Candle CPU backend, batch 1 per
forward pass, closed-loop interleaved arms, 1 warm-up + 5 reps, medians. Every arm's greedy output equalled
native in every repetition. **Caveat:** a ~5 s doctest build ran on this machine during the benchmark run, and
absolute throughput moved between invocations (native: 100–125 tok/s). Compare arms **within** one table row
group only. Run-to-run noise on this machine is ~13%.

**Quality and memory** (teacher-forced logits on native greedy tokens, 8 prompts × 64 tokens; perplexity on 138
held-out tokens):

| KV | bytes/slot vs f32 | max abs logit err | top-1 agree | free-running greedy identical | eval ppl (native 2.9942) |
|---|---:|---:|---:|---:|---:|
| f32 paged (CPU attention) | 1.00 | 4.0e-5 | 520/520 | 512/512 | 2.9942 |
| f16 | 0.50 | 1.0e-2 | 520/520 | 512/512 | 2.9947 |
| bf16 | 0.50 | 1.3e-1 | 520/520 | 512/512 | 2.9953 |
| int8, residual 1 block | 0.29 | 2.8e-1 | 518/520 | 387/512 tokens before divergence | 2.9889 |
| int8, no residual | 0.27 | 3.4e-1 | 518/520 | 419/512 | 2.9907 |

The int8 perplexity changes (−0.004 to −0.005) are within the noise of a 138-token sample and are **not** an
improvement. The greedy-divergence counts on 8 prompts are too few to rank r=1 against r=0. Int8 is a memory
saving with a measurable quality cost and no speed benefit (a CPU reference that dequantizes on read).

**CPU attention path** (shared-prefix, C=4): with paged attention, `kvcachex` ran 132.6 tok/s against 124.8 for
native in the same run (+6%, within noise), and `kvcachex-prefix` 151.6 (+21%, mostly prefill reuse: prefill p50
19.6 vs 59.4 ms). With gather, the same arms ran 109.1 / 113.7 against native 111.6.

**Host tier under memory pressure** (`revisit`: 6 prompts round-robin, a pool of exactly 4 sequences, C=4):
without a tier, 592 prompt tokens came from cache. With a 64-block tier, 1,728 did (1,136 of them restored). That
moved 85 blocks, 17.9 MiB out (4.7 ms total) and 15.0 MiB back (2.2 ms). Prefill p50 dropped to 8.4 ms against
60.0 ms for native, and throughput reached 139.7 against 119.8 tok/s for native in the same run (+17%). This
measures host-memory copies on unified memory. It does **not** predict PCIe D2H/H2D costs on a discrete GPU.

## 7. Compatibility and security

- Migration (RELEASE_NOTES): new enum variants on `StorageError` (`Unrepresentable`, `Unsupported`) and
  `CacheError` (`Identity`); defaulted trait methods. The CPU default of `kvx-candle --attention` is unchanged
  (`gather`).
- Threat note: [docs/security.md](../../docs/security.md) covers exact matching, tenant isolation by identity, the
  prefix-timing side channel (not mitigated: hits are faster by design), and plaintext host-tier memory.

## 8. Complete vs partial

| feature | state |
|---|---|
| f16/bf16 CPU storage, checked conversions, byte accounting | complete (CPU) |
| int8 KV with residual, quality measured | complete as a CPU reference. Not KIVI; no GPU path |
| cache identity and namespace isolation | complete (library). The Candle CLI uses the raw namespace 0 (one model, one tenant) |
| CPU paged attention, integrated in the model | complete (CPU); untuned |
| host offload tier | complete on the CPU, synchronous. Over CUDA: compiled, GPU test written, never run. No pinned memory, no asynchronous prefetch |
| CUDA paged attention + Candle GPU integration | pre-existing (f32). Unchanged in this pass except shared generic code; type-checks |
| priority/LFU eviction, radix tree, disk tier, continuous batching | not implemented (no measured need) |

## 9. Blocked on hardware: copy/paste to finish

On Linux with an NVIDIA GPU: `./scripts/run_gpu_validation.sh --quick`, then `--full` (GPU_VALIDATION.md), plus
the new host-tier test, which `--quick` already includes through `--test gpu`:

```bash
cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1
cd integrations/candle && cargo run --locked --release --features cuda --bin kvx-candle -- bench --device cuda --workload revisit --concurrency 4 --requests 24 --kv-blocks min --host-tier 64 --reps 5 --json ../../results/gpu-validation/offload_tier64.json
```

On Windows: [docs/windows-nvidia.md](../../docs/windows-nvidia.md) (PowerShell, instructions only, never run).
