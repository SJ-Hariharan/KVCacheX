//! Comprehensive integration tests for every KVCacheX v2 pillar.

use std::fs;
use std::path::PathBuf;
use std::thread;

use kvcachex::{
    dense_reference_with_options, AttendScratch, AttentionOptions, AttentionParams, BlockOrder, CacheConfig,
    CacheError, CacheManager, ConcurrentPagedKvCache, DType, EvictionPolicy, HybridModelGeometry,
    ModelGeometry, PagedBatchPlan, PagedKvCache, StorageFormat,
};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "kvx-v2-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pseudo(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn tiny() -> ModelGeometry {
    ModelGeometry::preset("tiny").unwrap()
}

#[test]
fn eviction_policies_priority_leaf_and_scan_resistant() {
    // PriorityLeafLru evicts low-priority blocks before high-priority blocks regardless of age.
    let mut m = CacheManager::new(CacheConfig {
        block_size: 2,
        num_blocks: 3,
        enable_prefix_caching: true,
    });
    m.set_eviction_policy(EvictionPolicy::PriorityLeafLru);
    let hi = m.create_sequence_with_priority(0, &[1, 2], 95).unwrap();
    m.mark_computed(hi.seq, 2).unwrap();
    let lo = m.create_sequence_with_priority(0, &[3, 4], 10).unwrap();
    m.mark_computed(lo.seq, 2).unwrap();
    // Free high priority first (older!), then low priority.
    m.release(hi.seq).unwrap();
    m.release(lo.seq).unwrap();
    let c = m.create_sequence(0, &[5, 6]).unwrap(); // uses clean block
    m.mark_computed(c.seq, 2).unwrap();
    let d = m.create_sequence(0, &[7, 8]).unwrap(); // must evict low-priority [3,4]!
    assert_eq!(m.cached_prefix_len(0, &[1, 2]), 2);
    assert_eq!(m.cached_prefix_len(0, &[3, 4]), 0);
    m.release(c.seq).unwrap();
    m.release(d.seq).unwrap();
    m.check_invariants().unwrap();

    // ScanResistant evicts one-hit scan blocks before multi-hit hot prefix blocks.
    let mut m2 = CacheManager::new(CacheConfig {
        block_size: 2,
        num_blocks: 3,
        enable_prefix_caching: true,
    });
    m2.set_eviction_policy(EvictionPolicy::ScanResistant);
    let hot = m2.create_sequence(0, &[10, 11]).unwrap();
    m2.mark_computed(hot.seq, 2).unwrap();
    let hot2 = m2.create_sequence(0, &[10, 11]).unwrap(); // hit -> access_count > 1
    m2.release(hot.seq).unwrap();
    m2.release(hot2.seq).unwrap();
    let scan = m2.create_sequence(0, &[20, 21]).unwrap();
    m2.mark_computed(scan.seq, 2).unwrap();
    m2.release(scan.seq).unwrap();
    let _x = m2.create_sequence(0, &[30, 31]).unwrap();
    let _y = m2.create_sequence(0, &[40, 41]).unwrap(); // evicts scan, keeps hot!
    assert_eq!(m2.cached_prefix_len(0, &[10, 11]), 2);
    assert_eq!(m2.cached_prefix_len(0, &[20, 21]), 0);
    m2.check_invariants().unwrap();
}

#[test]
fn pinning_prevents_eviction_until_unpinned() {
    let mut m = CacheManager::new(CacheConfig {
        block_size: 2,
        num_blocks: 3,
        enable_prefix_caching: true,
    });
    let a = m.create_sequence(0, &[1, 2, 3, 4]).unwrap();
    m.mark_computed(a.seq, 4).unwrap();
    m.release(a.seq).unwrap();
    let (pin, toks) = m.pin_prefix(0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(toks, 4);
    assert_eq!(m.num_free_blocks(), 1);
    assert!(matches!(
        m.create_sequence(0, &[9, 9, 9, 9]),
        Err(CacheError::OutOfBlocks { .. })
    ));
    m.unpin_prefix(pin).unwrap();
    assert_eq!(m.num_free_blocks(), 3);
    assert!(m.create_sequence(0, &[9, 9, 9, 9]).is_ok());
    m.check_invariants().unwrap();
}

#[test]
fn speculative_decoding_and_draft_tree_branching() {
    let g = tiny();
    let w = g.kv_elems_per_token_per_layer() as usize;
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 24,
        enable_prefix_caching: true,
    };
    let mut c = PagedKvCache::new_cpu(&g, cfg);
    let a = c.create_sequence(0, &[1, 2, 3, 4, 5, 6]).unwrap();
    for l in 0..g.num_layers {
        c.write_range(
            a.seq,
            0,
            l,
            &pseudo(l as u64, 6 * w),
            &pseudo(l as u64 + 10, 6 * w),
        )
        .unwrap();
    }
    c.mark_computed(a.seq, 6).unwrap();

    // Linear speculative draft + partial accept + bonus token.
    let start = c.begin_speculative(a.seq, &[10, 11, 12, 13]).unwrap();
    assert_eq!(start, 6);
    for l in 0..g.num_layers {
        c.write_range(
            a.seq,
            6,
            l,
            &pseudo(100 + l as u64, 4 * w),
            &pseudo(200 + l as u64, 4 * w),
        )
        .unwrap();
    }
    let out = c.commit_speculative(a.seq, start, 2, Some(99)).unwrap();
    assert_eq!(out.accepted, 2);
    assert_eq!(out.rejected, 2);
    assert!((out.acceptance_rate - 0.5).abs() < 1e-12);
    assert_eq!(c.manager().len(a.seq).unwrap(), 9);
    assert_eq!(c.manager().computed(a.seq).unwrap(), 8);
    // Write bonus token and mark computed so we can branch.
    for l in 0..g.num_layers {
        c.write(a.seq, 8, l, &vec![1.0; w], &vec![2.0; w]).unwrap();
    }
    c.mark_computed(a.seq, 9).unwrap();

    // Multi-branch draft tree.
    let branches = c
        .branch_drafts(a.seq, &[&[20, 21], &[30, 31], &[40, 41]])
        .unwrap();
    let winner = c.select_draft_branch(branches, 1, 10).unwrap();
    assert_eq!(c.manager().len(winner).unwrap(), 10);
    assert_eq!(c.manager().tokens(winner).unwrap()[9], 30);
    c.manager().check_invariants().unwrap();
}

#[test]
fn fork_at_and_compact_sliding_window() {
    let mut m = CacheManager::new(CacheConfig {
        block_size: 4,
        num_blocks: 16,
        enable_prefix_caching: true,
    });
    let prompt: Vec<u32> = (0..20).collect();
    let a = m.create_sequence(0, &prompt).unwrap();
    m.mark_computed(a.seq, 20).unwrap();
    let f = m.fork_at(a.seq, 10).unwrap();
    assert_eq!(m.len(f).unwrap(), 10);
    assert_eq!(m.computed(f).unwrap(), 10);
    assert!(m.append_tokens(f, &[99]).is_ok()); // COW into cached block 2!
    m.check_invariants().unwrap();

    // Compact sliding window on `a`: keep 1 sink block + 2 window blocks (drop 2 middle blocks).
    let dropped = m.compact_sliding_window(a.seq, 1, 2).unwrap();
    assert_eq!(dropped, 2);
    assert_eq!(m.len(a.seq).unwrap(), 12);
    assert_eq!(&m.tokens(a.seq).unwrap()[..4], &[0, 1, 2, 3]);
    assert_eq!(&m.tokens(a.seq).unwrap()[4..], &[12, 13, 14, 15, 16, 17, 18, 19]);
    m.check_invariants().unwrap();
}

#[test]
fn live_swap_out_and_swap_in_bit_exact_all_formats() {
    let g = tiny();
    let w = g.kv_elems_per_token_per_layer() as usize;
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 6,
        enable_prefix_caching: true,
    };
    for f in StorageFormat::ALL {
        let mut c = PagedKvCache::new_cpu_with_options(&g, cfg, f, BlockOrder::Hnd).unwrap();
        c.enable_swap_tier(16).unwrap();
        let p: Vec<u32> = (0..11).collect(); // 2 full + 3 partial tail
        let a = c.create_sequence(0, &p).unwrap();
        let k = pseudo(7, 11 * w);
        let v = pseudo(8, 11 * w);
        for l in 0..g.num_layers {
            c.write_range(a.seq, 0, l, &k, &v).unwrap();
        }
        c.mark_computed(a.seq, 9).unwrap(); // leave 2 tokens uncomputed in tail!
        let (mut k_exp, mut v_exp) = (vec![0.0; 11 * w], vec![0.0; 11 * w]);
        c.read_range_into(a.seq, 0, 0, &mut k_exp, &mut v_exp).unwrap();

        let sw = c.swap_out(a.seq).unwrap();
        assert_eq!(c.manager().num_sequences(), 0);
        // Evict every primary block with unrelated data!
        let other = c.create_sequence(1, &(100..124).collect::<Vec<_>>()).unwrap();
        c.release(other.seq).unwrap();

        let restored = c.swap_in(sw).unwrap();
        assert_eq!(c.manager().len(restored).unwrap(), 11);
        assert_eq!(c.manager().computed(restored).unwrap(), 9);
        let (mut k_got, mut v_got) = (vec![0.0; 11 * w], vec![0.0; 11 * w]);
        c.read_range_into(restored, 0, 0, &mut k_got, &mut v_got).unwrap();
        assert_eq!(
            k_exp.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            k_got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{f} K bits changed across swap"
        );
        assert_eq!(
            v_exp.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            v_got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{f} V bits changed across swap"
        );
        c.manager().check_invariants().unwrap();
    }
}

#[test]
fn disk_tier_cold_restart_manifest_and_tamper_detection() {
    let dir = TempDir::new("disk");
    let g = tiny();
    let w = g.kv_elems_per_token_per_layer() as usize;
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 8,
        enable_prefix_caching: true,
    };
    let prompt: Vec<u32> = (10..26).collect();
    let k = pseudo(3, prompt.len() * w);
    let v = pseudo(4, prompt.len() * w);
    let (mut exp_k, mut exp_v) = (vec![0.0; prompt.len() * w], vec![0.0; prompt.len() * w]);

    {
        let mut c =
            PagedKvCache::new_cpu_with_options(&g, cfg, StorageFormat::Int4, BlockOrder::Hnd).unwrap();
        c.enable_host_tier(2).unwrap();
        c.enable_disk_tier(&dir.0, 16).unwrap();
        let a = c.create_sequence(0, &prompt).unwrap();
        for l in 0..g.num_layers {
            c.write_range(a.seq, 0, l, &k, &v).unwrap();
        }
        c.mark_computed(a.seq, prompt.len()).unwrap();
        c.read_range_into(a.seq, 0, 0, &mut exp_k, &mut exp_v).unwrap();
        c.persist_sequence_to_disk(a.seq).unwrap();
        assert_eq!(c.disk_tier().unwrap().stats().entries, 4);
    }

    // Wrong format manifest must be rejected!
    {
        let mut bad =
            PagedKvCache::new_cpu_with_options(&g, cfg, StorageFormat::F16, BlockOrder::Hnd).unwrap();
        assert!(bad.enable_disk_tier(&dir.0, 16).is_err());
    }

    // Fresh cache instance cold-reloads from disk and restores bit-exact KV!
    {
        let mut c2 =
            PagedKvCache::new_cpu_with_options(&g, cfg, StorageFormat::Int4, BlockOrder::Hnd).unwrap();
        c2.enable_disk_tier(&dir.0, 16).unwrap();
        assert_eq!(c2.disk_tier().unwrap().stats().cold_reloaded_blocks, 4);
        let b = c2.create_sequence(0, &prompt).unwrap();
        assert_eq!(b.cached_tokens, prompt.len());
        let (mut got_k, mut got_v) = (vec![0.0; prompt.len() * w], vec![0.0; prompt.len() * w]);
        c2.read_range_into(b.seq, 0, 0, &mut got_k, &mut got_v).unwrap();
        assert_eq!(
            exp_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            got_k.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            exp_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            got_v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    // Flip 1 byte in one `.kvb` file -> SHA-256 detects corruption cleanly as a miss!
    let kvb = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("kvb"))
        .unwrap();
    let mut bytes = fs::read(&kvb).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&kvb, &bytes).unwrap();

    let mut c3 = PagedKvCache::new_cpu_with_options(&g, cfg, StorageFormat::Int4, BlockOrder::Hnd).unwrap();
    c3.enable_disk_tier(&dir.0, 16).unwrap();
    let d = c3.create_sequence(0, &prompt).unwrap();
    assert!(d.cached_tokens < prompt.len());
    assert!(c3.disk_tier().unwrap().stats().corrupt_blocks >= 1);
}

#[test]
fn attend_parallel_sinks_softcap_and_batch_match_reference() {
    let g = ModelGeometry {
        name: "gqa-test".into(),
        num_layers: 1,
        num_query_heads: 8,
        num_kv_heads: 2,
        head_dim: 16,
        dtype: DType::F32,
    };
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 32,
        enable_prefix_caching: false,
    };
    let mut c = PagedKvCache::new_cpu_with_options(&g, cfg, StorageFormat::F32, BlockOrder::Hnd).unwrap();
    let len = 64usize; // 16 blocks -> triggers Split-K in attend_parallel!
    let w = g.kv_elems_per_token_per_layer() as usize;
    let k = pseudo(1, len * w);
    let v = pseudo(2, len * w);
    let a = c
        .create_sequence(0, &(0..len as u32).collect::<Vec<_>>())
        .unwrap();
    c.write_range(a.seq, 0, 0, &k, &v).unwrap();
    let b = c
        .create_sequence(0, &(100..100 + len as u32).collect::<Vec<_>>())
        .unwrap();
    c.write_range(b.seq, 0, 0, &k, &v).unwrap();

    let p = AttentionParams {
        window: Some(12),
        ..AttentionParams::for_geometry(&g)
    };
    let opts = AttentionOptions {
        params: p,
        sink_tokens: 4,
        logit_softcap: Some(5.0),
    };
    let q = pseudo(9, p.num_heads * p.head_dim);
    let want = dense_reference_with_options(&opts, len - 1, &q, &k, &v);

    let mut got_fast = vec![0.0f32; q.len()];
    let mut scratch = AttendScratch::new();
    c.attend_fast(a.seq, 0, len - 1, &q, &mut got_fast, &opts, &mut scratch)
        .unwrap();

    let mut got_par = vec![0.0f32; q.len()];
    c.attend_parallel(a.seq, 0, len - 1, &q, &mut got_par, &opts, 4)
        .unwrap();

    let mut out_a = vec![0.0f32; q.len()];
    let mut out_b = vec![0.0f32; q.len()];
    c.attend_batch(
        0,
        &[(a.seq, len - 1, &q), (b.seq, len - 1, &q)],
        &mut [&mut out_a, &mut out_b],
        &opts,
        2,
    )
    .unwrap();

    for (name, got) in [
        ("fast", &got_fast),
        ("parallel-splitk", &got_par),
        ("batch-a", &out_a),
        ("batch-b", &out_b),
    ] {
        let err = got
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "{name}: max err {err}");
    }
}

#[test]
fn concurrent_paged_kv_cache_eight_threads() {
    let g = tiny();
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 128,
        enable_prefix_caching: true,
    };
    let cache =
        ConcurrentPagedKvCache::with_options(&g, cfg, StorageFormat::Fp8E4M3, BlockOrder::Hnd).unwrap();
    let w = g.kv_elems_per_token_per_layer() as usize;
    let p = AttentionParams::for_geometry(&g);
    let opts = AttentionOptions::from_params(p);
    let shared_prompt: Vec<u32> = (0..12).collect();
    let base = cache.create_sequence(0, &shared_prompt).unwrap();
    for l in 0..g.num_layers {
        cache
            .write_range(base.seq, 0, l, &vec![0.5; 12 * w], &vec![1.0; 12 * w])
            .unwrap();
    }
    cache.mark_computed(base.seq, 12).unwrap();

    thread::scope(|s| {
        for t in 0..8u32 {
            let cache = &cache;
            let shared_prompt = &shared_prompt;
            s.spawn(move || {
                let mut scratch = AttendScratch::new();
                let mut out = vec![0.0f32; p.num_heads * p.head_dim];
                let q = vec![0.25f32; p.num_heads * p.head_dim];
                for i in 0..50u32 {
                    let mut pr = shared_prompt.clone();
                    pr.extend([1000 + t * 100 + i, 2000 + t * 100 + i]);
                    let a = cache.create_sequence(0, &pr).unwrap();
                    assert_eq!(a.cached_tokens, 12);
                    for l in 0..2 {
                        cache
                            .write_range(a.seq, 12, l, &vec![0.25; 2 * w], &vec![0.5; 2 * w])
                            .unwrap();
                    }
                    cache.mark_computed(a.seq, 14).unwrap();
                    cache
                        .attend_fast(a.seq, 0, 13, &q, &mut out, &opts, &mut scratch)
                        .unwrap();
                    assert!(out.iter().all(|x| x.is_finite()));
                    let fk = cache.fork_at(a.seq, 13).unwrap();
                    cache.append_tokens(fk, &[777]).unwrap();
                    cache.release(fk).unwrap();
                    cache.release(a.seq).unwrap();
                }
            });
        }
    });
    cache.release(base.seq).unwrap();
    cache.check_invariants().unwrap();
    assert_eq!(cache.stats().used_blocks, 0);
}

#[test]
fn paged_batch_plan_flashinfer_and_vllm_layouts() {
    let mut m = CacheManager::new(CacheConfig {
        block_size: 4,
        num_blocks: 16,
        enable_prefix_caching: true,
    });
    let a = m.create_sequence(0, &[1, 2, 3, 4, 5, 6]).unwrap();
    m.mark_computed(a.seq, 6).unwrap();
    let b = m.create_sequence(0, &[1, 2, 3, 4, 9, 10, 11, 12, 13]).unwrap();
    let plan = PagedBatchPlan::build(&m, &[(a.seq, 1), (b.seq, 2)]).unwrap();
    assert_eq!(plan.qo_indptr, vec![0, 1, 3]);
    assert_eq!(plan.kv_indptr, vec![0, 2, 5]);
    assert_eq!(plan.kv_last_page_len, vec![2, 1]);
    assert_eq!(plan.context_lens, vec![6, 9]);
    assert_eq!(plan.max_blocks_per_seq, 3);
    assert_eq!(plan.block_tables.len(), 6);
    assert_eq!(plan.block_tables[2], -1);
    assert_eq!(plan.slot_mapping.len(), 3);
    // Block 0 is shared by both sequences!
    assert_eq!(plan.kv_page_indices[0], plan.kv_page_indices[2]);
}

#[test]
fn hybrid_model_geometry_savings() {
    let gemma = HybridModelGeometry::preset("gemma-3-27b").unwrap();
    assert!(gemma.savings_vs_full(32_768) > 0.75);
    let ds = HybridModelGeometry::preset("deepseek-v3").unwrap();
    assert!(ds.savings_vs_full(8192) > 0.95);
    let scout = HybridModelGeometry::preset("llama-4-scout").unwrap();
    assert!(scout.savings_vs_full(65_536) > 0.60);
}
