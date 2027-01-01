//! Concise tour of KVCacheX v2 capabilities:
//! - 6 formats (`Fp8E4M3`, `Int4`) + `BlockOrder::Hnd`
//! - `PriorityLeafLru` eviction + `pin_prefix`
//! - Speculative decoding + draft-tree branching
//! - Live sequence `swap_out` / `swap_in`
//! - 3-tier Primary -> Host -> SHA-256 Disk cold-restart persistence
//! - Zero-copy `attend_fast` & Split-K `attend_parallel` with sinks + softcap
//! - `ConcurrentPagedKvCache` & `PagedBatchPlan` (FlashInfer CSR + vLLM dense)
//! - `HybridModelGeometry` (Gemma-3, Llama-4, DeepSeek-V3 MLA)

use kvcachex::{
    AttendScratch, AttentionOptions, AttentionParams, BlockOrder, CacheConfig, CacheManager,
    ConcurrentPagedKvCache, DType, EvictionPolicy, HybridModelGeometry, ModelGeometry, PagedBatchPlan,
    PagedKvCache, StorageFormat,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== KVCacheX v2 Showcase ===");

    // 1. Modern hybrid/MLA geometry estimates.
    for name in HybridModelGeometry::PRESETS {
        let h = HybridModelGeometry::preset(name).unwrap();
        println!(
            "Hybrid {name:<14}: avg {:.1} B/tok at 32k ({:.1}% saved vs full)",
            h.bytes_per_token_at_seq_len(32_768),
            100.0 * h.savings_vs_full(32_768)
        );
    }

    // 2. Cache with FP8 E4M3 + HND + PriorityLeafLru + Host + Swap + Disk tiers.
    let geom = ModelGeometry {
        name: "demo-gqa".into(),
        num_layers: 2,
        num_query_heads: 8,
        num_kv_heads: 2,
        head_dim: 16,
        dtype: DType::Fp8,
    };
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 32,
        enable_prefix_caching: true,
    };
    let mut cache = PagedKvCache::new_cpu_with_options(&geom, cfg, StorageFormat::Fp8E4M3, BlockOrder::Hnd)?;
    cache.set_eviction_policy(EvictionPolicy::PriorityLeafLru);
    cache.enable_host_tier(16)?;
    cache.enable_swap_tier(16)?;

    let prompt: Vec<u32> = (0..16).collect();
    let w = geom.kv_elems_per_token_per_layer() as usize;
    let a = cache.create_sequence(0, &prompt)?;
    for l in 0..geom.num_layers {
        cache.write_range(a.seq, 0, l, &vec![0.5; 16 * w], &vec![1.0; 16 * w])?;
    }
    cache.mark_computed(a.seq, 16)?;

    // 3. Speculative draft + partial accept.
    let draft_start = cache.begin_speculative(a.seq, &[100, 101, 102, 103])?;
    for l in 0..geom.num_layers {
        cache.write_range(a.seq, 16, l, &vec![0.25; 4 * w], &vec![0.75; 4 * w])?;
    }
    let outcome = cache.commit_speculative(a.seq, draft_start, 2, Some(200))?;
    println!(
        "Speculative round: accepted={} rejected={} rate={:.0}%",
        outcome.accepted,
        outcome.rejected,
        100.0 * outcome.acceptance_rate
    );

    // 4. Live sequence swap-out & swap-in.
    let sw = cache.swap_out(a.seq)?;
    let restored = cache.swap_in(sw)?;

    // 5. Fast attention with StreamingLLM sinks + Gemma softcap + H2O/SnapKV block scoring.
    let p = AttentionParams {
        window: Some(8),
        ..AttentionParams::for_geometry(&geom)
    };
    let opts = AttentionOptions {
        params: p,
        sink_tokens: 4,
        logit_softcap: Some(30.0),
    };
    let q = vec![0.1f32; p.num_heads * p.head_dim];
    let mut out = vec![0.0f32; q.len()];
    let mut scratch = AttendScratch::new();
    cache.attend_fast(restored, 0, 17, &q, &mut out, &opts, &mut scratch)?;
    let scores = cache.score_blocks(restored, 0, 17, &q, &opts)?;
    println!(
        "attend_fast out[0]={:.4} (sink+window+softcap), H2O block scores={:?}",
        out[0], scores
    );

    // 5b. Sub-block prefix reuse: prompt diverging mid-block still reuses leading tokens.
    let mut divergent = prompt.clone();
    divergent[14] = 999;
    let sub = cache.create_sequence(0, &divergent)?;
    println!(
        "Sub-block reuse: {}/{} cached tokens (partial_hit_tokens={})",
        sub.cached_tokens,
        divergent.len(),
        cache.manager().counters().partial_hit_tokens
    );

    // 6. FlashInfer CSR + vLLM dense batch plan.
    let plan = PagedBatchPlan::build(cache.manager(), &[(restored, 1)])?;
    println!(
        "PagedBatchPlan: kv_indptr={:?} kv_last_page_len={:?}",
        plan.kv_indptr, plan.kv_last_page_len
    );

    // 7. Fine-grained ConcurrentPagedKvCache with QuaRot/TurboQuant TurboInt4 (7.53x compression).
    let conc = ConcurrentPagedKvCache::with_options(&geom, cfg, StorageFormat::TurboInt4, BlockOrder::Hnd)?;
    let c0 = conc.create_sequence(0, &[1, 2, 3, 4])?;
    conc.mark_computed(c0.seq, 4)?;
    conc.check_invariants()?;

    // 8. Pinning + orphan reclamation.
    let mut mgr = CacheManager::new(cfg);
    let m0 = mgr.create_sequence(0, &[1, 2, 3, 4])?;
    mgr.mark_computed(m0.seq, 4)?;
    mgr.release(m0.seq)?;
    let (pin, pinned) = mgr.pin_prefix(0, &[1, 2, 3, 4])?;
    mgr.unpin_prefix(pin)?;
    println!("Pinned & released {pinned} tokens cleanly.");

    Ok(())
}
