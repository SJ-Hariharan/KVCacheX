//! Minimal engine-side lifecycle using CPU KV storage and the public cache API.
use kvcachex::identity::{ModelIdentity, PositionEncoding, RequestIdentity};
use kvcachex::{AttentionParams, CacheConfig, DType, ModelGeometry, PagedKvCache};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let geom = ModelGeometry {
        name: "toy".into(),
        num_layers: 1,
        num_query_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        dtype: DType::F32,
    };
    let cfg = CacheConfig {
        block_size: 2,
        num_blocks: 8,
        enable_prefix_caching: true,
    };
    let mut cache = PagedKvCache::new_cpu(&geom, cfg);
    cache.set_identity(ModelIdentity {
        model: "toy".into(),
        weights_revision: "toy-v1".into(),
        num_layers: 1,
        num_query_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        kv_format: "f32".into(),
        position: PositionEncoding::rope(10_000.0, 2),
        attention_window: None,
        tokenizer: "toy-tokenizer-v1".into(),
    })?;
    let tenant_a = RequestIdentity {
        tenant: "tenant-a".into(),
        ..Default::default()
    };
    let tenant_b = RequestIdentity {
        tenant: "tenant-b".into(),
        ..Default::default()
    };
    let system_prompt = [7, 8];

    // First admission computes and publishes one full prompt block.
    let first = cache.create_sequence_as(&tenant_a, &system_prompt)?;
    assert_eq!(first.cached_tokens, 0);
    cache.write_range(first.seq, 0, 0, &[1., 0., 0., 1.], &[1., 1., 2., 2.])?;
    cache.mark_computed(first.seq, system_prompt.len())?;

    // Same identity and exact prompt: both prompt tokens are reusable.
    let second = cache.create_sequence_as(&tenant_a, &system_prompt)?;
    assert_eq!(second.cached_tokens, 2);
    println!("same-tenant prefix hit: {} tokens", second.cached_tokens);
    cache.append_tokens(second.seq, &[9])?;
    cache.write_range(second.seq, 2, 0, &[1., 1.], &[3., 3.])?;
    cache.mark_computed(second.seq, 3)?;

    // Decode attention reads through the sequence block table, without gathering K/V.
    let mut out = [0.0; 4];
    let attention = cache.attend(
        second.seq,
        0,
        2,
        &[1., 0., 0., 1.],
        &mut out,
        &AttentionParams::for_geometry(&geom),
    )?;
    println!(
        "decode attention: {:?}; block reads={}",
        out, attention.block_reads
    );

    // Fork shares computed blocks. Appending to the fork exercises copy-on-write of its tail.
    let fork = cache.fork(second.seq)?;
    cache.append_tokens(fork, &[10])?;
    cache.write_range(fork, 3, 0, &[2., 1.], &[4., 4.])?;
    cache.mark_computed(fork, 4)?;

    // Tenant identity is part of the prefix key, so another tenant gets no hits.
    let isolated = cache.create_sequence_as(&tenant_b, &system_prompt)?;
    assert_eq!(isolated.cached_tokens, 0);
    println!("different-tenant prefix hit: {} tokens", isolated.cached_tokens);

    cache.release(first.seq)?;
    cache.release(second.seq)?;
    cache.release(fork)?;
    cache.release(isolated.seq)?;
    println!("final stats: {:?}", cache.manager().stats());
    Ok(())
}
