//! The reference's pool-offset formula equals KVCacheX's own `BlockLayout` arithmetic, so the
//! GPU tests exercise the layout the library really writes. Runs without a GPU.

use kvcachex::{BlockLayout, CacheConfig, CacheManager};
use kvx_paged_attention::reference::{pool_elems, pool_offset};
use kvx_paged_attention::PoolLayout;

#[test]
fn reference_offsets_match_kvcachex_block_layout() {
    let (blocks, layers, bs, kv_heads, head_dim) = (5usize, 3usize, 4usize, 2usize, 3usize);
    let bl = BlockLayout {
        width: kv_heads * head_dim,
        layers,
        block_size: bs,
        num_blocks: blocks,
    };
    let pl = PoolLayout {
        num_blocks: blocks,
        layers,
        block_size: bs,
        kv_heads,
        head_dim,
    };
    assert_eq!(bl.total_elems().unwrap(), pool_elems(&pl));
    // Block handles 0..blocks (only the manager mints them).
    let mut m = CacheManager::new(CacheConfig {
        block_size: 1,
        num_blocks: blocks as u32,
        enable_prefix_caching: false,
    });
    let a = m
        .create_sequence(0, &(0..blocks as u32).collect::<Vec<_>>())
        .unwrap();
    let mut ids = m.block_table(a.seq).unwrap().to_vec();
    ids.sort_by_key(|b| b.index());
    for (b, &id) in ids.iter().enumerate() {
        for layer in 0..layers {
            for slot in 0..bs {
                let w = bl.width;
                let (k, v, _) = bl.slot_range(id, slot as u32, layer as u32, w, w).unwrap();
                assert_eq!(k, pool_offset(&pl, b, layer, 0, slot, 0, 0));
                assert_eq!(v, pool_offset(&pl, b, layer, 1, slot, 0, 0));
                assert_eq!(
                    k + w - 1,
                    pool_offset(&pl, b, layer, 0, slot, kv_heads - 1, head_dim - 1)
                );
            }
        }
    }
}
