//! Model-based property tests on the CPU backend. Harness: `tests/common/mod.rs`.

mod common;

use common::{op, run};
use kvcachex::{geometry::ModelGeometry, CacheConfig, PagedKvCache};
use proptest::prelude::*;

/// CPU cache with a host offload tier of `n` blocks: evicted prefixes are copied out and
/// restored, and every restored position must read back exactly what was computed.
fn with_tier(n: usize) -> impl FnOnce(&ModelGeometry, CacheConfig) -> PagedKvCache {
    move |g, cfg| {
        let mut c = PagedKvCache::new_cpu(g, cfg);
        c.enable_host_tier(n).unwrap();
        c
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn random_ops_tight_memory_prefix(ops in prop::collection::vec(op(), 1..80)) {
        run(ops, 10, true, PagedKvCache::new_cpu);
    }

    #[test]
    fn random_ops_roomy_memory_prefix(ops in prop::collection::vec(op(), 1..120)) {
        run(ops, 64, true, PagedKvCache::new_cpu);
    }

    #[test]
    fn random_ops_no_prefix(ops in prop::collection::vec(op(), 1..80)) {
        run(ops, 12, false, PagedKvCache::new_cpu);
    }

    #[test]
    fn random_ops_tight_memory_host_tier(ops in prop::collection::vec(op(), 1..100)) {
        run(ops, 10, true, with_tier(12));
    }

    #[test]
    fn random_ops_tight_memory_tiny_host_tier(ops in prop::collection::vec(op(), 1..100)) {
        run(ops, 8, true, with_tier(2));
    }
}
