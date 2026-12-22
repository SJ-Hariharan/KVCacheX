//! CUDA device-storage tests. Compiled only with `--features cuda`.
//!
//! These tests **fail** (they never skip) when no usable CUDA device is visible: building with
//! `--features cuda` is the explicit request for GPU validation. Select a device with
//! `KVX_CUDA_DEVICE=<ordinal>` (default 0). Run with `--test-threads=1` so memory accounting
//! tests are not disturbed by concurrent allocations.
#![cfg(feature = "cuda")]

mod common;

use kvcachex::storage::cuda::{device_count, device_info};
use kvcachex::storage::format as codec;
use kvcachex::{
    geometry::ModelGeometry, BlockCopy, CacheConfig, CacheManager, CudaKvFormat, CudaKvStorage, KvStorage,
    PagedKvCache, Residency, SeqId, StorageError,
};
use proptest::prelude::*;
use std::sync::Arc;

fn ordinal() -> usize {
    std::env::var("KVX_CUDA_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn require_gpu() -> kvcachex::CudaDeviceInfo {
    device_info(ordinal()).unwrap_or_else(|e| {
        panic!(
            "GPU tests were requested (--features cuda) but no usable CUDA device {} is available: {e}. \
             On Colab select Runtime > Change runtime type > GPU.",
            ordinal()
        )
    })
}

fn tiny() -> ModelGeometry {
    ModelGeometry::preset("tiny").unwrap()
}

fn storage(geom: &ModelGeometry, block_size: u32, blocks: u32) -> CudaKvStorage {
    require_gpu();
    CudaKvStorage::new(geom, block_size, blocks, ordinal())
        .unwrap_or_else(|e| panic!("allocating device storage: {e}"))
}

/// Block handles with indices `0..n` for direct storage tests (only the manager mints them).
fn ids(n: u32) -> Vec<kvcachex::BlockId> {
    let mut m = CacheManager::new(CacheConfig {
        block_size: 1,
        num_blocks: n,
        enable_prefix_caching: false,
    });
    let a = m.create_sequence(0, &(0..n).collect::<Vec<_>>()).unwrap();
    let mut v = m.block_table(a.seq).unwrap().to_vec();
    v.sort_by_key(|b| b.index());
    assert!(v.iter().enumerate().all(|(i, b)| b.index() as usize == i));
    v
}

fn pattern(block: u32, layer: u32, slot: usize, kv: u32, i: usize) -> f32 {
    (block * 1_000_000 + layer * 10_000 + kv * 5_000) as f32 + (slot * 64 + i) as f32
}

#[test]
fn device_is_visible_and_reported() {
    let info = require_gpu();
    assert!(info.device_count >= 1);
    assert!(info.total_mem_bytes > 0 && info.free_mem_bytes <= info.total_mem_bytes);
    assert!(!info.name.is_empty());
    eprintln!(
        "CUDA device {}: {} (cc {}.{}), {} MiB total, {} MiB free, {} device(s)",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.total_mem_bytes >> 20,
        info.free_mem_bytes >> 20,
        info.device_count
    );
}

#[test]
fn storage_is_device_resident() {
    let g = tiny();
    let s = storage(&g, 4, 8);
    assert_eq!(s.residency(), Residency::CudaDevice { ordinal: ordinal() });
    assert_eq!(s.device_bytes(), s.layout().total_bytes().unwrap());
}

#[test]
fn write_read_integrity_every_slot() {
    let g = tiny();
    let (bs, blocks) = (4u32, 6u32);
    let mut s = storage(&g, bs, blocks);
    let w = s.token_width();
    let b = ids(blocks);
    // Multi-slot writes of distinct values into every block/layer.
    for blk in 0..blocks {
        for l in 0..g.num_layers {
            let k: Vec<f32> = (0..bs as usize * w)
                .map(|i| pattern(blk, l, i / w, 0, i % w))
                .collect();
            let v: Vec<f32> = (0..bs as usize * w)
                .map(|i| pattern(blk, l, i / w, 1, i % w))
                .collect();
            s.write_slots(b[blk as usize], 0, l, &k, &v).unwrap();
        }
    }
    s.synchronize().unwrap();
    // Single-slot reads.
    let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
    for blk in 0..blocks {
        for l in 0..g.num_layers {
            for slot in 0..bs {
                s.read_slots_into(b[blk as usize], slot, l, &mut k, &mut v)
                    .unwrap();
                for i in 0..w {
                    assert_eq!(
                        k[i],
                        pattern(blk, l, slot as usize, 0, i),
                        "K blk {blk} l {l} slot {slot}"
                    );
                    assert_eq!(
                        v[i],
                        pattern(blk, l, slot as usize, 1, i),
                        "V blk {blk} l {l} slot {slot}"
                    );
                }
            }
        }
    }
    // Overwrite a middle range and read it back as a multi-slot read.
    let k2 = vec![-1.5; 2 * w];
    let v2 = vec![-2.5; 2 * w];
    s.write_slots(b[3], 1, 1, &k2, &v2).unwrap();
    let (mut k3, mut v3) = (vec![0.0; 4 * w], vec![0.0; 4 * w]);
    s.read_slots_into(b[3], 0, 1, &mut k3, &mut v3).unwrap();
    for slot in 0..4 {
        let expect_k = if (1..3).contains(&slot) {
            -1.5
        } else {
            pattern(3, 1, slot, 0, 0)
        };
        assert_eq!(k3[slot * w], expect_k, "slot {slot}");
    }
}

#[test]
fn copy_block_device_to_device_both_directions() {
    let g = tiny();
    let (bs, blocks) = (4u32, 6u32);
    let mut s = storage(&g, bs, blocks);
    let w = s.token_width();
    let b = ids(blocks);
    for blk in 0..blocks {
        for l in 0..g.num_layers {
            let k: Vec<f32> = (0..bs as usize * w)
                .map(|i| pattern(blk, l, i / w, 0, i % w))
                .collect();
            let v: Vec<f32> = (0..bs as usize * w)
                .map(|i| pattern(blk, l, i / w, 1, i % w))
                .collect();
            s.write_slots(b[blk as usize], 0, l, &k, &v).unwrap();
        }
    }
    // src < dst (adjacent), src > dst (far), and a copy into the last block.
    for &(src, dst) in &[(1u32, 2u32), (5, 0), (0, 5)] {
        s.copy_block(BlockCopy {
            src: b[src as usize],
            dst: b[dst as usize],
            slots: 3,
        })
        .unwrap();
        s.synchronize().unwrap();
        let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
        for l in 0..g.num_layers {
            for slot in 0..3u32 {
                s.read_slots_into(b[dst as usize], slot, l, &mut k, &mut v)
                    .unwrap();
                let (mut sk, mut sv) = (vec![0.0; w], vec![0.0; w]);
                s.read_slots_into(b[src as usize], slot, l, &mut sk, &mut sv)
                    .unwrap();
                assert_eq!(k, sk, "copy {src}->{dst} layer {l} slot {slot} K");
                assert_eq!(v, sv, "copy {src}->{dst} layer {l} slot {slot} V");
            }
        }
    }
    // Untouched blocks keep their original contents.
    let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
    for blk in [3u32, 4] {
        s.read_slots_into(b[blk as usize], 2, 1, &mut k, &mut v).unwrap();
        assert_eq!(k[0], pattern(blk, 1, 2, 0, 0));
        assert_eq!(v[w - 1], pattern(blk, 1, 2, 1, w - 1));
    }
}

#[test]
fn invalid_arguments_are_errors_not_panics() {
    let g = tiny();
    let mut s = storage(&g, 4, 3);
    let w = s.token_width();
    let b = ids(4); // index 3 is out of range for this 3-block storage
    let one = vec![0.0; w];
    assert!(matches!(
        s.write_slots(b[3], 0, 0, &one, &one),
        Err(StorageError::OutOfRange { what: "block", .. })
    ));
    assert!(matches!(
        s.write_slots(b[0], 0, 9, &one, &one),
        Err(StorageError::OutOfRange { what: "layer", .. })
    ));
    let five = vec![0.0; 5 * w];
    assert!(matches!(
        s.write_slots(b[0], 0, 0, &five, &five),
        Err(StorageError::OutOfRange { .. })
    ));
    assert!(matches!(
        s.write_slots(b[0], 0, 0, &one, &five),
        Err(StorageError::ShapeMismatch { .. })
    ));
    let (mut k, mut v) = (vec![0.0; w + 1], vec![0.0; w + 1]);
    assert!(matches!(
        s.read_slots_into(b[0], 0, 0, &mut k, &mut v),
        Err(StorageError::ShapeMismatch { .. })
    ));
    assert!(s
        .copy_block(BlockCopy {
            src: b[0],
            dst: b[0],
            slots: 1
        })
        .is_err());
    assert!(s
        .copy_block(BlockCopy {
            src: b[0],
            dst: b[3],
            slots: 1
        })
        .is_err());
    s.synchronize().unwrap(); // the context is still healthy
    assert!(matches!(
        CudaKvStorage::new(&g, 4, 3, device_count().unwrap() + 7),
        Err(StorageError::Unavailable(_))
    ));
}

#[test]
fn oversized_allocation_fails_cleanly_and_context_survives() {
    let info = require_gpu();
    let g = ModelGeometry::preset("llama-3-8b").unwrap();
    // f32 block of 16 tokens = 2 * 32 * 16 * 1024 * 4 B = 4 MiB; ask for ~2x device memory.
    let block_bytes = 2 * 32 * 16 * 1024 * 4;
    let blocks = (2 * info.total_mem_bytes / block_bytes) as u32 + 1;
    match CudaKvStorage::new(&g, 16, blocks, ordinal()) {
        Err(StorageError::Device(msg)) => assert!(msg.contains("allocating"), "{msg}"),
        Err(e) => panic!("expected a Device allocation error, got {e}"),
        Ok(_) => panic!("allocation of ~2x device memory unexpectedly succeeded"),
    }
    // A normal allocation still works afterwards.
    let s = storage(&tiny(), 4, 4);
    s.synchronize().unwrap();
}

#[test]
fn device_memory_is_returned_on_drop() {
    require_gpu();
    let g = ModelGeometry::preset("llama-3-8b").unwrap();
    let probe = storage(&tiny(), 1, 1);
    let (free0, _) = probe.mem_info().unwrap();
    const MIB: usize = 1 << 20;
    for _ in 0..5 {
        let s = CudaKvStorage::new(&g, 16, 64, ordinal()).unwrap(); // 64 x 4 MiB = 256 MiB
        let (free1, _) = s.mem_info().unwrap();
        assert!(
            free0.saturating_sub(free1) >= 250 * MIB,
            "allocation not visible in free memory: {free0} -> {free1}"
        );
        drop(s);
        probe.synchronize().unwrap();
    }
    let (free2, _) = probe.mem_info().unwrap();
    assert!(
        free2 + 16 * MIB >= free0,
        "device memory not returned: free {free0} -> {free2} bytes"
    );
}

#[test]
fn paged_cache_cow_on_device() {
    let g = tiny();
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 16,
        enable_prefix_caching: true,
    };
    let mut c = PagedKvCache::with_storage(cfg, storage(&g, 4, 16)).unwrap();
    let w = c.storage().token_width();
    let a = c.create_sequence(0, &[1, 2, 3, 4, 5, 6]).unwrap();
    for l in 0..g.num_layers {
        let k: Vec<f32> = (0..6 * w).map(|i| (l * 100) as f32 + i as f32).collect();
        c.write_range(a.seq, 0, l, &k, &k).unwrap();
    }
    c.mark_computed(a.seq, 6).unwrap();
    let b = c.fork(a.seq).unwrap();
    // Appending to the fork must copy the shared partial tail block device-to-device.
    c.append_tokens(b, &[7]).unwrap();
    assert_eq!(c.manager().counters().cow_copies, 1);
    let ta = c.manager().block_table(a.seq).unwrap().to_vec();
    let tb = c.manager().block_table(b).unwrap().to_vec();
    assert_ne!(ta[1], tb[1]);
    for l in 0..g.num_layers {
        c.write(b, 6, l, &vec![-9.0; w], &vec![-9.0; w]).unwrap();
    }
    c.mark_computed(b, 7).unwrap();
    c.synchronize().unwrap();
    let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
    for l in 0..g.num_layers {
        for p in 0..6 {
            for seq in [a.seq, b] {
                c.read_into(seq, p, l, &mut k, &mut v).unwrap();
                let base = (l * 100) as f32 + (p * w) as f32;
                assert_eq!(k[0], base, "{seq} pos {p} layer {l}");
                assert_eq!(v[w - 1], base + (w - 1) as f32);
            }
        }
        c.read_into(b, 6, l, &mut k, &mut v).unwrap();
        assert!(k.iter().all(|&x| x == -9.0));
    }
    c.release(a.seq).unwrap();
    c.release(b).unwrap();
    assert!(c.poison().is_none());
}

proptest! {
    // Fewer cases than the CPU suite: every step downloads every computed position from the device.
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    #[test]
    fn random_ops_on_device_match_model(ops in prop::collection::vec(common::op(), 1..60)) {
        common::run(ops, 10, true, |g, cfg| {
            PagedKvCache::with_storage(cfg, storage(g, cfg.block_size, cfg.num_blocks)).unwrap()
        });
    }

    /// Host offload tier over device storage: evicted blocks go device-to-host, restores go
    /// host-to-device, and every restored position must read back exactly.
    #[test]
    fn random_ops_on_device_with_host_tier_match_model(ops in prop::collection::vec(common::op(), 1..60)) {
        common::run(ops, 8, true, |g, cfg| {
            let mut c = PagedKvCache::with_storage(cfg, storage(g, cfg.block_size, cfg.num_blocks)).unwrap();
            c.enable_host_tier(6).unwrap();
            c
        });
    }

    /// The same for f16 and int8, whose blocks go through f32 on the way: reading gives the bits that
    /// decoding a direct encoding of the written values gives.
    #[test]
    fn random_ops_on_device_in_small_formats_match_model(ops in prop::collection::vec(common::op(), 1..60)) {
        require_gpu();
        for format in [CudaKvFormat::F16, CudaKvFormat::Int8] {
            let make = |g: &ModelGeometry, cfg: CacheConfig| {
                let (bs, n) = (cfg.block_size, cfg.num_blocks);
                let st = CudaKvStorage::new_with_format(g, bs, n, ordinal(), format).unwrap();
                let mut c = PagedKvCache::with_storage(cfg, st).unwrap();
                c.enable_host_tier(6).unwrap();
                c
            };
            let check = |c: &PagedKvCache<CudaKvStorage>, seq: SeqId, p: usize, l: u32, k: &[f32], v: &[f32]| {
                let (mut k2, mut v2) = (vec![0.0f32; k.len()], vec![0.0f32; v.len()]);
                c.read_into(seq, p, l, &mut k2, &mut v2).unwrap();
                let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                // The harness geometry is `tiny`: head_dim 8.
                let stored = |x: &[f32]| bits(&match format {
                    CudaKvFormat::Int8 => {
                        let (mut q, mut s) = (vec![0i8; x.len()], vec![0f32; x.len() / 8]);
                        let mut y = vec![0f32; x.len()];
                        codec::encode_int8(x, &mut q, &mut s, 8);
                        codec::decode_int8(&q, &s, &mut y, 8);
                        y
                    }
                    _ => x.iter().map(|&x| codec::f16_bits_to_f32(codec::f32_to_f16_bits(x))).collect(),
                });
                bits(&k2) == stored(k) && bits(&v2) == stored(v)
            };
            common::run_with(ops.clone(), 8, true, make, check);
        }
    }
}

#[test]
fn device_side_write_and_gather_match_host_path() {
    // K/V written from device buffers and gathered into device buffers (no PCIe) must equal what
    // the host-side API stores and reads, across block boundaries and after a COW fork.
    require_gpu();
    let g = tiny();
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 16,
        enable_prefix_caching: false,
    };
    let ctx = cudarc::driver::CudaContext::new(ordinal()).unwrap();
    let stream = ctx.new_stream().unwrap();
    let st = CudaKvStorage::on_stream(stream.clone(), &g, 4, 16).unwrap();
    assert!(Arc::ptr_eq(st.stream(), &stream));
    let mut c = PagedKvCache::with_storage(cfg, st).unwrap();
    let w = c.storage().token_width();
    let prompt: Vec<u32> = (0..10).collect();
    let a = c.create_sequence(0, &prompt).unwrap();
    for layer in 0..g.num_layers {
        let k: Vec<f32> = (0..10 * w).map(|i| (layer as usize * 1000 + i) as f32).collect();
        let v: Vec<f32> = k.iter().map(|x| -x - 0.5).collect();
        let (kd, vd) = (stream.clone_htod(&k).unwrap(), stream.clone_htod(&v).unwrap());
        // Two device writes: positions 0..3 and 3..10 (crosses blocks 0/1/2).
        c.write_range_device(a.seq, 0, layer, &kd.slice(0..3 * w), &vd.slice(0..3 * w))
            .unwrap();
        c.write_range_device(a.seq, 3, layer, &kd.slice(3 * w..), &vd.slice(3 * w..))
            .unwrap();
        // Gather an unaligned window on the device, then download it once to check.
        let mut ko = stream.alloc_zeros::<f32>(7 * w).unwrap();
        let mut vo = stream.alloc_zeros::<f32>(7 * w).unwrap();
        c.gather_range_device(a.seq, 2, layer, &mut ko.as_view_mut(), &mut vo.as_view_mut())
            .unwrap();
        assert_eq!(stream.clone_dtoh(&ko).unwrap(), k[2 * w..9 * w]);
        assert_eq!(stream.clone_dtoh(&vo).unwrap(), v[2 * w..9 * w]);
        // The host API sees the same values.
        let (mut kh, mut vh) = (vec![0.0; 10 * w], vec![0.0; 10 * w]);
        c.read_range_into(a.seq, 0, layer, &mut kh, &mut vh).unwrap();
        assert_eq!(kh, k);
        assert_eq!(vh, v);
    }
    c.mark_computed(a.seq, 10).unwrap();
    // Fork, then append to the child: the shared partial block is copied device-to-device.
    let b = c.fork(a.seq).unwrap();
    c.append_tokens(b, &[99]).unwrap();
    let mut ko = stream.alloc_zeros::<f32>(10 * w).unwrap();
    let mut vo = stream.alloc_zeros::<f32>(10 * w).unwrap();
    c.gather_range_device(b, 0, 1, &mut ko.as_view_mut(), &mut vo.as_view_mut())
        .unwrap();
    let k1: Vec<f32> = (0..10 * w).map(|i| (1000 + i) as f32).collect();
    assert_eq!(stream.clone_dtoh(&ko).unwrap(), k1);
    // Shape and range errors are reported, not panics, and do not poison.
    let mut bad = stream.alloc_zeros::<f32>(3).unwrap();
    let mut bad2 = stream.alloc_zeros::<f32>(3).unwrap();
    assert!(c
        .gather_range_device(a.seq, 0, 0, &mut bad.as_view_mut(), &mut bad2.as_view_mut())
        .is_err());
    let mut big = stream.alloc_zeros::<f32>(11 * w).unwrap();
    let mut big2 = stream.alloc_zeros::<f32>(11 * w).unwrap();
    assert!(c
        .gather_range_device(a.seq, 0, 0, &mut big.as_view_mut(), &mut big2.as_view_mut())
        .is_err());
    let one = stream.alloc_zeros::<f32>(w).unwrap();
    assert!(c
        .write_range_device(a.seq, 0, 0, &one.slice(..), &one.slice(..))
        .is_err()); // already computed
    assert!(c.poison().is_none());
    c.synchronize().unwrap();
    c.manager().check_invariants().unwrap();
}

// ---------------------------------------------------------------------------------------------
// Added for the GPU-validation release: ordering, boundaries, partial-block COW, lifecycle.

/// Deterministic K/V value for (sequence tag, position, layer, K/V, element), independent of
/// where KVCacheX stores it: every readback is checked against this, not against a stored copy.
fn kv_ref(tag: u32, pos: usize, layer: u32, kv: u32, e: usize) -> f32 {
    (tag * 1_000_000 + layer * 100_000 + kv * 50_000) as f32 + (pos * 97 + e) as f32
}

fn kv_rows(tag: u32, start: usize, n: usize, layer: u32, kv: u32, w: usize) -> Vec<f32> {
    (0..n * w)
        .map(|i| kv_ref(tag, start + i / w, layer, kv, i % w))
        .collect()
}

#[test]
fn device_writes_from_another_stream_are_ordered() {
    // K/V produced on stream B are written into storage on stream A with no explicit
    // synchronization between them. cudarc's per-buffer event tracking must order the copies.
    require_gpu();
    let g = tiny();
    let ctx = cudarc::driver::CudaContext::new(ordinal()).unwrap();
    let (sa, sb) = (ctx.new_stream().unwrap(), ctx.new_stream().unwrap());
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 8,
        enable_prefix_caching: false,
    };
    let mut c =
        PagedKvCache::with_storage(cfg, CudaKvStorage::on_stream(sa.clone(), &g, 4, 8).unwrap()).unwrap();
    let w = c.storage().token_width();
    let a = c.create_sequence(0, &(0..13).collect::<Vec<_>>()).unwrap();
    for layer in 0..g.num_layers {
        let (k, v) = (kv_rows(1, 0, 13, layer, 0, w), kv_rows(1, 0, 13, layer, 1, w));
        let mut kd = sb.alloc_zeros::<f32>(k.len()).unwrap();
        let mut vd = sb.alloc_zeros::<f32>(v.len()).unwrap();
        sb.memcpy_htod(&k, &mut kd).unwrap();
        sb.memcpy_htod(&v, &mut vd).unwrap();
        c.write_range_device(a.seq, 0, layer, &kd.as_view(), &vd.as_view())
            .unwrap();
    }
    let (mut k, mut v) = (vec![0.0; 13 * w], vec![0.0; 13 * w]);
    for layer in 0..g.num_layers {
        c.read_range_into(a.seq, 0, layer, &mut k, &mut v).unwrap();
        assert_eq!(k, kv_rows(1, 0, 13, layer, 0, w), "layer {layer} K");
        assert_eq!(v, kv_rows(1, 0, 13, layer, 1, w), "layer {layer} V");
    }
}

#[test]
fn many_queued_operations_complete_in_order_without_intermediate_syncs() {
    // Writes, COW copies and device gathers are only queued; one synchronize at the end. The
    // final contents must reflect stream order exactly.
    require_gpu();
    let g = tiny();
    let bs = 4u32;
    let cfg = CacheConfig {
        block_size: bs,
        num_blocks: 64,
        enable_prefix_caching: false,
    };
    let mut c = PagedKvCache::with_storage(cfg, storage(&g, bs, 64)).unwrap();
    let w = c.storage().token_width();
    let stream = c.storage().stream().clone();
    let root = c.create_sequence(0, &(0..6).collect::<Vec<_>>()).unwrap().seq;
    for layer in 0..g.num_layers {
        let (k, v) = (kv_rows(7, 0, 6, layer, 0, w), kv_rows(7, 0, 6, layer, 1, w));
        let (kd, vd) = (stream.clone_htod(&k).unwrap(), stream.clone_htod(&v).unwrap());
        c.write_range_device(root, 0, layer, &kd.as_view(), &vd.as_view())
            .unwrap();
    }
    c.mark_computed(root, 6).unwrap();
    // Eight forks, each appending its own tokens: eight COW copies of the partial tail, queued.
    let mut kids = Vec::new();
    for t in 0..8u32 {
        let kid = c.fork(root).unwrap();
        c.append_tokens(kid, &[100 + t, 200 + t, 300 + t]).unwrap();
        for layer in 0..g.num_layers {
            let (k, v) = (
                kv_rows(10 + t, 6, 3, layer, 0, w),
                kv_rows(10 + t, 6, 3, layer, 1, w),
            );
            let (kd, vd) = (stream.clone_htod(&k).unwrap(), stream.clone_htod(&v).unwrap());
            c.write_range_device(kid, 6, layer, &kd.as_view(), &vd.as_view())
                .unwrap();
        }
        c.mark_computed(kid, 9).unwrap();
        kids.push((t, kid));
    }
    assert_eq!(c.manager().counters().cow_copies, 8);
    // Gather every child on the device (queued), then synchronize once and check.
    let mut outs = Vec::new();
    for &(t, kid) in &kids {
        let mut ko = stream.alloc_zeros::<f32>(9 * w).unwrap();
        let mut vo = stream.alloc_zeros::<f32>(9 * w).unwrap();
        c.gather_range_device(kid, 0, 1, &mut ko.as_view_mut(), &mut vo.as_view_mut())
            .unwrap();
        outs.push((t, ko, vo));
    }
    c.synchronize().unwrap();
    for (t, ko, vo) in outs {
        let (k, v) = (stream.clone_dtoh(&ko).unwrap(), stream.clone_dtoh(&vo).unwrap());
        let mut want_k = kv_rows(7, 0, 6, 1, 0, w);
        want_k.extend(kv_rows(10 + t, 6, 3, 1, 0, w));
        let mut want_v = kv_rows(7, 0, 6, 1, 1, w);
        want_v.extend(kv_rows(10 + t, 6, 3, 1, 1, w));
        assert_eq!(k, want_k, "child {t} K");
        assert_eq!(v, want_v, "child {t} V");
    }
    c.manager().check_invariants().unwrap();
}

#[test]
fn partial_block_cow_when_parent_and_child_both_append() {
    // Parent and child share a partial tail (3 of 4 slots). Both append: each gets its own copy,
    // and neither sees the other's new token.
    require_gpu();
    let g = tiny();
    let cfg = CacheConfig {
        block_size: 4,
        num_blocks: 16,
        enable_prefix_caching: false,
    };
    let mut c = PagedKvCache::with_storage(cfg, storage(&g, 4, 16)).unwrap();
    let w = c.storage().token_width();
    let p = c.create_sequence(0, &[1, 2, 3, 4, 5, 6, 7]).unwrap().seq;
    for layer in 0..g.num_layers {
        c.write_range(
            p,
            0,
            layer,
            &kv_rows(1, 0, 7, layer, 0, w),
            &kv_rows(1, 0, 7, layer, 1, w),
        )
        .unwrap();
    }
    c.mark_computed(p, 7).unwrap();
    let ch = c.fork(p).unwrap();
    c.append_tokens(ch, &[8]).unwrap(); // child copies the shared tail
    c.append_tokens(p, &[9]).unwrap(); // tail no longer shared: parent writes in place
    assert_eq!(c.manager().counters().cow_copies, 1);
    for layer in 0..g.num_layers {
        c.write(
            ch,
            7,
            layer,
            &kv_rows(2, 7, 1, layer, 0, w),
            &kv_rows(2, 7, 1, layer, 1, w),
        )
        .unwrap();
        c.write(
            p,
            7,
            layer,
            &kv_rows(3, 7, 1, layer, 0, w),
            &kv_rows(3, 7, 1, layer, 1, w),
        )
        .unwrap();
    }
    let (mut k, mut v) = (vec![0.0; 8 * w], vec![0.0; 8 * w]);
    for (seq, tag) in [(p, 3u32), (ch, 2u32)] {
        for layer in 0..g.num_layers {
            c.read_range_into(seq, 0, layer, &mut k, &mut v).unwrap();
            let mut want = kv_rows(1, 0, 7, layer, 0, w);
            want.extend(kv_rows(tag, 7, 1, layer, 0, w));
            assert_eq!(k, want, "seq tag {tag} layer {layer} K");
        }
    }
    c.manager().check_invariants().unwrap();
}

#[test]
fn device_range_boundaries_and_invalid_inputs() {
    require_gpu();
    let g = tiny();
    let bs = 4usize;
    let cfg = CacheConfig {
        block_size: bs as u32,
        num_blocks: 8,
        enable_prefix_caching: false,
    };
    let mut c = PagedKvCache::with_storage(cfg, storage(&g, bs as u32, 8)).unwrap();
    let w = c.storage().token_width();
    let stream = c.storage().stream().clone();
    let a = c.create_sequence(0, &(0..12).collect::<Vec<_>>()).unwrap().seq;
    // (start, n): exactly one block, ending on a boundary, starting at the last slot, 1 slot.
    for (start, n) in [(0usize, 4usize), (4, 4), (3, 2), (7, 1), (8, 4)] {
        let (k, v) = (kv_rows(5, start, n, 0, 0, w), kv_rows(5, start, n, 0, 1, w));
        let (kd, vd) = (stream.clone_htod(&k).unwrap(), stream.clone_htod(&v).unwrap());
        c.write_range_device(a, start, 0, &kd.as_view(), &vd.as_view())
            .unwrap();
    }
    for (start, n) in [(0usize, 12usize), (3, 2), (4, 4), (11, 1)] {
        let mut ko = stream.alloc_zeros::<f32>(n * w).unwrap();
        let mut vo = stream.alloc_zeros::<f32>(n * w).unwrap();
        c.gather_range_device(a, start, 0, &mut ko.as_view_mut(), &mut vo.as_view_mut())
            .unwrap();
        assert_eq!(
            stream.clone_dtoh(&ko).unwrap(),
            kv_rows(5, start, n, 0, 0, w),
            "{start}+{n}"
        );
        assert_eq!(
            stream.clone_dtoh(&vo).unwrap(),
            kv_rows(5, start, n, 0, 1, w),
            "{start}+{n}"
        );
    }
    // Empty buffers, mismatched K/V lengths, past-the-end ranges, bad layer, huge start.
    let empty = stream.alloc_zeros::<f32>(w).unwrap();
    let e = empty.slice(0..0);
    assert!(
        c.write_range_device(a, 0, 0, &e, &e).is_err(),
        "empty device range"
    );
    let one = stream.alloc_zeros::<f32>(w).unwrap();
    let two = stream.alloc_zeros::<f32>(2 * w).unwrap();
    assert!(c
        .write_range_device(a, 0, 0, &one.as_view(), &two.as_view())
        .is_err());
    assert!(c
        .write_range_device(a, 12, 0, &one.as_view(), &one.as_view())
        .is_err());
    assert!(c
        .write_range_device(a, usize::MAX, 0, &one.as_view(), &one.as_view())
        .is_err());
    assert!(c
        .write_range_device(a, 0, 99, &one.as_view(), &one.as_view())
        .is_err());
    let (mut ko, mut vo) = (
        stream.alloc_zeros::<f32>(w).unwrap(),
        stream.alloc_zeros::<f32>(w).unwrap(),
    );
    assert!(c
        .gather_range_device(a, usize::MAX, 0, &mut ko.as_view_mut(), &mut vo.as_view_mut())
        .is_err());
    // Storage-level device APIs reject an out-of-range block id.
    let b = ids(9);
    assert!(matches!(
        c.storage()
            .read_slots_to_device(b[8], 0, 0, &mut ko.as_view_mut(), &mut vo.as_view_mut()),
        Err(StorageError::OutOfRange { what: "block", .. })
    ));
    assert!(c.poison().is_none(), "argument errors must not poison");
    c.synchronize().unwrap();
}

#[test]
fn repeated_cache_create_fill_drop_cycles() {
    // Whole caches on the device, built, filled, read and dropped repeatedly: no leak, no stale
    // data (each cycle uses different values and checks them).
    require_gpu();
    let g = ModelGeometry::preset("llama-3-8b").unwrap();
    let probe = storage(&tiny(), 1, 1);
    let (free0, _) = probe.mem_info().unwrap();
    let cfg = CacheConfig {
        block_size: 16,
        num_blocks: 32, // 32 x 4 MiB
        enable_prefix_caching: true,
    };
    for cycle in 0..10u32 {
        let mut c =
            PagedKvCache::with_storage(cfg, CudaKvStorage::new(&g, 16, 32, ordinal()).unwrap()).unwrap();
        let w = c.storage().token_width();
        let a = c.create_sequence(0, &(0..40).collect::<Vec<_>>()).unwrap().seq;
        for layer in [0u32, 31] {
            c.write_range(
                a,
                0,
                layer,
                &kv_rows(cycle, 0, 40, layer, 0, w),
                &kv_rows(cycle, 0, 40, layer, 1, w),
            )
            .unwrap();
        }
        let (mut k, mut v) = (vec![0.0; 40 * w], vec![0.0; 40 * w]);
        c.read_range_into(a, 0, 31, &mut k, &mut v).unwrap();
        assert_eq!(k, kv_rows(cycle, 0, 40, 31, 0, w), "cycle {cycle}");
        c.release(a).unwrap();
        drop(c);
    }
    probe.synchronize().unwrap();
    let (free1, _) = probe.mem_info().unwrap();
    assert!(
        free1 + (16 << 20) >= free0,
        "device memory not returned after cycles: {free0} -> {free1}"
    );
}
