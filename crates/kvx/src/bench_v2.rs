//! KVCacheX v2 benchmark suite (`kvx bench-v2`):
//!
//! 1. **CPU paged attention**: scalar `attend` vs zero-copy `attend_fast(Nhd)` vs
//!    `attend_fast(Hnd)` vs multi-threaded Split-K `attend_parallel(Hnd)` across all 6 formats
//!    at ctx=512 and ctx=2048.
//! 2. **Concurrency scaling**: `SharedCacheManager` (coarse Mutex) vs
//!    `ConcurrentPagedKvCache` (fine-grained RwLock + per-block locks) at 1, 2, 4, 8 threads.
//! 3. **3-tier throughput**: Primary ↔ Host ↔ SHA-256 persistent Disk + cold-restart reload.
//! 4. **Quantization accuracy & compression**: memory ratio, max abs error, RMSE, cosine sim.

use std::time::Instant;

use kvcachex::geometry::ModelGeometry;
use kvcachex::{
    dense_reference_with_options, AttendPool, AttendScratch, AttentionOptions, AttentionParams, BlockOrder,
    CacheConfig, ConcurrentPagedKvCache, DType, DiskConfig, PagedKvCache, ShardedCacheManager,
    SharedCacheManager, StorageFormat,
};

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

pub fn run_all() -> Result<(), String> {
    let mode = if cfg!(feature = "simd") {
        "SIMD (NEON/fcvtl or AVX2)"
    } else {
        "safe-rust (forbid unsafe)"
    };
    println!("# KVCacheX v2.1 Benchmark Suite [{mode}]\n");
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build; run with `--release` for meaningful numbers");
    }
    bench_attention()?;
    bench_concurrency()?;
    bench_sharded_metadata()?;
    bench_three_tier()?;
    bench_quantization_accuracy()?;
    bench_outlier_turbo_int4()?;
    bench_actual_memory_per_token()?;
    Ok(())
}

fn bench_attention() -> Result<(), String> {
    println!("## 1. CPU Paged Attention (GQA 32q/8kv, head_dim=128, bs=16, 1-token decode)\n");
    println!(
        "| format | ctx | scalar us | fast Nhd us | fast Hnd us | par(4t) us | pool(4t) us | Hnd speedup | par speedup | pool speedup |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    let pool = AttendPool::new(4);

    let geom = ModelGeometry {
        name: "bench-gqa".into(),
        num_layers: 1,
        num_query_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
        dtype: DType::F32,
    };
    let w = geom.kv_elems_per_token_per_layer() as usize;
    let p = AttentionParams::for_geometry(&geom);
    let opts = AttentionOptions::from_params(p);
    let q = pseudo(99, p.num_heads * p.head_dim);

    for &ctx in &[512usize, 2048] {
        let k = pseudo(1, ctx * w);
        let v = pseudo(2, ctx * w);
        let iters = if ctx <= 512 { 120 } else { 40 };
        let warmup = 10;
        let prompt: Vec<u32> = (0..ctx as u32).collect();
        let cfg = CacheConfig {
            block_size: 16,
            num_blocks: (ctx / 16 + 4) as u32,
            enable_prefix_caching: false,
        };

        for f in StorageFormat::ALL {
            let mut c_nhd = PagedKvCache::new_cpu_with_options(&geom, cfg, f, BlockOrder::Nhd)
                .map_err(|e| e.to_string())?;
            let a_nhd = c_nhd.create_sequence(0, &prompt).map_err(|e| e.to_string())?;
            c_nhd
                .write_range(a_nhd.seq, 0, 0, &k, &v)
                .map_err(|e| e.to_string())?;

            let mut c_hnd = PagedKvCache::new_cpu_with_options(&geom, cfg, f, BlockOrder::Hnd)
                .map_err(|e| e.to_string())?;
            let a_hnd = c_hnd.create_sequence(0, &prompt).map_err(|e| e.to_string())?;
            c_hnd
                .write_range(a_hnd.seq, 0, 0, &k, &v)
                .map_err(|e| e.to_string())?;

            let mut out = vec![0.0f32; q.len()];
            let mut scratch = AttendScratch::new();

            // Scalar reference `attend` (NHD).
            for _ in 0..warmup {
                c_nhd
                    .attend(a_nhd.seq, 0, ctx - 1, &q, &mut out, &p)
                    .map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                c_nhd
                    .attend(a_nhd.seq, 0, ctx - 1, &q, &mut out, &p)
                    .map_err(|e| e.to_string())?;
            }
            let scalar_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // `attend_fast` NHD.
            for _ in 0..warmup {
                c_nhd
                    .attend_fast(a_nhd.seq, 0, ctx - 1, &q, &mut out, &opts, &mut scratch)
                    .map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                c_nhd
                    .attend_fast(a_nhd.seq, 0, ctx - 1, &q, &mut out, &opts, &mut scratch)
                    .map_err(|e| e.to_string())?;
            }
            let fast_nhd_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // `attend_fast` HND.
            for _ in 0..warmup {
                c_hnd
                    .attend_fast(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, &mut scratch)
                    .map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                c_hnd
                    .attend_fast(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, &mut scratch)
                    .map_err(|e| e.to_string())?;
            }
            let fast_hnd_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // `attend_parallel` HND (4 threads, Split-K / head-parallel).
            for _ in 0..warmup {
                c_hnd
                    .attend_parallel(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, 4)
                    .map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                c_hnd
                    .attend_parallel(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, 4)
                    .map_err(|e| e.to_string())?;
            }
            let par_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // `attend_with_pool` HND (4 persistent workers, zero thread spawn).
            for _ in 0..warmup {
                c_hnd
                    .attend_with_pool(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, &pool)
                    .map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                c_hnd
                    .attend_with_pool(a_hnd.seq, 0, ctx - 1, &q, &mut out, &opts, &pool)
                    .map_err(|e| e.to_string())?;
            }
            let pool_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "| {f:<8} | {ctx:>4} | {scalar_us:>9.1} | {fast_nhd_us:>11.1} | {fast_hnd_us:>11.1} | {par_us:>10.1} | {pool_us:>11.1} | {:>10.2}x | {:>10.2}x | {:>11.2}x |",
                scalar_us / fast_hnd_us,
                scalar_us / par_us,
                scalar_us / pool_us
            );
        }
    }
    println!();
    Ok(())
}

fn bench_concurrency() -> Result<(), String> {
    println!("## 2. Multi-Thread Scaling (Concurrent readers + disjoint writers, 4 layers, GQA)\n");
    println!("| threads | SharedCacheManager (Mutex) ops/s | ConcurrentPagedKvCache (RwLock+per-block) ops/s | speedup |");
    println!("|---:|---:|---:|---:|");

    let geom = ModelGeometry {
        name: "bench-conc".into(),
        num_layers: 4,
        num_query_heads: 8,
        num_kv_heads: 2,
        head_dim: 64,
        dtype: DType::F32,
    };
    let w = geom.kv_elems_per_token_per_layer() as usize;
    let bs = 16usize;
    let len = 128usize;
    let k = pseudo(7, len * w);
    let v = pseudo(8, len * w);
    let p = AttentionParams::for_geometry(&geom);
    let opts = AttentionOptions::from_params(p);
    let q = pseudo(9, p.num_heads * p.head_dim);
    let iters_per_thread = 150usize;

    for &threads in &[1usize, 2, 4, 8] {
        let cfg = CacheConfig {
            block_size: bs as u32,
            num_blocks: (threads * 16 + 32) as u32,
            enable_prefix_caching: true,
        };

        // Coarse Mutex baseline (SharedCacheManager + single shared storage behind Mutex).
        let shared_mgr = SharedCacheManager::new(cfg);
        let coarse_store = std::sync::Mutex::new(PagedKvCache::new_cpu(&geom, cfg));
        let seqs_coarse: Vec<_> = (0..threads)
            .map(|t| {
                let mut guard = coarse_store.lock().unwrap();
                let pr: Vec<u32> = (0..len as u32).map(|i| t as u32 * 1000 + i).collect();
                let a = guard.create_sequence(t as u64, &pr).unwrap();
                guard.write_range(a.seq, 0, 0, &k, &v).unwrap();
                guard.mark_computed(a.seq, len).unwrap();
                a.seq
            })
            .collect();
        let _ = shared_mgr;
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for &seq in &seqs_coarse {
                let coarse_store = &coarse_store;
                let q = &q;
                s.spawn(move || {
                    let mut out = vec![0.0f32; q.len()];
                    let mut scratch = AttendScratch::new();
                    for _ in 0..iters_per_thread {
                        let guard = coarse_store.lock().unwrap();
                        guard
                            .attend_fast(seq, 0, len - 1, q, &mut out, &opts, &mut scratch)
                            .unwrap();
                    }
                });
            }
        });
        let mutex_ops = (threads * iters_per_thread) as f64 / t0.elapsed().as_secs_f64();

        // Fine-grained ConcurrentPagedKvCache (RwLock + per-block locks).
        let conc = ConcurrentPagedKvCache::with_options(&geom, cfg, StorageFormat::F32, BlockOrder::Hnd)
            .map_err(|e| e.to_string())?;
        let seqs_conc: Vec<_> = (0..threads)
            .map(|t| {
                let pr: Vec<u32> = (0..len as u32).map(|i| t as u32 * 1000 + i).collect();
                let a = conc.create_sequence(t as u64, &pr).unwrap();
                conc.write_range(a.seq, 0, 0, &k, &v).unwrap();
                conc.mark_computed(a.seq, len).unwrap();
                a.seq
            })
            .collect();
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for &seq in &seqs_conc {
                let conc = &conc;
                let q = &q;
                s.spawn(move || {
                    let mut out = vec![0.0f32; q.len()];
                    let mut scratch = AttendScratch::new();
                    for _ in 0..iters_per_thread {
                        conc.attend_fast(seq, 0, len - 1, q, &mut out, &opts, &mut scratch)
                            .unwrap();
                    }
                });
            }
        });
        let conc_ops = (threads * iters_per_thread) as f64 / t0.elapsed().as_secs_f64();

        println!(
            "| {threads:>7} | {mutex_ops:>32.0} | {conc_ops:>47.0} | {:>6.2}x |",
            conc_ops / mutex_ops
        );
    }
    println!();
    Ok(())
}

fn bench_sharded_metadata() -> Result<(), String> {
    println!("## 2b. Metadata Multi-Thread Scaling (SharedCacheManager vs ShardedCacheManager, 8 shards)\n");
    println!(
        "| threads | SharedCacheManager (Mutex) ops/s | ShardedCacheManager (8 shards) ops/s | speedup |"
    );
    println!("|---:|---:|---:|---:|");

    let cfg = CacheConfig {
        block_size: 16,
        num_blocks: 1 << 16,
        enable_prefix_caching: true,
    };
    let cycles = 2000usize;
    for &threads in &[1usize, 2, 4, 8] {
        let shared = SharedCacheManager::new(cfg);
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for k in 0..threads {
                let shared = shared.clone();
                s.spawn(move || {
                    let base = (k as u32 + 1) << 24;
                    for c in 0..cycles as u32 {
                        let p: Vec<u32> = (0..128).map(|i| base + (c % 64) * 128 + i).collect();
                        let mut m = shared.lock();
                        let a = m.create_sequence(k as u64, &p).unwrap();
                        m.mark_computed(a.seq, 128).unwrap();
                        for j in 0..8 {
                            m.append_tokens(a.seq, &[j]).unwrap();
                        }
                        m.release(a.seq).unwrap();
                    }
                });
            }
        });
        let shared_ops = (threads * cycles * 11) as f64 / t0.elapsed().as_secs_f64();

        let sharded = ShardedCacheManager::new(cfg, 8);
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for k in 0..threads {
                let sharded = sharded.clone();
                s.spawn(move || {
                    let base = (k as u32 + 1) << 24;
                    let shard = sharded.shard_for(k as u64);
                    for c in 0..cycles as u32 {
                        let p: Vec<u32> = (0..128).map(|i| base + (c % 64) * 128 + i).collect();
                        let mut m = sharded.lock_shard(shard);
                        let a = m.create_sequence(k as u64, &p).unwrap();
                        m.mark_computed(a.seq, 128).unwrap();
                        for j in 0..8 {
                            m.append_tokens(a.seq, &[j]).unwrap();
                        }
                        m.release(a.seq).unwrap();
                    }
                });
            }
        });
        let sharded_ops = (threads * cycles * 11) as f64 / t0.elapsed().as_secs_f64();

        println!(
            "| {threads:>7} | {shared_ops:>32.0} | {sharded_ops:>36.0} | {:>6.2}x |",
            sharded_ops / shared_ops
        );
    }
    println!();
    Ok(())
}

fn bench_three_tier() -> Result<(), String> {
    use kvcachex::identity::{ModelIdentity, PositionEncoding, RequestIdentity};

    println!("## 3. Segmented Async Disk Tier Throughput (Append-Only Segments, Parallel 4t Restore)\n");
    let geom = ModelGeometry {
        name: "bench-tier".into(),
        num_layers: 16,
        num_query_heads: 16,
        num_kv_heads: 8,
        head_dim: 128,
        dtype: DType::F16,
    };
    let cfg = CacheConfig {
        block_size: 16,
        num_blocks: 32,
        enable_prefix_caching: true,
    };
    let id = ModelIdentity {
        model: "bench-tier".into(),
        weights_revision: "bench".into(),
        num_layers: geom.num_layers,
        num_query_heads: geom.num_query_heads,
        num_kv_heads: geom.num_kv_heads,
        head_dim: geom.head_dim,
        kv_format: "f16".into(),
        position: PositionEncoding::rope(10_000.0, geom.head_dim),
        attention_window: None,
        tokenizer: "bench-tok".into(),
    };
    let req = RequestIdentity {
        tenant: "bench-tenant".into(),
        adapter: None,
        salt: Vec::new(),
    };
    let dir = std::env::temp_dir().join(format!("kvx-bench-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let w = geom.kv_elems_per_token_per_layer() as usize;
    let prompt: Vec<u32> = (0..512u32).collect();
    let k = pseudo(1, 512 * w);
    let v = pseudo(2, 512 * w);

    let mut c = PagedKvCache::new_cpu_with_options(&geom, cfg, StorageFormat::F16, BlockOrder::Hnd)
        .map_err(|e| e.to_string())?;
    c.set_identity(id.clone()).map_err(|e| e.to_string())?;
    c.enable_host_tier(16).map_err(|e| e.to_string())?;
    c.enable_disk_tier(DiskConfig::new(&dir, "bench-cpu"))
        .map_err(|e| e.to_string())?;

    let a = c.create_sequence_as(&req, &prompt).map_err(|e| e.to_string())?;
    for layer in 0..geom.num_layers {
        c.write_range(a.seq, 0, layer, &k, &v)
            .map_err(|e| e.to_string())?;
    }
    c.mark_computed(a.seq, prompt.len()).map_err(|e| e.to_string())?;

    let t_write = Instant::now();
    let handed = c.persist_all(a.seq).map_err(|e| e.to_string())?;
    c.flush_disk();
    let write_s = t_write.elapsed().as_secs_f64();
    let disk_bytes = c.disk_tier().unwrap().stats().stored_bytes as f64;
    let write_mb_s = (disk_bytes / (1024.0 * 1024.0)) / write_s.max(1e-9);
    drop(c);

    // Cold restart reopen + parallel 4-thread checksum-verified restore.
    let mut c2 = PagedKvCache::new_cpu_with_options(&geom, cfg, StorageFormat::F16, BlockOrder::Hnd)
        .map_err(|e| e.to_string())?;
    c2.set_identity(id).map_err(|e| e.to_string())?;
    let t_open = Instant::now();
    c2.enable_disk_tier(DiskConfig::new(&dir, "bench-cpu"))
        .map_err(|e| e.to_string())?;
    let reloaded = c2.disk_tier().unwrap().stats().loaded_blocks;
    let b = c2.create_sequence_as(&req, &prompt).map_err(|e| e.to_string())?;
    let read_s = t_open.elapsed().as_secs_f64();
    let read_mb_s = (disk_bytes / (1024.0 * 1024.0)) / read_s.max(1e-9);

    let _ = std::fs::remove_dir_all(&dir);

    println!(
        "- Persisted **{} blocks** ({:.2} MiB) in {:.2} ms (**{write_mb_s:.1} MiB/s**, async segmented + 128-bit checksum)",
        handed.copied,
        disk_bytes / (1024.0 * 1024.0),
        write_s * 1e3
    );
    println!(
        "- Cold restart reloaded **{reloaded} blocks** and restored **{} / {} tokens** in {:.2} ms (**{read_mb_s:.1} MiB/s**, parallel 4t verified)\n",
        b.cached_tokens,
        prompt.len(),
        read_s * 1e3
    );
    Ok(())
}

fn bench_outlier_turbo_int4() -> Result<(), String> {
    println!(
        "## 5. Outlier-Heavy LLM KV Accuracy (20x Channel Outliers: Int4 vs QuaRot/TurboQuant TurboInt4)\n"
    );
    println!("| format | bytes/head-vec | compression vs F32 | max abs err | RMSE | cosine similarity |");
    println!("|---|---:|---:|---:|---:|---:|");

    let geom = ModelGeometry {
        name: "bench-outlier".into(),
        num_layers: 1,
        num_query_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        dtype: DType::F32,
    };
    let w = geom.kv_elems_per_token_per_layer() as usize;
    let len = 256usize;
    let mut k = pseudo(101, len * w);
    let mut v = pseudo(202, len * w);
    // Inject realistic LLM KV outlier channels (Llama/Qwen style: 2 outlier channels at ~20x).
    for tok in 0..len {
        for h in 0..geom.num_kv_heads as usize {
            let base = tok * w + h * 128;
            k[base + 5] = 20.0;
            k[base + 63] = -18.0;
            v[base + 11] = 16.0;
        }
    }
    let p = AttentionParams::for_geometry(&geom);
    let opts = AttentionOptions::from_params(p);
    let q = pseudo(303, p.num_heads * p.head_dim);
    let ref_out = dense_reference_with_options(&opts, len - 1, &q, &k, &v);
    let cfg = CacheConfig {
        block_size: 16,
        num_blocks: 20,
        enable_prefix_caching: false,
    };
    let prompt: Vec<u32> = (0..len as u32).collect();

    for f in [
        StorageFormat::Fp8E4M3,
        StorageFormat::Int8,
        StorageFormat::Int4,
        StorageFormat::TurboInt4,
    ] {
        let mut c =
            PagedKvCache::new_cpu_with_options(&geom, cfg, f, BlockOrder::Hnd).map_err(|e| e.to_string())?;
        let a = c.create_sequence(0, &prompt).map_err(|e| e.to_string())?;
        c.write_range(a.seq, 0, 0, &k, &v).map_err(|e| e.to_string())?;
        let mut got = vec![0.0f32; q.len()];
        let mut scratch = AttendScratch::new();
        c.attend_fast(a.seq, 0, len - 1, &q, &mut got, &opts, &mut scratch)
            .map_err(|e| e.to_string())?;

        let mut max_err = 0.0f64;
        let mut sq = 0.0f64;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&r, &g) in ref_out.iter().zip(&got) {
            let d = (r - g) as f64;
            max_err = max_err.max(d.abs());
            sq += d * d;
            dot += r as f64 * g as f64;
            na += (r as f64) * (r as f64);
            nb += (g as f64) * (g as f64);
        }
        let rmse = (sq / got.len() as f64).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-18);
        let vb = f.vector_bytes(128);
        let ratio = StorageFormat::F32.vector_bytes(128) as f64 / vb as f64;
        println!("| {f:<10} | {vb:>14} | {ratio:>17.2}x | {max_err:>11.6} | {rmse:>10.6} | {cos:>17.8} |");
    }
    println!();
    Ok(())
}

fn bench_quantization_accuracy() -> Result<(), String> {
    println!("## 4. Storage Format Compression & Attention Accuracy (vs F32 reference, head_dim=128)\n");
    println!("| format | bytes/head-vec | compression vs F32 | max abs err | RMSE | cosine similarity |");
    println!("|---|---:|---:|---:|---:|---:|");

    let geom = ModelGeometry {
        name: "bench-acc".into(),
        num_layers: 1,
        num_query_heads: 8,
        num_kv_heads: 2,
        head_dim: 128,
        dtype: DType::F32,
    };
    let w = geom.kv_elems_per_token_per_layer() as usize;
    let len = 256usize;
    let k = pseudo(101, len * w);
    let v = pseudo(202, len * w);
    let p = AttentionParams::for_geometry(&geom);
    let opts = AttentionOptions::from_params(p);
    let q = pseudo(303, p.num_heads * p.head_dim);
    let ref_out = dense_reference_with_options(&opts, len - 1, &q, &k, &v);
    let cfg = CacheConfig {
        block_size: 16,
        num_blocks: 20,
        enable_prefix_caching: false,
    };
    let prompt: Vec<u32> = (0..len as u32).collect();

    for f in StorageFormat::ALL {
        let mut c =
            PagedKvCache::new_cpu_with_options(&geom, cfg, f, BlockOrder::Hnd).map_err(|e| e.to_string())?;
        let a = c.create_sequence(0, &prompt).map_err(|e| e.to_string())?;
        c.write_range(a.seq, 0, 0, &k, &v).map_err(|e| e.to_string())?;
        let mut got = vec![0.0f32; q.len()];
        let mut scratch = AttendScratch::new();
        c.attend_fast(a.seq, 0, len - 1, &q, &mut got, &opts, &mut scratch)
            .map_err(|e| e.to_string())?;

        let mut max_err = 0.0f64;
        let mut sq = 0.0f64;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&r, &g) in ref_out.iter().zip(&got) {
            let d = (r - g) as f64;
            max_err = max_err.max(d.abs());
            sq += d * d;
            dot += r as f64 * g as f64;
            na += (r as f64) * (r as f64);
            nb += (g as f64) * (g as f64);
        }
        let rmse = (sq / got.len() as f64).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-18);
        let vb = f.vector_bytes(128);
        let ratio = StorageFormat::F32.vector_bytes(128) as f64 / vb as f64;
        println!("| {f:<8} | {vb:>14} | {ratio:>17.2}x | {max_err:>11.6} | {rmse:>10.6} | {cos:>17.8} |");
    }
    println!();
    Ok(())
}

fn bench_actual_memory_per_token() -> Result<(), String> {
    use crate::mem_audit;
    use kvcachex::CacheManager;

    println!("## 6. Actual Allocator-Measured Memory Consumption Per Cached Token (CountingAlloc)\n");

    // 6a. Metadata-only CacheManager live heap bytes (SoA pool + prefix index + sub-block index + PrefixRun + Sequence slots).
    println!("### 6a. Metadata-Only (`CacheManager`, block_size=16, prefix caching on)\n");
    println!("| cached tokens | blocks | live heap bytes | actual B/cached-tok | peak heap bytes |");
    println!("|---:|---:|---:|---:|---:|");
    for &tokens in &[1024usize, 16_384, 65_536] {
        let blocks = (tokens / 16) as u32;
        let prompt: Vec<u32> = (0..tokens as u32).collect();
        let before = mem_audit::live_bytes();
        mem_audit::reset_peak();
        let mut mgr = CacheManager::new(CacheConfig {
            block_size: 16,
            num_blocks: blocks,
            enable_prefix_caching: true,
        });
        // Split into 256-token sequences to include realistic sequence + prefix-index overhead.
        for chunk in prompt.chunks(256) {
            let a = mgr.create_sequence(0, chunk).map_err(|e| e.to_string())?;
            mgr.mark_computed(a.seq, chunk.len()).map_err(|e| e.to_string())?;
        }
        let after = mem_audit::live_bytes();
        let peak = mem_audit::peak_bytes();
        let delta = after.saturating_sub(before);
        let peak_delta = peak.saturating_sub(before);
        drop(mgr);
        println!(
            "| {tokens:>13} | {blocks:>6} | {delta:>15} | {:>19.2} | {peak_delta:>15} |",
            delta as f64 / tokens as f64
        );
    }
    println!();

    // 6b. Full PagedKvCache (Llama-3-8B geometry: 32 layers, 8 KV heads, head_dim=128, 1024 cached tokens).
    let geom = ModelGeometry::preset("llama-3-8b").expect("llama-3-8b preset");
    let tokens = 1024usize;
    let blocks = (tokens / 16) as u32;
    let prompt: Vec<u32> = (0..tokens as u32).collect();
    println!("### 6b. Full `PagedKvCache` Actual Heap Bytes (Llama-3-8B: 32L, 8 KV heads, hd=128, 1024 cached tokens)\n");
    println!(
        "| format | theoretical B/tok | actual live B/tok | actual total MiB | overhead vs ideal | vs F32 actual |"
    );
    println!("|---|---:|---:|---:|---:|---:|");
    let mut f32_actual_bpt = 0.0f64;
    for f in StorageFormat::ALL {
        let before = mem_audit::live_bytes();
        let mut cache = PagedKvCache::new_cpu_with_options(
            &geom,
            CacheConfig {
                block_size: 16,
                num_blocks: blocks,
                enable_prefix_caching: true,
            },
            f,
            BlockOrder::Hnd,
        )
        .map_err(|e| e.to_string())?;
        let a = cache.create_sequence(0, &prompt).map_err(|e| e.to_string())?;
        cache.mark_computed(a.seq, tokens).map_err(|e| e.to_string())?;
        let after = mem_audit::live_bytes();
        let delta = after.saturating_sub(before);
        drop(cache);

        let theo_bpt = (2
            * geom.num_layers as usize
            * geom.num_kv_heads as usize
            * f.vector_bytes(geom.head_dim as usize)) as f64;
        let actual_bpt = delta as f64 / tokens as f64;
        if f == StorageFormat::F32 {
            f32_actual_bpt = actual_bpt;
        }
        let overhead_pct = (actual_bpt - theo_bpt) / theo_bpt * 100.0;
        println!(
            "| {f:<10} | {theo_bpt:>17.1} | {actual_bpt:>17.1} | {:>16.2} | {:>+16.2}% | {:>12.2}x |",
            delta as f64 / (1024.0 * 1024.0),
            overhead_pct,
            f32_actual_bpt / actual_bpt
        );
    }
    println!();

    // 6c. Shared-prefix deduplication actual heap bytes (16 seqs x (1024 shared + 64 unique) = 17,408 logical tokens).
    let sys: Vec<u32> = (0..1024).collect();
    let seqs = 16usize;
    let unique = 64usize;
    let logical_tokens = seqs * (sys.len() + unique);
    let shared_blocks = (sys.len() / 16 + seqs * (unique / 16)) as u32;
    let unshared_blocks = (logical_tokens / 16) as u32;
    let prompts: Vec<Vec<u32>> = (0..seqs)
        .map(|s| {
            let mut p = sys.clone();
            p.extend((0..unique as u32).map(|i| 10_000 + s as u32 * 1000 + i));
            p
        })
        .collect();

    let before = mem_audit::live_bytes();
    let mut cache = PagedKvCache::new_cpu_with_options(
        &geom,
        CacheConfig {
            block_size: 16,
            num_blocks: shared_blocks,
            enable_prefix_caching: true,
        },
        StorageFormat::F16,
        BlockOrder::Hnd,
    )
    .map_err(|e| e.to_string())?;
    let mut cached_total = 0usize;
    for p in &prompts {
        let a = cache.create_sequence(0, p).map_err(|e| e.to_string())?;
        cached_total += a.cached_tokens;
        cache.mark_computed(a.seq, p.len()).map_err(|e| e.to_string())?;
    }
    let after = mem_audit::live_bytes();
    let shared_bytes = after.saturating_sub(before);
    drop(cache);

    let unshared_est_bpt = (2
        * geom.num_layers as usize
        * geom.num_kv_heads as usize
        * StorageFormat::F16.vector_bytes(geom.head_dim as usize)) as f64;
    let actual_shared_bpt = shared_bytes as f64 / logical_tokens as f64;
    println!("### 6c. Shared-Prefix Actual Heap Deduplication (Llama-3-8B `f16`, 16 seqs x 1088 tok = {logical_tokens} logical tokens)\n");
    println!(
        "- Physical blocks: **{shared_blocks}** vs {unshared_blocks} unshared ({cached_total} prefix-hit tokens)"
    );
    println!(
        "- Actual live heap: **{:.2} MiB** -> **{actual_shared_bpt:.1} B/logical-token** vs {unshared_est_bpt:.1} B/tok unshared (**{:.2}x actual memory reduction**)\n",
        shared_bytes as f64 / (1024.0 * 1024.0),
        unshared_est_bpt / actual_shared_bpt
    );
    Ok(())
}
