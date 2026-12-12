//! `kvx gpu-info` and `kvx gpu-bench` (feature `cuda`).
//!
//! Storage-level microbenchmarks only: the cost of moving KV values in or out of a backend and of
//! copy-on-write block copies. Nothing here runs attention or a model, so the numbers are not
//! inference latency or throughput.

use std::hint::black_box;
use std::time::Instant;

use kvcachex::storage::cuda::{device_info, CudaDeviceInfo};
use kvcachex::{
    BlockCopy, BlockId, CacheConfig, CacheManager, CpuKvStorage, CudaKvStorage, KvStorage, ModelGeometry,
    StorageError,
};

use crate::util::{Args, Json, Summary};

pub fn info_json(i: &CudaDeviceInfo) -> Json {
    Json::obj(vec![
        ("ordinal", Json::Int(i.ordinal as i64)),
        ("device_count", Json::Int(i.device_count as i64)),
        ("name", Json::Str(i.name.clone())),
        (
            "compute_capability",
            Json::Str(format!("{}.{}", i.compute_capability.0, i.compute_capability.1)),
        ),
        ("total_mem_bytes", Json::Int(i.total_mem_bytes as i64)),
        ("free_mem_bytes", Json::Int(i.free_mem_bytes as i64)),
    ])
}

pub fn cmd_info(args: &Args) -> Result<(), String> {
    let ordinal: usize = args.num("device", 0)?;
    let i = device_info(ordinal).map_err(|e| e.to_string())?;
    print!("{}", info_json(&i).render());
    Ok(())
}

struct Op {
    name: &'static str,
    direction: &'static str,
    bytes: usize,
    ns: Summary,
    /// Every timed sample, in nanoseconds.
    raw: Vec<f64>,
}

fn block_ids(n: u32) -> Vec<BlockId> {
    let mut m = CacheManager::new(CacheConfig {
        block_size: 1,
        num_blocks: n,
        enable_prefix_caching: false,
    });
    let a = m
        .create_sequence(0, &(0..n).collect::<Vec<_>>())
        .expect("fresh manager has room");
    let mut v = m.block_table(a.seq).expect("live").to_vec();
    v.sort_by_key(|b| b.index());
    v
}

/// Times `f` (which must leave the backend synchronized) `reps` times after `warmup` runs.
/// Returns the summary and the raw samples (ns, in run order).
fn time<F: FnMut(usize) -> Result<(), StorageError>>(
    warmup: usize,
    reps: usize,
    mut f: F,
) -> Result<(Summary, Vec<f64>), String> {
    for i in 0..warmup {
        f(i).map_err(|e| e.to_string())?;
    }
    let mut xs = Vec::with_capacity(reps);
    for i in 0..reps {
        let t = Instant::now();
        f(warmup + i).map_err(|e| e.to_string())?;
        xs.push(t.elapsed().as_nanos() as f64);
    }
    let raw = xs.clone();
    Ok((Summary::of(&mut xs), raw))
}

fn bench_backend<S: KvStorage>(
    s: &mut S,
    ids: &[BlockId],
    warmup: usize,
    reps: usize,
    dev: bool,
) -> Result<Vec<Op>, String> {
    let l = *s.layout();
    let (w, bs, n) = (l.width, l.block_size as u32, ids.len());
    let (h2d, d2h, d2d) = if dev {
        ("H2D", "D2H", "D2D")
    } else {
        ("host memcpy", "host memcpy", "host memcpy")
    };
    let one: Vec<f32> = (0..w).map(|i| i as f32).collect();
    let plane: Vec<f32> = (0..bs as usize * w).map(|i| i as f32).collect();
    let (mut k1, mut v1) = (vec![0.0; w], vec![0.0; w]);
    let (mut kp, mut vp) = (vec![0.0; bs as usize * w], vec![0.0; bs as usize * w]);
    let mut out = Vec::new();
    let mut push = |name, direction, bytes, (ns, raw): (Summary, Vec<f64>)| {
        out.push(Op {
            name,
            direction,
            bytes,
            ns,
            raw,
        })
    };

    let ns = time(warmup, reps, |i| {
        s.write_slots(ids[i % n], (i as u32) % bs, 0, &one, &one)?;
        s.synchronize()
    })?;
    push("write_1_slot", h2d, 2 * w * 4, ns);
    let ns = time(warmup, reps, |i| {
        s.write_slots(ids[i % n], 0, (i % l.layers) as u32, &plane, &plane)?;
        s.synchronize()
    })?;
    push("write_block_plane", h2d, 2 * plane.len() * 4, ns);
    let ns = time(warmup, reps, |i| {
        s.read_slots_into(ids[i % n], (i as u32) % bs, 0, &mut k1, &mut v1)
    })?;
    black_box(&k1);
    push("read_1_slot", d2h, 2 * w * 4, ns);
    let ns = time(warmup, reps, |i| {
        s.read_slots_into(ids[i % n], 0, (i % l.layers) as u32, &mut kp, &mut vp)
    })?;
    black_box(&kp);
    push("read_block_plane", d2h, 2 * plane.len() * 4, ns);
    let ns = time(warmup, reps, |i| {
        let (src, dst) = (ids[i % n], ids[(i + 1) % n]);
        s.copy_block(BlockCopy { src, dst, slots: bs })?;
        s.synchronize()
    })?;
    push("copy_block_cow", d2d, l.block_elems() * 4, ns);

    // Sanity: the storage still holds what was written (bench must not measure broken ops).
    s.write_slots(ids[0], 0, 0, &plane, &plane)
        .map_err(|e| e.to_string())?;
    s.read_slots_into(ids[0], 0, 0, &mut kp, &mut vp)
        .map_err(|e| e.to_string())?;
    if kp != plane || vp != plane {
        return Err("readback after benchmark did not match written data".into());
    }
    Ok(out)
}

/// Device-to-device writes and gathers (`write_slots_from_device` / `read_slots_to_device`): the
/// path an inference runtime with K/V already on the GPU uses. Each timed op synchronizes.
fn bench_device_ops(
    s: &mut CudaKvStorage,
    ids: &[BlockId],
    warmup: usize,
    reps: usize,
) -> Result<Vec<Op>, String> {
    let l = *s.layout();
    let (w, bs, n) = (l.width, l.block_size, ids.len());
    let stream = s.stream().clone();
    let e = |e: kvcachex::cudarc::driver::DriverError| e.to_string();
    let src_one = stream
        .clone_htod(&(0..w).map(|i| i as f32).collect::<Vec<_>>())
        .map_err(e)?;
    let src_plane = stream
        .clone_htod(&(0..bs * w).map(|i| i as f32).collect::<Vec<_>>())
        .map_err(e)?;
    let mut dst_one = (
        stream.alloc_zeros::<f32>(w).map_err(e)?,
        stream.alloc_zeros::<f32>(w).map_err(e)?,
    );
    let mut dst_plane = (
        stream.alloc_zeros::<f32>(bs * w).map_err(e)?,
        stream.alloc_zeros::<f32>(bs * w).map_err(e)?,
    );
    let mut out = Vec::new();
    let mut push = |name, bytes, (ns, raw): (Summary, Vec<f64>)| {
        out.push(Op {
            name,
            direction: "D2D",
            bytes,
            ns,
            raw,
        })
    };
    let r = time(warmup, reps, |i| {
        let v = src_one.as_view();
        s.write_slots_from_device(ids[i % n], (i % bs) as u32, 0, &v, &v)?;
        s.synchronize()
    })?;
    push("device_write_1_slot", 2 * w * 4, r);
    let r = time(warmup, reps, |i| {
        let v = src_plane.as_view();
        s.write_slots_from_device(ids[i % n], 0, (i % l.layers) as u32, &v, &v)?;
        s.synchronize()
    })?;
    push("device_write_block_plane", 2 * bs * w * 4, r);
    let r = time(warmup, reps, |i| {
        s.read_slots_to_device(
            ids[i % n],
            (i % bs) as u32,
            0,
            &mut dst_one.0.as_view_mut(),
            &mut dst_one.1.as_view_mut(),
        )?;
        s.synchronize()
    })?;
    push("device_gather_1_slot", 2 * w * 4, r);
    let r = time(warmup, reps, |i| {
        s.read_slots_to_device(
            ids[i % n],
            0,
            (i % l.layers) as u32,
            &mut dst_plane.0.as_view_mut(),
            &mut dst_plane.1.as_view_mut(),
        )?;
        s.synchronize()
    })?;
    push("device_gather_block_plane", 2 * bs * w * 4, r);
    // Sanity: a device write followed by a device gather returns the written values.
    let v = src_plane.as_view();
    s.write_slots_from_device(ids[0], 0, 0, &v, &v)
        .map_err(|e| e.to_string())?;
    s.read_slots_to_device(
        ids[0],
        0,
        0,
        &mut dst_plane.0.as_view_mut(),
        &mut dst_plane.1.as_view_mut(),
    )
    .map_err(|e| e.to_string())?;
    let back = stream.clone_dtoh(&dst_plane.0).map_err(e)?;
    if back != (0..bs * w).map(|i| i as f32).collect::<Vec<_>>() {
        return Err("device write/gather readback did not match after the benchmark".into());
    }
    Ok(out)
}

/// Allocation + zero-fill + free of the whole device pool (`CudaKvStorage::new` then drop).
fn bench_alloc(
    geom: &ModelGeometry,
    bs: u32,
    blocks: u32,
    ordinal: usize,
    reps: usize,
) -> Result<Op, String> {
    let mut bytes = 0;
    let (ns, raw) = time(1, reps, |_| {
        let s = CudaKvStorage::new(geom, bs, blocks, ordinal)?;
        bytes = s.device_bytes();
        s.synchronize()
    })?;
    Ok(Op {
        name: "alloc_zeroed_pool_and_free",
        direction: "device alloc",
        bytes,
        ns,
        raw,
    })
}

fn ops_json(ops: &[Op]) -> Json {
    Json::Arr(
        ops.iter()
            .map(|o| {
                Json::obj(vec![
                    ("name", Json::Str(o.name.into())),
                    ("direction", Json::Str(o.direction.into())),
                    ("bytes", Json::Int(o.bytes as i64)),
                    ("latency_ns", o.ns.json()),
                    ("gb_per_s_at_p50", Json::Num(o.bytes as f64 / o.ns.p50)),
                    ("raw_ns", Json::Arr(o.raw.iter().map(|&x| Json::Num(x)).collect())),
                ])
            })
            .collect(),
    )
}

/// One operation across rounds.
struct Merged {
    /// All rounds' samples pooled (summary over every timed rep).
    pooled: Op,
    per_round_p50: Vec<f64>,
    median_of_p50: f64,
    iqr_of_p50: f64,
}

fn quartiles(xs: &[f64]) -> (f64, f64, f64) {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| {
        let x = p * (v.len() - 1) as f64;
        let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
        v[lo] + (v[hi] - v[lo]) * (x - lo as f64)
    };
    (q(0.25), q(0.5), q(0.75))
}

fn merge_rounds(rounds: &[Vec<Op>]) -> Vec<Merged> {
    let Some(first) = rounds.first() else {
        return Vec::new();
    };
    first
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let per_round_p50: Vec<f64> = rounds.iter().map(|r| r[i].ns.p50).collect();
            let mut all: Vec<f64> = rounds.iter().flat_map(|r| r[i].raw.iter().copied()).collect();
            let raw = all.clone();
            let (q1, med, q3) = quartiles(&per_round_p50);
            Merged {
                pooled: Op {
                    name: o.name,
                    direction: o.direction,
                    bytes: o.bytes,
                    ns: Summary::of(&mut all),
                    raw,
                },
                per_round_p50,
                median_of_p50: med,
                iqr_of_p50: q3 - q1,
            }
        })
        .collect()
}

fn merged_json(ops: &[Merged]) -> Json {
    let pooled: Vec<Op> = ops
        .iter()
        .map(|m| Op {
            name: m.pooled.name,
            direction: m.pooled.direction,
            bytes: m.pooled.bytes,
            ns: m.pooled.ns,
            raw: m.pooled.raw.clone(),
        })
        .collect();
    let Json::Arr(items) = ops_json(&pooled) else {
        unreachable!("ops_json returns an array")
    };
    Json::Arr(
        items
            .into_iter()
            .zip(ops)
            .map(|(j, m)| {
                let Json::Obj(mut fields) = j else {
                    unreachable!("ops_json items are objects")
                };
                fields.push(("median_of_round_p50_ns".into(), Json::Num(m.median_of_p50)));
                fields.push(("iqr_of_round_p50_ns".into(), Json::Num(m.iqr_of_p50)));
                fields.push((
                    "per_round_p50_ns".into(),
                    Json::Arr(m.per_round_p50.iter().map(|&x| Json::Num(x)).collect()),
                ));
                Json::Obj(fields)
            })
            .collect(),
    )
}

pub fn cmd_bench(args: &Args) -> Result<(), String> {
    let model = args.str("model", "llama-3-8b");
    let geom = ModelGeometry::preset(&model).ok_or_else(|| format!("unknown model '{model}'"))?;
    let block_size: u32 = args.num("block-size", 16)?;
    let blocks: u32 = args.num("blocks", 64)?;
    let reps: usize = args.num("reps", 200)?;
    let warmup: usize = args.num("warmup", 20)?;
    let rounds: usize = args.num("rounds", 5)?.max(1);
    let ordinal: usize = args.num("device", 0)?;
    if blocks < 2 {
        return Err("--blocks must be >= 2".into());
    }
    if let Some(path) = args.opt("json") {
        if std::path::Path::new(path).exists() {
            return Err(format!("{path} exists; refusing to overwrite an earlier result"));
        }
    }
    let info = device_info(ordinal).map_err(|e| format!("no usable CUDA device: {e}"))?;
    let ids = block_ids(blocks);

    // Independent rounds; each allocates fresh storage. The backend order alternates per round.
    let mut gpu_rounds = Vec::new();
    let mut cpu_rounds = Vec::new();
    let mut gpu_bytes = 0;
    for round in 0..rounds {
        for backend in if round % 2 == 0 {
            ["cuda", "cpu"]
        } else {
            ["cpu", "cuda"]
        } {
            if backend == "cuda" {
                let mut gpu =
                    CudaKvStorage::new(&geom, block_size, blocks, ordinal).map_err(|e| e.to_string())?;
                let mut ops = bench_backend(&mut gpu, &ids, warmup, reps, true)?;
                ops.extend(bench_device_ops(&mut gpu, &ids, warmup, reps)?);
                gpu_bytes = gpu.device_bytes();
                drop(gpu);
                ops.push(bench_alloc(&geom, block_size, blocks, ordinal, reps.min(20))?);
                gpu_rounds.push(ops);
            } else {
                let mut cpu = CpuKvStorage::try_new(&geom, block_size, blocks).map_err(|e| e.to_string())?;
                cpu_rounds.push(bench_backend(&mut cpu, &ids, warmup, reps, false)?);
            }
        }
    }
    let gpu_ops = merge_rounds(&gpu_rounds);
    let cpu_ops = merge_rounds(&cpu_rounds);

    println!(
        "device {} ({}), cc {}.{}; {model} f32 layout, block_size {block_size}, {blocks} blocks = {} MiB on device",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        gpu_bytes >> 20
    );
    println!(
        "Each timed op includes a stream synchronize (CPU: no-op). {rounds} rounds x ({warmup} warm-up + {reps} timed reps); \
         p50/IQR below are the median and interquartile range of the per-round medians.\n"
    );
    println!(
        "| backend | operation | data movement | bytes | p50 µs | IQR µs | p95 µs | p99 µs | GB/s @p50 |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|---:|");
    for (backend, ops) in [("cuda", &gpu_ops), ("cpu", &cpu_ops)] {
        for m in ops {
            let o = &m.pooled;
            println!(
                "| {backend} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} |",
                o.name,
                o.direction,
                o.bytes,
                m.median_of_p50 / 1e3,
                m.iqr_of_p50 / 1e3,
                o.ns.p95 / 1e3,
                o.ns.p99 / 1e3,
                o.bytes as f64 / m.median_of_p50
            );
        }
    }
    if let Some(path) = args.opt("json") {
        let j = Json::obj(vec![
            (
                "kind",
                Json::Str("storage-level microbenchmark (not inference)".into()),
            ),
            ("device", info_json(&info)),
            ("model_geometry", Json::Str(model.clone())),
            ("element_type", Json::Str("f32".into())),
            ("block_size", Json::Int(block_size as i64)),
            ("blocks", Json::Int(blocks as i64)),
            ("device_bytes", Json::Int(gpu_bytes as i64)),
            ("warmup", Json::Int(warmup as i64)),
            ("reps", Json::Int(reps as i64)),
            ("rounds", Json::Int(rounds as i64)),
            (
                "timing",
                Json::Str("wall clock per op, including stream synchronize; pageable host memory".into()),
            ),
            ("cuda", merged_json(&gpu_ops)),
            ("cpu", merged_json(&cpu_ops)),
        ]);
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, j.render()).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
