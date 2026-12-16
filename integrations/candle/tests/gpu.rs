//! CUDA path vs Candle's native CUDA cache and vs the CPU reference (feature `cuda`).
//! These tests FAIL (never skip) without a usable CUDA device. Run with `--test-threads=1`.
//! `--ignored` adds the real stories15M checkpoint (needs scripts/fetch_tiny_models.sh).
//!
//! The CUDA engine uses paged attention (K/V read in place through the block table) by default;
//! tests that name the gather path switch it with `set_paged_attention(false)`. The kernel itself
//! is also checked directly against a CPU reference and for argument validation.
#![cfg(feature = "cuda")]

use std::path::PathBuf;

use candle_core::Device;
use kvcachex::CacheConfig;
use kvcachex_candle::weights::{load_checkpoint_on, synthetic_on, test_config};
use kvcachex_candle::{argmax, Engine, KvxEngine, NativeEngine, Tokenizer};
use kvx_paged_attention::reference::{compare, dense_attention, Shape, ATOL, RTOL};
use kvx_paged_attention::{PagedAttention, PoolLayout, Query};

fn gpu() -> Device {
    Device::new_cuda(0).unwrap_or_else(|e| {
        panic!("GPU tests were requested (--features cuda) but CUDA device 0 is not usable: {e}")
    })
}

fn native(dev: &Device) -> NativeEngine {
    NativeEngine::new(synthetic_on(&test_config(), 7, dev).unwrap(), test_config()).unwrap()
}

fn kv(block_size: u32, num_blocks: u32, prefix: bool) -> CacheConfig {
    CacheConfig {
        block_size,
        num_blocks,
        enable_prefix_caching: prefix,
    }
}

fn kvx_gpu(dev: &Device, c: CacheConfig) -> KvxEngine<kvcachex::CudaKvStorage> {
    let e = KvxEngine::new_cuda(synthetic_on(&test_config(), 7, dev).unwrap(), test_config(), c).unwrap();
    assert!(e.paged_attention(), "the CUDA engine defaults to paged attention");
    e
}

fn kvx_gpu_gather(dev: &Device, c: CacheConfig) -> KvxEngine<kvcachex::CudaKvStorage> {
    let mut e = kvx_gpu(dev, c);
    e.set_paged_attention(false);
    e
}

fn generate(e: &mut dyn Engine, id: usize, prompt: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (mut logits, _) = e.prefill(id, prompt).unwrap();
    let (mut toks, mut all) = (Vec::new(), vec![logits.clone()]);
    for _ in 0..steps {
        let t = argmax(&logits);
        toks.push(t);
        logits = e.decode(id, t).unwrap();
        all.push(logits.clone());
    }
    (toks, all)
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0, f32::max)
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * 7 + seed * 13 + 1) % 64).collect()
}

#[test]
fn gpu_paged_matches_gpu_native_and_cpu_reference() {
    let dev = gpu();
    let p = prompt(1, 23);
    let (nt, nl) = generate(&mut native(&dev), 0, &p, 40);
    let mut k = kvx_gpu(&dev, kv(4, 64, false));
    let (kt, kl) = generate(&mut k, 0, &p, 40);
    let d = max_diff(&nl, &kl);
    println!(
        "cuda kvcachex vs cuda native: max |logit diff| = {d:e} (exact: {})",
        d == 0.0
    );
    assert_eq!(nt, kt);
    assert!(d <= 1e-5, "max |logit diff| {d}");
    // Against the CPU reference (Candle CPU, native cache): different kernels, so a tolerance.
    let (ct, cl) = generate(&mut native(&Device::Cpu), 0, &p, 40);
    let dc = max_diff(&cl, &kl);
    println!("cuda kvcachex vs cpu native: max |logit diff| = {dc:e}");
    assert_eq!(ct, kt);
    assert!(dc < 1e-3, "max |logit diff| vs CPU {dc}");
    k.cache().manager().check_invariants().unwrap();
}

#[test]
fn gpu_prefix_hits_full_hits_and_fork_match_native() {
    let dev = gpu();
    let a = prompt(2, 32);
    let mut b = a[..21].to_vec();
    b.extend([5, 9, 33, 2, 60]);
    let mut k = kvx_gpu(&dev, kv(4, 64, true));
    generate(&mut k, 0, &a, 6);
    k.finish(0).unwrap();
    // Partial prefix hit (5 cached blocks) and a fully cached prompt.
    let (kt, kl) = generate(&mut k, 1, &b, 16);
    let (nt, nl) = generate(&mut native(&dev), 1, &b, 16);
    assert_eq!(nt, kt);
    assert!(max_diff(&nl, &kl) < 1e-4);
    k.finish(1).unwrap();
    let (kt2, kl2) = generate(&mut k, 2, &a, 6);
    let (nt2, nl2) = generate(&mut native(&dev), 2, &a, 6);
    assert_eq!(nt2, kt2);
    assert!(max_diff(&nl2, &kl2) < 1e-4);
    assert!(k.stats().counters.prefix_hit_tokens >= 20 + 32);
    // Fork with a shared partial block, then diverge: device-to-device copy-on-write.
    let p = prompt(4, 18);
    let mut n = native(&dev);
    let mut out = Vec::new();
    for e in [&mut n as &mut dyn Engine, &mut k as &mut dyn Engine] {
        e.prefill(10, &p).unwrap();
        e.fork(10, 11).unwrap();
        let mut la = vec![e.decode(10, 11).unwrap()];
        let mut lb = vec![e.decode(11, 42).unwrap()];
        for _ in 0..10 {
            let ta = argmax(la.last().unwrap());
            la.push(e.decode(10, ta).unwrap());
            let tb = argmax(lb.last().unwrap());
            lb.push(e.decode(11, tb).unwrap());
        }
        out.push((la, lb));
    }
    assert!(max_diff(&out[0].0, &out[1].0) <= 1e-5);
    assert!(max_diff(&out[0].1, &out[1].1) <= 1e-5);
    assert!(k.stats().counters.cow_copies >= 1);
    // Paged attention: prefix hits, full hits and forks read K/V in place, with no dense gather.
    assert_eq!(k.gather_buffer_allocations(), 0);
    k.cache().manager().check_invariants().unwrap();
}

#[test]
fn gpu_interleaving_with_eviction_matches_native() {
    let dev = gpu();
    let mut k = kvx_gpu(&dev, kv(4, 24, true));
    let mut n = native(&dev);
    let shared = prompt(5, 12);
    for round in 0..6u32 {
        let reqs: Vec<Vec<u32>> = (0..2u32)
            .map(|j| {
                let i = round * 2 + j;
                let mut p = if i % 3 == 0 {
                    prompt(10 + i, 9)
                } else {
                    shared.clone()
                };
                p.extend(prompt(20 + i, 3 + (i as usize % 4)));
                p
            })
            .collect();
        let mut st: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for (j, p) in reqs.iter().enumerate() {
            st.push((n.prefill(j, p).unwrap().0, k.prefill(j, p).unwrap().0));
        }
        for _ in 0..8 {
            for (j, (ln, lk)) in st.iter_mut().enumerate() {
                assert_eq!(argmax(ln), argmax(lk));
                let t = argmax(ln);
                *ln = n.decode(j, t).unwrap();
                *lk = k.decode(j, t).unwrap();
            }
        }
        for j in 0..2 {
            n.finish(j).unwrap();
            k.finish(j).unwrap();
        }
    }
    let s = k.stats();
    assert!(s.counters.evictions > 0);
    assert_eq!(s.used_blocks, 0);
    assert_eq!(k.gather_buffer_allocations(), 0, "paged attention never gathers");
    k.cache().manager().check_invariants().unwrap();
}

/// Gather path: the per-layer gather buffer is shared by every request and step. Alternating a long and a short
/// request (and a prefix hit on the long one) means each gather reads a buffer whose tail still
/// holds another request's K/V; only `0..len` may be visible, so outputs must match native exactly
/// as before, and no step may allocate a new buffer.
#[test]
fn gpu_gather_buffers_are_reused_across_steps_and_requests() {
    let dev = gpu();
    let mut k = kvx_gpu_gather(&dev, kv(4, 64, true));
    let mut n = native(&dev);
    let long = prompt(30, 41);
    let short = prompt(31, 6);
    let mut hit = long[..36].to_vec();
    hit.extend([3, 1, 4]);
    let reqs = [(0, &long), (1, &short), (2, &hit)];
    let mut st: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for (id, p) in reqs {
        let (ln, _) = n.prefill(id, p).unwrap();
        let (lk, pre) = k.prefill(id, p).unwrap();
        assert!(
            max_diff(std::slice::from_ref(&ln), std::slice::from_ref(&lk)) <= 1e-4,
            "prefill {id}"
        );
        if id == 2 {
            assert!(pre.cached_tokens >= 32, "request 2 should hit the prefix cache");
        }
        st.push((ln, lk));
    }
    assert_eq!(k.gather_buffer_allocations(), test_config().n_layers);
    for step in 0..24 {
        for (id, (ln, lk)) in st.iter_mut().enumerate() {
            let t = argmax(ln);
            assert_eq!(t, argmax(lk), "request {id}, step {step}");
            *ln = n.decode(id, t).unwrap();
            *lk = k.decode(id, t).unwrap();
            assert!(
                max_diff(std::slice::from_ref(ln), std::slice::from_ref(lk)) <= 1e-4,
                "request {id}, step {step}"
            );
        }
    }
    // One buffer per layer for the whole run: 3 prefills + 72 decode steps, no new allocations.
    assert_eq!(k.gather_buffer_allocations(), test_config().n_layers);
    for id in 0..3 {
        k.finish(id).unwrap();
    }
    assert_eq!(k.stats().used_blocks, 0);
    k.cache().manager().check_invariants().unwrap();
}

/// One scenario with prefix hits, a full-prompt hit, a copy-on-write fork, interleaving and
/// eviction, run on Candle's native cache and on KVCacheX with paged attention and with the gather
/// path. All three must produce the same tokens; logits within 1e-4.
fn mixed_scenario(e: &mut dyn Engine) -> (Vec<u32>, Vec<Vec<f32>>) {
    let base = prompt(40, 26);
    let mut hit = base[..20].to_vec();
    hit.extend([7, 8, 9]);
    let (mut toks, mut logits) = (Vec::new(), Vec::new());
    let record = |l: Vec<f32>, toks: &mut Vec<u32>, logits: &mut Vec<Vec<f32>>| {
        toks.push(argmax(&l));
        logits.push(l);
    };
    // Request 0 runs alone and finishes (its blocks become cached).
    let (l, _) = e.prefill(0, &base).unwrap();
    record(l, &mut toks, &mut logits);
    for _ in 0..5 {
        let l = e.decode(0, *toks.last().unwrap()).unwrap();
        record(l, &mut toks, &mut logits);
    }
    e.finish(0).unwrap();
    // Requests 1 (partial prefix hit) and 2 (full hit) interleave; 2 is forked into 3.
    let mut last = [0u32; 4];
    for (id, p) in [(1usize, &hit), (2, &base)] {
        let (l, _) = e.prefill(id, p).unwrap();
        last[id] = argmax(&l);
        record(l, &mut toks, &mut logits);
    }
    e.fork(2, 3).unwrap();
    last[3] = (last[2] + 1) % 64;
    for _ in 0..12 {
        for id in [1usize, 2, 3] {
            let l = e.decode(id, last[id]).unwrap();
            last[id] = argmax(&l);
            record(l, &mut toks, &mut logits);
        }
    }
    for id in [1, 2, 3] {
        e.finish(id).unwrap();
    }
    // A burst of unrelated requests to force evictions of cached blocks.
    for id in 10..16usize {
        let (l, _) = e.prefill(id, &prompt(50 + id as u32, 17)).unwrap();
        record(l, &mut toks, &mut logits);
        let l = e.decode(id, *toks.last().unwrap()).unwrap();
        record(l, &mut toks, &mut logits);
        e.finish(id).unwrap();
    }
    (toks, logits)
}

#[test]
fn gpu_paged_attention_and_gather_match_native_on_mixed_scenario() {
    let dev = gpu();
    let (nt, nl) = mixed_scenario(&mut native(&dev));
    let mut paged = kvx_gpu(&dev, kv(4, 20, true));
    let (pt, pl) = mixed_scenario(&mut paged);
    let mut gather = kvx_gpu_gather(&dev, kv(4, 20, true));
    let (gt, gl) = mixed_scenario(&mut gather);
    let (dp, dg) = (max_diff(&nl, &pl), max_diff(&nl, &gl));
    println!("mixed scenario: max |logit diff| vs cuda native: paged {dp:e}, gather {dg:e}");
    assert_eq!(nt, pt, "paged attention tokens");
    assert_eq!(nt, gt, "gather tokens");
    assert!(dp <= 1e-4 && dg <= 1e-4);
    for (name, e) in [("paged", &paged), ("gather", &gather)] {
        let s = e.stats();
        assert!(s.counters.prefix_hit_tokens > 0, "{name}: prefix hits");
        assert!(s.counters.cow_copies >= 1, "{name}: copy-on-write");
        assert!(s.counters.evictions > 0, "{name}: evictions");
        assert_eq!(s.used_blocks, 0, "{name}: no leaked blocks");
        e.cache().manager().check_invariants().unwrap();
    }
    assert_eq!(paged.gather_buffer_allocations(), 0);
    assert_eq!(gather.gather_buffer_allocations(), test_config().n_layers);
}

/// CPU reference for the kernel: causal softmax attention, grouped-query heads, K/V read from a
/// KVCacheX-layout pool through a block table.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    pool: &[f32],
    l: &PoolLayout,
    table: &[u32],
    layer: usize,
    n_heads: usize,
    index_pos: usize,
    q: &[f32],
    scale: f32,
) -> Vec<f32> {
    let hd = l.head_dim;
    let width = l.kv_heads * hd;
    let plane = l.block_size * width;
    let block = 2 * l.layers * plane;
    let n = q.len() / (n_heads * hd);
    let at = |t: usize, kv: usize, kvh: usize, d: usize| {
        let b = table[t / l.block_size] as usize;
        pool[b * block + (2 * layer + kv) * plane + (t % l.block_size) * width + kvh * hd + d]
    };
    let mut out = vec![0f32; q.len()];
    for i in 0..n {
        for h in 0..n_heads {
            let kvh = h / (n_heads / l.kv_heads);
            let qv = &q[(i * n_heads + h) * hd..][..hd];
            let len = index_pos + i + 1;
            let s: Vec<f64> = (0..len)
                .map(|t| {
                    (0..hd)
                        .map(|d| qv[d] as f64 * at(t, 0, kvh, d) as f64)
                        .sum::<f64>()
                        * scale as f64
                })
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                let acc: f64 = (0..len).map(|t| e[t] * at(t, 1, kvh, d) as f64).sum();
                out[(i * n_heads + h) * hd + d] = (acc / z) as f32;
            }
        }
    }
    out
}

fn pseudo(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[test]
fn paged_attention_kernel_matches_cpu_reference() {
    let dev = gpu();
    let stream = kvcachex_candle::cuda::stream_of(&dev).unwrap();
    let mut kernel = PagedAttention::new(stream.clone()).unwrap();
    let l = PoolLayout {
        num_blocks: 9,
        layers: 3,
        block_size: 4,
        kv_heads: 2,
        head_dim: 8,
    };
    let total = l.num_blocks * l.layers * 2 * l.block_size * l.kv_heads * l.head_dim;
    let host_pool = pseudo(1, total);
    let pool = stream.clone_htod(&host_pool).unwrap();
    // Non-contiguous, out-of-order block ids, as after eviction and copy-on-write.
    let table = [7u32, 2, 5, 0, 8, 3];
    let n_heads = 4;
    for (case, (layer, index_pos, n)) in [
        (1usize, 0usize, 1usize),
        (2, 0, 6),
        (0, 7, 5),
        (2, 19, 1),
        (1, 13, 11),
    ]
    .into_iter()
    .enumerate()
    {
        let host_q = pseudo(10 + case as u32, n * n_heads * l.head_dim);
        let q = stream.clone_htod(&host_q).unwrap();
        let mut out = stream.alloc_zeros::<f32>(host_q.len()).unwrap();
        let scale = 1.0 / (l.head_dim as f32).sqrt();
        let query = Query {
            layer,
            n_heads,
            index_pos,
            block_table: &table,
            scale,
        };
        kernel
            .forward(&pool, &l, &query, &q.as_view(), &mut out.as_view_mut())
            .unwrap();
        let got = stream.clone_dtoh(&out).unwrap();
        let want = reference_attention(&host_pool, &l, &table, layer, n_heads, index_pos, &host_q, scale);
        let d = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("kernel case {case} (layer {layer}, index_pos {index_pos}, n {n}): max |diff| {d:e}");
        assert!(d < 1e-5, "case {case}: max |diff| {d}");
    }
    // Repeating a call with the same block table does not upload it again.
    let uploads = kernel.table_uploads();
    let q = stream.clone_htod(&pseudo(99, 2 * n_heads * l.head_dim)).unwrap();
    let mut out = stream.alloc_zeros::<f32>(2 * n_heads * l.head_dim).unwrap();
    let query = Query {
        layer: 0,
        n_heads,
        index_pos: 3,
        block_table: &table,
        scale: 0.25,
    };
    for _ in 0..3 {
        kernel
            .forward(&pool, &l, &query, &q.as_view(), &mut out.as_view_mut())
            .unwrap();
    }
    assert!(kernel.table_uploads() <= uploads + 1);
    let after = kernel.table_uploads();
    kernel
        .forward(&pool, &l, &query, &q.as_view(), &mut out.as_view_mut())
        .unwrap();
    assert_eq!(
        kernel.table_uploads(),
        after,
        "an unchanged table must not be re-uploaded"
    );
}

#[test]
fn paged_attention_kernel_rejects_invalid_arguments() {
    let dev = gpu();
    let stream = kvcachex_candle::cuda::stream_of(&dev).unwrap();
    let mut kernel = PagedAttention::new(stream.clone()).unwrap();
    let l = PoolLayout {
        num_blocks: 4,
        layers: 2,
        block_size: 4,
        kv_heads: 2,
        head_dim: 8,
    };
    let total = 4 * 2 * 2 * 4 * 2 * 8;
    let pool = stream.alloc_zeros::<f32>(total).unwrap();
    let short_pool = stream.alloc_zeros::<f32>(total - 1).unwrap();
    let q = stream.alloc_zeros::<f32>(2 * 4 * 8).unwrap();
    let mut out = stream.alloc_zeros::<f32>(2 * 4 * 8).unwrap();
    let mut short_out = stream.alloc_zeros::<f32>(4 * 8).unwrap();
    let ok = Query {
        layer: 1,
        n_heads: 4,
        index_pos: 3,
        block_table: &[0, 1],
        scale: 0.5,
    };
    kernel
        .forward(&pool, &l, &ok, &q.as_view(), &mut out.as_view_mut())
        .unwrap();
    let bad: [(&str, Query, bool); 6] = [
        ("layer out of range", Query { layer: 2, ..ok }, false),
        (
            "n_heads not a multiple of kv_heads",
            Query { n_heads: 3, ..ok },
            false,
        ),
        ("table too short", Query { index_pos: 7, ..ok }, false),
        (
            "block id outside the pool",
            Query {
                block_table: &[0, 4],
                ..ok
            },
            false,
        ),
        ("pool length mismatch", ok, true),
        ("out length mismatch", ok, false),
    ];
    for (what, query, use_short_pool) in bad {
        let p = if use_short_pool { &short_pool } else { &pool };
        let o = if what == "out length mismatch" {
            &mut short_out
        } else {
            &mut out
        };
        let r = kernel.forward(p, &l, &query, &q.as_view(), &mut o.as_view_mut());
        assert!(
            matches!(r, Err(kvx_paged_attention::Error::Invalid(_))),
            "{what}: expected an invalid-argument error, got {r:?}"
        );
    }
    // The context is still usable after the rejected calls.
    kernel
        .forward(&pool, &l, &ok, &q.as_view(), &mut out.as_view_mut())
        .unwrap();
    stream.synchronize().unwrap();
}

fn models_dir() -> PathBuf {
    std::env::var_os("KVX_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"))
}

#[test]
#[ignore = "needs downloaded model files; run with --ignored"]
fn gpu_stories15m_matches_native_and_cpu() {
    let dev = gpu();
    let (m, t) = (
        models_dir().join("stories15M.bin"),
        models_dir().join("tokenizer.bin"),
    );
    assert!(
        m.exists() && t.exists(),
        "run scripts/fetch_tiny_models.sh (or set KVX_MODELS_DIR)"
    );
    let (cfg, vb) = load_checkpoint_on(&m, &dev).unwrap();
    let (_, vb_cpu) = load_checkpoint_on(&m, &Device::Cpu).unwrap();
    let tok = Tokenizer::from_reader(&mut std::fs::File::open(&t).unwrap(), cfg.vocab_size).unwrap();
    let ids = tok.encode(
        "Once upon a time, there was a little girl named Lily. She loved to play outside.",
        true,
    );
    let mut n = NativeEngine::new(vb.clone(), cfg.clone()).unwrap();
    let mut k = KvxEngine::new_cuda(vb, cfg.clone(), kv(16, 64, true)).unwrap();
    let mut c = NativeEngine::new(vb_cpu.clone(), cfg.clone()).unwrap();
    let mut kc = KvxEngine::new(vb_cpu, cfg, kv(16, 64, true)).unwrap();
    let (nt, nl) = generate(&mut n, 0, &ids, 64);
    let (kt, kl) = generate(&mut k, 0, &ids, 64);
    let (ct, cl) = generate(&mut c, 0, &ids, 64);
    let (kct, kcl) = generate(&mut kc, 0, &ids, 64);
    let (dn, dc, dkc) = (max_diff(&nl, &kl), max_diff(&cl, &kl), max_diff(&kcl, &kl));
    let agree = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x == y).count();
    println!(
        "stories15M (f32, {} prompt tokens, 64 greedy steps): max |logit diff| kvcachex-cuda(paged) vs \
         candle-native-cuda {dn:e}, vs candle-native-cpu {dc:e}, vs kvcachex-cpu {dkc:e}; greedy tokens equal: \
         native-cuda {}/64, native-cpu {}/64, kvcachex-cpu {}/64",
        ids.len(),
        agree(&nt, &kt),
        agree(&ct, &kt),
        agree(&kct, &kt)
    );
    if let Some(dir) = std::env::var_os("KVX_RESULTS_DIR") {
        let j = format!(
            "{{\"model\": \"stories15M\", \"precision\": \"f32\", \"prompt_tokens\": {}, \"steps\": 64, \
             \"max_abs_logit_diff\": {{\"kvx_cuda_vs_native_cuda\": {dn:e}, \"kvx_cuda_vs_native_cpu\": {dc:e}, \"kvx_cuda_vs_kvx_cpu\": {dkc:e}}}, \
             \"greedy_tokens_equal\": {{\"native_cuda\": {}, \"native_cpu\": {}, \"kvx_cpu\": {}}}}}\n",
            ids.len(),
            agree(&nt, &kt),
            agree(&ct, &kt),
            agree(&kct, &kt)
        );
        std::fs::write(std::path::Path::new(&dir).join("real-model.json"), j).unwrap();
    }
    assert_eq!(nt, kt, "cuda kvcachex vs cuda native tokens");
    assert_eq!(ct, kt, "cuda kvcachex vs cpu native tokens");
    assert_eq!(kct, kt, "cuda kvcachex vs cpu kvcachex tokens");
    assert!(dn <= 1e-4);
    k.finish(0).unwrap();
    let (kt2, _) = generate(&mut k, 1, &ids, 64);
    assert_eq!(kt2, nt, "same text from the prefix cache");
    let mut all = ids.clone();
    all.extend(&kt);
    println!("{}", tok.decode(&all));
}

/// The kernel reads pools that `PagedKvCache` itself wrote (device-side writes on Candle's
/// stream), including blocks shared through the prefix cache and a copy-on-write fork, and
/// matches the dense CPU reference over each sequence's logical K/V. This ties the kernel to the
/// layout and block tables the library really produces (the standalone kernel suite uses a
/// hand-written layout formula, cross-checked against `BlockLayout` on the CPU).
#[test]
fn paged_attention_reads_pools_written_by_paged_kv_cache() {
    use kvcachex::{CudaKvStorage, DType, KvStorage, ModelGeometry, PagedKvCache, SeqId};
    let dev = gpu();
    let stream = kvcachex_candle::cuda::stream_of(&dev).unwrap();
    let (n_heads, kv_heads, hd, bs) = (8usize, 2usize, 16usize, 4u32);
    let geom = ModelGeometry {
        name: "gqa-test".into(),
        num_layers: 2,
        num_query_heads: n_heads as u32,
        num_kv_heads: kv_heads as u32,
        head_dim: hd as u32,
        dtype: DType::F32,
    };
    let st = CudaKvStorage::on_stream(stream.clone(), &geom, bs, 32).unwrap();
    let mut c = PagedKvCache::with_storage(kv(bs, 32, true), st).unwrap();
    let w = kv_heads * hd;
    // Logical K/V per (tag, position): sequences that share a prefix share the tag's values.
    let row = |tag: u32, pos: usize, kvsel: u32| pseudo(tag * 10_000 + pos as u32 * 2 + kvsel, w);
    let rows = |tags: &dyn Fn(usize) -> u32, len: usize, kvsel: u32| -> Vec<f32> {
        (0..len).flat_map(|p| row(tags(p), p, kvsel)).collect()
    };
    let write = |c: &mut PagedKvCache<CudaKvStorage>, seq: SeqId, start: usize, k: &[f32], v: &[f32]| {
        let (kd, vd) = (stream.clone_htod(k).unwrap(), stream.clone_htod(v).unwrap());
        for layer in 0..2 {
            c.write_range_device(seq, start, layer, &kd.as_view(), &vd.as_view())
                .unwrap();
        }
    };
    // A: 13 tokens (3 full blocks + 1).
    let pa: Vec<u32> = (0..13).collect();
    let a = c.create_sequence(0, &pa).unwrap().seq;
    let ta = |_p: usize| 1u32;
    write(&mut c, a, 0, &rows(&ta, 13, 0), &rows(&ta, 13, 1));
    c.mark_computed(a, 13).unwrap();
    // B: shares A's first 8 tokens -> 2 cached blocks, then its own tail.
    let mut pb: Vec<u32> = pa[..8].to_vec();
    pb.extend([50, 51, 52]);
    let adm = c.create_sequence(0, &pb).unwrap();
    assert_eq!(adm.cached_tokens, 8, "expected a two-block prefix hit");
    let b = adm.seq;
    let tb = |p: usize| if p < 8 { 1u32 } else { 2 };
    let (kb, vb) = (rows(&tb, 11, 0), rows(&tb, 11, 1));
    write(&mut c, b, 8, &kb[8 * w..], &vb[8 * w..]);
    c.mark_computed(b, 11).unwrap();
    // C: fork of A plus two tokens (copy-on-write of A's partial tail block).
    let cseq = c.fork(a).unwrap();
    c.append_tokens(cseq, &[90, 91]).unwrap();
    assert_eq!(c.manager().counters().cow_copies, 1);
    let tc = |p: usize| if p < 13 { 1u32 } else { 3 };
    let (kc, vc) = (rows(&tc, 15, 0), rows(&tc, 15, 1));
    write(&mut c, cseq, 13, &kc[13 * w..], &vc[13 * w..]);
    c.mark_computed(cseq, 15).unwrap();

    let bl = *c.storage().layout();
    let layout = PoolLayout {
        num_blocks: bl.num_blocks,
        layers: bl.layers,
        block_size: bl.block_size,
        kv_heads,
        head_dim: hd,
    };
    let mut kernel = PagedAttention::new(stream.clone()).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    for (name, seq, len, tags) in [
        ("A", a, 13usize, &ta as &dyn Fn(usize) -> u32),
        ("B (prefix hit)", b, 11, &tb as &dyn Fn(usize) -> u32),
        ("C (COW fork)", cseq, 15, &tc as &dyn Fn(usize) -> u32),
    ] {
        let table: Vec<u32> = c
            .manager()
            .block_table(seq)
            .unwrap()
            .iter()
            .map(|x| x.index())
            .collect();
        let (k, v) = (rows(tags, len, 0), rows(tags, len, 1));
        for n in [1usize, 3] {
            let shape = Shape {
                n_heads,
                kv_heads,
                head_dim: hd,
                index_pos: len - n,
                n,
            };
            let q_host = pseudo(777 + n as u32, shape.q_elems());
            let q = stream.clone_htod(&q_host).unwrap();
            let mut out = stream.alloc_zeros::<f32>(q_host.len()).unwrap();
            let query = Query {
                layer: 1,
                n_heads,
                index_pos: len - n,
                block_table: &table,
                scale,
            };
            kernel
                .forward(
                    c.storage().device_buffer().expect("f32 test pool"),
                    &layout,
                    &query,
                    &q.as_view(),
                    &mut out.as_view_mut(),
                )
                .unwrap();
            let got = stream.clone_dtoh(&out).unwrap();
            let e = compare(&got, &dense_attention(&shape, &q_host, &k, &v, scale), ATOL, RTOL);
            println!("sequence {name}, {n} queries: {e:?}");
            assert!(e.ok(), "sequence {name}, {n} queries: {e:?}");
        }
    }
    c.manager().check_invariants().unwrap();
}
