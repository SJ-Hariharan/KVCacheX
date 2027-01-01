//! KVCacheX's CPU paged attention, low-precision and int8 storage, and the host offload tier,
//! each run end to end through the Candle model and compared with Candle's native cache on the
//! same synthetic weights (GQA test config, block size 4 so every test crosses many blocks).

use kvcachex::{CacheConfig, KvStorage, StorageFormat};
use kvcachex_candle::weights::{synthetic, test_config};
use kvcachex_candle::{argmax, Engine, KvState, KvTensors, KvxEngine, NativeEngine};

fn native() -> NativeEngine {
    NativeEngine::new(synthetic(&test_config(), 7).unwrap(), test_config()).unwrap()
}

fn cfg(num_blocks: u32) -> CacheConfig {
    CacheConfig {
        block_size: 4,
        num_blocks,
        enable_prefix_caching: true,
    }
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * 7 + seed * 13 + 1) % 64).collect()
}

/// Teacher-forced run: prefill, then decode the given `tokens`. Returns every step's logits.
fn forced(e: &mut dyn Engine, id: usize, p: &[u32], tokens: &[u32]) -> Vec<Vec<f32>> {
    let (l, _) = e.prefill(id, p).unwrap();
    let mut all = vec![l];
    for &t in tokens {
        all.push(e.decode(id, t).unwrap());
    }
    all
}

/// Native greedy tokens and logits.
fn reference(p: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut n = native();
    let (mut l, _) = n.prefill(0, p).unwrap();
    let (mut toks, mut all) = (Vec::new(), vec![l.clone()]);
    for _ in 0..steps {
        let t = argmax(&l);
        toks.push(t);
        l = n.decode(0, t).unwrap();
        all.push(l.clone());
    }
    (toks, all)
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0, f32::max)
}

/// Greedy run through `e` from scratch.
fn greedy(e: &mut dyn Engine, id: usize, p: &[u32], steps: usize) -> Vec<u32> {
    let (mut l, _) = e.prefill(id, p).unwrap();
    let mut toks = Vec::new();
    for _ in 0..steps {
        let t = argmax(&l);
        toks.push(t);
        l = e.decode(id, t).unwrap();
    }
    toks
}

fn engine(format: StorageFormat, blocks: u32) -> KvxEngine {
    let mut e = KvxEngine::with_format(
        synthetic(&test_config(), 7).unwrap(),
        test_config(),
        cfg(blocks),
        format,
    )
    .unwrap();
    e.set_paged_attention(true);
    e
}

#[test]
fn cpu_paged_attention_matches_native_with_prefix_hits_and_forks() {
    let a = prompt(2, 30);
    let mut b = a[..21].to_vec();
    b.extend([5, 9, 33, 2, 60]);
    let mut k = engine(StorageFormat::F32, 64);
    let (ta, la) = reference(&a, 12);
    let (tb, _) = reference(&b, 12);
    // A computes everything; B hits 5 blocks of A's prefix; a fork of B diverges by COW.
    assert!(max_diff(&forced(&mut k, 0, &a, &ta), &la) < 1e-4);
    k.finish(0).unwrap();
    assert_eq!(greedy(&mut k, 1, &b, 12), tb);
    k.fork(1, 2).unwrap();
    let x = k.decode(2, 7).unwrap();
    let mut n = native();
    let mut b2 = b.clone();
    b2.extend(&tb);
    n.prefill(0, &b2).unwrap();
    let want = n.decode(0, 7).unwrap();
    assert!(max_diff(&[x], &[want]) < 1e-4);
    assert!(k.stats().counters.prefix_hit_tokens >= 20);
    assert!(k.stats().counters.cow_copies >= 1);
    k.cache().manager().check_invariants().unwrap();
}

/// Half-precision K/V: teacher-forced logits stay close to native. Bounds are 3-4x the errors
/// measured on this synthetic model (f16 3.3e-3, bf16 2.7e-2 on 2026-12-01): a real
/// regression (wrong rounding, swapped planes) moves them by orders of magnitude.
#[test]
fn half_precision_storage_halves_bytes_and_stays_close() {
    let p = prompt(5, 27);
    let (t, want) = reference(&p, 24);
    for (f, tol) in [(StorageFormat::F16, 1e-2f32), (StorageFormat::BF16, 1e-1)] {
        let mut k = engine(f, 32);
        let got = forced(&mut k, 0, &p, &t);
        let d = max_diff(&got, &want);
        eprintln!("{f}: max |logit diff| {d}");
        assert!(d > 0.0 && d < tol, "{f}: max |logit diff| {d}");
        let full = k.cache().storage().layout().total_bytes().unwrap();
        assert_eq!(k.cache().storage().storage_bytes() * 2, full);
        assert_eq!(k.kv_bytes_allocated() * 2, full);
    }
}

/// Int8 K/V: 1 byte per element plus scales, logits within a bound set from measurement (synthetic model:
/// 3.7e-2 on 2026-12-01; bound 0.15). Packed bytes are exactly 1 per element + 4 per head group.
#[test]
fn int8_storage_saves_memory_and_bounds_error() {
    let p = prompt(6, 27);
    let (t, want) = reference(&p, 24);
    let mut k = engine(StorageFormat::Int8, 32);
    k.set_paged_attention(true);
    let got = forced(&mut k, 0, &p, &t);
    let d = max_diff(&got, &want);
    assert!(d > 0.0 && d < 0.15, "int8: max |logit diff| {d}");
    eprintln!("int8: max |logit diff| {d}");
    // One byte per element plus one f32 scale per head_dim group.
    let elems = k.cache().storage().layout().total_elems().unwrap();
    let hd = test_config().dim / test_config().n_heads;
    assert_eq!(k.cache().storage().bytes(), elems + elems / hd * 4);
    k.cache().manager().check_invariants().unwrap();
}

/// Dense gather (Candle attention) and KVCacheX paged attention read the same stored values:
/// with int8 storage they agree with each other far better than either agrees with native.
#[test]
fn int8_gather_and_paged_attention_agree() {
    let p = prompt(8, 19);
    let (t, _) = reference(&p, 10);
    let mut outs = Vec::new();
    for paged in [false, true] {
        let mut k = engine(StorageFormat::Int8, 32);
        k.set_paged_attention(paged);
        outs.push(forced(&mut k, 0, &p, &t));
    }
    assert!(max_diff(&outs[0], &outs[1]) < 1e-4);
}

/// A prefix evicted from a small pool is offloaded to the host tier and restored for a later
/// request: no recomputation, and logits still match native.
#[test]
fn host_tier_restores_evicted_prefix_end_to_end() {
    let a = prompt(9, 24); // 6 full blocks
    let other = prompt(11, 28);
    let (ta, la) = reference(&a, 6);
    let mut k = engine(StorageFormat::F32, 9);
    k.cache_mut().enable_host_tier(16).unwrap();
    forced(&mut k, 0, &a, &ta);
    k.finish(0).unwrap();
    // A different request needs the whole pool: A's cached blocks are evicted (and offloaded).
    forced(&mut k, 1, &other, &[1, 2]);
    k.finish(1).unwrap();
    let tier = k.cache().host_tier().unwrap().stats();
    assert!(tier.offloaded_blocks >= 4, "{tier:?}");
    // A again: its prefix comes back from the host tier.
    let (l, pre) = k.prefill(2, &a).unwrap();
    assert!(pre.cached_tokens >= 16, "{pre:?}");
    let mut got = vec![l];
    for &t in &ta {
        got.push(k.decode(2, t).unwrap());
    }
    assert!(max_diff(&got, &la) < 1e-4);
    let tier = k.cache().host_tier().unwrap().stats();
    assert!(tier.restored_blocks >= 4 && tier.restore_bytes > 0, "{tier:?}");
    k.cache().manager().check_invariants().unwrap();
    k.cache().host_tier().unwrap().check_invariants().unwrap();
}

/// Compile-time check: every host backend gets the CPU paths.
#[allow(dead_code)]
fn host_backends_implement_kv_tensors() {
    fn is<T: KvTensors>() {}
    is::<KvState<kvcachex::CpuKvStorage>>();
}

/// All v2 quantized formats (`fp8-e4m3`, `int4`, `turbo-int4`) work end-to-end with HND paged
/// attention + persistent `AttendPool` and maintain cache invariants.
#[test]
fn v2_quantized_formats_work_with_hnd_paged_and_pool() {
    let p = prompt(13, 24);
    let (t, _) = reference(&p, 6);
    for fmt in [
        StorageFormat::Fp8E4M3,
        StorageFormat::Int4,
        StorageFormat::TurboInt4,
    ] {
        let mut k = engine(fmt, 32);
        k.set_paged_attention(true);
        k.set_attend_threads(2);
        let logits = forced(&mut k, 0, &p, &t);
        assert_eq!(logits.len(), t.len() + 1);
        assert!(logits.iter().all(|row| row.iter().all(|x| x.is_finite())));
        k.finish(0).unwrap();
        k.cache().manager().check_invariants().unwrap();
    }
}
